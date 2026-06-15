# SPDX-FileCopyrightText: 2021-present MTS PJSC
# SPDX-License-Identifier: Apache-2.0
import threading
import time

import pytest
from etl_entities.hwm import ColumnIntHWM
from filelock import Timeout

from onetl.hwm.store import YAMLHWMStore


def _make_hwm(name, value, entity="test_table"):
    return ColumnIntHWM(name=name, entity=entity, expression="id", value=value)


def test_yaml_hwm_store_concurrent_writes(tmp_path):
    """Two threads writing to DIFFERENT HWM names should not corrupt each other."""
    store = YAMLHWMStore(path=tmp_path)
    errors = []
    num_writes = 20

    def writer(name, start_value):
        try:
            for i in range(num_writes):
                hwm = _make_hwm(name, start_value + i)
                store.set_hwm(hwm)
        except Exception as e:
            errors.append(e)

    t1 = threading.Thread(target=writer, args=("hwm_a", 100))
    t2 = threading.Thread(target=writer, args=("hwm_b", 200))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert not errors, f"Unexpected errors: {errors}"

    # Both HWMs should have their latest values
    result_a = store.get_hwm("hwm_a")
    result_b = store.get_hwm("hwm_b")
    assert result_a is not None
    assert result_b is not None
    assert result_a.value == 100 + num_writes - 1
    assert result_b.value == 200 + num_writes - 1


def test_yaml_hwm_store_concurrent_read_write(tmp_path):
    """Reader should always get a consistent HWM value, never a corrupted one."""
    store = YAMLHWMStore(path=tmp_path)
    hwm_name = "hwm_rw"

    # Seed with initial value
    store.set_hwm(_make_hwm(hwm_name, 0))

    errors = []
    read_values = []
    stop_event = threading.Event()
    num_writes = 50

    def writer():
        try:
            for i in range(1, num_writes + 1):
                store.set_hwm(_make_hwm(hwm_name, i))
        except Exception as e:
            errors.append(e)
        finally:
            stop_event.set()

    def reader():
        while not stop_event.is_set():
            result = store.get_hwm(hwm_name)
            if result is not None:
                # Value should always be a valid integer, never corrupted
                assert isinstance(result.value, int), f"Corrupted value: {result.value!r}"
                read_values.append(result.value)
            time.sleep(0.001)

    t_writer = threading.Thread(target=writer)
    t_reader = threading.Thread(target=reader)
    t_reader.start()
    t_writer.start()
    t_writer.join()
    t_reader.join()

    assert not errors, f"Unexpected errors: {errors}"
    assert len(read_values) > 0, "Reader should have read at least one value"

    # Final value should be the last written value
    final = store.get_hwm(hwm_name)
    assert final is not None
    assert final.value == num_writes


def test_yaml_hwm_store_concurrent_writes_same_hwm(tmp_path):
    """Two threads writing to the SAME HWM name should not lose writes or corrupt data."""
    store = YAMLHWMStore(path=tmp_path)
    hwm_name = "hwm_same"
    errors = []
    num_writes = 20

    def writer(start_value):
        try:
            for i in range(num_writes):
                hwm = _make_hwm(hwm_name, start_value + i)
                store.set_hwm(hwm)
        except Exception as e:
            errors.append(e)

    t1 = threading.Thread(target=writer, args=(0,))
    t2 = threading.Thread(target=writer, args=(1000,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert not errors, f"Unexpected errors: {errors}"

    # The final HWM value should be valid (either from t1 or t2, whichever wrote last)
    result = store.get_hwm(hwm_name)
    assert result is not None
    assert isinstance(result.value, int)
    # It should be one of the written values, not corrupted
    valid_values = set(range(num_writes)) | set(range(1000, 1000 + num_writes))
    assert result.value in valid_values, f"Unexpected value: {result.value}"


def test_yaml_hwm_store_lock_timeout(tmp_path):
    """Holding a lock and attempting another write with short timeout should raise Timeout."""
    store = YAMLHWMStore(path=tmp_path)
    hwm_name = "hwm_timeout"
    lock_path = store.get_file_path(hwm_name).with_suffix(".yml.lock")

    from filelock import FileLock

    # Acquire the lock externally
    lock = FileLock(lock_path)
    lock.acquire()

    timeout_raised = False
    try:
        # Create a store with a short timeout by patching the class variable
        original_timeout = YAMLHWMStore.LOCK_TIMEOUT
        YAMLHWMStore.LOCK_TIMEOUT = 1
        try:
            store.set_hwm(_make_hwm(hwm_name, 42))
        except Timeout:
            timeout_raised = True
        finally:
            YAMLHWMStore.LOCK_TIMEOUT = original_timeout
    finally:
        lock.release()

    assert timeout_raised, "Expected filelock.Timeout to be raised"
