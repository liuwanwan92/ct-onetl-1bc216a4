# SPDX-FileCopyrightText: 2021-present MTS PJSC
# SPDX-License-Identifier: Apache-2.0
import pytest
from etl_entities.hwm import ColumnIntHWM
from etl_entities.hwm_store import HWMStoreStackManager, MemoryHWMStore

from onetl.strategy import IncrementalBatchStrategy

HWM_NAME = "test_atomic_hwm"
ENTITY = "test_table"
EXPRESSION = "id"


def _make_hwm(value=None):
    return ColumnIntHWM(name=HWM_NAME, entity=ENTITY, expression=EXPRESSION, value=value)


def _run_batch_loop(strategy, fail_on_iteration=None, skip_update_hwm=False):
    """Simulate a batch loop, optionally raising on a specific iteration."""
    iteration = 0
    with strategy as batches:
        for _ in batches:
            if not skip_update_hwm:
                strategy.update_hwm(None)
            if fail_on_iteration is not None and iteration == fail_on_iteration:
                raise RuntimeError(f"Simulated failure on iteration {iteration}")
            iteration += 1


def test_incremental_batch_all_batches_succeed():
    """HWM is committed once after all batches complete successfully."""
    with MemoryHWMStore():
        store = HWMStoreStackManager.get_current()
        initial_hwm = _make_hwm(value=1000)
        store.set_hwm(initial_hwm)

        strategy = IncrementalBatchStrategy(step=100, stop=1300)
        strategy.hwm = _make_hwm()

        with strategy:
            strategy.fetch_hwm()
            _run_batch_loop(strategy)

        result = store.get_hwm(HWM_NAME)
        assert result is not None
        assert result.value == 1300


def test_incremental_batch_empty_source():
    """No data → HWM is not advanced."""
    with MemoryHWMStore():
        store = HWMStoreStackManager.get_current()
        initial_hwm = _make_hwm(value=1000)
        store.set_hwm(initial_hwm)

        # No stop → no data → StopIteration after first iteration
        strategy = IncrementalBatchStrategy(step=100)
        strategy.hwm = _make_hwm()

        with strategy:
            strategy.fetch_hwm()
            _run_batch_loop(strategy, skip_update_hwm=True)

        result = store.get_hwm(HWM_NAME)
        assert result is not None
        assert result.value == 1000  # unchanged


def test_incremental_batch_writer_failure_mid_batch():
    """Writer fails on batch 2 → HWM stays at pre-run value, NOT at batch 1's end."""
    with MemoryHWMStore():
        store = HWMStoreStackManager.get_current()
        initial_hwm = _make_hwm(value=1000)
        store.set_hwm(initial_hwm)

        strategy = IncrementalBatchStrategy(step=100, stop=1300)
        strategy.hwm = _make_hwm()

        with pytest.raises(RuntimeError, match="Simulated failure"):
            with strategy:
                strategy.fetch_hwm()
                _run_batch_loop(strategy, fail_on_iteration=1)

        # HWM should NOT have advanced at all
        result = store.get_hwm(HWM_NAME)
        assert result is not None
        assert result.value == 1000  # still the initial value


def test_incremental_batch_reader_failure():
    """Reader fails → HWM stays at pre-run value."""
    with MemoryHWMStore():
        store = HWMStoreStackManager.get_current()
        initial_hwm = _make_hwm(value=1000)
        store.set_hwm(initial_hwm)

        strategy = IncrementalBatchStrategy(step=100, stop=1300)
        strategy.hwm = _make_hwm()

        with pytest.raises(RuntimeError, match="reader blew up"):
            with strategy:
                strategy.fetch_hwm()
                for _ in strategy:
                    raise RuntimeError("reader blew up")

        result = store.get_hwm(HWM_NAME)
        assert result is not None
        assert result.value == 1000


def test_incremental_batch_keyboard_interrupt():
    """KeyboardInterrupt during processing → HWM stays at pre-run value."""
    with MemoryHWMStore():
        store = HWMStoreStackManager.get_current()
        initial_hwm = _make_hwm(value=1000)
        store.set_hwm(initial_hwm)

        strategy = IncrementalBatchStrategy(step=100, stop=1300)
        strategy.hwm = _make_hwm()

        with pytest.raises(KeyboardInterrupt):
            with strategy:
                strategy.fetch_hwm()
                for _ in strategy:
                    strategy.update_hwm(None)
                    raise KeyboardInterrupt

        result = store.get_hwm(HWM_NAME)
        assert result is not None
        assert result.value == 1000


def test_incremental_batch_failure_then_retry_succeeds():
    """First run fails → HWM unchanged. Second run succeeds → HWM advances."""
    with MemoryHWMStore():
        store = HWMStoreStackManager.get_current()
        initial_hwm = _make_hwm(value=1000)
        store.set_hwm(initial_hwm)

        # First run: fails on batch 2
        strategy1 = IncrementalBatchStrategy(step=100, stop=1300)
        strategy1.hwm = _make_hwm()

        with pytest.raises(RuntimeError):
            with strategy1:
                strategy1.fetch_hwm()
                _run_batch_loop(strategy1, fail_on_iteration=1)

        # HWM unchanged after failure
        assert store.get_hwm(HWM_NAME).value == 1000

        # Second run: succeeds — starts from same HWM since store wasn't updated
        strategy2 = IncrementalBatchStrategy(step=100, stop=1300)
        strategy2.hwm = _make_hwm()

        with strategy2:
            strategy2.fetch_hwm()
            _run_batch_loop(strategy2)

        # HWM is now at the final value
        assert store.get_hwm(HWM_NAME).value == 1300


def test_incremental_batch_idempotent_rerun():
    """Running twice with the same data and stop value produces the same HWM."""
    with MemoryHWMStore():
        store = HWMStoreStackManager.get_current()
        initial_hwm = _make_hwm(value=1000)
        store.set_hwm(initial_hwm)

        # First run
        strategy1 = IncrementalBatchStrategy(step=100, stop=1300)
        strategy1.hwm = _make_hwm()

        with strategy1:
            strategy1.fetch_hwm()
            _run_batch_loop(strategy1)

        assert store.get_hwm(HWM_NAME).value == 1300

        # Second run with same stop value → no new data (current >= stop)
        strategy2 = IncrementalBatchStrategy(step=100, stop=1300)
        strategy2.hwm = _make_hwm()

        with strategy2:
            strategy2.fetch_hwm()
            _run_batch_loop(strategy2)

        # HWM is still 1300 — idempotent
        assert store.get_hwm(HWM_NAME).value == 1300


def test_incremental_batch_offset_with_failure():
    """Offset + failure → original HWM in store is not corrupted."""
    with MemoryHWMStore():
        store = HWMStoreStackManager.get_current()
        # Store has HWM=1000 from a previous run
        initial_hwm = _make_hwm(value=1000)
        store.set_hwm(initial_hwm)

        # offset=100 means reading from 900 instead of 1000
        strategy = IncrementalBatchStrategy(step=100, stop=1200, offset=100)
        strategy.hwm = _make_hwm()

        with pytest.raises(RuntimeError):
            with strategy:
                strategy.fetch_hwm()
                # HWM in memory should be 900 after offset
                assert strategy.hwm.value == 900
                _run_batch_loop(strategy, fail_on_iteration=1)

        # Store should still have the original 1000, NOT 900
        result = store.get_hwm(HWM_NAME)
        assert result is not None
        assert result.value == 1000
