"""PD decode with the DSpark deferred draft KV store: the prealloc queue writes a
pending store, on the forward stream when the schedule launches before the result,
before it hands out KV slots."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.disaggregation import decode
from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.speculative.dspark_components import dspark_deferred_draft_kv
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Store:
    def __init__(self):
        self.calls = 0

    def flush_before_slot_reuse(self) -> bool:
        self.calls += 1
        return True


class TestPreallocFlush(CustomTestCase):
    def _register(self, store):
        patcher = patch.object(dspark_deferred_draft_kv, "_PD_DECODE_STORE", [store])
        patcher.start()
        self.addCleanup(patcher.stop)

    def _flush(self, *, launches_before_result):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        stream_ctx = MagicMock()
        queue.scheduler = SimpleNamespace(forward_stream_ctx=stream_ctx)
        schedule = SimpleNamespace(launches_before_result=launches_before_result)
        with patch.object(decode, "get_schedule", return_value=schedule):
            queue._flush_deferred_draft_kv_before_slot_reuse()
        return stream_ctx

    def test_the_store_is_flushed_on_the_forward_stream(self):
        store = _Store()
        self._register(store)
        stream_ctx = self._flush(launches_before_result=True)
        self.assertEqual(store.calls, 1)
        stream_ctx.__enter__.assert_called_once()

    def test_without_overlap_the_flush_runs_on_the_current_stream(self):
        store = _Store()
        self._register(store)
        stream_ctx = self._flush(launches_before_result=False)
        self.assertEqual(store.calls, 1)
        stream_ctx.__enter__.assert_not_called()

    def test_without_a_pd_decode_store_the_queue_reads_nothing(self):
        self._register(None)
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.scheduler = object()  # native SGLang: the scheduler is not even read
        queue._flush_deferred_draft_kv_before_slot_reuse()


if __name__ == "__main__":
    unittest.main()
