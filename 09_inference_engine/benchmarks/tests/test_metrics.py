import unittest
from benchmarks.metrics import percentile,summarize
from benchmarks.stream import iter_sse_data
from benchmarks.run import make_prompt

class BenchmarkTests(unittest.TestCase):
    def test_percentile(self):
        self.assertEqual(percentile([4,1,2,3],50),2)
        self.assertEqual(percentile([4,1,2,3],95),4)
        self.assertIsNone(percentile([],50))
    def test_summary_complete(self):
        r = summarize([{"status":"ok","ttft_ms":10,"e2e_ms":20,"completion_tokens":20},
                       {"status":"error"}],2)
        self.assertEqual(r["output_tokens_per_second"],10)
        self.assertEqual(r["failed_requests"],1)
        self.assertEqual(r["ttft_ms"]["p95"],10)
    def test_missing_counts(self):
        r = summarize([{"status":"ok","completion_tokens":10},{"status":"ok"}],1)
        self.assertIsNone(r["output_tokens_per_second"])
        self.assertEqual(r["completion_tokens_accounted_requests"],1)
    def test_no_success(self):
        self.assertIsNone(summarize([{"status":"error"}],1)["output_tokens_per_second"])
    def test_sse(self):
        self.assertEqual(list(iter_sse_data([b": comment\n",b"data: a\n",b"data: b\n",b"\n",b"data: [DONE]\n",b"\n"])),["a\nb","[DONE]"])
    def test_prompt_reproducible(self):
        self.assertEqual(make_prompt(1,20,42),make_prompt(1,20,42))
        self.assertNotEqual(make_prompt(1,20,42),make_prompt(2,20,42))
