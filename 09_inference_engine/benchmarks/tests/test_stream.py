import io
import unittest
from unittest.mock import patch
from benchmarks.stream import stream_request

class StreamTests(unittest.TestCase):
    @patch("benchmarks.stream.urllib.request.urlopen")
    def test_complete_stream(self, opener):
        opener.return_value = io.BytesIO(
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":" world"},"finish_reason":"stop"}]}\n\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\n'
            b'data: [DONE]\n\n')
        r=stream_request("http://localhost/v1","test","prompt",8,2,0)
        self.assertEqual(r["status"],"ok")
        self.assertEqual(r["completion_tokens"],2)
        self.assertEqual(r["content_chunks"],2)
        self.assertIsNotNone(r["ttft_ms"])
        self.assertGreaterEqual(r["e2e_ms"],r["ttft_ms"])
    @patch("benchmarks.stream.urllib.request.urlopen")
    def test_truncated_stream(self, opener):
        opener.return_value = io.BytesIO(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n')
        r=stream_request("http://localhost/v1","test","prompt",8,2,0)
        self.assertEqual(r["status"],"error")
