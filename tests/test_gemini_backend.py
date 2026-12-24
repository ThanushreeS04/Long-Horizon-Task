import io
import json
import os
import unittest
import urllib.error
from unittest import mock

from agents.llm.backends import GeminiLLM, make_llm

REPLY = {"candidates": [{"content": {"parts": [{"text": "hidden", "thought": True}, {"text": "hello"}]}}],
         "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 2, "thoughtsTokenCount": 3}}


class GeminiBackendTests(unittest.TestCase):
    def test_missing_key_fails_clearly(self):
        with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(RuntimeError):
            make_llm("gemini")

    def test_reply_and_token_counts_are_read(self):
        with mock.patch("urllib.request.urlopen",
                        return_value=io.BytesIO(json.dumps(REPLY).encode())) as call:
            out = GeminiLLM(api_key="k").complete("hi")
        self.assertEqual(out, {"text": "hello", "input_tokens": 7, "output_tokens": 5})
        self.assertNotIn("k=", call.call_args[0][0].full_url)

    def test_rate_limit_is_retried(self):
        busy = urllib.error.HTTPError("u", 429, "busy", {}, io.BytesIO(b"slow down"))
        ok = io.BytesIO(json.dumps(REPLY).encode())
        with mock.patch("urllib.request.urlopen", side_effect=[busy, ok]), mock.patch("time.sleep") as nap:
            self.assertEqual(GeminiLLM(api_key="k").complete("hi")["text"], "hello")
        nap.assert_called_once_with(5)


if __name__ == "__main__":
    unittest.main()
