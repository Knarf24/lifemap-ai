import json
import os
import unittest
from unittest.mock import patch

import AI_interact


class FakeResponse:
    def __init__(self, text):
        self.body = json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}]}).encode()
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read(self): return self.body


class GeminiTests(unittest.TestCase):
    def test_chat_uses_gemini_when_key_is_set(self):
        messages = [{"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello"},
                    {"role": "user", "content": "What is term life?"}]
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(AI_interact, "urlopen", return_value=FakeResponse('{"ok":1}')) as call:
            self.assertEqual(AI_interact._chat(messages, json_mode=True), '{"ok":1}')
        request = call.call_args.args[0]
        body = json.loads(request.data)
        self.assertIn("generativelanguage.googleapis.com", request.full_url)
        self.assertNotIn("test-key", request.full_url)  # key goes in a header, never the URL
        self.assertEqual(request.get_header("X-goog-api-key"), "test-key")
        self.assertEqual(body["systemInstruction"]["parts"][0]["text"], "Be brief.")
        self.assertEqual([c["role"] for c in body["contents"]], ["user", "model", "user"])
        self.assertEqual(body["generationConfig"]["responseMimeType"], "application/json")

    def test_educational_reply_uses_gemini(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), \
             patch.object(AI_interact, "urlopen", return_value=FakeResponse("Term life covers a set period.")):
            self.assertEqual(AI_interact._educational_reply("What is term life?"), "Term life covers a set period.")

    def test_retired_model_falls_back_once(self):
        from urllib.error import HTTPError
        import io
        calls = []
        def fake(request, timeout=0):
            calls.append(request.full_url)
            if len(calls) == 1:
                raise HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(b'{"error":{"message":"gone"}}'))
            return FakeResponse("ok")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), patch.object(AI_interact, "urlopen", side_effect=fake):
            self.assertEqual(AI_interact._chat([{"role": "user", "content": "x"}]), "ok")
        self.assertIn(AI_interact.GEMINI_MODEL, calls[0])
        self.assertIn(AI_interact.GEMINI_FALLBACK_MODEL, calls[1])

    def test_busy_model_falls_back_once(self):
        from urllib.error import HTTPError
        import io
        calls = []
        def fake(request, timeout=0):
            calls.append(request.full_url)
            if len(calls) == 1:
                raise HTTPError(request.full_url, 503, "Unavailable", {}, io.BytesIO(b'{"error":{"message":"busy"}}'))
            return FakeResponse("ok")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), patch.object(AI_interact, "urlopen", side_effect=fake):
            self.assertEqual(AI_interact._chat([{"role": "user", "content": "x"}]), "ok")
        self.assertEqual(len(calls), 2)

    def test_falls_back_to_ollama_without_key(self):
        class Ollama(FakeResponse):
            def __init__(self): self.body = b'{"message":{"content":"from ollama"}}'
        env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
        with patch.dict(os.environ, env, clear=True), \
             patch.object(AI_interact, "urlopen", return_value=Ollama()) as call:
            self.assertEqual(AI_interact._chat([{"role": "user", "content": "x"}]), "from ollama")
        self.assertNotIn("googleapis", call.call_args.args[0].full_url)


if __name__ == "__main__":
    unittest.main()
