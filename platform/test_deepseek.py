import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import deepseek_client as ds


@unittest.skipUnless(sys.platform == "win32", "Windows DPAPI")
class DeepSeekTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.saved = patch.object(ds, "SETTINGS", self.root / ".secrets/deepseek.json")
        self.saved.start()

    def tearDown(self):
        self.saved.stop()
        self.temp.cleanup()

    def configure(self):
        with patch.object(ds, "request", return_value={"data": [{"id": "deepseek-flash"}]}):
            return ds.configure("sk-fixture-private")

    def test_encrypted_storage_and_public_status(self):
        result = self.configure()
        self.assertEqual(result["model"], "deepseek-flash")
        self.assertNotIn("private", ds.SETTINGS.read_text())
        self.assertNotIn("key_dpapi", result)
        self.assertEqual(ds.crypt(ds.crypt(b"round-trip"), decrypt=True), b"round-trip")

    def test_no_silent_model_substitution(self):
        with patch.object(ds, "request", return_value={"data": [{"id": "other-model"}]}):
            with self.assertRaisesRegex(ValueError, "Flash"):
                ds.configure("sk-fixture-private")
        self.assertFalse(ds.SETTINGS.exists())

    def test_cached_report_and_unchanged_evidence(self):
        self.configure()
        job = SimpleNamespace(dir=self.root, params={})
        evidence = {"events": [{"id": "event1"}], "fps_experimenter_confirmed": False}
        response = {"choices": [{"message": {"content": "这是待核验候选"}, "finish_reason": "stop"}], "usage": {"total_tokens": 42}}
        with patch.object(ds, "evidence", return_value=evidence), patch.object(ds, "request", return_value=response) as call:
            first = ds.analyze(job)
            second = ds.analyze(job)
            self.assertFalse(first["cached"])
            self.assertTrue(second["cached"])
            self.assertEqual(call.call_count, 1)
            self.assertEqual(first["report"]["event_ids"], ["event1"])
            self.assertEqual(evidence["events"], [{"id": "event1"}])
            self.assertNotIn("sk-", (self.root / "llm_analysis.json").read_text(encoding="utf-8"))

    def test_api_errors_are_sanitized(self):
        error = urllib.error.HTTPError("https://api.deepseek.com", 401, "sk-fixture-private", {}, io.BytesIO(b"secret"))
        with patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaisesRegex(ValueError, "401") as caught:
                ds.request("/models", "sk-fixture-private")
        self.assertNotIn("private", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
