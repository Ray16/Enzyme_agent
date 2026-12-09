"""TDD regression tests for Milestone 2: reliability, loop control, and I/O hardening."""
from __future__ import annotations

import json
import tempfile
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


class TestMilestone2ReliabilityAndIO(unittest.TestCase):
    def test_token_usage_label_and_model_request_counts_preserved(self):
        from enzyme_discovery_agent.output import finalizer as fin_mod
        from enzyme_discovery_agent.output import report_generator as rg_mod
        import inspect

        rg_src = inspect.getsource(rg_mod)
        self.assertIn('usage_label="focus_rank"', rg_src)
        self.assertIn('usage_label="pass2_report"', rg_src)
        self.assertIn('usage_label="explorative_report"', rg_src)
        fin_src = inspect.getsource(fin_mod.RunFinalizer.finalize)
        self.assertIn('"model_request_counts"', fin_src)

    def test_normal_completion_invokes_finalize_when_candidates_evaluated(self):
        from enzyme_discovery_agent.agent import EnzymeAgent
        from enzyme_discovery_agent.llm.client import TokenUsage
        from enzyme_discovery_agent.models.candidate_registry import update_candidate_registry

        with tempfile.TemporaryDirectory() as td:
            agent = EnzymeAgent.__new__(EnzymeAgent)
            agent.run_dir = Path(td)
            agent._consecutive_no_tool_turns = 0
            agent._confidence_report_text = None
            agent._candidate_count = 1
            agent._coverage_nudges_used = 0
            agent._gate_state = SimpleNamespace(discovery_coverage_incomplete=False)
            agent._record_research_progress = lambda **kw: None
            agent._should_continue = lambda it: False
            agent._uncovered_promising_families = lambda: []
            agent._finalize = MagicMock(return_value="FINALIZED_REPORT")
            agent._finish_budget_checkpoint = MagicMock(return_value="INTERIM_REPORT")

            update_candidate_registry(Path(td), "SYN0001", "evaluated", {"protein_name": "Synthase"})
            out = agent._handle_no_tool_turn(
                [], 5, TokenUsage(model="test"),
                adaptive_review=False, text_content="Done.",
            )
            self.assertEqual(out, "FINALIZED_REPORT")
            agent._finalize.assert_called_once()

    def test_claude_code_transient_retry_before_usage(self):
        from enzyme_discovery_agent.llm.claude_subscription import ClaudeTransportError, Response
        from enzyme_discovery_agent.llm.client import LLMClient

        client = LLMClient.__new__(LLMClient)
        client._request_count_lock = __import__("threading").Lock()
        client.request_counts = {}
        client.model_request_counts = {}
        client.resource_stop_reason = None
        client.budget_exhausted = False
        client._backend_label = lambda b: f"{b.name}:{b.model}"
        backend = SimpleNamespace(name="claude-code", model="sonnet")

        calls = {"n": 0}

        def flaky_claude(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ClaudeTransportError("transient pipe error", attempted=False, usage=None)
            return Response([SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None))], None)

        with patch("enzyme_discovery_agent.llm.claude_subscription.call_claude", side_effect=flaky_claude), \
             patch("time.sleep"):
            resp = client._call_backend(backend, [{"role": "user", "content": "hi"}], None, 0.0, 30, 3, 100)
        self.assertIsNotNone(resp)
        self.assertEqual(calls["n"], 2)
        self.assertFalse(client.budget_exhausted)

    def test_gemini_not_permanently_demoted_after_oversized_request(self):
        from enzyme_discovery_agent.llm.client import LLMClient

        client = LLMClient.__new__(LLMClient)
        client._backend_state_lock = __import__("threading").RLock()
        client._daily_exhausted = {}
        client._backend_failures = {"gemini:gemini-2.5-flash": "request exceeds model input context"}
        client._cascade_enabled = True
        client.backends = [
            SimpleNamespace(name="gemini", model="gemini-2.5-flash"),
            SimpleNamespace(name="groq", model="llama-3.3-70b"),
        ]
        client._active_idx = 1
        client._backend_exhausted = lambda b: False
        client._backend_label = lambda b: f"{b.name}:{b.model}"
        client._model_event = lambda *a, **kw: None
        client._account_response = lambda *a, **kw: None

        seen_backends = []

        def fake_call_backend(backend, *args, **kwargs):
            seen_backends.append(backend.name)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

        client._call_backend = fake_call_backend
        resp = client.call([{"role": "user", "content": "short"}])
        self.assertIsNotNone(resp)
        self.assertEqual(seen_backends[0], "gemini")

    def test_registry_mutating_tools_not_parallel_safe(self):
        from enzyme_discovery_agent.bootstrap import register_builtin_tools
        from enzyme_discovery_agent.tool_registry import _TOOLS

        register_builtin_tools()
        self.assertFalse(_TOOLS["screen_candidates"]["parallel_safe"])
        self.assertFalse(_TOOLS["evaluate_candidate"]["parallel_safe"])

    def test_load_candidate_registry_strict_default(self):
        from enzyme_discovery_agent.models.candidate_registry import load_candidate_registry

        with tempfile.TemporaryDirectory() as td:
            # Missing file still initializes empty
            self.assertEqual(load_candidate_registry(Path(td)), {"candidates": {}})
            # Corrupt existing file raises by default
            (Path(td) / "candidate_registry.json").write_text("{bad json", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                load_candidate_registry(Path(td))

    def test_extract_first_json_object_handles_trailing_braces(self):
        from enzyme_discovery_agent.json_utils import extract_first_json_object

        raw = 'Here is the result:\n{"score": 0.9, "items": [1, 2]}\nNote: {not json}'
        self.assertEqual(extract_first_json_object(raw), {"score": 0.9, "items": [1, 2]})

    def test_http_honors_max_retries_and_retry_after(self):
        from enzyme_discovery_agent.tools import _http

        slept = []
        resp_429 = MagicMock()
        resp_429.status_code = 429
        resp_429.headers = {"Retry-After": "0.05"}
        resp_429.content = b"rate limited"
        resp_ok = MagicMock()
        resp_ok.status_code = 200
        resp_ok.headers = {}
        resp_ok.content = b'{"ok": true}'

        fake_session = MagicMock()
        fake_session.request.side_effect = [resp_429, resp_ok]

        req = urllib.request.Request("https://example.org/api/test")
        with patch.object(_http, "_get_session", return_value=fake_session), \
             patch.object(_http, "_respect_rate_limit"), \
             patch("time.sleep", side_effect=lambda s: slept.append(s)):
            body = _http.request_with_retry(req, timeout=5, max_retries=2, backoff_base=0.01)

        self.assertEqual(body, b'{"ok": true}')
        self.assertEqual(fake_session.request.call_count, 2)
        self.assertTrue(any(abs(s - 0.05) < 1e-6 for s in slept))


if __name__ == "__main__":
    unittest.main()
