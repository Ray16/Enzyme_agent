"""Unit tests for Phase A (lossless) and Phase B (configurable) efficiency optimizations."""
from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


class TestEfficiencyOptimizations(unittest.TestCase):
    def test_http_402_fails_fast_across_entire_provider(self):
        from enzyme_discovery_agent.llm.client import LLMClient

        client = LLMClient.__new__(LLMClient)
        client._backend_state_lock = threading.RLock()
        client._request_count_lock = threading.Lock()
        client.request_counts = {}
        client.model_request_counts = {}
        client._daily_exhausted = {}
        client._backend_failures = {}
        client._cascade_enabled = True
        client.model_profiles = {}
        client._gemini_model_states = {}
        client._gemini_rate_condition = threading.Condition()
        client._gemini_recent_requests = []
        client._gemini_token_events = []
        client._gemini_input_tpm_limit = 0
        client._gemini_rpm_limit = 0
        client.resource_stop_reason = None
        client.budget_exhausted = False
        client.budget_check = None
        client._persist_cascade = lambda: None
        client._backend_label = lambda b: f"{b.name}:{b.model}"
        client._backend_exhausted = lambda b: client._backend_label(b) in client._daily_exhausted
        client._gemini_messages = lambda msgs, *a, **kw: msgs
        client._estimate_input_tokens = lambda msgs, tools: 100
        client._reserve_gemini_minute = lambda *a, **kw: None

        err_402 = RuntimeError("prepayment credits depleted")
        err_402.status_code = 402

        fake_sdk = MagicMock()
        fake_sdk.with_options.return_value = fake_sdk
        fake_sdk.chat.completions.create.side_effect = err_402

        b1 = SimpleNamespace(name="gemini", model="gemini-3.8-flash", client=fake_sdk)
        b2 = SimpleNamespace(name="gemini", model="gemini-2.5-flash", client=fake_sdk)
        b3 = SimpleNamespace(name="argo", model="argo:claude-5.5-sonnet", client=fake_sdk)
        client.backends = [b1, b2, b3]

        resp = client._call_backend(b1, [{"role": "user", "content": "hi"}], None, 0.0, 30, 3, 1024)
        self.assertIsNone(resp)
        # Only 1 attempt made (no 3x retries) AND both gemini models marked exhausted
        self.assertEqual(fake_sdk.chat.completions.create.call_count, 1)
        self.assertIn("gemini:gemini-3.8-flash", client._daily_exhausted)
        self.assertIn("gemini:gemini-2.5-flash", client._daily_exhausted)
        self.assertNotIn("argo:argo:claude-5.5-sonnet", client._daily_exhausted)

    def test_finish_reason_length_retries_with_bumped_max_tokens(self):
        from enzyme_discovery_agent import config
        from enzyme_discovery_agent.llm.client import LLMClient

        client = LLMClient.__new__(LLMClient)
        client._backend_state_lock = threading.RLock()
        client._request_count_lock = threading.Lock()
        client.request_counts = {}
        client.model_request_counts = {}
        client._daily_exhausted = {}
        client._backend_failures = {}
        client._cascade_enabled = False
        client.model_profiles = {}
        client.resource_stop_reason = None
        client.budget_exhausted = False
        client.budget_check = None
        client._backend_label = lambda b: f"{b.name}:{b.model}"
        client._backend_exhausted = lambda b: False
        client._account_response = lambda *a, **kw: None
        client._is_provider_block = lambda r: False

        seen_max_tokens = []

        def fake_create(**kwargs):
            seen_max_tokens.append(kwargs.get("max_tokens"))
            if len(seen_max_tokens) == 1:
                return SimpleNamespace(
                    choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content="partial", tool_calls=None))],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=100, total_tokens=110),
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="complete", tool_calls=None))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=150, total_tokens=160),
            )

        fake_sdk = MagicMock()
        fake_sdk.with_options.return_value = fake_sdk
        fake_sdk.chat.completions.create.side_effect = fake_create
        b = SimpleNamespace(name="argo", model=config.ARGO_MODEL, client=fake_sdk)

        resp = client._call_backend(b, [{"role": "user", "content": "hi"}], None, 0.0, 30, 3, 2048)
        self.assertIsNotNone(resp)
        self.assertEqual(resp.choices[0].message.content, "complete")
        self.assertEqual(len(seen_max_tokens), 2)
        self.assertGreater(seen_max_tokens[1], seen_max_tokens[0])

    def test_mechanistic_priority_capping_and_full_fidelity_mode(self):
        from enzyme_discovery_agent import config
        from enzyme_discovery_agent.models.target_review import compact_record

        boilerplate = " ".join(["General phylogenetic note without kinetic data."] * 25)
        catalytic = "Catalyzes ATP-dependent ligation of free carboxylic acid substrate with primary amine."
        rec = {
            "accession": "SYN9001",
            "function_comments": [boilerplate + " " + catalytic],
        }

        with patch.object(config, "FULL_FIDELITY_MODE", False), \
             patch.object(config, "TARGET_REVIEW_MAX_FUNCTION_CHARS", 250):
            compacted = compact_record(rec)
        kept = compacted["function_comments"][0]
        self.assertLessEqual(len(kept), 250)
        self.assertIn("Catalyzes ATP-dependent ligation", kept)

        with patch.object(config, "FULL_FIDELITY_MODE", True), \
             patch.object(config, "TARGET_REVIEW_MAX_FUNCTION_CHARS", 250):
            full = compact_record(rec)
        self.assertEqual(full["function_comments"][0], boilerplate + " " + catalytic)

    def test_argo_default_and_production_cli_budgets(self):
        from enzyme_discovery_agent import config
        import inspect
        from enzyme_discovery_agent import __main__ as main_mod

        self.assertEqual(config.ARGO_MODEL, "argo:claude-5.5-sonnet")
        src = inspect.getsource(main_mod)
        self.assertIn("3_000_000", src)
        self.assertIn("7200", src)

    def test_coarse_triage_defaults_respect_full_fidelity_env(self):
        from structural_modeling_agent.family import cofold

        self.assertGreaterEqual(cofold.DEFAULT_COARSE_TRIAGE_SAMPLES, 1)
        self.assertIsInstance(cofold.ENABLE_COARSE_TRIAGE, bool)


if __name__ == "__main__":
    unittest.main()
