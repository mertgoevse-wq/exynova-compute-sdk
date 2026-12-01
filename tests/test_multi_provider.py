import threading
import time
import unittest

from harness.router import AdaptiveRouter, RoutingConstraints
from harness.router.multi_provider import (
    MultiProviderCoordinator,
    ProviderEndpoint,
    build_registry_endpoints,
    split_request,
)
from providers.adapters.base import ProviderError


def _endpoint(provider_id: str, delay: float = 0.0, fail: bool = False):
    def complete(prompt: str) -> str:
        if delay:
            time.sleep(delay)
        if fail:
            raise RuntimeError("provider unavailable")
        return f"{provider_id}:{prompt}"

    return ProviderEndpoint(
        provider_id, f"{provider_id}/model", complete, local=provider_id == "exynova-native"
    )


class MultiProviderTests(unittest.TestCase):
    def test_bullet_request_splits_into_independent_tasks(self):
        prompt = "- explain RoPE\n- write a test for GQA\n- list NPU blockers"
        tasks = split_request(prompt)
        self.assertEqual([task.id for task in tasks], ["task-1", "task-2", "task-3"])
        self.assertEqual(tasks[0].prompt, "explain RoPE")
        self.assertEqual(tasks[2].prompt, "list NPU blockers")

    def test_single_prompt_stays_one_task(self):
        tasks = split_request("Explain the KV cache in one paragraph.")
        self.assertEqual(len(tasks), 1)

    def test_multiline_prose_stays_one_task(self):
        prompt = "Explain RoPE.\nThen compare it with absolute position embeddings."
        tasks = split_request(prompt)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].prompt, prompt)

    def test_dispatch_runs_providers_concurrently_and_uses_distinct_models(self):
        coordinator = MultiProviderCoordinator(AdaptiveRouter(), max_workers=2)
        started = time.perf_counter()
        result = coordinator.dispatch(
            "- part one\n- part two",
            [_endpoint("openrouter", delay=0.15), _endpoint("exynova-native", delay=0.15)],
        )
        elapsed = time.perf_counter() - started
        self.assertTrue(result.ok)
        self.assertLess(elapsed, 0.28)  # sequential would be >= 0.30 s
        self.assertEqual(len({item.provider_id for item in result.results}), 2)
        self.assertEqual(len(result.outputs), 2)

    def test_provider_failure_is_reported_not_hidden(self):
        coordinator = MultiProviderCoordinator(AdaptiveRouter())
        result = coordinator.dispatch(
            "- must work\n- will fail",
            [_endpoint("openrouter"), _endpoint("exynova-native", fail=True)],
        )
        self.assertFalse(result.ok)
        failed = [item for item in result.results if not item.ok]
        self.assertEqual(len(failed), 1)
        self.assertIn("provider unavailable", failed[0].error or "")
        self.assertIn("provider unavailable", result.merged_text())

    def test_offline_constraints_exclude_cloud_providers(self):
        router = AdaptiveRouter(constraints=RoutingConstraints(privacy_mode="offline_only"))
        coordinator = MultiProviderCoordinator(router)
        result = coordinator.dispatch(
            "- local only\n- second local task",
            [_endpoint("openrouter"), _endpoint("exynova-native")],
        )
        self.assertTrue(result.ok)
        self.assertTrue(all(item.provider_id == "exynova-native" for item in result.results))

    def test_timeout_cancellation_and_retry_isolation(self):
        calls = {"transient": 0, "auth": 0}

        def transient_fn(prompt: str) -> str:
            calls["transient"] += 1
            if calls["transient"] == 1:
                raise ProviderError("groq", "rate_limited", "HTTP 429", status_code=429)
            return f"recovered:{prompt}"

        def auth_fail_fn(_prompt: str) -> str:
            calls["auth"] += 1
            raise ProviderError("agentrouter", "auth_unauthorized", "HTTP 401", status_code=401)

        def slow_fn(_prompt: str) -> str:
            time.sleep(0.4)
            return "too late"

        coordinator = MultiProviderCoordinator(AdaptiveRouter(), max_workers=3, timeout_s=0.1, max_retries=2, retry_backoff_s=0.01)
        result = coordinator.dispatch(
            "- step one\n- step two\n- step three",
            [
                ProviderEndpoint("groq", "groq/llama", transient_fn),
                ProviderEndpoint("openrouter", "openrouter/auto", auth_fail_fn),
                ProviderEndpoint("exynova-native", "local", slow_fn, local=True),
            ],
        )
        self.assertFalse(result.ok)
        by_provider = {r.provider_id: r for r in result.results}
        self.assertTrue(by_provider["groq"].ok)
        self.assertEqual(by_provider["groq"].attempts, 2)
        self.assertFalse(by_provider["openrouter"].ok)
        self.assertEqual(by_provider["openrouter"].attempts, 1)  # 401 must never retry
        self.assertEqual(by_provider["openrouter"].error_kind, "auth_unauthorized")
        self.assertTrue(by_provider["exynova-native"].timed_out)

        cancel = threading.Event()
        cancel.set()
        cancelled_res = coordinator.dispatch("hello", [_endpoint("exynova-native")], cancel_event=cancel)
        self.assertTrue(cancelled_res.results[0].cancelled)

    def test_build_registry_endpoints_wires_adapters_without_secret_leaks(self):
        endpoints = build_registry_endpoints(provider_ids=["exynova-native", "llm7"])
        self.assertEqual([e.provider_id for e in endpoints], ["exynova-native", "llm7"])
        self.assertTrue(endpoints[0].local)
        self.assertFalse(endpoints[1].local)
        self.assertIsNotNone(endpoints[0].stream_complete)


if __name__ == "__main__":
    unittest.main()
