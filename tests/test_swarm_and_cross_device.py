"""Tests for Phase 7 SwarmOrchestrator & Phase 10 Cross-Device Pairing/Worker."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from harness.cross_device import (
    CrossDeviceClient,
    CrossDeviceError,
    CrossDeviceJobServer,
    DeviceIdentity,
    PairingToken,
    PairingVerifier,
    TokenExpiredError,
    TokenReplayError,
    InvalidSignatureError,
)
from harness.swarm import (
    IndependentVerifier,
    MergeBlockedError,
    SwarmBoard,
    SwarmOrchestrator,
    SwarmTask,
)


class SwarmAndCrossDeviceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="exynova_phase7_10_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_swarm_orchestrator_parallel_exec_and_verification_merge_gate(self) -> None:
        board_path = self.tmp / "board.json"
        merge_dir = self.tmp / "merged"

        def good_worker(task: SwarmTask, ws: Path) -> str:
            out = ws / "artifact.txt"
            out.write_text(f"ok:{task.task_id}\n", encoding="utf-8")
            return "written"

        def bad_worker(_task: SwarmTask, ws: Path) -> str:
            (ws / "bad.txt").write_text("incomplete", encoding="utf-8")
            return "incomplete"

        tasks = [
            SwarmTask(
                task_id="worker_pass",
                role="coder",
                prompt="write artifact",
                runner=good_worker,
                verifier=IndependentVerifier(required_files=("artifact.txt",)),
            ),
            SwarmTask(
                task_id="worker_fail",
                role="coder",
                prompt="fail verification",
                runner=bad_worker,
                verifier=IndependentVerifier(required_files=("missing_required.txt",)),
            ),
        ]

        orch = SwarmOrchestrator(
            board_path=board_path,
            workspace_root=self.tmp / "workspaces",
            merge_dir=merge_dir,
            auto_merge=True,
            allow_partial_merge=True,
        )
        report = orch.run(tasks)

        self.assertEqual(report.verified_tasks, ["worker_pass"])
        self.assertEqual(report.failed_tasks, ["worker_fail"])
        self.assertFalse(report.merge_allowed)
        self.assertTrue(report.can_merge("worker_pass"))
        self.assertFalse(report.can_merge("worker_fail"))
        self.assertTrue((merge_dir / "artifact.txt").is_file())
        self.assertFalse((merge_dir / "bad.txt").exists())

        with self.assertRaises(MergeBlockedError):
            orch.assert_merge_allowed("worker_fail")

        saved = json.loads(board_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["tasks"]["worker_pass"]["status"], "verified")
        self.assertEqual(saved["tasks"]["worker_fail"]["status"], "failed")

    def test_pairing_token_hmac_ttl_and_replay_rejection(self) -> None:
        now = [1000.0]
        ident = DeviceIdentity.generate("sm-a566b", device_name="Galaxy A56")
        verifier = PairingVerifier([ident], ttl_sec=300.0, clock=lambda: now[0])

        tok = PairingToken.issue(ident, clock=lambda: now[0])
        encoded = tok.encode()

        # First verification succeeds
        parsed, matched = verifier.verify_token(encoded)
        self.assertEqual(matched.device_id, "sm-a566b")
        self.assertEqual(parsed.nonce, tok.nonce)

        # Replay of identical nonce is rejected
        with self.assertRaises(TokenReplayError):
            verifier.verify_token(encoded)

        # Tampered token rejected
        tampered = PairingToken(
            device_id=tok.device_id,
            issued_at=tok.issued_at,
            ttl_sec=tok.ttl_sec,
            nonce="tampered-nonce",
            signature=tok.signature,
        )
        with self.assertRaises(InvalidSignatureError):
            verifier.verify_token(tampered.encode())

        # Expired token rejected
        old_tok = PairingToken.issue(ident, clock=lambda: 1000.0)
        now[0] = 1400.0
        with self.assertRaises(TokenExpiredError):
            verifier.verify_token(old_tok.encode())

    def test_cross_device_http_worker_auth_jobs_and_checkpoints(self) -> None:
        ident = DeviceIdentity.generate("a56-client", device_name="SM-A566B")
        with CrossDeviceJobServer("127.0.0.1", 0, identities=[ident], server_name="dell-host") as srv:
            client = CrossDeviceClient(srv.base_url, ident)
            health = client.health()
            self.assertTrue(health["ok"])
            self.assertIn("hash_payload", health["handlers"])

            job_resp = client.submit_job("echo", {"message": "hello from a56"}, job_id="job-1")
            self.assertTrue(job_resp["ok"])
            self.assertEqual(job_resp["job"]["result"]["echo"], "hello from a56")

            fetched = client.get_job("job-1")
            self.assertEqual(fetched["job"]["status"], "completed")

            digest = hashlib.sha256(b"checkpoint-bytes").hexdigest()
            cp_resp = client.sync_checkpoint("step-100", digest, size_bytes=16)
            self.assertTrue(cp_resp["ok"])
            listed = client.list_checkpoints()
            self.assertEqual(listed["checkpoints"]["step-100"]["sha256"], digest)

            # Disallowed handler must fail cleanly (403)
            with self.assertRaises(CrossDeviceError):
                client.submit_job("shell_exec", {"cmd": "whoami"})

            # Unauthenticated request rejected (401)
            req = urllib.request.Request(
                f"{srv.base_url}/jobs/job-1",
                headers={"X-ExyNova-Pairing": "bad", "X-ExyNova-Signature": "bad"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, 401)


if __name__ == "__main__":
    unittest.main()
