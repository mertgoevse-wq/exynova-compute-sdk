"""HTTP self-test for the ExyNova desktop server.

Kept out of the desktop composition root: the self-test boots the real handler on
an ephemeral loopback port, exercises every route and prints one honest JSON
summary. It is not part of the server and must not run on a normal start.
"""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from windows.exynova_desktop import DESKTOP_CSRF_TOKEN, ExyNovaRequestHandler


def run_self_test() -> int:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), ExyNovaRequestHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 0. GET / serves the static UI with the per-run CSRF token substituted
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            assert r.status == 200
            ui = r.read().decode("utf-8")
            assert "__EXYNOVA_CSRF_TOKEN__" not in ui
            assert DESKTOP_CSRF_TOKEN in ui

        # 0b. GET /api/health is a cheap liveness probe for scripts
        with urllib.request.urlopen(f"{base}/api/health", timeout=5) as r:
            assert r.status == 200
            health = json.loads(r.read().decode("utf-8"))
            assert health["ok"] is True and health["version"] == "2.1.0"

        # 1. GET /api/status
        with urllib.request.urlopen(f"{base}/api/status", timeout=5) as r:
            assert r.status == 200
            st = json.loads(r.read().decode("utf-8"))
            assert st["ok"] is True

        # 2. GET /api/skills
        with urllib.request.urlopen(f"{base}/api/skills", timeout=5) as r:
            assert r.status == 200
            sk = json.loads(r.read().decode("utf-8"))
            assert sk["ok"] is True
            assert len(sk["skills"]) >= 5

        # 3. POST /api/convert-nnc -> generates local_artifacts/selftest_converted.nnc
        test_nnc = "local_artifacts/selftest_converted.nnc"
        req = urllib.request.Request(
            f"{base}/api/convert-nnc",
            data=json.dumps({"output_path": test_nnc, "generate_test": True}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-ExyNova-Token": DESKTOP_CSRF_TOKEN},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            assert r.status == 200
            conv = json.loads(r.read().decode("utf-8"))
            assert conv["ok"] is True
            assert conv["output_magic"] == "ENNC"
            assert Path(conv["output_path"]).is_file()

        # 4. POST /api/inspect-nnc
        req2 = urllib.request.Request(
            f"{base}/api/inspect-nnc",
            data=json.dumps({"path": test_nnc}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-ExyNova-Token": DESKTOP_CSRF_TOKEN},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=5) as r:
            assert r.status == 200
            insp = json.loads(r.read().decode("utf-8"))
            assert insp["ok"] is True
            assert insp["magic"] == "ENNC"

        # 5. POST /api/chat (local telemetry + optional real .exyllm CPU run)
        req3 = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps({"prompt": "Status?", "persona": "codex", "mode": "local"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-ExyNova-Token": DESKTOP_CSRF_TOKEN},
            method="POST",
        )
        with urllib.request.urlopen(req3, timeout=5) as r:
            assert r.status == 200
            chat_local = json.loads(r.read().decode("utf-8"))
            assert chat_local["ok"] is True

        # 5b. Live A56 telemetry must answer honestly even with no device attached.
        with urllib.request.urlopen(f"{base}/api/telemetry", timeout=20) as r:
            assert r.status == 200
            telemetry = json.loads(r.read().decode("utf-8"))
            assert isinstance(telemetry.get("ok"), bool)
            assert isinstance(telemetry.get("available"), bool)

        exy_reply_meta = "skipped"
        if st.get("has_cli") and st.get("exyllm_models"):
            tiny = [m for m in st["exyllm_models"] if "stories15m" in m["name"]] or [st["exyllm_models"][0]]
            req4 = urllib.request.Request(
                f"{base}/api/chat",
                data=json.dumps({
                    "prompt": "Once upon a time",
                    "persona": "codex",
                    "mode": "exyllm",
                    "model_path": tiny[0]["path"],
                    "max_tokens": 12,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-ExyNova-Token": DESKTOP_CSRF_TOKEN},
                method="POST",
            )
            with urllib.request.urlopen(req4, timeout=45) as r:
                assert r.status == 200
                chat_exy = json.loads(r.read().decode("utf-8"))
                assert chat_exy["ok"] is True and chat_exy.get("reply")
                exy_reply_meta = chat_exy.get("meta", "ok")

        print(
            json.dumps(
                {
                    "self_test": "PASS",
                    "port": port,
                    "health": health,
                    "device_telemetry": telemetry.get("model") or telemetry.get("error", "unavailable"),
                    "skills_loaded": len(sk["skills"]),
                    "converted_nnc": conv["output_path"],
                    "output_magic": insp["magic"],
                    "local_exyllm_chat": exy_reply_meta,
                },
                indent=2,
            )
        )
        return 0
    finally:
        srv.shutdown()
        srv.server_close()
