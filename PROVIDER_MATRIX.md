# ExyNova — Provider Matrix (SSOT)

Aktualisiert am `2026-12-01` mit **realen Live-`/models`-Abfragen** (über `python apps/cli/exynova_cli.py providers fetch <id>` bzw. DPAPI `CredentialStore`). Kein Header-Spoofing, keine gefälschten Endpunkte.

| Provider ID | Basis-URL / Transport | Protokoll | Authentifizierung | Live-Abruf (`2026-12-01`, Host) | Status |
|---|---|---|---|---|---|
| **`omniroute`** | `http://127.0.0.1:20128/v1` | `openai_chat` | Optional / Bearer (`OMNIROUTE_API_KEY`) | Port `20128` erreichbar (`HTTP 503 catalog_build_timeout` gemeldet) | `PARTIALLY_VERIFIED` |
| **`antigravity-cli`** | Offizielles `agy.exe` (`1.5.12`) Subprocess | `antigravity_cli` (`agy models` / `--print`) | Google OAuth über offizielles `agy` CLI | **`ok=True` — `20` Live-Modelle** | `VERIFIED` (Katalog) / Chat `NOT_TESTED` |
| **`openrouter`** | `https://openrouter.ai/api/v1` | `openai_chat` | Bearer (`OPENROUTER_API_KEY`) + **OAuth PKCE `S256`** | **`ok=True` — `469` Live-Modelle** | `VERIFIED` (Katalog) / Chat `NOT_TESTED` |
| **`kilo`** | `https://ai-gateway.kilo.ai/api/v1` (`?isFree=true`) | `openai_chat` | Optional für Katalog / Bearer (`KILO_API_KEY`) | **`ok=True` — `461` Live-Modelle** (inkl. `kilo-auto/free`) | `VERIFIED` (Katalog) / Chat `NOT_TESTED` |
| **`groq`** | `https://api.groq.com/openai/v1` | `openai_chat` | Bearer (`GROQ_API_KEY`) | Server erreichbar, erfordert Key (`HTTP 401 Invalid API Key`) | `PARTIALLY_VERIFIED` (Auth benötigt) |
| **`nvidia-nim`** | `https://integrate.api.nvidia.com/v1` | `openai_chat` | Bearer (`NVIDIA_API_KEY`), `rpm_limit=40` | **`ok=True` — `30` Live-Modelle** | `VERIFIED` (Katalog) / Chat `NOT_TESTED` |
| **`orcarouter`** | `https://api.orcarouter.ai/v1` | `openai_chat` | Bearer (`ORCAROUTER_API_KEY`) | **`ok=True` — `214` Live-Modelle** | `VERIFIED` (Katalog) / Chat `NOT_TESTED` |
| **`bazaarlink`** | `https://bazaarlink.ai/api/v1` | `openai_chat` | Bearer (`BAZAARLINK_API_KEY`) | **`ok=True` — `139` Live-Modelle** | `VERIFIED` (Katalog) / Chat `NOT_TESTED` |
| **`llm7`** | `https://api.llm7.io/v1` | `openai_chat` | Optional / Bearer (`LLM7_API_KEY`) | **`ok=True` — `87` Live-Modelle** | `VERIFIED` (Katalog) / Chat `NOT_TESTED` |
| **`bynara`** | `https://router.bynara.id/v1` | `openai_chat` | Bearer (`BYNARA_API_KEY`) | **`ok=True` — `47` Live-Modelle** | `VERIFIED` (Katalog) / Chat `NOT_TESTED` |
| **`bluesminds`** | `https://api.bluesminds.com/v1` | `openai_chat` | Bearer (`BLUESMINDS_API_KEY`) | Server erreichbar, erfordert Key (`HTTP 401 Invalid token`) | `PARTIALLY_VERIFIED` (Auth benötigt) |
| **`agentrouter`** | `https://agentrouter.org/v1` | `openai_chat` | Bearer (`AGENTROUTER_API_KEY`), **kein Header-Spoofing** | Server blockiert Nicht-Claude-HTTP-Clients (`401` ehrlich klassifiziert) | `BLOCKED` (Policy-Restriktion) |
| **`gemini-api`** | `https://generativelanguage.googleapis.com/v1beta` | `gemini_generate_content` | `x-goog-api-key` (`GEMINI_API_KEY`) | Adapter & `functionDeclarations` via Loopback-Suite geprüft (`NOT_TESTED` live ohne Key) | `PARTIALLY_VERIFIED` (Adapter bereit) |
| **`huggingface`** | `https://router.huggingface.co/v1` | `openai_chat` | Bearer (`HF_TOKEN`) | **`ok=True` — `98` Live-Modelle** | `VERIFIED` (Katalog) / Chat `NOT_TESTED` |
| **`custom-http`** | Nutzerdefinierter lokaler/HTTPS-Endpunkt | `openai_chat` | Optional / `CUSTOM_HTTP_API_KEY` | Loopback-SSE- & Tool-Calling-Suite `PASS` | `PARTIALLY_VERIFIED` (Loopback getestet) |
| **`exynova-native`** | Lokal offline (`build-host/Release/exynova_cli.exe`) | `exynova_native` | Keine (`local_offline`) | **`ok=True` — `6` `.exyllm`-Modelle**, echter Live-Lauf `stories15m_q4_0` `PASS` | `VERIFIED` (Lokal Chat/Gen) |

## Schlüsselspeicherung & PKCE
- Schlüssel werden unter Windows über **`CredentialStore`** (`providers/auth/credential_store.py`) mittels **`CryptProtectData` (Windows DPAPI)** in `.exynova/secrets.dpapi.json` verschlüsselt (git-ignoriert) oder über Umgebungsvariablen geladen.
- OpenRouter OAuth **PKCE (`S256`)** wird direkt über `python apps/cli/exynova_cli.py providers openrouter-pkce` unterstützt.
