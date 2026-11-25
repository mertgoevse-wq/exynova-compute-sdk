# Exynos-SoC-Familienmatrix (NPU / ENN / Compiler-Kompatibilität)

**Stand:** 2026-11-25  
**Legende (Evidenzniveau):**
- `bestätigt`: Direkt durch Hardware-Artefakte auf dem Zielgerät oder eindeutige Hersteller-Quellen (`third_party/litert`, `third_party/executorch`, `third_party/a55-kernel`, gepullte `.nnc`/`.so`-Dateien) belegt.
- `wahrscheinlich`: Durch verwandte SoC-Generation, Namenskonventionen oder partielle Binär-Indizien stark gestützt, aber noch nicht direkt auf Hardware verifiziert.
- `hypothetisch`: Abgeleitete Annahme ohne direkte Binär- oder Quellcode-Bestätigung im Repository.
- `widerlegt`: Durch direkte Messungen oder Quellen widerlegt.

---

## 1. Übersicht der Exynos-SoCs

| Merkmal | Exynos 1380 | Exynos 1480 (A55) | Exynos 1580 (A56 & Tab S10 FE) | Exynos 1680 | Exynos 2200 | Exynos 2400 | Exynos 2500 | Exynos 2600 |
|---|---|---|---|---|---|---|---|---|
| **SoC-Codename** | `S5E8835` (`hypothetisch`) | `S5E8845` (`bestätigt`, `a55-kernel`) | `S5E8855` / `erd8855` (`bestätigt`, A56 `getprop`) | `S5E8865` (`hypothetisch`) | `S5E9925` (`hypothetisch`) | `S5E9945` (`bestätigt`, `a55-kernel` `npu-preset.h`) | `S5E9955` (`bestätigt`, LiteRT/ExecuTorch) | `S5E9965` (`bestätigt`, LiteRT/ExecuTorch) |
| **Beispielgeräte** | Galaxy A54 (`hypothetisch`) | Galaxy A55 (`bestätigt`, `a55-kernel`) | Galaxy A56 5G `SM-A566B` (`bestätigt`), Galaxy Tab S10 FE (`wahrscheinlich`) | Galaxy A57 (`hypothetisch`) | Galaxy S22 EU (`hypothetisch`) | Galaxy S24 EU (`hypothetisch`) | Galaxy Z Flip7 / S25-Variante (`hypothetisch`) | Galaxy S26-Generation (`hypothetisch`) |
| **GPU** | Mali-G68 MP5 (`hypothetisch`) | Xclipse 530 (`hypothetisch`) | Xclipse 540, Vulkan 1.3.304 (`bestätigt`, A56) | Xclipse 550 (`hypothetisch`) | Xclipse 920 (`hypothetisch`) | Xclipse 940 (`hypothetisch`) | Xclipse 950 (`hypothetisch`) | Xclipse 960 (`hypothetisch`) |
| **NPU-Core-Topologie** | Dual-Core / ältere Generation (`hypothetisch`) | 1× `gnpu0` + `dnc` + `sdma` (`bestätigt`, `s5e8845-npu.dtsi`) | `npu` + `dnc` (`devfreq_npu`, `devfreq_dnc`, `bestätigt`; 1 Core `wahrscheinlich`) | 1–2× GNPU + DNC (`hypothetisch`) | Dual-Core NPU (`hypothetisch`) | Multi-Core NPU (`CL3`-Support in `npu-preset.h`, `wahrscheinlich`) | NPU + DSP (`bestätigt`, ExecuTorch README) | NPU + DSP (`bestätigt`, ExecuTorch README) |
| **NPU/DNC-Takt (belegt)** | unklar (`hypothetisch`) | via `s5e8845-npu.dtsi` (`bestätigt`) | NPU `1066 MHz`, DNC `800 MHz`, DSP `1066 MHz`, LLC `2048 KB` (`bestätigt`, `custom_mode_config.json`) | unbekannt (`hypothetisch`) | unbekannt (`hypothetisch`) | unbekannt (`hypothetisch`) | unbekannt (`hypothetisch`) | unbekannt (`hypothetisch`) |
| **ENN-Runtime-Version** | ENN v2.x (`hypothetisch`) | ENN v2.x (`wahrscheinlich`) | `ENN_VERSION_2.3.30`, `IEnnInterfaceAidl/default` (`bestätigt`, A56) | ENN v2.3+ (`wahrscheinlich`) | ENN v1.x / v2.x (`hypothetisch`) | ENN v2.x (`wahrscheinlich`) | ENN (`libenn_public_api_cpp.so`, `bestätigt`) | ENN (`libenn_public_api_cpp.so`, `bestätigt`) |
| **NNC / Compiler-Target** | ältere NNC/NCP (`hypothetisch`) | `ex8845` / `SOC_TYPE=Quadra`, `--soc-type Rose`, `NCP v26` (`bestätigt` über `SRIB_HumanSegVideoLite...ex8845_enn225k.nnc`) | `SOC_TYPE=Quadra`, `--soc-type Rose`, `NCP v26`, `HW_CFU=true` (`bestätigt`, alle 3 A56-`.nnc`) | `Quadra` oder Nachfolger (`hypothetisch`) | ältere NPUC (`hypothetisch`) | `NCP v27` (`wahrscheinlich`, in `a55-kernel` `ncp_header_v27.h`) | `E9955` in LiteRT & ExecuTorch AiLiteCore (`bestätigt`) | `E9965` in LiteRT & ExecuTorch AiLiteCore (`bestätigt`) |
| **Öffentl. AOT-Compiler** | **Nein** (`widerlegt` in LiteRT/ExecuTorch) | **Nein** (`widerlegt` in LiteRT/ExecuTorch) | **Nein** (`widerlegt`: LiteRT/ExecuTorch unterstützen nur `E9955`/`E9965`) | **Nein** (`hypothetisch`) | **Nein** (`hypothetisch`) | **Nein** (`widerlegt` in LiteRT/ExecuTorch) | **Ja**, über Samsung Exynos AI LiteCore (`bestätigt`) | **Ja**, über Samsung Exynos AI LiteCore (`bestätigt`) |
| **NNAPI Vendor HAL** | unbekannt (`hypothetisch`) | unbekannt (`hypothetisch`) | **Nicht vorhanden** (`widerlegt`: kein `neuralnetworks`-Service auf A56) | wahrscheinlich entfernt (`hypothetisch`) | vorhanden (`hypothetisch`) | unbekannt (`hypothetisch`) | deprecated / durch LiteRT Dispatch ersetzt (`wahrscheinlich`) | deprecated / durch LiteRT Dispatch ersetzt (`wahrscheinlich`) |

---

## 2. Detaillierte Erkenntnisse zur Binär- & Compiler-Kompatibilität

### 2.1 Galaxy A56 (`S5E8855`) vs. Galaxy A55 (`S5E8845`)
- **NNC-Cross-Kompatibilität**: Auf dem Galaxy A56 liegt unter `/vendor/etc/portrait_data/` das Modell `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` [bestätigt]. Es trägt `ex8845` (Exynos 1480) im Namen, wurde mit `--soc-type Rose` und `SOC_TYPE=Quadra`, `NCP_VERSION=26` kompiliert und wird direkt auf dem A56 (`s5e8855`) ausgeliefert [bestätigt]. Dies belegt starke Binär- und Architecture-Verwandtschaft zwischen `S5E8845` und `S5E8855` (`Rose`/`Quadra`-NPU-Generation).
- **Tab S10 FE**: Teilt laut Samsung-Plattformlinie den Exynos 1580 (`S5E8855`) mit dem Galaxy A56 [wahrscheinlich]; ENN-Runtime- und `.nnc`-Kompatibilität sollten identisch sein (`wahrscheinlich`), sofern dieselbe `ENN_VERSION_2.3.x`-HAL-Generation installiert ist.

### 2.2 Exynos 1580 (`S5E8855`) vs. Exynos 2500/2600 (`E9955` / `E9965`)
- **Offizieller LiteRT / ExecuTorch SDK-Support**:
  - `third_party/litert/litert/vendors/samsung/soc_model.cc` listet **ausschließlich** `{"E9965", 9965}` und `{"E9955", 9955}` [bestätigt].
  - `third_party/executorch/backends/samsung/README.md` listet unter *Supported Chipset* **ausschließlich** `Exynos 2500 (E9955)` und `Exynos 2600 (E9965)` [bestätigt].
  - Die Behauptung, dass öffentliche LiteRT-/ExecuTorch-Tools direkt AOT-Modelle für Exynos 1580 (`S5E8855`) erzeugen können, ist damit **widerlegt** (`widerlegt`); für `S5E8855` ist bislang nur der Legacy-Weg (`nncontainer-gen` / `NPUC v2.x` mit `NCP v26`, intern bei Samsung) belegt [bestätigt].
- **Runtime-API-Unterschied (`libenn_public_api_cpp.so`)**:
  - LiteRT (`enn_manager.cc`) und ExecuTorch (`enn_api_implementation.cpp`) rufen `dlsym("EnnInitialize")` usw. (unmangled C-Symbole) auf `libenn_public_api_cpp.so` auf [bestätigt].
  - Auf dem Galaxy A56 (`ENN_VERSION_2.3.30`) exportiert `libenn_public_api_cpp.so` jedoch **nur mangled C++-Symbole** (`_ZN3enn3api13EnnInitializeEv` etc.), während die unmangled C-Symbole in `libenn_user.samsung_slsi.so` liegen [bestätigt]. `backends/npu_enn` muss daher entweder `_ZN3enn3api*` über `dlsym` auflösen (unter Beachtung der C++-Signatur-Reihenfolge) oder `libenn_user.samsung_slsi.so` nutzen.
- **Unbekannt / Zu testen**: Ob `AiLiteCore` (`graphgen`) für `E9955` erzeugte `.nnc`-Container ein kompatibles `ENNC`-FlatBuffer-Format nutzen oder auf dem `S5E8855` an `NCP_VERSION` / `SOC_TYPE`-Checks in `libenn_model.so` scheitern (`hypothetisch` — in [OPEN_QUESTIONS.md](file:///c:/Users/Win11%20Pro/Projects/ExyNova/research/OPEN_QUESTIONS.md) festgehalten).
