# ExyNova Compute SDK

![ExyNova हीरो बैनर](../../assets/branding/exynova_hero_banner.png)

[English](../../README.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [简体中文](README.zh-CN.md) · **हिन्दी**

**मॉडल कम्पाइलर (`exynova-compile`: HF/GGUF, जिसमें Q4_K_M और विभाजित 7B शार्ड्स शामिल हैं → एक `.exyllm v4` फ़ाइल), मल्टी-क्वांट LLM इंजन (`Q4_0`/`Q8_0`/`FP16`, Qwen2.5-0.5B/1.5B/3B/7B के साथ सत्यापित), Samsung ENN NPU इमेज स्टूडियो और सिस्टर `.nnc` ज़ू (`5/5` लाइव), NPU+GPU हाइब्रिड चैट, Flappy Bird 4-मोड AI और Samsung Exynos 1580 (`S5E8855` / Galaxy A56 5G) के लिए Android Lab v3**

> *कंप्यूट क्षमता को अनुमानों से नहीं, इंजीनियरिंग से अनलॉक करें।*

[![Host CTest](https://img.shields.io/badge/Host_CTest-7%2F7_Passed-10B981?style=flat-square)](#quickstart)
[![Model Compiler](https://img.shields.io/badge/exynova--compile-1_File_.exyllm_v4-8B5CF6?style=flat-square)](../../docs/COMPILER.md)
[![Vulkan 1.3](https://img.shields.io/badge/Xclipse_540-15%2F15_Kernels_2D_Vocab-00E5FF?style=flat-square)](#verified-hardware-status-galaxy-a56-5g--sm-a566b)
[![ENN NPU](https://img.shields.io/badge/Samsung_ENN_2.3.30-5%2F5_Sister_NNC_Live-D97757?style=flat-square)](#verified-hardware-status-galaxy-a56-5g--sm-a566b)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)](../../LICENSE)

---

## स्टैंडअलोन सार्वजनिक कर्नेल और गेम SDK (`exynova-kernels`)

आपके अपने Android ऐप्स और गेम्स (Unity, Unreal, Godot, NativeActivity — जिसमें
**Flappy Bird AI बेंचमार्क** भी शामिल है) के लिए छोटा, फ़ोर्क-योग्य **Kernel और NDK SDK**
यहाँ उपलब्ध है:

👉 **`https://github.com/mertgoevse-wq/exynova-kernels`** *(Apache-2.0, host + Android ARM64 `libexynova_kernels.so` / `.a`)*

👉 **नए हैं?** हर तकनीकी शब्द (`shader`, `SPIR-V`, क्वांटाइज़ेशन
`Q4_0/Q8_0/FP16`, `ELLM loader`, `KV cache`, `NPU vs GPU`, `.nnc`) को रोज़मर्रा के
उदाहरणों के साथ सरल भाषा में
[शब्दावली (आसान भाषा में समझाया गया)](../../docs/GLOSSAR_EINFACH_ERKLAERT.md) में
समझाया गया है। Galaxy A55/Rose सिस्टर मॉडल्स के बारे में विवरण
[SISTER_MODELS_AND_NPU_PORTING.md](../../docs/SISTER_MODELS_AND_NPU_PORTING.md) में है।

---

## लाइव बेंचमार्क और आरेख (Samsung Galaxy A56 5G / `SM-A566B`)

नीचे दी गई हर संख्या [`benchmarks/ssot_metrics.json`](../../benchmarks/ssot_metrics.json)
और `local_artifacts/evidence/` के अंतर्गत उसकी JSON साक्ष्य फ़ाइलों से उत्पन्न होती है।
तालिकाओं की जाँच `python tools/sync_benchmark_docs.py --check` से होती है; कोई भी
विचलित तालिका उस जाँच को विफल कर देती है।

### 1. Flappy AI (4 मोड) और Neon Swarm (`128x AI`) की लाइव तुलना
![Galaxy A56 पर Flappy AI और Neon Swarm](../../docs/assets/flappy_ai_4modes_a56.svg)

<!-- ssot:games:begin -->
| Mode | Executed hardware | Run | Avg time / frame | Rate | NPU | Vulkan GPU |
|---|---|---|---:|---:|---:|---:|
| Flappy NPU | Samsung ENN 2.3.30 (/dev/vertex10, spatially) | isolated per-frame UI telemetry (older build) | 6.90 ms | 145 Hz | 6.60 ms | 0.00 ms |
| Flappy NPU+GPU | ENN .nnc -> Vulkan 64-agent MLP | isolated per-frame UI telemetry (older build) | 8.92 ms | 112 Hz | 6.34 ms | 0.027 ms |
| Flappy GPU | Xclipse 540 Vulkan Conv2D + 64-agent MLP | isolated per-frame UI telemetry (older build) | 0.710 ms | 1406 Hz | 0.00 ms | 0.038 ms |
| Flappy GPU+NPU | Vulkan MLP -> ENN .nnc hazard check | isolated per-frame UI telemetry (older build) | 8.34 ms | 120 Hz | 5.97 ms | 0.028 ms |
| Swarm GPU (128x MLP) | Vulkan 128-agent MLP (128x8 -> 16 -> 2) | isolated per-frame UI telemetry (older build) | 0.630 ms | 1589 Hz | 0.00 ms | 0.028 ms |
| Swarm GPU+NPU (128x+Scan) | Vulkan 128-agent MLP + ENN hazard scan | isolated per-frame UI telemetry (older build) | 8.49 ms | 118 Hz | 5.96 ms | 0.031 ms |
| Flappy NPU | Samsung ENN 2.3.30 (/dev/vertex10, spatially) | 25-frame in-app benchmark (current APK) | 7.13 ms | 140 Hz | — | — |
| Flappy NPU+GPU | ENN .nnc -> Vulkan 64-agent MLP | 25-frame in-app benchmark (current APK) | 9.47 ms | 106 Hz | — | — |
| Flappy GPU | Xclipse 540 Vulkan Conv2D + 64-agent MLP | 25-frame in-app benchmark (current APK) | 2.23 ms | 449 Hz | — | — |
| Flappy GPU+NPU | Vulkan MLP -> ENN .nnc hazard check | 25-frame in-app benchmark (current APK) | 9.50 ms | 105 Hz | — | — |
| Swarm GPU (128x MLP) | Vulkan 128-agent MLP (128x8 -> 16 -> 2) | 25-frame in-app benchmark (current APK) | 1.97 ms | 507 Hz | — | — |
| Swarm GPU+NPU (128x+Scan) | Vulkan 128-agent MLP + ENN hazard scan | 25-frame in-app benchmark (current APK) | 9.42 ms | 106 Hz | — | — |
<!-- ssot:games:end -->

दोनों रन अलग-अलग परिस्थितियों में वास्तविक माप हैं; अंतर का कारण अलग नहीं
किया गया है। दूसरा GPU प्रयास (45 मिनट बिना आउटपुट, `VmRSS ≈ 0,9 GiB`)
और mmap CPU रन (42 मिनट, 4,95 GiB हीप के बजाय `VmRSS ≈ 1,38 GiB`)
`local_artifacts/evidence/*.telemetry.json` में टेलीमेट्री के रूप में दर्ज
हैं और **पूर्ण** रन नहीं हैं।

### 2. क्वांटाइज़ेशन तुलना (`FP32` vs `FP16` vs `Q8_0` vs `Q4_0`, `512×512` MatVec)
![Galaxy A56 पर क्वांटाइज़ेशन लेटेंसी](../../docs/assets/quantization_speedup_a56.svg)

### 3. असली HuggingFace LLM (`Qwen2.5-1.5B`, `Qwen2.5-0.5B`, `TinyStories-15M`) + गतिशील NPU प्रमाण
![Galaxy A56 टेलीमेट्री स्नैपशॉट](../../docs/assets/llm_inference_a56.svg)

* **Vulkan compute + बैच्ड MatVec अनुकूलन (`SM-A566B` पर `15/15` `test_vulkan_compute`):**
  1. **बैच्ड QKV और Gate+Up (`matvec_q4_0_batch` / `matvec_q8_0_batch`) + `1408 MiB` VRAM कैश:** प्रत्येक लेयर के `Q/K/V` (`3×`) और `Gate/Up` (`2×`) को एक ही Vulkan submit में फ़्यूज़ करता है और `Qwen2.5-1.5B` की सभी 28 लेयरों तथा output head को पूरी तरह VRAM कैश में रखता है (कोई निरंतर `memcpy` लूप नहीं)।
  2. **2D Vulkan workgroup dispatch (`M > 65535`):** `Qwen2.5` जैसी वोकैबुलरी (`151,936 > 65535`) सभी 151,936 logits (incl. `<|im_end|>`) की गणना `9.5e-7` शुद्धता तक करती है; साथ में word-boundary BPE (`tok_style=2`), स्ट्रीमिंग, KV prefix reuse और `.exyllm v3` (`qkv_bias` + `FP16` embedding + `Q8_0 lm_head`)।
* **`Qwen2.5-1.5B-Instruct Q4_0`** (`1.48 GB`, `28` लेयर, v3): **`2.85 tok/s`** ChatGPT Android ऐप में **NPU+GPU हाइब्रिड Vision-Chat** के साथ लाइव (`2.61 tok/s` CLI)।
* **`Qwen2.5-0.5B-Instruct Q8_0`** (v3, `789.79 MiB`, `24` लेयर): **`5.71 tok/s`** CLI।
* **`SmolLM2-135M Q4_0`** (`188.29 MiB`): **`6.52 tok/s`** | **`TinyStories-15M Q4_0`** (`44.22 MiB`): **`28.43 tok/s`**।

### 4. कम्पाइलर v4: असली Q4_K_M → एक फ़ाइल, A56 पर GPU/CPU

v4 कम्पाइलर **Q4_K, Q6_K और Q5_0** को बाइट-सटीक रूप से पढ़ता है (`gguf.quants.dequantize`
के विरुद्ध सत्यापित, `max_abs_err=0.0`) और इसलिए स्टॉक Q4_K_M GGUF को बिना
री-एक्सपोर्ट के कम्पाइल करता है। पहले वाला Qwen ट्रांसपोज़ (GGUF मैट्रिसेस पर एक
अतिरिक्त `.T`) ठीक हो चुका है और एक नॉन-स्क्वेयर रिग्रेशन टेस्ट से सुरक्षित है।
कम्पाइलर विभाजित GGUF शार्ड परिवारों (`-00001-of-00002.gguf`) को पहचानता है,
हर sibling की आवश्यकता रखता है, उन्हें टेंसर-दर-टेंसर मर्ज करता है और हर शार्ड का
फ़िंगरप्रिंट लेता है, इसलिए बदला गया दूसरा शार्ड source fingerprint बदल देता है।

<!-- ssot:runtime32:begin -->
| Model | File | A56 GPU (32 tokens) | A56 CPU (32 tokens) | GPU/CPU | Host CPU |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 621.46 MiB | **6.36 tok/s** | 1.83 tok/s | **3.5×** | — |
| Qwen2.5-1.5B | 1.44 GiB | **2.70 tok/s** | 0.76 tok/s | **3.6×** | — |
| Qwen2.5-3B | 2.52 GiB | **1.67 tok/s** | 0.35 tok/s | **4.8×** | — |
<!-- ssot:runtime32:end -->

> यह तालिका [`benchmarks/ssot_metrics.json`](../../benchmarks/ssot_metrics.json) से उत्पन्न होती है
> (`python tools/sync_benchmark_docs.py --check`)। SmolLM2-135M submit-bound है:
> A56 GPU पर 6.0–7.1 tok/s बनाम A56 CPU पर 7.52 tok/s; वे रेंजेस किसी JSON
> साक्ष्य फ़ाइल से समर्थित नहीं हैं और इसलिए SSOT तालिका का हिस्सा नहीं हैं।
> 7B के अब 4 और 8 tokens के सत्यापित GPU रन हैं; इस 32-token तालिका में अभी 7B
> की पंक्ति नहीं है। 4-token तालिका [`BENCHMARKS.md`](../../BENCHMARKS.md) §3.1 में है।

सभी Qwen आउटपुट सुसंगत हैं ("Paris, and the capital of France is also called…"
और "Paris. The capital of Spain is Madrid…")। 0.5B/1.5B/3B को HF/llama.cpp
रेफ़रेंस पाथ के विरुद्ध जाँचा गया; 7B A56 GPU पर सुसंगत है, लेकिन **पूरी तरह**
रेफ़रेंस-जाँचा नहीं गया। हर Qwen आकार के लिए GPU लाभ सकारात्मक है, लेकिन थर्मल
रूप से प्रभावित है, जबकि SmolLM2-135M को ईमानदारी से submit-bound बताया गया है।
तालिका नवीनतम 32-token रनों का उपयोग करती है; पहले के माप 0.5B
4.65–5.10/2.12–2.14 (GPU/CPU), 1.5B 3.25–3.49/0.70 और 3B 0.84 ठंडा/1.65
गर्म/0.35 थे। थर्मल स्थिति और रन समय मानों को प्रभावित करते हैं;
`local_artifacts/evidence/` के अंतर्गत संग्रहीत JSON लॉग सत्य हैं। **7B** को दो GGUF
शार्ड्स से मर्ज किया गया और होस्ट (0.14 tok/s, 5.66 GB RSS), A56 CPU (0.07 tok/s,
4.95 GB RSS) तथा **A56 GPU** पर चलाया गया: 4/8 tokens, 0,24–0,28 tok/s, Peak-RSS
1568–1647 MB, Q8 KV कैश और `--mmap-advice sequential`. पहले के फेल होने (exit 255;
45 मिनट बिना आउटपुट) साक्ष्य के रूप में दर्ज रहेंगे; दूसरे का कारण `MADV_RANDOM`
था, RAM की कमी नहीं।

ऊपर दिए गए `SHA-256` मान अंतिम 32-बाइट digest से पहले के सभी बाइट्स पर
**content digests** हैं। असली फ़ाइल हैश `exynova_compile.py inspect` द्वारा
`file sha256` के रूप में प्रिंट होता है (उदा. 1.5B `e5eece2e…`), ताकि डाउनलोड की गई
फ़ाइल पर `sha256sum` सत्यापन-योग्य हो।

### 5. NPU: इमेज मॉडल लाइव, LLM lowering अवरुद्ध

APK संदर्भ (`untrusted_app`) में ENN 2.3.30 सफलतापूर्वक initialize होता है; ऐप
`SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` चलाता है और पुराने UI रन में
**NPU 12.2 ms (CPU की तुलना में 0.8×)** रिपोर्ट करता है; वर्तमान
`live_report.json` **6.46–7.44 ms NPU बनाम 6.48–7.60 ms CPU** मापता है।
`adb shell` में ENN SELinux/Binder द्वारा अवरुद्ध है (`ENN_RET_FAILED(1)`), जो NPU के
विरुद्ध साक्ष्य **नहीं** है। Samsung Exynos AI LiteCore 1.2 कम्पाइल लक्ष्य के रूप में
केवल E9955/E9965 का समर्थन करता है, S5E8855 का नहीं; बंद NCP v26 जनरेटर कस्टम LLM के
लिए अवरोधक बना हुआ है। पैकेज किया गया NPU सेगमेंट टूलचेन सार्वजनिक है:
`https://github.com/mertgoevse-wq/exynova-npu`।
* **Samsung Sister/Rose `.nnc` NPU ज़ू (`5/5` + कस्टम `ENNC v211` लाइव निष्पादित):**
  * `/dev/vertex10` पर केवल मूल `Santa` मॉडल (`aifrc.nnc`, `14.11 ms`) ही नहीं चलते, बल्कि सिग्नेचर-मुक्त Galaxy A55 (`ex8845`: `SRIB_HumanSeg` `6.34–6.46 ms`, `SRIB_SID` `[1,3,832,832]` `56.38 ms`) और `Rose` Midas मॉडल (`aiUPSCALER 2X` `182.96 ms`, `aiDEBLUR V140` `140.22 ms`) भी चलते हैं, साथ ही हमारा खुद उत्पन्न `valid_add_cpu_hw1.nnc` (`2.79 ms` open, `0.387 ms` exec, `ENN_RET_SUCCESS`)।

---

## सिस्टम आर्किटेक्चर

```mermaid
flowchart LR
    subgraph Lab["ExyNova Lab v3 (4-tab Android APK + Windows Desktop)"]
        UI["Chat (NPU+GPU Hybrid Vision-Chat & Qwen2.5-1.5B) · Image & NPU Studio (before/after)\nGames (Flappy AI 4 modes + Neon Swarm 128x) · System (5/5 Sister/Rose .nnc probe)"]
    end

    subgraph Core["Compiler, Multi-Quant LLM & SDK (C++17 / C11 / JNI)"]
        CMP["exynova-compile: HF/GGUF → IR → plan → one .exyllm v4 (SHA-256, NPU payloads)"]
        IR["ExyNova IR v1 + partitioner + .exyn (CRC32)"]
        LLM["LlmEngine v3/v4 (Q4_0 / Q8_0 / FP16, word BPE .tok or embedded ETOK, GQA KV cache)"]
        CONV["NNC translator & inspector (TFL3 → ENNC v211 + Sister/Rose .nnc zoo)"]
        GAME["exynova_game_ai.h + examples/flappy_bird_ai/"]
    end

    subgraph Hardware["Galaxy A56 5G hardware backends"]
        CPU["cpu_ref (ARMv9-A / host x64)"]
        GPU["gpu_vulkan (Xclipse 540 · 15/15 kernels · 2D vocab dispatch)"]
        NPU["npu_enn (ENN 2.3.30 /dev/vertex10 · 5/5 Sister/Rose .nnc verified)"]
    end

    UI --> Core
    CMP --> LLM
    Core --> CPU
    Core --> GPU
    Core --> NPU
```

---

<a id="verified-hardware-status-galaxy-a56-5g--sm-a566b"></a>
## सत्यापित हार्डवेयर स्थिति (Galaxy A56 5G / `SM-A566B`)

| घटक | पाथ / आर्टिफ़ैक्ट | स्थिति | मापा गया हार्डवेयर प्रमाण |
|---|---|---|---|
| **Xclipse 540 GPU (Vulkan 1.3.304)** | `backends/vulkan/` (`12` shaders, `15` tests) | `Hardware verified` | **15/15** कर्नेल पास (incl. **`MatVec Q4_0 & Q8_0 Batch 3x 256x512` `max_abs_err=0.000e+00`, `63.98 µs`** और `Vocab 70000x64` `9.537e-07`); `1408 MiB` कैश; `Q4_0` CPU की तुलना में **6.39×** तेज़ (`37.66 µs`) |
| **Multi-LLM ChatML (`LlmEngine v3`)** | `runtime/src/llm_engine.cpp`, `tools/download_hf_llm.py` | `Hardware verified` | **`Qwen2.5-1.5B Q4_0` `2.85 tok/s`** **NPU+GPU हाइब्रिड चैट** में (`2.61 tok/s` CLI), **`Qwen2.5-0.5B Q8_0` `5.71 tok/s`**, `SmolLM2-135M` `6.52 tok/s`, `TinyStories-15M` **`28.43 tok/s`** (+ स्ट्रीमिंग, cancel और KV prefix reuse) |
| **Samsung ENN NPU और Sister `.nnc` ज़ू** | `backends/npu_enn/`, `tools/nnc_sister_zoo.py` | `Hardware verified` | **5/5** `ex8845` (A55), `Rose` और `Santa` `.nnc` मॉडल `/dev/vertex10` पर लाइव चलते हैं (`HumanSeg 6.34–6.46 ms`, `SID 56.38 ms`, `aiUPSCALER 182.96 ms`, `aiDEBLUR 140.22 ms`, `aifrc 14.11 ms`) + `valid_add_cpu_hw1.nnc` `0.387 ms` (`ENN_RET_SUCCESS`) |
| **Flappy AI और Neon Swarm (`128x AI`)** | `FlappyBirdView.java`, `NeonSwarmView.java` | `Hardware verified` | Flappy `GPU` `0.71 ms` (`1406 Hz`) / `NPU` `6.90 ms` (`145 Hz`); Neon Swarm `128x` `0.63 ms` (`1589 Hz` GPU) / `8.49 ms` (`GPU+NPU`) |
| **ExyNova Lab (ChatGPT UI + Desktop)** | `android/`, `windows/exynova_desktop.py` | `Hardware verified` / `Host tested` | ChatGPT मोबाइल लेआउट (साइडबार ड्रॉअर, चैट इतिहास, लाइव स्ट्रीमिंग + स्टॉप बटन, इन-ऐप डाउनलोडर, फ़ोटो विज़न) `SM-A566B` पर स्क्रीनशॉट के साथ लाइव सत्यापित |
| **होस्ट टेस्ट सूट (`ctest`)** | `CMakeLists.txt` | `Host tested` | **7/7** टेस्ट सूट पास + डेस्कटॉप सेल्फ-टेस्ट (`PASS`, `63.98 tok/s` TinyStories-15M होस्ट CPU पर) |

---

<a id="quickstart"></a>
## त्वरित शुरुआत (Windows 11 + Galaxy A56)

```powershell
# 1. Host build & run all 7 CTest suites
cmake -S . -B build-host -G "Visual Studio 17 2022" -A x64 -DEXYNOVA_BUILD_HOST_TOOLS=ON -DEXYNOVA_BUILD_ANDROID=OFF
cmake --build build-host --config Release -j 4
ctest --test-dir build-host -C Release --output-on-failure

# 2. Windows Desktop Workstation (with real Qwen2.5 .exyllm host chat!)
python windows/exynova_desktop.py

# 3. Download a HuggingFace LLM & convert it to Q4_0 / Q8_0 (incl. coder & safety presets)
python tools/download_hf_llm.py --preset qwen2.5-0.5b --quant q8_0 --out-dir local_artifacts/models

# 4. Build the Android APK & install it automatically once the Galaxy A56 is connected
.\scripts\build_android_apk.ps1
.\scripts\install_when_connected.ps1

# 5. Benchmark tables: single source of truth + docs check
python tools/sync_benchmark_docs.py --check
```

---

**टैग:** `#Exynos1580` `#GalaxyA56` `#Xclipse540` `#NPU` `#VulkanCompute` `#OnDeviceAI` `#LocalLLM` `#FlappyBirdAI` `#AndroidNDK` `#SamsungENN` `#Quantization` `#Q4_0` `#GameDev` `#RDNA` `#OpenSource`
