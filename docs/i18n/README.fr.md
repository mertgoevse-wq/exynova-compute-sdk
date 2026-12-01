# ExyNova Compute SDK

![Bannière ExyNova](../../assets/branding/exynova_hero_banner.png)

[English](../../README.md) · [Deutsch](README.de.md) · **Français** · [Español](README.es.md) · [简体中文](README.zh-CN.md) · [हिन्दी](README.hi.md)

**Compilateur de modèles (`exynova-compile` : HF/GGUF, y compris Q4_K_M et les shards 7B éclatés → un seul fichier `.exyllm v4`), moteur LLM multi-quantification (`Q4_0`/`Q8_0`/`FP16`, vérifié avec Qwen2.5-0.5B/1.5B/3B/7B), studio d'images Samsung ENN NPU & zoo `.nnc` Sister (`5/5` en direct), chat hybride NPU+GPU, IA Flappy Bird à 4 modes & Android Lab v3 pour Samsung Exynos 1580 (`S5E8855` / Galaxy A56 5G)**

> *Libérez le potentiel de calcul par l'ingénierie, pas par des suppositions.*

[![Host CTest](https://img.shields.io/badge/Host_CTest-7%2F7_Passed-10B981?style=flat-square)](#démarrage-rapide)
[![Model Compiler](https://img.shields.io/badge/exynova--compile-1_File_.exyllm_v4-8B5CF6?style=flat-square)](../../docs/COMPILER.md)
[![Vulkan 1.3](https://img.shields.io/badge/Xclipse_540-15%2F15_Kernels_2D_Vocab-00E5FF?style=flat-square)](#statut-matériel-vérifié-galaxy-a56-5g--sm-a566b)
[![ENN NPU](https://img.shields.io/badge/Samsung_ENN_2.3.30-5%2F5_Sister_NNC_Live-D97757?style=flat-square)](#statut-matériel-vérifié-galaxy-a56-5g--sm-a566b)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)](../../LICENSE)

---

## SDK public autonome pour kernels & jeux (`exynova-kernels`)

Le **SDK Kernel & NDK** léger et forkable pour vos propres applications et jeux
Android (Unity, Unreal, Godot, NativeActivity — y compris le **benchmark Flappy
Bird AI**) se trouve ici :

👉 **`https://github.com/mertgoevse-wq/exynova-kernels`** *(Apache-2.0, hôte + Android ARM64 `libexynova_kernels.so` / `.a`)*

👉 **Nouveau ici ?** Chaque terme technique (`shader`, `SPIR-V`, quantification
`Q4_0/Q8_0/FP16`, `chargeur ELLM`, `cache KV`, `NPU vs GPU`, `.nnc`) est expliqué
en langage simple avec des exemples du quotidien dans le
[glossaire (expliqué simplement)](../../docs/GLOSSAR_EINFACH_ERKLAERT.md). Les détails
sur les modèles sœurs Galaxy A55/Rose se trouvent dans
[SISTER_MODELS_AND_NPU_PORTING.md](../../docs/SISTER_MODELS_AND_NPU_PORTING.md).

---

## Benchmarks & diagrammes en direct (Samsung Galaxy A56 5G / `SM-A566B`)

Chaque chiffre ci-dessous est généré à partir de
[`benchmarks/ssot_metrics.json`](../../benchmarks/ssot_metrics.json) et de ses
fichiers de preuve JSON sous `local_artifacts/evidence/`. Les tableaux sont
vérifiés par `python tools/sync_benchmark_docs.py --check` ; un tableau qui
dérive échoue à cette vérification.

### 1. IA Flappy (4 modes) & Neon Swarm (`128x AI`) : comparaison en direct
![Flappy AI et Neon Swarm sur Galaxy A56](../../docs/assets/flappy_ai_4modes_a56.svg)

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

Les deux exécutions sont de vraies mesures dans des conditions différentes ;
la cause de l'écart n'est pas isolée. La deuxième tentative GPU (45 min
sans sortie, `VmRSS ≈ 0,9 GiB`) et l'exécution CPU mmap (42 min,
`VmRSS ≈ 1,38 GiB` au lieu de 4,95 GiB de tas) figurent comme télémétrie
sous `local_artifacts/evidence/*.telemetry.json` et ne sont **pas** des
exécutions terminées.

### 2. Comparaison de quantification (`FP32` vs `FP16` vs `Q8_0` vs `Q4_0`, MatVec `512×512`)
![Latence de quantification sur Galaxy A56](../../docs/assets/quantization_speedup_a56.svg)

### 3. Vrais LLM HuggingFace (`Qwen2.5-1.5B`, `Qwen2.5-0.5B`, `TinyStories-15M`) + preuve NPU dynamique
![Instantané de télémétrie du Galaxy A56](../../docs/assets/llm_inference_a56.svg)

* **Calcul Vulkan + optimisations MatVec par lots (`15/15` `test_vulkan_compute` sur `SM-A566B`) :**
  1. **QKV & Gate+Up par lots (`matvec_q4_0_batch` / `matvec_q8_0_batch`) + cache VRAM `1408 MiB` :** fusionne `Q/K/V` (`3×`) et `Gate/Up` (`2×`) par couche en une seule soumission Vulkan et garde les 28 couches ainsi que la tête de sortie de `Qwen2.5-1.5B` entièrement dans le cache VRAM (aucune boucle `memcpy` continue).
  2. **Répartition Vulkan 2D des workgroups (`M > 65535`) :** les vocabulaires comme `Qwen2.5` (`151,936 > 65535`) calculent les 151 936 logits (y compris `<|im_end|>`) avec une précision de `9.5e-7` ; associés au BPE à limites de mots (`tok_style=2`), au streaming, à la réutilisation de préfixe KV et à `.exyllm v3` (`qkv_bias` + embedding `FP16` + `Q8_0 lm_head`).
* **`Qwen2.5-1.5B-Instruct Q4_0`** (`1.48 GB`, `28` couches, v3) : **`2.85 tok/s`** en direct dans l'application Android ChatGPT en **chat vision hybride NPU+GPU** (`2.61 tok/s` en CLI).
* **`Qwen2.5-0.5B-Instruct Q8_0`** (v3, `789.79 MiB`, `24` couches) : **`5.71 tok/s`** en CLI.
* **`SmolLM2-135M Q4_0`** (`188.29 MiB`) : **`6.52 tok/s`** | **`TinyStories-15M Q4_0`** (`44.22 MiB`) : **`28.43 tok/s`**.

### 4. Compilateur v4 : vrai Q4_K_M → un seul fichier, GPU/CPU sur l'A56

Le compilateur v4 lit **Q4_K, Q6_K et Q5_0** octet par octet (vérifié contre
`gguf.quants.dequantize`, `max_abs_err=0.0`) et compile donc des GGUF Q4_K_M du
commerce sans ré-export. L'ancienne transposition Qwen (un `.T` supplémentaire sur
les matrices GGUF) est corrigée et protégée par un test de régression non carré. Le
compilateur détecte les familles de shards GGUF éclatés (`-00001-of-00002.gguf`),
exige chaque frère, les fusionne tenseur par tenseur et calcule l'empreinte de
chaque shard : un deuxième shard manipulé modifie donc l'empreinte de la source.

<!-- ssot:runtime32:begin -->
| Model | File | A56 GPU (32 tokens) | A56 CPU (32 tokens) | GPU/CPU | Host CPU |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 621.46 MiB | **6.36 tok/s** | 1.83 tok/s | **3.5×** | — |
| Qwen2.5-1.5B | 1.44 GiB | **2.70 tok/s** | 0.76 tok/s | **3.6×** | — |
| Qwen2.5-3B | 2.52 GiB | **1.67 tok/s** | 0.35 tok/s | **4.8×** | — |
<!-- ssot:runtime32:end -->

> Ce tableau est généré à partir de [`benchmarks/ssot_metrics.json`](../../benchmarks/ssot_metrics.json)
> (`python tools/sync_benchmark_docs.py --check`). SmolLM2-135M est limité par la
> soumission : 6.0–7.1 tok/s sur le GPU A56 contre 7.52 tok/s sur le CPU A56 ; ces
> plages ne sont pas adossées à un fichier de preuve JSON et ne font donc pas
> partie du tableau SSOT. Le 7B n'a été exécuté qu'avec 4 tokens, ce tableau de
> 32 tokens n'a donc pas de ligne 7B ; le tableau de 4 tokens se trouve dans
> [`BENCHMARKS.md`](../../BENCHMARKS.md) §3.1.

Toutes les sorties Qwen sont cohérentes (« Paris, and the capital of France is also
called… » et « Paris. The capital of Spain is Madrid… »). 0.5B/1.5B/3B ont été
vérifiés contre le chemin de référence HF/llama.cpp ; le 7B est cohérent mais,
dans les exécutions enregistrées à 4 tokens, **pas** entièrement vérifié contre la
référence. L'avantage GPU est positif pour toutes les tailles Qwen mais influencé
par la thermique, tandis que SmolLM2-135M est honnêtement signalé comme limité par
la soumission. Le tableau utilise les exécutions les plus récentes à 32 tokens ; les
mesures antérieures étaient 0.5B 4.65–5.10/2.12–2.14 (GPU/CPU), 1.5B 3.25–3.49/0.70
et 3B 0.84 à froid/1.65 à chaud/0.35. L'état thermique et la durée d'exécution
influencent les valeurs ; les journaux JSON enregistrés sous
`local_artifacts/evidence/` font foi. Le **7B** a été fusionné à partir de deux
shards GGUF et exécuté sur l'hôte (0.14 tok/s, 5.66 GB RSS) ainsi que sur le CPU
A56 (0.07 tok/s, 4.95 GB RSS). La tentative de chargement sur le GPU A56 s'est
terminée par le code de sortie 255 sans sortie et n'est **pas** comptée comme un
succès GPU ; la cause n'est pas isolée, et l'A56 ne disposait que d'environ 2.5 GB de
RAM libre lors d'une tentative antérieure avec une taille de modèle de 5.4 GB.

Les valeurs `SHA-256` ci-dessus sont des **empreintes de contenu** sur tous les
octets avant l'empreinte finale de 32 octets. Le vrai hash de fichier est affiché
par `exynova_compile.py inspect` sous la forme `file sha256` (par ex. 1.5B
`e5eece2e…`), afin que `sha256sum` sur le fichier téléchargé soit vérifiable.

### 5. NPU : modèles d'image en direct, abaissement LLM bloqué

Dans le contexte de l'APK (`untrusted_app`), ENN 2.3.30 s'initialise avec succès ;
l'application exécute `SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc` et
rapporte **NPU 12.2 ms (0.8× vs CPU)** dans l'ancienne exécution de l'interface ;
le `live_report.json` actuel mesure **6.46–7.44 ms NPU contre 6.48–7.60 ms CPU**.
Dans `adb shell`, ENN est bloqué par SELinux/Binder (`ENN_RET_FAILED(1))`, ce qui
n'est **pas** une preuve contre le NPU. Samsung Exynos AI LiteCore 1.2 ne prend en
charge comme cibles de compilation que E9955/E9965, pas S5E8855 ; le générateur NCP
v26 fermé reste le blocage pour les LLM personnalisés. La chaîne d'outils de
segments NPU empaquetée est publique :
`https://github.com/mertgoevse-wq/exynova-npu`.
* **Zoo NPU `.nnc` Samsung Sister/Rose (`5/5` + `ENNC v211` personnalisé exécuté en direct) :**
  * Sur `/dev/vertex10`, non seulement les modèles natifs `Santa` tournent (`aifrc.nnc`, `14.11 ms`), mais aussi, sans signature, les modèles Galaxy A55 (`ex8845` : `SRIB_HumanSeg` `6.34–6.46 ms`, `SRIB_SID` `[1,3,832,832]` `56.38 ms`) et Midas `Rose` (`aiUPSCALER 2X` `182.96 ms`, `aiDEBLUR V140` `140.22 ms`), plus notre propre `valid_add_cpu_hw1.nnc` généré (`2.79 ms` d'ouverture, `0.387 ms` d'exécution, `ENN_RET_SUCCESS`).

---

## Architecture du système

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

## Statut matériel vérifié (Galaxy A56 5G / `SM-A566B`)

| Composant | Chemin / artefact | Statut | Preuve matérielle mesurée |
|---|---|---|---|
| **GPU Xclipse 540 (Vulkan 1.3.304)** | `backends/vulkan/` (`12` shaders, `15` tests) | `Vérifié matériel` | **15/15** kernels réussis (dont **`MatVec Q4_0 & Q8_0 Batch 3x 256x512` `max_abs_err=0.000e+00`, `63.98 µs`** et `Vocab 70000x64` `9.537e-07`) ; cache de `1408 MiB` ; `Q4_0` **6.39×** plus rapide (`37.66 µs`) que le CPU |
| **ChatML multi-LLM (`LlmEngine v3`)** | `runtime/src/llm_engine.cpp`, `tools/download_hf_llm.py` | `Vérifié matériel` | **`Qwen2.5-1.5B Q4_0` `2.85 tok/s`** dans le **chat hybride NPU+GPU** (`2.61 tok/s` en CLI), **`Qwen2.5-0.5B Q8_0` `5.71 tok/s`**, `SmolLM2-135M` `6.52 tok/s`, `TinyStories-15M` **`28.43 tok/s`** (+ streaming, annulation & réutilisation de préfixe KV) |
| **NPU Samsung ENN & zoo `.nnc` Sister** | `backends/npu_enn/`, `tools/nnc_sister_zoo.py` | `Vérifié matériel` | **5/5** modèles `.nnc` `ex8845` (A55), `Rose` & `Santa` tournent en direct sur `/dev/vertex10` (`HumanSeg 6.34–6.46 ms`, `SID 56.38 ms`, `aiUPSCALER 182.96 ms`, `aiDEBLUR 140.22 ms`, `aifrc 14.11 ms`) + `valid_add_cpu_hw1.nnc` `0.387 ms` (`ENN_RET_SUCCESS`) |
| **IA Flappy & Neon Swarm (`128x AI`)** | `FlappyBirdView.java`, `NeonSwarmView.java` | `Vérifié matériel` | Flappy `GPU` `0.71 ms` (`1406 Hz`) / `NPU` `6.90 ms` (`145 Hz`) ; Neon Swarm `128x` `0.63 ms` (`1589 Hz` GPU) / `8.49 ms` (`GPU+NPU`) |
| **ExyNova Lab (interface ChatGPT + Desktop)** | `android/`, `windows/exynova_desktop.py` | `Vérifié matériel` / `Testé sur hôte` | Mise en page mobile ChatGPT (tiroir latéral, historique de chat, streaming en direct + bouton d'arrêt, téléchargeur intégré, vision photo) vérifiée en direct avec captures d'écran sur `SM-A566B` |
| **Suite de tests hôte (`ctest`)** | `CMakeLists.txt` | `Testé sur hôte` | **7/7** suites de tests réussies + autotest du bureau (`PASS`, `63.98 tok/s` TinyStories-15M sur le CPU hôte) |

---

<a id="démarrage-rapide"></a>

## Démarrage rapide (Windows 11 + Galaxy A56)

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

**Mots-clés :** `#Exynos1580` `#GalaxyA56` `#Xclipse540` `#NPU` `#VulkanCompute` `#OnDeviceAI` `#LocalLLM` `#FlappyBirdAI` `#AndroidNDK` `#SamsungENN` `#Quantization` `#Q4_0` `#GameDev` `#RDNA` `#OpenSource`
