package com.exynova.lab;

import java.util.ArrayList;
import java.util.List;

public final class HuggingFaceCatalog {
    public static final class ModelEntry {
        public final String name;
        public final String repoId;
        public final String category;    // GPU_LLM, NPU_VISION, HYBRID_MM, SAFETY_RESEARCH
        public final String hardwareTag; // GPU, NPU, NPU+GPU
        public final String quant;       // Q4_0, Q4_K_M, Q8_0, FP16, INT8
        public final String sizeLabel;
        public final String ramNeeded;
        public final String speedEstimate;
        public final String summaryDe;
        public final String directUrl;   // Direct open weight/config URL when downloadable directly
        public final String localFileName;
        public final boolean abliterated;

        public ModelEntry(String name, String repoId, String category, String hardwareTag,
                          String quant, String sizeLabel, String ramNeeded, String speedEstimate,
                          String summaryDe, String directUrl, String localFileName, boolean abliterated) {
            this.name = name;
            this.repoId = repoId;
            this.category = category;
            this.hardwareTag = hardwareTag;
            this.quant = quant;
            this.sizeLabel = sizeLabel;
            this.ramNeeded = ramNeeded;
            this.speedEstimate = speedEstimate;
            this.summaryDe = summaryDe;
            this.directUrl = directUrl;
            this.localFileName = localFileName;
            this.abliterated = abliterated;
        }
    }

    private HuggingFaceCatalog() {}

    public static List<ModelEntry> getCatalog() {
        List<ModelEntry> list = new ArrayList<>();

        // --- Compact GPU LLMs (Vulkan Q4_0 / Q8_0 / FP16) ---
        list.add(new ModelEntry(
                "TinyStories 15M (Q4_0)",
                "karpathy/tinyllamas",
                "GPU_LLM", "GPU", "Q4_0 (4-Bit)",
                "~9.5 MB", "< 80 MB RAM", "45–120 tok/s",
                "Ultraschnelles Mini-Sprachmodell für Englisch-Geschichten & Sofort-Tests auf der Xclipse 540 GPU.",
                "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin",
                "stories15m_q4_0.exyllm", false));

        list.add(new ModelEntry(
                "TinyStories 42M (Q4_0)",
                "karpathy/tinyllamas",
                "GPU_LLM", "GPU", "Q4_0 (4-Bit)",
                "~24 MB", "< 150 MB RAM", "25–65 tok/s",
                "Größeres Geschichten-Modell mit spürbar besserer Satzlogik.",
                "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories42M.bin",
                "stories42m_q4_0.exyllm", false));

        list.add(new ModelEntry(
                "SmolLM2-135M-Instruct (Q4_0)",
                "HuggingFaceTB/SmolLM2-135M-Instruct",
                "GPU_LLM", "GPU + NPU", "Q4_0 / Q8_0",
                "~78 MB", "~260 MB RAM", "18–35 tok/s",
                "Echter Instruction-Chatbot von HuggingFace für Exynos 1580 GPU (Q4_0) mit NeoX-RoPE.",
                "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/model.safetensors",
                "smollm2_135m_q4_0.exyllm", false));

        list.add(new ModelEntry(
                "SmolLM2-360M-Instruct (Q4_0)",
                "HuggingFaceTB/SmolLM2-360M-Instruct",
                "GPU_LLM", "GPU", "Q4_0 / Q4_K_M",
                "~210 MB", "~450 MB RAM", "10–18 tok/s",
                "Sehr kompaktes Chat- & Code-Hilfsmodell für 8 GB Galaxy A56 RAM.",
                "", "smollm2_360m_q4_0.exyllm", false));

        list.add(new ModelEntry(
                "Qwen2.5-0.5B-Instruct (Q8_0 / Q4_0)",
                "Qwen/Qwen2.5-0.5B-Instruct",
                "GPU_LLM", "GPU", "Q8_0 / Q4_0",
                "619–790 MB", "~1.1 GB RAM", "2–5 tok/s",
                "Mehrsprachiges Qwen-Modell (inkl. Deutsch!) für lokale Chat-Antworten auf Xclipse 540.",
                "", "qwen25_05b_q8_0.exyllm", false));

        list.add(new ModelEntry(
                "Qwen2.5-Coder-0.5B-Instruct (Q4_K_M)",
                "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF",
                "GPU_LLM", "GPU", "Q4_K_M / Q8_0",
                "~395 MB", "~800 MB RAM", "6–12 tok/s",
                "Spezialisiert auf Code-Vervollständigung für Codex / Antigravity Persona.",
                "", "qwen2.5_coder_0.5b.exyllm", false));

        list.add(new ModelEntry(
                "Llama-3.2-1B-Instruct (Q4_0)",
                "bartowski/Llama-3.2-1B-Instruct-GGUF",
                "GPU_LLM", "GPU", "Q4_0 / Q4_K_M",
                "~750 MB", "~1.4 GB RAM", "4–8 tok/s",
                "Metas 1B-Allrounder mit 128k Kontext-Architektur (passt sauber in 8 GB A56 RAM).",
                "", "llama3.2_1b_q4_0.exyllm", false));

        list.add(new ModelEntry(
                "Qwen2.5-1.5B-Instruct (Q4_0 + Q8 Head)",
                "Qwen/Qwen2.5-1.5B-Instruct",
                "GPU_LLM", "GPU", "Q4_0 + FP16 Emb",
                "1.44 GB", "~1.8 GB RAM", "1.5–3 tok/s",
                "Starke Logik & Deutsch-Qualität; komprimiert mit FP16-Emb + Q8_0 Output-Head auf Xclipse 540.",
                "", "qwen25_15b_q4_0.exyllm", false));

        list.add(new ModelEntry(
                "Gemma-3-1B-IT (Q4_0 / FP16)",
                "bartowski/google_gemma-3-1b-it-GGUF",
                "GPU_LLM", "GPU", "Q4_0 / FP16",
                "~720 MB", "~1.3 GB RAM", "4–8 tok/s",
                "Googles leichtgewichtiges 1B-Modell für mobile GPUs.",
                "", "gemma3_1b_q4_0.exyllm", false));

        list.add(new ModelEntry(
                "DeepSeek-R1-Distill-Qwen-1.5B (Q4_0)",
                "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",
                "GPU_LLM", "GPU", "Q4_0 / Q4_K_M",
                "~1.05 GB", "~1.9 GB RAM", "3–5 tok/s",
                "Reasoning-Modell mit <think>-Denkschritten passend zum DeepSeek-Chat-Design.",
                "", "deepseek_r1_1.5b_q4_0.exyllm", false));

        // --- Safety Research / Abliterated / Uncensored Models ---
        list.add(new ModelEntry(
                "Qwen2.5-0.5B-Instruct-abliterated",
                "huihui-ai/Qwen2.5-0.5B-Instruct-abliterated",
                "SAFETY_RESEARCH", "GPU", "Q4_0 / Q8_0 / FP16",
                "~350 MB", "~750 MB RAM", "7–14 tok/s",
                "Forschungsmodell ohne Refusal-Bias zum Testen von Prompt-Injection & Safety-Filtern.",
                "", "qwen2.5_0.5b_abliterated.exyllm", true));

        list.add(new ModelEntry(
                "SmolLM2-360M-Instruct-abliterated",
                "failspy/SmolLM2-360M-Instruct-abliterated",
                "SAFETY_RESEARCH", "GPU", "Q4_0 / Q8_0",
                "~210 MB", "~450 MB RAM", "10–18 tok/s",
                "Kompaktes Abliterated-Modell für schnelle Offline-Sicherheits-Audits.",
                "", "smollm2_360m_abliterated.exyllm", true));

        list.add(new ModelEntry(
                "Llama-3.2-1B-Instruct-abliterated",
                "huihui-ai/Llama-3.2-1B-Instruct-abliterated",
                "SAFETY_RESEARCH", "GPU", "Q4_0 / Q4_K_M",
                "~750 MB", "~1.4 GB RAM", "4–8 tok/s",
                "Orthogonalisiertes 1B-Forschungsmodell für Red-Teaming & Guardrail-Tests.",
                "", "llama3.2_1b_abliterated.exyllm", true));

        list.add(new ModelEntry(
                "Dolphin-3.0-Llama3.2-1B",
                "cognitivecomputations/Dolphin3.0-Llama3.2-1B",
                "SAFETY_RESEARCH", "GPU", "Q4_0 / Q4_K_M / Q8_0",
                "~780 MB", "~1.5 GB RAM", "4–8 tok/s",
                "Unzensiert trainiertes Instruktions- & Agent-Tuning-Modell (Apache-2.0 / Llama3.2).",
                "", "dolphin3_1b_q4_0.exyllm", true));

        list.add(new ModelEntry(
                "Qwen2.5-1.5B-Instruct-abliterated",
                "huihui-ai/Qwen2.5-1.5B-Instruct-abliterated",
                "SAFETY_RESEARCH", "GPU", "Q4_0 / Q4_K_M",
                "~990 MB", "~1.8 GB RAM", "3–6 tok/s",
                "1.5B-Sicherheitsforschungsmodell für Jailbreak-Evaluation & Filter-Entwicklung.",
                "", "qwen2.5_1.5b_abliterated.exyllm", true));

        // --- NPU & Hybrid Models (ENN / TFLite INT8 / Audio / Vision) ---
        list.add(new ModelEntry(
                "SRIB HumanSegVideoLite (NPU Verifiziert)",
                "Samsung System NPU Firmware (/vendor/etc/portrait_data)",
                "NPU_VISION", "NPU", "INT8 (NCP v26)",
                "225 KB", "< 8 MB RAM", "~6.4 ms / Frame",
                "Auf deinem Galaxy A56 hardwareverifiziertes NPU-Modell via /dev/vertex10 & ENN 2.3.30.",
                "", "SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc", false));

        list.add(new ModelEntry(
                "MobileNet-V2 INT8 (Vision -> .nnc)",
                "qualcomm/MobileNet-v2-Quantized / Google LiteRT",
                "NPU_VISION", "NPU / GPU", "INT8 (.tflite -> .nnc)",
                "~3.6 MB", "< 40 MB RAM", "~3–8 ms / Bild",
                "Bilderklassifizierung in 1000 Kategorien; über ExyNova Conv2D-Vulkan oder TFL3->ENNC.",
                "", "mobilenet_v2_int8.tflite", false));

        list.add(new ModelEntry(
                "Whisper-Tiny.en (Audio Sprache-zu-Text)",
                "openai/whisper-tiny.en",
                "HYBRID_MM", "NPU+GPU", "INT8 / FP16",
                "~42 MB", "~180 MB RAM", "~1.5x Echtzeit",
                "Audio-Encoder (Conv1D/Spectrogramm) + Transformer-Decoder auf Vulkan GPU.",
                "", "whisper_tiny_f16.exyllm", false));

        list.add(new ModelEntry(
                "SD-Turbo Tiny UNet Patch / Image Gen",
                "stabilityai/sd-turbo (Tiled Vulkan Conv2D)",
                "HYBRID_MM", "GPU+NPU", "FP16 / INT8",
                "~950 MB", "~2.4 GB RAM", "~4–9 s / Bild",
                "Experimenteller Bild-Diffusionspfad über Xclipse 540 Vulkan Conv2D + NPU-VAE-Decoder.",
                "", "sd_turbo_fp16.exyllm", false));

        list.add(new ModelEntry(
                "Moondream2-Tiny Vision-Language (Hybrid)",
                "vikhyatk/moondream2",
                "HYBRID_MM", "NPU+GPU", "INT8 (Vision) + Q4_0 (Text)",
                "~1.1 GB", "~2.1 GB RAM", "~4–7 tok/s",
                "Bild-Encoder per ENN/Vulkan + Sprach-Decoder in Q4_0 auf Xclipse 540.",
                "", "moondream2_q4_0.exyllm", false));

        return list;
    }
}
