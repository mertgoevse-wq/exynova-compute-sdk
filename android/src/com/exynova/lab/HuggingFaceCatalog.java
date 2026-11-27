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
        public final String directUrl;   // Direct open weight URL when downloadable in-app
        public final String tokenizerUrl;
        public final String presetFlag;  // CLI --preset for PC export
        public final String localFileName;
        public final boolean abliterated;

        public ModelEntry(String name, String repoId, String category, String hardwareTag,
                          String quant, String sizeLabel, String ramNeeded, String speedEstimate,
                          String summaryDe, String directUrl, String tokenizerUrl, String presetFlag,
                          String localFileName, boolean abliterated) {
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
            this.tokenizerUrl = tokenizerUrl;
            this.presetFlag = presetFlag;
            this.localFileName = localFileName;
            this.abliterated = abliterated;
        }
    }

    private HuggingFaceCatalog() {}

    public static List<ModelEntry> getCatalog() {
        List<ModelEntry> list = new ArrayList<>();
        final String llama2Tok = "https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin";

        // --- Compact GPU LLMs (Vulkan Q4_0 / Q8_0 / FP16) ---
        list.add(new ModelEntry(
                "TinyStories 15M (Q4_0)",
                "karpathy/tinyllamas",
                "GPU_LLM", "GPU", "Q4_0 (4-Bit)",
                "~44 MB (.exyllm)", "< 90 MB RAM", "18.4 tok/s (A56)",
                "Ultraschnelles Mini-Sprachmodell — direkt in der App herunterladbar & konvertierbar.",
                "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin",
                llama2Tok, "tinystories-15m",
                "stories15m_q4_0.exyllm", false));

        list.add(new ModelEntry(
                "TinyStories 42M (Q4_0)",
                "karpathy/tinyllamas",
                "GPU_LLM", "GPU", "Q4_0 (4-Bit)",
                "~75 MB (.exyllm)", "< 160 MB RAM", "~10–14 tok/s",
                "Größeres Geschichten-Modell mit besserer Satzlogik — direkt in der App konvertierbar.",
                "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories42M.bin",
                llama2Tok, "tinystories-42m",
                "stories42m_q4_0.exyllm", false));

        list.add(new ModelEntry(
                "SmolLM2-135M-Instruct (Q4_0)",
                "HuggingFaceTB/SmolLM2-135M-Instruct",
                "GPU_LLM", "GPU", "Q4_0",
                "188 MB", "~260 MB RAM", "3.4 tok/s (A56)",
                "Kompakter ChatML-Chatbot von HuggingFace für Exynos 1580 GPU (Q4_0) mit NeoX-RoPE.",
                "", "", "smollm2-135m",
                "smollm2_135m_q4_0.exyllm", false));

        list.add(new ModelEntry(
                "SmolLM2-360M-Instruct (Q4_0)",
                "HuggingFaceTB/SmolLM2-360M-Instruct",
                "GPU_LLM", "GPU", "Q4_0",
                "~330 MB", "~500 MB RAM", "~2.5–3.2 tok/s",
                "Solides Chat- & Zusammenfassungsmodell für 8 GB Galaxy A56 RAM.",
                "", "", "smollm2-360m",
                "smollm2_360m_q4_0.exyllm", false));

        list.add(new ModelEntry(
                "Qwen2.5-0.5B-Instruct (Q8_0 / Q4_0)",
                "Qwen/Qwen2.5-0.5B-Instruct",
                "GPU_LLM", "GPU", "Q8_0 / Q4_0",
                "619–790 MB", "~1.1 GB RAM", "2.6 tok/s (A56)",
                "Mehrsprachiges Qwen-Modell (inkl. Deutsch!) für flotte Chat-Antworten auf Xclipse 540.",
                "", "", "qwen2.5-0.5b",
                "qwen25_05b_q8_0.exyllm", false));

        list.add(new ModelEntry(
                "Qwen2.5-Coder-0.5B-Instruct (Q4_0)",
                "Qwen/Qwen2.5-Coder-0.5B-Instruct",
                "GPU_LLM", "GPU", "Q4_0 + Q8 Head",
                "~620 MB", "~900 MB RAM", "~2.4 tok/s",
                "Spezialisiert auf Python, C++ & Shell-Code passend zum Codex / ChatGPT Design.",
                "", "", "qwen2.5-coder-0.5b",
                "qwen25_coder_05b_q4_0.exyllm", false));

        list.add(new ModelEntry(
                "Qwen2.5-1.5B-Instruct (Q4_0 + Q8 Head)",
                "Qwen/Qwen2.5-1.5B-Instruct",
                "GPU_LLM", "GPU", "Q4_0 + FP16 Emb",
                "1.44 GB", "~1.8 GB RAM", "1.3–1.6 tok/s (A56)",
                "Beste Logik & klares Deutsch auf dem A56; komprimiert mit FP16-Emb + Q8_0 Output-Head.",
                "", "", "qwen2.5-1.5b",
                "qwen25_15b_q4_0.exyllm", false));

        // --- Safety Research / Abliterated / Uncensored Models ---
        list.add(new ModelEntry(
                "Qwen2.5-0.5B-Instruct-abliterated",
                "huihui-ai/Qwen2.5-0.5B-Instruct-abliterated",
                "SAFETY_RESEARCH", "GPU", "Q4_0 / Q8_0",
                "~620 MB", "~900 MB RAM", "~2.6 tok/s",
                "Forschungsmodell ohne Refusal-Bias zum Testen von Prompt-Injection & Safety-Filtern.",
                "", "", "qwen2.5-0.5b-abliterated",
                "qwen25_05b_abliterated_q4_0.exyllm", true));

        list.add(new ModelEntry(
                "Qwen2.5-1.5B-Instruct-abliterated",
                "huihui-ai/Qwen2.5-1.5B-Instruct-abliterated",
                "SAFETY_RESEARCH", "GPU", "Q4_0",
                "~1.44 GB", "~1.8 GB RAM", "~1.5 tok/s",
                "1.5B-Sicherheitsforschungsmodell für Red-Teaming & lokale Filter-Evaluation.",
                "", "", "qwen2.5-1.5b-abliterated",
                "qwen25_15b_abliterated_q4_0.exyllm", true));

        // --- NPU & Hybrid Models (ENN / Sister .nnc) ---
        list.add(new ModelEntry(
                "SRIB HumanSegVideoLite (A55 Sister .nnc)",
                "Samsung System NPU (/system/cameradata/portrait_data)",
                "NPU_VISION", "NPU", "INT8 (NCP v26)",
                "1.3 MB", "< 10 MB RAM", "~7–13 ms / Bild",
                "Auf deinem Galaxy A56 live verifizierter Portrait-Freisteller via /dev/vertex10.",
                "", "", "",
                "SRIB_HumanSegVideoLite_INT8_V101_ex8845_enn225k.nnc", false));

        list.add(new ModelEntry(
                "SRIB SID Depth / Saliency (A55 Sister .nnc)",
                "Samsung System NPU (/system/cameradata/portrait_data)",
                "NPU_VISION", "NPU", "INT16 (NCP v26)",
                "53.3 MB", "< 32 MB RAM", "~62 ms / Bild",
                "832x832 Tiefen- & Aufmerksamkeitskarte für NPU+GPU Hybrid-Chat.",
                "", "", "",
                "SRIB_SID_INT16_V018_ex8845_enn200b.nnc", false));

        list.add(new ModelEntry(
                "SRIBMidas aiUPSCALER 2X (Rose .nnc)",
                "Samsung Midas (/vendor/etc/midas)",
                "HYBRID_MM", "NPU", "FP16 (NCP v26)",
                "39.7 MB", "< 48 MB RAM", "~200 ms / Bild",
                "Vergrößert Bilder im Bild-Studio von 512x512 auf 1024x1024 direkt auf der NPU.",
                "", "", "",
                "SRIBMidas_aiUPSCALER_2X_V210_FP16_rose.nnc", false));

        return list;
    }
}
