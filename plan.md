# Micro-SLM Architecture Plan: "Project Parrot" (ESP32 Edition)

## 1. Project Goal
Build, train from scratch, and deploy a custom ~2.0M parameter decoder-only Transformer micro-SLM. The model is specifically engineered to run bare-metal on an ESP32 microcontroller with PSRAM (4MB/8MB), capable of fluent conversational small talk, basic greetings, and creator identity responses without hallucinating.

---

## 2. Hardware Budget & Memory Constraints (ESP32)
Target hardware: **ESP32-WROVER / ESP32-S3 with 4MB or 8MB Octal/Quad PSRAM**.

| Component | FP32 (Training) | INT8 (Quantized on ESP32) | Memory Budget Impact |
| :--- | :--- | :--- | :--- |
| **Model Weights (2.0M)** | ~8.0 MB | **~2.0 MB** | Stored in Flash / Loaded to PSRAM |
| **KV Cache ($seq\_len=128$)** | ~0.65 MB | **~0.32 MB** | Dynamic working memory in PSRAM |
| **Tokenizer Table ($V=1024$)**| ~15 KB | **~15 KB** | Loaded directly into SRAM / PSRAM |
| **Free PSRAM Remaining** | N/A | **~1.5 MB - 5.5 MB** | Free headroom for FreeRTOS & Wi-Fi |

---

## 3. Micro-Transformer Hyperparameters (~2.0M Params)

To keep parameters strictly around 2 million while preserving syntactic coherence, we balance depth, width, and vocabulary size:

| Parameter | Value | Technical Rationale |
| :--- | :--- | :--- |
| **Parameter Target** | **~2.0 Million** | Maximum viable model size for reliable, unquantized/INT8 execution on 4MB PSRAM. |
| **Vocabulary Size ($V$)** | **1,024 tokens** | Compact BPE table. Reducing from 2048 to 1024 cuts embedding table memory by 50% (~200k params saved). |
| **Context Window ($seq\_len$)** | **128 tokens** | Plenty for 2–3 conversational turns; keeps the attention matrix small and fast on Xtensa/RISC-V cores. |
| **Layers ($n\_layers$)** | **4** | Sufficient depth to handle syntax dependencies without excessive inference latency per token. |
| **Embedding Dim ($dim$)** | **192** | Divisible by 6 attention heads ($192 / 6 = 32$ head dimension). |
| **Attention Heads ($n\_heads$)**| **6** | Allows multi-head feature extraction for subject-verb alignment. |
| **Hidden Dim ($hidden\_dim$)** | **512** | SwiGLU MLP feed-forward dimension. |

---

## 4. Two-Stage Training Pipeline

### Stage 1: Foundational Pre-training (Syntax & Spelling)
* **Objective:** Teach the neural network English spelling, basic grammar, and natural word transitions from scratch.
* **Corpus:** *TinyStories* (subset of ~2–3M tokens) or a curated simple-English vocabulary dataset.
* **Duration:** ~2,000–3,000 iterations to achieve validation loss convergence.

### Stage 2: Supervised Fine-Tuning (SFT / Conversational Persona)
* **Objective:** Adapt the weights to the `<user> ... <bot> ... <eos>` conversation turn protocol.
* **Corpus:** Curated small-talk and identity dataset (e.g., greetings, pleasantries, identity as a micro-AI).
* **Duration:** ~400–600 iterations at a lower learning rate ($1 \times 10^{-4}$) to prevent catastrophic forgetting of Stage 1 grammar.

---

## 5. Tokenizer Pipeline
* **Type:** Custom Byte-Pair Encoding (BPE) via SentencePiece / Hugging Face Tokenizers.
* **Vocab Target:** Exactly 1,024 tokens.
* **Special Tokens:** `<unk>`, `<s>`, `</s>`, `<user>`, `<bot>`, `<eos>`.
* **Output:** `tok1024.model` and converted `tokenizer.bin` for C-engine inference.

---

## 6. Export & Microcontroller Deployment
1. **PyTorch Checkpoint:** Save `ckpt.pt` after Stage 2 fine-tuning.
2. **Export to Binary:** Run `export.py` with INT8 quantization:
   ```powershell
   python export.py model_int8.bin --checkpoint=out_parrot_2m/ckpt.pt --version=2
