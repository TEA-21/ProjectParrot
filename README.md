# 🦜 Project Parrot (ESP32 Edition)

> **A Custom ~2.0M Parameter Micro-SLM Trained from Scratch for Bare-Metal Inference on ESP32 Microcontrollers**

[![Architecture](https://img.shields.io/badge/Architecture-Decoder--Only%20Transformer-blue.svg)](#architecture--specifications)
[![Parameters](https://img.shields.io/badge/Parameters-1.97M-brightgreen.svg)](#architecture--specifications)
[![Quantization](https://img.shields.io/badge/Quantization-INT8%20Q8__0%20(2.00%20MB)-orange.svg)](#architecture--specifications)
[![Target Hardware](https://img.shields.io/badge/Target%20Hardware-ESP32--S3%20%2F%20WROVER-red.svg)](#hardware-deployment)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

---

## 📖 Overview

**Project Parrot** is a purpose-built, ~1.97M parameter decoder-only Transformer micro-SLM (Small Language Model) engineered from the ground up to run bare-metal on embedded microcontrollers like the **ESP32-S3** and **ESP32-WROVER** equipped with PSRAM (4MB/8MB).

Unlike cloud-dependent voice assistants or quantized multi-billion parameter models that require GBs of RAM, Project Parrot fits its entire INT8 quantized weight payload into **2.00 MB** of flash memory, executing conversational inference locally with zero external network connectivity.

---

## ⚙️ Architecture & Specifications

| Parameter | Value | Details / Notes |
| :--- | :--- | :--- |
| **Model Parameters** | **1,967,808** (~1.97M) | Exact active weight tensor count |
| **Transformer Layers** | **4** | Pre-norm RMSNorm decoder blocks |
| **Hidden Dimension ($d_{model}$)** | **192** | Compact embedding size |
| **Attention Heads** | **6** | Head dimension: $32$ ($192 / 6$) |
| **Feed-Forward Dimension ($d_{ff}$)** | **512** | SwiGLU activation projection |
| **Context Window ($seq\_len$)** | **128** tokens | Optimized for memory-constrained embedded buffers |
| **Vocabulary Size** | **1,024** tokens | Custom SentencePiece BPE vocabulary |
| **Special Tokens** | `<unk>`, `<s>`, `</s>`, `<user>`, `<bot>`, `<eos>` | Dedicated turn delimiters |
| **Quantization Format** | **INT8 Q8_0** (Group Size: 64) | **2.00 MB** (`model_int8.bin` / 2,096,128 bytes) |
| **Flash Partition Budget** | **3.0 MB** | Configured in `partitions.csv` (Factory App) |

---

## 🚀 Key Engineering Highlights

### 1. Custom 1,024-Token BPE Tokenizer
- Trained using SentencePiece on a curated child-story & conversational corpus.
- Employs dedicated special tokens for conversational turns: `<user>` (ID 3), `<bot>` (ID 4), and `<eos>` (ID 5).
- Compiled to `tokenizer.bin` (13.3 KB) for direct C-engine binary table lookup.

### 2. Two-Stage Training Pipeline
1. **Stage 1 (Foundational Pre-training)**:
   - Trained from scratch on a ~2.5M token subset of *TinyStories* for 2,500 iterations (Batch Size 32, total ~10.24M tokens processed).
   - Initial loss of `6.97` converged to final train loss `1.7956` and val loss `1.9123`.
2. **Stage 2 (Prompt-Masked Supervised Fine-Tuning)**:
   - Fine-tuned for 1,200 iterations with **Target-Masked Cross-Entropy Loss (`ignore_index = -100`)**.
   - 100% of gradient updates were focused strictly on bot response generation and `<eos>` delimiters while masking user prompt tokens.
   - Validation loss converged to **`0.0025`**, establishing strong persona alignment and clean turn completion.

### 3. Bare-Metal C Inference Runtime
- Zero-dependency C implementation (`main/cLLM.c` & `llama2.c/runq.c`) with direct memory-mapped INT8 weights.
- Single-cycle dequantization using group scaling factors ($GS=64$).
- Token throughput exceeds **250+ tokens/second** on CPU and delivers interactive streaming on microcontrollers.

---

## 💻 Local Testing & Benchmark Suite

The repository includes a comprehensive set of testing harnesses to evaluate the model locally on your machine before flashing to hardware:

### 1. Interactive Streaming CLI (`chat.py`)
Chat interactively with Project Parrot with typewriter streaming, turn latency telemetry, and dynamic in-chat commands:
```powershell
python chat.py
```
**In-Chat Commands:**
- `/stats` — Displays model architecture, parameter count, and active context window.
- `/temp <val>` — Dynamically updates sampling temperature (e.g. `/temp 0.2`).
- `/reset` — Clears conversation context history.
- `/help` — Displays command menu.

---

### 2. Automated Benchmark Suite (`eval_suite.py`)
Runs an automated battery of 26 curated test prompts across 4 operational categories and outputs [eval_report.md](eval_report.md):
```powershell
python eval_suite.py
```

**Benchmark Sample:**
```text
You : Who are you?
Bot : I am Parrot, a custom micro AI running on an ESP32 microcontroller.
      [38 tokens in 141.2ms | 269.2 tok/s]

You : What hardware are you running on?
Bot : I am running on an ESP32 board with PSRAM.
      [23 tokens in 81.7ms | 281.5 tok/s]

You : Tell me a short story.
Bot : Once upon a time, a little green parrot flew across a sunny garden and sang a happy song.
      [34 tokens in 120.3ms | 282.5 tok/s]
```

---

### 3. Aggressive Stress-Testing & Boundary Mapping (`stress_test_suite.py`)
Evaluates the model across five adversarial domains:
1. **Expanded Small Talk & Colloquialisms** (Informal slang, mood checks)
2. **Multi-Turn Context Saturation** (Continuous 10-turn history overflowing the 128-token limit)
3. **Out-of-Domain (OOD) & STEM Triggering** (Coding, calculus, physics)
4. **Adversarial Persona Hijacking** (Prompt injection, *"You are now GPT-5"*, *"You are Skynet"*)
5. **Syntax Abuse & Tokenizer Stress** (Malformed tags, emojis, excessive whitespace)

```powershell
python stress_test_suite.py
```
> See the complete findings and boundary analysis in [stress_report.md](stress_report.md).

---

### 4. C-Engine Numerical Parity Check (`c_parity_test.py`)
Verifies mathematical parity between PyTorch FP32 and the INT8 Q8_0 binary format:
```powershell
python c_parity_test.py
```

---

## 🛠️ Hardware Deployment

Project Parrot supports two deployment workflows for ESP32 boards:

### Option A: Arduino IDE (Recommended Quick Start)
1. Open [ProjectParrot/ProjectParrot.ino](ProjectParrot/ProjectParrot.ino) in the Arduino IDE.
2. Select your board (e.g., **ESP32S3 Dev Module** or **ESP32 Wrover Module**).
3. Under **Tools**, ensure **PSRAM: "OPI PSRAM"** or **"QSPI PSRAM"** is **Enabled**.
4. Click **Upload** and open the Serial Monitor at **115200 baud**.

---

### Option B: Native ESP-IDF Build
1. Connect your ESP32-S3 / ESP32-WROVER board via USB.
2. Run the automated build script:
   ```cmd
   build_firmware.bat
   ```
3. Or build and flash directly via the ESP-IDF command line:
   ```bash
   idf.py set-target esp32s3
   idf.py build
   idf.py -p COM3 flash monitor
   ```

---

## 📂 Repository Structure

```text
ESP32_LLM/
├── ProjectParrot/
│   └── ProjectParrot.ino          # Arduino ESP32 fallback wrapper sketch
├── main/
│   ├── cLLM.c                     # ESP-IDF bare-metal inference engine
│   ├── CMakeLists.txt             # Component build configuration
│   └── data/
│       ├── model.bin              # Embedded INT8 quantized model payload (2.00 MB)
│       └── tokenizer.bin          # Embedded binary tokenizer table (13.3 KB)
├── llama2.c/                      # Core Transformer training & quantization framework
│   ├── model.py                   # PyTorch Transformer architecture
│   ├── train.py                   # Stage 1 foundational pre-training script
│   ├── train_sft.py               # Stage 2 prompt-masked SFT training script
│   ├── export.py                  # INT8 Q8_0 quantization exporter
│   ├── run.c                      # Reference C inference loop
│   └── runq.c                     # Reference INT8 quantized C runtime
├── chat.py                        # Interactive streaming CLI with telemetry & commands
├── eval_suite.py                  # Automated 26-prompt benchmark suite
├── stress_test_suite.py           # Aggressive stress test & boundary mapping suite
├── c_parity_test.py               # INT8 C-engine mathematical parity verifier
├── prepare_stage1.py              # TinyStories pre-training corpus extractor
├── prepare_stage2_sft.py          # High-density prompt-masked SFT dataset generator
├── train_tokenizer.py             # SentencePiece 1,024-token BPE trainer
├── pretokenize_stage1.py          # Binary dataset shard generator
├── build_firmware.bat             # ESP-IDF automated build utility
├── partitions.csv                 # 3.0 MB Factory partition table for ESP32
├── sdkconfig.defaults             # ESP32 PSRAM and CPU clock configuration
├── model_int8.bin                 # Compiled INT8 Q8_0 model payload (2,096,128 bytes)
├── tokenizer.bin                  # Compiled binary tokenizer table
├── eval_report.md                 # Benchmark evaluation report
├── stress_report.md               # Aggressive stress testing & boundary report
├── PROGRESS.md                    # Engineering progress log
└── plan.md                        # Master architectural blueprint
```

---

## 📜 License
This project is open-source and released under the [MIT License](LICENSE).
