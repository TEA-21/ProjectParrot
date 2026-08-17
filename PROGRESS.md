# Project Parrot (ESP32 Edition) Progress Tracker

## Current Active Phase
**Phase 7: Aggressive Stress-Testing & Boundary Mapping** (Completed & Documented)

## Completed Steps & Exact Techniques/Libraries Used
1. **Workspace Sanitization (Phase 0)**: Removed legacy datasets, text files, model binaries, generator scripts, and old checkpoints.
2. **Stage 1 Corpus Extraction (`prepare_stage1.py`)**:
   - Streamed ~10 MB (~2.5M words / 12,301 stories) from `roneneldan/TinyStories` via `requests` and `re`.
   - Saved clean raw text corpus to `tinystories_subset.txt`.
3. **Custom BPE Tokenizer Training (`train_tokenizer.py`)**:
   - Trained SentencePiece BPE tokenizer with `vocab_size=1024` on `tinystories_subset.txt`.
   - Configured special tokens: `<unk>` (0), `<s>` (1), `</s>` (2), `<user>` (3), `<bot>` (4), `<eos>` (5).
   - Exported `tok1024.model`, `tok1024.vocab`, and C-engine binary format `tokenizer.bin` (cloned to `tok1024.bin`, `llama2.c/tokenizer.bin`, `llama2.c/data/tok1024.bin`, and `main/data/tokenizer.bin`).
4. **Dataset Pre-tokenization (`pretokenize_stage1.py`)**:
   - Encoded stories with BOS tokens into flat `uint16` binary datasets with a 95/5 split.
   - Generated `train.bin` (3,113,185 tokens, 5.94 MB) and `val.bin` (163,048 tokens, 0.31 MB).
5. **Stage 1 Foundational Pre-training (`llama2.c/train.py`)**:
   - Trained ~1.97M parameter Transformer from scratch (`dim=192`, `n_layers=4`, `n_heads=6`, `hidden_dim=512`, `vocab_size=1024`, `seq_len=128`).
   - Ran 2,500 iterations (batch size = 32, total ~10.24M tokens processed).
   - Final train loss: `1.7956`, val loss: `1.9123`.
6. **Prompt-Masked SFT Overhaul (`prepare_stage2_sft.py` & `llama2.c/train_sft.py`)**:
   - Synthesized 12,500 high-density training pairs strictly focused on Project Parrot persona, ESP32 hardware facts, greetings, courtesies, and QA.
   - Applied target prompt loss masking (`ignore_index = -100` on `<user> ... <bot>` prompt tokens and padding).
   - Trained for 1,200 iterations with target-masked cross-entropy at $\text{LR} = 3 \times 10^{-4}$ decaying to $2 \times 10^{-5}$.
   - Validation loss converged to **`0.0025`** with 100% adherence to the Project Parrot persona and clean turn termination (`<eos>`).
7. **INT8 Quantization & Binary Sync**:
   - Exported INT8 quantized model (`model_int8.bin`, Version 2 header, **2.00 MB / 2,096,128 bytes**).
   - Synchronized binary payloads to `main/data/` for flash linking.
8. **Automated Benchmark Suite (`eval_suite.py`)**:
   - Evaluated 26 test prompts across 4 categories (Identity, Greetings, QA/Math, Out-of-Domain).
   - Average token throughput: **277.2 tok/s** on host CPU.
   - Exported comprehensive report to `eval_report.md`.
9. **Interactive Streaming CLI (`chat.py`)**:
   - Real-time token streaming with typewriter effect.
   - Turn latency and tokens/sec telemetry.
   - In-chat dynamic commands (`/reset`, `/temp <val>`, `/stats`, `/help`).
10. **C-Engine Parity Verification (`c_parity_test.py`)**:
    - Verified INT8 Q8_0 binary format and mathematical consistency against PyTorch reference.
11. **Aggressive Stress-Testing & Boundary Mapping (`stress_test_suite.py`)**:
    - Evaluated 5 stress domains: Colloquialisms, 10-turn Context Saturation (128-token overflow), OOD STEM/Coding, Adversarial Prompt Injection, and Syntax Abuse/Emojis.
    - Verified 100% resistance to prompt injection and identity hijacking.
    - Exported full findings and boundary mapping to `stress_report.md`.

## Files Created or Modified
- `stress_test_suite.py` (Aggressive stress testing harness)
- `stress_report.md` (Detailed stress test findings and boundary report)
- `eval_suite.py` (Standard benchmark suite)
- `eval_report.md` (Standard evaluation report)
- `chat.py` (Streaming CLI with commands & telemetry)
- `c_parity_test.py` (INT8 C-engine parity test)
- `build_firmware.bat` (ESP-IDF automated build utility)
- `ProjectParrot/ProjectParrot.ino` (Arduino ESP32 wrapper sketch)
- `PROGRESS.md` (Updated)

## How to Run Stress Testing & Evaluation
- **Aggressive Stress Test Suite**:
  ```powershell
  python stress_test_suite.py
  ```
- **Standard Benchmark Suite**:
  ```powershell
  python eval_suite.py
  ```
- **Interactive Chat**:
  ```powershell
  python chat.py
  ```

## Next Immediate Action
- Flash the compiled firmware payload to the ESP32 board once hardware arrives via ESP-IDF (`build_firmware.bat` / `idf.py flash monitor`) or Arduino IDE (`ProjectParrot.ino`).
