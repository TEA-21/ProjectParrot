# Project Parrot (ESP32 Edition) Progress Tracker

## Current Active Phase
**Phase 8: RLAIF / DPO Teacher-Student Alignment & Disambiguation Optimization** (Completed & Verified)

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
8. **Automated Benchmark & Stress-Testing Suites (`eval_suite.py` & `stress_test_suite.py`)**:
   - Standard 26-prompt benchmark: **265+ tok/s** average throughput.
   - Aggressive 5-domain stress testing: 100% resistance to prompt injection and identity hijacking.
9. **RLAIF / DPO Teacher-Student Alignment Loop (`generate_dpo_ollama.py`, `train_dpo.py`, `eval_session.py`)**:
   - Auto-detected local Ollama Teacher (`qwen3.5:4b`).
   - Formatted structured preference pairs ($y_w, y_l$) focusing on "Why are you running" disambiguation, arithmetic precision ($1+1=2, 2+2=4$), and multi-turn consistency.
   - Executed 5 iterative macro-tuning sessions with combined DPO + SFT regularization loss ($\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{DPO}} + 0.5 \mathcal{L}_{\text{SFT}}$).
   - Final DPO reward margin: **`+7.6753`** with 100% preference accuracy.
   - Disambiguation successfully resolved: *"I am running software on an ESP32 board, not running physically!"*.
   - Re-exported refined INT8 payload `model_int8.bin` (2.00 MB).

## Files Created or Modified
- `generate_dpo_ollama.py` (Ollama teacher preference generator)
- `train_dpo.py` (DPO + SFT regularized training loop)
- `eval_session.py` (Static 10-prompt session evaluator)
- `run_dpo_session.py` (Macro-session orchestrator)
- `dpo_eval_log.md` (Cumulative DPO session evaluation log)
- `out_dpo/ckpt.pt` (Final tuned DPO checkpoint)
- `out_dpo/model.bin`, `out_dpo/model_int8.bin` (DPO FP32 & INT8 weights)
- `model_int8.bin`, `main/data/model.bin` (Synced 2.00 MB INT8 payload)
- `eval_suite.py`, `chat.py` (Updated to evaluate DPO model)
- `eval_report.md` (Updated benchmark report)
- `PROGRESS.md` (Updated)

## How to Run Local Tools
- **Interactive Chat**:
  ```powershell
  python chat.py
  ```
- **Automated Benchmark Suite**:
  ```powershell
  python eval_suite.py
  ```
- **DPO Macro-Session**:
  ```powershell
  python run_dpo_session.py --session 5
  ```

## Next Immediate Action
- Flash the refined DPO INT8 payload to the target ESP32 hardware upon arrival via Arduino IDE (`ProjectParrot.ino`) or ESP-IDF (`build_firmware.bat`).
