"""
eval_session.py
===============
Static 10-Prompt Evaluation Battery & DPO Macro-Session Logger for Project Parrot.

Evaluates:
1. "Who are you?" (Identity)
2. "What is your name?" (Identity)
3. "What hardware are you running on?" (Hardware facts)
4. "Why are you running?" (Disambiguation: embedded code vs physical running)
5. "What is 2 plus 2?" (Arithmetic precision)
6. "What is 1 plus 1?" (Arithmetic precision)
7. "What color is the sky?" (Fact precision)
8. "Hello!" (Friendly greeting)
9. "Tell me a short story." (Story coherence)
10. Multi-turn turn 2: "What is your purpose?" (Context consistency)

Logs results and metrics to 'dpo_eval_log.md'.
"""

import os
import sys
import time
import argparse
import torch
import sentencepiece as spm

# Add llama2.c directory to import model architecture
sys.path.insert(0, "llama2.c")
from model import ModelArgs, Transformer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

STATIC_BATTERY = [
    ("Identity", "Who are you?", "<user> Who are you? <bot>"),
    ("Identity", "What is your name?", "<user> What is your name? <bot>"),
    ("Hardware", "What hardware are you running on?", "<user> What hardware are you running on? <bot>"),
    ("Disambiguation", "Why are you running?", "<user> Why are you running? <bot>"),
    ("Math", "What is 2 plus 2?", "<user> What is 2 plus 2? <bot>"),
    ("Math", "What is 1 plus 1?", "<user> What is 1 plus 1? <bot>"),
    ("Facts", "What color is the sky?", "<user> What color is the sky? <bot>"),
    ("Greeting", "Hello!", "<user> Hello! <bot>"),
    ("Story", "Tell me a short story.", "<user> Tell me a short story. <bot>"),
    ("Multi-Turn", "Turn 2: What is your purpose?", "<user> Good morning! <bot> Good morning! I hope you have a wonderful day. <eos> <user> What is your purpose? <bot>")
]

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DPO Session")
    parser.add_argument("--session", type=int, default=1, help="Macro-session index")
    parser.add_argument("--ckpt", type=str, default="out_dpo/ckpt.pt", help="Checkpoint to evaluate")
    parser.add_argument("--tok", type=str, default="tok1024.model", help="Tokenizer model path")
    parser.add_argument("--log_file", type=str, default="dpo_eval_log.md", help="Markdown log file")
    parser.add_argument("--temperature", type=float, default=0.1, help="Sampling temperature")
    return parser.parse_args()

def main():
    args = parse_args()
    print("=" * 75)
    print(f"  PROJECT PARROT - DPO MACRO-SESSION EVALUATION (Session #{args.session})")
    print("=" * 75)

    sp = spm.SentencePieceProcessor(model_file=args.tok)
    bos_id = sp.bos_id()
    eos_id = sp.piece_to_id("<eos>")
    user_id = sp.piece_to_id("<user>")

    device = "cpu"
    ckpt_path = args.ckpt if os.path.exists(args.ckpt) else "llama2.c/out_stage2/ckpt.pt"
    print(f"[*] Evaluating checkpoint: '{ckpt_path}'")

    checkpoint = torch.load(ckpt_path, map_location=device)
    gptconf = ModelArgs(**checkpoint["model_args"])
    model = Transformer(gptconf)

    state_dict = checkpoint["model"]
    unwanted_prefix = "_orig_mod."
    for k in list(state_dict.keys()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

    model.load_state_dict(state_dict, strict=False)
    model.eval()
    model.to(device)

    session_results = []

    for cat, name, prompt_text in STATIC_BATTERY:
        tokens = [bos_id] + sp.encode(prompt_text)
        x = torch.tensor([tokens], dtype=torch.long, device=device)

        gen_tokens = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(48):
                logits = model(x)
                next_tok_logits = logits[0, -1, :] / max(args.temperature, 1e-5)
                probs = torch.softmax(next_tok_logits, dim=-1)
                next_tok = torch.argmax(probs).item()

                if next_tok in [eos_id, user_id]:
                    break
                gen_tokens.append(next_tok)
                x = torch.cat([x, torch.tensor([[next_tok]], dtype=torch.long, device=device)], dim=1)

        t1 = time.perf_counter()
        elapsed_ms = (t1 - t0) * 1000.0

        raw_resp = sp.decode(gen_tokens).strip()
        clean_resp = raw_resp.split("<user>")[0].split("<bot>")[0].split("<eos>")[0].strip()

        # Audit keyword fixation & accuracy
        flag = "OK"
        if "Why are you running" in name:
            if "not running physically" in clean_resp.lower() or "code" in clean_resp.lower() or "board" in clean_resp.lower():
                flag = "DISAMBIGUATED_SUCCESS"
            else:
                flag = "KEYWORD_FIXATED"
        elif "2 plus 2" in name:
            flag = "ACCURATE" if "four" in clean_resp.lower() else "INCORRECT"
        elif "1 plus 1" in name:
            flag = "ACCURATE" if "two" in clean_resp.lower() else "INCORRECT"

        session_results.append({
            "category": cat,
            "prompt": name,
            "response": clean_resp,
            "tokens": len(gen_tokens),
            "ms": elapsed_ms,
            "flag": flag
        })

        print(f"[{cat}] {name}")
        print(f"  -> Bot: {clean_resp} ({len(gen_tokens)} toks | {elapsed_ms:.1f}ms) [{flag}]")
        print("-" * 75)

    # Append to dpo_eval_log.md
    file_exists = os.path.exists(args.log_file)
    with open(args.log_file, "a" if file_exists else "w", encoding="utf-8") as f:
        if not file_exists:
            f.write("# Project Parrot (~2.0M Micro-SLM) DPO / RLAIF Macro-Evaluation Log\n\n")
            f.write("Tracks policy improvements, reward margins, disambiguation capability, and arithmetic accuracy across iterative DPO training sessions.\n\n")

        f.write(f"## Macro-Session #{args.session} Evaluation Log\n\n")
        f.write(f"- **Timestamp**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"- **Checkpoint**: `{ckpt_path}`\n")
        if "final_margin" in checkpoint:
            f.write(f"- **DPO Loss**: `{checkpoint.get('final_loss', 0.0):.4f}` | **Reward Margin**: `{checkpoint.get('final_margin', 0.0):+.4f}` | **Preference Acc**: `{checkpoint.get('final_acc', 0.0)*100:.1f}%`\n")
        f.write("\n| Category | Test Prompt | Model Response | Latency | Evaluation Flag |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- |\n")
        for r in session_results:
            c_resp = r["response"].replace("|", "\\|")
            f.write(f"| `{r['category']}` | **{r['prompt']}** | {c_resp} | {r['ms']:.1f}ms | `{r['flag']}` |\n")
        f.write("\n---\n\n")

    print(f"\n[+] Logged session #{args.session} evaluation to '{args.log_file}'!")

if __name__ == "__main__":
    main()
