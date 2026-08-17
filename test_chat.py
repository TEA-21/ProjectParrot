"""
test_chat.py
============
Automated local evaluation of the fine-tuned Project Parrot micro-SLM.
Tests conversational identity, greetings, and small-talk at temperature=0.1.
"""

import sys
import torch
from contextlib import nullcontext
import sentencepiece as spm

# Add llama2.c directory to import model architecture
sys.path.insert(0, "llama2.c")
from model import ModelArgs, Transformer

CHECKPOINT_PATH = "llama2.c/out_stage2/ckpt.pt"
TOKENIZER_PATH = "tok1024.model"
TEMPERATURE = 0.1
MAX_NEW_TOKENS = 32

def run_chat_eval():
    print("=" * 60)
    print("  PROJECT PARROT (ESP32 Edition) - LOCAL EVALUATION")
    print("=" * 60)

    # 1. Load Tokenizer
    sp = spm.SentencePieceProcessor(model_file=TOKENIZER_PATH)
    bos_id = sp.bos_id() # 1
    eos_id = sp.piece_to_id("<eos>") # 5

    # 2. Load Model
    device = "cpu"
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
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

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[+] Loaded model ({total_params:,} parameters) from '{CHECKPOINT_PATH}'")
    print(f"[+] Sampling temperature: {TEMPERATURE}\n")

    test_prompts = [
        "Who are you?",
        "What is your name?",
        "What hardware are you running on?",
        "What can you do?",
        "Hello!",
        "Good morning!",
        "How are you?",
        "Thank you!",
        "Tell me a short story."
    ]

    results = []
    for user_input in test_prompts:
        prompt_text = f"<user> {user_input} <bot>"
        token_ids = [bos_id] + sp.encode(prompt_text)
        x = torch.tensor([token_ids], dtype=torch.long, device=device)

        generated_ids = []
        with torch.no_grad():
            for _ in range(MAX_NEW_TOKENS):
                logits = model(x)
                next_token_logits = logits[0, -1, :] / TEMPERATURE
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.argmax(probs).item() # deterministic greedy at low temp

                if next_token == eos_id or next_token == sp.piece_to_id("<user>"):
                    break

                generated_ids.append(next_token)
                x = torch.cat([x, torch.tensor([[next_token]], dtype=torch.long, device=device)], dim=1)

        response = sp.decode(generated_ids).strip()
        print(f"You : {user_input}")
        print(f"Bot : {response}")
        print("-" * 60)
        results.append((user_input, response))

    return results

if __name__ == "__main__":
    run_chat_eval()
