"""
chat.py
=======
Interactive Streaming CLI for Project Parrot (~2.0M parameter Micro-SLM).

Features:
- Real-time token streaming (typewriter effect)
- Turn telemetry (tokens generated, latency, tokens/sec)
- In-chat commands:
    /reset       - Clear conversation context history
    /temp <val>  - Dynamically adjust sampling temperature (e.g. /temp 0.2)
    /stats       - Display model architecture, parameter count, and memory budget
    /help        - Display available commands
    exit / quit  - Exit the chat session
"""

import os
import sys
import time
import torch
import sentencepiece as spm

# Ensure line-buffered / unbuffered stdout for smooth streaming
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# Add llama2.c directory to import model architecture
sys.path.insert(0, "llama2.c")
from model import ModelArgs, Transformer

CHECKPOINT_PATH = "out_dpo/ckpt.pt" if os.path.exists("out_dpo/ckpt.pt") else "llama2.c/out_stage2/ckpt.pt"
TOKENIZER_PATH = "tok1024.model"
DEFAULT_TEMP = 0.1
MAX_NEW_TOKENS = 64
MAX_HISTORY_CHARS = 240

def print_banner():
    print("=" * 65)
    print("  PROJECT PARROT (ESP32 Edition) - INTERACTIVE STREAMING CLI")
    print("=" * 65)
    print("Commands:")
    print("  /reset       - Clear conversation history")
    print("  /temp <val>  - Change sampling temperature (current: 0.1)")
    print("  /stats       - Display model architecture and memory stats")
    print("  /help        - Show this help message")
    print("  exit / quit  - Leave the chat")
    print("=" * 65)
    print()

def main():
    print_banner()

    # 1. Load Tokenizer
    if not os.path.exists(TOKENIZER_PATH):
        print(f"[!] Error: Tokenizer model '{TOKENIZER_PATH}' not found!")
        return

    sp = spm.SentencePieceProcessor(model_file=TOKENIZER_PATH)
    bos_id = sp.bos_id() # 1
    eos_id = sp.piece_to_id("<eos>") # 5
    user_id = sp.piece_to_id("<user>") # 3
    bot_id = sp.piece_to_id("<bot>") # 4

    # 2. Load Model
    device = "cpu"
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"[!] Error: Model checkpoint '{CHECKPOINT_PATH}' not found!")
        return

    print(f"[*] Loading model from '{CHECKPOINT_PATH}'...")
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
    temperature = DEFAULT_TEMP
    chat_history = ""

    print(f"[+] Loaded ~{total_params/1e6:.2f}M parameter model ({total_params:,} exact parameters).")
    print(f"[+] Sampling temperature set to: {temperature}")
    print("[+] Ready! Enter your message below:\n")

    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue

            # Command: exit
            if user_input.lower() in ["exit", "quit", "q"]:
                print("\nGoodbye!")
                break

            # Command: /reset
            if user_input.lower() == "/reset":
                chat_history = ""
                print("[*] Conversational context history reset!\n")
                continue

            # Command: /help
            if user_input.lower() == "/help":
                print_banner()
                continue

            # Command: /stats
            if user_input.lower() == "/stats":
                print("\n" + "-" * 55)
                print("  Model Architecture & Memory Stats:")
                print(f"  - Parameters      : {total_params:,} (~1.97M)")
                print(f"  - Layers          : {gptconf.n_layers}")
                print(f"  - Embedding Dim   : {gptconf.dim}")
                print(f"  - Attention Heads : {gptconf.n_heads} (head_dim = {gptconf.dim // gptconf.n_heads})")
                print(f"  - Hidden Dim (FFN): {gptconf.hidden_dim}")
                print(f"  - Vocab Size      : {gptconf.vocab_size} tokens")
                print(f"  - Context Window  : {gptconf.max_seq_len} tokens")
                print(f"  - INT8 Footprint  : 2.00 MB (Flash/PSRAM)")
                print(f"  - Current Temp    : {temperature}")
                print(f"  - History Buffer  : {len(chat_history)} chars")
                print("-" * 55 + "\n")
                continue

            # Command: /temp <val>
            if user_input.lower().startswith("/temp"):
                parts = user_input.split()
                if len(parts) >= 2:
                    try:
                        new_temp = float(parts[1])
                        if new_temp <= 0.0:
                            new_temp = 1e-4
                        temperature = new_temp
                        print(f"[*] Temperature updated to: {temperature:.2f}\n")
                    except ValueError:
                        print("[!] Usage: /temp <float> (e.g. /temp 0.2)\n")
                else:
                    print(f"[*] Current temperature is: {temperature:.2f}\n")
                continue

            # Append new user turn to rolling history
            chat_history += f" <user> {user_input} <bot>"

            # Truncate oldest turns if exceeding context limit
            if len(chat_history) > MAX_HISTORY_CHARS:
                chat_history = chat_history[-MAX_HISTORY_CHARS:]
                if "<user>" in chat_history:
                    chat_history = "<user>" + chat_history.split("<user>", 1)[1]

            prompt_text = chat_history.strip()
            prompt_tokens = [bos_id] + sp.encode(prompt_text)
            x = torch.tensor([prompt_tokens], dtype=torch.long, device=device)

            sys.stdout.write("Bot: ")
            sys.stdout.flush()

            generated_tokens = []
            prev_piece_len = 0
            t_start = time.perf_counter()

            with torch.no_grad():
                for _ in range(MAX_NEW_TOKENS):
                    logits = model(x)
                    next_token_logits = logits[0, -1, :] / max(temperature, 1e-5)
                    probs = torch.softmax(next_token_logits, dim=-1)

                    if temperature < 0.05:
                        next_token = torch.argmax(probs).item()
                    else:
                        next_token = torch.multinomial(probs, num_samples=1).item()

                    if next_token in [eos_id, user_id]:
                        break

                    generated_tokens.append(next_token)
                    x = torch.cat([x, torch.tensor([[next_token]], dtype=torch.long, device=device)], dim=1)

                    # Decode currently generated text for streaming
                    current_text = sp.decode(generated_tokens)
                    if len(current_text) > prev_piece_len:
                        new_chunk = current_text[prev_piece_len:]
                        sys.stdout.write(new_chunk)
                        sys.stdout.flush()
                        prev_piece_len = len(current_text)

            t_end = time.perf_counter()
            elapsed_sec = t_end - t_start
            num_tokens = len(generated_tokens)
            speed = num_tokens / elapsed_sec if elapsed_sec > 0 else 0.0

            sys.stdout.write("\n")
            sys.stdout.flush()

            bot_reply = sp.decode(generated_tokens).strip()
            bot_reply = bot_reply.split("<user>")[0].split("<bot>")[0].split("<eos>")[0].strip()

            # Append bot turn to memory
            chat_history += f" {bot_reply} <eos>"

            # Print performance telemetry
            print(f"     [{num_tokens} tokens in {elapsed_sec*1000.0:.1f}ms | {speed:.1f} tok/s]\n")

        except KeyboardInterrupt:
            print("\nExiting chat...")
            break

if __name__ == "__main__":
    main()