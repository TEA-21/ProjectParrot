"""
train_dpo.py
============
Direct Preference Optimization (DPO) with SFT Regularization for Project Parrot (~2.0M Micro-SLM).

Optimizes student weights on preference pairs (y_w, y_l) against a frozen
Stage 2 SFT reference model (out_stage2/ckpt.pt). Combines DPO loss with auxiliary
SFT loss on winning tokens to prevent probability collapse and maintain fluency.
"""

import os
import sys
import math
import time
import struct
import shutil
import subprocess
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# Ensure line-buffered stdout
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# Add llama2.c directory to import model architecture
sys.path.insert(0, "llama2.c")
from model import ModelArgs, Transformer
from export import model_export

def parse_args():
    parser = argparse.ArgumentParser(description="DPO Training for Project Parrot")
    parser.add_argument("--steps", type=int, default=200, help="Number of DPO optimization steps")
    parser.add_argument("--lr", type=float, default=3e-5, help="Learning rate for policy optimizer")
    parser.add_argument("--beta", type=float, default=0.1, help="DPO implicit reward regularization weight")
    parser.add_argument("--sft_weight", type=float, default=0.5, help="Auxiliary SFT cross-entropy loss weight on y_w")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size per step")
    parser.add_argument("--session", type=int, default=1, help="Current macro-evaluation session index")
    parser.add_argument("--data_file", type=str, default="dpo_pairs.pt", help="Path to tokenized DPO preference pairs")
    parser.add_argument("--out_dir", type=str, default="out_dpo", help="Output directory for policy checkpoints")
    parser.add_argument("--ref_ckpt", type=str, default="llama2.c/out_stage2/ckpt.pt", help="Frozen reference SFT checkpoint")
    return parser.parse_args()

def forward_all_logits(model_instance, tokens):
    """Forward pass computing full (batch_size, seq_len, vocab_size) logits."""
    _bsz, seqlen = tokens.shape
    h = model_instance.tok_embeddings(tokens)
    h = model_instance.dropout(h)
    freqs_cos = model_instance.freqs_cos[:seqlen]
    freqs_sin = model_instance.freqs_sin[:seqlen]

    for layer in model_instance.layers:
        h = layer(h, freqs_cos, freqs_sin)
    h = model_instance.norm(h)
    logits = model_instance.output(h)
    return logits

def get_batch_logps(logits, labels, mask):
    """
    Computes sum of log-probabilities for completion tokens in causal LM.
    logits: (B, T, V)
    labels: (B, T)
    mask:   (B, T) - 1.0 on completion tokens, 0.0 on prompt and padding
    """
    shifted_logits = logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    shifted_mask = mask[:, 1:]

    log_probs = F.log_softmax(shifted_logits, dim=-1)
    per_token_logps = torch.gather(log_probs, dim=2, index=shifted_labels.unsqueeze(2)).squeeze(2)

    # Sum log probabilities solely over completion tokens
    seq_logps = (per_token_logps * shifted_mask).sum(dim=-1)
    return seq_logps

def main():
    args = parse_args()
    print("=" * 75)
    print(f"  PROJECT PARROT - STABILIZED DPO TRAINING (Session #{args.session})")
    print("=" * 75)
    print(f"[*] Steps: {args.steps} | LR: {args.lr:.2e} | Beta: {args.beta} | SFT Weight: {args.sft_weight} | Batch: {args.batch_size}")
    print(f"[*] Output Dir: '{args.out_dir}'")

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cpu"

    # 1. Load Dataset
    if not os.path.exists(args.data_file):
        raise FileNotFoundError(f"DPO dataset '{args.data_file}' not found. Run generate_dpo_ollama.py first.")

    dpo_data = torch.load(args.data_file)
    x_w = dpo_data["x_w"]
    x_l = dpo_data["x_l"]
    mask_w = dpo_data["mask_w"]
    mask_l = dpo_data["mask_l"]
    n_pairs = len(x_w)
    print(f"[+] Loaded {n_pairs:,} preference pairs (Teacher: {dpo_data.get('teacher_model', 'default')})")

    # 2. Load Frozen Reference Model (pi_ref)
    print(f"[*] Loading frozen reference model from '{args.ref_ckpt}'...")
    ref_ckpt = torch.load(args.ref_ckpt, map_location=device)
    gptconf = ModelArgs(**ref_ckpt["model_args"])
    ref_model = Transformer(gptconf)

    ref_state = ref_ckpt["model"]
    unwanted_prefix = "_orig_mod."
    for k in list(ref_state.keys()):
        if k.startswith(unwanted_prefix):
            ref_state[k[len(unwanted_prefix):]] = ref_state.pop(k)

    ref_model.load_state_dict(ref_state, strict=False)
    ref_model.eval()
    ref_model.to(device)
    for p in ref_model.parameters():
        p.requires_grad = False

    # 3. Load Policy Model (pi_theta) - initialize fresh from Stage 2 base to avoid runaway drift
    init_policy_ckpt = args.ref_ckpt
    print(f"[*] Initializing policy model from base checkpoint '{init_policy_ckpt}'...")
    pol_ckpt = torch.load(init_policy_ckpt, map_location=device)
    policy_model = Transformer(gptconf)

    pol_state = pol_ckpt["model"]
    for k in list(pol_state.keys()):
        if k.startswith(unwanted_prefix):
            pol_state[k[len(unwanted_prefix):]] = pol_state.pop(k)

    policy_model.load_state_dict(pol_state, strict=False)
    policy_model.train()
    policy_model.to(device)

    # 4. Optimizer & LR Schedule
    optimizer = policy_model.configure_optimizers(
        weight_decay=0.01, learning_rate=args.lr, betas=(0.9, 0.95), device_type=device
    )

    def get_lr(step):
        warmup = 20
        if step < warmup:
            return args.lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * 0.2 + 0.5 * (args.lr - args.lr * 0.2) * (1.0 + math.cos(math.pi * progress))

    # 5. DPO Training Loop
    indices = np.arange(n_pairs)
    t0 = time.time()

    print("\n[*] Starting DPO optimization steps...")
    for step in range(1, args.steps + 1):
        cur_lr = get_lr(step)
        for param_group in optimizer.param_groups:
            param_group["lr"] = cur_lr

        # Sample batch
        batch_idx = np.random.choice(indices, size=args.batch_size, replace=False)
        bx_w = x_w[batch_idx].to(device)
        bx_l = x_l[batch_idx].to(device)
        bm_w = mask_w[batch_idx].to(device)
        bm_l = mask_l[batch_idx].to(device)

        # Policy forward
        pol_logits_w = forward_all_logits(policy_model, bx_w)
        pol_logits_l = forward_all_logits(policy_model, bx_l)

        pol_logps_w = get_batch_logps(pol_logits_w, bx_w, bm_w)
        pol_logps_l = get_batch_logps(pol_logits_l, bx_l, bm_l)

        # Reference forward (no grad)
        with torch.no_grad():
            ref_logits_w = forward_all_logits(ref_model, bx_w)
            ref_logits_l = forward_all_logits(ref_model, bx_l)

            ref_logps_w = get_batch_logps(ref_logits_w, bx_w, bm_w)
            ref_logps_l = get_batch_logps(ref_logits_l, bx_l, bm_l)

        # DPO Loss
        pi_logratios = pol_logps_w - pol_logps_l
        ref_logratios = ref_logps_w - ref_logps_l
        logits = args.beta * (pi_logratios - ref_logratios)
        dpo_loss = -F.logsigmoid(logits).mean()

        # Auxiliary SFT Cross-Entropy Loss on Winner Completion Tokens
        targets_w = bx_w.clone()
        targets_w[bm_w == 0] = -100
        sft_loss = F.cross_entropy(
            pol_logits_w[:, :-1, :].reshape(-1, pol_logits_w.size(-1)),
            targets_w[:, 1:].reshape(-1),
            ignore_index=-100
        )

        total_loss = dpo_loss + args.sft_weight * sft_loss

        # Telemetry
        chosen_rewards = args.beta * (pol_logps_w - ref_logps_w).detach()
        rejected_rewards = args.beta * (pol_logps_l - ref_logps_l).detach()
        reward_margin = (chosen_rewards - rejected_rewards).mean().item()
        reward_acc = (chosen_rewards > rejected_rewards).float().mean().item()

        # Backward & Step
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0)
        optimizer.step()

        # Logging
        if step % 25 == 0 or step == args.steps:
            dt = (time.time() - t0) * 1000.0 / step
            print(f"Step {step:4d}/{args.steps} | DPO Loss: {dpo_loss.item():.4f} | SFT Loss: {sft_loss.item():.4f} | Margin: {reward_margin:+.4f} | Preference Acc: {reward_acc*100:5.1f}% | LR: {cur_lr:.2e} | Step Time: {dt:.1f}ms")

    # 6. Save Checkpoint & Export Quantized Binary
    ckpt_save_path = os.path.join(args.out_dir, "ckpt.pt")
    torch.save({
        "model": policy_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_args": ref_ckpt["model_args"],
        "session": args.session,
        "final_dpo_loss": dpo_loss.item(),
        "final_sft_loss": sft_loss.item(),
        "final_margin": reward_margin,
        "final_acc": reward_acc
    }, ckpt_save_path)

    # Export FP32 & INT8
    model_export(policy_model, os.path.join(args.out_dir, "model.bin"), version=0)

    int8_path = os.path.join(args.out_dir, "model_int8.bin")
    subprocess.run([
        sys.executable, "llama2.c/export.py", int8_path,
        f"--checkpoint={ckpt_save_path}",
        "--version=2"
    ], check=True)

    # Sync binaries to root and main/data/
    shutil.copyfile(os.path.join(args.out_dir, "model.bin"), "model.bin")
    shutil.copyfile(int8_path, "model_int8.bin")
    if os.path.isdir("main/data"):
        shutil.copyfile(int8_path, "main/data/model.bin")

    print(f"\n[+] DPO Session #{args.session} Completed!")
    print(f"    - Final DPO Loss : {dpo_loss.item():.4f}")
    print(f"    - Final SFT Loss : {sft_loss.item():.4f}")
    print(f"    - Reward Margin  : {reward_margin:+.4f}")
    print(f"    - Preference Acc : {reward_acc*100:.1f}%")
    print(f"    - Synced INT8 payload to 'model_int8.bin' and 'main/data/model.bin'")
    print("=" * 75)

if __name__ == "__main__":
    main()
