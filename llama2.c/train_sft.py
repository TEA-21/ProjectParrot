"""
train_sft.py
============
Supervised Fine-Tuning (Stage 2) with Prompt-Masked Cross-Entropy Loss (ignore_index = -100)
for Project Parrot (~2.0M parameter micro-SLM).
Loads Stage 1 pre-trained base weights (out_stage1/ckpt.pt) and fine-tunes on
curated persona/greeting dialogue pairs with 100% gradient focus on bot responses.
"""

import math
import os
import sys
import time
import struct
import shutil
import random
import subprocess
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# Ensure output is unbuffered
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from model import Transformer, ModelArgs
from export import model_export

# ---------------------------------------------------------------------------
# SFT Hyperparameters
# ---------------------------------------------------------------------------
init_checkpoint = "out_stage1/ckpt.pt"
out_dir         = "out_stage2"
data_dir        = "data/tok1024_sft"

eval_interval   = 100
log_interval    = 50
eval_iters      = 15
always_save_checkpoint = True

batch_size      = 32
learning_rate   = 3e-4        # Optimal LR for prompt-masked micro-SLM fine-tuning
min_lr          = 2e-5
warmup_iters    = 100
max_iters       = 1200        # Comprehensive alignment iterations
weight_decay    = 0.01
beta1           = 0.9
beta2           = 0.95
grad_clip       = 1.0

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype  = "float32"

os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(1337)

# ---------------------------------------------------------------------------
# Load Prompt-Masked Dataset
# ---------------------------------------------------------------------------
print(f"[*] Loading prompt-masked dataset from '{data_dir}'...")
train_data = torch.load(os.path.join(data_dir, "train_masked.pt"))
val_data   = torch.load(os.path.join(data_dir, "val_masked.pt"))

train_x, train_y = train_data["x"], train_data["y"]
val_x, val_y     = val_data["x"], val_data["y"]

print(f"[+] Loaded {len(train_x):,} training samples and {len(val_x):,} validation samples.")

class MaskedTensorDataset(torch.utils.data.Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

train_dataset = MaskedTensorDataset(train_x, train_y)
val_dataset   = MaskedTensorDataset(val_x, val_y)

train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True, drop_last=True
)
val_loader = torch.utils.data.DataLoader(
    val_dataset, batch_size=batch_size, shuffle=False, drop_last=True
)

def get_infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch

train_iter = get_infinite_loader(train_loader)
val_iter   = get_infinite_loader(val_loader)

# ---------------------------------------------------------------------------
# Load Model & Stage 1 Weights
# ---------------------------------------------------------------------------
print(f"[*] Loading Stage 1 base checkpoint from '{init_checkpoint}'...")
checkpoint = torch.load(init_checkpoint, map_location=device)
model_args = checkpoint["model_args"]
gptconf = ModelArgs(**model_args)
model = Transformer(gptconf)

state_dict = checkpoint["model"]
unwanted_prefix = "_orig_mod."
for k in list(state_dict.keys()):
    if k.startswith(unwanted_prefix):
        state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

model.load_state_dict(state_dict)
model.to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"[+] Successfully loaded Stage 1 model ({total_params:,} parameters) onto {device}!")

# Fresh optimizer for SFT
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device)

def forward_all_logits(model_instance, tokens):
    """Forward pass producing full (batch_size, seq_len, vocab_size) logits."""
    _bsz, seqlen = tokens.shape
    h = model_instance.tok_embeddings(tokens)
    h = model_instance.dropout(h)
    freqs_cos = model_instance.freqs_cos[:seqlen]
    freqs_sin = model_instance.freqs_sin[:seqlen]

    for layer in model_instance.layers:
        h = layer(h, freqs_cos, freqs_sin)
    h = model_instance.norm(h)
    logits = model_instance.output(h) # (bsz, seqlen, vocab_size)
    return logits

# ---------------------------------------------------------------------------
# Loss Estimation & LR Schedule
# ---------------------------------------------------------------------------
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split, loader_iter in [("train", train_iter), ("val", val_iter)]:
        losses = []
        for _ in range(eval_iters):
            X, Y = next(loader_iter)
            X, Y = X.to(device), Y.to(device)
            logits = forward_all_logits(model, X)
            # Masked Cross-Entropy: ignore_index = -100
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), Y.view(-1), ignore_index=-100
            )
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out

def get_lr(it):
    if it < warmup_iters:
        return learning_rate * it / warmup_iters
    if it > max_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)

# ---------------------------------------------------------------------------
# SFT Training Loop
# ---------------------------------------------------------------------------
print(f"[*] Starting Prompt-Masked SFT Training (max_iters={max_iters}, lr={learning_rate}, batch_size={batch_size})...")
t0 = time.time()
best_val_loss = 1e9

for iter_num in range(max_iters + 1):
    lr = get_lr(iter_num)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    # Evaluation & Checkpointing
    if iter_num % eval_interval == 0 or iter_num == max_iters:
        losses = estimate_loss()
        print(f"Step {iter_num:4d}/{max_iters} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} | LR: {lr:.2e}")
        if losses["val"] < best_val_loss or always_save_checkpoint:
            best_val_loss = losses["val"]
            ckpt = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "model_args": model_args,
                "iter_num": iter_num,
                "best_val_loss": best_val_loss,
            }
            ckpt_path = os.path.join(out_dir, "ckpt.pt")
            torch.save(ckpt, ckpt_path)
            model_export(model, os.path.join(out_dir, "model.bin"), version=0)

        if iter_num == max_iters:
            break

    # Forward + Backward + Step
    X, Y = next(train_iter)
    X, Y = X.to(device), Y.to(device)

    logits = forward_all_logits(model, X)
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), Y.view(-1), ignore_index=-100)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if grad_clip != 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()

    # Logging
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0:
        print(f"Iter {iter_num:4d} | Masked Loss: {loss.item():.4f} | Step Time: {dt*1000:.1f}ms")

# Export INT8 model for ESP32
print(f"\n[+] SFT Training Completed! Best Val Loss: {best_val_loss:.4f}")
print(f"[*] Exporting INT8 quantized model for ESP32...")

int8_path = os.path.join(out_dir, "model_int8.bin")
subprocess.run([
    sys.executable, "export.py", int8_path,
    f"--checkpoint={os.path.join(out_dir, 'ckpt.pt')}",
    "--version=2"
], check=True)

# Copy to root and main/data/
shutil.copyfile(os.path.join(out_dir, "model.bin"), "model.bin")
shutil.copyfile(int8_path, "model_int8.bin")
if os.path.isdir(os.path.join("..", "main", "data")):
    shutil.copyfile(int8_path, os.path.join("..", "main", "data", "model.bin"))
if os.path.exists(os.path.join("..", "model.bin")):
    shutil.copyfile(os.path.join(out_dir, "model.bin"), os.path.join("..", "model.bin"))
if os.path.exists(os.path.join("..", "model_int8.bin")):
    shutil.copyfile(int8_path, os.path.join("..", "model_int8.bin"))

print(f"[+] Exported and synced model_int8.bin (INT8) and model.bin (FP32)!")
