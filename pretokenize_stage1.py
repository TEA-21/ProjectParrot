"""
pretokenize_stage1.py
=====================
Pre-tokenize tinystories_subset.txt using tok1024.model.
Generates train.bin and val.bin (uint16 binary format) with a 95/5 train/val split.
"""

import os
import shutil
import numpy as np
import sentencepiece as spm
from tqdm import tqdm

INPUT_TXT = "tinystories_subset.txt"
MODEL_PATH = "tok1024.model"
VAL_SPLIT_RATIO = 0.05 # 5% for validation

def pretokenize():
    print(f"[*] Loading SentencePiece model from '{MODEL_PATH}'...")
    sp = spm.SentencePieceProcessor(model_file=MODEL_PATH)
    bos_id = sp.bos_id() # 1
    eos_id = sp.eos_id() # 2

    assert os.path.exists(INPUT_TXT), f"Input file '{INPUT_TXT}' not found!"

    print(f"[*] Reading and tokenizing '{INPUT_TXT}'...")
    with open(INPUT_TXT, "r", encoding="utf-8") as f:
        content = f.read()

    # Split into individual stories (separated by double newlines)
    raw_stories = [s.strip() for s in content.split("\n\n") if s.strip()]
    print(f"[*] Found {len(raw_stories):,} stories to tokenize.")

    # Split stories into train and val
    val_count = max(1, int(len(raw_stories) * VAL_SPLIT_RATIO))
    train_count = len(raw_stories) - val_count

    val_stories = raw_stories[:val_count]
    train_stories = raw_stories[val_count:]

    print(f"[*] Train set: {train_count:,} stories | Val set: {val_count:,} stories")

    def encode_stories(story_list, desc):
        all_tokens = []
        for story in tqdm(story_list, desc=desc):
            # Prepend BOS token (1) for each story
            tokens = [bos_id] + sp.encode(story)
            all_tokens.extend(tokens)
        return np.array(all_tokens, dtype=np.uint16)

    train_tokens = encode_stories(train_stories, "Tokenizing Train")
    val_tokens = encode_stories(val_stories, "Tokenizing Val")

    # Save to disk as flat uint16 binary files
    train_bin_path = "train.bin"
    val_bin_path = "val.bin"

    with open(train_bin_path, "wb") as f:
        f.write(train_tokens.tobytes())
    with open(val_bin_path, "wb") as f:
        f.write(val_tokens.tobytes())

    print(f"\n[+] Created '{train_bin_path}':")
    print(f"    - Tokens: {len(train_tokens):,}")
    print(f"    - Size:   {os.path.getsize(train_bin_path) / (1024*1024):.2f} MB")

    print(f"[+] Created '{val_bin_path}':")
    print(f"    - Tokens: {len(val_tokens):,}")
    print(f"    - Size:   {os.path.getsize(val_bin_path) / (1024*1024):.2f} MB")

    # Copy to llama2.c/data/tok1024/ for compatibility with llama2.c data loader
    tok1024_dir = os.path.join("llama2.c", "data", "tok1024")
    os.makedirs(tok1024_dir, exist_ok=True)
    shutil.copyfile(val_bin_path, os.path.join(tok1024_dir, "00_val.bin"))
    shutil.copyfile(train_bin_path, os.path.join(tok1024_dir, "01_train.bin"))
    print(f"[+] Cloned to '{tok1024_dir}/00_val.bin' and '01_train.bin'")

if __name__ == "__main__":
    pretokenize()
