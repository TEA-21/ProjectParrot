"""
prepare_stage1.py
=================
Download and extract a curated ~2.5M token subset of TinyStories
for Project Parrot Stage 1 Foundational Pre-training.
"""

import os
import re
import sys
import requests
from tqdm import tqdm

TARGET_TOKENS = 2_500_000
APPROX_CHARS_PER_TOKEN = 4.0
TARGET_CHARS = int(TARGET_TOKENS * APPROX_CHARS_PER_TOKEN) # ~10 MB

OUTPUT_FILE = "tinystories_subset.txt"
URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
FALLBACK_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"

def download_and_extract():
    print(f"[*] Target corpus: ~{TARGET_TOKENS:,} tokens (~{TARGET_CHARS / (1024*1024):.2f} MB)")
    print(f"[*] Streaming from {URL} ...")

    try:
        response = requests.get(URL, stream=True, timeout=30)
        if response.status_code != 200:
            print(f"[!] Primary URL failed ({response.status_code}), trying fallback URL...")
            response = requests.get(FALLBACK_URL, stream=True, timeout=30)
    except Exception as e:
        print(f"[!] Primary URL exception ({e}), trying fallback URL...")
        response = requests.get(FALLBACK_URL, stream=True, timeout=30)

    if response.status_code != 200:
        raise RuntimeError(f"Failed to fetch dataset from Hugging Face: HTTP {response.status_code}")

    total_chars = 0
    total_stories = 0
    current_buffer = ""

    pbar = tqdm(total=TARGET_CHARS, unit="B", unit_scale=True, desc="Extracting Text")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out_f:
        for chunk in response.iter_content(chunk_size=64 * 1024):
            if not chunk:
                break
            text_chunk = chunk.decode("utf-8", errors="ignore")
            current_buffer += text_chunk

            # Split stories by <|endoftext|> delimiter
            if "<|endoftext|>" in current_buffer:
                parts = current_buffer.split("<|endoftext|>")
                # All complete parts except the last trailing partial piece
                for story in parts[:-1]:
                    story_clean = re.sub(r'[ \t]+', ' ', story).strip()
                    if len(story_clean) > 40: # filter out tiny empty noise
                        out_f.write(story_clean + "\n\n")
                        chars_added = len(story_clean) + 2
                        total_chars += chars_added
                        total_stories += 1
                        pbar.update(chars_added)

                        if total_chars >= TARGET_CHARS:
                            break
                current_buffer = parts[-1]

            if total_chars >= TARGET_CHARS:
                break

    pbar.close()
    file_size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    approx_tokens = total_chars / APPROX_CHARS_PER_TOKEN
    print(f"\n[+] Successfully created '{OUTPUT_FILE}'!")
    print(f"    - Extracted Stories: {total_stories:,}")
    print(f"    - Raw Characters:    {total_chars:,}")
    print(f"    - Approx Tokens:     ~{approx_tokens:,.0f}")
    print(f"    - File Size:         {file_size_mb:.2f} MB")

if __name__ == "__main__":
    download_and_extract()
