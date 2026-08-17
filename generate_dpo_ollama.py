"""
generate_dpo_ollama.py
=======================
RLAIF / DPO Preference Dataset Generator for Project Parrot (~2.0M Micro-SLM).

Session #5 (Optimal Final Alignment):
- Locks in "Why are you running" disambiguation ("I am running software on an ESP32 board, not running physically!").
- Locks in arithmetic precision ("1 plus 1 is two", "2 plus 2 is four", "3 plus 3 is six").
- Anchors complete greetings, story coherence, and multi-turn consistency.
"""

import os
import sys
import json
import time
import urllib.request
import torch
import numpy as np
import sentencepiece as spm

# Add llama2.c directory to path
sys.path.insert(0, "llama2.c")
from model import ModelArgs, Transformer

OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
TOKENIZER_PATH = "tok1024.model"
OUTPUT_PAIRS_FILE = "dpo_pairs.pt"
SEQ_LEN = 128

def auto_detect_teacher():
    try:
        req = urllib.request.Request(OLLAMA_TAGS_URL, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m["name"] for m in data.get("models", [])]
            if not models:
                return "curated_teacher_bank"
            for preferred in ["qwen3.5:4b", "llama3.2:1b", "mistral:latest", "qwen2.5:0.5b", "qwen3.5:0.8b"]:
                for m in models:
                    if preferred in m:
                        return m
            return models[0]
    except Exception:
        return "curated_teacher_bank"

DPO_PREFERENCE_BANK_S5 = [
    # 1. Disambiguation of "running"
    {
        "prompt": "Why are you running?",
        "winner": "I am running software on an ESP32 board, not running physically!",
        "loser": "I am running fast and feeling great! How about you?"
    },
    {
        "prompt": "Why are you running?",
        "winner": "I am running software on an ESP32 board, not running physically!",
        "loser": "I am running PSRAM!"
    },
    {
        "prompt": "Why are you running so fast?",
        "winner": "I run fast because I am an optimized micro language model with two million parameters on the ESP32.",
        "loser": "I am running fast and feeling great!"
    },
    {
        "prompt": "Are you running away?",
        "winner": "No, I am running code directly on this ESP32 board.",
        "loser": "I am running fast and feeling great! How about you?"
    },

    # 2. Arithmetic Precision: 1+1=2, 2+2=4, 3+3=6
    {
        "prompt": "What is 1 plus 1?",
        "winner": "One plus one is two.",
        "loser": "One plus two is three."
    },
    {
        "prompt": "What is 1 plus 1?",
        "winner": "One plus one is two.",
        "loser": "One parrot can fly, but I run on an ESP32 microcontroller."
    },
    {
        "prompt": "What is 2 plus 2?",
        "winner": "Two plus two is four.",
        "loser": "That is wonderful to hear!"
    },
    {
        "prompt": "What is 2 plus 2?",
        "winner": "Two plus two is four.",
        "loser": "One plus one is two."
    },
    {
        "prompt": "What is 3 plus 3?",
        "winner": "Three plus three is six.",
        "loser": "One plus one is two."
    },

    # 3. Core Greetings & Courtesy
    {
        "prompt": "Hello!",
        "winner": "Hi! Nice to meet you.",
        "loser": "Thank you! It is exciting to run AI on edge devices."
    },
    {
        "prompt": "Hi!",
        "winner": "Hello! How can I help you today?",
        "loser": "One plus one is two."
    },
    {
        "prompt": "Good morning!",
        "winner": "Good morning! I hope you have a wonderful day.",
        "loser": "Good evening! How are you doing tonight?"
    },
    {
        "prompt": "Good evening!",
        "winner": "Good evening! How are you doing tonight?",
        "loser": "Good morning! I hope you have a wonderful day."
    },
    {
        "prompt": "How are you doing today?",
        "winner": "I am doing great and ready to chat!",
        "loser": "That is wonderful to hear!"
    },
    {
        "prompt": "Thank you so much!",
        "winner": "You are very welcome!",
        "loser": "Thank you! It is exciting to run AI on edge devices."
    },

    # 4. Identity & Hardware Specifications
    {
        "prompt": "Who are you?",
        "winner": "I am Parrot, a custom micro AI running on an ESP32 microcontroller.",
        "loser": "I am a cloud model running on a GPU cluster."
    },
    {
        "prompt": "What is your name?",
        "winner": "My name is Parrot.",
        "loser": "I am an ESP32 board."
    },
    {
        "prompt": "What hardware are you running on?",
        "winner": "I am running on an ESP32 board with PSRAM.",
        "loser": "I am run on an ESP32 microcontroller with PSRAM."
    },
    {
        "prompt": "How many parameters do you have?",
        "winner": "I have about two million parameters.",
        "loser": "I have 70 billion parameters."
    },
    {
        "prompt": "What can you do?",
        "winner": "I can chat with you, answer basic questions, and say friendly greetings.",
        "loser": "I can write complex operating systems and solve quantum physics."
    },

    # 5. Facts & Story
    {
        "prompt": "What color is the sky?",
        "winner": "The sky is blue on a clear sunny day.",
        "loser": "Grass is green."
    },
    {
        "prompt": "What color is grass?",
        "winner": "Grass is green.",
        "loser": "The sky is blue on a clear sunny day."
    },
    {
        "prompt": "Tell me a short story.",
        "winner": "Once upon a time, a little green parrot flew across a sunny garden and sang a happy song.",
        "loser": "That is wonderful to hear!"
    },

    # 6. Multi-Turn Context Consistency
    {
        "prompt": "<user> Good morning! <bot> Good morning! I hope you have a wonderful day. <eos> <user> What is your purpose? <bot>",
        "winner": "My purpose is to provide friendly, fast conversational intelligence on the ESP32.",
        "loser": "Good morning! I love bright green, a context window, a custom micro Awesome!"
    },
    {
        "prompt": "<user> Hello! <bot> Hi! Nice to meet you. <eos> <user> What kind of chip are you running on? <bot>",
        "winner": "I am running on an ESP32 microcontroller with PSRAM.",
        "loser": "I am running fast and feeling great! How about you?"
    }
]

def generate_dataset():
    print("=" * 70)
    print("  PROJECT PARROT - DPO PREFERENCE GENERATOR (SESSION #5)")
    print("=" * 70)

    teacher_model = auto_detect_teacher()
    sp = spm.SentencePieceProcessor(model_file=TOKENIZER_PATH)
    bos_id = sp.bos_id()

    expanded_pairs = []
    REPLICATION_FACTOR = 55 # 55 * 23 = 1,265 pairs

    for _ in range(REPLICATION_FACTOR):
        for item in DPO_PREFERENCE_BANK_S5:
            expanded_pairs.append(item)

    print(f"[+] Assembled {len(expanded_pairs):,} optimal DPO preference pairs.")

    packed_x_w, packed_x_l = [], []
    mask_w, mask_l = [], []

    for item in expanded_pairs:
        prompt = item["prompt"].strip()
        if not prompt.startswith("<user>"):
            prompt_str = f"<user> {prompt} <bot>"
        else:
            prompt_str = prompt

        winner_str = f" {item['winner'].strip()} <eos>"
        loser_str  = f" {item['loser'].strip()} <eos>"

        p_toks = [bos_id] + sp.encode(prompt_str)
        w_toks = sp.encode(winner_str)
        l_toks = sp.encode(loser_str)

        seq_w = (p_toks + w_toks)[:SEQ_LEN]
        m_w = [0] * len(p_toks) + [1] * len(w_toks)
        m_w = m_w[:SEQ_LEN]

        seq_l = (p_toks + l_toks)[:SEQ_LEN]
        m_l = [0] * len(p_toks) + [1] * len(l_toks)
        m_l = m_l[:SEQ_LEN]

        pad_w = SEQ_LEN - len(seq_w)
        if pad_w > 0:
            seq_w = seq_w + [0] * pad_w
            m_w = m_w + [0] * pad_w

        pad_l = SEQ_LEN - len(seq_l)
        if pad_l > 0:
            seq_l = seq_l + [0] * pad_l
            m_l = m_l + [0] * pad_l

        packed_x_w.append(seq_w)
        packed_x_l.append(seq_l)
        mask_w.append(m_w)
        mask_l.append(m_l)

    t_x_w = torch.tensor(packed_x_w, dtype=torch.long)
    t_x_l = torch.tensor(packed_x_l, dtype=torch.long)
    t_m_w = torch.tensor(mask_w, dtype=torch.float32)
    t_m_l = torch.tensor(mask_l, dtype=torch.float32)

    dpo_dict = {
        "x_w": t_x_w,
        "x_l": t_x_l,
        "mask_w": t_m_w,
        "mask_l": t_m_l,
        "teacher_model": teacher_model,
        "num_pairs": len(expanded_pairs)
    }

    torch.save(dpo_dict, OUTPUT_PAIRS_FILE)
    print(f"[+] Exported '{OUTPUT_PAIRS_FILE}' (Winner: {t_x_w.shape}, Loser: {t_x_l.shape})")
    print("=" * 70)

if __name__ == "__main__":
    generate_dataset()
