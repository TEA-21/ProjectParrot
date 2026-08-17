"""
train_tokenizer.py
==================
Train a custom SentencePiece BPE tokenizer with exactly 1,024 tokens
and special tokens: <unk>, <s>, </s>, <user>, <bot>, <eos>.
Exports tok1024.model, tok1024.vocab, and tokenizer.bin.
"""

import os
import struct
import shutil
import sentencepiece as spm

INPUT_CORPUS = "tinystories_subset.txt"
MODEL_PREFIX = "tok1024"
VOCAB_SIZE = 1024
USER_SYMBOLS = ["<user>", "<bot>", "<eos>"]

def train_and_export():
    print(f"[*] Training SentencePiece BPE Tokenizer (vocab_size={VOCAB_SIZE})...")
    assert os.path.exists(INPUT_CORPUS), f"Corpus file '{INPUT_CORPUS}' not found!"

    spm.SentencePieceTrainer.train(
        input=INPUT_CORPUS,
        model_prefix=MODEL_PREFIX,
        vocab_size=VOCAB_SIZE,
        model_type="bpe",
        character_coverage=1.0,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=-1,
        user_defined_symbols=USER_SYMBOLS,
        byte_fallback=True,
        split_digits=True,
        allow_whitespace_only_pieces=True,
        normalization_rule_name="identity"
    )

    model_path = f"{MODEL_PREFIX}.model"
    sp = spm.SentencePieceProcessor(model_file=model_path)
    actual_vocab_size = sp.vocab_size()
    print(f"[+] Tokenizer trained successfully! Total Vocab Size: {actual_vocab_size}")
    assert actual_vocab_size == VOCAB_SIZE, f"Expected {VOCAB_SIZE}, got {actual_vocab_size}"

    # Verify special tokens
    print("[*] Special Token Verification:")
    print(f"    - <unk> ID : {sp.piece_to_id('<unk>')} (expected 0)")
    print(f"    - <s>   ID : {sp.piece_to_id('<s>')} (expected 1)")
    print(f"    - </s>  ID : {sp.piece_to_id('</s>')} (expected 2)")
    for sym in USER_SYMBOLS:
        print(f"    - {sym:<6} ID : {sp.piece_to_id(sym)}")

    # Export to tokenizer.bin format for C-engine (llama2.c and ESP32 cLLM.c)
    tokens, scores = [], []
    for i in range(actual_vocab_size):
        piece = sp.id_to_piece(i)
        score = sp.get_score(i)
        if i == sp.bos_id():
            piece = "\n<s>\n"
        elif i == sp.eos_id():
            piece = "\n</s>\n"
        # Replace SentencePiece whitespace character ('\u2581' / ' ') with regular space
        piece = piece.replace(" ", " ")
        token_bytes = piece.encode("utf-8")
        tokens.append(token_bytes)
        scores.append(score)

    max_token_length = max(len(t) for t in tokens)
    bin_path = "tokenizer.bin"
    with open(bin_path, "wb") as f:
        # 4 bytes: max_token_length (uint32)
        f.write(struct.pack("I", max_token_length))
        for t_bytes, score in zip(tokens, scores):
            # 4 bytes score (float), 4 bytes length (uint32), followed by UTF-8 bytes
            f.write(struct.pack("fI", score, len(t_bytes)))
            f.write(t_bytes)

    # Also save tok1024.bin
    shutil.copyfile(bin_path, "tok1024.bin")

    # Copy to llama2.c directory and main/data directory if they exist
    if os.path.isdir("llama2.c"):
        shutil.copyfile(model_path, os.path.join("llama2.c", "tokenizer.model"))
        shutil.copyfile(bin_path, os.path.join("llama2.c", "tokenizer.bin"))
        os.makedirs(os.path.join("llama2.c", "data"), exist_ok=True)
        shutil.copyfile(model_path, os.path.join("llama2.c", "data", f"tok{VOCAB_SIZE}.model"))
        shutil.copyfile(bin_path, os.path.join("llama2.c", "data", f"tok{VOCAB_SIZE}.bin"))

    if os.path.isdir(os.path.join("main", "data")):
        shutil.copyfile(bin_path, os.path.join("main", "data", "tokenizer.bin"))

    print(f"[+] Exported '{bin_path}' (size: {os.path.getsize(bin_path)} bytes, max_token_len: {max_token_length})")
    print(f"[+] Cloned to tok1024.bin, llama2.c/tokenizer.bin, and main/data/tokenizer.bin")

if __name__ == "__main__":
    train_and_export()
