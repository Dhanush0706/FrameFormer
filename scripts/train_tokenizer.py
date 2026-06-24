"""
scripts/train_tokenizer.py

Train a lightweight BPE tokenizer from MSR-VTT captions.

Run:
    python scripts/train_tokenizer.py \
        --annotations_path data/MSR_VTT.json \
        --save_path tokenizer/mobilecap_tokenizer.json \
        --vocab_size 12000
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors


def load_captions(annotations_path: str) -> List[str]:
    with open(annotations_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "sentences" in data:
        annotations = data["sentences"]
    elif "annotations" in data:
        annotations = data["annotations"]
    else:
        raise KeyError(f"Could not find captions. Available keys: {list(data.keys())}")

    captions = []
    for ann in annotations:
        caption = ann.get("caption")
        if isinstance(caption, str) and caption.strip():
            captions.append(caption)

    if not captions:
        raise ValueError("No captions found in annotation file.")

    return captions


def train_tokenizer(annotations_path: str, save_path: str, vocab_size: int) -> None:
    captions = load_captions(annotations_path)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)

    special_tokens = ["[PAD]", "[UNK]", "[BOS]", "[EOS]",' ']

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=special_tokens,
                show_progress=True,
    )

    tokenizer.train_from_iterator(captions, trainer=trainer)

    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")

    tokenizer.post_processor = processors.TemplateProcessing(
        single="[BOS] $A [EOS]",
        special_tokens=[("[BOS]", bos_id), ("[EOS]", eos_id)],
    )

    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.save(save_path)

    print("Tokenizer saved to:", save_path)
    print("Number of captions:", len(captions))
    print("Vocab size:", tokenizer.get_vocab_size())
    print("PAD id:", tokenizer.token_to_id("[PAD]"))
    print("UNK id:", tokenizer.token_to_id("[UNK]"))
    print("BOS id:", tokenizer.token_to_id("[BOS]"))
    print("EOS id:", tokenizer.token_to_id("[EOS]"))

    test_text = captions[0]
    encoded = tokenizer.encode(test_text)
    print("\nTest caption:", test_text)
    print("Encoded ids:", encoded.ids[:30])
    print("Decoded:", tokenizer.decode(encoded.ids))

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations_path", type=str, default="data/MSR_VTT.json")
    parser.add_argument("--save_path", type=str, default="tokenizer/mobilecap_tokenizer.json")
    parser.add_argument("--vocab_size", type=int, default=12000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_tokenizer(args.annotations_path, args.save_path, args.vocab_size)