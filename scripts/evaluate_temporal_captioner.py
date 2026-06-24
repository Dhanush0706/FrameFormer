"""
scripts/evaluate_temporal_captioner.py

Generate captions from a trained temporal captioning checkpoint.

Example:
    python scripts/evaluate_temporal_captioner.py \
        --checkpoint checkpoints/temporal_captioner/temporal_captioner_ep10.pt \
        --emb_path data/temporal_embeddings/all_temporal_embeddings.pt \
        --annotations_path ../dataset/MSRVTT/annotation/MSR_VTT.json \
        --tokenizer_path tokenizer/mobilecap_tokenizer.json \
        --num_samples 20
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

# Allow running from project root even though this file is inside scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from architecture.mobilecap_temporal_arch import build_temporal_video_caption_model
from dataset.msrvtt_temporal_dataset import MSRVTTTemporalDataset
from dataset.msrvtt_split_utils import load_msrvtt_split_ids, filter_dataset_by_video_ids


def load_model(args, device):
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_args = checkpoint.get("args", {})

    model, tokenizer = build_temporal_video_caption_model(
        tokenizer_path=args.tokenizer_path,
        video_dim=ckpt_args.get("video_dim", args.video_dim),
        d_model=ckpt_args.get("d_model", args.d_model),
        num_event_tokens=ckpt_args.get("num_event_tokens", args.num_event_tokens),
        max_video_tokens=ckpt_args.get("max_video_tokens", args.max_video_tokens),
        max_text_len=ckpt_args.get("max_text_len", args.max_text_len),
        decoder_layers=ckpt_args.get("decoder_layers", args.decoder_layers),
        decoder_heads=ckpt_args.get("decoder_heads", args.decoder_heads),
        dropout=ckpt_args.get("dropout", args.dropout),
    )

    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def main(args):
    device = args.device
    if device == "auto":
        device = "cuda:2" if torch.cuda.is_available() else "cpu"

    print("Device:", device)
    print("Checkpoint:", args.checkpoint)

    model, tokenizer = load_model(args, device)

    dataset = MSRVTTTemporalDataset(
        emb_pt_path=args.emb_path,
        caption_path=args.annotations_path,
        tokenizer=tokenizer,
        max_len=args.max_text_len,
        max_pairs=args.max_pairs,
    )
    split_ids = load_msrvtt_split_ids(args.annotations_path)

    if args.split == "val" and len(split_ids["val"]) == 0:
        print("Val split empty. Falling back to test split.")
        args.split = "test"

    dataset = filter_dataset_by_video_ids(
        dataset,
        split_ids[args.split],
        args.split,
    )

    indices = list(range(len(dataset)))
    random.seed(args.seed)
    random.shuffle(indices)
    indices = indices[: args.num_samples]

    print("\nGenerated captions\n")

    for idx in indices:
        video_emb, _ = dataset[idx]
        vid, gt = dataset.data[idx]

        caption = model.generate(
                video_emb.unsqueeze(0).to(device),
                tokenizer=tokenizer,
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens,
                num_beams=args.num_beams,
                length_penalty=args.length_penalty,
                repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                greedy=(args.num_beams == 1),
            )
        caption = caption.replace("[BOS]", "").replace("[EOS]", "").strip()
        caption = " ".join(caption.split())
        print("video_id:", vid)
        print("GT :", gt)
        print("GEN:", caption)
        print("-" * 60)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--emb_path", type=str, required=True)
    parser.add_argument("--annotations_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, required=True)

    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--max_pairs", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    

    # Fallback model config. Usually overwritten by checkpoint args.
    parser.add_argument("--video_dim", type=int, default=512)
    parser.add_argument("--d_model", type=int, default=384)
    parser.add_argument("--num_event_tokens", type=int, default=8)
    parser.add_argument("--max_video_tokens", type=int, default=16)
    parser.add_argument("--max_text_len", type=int, default=128)
    parser.add_argument("--decoder_layers", type=int, default=4)
    parser.add_argument("--decoder_heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num_beams", type=int, default=3)
    parser.add_argument("--min_new_tokens", type=int, default=5)
    parser.add_argument("--length_penalty", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.15)
    parser.add_argument("--no_repeat_ngram_size", type=int, default=3)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])

    return parser.parse_args()

if __name__ == "__main__":
    main(parse_args())