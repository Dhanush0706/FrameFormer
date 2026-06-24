"""
scripts/visualize_frame_scores.py

Visualize which sampled frames the trained temporal model considers important.

This uses:
    logits, frame_scores = model(video_emb, input_ids, return_frame_scores=True)

It saves image grids with sampled frames and score values.

Example:
    python scripts/visualize_frame_scores.py \
        --checkpoint checkpoints/temporal_captioner/temporal_captioner_ep10.pt \
        --emb_path data/temporal_embeddings/all_temporal_embeddings.pt \
        --annotations_path ../dataset/MSRVTT/annotation/MSR_VTT.json \
        --tokenizer_path tokenizer/mobilecap_tokenizer.json \
        --videos_dir ../dataset/MSRVTT/videos/all \
        --output_dir outputs/frame_scores \
        --num_samples 10
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path
from typing import List, Optional

import cv2
import matplotlib.pyplot as plt
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))
from architecture.mobilecap_temporal_arch import build_temporal_video_caption_model
from dataset.msrvtt_temporal_dataset import MSRVTTTemporalDataset
from dataset.msrvtt_split_utils import load_msrvtt_split_ids, filter_dataset_by_video_ids


VIDEO_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv", ".webm"]


def find_video_file(videos_dir: str, video_id: str) -> Optional[str]:
    direct_path = os.path.join(videos_dir, video_id)
    if os.path.exists(direct_path):
        return direct_path
    
    for ext in VIDEO_EXTENSIONS:
        candidate = os.path.join(videos_dir, video_id + ext)
        if os.path.exists(candidate):
            return candidate

    for filename in os.listdir(videos_dir):
        stem, _ = os.path.splitext(filename)
        if stem == video_id:
            return os.path.join(videos_dir, filename)

    return None

def sample_frames(video_path: str, num_frames: int) -> List[Image.Image]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        raise ValueError(f"No readable frames in video: {video_path}")

    indices = torch.linspace(0, total_frames - 1, steps=num_frames).long().tolist()
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame))

    cap.release()
    if not frames:
        raise ValueError(f"Could not sample frames: {video_path}")

    while len(frames) < num_frames:
        frames.append(frames[-1])

    return frames[:num_frames]


def load_model(args, device):
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_args = checkpoint.get("args", {})

    model, tokenizer = build_temporal_video_caption_model(
        tokenizer_path=args.tokenizer_path,
        video_dim=ckpt_args.get("video_dim", 512),
        d_model=ckpt_args.get("d_model", 384),
        num_event_tokens=ckpt_args.get("num_event_tokens", 8),
        max_video_tokens=ckpt_args.get("max_video_tokens", args.num_frames),
        max_text_len=ckpt_args.get("max_text_len", 128),
        decoder_layers=ckpt_args.get("decoder_layers", 4),
        decoder_heads=ckpt_args.get("decoder_heads", 6),
        dropout=ckpt_args.get("dropout", 0.1),
    )

    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def make_visualization(model, tokenizer, dataset, idx, args, device):
    video_emb, input_ids = dataset[idx]
    vid, gt = dataset.data[idx]

    video_path = find_video_file(args.videos_dir, vid)
    if video_path is None:
        print("Video file not found:", vid)
        return

    video_emb_batch = video_emb.unsqueeze(0).to(device)
    input_ids_batch = input_ids.unsqueeze(0).to(device)

    logits, frame_scores = model(
        video_emb_batch,
        input_ids_batch,
        return_frame_scores=True,
    )

    scores = frame_scores[0].detach().cpu()
    num_frames = len(scores)

    generated = model.generate(
        video_emb_batch,
        tokenizer=tokenizer,
        max_new_tokens=args.max_new_tokens,
        greedy=True,
    )

    frames = sample_frames(video_path, num_frames)

    cols = min(num_frames, 8)
    rows = (num_frames + cols - 1) // cols

    plt.figure(figsize=(cols * 3, rows * 3.2))

    for i, frame in enumerate(frames):
        ax = plt.subplot(rows, cols, i + 1)
        ax.imshow(frame)
        ax.axis("off")
        ax.set_title(f"frame {i}\nscore={scores[i]:.3f}", fontsize=10)

        plt.suptitle(
        f"video_id: {vid}\nGT: {gt}\nGEN: {generated}",
        fontsize=12,
    )
    plt.tight_layout()

    os.makedirs(args.output_dir, exist_ok=True)
    save_path = os.path.join(args.output_dir, f"{vid}_scores.png")
    plt.savefig(save_path, dpi=150)
    plt.close()

    print("Saved:", save_path)

def main(args):
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model, tokenizer = load_model(args, device)

    dataset = MSRVTTTemporalDataset(
        emb_pt_path=args.emb_path,
        caption_path=args.annotations_path,
        tokenizer=tokenizer,
        max_len=128,
        max_pairs=args.max_pairs,
    )
    split_ids = load_msrvtt_split_ids(args.annotations_path)
    dataset = filter_dataset_by_video_ids(dataset, split_ids[args.split], args.split)

    random.seed(args.seed)
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    indices = indices[: args.num_samples]

    for idx in indices:
        make_visualization(model, tokenizer, dataset, idx, args, device)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--emb_path", type=str, required=True)
    parser.add_argument("--annotations_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, required=True)
    parser.add_argument("--videos_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/frame_scores")

    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--max_pairs", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=40)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])

    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())