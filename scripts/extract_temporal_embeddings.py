"""
scripts/extract_temporal_embeddings.py

Extract temporal CLIP frame embeddings for each video.

Each video becomes:
    [num_frames, clip_dim]

Saved file format:
    {
        "video_ids": List[str],
        "embeddings": Tensor[N, T, D],
        "num_frames": int,
        "embedding_dim": int,
        "encoder": str
    }

Run:
    python scripts/extract_temporal_embeddings.py \
        --videos_dir data/videos \
        --annotations_path data/MSR_VTT.json \
        --save_path data/temporal_embeddings/all_temporal_embeddings.pt \
        --num_frames 16 \
        --batch_size 32
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List, Optional

import cv2
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


VIDEO_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv", ".webm"]


def load_video_ids(annotations_path: str) -> List[str]:
    with open(annotations_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    video_ids = set()

    if "videos" in data:
        for item in data["videos"]:
            if "video_id" in item:
                video_ids.add(str(item["video_id"]))

    if "sentences" in data:
        for ann in data["sentences"]:
            if "video_id" in ann:
                video_ids.add(str(ann["video_id"]))

    if "annotations" in data:
        for ann in data["annotations"]:
            vid = ann.get("video_id", ann.get("image_id"))
            if vid is not None:
                video_ids.add(str(vid))

    if not video_ids:
        raise ValueError("No video ids found in annotation file.")
    return sorted(video_ids)


def find_video_file(videos_dir: str, video_id: str) -> Optional[str]:
    # Direct match without extension.
    direct_path = os.path.join(videos_dir, video_id)
    if os.path.exists(direct_path):
        return direct_path

    # Common extension match.
    for ext in VIDEO_EXTENSIONS:
        candidate = os.path.join(videos_dir, video_id + ext)
        if os.path.exists(candidate):
            return candidate

    # Some datasets store names like video0.mp4 while ids may already include extension-like parts.
    for filename in os.listdir(videos_dir):
        stem, _ = os.path.splitext(filename)
        if stem == video_id:
            return os.path.join(videos_dir, filename)

    return None


def sample_frames(video_path: str, num_frames: int) -> List[Image.Image]:
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise ValueError(f"Video has no readable frames: {video_path}")

    indices = torch.linspace(0, total_frames - 1, steps=num_frames).long().tolist()

    frames: List[Image.Image] = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()

        if not ok or frame is None:
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame))

    cap.release()

    if len(frames) == 0:
        raise ValueError(f"Could not extract any frames from: {video_path}")

    # Pad short/failed reads by repeating the last good frame.
    while len(frames) < num_frames:
        frames.append(frames[-1])

    return frames[:num_frames]

@torch.no_grad()
def encode_frames(frames, model, processor, device, batch_size):
    all_features = []

    for start in range(0, len(frames), batch_size):
        batch_frames = frames[start : start + batch_size]

        inputs = processor(
            images=batch_frames,
            return_tensors="pt",
            padding=True
        ).to(device)

        output = model.get_image_features(
            pixel_values=inputs["pixel_values"]
        )

        # Convert output to tensor safely
        if isinstance(output, torch.Tensor):
            features = output
        elif hasattr(output, "pooler_output"):
            features = output.pooler_output
        elif hasattr(output, "image_embeds"):
            features = output.image_embeds
        else:
            raise TypeError(f"Unexpected output type: {type(output)}")

        features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        all_features.append(features.cpu())

    return torch.cat(all_features, dim=0)


def extract_embeddings(args: argparse.Namespace) -> None:
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    device = args.device
    if device == "auto":
        device = "cuda:2" if torch.cuda.is_available() else "cpu"

    print("Loading CLIP encoder:", args.encoder_name)
    print("Device:", device)

    model = CLIPModel.from_pretrained(args.encoder_name).to(device)
    processor = CLIPProcessor.from_pretrained(args.encoder_name)
    model.eval()

    video_ids = load_video_ids(args.annotations_path)

    kept_ids = []
    embeddings = []
    skipped = []

    for video_id in tqdm(video_ids, desc="Extracting temporal embeddings"):
        video_path = find_video_file(args.videos_dir, video_id)

        if video_path is None:
            skipped.append((video_id, "file not found"))
            continue

        try:
            frames = sample_frames(video_path, args.num_frames)
            emb = encode_frames(frames, model, processor, device, args.batch_size)  # [T, D]
        except Exception as exc:
            print(exc)
            skipped.append((video_id, str(exc)))
            continue

        kept_ids.append(video_id)
        embeddings.append(emb)

    if not embeddings:
        raise RuntimeError("No embeddings were extracted. Check videos_dir and video ids.")

    embeddings_tensor = torch.stack(embeddings, dim=0)  # [N, T, D]

    payload = {
        "video_ids": kept_ids,
        "embeddings": embeddings_tensor,
        "num_frames": args.num_frames,
        "embedding_dim": embeddings_tensor.shape[-1],
        "encoder": args.encoder_name,
        "skipped": skipped,
    }

    torch.save(payload, args.save_path)

    print("\nSaved:", args.save_path)
    print("Embeddings shape:", tuple(embeddings_tensor.shape))
    print("Kept videos:", len(kept_ids))
    print("Skipped videos:", len(skipped))

    if skipped[:5]:
        print("\nFirst skipped examples:")
        for item in skipped[:5]:
            print(item)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos_dir", type=str, default="/data/dharmendra/dataset/MSRVTT/videos/all")
    parser.add_argument("--annotations_path", type=str, default="data/MSR_VTT.json")
    parser.add_argument("--save_path", type=str, default="data/temporal_embeddings/all_temporal_embeddings_16.pt")
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--encoder_name", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    extract_embeddings(args)