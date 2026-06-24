"""
dataset/msrvtt_temporal_dataset.py

Dataset for temporal video captioning.

Important:
    This dataset does NOT mean-pool video embeddings.
    It returns video_emb with shape [T, D].
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import Dataset


class MSRVTTTemporalDataset(Dataset):
    def __init__(
        self,
        emb_pt_path: str,
        caption_path: str,
        tokenizer: Any,
        max_len: int = 128,
        max_pairs: int | None = None,
    ):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.data: List[Tuple[str, str]] = []

        if not os.path.exists(emb_pt_path):
            raise FileNotFoundError(f"Embedding file not found: {emb_pt_path}")

        if not os.path.exists(caption_path):
            raise FileNotFoundError(f"Caption file not found: {caption_path}")

        pt_data = torch.load(emb_pt_path, map_location="cpu", weights_only=False)

        self.video_ids = [str(v) for v in pt_data["video_ids"]]
        self.embeddings = pt_data["embeddings"]

        if self.embeddings.dim() != 3:
            raise ValueError(
                f"Expected embeddings with shape [N, T, D], got {tuple(self.embeddings.shape)}"
            )

        self.emb_map: Dict[str, torch.Tensor] = {
            vid: self.embeddings[i]
            for i, vid in enumerate(self.video_ids)
        }

        with open(caption_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        if "sentences" in coco:
            annotations = coco["sentences"]
        elif "annotations" in coco:
            annotations = coco["annotations"]
        else:
            raise KeyError(f"Annotation key not found. Available keys: {list(coco.keys())}")

        for ann in annotations:
            vid = ann.get("video_id", ann.get("image_id"))
            caption = ann.get("caption")

            if vid is None or caption is None:
                continue

            vid = str(vid)
            caption = str(caption).strip()

            if vid in self.emb_map and caption:
                self.data.append((vid, caption))

            if max_pairs is not None and len(self.data) >= max_pairs:
                break

        if not self.data:
            raise RuntimeError(
                "No caption-video pairs matched. Check whether video_id names match between embeddings and annotations."
            )

        print("Dataset ready")
        print("Embedding file:", emb_pt_path)
        print("Embedding tensor:", tuple(self.embeddings.shape))
        print("Caption-video pairs:", len(self.data))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        vid, caption = self.data[idx]

        video_emb = self.emb_map[vid]  # [T, D]

        tokens = self.tokenizer.encode(caption, add_special_tokens=True)

        if len(tokens) > self.max_len:
            tokens = tokens[: self.max_len]

        pad_id = getattr(self.tokenizer, "pad_token_id", 0)
        pad_needed = self.max_len - len(tokens)
        input_ids = tokens + [pad_id] * pad_needed

        return video_emb.float(), torch.tensor(input_ids, dtype=torch.long)
