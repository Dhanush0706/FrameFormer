"""
dataset/msrvtt_split_utils.py

Reads MSR-VTT train/val/test split ids.

Supports your JSON format:

{
    "info": ...,
    "images": [{"id": "video0"}, {"id": "video1"}, ...],
    "sentences": [...]
}

If no explicit split field is found, it uses the standard MSR-VTT 10K split:

train: video0    - video6512
val  : video6513 - video7009
test : video7010 - video9999
"""

from __future__ import annotations

import json
import re
from typing import Dict, Set


def normalize_split_name(split: str) -> str:
    split = str(split).lower().strip()

    if split in {"train", "training"}:
        return "train"

    if split in {"val", "valid", "validation", "validate"}:
        return "val"

    if split in {"test", "testing"}:
        return "test"

    return split


def extract_video_id(item) -> str | None:
    """
    Handles possible id formats:
        {"id": "video0"}
        {"video_id": "video0"}
        {"image_id": "video0"}
    """
    vid = item.get("video_id", None)

    if vid is None:
        vid = item.get("image_id", None)

    if vid is None:
        vid = item.get("id", None)

    if vid is None:
        return None

    return str(vid)


def video_num(video_id: str) -> int | None:
    """
    Converts:
        video0    -> 0
        video6513 -> 6513
    """
    match = re.search(r"\d+", str(video_id))

    if match is None:
        return None

    return int(match.group())


def load_msrvtt_split_ids(json_path: str) -> Dict[str, Set[str]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("JSON keys:", list(data.keys()))

    split_ids = {
        "train": set(),
        "val": set(),
        "test": set(),
    }

    # --------------------------------------------------
    # Case 1: split field exists inside images
    # Your JSON has images: [{"id": "video0"}, ...]
    # Some versions may also have images: [{"id": "video0", "split": "train"}]
    # --------------------------------------------------
    if "images" in data:
        for item in data["images"]:
            vid = extract_video_id(item)
            split = item.get("split", None)

            if vid is not None and split is not None:
                split = normalize_split_name(split)

                if split in split_ids:
                    split_ids[split].add(vid)

    # --------------------------------------------------
    # Case 2: split field exists inside sentences/annotations
    # --------------------------------------------------
    for key in ["sentences", "annotations"]:
        if key in data:
            for item in data[key]:
                vid = extract_video_id(item)
                split = item.get("split", None)

                if vid is not None and split is not None:
                    split = normalize_split_name(split)

                    if split in split_ids:
                        split_ids[split].add(vid)

    # --------------------------------------------------
    # Case 3: no explicit split found.
    # Use standard MSR-VTT 10K split.
    # --------------------------------------------------
    if (
        len(split_ids["train"]) == 0
        and len(split_ids["val"]) == 0
        and len(split_ids["test"]) == 0
    ):
        print("No explicit split field found. Using standard MSR-VTT 10K split.")

        all_ids = set()

        if "images" in data:
            for item in data["images"]:
                vid = extract_video_id(item)
                if vid is not None:
                    all_ids.add(vid)

        # fallback if images is missing
        for key in ["sentences", "annotations"]:
            if key in data:
                for item in data[key]:
                    vid = extract_video_id(item)
                    if vid is not None:
                        all_ids.add(vid)

        if len(all_ids) == 0:
            raise RuntimeError("No video ids found in JSON.")

        for vid in all_ids:
            n = video_num(vid)

            if n is None:
                continue

            if 0 <= n <= 6512:
                split_ids["train"].add(vid)
            elif 6513 <= n <= 7009:
                split_ids["val"].add(vid)
            elif 7010 <= n <= 9999:
                split_ids["test"].add(vid)

    print("Split sizes:")
    print("train:", len(split_ids["train"]))
    print("val  :", len(split_ids["val"]))
    print("test :", len(split_ids["test"]))

    if len(split_ids["train"]) == 0:
        raise RuntimeError("No train split ids found.")

    if len(split_ids["val"]) == 0:
        print("Warning: val split is empty.")

    if len(split_ids["test"]) == 0:
        print("Warning: test split is empty.")

    return split_ids


def filter_dataset_by_video_ids(dataset, allowed_ids: Set[str], split_name: str):
    """
    Keeps only samples whose video id belongs to the selected split.
    """

    old_len = len(dataset.data)

    dataset.data = [
        (vid, caption)
        for (vid, caption) in dataset.data
        if str(vid) in allowed_ids
    ]

    new_len = len(dataset.data)

    print(f"Filtered {split_name}: {old_len} -> {new_len} caption-video pairs")

    if new_len == 0:
        raise RuntimeError(
            f"No samples left after filtering split={split_name}. "
            "Check if video ids in embeddings match JSON ids."
        )

    return dataset