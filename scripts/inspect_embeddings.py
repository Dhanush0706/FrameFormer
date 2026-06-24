"""
scripts/inspect_temporal_embeddings.py

Inspect the saved embedding file before training.

Run:
    python scripts/inspect_temporal_embeddings.py \
        --emb_path data/temporal_embeddings/all_temporal_embeddings.pt
"""

from __future__ import annotations

import argparse
import torch


def main(emb_path: str) -> None:
    data = torch.load(emb_path, map_location="cpu", weights_only=False)

    print("Keys:", data.keys())
    print("Number of video ids:", len(data["video_ids"]))
    print("Embeddings type:", type(data["embeddings"]))
    print("Embeddings shape:", tuple(data["embeddings"].shape))

    print("\nMetadata:")
    for key in ["num_frames", "embedding_dim", "encoder"]:
        if key in data:
            print(f"{key}:", data[key])

    print("\nFirst 5 videos:")
    for i in range(min(5, len(data["video_ids"]))):
        print(i, data["video_ids"][i], tuple(data["embeddings"][i].shape))

    if "skipped" in data:
        print("\nSkipped count:", len(data["skipped"]))
        print("First skipped:", data["skipped"][:5])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data/temporal_embeddings/all_temporal_embeddings.pt", type=str, required=True)
    args = parser.parse_args()
    main(args.emb_path)


