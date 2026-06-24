"""
train_temporal_captioner_split.py

Train using official split stored inside MSR_VTT.json.

Computes:
    train_loss
    val_loss
    val_token_accuracy

Run:
    python train_temporal_captioner_split.py \
        --emb_path data/temporal_embeddings/all_temporal_embeddings.pt \
        --annotations_path ../dataset/MSRVTT/annotation/MSR_VTT.json \
        --tokenizer_path tokenizer/mobilecap_tokenizer.json \
        --epochs 10 \
        --batch_size 64
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

from architecture.mobilecap_temporal_arch import build_temporal_video_caption_model
from dataset.msrvtt_temporal_dataset import MSRVTTTemporalDataset
from dataset.msrvtt_split_utils import load_msrvtt_split_ids, filter_dataset_by_video_ids


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


def token_accuracy(logits, labels, pad_id: int) -> float:
    """
    logits: [B, L-1, V]
    labels: [B, L-1]

    Returns next-token accuracy ignoring PAD.
    """
    preds = logits.argmax(dim=-1)
    mask = labels.ne(pad_id)

    correct = (preds.eq(labels) & mask).sum().item()
    total = mask.sum().item()

    if total == 0:
        return 0.0

    return correct / total


@torch.no_grad()
def evaluate(model, loader, loss_fn, pad_id, device):
    model.eval()

    total_loss = 0.0
    total_acc = 0.0
    steps = 0

    for video_emb, input_ids in tqdm(loader, desc="Validation", leave=False):
        video_emb = video_emb.to(device, non_blocking=True)
        input_ids = input_ids.to(device, non_blocking=True)

        logits = model(video_emb, input_ids)

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()

        loss = loss_fn(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )

        acc = token_accuracy(shift_logits, shift_labels, pad_id)

        total_loss += loss.item()
        total_acc += acc
        steps += 1

    return total_loss / max(steps, 1), total_acc / max(steps, 1)


def train(args):
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    device = args.device
    if device == "auto":
        device = "cuda:2" if torch.cuda.is_available() else "cpu"

    print("Device:", device)

    split_ids = load_msrvtt_split_ids(args.annotations_path)

    model, tokenizer = build_temporal_video_caption_model(
        tokenizer_path=args.tokenizer_path,
        video_dim=args.video_dim,
        d_model=args.d_model,
        num_event_tokens=args.num_event_tokens,
        max_video_tokens=args.max_video_tokens,
        max_text_len=args.max_text_len,
        decoder_layers=args.decoder_layers,
        decoder_heads=args.decoder_heads,
        dropout=args.dropout,
    )

    model = model.to(device)
    print(f"Model parameters: {count_params(model):.2f}M")

    train_ds = MSRVTTTemporalDataset(
        emb_pt_path=args.emb_path,
        caption_path=args.annotations_path,
        tokenizer=tokenizer,
        max_len=args.max_text_len,
    )
    train_ds = filter_dataset_by_video_ids(train_ds, split_ids["train"], "train")

    val_split_name = "val" if len(split_ids["val"]) > 0 else "test"
    val_ds = MSRVTTTemporalDataset(
        emb_pt_path=args.emb_path,
        caption_path=args.annotations_path,
        tokenizer=tokenizer,
        max_len=args.max_text_len,
    )
    val_ds = filter_dataset_by_video_ids(val_ds, split_ids[val_split_name], val_split_name)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    pad_id = getattr(tokenizer, "pad_token_id", 0)
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))

    # Dry shape check
    video_emb, input_ids = next(iter(train_loader))
    print("Dry train batch video_emb:", tuple(video_emb.shape))
    print("Dry train batch input_ids:", tuple(input_ids.shape))

    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")

        for video_emb, input_ids in pbar:
            video_emb = video_emb.to(device, non_blocking=True)
            input_ids = input_ids.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
                logits = model(video_emb, input_ids)

                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous()

                loss = loss_fn(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )

            scaler.scale(loss).backward()

            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            steps += 1

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = total_loss / max(steps, 1)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, pad_id, device)

        print(
            f"Epoch {epoch + 1} done | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_token_acc={val_acc * 100:.2f}%"
        )

        latest_path = os.path.join(args.save_dir, "latest_split.pt")
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "args": vars(args),
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_token_acc": val_acc,
            },
            latest_path,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(args.save_dir, "best_split.pt")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_token_acc": val_acc,
                },
                best_path,
            )
            print("Saved best checkpoint:", best_path)

        # Small qualitative check
        model.eval()
        print("\nValidation samples:")
        with torch.no_grad():
            for _ in range(min(args.num_samples, len(val_ds))):
                idx = random.randint(0, len(val_ds) - 1)
                emb, _ = val_ds[idx]
                vid, gt = val_ds.data[idx]

                gen = model.generate(
                        emb.unsqueeze(0).to(device),
                        tokenizer=tokenizer,
                        max_new_tokens=args.max_new_tokens,
                        min_new_tokens=args.min_new_tokens,
                        num_beams=args.num_beams,
                        length_penalty=args.length_penalty,
                        repetition_penalty=args.repetition_penalty,
                        no_repeat_ngram_size=args.no_repeat_ngram_size,
                        greedy=(args.num_beams == 1),
                    )
                gen = gen.replace("[BOS]", "").replace("[EOS]", "").strip()
                gen = " ".join(gen.split())

                print("video_id:", vid)
                print("GT :", gt)
                print("GEN:", gen)
                print("---")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--emb_path", type=str, required=True)
    parser.add_argument("--annotations_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="checkpoints/temporal_captioner_split")

    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--video_dim", type=int, default=512)
    parser.add_argument("--d_model", type=int, default=384)
    parser.add_argument("--num_event_tokens", type=int, default=8)
    parser.add_argument("--max_video_tokens", type=int, default=16)
    parser.add_argument("--max_text_len", type=int, default=128)
    parser.add_argument("--decoder_layers", type=int, default=4)
    parser.add_argument("--decoder_heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=40)
    parser.add_argument("--num_beams", type=int, default=3)
    parser.add_argument("--min_new_tokens", type=int, default=5)
    parser.add_argument("--length_penalty", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.15)
    parser.add_argument("--no_repeat_ngram_size", type=int, default=3)

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())