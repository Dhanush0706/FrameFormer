"""
scripts/evaluate_caption_metrics.py

Video-level caption metric evaluation for the temporal captioning model.

Important:
    MSR-VTT has multiple ground-truth captions per video.
    Correct evaluation should be:

        one generated caption per video_id
        compared against all reference captions for that video_id

Metrics:
    Preferred path:
        pycocoevalcap: BLEU-1/2/3/4, METEOR, ROUGE-L, CIDEr

    Fallback path:
        If pycocoevalcap is not installed, this script computes:
            BLEU-1/2/3/4 using NLTK if available
            ROUGE-L using local implementation

Install preferred metric package:
    pip install git+https://github.com/salaniz/pycocoevalcap.git

Example:
    python scripts/evaluate_caption_metrics.py \
        --checkpoint checkpoints/temporal_captioner_split/best_split.pt \
        --emb_path data/temporal_embeddings/all_temporal_embeddings_16.pt \
        --annotations_path ../dataset/MSRVTT/annotation/MSR_VTT.json \
        --tokenizer_path tokenizer/mobilecap_tokenizer.json \
        --split val \
        --num_beams 3 \
        --no_repeat_ngram_size 3 \
        --repetition_penalty 1.10 \
        --max_videos 0

Use --max_videos 50 for a quick test.
Use --max_videos 0 for the full split.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from architecture.mobilecap_temporal_arch import build_temporal_video_caption_model
from dataset.msrvtt_split_utils import load_msrvtt_split_ids


# ============================================================
# 1. TEXT NORMALIZATION
# ============================================================

def clean_caption(text: str) -> str:
    text = str(text)
    text = text.replace("[BOS]", "")
    text = text.replace("[EOS]", "")
    text = text.replace("[PAD]", "")
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


# ============================================================
# 2. LOAD MODEL
# ============================================================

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


# ============================================================
# 3. LOAD REFERENCES
# ============================================================

def get_video_id_from_ann(ann) -> str | None:
    vid = ann.get("video_id", None)
    if vid is None:
        vid = ann.get("image_id", None)
    if vid is None:
        vid = ann.get("id", None)
    if vid is None:
        return None
    return str(vid)


def load_references_by_video(annotations_path: str) -> Dict[str, List[str]]:
    with open(annotations_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "annotations" in data:
        annotations = data["annotations"]
    elif "sentences" in data:
        annotations = data["sentences"]
    else:
        raise KeyError(
            f"Could not find annotations/sentences in JSON. Keys: {list(data.keys())}"
        )

    refs = defaultdict(list)

    for ann in annotations:
        vid = get_video_id_from_ann(ann)
        caption = ann.get("caption", None)

        if vid is None or caption is None:
            continue

        caption = clean_caption(caption)
        if caption:
            refs[vid].append(caption)

    refs = dict(refs)
    print("Videos with references:", len(refs))
    return refs


# ============================================================
# 4. LOAD EMBEDDINGS
# ============================================================

def load_embedding_map(emb_path: str) -> Dict[str, torch.Tensor]:
    payload = torch.load(emb_path, map_location="cpu", weights_only=False)

    video_ids = [str(v) for v in payload["video_ids"]]
    embeddings = payload["embeddings"]

    if embeddings.dim() != 3:
        raise ValueError(f"Expected embeddings [N, T, D], got {tuple(embeddings.shape)}")

    print("Embedding tensor:", tuple(embeddings.shape))

    return {
        vid: embeddings[i]
        for i, vid in enumerate(video_ids)
    }


# ============================================================
# 5. GENERATE PREDICTIONS
# ============================================================

@torch.no_grad()
def generate_predictions(args, model, tokenizer, emb_map, refs_by_video, split_ids, device):
    candidate_ids = []

    for vid in sorted(split_ids[args.split]):
        if vid in emb_map and vid in refs_by_video:
            candidate_ids.append(vid)

    if args.max_videos and args.max_videos > 0:
        random.seed(args.seed)
        random.shuffle(candidate_ids)
        candidate_ids = candidate_ids[: args.max_videos]

    print(f"Evaluating split={args.split}")
    print("Videos to evaluate:", len(candidate_ids))

    predictions = {}
    references = {}

    for vid in tqdm(candidate_ids, desc="Generating captions"):
        video_emb = emb_map[vid].float().unsqueeze(0).to(device)

        caption = model.generate(
            video_emb,
            tokenizer=tokenizer,
            max_new_tokens=args.max_new_tokens,
            min_new_tokens=args.min_new_tokens,
            num_beams=args.num_beams,
            length_penalty=args.length_penalty,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            greedy=(args.num_beams == 1),
            temperature=args.temperature,
            topk_frames=args.topk_frames if args.topk_frames > 0 else None,
            uniform_frames=args.uniform_frames if args.uniform_frames > 0 else None,
        )

        caption = clean_caption(caption)

        predictions[vid] = caption
        references[vid] = refs_by_video[vid]

    return predictions, references


# ============================================================
# 6. PREFERRED METRICS: PYCOCOEVALCAP
# ============================================================

def compute_pycoco_metrics(predictions, references):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.cider.cider import Cider

    # This version expects:
    # gts[id] = ["ref caption 1", "ref caption 2", ...]
    # res[id] = ["generated caption"]
    gts = {}
    res = {}

    for i, vid in enumerate(predictions.keys()):
        gts[i] = references[vid]
        res[i] = [predictions[vid]]

    scorers = [
        (Bleu(4), ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]),
        (Meteor(), "METEOR"),
        (Rouge(), "ROUGE-L"),
        (Cider(), "CIDEr"),
    ]

    results = {}

    for scorer, method in scorers:
        score, _ = scorer.compute_score(gts, res)

        if isinstance(method, list):
            for m, s in zip(method, score):
                results[m] = float(s)
        else:
            results[method] = float(score)

    return results


# ============================================================
# 7. FALLBACK METRICS
# ============================================================

def lcs_length(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    return dp[m][n]


def rouge_l_single(pred: str, refs: List[str]) -> float:
    pred_tokens = pred.split()
    if not pred_tokens:
        return 0.0

    best = 0.0

    for ref in refs:
        ref_tokens = ref.split()
        if not ref_tokens:
            continue

        lcs = lcs_length(pred_tokens, ref_tokens)
        precision = lcs / max(len(pred_tokens), 1)
        recall = lcs / max(len(ref_tokens), 1)

        if precision + recall == 0:
            f_score = 0.0
        else:
            f_score = (2 * precision * recall) / (precision + recall)

        best = max(best, f_score)

    return best


def compute_fallback_metrics(predictions: Dict[str, str], references: Dict[str, List[str]]):
    results = {}

    # ROUGE-L fallback
    rouge_scores = []
    for vid, pred in predictions.items():
        rouge_scores.append(rouge_l_single(pred, references[vid]))
    results["ROUGE-L"] = sum(rouge_scores) / max(len(rouge_scores), 1)

    # BLEU fallback through NLTK if available
    try:
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

        refs_tokenized = []
        preds_tokenized = []

        for vid, pred in predictions.items():
            refs_tokenized.append([r.split() for r in references[vid]])
            preds_tokenized.append(pred.split())

        smoother = SmoothingFunction().method4

        results["BLEU-1"] = corpus_bleu(
            refs_tokenized,
            preds_tokenized,
            weights=(1.0, 0, 0, 0),
            smoothing_function=smoother,
        )
        results["BLEU-2"] = corpus_bleu(
            refs_tokenized,
            preds_tokenized,
            weights=(0.5, 0.5, 0, 0),
            smoothing_function=smoother,
        )
        results["BLEU-3"] = corpus_bleu(
            refs_tokenized,
            preds_tokenized,
            weights=(1 / 3, 1 / 3, 1 / 3, 0),
            smoothing_function=smoother,
        )
        results["BLEU-4"] = corpus_bleu(
            refs_tokenized,
            preds_tokenized,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoother,
        )

    except Exception as exc:
        print("NLTK BLEU unavailable:", exc)

    return results


def compute_metrics(predictions: Dict[str, str], references: Dict[str, List[str]]):
    try:
        print("Using pycocoevalcap metrics.")
        return compute_pycoco_metrics(predictions, references)
    except Exception as exc:
        print("pycocoevalcap unavailable or failed:", exc)
        print("Using fallback BLEU/ROUGE-L metrics.")
        return compute_fallback_metrics(predictions, references)


# ============================================================
# 8. SAVE OUTPUTS
# ============================================================

def save_outputs(args, predictions, references, metrics):
    os.makedirs(args.output_dir, exist_ok=True)

    pred_path = os.path.join(args.output_dir, f"predictions_{args.split}.json")
    ref_path = os.path.join(args.output_dir, f"references_{args.split}.json")
    metrics_path = os.path.join(args.output_dir, f"metrics_{args.split}.json")

    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)

    with open(ref_path, "w", encoding="utf-8") as f:
        json.dump(references, f, indent=2, ensure_ascii=False)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("Saved predictions:", pred_path)
    print("Saved references :", ref_path)
    print("Saved metrics    :", metrics_path)


# ============================================================
# 9. MAIN
# ============================================================

def main(args):
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", device)
    print("Checkpoint:", args.checkpoint)

    model, tokenizer = load_model(args, device)
    refs_by_video = load_references_by_video(args.annotations_path)
    emb_map = load_embedding_map(args.emb_path)
    split_ids = load_msrvtt_split_ids(args.annotations_path)

    if args.split == "val" and len(split_ids["val"]) == 0:
        print("Val split empty. Falling back to test split.")
        args.split = "test"

    predictions, references = generate_predictions(
        args=args,
        model=model,
        tokenizer=tokenizer,
        emb_map=emb_map,
        refs_by_video=refs_by_video,
        split_ids=split_ids,
        device=device,
    )

    print("\nSample predictions")
    for i, vid in enumerate(list(predictions.keys())[:10]):
        print("video_id:", vid)
        print("GEN:", predictions[vid])
        print("REF[0]:", references[vid][0])
        print("---")

    metrics = compute_metrics(predictions, references)

    print("\nMetrics")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    save_outputs(args, predictions, references, metrics)


# ============================================================
# 10. ARGS
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--emb_path", type=str, required=True)
    parser.add_argument("--annotations_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/metrics")

    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--max_videos", type=int, default=0)

    parser.add_argument("--max_new_tokens", type=int, default=40)
    parser.add_argument("--min_new_tokens", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--num_beams", type=int, default=3)
    parser.add_argument("--length_penalty", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.10)
    parser.add_argument("--no_repeat_ngram_size", type=int, default=3)

    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)

    # Fallback config if checkpoint does not include args.
    parser.add_argument("--video_dim", type=int, default=512)
    parser.add_argument("--d_model", type=int, default=384)
    parser.add_argument("--num_event_tokens", type=int, default=8)
    parser.add_argument("--max_video_tokens", type=int, default=16)
    parser.add_argument("--max_text_len", type=int, default=128)
    parser.add_argument("--decoder_layers", type=int, default=4)
    parser.add_argument("--decoder_heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--topk_frames", type=int, default=0)
    parser.add_argument("--uniform_frames", type=int, default=0)

    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
