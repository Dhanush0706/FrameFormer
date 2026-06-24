"""
mobilecap_temporal_architecture.py

First version of the new efficient video captioning architecture.

Main idea:
    Instead of mean-pooling all video/frame/view embeddings into one vector,
    this model learns to compress a sequence of video embeddings [B, T, D]
    into a small number of caption-relevant event tokens [B, K+1, H].

Architecture:
    video_feats [B, T, D]
        -> Linear projection
        -> Temporal positional encoding
        -> Depthwise temporal convolution
        -> Lightweight GRU temporal encoder
        -> Query-based event-token compressor
        -> Transformer caption decoder
        -> vocabulary logits [B, L, vocab_size]

This is intentionally designed as a drop-in replacement for your current
video-only caption model: forward(video_emb, input_ids) returns logits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. CONFIG
# ============================================================

@dataclass
class TemporalCaptionConfig:
    # Dimension of each precomputed video/frame embedding.
    # CLIP ViT-B/32 is often 512; change this if your .pt embeddings use another dim.
    video_dim: int = 512

    # Hidden dimension used inside our captioning model.
    d_model: int = 384

    # Number of compressed visual/event tokens.
    # This is the K in "select/compress K important temporal units".
    num_event_tokens: int = 8

    # Maximum number of frame/view embeddings per video.
    max_video_tokens: int = 64

    # Caption sequence length.
    max_text_len: int = 128

    # Decoder settings.
    decoder_layers: int = 4
    decoder_heads: int = 6
    decoder_ff_dim: int = 1536
    dropout: float = 0.1

    # Token ids. These are filled from the tokenizer where possible.
    vocab_size: int = 30000
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2


# ============================================================
# 2. TOKENIZER ADAPTER
# ============================================================

class TokenizerAdapter:
    """
    Small wrapper around HuggingFace tokenizers.Tokenizer-style tokenizers.

    Your current dataset expects:
        tokenizer.encode(text, add_special_tokens=True) -> List[int]
        tokenizer.pad_token_id

    Raw tokenizers.Tokenizer usually returns an Encoding object, so this wrapper
    normalizes that behavior.
    """

    def __init__(self, tokenizer_path: str):
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError(
                "Please install tokenizers: pip install tokenizers"
            ) from exc

        self.tk = Tokenizer.from_file(tokenizer_path)

        self.pad_token_id = self._token_id_or_default(["[PAD]", "<pad>", "<PAD>"], 0)
        self.bos_token_id = self._token_id_or_default(["[BOS]", "<bos>", "<s>", "[CLS]"], 1)
        self.eos_token_id = self._token_id_or_default(["[EOS]", "<eos>", "</s>", "[SEP]"], 2)

    @property
    def vocab_size(self) -> int:
        return self.tk.get_vocab_size()

    def _token_id_or_default(self, candidates: List[str], default: int) -> int:
        for token in candidates:
            token_id = self.tk.token_to_id(token)
            if token_id is not None:
                return int(token_id)
        return default

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        enc = self.tk.encode(text, add_special_tokens=add_special_tokens)
        return list(enc.ids)

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return self.tk.decode(ids, skip_special_tokens=skip_special_tokens)


# ============================================================
# 3. POSITIONAL ENCODING
# ============================================================

class LearnedPositionalEncoding(nn.Module):
    """
    Learned positional encoding.

    We use learned positions instead of sinusoidal positions because the model is
    small and the maximum video/text lengths are fixed and known.
    """

    def __init__(self, max_len: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.pos_embedding = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, H]
        """
        B, L, H = x.shape
        positions = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        return self.dropout(x + self.pos_embedding(positions))


# ============================================================
# 4. TEMPORAL EVENT COMPRESSOR
# ============================================================

class TemporalEventCompressor(nn.Module):
    """
    Converts dense video tokens [B, T, D] into compact event tokens [B, K+1, H].

    Why this is better than mean pooling:
        Mean pooling: all frames/views contribute equally and order is lost.
        This module: preserves temporal order, models local motion, and learns
        caption-relevant event tokens through cross-attention.

    The K event tokens are not hard-selected frames yet. They are learned summary
    tokens that attend to useful temporal regions. This is more stable for the
    first working model.
    """

    def __init__(self, config: TemporalCaptionConfig):
        super().__init__()
        self.config = config

        self.input_proj = nn.Linear(config.video_dim, config.d_model)
        self.video_pos = LearnedPositionalEncoding(
            max_len=config.max_video_tokens,
            d_model=config.d_model,
            dropout=config.dropout,
        )

        # Depthwise 1D convolution captures local temporal changes cheaply.
        self.depthwise_temporal_conv = nn.Conv1d(
            in_channels=config.d_model,
            out_channels=config.d_model,
            kernel_size=3,
            padding=1,
            groups=config.d_model,
        )
        self.pointwise_conv = nn.Conv1d(
            in_channels=config.d_model,
            out_channels=config.d_model,
            kernel_size=1,
        )
        self.conv_norm = nn.LayerNorm(config.d_model)

        # Lightweight sequence model for temporal order.
        self.temporal_gru = nn.GRU(
            input_size=config.d_model,
            hidden_size=config.d_model,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.gru_norm = nn.LayerNorm(config.d_model)

        # Learnable event queries. These act like K caption-relevant slots.
        self.event_queries = nn.Parameter(
            torch.randn(config.num_event_tokens, config.d_model) * 0.02
        )
        self.event_cross_attn = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.decoder_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.event_norm = nn.LayerNorm(config.d_model)

        # Frame importance scorer for interpretability and later hard top-K work.
        self.frame_scorer = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),
            nn.GELU(),
            nn.Linear(config.d_model // 2, 1),
        )

    def forward(
            self, 
            video_feats: torch.Tensor, 
            topk_frames: int | None = None, 
            uniform_frames: int | None = None,) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            video_feats:
                [B, T, D] for temporal/frame embeddings, or
                [B, D] for old mean-pooled embeddings.

        Returns:
            event_tokens: [B, K+1, H]
                First token is a weighted global token.
                Remaining K tokens are learned event tokens.

            frame_scores: [B, T]
                Importance distribution over input temporal positions.
        """
        if video_feats.dim() == 2:
            # Backward compatibility with the old pipeline.
            video_feats = video_feats.unsqueeze(1)  # [B, 1, D]

        if video_feats.dim() != 3:
            raise ValueError(
                f"Expected video_feats with shape [B, T, D] or [B, D], got {video_feats.shape}"
            )

        B, T, D = video_feats.shape
        if T > self.config.max_video_tokens:
            raise ValueError(
                f"T={T} is greater than max_video_tokens={self.config.max_video_tokens}. "
                "Increase config.max_video_tokens or sample fewer temporal embeddings."
            )

        x = self.input_proj(video_feats)  # [B, T, H]
        x = self.video_pos(x)

        # Local temporal modeling: [B, T, H] -> [B, H, T] -> [B, T, H]
        conv_in = x.transpose(1, 2)
        conv_out = self.depthwise_temporal_conv(conv_in)
        conv_out = F.gelu(self.pointwise_conv(conv_out))
        conv_out = conv_out.transpose(1, 2)
        x = self.conv_norm(x + conv_out)

        # Sequence modeling.
        gru_out, _ = self.temporal_gru(x)
        x = self.gru_norm(x + gru_out)

        # Soft frame importance scores.
        frame_logits = self.frame_scorer(x).squeeze(-1)  # [B, T]
        frame_scores = F.softmax(frame_logits, dim=-1)   # [B, T]

        original_frame_scores = frame_scores

        B, T, H = x.shape

        if topk_frames is not None and topk_frames > 0 and topk_frames < T:
            # Learned Top-K frame selection
            _, selected_idx = torch.topk(frame_scores, k=topk_frames, dim=1)
            selected_idx = torch.sort(selected_idx, dim=1).values

            gather_idx = selected_idx.unsqueeze(-1).expand(-1, -1, H)
            x = torch.gather(x, dim=1, index=gather_idx)

            frame_scores = torch.gather(frame_scores, dim=1, index=selected_idx)
            frame_scores = frame_scores / frame_scores.sum(dim=1, keepdim=True).clamp_min(1e-6)

        elif uniform_frames is not None and uniform_frames > 0 and uniform_frames < T:
            # Uniform frame selection baseline
            selected_idx_1d = torch.linspace(
                0,
                T - 1,
                steps=uniform_frames,
                device=x.device,
            ).long()

            selected_idx = selected_idx_1d.unsqueeze(0).expand(B, -1)

            gather_idx = selected_idx.unsqueeze(-1).expand(-1, -1, H)
            x = torch.gather(x, dim=1, index=gather_idx)

            frame_scores = torch.gather(frame_scores, dim=1, index=selected_idx)
            frame_scores = frame_scores / frame_scores.sum(dim=1, keepdim=True).clamp_min(1e-6)

        # Weighted global token gives one compact global summary.
        global_token = torch.sum(x * frame_scores.unsqueeze(-1), dim=1, keepdim=True)

        # K learned event tokens attend to the temporal sequence.
        queries = self.event_queries.unsqueeze(0).expand(B, -1, -1)  # [B, K, H]
        event_tokens, _ = self.event_cross_attn(
            query=queries,
            key=x,
            value=x,
            need_weights=False,
        )
        event_tokens = self.event_norm(event_tokens)

        # Final compact visual memory: [global token + K event tokens]
        visual_memory = torch.cat([global_token, event_tokens], dim=1)  # [B, K+1, H]
        return visual_memory, original_frame_scores


# ============================================================
# 5. CAPTION DECODER
# ============================================================

class TemporalCaptionModel(nn.Module):
    """
    Efficient video captioning model with temporal event compression.

    forward(video_feats, input_ids) returns logits [B, L, vocab_size], matching
    your current training loop style.
    """

    def __init__(self, config: TemporalCaptionConfig):
        super().__init__()
        self.config = config

        self.video_compressor = TemporalEventCompressor(config)

        self.token_embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.d_model,
            padding_idx=config.pad_token_id,
        )
        self.text_pos = LearnedPositionalEncoding(
            max_len=config.max_text_len,
            d_model=config.d_model,
            dropout=config.dropout,
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=config.decoder_heads,
            dim_feedforward=config.decoder_ff_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer=decoder_layer,
            num_layers=config.decoder_layers,
        )

        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying usually improves small language decoders.
        self.lm_head.weight = self.token_embedding.weight

        self._init_parameters()

    def _init_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _causal_mask(self, length: int, device: torch.device) -> torch.Tensor:
        # True means "masked" for boolean masks in PyTorch Transformer.
        return torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=device),
            diagonal=1,
        )

    def forward(
        self,
        video_feats: torch.Tensor,
        input_ids: torch.Tensor,
        return_frame_scores: bool = False,
        topk_frames : int | None = None,
        uniform_frames: int | None = None,
    ):
        """
        Args:
            video_feats: [B, T, D] or [B, D]
            input_ids: [B, L]
            return_frame_scores: if True, return (logits, frame_scores)

        Returns:
            logits: [B, L, vocab_size]
        """
        B, L = input_ids.shape
        if L > self.config.max_text_len:
            raise ValueError(
                f"Caption length L={L} exceeds max_text_len={self.config.max_text_len}."
            )

        visual_memory, frame_scores = self.video_compressor(
                video_feats,
                topk_frames=topk_frames,
                uniform_frames=uniform_frames,
            )

        tgt = self.token_embedding(input_ids)
        tgt = self.text_pos(tgt)

        causal_mask = self._causal_mask(L, input_ids.device)
        tgt_key_padding_mask = input_ids.eq(self.config.pad_token_id)

        decoded = self.decoder(
            tgt=tgt,
            memory=visual_memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        decoded = self.final_norm(decoded)
        logits = self.lm_head(decoded)

        if return_frame_scores:
            return logits, frame_scores
        return logits

    @staticmethod
    def _get_banned_tokens_for_no_repeat(tokens, no_repeat_ngram_size):
        if no_repeat_ngram_size <= 0:
            return []

        if len(tokens) < no_repeat_ngram_size - 1:
            return []

        banned_tokens = []
        prefix = tuple(tokens[-(no_repeat_ngram_size - 1):])

        for i in range(len(tokens) - no_repeat_ngram_size + 1):
            ngram = tuple(tokens[i : i + no_repeat_ngram_size])
            if ngram[:-1] == prefix:
                banned_tokens.append(ngram[-1])

        return banned_tokens


    def _clean_decoded_caption(self, text):
        text = text.replace("[BOS]", "")
        text = text.replace("[EOS]", "")
        text = text.replace("[PAD]", "")
        text = " ".join(text.split())
        return text.strip()


    @torch.no_grad()
    def generate(
        self,
        video_feats,
        tokenizer=None,
        max_new_tokens=40,
        min_new_tokens=5,
        temperature=1.0,
        greedy=True,
        num_beams=1,
        length_penalty=0.9,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
        topk_frames: int | None = None,
        uniform_frames: int | None = None,
    ):
        self.eval()

        if video_feats.dim() == 2:
            video_feats = video_feats.unsqueeze(0)
        elif video_feats.dim() == 1:
            video_feats = video_feats.unsqueeze(0).unsqueeze(0)

        device = next(self.parameters()).device
        video_feats = video_feats.to(device)

        bos = self.config.bos_token_id
        eos = self.config.eos_token_id

        # -----------------------------
        # Greedy decoding
        # -----------------------------
        if num_beams <= 1:
            generated = torch.tensor([[bos]], dtype=torch.long, device=device)

            for step in range(max_new_tokens):
                logits = self.forward(video_feats, generated,topk_frames=topk_frames,uniform_frames=uniform_frames,)
                next_logits = logits[:, -1, :] / max(temperature, 1e-6)

                # Do not allow EOS too early
                if step < min_new_tokens:
                    next_logits[:, eos] = -float("inf")

                # Repetition penalty
                if repetition_penalty != 1.0:
                    for token_id in set(generated[0].tolist()):
                        if next_logits[0, token_id] < 0:
                            next_logits[0, token_id] *= repetition_penalty
                        else:
                            next_logits[0, token_id] /= repetition_penalty

                # No-repeat ngram
                banned = self._get_banned_tokens_for_no_repeat(
                    generated[0].tolist(),
                    no_repeat_ngram_size,
                )
                if banned:
                    next_logits[0, banned] = -float("inf")

                if greedy:
                    next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    probs = torch.softmax(next_logits, dim=-1)
                    next_id = torch.multinomial(probs, num_samples=1)

                generated = torch.cat([generated, next_id], dim=1)

                if int(next_id.item()) == eos:
                    break

            ids = generated[0].tolist()

            if tokenizer is None:
                return " ".join(map(str, ids))

            text = tokenizer.decode(ids, skip_special_tokens=True)
            return self._clean_decoded_caption(text)

        # -----------------------------
        # Beam search decoding
        # -----------------------------
        beams = [
            (
                torch.tensor([[bos]], dtype=torch.long, device=device),
                0.0,
                False,
            )
        ]

        for step in range(max_new_tokens):
            candidates = []

            for seq, score, finished in beams:
                if finished:
                    candidates.append((seq, score, finished))
                    continue

                logits = self.forward(video_feats, seq, topk_frames=topk_frames,uniform_frames=uniform_frames,)
                next_logits = logits[:, -1, :] / max(temperature, 1e-6)

                # Do not allow EOS too early
                if step < min_new_tokens:
                    next_logits[:, eos] = -float("inf")

                # Repetition penalty
                if repetition_penalty != 1.0:
                    for token_id in set(seq[0].tolist()):
                        if next_logits[0, token_id] < 0:
                            next_logits[0, token_id] *= repetition_penalty
                        else:
                            next_logits[0, token_id] /= repetition_penalty

                # No-repeat ngram
                banned = self._get_banned_tokens_for_no_repeat(
                    seq[0].tolist(),
                    no_repeat_ngram_size,
                )
                if banned:
                    next_logits[0, banned] = -float("inf")

                log_probs = torch.log_softmax(next_logits, dim=-1)
                topk_log_probs, topk_ids = torch.topk(log_probs, k=num_beams, dim=-1)

                for k in range(num_beams):
                    next_id = topk_ids[0, k].view(1, 1)
                    next_score = score + float(topk_log_probs[0, k].item())
                    next_seq = torch.cat([seq, next_id], dim=1)
                    next_finished = int(next_id.item()) == eos

                    candidates.append((next_seq, next_score, next_finished))

            def normalized_score(item):
                seq, score, _ = item
                length = max(seq.size(1) - 1, 1)
                return score / (length ** length_penalty)

            beams = sorted(candidates, key=normalized_score, reverse=True)[:num_beams]

            if all(finished for _, _, finished in beams):
                break

        best_seq, _, _ = sorted(beams, key=normalized_score, reverse=True)[0]
        ids = best_seq[0].tolist()

        if tokenizer is None:
            return " ".join(map(str, ids))

        text = tokenizer.decode(ids, skip_special_tokens=False)
        return self._clean_decoded_caption(text)
# ============================================================
# 6. BUILD FUNCTION
# ============================================================

def build_temporal_video_caption_model(
    tokenizer_path: str,
    video_dim: int = 512,
    d_model: int = 384,
    num_event_tokens: int = 8,
    max_video_tokens: int = 64,
    max_text_len: int = 128,
    decoder_layers: int = 4,
    decoder_heads: int = 6,
    dropout: float = 0.1,
) -> Tuple[TemporalCaptionModel, TokenizerAdapter]:
    """
    Replacement for your current build_videoonly_model(...).

    Usage:
        model, tokenizer = build_temporal_video_caption_model(TOKENIZER_PATH)
    """
    tokenizer = TokenizerAdapter(tokenizer_path)

    config = TemporalCaptionConfig(
        video_dim=video_dim,
        d_model=d_model,
        num_event_tokens=num_event_tokens,
        max_video_tokens=max_video_tokens,
        max_text_len=max_text_len,
        decoder_layers=decoder_layers,
        decoder_heads=decoder_heads,
        dropout=dropout,
        vocab_size=tokenizer.vocab_size,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    model = TemporalCaptionModel(config)
    return model, tokenizer


# ============================================================
# 7. QUICK SHAPE TEST
# ============================================================

if __name__ == "__main__":
    # This test does not load the tokenizer. It only checks model tensor shapes.
    cfg = TemporalCaptionConfig(
        video_dim=512,
        d_model=384,
        num_event_tokens=8,
        max_video_tokens=32,
        max_text_len=128,
        vocab_size=10000,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )

    model = TemporalCaptionModel(cfg)

    B = 2
    T = 16
    D = 512
    L = 20

    video = torch.randn(B, T, D)
    tokens = torch.randint(low=3, high=cfg.vocab_size, size=(B, L))

    logits, scores = model(video, tokens, return_frame_scores=True)

    print("video input:", video.shape)
    print("token input:", tokens.shape)
    print("logits:", logits.shape)
    print("frame scores:", scores.shape)
    print("params (M):", sum(p.numel() for p in model.parameters()) / 1e6)
