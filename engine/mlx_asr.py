"""Pure-MLX runtime for Cohere Transcribe 2 (Nano and 2B).

Loads weights directly from the local Hugging Face safetensors cache with zero PyTorch
or transformers dependency, folds encoder BatchNorm into depthwise convolutions, supports
4-bit / 8-bit / bf16 quantization, exact prefix-verified decoding (self- and cross-speculative),
per-token entropy on GPU, and pure-NumPy CTC + word-boundary forced alignment.
"""
from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer, pre_tokenizers

SR = 16000
LOG_ZERO_GUARD = 2.0 ** -24
MEL_EPS = 1e-5
MAX_NEW_TOKENS = 512


# ---------------------------------------------------------------- Mel feature extraction
def _slaney_mel_filter_bank(num_freq_bins: int = 257, num_mel_filters: int = 128,
                            min_freq: float = 0.0, max_freq: float = 8000.0,
                            sr: int = 16000) -> np.ndarray:
    """Exact match to transformers.audio_utils.mel_filter_bank(..., norm='slaney', mel_scale='slaney')."""
    f_min, f_sp = 0.0, 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(f):
        f = np.asarray(f, dtype=np.float64)
        return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-12) / min_log_hz) / logstep,
                        (f - f_min) / f_sp)

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)),
                        f_min + f_sp * m)

    fft_freqs = np.linspace(0.0, sr / 2.0, num_freq_bins, dtype=np.float64)
    mel_pts = np.linspace(hz_to_mel(min_freq), hz_to_mel(max_freq), num_mel_filters + 2, dtype=np.float64)
    hz_pts = mel_to_hz(mel_pts)
    fdiff = np.diff(hz_pts)
    ramps = hz_pts[None, :] - fft_freqs[:, None]
    lower = -ramps[:, :-2] / fdiff[:-1]
    upper = ramps[:, 2:] / fdiff[1:]
    fb = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (hz_pts[2:num_mel_filters + 2] - hz_pts[:num_mel_filters])
    fb *= enorm[None, :]
    return np.ascontiguousarray(fb.T.astype(np.float32))  # (128, 257)


class MelExtractor:
    """Exact NumPy equivalent of CohereAsrFeatureExtractor (single-clip and long-audio chunking)."""
    def __init__(self, n_fft: int = 512, win_length: int = 400, hop_length: int = 160,
                 n_mels: int = 128, preemphasis: float = 0.97, dither: float = 1e-5,
                 max_audio_clip_s: float = 35.0, overlap_chunk_s: float = 5.0,
                 min_energy_window_samples: int = 1600):
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.preemphasis = preemphasis
        self.dither = dither
        self.max_audio_clip_s = max_audio_clip_s
        self.overlap_chunk_s = overlap_chunk_s
        self.min_energy_window_samples = min_energy_window_samples
        self.mel_fb = _slaney_mel_filter_bank(n_fft // 2 + 1, n_mels, 0.0, SR / 2.0, SR)  # (128, 257)
        # torch.hann_window(400, periodic=False) padded symmetrically to n_fft=512
        win = np.hanning(win_length).astype(np.float32)
        pad_l = (n_fft - win_length) // 2
        self.window = np.pad(win, (pad_l, n_fft - win_length - pad_l), mode='constant')

    def split_chunks(self, audio: np.ndarray) -> list[np.ndarray]:
        fast_limit = max(0.0, self.max_audio_clip_s - self.overlap_chunk_s)
        if len(audio) / SR <= fast_limit:
            return [audio]
        chunk_size = max(1, int(round(self.max_audio_clip_s * SR)))
        if len(audio) <= chunk_size:
            return [audio]
        ctx_size = max(1, int(round(self.overlap_chunk_s * SR)))
        win = self.min_energy_window_samples
        chunks, idx, total = [], 0, len(audio)
        while idx < total:
            if idx + chunk_size >= total:
                chunks.append(audio[idx:total])
                break
            s0 = max(idx, idx + chunk_size - ctx_size)
            s1 = min(idx + chunk_size, total)
            if s1 <= s0:
                sp = idx + chunk_size
            elif s1 - s0 <= win:
                sp = (s0 + s1) // 2
            else:
                seg = audio[s0:s1]
                n_w = (len(seg) - win) // win
                if n_w <= 0:
                    sp = s0
                else:
                    blocks = seg[:n_w * win].reshape(n_w, win)
                    e = np.mean(blocks * blocks, axis=1)
                    sp = s0 + int(np.argmin(e)) * win
            sp = max(idx + 1, min(sp, total))
            chunks.append(audio[idx:sp])
            idx = sp
        return [c for c in chunks if len(c) > 0]

    def extract(self, audio: np.ndarray) -> tuple[np.ndarray, int]:
        """Returns (mel_features [1, T_mel, 128] float32, valid_frames int)."""
        x = np.asarray(audio, dtype=np.float32)
        n = len(x)
        if self.dither > 0 and n > 0:
            rng = np.random.default_rng(n)
            x = x + (self.dither * rng.standard_normal(n)).astype(np.float32)
        if self.preemphasis:
            y = np.empty_like(x)
            y[0] = x[0]
            y[1:] = x[1:] - self.preemphasis * x[:-1]
            x = y
        pad = self.n_fft // 2
        padded = np.pad(x, (pad, pad), mode='constant')
        n_frames = 1 + (len(padded) - self.n_fft) // self.hop_length
        # Zero-copy strided frame view
        stride = padded.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            padded, shape=(n_frames, self.n_fft), strides=(stride * self.hop_length, stride)
        )
        spec = np.fft.rfft(frames * self.window[None, :], axis=-1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)  # (T, 257)
        mel = power @ self.mel_fb.T  # (T, 128)
        mel = np.log(mel + LOG_ZERO_GUARD)
        valid = n // self.hop_length  # exact match to CohereAsrFeatureExtractor
        if valid > 1:
            v = mel[:valid]
            mean = v.mean(axis=0, keepdims=True)
            var = ((v - mean) ** 2).sum(axis=0, keepdims=True) / (valid - 1)
            mel = (mel - mean) / (np.sqrt(var) + MEL_EPS)
        if valid < n_frames:
            mel[valid:] = 0.0
        return mel[None, :, :].astype(np.float32), valid


# ---------------------------------------------------------------- MLX Model Components
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


_INV_LN2 = 1.0 / math.log(2.0)
_swiglu_act = mx.compile(lambda g, u: nn.silu(g) * u, shapeless=True)
_glu_act = mx.compile(lambda a, b: a * mx.sigmoid(b), shapeless=True)


def _argmax_and_entropy(logits_1d: mx.array) -> tuple[mx.array, mx.array]:
    last = logits_1d.astype(mx.float32)
    nxt = mx.argmax(last)
    lp = last - mx.logsumexp(last)
    ent = -(mx.exp(lp) * lp).sum() * _INV_LN2
    return nxt, ent


_argmax_and_entropy_c = mx.compile(_argmax_and_entropy, shapeless=True)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, bias: bool = True):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=bias)
        self.up_proj = nn.Linear(dim, hidden, bias=bias)
        self.down_proj = nn.Linear(hidden, dim, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(_swiglu_act(self.gate_proj(x), self.up_proj(x)))


class Subsampler(nn.Module):
    """3-stage Conv2d (8x subsampling) + Linear. Expects (B, T_mel, 128)."""
    def __init__(self, cfg: dict):
        super().__init__()
        c = cfg['subsampling_conv_channels']
        k = cfg['subsampling_conv_kernel_size']
        s = cfg['subsampling_conv_stride']
        p = (k - 1) // 2
        self.stride = s
        self.conv0 = nn.Conv2d(1, c, kernel_size=k, stride=s, padding=p)
        self.dw1 = nn.Conv2d(c, c, kernel_size=k, stride=s, padding=p, groups=c)
        self.pw1 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)
        self.dw2 = nn.Conv2d(c, c, kernel_size=k, stride=s, padding=p, groups=c)
        self.pw2 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)
        out_f = cfg['num_mel_bins'] // (s ** 3)
        self.linear = nn.Linear(c * out_f, cfg['hidden_size'], bias=True)

    @staticmethod
    def _mask_len(x: mx.array, length: int) -> mx.array:
        t = x.shape[1]
        if length >= t:
            return x
        m = (mx.arange(t) < length).astype(x.dtype)[None, :, None, None]
        return x * m

    def __call__(self, x: mx.array, valid_mel: int) -> tuple[mx.array, int]:
        # x: (B, T_mel, 128) -> (B, T_mel, 128, 1)
        h = x[:, :, :, None]
        cur = valid_mel
        if cur < h.shape[1]:
            h = self._mask_len(h, cur)

        h = self.conv0(h)
        cur = (cur - 1) // self.stride + 1
        h = self._mask_len(h, cur)
        h = nn.silu(h)

        h = self.dw1(h)
        cur = (cur - 1) // self.stride + 1
        h = self._mask_len(h, cur)
        h = self.pw1(h)
        h = self._mask_len(h, cur)
        h = nn.silu(h)

        h = self.dw2(h)
        cur = (cur - 1) // self.stride + 1
        h = self._mask_len(h, cur)
        h = self.pw2(h)
        h = self._mask_len(h, cur)
        h = nn.silu(h)

        # linear.weight columns were permuted at load time to match NHWC (F, C) flatten order
        h = h.reshape(h.shape[0], h.shape[1], -1)
        return self.linear(h), cur


class EncoderAttention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.n_heads = cfg['num_attention_heads']
        self.n_kv = cfg.get('num_key_value_heads', self.n_heads)
        self.head_dim = cfg.get('head_dim', cfg['hidden_size'] // self.n_heads)
        self.scale = self.head_dim ** -0.5
        self.rope_base = float(cfg['rope_parameters']['rope_theta'])
        d = cfg['hidden_size']
        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim, bias=cfg['attention_bias'])
        self.k_proj = nn.Linear(d, self.n_kv * self.head_dim, bias=cfg['attention_bias'])
        self.v_proj = nn.Linear(d, self.n_kv * self.head_dim, bias=cfg['attention_bias'])
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d, bias=True)
        self.q_norm = RMSNorm(self.head_dim, cfg['rms_norm_eps'])
        self.k_norm = RMSNorm(self.head_dim, cfg['rms_norm_eps'])

    def __call__(self, x: mx.array, mask: mx.array | None = None) -> mx.array:
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(b, t, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(b, t, self.n_kv, self.head_dim)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, t, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_base, scale=1.0, offset=0)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_base, scale=1.0, offset=0)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, t, self.n_heads * self.head_dim))


class EncoderConvModule(nn.Module):
    """Conformer convolution module with BatchNorm1d folded into depthwise_conv at load time."""
    def __init__(self, cfg: dict):
        super().__init__()
        d = cfg['hidden_size']
        k = cfg['conv_kernel_size']
        bias = cfg['convolution_bias']
        self.pw1 = nn.Linear(d, 2 * d, bias=bias)
        self.dw = nn.Conv1d(d, d, kernel_size=k, stride=1, padding=(k - 1) // 2, groups=d, bias=True)
        self.pw2 = nn.Linear(d, d, bias=bias)

    def __call__(self, x: mx.array, conv_mask: mx.array | None = None) -> mx.array:
        a, b = mx.split(self.pw1(x), 2, axis=-1)
        h = _glu_act(a, b)
        if conv_mask is not None:
            h = h * conv_mask
        h = self.dw(h)
        h = nn.silu(h)
        return self.pw2(h)


class EncoderBlock(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d = cfg['hidden_size']
        eps = cfg['rms_norm_eps']
        self.norm_ff1 = RMSNorm(d, eps)
        self.ff1 = SwiGLU(d, cfg['intermediate_size'], bias=cfg['mlp_bias'])
        self.norm_att = RMSNorm(d, eps)
        self.self_attn = EncoderAttention(cfg)
        self.norm_conv = RMSNorm(d, eps)
        self.conv = EncoderConvModule(cfg)
        self.norm_ff2 = RMSNorm(d, eps)
        self.ff2 = SwiGLU(d, cfg['intermediate_size'], bias=cfg['mlp_bias'])

    def __call__(self, x: mx.array, attn_mask: mx.array | None = None,
                 conv_mask: mx.array | None = None) -> mx.array:
        x = x + 0.5 * self.ff1(self.norm_ff1(x))
        x = x + self.self_attn(self.norm_att(x), mask=attn_mask)
        x = x + self.conv(self.norm_conv(x), conv_mask=conv_mask)
        x = x + 0.5 * self.ff2(self.norm_ff2(x))
        return x


class DecoderSelfAttention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.n_heads = cfg['num_attention_heads']
        self.n_kv = cfg.get('num_key_value_heads', self.n_heads)
        self.head_dim = cfg.get('head_dim', cfg['hidden_size'] // self.n_heads)
        self.scale = self.head_dim ** -0.5
        self.rope_base = float(cfg['rope_parameters']['rope_theta'])
        d = cfg['hidden_size']
        bias = cfg['attention_bias']
        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(d, self.n_kv * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(d, self.n_kv * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d, bias=bias)
        self.q_norm = RMSNorm(self.head_dim, cfg['rms_norm_eps'])
        self.k_norm = RMSNorm(self.head_dim, cfg['rms_norm_eps'])

    def __call__(self, x: mx.array, k_cache: mx.array, v_cache: mx.array, offset: int) -> tuple[mx.array, mx.array, mx.array]:
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(b, t, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(b, t, self.n_kv, self.head_dim)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, t, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_base, scale=1.0, offset=offset)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_base, scale=1.0, offset=offset)
        end = offset + t
        k_cache[:, :, offset:end, :] = k
        v_cache[:, :, offset:end, :] = v
        keys = k_cache[:, :, :end, :]
        vals = v_cache[:, :, :end, :]
        mask = 'causal' if t > 1 else None
        out = mx.fast.scaled_dot_product_attention(q, keys, vals, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, t, self.n_heads * self.head_dim)), k_cache, v_cache


class DecoderCrossAttention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.n_heads = cfg['num_attention_heads']
        self.head_dim = cfg['head_dim']
        self.scale = self.head_dim ** -0.5
        d = cfg['hidden_size']
        bias = cfg['attention_bias']
        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(d, self.n_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(d, self.n_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d, bias=bias)
        self.q_norm = RMSNorm(self.head_dim, cfg['rms_norm_eps'])
        self.k_norm = RMSNorm(self.head_dim, cfg['rms_norm_eps'])

    def project_kv(self, enc: mx.array) -> tuple[mx.array, mx.array]:
        b, s, _ = enc.shape
        k = self.k_norm(self.k_proj(enc).reshape(b, s, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
        v = self.v_proj(enc).reshape(b, s, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        return k, v

    def __call__(self, x: mx.array, k_enc: mx.array, v_enc: mx.array,
                 enc_mask: mx.array | None = None) -> mx.array:
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(b, t, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k_enc, v_enc, scale=self.scale, mask=enc_mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, t, self.n_heads * self.head_dim))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d = cfg['hidden_size']
        eps = cfg['rms_norm_eps']
        self.input_layernorm = RMSNorm(d, eps)
        self.self_attn = DecoderSelfAttention(cfg)
        self.post_attention_layernorm = RMSNorm(d, eps)
        self.encoder_attn = DecoderCrossAttention(cfg)
        self.final_layernorm = RMSNorm(d, eps)
        self.mlp = SwiGLU(d, cfg['intermediate_size'], bias=cfg['mlp_bias'])

    def __call__(self, x: mx.array, k_cache: mx.array, v_cache: mx.array, offset: int,
                 k_enc: mx.array, v_enc: mx.array, enc_mask: mx.array | None = None):
        h, k_cache, v_cache = self.self_attn(self.input_layernorm(x), k_cache, v_cache, offset)
        x = x + h
        x = x + self.encoder_attn(self.post_attention_layernorm(x), k_enc, v_enc, enc_mask=enc_mask)
        x = x + self.mlp(self.final_layernorm(x))
        return x, k_cache, v_cache


class WordBoundaryBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int, dilation: int):
        super().__init__()
        self.norm_weight = mx.ones((dim,))
        self.norm_bias = mx.zeros((dim,))
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, dilation=dilation,
                              padding=dilation * (kernel_size // 2), bias=True)
        self.pw = nn.Linear(dim, dim, bias=True)

    def __call__(self, x: mx.array, valid_mel: int) -> mx.array:
        # MaskedGroupNorm(num_groups=1): normalize over all channels & valid time frames
        residual = x
        t = x.shape[1]
        if valid_mel < t:
            valid = x[:, :valid_mel, :]
            mean = valid.mean(axis=(1, 2), keepdims=True)
            var = ((valid - mean) ** 2).mean(axis=(1, 2), keepdims=True)
            h = (x - mean) * mx.rsqrt(var + 1e-5)
            h = h * self.norm_weight + self.norm_bias
            m = (mx.arange(t) < valid_mel).astype(x.dtype)[None, :, None]
            h = h * m
        else:
            mean = x.mean(axis=(1, 2), keepdims=True)
            var = ((x - mean) ** 2).mean(axis=(1, 2), keepdims=True)
            h = (x - mean) * mx.rsqrt(var + 1e-5)
            h = h * self.norm_weight + self.norm_bias
        h = self.conv(h)
        h = nn.gelu(h)
        h = self.pw(h)
        return residual + h


class AlignmentHead(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        ecfg = cfg['encoder_config']
        acfg = cfg['alignment_head_config']
        self.ts_layer = acfg['word_timestamp_layer']
        self.wb_layer = acfg['word_boundary_layer']
        self.subsampling_factor = ecfg['subsampling_factor']
        adim = acfg['hidden_size']
        self.ts_head = nn.Linear(ecfg['hidden_size'], acfg['vocab_size'], bias=True)
        self.enc_proj = nn.Linear(ecfg['hidden_size'], adim, bias=True)
        self.subframe_embeddings = mx.zeros((self.subsampling_factor, adim))
        self.mel_proj = nn.Conv1d(ecfg['num_mel_bins'], adim, kernel_size=5, padding=2, bias=True)
        self.blocks = [WordBoundaryBlock(adim, acfg['kernel_size'], d) for d in acfg['word_boundary_dilations']]
        self.classifier = nn.Linear(adim, 2, bias=True)

    def __call__(self, h_ts: mx.array, h_wb: mx.array, mel: mx.array, valid_mel: int) -> tuple[mx.array, mx.array]:
        ts_logits = self.ts_head(h_ts.astype(mx.float32))
        dtype = mx.float32
        t_mel = mel.shape[1]
        proj = self.enc_proj(h_wb.astype(dtype))[:, :, None, :] + self.subframe_embeddings[None, None, :, :]
        proj = proj.reshape(proj.shape[0], -1, proj.shape[-1])
        if proj.shape[1] < t_mel:
            proj = mx.pad(proj, [(0, 0), (0, t_mel - proj.shape[1]), (0, 0)])
        proj = proj[:, :t_mel, :] + self.mel_proj(mel.astype(dtype))
        h = proj
        for blk in self.blocks:
            h = blk(h, valid_mel)
        wb_logits = self.classifier(h)
        if valid_mel < t_mel:
            m = (mx.arange(t_mel) < valid_mel).astype(dtype)[None, :, None]
            wb_logits = wb_logits * m
        return ts_logits, wb_logits


class CohereAsrV2MLX(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        ecfg = cfg['encoder_config']
        dcfg = cfg['decoder_config']
        self.subsampler = Subsampler(ecfg)
        self.encoder_layers = [EncoderBlock(ecfg) for _ in range(ecfg['num_hidden_layers'])]
        self.encoder_norm = RMSNorm(ecfg['hidden_size'], ecfg['rms_norm_eps'])
        self.projector = nn.Linear(ecfg['hidden_size'], dcfg['hidden_size'], bias=False)
        self.embed_tokens = nn.Embedding(dcfg['vocab_size'], dcfg['hidden_size'])
        self.decoder_layers = [DecoderLayer(dcfg) for _ in range(dcfg['num_hidden_layers'])]
        self.decoder_norm = RMSNorm(dcfg['hidden_size'], dcfg['rms_norm_eps'])
        self.alignment_head = AlignmentHead(cfg)
        self.n_dec_layers = dcfg['num_hidden_layers']
        self.n_kv_heads = dcfg['num_key_value_heads']
        self.head_dim = dcfg['head_dim']
        self.eos_id = cfg['eos_token_id']
        self.ts_layer = cfg['alignment_head_config']['word_timestamp_layer']
        self.wb_layer = cfg['alignment_head_config']['word_boundary_layer']

    def encode(self, mel: mx.array, valid_mel: int, want_align: bool = False,
               yield_fn=None, should_yield=None, yield_every: int = 2):
        h, valid_enc = self.subsampler(mel, valid_mel)
        t_enc = h.shape[1]
        if valid_enc < t_enc:
            valid_vec = mx.arange(t_enc) < valid_enc
            conv_mask = valid_vec.astype(h.dtype)[None, :, None]
            # Bidirectional attention mask: (1, 1, 1, T_enc) additive bias
            attn_mask = mx.where(valid_vec, mx.array(0.0, dtype=h.dtype), mx.array(-1e9, dtype=h.dtype))[None, None, None, :]
        else:
            conv_mask = None
            attn_mask = None

        h_ts = h_wb = None
        for i, layer in enumerate(self.encoder_layers):
            h = layer(h, attn_mask=attn_mask, conv_mask=conv_mask)
            if want_align:
                if i == self.ts_layer:
                    h_ts = h
                if i == self.wb_layer:
                    h_wb = h
            if yield_fn is not None and ((i + 1) % yield_every == 0):
                # Keep the Metal command queue shallow so Nano waits at most ~2 layers (~4-6 ms)
                mx.eval(h)
                if should_yield is None or should_yield():
                    yield_fn()

        enc_out = self.encoder_norm(h)
        enc_proj = self.projector(enc_out)
        cross_kv = [layer.encoder_attn.project_kv(enc_proj) for layer in self.decoder_layers]
        align = self.alignment_head(h_ts, h_wb, mel, valid_mel) if want_align else None
        return cross_kv, attn_mask, align

    def decode_step(self, token_ids: mx.array, k_caches: list[mx.array], v_caches: list[mx.array],
                    offset: int, cross_kv: list[tuple[mx.array, mx.array]],
                    enc_mask: mx.array | None = None) -> tuple[mx.array, list[mx.array], list[mx.array]]:
        h = self.embed_tokens(token_ids)
        new_ks, new_vs = [], []
        for i, layer in enumerate(self.decoder_layers):
            k_enc, v_enc = cross_kv[i]
            h, kc, vc = layer(h, k_caches[i], v_caches[i], offset, k_enc, v_enc, enc_mask=enc_mask)
            new_ks.append(kc)
            new_vs.append(vc)
        h = self.decoder_norm(h)
        logits = self.embed_tokens.as_linear(h)
        return logits, new_ks, new_vs


# ---------------------------------------------------------------- Weight loading & quantization
def _load_and_fold_weights(model: CohereAsrV2MLX, safetensors_path: Path, cfg: dict):
    """Map Hugging Face CohereAsrV2 safetensors directly into MLX weights, folding BatchNorm1d."""
    raw = mx.load(str(safetensors_path))
    ecfg = cfg['encoder_config']
    dcfg = cfg['decoder_config']
    acfg = cfg['alignment_head_config']
    n_enc = ecfg['num_hidden_layers']
    n_dec = dcfg['num_hidden_layers']
    c_sub = ecfg['subsampling_conv_channels']
    f_sub = ecfg['num_mel_bins'] // (ecfg['subsampling_conv_stride'] ** 3)

    w: list[tuple[str, mx.array]] = []

    def conv2d_w(k): return raw[k].transpose(0, 2, 3, 1)
    def conv1d_w(k): return raw[k].transpose(0, 2, 1)
    def conv1d_k1_as_linear(k): return raw[k].squeeze(-1)

    # Subsampler
    w.append(('subsampler.conv0.weight', conv2d_w('encoder.pre_encode.conv.0.weight')))
    w.append(('subsampler.conv0.bias', raw['encoder.pre_encode.conv.0.bias']))
    w.append(('subsampler.dw1.weight', conv2d_w('encoder.pre_encode.conv.2.weight')))
    w.append(('subsampler.dw1.bias', raw['encoder.pre_encode.conv.2.bias']))
    w.append(('subsampler.pw1.weight', conv2d_w('encoder.pre_encode.conv.3.weight')))
    w.append(('subsampler.pw1.bias', raw['encoder.pre_encode.conv.3.bias']))
    w.append(('subsampler.dw2.weight', conv2d_w('encoder.pre_encode.conv.5.weight')))
    w.append(('subsampler.dw2.bias', raw['encoder.pre_encode.conv.5.bias']))
    w.append(('subsampler.pw2.weight', conv2d_w('encoder.pre_encode.conv.6.weight')))
    w.append(('subsampler.pw2.bias', raw['encoder.pre_encode.conv.6.bias']))
    # Permute subsampler.linear columns from PyTorch (C, F) to MLX NHWC (F, C)
    lin_w = raw['encoder.pre_encode.out.weight'].reshape(ecfg['hidden_size'], c_sub, f_sub)
    lin_w = lin_w.transpose(0, 2, 1).reshape(ecfg['hidden_size'], c_sub * f_sub)
    w.append(('subsampler.linear.weight', lin_w))
    w.append(('subsampler.linear.bias', raw['encoder.pre_encode.out.bias']))

    # Encoder layers
    for i in range(n_enc):
        sp = f'encoder.layers.{i}'
        dp = f'encoder_layers.{i}'
        w.append((f'{dp}.norm_ff1.weight', raw[f'{sp}.norm_feed_forward1.weight']))
        for proj in ('gate_proj', 'up_proj', 'down_proj'):
            w.append((f'{dp}.ff1.{proj}.weight', raw[f'{sp}.feed_forward1.{proj}.weight']))
            w.append((f'{dp}.ff1.{proj}.bias', raw[f'{sp}.feed_forward1.{proj}.bias']))
        w.append((f'{dp}.norm_att.weight', raw[f'{sp}.norm_self_att.weight']))
        w.append((f'{dp}.self_attn.q_proj.weight', raw[f'{sp}.self_attn.linear_q.weight']))
        w.append((f'{dp}.self_attn.k_proj.weight', raw[f'{sp}.self_attn.linear_k.weight']))
        w.append((f'{dp}.self_attn.v_proj.weight', raw[f'{sp}.self_attn.linear_v.weight']))
        w.append((f'{dp}.self_attn.o_proj.weight', raw[f'{sp}.self_attn.linear_out.weight']))
        w.append((f'{dp}.self_attn.o_proj.bias', raw[f'{sp}.self_attn.linear_out.bias']))
        w.append((f'{dp}.self_attn.q_norm.weight', raw[f'{sp}.self_attn.q_norm.weight']))
        w.append((f'{dp}.self_attn.k_norm.weight', raw[f'{sp}.self_attn.k_norm.weight']))

        # Conformer conv module: fold BatchNorm1d into depthwise conv in fp32 then cast to bf16
        w.append((f'{dp}.norm_conv.weight', raw[f'{sp}.norm_conv.weight']))
        w.append((f'{dp}.conv.pw1.weight', conv1d_k1_as_linear(f'{sp}.conv.pointwise_conv1.weight')))
        w.append((f'{dp}.conv.pw1.bias', raw[f'{sp}.conv.pointwise_conv1.bias']))
        dw_w = raw[f'{sp}.conv.depthwise_conv.weight'].astype(mx.float32)  # (C, 1, K)
        dw_b = raw[f'{sp}.conv.depthwise_conv.bias'].astype(mx.float32)
        bn_w = raw[f'{sp}.conv.batch_norm.weight'].astype(mx.float32)
        bn_b = raw[f'{sp}.conv.batch_norm.bias'].astype(mx.float32)
        bn_m = raw[f'{sp}.conv.batch_norm.running_mean'].astype(mx.float32)
        bn_v = raw[f'{sp}.conv.batch_norm.running_var'].astype(mx.float32)
        scale = bn_w * mx.rsqrt(bn_v + 1e-5)
        folded_w = (dw_w * scale[:, None, None]).transpose(0, 2, 1).astype(mx.bfloat16)  # (C, K, 1)
        folded_b = ((dw_b - bn_m) * scale + bn_b).astype(mx.bfloat16)
        w.append((f'{dp}.conv.dw.weight', folded_w))
        w.append((f'{dp}.conv.dw.bias', folded_b))
        w.append((f'{dp}.conv.pw2.weight', conv1d_k1_as_linear(f'{sp}.conv.pointwise_conv2.weight')))
        w.append((f'{dp}.conv.pw2.bias', raw[f'{sp}.conv.pointwise_conv2.bias']))

        w.append((f'{dp}.norm_ff2.weight', raw[f'{sp}.norm_feed_forward2.weight']))
        for proj in ('gate_proj', 'up_proj', 'down_proj'):
            w.append((f'{dp}.ff2.{proj}.weight', raw[f'{sp}.feed_forward2.{proj}.weight']))
            w.append((f'{dp}.ff2.{proj}.bias', raw[f'{sp}.feed_forward2.{proj}.bias']))

    w.append(('encoder_norm.weight', raw['encoder.final_norm.weight']))
    w.append(('projector.weight', raw['transf_decoder._decoder.encoder_bridge.weight']))

    # Decoder
    w.append(('embed_tokens.weight', raw['transf_decoder._decoder.embedding.token_embedding.weight']))
    for i in range(n_dec):
        sp = f'transf_decoder._decoder.layers.{i}'
        dp = f'decoder_layers.{i}'
        w.append((f'{dp}.input_layernorm.weight', raw[f'{sp}.self_norm.weight']))
        for proj in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'q_norm', 'k_norm'):
            w.append((f'{dp}.self_attn.{proj}.weight', raw[f'{sp}.self_attention.{proj}.weight']))
        w.append((f'{dp}.post_attention_layernorm.weight', raw[f'{sp}.cross_norm.weight']))
        for proj in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'q_norm', 'k_norm'):
            w.append((f'{dp}.encoder_attn.{proj}.weight', raw[f'{sp}.cross_attention.{proj}.weight']))
        w.append((f'{dp}.final_layernorm.weight', raw[f'{sp}.ffn_norm.weight']))
        for proj in ('gate_proj', 'up_proj', 'down_proj'):
            w.append((f'{dp}.mlp.{proj}.weight', raw[f'{sp}.ffn.{proj}.weight']))
    w.append(('decoder_norm.weight', raw['transf_decoder._decoder.final_norm.weight']))

    # Alignment head (keep in float32 like HF _keep_in_fp32_modules_strict, or cast cleanly)
    ts_l = acfg['word_timestamp_layer']
    w.append(('alignment_head.ts_head.weight', conv1d_k1_as_linear(f'aux_ctc.heads.{ts_l}.net.1.weight').astype(mx.float32)))
    w.append(('alignment_head.ts_head.bias', raw[f'aux_ctc.heads.{ts_l}.net.1.bias'].astype(mx.float32)))
    w.append(('alignment_head.enc_proj.weight', raw['aux_ctc.boundary_head.enc_proj.weight'].astype(mx.float32)))
    w.append(('alignment_head.enc_proj.bias', raw['aux_ctc.boundary_head.enc_proj.bias'].astype(mx.float32)))
    w.append(('alignment_head.subframe_embeddings', raw['aux_ctc.boundary_head.sub'].astype(mx.float32)))
    w.append(('alignment_head.mel_proj.weight', conv1d_w('aux_ctc.boundary_head.mel_proj.weight').astype(mx.float32)))
    w.append(('alignment_head.mel_proj.bias', raw['aux_ctc.boundary_head.mel_proj.bias'].astype(mx.float32)))
    for i in range(len(acfg['word_boundary_dilations'])):
        sp = f'aux_ctc.boundary_head.blocks.{i}'
        dp = f'alignment_head.blocks.{i}'
        w.append((f'{dp}.norm_weight', raw[f'{sp}.norm.weight'].astype(mx.float32)))
        w.append((f'{dp}.norm_bias', raw[f'{sp}.norm.bias'].astype(mx.float32)))
        w.append((f'{dp}.conv.weight', conv1d_w(f'{sp}.conv.weight').astype(mx.float32)))
        w.append((f'{dp}.conv.bias', raw[f'{sp}.conv.bias'].astype(mx.float32)))
        w.append((f'{dp}.pw.weight', conv1d_k1_as_linear(f'{sp}.pw.weight').astype(mx.float32)))
        w.append((f'{dp}.pw.bias', raw[f'{sp}.pw.bias'].astype(mx.float32)))
    w.append(('alignment_head.classifier.weight', conv1d_k1_as_linear('aux_ctc.boundary_head.out.weight').astype(mx.float32)))
    w.append(('alignment_head.classifier.bias', raw['aux_ctc.boundary_head.out.bias'].astype(mx.float32)))

    model.load_weights(w)
    del raw, w


# ---------------------------------------------------------------- Pure-NumPy CTC & word boundary alignment
def _ctc_forced_align(log_probs: np.ndarray, targets: list[int], blank: int) -> list[tuple[int, int]]:
    """Exact Viterbi CTC forced alignment. Matches torchaudio.functional.forced_align + merge_tokens.
    log_probs: (T, V) float32; targets: list of L non-blank label ids.
    Returns list of (start_frame, end_frame_exclusive) for each target label.
    """
    T = log_probs.shape[0]
    L = len(targets)
    if L == 0:
        return []
    S = 2 * L + 1  # blank, t0, blank, t1, ..., t_{L-1}, blank
    states = np.full(S, blank, dtype=np.int32)
    states[1::2] = targets
    # Can skip blank (s-2 -> s) only when s is odd >= 3 and states[s] != states[s-2]
    can_skip = np.zeros(S, dtype=bool)
    for s in range(3, S, 2):
        if states[s] != states[s - 2]:
            can_skip[s] = True

    neg_inf = -1e30
    dp = np.full(S, neg_inf, dtype=np.float64)
    dp[0] = log_probs[0, blank]
    dp[1] = log_probs[0, targets[0]]
    bp = np.zeros((T, S), dtype=np.int16)  # 0: stay (s), 1: prev (s-1), 2: skip (s-2)

    emit = log_probs[:, states]  # (T, S)
    idx = np.arange(S)
    skip_idx = np.where(can_skip)[0]

    for t in range(1, T):
        prev = dp
        # stay
        best = prev.copy()
        choice = np.zeros(S, dtype=np.int16)
        # s-1 -> s
        cand1 = prev[:-1]
        better1 = cand1 > best[1:]
        best[1:] = np.where(better1, cand1, best[1:])
        choice[1:] = np.where(better1, 1, choice[1:])
        # s-2 -> s (where allowed)
        if len(skip_idx):
            cand2 = prev[skip_idx - 2]
            better2 = cand2 > best[skip_idx]
            best[skip_idx] = np.where(better2, cand2, best[skip_idx])
            choice[skip_idx] = np.where(better2, 2, choice[skip_idx])
        dp = best + emit[t]
        bp[t] = choice

    # Backtrack from best of last two states (S-1 blank or S-2 last label)
    s = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
    path = np.empty(T, dtype=np.int32)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(bp[t, s])

    # Extract contiguous span for each odd state (2*k + 1)
    spans = []
    for k in range(L):
        st = 2 * k + 1
        pos = np.where(path == st)[0]
        if len(pos) == 0:
            return []
        spans.append((int(pos[0]), int(pos[-1]) + 1))
    return spans


def _place_word_boundaries(start_scores: np.ndarray, end_scores: np.ndarray,
                           anchors: list[tuple[float, float]], window: float = 48,
                           penalty: float = 0.05, min_duration: int = 6) -> list[tuple[int, int]] | None:
    """Identical DP to CohereAsrV2Processor._place_word_boundaries."""
    if not anchors:
        return []
    n_pos = len(start_scores)
    unreachable = -1e18
    prev_start = prev_vals = prev_best = prev_best_idx = None
    back = []
    for boundary in range(2 * len(anchors)):
        anchor = anchors[boundary // 2][boundary % 2]
        lo = int(max(0, math.floor(anchor - window)))
        hi = int(min(n_pos - 1, math.ceil(anchor + window)))
        if lo > hi:
            return None
        positions = np.arange(lo, hi + 1)
        scores = (start_scores if boundary % 2 == 0 else end_scores)[lo:hi + 1] - penalty * np.abs(positions - anchor)
        if prev_vals is None:
            vals = scores
            back.append(None)
        else:
            gap = min_duration if boundary % 2 == 1 else 0
            latest = np.minimum(positions - gap, prev_start + len(prev_vals) - 1) - prev_start
            reachable = latest >= 0
            latest = np.clip(latest, 0, None)
            best = np.where(reachable, prev_best[latest], unreachable)
            vals = np.where(best > unreachable / 2, scores + best, unreachable)
            back.append((prev_start, np.where(reachable, prev_best_idx[latest], 0)))
        if vals.max() < unreachable / 2:
            return None
        prev_start, prev_vals = lo, vals
        prev_best = np.maximum.accumulate(vals)
        idxs = np.arange(len(vals))
        prev_best_idx = np.maximum.accumulate(np.where(vals >= prev_best, idxs, 0))

    pos = prev_start + int(np.argmax(prev_vals))
    path = [pos]
    w_start = prev_start
    for boundary in range(2 * len(anchors) - 1, 0, -1):
        st, idx_arr = back[boundary]
        pos = st + int(idx_arr[pos - w_start])
        w_start = st
        path.append(pos)
    path.reverse()
    return [(path[2 * w], path[2 * w + 1]) for w in range(len(anchors))]


def _log_softmax_np(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    y = x - m
    return y - np.log(np.exp(y).sum(axis=-1, keepdims=True))


def _log_sigmoid_np(x: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -x)


# ---------------------------------------------------------------- Public Asr wrapper
class MlxAsr:
    """Drop-in MLX replacement for server.Asr, with optional quantization and exact prefix verification."""
    def __init__(self, mid: str | Path, yield_fn=None, should_yield=None, bits: int | None = 8,
                 group_size: int = 64, quantize_embed: bool = True):
        self.mid = mid
        self.bits = bits
        self.yield_fn = yield_fn
        self.should_yield = should_yield
        bundled = Path(__file__).parent / 'weights' / Path(mid).name
        if isinstance(mid, Path):
            snap = mid
        else:
            snap = bundled if bundled.is_dir() else Path(snapshot_download(mid, local_files_only=True))
        cfg = json.loads((snap / 'config.json').read_text())
        self.cfg = cfg
        self.mel = MelExtractor()
        self.tok = Tokenizer.from_file(str(snap / 'tokenizer.json'))
        self.atok = Tokenizer.from_file(str(snap / 'alignment_tokenizer' / 'tokenizer.json'))
        self.blank_id = self.atok.token_to_id('▁')
        self.eos_id = cfg['eos_token_id']
        self.subsampling_factor = cfg['encoder_config']['subsampling_factor']
        self.splitter = pre_tokenizers.Metaspace(replacement='▁', prepend_scheme='never', split=True)
        # Constant decoder prompt for language='en', transcript_mode='verbatim'
        self.prompt_ids = [self.tok.token_to_id(t) for t in
                           ('▁', '<|startofcontext|>', '<|startoftranscript|>', '<|pnc|>', '<|verbatim|>', '<|en|>')]
        self.id_to_token = [self.tok.id_to_token(i) or '' for i in range(self.tok.get_vocab_size())]

        self.model = CohereAsrV2MLX(cfg)
        _load_and_fold_weights(self.model, snap / 'model.safetensors', cfg)
        if bits is not None and bits < 16:
            def predicate(path, module):
                if path.startswith('alignment_head'):
                    return False
                if isinstance(module, nn.Linear):
                    return module.weight.shape[-1] % group_size == 0
                if quantize_embed and isinstance(module, nn.Embedding):
                    return module.weight.shape[-1] % group_size == 0
                return False
            nn.quantize(self.model, group_size=group_size, bits=bits, class_predicate=predicate)
            # Quantize the large CTC linear head (14965 x enc_dim) to 8-bit: saves ~35-55 MB with zero loss
            if self.model.alignment_head.ts_head.weight.shape[-1] % group_size == 0:
                self.model.alignment_head.ts_head = nn.QuantizedLinear.from_linear(
                    self.model.alignment_head.ts_head, group_size=group_size, bits=8
                )
        mx.eval(self.model.parameters())
        mx.clear_cache()

    def _step_ent(self, tok_id, ks, vs, offset, cross_kv, enc_mask):
        logits, nks, nvs = self.model.decode_step(tok_id, ks, vs, offset, cross_kv, enc_mask)
        nxt, ent = _argmax_and_entropy_c(logits[0, -1, :])
        return nxt, ent, nks, nvs

    def _step_plain(self, tok_id, ks, vs, offset, cross_kv, enc_mask):
        logits, nks, nvs = self.model.decode_step(tok_id, ks, vs, offset, cross_kv, enc_mask)
        return mx.argmax(logits[0, -1, :]), nks, nvs

    def _decode_chunk(self, mel_np: np.ndarray, valid_mel: int, scores: bool = True,
                      times: bool = False, draft_tokens: list[int] | None = None):
        """Encode + decode one <=35s chunk. Returns (gen_ids, ent_list, align_logits)."""
        mel_mx = mx.array(mel_np, dtype=mx.bfloat16)
        cross_kv, enc_mask, align = self.model.encode(
            mel_mx, valid_mel, want_align=times,
            yield_fn=self.yield_fn, should_yield=self.should_yield,
        )
        # Allocate fixed KV caches for decoder self-attention
        p_len = len(self.prompt_ids)
        max_len = p_len + MAX_NEW_TOKENS + 2
        ks = [mx.zeros((1, self.model.n_kv_heads, max_len, self.model.head_dim), dtype=mx.bfloat16)
              for _ in range(self.model.n_dec_layers)]
        vs = [mx.zeros((1, self.model.n_kv_heads, max_len, self.model.head_dim), dtype=mx.bfloat16)
              for _ in range(self.model.n_dec_layers)]

        # Prefill prompt (+ optional draft tokens for exact speculative verification!)
        draft = [t for t in (draft_tokens or []) if t != self.eos_id][:MAX_NEW_TOKENS - 1]
        prefill_ids = self.prompt_ids + draft
        logits, ks, vs = self.model.decode_step(
            mx.array([prefill_ids], dtype=mx.int32), ks, vs, 0, cross_kv, enc_mask
        )
        # Logits for predictions at positions [p_len - 1 .. p_len - 1 + len(draft)]
        pred_logits = logits[0, p_len - 1:, :]  # (1 + len(draft), V)
        preds = mx.argmax(pred_logits, axis=-1)
        if scores:
            lf = pred_logits.astype(mx.float32)
            lp = lf - mx.logsumexp(lf, axis=-1, keepdims=True)
            pred_ents = -(mx.exp(lp) * lp).sum(axis=-1) * (1.0 / math.log(2.0))
            mx.eval(preds, pred_ents, ks, vs)
            ents_np = pred_ents.tolist()
        else:
            mx.eval(preds, ks, vs)
            ents_np = None
        preds_list = preds.tolist()

        # Verify exact greedy match against draft_tokens
        gen: list[int] = []
        ents: list[float] = []
        verified = 0
        for i, d_tok in enumerate(draft):
            p_tok = preds_list[i]
            if p_tok == d_tok:
                gen.append(p_tok)
                if scores:
                    ents.append(ents_np[i])
                verified += 1
            else:
                break

        # Next token after the verified prefix is already computed at preds_list[verified]!
        next_tok = preds_list[verified]
        if scores:
            next_ent = ents_np[verified]
        offset = p_len + verified

        if next_tok == self.eos_id:
            if scores:
                ents.append(next_ent)
            gen.append(next_tok)
            return gen, (ents if scores else None), align

        gen.append(next_tok)
        if scores:
            ents.append(next_ent)

        # Autoregressive loop with 1-step async pipelining
        cur_id = mx.array([[next_tok]], dtype=mx.int32)
        if scores:
            nxt_arr, ent_arr, ks, vs = self._step_ent(cur_id, ks, vs, offset, cross_kv, enc_mask)
            mx.async_eval(nxt_arr, ent_arr)
        else:
            nxt_arr, ks, vs = self._step_plain(cur_id, ks, vs, offset, cross_kv, enc_mask)
            mx.async_eval(nxt_arr)
        offset += 1

        while len(gen) < MAX_NEW_TOKENS:
            if self.yield_fn is not None and (self.should_yield is None or self.should_yield()):
                mx.eval(nxt_arr)
                self.yield_fn()
            tok = int(nxt_arr.item())
            if scores:
                ent_val = float(ent_arr.item())
            gen.append(tok)
            if scores:
                ents.append(ent_val)
            if tok == self.eos_id or len(gen) >= MAX_NEW_TOKENS:
                break
            cur_id = mx.array([[tok]], dtype=mx.int32)
            if scores:
                nxt_arr, ent_arr, ks, vs = self._step_ent(cur_id, ks, vs, offset, cross_kv, enc_mask)
                mx.async_eval(nxt_arr, ent_arr)
            else:
                nxt_arr, ks, vs = self._step_plain(cur_id, ks, vs, offset, cross_kv, enc_mask)
                mx.async_eval(nxt_arr)
            offset += 1

        return gen, (ents if scores else None), align

    def _tokens_to_text_and_unc(self, gen: list[int], ent: list[float] | None):
        # Decode excluding EOS and special tokens
        text = self.tok.decode(gen, skip_special_tokens=True).strip()
        if ent is None:
            return text, None
        words = []
        for tid, h in zip(gen, ent):
            tok = self.id_to_token[tid]
            if tok.startswith('<|'):
                continue
            if tok.startswith('▁') or not words:
                words.append([tok.lstrip('▁'), 0.0])
            else:
                words[-1][0] += tok
            if any(c.isalnum() for c in tok):
                words[-1][1] = max(words[-1][1], h)
        words = [w for w in words if w[0]]
        unc = [round(w[1], 2) for w in words] if [w[0] for w in words] == text.split() else None
        return text, unc

    def _align_word_times(self, text: str, align_logits, valid_mel: int):
        ts_mx, wb_mx = align_logits
        mx.eval(ts_mx, wb_mx)
        num_frames = -(-valid_mel // self.subsampling_factor)
        ts_np = np.array(ts_mx[0, :num_frames, :], dtype=np.float32)
        wb_np = np.array(wb_mx[0, :valid_mel, :], dtype=np.float32)

        # Split text into words and map to CTC labels (exact match to CohereAsrV2Processor)
        norm_s = self.tok.normalizer.normalize_str(text) if self.tok.normalizer else text
        raw_words = [w for w, _ in self.splitter.pre_tokenize_str(norm_s)]
        words_str = [self.tok.decoder.decode([w]) if self.tok.decoder else w.lstrip('▁') for w in raw_words]
        words_labels = []
        for ws in words_str:
            ids = self.atok.encode(unicodedata.normalize('NFKC', ws).casefold(), add_special_tokens=False).ids
            words_labels.append((ws, [i for i in ids if i != self.blank_id]))

        labels = [lbl for _, wls in words_labels for lbl in wls]
        if not labels:
            return [None] * len(text.split())
        repeats = sum(a == b for a, b in zip(labels, labels[1:]))
        split = next((p for p in (1, 2) if num_frames * p >= len(labels) + repeats), None)
        if split is None:
            return None

        log_probs = _log_softmax_np(ts_np)
        if split > 1:
            log_probs = np.repeat(log_probs, split, axis=0)
        spans = _ctc_forced_align(log_probs, labels, self.blank_id)
        if len(spans) != len(labels):
            return None

        step = self.subsampling_factor // split
        label_spans = iter([(s * step, e * step) for s, e in spans])
        word_spans = []
        for ws, wls in words_labels:
            sp = [next(label_spans) for _ in wls]
            if sp:
                word_spans.append((ws, sp[0][0], sp[-1][1]))

        scores = _log_sigmoid_np(wb_np.astype(np.float64))
        scores = np.concatenate([scores, scores[-1:]], axis=0)
        boundaries = _place_word_boundaries(
            scores[:, 0], scores[:, 1], [(s, e) for _, s, e in word_spans],
            window=48, penalty=0.05, min_duration=6
        )
        if boundaries is None:
            return None

        hop_s = 160 / SR
        chunks = [(ws, (round(s * hop_s, 2), round(e * hop_s, 2)))
                  for (ws, _, _), (s, e) in zip(word_spans, boundaries)]
        out, k = [], 0
        for w in text.split():
            if k < len(chunks) and chunks[k][0] == w:
                out.append(chunks[k][1])
                k += 1
            else:
                out.append(None)
        return out if k == len(chunks) else None

    def transcribe(self, a: np.ndarray, scores: bool = True, times: bool = False,
                   draft_tokens: list[int] | None = None, return_tokens: bool = False):
        """Transcribe 16 kHz float32 audio.
        Returns:
          - (text, unc) by default
          - (text, unc, times) when times=True
          - plus trailing gen_tokens list when return_tokens=True
        """
        want_times = times
        if len(a) < 0.25 * SR or not np.isfinite(a).all():
            base = ('', [], []) if want_times else ('', [])
            return base + ([],) if return_tokens else base

        chunks = self.mel.split_chunks(a)
        single = len(chunks) == 1
        if single:
            mel_np, valid_mel = self.mel.extract(chunks[0])
            gen, ent, align = self._decode_chunk(
                mel_np, valid_mel, scores=scores, times=want_times, draft_tokens=draft_tokens
            )
            text, unc = self._tokens_to_text_and_unc(gen, ent)
            wt = self._align_word_times(text, align, valid_mel) if want_times and text else ([] if want_times else None)
            toks = [t for t in gen if t != self.eos_id]
            base = (text, unc, wt) if want_times else (text, unc)
            return base + (toks,) if return_tokens else base

        # Long audio (>35s): transcribe chunk by chunk and join with spaces
        texts = []
        for ch in chunks:
            mel_np, valid_mel = self.mel.extract(ch)
            gen, _, _ = self._decode_chunk(mel_np, valid_mel, scores=False, times=False)
            t = self.tok.decode(gen, skip_special_tokens=True).strip()
            if t:
                texts.append(t)
        text = ' '.join(texts)
        base = (text, None, None) if want_times else (text, None)
        return base + ([],) if return_tokens else base
