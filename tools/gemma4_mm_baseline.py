#!/usr/bin/env python3
"""Deterministic HF BF16 multimodal reference dump (Phase V0) for Gemma 4 E4B.

Generates deterministic synthetic (+ optional real) image, video, and audio test
fixtures and dumps intermediate tensors, per-layer inputs, greedy continuations,
and teacher-forced logits from ``google/gemma-4-E4B-it`` on CPU (BF16).

Example:
    ~/dev/q4/gpu-venv/bin/python tools/gemma4_mm_baseline.py \
        --checkpoint ~/dev/q4/ckpt/gemma-4-E4B-it \
        --out-dir /home/heejun_kim/dev/q4/work/e4b-mm-baseline
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
import wave
from pathlib import Path
from typing import Any

# Enforce deterministic BLAS/OpenMP reduction before loading torch/MKL.
os.environ.setdefault("OMP_DYNAMIC", "FALSE")
os.environ.setdefault("MKL_DYNAMIC", "FALSE")
os.environ.setdefault("MKL_CBWR", "COMPATIBLE,STRICT")

import av
import numpy as np
import torch
import torchvision
import transformers
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Gemma4ForConditionalGeneration
from transformers.video_utils import load_video

EXPECTED_TRANSFORMERS_VERSION = "5.27.1"
SAMPLE_RATE = 16_000
VIDEO_FPS = 8
VIDEO_NUM_FRAMES = 32
VIDEO_WIDTH = 320
VIDEO_HEIGHT = 240

# 5x7 bitmap font for digits 0-9 (deterministic, zero system-font dependency).
_DIGITS_5X7: dict[str, tuple[str, ...]] = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _draw_pixel_text(arr: np.ndarray, text: str, x0: int, y0: int, scale: int, color: tuple[int, int, int]) -> None:
    h, w, _ = arr.shape
    cx = x0
    for ch in text:
        glyph = _DIGITS_5X7.get(ch)
        if glyph is None:
            cx += 6 * scale
            continue
        for r, row in enumerate(glyph):
            for c, bit in enumerate(row):
                if bit == "1":
                    ys = slice(max(0, y0 + r * scale), min(h, y0 + (r + 1) * scale))
                    xs = slice(max(0, cx + c * scale), min(w, cx + (c + 1) * scale))
                    arr[ys, xs] = color
        cx += 6 * scale


def _write_wav_pcm16(path: Path, samples_f32: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    clipped = np.clip(samples_f32, -1.0, 32767.0 / 32768.0)
    pcm = np.round(clipped * 32768.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _read_wav_f32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == 1, f"Expected mono WAV: {path}"
        assert wf.getsampwidth() == 2, f"Expected 16-bit PCM WAV: {path}"
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16)
    return (pcm.astype(np.float32) / 32768.0), sr


def generate_images(media_dir: Path, repo_root: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}

    # 1. square.png (512x512 RGB): gradient + checkerboard quadrant + distinct shapes + high-contrast edges
    w, h = 512, 512
    yy, xx = np.mgrid[0:h, 0:w]
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = (xx * 255 // (w - 1)).astype(np.uint8)
    arr[:, :, 1] = (yy * 255 // (h - 1)).astype(np.uint8)
    arr[:, :, 2] = (((w - 1 - xx) * 200) // (w - 1) + 40).astype(np.uint8)
    # Top-left 224x224 high-contrast checkerboard
    cb = (((xx // 16) + (yy // 16)) % 2 == 0)
    arr[:224, :224] = np.where(cb[:224, :224, None], np.array([245, 245, 245], np.uint8), np.array([20, 20, 25], np.uint8))
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, w - 1, h - 1], outline=(255, 255, 255), width=6)
    draw.ellipse([270, 40, 470, 240], fill=(225, 35, 35), outline=(10, 10, 10), width=5)
    draw.polygon([(128, 270), (36, 476), (220, 476)], fill=(30, 190, 60), outline=(255, 255, 255), width=4)
    draw.rectangle([276, 286, 472, 468], fill=(35, 95, 235), outline=(255, 230, 30), width=6)
    draw.line([(20, 256), (492, 256)], fill=(255, 230, 0), width=6)
    draw.line([(256, 20), (256, 492)], fill=(0, 235, 235), width=6)
    p = media_dir / "square.png"
    img.save(p, format="PNG", compress_level=6)
    meta["square"] = {"path": str(p), "size": [w, h], "mode": "RGB"}

    # 2. wide.png (960x320 RGB): wide aspect ratio with horizontal color bands & distinct shapes
    w, h = 960, 320
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    bands = [
        (0, 64, (210, 40, 40)),
        (64, 128, (235, 165, 25)),
        (128, 192, (40, 175, 70)),
        (192, 256, (35, 110, 220)),
        (256, 320, (135, 45, 190)),
    ]
    for y0, y1, col in bands:
        arr[y0:y1, :] = col
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.ellipse([40, 60, 240, 260], fill=(250, 250, 250), outline=(15, 15, 15), width=6)
    draw.rectangle([380, 50, 580, 270], fill=(20, 20, 20), outline=(255, 255, 0), width=6)
    draw.polygon([(820, 45), (710, 275), (930, 275)], fill=(0, 240, 220), outline=(20, 20, 20), width=6)
    for x in range(0, w, 64):
        draw.line([(x, 0), (x, 24)], fill=(255, 255, 255), width=3)
    p = media_dir / "wide.png"
    img.save(p, format="PNG", compress_level=6)
    meta["wide"] = {"path": str(p), "size": [w, h], "mode": "RGB"}

    # 3. small.png (128x128 RGB): compact high-contrast quadrant + diagonal diamond
    w, h = 128, 128
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:64, :64] = (230, 50, 50)
    arr[:64, 64:] = (40, 190, 70)
    arr[64:, :64] = (45, 95, 230)
    arr[64:, 64:] = (240, 210, 35)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.polygon([(64, 16), (112, 64), (64, 112), (16, 64)], fill=(250, 250, 250), outline=(10, 10, 10), width=4)
    draw.ellipse([48, 48, 80, 80], fill=(15, 15, 15))
    p = media_dir / "small.png"
    img.save(p, format="PNG", compress_level=6)
    meta["small"] = {"path": str(p), "size": [w, h], "mode": "RGB"}

    # 4. alpha.png (384x384 RGBA): exercises opaque, semi-transparent, and fully transparent (non-zero RGB!) regions
    w, h = 384, 384
    yy, xx = np.mgrid[0:h, 0:w]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    # Left third: fully transparent (A=0) with bright magenta RGB underneath (catches alpha-drop bugs!)
    rgba[:, :128] = [255, 0, 255, 0]
    # Middle third: smooth horizontal alpha ramp (A=32..224) over vivid cyan/orange bars
    rgba[:192, 128:256, :3] = [0, 200, 240]
    rgba[192:, 128:256, :3] = [245, 120, 20]
    ramp = (32 + ((xx[:, 128:256] - 128) * 192) // 127).astype(np.uint8)
    rgba[:, 128:256, 3] = ramp
    # Right third: opaque dark navy with semi-transparent bright red circle & opaque yellow square
    rgba[:, 256:] = [25, 35, 90, 255]
    img = Image.fromarray(rgba, mode="RGBA")
    draw = ImageDraw.Draw(img)
    draw.ellipse([64, 96, 320, 288], fill=(235, 30, 45, 128), outline=(255, 255, 255, 255), width=4)
    draw.rectangle([280, 32, 360, 112], fill=(250, 220, 20, 255), outline=(0, 0, 0, 255), width=3)
    p = media_dir / "alpha.png"
    img.save(p, format="PNG", compress_level=6)
    meta["alpha"] = {"path": str(p), "size": [w, h], "mode": "RGBA"}

    # 5. real_lockup.png: real in-repo asset (930x262 RGBA)
    src_lockup = repo_root / "assets" / "basalt-lockup-light.png"
    if src_lockup.is_file():
        dst = media_dir / "real_lockup.png"
        shutil.copyfile(src_lockup, dst)
        im = Image.open(dst)
        meta["real_lockup"] = {"path": str(dst), "size": list(im.size), "mode": im.mode, "source": str(src_lockup)}

    for info in meta.values():
        fp = Path(info["path"])
        info["size_bytes"] = fp.stat().st_size
        info["sha256"] = sha256_file(fp)
    return meta


def generate_video(media_dir: Path) -> dict[str, Any]:
    path = media_dir / "clip.mp4"
    palette = [
        (195, 45, 45),   # sec 0: red
        (40, 165, 65),   # sec 1: green
        (40, 85, 210),   # sec 2: blue
        (215, 155, 25),  # sec 3: amber
    ]
    container = av.open(str(path), mode="w", options={"movflags": "+faststart", "fflags": "+bitexact"})
    stream = container.add_stream("libx264", rate=VIDEO_FPS)
    stream.cctx.width = VIDEO_WIDTH
    stream.cctx.height = VIDEO_HEIGHT
    stream.cctx.pix_fmt = "yuv420p"
    stream.cctx.options = {
        "crf": "18",
        "preset": "medium",
        "threads": "1",
        "x264-params": "threads=1:deterministic=1",
    }
    stream.cctx.flags |= av.codec.context.Flags.bitexact

    for idx in range(VIDEO_NUM_FRAMES):
        sec = idx // VIDEO_FPS
        sub = idx % VIDEO_FPS
        base = palette[sec % len(palette)]
        # Slight brightness progression within each second
        bg = tuple(min(255, int(c * (0.75 + 0.04 * sub))) for c in base)
        arr = np.empty((VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=np.uint8)
        arr[:, :] = bg
        # Crisp border
        arr[:6, :] = (240, 240, 240)
        arr[-6:, :] = (240, 240, 240)
        arr[:, :6] = (240, 240, 240)
        arr[:, -6:] = (240, 240, 240)
        # Moving white square with black center moving left -> right across all 32 frames
        sq_x = 16 + int((VIDEO_WIDTH - 72) * idx / max(1, VIDEO_NUM_FRAMES - 1))
        sq_y = 156 + int(22 * math.sin(2.0 * math.pi * idx / VIDEO_NUM_FRAMES))
        arr[sq_y : sq_y + 40, sq_x : sq_x + 40] = (250, 250, 250)
        arr[sq_y + 10 : sq_y + 30, sq_x + 10 : sq_x + 30] = (15, 15, 15)
        # Bottom progress bar
        bar_w = int((VIDEO_WIDTH - 32) * (idx + 1) / VIDEO_NUM_FRAMES)
        arr[216:228, 16 : VIDEO_WIDTH - 16] = (30, 30, 30)
        arr[216:228, 16 : 16 + bar_w] = (255, 240, 40)
        # Large two-digit frame counter (00..31) centered at top
        label = f"{idx:02d}"
        _draw_pixel_text(arr, label, x0=96, y0=32, scale=11, color=(15, 15, 15))
        _draw_pixel_text(arr, label, x0=92, y0=28, scale=11, color=(255, 255, 255))

        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        frame.pts = idx
        for pkt in stream.encode(frame):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()

    return {
        "path": str(path),
        "width": VIDEO_WIDTH,
        "height": VIDEO_HEIGHT,
        "fps": VIDEO_FPS,
        "num_frames": VIDEO_NUM_FRAMES,
        "duration_sec": VIDEO_NUM_FRAMES / VIDEO_FPS,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def generate_audio(media_dir: Path, speech_source: Path | None) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}

    # 1. chirp_3s.wav: 3.0s multi-harmonic + linear chirp (200->3500 Hz) + AM speech-band formants
    n3 = 3 * SAMPLE_RATE
    t = np.arange(n3, dtype=np.float64) / SAMPLE_RATE
    f0, f1 = 200.0, 3500.0
    chirp_phase = 2.0 * math.pi * (f0 * t + 0.5 * (f1 - f0) * (t**2) / 3.0)
    env = 0.55 + 0.45 * np.sin(2.0 * math.pi * 4.0 * t)
    sig = (
        0.35 * np.sin(chirp_phase)
        + 0.25 * env * np.sin(2.0 * math.pi * 300.0 * t)
        + 0.20 * env * np.sin(2.0 * math.pi * 900.0 * t + 0.7)
        + 0.12 * env * np.sin(2.0 * math.pi * 2200.0 * t + 1.4)
    )
    # Smooth 20ms fade-in/out to avoid click artifacts
    fade = int(0.02 * SAMPLE_RATE)
    sig[:fade] *= np.linspace(0.0, 1.0, fade)
    sig[-fade:] *= np.linspace(1.0, 0.0, fade)
    p = media_dir / "chirp_3s.wav"
    _write_wav_pcm16(p, sig.astype(np.float32))
    meta["chirp_3s"] = {"path": str(p), "sample_rate": SAMPLE_RATE, "num_samples": n3, "duration_sec": 3.0}

    # 2. silence_1s.wav: 1.0s pure zeros (exercises mel_floor = 1e-3)
    n1 = 1 * SAMPLE_RATE
    p = media_dir / "silence_1s.wav"
    _write_wav_pcm16(p, np.zeros(n1, dtype=np.float32))
    meta["silence_1s"] = {"path": str(p), "sample_rate": SAMPLE_RATE, "num_samples": n1, "duration_sec": 1.0}

    # 3. long_32s.wav: 32.0s varied multi-tone signal (exercises >30s / 750-token boundary)
    n32 = 32 * SAMPLE_RATE
    t32 = np.arange(n32, dtype=np.float64) / SAMPLE_RATE
    # 8 distinct 4-second frequency/modulation segments across 32s
    seg_freqs = [261.63, 329.63, 392.00, 523.25, 659.25, 783.99, 1046.50, 440.00]
    sig32 = np.zeros(n32, dtype=np.float64)
    seg_len = 4 * SAMPLE_RATE
    for idx, base_f in enumerate(seg_freqs):
        s0, s1 = idx * seg_len, (idx + 1) * seg_len
        ts = t32[s0:s1] - t32[s0]
        am = 0.6 + 0.4 * np.sin(2.0 * math.pi * (2.5 + 0.5 * idx) * ts)
        phase = 2.0 * math.pi * (base_f * ts + 0.5 * 0.15 * base_f * (ts**2) / 4.0)
        sig32[s0:s1] = am * (0.45 * np.sin(phase) + 0.25 * np.sin(2.0 * phase + 0.3) + 0.12 * np.sin(3.0 * phase))
    sig32[:fade] *= np.linspace(0.0, 1.0, fade)
    sig32[-fade:] *= np.linspace(1.0, 0.0, fade)
    p = media_dir / "long_32s.wav"
    _write_wav_pcm16(p, sig32.astype(np.float32))
    meta["long_32s"] = {"path": str(p), "sample_rate": SAMPLE_RATE, "num_samples": n32, "duration_sec": 32.0}

    # 4. speech.wav (optional real English speech transcoded deterministically via PyAV)
    if speech_source is not None and speech_source.is_file():
        dst = media_dir / "speech.wav"
        c = av.open(str(speech_source))
        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        chunks = []
        for frame in c.decode(audio=0):
            for rframe in resampler.resample(frame):
                chunks.append(rframe.to_ndarray().reshape(-1))
        for rframe in resampler.resample(None):
            chunks.append(rframe.to_ndarray().reshape(-1))
        c.close()
        pcm = np.concatenate(chunks).astype(np.int16)
        with wave.open(str(dst), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm.tobytes())
        meta["speech"] = {
            "path": str(dst),
            "sample_rate": SAMPLE_RATE,
            "num_samples": int(len(pcm)),
            "duration_sec": round(len(pcm) / SAMPLE_RATE, 6),
            "source": str(speech_source),
        }

    for info in meta.values():
        fp = Path(info["path"])
        info["size_bytes"] = fp.stat().st_size
        info["sha256"] = sha256_file(fp)
    return meta


def _save_npz(path: Path, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    np.savez(path, **arrays)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()},
    }


def _run_llm_greedy_and_teacher_forced(
    model: Gemma4ForConditionalGeneration,
    proc: AutoProcessor,
    inputs: dict[str, torch.Tensor],
    max_new_tokens: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Capture per_layer_inputs on prompt, greedy continuation, and teacher-forced logits."""
    prompt_len = int(inputs["input_ids"].shape[1])

    # Capture exact inputs_embeds + raw per_layer_inputs entering language_model on the first step (prompt prefill).
    ple_capture: dict[str, torch.Tensor] = {}

    def _lm_pre_hook(_mod, _args, kwargs):
        if "captured" in ple_capture:
            return
        ie = kwargs.get("inputs_embeds")
        pli = kwargs.get("per_layer_inputs")
        if ie is not None and ie.shape[1] == prompt_len:
            if pli is None:
                pli = model.model.language_model.get_per_layer_inputs(inputs["input_ids"], ie)
            proj_pli = model.model.language_model.project_per_layer_inputs(ie, pli)
            ple_capture["per_layer_inputs_raw"] = pli[0].detach().float().cpu()
            ple_capture["per_layer_inputs"] = proj_pli[0].detach().float().cpu()
            ple_capture["captured"] = torch.tensor(1)

    handle = model.model.language_model.register_forward_pre_hook(_lm_pre_hook, with_kwargs=True)
    try:
        with torch.no_grad():
            gen_out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )
    finally:
        handle.remove()

    assert "per_layer_inputs" in ple_capture, "Failed to capture per_layer_inputs during prompt prefill"

    full_ids = gen_out.sequences[0].detach().cpu()  # [L + T_gen]
    generated_ids = full_ids[prompt_len:]
    t_gen = int(generated_ids.shape[0])
    greedy_step_logits = torch.stack([s[0].detach().float().cpu() for s in gen_out.scores], dim=0)  # [T_gen, V]
    prompt_end_logits = greedy_step_logits[0]  # [V]

    # Teacher-forced single-pass prefill forward over full_ids[:-1], keeping the last T_gen logits
    # (positions prompt_len - 1 .. prompt_len + T_gen - 2, which predict generated_ids[0..T_gen-1]).
    tf_inputs = dict(inputs)
    tf_ids = full_ids[:-1].unsqueeze(0)
    tf_len = int(tf_ids.shape[1])
    tf_inputs["input_ids"] = tf_ids
    tf_inputs["attention_mask"] = torch.ones((1, tf_len), dtype=inputs["attention_mask"].dtype)
    if "mm_token_type_ids" in inputs:
        pad_mm = torch.zeros((1, tf_len - prompt_len), dtype=inputs["mm_token_type_ids"].dtype)
        tf_inputs["mm_token_type_ids"] = torch.cat([inputs["mm_token_type_ids"], pad_mm], dim=1)

    with torch.no_grad():
        tf_out = model(**tf_inputs, use_cache=False, logits_to_keep=t_gen)
    teacher_forced_logits = tf_out.logits[0].detach().float().cpu()  # [T_gen, V]
    assert teacher_forced_logits.shape == greedy_step_logits.shape

    tf_vs_greedy_max_diff = float((teacher_forced_logits - greedy_step_logits).abs().max().item())
    prompt_end_vs_tf0_max_diff = float((prompt_end_logits - teacher_forced_logits[0]).abs().max().item())
    top5_vals, top5_ids = torch.topk(prompt_end_logits, k=5)
    top5 = [
        {"token_id": int(tid), "token": proc.decode([int(tid)]), "logit": round(float(val), 4)}
        for tid, val in zip(top5_ids.tolist(), top5_vals.tolist())
    ]

    arrays: dict[str, np.ndarray] = {
        "input_ids": inputs["input_ids"][0].detach().cpu().numpy().astype(np.int64),
        "attention_mask": inputs["attention_mask"][0].detach().cpu().numpy().astype(np.int64),
        "per_layer_inputs_raw": ple_capture["per_layer_inputs_raw"].numpy().astype(np.float32),
        "per_layer_inputs": ple_capture["per_layer_inputs"].numpy().astype(np.float32),
        "generated_ids": generated_ids.numpy().astype(np.int64),
        "full_ids": full_ids.numpy().astype(np.int64),
        "prompt_end_logits": prompt_end_logits.numpy().astype(np.float32),
        "greedy_step_logits": greedy_step_logits.numpy().astype(np.float32),
        "teacher_forced_logits": teacher_forced_logits.numpy().astype(np.float32),
    }
    if "mm_token_type_ids" in inputs:
        arrays["mm_token_type_ids"] = inputs["mm_token_type_ids"][0].detach().cpu().numpy().astype(np.int64)

    summary = {
        "prompt_tokens": prompt_len,
        "generated_tokens": t_gen,
        "generated_ids": generated_ids.tolist(),
        "generated_text": proc.decode(generated_ids, skip_special_tokens=False),
        "top5_prompt_end": top5,
        "tf_vs_greedy_logits_max_abs_diff": round(tf_vs_greedy_max_diff, 6),
        "prompt_end_vs_tf0_max_abs_diff": round(prompt_end_vs_tf0_max_diff, 6),
    }
    return arrays, summary


def dump_text_sanity(
    model: Gemma4ForConditionalGeneration,
    proc: AutoProcessor,
    dumps_dir: Path,
    max_new_tokens: int,
) -> dict[str, Any]:
    t0 = time.time()
    question = "What is 2 + 2? Answer in one short sentence."
    msgs = [{"role": "user", "content": [{"type": "text", "text": question}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=prompt, return_tensors="pt")
    arrays, summary = _run_llm_greedy_and_teacher_forced(model, proc, inputs, max_new_tokens)
    info = _save_npz(dumps_dir / "text_sanity.npz", arrays)
    info.update(summary)
    info["prompt"] = prompt
    info["runtime_sec"] = round(time.time() - t0, 2)
    print(f"[text_sanity] {info['prompt_tokens']}p + {info['generated_tokens']}g tokens in {info['runtime_sec']}s: "
          f"{info['generated_text']!r}", flush=True)
    return info


def dump_vision_case(
    name: str,
    image_path: Path,
    model: Gemma4ForConditionalGeneration,
    proc: AutoProcessor,
    dumps_dir: Path,
    max_new_tokens: int,
) -> dict[str, Any]:
    t0 = time.time()
    img = Image.open(image_path)
    question = "Describe what you see concisely."
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=prompt, images=img, return_tensors="pt")

    px = inputs["pixel_values"]
    pos = inputs["image_position_ids"]
    valid_patch_mask = (pos[0] != -1).all(dim=-1)

    # Capture patch_embedder, all 16 encoder layer outputs, pre-pool encoder output, post-pool, and embed_vision.
    vt = model.model.vision_tower
    captured_layers: list[torch.Tensor] = []
    captured: dict[str, torch.Tensor] = {}
    hooks = []
    hooks.append(vt.patch_embedder.register_forward_hook(
        lambda _m, _i, o: captured.__setitem__("patch_embeds", o[0].detach().float().cpu())
    ))
    for layer in vt.encoder.layers:
        hooks.append(layer.register_forward_hook(
            lambda _m, _i, o: captured_layers.append((o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu())
        ))
    hooks.append(vt.encoder.register_forward_hook(
        lambda _m, _i, o: captured.__setitem__("pre_pool", o.last_hidden_state[0].detach().float().cpu())
    ))
    try:
        with torch.no_grad():
            vt_out = vt(pixel_values=px.to(dtype=model.dtype), pixel_position_ids=pos, return_dict=True)
            post_pool = vt_out.last_hidden_state.detach()
            embed_vision = model.model.embed_vision(inputs_embeds=post_pool).detach()
    finally:
        for h in hooks:
            h.remove()

    assert len(captured_layers) == len(vt.encoder.layers) == 16
    layer_stack = torch.stack(captured_layers, dim=0)  # [16, max_patches, 768]
    # Verify pre_pool matches layer 15 output exactly
    assert torch.equal(layer_stack[-1], captured["pre_pool"]), "pre_pool differs from encoder layer 15 output"

    llm_arrays, summary = _run_llm_greedy_and_teacher_forced(model, proc, inputs, max_new_tokens)
    img_tok_indices = (inputs["input_ids"][0] == proc.image_token_id).nonzero(as_tuple=False).squeeze(-1)
    n_img_tokens = int(img_tok_indices.numel())
    assert n_img_tokens == int(embed_vision.shape[0]), f"Token mismatch: {n_img_tokens} vs {embed_vision.shape[0]}"

    arrays: dict[str, np.ndarray] = {
        "pixel_values": px.detach().float().cpu().numpy().astype(np.float32),
        "image_position_ids": pos.detach().cpu().numpy().astype(np.int64),
        "valid_patch_mask": valid_patch_mask.detach().cpu().numpy().astype(np.bool_),
        "vision_patch_embeds": captured["patch_embeds"].numpy().astype(np.float32),
        "vision_layer_outputs": layer_stack.numpy().astype(np.float32),
        "pre_pool_hidden_states": captured["pre_pool"].numpy().astype(np.float32),
        "post_pool_features": post_pool.float().cpu().numpy().astype(np.float32),
        "embed_vision_output": embed_vision.float().cpu().numpy().astype(np.float32),
        "image_token_indices": img_tok_indices.detach().cpu().numpy().astype(np.int64),
    }
    arrays.update(llm_arrays)

    info = _save_npz(dumps_dir / f"vision_{name}.npz", arrays)
    info.update(summary)
    info["media"] = str(image_path)
    info["prompt"] = prompt
    info["valid_patches"] = int(valid_patch_mask.sum().item())
    info["n_image_tokens"] = n_img_tokens
    info["runtime_sec"] = round(time.time() - t0, 2)
    print(f"[vision:{name}] {info['valid_patches']} patches -> {n_img_tokens} soft tokens, "
          f"{info['prompt_tokens']}p + {info['generated_tokens']}g in {info['runtime_sec']}s: "
          f"{info['generated_text']!r}", flush=True)
    del arrays, llm_arrays, layer_stack, captured_layers, captured
    gc.collect()
    return info


def dump_video_case(
    video_path: Path,
    model: Gemma4ForConditionalGeneration,
    proc: AutoProcessor,
    dumps_dir: Path,
    max_new_tokens: int,
) -> dict[str, Any]:
    t0 = time.time()
    frames, vmeta = load_video(str(video_path), backend="pyav")
    question = "Describe what happens in this video concisely."
    msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": question}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=prompt, videos=[frames], videos_kwargs={"video_metadata": [vmeta]}, return_tensors="pt")

    px_vid = inputs["pixel_values_videos"]
    pos_vid = inputs["video_position_ids"]
    nf_vid = inputs["num_frames_per_video"]

    with torch.no_grad():
        vid_out = model.model.get_video_features(
            pixel_values_videos=px_vid.to(dtype=model.dtype),
            video_position_ids=pos_vid,
            num_frames_per_video=nf_vid,
            return_dict=True,
        )
        post_pool = vid_out.last_hidden_state.detach()
        embed_vid = torch.cat(vid_out.pooler_output, dim=0).detach()

    llm_arrays, summary = _run_llm_greedy_and_teacher_forced(model, proc, inputs, max_new_tokens)
    vid_tok_indices = (inputs["input_ids"][0] == proc.video_token_id).nonzero(as_tuple=False).squeeze(-1)
    n_vid_tokens = int(vid_tok_indices.numel())
    assert n_vid_tokens == int(embed_vid.shape[0]), f"Video token mismatch: {n_vid_tokens} vs {embed_vid.shape[0]}"

    arrays: dict[str, np.ndarray] = {
        "sampled_frames": np.asarray(frames, dtype=np.uint8),
        "frame_indices": np.asarray(vmeta.frames_indices, dtype=np.int64),
        "pixel_values_videos": px_vid.detach().float().cpu().numpy().astype(np.float32),
        "video_position_ids": pos_vid.detach().cpu().numpy().astype(np.int64),
        "num_frames_per_video": nf_vid.detach().cpu().numpy().astype(np.int64),
        "post_pool_features": post_pool.float().cpu().numpy().astype(np.float32),
        "embed_vision_output": embed_vid.float().cpu().numpy().astype(np.float32),
        "video_token_indices": vid_tok_indices.detach().cpu().numpy().astype(np.int64),
    }
    arrays.update(llm_arrays)

    info = _save_npz(dumps_dir / "video_clip.npz", arrays)
    info.update(summary)
    info["media"] = str(video_path)
    info["prompt"] = prompt
    info["num_frames"] = int(frames.shape[0])
    info["n_video_tokens"] = n_vid_tokens
    info["runtime_sec"] = round(time.time() - t0, 2)
    print(f"[video:clip] {info['num_frames']} frames -> {n_vid_tokens} soft tokens, "
          f"{info['prompt_tokens']}p + {info['generated_tokens']}g in {info['runtime_sec']}s: "
          f"{info['generated_text']!r}", flush=True)
    del arrays, llm_arrays
    gc.collect()
    return info


def dump_audio_case(
    name: str,
    wav_path: Path,
    model: Gemma4ForConditionalGeneration,
    proc: AutoProcessor,
    dumps_dir: Path,
    run_full_llm: bool,
    dump_conformer_layers: bool,
    max_new_tokens: int,
) -> dict[str, Any]:
    t0 = time.time()
    waveform, sr = _read_wav_f32(wav_path)
    assert sr == SAMPLE_RATE, f"Expected {SAMPLE_RATE} Hz WAV, got {sr}"

    # Extract mel features via Gemma4AudioFeatureExtractor (pass list [waveform] for proper (N, 1) batching).
    fe = proc.feature_extractor([waveform], return_tensors="pt")
    in_feats = fe["input_features"]
    in_mask = fe["input_features_mask"]

    at = model.model.audio_tower
    conformer_layers: list[torch.Tensor] = []
    captured: dict[str, torch.Tensor] = {}
    hooks = []
    if dump_conformer_layers:
        hooks.append(at.subsample_conv_projection.register_forward_hook(
            lambda _m, _i, o: captured.__setitem__("subsample", o[0].detach().float().cpu())
        ))
        for layer in at.layers:
            hooks.append(layer.register_forward_hook(
                lambda _m, _i, o: conformer_layers.append((o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu())
            ))
    try:
        with torch.no_grad():
            at_out = model.model.get_audio_features(
                input_features=in_feats.to(dtype=model.dtype),
                input_features_mask=in_mask,
                return_dict=True,
            )
    finally:
        for h in hooks:
            h.remove()

    audio_tower_hidden = at_out.last_hidden_state.detach()  # [1, T_enc, 1536]
    audio_tower_mask = at_out.attention_mask.detach()       # [1, T_enc] bool (True = valid)
    embed_audio_full = at_out.pooler_output.detach()        # [1, T_enc, 2560]
    embed_audio_valid = embed_audio_full[audio_tower_mask]  # [N_audio_tokens, 2560]
    n_audio_tokens = int(audio_tower_mask.sum().item())

    # Always verify Gemma4Processor audio placeholder token count matches audio_tower mask sum!
    question = (
        "Transcribe the spoken audio accurately and concisely."
        if name == "speech"
        else "Describe what you hear in this audio concisely."
    )
    # Audio AFTER text per Gemma 4 model card!
    msgs = [{"role": "user", "content": [{"type": "text", "text": question}, {"type": "audio"}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=prompt, audio=[waveform], return_tensors="pt")
    aud_tok_indices = (inputs["input_ids"][0] == proc.audio_token_id).nonzero(as_tuple=False).squeeze(-1)
    assert int(aud_tok_indices.numel()) == n_audio_tokens, (
        f"Processor audio tokens ({int(aud_tok_indices.numel())}) != audio_tower valid tokens ({n_audio_tokens})"
    )

    arrays: dict[str, np.ndarray] = {
        "waveform": waveform.astype(np.float32),
        "input_features": in_feats.detach().float().cpu().numpy().astype(np.float32),
        "input_features_mask": in_mask.detach().cpu().numpy().astype(np.bool_),
        "n_audio_tokens": np.int64(n_audio_tokens),
        "audio_tower_output": audio_tower_hidden.float().cpu().numpy().astype(np.float32),
        "audio_tower_mask": audio_tower_mask.cpu().numpy().astype(np.bool_),
        "embed_audio_output_full": embed_audio_full.float().cpu().numpy().astype(np.float32),
        "embed_audio_output": embed_audio_valid.float().cpu().numpy().astype(np.float32),
        "audio_token_indices": aud_tok_indices.detach().cpu().numpy().astype(np.int64),
    }
    if dump_conformer_layers:
        assert len(conformer_layers) == len(at.layers) == 12
        arrays["audio_subsample_output"] = captured["subsample"].numpy().astype(np.float32)
        arrays["audio_layer_outputs"] = torch.stack(conformer_layers, dim=0).numpy().astype(np.float32)

    llm_summary: dict[str, Any] = {}
    if run_full_llm:
        llm_arrays, llm_summary = _run_llm_greedy_and_teacher_forced(model, proc, inputs, max_new_tokens)
        arrays.update(llm_arrays)

    info = _save_npz(dumps_dir / f"audio_{name}.npz", arrays)
    info.update(llm_summary)
    info["media"] = str(wav_path)
    info["num_samples"] = int(len(waveform))
    info["mel_frames"] = int(in_feats.shape[1])
    info["mel_valid_frames"] = int(in_mask.sum().item())
    info["n_audio_tokens"] = n_audio_tokens
    info["run_full_llm"] = run_full_llm
    if run_full_llm:
        info["prompt"] = prompt
    info["runtime_sec"] = round(time.time() - t0, 2)
    extra = f": {info['generated_text']!r}" if run_full_llm else " (encoder-only)"
    print(f"[audio:{name}] {info['mel_valid_frames']}/{info['mel_frames']} mel -> {n_audio_tokens} audio tokens "
          f"in {info['runtime_sec']}s{extra}", flush=True)
    del arrays, conformer_layers, captured
    gc.collect()
    return info


def verify_reproducibility(ref_dir: Path, test_dir: Path) -> int:
    """Compare media bytes and every dumped numpy array between ref_dir and test_dir."""
    ref_manifest = json.loads((ref_dir / "manifest.json").read_text())
    test_manifest = json.loads((test_dir / "manifest.json").read_text())

    failures = 0
    # 1. Verify media files that exist in both manifests
    for mod in ("images", "audio"):
        for k, t_info in test_manifest.get("media", {}).get(mod, {}).items():
            r_info = ref_manifest.get("media", {}).get(mod, {}).get(k)
            if r_info is None:
                continue
            ok = r_info["sha256"] == t_info["sha256"]
            print(f"[verify media {mod}:{k}] sha256_match={ok}")
            if not ok:
                failures += 1
    if "video" in test_manifest.get("media", {}) and "video" in ref_manifest.get("media", {}):
        ok = ref_manifest["media"]["video"]["sha256"] == test_manifest["media"]["video"]["sha256"]
        print(f"[verify media video:clip] sha256_match={ok}")
        if not ok:
            failures += 1

    # 2. Verify every dump present in test_dir against ref_dir
    for dump_key, t_info in test_manifest.get("dumps", {}).items():
        r_info = ref_manifest.get("dumps", {}).get(dump_key)
        if r_info is None:
            print(f"[verify dump {dump_key}] SKIP (not in ref)")
            continue
        r_npz = np.load(r_info["path"])
        t_npz = np.load(t_info["path"])
        assert set(r_npz.files) == set(t_npz.files), f"Key mismatch in {dump_key}"
        worst_diff = 0.0
        worst_key = ""
        for arr_k in r_npz.files:
            ra, ta = r_npz[arr_k], t_npz[arr_k]
            assert ra.shape == ta.shape and ra.dtype == ta.dtype, f"Shape/dtype mismatch in {dump_key}:{arr_k}"
            if ra.dtype == np.bool_:
                diff = 0.0 if np.array_equal(ra, ta) else 1.0
            else:
                diff = float(np.max(np.abs(ra.astype(np.float64) - ta.astype(np.float64)))) if ra.size else 0.0
            if diff > worst_diff:
                worst_diff = diff
                worst_key = arr_k
        sha_match = r_info["sha256"] == t_info["sha256"]
        ok = (worst_diff == 0.0)
        print(f"[verify dump {dump_key}] arrays={len(r_npz.files)} max_abs_diff={worst_diff} "
              f"(worst={worst_key or 'none'}) npz_sha256_match={sha_match}")
        if not ok:
            failures += 1
    return failures


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=Path.home() / "dev/q4/ckpt/gemma-4-E4B-it")
    ap.add_argument("--out-dir", type=Path, default=Path("/home/heejun_kim/dev/q4/work/e4b-mm-baseline"))
    ap.add_argument("--speech-source", type=Path, default=Path.home() / "dev/llama.cpp/tools/mtmd/test-2.mp3")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--video-threads", type=int, default=1,
                    help="CPU threads for 32-frame video dump (1 guarantees bit-exact BF16 reduction).")
    ap.add_argument("--image-max-new-tokens", type=int, default=24)
    ap.add_argument("--video-max-new-tokens", type=int, default=16)
    ap.add_argument("--audio-max-new-tokens", type=int, default=16)
    ap.add_argument("--text-max-new-tokens", type=int, default=24)
    ap.add_argument(
        "--only",
        type=str,
        default="all",
        help="Comma-separated subset (e.g. text,vision:small,video:clip,audio:chirp_3s) or 'all'.",
    )
    ap.add_argument("--verify-against", type=Path, default=None, help="Verify reproducibility against an existing out-dir.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    assert transformers.__version__ == EXPECTED_TRANSFORMERS_VERSION, (
        f"Expected transformers=={EXPECTED_TRANSFORMERS_VERSION}, got {transformers.__version__}"
    )

    if args.verify_against is not None and (args.out_dir / "dumps" / "manifest.json").is_file() and args.only == "verify_only":
        return 0 if verify_reproducibility(args.verify_against / "dumps", args.out_dir / "dumps") == 0 else 1

    t_total = time.time()
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    repo_root = Path(__file__).resolve().parents[1]
    media_dir = args.out_dir / "media"
    dumps_dir = args.out_dir / "dumps"
    media_dir.mkdir(parents=True, exist_ok=True)
    dumps_dir.mkdir(parents=True, exist_ok=True)

    speech_src = args.speech_source if args.speech_source and args.speech_source.is_file() else None
    img_media = generate_images(media_dir, repo_root)
    vid_media = generate_video(media_dir)
    aud_media = generate_audio(media_dir, speech_src)

    selected = None if args.only.strip() == "all" else {s.strip() for s in args.only.split(",") if s.strip()}

    def want(key: str) -> bool:
        return selected is None or key in selected

    t_load = time.time()
    proc = AutoProcessor.from_pretrained(str(args.checkpoint))
    model = Gemma4ForConditionalGeneration.from_pretrained(str(args.checkpoint), dtype=torch.bfloat16)
    model.eval()
    load_sec = round(time.time() - t_load, 2)
    print(f"Loaded {args.checkpoint} (bf16, cpu, threads={args.threads}) in {load_sec}s "
          f"[torch={torch.__version__}, transformers={transformers.__version__}]", flush=True)

    dumps_meta: dict[str, Any] = {}
    if want("text"):
        dumps_meta["text_sanity"] = dump_text_sanity(model, proc, dumps_dir, args.text_max_new_tokens)

    for img_name, info in img_media.items():
        if want(f"vision:{img_name}"):
            dumps_meta[f"vision_{img_name}"] = dump_vision_case(
                img_name, Path(info["path"]), model, proc, dumps_dir, args.image_max_new_tokens
            )

    if want("video:clip"):
        torch.set_num_threads(args.video_threads)
        try:
            dumps_meta["video_clip"] = dump_video_case(
                Path(vid_media["path"]), model, proc, dumps_dir, args.video_max_new_tokens
            )
        finally:
            torch.set_num_threads(args.threads)

    for aud_name, info in aud_media.items():
        if want(f"audio:{aud_name}"):
            dumps_meta[f"audio_{aud_name}"] = dump_audio_case(
                aud_name,
                Path(info["path"]),
                model,
                proc,
                dumps_dir,
                run_full_llm=(aud_name in {"chirp_3s", "speech"}),
                dump_conformer_layers=(aud_name == "chirp_3s"),
                max_new_tokens=args.audio_max_new_tokens,
            )

    manifest = {
        "schema_version": 1,
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "pillow": Image.__version__,
            "av": av.__version__,
        },
        "runtime": {
            "checkpoint": str(args.checkpoint),
            "dtype": str(model.dtype),
            "device": str(next(model.parameters()).device),
            "threads": args.threads,
            "video_threads": args.video_threads,
            "deterministic": True,
            "model_load_sec": load_sec,
            "total_runtime_sec": round(time.time() - t_total, 2),
        },
        "media": {
            "images": img_media,
            "video": vid_media,
            "audio": aud_media,
        },
        "dumps": dumps_meta,
    }
    manifest_path = dumps_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {manifest_path} (total {manifest['runtime']['total_runtime_sec']}s)", flush=True)

    if args.verify_against is not None:
        failures = verify_reproducibility(args.verify_against / "dumps", dumps_dir)
        print(f"Reproducibility check: {'PASS' if failures == 0 else f'FAIL ({failures} mismatches)'}", flush=True)
        return 0 if failures == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
