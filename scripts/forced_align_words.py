#!/usr/bin/env python3
"""Optional local CTC word forced-alignment helper for NOVA Align (GPL-3.0).

Uses standard torchaudio.pipelines.MMS_FA when available in the local Python
environment to compute ~20 ms word-level timestamps for Vocal Guide Audio-to-MIDI.
Falls back cleanly with {"ok": false, "fallback": true} if torchaudio / MMS_FA
is not installed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import wave
from pathlib import Path


def _clean_alpha_token(text: str) -> str:
    """Normalize a word into lowercase [a-z'] characters supported by MMS_FA."""
    s = (text or "").strip().lower()
    # Replace curly apostrophes/dashes
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u2014", " ").replace("-", " ")
    s = re.sub(r"[^a-z' ]+", "", s)
    parts = [p.strip("'") for p in s.split() if p.strip("'")]
    return "".join(parts)


def _load_audio_16k(wav_path: Path):
    import torch
    import torchaudio

    wav = None
    sr = 16000
    try:
        import soundfile as sf
        import numpy as np

        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        wav = torch.from_numpy(np.ascontiguousarray(mono)).unsqueeze(0)
    except Exception:
        try:
            wav, sr = torchaudio.load(str(wav_path))
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
            wav = wav.to(torch.float32)
        except Exception:
            with wave.open(str(wav_path), "rb") as wf:
                sr = int(wf.getframerate())
                ch = int(wf.getnchannels())
                sw = int(wf.getsampwidth())
                raw = wf.readframes(wf.getnframes())
            import numpy as np

            if sw == 2:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sw == 4:
                arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                raise RuntimeError(f"unsupported wav sample width {sw}")
            if ch > 1:
                arr = arr.reshape(-1, ch).mean(axis=1)
            wav = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)

    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    return wav, 16000


def align_words_mms_fa(
    wav_path: Path,
    word_items: list[dict],
    *,
    bpm: float = 128.0,
    start_beat: float = 0.0,
    device: str = "auto",
) -> dict:
    try:
        import torch
        import torchaudio
    except Exception as exc:
        return {"ok": False, "fallback": True, "reason": f"torchaudio unavailable: {exc}"}

    if not hasattr(torchaudio, "pipelines") or not hasattr(torchaudio.pipelines, "MMS_FA"):
        return {"ok": False, "fallback": True, "reason": "torchaudio.pipelines.MMS_FA unavailable"}

    if not wav_path.is_file():
        return {"ok": False, "fallback": True, "reason": f"wav not found: {wav_path}"}

    if not word_items:
        return {"ok": False, "fallback": True, "reason": "empty word list"}

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    try:
        bundle = torchaudio.pipelines.MMS_FA
        wav, sr = _load_audio_16k(wav_path)
        dur_sec = float(wav.shape[-1]) / float(sr)
        if dur_sec <= 0.05:
            return {"ok": False, "fallback": True, "reason": "audio too short"}

        # Prepare clean tokens while preserving exact 1:1 correspondence to input word_items
        valid_indices: list[int] = []
        clean_words: list[str] = []
        for idx, item in enumerate(word_items):
            tok = _clean_alpha_token(str(item.get("word", "")))
            if tok:
                valid_indices.append(idx)
                clean_words.append(tok)

        if not clean_words:
            return {"ok": False, "fallback": True, "reason": "no alignable alpha words"}

        model = bundle.get_model(with_star=False).to(dev)
        model.eval()
        tokenizer = bundle.get_tokenizer()
        aligner = bundle.get_aligner()

        with torch.inference_mode():
            emissions, _ = model(wav.to(dev))
            emissions = torch.log_softmax(emissions, dim=-1)

        em_cpu = emissions[0].detach().cpu()
        num_frames = int(em_cpu.shape[0])
        if num_frames <= 1:
            return {"ok": False, "fallback": True, "reason": "empty emission frames"}

        tokens = tokenizer(clean_words)
        token_spans = aligner(em_cpu, tokens)
        frame_sec = dur_sec / float(num_frames)

        # Extract start/end seconds for every valid word span
        aligned_times: list[tuple[float, float] | None] = [None] * len(word_items)
        for v_pos, orig_idx in enumerate(valid_indices):
            spans = token_spans[v_pos] if v_pos < len(token_spans) else []
            if spans:
                s0 = max(0.0, float(spans[0].start) * frame_sec)
                s1 = min(dur_sec, max(s0 + 0.05, float(spans[-1].end) * frame_sec))
                aligned_times[orig_idx] = (s0, s1)

        # Interpolate any unaligned/non-alpha items monotonically between neighbors
        for idx in range(len(word_items)):
            if aligned_times[idx] is not None:
                continue
            prev_t = next((aligned_times[k][1] for k in range(idx - 1, -1, -1) if aligned_times[k] is not None), 0.0)
            next_t = next((aligned_times[k][0] for k in range(idx + 1, len(word_items)) if aligned_times[k] is not None), min(dur_sec, prev_t + 0.25))
            mid0 = max(0.0, min(prev_t, next_t))
            mid1 = min(dur_sec, max(mid0 + 0.08, next_t))
            aligned_times[idx] = (mid0, mid1)

        bps = max(40.0, float(bpm)) / 60.0
        out_words: list[dict] = []
        for idx, item in enumerate(word_items):
            s0, s1 = aligned_times[idx] or (0.0, 0.2)
            out_words.append({
                "word": str(item.get("word", "")),
                "start_sec": round(s0, 4),
                "end_sec": round(s1, 4),
                "start_beat": round(float(start_beat) + s0 * bps, 4),
                "end_beat": round(float(start_beat) + s1 * bps, 4),
                "section": str(item.get("section", "verse")),
                "phrase_idx": int(item.get("phrase_idx", -1)),
            })

        return {
            "ok": True,
            "engine": "mms_fa",
            "device": str(dev),
            "duration_sec": round(dur_sec, 4),
            "words": out_words,
        }
    except Exception as exc:
        return {"ok": False, "fallback": True, "reason": str(exc)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Optional local MMS_FA CTC forced word alignment")
    ap.add_argument("--wav", required=True, help="Path to vocal WAV file")
    ap.add_argument("--words-json", default="-", help="Path to JSON file with words list, or '-' for stdin")
    ap.add_argument("--bpm", type=float, default=128.0)
    ap.add_argument("--start-beat", type=float, default=0.0)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args(argv)

    if args.words_json == "-":
        raw = sys.stdin.read()
    else:
        raw = Path(args.words_json).read_text(encoding="utf-8")
    parsed = json.loads(raw)
    if isinstance(parsed, dict):
        items = parsed.get("words") or []
    elif isinstance(parsed, list):
        items = parsed
    else:
        items = []

    norm_items: list[dict] = []
    for it in items:
        if isinstance(it, str):
            norm_items.append({"word": it, "section": "verse", "phrase_idx": -1})
        elif isinstance(it, dict) and it.get("word"):
            norm_items.append(it)

    res = align_words_mms_fa(
        Path(args.wav).expanduser().resolve(),
        norm_items,
        bpm=args.bpm,
        start_beat=args.start_beat,
        device=args.device,
    )
    sys.stdout.write(json.dumps(res) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
