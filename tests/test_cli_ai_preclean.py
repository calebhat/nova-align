"""Unit tests for offline AI CLI pre-clean & neural audit helpers in cli/nova-align.

Verifies:
- MIT Stem Fission dereverb-v1-Large contract via daemon/stem_router.py (and clean fallback)
- --dereverb intercepts vocal WAVs while leaving --backing beds untouched
- PESTO F0 + Beat This! offline vocal audit helper via daemon/neural_mir.py (and clean fallback)
- PhraseAuditOverlay generation and AF_UNIX audit.set --push integration
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import math
import socket
import struct
import sys
import threading
import types
import wave
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

CLI_PATH = Path(__file__).resolve().parents[1] / "cli" / "nova-align"


def _load_cli_module():
    loader = importlib.machinery.SourceFileLoader("nova_align_cli_mod", str(CLI_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _write_sine_wav(path: Path, freq_hz: float = 293.66, duration_s: float = 1.0, sr: int = 16000) -> Path:
    n = int(sr * duration_s)
    frames = bytearray()
    for i in range(n):
        val = int(max(-32767, min(32767, 16000.0 * math.sin(2.0 * math.pi * freq_hz * i / sr))))
        frames.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))
    return path


def test_cli_help_lists_offline_ai_helpers(capsys: pytest.CaptureFixture[str]) -> None:
    cli = _load_cli_module()
    rc = cli.main(["--help"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "preclean" in out
    assert "audit-audio" in out
    assert "--dereverb" in out


def test_dereverb_vocal_wav_uses_exact_stem_router_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = _load_cli_module()
    src = _write_sine_wav(tmp_path / "lead.wav")
    dry = _write_sine_wav(tmp_path / "lead_dry.wav")
    called: dict[str, Any] = {}

    fake_sr = types.ModuleType("stem_router")

    def _fake_dereverb(wav_path: str, out_dir: str, *, denoise: bool = False, quality: str = "high", device: str = "auto") -> dict[str, Any]:
        called.update({"wav_path": wav_path, "out_dir": out_dir, "denoise": denoise, "quality": quality, "device": device})
        return {
            "ok": True,
            "engine": "dereverb-v1-Large",
            "quality": quality,
            "device": "cuda",
            "license": "MIT",
            "commercial_safe": True,
            "dry_wav": str(dry),
            "reverb_wav": str(tmp_path / "reverb.wav"),
            "wet_dry_ratio_db": -9.4,
            "reverb_rt60_est_s": 0.42,
            "denoised_used": False,
            "denoise_backend": "none",
        }

    fake_sr.dereverb_vocals = _fake_dereverb  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "stem_router", fake_sr)

    res = cli.dereverb_vocal_wav(str(src), str(tmp_path / "out"), denoise=True, quality="highest", device="cpu")
    assert res["ok"] is True
    assert res["fallback"] is False
    assert res["dry_wav"] == str(dry)
    assert res["commercial_safe"] is True
    assert called["denoise"] is True
    assert called["quality"] == "highest"
    assert called["device"] == "cpu"


def test_dereverb_vocal_wav_graceful_fallback_when_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = _load_cli_module()
    src = _write_sine_wav(tmp_path / "raw_vox.wav")
    monkeypatch.setitem(sys.modules, "stem_router", None)
    with patch.object(cli, "find_nova_repo_root", return_value=None):
        res = cli.dereverb_vocal_wav(str(src), str(tmp_path / "out"))
    assert res["ok"] is False
    assert res["fallback"] is True
    assert res["dry_wav"] == str(src.resolve())
    assert res["engine"] == "passthrough"


def test_preclean_wav_args_skips_backing_bed(tmp_path: Path) -> None:
    cli = _load_cli_module()
    lead = _write_sine_wav(tmp_path / "lead.wav")
    dbl = _write_sine_wav(tmp_path / "dbl.wav")
    bed = _write_sine_wav(tmp_path / "bed.wav")
    dry_lead = _write_sine_wav(tmp_path / "dry_lead.wav")
    dry_dbl = _write_sine_wav(tmp_path / "dry_dbl.wav")

    seen: list[str] = []

    def _fake_dereverb(wav_path: str, **kwargs: Any) -> dict[str, Any]:
        seen.append(Path(wav_path).name)
        mapped = dry_lead if "lead" in Path(wav_path).name else dry_dbl
        return {"ok": True, "fallback": False, "original_wav": wav_path, "dry_wav": str(mapped)}

    with patch.object(cli, "dereverb_vocal_wav", side_effect=_fake_dereverb):
        cleaned, reports = cli.preclean_wav_args([
            "--dereverb",
            "--dereverb-quality",
            "highest",
            str(lead),
            str(dbl),
            "--backing",
            str(bed),
            "--align",
        ])

    assert seen == ["lead.wav", "dbl.wav"]
    assert len(reports) == 2
    assert cleaned == [str(dry_lead), str(dry_dbl), "--backing", str(bed), "--align"]


def test_audit_audio_neural_overlays_and_ipc_push(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    cli = _load_cli_module()
    wav = _write_sine_wav(tmp_path / "take1.wav", freq_hz=293.66, duration_s=2.0)

    # Guide expecting D4 (MIDI 62) in bar 1 beats 0..2
    guide_path = tmp_path / "guide.json"
    guide_path.write_text(json.dumps({
        "vocal_guide": {
            "active_variation_id": "v1",
            "active_layer_id": "lead",
            "tolerance_cents": 35.0,
            "variations": [{
                "id": "v1",
                "layers": [{
                    "id": "lead",
                    "phrases": [{
                        "id": "p1",
                        "bar": 1,
                        "bars": 2,
                        "syllables": [
                            {"text": "stay", "p_center_beat": 0.0, "duration_beats": 1.0, "midi_pitch": 62.0},
                            {"text": "here", "p_center_beat": 1.0, "duration_beats": 1.0, "midi_pitch": 64.0},
                        ],
                    }],
                }],
            }],
        }
    }), encoding="utf-8")

    fake_nm = types.ModuleType("neural_mir")

    def _fake_beats(audio_or_path: Any, sr: Any = None, device: str = "auto", fallback_librosa: bool = True, **kw: Any) -> dict[str, Any]:
        return {
            "ok": True,
            "bpm": 120.0,
            "beats_s": [0.0, 0.5, 1.0, 1.5],
            "downbeats_s": [0.0],
            "first_beat_sec": 0.0,
            "engine_used": "beat_this",
        }

    def _fake_pesto(mono: Any, sr: int = 48000, fmin: float = 65.0, fmax: float = 1100.0, device: str = "auto", fallback_yin: bool = True, **kw: Any) -> dict[str, Any]:
        # 0.0..0.5s at D4 (293.66 Hz -> MIDI 62), 0.5..1.0s at E4 (329.63 Hz -> MIDI 64)
        times = [i * 0.05 for i in range(21)]
        freqs = [293.66 if t < 0.5 else 329.63 for t in times]
        confs = [0.95 for _ in times]
        return {
            "ok": True,
            "times_s": times,
            "f0_hz": freqs,
            "confidence": confs,
            "engine_used": "pesto",
        }

    fake_nm.detect_beats_downbeats = _fake_beats  # type: ignore[attr-defined]
    fake_nm.track_f0_pesto = _fake_pesto  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "neural_mir", fake_nm)

    # Real local AF_UNIX socket to verify --push dispatches audit.set
    sock_path = tmp_path / "mock-align.sock"
    received: list[dict[str, Any]] = []
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(2)
    srv.settimeout(2.0)

    def _serve_once() -> None:
        try:
            conn, _ = srv.accept()
            with conn:
                raw = conn.recv(65536).decode("utf-8").strip()
                received.append(json.loads(raw))
                conn.sendall(b'{"ok":true}\n')
        finally:
            srv.close()

    th = threading.Thread(target=_serve_once, daemon=True)
    th.start()

    with patch.object(cli, "find_live_clap_socket", return_value=None), patch.object(cli, "APP_SOCK_PATH", str(sock_path)):
        rc = cli.main(["audit-audio", str(wav), "--guide", str(guide_path), "--push", "--take-id", "3"])
    th.join(timeout=2.0)

    assert rc == 0
    body = json.loads(capsys.readouterr().out)
    assert body["ok"] is True
    assert body["pitch_engine_used"] == "pesto"
    assert body["beat_engine_used"] == "beat_this"
    assert body["bpm"] == pytest.approx(120.0)
    assert len(body["overlays"]) == 1
    assert body["overlays"][0]["verdict"] == "KEEP"
    assert body["push_result"]["ok"] is True
    assert len(received) == 1
    assert received[0]["cmd"] == "audit.set"
    assert received[0]["take_id"] == 3


def test_audit_audio_neural_yin_engine_skips_pesto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = _load_cli_module()
    wav = _write_sine_wav(tmp_path / "take_yin.wav", freq_hz=293.66, duration_s=1.0)

    pesto_called = False
    yin_called = False
    fake_nm = types.ModuleType("neural_mir")

    def _fail_pesto(*a: Any, **kw: Any) -> dict[str, Any]:
        nonlocal pesto_called
        pesto_called = True
        raise AssertionError("PESTO must not be called when --pitch-engine yin is requested")

    def _fake_load(path: str, mono: bool = True) -> tuple[list[float], int]:
        return [0.1] * 1600, 16000

    def _fake_yin(mono: Any, sr: int, *, fmin: float = 65.0, fmax: float = 1100.0) -> tuple[list[float], list[float], list[float], list[float]]:
        nonlocal yin_called
        yin_called = True
        return [0.0, 0.1, 0.2], [293.66, 293.66, 293.66], [0.92, 0.94, 0.93], [0.2, 0.2, 0.2]

    fake_nm.track_f0_pesto = _fail_pesto  # type: ignore[attr-defined]
    fake_nm._load_audio_mono_or_stereo = _fake_load  # type: ignore[attr-defined]
    fake_nm._track_f0_yin = _fake_yin  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "neural_mir", fake_nm)

    rc = cli.main(["audit-audio", str(wav), "--pitch-engine", "yin", "--no-beat-anchor"])
    assert rc == 0
    body = json.loads(capsys.readouterr().out)
    assert body["ok"] is True
    assert body["pitch_engine_used"] == "yin"
    assert body["beat_engine_used"] == "skipped"
    assert body["median_midi"] == pytest.approx(62.0, abs=0.1)
    assert yin_called is True
    assert pesto_called is False


def test_cli_syllable_auto_healer() -> None:
    cli = _load_cli_module()
    assert cli.is_single_syllable_word("grey") is True
    assert cli.is_single_syllable_word("breathe") is True
    assert cli.is_single_syllable_word("through") is True
    assert cli.is_single_syllable_word("Heartbeat") is False
    assert cli.split_english_syllables_clean("Heartbeat") == ["Heart", "beat"]
    assert cli.split_english_syllables_clean("concrete") == ["con", "crete"]
    assert cli.split_english_syllables_clean("shaking") == ["shak", "ing"]
    assert cli.split_english_syllables_clean("grey") == ["grey"]

    guide = {
        "variations": [
            {
                "id": "v1",
                "layers": [
                    {
                        "id": "lead",
                        "phrases": [
                            {
                                "id": "p1",
                                "bar": 1,
                                "bars": 2,
                                "syllables": [
                                    {"text": "Hear", "word_idx": 0, "syl_idx": 0, "p_center_beat": 0.0, "duration_beats": 0.5, "midi_pitch": 57},
                                    {"text": "tbeat", "word_idx": 0, "syl_idx": 1, "p_center_beat": 0.6, "duration_beats": 0.5, "midi_pitch": 60},
                                    {"text": "gr", "word_idx": 1, "syl_idx": 0, "p_center_beat": 1.2, "duration_beats": 0.3, "midi_pitch": 60},
                                    {"text": "ey", "word_idx": 1, "syl_idx": 1, "p_center_beat": 1.5, "duration_beats": 0.6, "midi_pitch": 62},
                                ],
                            }
                        ],
                    }
                ],
            }
        ]
    }
    cli.normalize_vocal_guide_dict(guide)
    syls = guide["variations"][0]["layers"][0]["phrases"][0]["syllables"]
    assert [s["text"] for s in syls] == ["Heart", "beat", "grey"]
    assert [s["word_idx"] for s in syls] == [0, 0, 1]
    assert syls[2]["duration_beats"] == pytest.approx(0.9, abs=0.05)
