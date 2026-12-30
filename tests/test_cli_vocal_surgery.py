"""Unit tests for Zero-Re-Record Vocal Surgery & House-Friendly Belt Doubler in cli/nova-align."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import math
import os
import stat
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

CLI_PATH = Path(__file__).resolve().parents[1] / "cli" / "nova-align"


def _load_cli_module():
    loader = importlib.machinery.SourceFileLoader("nova_align_surgery_mod", str(CLI_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int = 48000) -> Path:
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    pcm = np.clip(np.round(x * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(x.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    cli = _load_cli_module()
    arr, sr, _ = cli._read_wav_float(path)
    return arr, sr


def _estimate_freq(mono: np.ndarray, sr: int) -> float:
    cli = _load_cli_module()
    f0s, confs = cli._estimate_f0_track(mono, sr)
    voiced = f0s[confs >= 0.45]
    assert len(voiced) > 0, "expected voiced frames"
    return float(np.median(voiced))


def _make_vocal_like(freq_hz: float, duration_s: float = 1.0, sr: int = 48000, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / float(sr)
    sig = (
        0.55 * np.sin(2.0 * np.pi * freq_hz * t)
        + 0.28 * np.sin(2.0 * np.pi * 2.0 * freq_hz * t)
        + 0.14 * np.sin(2.0 * np.pi * 3.0 * freq_hz * t)
        + 0.06 * np.sin(2.0 * np.pi * 4.0 * freq_hz * t)
    )
    fade = min(int(0.02 * sr), len(sig) // 8)
    env = np.ones_like(sig)
    env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return (sig * env * amp).astype(np.float32)


def test_help_lists_surgery_commands(capsys: pytest.CaptureFixture[str]) -> None:
    cli = _load_cli_module()
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "repair-word" in out
    assert "belt-harmony" in out
    assert "--interval" in out


def test_repair_word_dsp_declicks_repairs_pitch_and_preserves_outside(tmp_path: Path) -> None:
    sr = 48000
    # 1.2s vocal slightly sharp from D4 (293.66 Hz -> ~305 Hz) inside [0.35, 0.85] with an impulsive click
    base = _make_vocal_like(293.66, duration_s=1.2, sr=sr, amp=0.28)
    sharp_hz = 293.66 * (2.0 ** (0.65 / 12.0))
    bad_seg = _make_vocal_like(sharp_hz, duration_s=0.5, sr=sr, amp=0.28)
    s0, s1 = int(0.35 * sr), int(0.85 * sr)
    sig = base.copy()
    sig[s0:s1] = bad_seg
    click_idx = int(0.60 * sr)
    sig[click_idx] = 0.95  # harsh single-sample click inside target word

    inp = _write_pcm16_wav(tmp_path / "take.wav", sig, sr=sr)
    out = tmp_path / "repaired.wav"

    cli = _load_cli_module()
    res = cli.repair_word_wav(
        str(inp),
        str(out),
        start_s=0.35,
        end_s=0.85,
        word="light",
        key="D",
        scale="minor",
        backend="dsp",
    )
    assert res["ok"] is True
    assert res["backend"] == "dsp"
    assert res["declicked_samples"] >= 1
    assert res["clipped_samples"] == 0
    assert res["peak_dbfs"] < 0.0
    assert out.is_file()

    rep, out_sr = _read_wav(out)
    assert out_sr == sr
    assert rep.shape[0] == sig.shape[0]
    # Audio outside [start, end] must be preserved faithfully (no unintended edits)
    np.testing.assert_allclose(rep[:s0, 0], sig[:s0], atol=2e-3)
    np.testing.assert_allclose(rep[s1:, 0], sig[s1:], atol=2e-3)
    # Click spike at click_idx must be gone
    assert abs(float(rep[click_idx, 0])) < 0.60
    # Pitch in repaired word moves closer to D4 (293.66 Hz)
    mid_hz = _estimate_freq(rep[s0 + 2400:s1 - 2400, 0], sr)
    assert abs(mid_hz - 293.66) < abs(sharp_hz - 293.66)
    assert res["max_boundary_step"] < 0.20


@pytest.mark.parametrize(
    "interval,expected_st",
    [("+3rd", 3), ("+5th", 7), ("+8va", 12)],
)
def test_belt_harmony_dsp_intervals_and_headroom(tmp_path: Path, interval: str, expected_st: int) -> None:
    sr = 48000
    # Quiet house-friendly D3 (146.83 Hz) vocal take in D minor -> +3rd=F3 (+3), +5th=A3 (+7), +8va=D4 (+12)
    f0 = 146.83
    sig = _make_vocal_like(f0, duration_s=1.0, sr=sr, amp=0.18)
    inp = _write_pcm16_wav(tmp_path / "quiet.wav", sig, sr=sr)
    out = tmp_path / f"belt_{interval.strip('+')}.wav"

    cli = _load_cli_module()
    res = cli.belt_harmony_wav(
        str(inp),
        str(out),
        interval=interval,
        key="D",
        scale="minor",
        backend="dsp",
        drive=0.4,
        presence_db=3.5,
        air_db=2.5,
        gain_db=-3.5,
    )
    assert res["ok"] is True
    assert res["backend"] == "dsp"
    assert res["interval"] == interval
    assert res["interval_semitones"] == expected_st
    assert res["clipped_samples"] == 0
    assert res["peak_dbfs"] <= -0.95
    assert "rms_dbfs" in res and "lufs_approx" in res
    assert out.is_file()

    belt, out_sr = _read_wav(out)
    assert out_sr == sr
    assert belt.shape[0] == sig.shape[0]
    out_hz = _estimate_freq(belt[2400:-2400, 0], sr)
    target_hz = f0 * (2.0 ** (expected_st / 12.0))
    cents_err = abs(1200.0 * math.log2(out_hz / target_hz))
    assert cents_err < 35.0, f"{interval}: got {out_hz:.2f}Hz vs {target_hz:.2f}Hz ({cents_err:.1f} ct)"


def test_belt_harmony_ceiling_note_folds_octave_down(tmp_path: Path) -> None:
    sr = 48000
    # A3 (220 Hz, MIDI 57) + 8va = A4 (69) > F4 (65) -> should fold to 0 st capped
    sig = _make_vocal_like(220.0, duration_s=0.8, sr=sr, amp=0.2)
    inp = _write_pcm16_wav(tmp_path / "a3.wav", sig, sr=sr)
    out = tmp_path / "capped.wav"

    cli = _load_cli_module()
    res = cli.belt_harmony_wav(
        str(inp), str(out), interval="+8va", key="A", scale="minor", backend="dsp", ceiling_note="F4"
    )
    assert res["ok"] is True
    assert res["ceiling_capped"] is True
    assert res["target_median_midi"] <= 65.1


def test_model_discovery_does_not_misidentify_yingmusic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models_dir = tmp_path / "models"
    ym = models_dir / "YingMusic-Singer-Plus-GGUF"
    ym.mkdir(parents=True)
    (ym / "yingmusic-singer-plus-f16.gguf").write_bytes(b"GGUF")
    monkeypatch.setenv("NOVA_MODELS_DIR", str(models_dir))
    monkeypatch.delenv("NOVA_SVC_MODEL", raising=False)
    monkeypatch.delenv("NOVA_VEVO2_MODEL", raising=False)

    cli = _load_cli_module()
    # Prevent fallback to sibling studio models directory during isolated test
    monkeypatch.setattr(cli, "find_nova_repo_root", lambda: None)

    info = cli.discover_vocal_surgery_models()
    assert info["soulx_singer_svc"] is None
    assert info["vevo2"] is None
    assert info["yingmusic_singer_plus"] is not None


def test_audiocpp_vulkan0_hook_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sr = 48000
    sig = _make_vocal_like(220.0, duration_s=0.6, sr=sr, amp=0.22)
    inp = _write_pcm16_wav(tmp_path / "src.wav", sig, sr=sr)
    out_auto = tmp_path / "auto_fb.wav"
    out_vk = tmp_path / "vk_rw.wav"
    out_belt_vk = tmp_path / "vk_bh.wav"

    cli = _load_cli_module()
    # 1) Missing SVC/Vevo2 models -> --backend auto falls back cleanly to DSP, --backend audiocpp fails explicitly
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    monkeypatch.setenv("NOVA_MODELS_DIR", str(empty_models))
    monkeypatch.delenv("NOVA_SVC_MODEL", raising=False)
    monkeypatch.delenv("NOVA_VEVO2_MODEL", raising=False)
    monkeypatch.setattr(cli, "find_nova_repo_root", lambda: None)

    res_fb = cli.repair_word_wav(str(inp), str(out_auto), start_s=0.1, end_s=0.5, backend="auto")
    assert res_fb["ok"] is True
    assert res_fb["backend"] == "dsp"
    assert res_fb["fallback"] is True

    res_err = cli.repair_word_wav(str(inp), str(tmp_path / "never.wav"), backend="audiocpp")
    assert res_err["ok"] is False
    assert res_err["backend"] == "audiocpp"

    # 2) Mock Vevo2 GGUF + mock executable audiocpp_cli -> verifies real Vulkan0 flags!
    vevo_dir = empty_models / "Vevo2-GGUF"
    vevo_dir.mkdir()
    vevo_gguf = vevo_dir / "vevo2-q8_0.gguf"
    vevo_gguf.write_bytes(b"GGUF")
    args_log = tmp_path / "vk_args.jsonl"
    mock_cli = tmp_path / "audiocpp_cli"
    mock_cli.write_text(
        "#!/usr/bin/env python3\n"
        "import json, shutil, sys\n"
        f"open({str(args_log)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "args = sys.argv[1:]\n"
        "src = args[args.index('--source-audio') + 1]\n"
        "out = args[args.index('--out') + 1]\n"
        "shutil.copyfile(src, out)\n",
        encoding="utf-8",
    )
    mock_cli.chmod(mock_cli.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("NOVA_AUDIOCPP_CLI", str(mock_cli))

    res_rw = cli.repair_word_wav(
        str(inp), str(out_vk), start_s=0.1, end_s=0.5, word="shine", key="A", scale="minor", backend="auto"
    )
    assert res_rw["ok"] is True
    assert res_rw["backend"] == "audiocpp-vulkan0-vevo2"
    assert res_rw["fallback"] is False

    res_bh = cli.belt_harmony_wav(
        str(inp), str(out_belt_vk), interval="+5th", key="A", scale="minor", backend="auto"
    )
    assert res_bh["ok"] is True
    assert res_bh["backend"] == "audiocpp-vulkan0-vevo2"

    logged = [json.loads(line) for line in args_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(logged) == 2
    rw_args, bh_args = logged[0], logged[1]
    assert "--task" in rw_args and rw_args[rw_args.index("--task") + 1] == "svc"
    assert "--family" in rw_args and rw_args[rw_args.index("--family") + 1] == "vevo2"
    assert "--backend" in rw_args and rw_args[rw_args.index("--backend") + 1] == "vulkan"
    assert "--device-name" in rw_args and rw_args[rw_args.index("--device-name") + 1] == "Vulkan0"
    assert "--task-route" in rw_args and rw_args[rw_args.index("--task-route") + 1] == "style_converted_svc"
    assert "--target-text" in rw_args and rw_args[rw_args.index("--target-text") + 1] == "shine"
    assert "--task-route" in bh_args and bh_args[bh_args.index("--task-route") + 1] == "style_preserved_svc"
    assert "--source-shift-steps" in bh_args and bh_args[bh_args.index("--source-shift-steps") + 1] == "7"


def test_cli_subprocess_json_contract(tmp_path: Path) -> None:
    sr = 48000
    sig = _make_vocal_like(196.0, duration_s=0.6, sr=sr, amp=0.22)
    inp = _write_pcm16_wav(tmp_path / "cli_in.wav", sig, sr=sr)
    out_rw = tmp_path / "cli_rw.wav"
    out_bh = tmp_path / "cli_bh.wav"

    env = dict(os.environ)
    env["NOVA_MODELS_DIR"] = str(tmp_path / "none")
    p1 = subprocess.run(
        [sys.executable, str(CLI_PATH), "repair-word", "--input", str(inp), "--output", str(out_rw),
         "--start", "0.1", "--end", "0.45", "--key", "G", "--scale", "major", "--backend", "dsp", "--json"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert p1.returncode == 0, p1.stderr
    j1 = json.loads(p1.stdout.strip())
    assert j1["ok"] is True and j1["command"] == "repair-word" and out_rw.is_file()

    p2 = subprocess.run(
        [sys.executable, str(CLI_PATH), "belt-harmony", "--input", str(inp), "--output", str(out_bh),
         "--interval", "+3rd", "--key", "G", "--scale", "major", "--backend", "dsp", "--json"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert p2.returncode == 0, p2.stderr
    j2 = json.loads(p2.stdout.strip())
    assert j2["ok"] is True and j2["command"] == "belt-harmony" and j2["interval_semitones"] == 4 and out_bh.is_file()


def test_numpy_cepstral_pitch_shift_fallback_accuracy() -> None:
    sr = 48000
    sig = _make_vocal_like(220.0, duration_s=0.6, sr=sr, amp=0.22)[:, None]
    cli = _load_cli_module()
    shifted = cli._formant_pitch_shift_numpy(sig, sr, 7.0)
    assert shifted.shape == sig.shape
    assert bool(np.all(np.isfinite(shifted)))
    out_hz = _estimate_freq(shifted[2400:-2400, 0], sr)
    target_hz = 220.0 * (2.0 ** (7.0 / 12.0))
    cents_err = abs(1200.0 * math.log2(out_hz / target_hz))
    assert cents_err < 15.0, f"numpy PV got {out_hz:.2f}Hz vs {target_hz:.2f}Hz ({cents_err:.1f} ct)"
