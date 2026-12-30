# NOVA Align

**Native Linux Multi-Take Vocal Alignment, Pitch/Vibrato/Harmony Editor, Swipe-Comping & Polyphonic Guitar Workbench — built with Blood + C++20, SDL3/OpenGL, and a CLAP 1.2 Bitwig Bridge.**

NOVA Align brings consonant-protected multi-take transient alignment, interactive note-blob pitch/vibrato/harmony editing, swipe-comping, and polyphonic chord stretching natively to Linux and Bitwig Studio 6.

---

## Screenshots

### View 1 — Multi-Take Consonant-Protected Alignment Lanes, Loop Bracket & Backing Bed
![Align Lanes](docs/screenshots/align-lanes.png)

### View 2 — Interactive Pitch Blobs, Multi-Select Batch Editing & Harmony Ghost Curves
![Pitch and Harmony](docs/screenshots/pitch-harmony.png)

### View 2 (Guitar Poly Mode) — Polyphonic Chord Detection & Individual Note Editing
![Polyphonic Guitar Chords](docs/screenshots/guitar-chords.png)

### View 3 — Master Swipe-Comping Lane & Multi-Take Selector
![Swipe Comping](docs/screenshots/swipe-comp.png)

---

## Key Features

### Consonant-Protected Multi-Take Alignment
- **8-Channel Auditory Log-Mel Spectral Flux + Formant-Tilt Alignment**: Combines 3-Zone Syllable Classification (Voiced Vowel vs. Unvoiced `T/S/K/P/F/CH` Consonant vs. Breath/Silence) with 16-band Log-Mel spectral flux and pitch-invariant vocal-tract formant tilt (F2/F3 vs. F1) so both sharp word endings and constant-RMS legato vowel transitions lock cleanly across chest and falsetto takes, while unvoiced consonants stay rigid 1:1.
- **Independent Tightness Controls**: Dial **Consonant Lock** (`0–100%`) and **Vowel Pocket Tightness** (`0–100%`) separately.
- **Double Sibilant Ducking (`-15..0 dB`)**: Automatically tames stacked "S" and "T" bursts on backing doubles while keeping the center lead crisp.
- **Breath Level Tamer (`-24..0 dB`)** & **Match Guide Tail Gate**: Automatically tucks loud breaths and fades lingering backing tails >55 ms past the Guide cutoff.
- **Manual Warp Pins**: Double-click any non-guide lane to add custom manual pins, click-drag to hand-nudge word endings, right-click to delete, or click `RESET ALIGN`.

### Interactive Pitch, Vibrato & Harmony Creation
- **pYIN Probabilistic Multi-Threshold + Viterbi HMM Pitch Tracking**: Uses a closed-form Beta(2, 18) threshold prior across multi-candidate YIN troughs decoded via a global log-domain Viterbi HMM to eliminate octave flips and breathy dropouts, paired with interactive rounded pitch blobs, `X` Blade Split, `J` Merge, and **Marquee Box Multi-Select** (`Shift`-click, `Ctrl+A`, batch `SNAP / FLAT VIB / -2dB / +2dB / RESET`).
- **ZFF Glottal-Epoch Fractional TD-PSOLA**: Detects Glottal Closure Instants (GCIs) via Zero-Frequency Filtering with auto-polarity locking and fractional-sample overlap-add synthesis for transparent, click-free pitch shifting, vibrato shaping, and harmonies across vowel formant transitions.
- **Live Pitch Audition While Dragging**: Dragging a blob plays a real-time 240 ms audition at the live target pitch.
- **Independent 5-Axis Vocal Shaping**: Pitch Scale Snap, Pitch Drift Smoothing, Pitch Glide/Scoop, Vibrato Scaling (`0–200%`), and **Organic Vibrato Bloom Injection** (depth, rate, onset delay).
- **One-Click Harmony Clones**: Duplicate any vocal take into a diatonic harmony lane (`+3rd`, `-3rd`, `+5th`, `-5th`, `+Oct`, `-Oct`) with **Auto Formant Naturalizer** and **Ghost Other Takes** pitch overlay.

### Polyphonic Guitar/Chord Mode, Phase Lock & Swipe Comping
- **Guitar Poly Mode & Individual Note-in-Chord Editing**: 12-root × 10-quality polyphonic chord detection (`Major`, `Minor`, `Power5`, `Maj7`, `Min7`, `Dom7`, `Sus2`, `Sus4`, `Dim`, `Aug`), 16384-pt harmonic-comb polyphonic note extraction (up to 6 individual notes per chord with ~1-cent precision), interactive per-note pitch/cents drag (`Shift`-drag for fine cents), per-note `SNAP 0c` / `TUNE ALL`, per-note gain (`-18..+12 dB`) and surgical mute via 8192-pt STFT partial separation with **HPSS percussive pick-attack protection** and **frame-adaptive sinusoidal frequency/phase tracking** (preserving natural guitar bends, vibrato, string inharmonicity, and pick snap), whole-chord transposition, and edited polyphonic MIDI export.
- **Bass Mono Mode**: Extended 38 Hz low-string YIN tracking.
- **Sub-Sample Phase Lock & Polarity Inversion**: Fractional cubic-Hermite delay alignment + automatic 180° polarity flip detection for DI + Amp mics or tight L/R guitar/bass doubles.
- **Master Swipe-Comp Lane**: Automatic best-bar picker (with relative-RMS bleed rejection) + instant click-or-drag swiping stitched with 18 ms equal-power crossfades.

### Workflow, Bitwig Studio 6 & CLAP 1.2 Bridge
- **Drag-and-Drop + Backing Bed**: Drop WAV/FLAC/AIFF files directly onto the window (`Alt+drop` or `+ BED` loads a muted-from-export instrumental reference track).
- **CLAP 1.2 Transport, Parameters & Audio Bridge (`NOVAAlign.clap`)**: Syncs Bitwig transport, tempo, song position, project state, and Vocal Bus audio over lock-free multi-writer CAS seqlock POSIX shared memory (`/dev/shm/nova-align-sync`) with `FD_CLOEXEC` / `close_range` descriptor hygiene. Implements `clap.params`, `clap.remote-controls/2`, `clap.latency`, `clap.transport-control/2`, `clap.project-location/2`, and `clap.track-info/1`.
- **Vocal Surgery CLI (`repair-word` & `belt-harmony`)**: `nova-align repair-word` repairs isolated lyric/pitch/click glitches without re-recording, and `nova-align belt-harmony` turns quiet house-friendly takes into formant-preserved harmony/belt doubles (`+3rd`, `+5th`, `+8va`), with optional local SVC/Vevo2 hooks (`NOVA_SVC_MODEL` / `NOVA_VEVO2_MODEL`) and automatic pure-DSP fallback.
- **Multi-Clip Punch-In Bitwig Pull & Dual Return Path**: Pulls and composites all unmuted punch-in clips per track, and renders back in 24-bit 48 kHz Raw mode with selectable return behavior:
  - **Replace In-Place (default)**: Mutes original raw clips non-destructively and imports aligned takes onto the exact same Bitwig tracks.
  - **Duplicate Tracks + FX**: Duplicates each source track (preserving all vocal FX layers, sends, and routing) — also used automatically for Harmony Clones and Master Comp.
- **Vocal & Chord MIDI Export (`EXPORT MIDI`)** + Full `.novaalign` Session Save/Load (`Ctrl+S` / `Ctrl+O`) + 48-deep Undo/Redo (`Ctrl+Z` / `Ctrl+Y`).

---

## Architecture

- **`brain/`** — Algorithmic core written in **Blood v0.0.24** (`classifier_dtw.blood`, `pitch_blobs.blood`, `poly_chord.blood`, `types.blood`), compiled to `libnova_align_brain.a` with zero-alloc `@budget(max_heap_allocs: 0)` proofs and a clean C ABI (`nova_align_brain.h`).
- **`src/brain_fallback.cpp`** — Automatic pure C++20 drop-in fallback of the exact same C ABI when the Blood toolchain is not installed (`USE_BLOOD=0`).
- **`src/dsp_engine.cpp`, `src/audio_preview.cpp`** — C++20 parallel DSP engine (`RubberBand 4`, `FFTW3`, `libsndfile`, `libsamplerate`, `SDL3` audio).
- **`src/ui_renderer.cpp`, `src/main_app.cpp`** — Native 60–120fps `SDL3` + `OpenGL` + `SDL3_ttf` GPU workbench.
- **`src/clap_bridge.cpp`** — Self-contained zero-dependency CLAP 1.2.0 plugin bridge.
- **`src/bitwig_client.cpp`, `cli/nova-align`** — Native Bitwig agent TCP bridge (`127.0.0.1:61172`) & local `AF_UNIX` IPC CLI.

---

## Dependencies (Linux)

- C++20 compiler (`g++` or `clang++`) and `pkg-config`
- `sdl3`, `sdl3-ttf`, OpenGL (`libgl`), `zlib`
- `rubberband` (v3/v4), `fftw3f`, `sndfile`, `samplerate`
- Optional: [Blood](https://github.com/anomalyco/blood) (`v0.0.24`) — auto-detected by `Makefile`; falls back cleanly to `src/brain_fallback.cpp` if absent.

On Arch Linux / Omarchy:
```bash
sudo pacman -S gcc pkgconf sdl3 sdl3_ttf mesa zlib rubberband fftw libsndfile libsamplerate
```

---

## Build, Test & Install

```bash
# Auto-detects Blood toolchain if installed; otherwise builds cleanly with C++20 fallback:
make all

# Force pure C++20 fallback explicitly:
make USE_BLOOD=0 clean all

# Run the automated DSP, alignment, pitch/harmony, phase-lock, MIDI, JSON & CLAP 1.2 test suite:
make test

# Optional: also run real-recording benchmarks against your own vocal/guitar folder:
NOVA_ALIGN_SAMPLE_DIR="/path/to/project/recordings" make test

# Install CLAP plugin (~/.clap/NOVAAlign.clap), CLI/app (~/.local/bin/), and desktop launcher:
make install
```

---

## Keyboard Shortcuts

- `Space` — Play / Stop
- `1` / `2` / `3` — Switch between Align Lanes, Pitch/Chords, and Swipe Comp views
- `B` — Instant A/B Bypass (Raw vs. Processed)
- `G` — Toggle Ghost Other Takes pitch overlay in View 2
- `X` / `J` — Blade Split / Merge pitch blobs in View 2
- `Ctrl+A` / `Esc` — Select all / clear blob selection
- `Ctrl+Z` / `Ctrl+Y` — Undo / Redo
- `Ctrl+S` / `Ctrl+O` — Save / Reload `.novaalign` session
- `Ctrl+Wheel` / `Shift+Wheel` / `0` — Zoom timeline / Pan / Reset zoom

---

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).
