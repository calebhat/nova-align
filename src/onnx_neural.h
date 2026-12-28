#pragma once

// Clean-room GPLv3 Optional CPU-ONNX Neural Tier & Auto Track-Mode Classifier (Phase 3).
// - Zero mandatory dependencies: default build (USE_ONNX=0) uses pure Blood/C++20 DSP.
// - Opt-in build (USE_ONNX=1) loads libonnxruntime.so dynamically at runtime via dlopen()
//   and supports permissive upstream CPU models only:
//     * SwiftF0 (MIT, ~135 KB) -> swift_f0.onnx
//     * Spotify Basic Pitch nmp (Apache-2.0, ~230 KB) -> basic_pitch_nmp.onnx
// - Gracefully falls back to pure DSP when runtime or model files are absent!

#include "nova_align_types.h"
#include "poly_nmf_engine.h"

#include <string>
#include <vector>

namespace nova_align {

struct OnnxNeuralStatus {
    bool compiled_with_onnx = false;
    bool runtime_loaded = false;
    bool swift_f0_loaded = false;
    bool basic_pitch_loaded = false;
    std::string runtime_path;
    std::string models_dir;
};

struct TrackModeClassification {
    TrackMode mode = TrackMode::VocalMono;
    float poly2_ratio = 0.0f;       // Fraction of active frames with >= 2 simultaneous notes
    float offgrid_cents = 0.0f;     // Median distance from nearest semitone (singing >= 11c)
    float glide_share = 0.0f;       // Fraction of voiced transitions with smooth melodic glide (>= 5%)
    float median_midi = 0.0f;       // Median voiced pitch (BassMono < 48 MIDI)
    std::string reason;
};

// Inspect current ONNX runtime & model availability
OnnxNeuralStatus get_onnx_neural_status();

// Windowed-sinc (Kaiser) mono resampler (used by SwiftF0 16kHz & Basic Pitch 22.05kHz)
std::vector<float> kaiser_sinc_resample(const float* src, int num_samples, double from_sr, double to_sr);

// Optional SwiftF0 vocal pitch detector (maps 16 kHz / 256 hop output onto 48 kHz / 240 hop grid).
// Returns false cleanly when USE_ONNX=0, runtime missing, or swift_f0.onnx absent.
bool run_swift_f0_pitch(
    const std::vector<float>& mono_48k,
    int target_frames,
    int hop_samples,
    std::vector<float>& out_raw_midi,
    std::vector<float>& out_voiced_conf
);

// Optional Spotify Basic Pitch 88-key note posteriorgram extractor (22050 Hz / 256 hop).
// Returns false cleanly when USE_ONNX=0, runtime missing, or basic_pitch_nmp.onnx absent.
bool run_basic_pitch_evidence(
    const std::vector<float>& mono_48k,
    PolyNeuralEvidence& out_evidence
);

// 3-Stage Audio-Content TrackMode Classifier (VocalMono vs GuitarPoly vs BassMono).
// Works with Basic Pitch evidence when loaded AND falls back to pure DSP spectral-polyphony
// + vocal pitch-cue analysis when ONNX is unavailable!
TrackMode classify_input_track_mode(
    const std::vector<float>& mono_48k,
    const std::string& name_hint,
    const PolyNeuralEvidence* bp_ev,
    const std::vector<float>& f0_midi,
    const std::vector<float>& voiced_conf,
    const std::vector<float>& rms_db,
    TrackModeClassification* out_diag = nullptr
);

} // namespace nova_align
