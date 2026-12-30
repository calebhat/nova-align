#pragma once

#include "nova_align_types.h"
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

struct fftwf_plan_s;

namespace nova_align {

enum class HeadroomState : uint8_t {
    Quiet = 0,    // Peak < -24 dBFS
    Optimal = 1,  // Peak -24..-6 dBFS (green)
    Hot = 2,      // Peak -6..-3 dBFS (amber)
    Clip = 3,     // Peak > -3 dBFS or >= 3 samples at 0.999 (red)
};

struct PitchSample {
    double beat = 0.0;
    float midi = 0.0f;       // <= 0 when unvoiced / gated
    float hz = 0.0f;
    float confidence = 0.0f; // 0..1 NSDF clarity
    float rms_db = -96.0f;
};

struct HeadroomSnapshot {
    float inst_peak_dbfs = -96.0f;
    float hold_peak_dbfs = -96.0f;
    float rms_dbfs = -96.0f;
    uint32_t clip_count = 0;
    HeadroomState state = HeadroomState::Quiet;
};

// Lock-free FFT-accelerated MPM (McLeod Pitch Method / NSDF + parabolic interpolation)
// real-time vocal pitch tracker (<18 ms latency @ 48 kHz, 1024-sample window, 128-sample hop,
// 75..950 Hz, analysis-only 60 Hz 2nd-order HPF prefilter, voicing hysteresis + ~21 ms
// hangover, 3-frame zero-lag median3, streak-confirmed octave-jump guard, vibrato-aware
// note-center smoothing, and window-center beat timestamps) + traffic-light headroom meter.
class RealtimePitchTracker {
public:
    static constexpr int WIN_SIZE = 1024;    // 21.33 ms window @ 48 kHz (~10.7 ms group delay)
    static constexpr int FFT_LEN = 2048;     // Zero-padded linear autocorrelation FFT
    static constexpr int HOP_LEN = 128;      // 2.67 ms hop (~375 Hz pitch updates)
    static constexpr uint32_t TRAIL_CAP = 512u;

    explicit RealtimePitchTracker(double sample_rate = 48000.0);
    ~RealtimePitchTracker();

    RealtimePitchTracker(const RealtimePitchTracker&) = delete;
    RealtimePitchTracker& operator=(const RealtimePitchTracker&) = delete;

    void reset();
    void set_sample_rate(double sr);
    void set_noise_gate_db(float db);

    // Zero-allocation audio-thread push: feeds samples, runs MPM every HOP_LEN samples,
    // updates real-time headroom meter & lock-free pitch trail ring!
    void push_samples(const float* mono, int count, double start_beat = 0.0, double beats_per_sample = 0.0);

    // Lock-free getters for 120 Hz SingGuide UI & Auto-Duck Guide Synth
    PitchSample latest_pitch() const;
    HeadroomSnapshot headroom() const;
    float peak_hold_dbfs() const { return hold_peak_db_.load(std::memory_order_relaxed); }
    void reset_peak_hold();
    float live_rms_linear() const { return live_rms_.load(std::memory_order_relaxed); }
    bool is_mic_active() const { return live_rms_.load(std::memory_order_relaxed) > gate_lin_.load(std::memory_order_relaxed); }
    float latest_center_midi() const { return latest_center_midi_.load(std::memory_order_relaxed); }
    float pitch_stability_st() const { return latest_stability_st_.load(std::memory_order_relaxed); }

    // Copy recent pitch samples (oldest -> newest) for drawing the Guitar Hero pitch ribbon
    size_t read_trail(PitchSample* dst, size_t max_count) const;

private:
    static constexpr int CENTER_WIN_MAX = 72; // ~192 ms @ 48 kHz / 128 hop (exact ~5.4 Hz vibrato notch)

    void update_prefilter_coeffs();
    void analyze_window(double beat_center);

    double sample_rate_ = 48000.0;
    std::atomic<float> gate_lin_{0.004f}; // ~ -48 dBFS default vocal noise gate

    // Analysis-only prefilter: 60 Hz 2nd-order Butterworth HPF (DF2T)
    // (No aggressive LPF: preserves D4-F4 upper harmonics cleanly without subharmonic penalty)
    float hpf_b0_ = 1.0f;
    float hpf_b1_ = 0.0f;
    float hpf_b2_ = 0.0f;
    float hpf_a1_ = 0.0f;
    float hpf_a2_ = 0.0f;
    float hpf_z1_ = 0.0f;
    float hpf_z2_ = 0.0f;

    // Pre-allocated zero-alloc DSP working buffers
    float ring_[WIN_SIZE]{};
    int ring_pos_ = 0;
    int hop_accum_ = 0;
    int samples_seen_ = 0;

    float* fft_time_ = nullptr;
    float* fft_freq_ = nullptr; // fftwf_complex laid out as interleaved re/im (FFT_LEN/2 + 1) * 2
    float* fft_acf_ = nullptr;
    float nsdf_[WIN_SIZE]{};
    fftwf_plan_s* plan_fwd_ = nullptr;
    fftwf_plan_s* plan_inv_ = nullptr;

    // Voicing hysteresis/hangover, 3-frame median3, streak-confirmed octave guard & vibrato-aware smoothing
    float prev_voiced_midi_ = 0.0f;
    float raw_last_midi_ = 0.0f;
    float smooth_midi_ = 0.0f;
    float last_voiced_conf_ = 0.0f;
    int voiced_hold_hops_ = 0;
    int unvoiced_streak_ = 0;
    int octave_jump_streak_ = 0;

    float med_buf_[3]{};
    int med_idx_ = 0;
    bool med_init_ = false;

    float center_win_[CENTER_WIN_MAX]{};
    int center_head_ = 0;
    int center_count_ = 0;
    double center_sum_ = 0.0;
    float center_midi_ = 0.0f;
    float pitch_dev_ema_ = 0.0f;
    int jump_confirm_hops_ = 0;

    // Headroom meter state
    float peak_hold_lin_ = 0.0f;
    uint32_t consec_clip_ = 0;
    std::atomic<bool> peak_reset_req_{false};
    std::atomic<float> inst_peak_db_{-96.0f};
    std::atomic<float> hold_peak_db_{-96.0f};
    std::atomic<float> rms_db_{-96.0f};
    std::atomic<float> live_rms_{0.0f};
    std::atomic<uint32_t> clip_count_{0u};
    std::atomic<uint8_t> headroom_state_{static_cast<uint8_t>(HeadroomState::Quiet)};

    // Lock-free SPSC trail buffer
    PitchSample trail_[TRAIL_CAP]{};
    std::atomic<uint32_t> trail_write_{0u};
    std::atomic<float> latest_midi_{0.0f};
    std::atomic<float> latest_hz_{0.0f};
    std::atomic<float> latest_conf_{0.0f};
    std::atomic<double> latest_beat_{0.0};
    std::atomic<float> latest_center_midi_{0.0f};
    std::atomic<float> latest_stability_st_{0.0f};
};

// Post-take 8-metric AKG P120 + Behringer UMC404HD mic-technique & vocal-health analyzer:
//   1. Clipping / Headroom Guard (0.999 >=3 samples, >-3 dBFS hot, <-24 dBFS quiet)
//   2. Proximity Boom (100-250 Hz vs 1-4 kHz > +8.5 dB)
//   3. Too Far / Room Bleed (blind DRR -15 dB decay > 110 ms + RMS < -22 dBFS)
//   4. Sibilance / Harsh Bite (5-9.5 kHz ZCR-gated spike > +2.5 dB or centroid > 6.5 kHz)
//   5. Plosive Air-Blast (20-90 Hz burst > +14 dB & > -18 dBFS, count >= 2)
//   6. Passaggio Breath-Support Sag (E4+ sustain sagging > 18 cents or > G4)
//   7. Dynamic Swing Check (p95 - p15 voiced RMS > 16 dB)
//   8. Grit-Take Detector & Session Vocal-Health Counter (>= 4 grit takes / >= 12 min)
MicDiag analyze_mic_diagnostics(
    const std::vector<float>& mono_48k,
    const Take* analyzed_take = nullptr,
    const std::string& delivery_mode = "conversational",
    double bpm = 128.0,
    double start_beat = 0.0,
    int session_grit_takes = 0,
    float session_grit_sec = 0.0f
);

// Fast (<40 ms, pure C++/FFTW3f) Calibrated Consonant Diction, Vowel Formant Tone,
// HNR & 4-Style FX-Rack Compatibility Analyzer matching daemon/vocal_audit.py thresholds.
VocalAuditMetrics analyze_vocal_diction_and_vowels(
    const std::vector<float>& audio,
    int sr = SAMPLE_RATE,
    float bpm = 128.0f,
    double start_beat = 0.0,
    const MicDiag* mic_diag = nullptr,
    const Take* analyzed_take = nullptr
);

} // namespace nova_align
