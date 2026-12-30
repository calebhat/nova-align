#include "dsp_engine.h"
#include "bitwig_client.h"
#include "nova_align_brain.h"
#include "onnx_neural.h"
#include "poly_nmf_engine.h"
#include "realtime_pitch.h"
#include "vocal_dsp_upgrades.h"

#include <fftw3.h>
#include <rubberband/RubberBandStretcher.h>
#include <samplerate.h>
#include <sndfile.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

extern char** environ;

namespace nova_align {

namespace {

static constexpr float PI_F = 3.14159265358979323846f;
static std::mutex g_fftw_plan_mutex;

inline float midi_to_hz(float midi) {
    return 440.0f * std::pow(2.0f, (midi - 69.0f) / 12.0f);
}

inline float hz_to_midi(float hz) {
    if (hz <= 20.0f) return 0.0f;
    return 69.0f + 12.0f * std::log2(hz / 440.0f);
}

inline float db_to_lin(float db) {
    return std::pow(10.0f, db / 20.0f);
}

inline float lin_to_db(float x) {
    return 20.0f * std::log10(std::max(x, 1e-6f));
}

inline float cubic_sample(const float* src, int src_len, float pos) {
    int i1 = static_cast<int>(std::floor(pos));
    float t = pos - static_cast<float>(i1);
    auto at = [&](int idx) -> float {
        return (idx >= 0 && idx < src_len) ? src[idx] : 0.0f;
    };
    float y0 = at(i1 - 1), y1 = at(i1), y2 = at(i1 + 1), y3 = at(i1 + 2);
    float c0 = y1;
    float c1 = 0.5f * (y2 - y0);
    float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
    float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
    return ((c3 * t + c2) * t + c1) * t + c0;
}

inline void sanitize_and_softlimit(std::vector<float>& buf) {
    for (float& s : buf) {
        if (!std::isfinite(s)) {
            s = 0.0f;
        } else if (s > 0.94f) {
            s = 0.94f + 0.042f * std::tanh((s - 0.94f) / 0.042f);
        } else if (s < -0.94f) {
            s = -0.94f - 0.042f * std::tanh((-s - 0.94f) / 0.042f);
        }
    }
}

// Ensure Blood foreign-thread runtime registration once per C++ worker thread
struct BloodThreadGuard {
    BloodThreadGuard() { blood_thread_enter(); }
    ~BloodThreadGuard() { blood_thread_leave(); }
};

void ensure_blood_thread() {
    thread_local BloodThreadGuard guard;
    (void)guard;
}

// Exact closed-form CDF of Beta(2, 18) prior used by pYIN (Mauch & Dixon, ICASSP 2014):
//   PDF(s) = 342 * s * (1 - s)^17  =>  CDF(s) = 1 - (1 - s)^18 * (1 + 18 * s)
inline float pyin_beta2_18_cdf(float s) {
    float c = std::clamp(s, 0.0f, 1.0f);
    double u = 1.0 - static_cast<double>(c);
    double u2 = u * u;
    double u4 = u2 * u2;
    double u8 = u4 * u4;
    double u18 = u8 * u8 * u2;
    return static_cast<float>(std::clamp(1.0 - u18 * (1.0 + 18.0 * static_cast<double>(c)), 0.0, 1.0));
}

struct PyinFrameCands {
    static constexpr int MAX_CANDS = 6;
    int count = 0;
    float midi[MAX_CANDS] = {};
    float prob[MAX_CANDS] = {};
    float unvoiced_prob = 1.0f;
};

// Zero-phase (forward-backward) 2nd-order Butterworth 65 Hz HPF for analysis-only F0 tracking
// Removes 50/60 Hz rumble & plosive sub-energy while preserving all vocal harmonics (NO 950 Hz LPF!).
std::vector<float> zero_phase_hpf_65hz(const std::vector<float>& in, double sr) {
    const int n = static_cast<int>(in.size());
    if (n < 8 || sr <= 200.0) return in;

    const double K = std::tan(3.14159265358979323846 * 65.0 / sr);
    const double sqrt2 = 1.41421356237309504880;
    const double norm = 1.0 / (1.0 + sqrt2 * K + K * K);
    const double b0 = norm;
    const double b1 = -2.0 * norm;
    const double b2 = norm;
    const double a1 = 2.0 * (K * K - 1.0) * norm;
    const double a2 = (1.0 - sqrt2 * K + K * K) * norm;

    const int pad = std::min(256, n - 1);
    const int total = n + 2 * pad;
    std::vector<double> padded(static_cast<size_t>(total));
    const double x_left = static_cast<double>(in[0]);
    const double x_right = static_cast<double>(in[static_cast<size_t>(n - 1)]);
    for (int i = 0; i < pad; ++i) {
        padded[static_cast<size_t>(i)] = 2.0 * x_left - static_cast<double>(in[static_cast<size_t>(pad - i)]);
    }
    for (int i = 0; i < n; ++i) {
        padded[static_cast<size_t>(pad + i)] = static_cast<double>(in[static_cast<size_t>(i)]);
    }
    for (int i = 0; i < pad; ++i) {
        padded[static_cast<size_t>(pad + n + i)] = 2.0 * x_right - static_cast<double>(in[static_cast<size_t>(n - 2 - i)]);
    }

    // Forward pass (DF2T initialized to exact DC steady state)
    std::vector<double> fwd(static_cast<size_t>(total));
    double z1 = -b0 * padded[0];
    double z2 = b2 * padded[0];
    for (int i = 0; i < total; ++i) {
        double x = padded[static_cast<size_t>(i)];
        double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        fwd[static_cast<size_t>(i)] = y;
    }

    // Backward pass (zero-phase)
    std::vector<float> out(static_cast<size_t>(n), 0.0f);
    z1 = -b0 * fwd[static_cast<size_t>(total - 1)];
    z2 = b2 * fwd[static_cast<size_t>(total - 1)];
    for (int i = total - 1; i >= 0; --i) {
        double x = fwd[static_cast<size_t>(i)];
        double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        int oi = i - pad;
        if (oi >= 0 && oi < n) {
            out[static_cast<size_t>(oi)] = static_cast<float>(y);
        }
    }
    return out;
}

// Reusable FFTW3f workspace for O(W log W) Wiener-Khinchin YIN difference function (~15x faster than scalar O(W^2))
struct PyinFftWorkspace {
    int nfft = 0;
    float* a_in = nullptr;
    float* b_in = nullptr;
    fftwf_complex* a_out = nullptr;
    fftwf_complex* b_out = nullptr;
    fftwf_complex* prod = nullptr;
    float* r_out = nullptr;
    fftwf_plan plan_a = nullptr;
    fftwf_plan plan_b = nullptr;
    fftwf_plan plan_inv = nullptr;

    explicit PyinFftWorkspace(int min_len) {
        nfft = 1;
        while (nfft < min_len) nfft <<= 1;
        a_in = fftwf_alloc_real(static_cast<size_t>(nfft));
        b_in = fftwf_alloc_real(static_cast<size_t>(nfft));
        a_out = fftwf_alloc_complex(static_cast<size_t>(nfft / 2 + 1));
        b_out = fftwf_alloc_complex(static_cast<size_t>(nfft / 2 + 1));
        prod = fftwf_alloc_complex(static_cast<size_t>(nfft / 2 + 1));
        r_out = fftwf_alloc_real(static_cast<size_t>(nfft));
        std::lock_guard<std::mutex> lk(g_fftw_plan_mutex);
        plan_a = fftwf_plan_dft_r2c_1d(nfft, a_in, a_out, FFTW_ESTIMATE);
        plan_b = fftwf_plan_dft_r2c_1d(nfft, b_in, b_out, FFTW_ESTIMATE);
        plan_inv = fftwf_plan_dft_c2r_1d(nfft, prod, r_out, FFTW_ESTIMATE);
    }
    ~PyinFftWorkspace() {
        {
            std::lock_guard<std::mutex> lk(g_fftw_plan_mutex);
            if (plan_a) fftwf_destroy_plan(plan_a);
            if (plan_b) fftwf_destroy_plan(plan_b);
            if (plan_inv) fftwf_destroy_plan(plan_inv);
        }
        if (a_in) fftwf_free(a_in);
        if (b_in) fftwf_free(b_in);
        if (a_out) fftwf_free(a_out);
        if (b_out) fftwf_free(b_out);
        if (prod) fftwf_free(prod);
        if (r_out) fftwf_free(r_out);
    }
    PyinFftWorkspace(const PyinFftWorkspace&) = delete;
    PyinFftWorkspace& operator=(const PyinFftWorkspace&) = delete;
};

// pYIN Stage 1 (Mauch & Dixon, ICASSP 2014):
// Multi-threshold probabilistic YIN CMNDF candidate extraction weighted by Beta(2, 18),
// accelerated via exact FFTW3f Wiener-Khinchin cross-correlation.
void extract_pyin_candidates(const float* frame, int win_len, float sr, float min_hz, float max_hz,
                             PyinFrameCands& out_cands, float& out_conf,
                             PyinFftWorkspace* fft_ws = nullptr) {
    out_cands = PyinFrameCands{};
    out_conf = 0.0f;

    const int min_tau = std::max(16, static_cast<int>(sr / max_hz));
    const int max_tau = std::min(win_len / 2 - 2, static_cast<int>(sr / min_hz));
    if (max_tau <= min_tau + 2) return;

    std::vector<double> cs(static_cast<size_t>(win_len) + 1, 0.0);
    for (int i = 0; i < win_len; ++i) {
        double v = static_cast<double>(frame[i]);
        cs[static_cast<size_t>(i) + 1] = cs[static_cast<size_t>(i)] + v * v;
    }
    if (cs[static_cast<size_t>(win_len)] < 1e-7) return;

    std::vector<float> d(static_cast<size_t>(max_tau) + 1, 0.0f);
    const int half = win_len / 2;
    if (fft_ws && fft_ws->nfft >= win_len) {
        const int nfft = fft_ws->nfft;
        std::memcpy(fft_ws->a_in, frame, static_cast<size_t>(half) * sizeof(float));
        std::memset(fft_ws->a_in + half, 0, static_cast<size_t>(nfft - half) * sizeof(float));
        std::memcpy(fft_ws->b_in, frame, static_cast<size_t>(win_len) * sizeof(float));
        if (nfft > win_len) {
            std::memset(fft_ws->b_in + win_len, 0, static_cast<size_t>(nfft - win_len) * sizeof(float));
        }
        fftwf_execute(fft_ws->plan_a);
        fftwf_execute(fft_ws->plan_b);
        const int n_bins = nfft / 2 + 1;
        for (int k = 0; k < n_bins; ++k) {
            float ar = fft_ws->a_out[k][0], ai = fft_ws->a_out[k][1];
            float br = fft_ws->b_out[k][0], bi = fft_ws->b_out[k][1];
            fft_ws->prod[k][0] = ar * br + ai * bi;
            fft_ws->prod[k][1] = ar * bi - ai * br;
        }
        fftwf_execute(fft_ws->plan_inv);
        const double e0 = cs[static_cast<size_t>(half)];
        const double inv_nfft = 1.0 / static_cast<double>(nfft);
        for (int tau = 1; tau <= max_tau; ++tau) {
            double e_tau = cs[static_cast<size_t>(half + tau)] - cs[static_cast<size_t>(tau)];
            double r = static_cast<double>(fft_ws->r_out[tau]) * inv_nfft;
            double val = e0 + e_tau - 2.0 * r;
            d[static_cast<size_t>(tau)] = static_cast<float>(val > 0.0 ? val : 0.0);
        }
    } else {
        for (int tau = 1; tau <= max_tau; ++tau) {
            float sum = 0.0f;
            for (int j = 0; j < half; ++j) {
                float diff = frame[j] - frame[j + tau];
                sum += diff * diff;
            }
            d[static_cast<size_t>(tau)] = sum;
        }
    }

    std::vector<float> cmndf(max_tau + 1, 1.0f);
    float running = 0.0f;
    for (int tau = 1; tau <= max_tau; ++tau) {
        running += d[tau];
        cmndf[tau] = (running > 1e-12f) ? (d[tau] * static_cast<float>(tau) / running) : 1.0f;
    }

    // Collect all local CMNDF troughs and integrate exact Beta(2,18) threshold probability mass
    struct RawCand { float midi; float prob; float val; };
    RawCand raw[16];
    int n_raw = 0;
    float running_min = 1.0f;
    float global_min = 1.0f;
    int global_min_tau = -1;

    for (int tau = min_tau; tau <= max_tau; ++tau) {
        float v = cmndf[tau];
        if (v < global_min) {
            global_min = v;
            global_min_tau = tau;
        }
        bool is_trough = (tau > min_tau && tau < max_tau &&
                          v <= cmndf[tau - 1] && v < cmndf[tau + 1]) ||
                         (tau == min_tau && v < cmndf[tau + 1]) ||
                         (tau == max_tau && v < cmndf[tau - 1]);
        if (!is_trough || v >= 0.65f) continue;

        float mass = 0.0f;
        if (v < running_min) {
            mass = pyin_beta2_18_cdf(running_min) - pyin_beta2_18_cdf(v);
            running_min = v;
        }
        // Small secondary mass for genuine lower-period harmonic troughs so Viterbi can rescue octave flips
        if (mass < 1e-4f && v < 0.28f) {
            mass = 0.015f * (0.28f - v) / 0.28f;
        }
        if (mass <= 1e-5f) continue;

        float refined_tau = static_cast<float>(tau);
        if (tau > min_tau && tau < max_tau) {
            float s0 = cmndf[tau - 1], s1 = cmndf[tau], s2 = cmndf[tau + 1];
            float denom = 2.0f * (2.0f * s1 - s2 - s0);
            if (std::abs(denom) > 1e-9f) {
                float delta = (s2 - s0) / denom;
                if (std::abs(delta) < 1.0f) refined_tau += delta;
            }
        }
        float midi = hz_to_midi(sr / refined_tau);
        if (n_raw < 16) {
            raw[n_raw++] = {midi, mass, v};
        }
    }

    // Mauch & Dixon absolute-minimum prior p_a = 0.01 when global minimum is periodic
    if (global_min_tau >= min_tau && global_min < 0.42f) {
        float refined_tau = static_cast<float>(global_min_tau);
        if (global_min_tau > min_tau && global_min_tau < max_tau) {
            float s0 = cmndf[global_min_tau - 1], s1 = cmndf[global_min_tau], s2 = cmndf[global_min_tau + 1];
            float denom = 2.0f * (2.0f * s1 - s2 - s0);
            if (std::abs(denom) > 1e-9f) {
                float delta = (s2 - s0) / denom;
                if (std::abs(delta) < 1.0f) refined_tau += delta;
            }
        }
        float gm_midi = hz_to_midi(sr / refined_tau);
        bool merged = false;
        for (int i = 0; i < n_raw; ++i) {
            if (std::abs(raw[i].midi - gm_midi) < 0.35f) {
                raw[i].prob += 0.01f;
                merged = true;
                break;
            }
        }
        if (!merged && n_raw < 16) {
            raw[n_raw++] = {gm_midi, 0.01f, global_min};
        }
    }

    out_conf = std::clamp(1.0f - global_min, 0.0f, 1.0f);
    if (n_raw == 0) return;

    // Sort candidates descending by probability and retain top MAX_CANDS
    for (int i = 0; i < n_raw; ++i) {
        for (int j = i + 1; j < n_raw; ++j) {
            if (raw[j].prob > raw[i].prob) std::swap(raw[i], raw[j]);
        }
    }
    int keep = std::min(n_raw, PyinFrameCands::MAX_CANDS);
    float sum_p = 0.0f;
    for (int i = 0; i < keep; ++i) {
        out_cands.midi[i] = raw[i].midi;
        out_cands.prob[i] = raw[i].prob;
        sum_p += raw[i].prob;
    }
    out_cands.count = keep;
    if (sum_p > 0.99f) {
        float sc = 0.99f / sum_p;
        for (int i = 0; i < keep; ++i) out_cands.prob[i] *= sc;
        sum_p = 0.99f;
    }
    out_cands.unvoiced_prob = std::clamp(1.0f - sum_p, 0.01f, 1.0f);
}

// pYIN Stage 2 (Mauch & Dixon, ICASSP 2014):
// Log-domain Viterbi HMM decoding over sparse multi-candidate pitch lattice.
void pyin_viterbi_decode(const std::vector<PyinFrameCands>& cands, std::vector<float>& out_midi) {
    const int F = static_cast<int>(cands.size());
    out_midi.assign(static_cast<size_t>(F), 0.0f);
    if (F <= 0) return;

    constexpr int S = PyinFrameCands::MAX_CANDS + 1; // 0..5 = voiced candidates, 6 = unvoiced
    constexpr int UNV = PyinFrameCands::MAX_CANDS;
    constexpr float NEG_INF = -1e20f;
    const float LP_VV = std::log(0.985f);
    const float LP_UU = std::log(0.980f);
    const float LP_VU = std::log(0.015f);
    const float LP_UV = std::log(0.020f);

    std::vector<std::array<int, S>> backptr(static_cast<size_t>(F));
    std::array<float, S> dp_prev{}, dp_curr{};
    dp_prev.fill(NEG_INF);

    // Frame 0 initialization
    for (int k = 0; k < cands[0].count; ++k) {
        dp_prev[k] = std::log(std::max(1e-6f, 0.5f * cands[0].prob[k]));
    }
    dp_prev[UNV] = std::log(std::max(1e-6f, 0.5f * cands[0].unvoiced_prob));

    for (int f = 1; f < F; ++f) {
        dp_curr.fill(NEG_INF);
        backptr[f].fill(UNV);
        const auto& pc = cands[f - 1];
        const auto& cc = cands[f];

        // Transitions into voiced candidates k = 0..cc.count-1
        for (int k = 0; k < cc.count; ++k) {
            float obs = std::log(std::max(1e-6f, 0.5f * cc.prob[k]));
            float best = dp_prev[UNV] + LP_UV;
            int best_p = UNV;
            float mc = cc.midi[k];
            for (int p = 0; p < pc.count; ++p) {
                if (dp_prev[p] <= NEG_INF * 0.5f) continue;
                float dm = std::abs(mc - pc.midi[p]);
                // Smooth melodic continuity prior: glides pass freely, octave leaps incur heavy penalty
                float pen = (dm <= 3.0f) ? (0.55f * dm) : (1.65f + 1.35f * (dm - 3.0f));
                if (dm >= 10.5f && dm <= 13.5f) pen += 3.5f;
                float sc = dp_prev[p] + LP_VV - pen;
                if (sc > best) {
                    best = sc;
                    best_p = p;
                }
            }
            dp_curr[k] = best + obs;
            backptr[f][k] = best_p;
        }

        // Transitions into unvoiced state
        {
            float obs = std::log(std::max(1e-6f, 0.5f * cc.unvoiced_prob));
            float best = dp_prev[UNV] + LP_UU;
            int best_p = UNV;
            for (int p = 0; p < pc.count; ++p) {
                if (dp_prev[p] <= NEG_INF * 0.5f) continue;
                float sc = dp_prev[p] + LP_VU;
                if (sc > best) {
                    best = sc;
                    best_p = p;
                }
            }
            dp_curr[UNV] = best + obs;
            backptr[f][UNV] = best_p;
        }

        // Subtract max to prevent any floating-point drift over very long recordings
        float mx = dp_curr[UNV];
        for (int k = 0; k < cc.count; ++k) mx = std::max(mx, dp_curr[k]);
        for (int s = 0; s < S; ++s) {
            if (dp_curr[s] > NEG_INF * 0.5f) dp_curr[s] -= mx;
        }
        dp_prev = dp_curr;
    }

    // Backtrack globally optimal pitch track
    int st = UNV;
    float best_end = dp_prev[UNV];
    for (int k = 0; k < cands[F - 1].count; ++k) {
        if (dp_prev[k] > best_end) {
            best_end = dp_prev[k];
            st = k;
        }
    }
    for (int f = F - 1; f >= 0; --f) {
        out_midi[f] = (st < cands[f].count) ? cands[f].midi[st] : 0.0f;
        if (f > 0) st = backptr[f][st];
    }
}

// Compute phrase-segmented active regions so DTW runs cleanly per vocal phrase without dead-air drift
struct PhraseSpan {
    int start_frame = 0;
    int end_frame = 0; // exclusive
};

std::vector<PhraseSpan> detect_active_phrases(const Take& guide, int pad_frames = 30, int min_gap_frames = 70) {
    std::vector<PhraseSpan> spans;
    const int n = guide.num_frames;
    if (n <= 0) return spans;

    int i = 0;
    while (i < n) {
        while (i < n && guide.zones[i] == ZONE_SILENCE) ++i;
        if (i >= n) break;
        int s = i;
        int last_active = i;
        while (i < n) {
            if (guide.zones[i] != ZONE_SILENCE) {
                last_active = i;
            } else if (i - last_active >= min_gap_frames) {
                break;
            }
            ++i;
        }
        int e = std::min(n, last_active + 1);
        if (e - s >= 8) {
            int ps = std::max(0, s - pad_frames);
            int pe = std::min(n, e + pad_frames);
            if (!spans.empty() && ps <= spans.back().end_frame) {
                spans.back().end_frame = std::max(spans.back().end_frame, pe);
            } else {
                spans.push_back({ps, pe});
            }
        }
    }
    return spans;
}

// Phase 2: Polyphonic Guitar/Chord Pick-Protected RubberBand 4 Finer (R3) Stretcher & Pitch Shifter!
// Uses OptionProcessOffline (zero real-time buffer lag, 100% sample-accurate length,
// laminar phase locking across polyphonic harmonics so guitar chords NEVER warble!).
std::vector<float> stretch_poly_chord_rubberband(
    const float* in_ptr,
    int in_len,
    int out_len,
    float pitch_shift_st
) {
    if (out_len <= 0) return {};
    if (in_len <= 0) return std::vector<float>(static_cast<size_t>(out_len), 0.0f);
    if (std::abs(in_len - out_len) <= 4 && std::abs(pitch_shift_st) < 0.02f) {
        std::vector<float> cp(static_cast<size_t>(out_len), 0.0f);
        int n = std::min(in_len, out_len);
        std::memcpy(cp.data(), in_ptr, static_cast<size_t>(n) * sizeof(float));
        return cp;
    }

    double time_ratio = std::clamp(static_cast<double>(out_len) / static_cast<double>(in_len), 0.55, 1.85);
    double pitch_scale = std::pow(2.0, static_cast<double>(std::clamp(pitch_shift_st, -12.0f, 12.0f)) / 12.0);

    using RB = RubberBand::RubberBandStretcher;
    RB::Options opts = RB::OptionProcessOffline
                     | RB::OptionEngineFiner
                     | RB::OptionPhaseLaminar
                     | RB::OptionTransientsCrisp
                     | RB::OptionPitchHighQuality;

    const int block_sz = 2048;
    RB stretcher(SAMPLE_RATE, 1, opts, time_ratio, pitch_scale);
    stretcher.setMaxProcessSize(block_sz);
    stretcher.setExpectedInputDuration(static_cast<size_t>(in_len));

    // Study pass in 2048-sample chunks (zero internal buffer resize warnings!)
    for (int pos = 0; pos < in_len; pos += block_sz) {
        int n = std::min(block_sz, in_len - pos);
        const float* ch_in[1] = {in_ptr + pos};
        stretcher.study(ch_in, static_cast<size_t>(n), pos + n >= in_len);
    }

    const size_t start_delay = stretcher.getStartDelay();
    std::vector<float> raw_out;
    raw_out.reserve(static_cast<size_t>(out_len) + start_delay + 4096);
    std::vector<float> tmp(4096);
    float* ch_out[1] = {tmp.data()};

    auto drain = [&]() {
        while (true) {
            int av = stretcher.available();
            if (av <= 0) break;
            size_t got = stretcher.retrieve(ch_out, static_cast<size_t>(std::min(av, 4096)));
            if (got == 0) break;
            raw_out.insert(raw_out.end(), tmp.begin(), tmp.begin() + static_cast<ptrdiff_t>(got));
        }
    };

    for (int pos = 0; pos < in_len; pos += block_sz) {
        int n = std::min(block_sz, in_len - pos);
        const float* ch_in[1] = {in_ptr + pos};
        stretcher.process(ch_in, static_cast<size_t>(n), pos + n >= in_len);
        drain();
    }
    drain();

    // Strip exact RubberBand R3 start_delay so timing lands sample-accurately!
    std::vector<float> out(static_cast<size_t>(out_len), 0.0f);
    size_t skip = std::min(start_delay, raw_out.size());
    size_t avail = raw_out.size() - skip;
    size_t copy_n = std::min(avail, static_cast<size_t>(out_len));
    if (copy_n > 0) {
        std::memcpy(out.data(), raw_out.data() + skip, copy_n * sizeof(float));
    }
    return out;
}

// Zero-Latency Phase-Locked WSOLA (Verhelst & Roelands) driven directly by `dtw_map_src`!
// 50% Periodic-Hann COLA guarantees EXACT 1.0000 unity reconstruction at 1:1 speed,
// 0.00 ms timing offset, 100% formant preservation, and zero phase-cancellation beating
// across Chest Lead, Falsetto, Breathy Vocals, and Bass!
void synthesize_wsola_warped(
    const float* src,
    int src_len,
    const std::vector<float>& dtw_map_src, // indexed by dst frame -> continuous src frame
    int dst_s0,
    int dst_s1,
    bool is_bass,
    std::vector<float>& dst_out
) {
    const int out_len = dst_s1 - dst_s0;
    dst_out.assign(static_cast<size_t>(std::max(0, out_len)), 0.0f);
    if (out_len <= 0 || src_len < 64 || dtw_map_src.empty()) return;

    const int M = static_cast<int>(dtw_map_src.size());
    constexpr int HALF_FFT = FFT_SIZE / 2;

    auto map_dst_to_src_samp = [&](float dst_samp) -> float {
        float f_pos = (dst_samp - static_cast<float>(HALF_FFT)) / static_cast<float>(HOP_SAMPLES);
        if (f_pos <= 0.0f) return std::clamp(dtw_map_src[0] * HOP_SAMPLES + HALF_FFT, 0.0f, static_cast<float>(src_len - 1));
        int f0 = static_cast<int>(std::floor(f_pos));
        if (f0 >= M - 1) return std::clamp(dtw_map_src[static_cast<size_t>(M - 1)] * HOP_SAMPLES + HALF_FFT, 0.0f, static_cast<float>(src_len - 1));
        float frac = f_pos - static_cast<float>(f0);
        float sf = dtw_map_src[static_cast<size_t>(f0)] * (1.0f - frac) + dtw_map_src[static_cast<size_t>(f0 + 1)] * frac;
        return std::clamp(sf * HOP_SAMPLES + HALF_FFT, 0.0f, static_cast<float>(src_len - 1));
    };

    // 50% overlap Periodic Hann window: win[k] + win[k + H] == 1.0 identically!
    const int H = is_bass ? 640 : 480;   // 13.3 ms bass / 10.0 ms vocal hop
    const int W = 2 * H;                 // 26.7 ms bass / 20.0 ms vocal window
    const int R = is_bass ? 480 : 260;   // Search tolerance covers full fundamental cycle

    std::vector<float> win(static_cast<size_t>(W));
    for (int k = 0; k < W; ++k) {
        win[static_cast<size_t>(k)] = 0.5f * (1.0f - std::cos(2.0f * PI_F * static_cast<float>(k) / static_cast<float>(W)));
    }

    std::vector<float> norm(static_cast<size_t>(out_len), 0.0f);

    // Place grain centers at dst_pos = 0, H, 2H, ... (with center of window at dst_pos + H)
    int prev_src = static_cast<int>(std::round(map_dst_to_src_samp(static_cast<float>(dst_s0)))) - H;
    bool first_grain = true;

    for (int out_pos = -H; out_pos < out_len; out_pos += H) {
        // Window covers [out_pos .. out_pos + W), centered at out_pos + H
        float dst_center = static_cast<float>(dst_s0 + out_pos + H);
        int target_src = static_cast<int>(std::round(map_dst_to_src_samp(dst_center))) - H;

        int chosen_src = target_src;
        if (!first_grain) {
            int natural_src = prev_src + H;
            // If natural continuation is already within 2 samples of target, keep exact 1:1 phase lock!
            if (std::abs(natural_src - target_src) <= 2) {
                chosen_src = natural_src;
            } else {
                // WSOLA phase search: find delta in [-R .. +R] maximizing overlap waveform similarity
                // against the natural continuation [natural_src .. natural_src + H)
                int lo = std::max(-R, -target_src);
                int hi = std::min(R, (src_len - W) - target_src);
                if (lo <= hi && natural_src >= 0 && natural_src + H <= src_len) {
                    double best_sc = -1e18;
                    int best_d = 0;
                    // Coarse step 2 then fine +/-2 refinement (2x faster, exact peak!)
                    auto eval_d = [&](int d) -> double {
                        int cand = target_src + d;
                        double dot = 0.0, na = 1e-12, nb = 1e-12;
                        for (int k = 0; k < H; k += 2) {
                            double a = src[natural_src + k];
                            double b = src[cand + k];
                            dot += a * b;
                            na += a * a;
                            nb += b * b;
                        }
                        // Slight penalty for large deviation from exact target timestamp so timing stays razor-tight!
                        double corr = dot / std::sqrt(na * nb);
                        return corr - 0.00015 * static_cast<double>(std::abs(d));
                    };
                    for (int d = lo; d <= hi; d += 2) {
                        double sc = eval_d(d);
                        if (sc > best_sc) { best_sc = sc; best_d = d; }
                    }
                    for (int d = std::max(lo, best_d - 2); d <= std::min(hi, best_d + 2); ++d) {
                        double sc = eval_d(d);
                        if (sc > best_sc) { best_sc = sc; best_d = d; }
                    }
                    chosen_src = target_src + best_d;
                }
            }
        }
        chosen_src = std::clamp(chosen_src, 0, std::max(0, src_len - 1));
        prev_src = chosen_src;
        first_grain = false;

        for (int k = 0; k < W; ++k) {
            int oi = out_pos + k;
            if (oi < 0 || oi >= out_len) continue;
            int si = chosen_src + k;
            float s = (si >= 0 && si < src_len) ? src[si] : 0.0f;
            float w = win[static_cast<size_t>(k)];
            dst_out[static_cast<size_t>(oi)] += s * w;
            norm[static_cast<size_t>(oi)] += w;
        }
    }

    for (int i = 0; i < out_len; ++i) {
        if (norm[static_cast<size_t>(i)] > 0.05f) {
            dst_out[static_cast<size_t>(i)] /= norm[static_cast<size_t>(i)];
        }
    }
}

// Formant-preserving TD-PSOLA monophonic vocal pitch & formant resynthesizer
// Operates cleanly on a voiced region with frame-by-frame source F0 and target F0.
void apply_td_psola_region(
    const float* src,
    int region_len,
    const std::vector<float>& src_midi_frames,
    const std::vector<float>& dst_midi_frames,
    int frame_offset,
    float formant_shift_st,
    std::vector<float>& dst_out
) {
    dst_out.assign(static_cast<size_t>(region_len), 0.0f);
    if (region_len < 64) {
        std::memcpy(dst_out.data(), src, static_cast<size_t>(region_len) * sizeof(float));
        return;
    }

    auto get_src_period = [&](int s_idx) -> float {
        int f = frame_offset + s_idx / HOP_SAMPLES;
        f = std::clamp(f, 0, static_cast<int>(src_midi_frames.size()) - 1);
        float m = src_midi_frames[f];
        if (m <= 24.0f) return 240.0f;
        float hz = std::clamp(midi_to_hz(m), 70.0f, 950.0f);
        return static_cast<float>(SAMPLE_RATE) / hz;
    };

    auto get_dst_period = [&](int s_idx) -> float {
        int f = frame_offset + s_idx / HOP_SAMPLES;
        f = std::clamp(f, 0, static_cast<int>(dst_midi_frames.size()) - 1);
        float m = dst_midi_frames[f];
        if (m <= 24.0f) return get_src_period(s_idx);
        float hz = std::clamp(midi_to_hz(m), 65.0f, 1100.0f);
        return static_cast<float>(SAMPLE_RATE) / hz;
    };

    // 1. Zero-Frequency Filtering (ZFF) Glottal Closure Instant (GCI) epoch detection
    //    (Murty & Yegnanarayana, IEEE TASLP 2008) — locks pitch marks directly to vocal-fold
    //    excitation instants so vowel/formant changes never cause phase jumps or metallic grain!
    double sum_T = 0.0;
    int cnt_T = 0;
    for (int s = 0; s < region_len; s += HOP_SAMPLES) {
        sum_T += static_cast<double>(get_src_period(s));
        ++cnt_T;
    }
    const float mean_T = (cnt_T > 0) ? static_cast<float>(sum_T / static_cast<double>(cnt_T)) : 220.0f;

    std::vector<double> zff(static_cast<size_t>(region_len), 0.0);
    {
        // Pre-differencing + cascaded leaky zero-frequency resonators (r = 0.992)
        constexpr double r = 0.992;
        double y1 = 0.0, y2 = 0.0;
        for (int i = 0; i < region_len; ++i) {
            double x = static_cast<double>(src[i]) - (i > 0 ? static_cast<double>(src[i - 1]) : 0.0);
            y1 = r * y1 + x;
            y2 = r * y2 + y1;
            zff[static_cast<size_t>(i)] = y2;
        }
        // Two-pass O(N) prefix-sum local mean subtraction over window ~1.3 * T0
        int half_w = std::clamp(static_cast<int>(std::round(mean_T * 0.65f)), 20, 450);
        std::vector<double> pref(static_cast<size_t>(region_len) + 1, 0.0);
        for (int pass = 0; pass < 2; ++pass) {
            pref[0] = 0.0;
            for (int i = 0; i < region_len; ++i) {
                pref[static_cast<size_t>(i) + 1] = pref[static_cast<size_t>(i)] + zff[static_cast<size_t>(i)];
            }
            for (int i = 0; i < region_len; ++i) {
                int lo = std::max(0, i - half_w);
                int hi = std::min(region_len - 1, i + half_w);
                double lmean = (pref[static_cast<size_t>(hi) + 1] - pref[static_cast<size_t>(lo)]) /
                               static_cast<double>(hi - lo + 1);
                zff[static_cast<size_t>(i)] -= lmean;
            }
        }
    }

    // Auto-detect vocal polarity (positive-going vs negative-going ZFF crossings)
    std::vector<std::pair<int, float>> pos_gci, neg_gci;
    pos_gci.reserve(static_cast<size_t>(region_len / 100) + 16);
    neg_gci.reserve(static_cast<size_t>(region_len / 100) + 16);
    double pos_exc = 0.0, neg_exc = 0.0;
    for (int i = 1; i < region_len - 1; ++i) {
        double a = zff[static_cast<size_t>(i - 1)];
        double b = zff[static_cast<size_t>(i)];
        float slope = static_cast<float>(std::abs(b - a));
        float loc_e = src[i] * src[i] + src[i + 1] * src[i + 1];
        if (a <= 0.0 && b > 0.0) {
            pos_gci.emplace_back(i, slope);
            pos_exc += static_cast<double>(loc_e) * static_cast<double>(slope);
        } else if (a >= 0.0 && b < 0.0) {
            neg_gci.emplace_back(i, slope);
            neg_exc += static_cast<double>(loc_e) * static_cast<double>(slope);
        }
    }
    const auto& gcis = (neg_exc > pos_exc * 1.08 && !neg_gci.empty()) ? neg_gci : pos_gci;

    std::vector<int> marks;
    marks.reserve(static_cast<size_t>(region_len / 120) + 16);
    int cur = 0;
    {
        float p0 = get_src_period(0);
        int search_end = std::min(region_len - 1, static_cast<int>(p0));
        int best_i = -1;
        float best_s = -1.0f;
        for (const auto& g : gcis) {
            if (g.first > search_end) break;
            if (g.second > best_s) { best_s = g.second; best_i = g.first; }
        }
        if (best_i < 0) {
            best_i = 0;
            float best_v = -1e9f;
            for (int i = 0; i <= search_end; ++i) {
                if (src[i] > best_v) { best_v = src[i]; best_i = i; }
            }
        }
        cur = best_i;
        marks.push_back(cur);
    }

    size_t gci_cursor = 0;
    while (cur < region_len - 32) {
        float T = get_src_period(cur);
        int lo = cur + std::max(24, static_cast<int>(T * 0.72f));
        int hi = cur + std::min(region_len - 1 - cur, static_cast<int>(T * 1.28f));
        if (lo >= region_len - 1 || lo >= hi) break;

        while (gci_cursor < gcis.size() && gcis[gci_cursor].first < lo) ++gci_cursor;
        int best_i = -1;
        float best_score = -1e9f;
        for (size_t k = gci_cursor; k < gcis.size() && gcis[k].first <= hi; ++k) {
            float dist = std::abs(static_cast<float>(gcis[k].first - cur) - T) / std::max(T, 1.0f);
            float sc = gcis[k].second * (1.0f - 0.55f * dist);
            if (sc > best_score) {
                best_score = sc;
                best_i = gcis[k].first;
            }
        }
        if (best_i < 0) {
            best_i = lo;
            float best_v = -1e9f;
            for (int i = lo; i <= hi; ++i) {
                float dist = std::abs(static_cast<float>(i - cur) - T) / std::max(T, 1.0f);
                float score = src[i] * (1.0f - 0.18f * dist);
                if (score > best_v) { best_v = score; best_i = i; }
            }
        }
        cur = best_i;
        marks.push_back(cur);
    }

    if (marks.size() < 3) {
        std::memcpy(dst_out.data(), src, static_cast<size_t>(region_len) * sizeof(float));
        return;
    }

    // 2. Fractional-sample Overlap-Add synthesis at target pitch marks!
    //    Using exact continuous `syn_pos` (instead of integer rounding) eliminates period quantization
    //    jitter on high notes (>450 Hz) and +Octave harmonies while keeping formants crystal-clear.
    const float formant_ratio = std::pow(2.0f, std::clamp(formant_shift_st, -12.0f, 12.0f) / 12.0f);
    std::vector<float> norm(static_cast<size_t>(region_len), 0.0f);

    float syn_pos = static_cast<float>(marks[0]);
    size_t m_idx = 0;
    while (syn_pos < static_cast<float>(region_len - 1)) {
        while (m_idx + 1 < marks.size() &&
               std::abs(static_cast<float>(marks[m_idx + 1]) - syn_pos) <
               std::abs(static_cast<float>(marks[m_idx]) - syn_pos)) {
            ++m_idx;
        }
        int ana_center = marks[m_idx];
        float T_src = get_src_period(ana_center);
        float T_dst = get_dst_period(static_cast<int>(syn_pos));

        int half_w = std::max(28, static_cast<int>(std::round(T_src)));
        float out_half_f = std::max(28.0f, std::max(static_cast<float>(half_w) / formant_ratio, T_dst * 0.90f));
        int oi_lo = std::max(0, static_cast<int>(std::ceil(syn_pos - out_half_f)));
        int oi_hi = std::min(region_len - 1, static_cast<int>(std::floor(syn_pos + out_half_f)));

        for (int oi = oi_lo; oi <= oi_hi; ++oi) {
            float dx = static_cast<float>(oi) - syn_pos;
            float u = dx / out_half_f; // -1..+1
            float w = 0.5f * (1.0f + std::cos(PI_F * u));
            float src_f = static_cast<float>(ana_center) + dx * formant_ratio;
            float sample = cubic_sample(src, region_len, src_f);
            dst_out[oi] += sample * w;
            norm[oi] += w;
        }

        syn_pos += std::max(32.0f, T_dst);
    }

    // Normalize overlap-add envelope so amplitude stays 100% transparent
    for (int i = 0; i < region_len; ++i) {
        if (norm[i] > 0.08f) {
            dst_out[i] /= norm[i];
        } else {
            dst_out[i] = src[i];
        }
    }
}

// Fill silence/gap smoothly using deterministic pink-ish room tone matched to take's natural noise floor
void add_room_tone(std::vector<float>& buf, int start, int end, float rms_floor, uint32_t seed) {
    if (rms_floor <= 1e-7f || end <= start) return;
    uint32_t rng = seed ? seed : 0x13579BDFu;
    float lp = 0.0f;
    int len = end - start;
    int fade = std::min(len / 2, 480); // 10ms smooth fade
    for (int i = 0; i < len; ++i) {
        rng = rng * 1664525u + 1013904223u;
        float white = (static_cast<float>(rng >> 8) / 8388608.0f) - 1.0f;
        lp = 0.88f * lp + 0.12f * white;
        float env = 1.0f;
        if (fade > 0 && i < fade) env = 0.5f * (1.0f - std::cos(PI_F * i / static_cast<float>(fade)));
        if (fade > 0 && i >= len - fade) env = 0.5f * (1.0f - std::cos(PI_F * (len - 1 - i) / static_cast<float>(fade)));
        buf[start + i] += lp * rms_floor * 1.4f * env;
    }
}

} // namespace

bool load_audio_file_mono_48k(const std::string& path, std::vector<float>& out_mono, std::string* err) {
    SF_INFO info{};
    SNDFILE* sf = sf_open(path.c_str(), SFM_READ, &info);
    if (!sf) {
        if (err) *err = std::string("sf_open failed: ") + sf_strerror(nullptr);
        return false;
    }
    if (info.frames <= 0 || info.channels <= 0) {
        sf_close(sf);
        if (err) *err = "Empty audio file";
        return false;
    }

    std::vector<float> interleaved(static_cast<size_t>(info.frames) * static_cast<size_t>(info.channels));
    sf_count_t read_n = sf_readf_float(sf, interleaved.data(), info.frames);
    sf_close(sf);

    std::vector<float> mono(static_cast<size_t>(read_n), 0.0f);
    if (info.channels == 1) {
        std::memcpy(mono.data(), interleaved.data(), static_cast<size_t>(read_n) * sizeof(float));
    } else {
        float inv_ch = 1.0f / static_cast<float>(info.channels);
        for (sf_count_t i = 0; i < read_n; ++i) {
            float s = 0.0f;
            for (int c = 0; c < info.channels; ++c) s += interleaved[i * info.channels + c];
            mono[i] = s * inv_ch;
        }
    }

    if (info.samplerate == SAMPLE_RATE) {
        out_mono = std::move(mono);
        return true;
    }

    // High-quality libsamplerate conversion to 48 kHz
    double ratio = static_cast<double>(SAMPLE_RATE) / static_cast<double>(info.samplerate);
    long out_frames = static_cast<long>(std::ceil(mono.size() * ratio)) + 64;
    out_mono.assign(static_cast<size_t>(out_frames), 0.0f);
    SRC_DATA data{};
    data.data_in = mono.data();
    data.input_frames = static_cast<long>(mono.size());
    data.data_out = out_mono.data();
    data.output_frames = out_frames;
    data.src_ratio = ratio;
    int rc = src_simple(&data, SRC_SINC_BEST_QUALITY, 1);
    if (rc != 0) {
        if (err) *err = std::string("libsamplerate error: ") + src_strerror(rc);
        return false;
    }
    out_mono.resize(static_cast<size_t>(data.output_frames_gen));
    return true;
}

bool save_wav_24bit_48k(const std::string& path, const std::vector<float>& mono, std::string* err) {
    SF_INFO info{};
    info.samplerate = SAMPLE_RATE;
    info.channels = 1;
    info.format = SF_FORMAT_WAV | SF_FORMAT_PCM_24;
    SNDFILE* sf = sf_open(path.c_str(), SFM_WRITE, &info);
    if (!sf) {
        if (err) *err = std::string("sf_open write failed: ") + sf_strerror(nullptr);
        return false;
    }
    std::vector<float> clamped(mono.size());
    for (size_t i = 0; i < mono.size(); ++i) {
        float v = std::isfinite(mono[i]) ? mono[i] : 0.0f;
        clamped[i] = std::clamp(v, -0.9999f, 0.9999f);
    }
    sf_count_t written = sf_writef_float(sf, clamped.data(), static_cast<sf_count_t>(clamped.size()));
    sf_close(sf);
    if (written != static_cast<sf_count_t>(clamped.size())) {
        if (err) *err = "Short WAV write";
        return false;
    }
    return true;
}

bool load_audio_file_stereo_48k(const std::string& path, std::vector<float>& out_l, std::vector<float>& out_r, std::string* err) {
    SF_INFO info{};
    SNDFILE* sf = sf_open(path.c_str(), SFM_READ, &info);
    if (!sf) {
        if (err) *err = std::string("sf_open failed: ") + sf_strerror(nullptr);
        return false;
    }
    if (info.frames <= 0 || info.channels <= 0) {
        sf_close(sf);
        if (err) *err = "Empty audio file";
        return false;
    }

    std::vector<float> interleaved(static_cast<size_t>(info.frames) * static_cast<size_t>(info.channels));
    sf_count_t read_n = sf_readf_float(sf, interleaved.data(), info.frames);
    sf_close(sf);

    std::vector<float> raw_l(static_cast<size_t>(read_n), 0.0f);
    std::vector<float> raw_r(static_cast<size_t>(read_n), 0.0f);
    if (info.channels == 1) {
        std::memcpy(raw_l.data(), interleaved.data(), static_cast<size_t>(read_n) * sizeof(float));
        raw_r = raw_l;
    } else if (info.channels == 2) {
        for (sf_count_t i = 0; i < read_n; ++i) {
            raw_l[static_cast<size_t>(i)] = interleaved[static_cast<size_t>(i) * 2 + 0];
            raw_r[static_cast<size_t>(i)] = interleaved[static_cast<size_t>(i) * 2 + 1];
        }
    } else {
        float inv_ch = 1.0f / static_cast<float>(info.channels);
        for (sf_count_t i = 0; i < read_n; ++i) {
            float l = interleaved[static_cast<size_t>(i) * static_cast<size_t>(info.channels) + 0];
            float r = interleaved[static_cast<size_t>(i) * static_cast<size_t>(info.channels) + 1];
            float s = 0.0f;
            for (int c = 2; c < info.channels; ++c) s += interleaved[static_cast<size_t>(i) * static_cast<size_t>(info.channels) + c];
            raw_l[static_cast<size_t>(i)] = l + s * inv_ch;
            raw_r[static_cast<size_t>(i)] = r + s * inv_ch;
        }
    }

    if (info.samplerate == SAMPLE_RATE) {
        out_l = std::move(raw_l);
        out_r = std::move(raw_r);
        return true;
    }

    double ratio = static_cast<double>(SAMPLE_RATE) / static_cast<double>(info.samplerate);
    auto resample_ch = [&](const std::vector<float>& in, std::vector<float>& out) -> bool {
        long out_frames = static_cast<long>(std::ceil(in.size() * ratio)) + 64;
        out.assign(static_cast<size_t>(out_frames), 0.0f);
        SRC_DATA data{};
        data.data_in = in.data();
        data.input_frames = static_cast<long>(in.size());
        data.data_out = out.data();
        data.output_frames = out_frames;
        data.src_ratio = ratio;
        int rc = src_simple(&data, SRC_SINC_BEST_QUALITY, 1);
        if (rc != 0) {
            if (err) *err = std::string("libsamplerate error: ") + src_strerror(rc);
            return false;
        }
        out.resize(static_cast<size_t>(data.output_frames_gen));
        return true;
    };
    if (!resample_ch(raw_l, out_l) || !resample_ch(raw_r, out_r)) return false;
    size_t n = std::min(out_l.size(), out_r.size());
    out_l.resize(n);
    out_r.resize(n);
    return true;
}

bool load_backing_track_stereo(Session& session, const std::string& path,
                               double start_beat, float gain_db,
                               bool override_mix, std::string* err) {
    std::vector<float> bl, br;
    if (!load_audio_file_stereo_48k(path, bl, br, err)) {
        return false;
    }
    const size_t n = std::min(bl.size(), br.size());
    bl.resize(n);
    br.resize(n);
    std::vector<float> mono(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        mono[i] = 0.5f * (bl[i] + br[i]);
    }
    session.backing_path = path;
    session.backing_hash_16 = compute_audio_sha256_16(mono);
    session.backing_l = std::move(bl);
    session.backing_r = std::move(br);
    session.backing_audio = std::move(mono);
    if (override_mix) {
        session.backing_start_beat = start_beat;
        session.backing_gain_db = std::clamp(gain_db, -36.0f, 12.0f);
    }
    session.backing_muted = false;
    return true;
}

bool load_backing_track(Session& session, const std::string& path, std::string* err) {
    return load_backing_track_stereo(session, path, session.backing_start_beat, session.backing_gain_db, false, err);
}

TrackMode infer_track_mode(const std::string& name) {
    std::string low = name;
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low.find("bass") != std::string::npos) return TrackMode::BassMono;
    if (low.find("guitar") != std::string::npos || low.find("gtr") != std::string::npos ||
        low.find("chord") != std::string::npos || low.find("piano") != std::string::npos ||
        low.find("keys") != std::string::npos || low.find("strum") != std::string::npos) {
        return TrackMode::GuitarPoly;
    }
    return TrackMode::VocalMono;
}

std::mutex& dsp_fftw_mutex() {
    return g_fftw_plan_mutex;
}

TrackMode auto_detect_track_mode(const std::vector<float>& mono_48k, const std::string& name_hint) {
    if (mono_48k.size() < static_cast<size_t>(FFT_SIZE * 4)) {
        return infer_track_mode(name_hint);
    }
    PolyNeuralEvidence bp_ev;
    const PolyNeuralEvidence* bp_ptr = run_basic_pitch_evidence(mono_48k, bp_ev) ? &bp_ev : nullptr;

    int max_samps = std::min<int>(static_cast<int>(mono_48k.size()), SAMPLE_RATE * 6);
    constexpr int kBassWin = 2560; // Allows pYIN tracking down to 38 Hz for low bass auto-detection!
    int n_frames = std::max(0, 1 + (max_samps - kBassWin) / (HOP_SAMPLES * 2));
    std::vector<PyinFrameCands> cands(static_cast<size_t>(n_frames));
    std::vector<float> conf(static_cast<size_t>(n_frames), 0.0f);
    std::vector<float> rms_db(static_cast<size_t>(n_frames), -90.0f);
    PyinFftWorkspace bass_ws(kBassWin);
    for (int f = 0; f < n_frames; ++f) {
        const float* seg = mono_48k.data() + static_cast<size_t>(f) * (HOP_SAMPLES * 2);
        float sq = 0.0f;
        for (int i = 0; i < FFT_SIZE; ++i) sq += seg[i] * seg[i];
        float rms = std::sqrt(sq / static_cast<float>(FFT_SIZE));
        rms_db[static_cast<size_t>(f)] = lin_to_db(rms);
        if (rms > 0.002f) {
            extract_pyin_candidates(seg, kBassWin, static_cast<float>(SAMPLE_RATE), 38.0f, 920.0f,
                                    cands[static_cast<size_t>(f)], conf[static_cast<size_t>(f)], &bass_ws);
        }
    }
    std::vector<float> f0_midi;
    pyin_viterbi_decode(cands, f0_midi);
    return classify_input_track_mode(mono_48k, name_hint, bp_ptr, f0_midi, conf, rms_db);
}

// High-resolution 4096-point STFT polyphonic note extractor for a single ChordBlob.
// Projects chord sustain frames onto a 240-bin quarter-semitone log-frequency spectrum (MIDI 36..95)
// and calls Blood `nova_align_extract_chord_notes` to find up to 6 individual notes with ~1-cent precision!
static void extract_notes_for_chord(const std::vector<float>& audio, ChordBlob& cb) {
    cb.notes.clear();
    int s0 = std::max(0, cb.start_frame * HOP_SAMPLES);
    int s1 = std::min(static_cast<int>(audio.size()), cb.end_frame * HOP_SAMPLES + FFT_SIZE / 2);
    int len = s1 - s0;
    if (len < 1024) return;

    constexpr int N = 16384;
    constexpr int HOP = 2048;
    constexpr int POLY_SPEC_LEN = 240;
    const float bin_hz = static_cast<float>(SAMPLE_RATE) / static_cast<float>(N);

    float* in = fftwf_alloc_real(N);
    fftwf_complex* out = fftwf_alloc_complex(N / 2 + 1);
    fftwf_plan plan;
    {
        std::lock_guard<std::mutex> lk(g_fftw_plan_mutex);
        plan = fftwf_plan_dft_r2c_1d(N, in, out, FFTW_ESTIMATE);
    }

    std::vector<float> avg_mag(N / 2 + 1, 0.0f);
    int frames = 0;
    int start_off = (len > 4096) ? 960 : 0;
    int win_len = std::min(N, std::max(512, len - start_off));
    std::vector<float> win(win_len);
    for (int i = 0; i < win_len; ++i) {
        win[i] = 0.5f * (1.0f - std::cos(2.0f * PI_F * i / static_cast<float>(std::max(1, win_len - 1))));
    }

    for (int pos = start_off; pos < len; pos += HOP) {
        std::memset(in, 0, sizeof(float) * N);
        int avail = std::min(win_len, len - pos);
        if (avail < 512) break;
        for (int i = 0; i < avail; ++i) {
            float w = (avail == win_len)
                ? win[i]
                : 0.5f * (1.0f - std::cos(2.0f * PI_F * i / static_cast<float>(avail - 1)));
            in[i] = audio[s0 + pos + i] * w;
        }
        fftwf_execute(plan);
        for (int k = 1; k <= N / 2; ++k) {
            float re = out[k][0], im = out[k][1];
            avg_mag[k] += std::sqrt(re * re + im * im);
        }
        ++frames;
        if (pos + win_len >= len) break;
    }

    {
        std::lock_guard<std::mutex> lk(g_fftw_plan_mutex);
        fftwf_destroy_plan(plan);
    }
    fftwf_free(in);
    fftwf_free(out);

    if (frames <= 0) return;
    float inv_f = 1.0f / static_cast<float>(frames);
    for (float& m : avg_mag) m *= inv_f;

    // Project only genuine log-parabolic FFT spectral peaks onto the 240-bin quarter-semitone spectrum.
    // Eliminates Hann main-lobe skirt leakage so close notes (minor 2nds / major 3rds) resolve to ~1 cent!
    std::vector<float> log_spec(POLY_SPEC_LEN, 0.0f);
    const int k_min = std::max(2, static_cast<int>(std::floor(60.0f / bin_hz)));
    const int k_max = std::min(N / 2 - 2, static_cast<int>(std::ceil(4400.0f / bin_hz)));
    for (int k = k_min; k <= k_max; ++k) {
        float m1 = avg_mag[k];
        if (m1 <= 1e-6f) continue;
        float m0 = avg_mag[k - 1];
        float m2 = avg_mag[k + 1];
        if (m1 < m0 || m1 < m2) continue;

        float l0 = std::log(std::max(1e-9f, m0));
        float l1 = std::log(std::max(1e-9f, m1));
        float l2 = std::log(std::max(1e-9f, m2));
        float den = (l0 - 2.0f * l1 + l2);
        float delta = (std::abs(den) > 1e-7f) ? std::clamp(0.5f * (l0 - l2) / den, -0.5f, 0.5f) : 0.0f;
        float hz = (static_cast<float>(k) + delta) * bin_hz;
        float midi = 69.0f + 12.0f * std::log2(hz / 440.0f);
        float fb = (midi - 36.0f) * 4.0f;
        int b0 = static_cast<int>(std::floor(fb));
        float frac = fb - static_cast<float>(b0);
        if (b0 >= 0 && b0 < POLY_SPEC_LEN) {
            log_spec[b0] = std::max(log_spec[b0], m1 * (1.0f - frac));
        }
        if (b0 + 1 >= 0 && b0 + 1 < POLY_SPEC_LEN) {
            log_spec[b0 + 1] = std::max(log_spec[b0 + 1], m1 * frac);
        }
    }

    float raw_notes[12] = {};
    uint64_t cnt = nova_align_extract_chord_notes(log_spec.data(), log_spec.size(), 6, raw_notes, 12);
    cb.notes.reserve(static_cast<size_t>(cnt));
    for (uint64_t i = 0; i < cnt; ++i) {
        ChordNote cn;
        cn.orig_midi = raw_notes[i * 2 + 0];
        cn.energy = raw_notes[i * 2 + 1];
        cb.notes.push_back(cn);
    }
}

// True Polyphonic Individual-Note Pitch Shift, Gain Riding & Mute inside a Chord/Stack!
// 1. 4096-pt STFT (8x Hann overlap) peels ONLY the edited note's harmonic series from the residual
//    spectrum (with proportional soft-mask sharing whenever an unedited string shares an overtone).
// 2. Inverse FFT recovers the 100% untouched residual (all other strings + pick attack + ambience).
// 3. Parseval-exact time-domain phase-coherent cosine synthesis adds the shifted note partials
//    back at exact sub-Hz frequency with zero spectral leakage and zero phase beating!
[[maybe_unused]] static void apply_poly_chord_note_edits(std::vector<float>& audio, const ChordBlob& cb) {
    bool any_edit = false;
    for (const auto& n : cb.notes) {
        if (std::abs(n.pitch_offset_st) > 0.005f || std::abs(n.gain_db) > 0.05f || n.muted) {
            any_edit = true;
            break;
        }
    }
    if (!any_edit) return;

    int s0 = std::max(0, cb.start_frame * HOP_SAMPLES);
    int s1 = std::min(static_cast<int>(audio.size()), cb.end_frame * HOP_SAMPLES + FFT_SIZE / 2);
    int rlen = s1 - s0;
    if (rlen < 512) return;

    constexpr int N = 8192;
    constexpr int HOP = 1024;
    constexpr int NUM_BINS = N / 2 + 1;
    constexpr int MAX_H = 12;
    const float bin_hz = static_cast<float>(SAMPLE_RATE) / static_cast<float>(N);
    const float inv_N = 1.0f / static_cast<float>(N);
    const float parseval_den = 0.09375f * static_cast<float>(N) * static_cast<float>(N);

    std::vector<float> win(N);
    for (int i = 0; i < N; ++i) {
        win[i] = 0.5f * (1.0f - std::cos(2.0f * PI_F * i / static_cast<float>(N - 1)));
    }

    float* fft_in = fftwf_alloc_real(N);
    fftwf_complex* fft_spec = fftwf_alloc_complex(NUM_BINS);
    float* ifft_out = fftwf_alloc_real(N);
    fftwf_plan plan_fwd, plan_inv;
    {
        std::lock_guard<std::mutex> lk(g_fftw_plan_mutex);
        plan_fwd = fftwf_plan_dft_r2c_1d(N, fft_in, fft_spec, FFTW_ESTIMATE);
        plan_inv = fftwf_plan_dft_c2r_1d(N, fft_spec, ifft_out, FFTW_ESTIMATE);
    }

    const int pad = N / 2;
    const int work_len = rlen + 2 * pad;
    std::vector<float> work_in(static_cast<size_t>(work_len), 0.0f);
    for (int i = 0; i < work_len; ++i) {
        int gi = s0 - pad + i;
        if (gi >= 0 && gi < static_cast<int>(audio.size())) work_in[i] = audio[gi];
    }

    std::vector<float> work_out(static_cast<size_t>(work_len), 0.0f);
    std::vector<float> norm(static_cast<size_t>(work_len), 0.0f);

    const size_t n_notes = cb.notes.size();
    std::vector<std::array<double, MAX_H>> syn_phase(n_notes);
    std::vector<std::array<double, MAX_H>> prev_omega(n_notes);
    std::vector<std::array<bool, MAX_H>> phase_init(n_notes);
    for (size_t ni = 0; ni < n_notes; ++ni) {
        syn_phase[ni].fill(0.0);
        prev_omega[ni].fill(0.0);
        phase_init[ni].fill(false);
    }

    // Pass 1: Collect complex STFT spectrogram across the chord for median-filter HPSS
    // (Driedger, Mueller & Disch, DAFx 2014) so percussive guitar pick attacks pass through untouched!
    std::vector<int> frame_pos;
    for (int pos = 0; pos + N <= work_len; pos += HOP) frame_pos.push_back(pos);
    const int n_fr = static_cast<int>(frame_pos.size());
    std::vector<std::vector<float>> spec_re(static_cast<size_t>(n_fr), std::vector<float>(NUM_BINS));
    std::vector<std::vector<float>> spec_im(static_cast<size_t>(n_fr), std::vector<float>(NUM_BINS));
    std::vector<std::vector<float>> spec_mag(static_cast<size_t>(n_fr), std::vector<float>(NUM_BINS));

    for (int fi = 0; fi < n_fr; ++fi) {
        int pos = frame_pos[fi];
        for (int i = 0; i < N; ++i) fft_in[i] = work_in[pos + i] * win[i];
        fftwf_execute(plan_fwd);
        for (int k = 0; k < NUM_BINS; ++k) {
            float re = fft_spec[k][0];
            float im = fft_spec[k][1];
            spec_re[fi][k] = re;
            spec_im[fi][k] = im;
            spec_mag[fi][k] = std::sqrt(re * re + im * im);
        }
    }

    auto median_small = [](float* buf, int cnt) -> float {
        for (int a = 1; a < cnt; ++a) {
            float v = buf[a];
            int b = a - 1;
            while (b >= 0 && buf[b] > v) { buf[b + 1] = buf[b]; --b; }
            buf[b + 1] = v;
        }
        return buf[cnt / 2];
    };

    auto hpss_harmonic_mask = [&](int fi, int k) -> float {
        if (n_fr < 5) return 1.0f;
        float tbuf[7];
        int tc = 0;
        for (int dt = -3; dt <= 3; ++dt) {
            int tf = std::clamp(fi + dt, 0, n_fr - 1);
            tbuf[tc++] = spec_mag[tf][k];
        }
        float fbuf[9];
        int fc = 0;
        for (int dk = -4; dk <= 4; ++dk) {
            int kk = std::clamp(k + dk, 1, NUM_BINS - 2);
            fbuf[fc++] = spec_mag[fi][kk];
        }
        float H = median_small(tbuf, tc);
        float P = median_small(fbuf, fc);
        float h2 = H * H;
        float p2 = P * P;
        // Soft Wiener harmonic mask (attenuates peeling during broadband pick attacks while staying ~0.99 on sustains)
        return (h2 + p2 > 1e-12f) ? (h2 / (h2 + p2)) : 1.0f;
    };

    std::vector<float> out_re(NUM_BINS), out_im(NUM_BINS);
    struct PartialOsc {
        double omega; // rad/sample
        double phi0;  // rad at sample 0 of frame
        float amp;
    };
    std::vector<PartialOsc> oscs;

    // Pass 2: HPSS-protected partial peeling + McAulay-Quatieri / Serra-Smith adaptive sinusoidal tracking
    for (int fi = 0; fi < n_fr; ++fi) {
        int pos = frame_pos[fi];
        const auto& orig_re = spec_re[fi];
        const auto& orig_im = spec_im[fi];
        const auto& orig_mag = spec_mag[fi];
        out_re = orig_re;
        out_im = orig_im;

        oscs.clear();
        for (size_t ni = 0; ni < n_notes; ++ni) {
            const auto& note = cb.notes[ni];
            bool edited = (std::abs(note.pitch_offset_st) > 0.005f || std::abs(note.gain_db) > 0.05f || note.muted);
            if (!edited) continue;

            float f_orig = midi_to_hz(note.orig_midi);
            float shift_ratio = std::pow(2.0f, note.pitch_offset_st / 12.0f);
            float gain_lin = note.muted ? 0.0f : db_to_lin(note.gain_db);

            for (int h = 1; h <= MAX_H; ++h) {
                float fh_nom = f_orig * static_cast<float>(h);
                if (fh_nom >= 10500.0f) break;
                int k_nom = static_cast<int>(std::round(fh_nom / bin_hz));
                if (k_nom < 2 || k_nom >= NUM_BINS - 3) continue;

                // Track exact local spectral peak within +/- 2 bins (captures vibrato, bends & string inharmonicity!)
                int search_r = (h >= 4) ? 2 : 1;
                int k_pk = k_nom;
                float pk_m = orig_mag[k_nom];
                for (int dk = -search_r; dk <= search_r; ++dk) {
                    int kk = k_nom + dk;
                    if (kk < 2 || kk >= NUM_BINS - 2) continue;
                    if (orig_mag[kk] > pk_m) { pk_m = orig_mag[kk]; k_pk = kk; }
                }

                // Log-parabolic instantaneous frequency refinement (Serra & Smith SMS)
                float f_inst = fh_nom;
                if (k_pk >= 2 && k_pk < NUM_BINS - 2 && pk_m > 1e-6f) {
                    float l0 = std::log(std::max(1e-9f, orig_mag[k_pk - 1]));
                    float l1 = std::log(std::max(1e-9f, pk_m));
                    float l2 = std::log(std::max(1e-9f, orig_mag[k_pk + 1]));
                    float den = (l0 - 2.0f * l1 + l2);
                    float delta = (std::abs(den) > 1e-6f) ? std::clamp(0.5f * (l0 - l2) / den, -0.5f, 0.5f) : 0.0f;
                    float cand_hz = (static_cast<float>(k_pk) + delta) * bin_hz;
                    // Clamp within +/- 45 cents of nominal harmonic so vibrato/inharmonicity track cleanly without jumping strings
                    f_inst = std::clamp(cand_hz, fh_nom * 0.974f, fh_nom * 1.026f);
                }

                // Protect shared harmonics belonging to any unedited note in the same chord
                float other_share = 0.0f;
                for (size_t oj = 0; oj < n_notes; ++oj) {
                    if (oj == ni) continue;
                    const auto& onote = cb.notes[oj];
                    bool o_edited = (std::abs(onote.pitch_offset_st) > 0.005f || std::abs(onote.gain_db) > 0.05f || onote.muted);
                    if (o_edited) continue;
                    float fo = midi_to_hz(onote.orig_midi);
                    float nearest_h = std::round(fh_nom / std::max(20.0f, fo));
                    if (nearest_h >= 1.0f && nearest_h <= 14.0f) {
                        float dist_bins = std::abs(fh_nom - nearest_h * fo) / bin_hz;
                        if (dist_bins < 1.35f) {
                            other_share += onote.energy * (1.0f - dist_bins / 1.35f);
                        }
                    }
                }
                float h_mask = hpss_harmonic_mask(fi, k_pk);
                float mask_scale = (note.energy / std::max(1e-4f, note.energy + other_share)) * h_mask;

                float energy_sum = 0.0f;
                for (int dk = -2; dk <= 2; ++dk) {
                    int kk = k_pk + dk;
                    if (kk < 1 || kk >= NUM_BINS - 1) continue;
                    float w = mask_scale * ((dk == 0) ? 0.99f : (std::abs(dk) == 1 ? 0.92f : 0.48f));
                    float sr_v = orig_re[kk] * w;
                    float si_v = orig_im[kk] * w;
                    out_re[kk] -= sr_v;
                    out_im[kk] -= si_v;
                    energy_sum += sr_v * sr_v + si_v * si_v;
                }

                if (std::abs(note.pitch_offset_st) <= 0.005f) {
                    if (!note.muted) {
                        for (int dk = -2; dk <= 2; ++dk) {
                            int kk = k_pk + dk;
                            if (kk < 1 || kk >= NUM_BINS - 1) continue;
                            float w = mask_scale * ((dk == 0) ? 0.99f : (std::abs(dk) == 1 ? 0.92f : 0.48f));
                            out_re[kk] += orig_re[kk] * w * gain_lin;
                            out_im[kk] += orig_im[kk] * w * gain_lin;
                        }
                    }
                    continue;
                }

                if (note.muted) continue;
                float fh_new = f_inst * shift_ratio;
                if (fh_new >= 12000.0f) continue;

                // Parseval-exact time-domain cosine amplitude `A`!
                float amp = std::sqrt(energy_sum / parseval_den) * gain_lin;
                if (amp < 1e-6f) continue;

                double omega = 2.0 * static_cast<double>(PI_F) * static_cast<double>(fh_new) / static_cast<double>(SAMPLE_RATE);
                if (!phase_init[ni][h - 1]) {
                    syn_phase[ni][h - 1] = std::atan2(static_cast<double>(orig_im[k_pk]), static_cast<double>(orig_re[k_pk]));
                    prev_omega[ni][h - 1] = omega;
                    phase_init[ni][h - 1] = true;
                } else {
                    // McAulay-Quatieri trapezoidal instantaneous phase integration preserves smooth bends/vibrato!
                    syn_phase[ni][h - 1] = std::fmod(
                        syn_phase[ni][h - 1] + 0.5 * (prev_omega[ni][h - 1] + omega) * static_cast<double>(HOP),
                        2.0 * static_cast<double>(PI_F));
                    prev_omega[ni][h - 1] = omega;
                }
                oscs.push_back({omega, syn_phase[ni][h - 1], amp});
            }
        }

        for (int k = 0; k < NUM_BINS; ++k) {
            fft_spec[k][0] = out_re[k];
            fft_spec[k][1] = out_im[k];
        }
        fftwf_execute(plan_inv);

        // Add exact phase-coherent shifted sinusoidal partials directly in time domain!
        for (int i = 0; i < N; ++i) {
            float w = win[i];
            float sample = ifft_out[i] * inv_N;
            if (!oscs.empty()) {
                float synth = 0.0f;
                for (const auto& o : oscs) {
                    synth += o.amp * static_cast<float>(std::cos(o.phi0 + o.omega * static_cast<double>(i)));
                }
                sample += synth * w;
            }
            work_out[pos + i] += sample * w;
            norm[pos + i] += w * w;
        }
    }

    {
        std::lock_guard<std::mutex> lk(g_fftw_plan_mutex);
        fftwf_destroy_plan(plan_fwd);
        fftwf_destroy_plan(plan_inv);
    }
    fftwf_free(fft_in);
    fftwf_free(fft_spec);
    fftwf_free(ifft_out);

    const int xfade = std::min(rlen / 3, 384);
    for (int i = 0; i < rlen; ++i) {
        int wi = pad + i;
        float y = (norm[wi] > 1e-4f) ? (work_out[wi] / norm[wi]) : work_in[wi];
        float w = 1.0f;
        if (xfade > 0 && i < xfade) w = 0.5f * (1.0f - std::cos(PI_F * i / static_cast<float>(xfade)));
        if (xfade > 0 && i >= rlen - xfade) w = std::min(w, 0.5f * (1.0f - std::cos(PI_F * (rlen - 1 - i) / static_cast<float>(xfade))));
        audio[s0 + i] = audio[s0 + i] * (1.0f - w) + y * w;
    }
}

void analyze_take(Take& take, int32_t root_pc, int32_t scale_kind) {
    ensure_blood_thread();
    const int n_samps = static_cast<int>(take.raw_audio.size());
    if (n_samps < FFT_SIZE) {
        take.num_frames = 0;
        take.rendered_audio = take.raw_audio;
        if (!take.raw_audio.empty()) {
            take.raw_audio_snap = std::make_shared<const std::vector<float>>(take.raw_audio);
            take.rendered_audio_snap = take.raw_audio_snap;
        } else {
            take.raw_audio_snap.reset();
            take.rendered_audio_snap.reset();
        }
        update_take_waveform_peaks(take);
        return;
    }

    const int n_frames = 1 + (n_samps - FFT_SIZE) / HOP_SAMPLES;
    take.num_frames = n_frames;
    constexpr size_t FEAT_DIM = 8;
    take.features.assign(static_cast<size_t>(n_frames) * FEAT_DIM, 0.0f);
    take.chroma.assign(static_cast<size_t>(n_frames) * 12, 0.0f);
    take.rms_db.assign(static_cast<size_t>(n_frames), -90.0f);
    take.hf_ratio.assign(static_cast<size_t>(n_frames), 0.0f);
    take.zcr.assign(static_cast<size_t>(n_frames), 0.0f);
    take.voiced_conf.assign(static_cast<size_t>(n_frames), 0.0f);
    take.raw_midi.assign(static_cast<size_t>(n_frames), 0.0f);
    take.smooth_midi.assign(static_cast<size_t>(n_frames), 0.0f);
    take.zones.assign(static_cast<size_t>(n_frames), ZONE_SILENCE);

    // Precompute FFT bin -> pitch class mapping (75..2600 Hz) and 16-band auditory Mel filterbank (180..8500 Hz)
    const float bin_hz = static_cast<float>(SAMPLE_RATE) / static_cast<float>(FFT_SIZE);
    std::vector<int> bin_pc(FFT_SIZE / 2 + 1, -1);
    constexpr int NUM_MEL = 16;
    std::vector<int> bin_mel(FFT_SIZE / 2 + 1, -1);
    auto hz_to_mel = [](float hz) { return 2595.0f * std::log10(1.0f + hz / 700.0f); };
    const float mel_lo = hz_to_mel(180.0f);
    const float mel_hi = hz_to_mel(8500.0f);
    for (int k = 2; k <= FFT_SIZE / 2; ++k) {
        float hz = k * bin_hz;
        if (hz >= 75.0f && hz <= 2600.0f) {
            int midi = static_cast<int>(std::round(69.0f + 12.0f * std::log2(hz / 440.0f)));
            bin_pc[k] = ((midi % 12) + 12) % 12;
        }
        if (hz >= 180.0f && hz <= 8500.0f) {
            int mb = static_cast<int>(std::floor(((hz_to_mel(hz) - mel_lo) / (mel_hi - mel_lo)) * NUM_MEL));
            bin_mel[k] = std::clamp(mb, 0, NUM_MEL - 1);
        }
    }

    // Prepare FFTW3 real-to-complex plan
    std::vector<float> win(FFT_SIZE);
    for (int i = 0; i < FFT_SIZE; ++i) {
        win[i] = 0.5f * (1.0f - std::cos(2.0f * PI_F * i / static_cast<float>(FFT_SIZE - 1)));
    }

    float* fft_in = fftwf_alloc_real(FFT_SIZE);
    fftwf_complex* fft_out = fftwf_alloc_complex(FFT_SIZE / 2 + 1);
    fftwf_plan plan;
    {
        std::lock_guard<std::mutex> lk(g_fftw_plan_mutex);
        plan = fftwf_plan_dft_r2c_1d(FFT_SIZE, fft_in, fft_out, FFTW_ESTIMATE);
    }

    const int b_220 = static_cast<int>(220.0f / bin_hz);
    const int b_700 = static_cast<int>(700.0f / bin_hz);
    const int b_3500 = static_cast<int>(3500.0f / bin_hz);
    const int b_4200 = static_cast<int>(4200.0f / bin_hz);
    const int b_7500 = static_cast<int>(7500.0f / bin_hz);
    const int b_9500 = std::min(FFT_SIZE / 2, static_cast<int>(9500.0f / bin_hz));

    const bool is_bass = (take.track_mode == TrackMode::BassMono);
    std::vector<float> eb(n_frames), em(n_frames), eh(n_frames), rms_lin(n_frames);
    std::vector<float> spec_flux(n_frames, 0.0f), formant_tilt(n_frames, 0.0f);
    std::array<float, NUM_MEL> prev_log_mel{};
    std::vector<PyinFrameCands> pyin_cands(static_cast<size_t>(n_frames));

    // Stage 1 F0 prefilter: analysis-only zero-phase 65 Hz 2nd-order Butterworth HPF (NO 950 Hz LPF!)
    // Bass keeps full low-end spectrum down to 38 Hz.
    std::vector<float> pyin_hp_buf;
    const std::vector<float>& pyin_src = is_bass
        ? take.raw_audio
        : (pyin_hp_buf = zero_phase_hpf_65hz(take.raw_audio, static_cast<double>(SAMPLE_RATE)));

    // Compute take-relative adaptive RMS gate on analysis buffer (catches quiet -35dBFS hums)
    std::vector<float> pyin_frame_rms(static_cast<size_t>(n_frames), 0.0f);
    {
        std::vector<double> psq(pyin_src.size() + 1, 0.0);
        for (size_t i = 0; i < pyin_src.size(); ++i) {
            double v = static_cast<double>(pyin_src[i]);
            psq[i + 1] = psq[i] + v * v;
        }
        for (int f = 0; f < n_frames; ++f) {
            size_t s0 = static_cast<size_t>(f) * HOP_SAMPLES;
            size_t s1 = std::min(pyin_src.size(), s0 + static_cast<size_t>(FFT_SIZE));
            double mean_sq = (s1 > s0) ? ((psq[s1] - psq[s0]) / static_cast<double>(s1 - s0)) : 0.0;
            pyin_frame_rms[static_cast<size_t>(f)] = static_cast<float>(std::sqrt(std::max(0.0, mean_sq)));
        }
    }
    float pyin_peak_rms = 0.0f;
    for (float r : pyin_frame_rms) pyin_peak_rms = std::max(pyin_peak_rms, r);
    float pyin_noise_rms = 0.0f;
    if (!pyin_frame_rms.empty()) {
        std::vector<float> tmp_rms = pyin_frame_rms;
        size_t p12_idx = static_cast<size_t>(std::floor(0.12 * static_cast<double>(tmp_rms.size() - 1)));
        std::nth_element(tmp_rms.begin(), tmp_rms.begin() + static_cast<ptrdiff_t>(p12_idx), tmp_rms.end());
        pyin_noise_rms = tmp_rms[p12_idx];
    }
    const float pyin_rms_gate = std::clamp(std::max(pyin_noise_rms * 2.2f, pyin_peak_rms * 0.008f), 0.0003f, 0.0025f);

    PyinFftWorkspace pyin_ws_vocal(FFT_SIZE);
    std::unique_ptr<PyinFftWorkspace> pyin_ws_bass;
    if (is_bass) {
        pyin_ws_bass = std::make_unique<PyinFftWorkspace>(2560);
    }

    for (int f = 0; f < n_frames; ++f) {
        const float* seg = take.raw_audio.data() + static_cast<size_t>(f) * HOP_SAMPLES;
        const float* pyin_seg = pyin_src.data() + static_cast<size_t>(f) * HOP_SAMPLES;
        float sq = 0.0f;
        int zc = 0;
        for (int i = 0; i < FFT_SIZE; ++i) {
            float v = seg[i];
            sq += v * v;
            fft_in[i] = v * win[i];
            if (i > 0 && ((seg[i - 1] >= 0.0f && v < 0.0f) || (seg[i - 1] < 0.0f && v >= 0.0f))) {
                ++zc;
            }
        }
        float rms = std::sqrt(sq / static_cast<float>(FFT_SIZE));
        rms_lin[f] = rms;
        take.rms_db[f] = lin_to_db(rms);
        take.zcr[f] = static_cast<float>(zc) / static_cast<float>(FFT_SIZE);

        fftwf_execute(plan);

        float sum_bb = 1e-12f, sum_mid = 1e-12f, sum_hi = 1e-12f, sum_hf35 = 1e-12f, sum_all = 1e-12f;
        std::array<float, NUM_MEL> mel_e{};
        float* ch12 = take.chroma.data() + static_cast<size_t>(f) * 12;
        for (int k = 1; k <= FFT_SIZE / 2; ++k) {
            float re = fft_out[k][0], im = fft_out[k][1];
            float p = re * re + im * im;
            sum_all += p;
            if (k >= b_220 && k < b_7500) sum_bb += p;
            if (k >= b_700 && k < b_4200) sum_mid += p;
            if (k >= b_4200 && k < b_9500) sum_hi += p;
            if (k >= b_3500 && k <= b_9500) sum_hf35 += p;
            if (bin_pc[k] >= 0) {
                ch12[bin_pc[k]] += std::sqrt(p);
            }
            if (bin_mel[k] >= 0) {
                mel_e[bin_mel[k]] += p;
            }
        }
        eb[f] = std::log1p((sum_bb / std::max(1, b_7500 - b_220)) * 2.0f);
        em[f] = std::log1p((sum_mid / std::max(1, b_4200 - b_700)) * 2.0f);
        eh[f] = std::log1p((sum_hi / std::max(1, b_9500 - b_4200)) * 2.0f);
        take.hf_ratio[f] = std::clamp(sum_hf35 / (sum_all + 1e-12f), 0.0f, 1.0f);

        // 16-band auditory log-Mel spectral flux (Ewert-Mueller high-resolution onset/phoneme boundary)
        // + vocal-tract formant tilt (F2/F3 vs F1 ratio, pitch-invariant across chest/falsetto!)
        float flux = 0.0f;
        float e_f1 = 1e-9f, e_f23 = 1e-9f;
        for (int b = 0; b < NUM_MEL; ++b) {
            float lm = std::log1p(mel_e[b] * 6.0f);
            if (f > 0 && lm > prev_log_mel[b]) flux += (lm - prev_log_mel[b]);
            prev_log_mel[b] = lm;
            if (b < 6) e_f1 += mel_e[b];
            else if (b < 13) e_f23 += mel_e[b];
        }
        spec_flux[f] = flux;
        float active_w = std::clamp((rms - 0.003f) / 0.02f, 0.0f, 1.0f);
        formant_tilt[f] = active_w * std::clamp(std::log((e_f23 + 1e-6f) / (e_f1 + 1e-6f)), -4.0f, 4.0f);

        // pYIN Stage 1: multi-threshold Beta(2,18) candidate extraction (38..480 Hz Bass; 75..920 Hz Vocal)
        if (pyin_frame_rms[static_cast<size_t>(f)] >= pyin_rms_gate) {
            float conf = 0.0f;
            if (is_bass && (static_cast<size_t>(f) * HOP_SAMPLES + 2560 <= pyin_src.size())) {
                extract_pyin_candidates(pyin_seg, 2560, static_cast<float>(SAMPLE_RATE), 38.0f, 480.0f,
                                        pyin_cands[f], conf, pyin_ws_bass.get());
            } else {
                extract_pyin_candidates(pyin_seg, FFT_SIZE, static_cast<float>(SAMPLE_RATE), 75.0f, 920.0f,
                                        pyin_cands[f], conf, &pyin_ws_vocal);
            }
            take.voiced_conf[f] = conf;
        }
    }

    // pYIN Stage 2: global Viterbi HMM decoding — OR optional SwiftF0 CPU ONNX when enabled & present!
    bool used_swift_f0 = false;
    if (take.track_mode == TrackMode::VocalMono && take.pitch_backend != PitchBackend::Pyin) {
        std::vector<float> sw_midi, sw_conf;
        if (run_swift_f0_pitch(take.raw_audio, n_frames, HOP_SAMPLES, sw_midi, sw_conf)) {
            take.raw_midi = std::move(sw_midi);
            take.voiced_conf = std::move(sw_conf);
            used_swift_f0 = true;
        }
    }
    if (!used_swift_f0) {
        pyin_viterbi_decode(pyin_cands, take.raw_midi);
    }

    {
        std::lock_guard<std::mutex> lk(g_fftw_plan_mutex);
        fftwf_destroy_plan(plan);
    }
    fftwf_free(fft_in);
    fftwf_free(fft_out);

    // Measure quiet room noise floor (12th percentile RMS)
    std::vector<float> sorted_rms = rms_lin;
    std::sort(sorted_rms.begin(), sorted_rms.end());
    take.noise_floor_rms = std::clamp(sorted_rms[sorted_rms.size() / 8], 1e-5f, 0.003f);

    // Build 8-channel pitch-invariant vocal/instrument alignment feature matrix:
    //   [linear_rms, mid_log, hi_log, linear_onset, hi_onset, linear_release, mel_spectral_flux, formant_tilt]
    std::vector<float> onset(n_frames, 0.0f), onset_hi(n_frames, 0.0f), rel(n_frames, 0.0f);
    for (int f = 1; f < n_frames; ++f) {
        onset[f] = std::max(0.0f, rms_lin[f] - rms_lin[f - 1]);
        onset_hi[f] = std::max(0.0f, (em[f] + eh[f]) - (em[f - 1] + eh[f - 1]));
        rel[f] = std::max(0.0f, rms_lin[f - 1] - rms_lin[f]);
    }
    auto smooth3 = [](std::vector<float>& v) {
        if (v.size() < 3) return;
        std::vector<float> tmp = v;
        for (size_t i = 1; i + 1 < v.size(); ++i) {
            v[i] = 0.25f * tmp[i - 1] + 0.5f * tmp[i] + 0.25f * tmp[i + 1];
        }
    };
    smooth3(onset);
    smooth3(onset_hi);
    smooth3(rel);
    smooth3(spec_flux);
    smooth3(formant_tilt);

    const float col_w[FEAT_DIM] = {1.85f, 0.45f, 0.55f, 2.35f, 1.35f, 1.65f, 1.40f, 0.85f};
    const std::vector<float>* cols[FEAT_DIM] = {&rms_lin, &em, &eh, &onset, &onset_hi, &rel, &spec_flux, &formant_tilt};
    for (size_t c = 0; c < FEAT_DIM; ++c) {
        const auto& col = *cols[c];
        double mean = std::accumulate(col.begin(), col.end(), 0.0) / static_cast<double>(n_frames);
        double var = 0.0;
        for (float v : col) {
            double d = v - mean;
            var += d * d;
        }
        double sd = std::sqrt(var / static_cast<double>(n_frames));
        float inv_sd = (sd > 1e-6) ? static_cast<float>(1.0 / sd) : 0.0f;
        for (int f = 0; f < n_frames; ++f) {
            take.features[static_cast<size_t>(f) * FEAT_DIM + c] =
                static_cast<float>(col[f] - mean) * inv_sd * col_w[c];
        }
    }

    // Call Blood classifier: Vocal 3-zone OR Guitar/Bass Pick-Transient classifier!
    if (take.track_mode == TrackMode::VocalMono) {
        nova_align_classify_zones(
            take.rms_db.data(), take.rms_db.size(),
            take.hf_ratio.data(), take.hf_ratio.size(),
            take.zcr.data(), take.zcr.size(),
            take.voiced_conf.data(), take.voiced_conf.size(),
            take.zones.data(), take.zones.size()
        );
        // Phase 1 Upgrade: Relative-floor 3-band context-aware Breath & Sibilance refinement
        vocal_dsp::refine_breath_sibilance_zones(
            take.raw_audio, SAMPLE_RATE, HOP_SAMPLES, FFT_SIZE,
            take.voiced_conf, take.raw_midi, take.zones, g_fftw_plan_mutex
        );
    } else {
        std::vector<float> norm_onset(static_cast<size_t>(n_frames), 0.0f);
        for (int f = 0; f < n_frames; ++f) {
            norm_onset[f] = take.features[static_cast<size_t>(f) * FEAT_DIM + 3];
        }
        nova_align_classify_instrument_zones(
            take.rms_db.data(), take.rms_db.size(),
            norm_onset.data(), norm_onset.size(),
            take.hf_ratio.data(), take.hf_ratio.size(),
            take.zones.data(), take.zones.size()
        );
    }

    // Call Blood Viterbi/median + multi-pass octave-excursion & harmonic-spike pitch smoother!
    nova_align_smooth_pitch(
        take.raw_midi.data(), take.raw_midi.size(),
        take.zones.data(), take.zones.size(),
        take.smooth_midi.data(), take.smooth_midi.size()
    );
    take.edited_midi = take.smooth_midi;

    // Call Blood interactive pitch blob segmenter!
    std::vector<float> raw_blobs(4096 * 8, 0.0f);
    uint64_t n_blobs = nova_align_segment_blobs(
        take.smooth_midi.data(), take.smooth_midi.size(),
        take.zones.data(), take.zones.size(),
        take.rms_db.data(), take.rms_db.size(),
        onset.data(), onset.size(),
        HOP_SEC,
        raw_blobs.data(), raw_blobs.size()
    );

    take.blobs.clear();
    take.blobs.reserve(static_cast<size_t>(n_blobs));
    for (uint64_t b = 0; b < n_blobs; ++b) {
        PitchBlob pb;
        pb.start_frame = static_cast<int>(raw_blobs[b * 8 + 0]);
        pb.end_frame = static_cast<int>(raw_blobs[b * 8 + 1]);
        pb.orig_midi = raw_blobs[b * 8 + 2];
        pb.drift_cents = raw_blobs[b * 8 + 3];
        pb.vib_rate_hz = raw_blobs[b * 8 + 4];
        pb.vib_depth_c = raw_blobs[b * 8 + 5];
        pb.avg_rms_db = raw_blobs[b * 8 + 6];
        take.blobs.push_back(pb);
    }

    // Phase 1 & 4 Upgrade: Consonant-anchored syllable edges + interactive BreathBlobs
    if (take.track_mode == TrackMode::VocalMono) {
        vocal_dsp::attach_consonant_edges_to_blobs(take.blobs, take.zones, n_frames);
        take.breaths = vocal_dsp::extract_breath_blobs(take.zones, take.blobs, n_frames);
    } else {
        take.breaths.clear();
    }

    // Call Blood Polyphonic Chord Segmenter + Phase 2 Klapuri Whitened Multi-F0 + Note-Driven Viterbi Chords!
    take.chords.clear();
    if (take.track_mode == TrackMode::GuitarPoly) {
        PolyNeuralEvidence bp_ev;
        const PolyNeuralEvidence* bp_ptr = run_basic_pitch_evidence(take.raw_audio, bp_ev) ? &bp_ev : nullptr;

        std::vector<float> raw_chords(1024 * 8, 0.0f);
        uint64_t n_chords = nova_align_segment_chords(
            take.chroma.data(), take.chroma.size(), static_cast<uint64_t>(n_frames),
            take.rms_db.data(), take.rms_db.size(),
            take.zones.data(), take.zones.size(),
            root_pc, scale_kind,
            raw_chords.data(), raw_chords.size()
        );
        take.chords.reserve(static_cast<size_t>(n_chords));
        for (uint64_t c = 0; c < n_chords; ++c) {
            ChordBlob cb;
            cb.start_frame = static_cast<int>(raw_chords[c * 8 + 0]);
            cb.end_frame = static_cast<int>(raw_chords[c * 8 + 1]);
            cb.root_pc = static_cast<int>(raw_chords[c * 8 + 2]);
            cb.quality = static_cast<int>(raw_chords[c * 8 + 3]);
            cb.confidence = raw_chords[c * 8 + 4];
            cb.avg_rms_db = raw_chords[c * 8 + 5];
            cb.strum_count = static_cast<int>(raw_chords[c * 8 + 6]);
            analyze_polyphonic_chord_nmf(take.raw_audio, cb, SAMPLE_RATE, g_fftw_plan_mutex, bp_ptr);
            if (cb.notes.empty()) {
                extract_notes_for_chord(take.raw_audio, cb);
            }
            take.chords.push_back(std::move(cb));
        }
        viterbi_refresh_chords_from_notes(take.chords, root_pc, scale_kind);
    }

    // Initialize identity DTW map and auto-populate warp pins at word onsets & consonant releases
    take.dtw_map_src.resize(static_cast<size_t>(n_frames));
    for (int f = 0; f < n_frames; ++f) take.dtw_map_src[f] = static_cast<float>(f);

    take.warp_pins.clear();
    for (int f = 1; f < n_frames; ++f) {
        bool word_onset = (take.zones[f - 1] == ZONE_SILENCE || take.zones[f - 1] == ZONE_BREATH) &&
                          (take.zones[f] == ZONE_VOWEL || take.zones[f] == ZONE_CONSONANT);
        bool cons_onset = (take.zones[f - 1] == ZONE_VOWEL && take.zones[f] == ZONE_CONSONANT);
        if (word_onset || cons_onset) {
            int64_t samp = static_cast<int64_t>(f) * HOP_SAMPLES;
            if (take.warp_pins.empty() || samp - take.warp_pins.back().src_sample >= SAMPLE_RATE / 12) {
                WarpPin pin;
                pin.src_sample = samp;
                pin.dst_sample = samp;
                pin.zone_kind = take.zones[f];
                pin.user_manual = false;
                take.warp_pins.push_back(pin);
            }
        }
    }

    // Default Guide tracks to 0 dB breath gain & no tail gate unless explicitly overridden
    if (take.is_guide && std::abs(take.breath_gain_db - (-6.0f)) < 1e-4f) {
        take.breath_gain_db = 0.0f;
        take.match_guide_tail = false;
    }

    // Native C++ Calibrated Consonant Diction, Vowel Formant Tone & FX-Rack Compatibility Audit
    if (take.track_mode == TrackMode::VocalMono) {
        take.vocal_audit = analyze_vocal_diction_and_vowels(
            take.raw_audio, SAMPLE_RATE, 128.0f, take.bw_clip_start_beat, nullptr, &take);
    }

    take.rendered_audio = take.raw_audio;
    take.raw_audio_snap = std::make_shared<const std::vector<float>>(take.raw_audio);
    take.rendered_audio_snap = take.raw_audio_snap;
    update_take_waveform_peaks(take);
    take.dirty_render = false;
}

void update_take_waveform_peaks(Take& take) {
    // Infer non-destructive clip_start_sample / clip_end_sample if unset
    if (take.clip_start_sample == 0 && take.clip_end_sample == 0) {
        const int64_t raw_n = static_cast<int64_t>(take.raw_audio.size());
        int64_t first = -1;
        int64_t last = -1;
        for (int64_t i = 0; i < raw_n; ++i) {
            if (std::fabs(take.raw_audio[static_cast<size_t>(i)]) > 1e-5f) {
                first = i;
                break;
            }
        }
        if (first >= 0) {
            for (int64_t i = raw_n - 1; i >= first; --i) {
                if (std::fabs(take.raw_audio[static_cast<size_t>(i)]) > 1e-5f) {
                    last = i;
                    break;
                }
            }
            take.clip_start_sample = first;
            take.clip_end_sample = last + 1;
        } else {
            const int64_t base = std::max<int64_t>(0, take.timeline_offset_samples);
            const int64_t len = (take.sample_count > 0) ? take.sample_count : std::max<int64_t>(0, raw_n - base);
            take.clip_start_sample = base;
            take.clip_end_sample = base + len;
        }
    }

    // Keep immutable audio snapshots synced when empty or resized
    if (take.raw_audio.empty()) {
        take.raw_audio_snap.reset();
    } else if (!take.raw_audio_snap || take.raw_audio_snap->size() != take.raw_audio.size()) {
        take.raw_audio_snap = std::make_shared<const std::vector<float>>(take.raw_audio);
    }
    if (take.rendered_audio.empty()) {
        take.rendered_audio_snap.reset();
    } else if (!take.rendered_audio_snap || take.rendered_audio_snap->size() != take.rendered_audio.size()) {
        take.rendered_audio_snap = std::make_shared<const std::vector<float>>(take.rendered_audio);
    }

    const std::vector<float>& src = !take.rendered_audio.empty() ? take.rendered_audio : take.raw_audio;
    const size_t n = src.size();
    if (n == 0) {
        take.waveform_peaks.clear();
        return;
    }

    static constexpr size_t NUM_BINS = 2048;
    take.waveform_peaks.assign(NUM_BINS, WaveformPeakBin{0.0f, 0.0f});
    for (size_t b = 0; b < NUM_BINS; ++b) {
        size_t s0 = (b * n) / NUM_BINS;
        size_t s1 = ((b + 1) * n) / NUM_BINS;
        if (s0 >= n) {
            take.waveform_peaks[b] = WaveformPeakBin{0.0f, 0.0f};
            continue;
        }
        if (s1 <= s0) s1 = std::min(n, s0 + 1);
        float mn = src[s0];
        float mx = src[s0];
        for (size_t i = s0 + 1; i < s1; ++i) {
            float v = src[i];
            if (!std::isfinite(v)) continue;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        if (!std::isfinite(mn)) mn = 0.0f;
        if (!std::isfinite(mx)) mx = 0.0f;
        take.waveform_peaks[b] = WaveformPeakBin{mn, mx};
    }
}

void rebuild_dtw_map_from_warp_pins(Take& take) {
    const int M = !take.dtw_map_src.empty()
        ? static_cast<int>(take.dtw_map_src.size())
        : take.num_frames;
    const int N = take.num_frames;
    if (M <= 0 || N <= 0) {
        if (M <= 0) take.dtw_map_src.clear();
        return;
    }
    take.dtw_map_src.resize(static_cast<size_t>(M));

    const int64_t max_dst_s = static_cast<int64_t>(M) * HOP_SAMPLES;
    const int64_t max_src_s = static_cast<int64_t>(N) * HOP_SAMPLES;
    const float max_src_f = static_cast<float>(std::max(0, N - 1));

    // Sort warp pins by dst_sample (prefer manual pins when duplicates collide)
    std::stable_sort(take.warp_pins.begin(), take.warp_pins.end(),
                     [](const WarpPin& a, const WarpPin& b) {
                         if (a.dst_sample != b.dst_sample) return a.dst_sample < b.dst_sample;
                         return a.user_manual && !b.user_manual;
                     });

    // Drop duplicates within < 1 hop and enforce strict monotonic src_sample & dst_sample
    std::vector<WarpPin> clean_pins;
    clean_pins.reserve(take.warp_pins.size());
    for (const auto& p : take.warp_pins) {
        WarpPin cp = p;
        cp.dst_sample = std::clamp<int64_t>(cp.dst_sample, 0, max_dst_s);
        cp.src_sample = std::clamp<int64_t>(cp.src_sample, 0, max_src_s);
        if (!clean_pins.empty() && cp.dst_sample - clean_pins.back().dst_sample < HOP_SAMPLES) {
            if (cp.user_manual && !clean_pins.back().user_manual) {
                int64_t min_src = (clean_pins.size() >= 2) ? (clean_pins[clean_pins.size() - 2].src_sample + 1) : 0;
                int64_t min_dst = (clean_pins.size() >= 2) ? (clean_pins[clean_pins.size() - 2].dst_sample + HOP_SAMPLES) : 0;
                cp.dst_sample = std::max(cp.dst_sample, std::min(max_dst_s, min_dst));
                cp.src_sample = std::max(cp.src_sample, std::min(max_src_s, min_src));
                clean_pins.back() = cp;
            }
            continue;
        }
        if (!clean_pins.empty()) {
            if (cp.src_sample <= clean_pins.back().src_sample) {
                cp.src_sample = std::min(max_src_s, clean_pins.back().src_sample + 1);
            }
            if (cp.dst_sample <= clean_pins.back().dst_sample) {
                cp.dst_sample = std::min(max_dst_s, clean_pins.back().dst_sample + HOP_SAMPLES);
            }
        }
        clean_pins.push_back(cp);
    }
    take.warp_pins = std::move(clean_pins);

    // Build bracketed anchor list: (0, 0) .. [clip_start_sample] .. pins .. (M * HOP, N * HOP)
    struct Anchor {
        int64_t src_sample = 0;
        int64_t dst_sample = 0;
    };
    std::vector<Anchor> anchors;
    anchors.reserve(take.warp_pins.size() + 3);
    anchors.push_back({0, 0});

    if (take.clip_start_sample > 0 && take.clip_start_sample < max_dst_s && take.clip_start_sample < max_src_s) {
        bool has_pin_before = false;
        for (const auto& p : take.warp_pins) {
            if (p.dst_sample < take.clip_start_sample + HOP_SAMPLES) {
                has_pin_before = true;
                break;
            }
        }
        if (!has_pin_before) {
            bool mono_with_next = take.warp_pins.empty() ||
                                  (take.warp_pins.front().src_sample >= take.clip_start_sample &&
                                   take.warp_pins.front().dst_sample >= take.clip_start_sample + HOP_SAMPLES);
            if (mono_with_next) {
                anchors.push_back({take.clip_start_sample, take.clip_start_sample});
            }
        }
    }

    for (const auto& p : take.warp_pins) {
        if (p.dst_sample <= 0 || p.dst_sample >= max_dst_s) continue;
        int64_t s = std::max(anchors.back().src_sample, p.src_sample);
        if (p.dst_sample > anchors.back().dst_sample) {
            anchors.push_back({std::min(max_src_s, s), p.dst_sample});
        }
    }
    anchors.push_back({std::max(anchors.back().src_sample, max_src_s), max_dst_s});

    // Piecewise-linear rebuild preserving 1:1 slope on ZONE_CONSONANT frames inside each interval
    // Guarantee: changing pin k modifies ONLY frames in [pin_{k-1}.dst_sample, pin_{k+1}.dst_sample)
    const size_t z_sz = take.zones.size();
    for (size_t j = 0; j + 1 < anchors.size(); ++j) {
        const Anchor& a0 = anchors[j];
        const Anchor& a1 = anchors[j + 1];
        const bool is_last = (j + 2 == anchors.size());
        int dst_f0 = std::clamp(static_cast<int>(a0.dst_sample / HOP_SAMPLES), 0, M);
        int dst_f1 = is_last
            ? M
            : std::clamp(static_cast<int>(a1.dst_sample / HOP_SAMPLES), dst_f0, M);
        const int span_dst = dst_f1 - dst_f0;
        if (span_dst <= 0) continue;

        const float src_f0 = std::clamp(static_cast<float>(a0.src_sample) / static_cast<float>(HOP_SAMPLES), 0.0f, max_src_f);
        const float src_f1 = std::clamp(static_cast<float>(a1.src_sample) / static_cast<float>(HOP_SAMPLES), src_f0, max_src_f);
        const double total_src = static_cast<double>(src_f1 - src_f0);

        int cons_count = 0;
        for (int f = dst_f0; f < dst_f1; ++f) {
            if (static_cast<size_t>(f) < z_sz && take.zones[static_cast<size_t>(f)] == ZONE_CONSONANT) {
                ++cons_count;
            }
        }
        const int flex_count = span_dst - cons_count;
        const bool preserve_cons = (cons_count > 0 && flex_count > 0 && total_src >= static_cast<double>(cons_count));
        const double flex_slope = preserve_cons
            ? (total_src - static_cast<double>(cons_count)) / static_cast<double>(flex_count)
            : (total_src / static_cast<double>(span_dst));

        double acc = static_cast<double>(src_f0);
        for (int f = dst_f0; f < dst_f1; ++f) {
            take.dtw_map_src[static_cast<size_t>(f)] = static_cast<float>(
                std::clamp(acc, static_cast<double>(src_f0), static_cast<double>(src_f1)));
            bool is_cons = (static_cast<size_t>(f) < z_sz && take.zones[static_cast<size_t>(f)] == ZONE_CONSONANT);
            acc += (preserve_cons && is_cons) ? 1.0 : flex_slope;
        }
    }
}

void reset_take_alignment(Take& take, const Take* guide, int32_t root_pc, int32_t scale_kind) {
    // Strip all manual warp pins and reset to clean automatic alignment
    take.warp_pins.erase(
        std::remove_if(take.warp_pins.begin(), take.warp_pins.end(),
                       [](const WarpPin& p) { return p.user_manual; }),
        take.warp_pins.end()
    );
    if (guide && !take.is_guide) {
        align_take_to_guide(take, *guide, 0, 0);
    } else {
        take.dtw_map_src.resize(static_cast<size_t>(take.num_frames));
        for (int f = 0; f < take.num_frames; ++f) take.dtw_map_src[static_cast<size_t>(f)] = static_cast<float>(f);
    }
    render_take(take, guide, root_pc, scale_kind);
}

void align_take_to_guide(Take& take, const Take& guide, int64_t range_start, int64_t range_end) {
    ensure_blood_thread();
    if (take.is_guide || !take.align_enabled || take.num_frames < 8 || guide.num_frames < 8) {
        take.dtw_map_src.resize(static_cast<size_t>(take.num_frames));
        for (int f = 0; f < take.num_frames; ++f) take.dtw_map_src[f] = static_cast<float>(f);
        return;
    }

    const int M = guide.num_frames;
    const int N = take.num_frames;
    take.dtw_map_src.resize(static_cast<size_t>(M));
    for (int f = 0; f < M; ++f) {
        take.dtw_map_src[f] = std::clamp(static_cast<float>(f), 0.0f, static_cast<float>(N - 1));
    }

    // Preserve any user-manual pins before updating auto warp pins
    std::vector<WarpPin> manual_pins;
    for (const auto& p : take.warp_pins) {
        if (p.user_manual) manual_pins.push_back(p);
    }

    // Compute active non-silent clip frame bounds (prefer explicit clip_start_sample..clip_end_sample)
    auto active_clip_frames = [](const Take& tk) -> std::pair<int, int> {
        const int n_f = tk.num_frames;
        if (n_f <= 0) return {0, 0};
        if (tk.clip_end_sample > tk.clip_start_sample) {
            int f0 = std::clamp(static_cast<int>(tk.clip_start_sample / HOP_SAMPLES), 0, n_f);
            int f1 = std::clamp(static_cast<int>((tk.clip_end_sample + HOP_SAMPLES - 1) / HOP_SAMPLES), f0, n_f);
            return {f0, f1};
        }
        if (!tk.raw_audio.empty()) {
            const int64_t rn = static_cast<int64_t>(tk.raw_audio.size());
            int64_t first = -1;
            int64_t last = -1;
            for (int64_t i = 0; i < rn; ++i) {
                if (std::fabs(tk.raw_audio[static_cast<size_t>(i)]) > 1e-5f) {
                    first = i;
                    break;
                }
            }
            if (first >= 0) {
                for (int64_t i = rn - 1; i >= first; --i) {
                    if (std::fabs(tk.raw_audio[static_cast<size_t>(i)]) > 1e-5f) {
                        last = i;
                        break;
                    }
                }
                int f0 = std::clamp(static_cast<int>(first / HOP_SAMPLES), 0, n_f);
                int f1 = std::clamp(static_cast<int>((last + HOP_SAMPLES) / HOP_SAMPLES), f0, n_f);
                return {f0, f1};
            }
        }
        if (!tk.rms_db.empty()) {
            int f0 = -1;
            int f1 = -1;
            const int lim = std::min(n_f, static_cast<int>(tk.rms_db.size()));
            for (int f = 0; f < lim; ++f) {
                if (tk.rms_db[static_cast<size_t>(f)] > -100.0f) {
                    if (f0 < 0) f0 = f;
                    f1 = f + 1;
                }
            }
            if (f0 >= 0) return {f0, f1};
        }
        return {0, n_f};
    };

    // Determine active frame scope intersected with take & guide active clip bounds
    int scope_f0 = 0;
    int scope_f1 = M;
    if (range_end > range_start) {
        scope_f0 = std::clamp(static_cast<int>(range_start / HOP_SAMPLES), 0, M);
        scope_f1 = std::clamp(static_cast<int>(range_end / HOP_SAMPLES), scope_f0, M);
    }
    const auto [t_f0, t_f1] = active_clip_frames(take);
    const auto [g_f0, g_f1] = active_clip_frames(guide);
    const int ov_f0 = std::max({scope_f0, t_f0, g_f0});
    const int ov_f1 = std::min({scope_f1, t_f1, g_f1, M, N});
    const bool has_overlap = (ov_f1 - ov_f0 >= 8);

    if (has_overlap) {
        const int max_shift = 72; // +/- 360 ms search window!
        // Keep pre-punch silence [0, t_f0) and post-punch silence [t_f1, M) untouched 1:1 identity,
        // while allowing active-phrase lookahead/lookbehind up to max_shift past g_f1 / before g_f0
        // (and within [t_f0, t_f1)) so late trailing consonants (e.g. +60..+220ms 'S'/'T') pull back cleanly.
        const int lim = std::min(M, N);
        const int win_f0 = std::clamp(std::max({scope_f0, t_f0, g_f0 - max_shift}), 0, lim);
        const int win_f1 = std::clamp(std::min({scope_f1, t_f1, g_f1 + max_shift, lim}), win_f0, lim);
        const int src_corr_hi = (t_f1 >= g_f1) ? std::min(N, win_f1 + max_shift) : win_f1;

        // Phrase-by-phrase Blood DTW inside active alignment window [win_f0, win_f1)
        auto phrases = detect_active_phrases(guide, 22, 55);
        if (phrases.empty()) {
            phrases.push_back({win_f0, win_f1});
        }

        constexpr size_t FEAT_DIM = 8;
        const float feat_w[FEAT_DIM] = {1.85f, 0.45f, 0.55f, 2.35f, 1.35f, 1.65f, 1.40f, 0.85f};
        auto normalize_phrase_feats = [&](std::vector<float>& fbuf, int n_fr) {
            if (n_fr < 4) return;
            for (size_t c = 0; c < FEAT_DIM; ++c) {
                double mean = 0.0;
                for (int f = 0; f < n_fr; ++f) mean += fbuf[static_cast<size_t>(f) * FEAT_DIM + c];
                mean /= static_cast<double>(n_fr);
                double var = 0.0;
                for (int f = 0; f < n_fr; ++f) {
                    double d = fbuf[static_cast<size_t>(f) * FEAT_DIM + c] - mean;
                    var += d * d;
                }
                double sd = std::sqrt(var / static_cast<double>(n_fr));
                float inv_sd = (sd > 1e-5) ? static_cast<float>(1.0 / sd) : 0.0f;
                for (int f = 0; f < n_fr; ++f) {
                    fbuf[static_cast<size_t>(f) * FEAT_DIM + c] =
                        static_cast<float>(fbuf[static_cast<size_t>(f) * FEAT_DIM + c] - mean) * inv_sd * feat_w[c];
                }
            }
        };

        const float win_lo_f = static_cast<float>(win_f0);
        // Allow trailing clamping to step onto the first ZONE_SILENCE frame past t_f1 when take runs
        // to/past g_f1, so render_take's consonant run stops cleanly at guide's ending instead of
        // stretching the final consonant frame across the trailing gap (e.g. Gate 2 +60..+220ms 'S').
        int tail_sil_f = (t_f1 >= g_f1) ? std::min(N - 1, win_f1) : std::max(win_f0, win_f1 - 1);
        if (t_f1 >= g_f1) {
            const int tail_lim = std::min(N - 1, win_f1 + 8);
            while (tail_sil_f < tail_lim && take.zones[static_cast<size_t>(tail_sil_f)] == ZONE_CONSONANT) {
                ++tail_sil_f;
            }
        }
        const float win_hi_f = static_cast<float>(std::max(win_f0, tail_sil_f));
        std::vector<uint8_t> covered(static_cast<size_t>(M), 0u);
        for (const auto& ph : phrases) {
            int r0 = std::max(win_f0, ph.start_frame);
            int r1 = std::min(win_f1, ph.end_frame);
            int rlen = r1 - r0;
            if (rlen < 8) continue;

            int left_pad = (ph.start_frame <= g_f0) ? max_shift : 16;
            int right_pad = (ph.end_frame >= g_f1) ? max_shift : 16;
            int w0 = std::max(win_f0, r0 - left_pad);
            int w1 = std::min(win_f1, r1 + right_pad);
            int wlen = w1 - w0;
            if (wlen < 8) continue;

            std::vector<float> ref_f(guide.features.begin() + static_cast<ptrdiff_t>(w0) * FEAT_DIM,
                                     guide.features.begin() + static_cast<ptrdiff_t>(w1) * FEAT_DIM);
            std::vector<float> src_f(take.features.begin() + static_cast<ptrdiff_t>(w0) * FEAT_DIM,
                                     take.features.begin() + static_cast<ptrdiff_t>(w1) * FEAT_DIM);
            std::vector<uint8_t> ref_z(guide.zones.begin() + w0, guide.zones.begin() + w1);
            std::vector<uint8_t> src_z(take.zones.begin() + w0, take.zones.begin() + w1);

            // Phrase-local feature standardization equalizes Verse/Build/Drop dynamics & chest/falsetto balance
            normalize_phrase_feats(ref_f, wlen);
            normalize_phrase_feats(src_f, wlen);

            std::vector<float> local_map(static_cast<size_t>(wlen), 0.0f);
            uint64_t ok = nova_align_solve_dtw(
                ref_f.data(), ref_f.size(), static_cast<uint64_t>(wlen),
                src_f.data(), src_f.size(), static_cast<uint64_t>(wlen),
                ref_z.data(), ref_z.size(),
                src_z.data(), src_z.size(),
                max_shift,
                take.consonant_tightness,
                take.vowel_tightness,
                local_map.data(), local_map.size()
            );
            if (ok == static_cast<uint64_t>(wlen)) {
                for (int k = 0; k < wlen; ++k) {
                    take.dtw_map_src[static_cast<size_t>(w0 + k)] = std::clamp(
                        static_cast<float>(w0) + local_map[static_cast<size_t>(k)],
                        win_lo_f,
                        win_hi_f
                    );
                    covered[static_cast<size_t>(w0 + k)] = 1u;
                }
            }
        }

        // Smoothly bridge uncovered silence gaps strictly inside [win_f0, win_f1)
        {
            int i = win_f0;
            while (i < win_f1) {
                if (covered[static_cast<size_t>(i)]) { ++i; continue; }
                int g0 = i;
                while (i < win_f1 && !covered[static_cast<size_t>(i)]) ++i;
                int g1 = i;
                if (g0 > win_f0 && g1 < win_f1) {
                    float y0 = take.dtw_map_src[static_cast<size_t>(g0 - 1)];
                    float y1 = take.dtw_map_src[static_cast<size_t>(g1)];
                    float span = static_cast<float>(g1 - g0 + 1);
                    for (int k = g0; k < g1; ++k) {
                        float u = static_cast<float>(k - g0 + 1) / span;
                        take.dtw_map_src[static_cast<size_t>(k)] = std::clamp(y0 + u * (y1 - y0), win_lo_f, win_hi_f);
                    }
                }
            }
            for (int f = win_f0 + 1; f < win_f1; ++f) {
                if (take.dtw_map_src[static_cast<size_t>(f)] < take.dtw_map_src[static_cast<size_t>(f - 1)]) {
                    take.dtw_map_src[static_cast<size_t>(f)] = take.dtw_map_src[static_cast<size_t>(f - 1)];
                }
            }
        }

        // Post-DTW 2-Pass Median-Filtered Coarse-to-Fine Multi-Cue Anchor Refinement inside [win_f0, win_f1)
        if (take.vowel_tightness > 0.20f || take.consonant_tightness > 0.20f) {
            std::vector<float> e_ref(static_cast<size_t>(M), 0.0f), d_ref(static_cast<size_t>(M), 0.0f);
            std::vector<float> f_ref(static_cast<size_t>(M), 0.0f), t_ref(static_cast<size_t>(M), 0.0f);
            std::vector<float> e_src(static_cast<size_t>(N), 0.0f), d_src(static_cast<size_t>(N), 0.0f);
            std::vector<float> f_src(static_cast<size_t>(N), 0.0f), t_src(static_cast<size_t>(N), 0.0f);
            for (int f = 0; f < M; ++f) {
                e_ref[static_cast<size_t>(f)] = db_to_lin(guide.rms_db[static_cast<size_t>(f)]);
                if (f > 0) d_ref[static_cast<size_t>(f)] = std::max(0.0f, e_ref[static_cast<size_t>(f)] - e_ref[static_cast<size_t>(f - 1)]);
                f_ref[static_cast<size_t>(f)] = guide.features[static_cast<size_t>(f) * FEAT_DIM + 6];
                t_ref[static_cast<size_t>(f)] = guide.features[static_cast<size_t>(f) * FEAT_DIM + 7];
            }
            for (int f = 0; f < N; ++f) {
                e_src[static_cast<size_t>(f)] = db_to_lin(take.rms_db[static_cast<size_t>(f)]);
                if (f > 0) d_src[static_cast<size_t>(f)] = std::max(0.0f, e_src[static_cast<size_t>(f)] - e_src[static_cast<size_t>(f - 1)]);
                f_src[static_cast<size_t>(f)] = take.features[static_cast<size_t>(f) * FEAT_DIM + 6];
                t_src[static_cast<size_t>(f)] = take.features[static_cast<size_t>(f) * FEAT_DIM + 7];
            }

            auto run_anchor_pass = [&](int hw, int step, int sr, float min_c) {
                std::vector<int> xs;
                std::vector<float> shifts;
                int lo_c = win_f0 + hw;
                int hi_c = win_f1 - hw;
                for (int c = lo_c; c < hi_c; c += step) {
                    int w0 = c - hw;
                    int w1 = c + hw;
                    int wlen = w1 - w0;
                    float pk = 0.0f;
                    double mr = 0.0, mf_r = 0.0, mt_r = 0.0;
                    for (int k = 0; k < wlen; ++k) {
                        size_t idx = static_cast<size_t>(w0 + k);
                        float v = e_ref[idx];
                        if (v > pk) pk = v;
                        mr += v;
                        mf_r += f_ref[idx];
                        mt_r += t_ref[idx];
                    }
                    if (pk < 0.016f) continue;
                    mr /= static_cast<double>(wlen);
                    mf_r /= static_cast<double>(wlen);
                    mt_r /= static_cast<double>(wlen);
                    double var_r = 0.0, var_fr = 0.0, var_tr = 0.0;
                    for (int k = 0; k < wlen; ++k) {
                        size_t idx = static_cast<size_t>(w0 + k);
                        double dv = e_ref[idx] - mr;
                        double df = f_ref[idx] - mf_r;
                        double dt = t_ref[idx] - mt_r;
                        var_r += dv * dv;
                        var_fr += df * df;
                        var_tr += dt * dt;
                    }
                    double rms_sd = std::sqrt(var_r / wlen);
                    double tilt_sd = std::sqrt(var_tr / wlen);
                    bool has_rms = (rms_sd >= 0.007);
                    bool has_spec = (tilt_sd >= 0.30 && var_fr > 1e-4);
                    if (!has_rms && !has_spec) continue;

                    int j0 = static_cast<int>(std::round(take.dtw_map_src[static_cast<size_t>(c)]));
                    int best_l = 0;
                    float best_sc = -1e9f;
                    float best_raw_c = -1e9f;
                    for (int l = -sr; l <= sr; ++l) {
                        int s0 = j0 - hw + l;
                        if (s0 < win_f0 || s0 + wlen > src_corr_hi) continue;
                        double ms = 0.0, mf_s = 0.0, mt_s = 0.0;
                        for (int k = 0; k < wlen; ++k) {
                            size_t sidx = static_cast<size_t>(s0 + k);
                            ms += e_src[sidx];
                            mf_s += f_src[sidx];
                            mt_s += t_src[sidx];
                        }
                        ms /= static_cast<double>(wlen);
                        mf_s /= static_cast<double>(wlen);
                        mt_s /= static_cast<double>(wlen);
                        double dot_e = 0.0, ns = 1e-12;
                        double dot_d = 0.0, ndr = 1e-12, nds = 1e-12;
                        double dot_f = 0.0, nfs = 1e-12;
                        double dot_t = 0.0, nts = 1e-12;
                        for (int k = 0; k < wlen; ++k) {
                            size_t ridx = static_cast<size_t>(w0 + k);
                            size_t sidx = static_cast<size_t>(s0 + k);
                            double er = e_ref[ridx] - mr;
                            double es = e_src[sidx] - ms;
                            dot_e += er * es;
                            ns += es * es;
                            double dr = d_ref[ridx];
                            double ds = d_src[sidx];
                            dot_d += dr * ds;
                            ndr += dr * dr;
                            nds += ds * ds;
                            double fr = f_ref[ridx] - mf_r;
                            double fs = f_src[sidx] - mf_s;
                            dot_f += fr * fs;
                            nfs += fs * fs;
                            double tr = t_ref[ridx] - mt_r;
                            double ts = t_src[sidx] - mt_s;
                            dot_t += tr * ts;
                            nts += ts * ts;
                        }
                        double ce = (var_r > 1e-10) ? (dot_e / std::sqrt(var_r * ns)) : 0.0;
                        double cd = dot_d / std::sqrt(ndr * nds);
                        double cf = (var_fr > 1e-10) ? (dot_f / std::sqrt(var_fr * nfs)) : 0.0;
                        double ct = (var_tr > 1e-10) ? (dot_t / std::sqrt(var_tr * nts)) : 0.0;
                        float raw_c = has_rms
                            ? static_cast<float>(0.44 * ce + 0.28 * cd + 0.14 * cf + 0.14 * ct)
                            : static_cast<float>(0.50 * cf + 0.50 * ct);
                        float sc = raw_c - 0.0008f * std::abs(static_cast<float>(j0 + l - c));
                        if (sc > best_sc) {
                            best_sc = sc;
                            best_raw_c = raw_c;
                            best_l = l;
                        }
                    }
                    if (best_raw_c >= min_c) {
                        xs.push_back(c);
                        shifts.push_back(static_cast<float>(j0 + best_l - c));
                    }
                }
                if (xs.size() < 2) return;

                std::vector<float> med = shifts;
                for (size_t k = 1; k + 1 < shifts.size(); ++k) {
                    if (xs[k + 1] - xs[k - 1] <= step * 6) {
                        float a = shifts[k - 1], b = shifts[k], c = shifts[k + 1];
                        if (a > b) std::swap(a, b);
                        if (b > c) std::swap(b, c);
                        if (a > b) std::swap(a, b);
                        med[k] = b;
                    }
                }

                size_t seg = 0;
                for (int f = win_f0; f < win_f1; ++f) {
                    float ref_shift = 0.0f;
                    if (f <= xs.front()) {
                        ref_shift = med.front();
                    } else if (f >= xs.back()) {
                        ref_shift = med.back();
                    } else {
                        while (seg + 1 < xs.size() && xs[seg + 1] < f) ++seg;
                        float u = static_cast<float>(f - xs[seg]) / static_cast<float>(std::max(1, xs[seg + 1] - xs[seg]));
                        ref_shift = med[seg] + u * (med[seg + 1] - med[seg]);
                    }
                    bool is_c = (guide.zones[static_cast<size_t>(f)] == ZONE_CONSONANT);
                    float alpha = std::clamp(is_c ? take.consonant_tightness : take.vowel_tightness, 0.0f, 1.0f);
                    float ad = std::abs(ref_shift);
                    float lin_res = (1.0f - alpha) * ad;
                    float max_res = (1.0f - alpha) * 4.0f;
                    float blend = std::clamp((alpha - 0.35f) / 0.45f, 0.0f, 1.0f);
                    float resid = lin_res * (1.0f - blend) + std::min(lin_res, max_res) * blend;
                    float mag = std::max(0.0f, ad - resid);
                    float eff = (ref_shift >= 0.0f) ? mag : -mag;
                    take.dtw_map_src[static_cast<size_t>(f)] = std::clamp(
                        static_cast<float>(f) + eff, win_lo_f, win_hi_f);
                }

                for (int f = win_f0 + 1; f < win_f1; ++f) {
                    float prev = take.dtw_map_src[static_cast<size_t>(f - 1)];
                    int prev_u = std::clamp(static_cast<int>(prev), 0, N - 1);
                    float delta = take.dtw_map_src[static_cast<size_t>(f)] - prev;
                    if (take.zones[static_cast<size_t>(prev_u)] == ZONE_CONSONANT) {
                        delta = 1.0f;
                    } else if (guide.zones[static_cast<size_t>(f)] == ZONE_SILENCE) {
                        delta = std::clamp(delta, 0.0f, 3.0f);
                    } else {
                        delta = std::clamp(delta, 0.56f, 1.78f);
                    }
                    take.dtw_map_src[static_cast<size_t>(f)] = std::clamp(prev + delta, win_lo_f, win_hi_f);
                }
            };

            // Pass 1: 450 ms coarse phrase lock (+/- 220 ms around DTW map)
            run_anchor_pass(45, 18, 44, 0.58f);
            // Pass 2: 280 ms fine syllable/consonant lock (+/- 60 ms)
            run_anchor_pass(28, 12, 12, 0.66f);
        }
    }

    // Apply user-manual WarpPin overrides via exact piecewise-linear interpolation (no Gaussian smudge!)
    if (!manual_pins.empty()) {
        std::stable_sort(manual_pins.begin(), manual_pins.end(),
                         [](const WarpPin& a, const WarpPin& b) {
                             if (a.dst_sample != b.dst_sample) return a.dst_sample < b.dst_sample;
                             return a.user_manual && !b.user_manual;
                         });
        std::vector<WarpPin> clean_manual;
        clean_manual.reserve(manual_pins.size());
        const int64_t max_dst_s = static_cast<int64_t>(M) * HOP_SAMPLES;
        const int64_t max_src_s = static_cast<int64_t>(N) * HOP_SAMPLES;
        for (const auto& mp : manual_pins) {
            if (!clean_manual.empty() && mp.dst_sample - clean_manual.back().dst_sample < HOP_SAMPLES) {
                continue;
            }
            WarpPin cp = mp;
            cp.dst_sample = std::clamp<int64_t>(cp.dst_sample, 0, max_dst_s);
            cp.src_sample = std::clamp<int64_t>(cp.src_sample, 0, max_src_s);
            clean_manual.push_back(cp);
        }
        manual_pins = std::move(clean_manual);

        if (!has_overlap) {
            take.warp_pins = manual_pins;
            rebuild_dtw_map_from_warp_pins(take);
            take.dirty_render = true;
            return;
        }

        bool all_inside = true;
        for (const auto& mp : manual_pins) {
            int df = static_cast<int>(mp.dst_sample / HOP_SAMPLES);
            float sf = static_cast<float>(mp.src_sample) / static_cast<float>(HOP_SAMPLES);
            if (df < ov_f0 || df >= ov_f1 || sf < static_cast<float>(ov_f0) || sf > static_cast<float>(ov_f1 - 1)) {
                all_inside = false;
                break;
            }
        }
        const int def_f0 = all_inside ? ov_f0 : 0;
        const int def_f1 = all_inside ? ov_f1 : M;
        const float val_lo = all_inside ? static_cast<float>(ov_f0) : 0.0f;
        const float val_hi = all_inside ? static_cast<float>(ov_f1 - 1) : static_cast<float>(N - 1);

        std::vector<float> base_dtw = take.dtw_map_src;
        struct DeltaAnchor { int dst_f; float delta; };
        std::vector<DeltaAnchor> anchors;
        anchors.reserve(manual_pins.size() + 2);
        anchors.push_back({def_f0, 0.0f});
        for (const auto& mp : manual_pins) {
            int dst_f = std::clamp(static_cast<int>(mp.dst_sample / HOP_SAMPLES), def_f0, std::max(def_f0, def_f1 - 1));
            float target_src_f = std::clamp(static_cast<float>(mp.src_sample) / static_cast<float>(HOP_SAMPLES), val_lo, val_hi);
            float delta = target_src_f - base_dtw[static_cast<size_t>(dst_f)];
            if (anchors.back().dst_f == dst_f) {
                anchors.back().delta = delta;
            } else {
                anchors.push_back({dst_f, delta});
            }
        }
        if (anchors.back().dst_f < def_f1 - 1) {
            anchors.push_back({def_f1 - 1, 0.0f});
        }
        for (size_t ai = 0; ai + 1 < anchors.size(); ++ai) {
            int f0 = anchors[ai].dst_f;
            int f1 = anchors[ai + 1].dst_f;
            float d0 = anchors[ai].delta;
            float d1 = anchors[ai + 1].delta;
            if (f1 <= f0) {
                take.dtw_map_src[static_cast<size_t>(f0)] = std::clamp(base_dtw[static_cast<size_t>(f0)] + d0, val_lo, val_hi);
                continue;
            }
            for (int f = f0; f <= f1 && f < def_f1; ++f) {
                float u = static_cast<float>(f - f0) / static_cast<float>(f1 - f0);
                float d = d0 + u * (d1 - d0);
                take.dtw_map_src[static_cast<size_t>(f)] = std::clamp(base_dtw[static_cast<size_t>(f)] + d, val_lo, val_hi);
            }
        }
        for (int f = def_f0 + 1; f < def_f1; ++f) {
            if (take.dtw_map_src[static_cast<size_t>(f)] < take.dtw_map_src[static_cast<size_t>(f - 1)]) {
                take.dtw_map_src[static_cast<size_t>(f)] = take.dtw_map_src[static_cast<size_t>(f - 1)];
            }
        }
    }

    // Rebuild visual warp pins (auto pins strictly within overlap + preserved manual pins)
    take.warp_pins = manual_pins;
    if (has_overlap) {
        for (int f = std::max(1, ov_f0); f < ov_f1; ++f) {
            bool word_onset = (guide.zones[f - 1] == ZONE_SILENCE || guide.zones[f - 1] == ZONE_BREATH) &&
                              (guide.zones[f] == ZONE_VOWEL || guide.zones[f] == ZONE_CONSONANT);
            bool cons_onset = (guide.zones[f - 1] == ZONE_VOWEL && guide.zones[f] == ZONE_CONSONANT);
            if (word_onset || cons_onset) {
                int64_t dst_samp = static_cast<int64_t>(f) * HOP_SAMPLES;
                int64_t src_samp = static_cast<int64_t>(std::round(take.dtw_map_src[f] * HOP_SAMPLES));
                bool too_close = false;
                for (const auto& ep : take.warp_pins) {
                    if (std::abs(ep.dst_sample - dst_samp) < SAMPLE_RATE / 14) {
                        too_close = true;
                        break;
                    }
                }
                if (!too_close) {
                    WarpPin pin;
                    pin.src_sample = src_samp;
                    pin.dst_sample = dst_samp;
                    pin.zone_kind = guide.zones[f];
                    pin.user_manual = false;
                    take.warp_pins.push_back(pin);
                }
            }
        }
    }
    std::sort(take.warp_pins.begin(), take.warp_pins.end(),
              [](const WarpPin& a, const WarpPin& b) { return a.dst_sample < b.dst_sample; });

    take.dirty_render = true;
}

void compute_edited_pitch_contour(Take& take, const Take* guide, int32_t root_pc, int32_t scale_kind) {
    ensure_blood_thread();
    take.edited_midi = take.smooth_midi;
    if (take.num_frames <= 0) return;

    const float detune_st = take.micro_detune_cents / 100.0f;

    for (const auto& blob : take.blobs) {
        int s = std::clamp(blob.start_frame, 0, take.num_frames);
        int e = std::clamp(blob.end_frame, s, take.num_frames);
        int len = e - s;
        if (len <= 0) continue;

        // Bidirectional per-blob vs take-wide parameter resolution:
        // When custom_pitch_params==true (per-blob / selection edit), use blob.* directly (0..100% / 0..200% bidirectional!).
        float snap_pct = blob.custom_pitch_params
            ? std::clamp(blob.pitch_snap_pct, 0.0f, 100.0f) * 0.01f
            : std::clamp(std::max(blob.pitch_snap_pct, take.pitch_correct_pct), 0.0f, 100.0f) * 0.01f;
        float drift_pct = blob.custom_pitch_params
            ? std::clamp(blob.drift_smooth_pct, 0.0f, 100.0f) * 0.01f
            : std::clamp(std::max(blob.drift_smooth_pct, take.pitch_drift_pct), 0.0f, 100.0f) * 0.01f;
        float vib_scale = blob.custom_pitch_params
            ? std::clamp(blob.vibrato_scale_pct / 100.0f, 0.0f, 2.5f)
            : std::clamp((blob.vibrato_scale_pct / 100.0f) * (take.vibrato_scale_pct / 100.0f), 0.0f, 2.5f);
        float vib_add_c = blob.custom_pitch_params ? blob.vib_add_depth_c : std::max(blob.vib_add_depth_c, take.vib_add_depth_c);
        float vib_rate = (blob.vib_add_depth_c > 0.1f || blob.custom_pitch_params) ? blob.vib_add_rate_hz : take.vib_add_rate_hz;
        float vib_delay_s = ((blob.vib_add_depth_c > 0.1f || blob.custom_pitch_params) ? blob.vib_add_delay_ms : take.vib_add_delay_ms) * 0.001f;

        // Target center pitch: optionally snap to key/scale, apply harmony mode, plus user manual blob drag
        float base_center = blob.orig_midi;
        float snapped_center = nova_align_snap_midi(base_center, root_pc, scale_kind);
        float target_center = base_center + snap_pct * (snapped_center - base_center);

        // Apply harmony transposition (diatonic interval in active project key/scale!)
        if (take.harmony_mode != HARM_UNISON) {
            target_center = nova_align_harmony_midi(target_center, root_pc, scale_kind, take.harmony_mode);
        }
        target_center += blob.pitch_offset_st + detune_st;

        // Zero-phase 2nd-order Butterworth filtfilt @ fc = 2.6 Hz (fs = 200 Hz, -24 dB/oct, exact 0-deg phase!):
        // Decomposes p(t) = center + slow_drift(<2.6 Hz) + vibrato(4.5-8 Hz) with reflected edge padding!
        std::vector<float> dev(static_cast<size_t>(len), 0.0f);
        int first_v = -1, last_v_idx = -1;
        for (int k = 0; k < len; ++k) {
            float o = take.smooth_midi[static_cast<size_t>(s + k)];
            if (o > 24.0f) {
                dev[static_cast<size_t>(k)] = o - blob.orig_midi;
                if (first_v < 0) first_v = k;
                if (last_v_idx >= 0 && k > last_v_idx + 1) {
                    float v0 = dev[static_cast<size_t>(last_v_idx)];
                    float v1 = dev[static_cast<size_t>(k)];
                    for (int j = last_v_idx + 1; j < k; ++j) {
                        float u = static_cast<float>(j - last_v_idx) / static_cast<float>(k - last_v_idx);
                        dev[static_cast<size_t>(j)] = v0 + (v1 - v0) * u;
                    }
                }
                last_v_idx = k;
            }
        }
        if (first_v > 0) {
            for (int k = 0; k < first_v; ++k) dev[static_cast<size_t>(k)] = dev[static_cast<size_t>(first_v)];
        }
        if (last_v_idx >= 0 && last_v_idx + 1 < len) {
            for (int k = last_v_idx + 1; k < len; ++k) dev[static_cast<size_t>(k)] = dev[static_cast<size_t>(last_v_idx)];
        }

        std::vector<float> slow_drift(static_cast<size_t>(len), 0.0f);
        if (len >= 24 && first_v >= 0) {
            const float K = std::tan(PI_F * 2.6f * HOP_SEC);
            constexpr float Q = 0.70710678f;
            const float norm = 1.0f / (1.0f + K / Q + K * K);
            const float b0 = K * K * norm;
            const float b1 = 2.0f * b0;
            const float b2 = b0;
            const float a1 = 2.0f * (K * K - 1.0f) * norm;
            const float a2 = (1.0f - K / Q + K * K) * norm;

            const int pad = std::min(len - 1, 40);
            const int plen = len + 2 * pad;
            std::vector<float> buf(static_cast<size_t>(plen), 0.0f);
            for (int i = 0; i < pad; ++i) {
                buf[static_cast<size_t>(i)] = 2.0f * dev[0] - dev[static_cast<size_t>(pad - i)];
            }
            for (int i = 0; i < len; ++i) {
                buf[static_cast<size_t>(pad + i)] = dev[static_cast<size_t>(i)];
            }
            for (int i = 0; i < pad; ++i) {
                buf[static_cast<size_t>(pad + len + i)] = 2.0f * dev[static_cast<size_t>(len - 1)] - dev[static_cast<size_t>(len - 2 - i)];
            }

            std::vector<float> fwd(static_cast<size_t>(plen), 0.0f);
            float dc0 = buf[0];
            float z1 = dc0 * (1.0f - b0);
            float z2 = dc0 * (b2 - a2);
            for (int i = 0; i < plen; ++i) {
                float x = buf[static_cast<size_t>(i)];
                float y = b0 * x + z1;
                z1 = b1 * x - a1 * y + z2;
                z2 = b2 * x - a2 * y;
                fwd[static_cast<size_t>(i)] = y;
            }
            float dc1 = fwd[static_cast<size_t>(plen - 1)];
            z1 = dc1 * (1.0f - b0);
            z2 = dc1 * (b2 - a2);
            for (int i = plen - 1; i >= 0; --i) {
                float x = fwd[static_cast<size_t>(i)];
                float y = b0 * x + z1;
                z1 = b1 * x - a1 * y + z2;
                z2 = b2 * x - a2 * y;
                if (i >= pad && i < pad + len) {
                    slow_drift[static_cast<size_t>(i - pad)] = y;
                }
            }
        } else {
            float mid_t = static_cast<float>(len - 1) * 0.5f;
            float slope_st = (blob.drift_cents * 0.01f) / std::max(1.0f, static_cast<float>(len));
            for (int k = 0; k < len; ++k) {
                slow_drift[static_cast<size_t>(k)] = slope_st * (static_cast<float>(k) - mid_t);
            }
        }

        std::vector<float> mod_raw(static_cast<size_t>(len), 0.0f);
        for (int k = 0; k < len; ++k) {
            mod_raw[static_cast<size_t>(k)] = dev[static_cast<size_t>(k)] - slow_drift[static_cast<size_t>(k)];
        }
        std::vector<float> mod_use = mod_raw;
        if (vib_scale > 1.2f && len >= 3) {
            for (int k = 1; k + 1 < len; ++k) {
                mod_use[static_cast<size_t>(k)] = 0.25f * mod_raw[static_cast<size_t>(k - 1)]
                                                + 0.50f * mod_raw[static_cast<size_t>(k)]
                                                + 0.25f * mod_raw[static_cast<size_t>(k + 1)];
            }
        }

        for (int k = 0; k < len; ++k) {
            int f = s + k;
            float orig = take.smooth_midi[f];
            if (orig <= 0.0f) continue;

            // Optionally copy Guide take's exact micro-pitch contour (for soulful unison/harmony lock!)
            if (take.match_guide_pitch && guide && !take.is_guide && f < guide->num_frames && guide->edited_midi[f] > 0.0f) {
                float gm = guide->edited_midi[f];
                if (take.harmony_mode != HARM_UNISON) {
                    gm = nova_align_harmony_midi(gm, root_pc, scale_kind, take.harmony_mode);
                }
                take.edited_midi[f] = gm + blob.pitch_offset_st + detune_st;
                continue;
            }

            // Decompose frame pitch into: target_center + slow_drift(<2.6Hz) + vibrato(4.5-8Hz)
            float new_drift = slow_drift[static_cast<size_t>(k)] * (1.0f - drift_pct);
            float new_vib = mod_use[static_cast<size_t>(k)] * vib_scale;

            // Add smooth organic vibrato bloom if requested!
            if (vib_add_c > 0.05f) {
                float time_s = static_cast<float>(k) * HOP_SEC;
                if (time_s > vib_delay_s) {
                    float bloom = std::clamp((time_s - vib_delay_s) / 0.14f, 0.0f, 1.0f);
                    float env = 0.5f * (1.0f - std::cos(PI_F * bloom));
                    new_vib += (vib_add_c * 0.01f) * env * std::sin(2.0f * PI_F * vib_rate * (time_s - vib_delay_s));
                }
            }

            take.edited_midi[f] = std::clamp(target_center + new_drift + new_vib, 24.0f, 108.0f);
        }
    }

    // Feature 3: Musical Pitch Transition / Scoop Glide between adjacent blobs!
    // Smoothly blends pitch shifts across consecutive blobs via raised-cosine S-curve
    // so pitch jumps sound naturally sung rather than hard-tuned/robotic.
    if (take.blobs.size() >= 2) {
        std::vector<float> orig_edited = take.edited_midi;
        for (size_t bi = 0; bi + 1 < take.blobs.size(); ++bi) {
            const auto& a = take.blobs[bi];
            const auto& b = take.blobs[bi + 1];
            int gap = b.start_frame - a.end_frame;
            if (gap < 0 || gap > 16) continue; // Only glide across touching/near-adjacent syllables (<= 80 ms)

            // Prefer explicit per-blob override if user changed it from default 35%, otherwise take-wide setting
            float tr_pct = (std::abs(b.transition_pct - 35.0f) > 0.5f)
                ? b.transition_pct
                : ((std::abs(a.transition_pct - 35.0f) > 0.5f) ? a.transition_pct : take.pitch_transition_pct);
            tr_pct = std::clamp(tr_pct, 0.0f, 100.0f);
            if (tr_pct < 0.5f) continue;

            int len_a = std::max(1, a.end_frame - a.start_frame);
            int len_b = std::max(1, b.end_frame - b.start_frame);
            int half_w = std::clamp(static_cast<int>(std::round(tr_pct * 0.12f)), 1, 14);
            int w_a = std::min(half_w, std::max(1, len_a / 2));
            int w_b = std::min(half_w, std::max(1, len_b / 2));

            int f_exit = std::clamp(a.end_frame - 1, 0, take.num_frames - 1);
            int f_enter = std::clamp(b.start_frame, 0, take.num_frames - 1);
            float p_a = orig_edited[static_cast<size_t>(f_exit)];
            float p_b = orig_edited[static_cast<size_t>(f_enter)];
            if (p_a <= 24.0f || p_b <= 24.0f) continue;

            int g_start = std::max(a.start_frame, a.end_frame - w_a);
            int g_end = std::min(b.end_frame, b.start_frame + w_b);
            int total_span = std::max(1, g_end - g_start);
            float p_start = orig_edited[static_cast<size_t>(g_start)];
            float p_end = orig_edited[static_cast<size_t>(std::clamp(g_end - 1, 0, take.num_frames - 1))];
            if (p_start <= 24.0f || p_end <= 24.0f) continue;

            // Blend weight scales with transition_pct so 35% gives a crisp 20ms natural scoop
            // and 100% gives a full 140ms velvety portamento!
            float blend_amt = std::clamp(tr_pct * 0.01f, 0.0f, 1.0f);
            for (int f = g_start; f < g_end; ++f) {
                if (take.edited_midi[static_cast<size_t>(f)] <= 24.0f) continue;
                float u = static_cast<float>(f - g_start) / static_cast<float>(total_span);
                float scurve = 0.5f * (1.0f - std::cos(PI_F * u));
                float glide_p = p_start + scurve * (p_end - p_start);
                take.edited_midi[static_cast<size_t>(f)] = std::clamp(
                    orig_edited[static_cast<size_t>(f)] * (1.0f - blend_amt) + glide_p * blend_amt,
                    24.0f, 108.0f
                );
            }
        }
    }
}

double resolve_transient_snap_grid_beats(float piano_roll_snap_beats) {
    if (piano_roll_snap_beats > 1e-4f) {
        return std::clamp(static_cast<double>(piano_roll_snap_beats), 0.0625, 1.0);
    }
    return 0.25; // Default 1/16 studio vocal pocket grid when Auto or Off
}

float effective_take_transient_snap_pct(const Session& session, const Take& take) {
    return std::clamp(take.custom_transient_snap ? take.transient_snap_pct : session.global_transient_snap_pct, 0.0f, 100.0f);
}

float effective_blob_transient_snap_pct(const Take& take, const PitchBlob& blob) {
    if (blob.custom_transient_snap) {
        return std::clamp(blob.transient_snap_pct, 0.0f, 100.0f);
    }
    float track_pct = take.custom_transient_snap ? take.transient_snap_pct : take.session_transient_snap_pct;
    return std::clamp(track_pct, 0.0f, 100.0f);
}

void sync_transient_snap_context(Session& session) {
    const double eff_bpm = std::max(40.0, session.bpm);
    const float eff_grid = static_cast<float>(resolve_transient_snap_grid_beats(session.vocal_guide.piano_roll_snap_beats));
    const float eff_global = std::clamp(session.global_transient_snap_pct, 0.0f, 100.0f);
    for (auto& tk : session.takes) {
        tk.grid_bpm = eff_bpm;
        tk.grid_timeline_start_beat = session.timeline_start_beat;
        tk.grid_snap_beats = eff_grid;
        tk.session_transient_snap_pct = eff_global;
    }
}

std::vector<EffectiveBlobTimeOffsets> compute_effective_blob_time_offsets(const Take& take) {
    std::vector<EffectiveBlobTimeOffsets> out(take.blobs.size());
    if (take.blobs.empty()) return out;

    const int n_frames = std::max(1, take.num_frames);
    const double spb = 60.0 / std::max(40.0, take.grid_bpm);
    const double grid_b = (take.grid_snap_beats > 1e-4f)
        ? std::clamp(static_cast<double>(take.grid_snap_beats), 0.0625, 1.0)
        : 0.25;
    const double max_pull_ms = std::min(95.0, grid_b * spb * 500.0);
    const double hop_ms = static_cast<double>(HOP_SEC) * 1000.0;

    for (size_t k = 0; k < take.blobs.size(); ++k) {
        const auto& b = take.blobs[k];
        auto& o = out[k];
        o.src_f0 = std::clamp((b.onset_start_frame >= 0) ? b.onset_start_frame : b.start_frame, 0, n_frames - 1);
        o.src_f1 = std::clamp((b.coda_end_frame > b.end_frame) ? b.coda_end_frame : b.end_frame, o.src_f0 + 1, n_frames);
        o.eff_snap_pct = effective_blob_transient_snap_pct(take, b);
        const float alpha = o.eff_snap_pct * 0.01f;

        if (alpha > 0.001f) {
            // Snap perceptual word onset (vowel P-center `b.start_frame`) & word release (`b.end_frame`) to beat grid!
            // BlobTimeMap translates leading consonants 1:1 ahead of `b.start_frame` so consonants stay razor crisp.
            double start_beat = take.grid_timeline_start_beat + (static_cast<double>(b.start_frame) * HOP_SEC) / spb;
            double end_beat = take.grid_timeline_start_beat + (static_cast<double>(b.end_frame) * HOP_SEC) / spb;
            double dur_beats = std::max(0.01, end_beat - start_beat);

            double snapped_s = std::round(start_beat / grid_b) * grid_b;
            double raw_s_ms = std::clamp((snapped_s - start_beat) * spb * 1000.0, -max_pull_ms, max_pull_ms);

            double raw_e_ms = raw_s_ms;
            if (dur_beats >= grid_b * 0.55) {
                double snapped_e = std::round(end_beat / grid_b) * grid_b;
                if (snapped_e <= snapped_s + grid_b * 0.35) {
                    snapped_e = snapped_s + grid_b;
                }
                raw_e_ms = std::clamp((snapped_e - end_beat) * spb * 1000.0, -max_pull_ms, max_pull_ms);
            }

            o.snap_start_ms = static_cast<float>(raw_s_ms * alpha);
            o.snap_end_ms = static_cast<float>(raw_e_ms * alpha);
        }

        o.start_offset_ms = std::clamp(b.time_start_offset_ms + o.snap_start_ms, -250.0f, 250.0f);
        o.end_offset_ms = std::clamp(b.time_end_offset_ms + o.snap_end_ms, -250.0f, 250.0f);

        int d_s = static_cast<int>(std::lround(static_cast<double>(o.start_offset_ms) / hop_ms));
        int d_e = static_cast<int>(std::lround(static_cast<double>(o.end_offset_ms) / hop_ms));
        int min_len = std::max(4, (o.src_f1 - o.src_f0) / 2);
        o.dst_f0 = std::clamp(o.src_f0 + d_s, 0, std::max(0, n_frames - min_len));
        o.dst_f1 = std::clamp(o.src_f1 + d_e, std::min(n_frames, o.dst_f0 + min_len), n_frames);
    }

    // Collision guard: adjacent words never overlap when tightening start/end edges
    for (size_t k = 0; k + 1 < out.size(); ++k) {
        auto& a = out[k];
        auto& b = out[k + 1];
        if (a.dst_f1 > b.dst_f0) {
            int mid = (a.dst_f1 + b.dst_f0) / 2;
            int min_a = std::min(n_frames, a.dst_f0 + 4);
            int max_b = std::max(0, b.dst_f1 - 4);
            int split = std::clamp(mid, min_a, std::max(min_a, max_b));
            a.dst_f1 = std::max(min_a, split);
            b.dst_f0 = std::min(max_b, std::max(a.dst_f1, split));
            a.end_offset_ms = static_cast<float>((a.dst_f1 - a.src_f1) * hop_ms);
            b.start_offset_ms = static_cast<float>((b.dst_f0 - b.src_f0) * hop_ms);
        }
    }
    return out;
}

void render_take(Take& take, const Take* guide, int32_t root_pc, int32_t scale_kind) {
    ensure_blood_thread();
    if (take.raw_audio.empty()) {
        take.rendered_audio.clear();
        take.raw_audio_snap.reset();
        take.rendered_audio_snap.reset();
        take.waveform_peaks.clear();
        take.dirty_render = false;
        return;
    }

    // 1. Update edited pitch contour from blobs & harmony settings
    compute_edited_pitch_contour(take, guide, root_pc, scale_kind);

    // 2. Step A — Pitch, Vibrato, Formant & Blob Gain synthesis on source audio (before time warp)
    std::vector<float> pitched_audio = take.raw_audio;

    // Polyphonic Guitar / Chord Path:
    //   1. Phase 2 Pitch-Informed Harmonic NMF + phase-locked STFT partial resynthesis
    //      (with pick-attack background ownership & natural decay ring-out!)
    //   2. Whole-chord RubberBand R3 Finer laminar pitch shift & gain!
    if (take.track_mode == TrackMode::GuitarPoly) {
        const int xfade = 288; // 6 ms equal-power crossfade
        for (const auto& cb : take.chords) {
            render_polyphonic_chord_nmf(pitched_audio, cb, SAMPLE_RATE, g_fftw_plan_mutex);
            if (std::abs(cb.pitch_shift_st) < 0.02f && std::abs(cb.gain_db) < 0.05f) continue;
            int s_samp = std::max(0, cb.start_frame * HOP_SAMPLES);
            int e_samp = std::min(static_cast<int>(pitched_audio.size()), cb.end_frame * HOP_SAMPLES + FFT_SIZE / 2);
            int rlen = e_samp - s_samp;
            if (rlen < 128) continue;
            float g_lin = db_to_lin(cb.gain_db);
            std::vector<float> shifted = (std::abs(cb.pitch_shift_st) >= 0.02f)
                ? stretch_poly_chord_rubberband(pitched_audio.data() + s_samp, rlen, rlen, cb.pitch_shift_st)
                : std::vector<float>(pitched_audio.begin() + s_samp, pitched_audio.begin() + e_samp);
            for (int i = 0; i < rlen; ++i) {
                float w = 1.0f;
                if (i < xfade) w = 0.5f * (1.0f - std::cos(PI_F * i / static_cast<float>(xfade)));
                if (i >= rlen - xfade) w = std::min(w, 0.5f * (1.0f - std::cos(PI_F * (rlen - 1 - i) / static_cast<float>(xfade))));
                pitched_audio[s_samp + i] = pitched_audio[s_samp + i] * (1.0f - w) + (shifted[i] * g_lin) * w;
            }
        }
    }

    const auto eff_time_offsets = (take.track_mode != TrackMode::GuitarPoly)
        ? compute_effective_blob_time_offsets(take)
        : std::vector<EffectiveBlobTimeOffsets>{};
    bool any_blob_time_warp = false;
    for (const auto& eo : eff_time_offsets) {
        if (eo.dst_f0 != eo.src_f0 || eo.dst_f1 != eo.src_f1) {
            any_blob_time_warp = true;
            break;
        }
    }

    bool needs_pitch_or_gain = (take.track_mode != TrackMode::GuitarPoly) && (
                               any_blob_time_warp
                            || (take.harmony_mode != HARM_UNISON)
                            || (std::abs(take.pitch_correct_pct) > 0.1f)
                            || (std::abs(take.pitch_drift_pct) > 0.1f)
                            || (std::abs(take.vibrato_scale_pct - 100.0f) > 0.5f)
                            || (take.vib_add_depth_c > 0.1f)
                            || (std::abs(take.formant_shift_st) > 0.05f)
                            || (std::abs(take.micro_detune_cents) > 0.2f)
                            || take.match_guide_pitch);
    if (!needs_pitch_or_gain && take.track_mode != TrackMode::GuitarPoly) {
        for (const auto& b : take.blobs) {
            if (std::abs(b.pitch_offset_st) > 0.01f || b.pitch_snap_pct > 0.1f ||
                b.drift_smooth_pct > 0.1f || std::abs(b.vibrato_scale_pct - 100.0f) > 0.5f ||
                b.vib_add_depth_c > 0.1f || std::abs(b.formant_shift_st) > 0.05f ||
                std::abs(b.gain_db) > 0.05f ||
                std::abs(b.time_start_offset_ms) > 1.0f || std::abs(b.time_end_offset_ms) > 1.0f) {
                needs_pitch_or_gain = true;
                break;
            }
        }
    }

    if (needs_pitch_or_gain && !take.blobs.empty()) {
        const int xfade = 192; // 4 ms click-free boundary crossfade
        // Group consecutive touching/split blobs (gap <= 2 frames = 10 ms) into ONE contiguous
        // TD-PSOLA synthesis span so split boundaries keep 100% glottal-pulse phase continuity (ZERO clicks!)
        size_t bi = 0;
        while (bi < take.blobs.size()) {
            size_t span_b0 = bi;
            size_t span_b1 = bi;
            while (span_b1 + 1 < take.blobs.size() &&
                   take.blobs[span_b1 + 1].start_frame <= take.blobs[span_b1].end_frame + 2) {
                ++span_b1;
            }

            int span_sf = take.blobs[span_b0].start_frame;
            int span_ef = take.blobs[span_b1].end_frame;
            int s_samp = std::max(0, span_sf * HOP_SAMPLES);
            int e_samp = std::min(static_cast<int>(take.raw_audio.size()), span_ef * HOP_SAMPLES + FFT_SIZE / 2);
            int rlen = e_samp - s_samp;

            if (rlen >= 64) {
                float max_st_diff = 0.0f;
                double shift_sum = 0.0;
                int shift_cnt = 0;
                for (int f = span_sf; f < span_ef && f < take.num_frames; ++f) {
                    if (take.smooth_midi[static_cast<size_t>(f)] > 0.0f && take.edited_midi[static_cast<size_t>(f)] > 0.0f) {
                        float d = take.edited_midi[static_cast<size_t>(f)] - take.smooth_midi[static_cast<size_t>(f)];
                        max_st_diff = std::max(max_st_diff, std::abs(d));
                        shift_sum += d;
                        ++shift_cnt;
                    }
                }
                float mean_shift_st = (shift_cnt > 0) ? static_cast<float>(shift_sum / shift_cnt) : 0.0f;

                double f_shift_sum = 0.0;
                double f_len_sum = 0.0;
                bool any_gain_change = false;
                for (size_t k = span_b0; k <= span_b1; ++k) {
                    const auto& kb = take.blobs[k];
                    double wlen = static_cast<double>(std::max(1, kb.end_frame - kb.start_frame));
                    float kf = kb.custom_pitch_params ? kb.formant_shift_st : (kb.formant_shift_st + take.formant_shift_st);
                    f_shift_sum += kf * wlen;
                    f_len_sum += wlen;
                    if (std::abs(kb.gain_db) > 0.05f) any_gain_change = true;
                }
                float f_shift = (f_len_sum > 0.0) ? static_cast<float>(f_shift_sum / f_len_sum) : take.formant_shift_st;
                if (take.auto_formant_harmony && std::abs(mean_shift_st) >= 3.5f) {
                    float sign = (mean_shift_st >= 0.0f) ? 1.0f : -1.0f;
                    f_shift += sign * std::clamp((std::abs(mean_shift_st) - 3.5f) * 0.18f, 0.0f, 2.0f);
                }

                std::vector<float> gain_env(static_cast<size_t>(rlen), 1.0f);
                if (any_gain_change) {
                    for (size_t k = span_b0; k <= span_b1; ++k) {
                        const auto& kb = take.blobs[k];
                        float gl = db_to_lin(kb.gain_db);
                        int ls0 = std::clamp(kb.start_frame * HOP_SAMPLES - s_samp, 0, rlen);
                        int ls1 = (k == span_b1) ? rlen : std::clamp(kb.end_frame * HOP_SAMPLES - s_samp, ls0, rlen);
                        for (int i = ls0; i < ls1; ++i) gain_env[static_cast<size_t>(i)] = gl;
                    }
                    if (span_b1 > span_b0) {
                        std::vector<float> sm = gain_env;
                        const int hw = 180;
                        double acc = 0.0;
                        int cnt = 0;
                        for (int i = 0; i < std::min(rlen, hw); ++i) { acc += gain_env[static_cast<size_t>(i)]; ++cnt; }
                        for (int i = 0; i < rlen; ++i) {
                            if (i + hw < rlen) { acc += gain_env[static_cast<size_t>(i + hw)]; ++cnt; }
                            if (i - hw - 1 >= 0) { acc -= gain_env[static_cast<size_t>(i - hw - 1)]; --cnt; }
                            sm[static_cast<size_t>(i)] = static_cast<float>(acc / std::max(1, cnt));
                        }
                        gain_env = std::move(sm);
                    }
                }

                if (max_st_diff > 0.015f || std::abs(f_shift) > 0.05f) {
                    std::vector<float> resyn;
                    if (max_st_diff > 0.015f) {
                        apply_td_psola_region(
                            take.raw_audio.data() + s_samp,
                            rlen,
                            take.smooth_midi,
                            take.edited_midi,
                            span_sf,
                            0.0f,
                            resyn
                        );
                    } else {
                        resyn.assign(take.raw_audio.data() + s_samp, take.raw_audio.data() + s_samp + rlen);
                    }

                    if (std::abs(f_shift) > 0.05f) {
                        vocal_dsp::apply_cepstral_formant_shift(
                            resyn, f_shift, take.edited_midi, span_sf, HOP_SAMPLES, SAMPLE_RATE, g_fftw_plan_mutex
                        );
                    }

                    if (rlen > xfade * 3) {
                        vocal_dsp::apply_commit_phase_alignment(
                            pitched_audio.data() + s_samp, resyn,
                            xfade / 2, rlen - xfade / 2, xfade / 2, 300
                        );
                    }

                    // Strict unvoiced sibilance & breath protection mask (+ intra-blob HF/voicing gate!)
                    std::vector<float> noise_mask = vocal_dsp::build_noise_protection_mask(
                        take.zones, span_sf, span_ef, HOP_SAMPLES, rlen, xfade,
                        &take.voiced_conf, &take.hf_ratio
                    );

                    for (int i = 0; i < rlen; ++i) {
                        float w = 1.0f;
                        if (i < xfade) w = 0.5f * (1.0f - std::cos(PI_F * i / static_cast<float>(xfade)));
                        if (i >= rlen - xfade) w = std::min(w, 0.5f * (1.0f - std::cos(PI_F * (rlen - 1 - i) / static_cast<float>(xfade))));
                        float eff_w = w * noise_mask[static_cast<size_t>(i)];
                        float g_lin = gain_env[static_cast<size_t>(i)];
                        float dry = pitched_audio[s_samp + i];
                        float orig_scaled = dry * (1.0f + w * (g_lin - 1.0f));
                        pitched_audio[s_samp + i] = orig_scaled * (1.0f - eff_w) + (resyn[i] * g_lin) * eff_w;
                    }
                } else if (any_gain_change) {
                    for (int i = 0; i < rlen; ++i) {
                        float w = 1.0f;
                        if (i < xfade) w = 0.5f * (1.0f - std::cos(PI_F * i / static_cast<float>(xfade)));
                        if (i >= rlen - xfade) w = std::min(w, 0.5f * (1.0f - std::cos(PI_F * (rlen - 1 - i) / static_cast<float>(xfade))));
                        float g_lin = gain_env[static_cast<size_t>(i)];
                        pitched_audio[s_samp + i] *= (1.0f + w * (g_lin - 1.0f));
                    }
                }
            }

            bi = span_b1 + 1;
        }

        // Phase 4 + Transient Snap Upgrade: Click-free, zero-ghost-echo Vowel-Preserving BlobTimeMap!
        // Applies both manual edge trims AND 3-tier Global/Track/Selected-Notes Transient Snap cleanly.
        if (any_blob_time_warp && eff_time_offsets.size() == take.blobs.size()) {
            const std::vector<float> pitched_src = pitched_audio;
            const int total_samps = static_cast<int>(pitched_audio.size());
            const int vacate_fade = 288; // 6 ms smooth fade on vacated onset/release slivers (zero ghost echoes!)

            // Pass 1: Smoothly clear vacated onset/release slivers not covered by any destination blob
            std::vector<uint8_t> dst_covered(static_cast<size_t>(std::max(1, take.num_frames)), 0);
            for (const auto& eo : eff_time_offsets) {
                for (int f = eo.dst_f0; f < eo.dst_f1 && f < take.num_frames; ++f) {
                    dst_covered[static_cast<size_t>(f)] = 1;
                }
            }
            auto clear_vacated_frames = [&](int vf0, int vf1) {
                int f = std::max(0, vf0);
                int f_lim = std::min(take.num_frames, vf1);
                while (f < f_lim) {
                    if (dst_covered[static_cast<size_t>(f)]) { ++f; continue; }
                    int run0 = f;
                    while (f < f_lim && !dst_covered[static_cast<size_t>(f)]) ++f;
                    int s0 = std::clamp(run0 * HOP_SAMPLES, 0, total_samps);
                    int s1 = std::clamp(f * HOP_SAMPLES, s0, total_samps);
                    int rlen = s1 - s0;
                    if (rlen <= 0) continue;
                    int fl = std::min(vacate_fade, rlen / 2);
                    for (int i = 0; i < rlen; ++i) {
                        float keep = 0.0f;
                        if (fl > 0 && i < fl) keep = 0.5f * (1.0f + std::cos(PI_F * i / static_cast<float>(fl)));
                        else if (fl > 0 && i >= rlen - fl) keep = 0.5f * (1.0f + std::cos(PI_F * (rlen - 1 - i) / static_cast<float>(fl)));
                        pitched_audio[static_cast<size_t>(s0 + i)] *= keep;
                    }
                }
            };
            for (const auto& eo : eff_time_offsets) {
                if (eo.dst_f0 == eo.src_f0 && eo.dst_f1 == eo.src_f1) continue;
                if (eo.dst_f0 > eo.src_f0) clear_vacated_frames(eo.src_f0, eo.dst_f0);
                if (eo.dst_f1 < eo.src_f1) clear_vacated_frames(eo.dst_f1, eo.src_f1);
            }

            // Pass 2: Warp each shifted blob from immutable `pitched_src` via consonant-preserving BlobTimeMap
            for (size_t k = 0; k < take.blobs.size(); ++k) {
                const auto& eo = eff_time_offsets[k];
                if (eo.dst_f0 == eo.src_f0 && eo.dst_f1 == eo.src_f1) continue;
                auto tmap = vocal_dsp::BlobTimeMap::build(
                    take.zones, eo.src_f0, eo.src_f1,
                    static_cast<double>(eo.dst_f0), static_cast<double>(eo.dst_f1), 0.30
                );
                int dst_s0 = std::max(0, eo.dst_f0 * HOP_SAMPLES);
                int dst_s1 = std::min(total_samps, eo.dst_f1 * HOP_SAMPLES + FFT_SIZE / 2);
                int dst_len = dst_s1 - dst_s0;
                if (dst_len >= 128 && !tmap.segments().empty()) {
                    std::vector<float> local_map(static_cast<size_t>(take.num_frames));
                    for (int f = 0; f < take.num_frames; ++f) local_map[static_cast<size_t>(f)] = static_cast<float>(f);
                    for (int f = eo.dst_f0; f < eo.dst_f1 && f < take.num_frames; ++f) {
                        local_map[static_cast<size_t>(f)] = static_cast<float>(tmap.source_at(static_cast<double>(f) + 0.5) - 0.5);
                    }
                    std::vector<float> warped;
                    synthesize_wsola_warped(
                        pitched_src.data(), static_cast<int>(pitched_src.size()),
                        local_map, dst_s0, dst_s1, take.track_mode == TrackMode::BassMono, warped
                    );
                    if (static_cast<int>(warped.size()) == dst_len) {
                        int wxf = std::min(xfade, dst_len / 4);
                        for (int i = 0; i < dst_len; ++i) {
                            float w = 1.0f;
                            if (wxf > 0 && i < wxf) w = 0.5f * (1.0f - std::cos(PI_F * i / static_cast<float>(wxf)));
                            if (wxf > 0 && i >= dst_len - wxf) w = std::min(w, 0.5f * (1.0f - std::cos(PI_F * (dst_len - 1 - i) / static_cast<float>(wxf))));
                            pitched_audio[static_cast<size_t>(dst_s0 + i)] =
                                pitched_audio[static_cast<size_t>(dst_s0 + i)] * (1.0f - w) + warped[static_cast<size_t>(i)] * w;
                        }
                    }
                }
            }
        }
    }

    // 3. Step B — Consonant-Protected 3-Zone Time Alignment, Breath Tamer, Tail Gate & Sibilant Ducking!
    const bool do_warp = (!take.is_guide && take.align_enabled && guide && !take.dtw_map_src.empty());
    if (!do_warp) {
        // Apply Feature 1 (Breath Level Tamer + per-BreathBlob overrides) AND Feature 2 (Match Guide Tail Gate)!
        bool has_breath_blob_edits = false;
        for (const auto& bb : take.breaths) {
            if (std::abs(bb.gain_db) > 0.05f) { has_breath_blob_edits = true; break; }
        }
        const bool do_breath = ((take.breath_gain_db < -0.05f && !take.zones.empty()) || has_breath_blob_edits);
        const bool do_tail_gate = (!take.is_guide && take.match_guide_tail && guide && guide->num_frames > 0);
        if (do_breath || do_tail_gate) {
            const int n_s = static_cast<int>(pitched_audio.size());
            const int n_f = std::max(1, std::max(take.num_frames, guide ? guide->num_frames : 0));
            const float bg = db_to_lin(std::clamp(take.breath_gain_db, -24.0f, 0.0f));
            std::vector<float> frame_gain(static_cast<size_t>(n_f), 1.0f);

            if (do_breath) {
                if (take.breath_gain_db < -0.05f) {
                    for (int fr = 0; fr < n_f; ++fr) {
                        if (fr < static_cast<int>(take.zones.size()) && take.zones[static_cast<size_t>(fr)] == ZONE_BREATH) {
                            frame_gain[static_cast<size_t>(fr)] *= bg;
                        }
                    }
                }
                for (const auto& bb : take.breaths) {
                    if (std::abs(bb.gain_db) <= 0.05f) continue;
                    float ind_g = db_to_lin(std::clamp(bb.gain_db, -24.0f, 6.0f));
                    int b0 = std::clamp(bb.start_frame, 0, n_f);
                    int b1 = std::clamp(bb.end_frame, b0, n_f);
                    for (int fr = b0; fr < b1; ++fr) frame_gain[static_cast<size_t>(fr)] *= ind_g;
                }
            }
            if (do_tail_gate) {
                std::vector<int> since_act(static_cast<size_t>(n_f), 9999);
                std::vector<int> until_act(static_cast<size_t>(n_f), 9999);
                int last_a = -9999;
                for (int fr = 0; fr < n_f; ++fr) {
                    bool g_act = (fr < guide->num_frames) && (guide->zones[static_cast<size_t>(fr)] != ZONE_SILENCE);
                    if (g_act) last_a = fr;
                    since_act[static_cast<size_t>(fr)] = fr - last_a;
                }
                int next_a = 999999;
                for (int fr = n_f - 1; fr >= 0; --fr) {
                    bool g_act = (fr < guide->num_frames) && (guide->zones[static_cast<size_t>(fr)] != ZONE_SILENCE);
                    if (g_act) next_a = fr;
                    until_act[static_cast<size_t>(fr)] = next_a - fr;
                }
                for (int fr = 0; fr < n_f; ++fr) {
                    int sa = since_act[static_cast<size_t>(fr)];
                    int ua = until_act[static_cast<size_t>(fr)];
                    if (sa > 11 && ua > 5) {
                        float fade_t = std::clamp(static_cast<float>(sa - 11) / 9.0f, 0.0f, 1.0f);
                        float tg = 1.0f - 0.98f * 0.5f * (1.0f - std::cos(PI_F * fade_t));
                        if (ua < 10) {
                            float open_t = std::clamp(static_cast<float>(10 - ua) / 5.0f, 0.0f, 1.0f);
                            float og = 0.02f + 0.98f * 0.5f * (1.0f - std::cos(PI_F * open_t));
                            tg = std::max(tg, og);
                        }
                        frame_gain[static_cast<size_t>(fr)] *= tg;
                    }
                }
            }

            std::vector<float> env(static_cast<size_t>(n_s), 1.0f);
            for (int i = 0; i < n_s; ++i) {
                int fr = std::clamp((i - FFT_SIZE / 2) / HOP_SAMPLES, 0, n_f - 1);
                env[static_cast<size_t>(i)] = frame_gain[static_cast<size_t>(fr)];
            }
            const float a = 1.0f / 112.0f;
            float g = env.empty() ? 1.0f : env[0];
            for (int i = 0; i < n_s; ++i) { g += (env[static_cast<size_t>(i)] - g) * a; env[static_cast<size_t>(i)] = g; }
            for (int i = n_s - 1; i >= 0; --i) { g += (env[static_cast<size_t>(i)] - g) * a; env[static_cast<size_t>(i)] = g; }
            for (int i = 0; i < n_s; ++i) pitched_audio[static_cast<size_t>(i)] *= env[static_cast<size_t>(i)];
        }
        sanitize_and_softlimit(pitched_audio);
        take.rendered_audio = std::move(pitched_audio);
        if (!take.raw_audio_snap || take.raw_audio_snap->size() != take.raw_audio.size()) {
            take.raw_audio_snap = std::make_shared<const std::vector<float>>(take.raw_audio);
        }
        take.rendered_audio_snap = std::make_shared<const std::vector<float>>(take.rendered_audio);
        update_take_waveform_peaks(take);
        take.dirty_render = false;
        return;
    }

    const int out_len = static_cast<int>(guide->raw_audio.size());
    const int src_len = static_cast<int>(pitched_audio.size());
    const int M = static_cast<int>(take.dtw_map_src.size());

    std::vector<float> out(static_cast<size_t>(out_len), 0.0f);
    std::vector<float> weight_acc(static_cast<size_t>(out_len), 0.0f);

    // Group destination frames into contiguous zone runs:
    //   - ZONE_CONSONANT -> rigid 1:1 copy (ZERO stretch!) + optional double sibilant ducking
    //   - ZONE_VOWEL / ZONE_BREATH -> RubberBand formant-preserving smooth stretch bridging exact boundaries
    //   - ZONE_SILENCE -> natural room-tone floor fill
    const float cons_gain = db_to_lin(std::clamp(take.sibilant_duck_db, -18.0f, 0.0f));
    const int xfade_samps = 288; // 6 ms equal-power cosine crossfade between zones
    int consonant_runs = 0;
    int vowel_runs = 0;

    int f = 0;
    while (f < M) {
        uint8_t z = (f < guide->num_frames) ? guide->zones[f] : static_cast<uint8_t>(ZONE_SILENCE);
        // Treat consonants if EITHER guide or mapped source frame is unvoiced consonant
        int mapped_s0 = std::clamp(static_cast<int>(std::round(take.dtw_map_src[f])), 0, std::max(0, take.num_frames - 1));
        if (mapped_s0 < take.num_frames && take.zones[mapped_s0] == ZONE_CONSONANT) {
            z = ZONE_CONSONANT;
        }

        int f_end = f + 1;
        while (f_end < M) {
            uint8_t z2 = (f_end < guide->num_frames) ? guide->zones[f_end] : static_cast<uint8_t>(ZONE_SILENCE);
            int ms2 = std::clamp(static_cast<int>(std::round(take.dtw_map_src[f_end])), 0, std::max(0, take.num_frames - 1));
            if (ms2 < take.num_frames && take.zones[ms2] == ZONE_CONSONANT) z2 = ZONE_CONSONANT;
            if (z2 != z) break;
            ++f_end;
        }

        int dst_s0 = std::min(out_len, f * HOP_SAMPLES + FFT_SIZE / 2);
        int dst_s1 = std::min(out_len, (f_end == M) ? out_len : f_end * HOP_SAMPLES + FFT_SIZE / 2);
        int dst_seg_len = dst_s1 - dst_s0;

        int src_s0 = std::clamp(static_cast<int>(std::round(take.dtw_map_src[f] * HOP_SAMPLES)) + FFT_SIZE / 2, 0, src_len - 1);
        int src_s1 = std::clamp(static_cast<int>(std::round(take.dtw_map_src[std::min(M - 1, f_end)] * HOP_SAMPLES)) + FFT_SIZE / 2,
                                src_s0, src_len);

        if (dst_seg_len > 0) {
            if (z == ZONE_SILENCE) {
                // Soft crossfaded original quiet room tone (or subtle synthetic room floor)
                int copy_len = std::min(dst_seg_len, src_len - src_s0);
                for (int i = 0; i < copy_len; ++i) {
                    float w = 1.0f;
                    if (i < xfade_samps) w = static_cast<float>(i) / static_cast<float>(xfade_samps);
                    if (i >= copy_len - xfade_samps) w = std::min(w, static_cast<float>(copy_len - 1 - i) / static_cast<float>(xfade_samps));
                    out[dst_s0 + i] += pitched_audio[src_s0 + i] * 0.35f * w;
                    weight_acc[dst_s0 + i] += w;
                }
            } else if (z == ZONE_CONSONANT) {
                // RIGID 1:1 TRANSLATION — T/S/K/P/F/SH NEVER STRETCHED!
                ++consonant_runs;
                int pad = xfade_samps;
                int cp_dst0 = std::max(0, dst_s0 - pad);
                int cp_dst1 = std::min(out_len, dst_s1 + pad);
                int cp_len = cp_dst1 - cp_dst0;
                // Anchor consonant center cleanly
                int dst_mid = (dst_s0 + dst_s1) / 2;
                int src_mid = (src_s0 + src_s1) / 2;
                int cp_src0 = src_mid - (dst_mid - cp_dst0);

                for (int i = 0; i < cp_len; ++i) {
                    int si = cp_src0 + i;
                    if (si < 0 || si >= src_len) continue;
                    float w = 1.0f;
                    if (i < xfade_samps) w = 0.5f * (1.0f - std::cos(PI_F * i / static_cast<float>(xfade_samps)));
                    if (i >= cp_len - xfade_samps) w = std::min(w, 0.5f * (1.0f - std::cos(PI_F * (cp_len - 1 - i) / static_cast<float>(xfade_samps))));
                    out[cp_dst0 + i] += pitched_audio[si] * cons_gain * w;
                    weight_acc[cp_dst0 + i] += w;
                }
            } else {
                // VOICED VOWEL (TD-PSOLA zero-latency) OR POLYPHONIC GUITAR CHORD (RubberBand R3 Finer Laminar!)
                ++vowel_runs;
                int pad_f = 2; // 10ms overlap margin for smooth equal-power crossfade
                int ef0 = std::max(0, f - pad_f);
                int ef1 = std::min(M, f_end + pad_f);
                int ext_dst0 = std::min(out_len, ef0 * HOP_SAMPLES + FFT_SIZE / 2);
                int ext_dst1 = std::min(out_len, (ef1 == M) ? out_len : ef1 * HOP_SAMPLES + FFT_SIZE / 2);
                int ext_dst_len = ext_dst1 - ext_dst0;

                if (ext_dst_len >= 64) {
                    std::vector<float> stretched;
                    if (take.track_mode == TrackMode::GuitarPoly) {
                        int ext_src0 = std::clamp(static_cast<int>(std::round(take.dtw_map_src[ef0] * HOP_SAMPLES)) + FFT_SIZE / 2, 0, src_len - 1);
                        int ext_src1 = std::clamp(static_cast<int>(std::round(take.dtw_map_src[std::min(M - 1, ef1)] * HOP_SAMPLES)) + FFT_SIZE / 2, ext_src0 + 64, src_len);
                        stretched = stretch_poly_chord_rubberband(
                            pitched_audio.data() + ext_src0, ext_src1 - ext_src0, ext_dst_len, 0.0f);
                    } else {
                        synthesize_wsola_warped(
                            pitched_audio.data(),
                            src_len,
                            take.dtw_map_src,
                            ext_dst0,
                            ext_dst1,
                            take.track_mode == TrackMode::BassMono,
                            stretched
                        );
                    }
                    for (int i = 0; i < ext_dst_len; ++i) {
                        float w = 1.0f;
                        if (i < xfade_samps) w = 0.5f * (1.0f - std::cos(PI_F * i / static_cast<float>(xfade_samps)));
                        if (i >= ext_dst_len - xfade_samps) w = std::min(w, 0.5f * (1.0f - std::cos(PI_F * (ext_dst_len - 1 - i) / static_cast<float>(xfade_samps))));
                        out[ext_dst0 + i] += stretched[i] * w;
                        weight_acc[ext_dst0 + i] += w;
                    }
                }
            }
        }
        f = f_end;
    }

    // Normalize crossfade overlaps and seamlessly room-tone fill any uncovered micro-gaps!
    int gap_start = -1;
    for (int i = 0; i < out_len; ++i) {
        if (weight_acc[i] > 0.05f) {
            out[i] /= weight_acc[i];
            if (gap_start >= 0) {
                add_room_tone(out, gap_start, i, take.noise_floor_rms, static_cast<uint32_t>(take.id * 97 + gap_start));
                gap_start = -1;
            }
        } else {
            if (gap_start < 0) gap_start = i;
        }
    }
    if (gap_start >= 0) {
        add_room_tone(out, gap_start, out_len, take.noise_floor_rms, static_cast<uint32_t>(take.id * 97 + gap_start));
    }

    // Feature 1 (Breath Level Tamer + per-BreathBlob overrides) & Feature 2 (Match Guide Tail Gate) post-warp pass!
    bool has_breath_blob_edits_w = false;
    for (const auto& bb : take.breaths) {
        if (std::abs(bb.gain_db) > 0.05f) { has_breath_blob_edits_w = true; break; }
    }
    const bool do_breath = ((take.breath_gain_db < -0.05f && !take.zones.empty()) || has_breath_blob_edits_w);
    const bool do_tail_gate = (!take.is_guide && take.match_guide_tail && guide && guide->num_frames > 0);
    if (do_breath || do_tail_gate) {
        const float breath_g = db_to_lin(std::clamp(take.breath_gain_db, -24.0f, 0.0f));

        // Precompute frame-level target gain for O(N) zero-artifact sample smoothing
        std::vector<float> frame_gain(static_cast<size_t>(M), 1.0f);

        if (do_breath) {
            for (int fr = 0; fr < M; ++fr) {
                int ms = std::clamp(static_cast<int>(std::round(take.dtw_map_src[static_cast<size_t>(fr)])),
                                    0, std::max(0, take.num_frames - 1));
                if (take.breath_gain_db < -0.05f) {
                    bool is_br = (ms < static_cast<int>(take.zones.size()) && take.zones[static_cast<size_t>(ms)] == ZONE_BREATH);
                    if (!is_br && fr < guide->num_frames && guide->zones[static_cast<size_t>(fr)] == ZONE_BREATH) {
                        is_br = true;
                    }
                    if (is_br) frame_gain[static_cast<size_t>(fr)] *= breath_g;
                }
                for (const auto& bb : take.breaths) {
                    if (std::abs(bb.gain_db) > 0.05f && ms >= bb.start_frame && ms < bb.end_frame) {
                        frame_gain[static_cast<size_t>(fr)] *= db_to_lin(std::clamp(bb.gain_db, -24.0f, 6.0f));
                        break;
                    }
                }
            }
        }

        if (do_tail_gate) {
            // Distance in 5ms frames since last active Guide frame and until next active Guide frame
            std::vector<int> since_act(static_cast<size_t>(M), 9999);
            std::vector<int> until_act(static_cast<size_t>(M), 9999);
            int last_a = -9999;
            for (int fr = 0; fr < M; ++fr) {
                bool g_act = (fr < guide->num_frames) && (guide->zones[static_cast<size_t>(fr)] != ZONE_SILENCE);
                if (g_act) last_a = fr;
                since_act[static_cast<size_t>(fr)] = fr - last_a;
            }
            int next_a = 999999;
            for (int fr = M - 1; fr >= 0; --fr) {
                bool g_act = (fr < guide->num_frames) && (guide->zones[static_cast<size_t>(fr)] != ZONE_SILENCE);
                if (g_act) next_a = fr;
                until_act[static_cast<size_t>(fr)] = next_a - fr;
            }
            // Fade backing tails smoothly once Guide has been silent > 55 ms (11 frames),
            // reopening 25 ms (5 frames) ahead of the next Guide phrase so attacks stay 100% intact!
            for (int fr = 0; fr < M; ++fr) {
                int sa = since_act[static_cast<size_t>(fr)];
                int ua = until_act[static_cast<size_t>(fr)];
                if (sa > 11 && ua > 5) {
                    float fade_t = std::clamp(static_cast<float>(sa - 11) / 9.0f, 0.0f, 1.0f); // 45 ms cosine fade-out
                    float tg = 1.0f - 0.98f * 0.5f * (1.0f - std::cos(PI_F * fade_t));
                    // Smooth reopen approaching next active guide frame
                    if (ua < 10) {
                        float open_t = std::clamp(static_cast<float>(10 - ua) / 5.0f, 0.0f, 1.0f);
                        float og = 0.02f + 0.98f * 0.5f * (1.0f - std::cos(PI_F * open_t));
                        tg = std::max(tg, og);
                    }
                    frame_gain[static_cast<size_t>(fr)] *= tg;
                }
            }
        }

        // Apply with zero-phase forward-backward 2.5 ms smoother (zero timing lag, zero clicks, full breath attenuation!)
        std::vector<float> env(static_cast<size_t>(out_len), 1.0f);
        for (int i = 0; i < out_len; ++i) {
            int fr = std::clamp((i - FFT_SIZE / 2) / HOP_SAMPLES, 0, std::max(0, M - 1));
            env[static_cast<size_t>(i)] = frame_gain[static_cast<size_t>(fr)];
        }
        const float a = 1.0f / 112.0f;
        float g = env.empty() ? 1.0f : env[0];
        for (int i = 0; i < out_len; ++i) { g += (env[static_cast<size_t>(i)] - g) * a; env[static_cast<size_t>(i)] = g; }
        for (int i = out_len - 1; i >= 0; --i) { g += (env[static_cast<size_t>(i)] - g) * a; env[static_cast<size_t>(i)] = g; }
        for (int i = 0; i < out_len; ++i) out[static_cast<size_t>(i)] *= env[static_cast<size_t>(i)];
    }

    sanitize_and_softlimit(out);
    take.rendered_audio = std::move(out);
    if (take.phase_lock_enabled && guide) {
        apply_subsample_phase_lock(take, *guide);
        sanitize_and_softlimit(take.rendered_audio);
    }
    if (!take.raw_audio_snap || take.raw_audio_snap->size() != take.raw_audio.size()) {
        take.raw_audio_snap = std::make_shared<const std::vector<float>>(take.raw_audio);
    }
    take.rendered_audio_snap = std::make_shared<const std::vector<float>>(take.rendered_audio);
    update_take_waveform_peaks(take);
    take.metrics = measure_alignment_metrics(*guide, take, true);
    take.metrics.consonant_spans = consonant_runs;
    take.metrics.vowel_spans = vowel_runs;
    take.dirty_render = false;
}

void render_take_span(Take& take, const Take* guide, int32_t root_pc, int32_t scale_kind, int64_t dst_s0, int64_t dst_s1) {
    ensure_blood_thread();
    if (take.raw_audio.empty() || take.is_guide || !take.align_enabled || !guide || take.dtw_map_src.empty()) {
        render_take(take, guide, root_pc, scale_kind);
        return;
    }

    const int out_len = static_cast<int>(guide->raw_audio.size());
    const int M = static_cast<int>(take.dtw_map_src.size());
    const int expected_m = (out_len >= FFT_SIZE) ? (1 + (out_len - FFT_SIZE) / HOP_SAMPLES) : 0;
    const bool dtw_matches = (M >= 2) &&
        ((guide->num_frames > 0 && M == guide->num_frames) || (expected_m > 0 && M == expected_m));
    const bool pitch_dirty = (take.num_frames > 0) &&
        (take.edited_midi.size() != static_cast<size_t>(take.num_frames) ||
         take.smooth_midi.size() != static_cast<size_t>(take.num_frames));

    if (out_len <= 0 || static_cast<int>(take.rendered_audio.size()) != out_len || !dtw_matches || pitch_dirty) {
        render_take(take, guide, root_pc, scale_kind);
        return;
    }

    if (dst_s1 <= dst_s0) {
        if (!take.rendered_audio_snap || take.rendered_audio_snap->size() != take.rendered_audio.size()) {
            take.rendered_audio_snap = std::make_shared<const std::vector<float>>(take.rendered_audio);
        }
        update_take_waveform_peaks(take);
        return;
    }

    constexpr int xfade = 480; // 10 ms raised-cosine splice crossfade
    constexpr int xfade_samps = 288; // 6 ms zone crossfade
    constexpr int pad_samps = xfade_samps + HOP_SAMPLES * 4;
    const int splice_s0 = std::clamp(static_cast<int>(dst_s0) - xfade, 0, out_len);
    const int splice_s1 = std::clamp(static_cast<int>(dst_s1) + xfade, splice_s0, out_len);
    const int splice_len = splice_s1 - splice_s0;
    if (splice_len <= 0) {
        return;
    }

    const int f0 = std::clamp((splice_s0 - pad_samps - FFT_SIZE / 2) / HOP_SAMPLES, 0, M - 1);
    const int f1 = std::clamp((splice_s1 + pad_samps - FFT_SIZE / 2 + HOP_SAMPLES - 1) / HOP_SAMPLES + 1, f0 + 1, M);

    // Determine source sample slice covering [f0..f1] with WSOLA/crossfade safety margin
    const int full_src_len = static_cast<int>(take.raw_audio.size());
    float min_sf = take.dtw_map_src[static_cast<size_t>(f0)];
    float max_sf = min_sf;
    for (int fr = f0; fr < f1; ++fr) {
        float sf = take.dtw_map_src[static_cast<size_t>(fr)];
        if (sf < min_sf) min_sf = sf;
        if (sf > max_sf) max_sf = sf;
    }
    const int src_margin_f = 16; // 80 ms margin for WSOLA search & crossfades
    int src_pad_f0 = std::max(0, static_cast<int>(std::floor(min_sf)) - src_margin_f);
    int src_pad_f1 = std::min(std::max(1, take.num_frames), static_cast<int>(std::ceil(max_sf)) + src_margin_f + 4);

    // Check if any pitch/formant/gain/chord edits overlap the active source span
    bool needs_pitch_or_gain = false;
    if (take.track_mode == TrackMode::GuitarPoly) {
        for (const auto& cb : take.chords) {
            if (cb.end_frame < src_pad_f0 || cb.start_frame > src_pad_f1) continue;
            bool edited = (std::abs(cb.pitch_shift_st) >= 0.02f || std::abs(cb.gain_db) >= 0.05f);
            if (!edited) {
                for (const auto& cn : cb.notes) {
                    if (cn.muted || std::abs(cn.pitch_offset_st) >= 0.01f || std::abs(cn.gain_db) >= 0.05f ||
                        std::abs(cn.time_stretch - 1.0f) >= 0.01f) {
                        edited = true;
                        break;
                    }
                }
            }
            if (edited) {
                needs_pitch_or_gain = true;
                src_pad_f0 = std::min(src_pad_f0, std::max(0, cb.start_frame - 2));
                src_pad_f1 = std::max(src_pad_f1, std::min(std::max(1, take.num_frames), cb.end_frame + 4));
            }
        }
    } else {
        const bool global_pg = (take.harmony_mode != HARM_UNISON)
            || (std::abs(take.pitch_correct_pct) > 0.1f)
            || (std::abs(take.pitch_drift_pct) > 0.1f)
            || (std::abs(take.vibrato_scale_pct - 100.0f) > 0.5f)
            || (take.vib_add_depth_c > 0.1f)
            || (std::abs(take.formant_shift_st) > 0.05f)
            || (std::abs(take.micro_detune_cents) > 0.2f)
            || take.match_guide_pitch;
        for (const auto& b : take.blobs) {
            int bs = (b.onset_start_frame >= 0) ? std::min(b.onset_start_frame, b.start_frame) : b.start_frame;
            int be = (b.coda_end_frame > b.end_frame) ? b.coda_end_frame : b.end_frame;
            if (be < src_pad_f0 || bs > src_pad_f1) continue;
            bool blob_pg = global_pg || std::abs(b.pitch_offset_st) > 0.01f || b.pitch_snap_pct > 0.1f ||
                b.drift_smooth_pct > 0.1f || std::abs(b.vibrato_scale_pct - 100.0f) > 0.5f ||
                b.vib_add_depth_c > 0.1f || std::abs(b.formant_shift_st) > 0.05f ||
                std::abs(b.gain_db) > 0.05f ||
                std::abs(b.time_start_offset_ms) > 1.0f || std::abs(b.time_end_offset_ms) > 1.0f;
            if (blob_pg) {
                needs_pitch_or_gain = true;
                src_pad_f0 = std::min(src_pad_f0, std::max(0, bs - 4));
                src_pad_f1 = std::max(src_pad_f1, std::min(std::max(1, take.num_frames), be + 6));
            }
        }
    }

    const int src_pad_s0 = std::clamp(src_pad_f0 * HOP_SAMPLES, 0, std::max(0, full_src_len - 1));
    const int src_pad_s1 = std::clamp(src_pad_f1 * HOP_SAMPLES + FFT_SIZE + HOP_SAMPLES * 4, src_pad_s0, full_src_len);
    const int src_len = src_pad_s1 - src_pad_s0;
    if (src_len < 64) {
        render_take(take, guide, root_pc, scale_kind);
        return;
    }

    // Only allocate a localized source buffer when pitch/formant/gain edits overlap the dragged phrase
    std::vector<float> pitched_local;
    const float* src_ptr = take.raw_audio.data() + src_pad_s0;
    if (needs_pitch_or_gain) {
        pitched_local.assign(take.raw_audio.begin() + src_pad_s0, take.raw_audio.begin() + src_pad_s1);
        if (take.track_mode == TrackMode::GuitarPoly) {
            const int cb_xfade = 288;
            for (const auto& cb : take.chords) {
                if (cb.end_frame < src_pad_f0 || cb.start_frame > src_pad_f1) continue;
                ChordBlob cb_loc = cb;
                cb_loc.start_frame = std::max(0, cb.start_frame - src_pad_f0);
                cb_loc.end_frame = std::max(cb_loc.start_frame, cb.end_frame - src_pad_f0);
                for (auto& cn : cb_loc.notes) {
                    if (cn.start_frame >= 0) cn.start_frame = std::max(0, cn.start_frame - src_pad_f0);
                    if (cn.end_frame >= 0) cn.end_frame = std::max(0, cn.end_frame - src_pad_f0);
                }
                render_polyphonic_chord_nmf(pitched_local, cb_loc, SAMPLE_RATE, g_fftw_plan_mutex);
                if (std::abs(cb_loc.pitch_shift_st) < 0.02f && std::abs(cb_loc.gain_db) < 0.05f) continue;
                int s_s = std::max(0, cb_loc.start_frame * HOP_SAMPLES);
                int e_s = std::min(src_len, cb_loc.end_frame * HOP_SAMPLES + FFT_SIZE / 2);
                int rlen = e_s - s_s;
                if (rlen < 128) continue;
                float g_lin = db_to_lin(cb_loc.gain_db);
                std::vector<float> shifted = (std::abs(cb_loc.pitch_shift_st) >= 0.02f)
                    ? stretch_poly_chord_rubberband(pitched_local.data() + s_s, rlen, rlen, cb_loc.pitch_shift_st)
                    : std::vector<float>(pitched_local.begin() + s_s, pitched_local.begin() + e_s);
                for (int i = 0; i < rlen; ++i) {
                    float w = 1.0f;
                    if (i < cb_xfade) w = 0.5f * (1.0f - std::cos(PI_F * i / static_cast<float>(cb_xfade)));
                    if (i >= rlen - cb_xfade) w = std::min(w, 0.5f * (1.0f - std::cos(PI_F * (rlen - 1 - i) / static_cast<float>(cb_xfade))));
                    pitched_local[static_cast<size_t>(s_s + i)] =
                        pitched_local[static_cast<size_t>(s_s + i)] * (1.0f - w) + (shifted[static_cast<size_t>(i)] * g_lin) * w;
                }
            }
        } else {
            const int b_xfade = 192;
            size_t bi = 0;
            while (bi < take.blobs.size()) {
                size_t span_b0 = bi;
                size_t span_b1 = bi;
                while (span_b1 + 1 < take.blobs.size() &&
                       take.blobs[span_b1 + 1].start_frame <= take.blobs[span_b1].end_frame + 2) {
                    ++span_b1;
                }
                int span_sf = take.blobs[span_b0].start_frame;
                int span_ef = take.blobs[span_b1].end_frame;
                if (span_ef >= src_pad_f0 && span_sf <= src_pad_f1) {
                    int s_s = std::clamp(span_sf * HOP_SAMPLES - src_pad_s0, 0, src_len);
                    int e_s = std::clamp(span_ef * HOP_SAMPLES + FFT_SIZE / 2 - src_pad_s0, s_s, src_len);
                    int rlen = e_s - s_s;
                    if (rlen >= 64) {
                        float max_st_diff = 0.0f;
                        double shift_sum = 0.0;
                        int shift_cnt = 0;
                        for (int fr = span_sf; fr < span_ef && fr < take.num_frames; ++fr) {
                            if (take.smooth_midi[static_cast<size_t>(fr)] > 0.0f && take.edited_midi[static_cast<size_t>(fr)] > 0.0f) {
                                float d = take.edited_midi[static_cast<size_t>(fr)] - take.smooth_midi[static_cast<size_t>(fr)];
                                max_st_diff = std::max(max_st_diff, std::abs(d));
                                shift_sum += d;
                                ++shift_cnt;
                            }
                        }
                        float mean_shift_st = (shift_cnt > 0) ? static_cast<float>(shift_sum / shift_cnt) : 0.0f;
                        double f_shift_sum = 0.0, f_len_sum = 0.0;
                        bool any_gain_change = false;
                        for (size_t k = span_b0; k <= span_b1; ++k) {
                            const auto& kb = take.blobs[k];
                            double wlen = static_cast<double>(std::max(1, kb.end_frame - kb.start_frame));
                            float kf = kb.custom_pitch_params ? kb.formant_shift_st : (kb.formant_shift_st + take.formant_shift_st);
                            f_shift_sum += kf * wlen;
                            f_len_sum += wlen;
                            if (std::abs(kb.gain_db) > 0.05f) any_gain_change = true;
                        }
                        float f_shift = (f_len_sum > 0.0) ? static_cast<float>(f_shift_sum / f_len_sum) : take.formant_shift_st;
                        if (take.auto_formant_harmony && std::abs(mean_shift_st) >= 3.5f) {
                            float sign = (mean_shift_st >= 0.0f) ? 1.0f : -1.0f;
                            f_shift += sign * std::clamp((std::abs(mean_shift_st) - 3.5f) * 0.18f, 0.0f, 2.0f);
                        }
                        std::vector<float> gain_env(static_cast<size_t>(rlen), 1.0f);
                        if (any_gain_change) {
                            for (size_t k = span_b0; k <= span_b1; ++k) {
                                const auto& kb = take.blobs[k];
                                float gl = db_to_lin(kb.gain_db);
                                int ls0 = std::clamp(kb.start_frame * HOP_SAMPLES - (src_pad_s0 + s_s), 0, rlen);
                                int ls1 = (k == span_b1) ? rlen : std::clamp(kb.end_frame * HOP_SAMPLES - (src_pad_s0 + s_s), ls0, rlen);
                                for (int i = ls0; i < ls1; ++i) gain_env[static_cast<size_t>(i)] = gl;
                            }
                            if (span_b1 > span_b0) {
                                std::vector<float> sm = gain_env;
                                const int hw = 180;
                                double acc = 0.0;
                                int cnt = 0;
                                for (int i = 0; i < std::min(rlen, hw); ++i) { acc += gain_env[static_cast<size_t>(i)]; ++cnt; }
                                for (int i = 0; i < rlen; ++i) {
                                    if (i + hw < rlen) { acc += gain_env[static_cast<size_t>(i + hw)]; ++cnt; }
                                    if (i - hw - 1 >= 0) { acc -= gain_env[static_cast<size_t>(i - hw - 1)]; --cnt; }
                                    sm[static_cast<size_t>(i)] = static_cast<float>(acc / std::max(1, cnt));
                                }
                                gain_env = std::move(sm);
                            }
                        }
                        if (max_st_diff > 0.015f || std::abs(f_shift) > 0.05f) {
                            std::vector<float> resyn;
                            if (max_st_diff > 0.015f) {
                                apply_td_psola_region(
                                    take.raw_audio.data() + src_pad_s0 + s_s, rlen,
                                    take.smooth_midi, take.edited_midi, span_sf, 0.0f, resyn
                                );
                            } else {
                                resyn.assign(take.raw_audio.data() + src_pad_s0 + s_s,
                                             take.raw_audio.data() + src_pad_s0 + s_s + rlen);
                            }
                            if (std::abs(f_shift) > 0.05f) {
                                vocal_dsp::apply_cepstral_formant_shift(
                                    resyn, f_shift, take.edited_midi, span_sf, HOP_SAMPLES, SAMPLE_RATE, g_fftw_plan_mutex
                                );
                            }
                            if (rlen > b_xfade * 3) {
                                vocal_dsp::apply_commit_phase_alignment(
                                    pitched_local.data() + s_s, resyn,
                                    b_xfade / 2, rlen - b_xfade / 2, b_xfade / 2, 300
                                );
                            }
                            std::vector<float> noise_mask = vocal_dsp::build_noise_protection_mask(
                                take.zones, span_sf, span_ef, HOP_SAMPLES, rlen, b_xfade,
                                &take.voiced_conf, &take.hf_ratio
                            );
                            for (int i = 0; i < rlen; ++i) {
                                float w = 1.0f;
                                if (i < b_xfade) w = 0.5f * (1.0f - std::cos(PI_F * i / static_cast<float>(b_xfade)));
                                if (i >= rlen - b_xfade) w = std::min(w, 0.5f * (1.0f - std::cos(PI_F * (rlen - 1 - i) / static_cast<float>(b_xfade))));
                                float eff_w = w * noise_mask[static_cast<size_t>(i)];
                                float g_lin = gain_env[static_cast<size_t>(i)];
                                float dry = pitched_local[static_cast<size_t>(s_s + i)];
                                float orig_scaled = dry * (1.0f + w * (g_lin - 1.0f));
                                pitched_local[static_cast<size_t>(s_s + i)] =
                                    orig_scaled * (1.0f - eff_w) + (resyn[static_cast<size_t>(i)] * g_lin) * eff_w;
                            }
                        } else if (any_gain_change) {
                            for (int i = 0; i < rlen; ++i) {
                                float w = 1.0f;
                                if (i < b_xfade) w = 0.5f * (1.0f - std::cos(PI_F * i / static_cast<float>(b_xfade)));
                                if (i >= rlen - b_xfade) w = std::min(w, 0.5f * (1.0f - std::cos(PI_F * (rlen - 1 - i) / static_cast<float>(b_xfade))));
                                float g_lin = gain_env[static_cast<size_t>(i)];
                                pitched_local[static_cast<size_t>(s_s + i)] *= (1.0f + w * (g_lin - 1.0f));
                            }
                        }
                    }
                }
                bi = span_b1 + 1;
            }
        }
        src_ptr = pitched_local.data();
    }

    // Re-render strictly over [f0..f1] into localized buffer covering [splice_s0..splice_s1)
    std::vector<float> seg_out(static_cast<size_t>(splice_len), 0.0f);
    std::vector<float> seg_w(static_cast<size_t>(splice_len), 0.0f);
    const float cons_gain = db_to_lin(std::clamp(take.sibilant_duck_db, -18.0f, 0.0f));

    int f = f0;
    while (f < f1) {
        uint8_t z = (f < guide->num_frames) ? guide->zones[static_cast<size_t>(f)] : static_cast<uint8_t>(ZONE_SILENCE);
        int mapped_s0 = std::clamp(static_cast<int>(std::round(take.dtw_map_src[static_cast<size_t>(f)])),
                                   0, std::max(0, take.num_frames - 1));
        if (mapped_s0 < take.num_frames && take.zones[static_cast<size_t>(mapped_s0)] == ZONE_CONSONANT) {
            z = ZONE_CONSONANT;
        }
        int f_end = f + 1;
        while (f_end < f1) {
            uint8_t z2 = (f_end < guide->num_frames) ? guide->zones[static_cast<size_t>(f_end)] : static_cast<uint8_t>(ZONE_SILENCE);
            int ms2 = std::clamp(static_cast<int>(std::round(take.dtw_map_src[static_cast<size_t>(f_end)])),
                                 0, std::max(0, take.num_frames - 1));
            if (ms2 < take.num_frames && take.zones[static_cast<size_t>(ms2)] == ZONE_CONSONANT) z2 = ZONE_CONSONANT;
            if (z2 != z) break;
            ++f_end;
        }

        int d0 = std::min(out_len, (f == 0 && f0 == 0) ? 0 : (f * HOP_SAMPLES + FFT_SIZE / 2));
        int d1 = std::min(out_len, (f_end == M) ? out_len : (f_end * HOP_SAMPLES + FFT_SIZE / 2));
        int dst_seg_len = d1 - d0;

        int s0_loc = std::clamp(static_cast<int>(std::round(take.dtw_map_src[static_cast<size_t>(f)] * HOP_SAMPLES)) + FFT_SIZE / 2 - src_pad_s0,
                                0, src_len - 1);
        int s1_loc = std::clamp(static_cast<int>(std::round(take.dtw_map_src[static_cast<size_t>(std::min(M - 1, f_end))] * HOP_SAMPLES)) + FFT_SIZE / 2 - src_pad_s0,
                                s0_loc, src_len);

        if (dst_seg_len > 0) {
            if (z == ZONE_SILENCE) {
                int copy_len = std::min(dst_seg_len, src_len - s0_loc);
                for (int i = 0; i < copy_len; ++i) {
                    int di = d0 + i;
                    if (di < splice_s0 || di >= splice_s1) continue;
                    float w = 1.0f;
                    if (i < xfade_samps) w = static_cast<float>(i) / static_cast<float>(xfade_samps);
                    if (i >= copy_len - xfade_samps) w = std::min(w, static_cast<float>(copy_len - 1 - i) / static_cast<float>(xfade_samps));
                    int li = di - splice_s0;
                    seg_out[static_cast<size_t>(li)] += src_ptr[s0_loc + i] * 0.35f * w;
                    seg_w[static_cast<size_t>(li)] += w;
                }
            } else if (z == ZONE_CONSONANT) {
                int cp_dst0 = std::max(0, d0 - xfade_samps);
                int cp_dst1 = std::min(out_len, d1 + xfade_samps);
                int cp_len = cp_dst1 - cp_dst0;
                int dst_mid = (d0 + d1) / 2;
                int src_mid = (s0_loc + s1_loc) / 2;
                int cp_src0 = src_mid - (dst_mid - cp_dst0);
                for (int i = 0; i < cp_len; ++i) {
                    int di = cp_dst0 + i;
                    if (di < splice_s0 || di >= splice_s1) continue;
                    int si = cp_src0 + i;
                    if (si < 0 || si >= src_len) continue;
                    float w = 1.0f;
                    if (i < xfade_samps) w = 0.5f * (1.0f - std::cos(PI_F * i / static_cast<float>(xfade_samps)));
                    if (i >= cp_len - xfade_samps) w = std::min(w, 0.5f * (1.0f - std::cos(PI_F * (cp_len - 1 - i) / static_cast<float>(xfade_samps))));
                    int li = di - splice_s0;
                    seg_out[static_cast<size_t>(li)] += src_ptr[si] * cons_gain * w;
                    seg_w[static_cast<size_t>(li)] += w;
                }
            } else {
                int pad_f = 2;
                int ef0 = std::max(0, f - pad_f);
                int ef1 = std::min(M, f_end + pad_f);
                int ext_dst0 = std::min(out_len, ef0 * HOP_SAMPLES + FFT_SIZE / 2);
                int ext_dst1 = std::min(out_len, (ef1 == M) ? out_len : ef1 * HOP_SAMPLES + FFT_SIZE / 2);
                int ext_dst_len = ext_dst1 - ext_dst0;
                if (ext_dst_len >= 64) {
                    std::vector<float> stretched;
                    if (take.track_mode == TrackMode::GuitarPoly) {
                        int ext_src0 = std::clamp(static_cast<int>(std::round(take.dtw_map_src[static_cast<size_t>(ef0)] * HOP_SAMPLES)) + FFT_SIZE / 2 - src_pad_s0,
                                                  0, src_len - 1);
                        int ext_src1 = std::clamp(static_cast<int>(std::round(take.dtw_map_src[static_cast<size_t>(std::min(M - 1, ef1))] * HOP_SAMPLES)) + FFT_SIZE / 2 - src_pad_s0,
                                                  ext_src0 + 64, src_len);
                        stretched = stretch_poly_chord_rubberband(
                            src_ptr + ext_src0, ext_src1 - ext_src0, ext_dst_len, 0.0f);
                    } else {
                        const int local_m = std::min(M - ef0, (ef1 - ef0) + 4);
                        std::vector<float> local_dtw(static_cast<size_t>(std::max(1, local_m)), 0.0f);
                        for (int k = 0; k < local_m; ++k) {
                            local_dtw[static_cast<size_t>(k)] =
                                take.dtw_map_src[static_cast<size_t>(ef0 + k)] - static_cast<float>(src_pad_f0);
                        }
                        const int d_off = ef0 * HOP_SAMPLES;
                        synthesize_wsola_warped(
                            src_ptr,
                            src_len,
                            local_dtw,
                            ext_dst0 - d_off,
                            ext_dst1 - d_off,
                            take.track_mode == TrackMode::BassMono,
                            stretched
                        );
                    }
                    for (int i = 0; i < ext_dst_len; ++i) {
                        int di = ext_dst0 + i;
                        if (di < splice_s0 || di >= splice_s1) continue;
                        float w = 1.0f;
                        if (i < xfade_samps) w = 0.5f * (1.0f - std::cos(PI_F * i / static_cast<float>(xfade_samps)));
                        if (i >= ext_dst_len - xfade_samps) w = std::min(w, 0.5f * (1.0f - std::cos(PI_F * (ext_dst_len - 1 - i) / static_cast<float>(xfade_samps))));
                        int li = di - splice_s0;
                        seg_out[static_cast<size_t>(li)] += stretched[static_cast<size_t>(i)] * w;
                        seg_w[static_cast<size_t>(li)] += w;
                    }
                }
            }
        }
        f = f_end;
    }

    int gap_start = -1;
    for (int i = 0; i < splice_len; ++i) {
        if (seg_w[static_cast<size_t>(i)] > 0.05f) {
            seg_out[static_cast<size_t>(i)] /= seg_w[static_cast<size_t>(i)];
            if (gap_start >= 0) {
                add_room_tone(seg_out, gap_start, i, take.noise_floor_rms,
                              static_cast<uint32_t>(take.id * 97 + splice_s0 + gap_start));
                gap_start = -1;
            }
        } else {
            if (gap_start < 0) gap_start = i;
        }
    }
    if (gap_start >= 0) {
        add_room_tone(seg_out, gap_start, splice_len, take.noise_floor_rms,
                      static_cast<uint32_t>(take.id * 97 + splice_s0 + gap_start));
    }

    // Apply localized Breath Level Tamer & Match Guide Tail Gate identically to render_take
    bool has_breath_blob_edits_w = false;
    for (const auto& bb : take.breaths) {
        if (std::abs(bb.gain_db) > 0.05f) { has_breath_blob_edits_w = true; break; }
    }
    const bool do_breath = ((take.breath_gain_db < -0.05f && !take.zones.empty()) || has_breath_blob_edits_w);
    const bool do_tail_gate = (!take.is_guide && take.match_guide_tail && guide->num_frames > 0);
    if (do_breath || do_tail_gate) {
        const float breath_g = db_to_lin(std::clamp(take.breath_gain_db, -24.0f, 0.0f));
        const int gf_lo = std::max(0, f0 - 32);
        const int gf_hi = std::min(M, f1 + 32);
        const int span_f = f1 - f0;
        std::vector<float> frame_gain(static_cast<size_t>(span_f), 1.0f);

        if (do_breath) {
            for (int fr = f0; fr < f1; ++fr) {
                int ms = std::clamp(static_cast<int>(std::round(take.dtw_map_src[static_cast<size_t>(fr)])),
                                    0, std::max(0, take.num_frames - 1));
                float fg = 1.0f;
                if (take.breath_gain_db < -0.05f) {
                    bool is_br = (ms < static_cast<int>(take.zones.size()) && take.zones[static_cast<size_t>(ms)] == ZONE_BREATH);
                    if (!is_br && fr < guide->num_frames && guide->zones[static_cast<size_t>(fr)] == ZONE_BREATH) {
                        is_br = true;
                    }
                    if (is_br) fg *= breath_g;
                }
                for (const auto& bb : take.breaths) {
                    if (std::abs(bb.gain_db) > 0.05f && ms >= bb.start_frame && ms < bb.end_frame) {
                        fg *= db_to_lin(std::clamp(bb.gain_db, -24.0f, 6.0f));
                        break;
                    }
                }
                frame_gain[static_cast<size_t>(fr - f0)] = fg;
            }
        }
        if (do_tail_gate) {
            std::vector<int> since_act(static_cast<size_t>(gf_hi - gf_lo), 9999);
            std::vector<int> until_act(static_cast<size_t>(gf_hi - gf_lo), 9999);
            int last_a = -9999;
            for (int fr = gf_lo; fr < gf_hi; ++fr) {
                bool g_act = (fr < guide->num_frames) && (guide->zones[static_cast<size_t>(fr)] != ZONE_SILENCE);
                if (g_act) last_a = fr;
                since_act[static_cast<size_t>(fr - gf_lo)] = fr - last_a;
            }
            int next_a = 999999;
            for (int fr = gf_hi - 1; fr >= gf_lo; --fr) {
                bool g_act = (fr < guide->num_frames) && (guide->zones[static_cast<size_t>(fr)] != ZONE_SILENCE);
                if (g_act) next_a = fr;
                until_act[static_cast<size_t>(fr - gf_lo)] = next_a - fr;
            }
            for (int fr = f0; fr < f1; ++fr) {
                int sa = since_act[static_cast<size_t>(fr - gf_lo)];
                int ua = until_act[static_cast<size_t>(fr - gf_lo)];
                if (sa > 11 && ua > 5) {
                    float fade_t = std::clamp(static_cast<float>(sa - 11) / 9.0f, 0.0f, 1.0f);
                    float tg = 1.0f - 0.98f * 0.5f * (1.0f - std::cos(PI_F * fade_t));
                    if (ua < 10) {
                        float open_t = std::clamp(static_cast<float>(10 - ua) / 5.0f, 0.0f, 1.0f);
                        float og = 0.02f + 0.98f * 0.5f * (1.0f - std::cos(PI_F * open_t));
                        tg = std::max(tg, og);
                    }
                    frame_gain[static_cast<size_t>(fr - f0)] *= tg;
                }
            }
        }

        std::vector<float> env(static_cast<size_t>(splice_len), 1.0f);
        for (int i = 0; i < splice_len; ++i) {
            int fr = std::clamp((splice_s0 + i - FFT_SIZE / 2) / HOP_SAMPLES, f0, f1 - 1);
            env[static_cast<size_t>(i)] = frame_gain[static_cast<size_t>(fr - f0)];
        }
        const float a = 1.0f / 112.0f;
        float g = env[0];
        for (int i = 0; i < splice_len; ++i) { g += (env[static_cast<size_t>(i)] - g) * a; env[static_cast<size_t>(i)] = g; }
        for (int i = splice_len - 1; i >= 0; --i) { g += (env[static_cast<size_t>(i)] - g) * a; env[static_cast<size_t>(i)] = g; }
        for (int i = 0; i < splice_len; ++i) seg_out[static_cast<size_t>(i)] *= env[static_cast<size_t>(i)];
    }

    sanitize_and_softlimit(seg_out);

    // Raised-cosine splice strictly inside [splice_s0, splice_s1): 0.0000 difference outside!
    const int fade_l = (splice_s0 > 0) ? std::min(xfade, splice_len / 2) : 0;
    const int fade_r = (splice_s1 < out_len) ? std::min(xfade, splice_len / 2) : 0;
    for (int i = 0; i < splice_len; ++i) {
        float w = 1.0f;
        if (fade_l > 0 && i < fade_l) {
            w = 0.5f * (1.0f - std::cos(PI_F * static_cast<float>(i) / static_cast<float>(fade_l)));
        }
        if (fade_r > 0 && i >= splice_len - fade_r) {
            float wr = 0.5f * (1.0f - std::cos(PI_F * static_cast<float>(splice_len - 1 - i) / static_cast<float>(fade_r)));
            w = std::min(w, wr);
        }
        const size_t di = static_cast<size_t>(splice_s0 + i);
        take.rendered_audio[di] = take.rendered_audio[di] * (1.0f - w) + seg_out[static_cast<size_t>(i)] * w;
    }

    take.rendered_audio_snap = std::make_shared<const std::vector<float>>(take.rendered_audio);
    update_take_waveform_peaks(take);
    take.dirty_render = false;
}

void apply_subsample_phase_lock(Take& take, const Take& guide) {
    auto& x = take.rendered_audio.empty() ? take.raw_audio : take.rendered_audio;
    const auto& ref = guide.raw_audio;
    int L = static_cast<int>(std::min(x.size(), ref.size()));
    if (L < 512) return;

    // Cross-correlate over +/- 96 samples (+/- 2.0 ms) to find exact micro-phase offset & polarity!
    const int max_lag = 96;
    const int step = std::max(1, L / 96000); // fast subsampled correlation on long takes
    int best_lag = 0;
    double best_abs_c = -1.0;
    double best_signed_c = 0.0;

    std::vector<double> corrs(static_cast<size_t>(2 * max_lag + 1), 0.0);
    for (int lag = -max_lag; lag <= max_lag; ++lag) {
        double dot = 0.0, na = 1e-12, nb = 1e-12;
        int i0 = std::max(0, -lag);
        int i1 = std::min(L, L - lag);
        for (int i = i0; i < i1; i += step) {
            double a = ref[i];
            double b = x[i + lag];
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        double c = dot / std::sqrt(na * nb);
        corrs[static_cast<size_t>(lag + max_lag)] = c;
        if (std::abs(c) > best_abs_c) {
            best_abs_c = std::abs(c);
            best_signed_c = c;
            best_lag = lag;
        }
    }

    // Parabolic sub-sample peak refinement
    double fine_lag = static_cast<double>(best_lag);
    int bi = best_lag + max_lag;
    if (bi > 0 && bi + 1 < static_cast<int>(corrs.size())) {
        double c0 = std::abs(corrs[bi - 1]);
        double c1 = std::abs(corrs[bi]);
        double c2 = std::abs(corrs[bi + 1]);
        double denom = 2.0 * (2.0 * c1 - c2 - c0);
        if (std::abs(denom) > 1e-9) {
            double delta = (c2 - c0) / denom;
            if (std::abs(delta) < 1.0) fine_lag += delta;
        }
    }

    take.polarity_inverted = (best_signed_c < -0.22);
    take.phase_shift_ms = static_cast<float>((fine_lag * 1000.0) / static_cast<double>(SAMPLE_RATE));
    const float pol = take.polarity_inverted ? -1.0f : 1.0f;

    // Fractional cubic Hermite interpolation shift so phase aligns to < 0.01 ms!
    std::vector<float> shifted(x.size(), 0.0f);
    const int N = static_cast<int>(x.size());
    for (int i = 0; i < N; ++i) {
        double pos = static_cast<double>(i) + fine_lag;
        int i1 = static_cast<int>(std::floor(pos));
        float t = static_cast<float>(pos - i1);
        auto at = [&](int idx) -> float {
            return (idx >= 0 && idx < N) ? x[idx] : 0.0f;
        };
        float y0 = at(i1 - 1), y1 = at(i1), y2 = at(i1 + 1), y3 = at(i1 + 2);
        float c0 = y1;
        float c1 = 0.5f * (y2 - y0);
        float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
        float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
        shifted[i] = pol * (((c3 * t + c2) * t + c1) * t + c0);
    }
    x = std::move(shifted);
}

void render_master_comp(Session& session) {
    int64_t total_len = 0;
    for (const auto& t : session.takes) {
        const auto& b = t.rendered_audio.empty() ? t.raw_audio : t.rendered_audio;
        total_len = std::max<int64_t>(total_len, static_cast<int64_t>(b.size()));
    }
    if (total_len <= 0 || session.comp_slices.empty()) {
        session.master_comp_audio.clear();
        return;
    }

    session.master_comp_audio.assign(static_cast<size_t>(total_len), 0.0f);
    std::vector<float> wsum(static_cast<size_t>(total_len), 0.0f);
    const int xfade = 864; // 18 ms silky equal-power raised-cosine crossfade between comp takes!

    for (const auto& sl : session.comp_slices) {
        if (sl.take_idx < 0 || sl.take_idx >= static_cast<int>(session.takes.size())) continue;
        const auto& tk = session.takes[sl.take_idx];
        const auto& src = tk.rendered_audio.empty() ? tk.raw_audio : tk.rendered_audio;
        int64_t s0 = std::max<int64_t>(0, sl.start_sample - xfade / 2);
        int64_t s1 = std::min<int64_t>(total_len, sl.end_sample + xfade / 2);
        int64_t len = s1 - s0;
        if (len <= 0) continue;
        for (int64_t i = 0; i < len; ++i) {
            int64_t gi = s0 + i;
            if (gi >= static_cast<int64_t>(src.size())) break;
            float w = 1.0f;
            if (i < xfade && sl.start_sample > 0) {
                w = 0.5f * (1.0f - std::cos(PI_F * static_cast<float>(i) / static_cast<float>(xfade)));
            }
            if (i >= len - xfade && sl.end_sample < total_len) {
                w = std::min(w, 0.5f * (1.0f - std::cos(PI_F * static_cast<float>(len - 1 - i) / static_cast<float>(xfade))));
            }
            session.master_comp_audio[static_cast<size_t>(gi)] += src[static_cast<size_t>(gi)] * w;
            wsum[static_cast<size_t>(gi)] += w;
        }
    }
    for (int64_t i = 0; i < total_len; ++i) {
        if (wsum[static_cast<size_t>(i)] > 1e-4f) {
            session.master_comp_audio[static_cast<size_t>(i)] /= wsum[static_cast<size_t>(i)];
        }
    }
    sanitize_and_softlimit(session.master_comp_audio);
}

void auto_pick_swipe_comp(Session& session, double beats_per_slice) {
    ensure_blood_thread();
    if (session.takes.empty()) return;

    int64_t total_len = 0;
    for (const auto& t : session.takes) {
        total_len = std::max<int64_t>(total_len, static_cast<int64_t>(t.raw_audio.size()));
    }
    if (total_len <= 0) return;

    double spb = 60.0 / std::max(40.0, session.bpm);
    int64_t slice_samps = std::max<int64_t>(SAMPLE_RATE, static_cast<int64_t>(std::round(beats_per_slice * spb * SAMPLE_RATE)));

    session.comp_slices.clear();
    for (int64_t s0 = 0; s0 < total_len; s0 += slice_samps) {
        int64_t s1 = std::min(total_len, s0 + slice_samps);
        int best_ti = 0;
        float best_score = -1.0f;

        // First find active reference RMS across all non-harmony takes in this bar so silent/bleed tracks never win!
        float max_bar_rms = 0.0f;
        for (int ti = 0; ti < static_cast<int>(session.takes.size()); ++ti) {
            const auto& tk = session.takes[ti];
            if (tk.is_harmony_clone || tk.muted || tk.trashed) continue;
            const auto& buf = tk.rendered_audio.empty() ? tk.raw_audio : tk.rendered_audio;
            if (s0 >= static_cast<int64_t>(buf.size())) continue;
            int64_t e = std::min<int64_t>(s1, static_cast<int64_t>(buf.size()));
            double sq = 0.0;
            for (int64_t i = s0; i < e; i += 4) sq += buf[static_cast<size_t>(i)] * buf[static_cast<size_t>(i)];
            float r = std::sqrt(static_cast<float>(sq / std::max<int64_t>(1, (e - s0) / 4)));
            if (r > max_bar_rms) max_bar_rms = r;
        }

        for (int ti = 0; ti < static_cast<int>(session.takes.size()); ++ti) {
            const auto& tk = session.takes[ti];
            if (tk.is_harmony_clone || tk.muted || tk.trashed) continue;
            const auto& buf = tk.rendered_audio.empty() ? tk.raw_audio : tk.rendered_audio;
            if (s0 >= static_cast<int64_t>(buf.size())) continue;
            int64_t e = std::min<int64_t>(s1, static_cast<int64_t>(buf.size()));

            float pk = 0.0f;
            double sq = 0.0;
            for (int64_t i = s0; i < e; ++i) {
                float v = std::abs(buf[static_cast<size_t>(i)]);
                if (v > pk) pk = v;
                sq += v * v;
            }
            float rms = std::sqrt(static_cast<float>(sq / std::max<int64_t>(1, e - s0)));
            // Never pick a silent or headphone-bleed-only take over an active vocal/instrument bar!
            if (max_bar_rms > 0.01f && rms < max_bar_rms * 0.30f) {
                continue;
            }
            float snr_db = std::max(0.0f, lin_to_db(rms) - lin_to_db(tk.noise_floor_rms));

            // Pitch in-key ratio across slice frames
            int f0 = std::clamp(static_cast<int>(s0 / HOP_SAMPLES), 0, tk.num_frames);
            int f1 = std::clamp(static_cast<int>(e / HOP_SAMPLES), f0, tk.num_frames);
            int voiced = 0, in_key = 0;
            for (int f = f0; f < f1; ++f) {
                float m = tk.edited_midi.empty() ? tk.smooth_midi[f] : tk.edited_midi[f];
                if (m > 24.0f) {
                    ++voiced;
                    float sn = nova_align_snap_midi(m, session.key_root_pc, session.scale_kind);
                    if (std::abs(m - sn) <= 0.35f) ++in_key;
                }
            }
            float ik_ratio = (voiced > 3) ? (static_cast<float>(in_key) / static_cast<float>(voiced)) : 0.78f;
            float lag = tk.is_guide ? 0.0f : tk.metrics.after_lag_ms;

            float sc = nova_align_score_comp_region(ik_ratio, lag, snr_db, pk);
            if (tk.vocal_audit.valid) {
                sc += 0.08f * (((tk.vocal_audit.diction_score + tk.vocal_audit.vowel_score) * 0.5f) - 80.0f);
            }
            if (tk.starred) sc += 8.0f;
            if (sc > best_score) {
                best_score = sc;
                best_ti = ti;
            }
        }
        session.comp_slices.push_back({s0, s1, best_ti, best_score, false});
    }

    session.comp_enabled = true;
    render_master_comp(session);
}

void set_comp_slice_take(Session& session, int slice_idx, int take_idx) {
    if (slice_idx < 0 || slice_idx >= static_cast<int>(session.comp_slices.size())) return;
    if (take_idx < 0 || take_idx >= static_cast<int>(session.takes.size())) return;
    session.comp_slices[slice_idx].take_idx = take_idx;
    session.comp_slices[slice_idx].user_manual = true;
    session.comp_enabled = true;
    render_master_comp(session);
}

AlignMetrics measure_alignment_metrics(const Take& guide, const Take& take, bool use_rendered) {
    AlignMetrics m{};
    const auto& ref = guide.raw_audio;
    const auto& src_before = take.raw_audio;
    const auto& src_after = use_rendered && !take.rendered_audio.empty() ? take.rendered_audio : take.raw_audio;

    auto compute_env_lag = [&](const std::vector<float>& a, const std::vector<float>& b,
                               float& out_mean_lag_ms, float& out_zcorr, float& out_cons_lag_ms) {
        int L = static_cast<int>(std::min(a.size(), b.size()));
        int n_f = L / HOP_SAMPLES;
        if (n_f < 40) {
            out_mean_lag_ms = 0.0f;
            out_zcorr = 0.0f;
            out_cons_lag_ms = 0.0f;
            return;
        }
        std::vector<float> e1(static_cast<size_t>(n_f), 0.0f), e2(static_cast<size_t>(n_f), 0.0f);
        std::vector<float> d1(static_cast<size_t>(n_f), 0.0f), d2(static_cast<size_t>(n_f), 0.0f);
        for (int f = 0; f < n_f; ++f) {
            float s1 = 0.0f, s2 = 0.0f;
            int off = f * HOP_SAMPLES;
            for (int i = 0; i < HOP_SAMPLES; ++i) {
                s1 += a[static_cast<size_t>(off + i)] * a[static_cast<size_t>(off + i)];
                s2 += b[static_cast<size_t>(off + i)] * b[static_cast<size_t>(off + i)];
            }
            e1[static_cast<size_t>(f)] = std::sqrt(s1 / HOP_SAMPLES);
            e2[static_cast<size_t>(f)] = std::sqrt(s2 / HOP_SAMPLES);
            if (f > 0) {
                d1[static_cast<size_t>(f)] = std::max(0.0f, e1[static_cast<size_t>(f)] - e1[static_cast<size_t>(f - 1)]);
                d2[static_cast<size_t>(f)] = std::max(0.0f, e2[static_cast<size_t>(f)] - e2[static_cast<size_t>(f - 1)]);
            }
        }

        // Measure phrase-level timing using mean-subtracted Pearson envelope + onset correlation
        // across active modulated windows (skips flat sustained plateaus & uncorrelated non-matching windows!).
        const int win = 160; // 800 ms vocal phrase window (avoids 16th-note syllable aliasing!)
        const int step = 60;
        double lag_sum = 0.0, zc_sum = 0.0;
        int cnt = 0;
        for (int s = 0; s + win <= n_f; s += step) {
            float pk1 = 0.0f, pk2 = 0.0f;
            double m1 = 0.0;
            for (int k = 0; k < win; ++k) {
                pk1 = std::max(pk1, e1[static_cast<size_t>(s + k)]);
                pk2 = std::max(pk2, e2[static_cast<size_t>(s + k)]);
                m1 += e1[static_cast<size_t>(s + k)];
            }
            if (pk1 < 0.015f || pk2 < 0.008f) continue;
            m1 /= static_cast<double>(win);
            double var1 = 0.0;
            for (int k = 0; k < win; ++k) {
                double dv = e1[static_cast<size_t>(s + k)] - m1;
                var1 += dv * dv;
            }
            // Skip flat sustained plateaus with negligible envelope modulation (no timing landmark!)
            if (std::sqrt(var1 / win) < 0.008) continue;

            auto corr_at = [&](int lag) -> float {
                double dot_d = 0.0, nd1 = 1e-12, nd2 = 1e-12;
                double dot_e = 0.0, ne1 = 1e-12, ne2 = 1e-12;
                double mu1 = 0.0, mu2 = 0.0;
                int ov = 0;
                for (int k = 0; k < win; ++k) {
                    int k2 = k + lag;
                    if (k2 < 0 || k2 >= win) continue;
                    mu1 += e1[static_cast<size_t>(s + k)];
                    mu2 += e2[static_cast<size_t>(s + k2)];
                    ++ov;
                }
                if (ov < win / 2) return -1.0f;
                mu1 /= ov;
                mu2 /= ov;
                for (int k = 0; k < win; ++k) {
                    int k2 = k + lag;
                    if (k2 < 0 || k2 >= win) continue;
                    double dd1 = d1[static_cast<size_t>(s + k)];
                    double dd2 = d2[static_cast<size_t>(s + k2)];
                    dot_d += dd1 * dd2;
                    nd1 += dd1 * dd1;
                    nd2 += dd2 * dd2;
                    double ee1 = e1[static_cast<size_t>(s + k)] - mu1;
                    double ee2 = e2[static_cast<size_t>(s + k2)] - mu2;
                    dot_e += ee1 * ee2;
                    ne1 += ee1 * ee1;
                    ne2 += ee2 * ee2;
                }
                double cd = dot_d / std::sqrt(nd1 * nd2);
                double ce = dot_e / std::sqrt(ne1 * ne2);
                return static_cast<float>(0.38 * cd + 0.62 * ce);
            };

            float zc = corr_at(0);
            int best_l = 0;
            float best_c = zc;
            for (int l = -36; l <= 36; ++l) {
                if (l == 0) continue;
                float c = corr_at(l);
                // Require genuine correlation gain (> +0.01) before moving off 0 lag
                if (c > best_c && c > zc + 0.01f) {
                    best_c = c;
                    best_l = l;
                }
            }
            if (best_c >= 0.56f) {
                zc_sum += zc;
                lag_sum += std::abs(best_l) * 5.0;
                ++cnt;
            }
        }
        if (cnt > 0) {
            out_mean_lag_ms = static_cast<float>(lag_sum / cnt);
            out_zcorr = static_cast<float>(zc_sum / cnt);
        }

        // Measure consonant-specific lag around Guide's ZONE_CONSONANT spans!
        double c_lag_sum = 0.0;
        int c_cnt = 0;
        int f = 0;
        const int g_frames = std::min(n_f, static_cast<int>(guide.zones.size()));
        while (f < g_frames) {
            if (guide.zones[static_cast<size_t>(f)] != ZONE_CONSONANT) { ++f; continue; }
            int cs = f;
            while (f < g_frames && guide.zones[static_cast<size_t>(f)] == ZONE_CONSONANT) ++f;
            int mid = (cs + f) / 2;
            int w0 = std::max(0, mid - 20);
            int w1 = std::min(n_f, mid + 20);
            int wl = w1 - w0;
            if (wl < 16) continue;
            double mr = 0.0;
            for (int k = 0; k < wl; ++k) mr += e1[static_cast<size_t>(w0 + k)];
            mr /= wl;
            double vr = 1e-12;
            for (int k = 0; k < wl; ++k) { double dv = e1[static_cast<size_t>(w0 + k)] - mr; vr += dv * dv; }
            int best_l = 0;
            float best_c = -1e9f;
            for (int l = -30; l <= 30; ++l) {
                if (w0 + l < 0 || w1 + l > n_f) continue;
                double ms = 0.0;
                for (int k = 0; k < wl; ++k) ms += e2[static_cast<size_t>(w0 + l + k)];
                ms /= wl;
                double dot = 0.0, vs = 1e-12;
                for (int k = 0; k < wl; ++k) {
                    double er = e1[static_cast<size_t>(w0 + k)] - mr;
                    double es = e2[static_cast<size_t>(w0 + l + k)] - ms;
                    dot += er * es;
                    vs += es * es;
                }
                float c = static_cast<float>(dot / std::sqrt(vr * vs));
                if (c > best_c) { best_c = c; best_l = l; }
            }
            if (best_c >= 0.55f) {
                c_lag_sum += std::abs(best_l) * 5.0;
                ++c_cnt;
            }
        }
        out_cons_lag_ms = (c_cnt > 0) ? static_cast<float>(c_lag_sum / c_cnt) : out_mean_lag_ms;
    };

    compute_env_lag(ref, src_before, m.before_lag_ms, m.zero_lag_corr_before, m.consonant_before_ms);
    compute_env_lag(ref, src_after, m.after_lag_ms, m.zero_lag_corr_after, m.consonant_after_ms);

    // Stereo phase correlation between guide and rendered take
    int L = static_cast<int>(std::min(ref.size(), src_after.size()));
    double dot = 0.0, na = 1e-12, nb = 1e-12;
    for (int i = 0; i < L; i += 2) {
        dot += static_cast<double>(ref[i]) * static_cast<double>(src_after[i]);
        na += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        nb += static_cast<double>(src_after[i]) * static_cast<double>(src_after[i]);
    }
    m.phase_corr = static_cast<float>(dot / std::sqrt(na * nb));
    return m;
}

void align_and_render_session(Session& session, bool only_selected) {
    sync_transient_snap_context(session);
    const Take* guide = nullptr;
    for (const auto& t : session.takes) {
        if (t.is_guide) {
            guide = &t;
            break;
        }
    }
    if (!guide && !session.takes.empty()) {
        session.takes[0].is_guide = true;
        guide = &session.takes[0];
    }
    if (!guide) return;

    // Render guide first (so if guide has pitch edits, Match-Guide doubles see the updated guide pitch!)
    for (auto& t : session.takes) {
        if (t.is_guide && !t.locked) {
            render_take(t, nullptr, session.key_root_pc, session.scale_kind);
        }
    }

    // Parallel align + render across all non-guide unlocked takes using up to hardware_concurrency threads!
    std::vector<int> targets;
    for (int i = 0; i < static_cast<int>(session.takes.size()); ++i) {
        auto& t = session.takes[i];
        if (t.is_guide || t.locked) continue;
        if (only_selected && i != session.selected_take_idx && !t.selected) continue;
        targets.push_back(i);
    }

    const int n_threads = std::min(static_cast<int>(targets.size()),
                                   std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_threads));

    for (int w = 0; w < n_threads; ++w) {
        workers.emplace_back([&, w]() {
            for (size_t idx = static_cast<size_t>(w); idx < targets.size(); idx += static_cast<size_t>(n_threads)) {
                Take& tk = session.takes[targets[idx]];
                align_take_to_guide(tk, *guide, session.sel_start_sample, session.sel_end_sample);
                render_take(tk, guide, session.key_root_pc, session.scale_kind);
            }
        });
    }
    for (auto& th : workers) th.join();
}

void render_all_takes_session(Session& session) {
    sync_transient_snap_context(session);
    const Take* guide = nullptr;
    for (const auto& t : session.takes) {
        if (t.is_guide) { guide = &t; break; }
    }
    for (auto& t : session.takes) {
        if (t.is_guide && !t.locked) {
            render_take(t, nullptr, session.key_root_pc, session.scale_kind);
        }
    }
    std::vector<int> targets;
    for (int i = 0; i < static_cast<int>(session.takes.size()); ++i) {
        if (!session.takes[i].is_guide && !session.takes[i].locked) targets.push_back(i);
    }
    const int n_threads = std::min(static_cast<int>(targets.size()),
                                   std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_threads));
    for (int w = 0; w < n_threads; ++w) {
        workers.emplace_back([&, w]() {
            for (size_t idx = static_cast<size_t>(w); idx < targets.size(); idx += static_cast<size_t>(n_threads)) {
                Take& tk = session.takes[targets[idx]];
                render_take(tk, guide, session.key_root_pc, session.scale_kind);
            }
        });
    }
    for (auto& th : workers) th.join();
}

int auto_promote_best_guide_take(Session& session, const std::string& layer_id) {
    if (session.takes.empty()) return -1;

    auto active_dur_samples = [](const Take& t) -> int64_t {
        if (t.clip_end_sample > t.clip_start_sample) {
            return t.clip_end_sample - t.clip_start_sample;
        }
        if (t.sample_count > 0) return t.sample_count;
        return static_cast<int64_t>(t.raw_audio.size());
    };

    const double bpm = (session.bpm > 10.0) ? session.bpm : 128.0;
    const int64_t eight_bars_samples = static_cast<int64_t>(std::llround((60.0 / bpm) * 32.0 * static_cast<double>(SAMPLE_RATE)));
    const int64_t sixteen_bars_samples = static_cast<int64_t>(std::llround((60.0 / bpm) * 64.0 * static_cast<double>(SAMPLE_RATE)));

    int cur_guide_idx = -1;
    int64_t cur_guide_dur = 0;
    int best_idx = -1;
    int64_t best_dur = -1;

    for (int i = 0; i < static_cast<int>(session.takes.size()); ++i) {
        const auto& t = session.takes[static_cast<size_t>(i)];
        if (t.trashed) continue;
        if (!layer_id.empty() && t.layer_id != layer_id) continue;
        const int64_t dur = active_dur_samples(t);
        if (t.is_guide && cur_guide_idx < 0) {
            cur_guide_idx = i;
            cur_guide_dur = dur;
        }
        if (dur > best_dur) {
            best_dur = dur;
            best_idx = i;
        }
    }

    if (best_idx < 0) return -1;
    const bool need_promote = (cur_guide_idx < 0) ||
        (cur_guide_dur < eight_bars_samples && best_dur >= sixteen_bars_samples && best_idx != cur_guide_idx);
    if (!need_promote) return -1;

    for (int i = 0; i < static_cast<int>(session.takes.size()); ++i) {
        session.takes[static_cast<size_t>(i)].is_guide = (i == best_idx);
    }
    Take& g = session.takes[static_cast<size_t>(best_idx)];
    g.sibilant_duck_db = 0.0f;
    g.breath_gain_db = 0.0f;
    g.match_guide_tail = false;
    g.dirty_render = true;
    return best_idx;
}

int duplicate_take_as_harmony(Session& session, int source_idx, int32_t harmony_mode, float pan) {
    if (source_idx < 0 || source_idx >= static_cast<int>(session.takes.size())) return -1;
    Take clone = session.takes[source_idx];
    clone.id = session.next_take_id++;
    clone.parent_take_id = session.takes[source_idx].id;
    clone.is_guide = false;
    clone.is_harmony_clone = true;
    clone.align_enabled = !session.takes[source_idx].is_guide; // Clone of Guide is already 0ms locked!
    clone.locked = false;
    clone.selected = true;
    clone.harmony_mode = harmony_mode;
    clone.pitch_correct_pct = 85.0f;
    clone.sibilant_duck_db = -8.0f; // Keep cloned harmony consonants soft under the lead!
    clone.pan = std::clamp(pan, -1.0f, 1.0f);
    clone.gain_db = -4.5f;
    clone.micro_detune_cents = (pan < 0.0f) ? -6.0f : (pan > 0.0f ? 6.0f : 4.0f);
    clone.name = session.takes[source_idx].name + " [" + harmony_name(harmony_mode) + "]";
    // Distinct lavender/violet/emerald harmony lane tint
    clone.color_r = (harmony_mode == HARM_THIRD_UP || harmony_mode == HARM_FIFTH_UP) ? 0.68f : 0.16f;
    clone.color_g = (harmony_mode == HARM_THIRD_UP || harmony_mode == HARM_FIFTH_UP) ? 0.45f : 0.92f;
    clone.color_b = 0.98f;
    clone.dirty_render = true;

    const Take* guide = nullptr;
    for (const auto& t : session.takes) {
        if (t.is_guide) { guide = &t; break; }
    }
    render_take(clone, guide, session.key_root_pc, session.scale_kind);
    session.takes.push_back(std::move(clone));
    int new_idx = static_cast<int>(session.takes.size()) - 1;
    session.selected_take_idx = new_idx;
    return new_idx;
}

bool split_blob_at_frame(Take& take, int frame) {
    auto recompute_half_stats = [&](PitchBlob& pb) {
        int s = std::clamp(pb.start_frame, 0, take.num_frames);
        int e = std::clamp(pb.end_frame, s, take.num_frames);
        std::vector<float> vals;
        vals.reserve(static_cast<size_t>(std::max(1, e - s)));
        for (int f = s; f < e; ++f) {
            if (f < static_cast<int>(take.smooth_midi.size()) && take.smooth_midi[static_cast<size_t>(f)] > 24.0f) {
                vals.push_back(take.smooth_midi[static_cast<size_t>(f)]);
            }
        }
        if (!vals.empty()) {
            std::sort(vals.begin(), vals.end());
            pb.orig_midi = vals[vals.size() / 2];
            int n = static_cast<int>(vals.size());
            if (n >= 6) {
                float m0 = take.smooth_midi[static_cast<size_t>(s + (e - s) / 6)];
                float m1 = take.smooth_midi[static_cast<size_t>(std::max(s, e - 1 - (e - s) / 6))];
                if (m0 > 24.0f && m1 > 24.0f) pb.drift_cents = (m1 - m0) * 100.0f;
            }
        }
    };
    for (size_t i = 0; i < take.blobs.size(); ++i) {
        auto& b = take.blobs[i];
        if (frame > b.start_frame + 4 && frame < b.end_frame - 4) {
            PitchBlob right = b;
            b.end_frame = frame;
            b.coda_end_frame = frame;
            right.start_frame = frame;
            right.onset_start_frame = frame;
            recompute_half_stats(b);
            recompute_half_stats(right);
            take.blobs.insert(take.blobs.begin() + static_cast<ptrdiff_t>(i + 1), right);
            take.dirty_render = true;
            return true;
        }
    }
    return false;
}

bool merge_blob_with_next(Take& take, int blob_idx) {
    if (blob_idx < 0 || blob_idx + 1 >= static_cast<int>(take.blobs.size())) return false;
    auto& a = take.blobs[blob_idx];
    const auto& b = take.blobs[blob_idx + 1];
    int len_a = std::max(1, a.end_frame - a.start_frame);
    int len_b = std::max(1, b.end_frame - b.start_frame);
    a.end_frame = b.end_frame;
    a.orig_midi = (a.orig_midi * len_a + b.orig_midi * len_b) / static_cast<float>(len_a + len_b);
    take.blobs.erase(take.blobs.begin() + static_cast<ptrdiff_t>(blob_idx + 1));
    take.dirty_render = true;
    return true;
}

int split_blobs_at_sample_range(Take& take, int64_t start_samp, int64_t end_samp) {
    if (end_samp <= start_samp) return 0;
    int f0 = static_cast<int>(std::max<int64_t>(0, start_samp / HOP_SAMPLES));
    int f1 = static_cast<int>(std::max<int64_t>(f0 + 1, end_samp / HOP_SAMPLES));
    int splits = 0;
    if (split_blob_at_frame(take, f1)) ++splits;
    if (split_blob_at_frame(take, f0)) ++splits;
    for (auto& b : take.blobs) {
        b.selected = (b.end_frame > f0 && b.start_frame < f1);
    }
    return splits;
}

void parse_key_string(const std::string& key_str, int32_t& out_root_pc, int32_t& out_scale_kind) {
    if (key_str.empty()) return;
    std::string s = key_str;
    // Trim leading spaces
    size_t pos = s.find_first_not_of(" \t");
    if (pos == std::string::npos) return;
    s = s.substr(pos);

    char letter = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
    int pc = 0;
    switch (letter) {
        case 'C': pc = 0; break;
        case 'D': pc = 2; break;
        case 'E': pc = 4; break;
        case 'F': pc = 5; break;
        case 'G': pc = 7; break;
        case 'A': pc = 9; break;
        case 'B': pc = 11; break;
        default: return;
    }
    size_t idx = 1;
    if (idx < s.size() && (s[idx] == '#' || s[idx] == 'b')) {
        pc = (pc + (s[idx] == '#' ? 1 : 11)) % 12;
        ++idx;
    }
    std::string rest = s.substr(idx);
    std::string low = rest;
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    out_root_pc = pc;
    if (low.find("dorian") != std::string::npos) {
        out_scale_kind = SCALE_DORIAN;
    } else if (low.find("mixo") != std::string::npos) {
        out_scale_kind = SCALE_MIXOLYDIAN;
    } else if (low.find("harm") != std::string::npos) {
        out_scale_kind = SCALE_HARMONIC_MINOR;
    } else if (low.find("min") != std::string::npos || low == "m") {
        out_scale_kind = SCALE_MINOR;
    } else if (low.find("maj") != std::string::npos || low.empty()) {
        out_scale_kind = SCALE_MAJOR;
    }
}

bool detect_key_from_audio(const std::vector<float>& audio, int sample_rate,
                           int32_t& out_root_pc, int32_t& out_scale_kind) {
    if (sample_rate < 8000 || sample_rate > 384000) return false;
    if (audio.size() < 2048) return false;

    constexpr int N = 8192;
    const int hop = (audio.size() > static_cast<size_t>(sample_rate) * 60u) ? 8192 : 4096;
    const int n_bins = N / 2 + 1;
    const float bin_hz = static_cast<float>(sample_rate) / static_cast<float>(N);

    std::vector<float> win(N);
    for (int i = 0; i < N; ++i) {
        win[static_cast<size_t>(i)] =
            0.5f * (1.0f - std::cos(2.0f * PI_F * static_cast<float>(i) / static_cast<float>(N - 1)));
    }

    struct BinMap {
        int bin = 0;
        int pc = 0;
        float weight = 0.0f;
    };
    std::vector<BinMap> bin_maps;
    bin_maps.reserve(static_cast<size_t>(n_bins));
    const int k_min = std::max(1, static_cast<int>(std::ceil(65.0f / bin_hz)));
    const int k_max = std::min(n_bins - 1, static_cast<int>(std::floor(2600.0f / bin_hz)));
    for (int k = k_min; k <= k_max; ++k) {
        float hz = static_cast<float>(k) * bin_hz;
        float mf = hz_to_midi(hz);
        int mi = static_cast<int>(std::round(mf));
        float dist = mf - static_cast<float>(mi);
        float tuning_w = std::exp(-0.5f * (dist / 0.28f) * (dist / 0.28f));
        float freq_w = (hz <= 280.0f) ? 1.25f : (hz <= 1200.0f ? 1.0f : 0.65f);
        int pc = ((mi % 12) + 12) % 12;
        bin_maps.push_back({k, pc, tuning_w * freq_w});
    }
    if (bin_maps.empty()) return false;

    float* fft_in = fftwf_alloc_real(N);
    fftwf_complex* fft_out = fftwf_alloc_complex(n_bins);
    if (!fft_in || !fft_out) {
        if (fft_in) fftwf_free(fft_in);
        if (fft_out) fftwf_free(fft_out);
        return false;
    }
    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_fftw_plan_mutex);
        plan = fftwf_plan_dft_r2c_1d(N, fft_in, fft_out, FFTW_ESTIMATE);
    }
    if (!plan) {
        fftwf_free(fft_in);
        fftwf_free(fft_out);
        return false;
    }

    std::array<double, 12> chroma{};
    chroma.fill(0.0);
    int active_frames = 0;
    double tonal_weight_sum = 0.0;

    const size_t n_samp = audio.size();
    size_t step = static_cast<size_t>(hop);
    if (n_samp > static_cast<size_t>(N)) {
        const size_t est_frames = (n_samp - static_cast<size_t>(N)) / step + 1;
        if (est_frames > 600) {
            step = (n_samp - static_cast<size_t>(N)) / 600;
            if (step < static_cast<size_t>(hop)) step = static_cast<size_t>(hop);
        }
    }

    std::vector<float> mag(static_cast<size_t>(n_bins), 0.0f);
    for (size_t pos = 0; pos == 0 || pos + static_cast<size_t>(N) <= n_samp; pos += step) {
        double sum_sq = 0.0;
        for (int i = 0; i < N; ++i) {
            float s = (pos + static_cast<size_t>(i) < n_samp) ? audio[pos + static_cast<size_t>(i)] : 0.0f;
            if (!std::isfinite(s)) s = 0.0f;
            sum_sq += static_cast<double>(s) * static_cast<double>(s);
            fft_in[i] = s * win[static_cast<size_t>(i)];
        }
        const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(N)));
        if (rms < 1e-4f) {
            if (n_samp <= static_cast<size_t>(N)) break;
            continue;
        }

        fftwf_execute(plan);

        double sum_mag = 0.0;
        double sum_log_mag = 0.0;
        int cnt_bins = 0;
        float frame_max_mag = 0.0f;
        for (int k = k_min; k <= k_max; ++k) {
            float re = fft_out[k][0];
            float im = fft_out[k][1];
            float m = std::sqrt(re * re + im * im);
            mag[static_cast<size_t>(k)] = m;
            if (m > frame_max_mag) frame_max_mag = m;
            sum_mag += static_cast<double>(m);
            sum_log_mag += std::log(static_cast<double>(m) + 1e-12);
            ++cnt_bins;
        }
        if (cnt_bins <= 0 || frame_max_mag <= 1e-7f) {
            if (n_samp <= static_cast<size_t>(N)) break;
            continue;
        }
        const double arith_mean = sum_mag / static_cast<double>(cnt_bins);
        const double geom_mean = std::exp(sum_log_mag / static_cast<double>(cnt_bins));
        const double flatness = std::clamp(geom_mean / std::max(arith_mean, 1e-12), 0.0, 1.0);
        // Reject broadband white/pink noise (magnitude flatness ~0.84) while passing dense distorted mixes
        if (flatness > 0.68) {
            if (n_samp <= static_cast<size_t>(N)) break;
            continue;
        }
        const double tonality = std::clamp(1.0 - flatness * 1.35, 0.05, 1.0);

        std::array<double, 12> f_chroma{};
        f_chroma.fill(0.0);
        for (const auto& bm : bin_maps) {
            float m = mag[static_cast<size_t>(bm.bin)];
            if (m <= static_cast<float>(arith_mean) * 1.25f) continue;
            float m_l = (bm.bin > 0) ? mag[static_cast<size_t>(bm.bin - 1)] : 0.0f;
            float m_r = (bm.bin + 1 < n_bins) ? mag[static_cast<size_t>(bm.bin + 1)] : 0.0f;
            float peak_boost = (m >= m_l && m >= m_r) ? 1.0f : 0.35f;
            f_chroma[static_cast<size_t>(bm.pc)] +=
                static_cast<double>(m * m) * static_cast<double>(bm.weight * peak_boost);
        }

        double f_norm = 0.0;
        for (double v : f_chroma) f_norm += v;
        if (f_norm > 1e-12) {
            const double fw = static_cast<double>(rms) * tonality;
            for (int pc = 0; pc < 12; ++pc) {
                chroma[static_cast<size_t>(pc)] += (f_chroma[static_cast<size_t>(pc)] / f_norm) * fw;
            }
            tonal_weight_sum += fw;
            ++active_frames;
        }
        if (n_samp <= static_cast<size_t>(N)) break;
    }

    {
        std::lock_guard<std::mutex> lk(g_fftw_plan_mutex);
        fftwf_destroy_plan(plan);
    }
    fftwf_free(fft_in);
    fftwf_free(fft_out);

    if (active_frames == 0 || tonal_weight_sum <= 1e-9) {
        return false;
    }

    double c_sum = 0.0, c_max = 0.0, c_min = 1e30;
    for (double v : chroma) {
        c_sum += v;
        if (v > c_max) c_max = v;
        if (v < c_min) c_min = v;
    }
    if (c_sum <= 1e-12) return false;
    const double c_mean = c_sum / 12.0;
    if ((c_max - c_min) / std::max(c_mean, 1e-12) < 0.35) {
        return false;
    }

    // Standard Krumhansl-Kessler major & minor pitch-class correlation profiles
    static constexpr double KS_MAJOR[12] = {
        6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88
    };
    static constexpr double KS_MINOR[12] = {
        6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17
    };

    auto pearson_corr = [&](int root_pc, const double* profile) -> double {
        double p_mean = 0.0;
        for (int i = 0; i < 12; ++i) p_mean += profile[i];
        p_mean /= 12.0;

        double num = 0.0, dc = 0.0, dp = 0.0;
        for (int i = 0; i < 12; ++i) {
            double cv = chroma[static_cast<size_t>((root_pc + i) % 12)] - c_mean;
            double pv = profile[i] - p_mean;
            num += cv * pv;
            dc += cv * cv;
            dp += pv * pv;
        }
        double denom = std::sqrt(dc * dp);
        return (denom > 1e-12) ? (num / denom) : -1.0;
    };

    double best_r = -2.0;
    int32_t best_root = 0;
    int32_t best_scale = SCALE_MINOR;
    for (int root = 0; root < 12; ++root) {
        double r_maj = pearson_corr(root, KS_MAJOR);
        if (r_maj > best_r) {
            best_r = r_maj;
            best_root = root;
            best_scale = SCALE_MAJOR;
        }
        double r_min = pearson_corr(root, KS_MINOR);
        if (r_min > best_r) {
            best_r = r_min;
            best_root = root;
            best_scale = SCALE_MINOR;
        }
    }

    if (best_r < 0.25) {
        return false;
    }
    out_root_pc = best_root;
    out_scale_kind = best_scale;
    return true;
}

namespace {
std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += c;
    }
    return out;
}

void write_be16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void write_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void write_vlq(std::vector<uint8_t>& out, uint32_t v) {
    uint8_t buf[5];
    int n = 0;
    buf[n++] = static_cast<uint8_t>(v & 0x7Fu);
    v >>= 7;
    while (v > 0u && n < 5) {
        buf[n++] = static_cast<uint8_t>((v & 0x7Fu) | 0x80u);
        v >>= 7;
    }
    for (int i = n - 1; i >= 0; --i) out.push_back(buf[i]);
}

// Lightweight recursive-descent JSON DOM for full Session save/load fidelity
// Uses parallel key/value vectors so both g++ and clang++ compile with zero incomplete-type errors.
struct JsonVal {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<JsonVal> arr;
    std::vector<std::string> obj_keys;
    std::vector<JsonVal> obj_vals;

    const JsonVal* get(const std::string& key) const {
        if (type != Object) return nullptr;
        for (size_t i = 0; i < obj_keys.size() && i < obj_vals.size(); ++i) {
            if (obj_keys[i] == key) return &obj_vals[i];
        }
        return nullptr;
    }
    std::string str(const std::string& key, const std::string& def = "") const {
        const JsonVal* v = get(key);
        return (v && v->type == String) ? v->sval : def;
    }
    double num(const std::string& key, double def = 0.0) const {
        const JsonVal* v = get(key);
        return (v && v->type == Number) ? v->nval : def;
    }
    bool boolean(const std::string& key, bool def = false) const {
        const JsonVal* v = get(key);
        return (v && v->type == Bool) ? v->bval : def;
    }
};

struct JsonParser {
    const std::string& s;
    size_t p = 0;

    void skip_ws() {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    }

    static int hex_digit(char ch) {
        if (ch >= '0' && ch <= '9') return ch - '0';
        if (ch >= 'a' && ch <= 'f') return 10 + (ch - 'a');
        if (ch >= 'A' && ch <= 'F') return 10 + (ch - 'A');
        return -1;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < s.size()) {
                ++p;
                char c = s[p++];
                if (c == 'n') out.push_back('\n');
                else if (c == 'r') out.push_back('\r');
                else if (c == 't') out.push_back('\t');
                else if (c == 'b') out.push_back('\b');
                else if (c == 'f') out.push_back('\f');
                else if (c == 'u' && p + 4 <= s.size()) {
                    int h0 = hex_digit(s[p]), h1 = hex_digit(s[p + 1]),
                        h2 = hex_digit(s[p + 2]), h3 = hex_digit(s[p + 3]);
                    if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                        uint32_t cp = static_cast<uint32_t>((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                        p += 4;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && p + 6 <= s.size() && s[p] == '\\' && s[p + 1] == 'u') {
                            int l0 = hex_digit(s[p + 2]), l1 = hex_digit(s[p + 3]),
                                l2 = hex_digit(s[p + 4]), l3 = hex_digit(s[p + 5]);
                            if (l0 >= 0 && l1 >= 0 && l2 >= 0 && l3 >= 0) {
                                uint32_t lo = static_cast<uint32_t>((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                    p += 6;
                                }
                            }
                        }
                        append_utf8(out, cp);
                    } else {
                        out.push_back('u');
                    }
                } else {
                    out.push_back(c);
                }
            } else {
                out.push_back(s[p++]);
            }
        }
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= s.size()) return false;
        char c = s[p];
        if (c == '"') {
            out.type = JsonVal::String;
            return parse_string(out.sval);
        }
        if (c == '{') {
            out.type = JsonVal::Object;
            ++p;
            skip_ws();
            if (p < s.size() && s[p] == '}') { ++p; return true; }
            while (p < s.size()) {
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (p >= s.size() || s[p] != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_val(v)) return false;
                out.obj_keys.push_back(std::move(k));
                out.obj_vals.push_back(std::move(v));
                skip_ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.type = JsonVal::Array;
            ++p;
            skip_ws();
            if (p < s.size() && s[p] == ']') { ++p; return true; }
            while (p < s.size()) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (s.compare(p, 4, "true") == 0) {
            out.type = JsonVal::Bool;
            out.bval = true;
            p += 4;
            return true;
        }
        if (s.compare(p, 5, "false") == 0) {
            out.type = JsonVal::Bool;
            out.bval = false;
            p += 5;
            return true;
        }
        if (s.compare(p, 4, "null") == 0) {
            out.type = JsonVal::Null;
            p += 4;
            return true;
        }
        // Number
        size_t start = p;
        if (s[p] == '-' || s[p] == '+') ++p;
        while (p < s.size() && ((s[p] >= '0' && s[p] <= '9') || s[p] == '.' || s[p] == 'e' || s[p] == 'E' || s[p] == '+' || s[p] == '-')) {
            ++p;
        }
        if (p == start) return false;
        try {
            out.type = JsonVal::Number;
            out.nval = std::stod(s.substr(start, p - start));
            return true;
        } catch (...) {
            return false;
        }
    }
};
} // namespace

bool export_take_to_midi(const Session& session, int take_idx, const std::string& out_mid_path, std::string* err) {
    if (take_idx < 0 || take_idx >= static_cast<int>(session.takes.size())) {
        if (err) *err = "Invalid take index for MIDI export";
        return false;
    }
    const Take& tk = session.takes[static_cast<size_t>(take_idx)];
    const double bpm = std::clamp(session.bpm, 20.0, 300.0);
    constexpr uint16_t PPQ = 480;
    const double ticks_per_sec = (bpm / 60.0) * static_cast<double>(PPQ);

    struct MidiEvt {
        uint32_t tick = 0;
        int order = 0; // 0 = meta, 1 = note-off, 2 = note-on
        std::vector<uint8_t> data;
    };
    std::vector<MidiEvt> evts;

    // Track name meta-event
    {
        std::string nm = tk.name.empty() ? "NOVA Align MIDI" : tk.name;
        if (nm.size() > 120) nm.resize(120);
        MidiEvt e;
        e.tick = 0;
        e.order = 0;
        e.data.push_back(0xFFu);
        e.data.push_back(0x03u);
        e.data.push_back(static_cast<uint8_t>(nm.size()));
        e.data.insert(e.data.end(), nm.begin(), nm.end());
        evts.push_back(std::move(e));
    }

    // Exact BPM tempo meta-event (microseconds per quarter note)
    {
        uint32_t us_per_q = static_cast<uint32_t>(std::round(60000000.0 / bpm));
        MidiEvt e;
        e.tick = 0;
        e.order = 0;
        e.data = {
            0xFFu, 0x51u, 0x03u,
            static_cast<uint8_t>((us_per_q >> 16) & 0xFFu),
            static_cast<uint8_t>((us_per_q >> 8) & 0xFFu),
            static_cast<uint8_t>(us_per_q & 0xFFu)
        };
        evts.push_back(std::move(e));
    }

    // 4/4 Time Signature meta-event
    {
        MidiEvt e;
        e.tick = 0;
        e.order = 0;
        e.data = {0xFFu, 0x58u, 0x04u, 0x04u, 0x02u, 0x18u, 0x08u};
        evts.push_back(std::move(e));
    }

    auto db_to_vel = [](float rms_db) -> uint8_t {
        float norm = std::clamp((rms_db + 42.0f) / 34.0f, 0.0f, 1.0f);
        return static_cast<uint8_t>(std::clamp(static_cast<int>(std::round(48.0f + norm * 74.0f)), 32, 124));
    };

    if (tk.track_mode == TrackMode::GuitarPoly && !tk.chords.empty()) {
        // Export polyphonic guitar chords with realistic guitar voicing & 12-tick strum stagger!
        static const std::vector<int> VOICINGS[10] = {
            {0, 4, 7, 12},     // Maj
            {0, 3, 7, 12},     // Min
            {0, 7, 12},        // Power5
            {0, 4, 7, 11},     // Maj7
            {0, 3, 7, 10},     // Min7
            {0, 4, 7, 10},     // Dom7
            {0, 2, 7, 12},     // Sus2
            {0, 5, 7, 12},     // Sus4
            {0, 3, 6, 12},     // Dim
            {0, 4, 8, 12},     // Aug
        };
        for (const auto& cb : tk.chords) {
            double s_sec = std::max(0.0, static_cast<double>(cb.start_frame) * HOP_SEC);
            double e_sec = std::max(s_sec + 0.06, static_cast<double>(cb.end_frame) * HOP_SEC);
            uint32_t t0 = static_cast<uint32_t>(std::round(s_sec * ticks_per_sec));
            uint32_t t1 = std::max(t0 + 60u, static_cast<uint32_t>(std::round(e_sec * ticks_per_sec)));
            int q = std::clamp(cb.quality, 0, 9);
            int shift = static_cast<int>(std::round(cb.pitch_shift_st));
            int root_midi = 48 + ((cb.root_pc % 12) + 12) % 12 + shift;
            uint8_t vel = db_to_vel(cb.avg_rms_db);
            uint32_t stagger = 0;
            if (!cb.notes.empty()) {
                for (const auto& cn : cb.notes) {
                    if (cn.muted) continue;
                    int nm = static_cast<int>(std::round(cn.orig_midi + cn.pitch_offset_st + cb.pitch_shift_st));
                    uint8_t note = static_cast<uint8_t>(std::clamp(nm, 24, 108));
                    uint8_t nvel = db_to_vel(cb.avg_rms_db + cn.gain_db + cb.gain_db);
                    uint32_t nt0 = t0 + stagger;
                    uint32_t nt1 = std::max(nt0 + 30u, t1);
                    evts.push_back({nt0, 2, {0x90u, note, nvel}});
                    evts.push_back({nt1, 1, {0x80u, note, 0u}});
                    stagger += 12u;
                }
            } else {
                for (int iv : VOICINGS[q]) {
                    uint8_t note = static_cast<uint8_t>(std::clamp(root_midi + iv, 24, 108));
                    uint32_t nt0 = t0 + stagger;
                    uint32_t nt1 = std::max(nt0 + 30u, t1);
                    evts.push_back({nt0, 2, {0x90u, note, vel}});
                    evts.push_back({nt1, 1, {0x80u, note, 0u}});
                    stagger += 12u;
                }
            }
        }
    } else {
        // Export monophonic Vocal / Bass PitchBlobs at their live edited pitch!
        struct NoteSpan {
            uint32_t t0;
            uint32_t t1;
            uint8_t note;
            uint8_t vel;
        };
        std::vector<NoteSpan> notes;
        notes.reserve(tk.blobs.size());
        for (const auto& b : tk.blobs) {
            double s_sec = std::max(0.0, static_cast<double>(b.start_frame) * HOP_SEC + static_cast<double>(b.time_start_offset_ms) * 0.001);
            double e_sec = std::max(s_sec + 0.04, static_cast<double>(b.end_frame) * HOP_SEC + static_cast<double>(b.time_end_offset_ms) * 0.001);
            uint32_t t0 = static_cast<uint32_t>(std::round(s_sec * ticks_per_sec));
            uint32_t t1 = std::max(t0 + 30u, static_cast<uint32_t>(std::round(e_sec * ticks_per_sec)));

            // Compute median/mean live edited pitch across blob frames
            double p_sum = 0.0;
            int p_cnt = 0;
            if (!tk.edited_midi.empty()) {
                int f0 = std::clamp(b.start_frame, 0, static_cast<int>(tk.edited_midi.size()));
                int f1 = std::clamp(b.end_frame, f0, static_cast<int>(tk.edited_midi.size()));
                for (int f = f0; f < f1; ++f) {
                    if (tk.edited_midi[static_cast<size_t>(f)] > 24.0f) {
                        p_sum += tk.edited_midi[static_cast<size_t>(f)];
                        ++p_cnt;
                    }
                }
            }
            float midi_f = (p_cnt > 0) ? static_cast<float>(p_sum / p_cnt) : (b.orig_midi + b.pitch_offset_st);
            if (midi_f <= 20.0f) continue;
            uint8_t note = static_cast<uint8_t>(std::clamp(static_cast<int>(std::round(midi_f)), 24, 108));
            notes.push_back({t0, t1, note, db_to_vel(b.avg_rms_db)});
        }
        // Prevent monophonic overlap on consecutive notes
        for (size_t i = 0; i + 1 < notes.size(); ++i) {
            if (notes[i].t1 > notes[i + 1].t0) {
                notes[i].t1 = std::max(notes[i].t0 + 15u, notes[i + 1].t0);
            }
        }
        for (const auto& ns : notes) {
            evts.push_back({ns.t0, 2, {0x90u, ns.note, ns.vel}});
            evts.push_back({ns.t1, 1, {0x80u, ns.note, 0u}});
        }
    }

    std::stable_sort(evts.begin(), evts.end(), [](const MidiEvt& a, const MidiEvt& b) {
        if (a.tick != b.tick) return a.tick < b.tick;
        return a.order < b.order;
    });

    std::vector<uint8_t> track_bytes;
    track_bytes.reserve(evts.size() * 6 + 16);
    uint32_t prev_tick = 0;
    for (const auto& e : evts) {
        uint32_t dt = (e.tick >= prev_tick) ? (e.tick - prev_tick) : 0u;
        write_vlq(track_bytes, dt);
        track_bytes.insert(track_bytes.end(), e.data.begin(), e.data.end());
        prev_tick = std::max(prev_tick, e.tick);
    }
    // End of Track meta-event
    write_vlq(track_bytes, 0u);
    track_bytes.push_back(0xFFu);
    track_bytes.push_back(0x2Fu);
    track_bytes.push_back(0x00u);

    std::vector<uint8_t> smf;
    smf.reserve(14 + 8 + track_bytes.size());
    // MThd header chunk (Format 0, 1 track, 480 PPQ)
    smf.insert(smf.end(), {'M', 'T', 'h', 'd'});
    write_be32(smf, 6u);
    write_be16(smf, 0u);
    write_be16(smf, 1u);
    write_be16(smf, PPQ);
    // MTrk chunk
    smf.insert(smf.end(), {'M', 'T', 'r', 'k'});
    write_be32(smf, static_cast<uint32_t>(track_bytes.size()));
    smf.insert(smf.end(), track_bytes.begin(), track_bytes.end());

    std::ofstream ofs(out_mid_path, std::ios::binary);
    if (!ofs) {
        if (err) *err = "Cannot open MIDI file for write: " + out_mid_path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(smf.data()), static_cast<std::streamsize>(smf.size()));
    if (!ofs.good()) {
        if (err) *err = "Failed writing MIDI bytes to: " + out_mid_path;
        return false;
    }
    return true;
}

namespace {

// Pure C++20 SHA-256 (FIPS 180-4) for compact 16-hex audio integrity fingerprints
std::string sha256_hex_16(const uint8_t* data, size_t len) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    auto ror = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto process_block = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24) |
                   (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(blk[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    size_t pos = 0;
    while (pos + 64 <= len) {
        process_block(data + pos);
        pos += 64;
    }
    uint8_t tail[128]{};
    size_t rem = len - pos;
    if (rem > 0) std::memcpy(tail, data + pos, rem);
    tail[rem] = 0x80u;
    size_t pad_blocks = (rem >= 56) ? 2 : 1;
    uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    size_t end = pad_blocks * 64;
    for (int i = 0; i < 8; ++i) {
        tail[end - 1 - i] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);
    }
    process_block(tail);
    if (pad_blocks == 2) process_block(tail + 64);

    char out[17];
    std::snprintf(out, sizeof(out), "%08x%08x", h[0], h[1]);
    return std::string(out);
}

bool blob_has_user_edits(const PitchBlob& b) {
    return std::fabs(b.pitch_offset_st) > 1e-3f ||
           std::fabs(b.pitch_snap_pct) > 1e-3f ||
           std::fabs(b.drift_smooth_pct) > 1e-3f ||
           std::fabs(b.vibrato_scale_pct - 100.0f) > 1e-2f ||
           std::fabs(b.vib_add_depth_c) > 1e-3f ||
           std::fabs(b.formant_shift_st) > 1e-3f ||
           std::fabs(b.gain_db) > 1e-3f ||
           std::fabs(b.time_start_offset_ms) > 1e-3f ||
           std::fabs(b.time_end_offset_ms) > 1e-3f ||
           std::fabs(b.transition_pct - 35.0f) > 1e-2f ||
           b.custom_pitch_params ||
           b.custom_transient_snap ||
           std::fabs(b.transient_snap_pct) > 1e-3f;
}

void apply_blob_deltas_to_take(Take& tk, const std::vector<BlobDelta>& deltas) {
    if (deltas.empty()) return;
    for (const auto& d : deltas) {
        int target = -1;
        if (d.blob_index >= 0 && d.blob_index < static_cast<int>(tk.blobs.size())) {
            const auto& b = tk.blobs[static_cast<size_t>(d.blob_index)];
            if (d.end_frame <= d.start_frame ||
                (std::abs(b.start_frame - d.start_frame) <= 12 && std::abs(b.end_frame - d.end_frame) <= 12)) {
                target = d.blob_index;
            }
        }
        if (target < 0 && d.end_frame > d.start_frame) {
            int best_ov = 0;
            for (int i = 0; i < static_cast<int>(tk.blobs.size()); ++i) {
                int ov = std::min(tk.blobs[static_cast<size_t>(i)].end_frame, d.end_frame) -
                         std::max(tk.blobs[static_cast<size_t>(i)].start_frame, d.start_frame);
                if (ov > best_ov) { best_ov = ov; target = i; }
            }
        }
        if (target < 0 && tk.blobs.empty()) {
            PitchBlob pb;
            pb.start_frame = d.start_frame;
            pb.end_frame = d.end_frame;
            pb.orig_midi = d.orig_midi;
            tk.blobs.push_back(pb);
            target = static_cast<int>(tk.blobs.size()) - 1;
        }
        if (target >= 0) {
            auto& b = tk.blobs[static_cast<size_t>(target)];
            b.pitch_offset_st = d.pitch_offset_st;
            b.pitch_snap_pct = d.pitch_snap_pct;
            b.drift_smooth_pct = d.drift_smooth_pct;
            b.vibrato_scale_pct = d.vibrato_scale_pct;
            b.vib_add_depth_c = d.vib_add_depth_c;
            b.vib_add_rate_hz = d.vib_add_rate_hz;
            b.vib_add_delay_ms = d.vib_add_delay_ms;
            b.formant_shift_st = d.formant_shift_st;
            b.gain_db = d.gain_db;
            b.time_start_offset_ms = d.time_start_offset_ms;
            b.time_end_offset_ms = d.time_end_offset_ms;
            b.transition_pct = d.transition_pct;
            b.custom_pitch_params = d.custom_pitch_params;
            b.transient_snap_pct = d.transient_snap_pct;
            b.custom_transient_snap = d.custom_transient_snap;
        }
    }
}

void write_mic_coaching_json(std::ostringstream& os, const MicCoaching& mc) {
    os << "{\"delivery_mode\":\"" << json_escape(mc.delivery_mode)
       << "\",\"distance_in\":\"" << json_escape(mc.distance_in)
       << "\",\"angle_deg\":\"" << json_escape(mc.angle_deg)
       << "\",\"hpf_300hz_on\":" << (mc.hpf_300hz_on ? "true" : "false")
       << ",\"pad_20db_on\":" << (mc.pad_20db_on ? "true" : "false")
       << ",\"preamp_gain_hint\":\"" << json_escape(mc.preamp_gain_hint)
       << "\",\"technique_cue\":\"" << json_escape(mc.technique_cue) << "\"}";
}

void parse_mic_coaching_json(const JsonVal* obj, MicCoaching& mc) {
    if (!obj || obj->type != JsonVal::Object) return;
    if (!obj->str("delivery_mode").empty()) mc.delivery_mode = obj->str("delivery_mode");
    if (!obj->str("distance_in").empty()) mc.distance_in = obj->str("distance_in");
    if (!obj->str("angle_deg").empty()) mc.angle_deg = obj->str("angle_deg");
    mc.hpf_300hz_on = obj->boolean("hpf_300hz_on", mc.hpf_300hz_on);
    mc.pad_20db_on = obj->boolean("pad_20db_on", mc.pad_20db_on);
    if (!obj->str("preamp_gain_hint").empty()) mc.preamp_gain_hint = obj->str("preamp_gain_hint");
    if (!obj->str("technique_cue").empty()) mc.technique_cue = obj->str("technique_cue");
}

void write_phrase_audit_array_json(std::ostringstream& os, const std::vector<PhraseAuditOverlay>& overlays) {
    os << "[";
    for (size_t i = 0; i < overlays.size(); ++i) {
        const auto& ov = overlays[i];
        if (i > 0) os << ",";
        os << "{\"start_beat\":" << ov.start_beat
           << ",\"end_beat\":" << ov.end_beat
           << ",\"verdict\":\"" << json_escape(ov.verdict)
           << "\",\"diction_score\":" << ov.diction_score
           << ",\"vowel_score\":" << ov.vowel_score
           << ",\"short_cue\":\"" << json_escape(ov.short_cue)
           << "\",\"fx_rack_hint\":\"" << json_escape(ov.fx_rack_hint)
           << "\",\"mic_flag\":\"" << json_escape(ov.mic_flag) << "\"}";
    }
    os << "]";
}

void parse_phrase_audit_array_json(const JsonVal* arr, std::vector<PhraseAuditOverlay>& out) {
    if (!arr || arr->type != JsonVal::Array) return;
    out.clear();
    for (const auto& o : arr->arr) {
        if (o.type != JsonVal::Object) continue;
        PhraseAuditOverlay ov;
        ov.start_beat = o.num("start_beat", 0.0);
        ov.end_beat = o.num("end_beat", 0.0);
        ov.verdict = o.str("verdict", "KEEP");
        ov.diction_score = static_cast<float>(o.num("diction_score", 100.0));
        ov.vowel_score = static_cast<float>(o.num("vowel_score", 100.0));
        ov.short_cue = o.str("short_cue");
        ov.fx_rack_hint = o.str("fx_rack_hint");
        ov.mic_flag = o.str("mic_flag");
        out.push_back(std::move(ov));
    }
}

void write_vocal_guide_json_into(std::ostringstream& os, const VocalGuide& vg) {
    os << "{\"active_variation_id\":\"" << json_escape(vg.active_variation_id)
       << "\",\"active_layer_id\":\"" << json_escape(vg.active_layer_id)
       << "\",\"guide_synth_mode\":\"" << guide_synth_mode_name(vg.guide_synth_mode)
       << "\",\"guide_synth_timbre\":\"" << guide_synth_timbre_name(vg.guide_synth_timbre)
       << "\",\"guide_gain_db\":" << vg.guide_gain_db
       << ",\"cue_tone_enabled\":" << (vg.cue_tone_enabled ? "true" : "false")
       << ",\"cue_tone_mode\":\"" << json_escape(vg.cue_tone_mode)
       << "\",\"cue_tone_gain_db\":" << vg.cue_tone_gain_db
       << ",\"guide_duck_floor_db\":" << vg.guide_duck_floor_db
       << ",\"harmony_preview_mode\":\"" << harmony_preview_mode_name(vg.harmony_preview_mode)
       << "\",\"lead_ref_gain_db\":" << vg.lead_ref_gain_db
       << ",\"show_ghost_lead_visual\":" << (vg.show_ghost_lead_visual ? "true" : "false")
       << ",\"zoom_bars\":" << vg.zoom_bars
       << ",\"tolerance_cents\":" << vg.tolerance_cents
       << ",\"hear_lead_on_harmony\":" << (vg.hear_lead_on_harmony ? "true" : "false")
       << ",\"show_lyric_bounce\":" << (vg.show_lyric_bounce ? "true" : "false")
       << ",\"piano_roll_snap_beats\":" << vg.piano_roll_snap_beats
       << ",\"default_mic_coaching\":";
    write_mic_coaching_json(os, vg.default_mic_coaching);
    os << ",\"variations\":[";
    for (size_t vi = 0; vi < vg.variations.size(); ++vi) {
        const auto& v = vg.variations[vi];
        if (vi > 0) os << ",";
        os << "{\"id\":\"" << json_escape(v.id)
           << "\",\"name\":\"" << json_escape(v.name)
           << "\",\"source\":\"" << json_escape(v.source)
           << "\",\"vibe_tags\":[";
        for (size_t ti = 0; ti < v.vibe_tags.size(); ++ti) {
            if (ti > 0) os << ",";
            os << "\"" << json_escape(v.vibe_tags[ti]) << "\"";
        }
        os << "],\"metrics\":{\"prosody_score\":" << v.metrics.prosody_score
           << ",\"chord_tone_ratio\":" << v.metrics.chord_tone_ratio
           << ",\"max_midi\":" << v.metrics.max_midi
           << "},\"layers\":[";
        for (size_t li = 0; li < v.layers.size(); ++li) {
            const auto& l = v.layers[li];
            if (li > 0) os << ",";
            os << "{\"id\":\"" << json_escape(l.id)
               << "\",\"role\":\"" << json_escape(l.role)
               << "\",\"name\":\"" << json_escape(l.name)
               << "\",\"default_pan\":" << l.default_pan
               << ",\"default_gain_db\":" << l.default_gain_db
               << ",\"delivery\":\"" << json_escape(l.delivery)
               << "\",\"source_mode\":\"" << json_escape(l.source_mode)
               << "\",\"fx_cue\":\"" << json_escape(l.fx_cue)
               << "\",\"dry_cut_ms\":" << l.dry_cut_ms
               << ",\"trigger_pocket_bar\":" << l.trigger_pocket_bar
               << ",\"muted\":" << (l.muted ? "true" : "false")
               << ",\"solo\":" << (l.solo ? "true" : "false")
               << ",\"ghost_overlay\":" << (l.ghost_overlay ? "true" : "false")
               << ",\"guide_vocal_path\":\"" << json_escape(l.guide_vocal_path)
               << "\",\"guide_vocal_source\":\"" << json_escape(l.guide_vocal_source)
               << "\",\"guide_vocal_start_beat\":" << l.guide_vocal_start_beat
               << ",\"guide_vocal_bpm\":" << l.guide_vocal_bpm
               << ",\"phrases\":[";
            for (size_t pi = 0; pi < l.phrases.size(); ++pi) {
                const auto& ph = l.phrases[pi];
                if (pi > 0) os << ",";
                os << "{\"id\":\"" << json_escape(ph.id)
                   << "\",\"section\":\"" << json_escape(ph.section)
                   << "\",\"bar\":" << ph.bar
                   << ",\"bars\":" << ph.bars
                   << ",\"entry_class\":\"" << json_escape(ph.entry_class)
                   << "\",\"contour\":\"" << json_escape(ph.contour)
                   << "\",\"lyric_display\":\"" << json_escape(ph.lyric_display)
                   << "\",\"bounce_kind\":\"" << json_escape(ph.bounce_kind)
                   << "\",\"parent_phrase_id\":\"" << json_escape(ph.parent_phrase_id)
                   << "\",\"role_badge\":\"" << json_escape(ph.role_badge)
                   << "\",\"adlib_kind\":\"" << json_escape(ph.adlib_kind)
                   << "\",\"mic_coaching\":";
                write_mic_coaching_json(os, ph.mic_coaching);
                os << ",\"syllables\":[";
                for (size_t si = 0; si < ph.syllables.size(); ++si) {
                    const auto& sy = ph.syllables[si];
                    if (si > 0) os << ",";
                    os << "{\"text\":\"" << json_escape(sy.text)
                       << "\",\"word_idx\":" << sy.word_idx
                       << ",\"syl_idx\":" << sy.syl_idx
                       << ",\"p_center_beat\":" << sy.p_center_beat
                       << ",\"pre_beat_offset_ms\":" << sy.pre_beat_offset_ms
                       << ",\"duration_beats\":" << sy.duration_beats
                       << ",\"midi_pitch\":" << sy.midi_pitch
                       << ",\"stress\":" << sy.stress
                       << ",\"vowel\":\"" << json_escape(sy.vowel)
                       << "\",\"vowel_class\":\"" << json_escape(sy.vowel_class)
                       << "\",\"onset_c\":\"" << json_escape(sy.onset_c)
                       << "\",\"coda_c\":\"" << json_escape(sy.coda_c)
                       << "\",\"is_pickup\":" << (sy.is_pickup ? "true" : "false")
                       << ",\"is_anticipation\":" << (sy.is_anticipation ? "true" : "false")
                       << ",\"vibrato_target\":" << (sy.vibrato_target ? "true" : "false")
                       << ",\"breath_after_beats\":" << sy.breath_after_beats
                       << ",\"vowel_mod_hint\":\"" << json_escape(sy.vowel_mod_hint)
                       << "\",\"rhyme_key\":\"" << json_escape(sy.rhyme_key)
                       << "\",\"arpabet\":\"" << json_escape(sy.arpabet)
                       << "\",\"layer_role\":\"" << json_escape(sy.layer_role)
                       << "\",\"is_stutter_hit\":" << (sy.is_stutter_hit ? "true" : "false")
                       << ",\"is_melisma\":" << (sy.is_melisma ? "true" : "false")
                       << ",\"is_content_word\":" << (sy.is_content_word ? "true" : "false")
                       << ",\"is_bounce_answer\":" << (sy.is_bounce_answer ? "true" : "false")
                       << ",\"display_text\":\"" << json_escape(sy.display_text)
                       << "\",\"phonetic_slice\":\"" << json_escape(sy.phonetic_slice)
                       << "\",\"source_word\":\"" << json_escape(sy.source_word)
                       << "\",\"glide_ms\":" << sy.glide_ms
                       << ",\"drift_pct\":" << sy.drift_pct
                       << ",\"vibrato_depth_cents\":" << sy.vibrato_depth_cents
                       << ",\"vibrato_rate_hz\":" << sy.vibrato_rate_hz << "}";
                }
                os << "]}";
            }
            os << "]}";
        }
        os << "]}";
    }
    os << "],\"active_redo_overlays\":";
    write_phrase_audit_array_json(os, vg.active_redo_overlays);
    os << "}";
}

void parse_vocal_guide_json_from(const JsonVal* obj, VocalGuide& vg) {
    if (!obj || obj->type != JsonVal::Object) return;
    // P0-1: unwrap nested guide.vocal_guide payloads safely
    while (obj->type == JsonVal::Object && !obj->get("variations")) {
        if (const JsonVal* inner = obj->get("vocal_guide"); inner && inner->type == JsonVal::Object) {
            obj = inner;
        } else if (const JsonVal* g = obj->get("guide"); g && g->type == JsonVal::Object) {
            obj = g;
        } else {
            break;
        }
    }
    vg.active_variation_id = obj->str("active_variation_id", vg.active_variation_id);
    vg.active_layer_id = obj->str("active_layer_id", vg.active_layer_id.empty() ? "lead" : vg.active_layer_id);

    std::string gsm = obj->str("guide_synth_mode");
    const bool has_gsm = !gsm.empty();
    if (gsm == "off") vg.set_guide_synth_mode(GuideSynthMode::Off);
    else if (gsm == "always_on") vg.set_guide_synth_mode(GuideSynthMode::AlwaysOn);
    else if (gsm == "auto_duck") vg.set_guide_synth_mode(GuideSynthMode::AutoDuck);

    std::string gst = obj->str("guide_synth_timbre");
    if (gst == "warm_hybrid") vg.guide_synth_timbre = GuideSynthTimbre::WarmHybrid;
    else if (gst == "formant_bright") vg.guide_synth_timbre = GuideSynthTimbre::FormantBright;
    else if (gst == "soft_bell") vg.guide_synth_timbre = GuideSynthTimbre::SoftBell;
    else if (gst == "sung_vocal") vg.guide_synth_timbre = GuideSynthTimbre::SungVocal;
    else if (gst == "formant_warm") vg.guide_synth_timbre = GuideSynthTimbre::FormantWarm;

    vg.guide_gain_db = std::clamp(static_cast<float>(obj->num("guide_gain_db", vg.guide_gain_db)), -24.0f, 12.0f);
    if (const JsonVal* cte = obj->get("cue_tone_enabled"); cte && cte->type == JsonVal::Bool) {
        vg.cue_tone_enabled = cte->bval;
    }
    std::string ctm = obj->str("cue_tone_mode");
    if (ctm == "start_note" || ctm == "root_plus_start" || ctm == "off") {
        vg.cue_tone_mode = ctm;
    }
    vg.cue_tone_gain_db = std::clamp(static_cast<float>(obj->num("cue_tone_gain_db", vg.cue_tone_gain_db)), -30.0f, 6.0f);
    vg.guide_duck_floor_db = std::clamp(static_cast<float>(obj->num("guide_duck_floor_db", vg.guide_duck_floor_db)), -24.0f, 0.0f);
    std::string hpm = obj->str("harmony_preview_mode");
    if (hpm == "target_only") vg.harmony_preview_mode = HarmonyPreviewMode::TargetOnly;
    else if (hpm == "target_plus_ghost_lead") vg.harmony_preview_mode = HarmonyPreviewMode::TargetPlusGhostLead;
    else if (hpm == "lead_only") vg.harmony_preview_mode = HarmonyPreviewMode::LeadOnly;
    else if (hpm == "interval_cue") vg.harmony_preview_mode = HarmonyPreviewMode::IntervalCue;
    vg.lead_ref_gain_db = std::clamp(static_cast<float>(obj->num("lead_ref_gain_db", vg.lead_ref_gain_db)), -30.0f, 6.0f);
    if (const JsonVal* glv = obj->get("show_ghost_lead_visual"); glv && glv->type == JsonVal::Bool) {
        vg.show_ghost_lead_visual = glv->bval;
    }
    vg.zoom_bars = std::clamp(static_cast<float>(obj->num("zoom_bars", vg.zoom_bars)), 0.5f, 12.0f);
    vg.tolerance_cents = static_cast<float>(obj->num("tolerance_cents", vg.tolerance_cents));
    if (const JsonVal* slb = obj->get("show_lyric_bounce"); slb && slb->type == JsonVal::Bool) {
        vg.show_lyric_bounce = slb->bval;
    }
    if (const JsonVal* psb = obj->get("piano_roll_snap_beats"); psb && psb->type == JsonVal::Number) {
        vg.piano_roll_snap_beats = std::clamp(static_cast<float>(psb->nval), -1.0f, 2.0f);
    }
    if (const JsonVal* hl = obj->get("hear_lead_on_harmony"); hl && hl->type == JsonVal::Bool) {
        if (!has_gsm) {
            vg.set_hear_lead_enabled(hl->bval);
        } else if (!hl->bval && vg.guide_synth_mode != GuideSynthMode::Off) {
            vg.set_hear_lead_enabled(false);
        }
    }
    parse_mic_coaching_json(obj->get("default_mic_coaching"), vg.default_mic_coaching);

    if (const JsonVal* v_arr = obj->get("variations"); v_arr && v_arr->type == JsonVal::Array) {
        struct SavedGuideVocal {
            std::string path;
            std::vector<float> audio;
            float speed_cached = 1.0f;
            std::vector<float> stretched;
        };
        std::unordered_map<std::string, SavedGuideVocal> saved_vocals;
        for (auto& old_v : vg.variations) {
            for (auto& old_l : old_v.layers) {
                if (!old_l.guide_vocal_path.empty() && !old_l.guide_vocal_audio.empty()) {
                    std::string key = old_v.id + '\0' + old_l.id;
                    saved_vocals[key] = SavedGuideVocal{
                        old_l.guide_vocal_path,
                        std::move(old_l.guide_vocal_audio),
                        old_l.guide_vocal_speed_cached,
                        std::move(old_l.guide_vocal_stretched)
                    };
                }
            }
        }
        vg.variations.clear();
        for (const auto& vo : v_arr->arr) {
            if (vo.type != JsonVal::Object) continue;
            VocalVariation v;
            v.id = vo.str("id", "var_a");
            v.name = vo.str("name", v.id);
            v.source = vo.str("source", "ai:nova");
            if (const JsonVal* tags = vo.get("vibe_tags"); tags && tags->type == JsonVal::Array) {
                for (const auto& t : tags->arr) {
                    if (t.type == JsonVal::String) v.vibe_tags.push_back(t.sval);
                }
            }
            if (const JsonVal* mo = vo.get("metrics"); mo && mo->type == JsonVal::Object) {
                v.metrics.prosody_score = static_cast<float>(mo->num("prosody_score", 0.0));
                v.metrics.chord_tone_ratio = static_cast<float>(mo->num("chord_tone_ratio", 0.0));
                v.metrics.max_midi = static_cast<int>(mo->num("max_midi", 65));
            }
            if (const JsonVal* l_arr = vo.get("layers"); l_arr && l_arr->type == JsonVal::Array) {
                for (const auto& lo : l_arr->arr) {
                    if (lo.type != JsonVal::Object) continue;
                    VocalLayer l;
                    l.id = lo.str("id", "lead");
                    l.role = lo.str("role", l.id);
                    l.name = lo.str("name", l.id);
                    l.default_pan = static_cast<float>(lo.num("default_pan", 0.0));
                    l.default_gain_db = static_cast<float>(lo.num("default_gain_db", 0.0));
                    l.delivery = lo.str("delivery", "sung_chest_mix");
                    l.source_mode = lo.str("source_mode");
                    l.fx_cue = lo.str("fx_cue");
                    l.dry_cut_ms = static_cast<int>(lo.num("dry_cut_ms", -1));
                    l.trigger_pocket_bar = static_cast<int>(lo.num("trigger_pocket_bar", 0));
                    l.muted = lo.boolean("muted", false);
                    l.solo = lo.boolean("solo", false);
                    l.ghost_overlay = lo.boolean("ghost_overlay", false);
                    l.guide_vocal_path = lo.str("guide_vocal_path");
                    l.guide_vocal_source = lo.str("guide_vocal_source");
                    l.guide_vocal_start_beat = lo.num("guide_vocal_start_beat", 0.0);
                    l.guide_vocal_bpm = lo.num("guide_vocal_bpm", 0.0);
                    if (!l.guide_vocal_path.empty()) {
                        std::string skey = v.id + '\0' + l.id;
                        auto sit = saved_vocals.find(skey);
                        if (sit != saved_vocals.end() && sit->second.path == l.guide_vocal_path) {
                            l.guide_vocal_audio = std::move(sit->second.audio);
                            l.guide_vocal_speed_cached = sit->second.speed_cached;
                            l.guide_vocal_stretched = std::move(sit->second.stretched);
                        }
                    }
                    if (const JsonVal* p_arr = lo.get("phrases"); p_arr && p_arr->type == JsonVal::Array) {
                        for (const auto& po : p_arr->arr) {
                            if (po.type != JsonVal::Object) continue;
                            VocalPhrase ph;
                            ph.id = po.str("id");
                            ph.section = po.str("section", "verse");
                            ph.bar = static_cast<int>(po.num("bar", 1));
                            ph.bars = std::max(0.125, po.num("bars", 2.0));
                            ph.entry_class = po.str("entry_class", "on_beat_1");
                            ph.contour = po.str("contour", "arch");
                            ph.lyric_display = po.str("lyric_display");
                            ph.bounce_kind = po.str("bounce_kind");
                            ph.parent_phrase_id = po.str("parent_phrase_id");
                            ph.role_badge = po.str("role_badge");
                            ph.adlib_kind = po.str("adlib_kind");
                            parse_mic_coaching_json(po.get("mic_coaching"), ph.mic_coaching);
                            if (const JsonVal* s_arr = po.get("syllables"); s_arr && s_arr->type == JsonVal::Array) {
                                for (const auto& so : s_arr->arr) {
                                    if (so.type != JsonVal::Object) continue;
                                    VocalSyllable sy;
                                    sy.text = so.str("text");
                                    sy.word_idx = static_cast<int>(so.num("word_idx", 0));
                                    sy.syl_idx = static_cast<int>(so.num("syl_idx", 0));
                                    sy.p_center_beat = so.num("p_center_beat", 0.0);
                                    sy.pre_beat_offset_ms = static_cast<float>(so.num("pre_beat_offset_ms", 0.0));
                                    sy.duration_beats = so.num("duration_beats", 0.5);
                                    sy.midi_pitch = static_cast<float>(so.num("midi_pitch", 60.0));
                                    sy.stress = static_cast<int>(so.num("stress", 0));
                                    sy.vowel = so.str("vowel");
                                    sy.vowel_class = so.str("vowel_class");
                                    sy.onset_c = so.str("onset_c");
                                    sy.coda_c = so.str("coda_c");
                                    sy.is_pickup = so.boolean("is_pickup", false);
                                    sy.is_anticipation = so.boolean("is_anticipation", false);
                                    sy.vibrato_target = so.boolean("vibrato_target", false);
                                    sy.breath_after_beats = static_cast<float>(so.num("breath_after_beats", 0.0));
                                    sy.vowel_mod_hint = so.str("vowel_mod_hint");
                                    sy.rhyme_key = so.str("rhyme_key");
                                    sy.arpabet = so.str("arpabet");
                                    sy.layer_role = so.str("layer_role");
                                    sy.is_stutter_hit = so.boolean("is_stutter_hit", false);
                                    sy.is_melisma = so.boolean("is_melisma", sy.text == "-");
                                    sy.is_content_word = so.boolean("is_content_word", true);
                                    sy.is_bounce_answer = so.boolean("is_bounce_answer", false);
                                    sy.display_text = so.str("display_text");
                                    sy.phonetic_slice = so.str("phonetic_slice");
                                    sy.source_word = so.str("source_word");
                                    sy.glide_ms = std::clamp(static_cast<float>(so.num("glide_ms", 75.0)), 0.0f, 240.0f);
                                    sy.drift_pct = std::clamp(static_cast<float>(so.num("drift_pct", 100.0)), 0.0f, 180.0f);
                                    {
                                        float vdc = static_cast<float>(so.num("vibrato_depth_cents", -1.0));
                                        sy.vibrato_depth_cents = (std::isfinite(vdc) && vdc >= 0.0f) ? vdc : -1.0f;
                                        float vrz = static_cast<float>(so.num("vibrato_rate_hz", 5.4));
                                        sy.vibrato_rate_hz = std::clamp(std::isfinite(vrz) ? vrz : 5.4f, 3.5f, 8.0f);
                                    }
                                    ph.syllables.push_back(std::move(sy));
                                }
                            }
                            l.phrases.push_back(std::move(ph));
                        }
                    }
                    v.layers.push_back(std::move(l));
                }
            }
            vg.variations.push_back(std::move(v));
        }
    }
    vg.active_redo_overlays.clear();
    parse_phrase_audit_array_json(obj->get("active_redo_overlays"), vg.active_redo_overlays);
    normalize_vocal_guide_syllables(vg);
}

} // namespace

std::string generate_session_uuid() {
    std::random_device rd;
    uint64_t t = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    std::mt19937_64 rng(rd() ^ (t << 17));
    uint64_t a = (rng() & 0xFFFFFFFFFFFF0FFFULL) | 0x0000000000004000ULL;
    uint64_t b = (rng() & 0x3FFFFFFFFFFFFFFFULL) | 0x8000000000000000ULL;
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%08x-%04x-%04x-%04x-%012llx",
                  static_cast<uint32_t>(a >> 32),
                  static_cast<uint32_t>((a >> 16) & 0xFFFFu),
                  static_cast<uint32_t>(a & 0xFFFFu),
                  static_cast<uint32_t>(b >> 48),
                  static_cast<unsigned long long>(b & 0xFFFFFFFFFFFFULL));
    return std::string(buf);
}

std::string compute_audio_sha256_16(const std::vector<float>& mono) {
    if (mono.empty()) return "";
    return sha256_hex_16(reinterpret_cast<const uint8_t*>(mono.data()), mono.size() * sizeof(float));
}

bool compress_zlib(const std::string& raw, std::vector<uint8_t>& out_comp) {
    out_comp.clear();
    if (raw.empty()) return true;
    uLongf dest_len = compressBound(static_cast<uLong>(raw.size()));
    out_comp.resize(dest_len);
    if (compress2(out_comp.data(), &dest_len,
                  reinterpret_cast<const Bytef*>(raw.data()), static_cast<uLong>(raw.size()),
                  Z_DEFAULT_COMPRESSION) != Z_OK) {
        out_comp.clear();
        return false;
    }
    out_comp.resize(dest_len);
    return true;
}

bool decompress_zlib(const uint8_t* comp, size_t comp_len, size_t expected_raw_len, std::string& out_raw) {
    out_raw.clear();
    if (!comp || comp_len == 0 || expected_raw_len == 0) return false;
    if (expected_raw_len > 16u * 1024u * 1024u) return false;
    out_raw.resize(expected_raw_len);
    uLongf dest_len = static_cast<uLongf>(expected_raw_len);
    if (uncompress(reinterpret_cast<Bytef*>(out_raw.data()), &dest_len,
                   comp, static_cast<uLong>(comp_len)) != Z_OK) {
        out_raw.clear();
        return false;
    }
    out_raw.resize(dest_len);
    return true;
}

bool persist_take_wav_dual(const Session& session, Take& take, std::string* err) {
    if (take.raw_audio.empty()) {
        if (err) *err = "No raw audio to persist";
        return false;
    }
    namespace fs = std::filesystem;
    std::string uuid = session.session_uuid.empty() ? generate_session_uuid() : session.session_uuid;
    std::string short_uuid = uuid.substr(0, std::min<size_t>(8, uuid.size()));
    std::string layer = take.layer_id.empty() ? "take" : take.layer_id;
    for (char& c : layer) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '-') c = '_';
    }
    std::string fname = short_uuid + "_" + layer + "_t" + std::to_string(take.id) + ".wav";

    // Strip leading timeline padding so persisted WAV starts cleanly at clip start
    std::vector<float> clip_buf;
    if (take.timeline_offset_samples > 0 && take.timeline_offset_samples < static_cast<int64_t>(take.raw_audio.size())) {
        clip_buf.assign(take.raw_audio.begin() + take.timeline_offset_samples, take.raw_audio.end());
    } else {
        clip_buf = take.raw_audio;
    }
    take.sha256_16 = compute_audio_sha256_16(clip_buf);
    take.sample_count = static_cast<int64_t>(clip_buf.size());

    // 1. Always write to guaranteed local vault fallback (~/.local/share/nova-align/vault/<uuid>/)
    const char* home = std::getenv("HOME");
    fs::path vault_dir = home
        ? (fs::path(home) / ".local" / "share" / "nova-align" / "vault" / uuid)
        : (fs::path("/tmp/nova-align-vault") / uuid);
    std::error_code ec;
    fs::create_directories(vault_dir, ec);
    fs::path vault_wav = vault_dir / fname;
    if (!save_wav_24bit_48k(vault_wav.string(), clip_buf, err)) {
        return false;
    }
    take.source_abs_fallback = vault_wav.string();

    // 2. If Bitwig project_dir is known & exists, mirror into <project_dir>/recordings/nova-align/takes/
    if (!session.project_dir.empty() && fs::exists(session.project_dir)) {
        fs::path rel = fs::path("recordings") / "nova-align" / "takes" / fname;
        fs::path proj_wav = fs::path(session.project_dir) / rel;
        fs::create_directories(proj_wav.parent_path(), ec);
        fs::remove(proj_wav, ec);
        fs::create_hard_link(vault_wav, proj_wav, ec);
        if (ec) {
            ec.clear();
            fs::copy_file(vault_wav, proj_wav, fs::copy_options::overwrite_existing, ec);
        }
        if (!ec) {
            take.source_rel_path = rel.string();
            take.source_wav_path = proj_wav.string();
            return true;
        }
    }
    take.source_wav_path = vault_wav.string();
    return true;
}

std::string resolve_take_wav_path(const Session& session, const Take& take) {
    namespace fs = std::filesystem;
    if (!session.project_dir.empty() && !take.source_rel_path.empty()) {
        fs::path p = fs::path(session.project_dir) / take.source_rel_path;
        if (fs::exists(p)) return p.string();
    }
    if (!take.source_wav_path.empty() && fs::exists(take.source_wav_path)) {
        return take.source_wav_path;
    }
    if (!take.source_abs_fallback.empty() && fs::exists(take.source_abs_fallback)) {
        return take.source_abs_fallback;
    }
    return "";
}

bool load_take_audio_and_apply_deltas(const Session& session, Take& take, std::string* err) {
    std::string path = resolve_take_wav_path(session, take);
    if (path.empty()) {
        if (err) *err = "WAV not found for take " + take.name;
        return false;
    }
    std::vector<float> clip_audio;
    if (!load_audio_file_mono_48k(path, clip_audio, err)) return false;

    float saved_breath = take.breath_gain_db;
    bool saved_tail = take.match_guide_tail;
    auto saved_pins = take.warp_pins;
    auto saved_chords = take.chords;

    if (take.timeline_offset_samples > 0) {
        take.raw_audio.assign(static_cast<size_t>(take.timeline_offset_samples), 0.0f);
        take.raw_audio.insert(take.raw_audio.end(), clip_audio.begin(), clip_audio.end());
    } else {
        take.raw_audio = std::move(clip_audio);
    }
    take.source_wav_path = path;
    take.audio_loaded = true;

    analyze_take(take, session.key_root_pc, session.scale_kind);
    take.breath_gain_db = saved_breath;
    take.match_guide_tail = saved_tail;

    if (!take.pending_blob_deltas.empty()) {
        apply_blob_deltas_to_take(take, take.pending_blob_deltas);
        take.pending_blob_deltas.clear();
    }
    if (!saved_chords.empty()) take.chords = std::move(saved_chords);
    if (!saved_pins.empty()) take.warp_pins = std::move(saved_pins);
    take.dirty_render = true;
    return true;
}

std::string compute_variation_chart_hash(const VocalVariation& var) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << var.id << '|';
    for (const auto& l : var.layers) {
        os << l.id << ':' << l.role << ';';
        for (const auto& ph : l.phrases) {
            os << ph.section << '@' << ph.bar << '/' << ph.bars << '[';
            for (const auto& sy : ph.syllables) {
                os << sy.p_center_beat << ',' << sy.duration_beats << ',' << sy.midi_pitch << ','
                   << sy.vibrato_depth_cents << ',' << sy.vibrato_rate_hz << ',' << sy.text << '|';
            }
            os << ']';
        }
        os << '#';
    }
    const std::string s = os.str();
    return sha256_hex_16(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

std::string compute_active_guide_chart_hash(const VocalGuide& guide) {
    const VocalVariation* v = guide.active_variation();
    if (!v) return "";
    return compute_variation_chart_hash(*v);
}

bool load_layer_guide_vocal(VocalLayer& layer, const std::string& path,
                            double start_beat, double wav_bpm,
                            const std::string& source, std::string* err) {
    if (path.empty()) {
        if (err) *err = "Guide vocal path is empty.";
        return false;
    }
    std::vector<float> mono;
    if (!load_audio_file_mono_48k(path, mono, err)) {
        return false;
    }
    if (mono.empty()) {
        if (err) *err = "Guide vocal audio decoded empty: " + path;
        return false;
    }
    layer.guide_vocal_path = path;
    layer.guide_vocal_source = source;
    layer.guide_vocal_start_beat = start_beat;
    layer.guide_vocal_bpm = wav_bpm;
    layer.guide_vocal_audio = std::move(mono);
    layer.guide_vocal_speed_cached = 1.0f;
    layer.guide_vocal_stretched.clear();
    return true;
}

void load_session_audio_async(Session& session, std::mutex& sess_mutex,
                              std::function<void()> on_done,
                              std::shared_ptr<std::atomic<bool>> stop_flag) {
    struct TakeJob { int take_id; std::string path; int64_t offset; int32_t root_pc; int32_t scale; };
    struct GuideJob {
        std::string var_id;
        std::string layer_id;
        std::string path;
        double start_beat;
        double wav_bpm;
        std::string source;
    };
    std::vector<TakeJob> take_jobs;
    std::vector<GuideJob> guide_jobs;
    {
        std::lock_guard<std::mutex> lk(sess_mutex);
        for (const auto& tk : session.takes) {
            if (tk.audio_loaded && !tk.raw_audio.empty()) continue;
            std::string p = resolve_take_wav_path(session, tk);
            if (!p.empty()) {
                take_jobs.push_back({tk.id, p, tk.timeline_offset_samples, session.key_root_pc, session.scale_kind});
            }
        }
        for (const auto& v : session.vocal_guide.variations) {
            for (const auto& l : v.layers) {
                if (!l.guide_vocal_path.empty() && l.guide_vocal_audio.empty()) {
                    guide_jobs.push_back({v.id, l.id, l.guide_vocal_path,
                                          l.guide_vocal_start_beat, l.guide_vocal_bpm, l.guide_vocal_source});
                }
            }
        }
    }
    if (take_jobs.empty() && guide_jobs.empty()) {
        if (on_done) on_done();
        return;
    }
    std::thread([&session, &sess_mutex,
                 take_jobs = std::move(take_jobs),
                 guide_jobs = std::move(guide_jobs),
                 on_done = std::move(on_done),
                 stop_flag = std::move(stop_flag)]() {
        auto stopped = [&]() -> bool {
            return stop_flag && stop_flag->load(std::memory_order_acquire);
        };
        for (const auto& jb : take_jobs) {
            if (stopped()) return;
            std::vector<float> clip;
            if (!load_audio_file_mono_48k(jb.path, clip)) continue;
            if (stopped()) return;
            Take temp;
            if (jb.offset > 0) {
                temp.raw_audio.assign(static_cast<size_t>(jb.offset), 0.0f);
                temp.raw_audio.insert(temp.raw_audio.end(), clip.begin(), clip.end());
            } else {
                temp.raw_audio = std::move(clip);
            }
            analyze_take(temp, jb.root_pc, jb.scale);
            if (stopped()) return;
            {
                std::lock_guard<std::mutex> lk(sess_mutex);
                if (stopped()) return;
                Take* target = nullptr;
                for (auto& tk : session.takes) {
                    if (tk.id == jb.take_id) { target = &tk; break; }
                }
                if (target) {
                    target->raw_audio = std::move(temp.raw_audio);
                    target->num_frames = temp.num_frames;
                    target->features = std::move(temp.features);
                    target->chroma = std::move(temp.chroma);
                    target->rms_db = std::move(temp.rms_db);
                    target->hf_ratio = std::move(temp.hf_ratio);
                    target->zcr = std::move(temp.zcr);
                    target->voiced_conf = std::move(temp.voiced_conf);
                    target->raw_midi = std::move(temp.raw_midi);
                    target->smooth_midi = std::move(temp.smooth_midi);
                    target->edited_midi = std::move(temp.edited_midi);
                    target->zones = std::move(temp.zones);
                    target->noise_floor_rms = temp.noise_floor_rms;
                    target->raw_audio_snap = std::move(temp.raw_audio_snap);
                    if (target->rendered_audio.empty()) {
                        target->rendered_audio_snap = target->raw_audio_snap;
                    }
                    target->waveform_peaks = std::move(temp.waveform_peaks);
                    if (target->clip_start_sample == 0 && target->clip_end_sample == 0) {
                        target->clip_start_sample = temp.clip_start_sample;
                        target->clip_end_sample = temp.clip_end_sample;
                    }
                    if (target->blobs.empty()) target->blobs = std::move(temp.blobs);
                    if (!target->pending_blob_deltas.empty()) {
                        apply_blob_deltas_to_take(*target, target->pending_blob_deltas);
                        target->pending_blob_deltas.clear();
                    }
                    target->audio_loaded = true;
                    target->dirty_render = true;
                }
            }
        }
        for (const auto& gj : guide_jobs) {
            if (stopped()) return;
            VocalLayer decoded;
            if (!load_layer_guide_vocal(decoded, gj.path, gj.start_beat, gj.wav_bpm, gj.source)) continue;
            if (stopped()) return;
            {
                std::lock_guard<std::mutex> lk(sess_mutex);
                if (stopped()) return;
                for (auto& v : session.vocal_guide.variations) {
                    if (v.id != gj.var_id) continue;
                    for (auto& l : v.layers) {
                        if (l.id == gj.layer_id && l.guide_vocal_path == gj.path) {
                            l.guide_vocal_audio = std::move(decoded.guide_vocal_audio);
                            l.guide_vocal_speed_cached = 1.0f;
                            l.guide_vocal_stretched.clear();
                            break;
                        }
                    }
                    break;
                }
            }
        }
        if (stopped()) return;
        if (on_done) on_done();
    }).detach();
}

// ---------------------------------------------------------------------------
// Vocal Guide Scoring, Phrase-Boundary Guide-Aware Auto-Comp, Snap-to-Guide & Ceiling-Safe Harmony
// ---------------------------------------------------------------------------
GuideScore score_take_against_guide(const Session& session, const Take& take, const VocalLayer* layer) {
    GuideScore gs;
    if (!layer) {
        layer = session.vocal_guide.find_layer(take.variation_id, take.layer_id);
    }
    if (!layer || take.num_frames <= 0 || take.smooth_midi.empty()) return gs;

    const double bpm = std::max(40.0, session.bpm);
    const double spb = 60.0 / bpm;
    const float tol_c = std::max(15.0f, session.vocal_guide.tolerance_cents);

    int total_syl = 0;
    int hit_syl = 0;
    double cents_err_sum = 0.0;
    double pocket_ms_sum = 0.0;
    int pocket_cnt = 0;

    for (const auto& ph : layer->phrases) {
        for (const auto& syl : ph.syllables) {
            if (syl.midi_pitch <= 12.0f || syl.duration_beats <= 0.0) continue;
            double t0_sec = (syl.p_center_beat - session.timeline_start_beat) * spb;
            double t1_sec = (syl.p_center_beat + syl.duration_beats - session.timeline_start_beat) * spb;
            int f0 = std::clamp(static_cast<int>(std::round(t0_sec / HOP_SEC)), 0, take.num_frames);
            int f1 = std::clamp(static_cast<int>(std::round(t1_sec / HOP_SEC)), f0, take.num_frames);
            if (f1 <= f0) continue;

            std::vector<float> pitches;
            for (int f = f0; f < f1; ++f) {
                float m = (!take.edited_midi.empty() && f < static_cast<int>(take.edited_midi.size()))
                    ? take.edited_midi[static_cast<size_t>(f)]
                    : take.smooth_midi[static_cast<size_t>(f)];
                if (m > 24.0f) pitches.push_back(m);
            }
            if (pitches.empty()) continue;

            ++total_syl;
            std::sort(pitches.begin(), pitches.end());
            float med_m = pitches[pitches.size() / 2];
            float abs_cents = std::fabs((med_m - syl.midi_pitch) * 100.0f);
            cents_err_sum += abs_cents;
            float eff_tol = syl.vibrato_target ? std::max(tol_c, 50.0f) : tol_c;
            if (abs_cents <= eff_tol) ++hit_syl;

            // Measure P-center vowel onset timing error within +/- 150ms search window around f0
            int search_lo = std::max(0, f0 - 30);
            int search_hi = std::min(take.num_frames - 1, f0 + 30);
            int onset_f = -1;
            for (int f = search_lo; f <= search_hi; ++f) {
                bool is_v = (f < static_cast<int>(take.zones.size()) && take.zones[static_cast<size_t>(f)] == ZONE_VOWEL);
                bool prev_v = (f > 0 && (f - 1) < static_cast<int>(take.zones.size()) &&
                               take.zones[static_cast<size_t>(f - 1)] == ZONE_VOWEL);
                if (is_v && !prev_v) {
                    if (onset_f < 0 || std::abs(f - f0) < std::abs(onset_f - f0)) onset_f = f;
                }
            }
            if (onset_f >= 0) {
                pocket_ms_sum += std::fabs(static_cast<double>(onset_f - f0) * HOP_SEC * 1000.0);
                ++pocket_cnt;
            }
        }
    }

    gs.scored_syllables = total_syl;
    if (total_syl > 0) {
        gs.pitch_pct = 100.0f * static_cast<float>(hit_syl) / static_cast<float>(total_syl);
        gs.mean_cents_err = static_cast<float>(cents_err_sum / total_syl);
        gs.pocket_ms = (pocket_cnt > 0) ? static_cast<float>(pocket_ms_sum / pocket_cnt) : 0.0f;
        float pitch_s = std::clamp(1.0f - (gs.mean_cents_err / 100.0f), 0.0f, 1.0f);
        float hit_s = gs.pitch_pct * 0.01f;
        float pocket_s = std::clamp(1.0f - (gs.pocket_ms / 80.0f), 0.0f, 1.0f);
        float clip_pen = (take.mic_diag.clip_samples >= 3) ? 0.15f : 0.0f;
        gs.composite = std::clamp(0.35f * hit_s + 0.30f * pitch_s + 0.35f * pocket_s - clip_pen, 0.0f, 1.0f);
    }
    return gs;
}

std::vector<PhraseAuditOverlay> build_basic_phrase_audits(const Session& session, const Take& take) {
    std::vector<PhraseAuditOverlay> out;
    const VocalLayer* vlayer = session.vocal_guide.find_layer(take.variation_id, take.layer_id);
    const double bpm = std::max(40.0, session.bpm);
    const double spb = 60.0 / bpm;

    // Ensure take-level C++ VocalAuditMetrics is available as baseline
    VocalAuditMetrics take_va = take.vocal_audit;
    if (!take_va.valid && !take.raw_audio.empty()) {
        take_va = analyze_vocal_diction_and_vowels(
            take.raw_audio, SAMPLE_RATE, static_cast<float>(bpm),
            session.timeline_start_beat, &take.mic_diag, &take);
    }

    // Derive primary mic flag from 8-metric MicDiag
    std::string base_mic_flag;
    if (take.mic_diag.clip_samples >= 3 || take.mic_diag.peak_dbfs > -3.0f) base_mic_flag = "CLIP";
    else if (take.mic_diag.plosive_count >= 2) base_mic_flag = "PLOSIVE";
    else if (take.mic_diag.proximity_ratio_db > 8.5f) base_mic_flag = "PROX_BOOM";
    else if (take.mic_diag.sibilance_ratio_db > 2.5f) base_mic_flag = "SIBILANT";
    else if (take.mic_diag.room_decay_ms > 110.0f && take.mic_diag.rms_dbfs < -22.0f) base_mic_flag = "ROOM_BLEED";
    else if (take.mic_diag.passaggio_sag_cents < -18.0f) base_mic_flag = "PASSAGGIO_SAG";

    auto make_overlay = [&](double b0, double b1, const GuideScore& gs) {
        PhraseAuditOverlay ov;
        ov.start_beat = b0;
        ov.end_beat = b1;

        // Slice exact phrase audio for real C++ calibrated diction & vowel analysis
        VocalAuditMetrics ph_va = take_va;
        bool phrase_clipped = false;
        if (!take.raw_audio.empty()) {
            int64_t s0 = std::clamp<int64_t>(
                static_cast<int64_t>(std::llround((b0 - session.timeline_start_beat) * spb * SAMPLE_RATE)),
                0, static_cast<int64_t>(take.raw_audio.size()));
            int64_t s1 = std::clamp<int64_t>(
                static_cast<int64_t>(std::llround((b1 - session.timeline_start_beat) * spb * SAMPLE_RATE)),
                s0, static_cast<int64_t>(take.raw_audio.size()));
            if (s1 - s0 >= 2048) {
                int consec = 0;
                float slice_pk = 0.0f;
                for (int64_t i = s0; i < s1; ++i) {
                    float a = std::fabs(take.raw_audio[static_cast<size_t>(i)]);
                    if (a > slice_pk) slice_pk = a;
                    if (a >= 0.999f) {
                        if (++consec >= 3) phrase_clipped = true;
                    } else {
                        consec = 0;
                    }
                }
                if (slice_pk >= 1e-4f) {
                    std::vector<float> slice(take.raw_audio.begin() + s0, take.raw_audio.begin() + s1);
                    ph_va = analyze_vocal_diction_and_vowels(
                        slice, SAMPLE_RATE, static_cast<float>(bpm), b0, &take.mic_diag, nullptr);
                }
            }
        }

        ov.diction_score = std::clamp(ph_va.diction_score, 0.0f, 100.0f);
        ov.vowel_score = std::clamp(ph_va.vowel_score, 0.0f, 100.0f);
        ov.fx_rack_hint = !ph_va.best_fx_rack.empty() ? ph_va.best_fx_rack : "nsfx-punk-shout-vocal";

        if (phrase_clipped || take.mic_diag.clip_samples >= 3) {
            ov.mic_flag = "CLIP";
        } else if (ph_va.diction_tag == "over_sibilant_consonants") {
            ov.mic_flag = "SIBILANT";
        } else if (ph_va.vowel_tag == "thin_passaggio_vowels" && take.mic_diag.passaggio_sag_cents < -18.0f) {
            ov.mic_flag = "PASSAGGIO_SAG";
        } else {
            ov.mic_flag = base_mic_flag;
        }

        // Decide verdict & concise producer coaching cue (matching daemon/vocal_audit.py thresholds!)
        bool hard_mic_redo = phrase_clipped || (take.mic_diag.clip_samples >= 3 || take.mic_diag.peak_dbfs > -0.5f);
        if (hard_mic_redo) {
            ov.verdict = "REDO_PUNCH_IN";
            ov.short_cue = "Clipped peak — drop UMC Ch 1 gain -3 dB or flip P120 -20 dB pad ON and punch in.";
        } else if (ph_va.diction_tag == "mumbled_consonants" && (ph_va.diction_score < 60.0f || ph_va.cvr_db < -13.5f)) {
            ov.verdict = "REDO_PUNCH_IN";
            ov.short_cue = "Soft consonants — punch in crisp T/K/P/S attacks 25 ms ahead of the beat.";
        } else if (ph_va.vowel_tag == "overly_breathy_for_rock" && ph_va.hnr_db < 13.0f) {
            ov.verdict = "REDO_PUNCH_IN";
            ov.short_cue = "Too breathy for rock compression — re-track with firmer chest cord closure.";
        } else if (ph_va.vowel_tag == "thin_passaggio_vowels" && ph_va.vowel_score < 68.0f) {
            ov.verdict = "REDO_PUNCH_IN";
            ov.short_cue = "Upper E4-G4 vowel pinched — round AH/EE toward UH/AW and punch in.";
        } else if (ph_va.vowel_tag == "nasal_pinched_vowels" && ph_va.vowel_score < 62.0f) {
            ov.verdict = "REDO_PUNCH_IN";
            ov.short_cue = "Strong 1 kHz nasal pinch — drop jaw space and punch in open throat.";
        } else if (ph_va.vowel_tag == "dark_muffled_vowels" && ph_va.vowel_score < 58.0f) {
            ov.verdict = "REDO_PUNCH_IN";
            ov.short_cue = "Dark/muffled vowel tone — aim resonance forward 6-8 in into P120 capsule.";
        } else if (gs.scored_syllables > 0 && (gs.pitch_pct < 55.0f || gs.pocket_ms > 65.0f)) {
            ov.verdict = "REDO_PUNCH_IN";
            ov.short_cue = "Pitch/pocket drifted off guide — punch in this phrase cleanly.";
        } else if (ph_va.diction_score < 55.0f || ph_va.vowel_score < 55.0f) {
            ov.verdict = "REDO_PUNCH_IN";
            ov.short_cue = "Weak diction/tone balance — punch in focused take at 6-8 in distance.";
        } else if ((gs.scored_syllables > 0 && (gs.pitch_pct < 82.0f || gs.pocket_ms > 28.0f)) ||
                   take.mic_diag.passaggio_sag_cents < -18.0f) {
            ov.verdict = "FIX_IN_ALIGN";
            ov.short_cue = "Strong tone — minor pitch/pocket drift fixable transparently in NOVA Align.";
        } else if (ph_va.diction_tag == "swallowed_word_endings") {
            ov.verdict = "FIX_IN_ALIGN";
            ov.short_cue = "Ending consonant faded — lift phrase tail gain or quick punch-in.";
        } else if (ph_va.diction_tag == "over_sibilant_consonants") {
            ov.verdict = "FIX_IN_ALIGN";
            ov.short_cue = "Sharp P120 sibilance — tame 6.5 kHz de-esser or angle mic 15 deg off-axis.";
        } else if (ph_va.diction_score < 72.0f || ph_va.vowel_score < 72.0f) {
            ov.verdict = "FIX_IN_ALIGN";
            ov.short_cue = "Mild tone/diction dip — polish presence/1.2 kHz in " + ov.fx_rack_hint + ".";
        } else {
            ov.verdict = "KEEP";
            ov.short_cue = "Crisp diction & resonant vowels — keeper for " + ov.fx_rack_hint + "!";
        }
        out.push_back(std::move(ov));
    };

    if (vlayer && !vlayer->phrases.empty()) {
        for (const auto& ph : vlayer->phrases) {
            double b0 = static_cast<double>((ph.bar - 1) * 4);
            double b1 = b0 + std::max(0.25, ph.bars) * 4.0;
            if (!ph.syllables.empty()) {
                b0 = ph.syllables.front().p_center_beat;
                b1 = ph.syllables.back().p_center_beat + ph.syllables.back().duration_beats;
            }
            VocalLayer single;
            single.phrases.push_back(ph);
            GuideScore gs = score_take_against_guide(session, take, &single);
            make_overlay(b0, b1, gs);
        }
    } else {
        double b0 = take.bw_clip_start_beat;
        double len_b = (take.bw_clip_length_beats > 0.0)
            ? take.bw_clip_length_beats
            : ((static_cast<double>(take.raw_audio.size()) / static_cast<double>(SAMPLE_RATE)) * (bpm / 60.0));
        make_overlay(b0, b0 + std::max(1.0, len_b), take.guide_score);
    }
    return out;
}

bool apply_audit_overlays_json(Session& session, const std::string& json_body, int take_id, std::string* err) {
    JsonParser parser{json_body, 0};
    JsonVal root;
    if (!parser.parse_val(root)) {
        if (err) *err = "Invalid JSON for audit overlays";
        return false;
    }
    const JsonVal* arr = nullptr;
    int target_tid = take_id;
    if (root.type == JsonVal::Array) {
        arr = &root;
    } else if (root.type == JsonVal::Object) {
        arr = root.get("overlays");
        if (!arr) arr = root.get("phrase_audits");
        if (target_tid < 0 && root.get("take_id")) {
            target_tid = static_cast<int>(root.num("take_id", -1));
        }
    }
    if (!arr || arr->type != JsonVal::Array) {
        if (err) *err = "Missing overlays array";
        return false;
    }
    std::vector<PhraseAuditOverlay> parsed;
    parse_phrase_audit_array_json(arr, parsed);

    // Attach to matching Take (by take_id, else selected take, else latest take)
    Take* target_tk = nullptr;
    if (target_tid >= 0) {
        for (auto& tk : session.takes) {
            if (tk.id == target_tid) { target_tk = &tk; break; }
        }
    }
    if (!target_tk && session.selected_take_idx >= 0 && session.selected_take_idx < static_cast<int>(session.takes.size())) {
        target_tk = &session.takes[static_cast<size_t>(session.selected_take_idx)];
    }
    if (!target_tk && !session.takes.empty()) {
        target_tk = &session.takes.back();
    }
    if (target_tk) {
        target_tk->phrase_audits = parsed;
    }

    // Store active overlays on VocalGuide for immediate SingGuide / Comp coaching rendering
    session.vocal_guide.active_redo_overlays = std::move(parsed);
    return true;
}

void render_layer_comp(Session& session, const std::string& layer_id) {
    LayerCompState* target = nullptr;
    for (auto& lc : session.comp_by_layer) {
        if (lc.layer_id == layer_id) { target = &lc; break; }
    }
    if (!target || target->slices.empty()) return;

    int64_t total_len = 0;
    for (const auto& sl : target->slices) {
        total_len = std::max(total_len, sl.end_sample);
        if (sl.take_idx >= 0 && sl.take_idx < static_cast<int>(session.takes.size())) {
            const auto& t = session.takes[static_cast<size_t>(sl.take_idx)];
            const auto& b = t.rendered_audio.empty() ? t.raw_audio : t.rendered_audio;
            total_len = std::max<int64_t>(total_len, static_cast<int64_t>(b.size()));
        }
    }
    if (total_len <= 0) {
        target->rendered_audio.clear();
        return;
    }

    target->rendered_audio.assign(static_cast<size_t>(total_len), 0.0f);
    std::vector<float> wsum(static_cast<size_t>(total_len), 0.0f);
    const int xfade = 864; // 18 ms equal-power raised-cosine crossfade

    for (const auto& sl : target->slices) {
        if (sl.take_idx < 0 || sl.take_idx >= static_cast<int>(session.takes.size())) continue;
        const auto& tk = session.takes[static_cast<size_t>(sl.take_idx)];
        const auto& src = tk.rendered_audio.empty() ? tk.raw_audio : tk.rendered_audio;
        int64_t s0 = std::max<int64_t>(0, sl.start_sample - xfade / 2);
        int64_t s1 = std::min<int64_t>(total_len, sl.end_sample + xfade / 2);
        int64_t len = s1 - s0;
        if (len <= 0) continue;
        for (int64_t i = 0; i < len; ++i) {
            int64_t gi = s0 + i;
            if (gi >= static_cast<int64_t>(src.size())) break;
            float w = 1.0f;
            if (i < xfade && sl.start_sample > 0) {
                w = 0.5f * (1.0f - std::cos(PI_F * static_cast<float>(i) / static_cast<float>(xfade)));
            }
            if (i >= len - xfade && sl.end_sample < total_len) {
                w = std::min(w, 0.5f * (1.0f - std::cos(PI_F * static_cast<float>(len - 1 - i) / static_cast<float>(xfade))));
            }
            target->rendered_audio[static_cast<size_t>(gi)] += src[static_cast<size_t>(gi)] * w;
            wsum[static_cast<size_t>(gi)] += w;
        }
    }
    for (int64_t i = 0; i < total_len; ++i) {
        if (wsum[static_cast<size_t>(i)] > 1e-4f) {
            target->rendered_audio[static_cast<size_t>(i)] /= wsum[static_cast<size_t>(i)];
        }
    }
    sanitize_and_softlimit(target->rendered_audio);

    if (layer_id == "lead" || layer_id == session.vocal_guide.active_layer_id) {
        session.comp_enabled = target->comp_enabled;
        session.comp_slices = target->slices;
        session.master_comp_audio = target->rendered_audio;
    }
}

void auto_comp_layer_guide_aware(Session& session, const std::string& layer_id) {
    ensure_blood_thread();
    if (session.takes.empty()) return;

    std::string lid = layer_id.empty() ? session.vocal_guide.active_layer_id : layer_id;
    if (lid.empty()) lid = "lead";

    // Gather candidate takes matching this layer (skip trashed, muted & harmony clones!)
    std::vector<int> cands;
    for (int i = 0; i < static_cast<int>(session.takes.size()); ++i) {
        const auto& tk = session.takes[static_cast<size_t>(i)];
        if (tk.muted || tk.trashed || tk.is_harmony_clone) continue;
        if (!tk.layer_id.empty() && tk.layer_id == lid) {
            cands.push_back(i);
        }
    }
    if (cands.empty()) {
        for (int i = 0; i < static_cast<int>(session.takes.size()); ++i) {
            const auto& tk = session.takes[static_cast<size_t>(i)];
            if (!tk.muted && !tk.trashed && !tk.is_harmony_clone) cands.push_back(i);
        }
    }
    if (cands.empty()) return;

    int64_t total_len = 0;
    for (int ti : cands) {
        const auto& b = session.takes[static_cast<size_t>(ti)].rendered_audio.empty()
            ? session.takes[static_cast<size_t>(ti)].raw_audio
            : session.takes[static_cast<size_t>(ti)].rendered_audio;
        total_len = std::max<int64_t>(total_len, static_cast<int64_t>(b.size()));
    }
    if (total_len <= 0) return;

    const double bpm = std::max(40.0, session.bpm);
    const double spb = 60.0 / bpm;
    const VocalLayer* vlayer = session.vocal_guide.find_layer(session.vocal_guide.active_variation_id, lid);

    // Build phrase-boundary slice splits (snapped cleanly to midpoints of inter-phrase breath gaps!)
    struct Span { int64_t s0; int64_t s1; const VocalPhrase* ph; };
    std::vector<Span> spans;
    if (vlayer && !vlayer->phrases.empty()) {
        struct PhRange { double b0; double b1; const VocalPhrase* ph; };
        std::vector<PhRange> prs;
        for (const auto& ph : vlayer->phrases) {
            double b0 = static_cast<double>((ph.bar - 1) * 4);
            double b1 = b0 + std::max(0.25, ph.bars) * 4.0;
            if (!ph.syllables.empty()) {
                b0 = ph.syllables.front().p_center_beat;
                b1 = ph.syllables.back().p_center_beat + ph.syllables.back().duration_beats;
            }
            prs.push_back({b0, b1, &ph});
        }
        std::sort(prs.begin(), prs.end(), [](const PhRange& a, const PhRange& b) { return a.b0 < b.b0; });
        int64_t prev_cut = 0;
        for (size_t i = 0; i < prs.size(); ++i) {
            int64_t next_cut = total_len;
            if (i + 1 < prs.size()) {
                double mid_beat = 0.5 * (prs[i].b1 + prs[i + 1].b0);
                next_cut = std::clamp<int64_t>(
                    static_cast<int64_t>(std::llround((mid_beat - session.timeline_start_beat) * spb * SAMPLE_RATE)),
                    prev_cut + SAMPLE_RATE / 4, total_len);
            }
            if (next_cut > prev_cut) {
                spans.push_back({prev_cut, next_cut, prs[i].ph});
                prev_cut = next_cut;
            }
        }
    }
    if (spans.empty()) {
        int64_t bar_samps = std::max<int64_t>(SAMPLE_RATE, static_cast<int64_t>(std::llround(4.0 * spb * SAMPLE_RATE)));
        for (int64_t s0 = 0; s0 < total_len; s0 += bar_samps) {
            spans.push_back({s0, std::min(total_len, s0 + bar_samps), nullptr});
        }
    }

    std::vector<CompSlice> slices;
    for (const auto& sp : spans) {
        int best_ti = cands[0];
        float best_sc = -1e9f;

        float max_rms = 0.0f;
        for (int ti : cands) {
            const auto& tk = session.takes[static_cast<size_t>(ti)];
            const auto& buf = tk.rendered_audio.empty() ? tk.raw_audio : tk.rendered_audio;
            if (sp.s0 >= static_cast<int64_t>(buf.size())) continue;
            int64_t e = std::min<int64_t>(sp.s1, static_cast<int64_t>(buf.size()));
            double sq = 0.0;
            for (int64_t i = sp.s0; i < e; i += 4) sq += buf[static_cast<size_t>(i)] * buf[static_cast<size_t>(i)];
            float r = std::sqrt(static_cast<float>(sq / std::max<int64_t>(1, (e - sp.s0) / 4)));
            if (r > max_rms) max_rms = r;
        }

        for (int ti : cands) {
            const auto& tk = session.takes[static_cast<size_t>(ti)];
            const auto& buf = tk.rendered_audio.empty() ? tk.raw_audio : tk.rendered_audio;
            if (sp.s0 >= static_cast<int64_t>(buf.size())) continue;
            int64_t e = std::min<int64_t>(sp.s1, static_cast<int64_t>(buf.size()));

            float pk = 0.0f;
            double sq = 0.0;
            for (int64_t i = sp.s0; i < e; ++i) {
                float av = std::fabs(buf[static_cast<size_t>(i)]);
                if (av > pk) pk = av;
                sq += static_cast<double>(av) * av;
            }
            float rms = std::sqrt(static_cast<float>(sq / std::max<int64_t>(1, e - sp.s0)));
            if (max_rms > 0.01f && rms < max_rms * 0.30f) continue;

            float snr_db = std::max(0.0f, lin_to_db(rms) - lin_to_db(tk.noise_floor_rms));
            float score = 0.0f;

            // Lookup phrase-specific (or take-level) C++ diction & vowel scores
            double sp_b0 = session.timeline_start_beat + (static_cast<double>(sp.s0) / static_cast<double>(SAMPLE_RATE)) / spb;
            double sp_b1 = session.timeline_start_beat + (static_cast<double>(sp.s1) / static_cast<double>(SAMPLE_RATE)) / spb;
            float dic_s = tk.vocal_audit.valid ? (tk.vocal_audit.diction_score * 0.01f) : 0.80f;
            float vow_s = tk.vocal_audit.valid ? (tk.vocal_audit.vowel_score * 0.01f) : 0.80f;
            if (!tk.phrase_audits.empty()) {
                double best_ov = 0.0;
                for (const auto& ov : tk.phrase_audits) {
                    double overlap = std::min(sp_b1, ov.end_beat) - std::max(sp_b0, ov.start_beat);
                    if (overlap > best_ov) {
                        best_ov = overlap;
                        dic_s = std::clamp(ov.diction_score * 0.01f, 0.0f, 1.0f);
                        vow_s = std::clamp(ov.vowel_score * 0.01f, 0.0f, 1.0f);
                    }
                }
            }
            const float star_bonus = tk.starred ? 0.08f : 0.0f;

            if (sp.ph && !sp.ph->syllables.empty() && !tk.smooth_midi.empty()) {
                // Phrase-specific guide-aware pitch + P-center pocket + diction/vowel + star priority!
                VocalLayer tmp_layer;
                tmp_layer.phrases.push_back(*sp.ph);
                GuideScore gs = score_take_against_guide(session, tk, &tmp_layer);
                float snr_s = std::clamp(snr_db / 35.0f, 0.0f, 1.0f);
                float clip_pen = (pk >= 0.995f) ? 20.0f : 0.0f;
                float norm_score = 0.65f * gs.composite + 0.13f * snr_s + 0.11f * dic_s + 0.11f * vow_s + star_bonus;
                score = norm_score * 100.0f - clip_pen;
            } else {
                int f0 = std::clamp(static_cast<int>(sp.s0 / HOP_SAMPLES), 0, tk.num_frames);
                int f1 = std::clamp(static_cast<int>(e / HOP_SAMPLES), f0, tk.num_frames);
                int voiced = 0, in_key = 0;
                for (int f = f0; f < f1; ++f) {
                    float m = tk.edited_midi.empty() ? tk.smooth_midi[static_cast<size_t>(f)] : tk.edited_midi[static_cast<size_t>(f)];
                    if (m > 24.0f) {
                        ++voiced;
                        float sn = nova_align_snap_midi(m, session.key_root_pc, session.scale_kind);
                        if (std::fabs(m - sn) <= 0.35f) ++in_key;
                    }
                }
                float ik_ratio = (voiced > 3) ? (static_cast<float>(in_key) / static_cast<float>(voiced)) : 0.78f;
                float lag = tk.is_guide ? 0.0f : tk.metrics.after_lag_ms;
                score = nova_align_score_comp_region(ik_ratio, lag, snr_db, pk)
                      + 10.0f * (0.5f * (dic_s + vow_s) - 0.80f)
                      + star_bonus * 100.0f;
            }

            if (score > best_sc) {
                best_sc = score;
                best_ti = ti;
            }
        }
        slices.push_back({sp.s0, sp.s1, best_ti, best_sc, false});
    }

    LayerCompState* slot = nullptr;
    for (auto& lc : session.comp_by_layer) {
        if (lc.layer_id == lid) { slot = &lc; break; }
    }
    if (!slot) {
        session.comp_by_layer.push_back(LayerCompState{lid, true, {}, {}, ""});
        slot = &session.comp_by_layer.back();
    }
    slot->comp_enabled = true;
    slot->slices = std::move(slices);
    render_layer_comp(session, lid);
}

bool snap_to_vocal_guide(Session& session, int take_idx, float amount_pct, float drift_pct, float preserve_vibrato_pct, bool only_selected) {
    if (take_idx < 0 || take_idx >= static_cast<int>(session.takes.size())) return false;
    Take& tk = session.takes[static_cast<size_t>(take_idx)];
    const VocalLayer* vlayer = session.vocal_guide.find_layer(tk.variation_id, tk.layer_id);
    if (!vlayer || vlayer->phrases.empty() || tk.blobs.empty()) return false;

    const double bpm = std::max(40.0, session.bpm);
    const double spb = 60.0 / bpm;
    const float amt = std::clamp(amount_pct, 0.0f, 100.0f) * 0.01f;
    const float drf = std::clamp(drift_pct, 0.0f, 100.0f);
    const float vib = std::clamp(preserve_vibrato_pct, 0.0f, 200.0f);

    bool has_sel = false;
    if (only_selected) {
        for (const auto& b : tk.blobs) if (b.selected) { has_sel = true; break; }
    }

    // Flatten target syllables with beat spans
    struct SylSpan { double b0; double b1; float midi; bool vib_target; };
    std::vector<SylSpan> syls;
    for (const auto& ph : vlayer->phrases) {
        for (const auto& s : ph.syllables) {
            if (s.midi_pitch > 12.0f && s.duration_beats > 0.0) {
                syls.push_back({s.p_center_beat, s.p_center_beat + s.duration_beats, s.midi_pitch, s.vibrato_target});
            }
        }
    }
    if (syls.empty()) return false;

    int snapped_blobs = 0;
    for (auto& b : tk.blobs) {
        if (only_selected && has_sel && !b.selected) continue;
        double b0 = session.timeline_start_beat + (static_cast<double>(b.start_frame) * HOP_SEC) / spb;
        double b1 = session.timeline_start_beat + (static_cast<double>(b.end_frame) * HOP_SEC) / spb;
        double bmid = 0.5 * (b0 + b1);

        int best_si = -1;
        double best_ov = 0.0;
        for (size_t i = 0; i < syls.size(); ++i) {
            double ov = std::min(b1, syls[i].b1) - std::max(b0, syls[i].b0);
            if (ov > best_ov) { best_ov = ov; best_si = static_cast<int>(i); }
        }
        if (best_si < 0) {
            double best_dist = 0.35; // allow up to 0.35 beat snap tolerance
            for (size_t i = 0; i < syls.size(); ++i) {
                double d = std::fabs(bmid - 0.5 * (syls[i].b0 + syls[i].b1));
                if (d < best_dist) { best_dist = d; best_si = static_cast<int>(i); }
            }
        }
        if (best_si >= 0) {
            const auto& sy = syls[static_cast<size_t>(best_si)];
            float delta = sy.midi - b.orig_midi;
            // Guard against wild octave-snap artifacts (> 7 st)
            if (std::fabs(delta) <= 7.0f) {
                b.pitch_offset_st = delta * amt;
                b.pitch_snap_pct = 0.0f; // Exact melody target takes precedence over generic scale snap
                b.drift_smooth_pct = drf;
                b.vibrato_scale_pct = sy.vib_target ? std::max(vib, 85.0f) : vib;
                b.transition_pct = std::max(b.transition_pct, 35.0f);
                b.custom_pitch_params = true;
                ++snapped_blobs;
            }
        }
    }

    if (snapped_blobs > 0) {
        const Take* guide = nullptr;
        for (const auto& t : session.takes) { if (t.is_guide) { guide = &t; break; } }
        render_take(tk, guide, session.key_root_pc, session.scale_kind);
        tk.guide_score = score_take_against_guide(session, tk, vlayer);
        return true;
    }
    return false;
}

int snap_layer_to_vocal_guide(Session& session, const std::string& layer_id,
                              float amount_pct, float drift_pct, float preserve_vibrato_pct) {
    int count = 0;
    for (int i = 0; i < static_cast<int>(session.takes.size()); ++i) {
        const auto& tk = session.takes[static_cast<size_t>(i)];
        if (tk.locked) continue;
        if (!layer_id.empty() && layer_id != "all" && tk.layer_id != layer_id) continue;
        if (snap_to_vocal_guide(session, i, amount_pct, drift_pct, preserve_vibrato_pct)) {
            ++count;
        }
    }
    return count;
}

int duplicate_take_as_ceiling_safe_harmony(Session& session, int source_idx, int32_t requested_harmony_mode, float pan) {
    if (source_idx < 0 || source_idx >= static_cast<int>(session.takes.size())) return -1;
    const Take& src = session.takes[static_cast<size_t>(source_idx)];

    const bool moderate_mode = (session.vocal_profile.volume_preference == "house_friendly_moderate");
    const float sweet_cap = static_cast<float>(moderate_mode
        ? std::min(session.vocal_profile.sweet_ceiling_midi, session.vocal_profile.moderate_ceiling_midi)
        : session.vocal_profile.sweet_ceiling_midi); // D4=62 in moderate mode, F4=65 in belt mode
    const float hard_cap = static_cast<float>(moderate_mode
        ? std::min(session.vocal_profile.hard_ceiling_midi, session.vocal_profile.belt_ceiling_midi)
        : session.vocal_profile.hard_ceiling_midi);

    // Inspect source take's 90th-percentile pitch to enforce ceiling-safe harmony routing:
    // If lead has D4..G4 (MIDI >= 62), upward sung harmonies (+3rd/+5th/+6th) breach F4/G4 -> route below!
    float p90_midi = 60.0f;
    if (!src.blobs.empty()) {
        std::vector<float> ms;
        ms.reserve(src.blobs.size());
        for (const auto& b : src.blobs) {
            if (b.orig_midi > 24.0f) ms.push_back(b.orig_midi + b.pitch_offset_st);
        }
        if (!ms.empty()) {
            std::sort(ms.begin(), ms.end());
            size_t idx = std::min(ms.size() - 1, static_cast<size_t>(std::floor(0.90 * (ms.size() - 1))));
            p90_midi = ms[idx];
        }
    }

    int32_t safe_mode = requested_harmony_mode;
    bool is_dsp_sheen = (requested_harmony_mode == HARM_OCTAVE_UP);
    if (!is_dsp_sheen && p90_midi >= 62.0f) {
        if (requested_harmony_mode == HARM_THIRD_UP) {
            float est = nova_align_harmony_midi(p90_midi, session.key_root_pc, session.scale_kind, HARM_THIRD_UP);
            if (est > sweet_cap + 0.2f) safe_mode = HARM_THIRD_DOWN;
        } else if (requested_harmony_mode == HARM_FIFTH_UP) {
            float est = nova_align_harmony_midi(p90_midi, session.key_root_pc, session.scale_kind, HARM_FIFTH_UP);
            if (est > hard_cap) safe_mode = HARM_FIFTH_DOWN;
        } else if (requested_harmony_mode == HARM_SIXTH_UP) {
            float est = nova_align_harmony_midi(p90_midi, session.key_root_pc, session.scale_kind, HARM_SIXTH_UP);
            if (est > hard_cap) safe_mode = HARM_SIXTH_DOWN;
        }
    }

    int new_idx = duplicate_take_as_harmony(session, source_idx, safe_mode, pan);
    if (new_idx < 0) return -1;

    Take& clone = session.takes[static_cast<size_t>(new_idx)];
    if (is_dsp_sheen) {
        // Hyperpop/electronic DSP +12 st formant sheen tucked cleanly at -11 dB
        clone.gain_db = -11.0f;
        clone.formant_shift_st = 2.0f;
        clone.layer_id = "sheen";
    } else {
        // Clamp any isolated sung harmony blob that would still exceed hard_cap (G4) down an octave
        bool clamped = false;
        for (auto& b : clone.blobs) {
            float hm = nova_align_harmony_midi(b.orig_midi + b.pitch_offset_st,
                                               session.key_root_pc, session.scale_kind, safe_mode);
            if (hm > hard_cap + 0.1f) {
                b.pitch_offset_st -= 12.0f;
                clamped = true;
            }
        }
        if (safe_mode == HARM_THIRD_DOWN) clone.layer_id = "harm_lo3";
        else if (safe_mode == HARM_THIRD_UP) clone.layer_id = "harm_hi3";
        else clone.layer_id = "harmony";
        clone.gain_db = -8.0f;
        if (clamped) {
            const Take* guide = nullptr;
            for (const auto& t : session.takes) { if (t.is_guide) { guide = &t; break; } }
            render_take(clone, guide, session.key_root_pc, session.scale_kind);
        }
    }
    return new_idx;
}

bool generate_ceiling_safe_layer_in_guide(Session& sess, const std::string& target_role) {
    ensure_blood_thread();
    VocalVariation* var = sess.vocal_guide.active_variation();
    if (!var || var->layers.empty()) return false;

    // Locate Lead layer in active variation (fallback to first layer)
    const VocalLayer* lead = nullptr;
    for (const auto& l : var->layers) {
        if (l.id == "lead" || l.role == "lead") { lead = &l; break; }
    }
    if (!lead) lead = &var->layers[0];
    if (lead->phrases.empty()) return false;

    std::string role = target_role;
    for (char& c : role) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (role.empty()) role = "harm_lo3";

    const bool moderate_mode = (sess.vocal_profile.volume_preference == "house_friendly_moderate");
    const float floor_m = static_cast<float>(sess.vocal_profile.floor_midi);           // G2 = 43
    const float sweet_cap = static_cast<float>(moderate_mode
        ? std::min(sess.vocal_profile.sweet_ceiling_midi, sess.vocal_profile.moderate_ceiling_midi)
        : sess.vocal_profile.sweet_ceiling_midi); // D4=62 moderate, F4=65 belt
    const float hard_cap = static_cast<float>(moderate_mode
        ? std::min(sess.vocal_profile.hard_ceiling_midi, sess.vocal_profile.belt_ceiling_midi)
        : sess.vocal_profile.hard_ceiling_midi);

    // Inspect Lead p90 pitch to enforce ceiling-safe auto-down routing when Lead >= D4 (62)
    std::vector<float> lead_pitches;
    for (const auto& ph : lead->phrases) {
        for (const auto& sy : ph.syllables) {
            if (sy.midi_pitch > 12.0f) lead_pitches.push_back(sy.midi_pitch);
        }
    }
    float lead_p90 = 60.0f;
    if (!lead_pitches.empty()) {
        std::sort(lead_pitches.begin(), lead_pitches.end());
        size_t i90 = std::min(lead_pitches.size() - 1, static_cast<size_t>(std::floor(0.90 * (lead_pitches.size() - 1))));
        lead_p90 = lead_pitches[i90];
    }

    // Resolve role metadata & Chorus Mix Map defaults
    LayerMixDefaults mm = default_mix_map_for_layer(role);
    VocalLayer nl;
    nl.id = role;
    nl.role = role;
    nl.default_pan = mm.pan;
    nl.default_gain_db = mm.gain_db;
    nl.delivery = "sung_chest_mix";
    nl.ghost_overlay = false;

    int32_t harm_mode = HARM_UNISON;
    bool is_oohs = (role == "oohs" || role == "ooh_pad");
    if (role == "double_l") {
        nl.name = "Double L";
        harm_mode = HARM_UNISON;
    } else if (role == "double_r") {
        nl.name = "Double R";
        harm_mode = HARM_UNISON;
    } else if (role == "harm_lo3" || role == "harmony") {
        nl.id = "harm_lo3";
        nl.role = "harm_lo3";
        nl.name = "Harmony -3rd";
        harm_mode = HARM_THIRD_DOWN;
    } else if (role == "harm_hi3") {
        // Enforce ceiling-safe auto-down rule when +3rd breaches effective ceiling (D4=62 in moderate mode, F4=65 in belt)!
        float est_hi = nova_align_harmony_midi(lead_p90, sess.key_root_pc, sess.scale_kind, HARM_THIRD_UP);
        if (est_hi > sweet_cap + 0.1f || (!moderate_mode && lead_p90 >= 62.0f)) {
            nl.id = "harm_lo3";
            nl.role = "harm_lo3";
            nl.name = "Harmony -3rd (Safe)";
            harm_mode = HARM_THIRD_DOWN;
        } else {
            nl.name = "Harmony +3rd";
            harm_mode = HARM_THIRD_UP;
        }
    } else if (is_oohs) {
        nl.id = "oohs";
        nl.role = "oohs";
        nl.name = "Oohs Pad";
        nl.delivery = "ooh_ah_pad";
        harm_mode = (lead_p90 >= 62.0f) ? HARM_THIRD_DOWN : HARM_THIRD_UP;
    } else {
        nl.name = role;
        harm_mode = HARM_THIRD_DOWN;
    }

    nl.phrases = lead->phrases;

    auto clamp_ceiling_safe = [&](float m, float cap_hi) -> float {
        if (m <= 12.0f) return m;
        while (m > cap_hi + 0.05f && m - 12.0f >= floor_m) m -= 12.0f;
        if (m > cap_hi + 0.05f) {
            m = nova_align_harmony_midi(cap_hi, sess.key_root_pc, sess.scale_kind, HARM_UNISON);
            if (m > cap_hi + 0.05f) m = cap_hi;
        }
        while (m < floor_m - 0.05f && m + 12.0f <= cap_hi) m += 12.0f;
        return std::round(m);
    };

    for (auto& ph : nl.phrases) {
        if (is_oohs) {
            // Convert phrase into lush sustained Ooh pad note(s) capped strictly <= F4 (65)
            double b0 = static_cast<double>((ph.bar - 1) * 4);
            double b1 = b0 + std::max(0.25, ph.bars) * 4.0;
            std::vector<float> pms;
            if (!ph.syllables.empty()) {
                b0 = ph.syllables.front().p_center_beat;
                b1 = ph.syllables.back().p_center_beat + ph.syllables.back().duration_beats;
                for (const auto& s : ph.syllables) {
                    if (s.midi_pitch > 12.0f) pms.push_back(s.midi_pitch);
                }
            }
            float base_m = 60.0f;
            if (!pms.empty()) {
                std::sort(pms.begin(), pms.end());
                base_m = pms[pms.size() / 2];
            }
            float pad_m = nova_align_harmony_midi(base_m, sess.key_root_pc, sess.scale_kind, harm_mode);
            if (pad_m > sweet_cap + 0.05f) {
                pad_m = nova_align_harmony_midi(base_m, sess.key_root_pc, sess.scale_kind, HARM_THIRD_DOWN);
            }
            pad_m = clamp_ceiling_safe(pad_m, sweet_cap);

            ph.lyric_display = "Ooh";
            ph.syllables.clear();
            VocalSyllable pad;
            pad.text = "Ooh";
            pad.word_idx = 0;
            pad.syl_idx = 0;
            pad.p_center_beat = b0;
            pad.pre_beat_offset_ms = 0.0f;
            pad.duration_beats = std::max(1.0, b1 - b0);
            pad.midi_pitch = pad_m;
            pad.stress = 1;
            pad.vowel = "OO";
            pad.vowel_class = "closed";
            pad.vibrato_target = false;
            ph.syllables.push_back(std::move(pad));
        } else {
            const float cap = (harm_mode == HARM_UNISON) ? hard_cap : sweet_cap;
            for (auto& sy : ph.syllables) {
                if (sy.midi_pitch <= 12.0f) continue;
                float dst_m = sy.midi_pitch;
                if (harm_mode != HARM_UNISON) {
                    dst_m = nova_align_harmony_midi(sy.midi_pitch, sess.key_root_pc, sess.scale_kind, harm_mode);
                    if (dst_m > sweet_cap + 0.05f && harm_mode == HARM_THIRD_UP) {
                        dst_m = nova_align_harmony_midi(sy.midi_pitch, sess.key_root_pc, sess.scale_kind, HARM_THIRD_DOWN);
                    }
                }
                sy.midi_pitch = clamp_ceiling_safe(dst_m, cap);
            }
        }
    }

    // Update existing layer with same id or append new layer
    bool replaced = false;
    for (auto& existing : var->layers) {
        if (existing.id == nl.id) {
            existing = std::move(nl);
            replaced = true;
            break;
        }
    }
    if (!replaced) {
        var->layers.push_back(std::move(nl));
    }
    return true;
}

float compute_pre_beat_offset_ms_for_text(const std::string& text, std::string* out_onset_c) {
    // Extract leading ASCII alphabetic token
    size_t i = 0;
    while (i < text.size() && !std::isalpha(static_cast<unsigned char>(text[i]))) ++i;
    std::string word;
    while (i < text.size() && std::isalpha(static_cast<unsigned char>(text[i]))) {
        word.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(text[i]))));
        ++i;
    }
    if (word.empty()) {
        if (out_onset_c) out_onset_c->clear();
        return 0.0f;
    }

    auto is_vowel = [](char c, bool allow_y) {
        return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || (allow_y && c == 'y');
    };

    // Collect leading consonant cluster before first vowel nucleus
    std::string onset;
    for (size_t k = 0; k < word.size(); ++k) {
        char c = word[k];
        if (is_vowel(c, k > 0)) break;
        onset.push_back(c);
        // Handle "qu" as a 2-consonant labialized onset ("kw")
        if (c == 'q' && k + 1 < word.size() && word[k + 1] == 'u') {
            onset.push_back('u');
            ++k;
            break;
        }
    }

    if (out_onset_c) {
        std::string upper = onset;
        for (char& c : upper) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        *out_onset_c = std::move(upper);
    }

    if (onset.empty()) return 0.0f;

    // 3+ consonant clusters (str, spr, scr, spl, squ, thr, shr, sch) -> 125 ms
    if (onset.size() >= 3) {
        return 125.0f;
    }

    // 2-letter clusters / digraphs
    if (onset.size() == 2) {
        // Soft single-phoneme digraphs -> 60 ms
        if (onset == "th" || onset == "wh" || onset == "ph" || onset == "rh" || onset == "gh" || onset == "kn" || onset == "wr") {
            return 60.0f;
        }
        // Affricates / sibilant / plosive+liquid clusters (st, sp, sk, sh, ch, tr, dr, pr, br, cr, gr, fl, sl, qu...) -> 95 ms
        return 95.0f;
    }

    // Single consonant: voiceless stop/fricative (p, t, k, c, q, f, s) -> 60 ms; soft/voiced/liquid/nasal/glide -> 35 ms
    char c0 = onset[0];
    if (c0 == 'p' || c0 == 't' || c0 == 'k' || c0 == 'c' || c0 == 'q' || c0 == 'f' || c0 == 's') {
        return 60.0f;
    }
    return 35.0f;
}

// ---------------------------------------------------------------------------
// Unified nova.align.session.v3 Serialization & Deserialization (with v2 Backwards Compatibility!)
// ---------------------------------------------------------------------------
std::string serialize_vocal_guide_json(const VocalGuide& guide) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(4);
    write_vocal_guide_json_into(os, guide);
    return os.str();
}

bool deserialize_vocal_guide_json_str(VocalGuide& out_guide, const std::string& json_body, std::string* err) {
    JsonParser parser{json_body, 0};
    JsonVal root;
    if (!parser.parse_val(root) || root.type != JsonVal::Object) {
        if (err) *err = "Invalid vocal_guide JSON";
        return false;
    }
    const JsonVal* vg = root.get("vocal_guide");
    if (!vg) vg = &root;
    parse_vocal_guide_json_from(vg, out_guide);
    return true;
}

std::string serialize_session_v3_json(const Session& session, bool sparse_for_clap_state) {
    std::ostringstream ofs;
    ofs << std::fixed << std::setprecision(4);
    std::string uuid = session.session_uuid.empty() ? generate_session_uuid() : session.session_uuid;
    const char* nl = sparse_for_clap_state ? "" : "\n";
    const char* ind1 = sparse_for_clap_state ? "" : "  ";
    const char* ind2 = sparse_for_clap_state ? "" : "    ";
    const char* ind3 = sparse_for_clap_state ? "" : "      ";
    const char* sp = sparse_for_clap_state ? "" : " ";

    ofs << "{" << nl;
    ofs << ind1 << "\"schema\":" << sp << "\"nova.align.session.v3\"," << nl;
    ofs << ind1 << "\"schema_rev\":" << sp << "\"3.1\"," << nl;
    ofs << ind1 << "\"session_uuid\":" << sp << "\"" << json_escape(uuid) << "\"," << nl;
    ofs << ind1 << "\"title\":" << sp << "\"" << json_escape(session.title) << "\"," << nl;
    ofs << ind1 << "\"project_dir\":" << sp << "\"" << json_escape(session.project_dir) << "\"," << nl;
    ofs << ind1 << "\"bw_project_dir\":" << sp << "\"" << json_escape(session.bw_project_dir.empty() ? session.project_dir : session.bw_project_dir) << "\"," << nl;
    ofs << ind1 << "\"practice_speed\":" << sp << session.practice_speed << "," << nl;
    ofs << ind1 << "\"guide_gain_db\":" << sp << session.vocal_guide.guide_gain_db << "," << nl;
    ofs << ind1 << "\"zoom_bars\":" << sp << session.vocal_guide.zoom_bars << "," << nl;
    ofs << ind1 << "\"show_lyric_bounce\":" << sp << (session.vocal_guide.show_lyric_bounce ? "true" : "false") << "," << nl;
    ofs << ind1 << "\"preferred_output_device\":" << sp << "\"" << json_escape(session.preferred_output_device) << "\"," << nl;
    ofs << ind1 << "\"bpm\":" << sp << session.bpm << "," << nl;
    ofs << ind1 << "\"time_sig\":" << sp << "[" << session.time_sig_num << "," << sp << session.time_sig_denom << "]," << nl;
    ofs << ind1 << "\"timeline_start_beat\":" << sp << session.timeline_start_beat << "," << nl;
    ofs << ind1 << "\"key_root_pc\":" << sp << session.key_root_pc << "," << nl;
    ofs << ind1 << "\"scale_kind\":" << sp << session.scale_kind << "," << nl;
    ofs << ind1 << "\"follow_daw_key\":" << sp << (session.follow_daw_key ? "true" : "false") << "," << nl;
    ofs << ind1 << "\"return_mode\":" << sp << static_cast<int>(session.return_mode) << "," << nl;
    ofs << ind1 << "\"view_mode\":" << sp << static_cast<int>(session.view_mode) << "," << nl;
    ofs << ind1 << "\"active_view\":" << sp << "\"" << view_mode_name(session.view_mode) << "\"," << nl;
    ofs << ind1 << "\"bypass_processed\":" << sp << (session.bypass_processed ? "true" : "false") << "," << nl;
    ofs << ind1 << "\"show_ghost_takes\":" << sp << (session.show_ghost_takes ? "true" : "false") << "," << nl;
    ofs << ind1 << "\"global_transient_snap_pct\":" << sp << session.global_transient_snap_pct << "," << nl;
    ofs << ind1 << "\"selected_take_idx\":" << sp << session.selected_take_idx << "," << nl;
    ofs << ind1 << "\"next_take_id\":" << sp << session.next_take_id << "," << nl;
    ofs << ind1 << "\"sel_start_sample\":" << sp << session.sel_start_sample << "," << nl;
    ofs << ind1 << "\"sel_end_sample\":" << sp << session.sel_end_sample << "," << nl;
    ofs << ind1 << "\"comp_enabled\":" << sp << (session.comp_enabled ? "true" : "false") << "," << nl;
    ofs << ind1 << "\"comp_solo\":" << sp << (session.comp_solo ? "true" : "false") << "," << nl;
    ofs << ind1 << "\"capture_mode\":" << sp << "\"" << capture_mode_name(session.capture_mode) << "\"," << nl;
    ofs << ind1 << "\"guide_revision\":" << sp << session.guide_revision << "," << nl;
    ofs << ind1 << "\"grit_takes_count\":" << sp << session.grit_takes_count << "," << nl;
    ofs << ind1 << "\"grit_cumulative_sec\":" << sp << session.grit_cumulative_sec << "," << nl;
    ofs << ind1 << "\"export_template_track_id\":" << sp << "\"" << json_escape(session.export_template_track_id) << "\"," << nl;
    ofs << ind1 << "\"backing_path\":" << sp << "\"" << json_escape(session.backing_path) << "\"," << nl;
    ofs << ind1 << "\"backing_start_beat\":" << sp << session.backing_start_beat << "," << nl;
    ofs << ind1 << "\"backing_hash_16\":" << sp << "\"" << json_escape(session.backing_hash_16) << "\"," << nl;
    ofs << ind1 << "\"backing_gain_db\":" << sp << session.backing_gain_db << "," << nl;
    ofs << ind1 << "\"backing_muted\":" << sp << (session.backing_muted ? "true" : "false") << "," << nl;

    ofs << ind1 << "\"chords_by_bar\":" << sp << "[";
    for (size_t ci = 0; ci < session.chords_by_bar.size(); ++ci) {
        if (ci > 0) ofs << "," << sp;
        ofs << "{\"bar\":" << sp << session.chords_by_bar[ci].first
            << "," << sp << "\"chord\":" << sp << "\"" << json_escape(session.chords_by_bar[ci].second) << "\"}";
    }
    ofs << "]," << nl;
    ofs << ind1 << "\"chords\":" << sp << "[";
    for (size_t ci = 0; ci < session.chords.size(); ++ci) {
        if (ci > 0) ofs << "," << sp;
        ofs << "\"" << json_escape(session.chords[ci]) << "\"";
    }
    ofs << "]," << nl;

    ofs << ind1 << "\"vocal_profile\":" << sp << "{\"name\":" << sp << "\"" << json_escape(session.vocal_profile.name)
        << "\"," << sp << "\"volume_preference\":" << sp << "\"" << json_escape(session.vocal_profile.volume_preference)
        << "\"," << sp << "\"measured\":" << sp << (session.vocal_profile.measured ? "true" : "false")
        << "," << sp << "\"floor_midi\":" << sp << session.vocal_profile.floor_midi
        << "," << sp << "\"verse_ceiling_midi\":" << sp << session.vocal_profile.verse_ceiling_midi
        << "," << sp << "\"moderate_ceiling_midi\":" << sp << session.vocal_profile.moderate_ceiling_midi
        << "," << sp << "\"sweet_ceiling_midi\":" << sp << session.vocal_profile.sweet_ceiling_midi
        << "," << sp << "\"passaggio_midi\":" << sp << session.vocal_profile.passaggio_midi
        << "," << sp << "\"belt_ceiling_midi\":" << sp << session.vocal_profile.belt_ceiling_midi
        << "," << sp << "\"hard_ceiling_midi\":" << sp << session.vocal_profile.hard_ceiling_midi
        << "," << sp << "\"falsetto_range_midi\":" << sp << "[" << session.vocal_profile.falsetto_min_midi
        << "," << sp << session.vocal_profile.falsetto_max_midi << "]}," << nl;

    ofs << ind1 << "\"vocal_guide\":" << sp;
    write_vocal_guide_json_into(ofs, session.vocal_guide);
    ofs << "," << nl;

    // Legacy comp_slices
    ofs << ind1 << "\"comp_slices\":" << sp << "[" << nl;
    for (size_t i = 0; i < session.comp_slices.size(); ++i) {
        const auto& cs = session.comp_slices[i];
        ofs << ind2 << "{\"start_sample\":" << sp << cs.start_sample
            << "," << sp << "\"end_sample\":" << sp << cs.end_sample
            << "," << sp << "\"take_idx\":" << sp << cs.take_idx
            << "," << sp << "\"score\":" << sp << cs.score
            << "," << sp << "\"user_manual\":" << sp << (cs.user_manual ? "true" : "false")
            << "}" << (i + 1 < session.comp_slices.size() ? "," : "") << nl;
    }
    ofs << ind1 << "]," << nl;

    // Per-layer comp states
    ofs << ind1 << "\"comp_by_layer\":" << sp << "{";
    for (size_t li = 0; li < session.comp_by_layer.size(); ++li) {
        const auto& lc = session.comp_by_layer[li];
        if (li > 0) ofs << "," << sp;
        ofs << "\"" << json_escape(lc.layer_id) << "\":" << sp << "{\"comp_enabled\":" << sp
            << (lc.comp_enabled ? "true" : "false") << "," << sp << "\"slices\":" << sp << "[";
        for (size_t si = 0; si < lc.slices.size(); ++si) {
            const auto& cs = lc.slices[si];
            if (si > 0) ofs << "," << sp;
            ofs << "{\"start_sample\":" << sp << cs.start_sample
                << "," << sp << "\"end_sample\":" << sp << cs.end_sample
                << "," << sp << "\"take_idx\":" << sp << cs.take_idx
                << "," << sp << "\"score\":" << sp << cs.score
                << "," << sp << "\"user_manual\":" << sp << (cs.user_manual ? "true" : "false") << "}";
        }
        ofs << "]}";
    }
    ofs << "}," << nl;

    // Takes (v3 uses sparse `blob_deltas[]` for clap.state so chunk stays ~10-40 KB!)
    ofs << ind1 << "\"takes\":" << sp << "[" << nl;
    for (size_t i = 0; i < session.takes.size(); ++i) {
        const auto& t = session.takes[i];
        ofs << ind2 << "{" << nl;
        ofs << ind3 << "\"id\":" << sp << t.id << "," << nl;
        ofs << ind3 << "\"name\":" << sp << "\"" << json_escape(t.name) << "\"," << nl;
        ofs << ind3 << "\"source_wav_path\":" << sp << "\"" << json_escape(t.source_wav_path) << "\"," << nl;
        ofs << ind3 << "\"source_rel_path\":" << sp << "\"" << json_escape(t.source_rel_path) << "\"," << nl;
        ofs << ind3 << "\"source_abs_fallback\":" << sp << "\"" << json_escape(t.source_abs_fallback) << "\"," << nl;
        ofs << ind3 << "\"sha256_16\":" << sp << "\"" << json_escape(t.sha256_16) << "\"," << nl;
        ofs << ind3 << "\"sample_count\":" << sp << t.sample_count << "," << nl;
        ofs << ind3 << "\"variation_id\":" << sp << "\"" << json_escape(t.variation_id) << "\"," << nl;
        ofs << ind3 << "\"layer_id\":" << sp << "\"" << json_escape(t.layer_id) << "\"," << nl;
        ofs << ind3 << "\"guide_chart_hash\":" << sp << "\"" << json_escape(t.guide_chart_hash) << "\"," << nl;
        ofs << ind3 << "\"guide_score\":" << sp << "{\"pitch_pct\":" << sp << t.guide_score.pitch_pct
            << "," << sp << "\"pocket_ms\":" << sp << t.guide_score.pocket_ms
            << "," << sp << "\"mean_cents_err\":" << sp << t.guide_score.mean_cents_err
            << "," << sp << "\"composite\":" << sp << t.guide_score.composite
            << "," << sp << "\"scored_syllables\":" << sp << t.guide_score.scored_syllables << "}," << nl;
        ofs << ind3 << "\"mic_diag\":" << sp << "{\"peak_dbfs\":" << sp << t.mic_diag.peak_dbfs
            << "," << sp << "\"rms_dbfs\":" << sp << t.mic_diag.rms_dbfs
            << "," << sp << "\"clip_samples\":" << sp << t.mic_diag.clip_samples
            << "," << sp << "\"proximity_ratio_db\":" << sp << t.mic_diag.proximity_ratio_db
            << "," << sp << "\"room_decay_ms\":" << sp << t.mic_diag.room_decay_ms
            << "," << sp << "\"sibilance_ratio_db\":" << sp << t.mic_diag.sibilance_ratio_db
            << "," << sp << "\"plosive_count\":" << sp << t.mic_diag.plosive_count
            << "," << sp << "\"passaggio_sag_cents\":" << sp << t.mic_diag.passaggio_sag_cents
            << "," << sp << "\"passaggio_sag_bar\":" << sp << t.mic_diag.passaggio_sag_bar
            << "," << sp << "\"dynamic_swing_db\":" << sp << t.mic_diag.dynamic_swing_db
            << "," << sp << "\"is_grit_take\":" << sp << (t.mic_diag.is_grit_take ? "true" : "false")
            << "," << sp << "\"centroid_hz\":" << sp << t.mic_diag.centroid_hz
            << "," << sp << "\"warnings\":" << sp << "[";
        for (size_t wi = 0; wi < t.mic_diag.warnings.size(); ++wi) {
            if (wi > 0) ofs << "," << sp;
            ofs << "\"" << json_escape(t.mic_diag.warnings[wi]) << "\"";
        }
        ofs << "]}," << nl;
        ofs << ind3 << "\"phrase_audits\":" << sp;
        write_phrase_audit_array_json(ofs, t.phrase_audits);
        ofs << "," << nl;
        ofs << ind3 << "\"starred\":" << sp << (t.starred ? "true" : "false") << "," << nl;
        ofs << ind3 << "\"trashed\":" << sp << (t.trashed ? "true" : "false") << "," << nl;
        ofs << ind3 << "\"vocal_audit\":" << sp << "{\"valid\":" << sp << (t.vocal_audit.valid ? "true" : "false")
            << "," << sp << "\"diction_score\":" << sp << t.vocal_audit.diction_score
            << "," << sp << "\"vowel_score\":" << sp << t.vocal_audit.vowel_score
            << "," << sp << "\"cvr_db\":" << sp << t.vocal_audit.cvr_db
            << "," << sp << "\"onset_flux\":" << sp << t.vocal_audit.onset_flux
            << "," << sp << "\"sibilance_ratio_db\":" << sp << t.vocal_audit.sibilance_ratio_db
            << "," << sp << "\"swallowed_endings_ratio\":" << sp << t.vocal_audit.swallowed_endings_ratio
            << "," << sp << "\"body_db\":" << sp << t.vocal_audit.body_db
            << "," << sp << "\"boxy_db\":" << sp << t.vocal_audit.boxy_db
            << "," << sp << "\"nasal_db\":" << sp << t.vocal_audit.nasal_db
            << "," << sp << "\"presence_db\":" << sp << t.vocal_audit.presence_db
            << "," << sp << "\"air_db\":" << sp << t.vocal_audit.air_db
            << "," << sp << "\"hnr_db\":" << sp << t.vocal_audit.hnr_db
            << "," << sp << "\"best_fx_rack\":" << sp << "\"" << json_escape(t.vocal_audit.best_fx_rack) << "\""
            << "," << sp << "\"fx_scores\":" << sp << "[" << t.vocal_audit.fx_scores[0] << "," << sp << t.vocal_audit.fx_scores[1]
            << "," << sp << t.vocal_audit.fx_scores[2] << "," << sp << t.vocal_audit.fx_scores[3] << "]"
            << "," << sp << "\"diction_tag\":" << sp << "\"" << json_escape(t.vocal_audit.diction_tag) << "\""
            << "," << sp << "\"vowel_tag\":" << sp << "\"" << json_escape(t.vocal_audit.vowel_tag) << "\"}," << nl;
        ofs << ind3 << "\"bw_track_id\":" << sp << "\"" << json_escape(t.bw_track_id) << "\"," << nl;
        ofs << ind3 << "\"bw_track_name\":" << sp << "\"" << json_escape(t.bw_track_name) << "\"," << nl;
        ofs << ind3 << "\"bw_clip_name\":" << sp << "\"" << json_escape(t.bw_clip_name) << "\"," << nl;
        ofs << ind3 << "\"bw_clip_start_beat\":" << sp << t.bw_clip_start_beat << "," << nl;
        ofs << ind3 << "\"bw_clip_length_beats\":" << sp << t.bw_clip_length_beats << "," << nl;
        ofs << ind3 << "\"parent_take_id\":" << sp << t.parent_take_id << "," << nl;
        ofs << ind3 << "\"color_r\":" << sp << t.color_r << "," << sp << "\"color_g\":" << sp << t.color_g << "," << sp << "\"color_b\":" << sp << t.color_b << "," << nl;
        ofs << ind3 << "\"track_mode\":" << sp << static_cast<int>(t.track_mode) << "," << nl;
        ofs << ind3 << "\"is_guide\":" << sp << (t.is_guide ? "true" : "false") << "," << nl;
        ofs << ind3 << "\"is_harmony_clone\":" << sp << (t.is_harmony_clone ? "true" : "false") << "," << nl;
        ofs << ind3 << "\"muted\":" << sp << (t.muted ? "true" : "false") << "," << nl;
        ofs << ind3 << "\"solo\":" << sp << (t.solo ? "true" : "false") << "," << nl;
        ofs << ind3 << "\"locked\":" << sp << (t.locked ? "true" : "false") << "," << nl;
        ofs << ind3 << "\"gain_db\":" << sp << t.gain_db << "," << nl;
        ofs << ind3 << "\"pan\":" << sp << t.pan << "," << nl;
        ofs << ind3 << "\"phase_lock_enabled\":" << sp << (t.phase_lock_enabled ? "true" : "false") << "," << nl;
        ofs << ind3 << "\"polarity_inverted\":" << sp << (t.polarity_inverted ? "true" : "false") << "," << nl;
        ofs << ind3 << "\"phase_shift_ms\":" << sp << t.phase_shift_ms << "," << nl;
        ofs << ind3 << "\"consonant_tightness\":" << sp << t.consonant_tightness << "," << nl;
        ofs << ind3 << "\"vowel_tightness\":" << sp << t.vowel_tightness << "," << nl;
        ofs << ind3 << "\"sibilant_duck_db\":" << sp << t.sibilant_duck_db << "," << nl;
        ofs << ind3 << "\"breath_gain_db\":" << sp << t.breath_gain_db << "," << nl;
        ofs << ind3 << "\"match_guide_tail\":" << sp << (t.match_guide_tail ? "true" : "false") << "," << nl;
        ofs << ind3 << "\"align_enabled\":" << sp << (t.align_enabled ? "true" : "false") << "," << nl;
        ofs << ind3 << "\"transient_snap_pct\":" << sp << t.transient_snap_pct << "," << nl;
        ofs << ind3 << "\"custom_transient_snap\":" << sp << (t.custom_transient_snap ? "true" : "false") << "," << nl;
        ofs << ind3 << "\"pitch_correct_pct\":" << sp << t.pitch_correct_pct << "," << nl;
        ofs << ind3 << "\"pitch_drift_pct\":" << sp << t.pitch_drift_pct << "," << nl;
        ofs << ind3 << "\"pitch_transition_pct\":" << sp << t.pitch_transition_pct << "," << nl;
        ofs << ind3 << "\"vibrato_scale_pct\":" << sp << t.vibrato_scale_pct << "," << nl;
        ofs << ind3 << "\"vib_add_depth_c\":" << sp << t.vib_add_depth_c << "," << nl;
        ofs << ind3 << "\"vib_add_rate_hz\":" << sp << t.vib_add_rate_hz << "," << nl;
        ofs << ind3 << "\"vib_add_delay_ms\":" << sp << t.vib_add_delay_ms << "," << nl;
        ofs << ind3 << "\"formant_shift_st\":" << sp << t.formant_shift_st << "," << nl;
        ofs << ind3 << "\"auto_formant_harmony\":" << sp << (t.auto_formant_harmony ? "true" : "false") << "," << nl;
        ofs << ind3 << "\"harmony_mode\":" << sp << t.harmony_mode << "," << nl;
        ofs << ind3 << "\"match_guide_pitch\":" << sp << (t.match_guide_pitch ? "true" : "false") << "," << nl;
        ofs << ind3 << "\"micro_detune_cents\":" << sp << t.micro_detune_cents << "," << nl;
        ofs << ind3 << "\"timeline_offset_samples\":" << sp << t.timeline_offset_samples << "," << nl;
        ofs << ind3 << "\"clip_start_sample\":" << sp << t.clip_start_sample << "," << nl;
        ofs << ind3 << "\"clip_end_sample\":" << sp << t.clip_end_sample << "," << nl;

        ofs << ind3 << "\"bw_clips\":" << sp << "[";
        for (size_t c = 0; c < t.bw_clips.size(); ++c) {
            const auto& cl = t.bw_clips[c];
            if (c > 0) ofs << "," << sp;
            ofs << "{\"clip_name\":" << sp << "\"" << json_escape(cl.clip_name)
                << "\"," << sp << "\"start_beat\":" << sp << cl.start_beat
                << "," << sp << "\"length_beats\":" << sp << cl.length_beats << "}";
        }
        ofs << "]," << nl;

        // Sparse user-edited blob deltas ONLY (never bloats clap.state with regeneratable baseline blobs!)
        ofs << ind3 << "\"blob_deltas\":" << sp << "[";
        bool first_d = true;
        for (size_t b = 0; b < t.blobs.size(); ++b) {
            const auto& pb = t.blobs[b];
            if (!blob_has_user_edits(pb)) continue;
            if (!first_d) ofs << "," << sp;
            first_d = false;
            ofs << "{\"blob_index\":" << sp << b
                << "," << sp << "\"start_frame\":" << sp << pb.start_frame
                << "," << sp << "\"end_frame\":" << sp << pb.end_frame
                << "," << sp << "\"orig_midi\":" << sp << pb.orig_midi
                << "," << sp << "\"pitch_offset_st\":" << sp << pb.pitch_offset_st
                << "," << sp << "\"pitch_snap_pct\":" << sp << pb.pitch_snap_pct
                << "," << sp << "\"drift_smooth_pct\":" << sp << pb.drift_smooth_pct
                << "," << sp << "\"vibrato_scale_pct\":" << sp << pb.vibrato_scale_pct
                << "," << sp << "\"vib_add_depth_c\":" << sp << pb.vib_add_depth_c
                << "," << sp << "\"vib_add_rate_hz\":" << sp << pb.vib_add_rate_hz
                << "," << sp << "\"vib_add_delay_ms\":" << sp << pb.vib_add_delay_ms
                << "," << sp << "\"formant_shift_st\":" << sp << pb.formant_shift_st
                << "," << sp << "\"gain_db\":" << sp << pb.gain_db
                << "," << sp << "\"time_start_offset_ms\":" << sp << pb.time_start_offset_ms
                << "," << sp << "\"time_end_offset_ms\":" << sp << pb.time_end_offset_ms
                << "," << sp << "\"transition_pct\":" << sp << pb.transition_pct
                << "," << sp << "\"custom_pitch_params\":" << sp << (pb.custom_pitch_params ? "true" : "false")
                << "," << sp << "\"transient_snap_pct\":" << sp << pb.transient_snap_pct
                << "," << sp << "\"custom_transient_snap\":" << sp << (pb.custom_transient_snap ? "true" : "false") << "}";
        }
        ofs << "]," << nl;

        // Polyphonic chord blobs (only emit full chords when not sparse OR when edited)
        ofs << ind3 << "\"chords\":" << sp << "[";
        bool first_c = true;
        for (size_t c = 0; c < t.chords.size(); ++c) {
            const auto& cb = t.chords[c];
            bool has_edit = (std::fabs(cb.pitch_shift_st) > 1e-3f || std::fabs(cb.gain_db) > 1e-3f);
            for (const auto& cn : cb.notes) {
                if (std::fabs(cn.pitch_offset_st) > 1e-3f || std::fabs(cn.gain_db) > 1e-3f || cn.muted) {
                    has_edit = true;
                    break;
                }
            }
            if (sparse_for_clap_state && !has_edit) continue;
            if (!first_c) ofs << "," << sp;
            first_c = false;
            ofs << "{\"start_frame\":" << sp << cb.start_frame
                << "," << sp << "\"end_frame\":" << sp << cb.end_frame
                << "," << sp << "\"root_pc\":" << sp << cb.root_pc
                << "," << sp << "\"quality\":" << sp << cb.quality
                << "," << sp << "\"confidence\":" << sp << cb.confidence
                << "," << sp << "\"avg_rms_db\":" << sp << cb.avg_rms_db
                << "," << sp << "\"strum_count\":" << sp << cb.strum_count
                << "," << sp << "\"pitch_shift_st\":" << sp << cb.pitch_shift_st
                << "," << sp << "\"gain_db\":" << sp << cb.gain_db
                << "," << sp << "\"notes\":" << sp << "[";
            for (size_t ni = 0; ni < cb.notes.size(); ++ni) {
                const auto& cn = cb.notes[ni];
                if (ni > 0) ofs << "," << sp;
                ofs << "{\"orig_midi\":" << sp << cn.orig_midi
                    << "," << sp << "\"energy\":" << sp << cn.energy
                    << "," << sp << "\"pitch_offset_st\":" << sp << cn.pitch_offset_st
                    << "," << sp << "\"gain_db\":" << sp << cn.gain_db
                    << "," << sp << "\"muted\":" << sp << (cn.muted ? "true" : "false") << "}";
            }
            ofs << "]}";
        }
        ofs << "]," << nl;

        // Warp pins (in sparse clap.state mode, persist ONLY user_manual == true overrides!)
        ofs << ind3 << "\"warp_pins\":" << sp << "[";
        bool first_p = true;
        for (size_t p_i = 0; p_i < t.warp_pins.size(); ++p_i) {
            const auto& wp = t.warp_pins[p_i];
            if (sparse_for_clap_state && !wp.user_manual) continue;
            if (!first_p) ofs << "," << sp;
            first_p = false;
            ofs << "{\"src_sample\":" << sp << wp.src_sample
                << "," << sp << "\"dst_sample\":" << sp << wp.dst_sample
                << "," << sp << "\"zone_kind\":" << sp << static_cast<int>(wp.zone_kind)
                << "," << sp << "\"user_manual\":" << sp << (wp.user_manual ? "true" : "false") << "}";
        }
        ofs << "]" << nl;
        ofs << ind2 << "}" << (i + 1 < session.takes.size() ? "," : "") << nl;
    }
    ofs << ind1 << "]" << nl << "}" << nl;
    return ofs.str();
}

bool deserialize_session_json_str(Session& session, const std::string& body, bool lazy_audio, std::string* err) {
    JsonParser parser{body, 0};
    JsonVal root;
    if (!parser.parse_val(root) || root.type != JsonVal::Object) {
        if (err) *err = "Invalid JSON in session payload";
        return false;
    }

    std::string uuid = root.str("session_uuid");
    if (!uuid.empty()) session.session_uuid = uuid;
    else if (session.session_uuid.empty()) session.session_uuid = generate_session_uuid();

    std::string title = root.str("title");
    if (!title.empty()) session.title = title;
    session.project_dir = root.str("project_dir", session.project_dir);
    session.bw_project_dir = root.str("bw_project_dir", session.project_dir);
    if (session.project_dir.empty() && !session.bw_project_dir.empty()) session.project_dir = session.bw_project_dir;
    session.practice_speed = std::clamp(static_cast<float>(root.num("practice_speed", session.practice_speed)), 0.5f, 1.5f);
    session.preferred_output_device = root.str("preferred_output_device", session.preferred_output_device);
    if (root.get("guide_gain_db")) {
        session.vocal_guide.guide_gain_db = std::clamp(static_cast<float>(root.num("guide_gain_db", session.vocal_guide.guide_gain_db)), -24.0f, 12.0f);
    }
    if (root.get("zoom_bars")) {
        session.vocal_guide.zoom_bars = std::clamp(static_cast<float>(root.num("zoom_bars", session.vocal_guide.zoom_bars)), 0.5f, 12.0f);
    }
    if (const JsonVal* slb = root.get("show_lyric_bounce"); slb && slb->type == JsonVal::Bool) {
        session.vocal_guide.show_lyric_bounce = slb->bval;
    }
    session.bpm = root.num("bpm", session.bpm > 20.0 ? session.bpm : 128.0);
    if (const JsonVal* ts = root.get("time_sig"); ts && ts->type == JsonVal::Array && ts->arr.size() >= 2) {
        session.time_sig_num = std::max(1, static_cast<int>(ts->arr[0].nval));
        session.time_sig_denom = std::max(1, static_cast<int>(ts->arr[1].nval));
    }
    session.timeline_start_beat = root.num("timeline_start_beat", 0.0);
    session.key_root_pc = static_cast<int32_t>(root.num("key_root_pc", 0));
    session.scale_kind = static_cast<int32_t>(root.num("scale_kind", SCALE_MINOR));
    session.follow_daw_key = root.boolean("follow_daw_key", true);
    session.return_mode = static_cast<ReturnMode>(static_cast<int>(root.num("return_mode", 0)));
    if (root.get("view_mode")) {
        session.view_mode = static_cast<ViewMode>(static_cast<int>(root.num("view_mode", 0)));
    } else if (!root.str("active_view").empty()) {
        std::string av = root.str("active_view");
        if (av == "sing_guide") session.view_mode = ViewMode::SingGuide;
        else if (av == "pitch_blobs") session.view_mode = ViewMode::PitchBlobs;
        else if (av == "swipe_comp") session.view_mode = ViewMode::SwipeComp;
        else session.view_mode = ViewMode::AlignLanes;
    }
    session.bypass_processed = root.boolean("bypass_processed", false);
    session.show_ghost_takes = root.boolean("show_ghost_takes", true);
    session.global_transient_snap_pct = std::clamp(static_cast<float>(root.num("global_transient_snap_pct", 0.0)), 0.0f, 100.0f);
    session.selected_take_idx = static_cast<int>(root.num("selected_take_idx", -1));
    session.next_take_id = static_cast<int>(root.num("next_take_id", 1));
    session.sel_start_sample = static_cast<int64_t>(root.num("sel_start_sample", 0));
    session.sel_end_sample = static_cast<int64_t>(root.num("sel_end_sample", 0));
    session.comp_enabled = root.boolean("comp_enabled", false);
    session.comp_solo = root.boolean("comp_solo", false);
    {
        std::string cm = root.str("capture_mode", "off");
        if (cm == "loop_comp") session.capture_mode = CaptureMode::LoopComp;
        else if (cm == "manual_arm") session.capture_mode = CaptureMode::ManualArm;
        else session.capture_mode = CaptureMode::Off;
    }
    if (const JsonVal* gr = root.get("guide_revision"); gr && gr->type == JsonVal::Number && gr->nval >= 0.0) {
        session.guide_revision = static_cast<uint64_t>(gr->nval);
    }
    session.grit_takes_count = static_cast<int>(root.num("grit_takes_count", 0));
    session.grit_cumulative_sec = static_cast<float>(root.num("grit_cumulative_sec", 0.0));
    session.export_template_track_id = root.str("export_template_track_id");
    // P0-4: preserve loaded stereo backing_l/r/audio when lazy_audio=true and backing_path is unchanged (or omitted!)
    const JsonVal* bp_node = root.get("backing_path");
    const std::string new_bg_path = bp_node ? root.str("backing_path") : session.backing_path;
    const bool bg_changed = (bp_node != nullptr) && (new_bg_path != session.backing_path);
    session.backing_path = new_bg_path;
    session.backing_start_beat = root.num("backing_start_beat", session.backing_start_beat);
    if (root.get("backing_hash_16")) {
        session.backing_hash_16 = root.str("backing_hash_16", session.backing_hash_16);
    }
    session.backing_gain_db = static_cast<float>(root.num("backing_gain_db", session.backing_gain_db));
    if (const JsonVal* bm = root.get("backing_muted"); bm && bm->type == JsonVal::Bool) {
        session.backing_muted = bm->bval;
    }
    if (bg_changed || (!lazy_audio && session.backing_l.empty() && session.backing_audio.empty())) {
        session.backing_l.clear();
        session.backing_r.clear();
        session.backing_audio.clear();
        if (!lazy_audio && !session.backing_path.empty()) {
            load_backing_track_stereo(session, session.backing_path, session.backing_start_beat,
                                      session.backing_gain_db, false);
        }
    }

    if (const JsonVal* cbb = root.get("chords_by_bar")) {
        session.chords_by_bar.clear();
        if (cbb->type == JsonVal::Array) {
            for (const auto& item : cbb->arr) {
                if (item.type != JsonVal::Object) continue;
                int bnum = static_cast<int>(std::round(item.num("bar", 0)));
                std::string ch = item.str("chord");
                if (ch.empty()) ch = item.str("symbol");
                if (bnum >= 1 && !ch.empty()) session.chords_by_bar.push_back({bnum, ch});
            }
        } else if (cbb->type == JsonVal::Object) {
            for (size_t ci = 0; ci < cbb->obj_keys.size() && ci < cbb->obj_vals.size(); ++ci) {
                int bnum = 0;
                try { bnum = std::stoi(cbb->obj_keys[ci]); } catch (...) { continue; }
                const auto& cv = cbb->obj_vals[ci];
                if (bnum >= 1 && cv.type == JsonVal::String && !cv.sval.empty()) {
                    session.chords_by_bar.push_back({bnum, cv.sval});
                }
            }
            std::sort(session.chords_by_bar.begin(), session.chords_by_bar.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
        }
    }
    if (const JsonVal* chs = root.get("chords"); chs && chs->type == JsonVal::Array) {
        session.chords.clear();
        for (const auto& cv : chs->arr) {
            if (cv.type == JsonVal::String && !cv.sval.empty()) session.chords.push_back(cv.sval);
        }
    }
    if (!root.get("key_root_pc")) {
        std::string ks = root.str("key");
        if (!ks.empty()) parse_key_string(ks, session.key_root_pc, session.scale_kind);
    }

    if (const JsonVal* vp = root.get("vocal_profile"); vp && vp->type == JsonVal::Object) {
        session.vocal_profile.name = vp->str("name", session.vocal_profile.name);
        session.vocal_profile.volume_preference = vp->str("volume_preference", session.vocal_profile.volume_preference);
        session.vocal_profile.measured = vp->boolean("measured", session.vocal_profile.measured);
        session.vocal_profile.floor_midi = static_cast<int>(vp->num("floor_midi", 43));
        session.vocal_profile.verse_ceiling_midi = static_cast<int>(vp->num("verse_ceiling_midi", 56));
        session.vocal_profile.moderate_ceiling_midi = static_cast<int>(vp->num("moderate_ceiling_midi", 62));
        session.vocal_profile.sweet_ceiling_midi = static_cast<int>(vp->num("sweet_ceiling_midi", 62));
        session.vocal_profile.passaggio_midi = static_cast<int>(vp->num("passaggio_midi", 63));
        session.vocal_profile.belt_ceiling_midi = static_cast<int>(vp->num("belt_ceiling_midi", 65));
        session.vocal_profile.hard_ceiling_midi = static_cast<int>(vp->num("hard_ceiling_midi", 65));
        if (const JsonVal* fr = vp->get("falsetto_range_midi"); fr && fr->type == JsonVal::Array && fr->arr.size() >= 2) {
            session.vocal_profile.falsetto_min_midi = static_cast<int>(fr->arr[0].nval);
            session.vocal_profile.falsetto_max_midi = static_cast<int>(fr->arr[1].nval);
        }
    }

    if (const JsonVal* vg = root.get("vocal_guide")) {
        parse_vocal_guide_json_from(vg, session.vocal_guide);
    }

    session.comp_slices.clear();
    if (const JsonVal* cs_arr = root.get("comp_slices"); cs_arr && cs_arr->type == JsonVal::Array) {
        for (const auto& item : cs_arr->arr) {
            if (item.type != JsonVal::Object) continue;
            CompSlice cs;
            cs.start_sample = static_cast<int64_t>(item.num("start_sample", 0));
            cs.end_sample = static_cast<int64_t>(item.num("end_sample", 0));
            cs.take_idx = static_cast<int>(item.num("take_idx", 0));
            cs.score = static_cast<float>(item.num("score", 0.0));
            cs.user_manual = item.boolean("user_manual", false);
            session.comp_slices.push_back(cs);
        }
    }

    session.comp_by_layer.clear();
    if (const JsonVal* cbl = root.get("comp_by_layer"); cbl && cbl->type == JsonVal::Object) {
        for (size_t i = 0; i < cbl->obj_keys.size() && i < cbl->obj_vals.size(); ++i) {
            const auto& lo = cbl->obj_vals[i];
            if (lo.type != JsonVal::Object) continue;
            LayerCompState lc;
            lc.layer_id = cbl->obj_keys[i];
            lc.comp_enabled = lo.boolean("comp_enabled", false);
            if (const JsonVal* sl_arr = lo.get("slices"); sl_arr && sl_arr->type == JsonVal::Array) {
                for (const auto& item : sl_arr->arr) {
                    if (item.type != JsonVal::Object) continue;
                    CompSlice cs;
                    cs.start_sample = static_cast<int64_t>(item.num("start_sample", 0));
                    cs.end_sample = static_cast<int64_t>(item.num("end_sample", 0));
                    cs.take_idx = static_cast<int>(item.num("take_idx", 0));
                    cs.score = static_cast<float>(item.num("score", 0.0));
                    cs.user_manual = item.boolean("user_manual", false);
                    lc.slices.push_back(cs);
                }
            }
            session.comp_by_layer.push_back(std::move(lc));
        }
    }

    if (const JsonVal* takes_arr = root.get("takes"); takes_arr && takes_arr->type == JsonVal::Array) {
        session.takes.clear();
        for (const auto& item : takes_arr->arr) {
            if (item.type != JsonVal::Object) continue;
            Take tk;
            tk.id = static_cast<int>(item.num("id", session.next_take_id++));
            tk.name = item.str("name");
            tk.source_wav_path = item.str("source_wav_path");
            tk.source_rel_path = item.str("source_rel_path");
            tk.source_abs_fallback = item.str("source_abs_fallback");
            tk.sha256_16 = item.str("sha256_16");
            tk.sample_count = static_cast<int64_t>(item.num("sample_count", 0));
            tk.variation_id = item.str("variation_id");
            tk.layer_id = item.str("layer_id");
            tk.guide_chart_hash = item.str("guide_chart_hash");
            if (const JsonVal* gs = item.get("guide_score"); gs && gs->type == JsonVal::Object) {
                tk.guide_score.pitch_pct = static_cast<float>(gs->num("pitch_pct", 0.0));
                tk.guide_score.pocket_ms = static_cast<float>(gs->num("pocket_ms", 0.0));
                tk.guide_score.mean_cents_err = static_cast<float>(gs->num("mean_cents_err", 0.0));
                tk.guide_score.composite = static_cast<float>(gs->num("composite", 0.0));
                tk.guide_score.scored_syllables = static_cast<int>(gs->num("scored_syllables", 0));
            }
            if (const JsonVal* md = item.get("mic_diag"); md && md->type == JsonVal::Object) {
                tk.mic_diag.peak_dbfs = static_cast<float>(md->num("peak_dbfs", -120.0));
                tk.mic_diag.rms_dbfs = static_cast<float>(md->num("rms_dbfs", -120.0));
                tk.mic_diag.clip_samples = static_cast<int>(md->num("clip_samples", 0));
                tk.mic_diag.proximity_ratio_db = static_cast<float>(md->num("proximity_ratio_db", 0.0));
                tk.mic_diag.room_decay_ms = static_cast<float>(md->num("room_decay_ms", 0.0));
                tk.mic_diag.sibilance_ratio_db = static_cast<float>(md->num("sibilance_ratio_db", 0.0));
                tk.mic_diag.plosive_count = static_cast<int>(md->num("plosive_count", 0));
                tk.mic_diag.passaggio_sag_cents = static_cast<float>(md->num("passaggio_sag_cents", 0.0));
                tk.mic_diag.passaggio_sag_bar = static_cast<int>(md->num("passaggio_sag_bar", 0));
                tk.mic_diag.dynamic_swing_db = static_cast<float>(md->num("dynamic_swing_db", 0.0));
                tk.mic_diag.is_grit_take = md->boolean("is_grit_take", false);
                tk.mic_diag.centroid_hz = static_cast<float>(md->num("centroid_hz", 0.0));
                if (const JsonVal* wa = md->get("warnings"); wa && wa->type == JsonVal::Array) {
                    for (const auto& wv : wa->arr) {
                        if (wv.type == JsonVal::String) tk.mic_diag.warnings.push_back(wv.sval);
                    }
                }
            }

            parse_phrase_audit_array_json(item.get("phrase_audits"), tk.phrase_audits);
            tk.starred = item.boolean("starred", false);
            tk.trashed = item.boolean("trashed", false);
            if (const JsonVal* va = item.get("vocal_audit"); va && va->type == JsonVal::Object) {
                tk.vocal_audit.valid = va->boolean("valid", true);
                tk.vocal_audit.diction_score = static_cast<float>(va->num("diction_score", 100.0));
                tk.vocal_audit.vowel_score = static_cast<float>(va->num("vowel_score", 100.0));
                tk.vocal_audit.cvr_db = static_cast<float>(va->num("cvr_db", -10.0));
                tk.vocal_audit.onset_flux = static_cast<float>(va->num("onset_flux", 0.08));
                tk.vocal_audit.sibilance_ratio_db = static_cast<float>(va->num("sibilance_ratio_db", 0.0));
                tk.vocal_audit.swallowed_endings_ratio = static_cast<float>(va->num("swallowed_endings_ratio", 0.0));
                tk.vocal_audit.body_db = static_cast<float>(va->num("body_db", -6.0));
                tk.vocal_audit.boxy_db = static_cast<float>(va->num("boxy_db", -8.0));
                tk.vocal_audit.nasal_db = static_cast<float>(va->num("nasal_db", -14.0));
                tk.vocal_audit.presence_db = static_cast<float>(va->num("presence_db", -18.0));
                tk.vocal_audit.air_db = static_cast<float>(va->num("air_db", -26.0));
                tk.vocal_audit.hnr_db = static_cast<float>(va->num("hnr_db", 18.5));
                tk.vocal_audit.best_fx_rack = va->str("best_fx_rack", "nsfx-punk-shout-vocal");
                tk.vocal_audit.diction_tag = va->str("diction_tag", "crisp_diction");
                tk.vocal_audit.vowel_tag = va->str("vowel_tag", "balanced_resonant_vowels");
                if (const JsonVal* fxs = va->get("fx_scores"); fxs && fxs->type == JsonVal::Array) {
                    for (size_t fi = 0; fi < 4 && fi < fxs->arr.size(); ++fi) {
                        tk.vocal_audit.fx_scores[fi] = static_cast<float>(fxs->arr[fi].nval);
                    }
                }
            }
            tk.bw_track_id = item.str("bw_track_id");
            tk.bw_track_name = item.str("bw_track_name");
            tk.bw_clip_name = item.str("bw_clip_name");
            tk.bw_clip_start_beat = item.num("bw_clip_start_beat", 0.0);
            tk.bw_clip_length_beats = item.num("bw_clip_length_beats", 0.0);
            tk.parent_take_id = static_cast<int>(item.num("parent_take_id", -1));
            tk.color_r = static_cast<float>(item.num("color_r", 0.0));
            tk.color_g = static_cast<float>(item.num("color_g", 0.85));
            tk.color_b = static_cast<float>(item.num("color_b", 1.0));
            tk.track_mode = static_cast<TrackMode>(static_cast<int>(item.num("track_mode", 0)));
            tk.is_guide = item.boolean("is_guide", false);
            tk.is_harmony_clone = item.boolean("is_harmony_clone", false);
            tk.muted = item.boolean("muted", false);
            tk.solo = item.boolean("solo", false);
            tk.locked = item.boolean("locked", false);
            tk.gain_db = static_cast<float>(item.num("gain_db", 0.0));
            tk.pan = static_cast<float>(item.num("pan", 0.0));
            tk.phase_lock_enabled = item.boolean("phase_lock_enabled", false);
            tk.polarity_inverted = item.boolean("polarity_inverted", false);
            tk.phase_shift_ms = static_cast<float>(item.num("phase_shift_ms", 0.0));
            tk.consonant_tightness = static_cast<float>(item.num("consonant_tightness", 0.95));
            tk.vowel_tightness = static_cast<float>(item.num("vowel_tightness", 0.78));
            tk.sibilant_duck_db = static_cast<float>(item.num("sibilant_duck_db", -6.0));
            tk.breath_gain_db = static_cast<float>(item.num("breath_gain_db", tk.is_guide ? 0.0 : -6.0));
            tk.match_guide_tail = item.boolean("match_guide_tail", !tk.is_guide);
            tk.align_enabled = item.boolean("align_enabled", true);
            tk.transient_snap_pct = std::clamp(static_cast<float>(item.num("transient_snap_pct", 0.0)), 0.0f, 100.0f);
            tk.custom_transient_snap = item.boolean("custom_transient_snap", false);
            tk.pitch_correct_pct = static_cast<float>(item.num("pitch_correct_pct", 0.0));
            tk.pitch_drift_pct = static_cast<float>(item.num("pitch_drift_pct", 0.0));
            tk.pitch_transition_pct = static_cast<float>(item.num("pitch_transition_pct", 35.0));
            tk.vibrato_scale_pct = static_cast<float>(item.num("vibrato_scale_pct", 100.0));
            tk.vib_add_depth_c = static_cast<float>(item.num("vib_add_depth_c", 0.0));
            tk.vib_add_rate_hz = static_cast<float>(item.num("vib_add_rate_hz", 5.4));
            tk.vib_add_delay_ms = static_cast<float>(item.num("vib_add_delay_ms", 120.0));
            tk.formant_shift_st = static_cast<float>(item.num("formant_shift_st", 0.0));
            tk.auto_formant_harmony = item.boolean("auto_formant_harmony", true);
            tk.harmony_mode = static_cast<int32_t>(item.num("harmony_mode", 0));
            tk.match_guide_pitch = item.boolean("match_guide_pitch", false);
            tk.micro_detune_cents = static_cast<float>(item.num("micro_detune_cents", 0.0));
            tk.timeline_offset_samples = static_cast<int64_t>(item.num("timeline_offset_samples", 0));
            tk.clip_start_sample = static_cast<int64_t>(std::max(0.0, item.num("clip_start_sample", 0.0)));
            tk.clip_end_sample = static_cast<int64_t>(std::max(0.0, item.num("clip_end_sample", 0.0)));

            if (const JsonVal* cl_arr = item.get("bw_clips"); cl_arr && cl_arr->type == JsonVal::Array) {
                for (const auto& cl : cl_arr->arr) {
                    if (cl.type != JsonVal::Object) continue;
                    ClipOrigin co;
                    co.clip_name = cl.str("clip_name");
                    co.start_beat = cl.num("start_beat", 0.0);
                    co.length_beats = cl.num("length_beats", 0.0);
                    tk.bw_clips.push_back(std::move(co));
                }
            }

            // Parse sparse v3 blob_deltas[]
            if (const JsonVal* d_arr = item.get("blob_deltas"); d_arr && d_arr->type == JsonVal::Array) {
                for (const auto& bo : d_arr->arr) {
                    if (bo.type != JsonVal::Object) continue;
                    BlobDelta bd;
                    bd.blob_index = static_cast<int>(bo.num("blob_index", -1));
                    bd.start_frame = static_cast<int>(bo.num("start_frame", 0));
                    bd.end_frame = static_cast<int>(bo.num("end_frame", 0));
                    bd.orig_midi = static_cast<float>(bo.num("orig_midi", 60.0));
                    bd.pitch_offset_st = static_cast<float>(bo.num("pitch_offset_st", 0.0));
                    bd.pitch_snap_pct = static_cast<float>(bo.num("pitch_snap_pct", 0.0));
                    bd.drift_smooth_pct = static_cast<float>(bo.num("drift_smooth_pct", 0.0));
                    bd.vibrato_scale_pct = static_cast<float>(bo.num("vibrato_scale_pct", 100.0));
                    bd.vib_add_depth_c = static_cast<float>(bo.num("vib_add_depth_c", 0.0));
                    bd.vib_add_rate_hz = static_cast<float>(bo.num("vib_add_rate_hz", 5.4));
                    bd.vib_add_delay_ms = static_cast<float>(bo.num("vib_add_delay_ms", 120.0));
                    bd.formant_shift_st = static_cast<float>(bo.num("formant_shift_st", 0.0));
                    bd.gain_db = static_cast<float>(bo.num("gain_db", 0.0));
                    bd.time_start_offset_ms = static_cast<float>(bo.num("time_start_offset_ms", 0.0));
                    bd.time_end_offset_ms = static_cast<float>(bo.num("time_end_offset_ms", 0.0));
                    bd.transition_pct = static_cast<float>(bo.num("transition_pct", 35.0));
                    bd.custom_pitch_params = bo.boolean("custom_pitch_params", false);
                    bd.transient_snap_pct = std::clamp(static_cast<float>(bo.num("transient_snap_pct", 0.0)), 0.0f, 100.0f);
                    bd.custom_transient_snap = bo.boolean("custom_transient_snap", false);
                    tk.pending_blob_deltas.push_back(bd);
                }
            }

            if (lazy_audio) {
                tk.audio_loaded = false;
            } else {
                float saved_breath = tk.breath_gain_db;
                bool saved_tail = tk.match_guide_tail;
                VocalAuditMetrics saved_va = tk.vocal_audit;
                std::string resolved = resolve_take_wav_path(session, tk);
                std::vector<float> clip_audio;
                if (!resolved.empty() && load_audio_file_mono_48k(resolved, clip_audio)) {
                    if (tk.timeline_offset_samples > 0) {
                        tk.raw_audio.assign(static_cast<size_t>(tk.timeline_offset_samples), 0.0f);
                        tk.raw_audio.insert(tk.raw_audio.end(), clip_audio.begin(), clip_audio.end());
                    } else {
                        tk.raw_audio = std::move(clip_audio);
                    }
                    tk.source_wav_path = resolved;
                    analyze_take(tk, session.key_root_pc, session.scale_kind);
                    tk.breath_gain_db = saved_breath;
                    tk.match_guide_tail = saved_tail;
                    if (saved_va.valid) tk.vocal_audit = saved_va;
                    tk.audio_loaded = true;
                }
            }

            // Legacy v2 full blobs[] override if present
            if (const JsonVal* b_arr = item.get("blobs"); b_arr && b_arr->type == JsonVal::Array && !b_arr->arr.empty()) {
                tk.blobs.clear();
                tk.blobs.reserve(b_arr->arr.size());
                for (const auto& bo : b_arr->arr) {
                    if (bo.type != JsonVal::Object) continue;
                    PitchBlob pb;
                    pb.start_frame = static_cast<int>(bo.num("start_frame", 0));
                    pb.end_frame = static_cast<int>(bo.num("end_frame", 0));
                    pb.orig_midi = static_cast<float>(bo.num("orig_midi", 60.0));
                    pb.drift_cents = static_cast<float>(bo.num("drift_cents", 0.0));
                    pb.vib_rate_hz = static_cast<float>(bo.num("vib_rate_hz", 0.0));
                    pb.vib_depth_c = static_cast<float>(bo.num("vib_depth_c", 0.0));
                    pb.avg_rms_db = static_cast<float>(bo.num("avg_rms_db", -20.0));
                    pb.pitch_offset_st = static_cast<float>(bo.num("pitch_offset_st", 0.0));
                    pb.pitch_snap_pct = static_cast<float>(bo.num("pitch_snap_pct", 0.0));
                    pb.drift_smooth_pct = static_cast<float>(bo.num("drift_smooth_pct", 0.0));
                    pb.vibrato_scale_pct = static_cast<float>(bo.num("vibrato_scale_pct", 100.0));
                    pb.vib_add_depth_c = static_cast<float>(bo.num("vib_add_depth_c", 0.0));
                    pb.vib_add_rate_hz = static_cast<float>(bo.num("vib_add_rate_hz", 5.4));
                    pb.vib_add_delay_ms = static_cast<float>(bo.num("vib_add_delay_ms", 120.0));
                    pb.formant_shift_st = static_cast<float>(bo.num("formant_shift_st", 0.0));
                    pb.gain_db = static_cast<float>(bo.num("gain_db", 0.0));
                    pb.time_start_offset_ms = static_cast<float>(bo.num("time_start_offset_ms", 0.0));
                    pb.time_end_offset_ms = static_cast<float>(bo.num("time_end_offset_ms", 0.0));
                    pb.transition_pct = static_cast<float>(bo.num("transition_pct", 35.0));
                    tk.blobs.push_back(pb);
                }
            }

            // Apply sparse v3 blob_deltas onto analyzed (or synthetic fallback) blobs immediately if not lazy
            if (!lazy_audio && !tk.pending_blob_deltas.empty()) {
                apply_blob_deltas_to_take(tk, tk.pending_blob_deltas);
                tk.pending_blob_deltas.clear();
            }

            // Restore saved ChordBlobs
            if (const JsonVal* c_arr = item.get("chords"); c_arr && c_arr->type == JsonVal::Array && !c_arr->arr.empty()) {
                tk.chords.clear();
                tk.chords.reserve(c_arr->arr.size());
                for (const auto& co : c_arr->arr) {
                    if (co.type != JsonVal::Object) continue;
                    ChordBlob cb;
                    cb.start_frame = static_cast<int>(co.num("start_frame", 0));
                    cb.end_frame = static_cast<int>(co.num("end_frame", 0));
                    cb.root_pc = static_cast<int>(co.num("root_pc", 0));
                    cb.quality = static_cast<int>(co.num("quality", 0));
                    cb.confidence = static_cast<float>(co.num("confidence", 0.0));
                    cb.avg_rms_db = static_cast<float>(co.num("avg_rms_db", -20.0));
                    cb.strum_count = static_cast<int>(co.num("strum_count", 0));
                    cb.pitch_shift_st = static_cast<float>(co.num("pitch_shift_st", 0.0));
                    cb.gain_db = static_cast<float>(co.num("gain_db", 0.0));
                    if (const JsonVal* n_arr = co.get("notes"); n_arr && n_arr->type == JsonVal::Array) {
                        for (const auto& no : n_arr->arr) {
                            if (no.type != JsonVal::Object) continue;
                            ChordNote cn;
                            cn.orig_midi = static_cast<float>(no.num("orig_midi", 60.0));
                            cn.energy = static_cast<float>(no.num("energy", 1.0));
                            cn.pitch_offset_st = static_cast<float>(no.num("pitch_offset_st", 0.0));
                            cn.gain_db = static_cast<float>(no.num("gain_db", 0.0));
                            cn.muted = no.boolean("muted", false);
                            cb.notes.push_back(cn);
                        }
                    }
                    tk.chords.push_back(std::move(cb));
                }
            }

            // Restore saved WarpPins
            if (const JsonVal* p_arr = item.get("warp_pins"); p_arr && p_arr->type == JsonVal::Array && !p_arr->arr.empty()) {
                tk.warp_pins.clear();
                tk.warp_pins.reserve(p_arr->arr.size());
                for (const auto& po : p_arr->arr) {
                    if (po.type != JsonVal::Object) continue;
                    WarpPin wp;
                    wp.src_sample = static_cast<int64_t>(po.num("src_sample", 0));
                    wp.dst_sample = static_cast<int64_t>(po.num("dst_sample", 0));
                    wp.zone_kind = static_cast<uint8_t>(po.num("zone_kind", ZONE_CONSONANT));
                    wp.user_manual = po.boolean("user_manual", false);
                    tk.warp_pins.push_back(wp);
                }
            }

            tk.dirty_render = true;
            session.next_take_id = std::max(session.next_take_id, tk.id + 1);
            session.takes.push_back(std::move(tk));
        }
    }
    sync_transient_snap_context(session);

    if (!lazy_audio) {
        for (const auto& lc : session.comp_by_layer) {
            if (lc.comp_enabled && !lc.slices.empty()) render_layer_comp(session, lc.layer_id);
        }
        if (session.comp_enabled && !session.comp_slices.empty()) {
            render_master_comp(session);
        }
    }
    return !session.takes.empty() || !session.backing_path.empty() || !session.vocal_guide.variations.empty() ||
           (root.get("schema") != nullptr && root.str("schema").find("nova.align.session") != std::string::npos);
}

namespace {

std::string infer_project_dir_from_session_path(const std::string& path) {
    namespace fs = std::filesystem;
    fs::path p(path);
    fs::path cur = p.parent_path();
    for (int depth = 0; depth < 4 && !cur.empty(); ++depth) {
        if (cur.filename() == "recordings" && cur.has_parent_path()) {
            std::error_code ec;
            if (fs::is_directory(cur.parent_path(), ec)) return cur.parent_path().string();
        }
        cur = cur.parent_path();
    }
    return "";
}

} // namespace

bool save_session_json(Session& session, const std::string& path, std::string* err) {
    std::string inferred = infer_project_dir_from_session_path(path);
    migrate_vault_takes_to_project(session, inferred);
    std::ofstream ofs(path);
    if (!ofs) {
        if (err) *err = "Cannot open session file for write: " + path;
        return false;
    }
    std::string body = serialize_session_v3_json(session, false);
    ofs.write(body.data(), static_cast<std::streamsize>(body.size()));
    bool ok = ofs.good();
    if (ok) {
        export_user_phrasing_reference(session);
    }
    return ok;
}

bool save_session_json(const Session& session, const std::string& path, std::string* err) {
    Session copy = session;
    return save_session_json(copy, path, err);
}

bool load_session_json(Session& session, const std::string& path, std::string* err) {
    std::ifstream ifs(path);
    if (!ifs) {
        if (err) *err = "Cannot open session file: " + path;
        return false;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    session.session_file = path;
    return deserialize_session_json_str(session, ss.str(), false, err);
}

// ---------------------------------------------------------------------------
// English Syllabification, Auto-Healer & Sheet-Music Choir Teleprompter Helpers
// ---------------------------------------------------------------------------
namespace {

std::string syl_to_lower(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

std::string strip_edge_hyphens(const std::string& s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && (s[a] == '-' || s[a] == ' ' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1] == '-' || s[b - 1] == ' ' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
}

std::string strip_alpha_core(const std::string& s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && !std::isalpha(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && !std::isalpha(static_cast<unsigned char>(s[b - 1])) && s[b - 1] != '\'') --b;
    return s.substr(a, b - a);
}

bool is_vowel_at(const std::string& w, size_t i) {
    char c = w[i];
    if (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u') return true;
    if (c == 'y') {
        if (i == 0) return false;
        if (i + 1 < w.size()) {
            char nx = w[i + 1];
            if (nx == 'a' || nx == 'e' || nx == 'i' || nx == 'o' || nx == 'u') return false;
        }
        return true;
    }
    return false;
}

bool is_vowel_digraph(char a, char b) {
    if (a == b) return true;
    static const char* const DIG[] = {
        "ai", "au", "aw", "ay", "ea", "ee", "ei", "eu", "ew", "ey",
        "ie", "oa", "oe", "oi", "oo", "ou", "ow", "oy", "ue", "ui"
    };
    for (const char* d : DIG) {
        if (a == d[0] && b == d[1]) return true;
    }
    return false;
}

bool is_valid_onset_2(const std::string& s) {
    static const char* const ON2[] = {
        "bl", "br", "ch", "cl", "cr", "dr", "fl", "fr", "gh", "gl", "gr",
        "ph", "pl", "pr", "sc", "sh", "sk", "sl", "sm", "sn", "sp", "st",
        "sw", "th", "tr", "tw", "wh", "wr"
    };
    for (const char* o : ON2) {
        if (s == o) return true;
    }
    return false;
}

bool is_valid_onset_3(const std::string& s) {
    static const char* const ON3[] = {"scr", "shr", "spl", "spr", "str", "thr"};
    for (const char* o : ON3) {
        if (s == o) return true;
    }
    return false;
}

std::vector<std::pair<size_t, size_t>> find_vowel_nuclei(const std::string& w) {
    std::vector<std::pair<size_t, size_t>> spans;
    const size_t n = w.size();
    size_t i = 0;
    while (i < n) {
        if (!is_vowel_at(w, i)) { ++i; continue; }
        size_t s = i++;
        while (i < n && is_vowel_at(w, i)) {
            if (is_vowel_digraph(w[i - 1], w[i])) {
                ++i;
                if (i < n && is_vowel_at(w, i)) {
                    std::string tri = w.substr(s, i - s + 1);
                    if (tri == "eau" || tri == "iou" || tri == "uai" || tri == "uoi" || tri == "eye") {
                        ++i;
                    }
                }
                break;
            }
            break;
        }
        spans.push_back({s, i});
    }
    // Suppress silent trailing -e (unless consonant + -le, e.g. lit-tle, sim-ple)
    if (spans.size() >= 2 && w.size() >= 3 && w.back() == 'e' &&
        spans.back().first == w.size() - 1 && spans.back().second == w.size()) {
        bool syllabic_le = (w[w.size() - 2] == 'l' && !is_vowel_at(w, w.size() - 3) && w[w.size() - 3] != 'l');
        if (!syllabic_le) spans.pop_back();
    }
    // Suppress silent trailing -es (unless sibilant -ches/-shes/-sses/-xes/-zes/-ges/-ces)
    if (spans.size() >= 2 && w.size() >= 4 && w.compare(w.size() - 2, 2, "es") == 0 &&
        spans.back().first == w.size() - 2 && spans.back().second == w.size() - 1) {
        std::string tail3 = w.substr(w.size() - 3);
        std::string tail4 = (w.size() >= 4) ? w.substr(w.size() - 4) : "";
        bool sibilant = (tail4 == "ches" || tail4 == "shes" || tail4 == "sses" ||
                         tail3 == "xes" || tail3 == "zes" || tail3 == "ges" || tail3 == "ces");
        if (!sibilant) spans.pop_back();
    }
    // Suppress silent trailing -ed when not after t or d
    if (spans.size() >= 2 && w.size() >= 4 && w.compare(w.size() - 2, 2, "ed") == 0 &&
        spans.back().first == w.size() - 2 && spans.back().second == w.size() - 1 &&
        w[w.size() - 3] != 't' && w[w.size() - 3] != 'd') {
        spans.pop_back();
    }
    return spans;
}

std::vector<std::string> apply_case_slices(const std::string& orig, const std::vector<std::string>& chunks) {
    std::vector<std::string> out;
    size_t pos = 0;
    for (size_t i = 0; i < chunks.size(); ++i) {
        size_t end = (i + 1 == chunks.size()) ? orig.size() : std::min(orig.size(), pos + chunks[i].size());
        if (end > pos) out.push_back(orig.substr(pos, end - pos));
        pos = end;
    }
    if (out.empty() && !orig.empty()) out.push_back(orig);
    return out;
}

} // namespace

bool is_single_syllable_english_word(const std::string& word) {
    std::string core = syl_to_lower(strip_alpha_core(strip_edge_hyphens(word)));
    if (core.empty() || core.size() <= 3) {
        // Guard tiny 2-syllable words like "ago", "icy", "any"
        if (core == "ago" || core == "icy" || core == "any" || core == "aha" || core == "uhh") return false;
        return true;
    }
    // Strip possessive 's
    if (core.size() > 2 && core.compare(core.size() - 2, 2, "'s") == 0) {
        core.resize(core.size() - 2);
    }
    static const std::unordered_set<std::string> SINGLE_GUARD = {
        "grey", "gray", "break", "breaks", "breathe", "breathes", "through", "though",
        "thought", "thoughts", "straight", "light", "lights", "night", "nights", "bright",
        "weight", "height", "heart", "hearts", "beat", "beats", "pulse", "voice", "eyes",
        "fire", "choir", "hour", "our", "your", "their", "they", "there", "where", "here",
        "were", "stay", "stays", "play", "plays", "day", "days", "way", "ways", "say",
        "says", "pray", "sway", "blue", "true", "flame", "flames", "frame", "stone",
        "bone", "tone", "shine", "line", "mine", "fine", "time", "rhyme", "climb", "dream",
        "dreams", "scream", "screams", "stream", "clean", "green", "screen", "scene",
        "street", "streets", "sweet", "clear", "near", "fear", "tear", "hear", "year",
        "earth", "breath", "death", "ghost", "coast", "close", "rose", "chose", "those",
        "whose", "lose", "move", "prove", "love", "sense", "tense", "dense", "verse",
        "force", "course", "source", "noise", "choice", "edge", "bridge", "change",
        "strange", "wave", "waves", "save", "brave", "grave", "chase", "space", "grace",
        "trace", "place", "face", "haze", "gaze", "blaze", "fade", "shade", "blade",
        "wait", "fate", "late", "gate", "hate", "state", "faith", "mouth", "south", "youth",
        "truth", "smooth", "blood", "flood", "could", "would", "should", "might", "fight",
        "flight", "sight", "tight", "right", "white", "write", "strike", "smile", "while",
        "wild", "blind", "mind", "find", "sound", "ground", "round", "crowd", "cloud",
        "loud", "proud", "shout", "doubt", "count", "bounce", "town", "down", "drown",
        "crown", "grown", "thrown", "known", "shown", "glow", "slow", "flow", "show",
        "know", "snow", "grow", "throw", "blow", "dawn", "drawn", "warm", "storm", "dark",
        "spark", "sharp", "start", "guard", "scar", "star", "world", "burn", "turn",
        "learn", "nerve", "surge", "burst", "first", "worst", "hurt", "short", "torn",
        "born", "worn", "sworn", "shore", "score", "floor", "door", "pour", "four", "roar",
        "can't", "don't", "won't", "ain't", "i'm", "i've", "i'll", "you're", "we're", "they're"
    };
    if (SINGLE_GUARD.count(core) > 0) return true;
    auto nuclei = find_vowel_nuclei(core);
    return nuclei.size() <= 1;
}

std::vector<std::string> split_english_word_syllables(const std::string& word, int target_count) {
    std::string clean = strip_edge_hyphens(word);
    if (clean.empty()) return {};
    if (is_single_syllable_english_word(clean)) {
        return {clean};
    }

    // Respect explicit internal hyphens (e.g. "mid-night" -> "mid", "night")
    if (clean.find('-') != std::string::npos) {
        std::vector<std::string> out;
        size_t pos = 0;
        while (pos < clean.size()) {
            size_t dash = clean.find('-', pos);
            std::string part = (dash == std::string::npos) ? clean.substr(pos) : clean.substr(pos, dash - pos);
            if (!part.empty()) {
                auto sub = split_english_word_syllables(part, 0);
                out.insert(out.end(), sub.begin(), sub.end());
            }
            if (dash == std::string::npos) break;
            pos = dash + 1;
        }
        if (!out.empty()) return out;
    }

    // Separate leading/trailing punctuation so we preserve exact spelling
    size_t lead = 0;
    while (lead < clean.size() && !std::isalpha(static_cast<unsigned char>(clean[lead]))) ++lead;
    size_t trail = clean.size();
    while (trail > lead && !std::isalpha(static_cast<unsigned char>(clean[trail - 1])) && clean[trail - 1] != '\'') --trail;
    std::string pfx = clean.substr(0, lead);
    std::string orig = clean.substr(lead, trail - lead);
    std::string sfx = clean.substr(trail);
    std::string low = syl_to_lower(orig);

    auto attach_edges = [&](std::vector<std::string> ch) {
        if (ch.empty()) ch.push_back(clean);
        else {
            ch.front() = pfx + ch.front();
            ch.back() = ch.back() + sfx;
        }
        return ch;
    };

    // High-accuracy dictionary for common compound & tricky lyric words
    static const std::unordered_map<std::string, std::vector<std::string>> OVERRIDES = {
        {"heartbeat",   {"heart", "beat"}},
        {"heartbeats",  {"heart", "beats"}},
        {"heartbreak",  {"heart", "break"}},
        {"heartache",   {"heart", "ache"}},
        {"concrete",    {"con", "crete"}},
        {"shaking",     {"shak", "ing"}},
        {"midnight",    {"mid", "night"}},
        {"skyline",     {"sky", "line"}},
        {"sunlight",    {"sun", "light"}},
        {"moonlight",   {"moon", "light"}},
        {"starlight",   {"star", "light"}},
        {"daylight",    {"day", "light"}},
        {"headlight",   {"head", "light"}},
        {"headlights",  {"head", "lights"}},
        {"spotlight",   {"spot", "light"}},
        {"streetlight", {"street", "light"}},
        {"twilight",    {"twi", "light"}},
        {"raindrop",    {"rain", "drop"}},
        {"raindrops",   {"rain", "drops"}},
        {"flashback",   {"flash", "back"}},
        {"outside",     {"out", "side"}},
        {"inside",      {"in", "side"}},
        {"without",     {"with", "out"}},
        {"tonight",     {"to", "night"}},
        {"today",       {"to", "day"}},
        {"forever",     {"for", "ev", "er"}},
        {"every",       {"ev", "ery"}},
        {"everything",  {"ev", "ery", "thing"}},
        {"everyone",    {"ev", "ery", "one"}},
        {"something",   {"some", "thing"}},
        {"someone",     {"some", "one"}},
        {"somewhere",   {"some", "where"}},
        {"nothing",     {"no", "thing"}},
        {"nowhere",     {"no", "where"}},
        {"backbeat",    {"back", "beat"}},
        {"downbeat",    {"down", "beat"}},
        {"breakdown",   {"break", "down"}},
        {"blackout",    {"black", "out"}},
        {"burnout",     {"burn", "out"}},
        {"countdown",   {"count", "down"}},
        {"afterglow",   {"af", "ter", "glow"}},
        {"overdrive",   {"o", "ver", "drive"}},
        {"underground", {"un", "der", "ground"}},
        {"undertow",    {"un", "der", "tow"}},
        {"highway",     {"high", "way"}},
        {"sidewalk",    {"side", "walk"}},
        {"lifeline",    {"life", "line"}},
        {"wildfire",    {"wild", "fire"}},
        {"daydream",    {"day", "dream"}},
        {"nightmare",   {"night", "mare"}},
        {"footsteps",   {"foot", "steps"}},
        {"neon",        {"ne", "on"}},
        {"away",        {"a", "way"}},
        {"pulling",     {"pull", "ing"}},
        {"holding",     {"hold", "ing"}},
        {"turning",     {"turn", "ing"}},
        {"burning",     {"burn", "ing"}},
        {"falling",     {"fall", "ing"}},
        {"running",     {"run", "ning"}},
        {"breathing",   {"breath", "ing"}},
        {"breaking",    {"break", "ing"}},
        {"morning",     {"morn", "ing"}},
        {"static",      {"stat", "ic"}},
        {"steady",      {"stead", "y"}},
        {"silver",      {"sil", "ver"}},
        {"shadow",      {"shad", "ow"}},
        {"shadows",     {"shad", "ows"}},
        {"heaven",      {"heav", "en"}},
        {"people",      {"peo", "ple"}},
        {"little",      {"lit", "tle"}},
        {"rhythm",      {"rhy", "thm"}},
        {"different",   {"dif", "fer", "ent"}},
        {"evening",     {"eve", "ning"}},
        {"gonna",       {"gon", "na"}},
        {"wanna",       {"wan", "na"}},
        {"gotta",       {"got", "ta"}},
    };
    if (auto it = OVERRIDES.find(low); it != OVERRIDES.end()) {
        auto chunks = apply_case_slices(orig, it->second);
        if (target_count <= 0 || static_cast<int>(chunks.size()) == target_count) {
            return attach_edges(std::move(chunks));
        }
    }

    // Productive suffix rules: -ing, -tion/-sion/-cion
    if (low.size() > 4 && low.compare(low.size() - 3, 3, "ing") == 0) {
        std::string stem_low = low.substr(0, low.size() - 3);
        if (!find_vowel_nuclei(stem_low).empty()) {
            // Double consonant before -ing (e.g. run-ning, sit-ting)
            size_t cut = orig.size() - 3;
            if (stem_low.size() >= 2 && stem_low[stem_low.size() - 1] == stem_low[stem_low.size() - 2] &&
                !is_vowel_at(stem_low, stem_low.size() - 1) && stem_low.back() != 'l' && stem_low.back() != 's') {
                cut = orig.size() - 4;
            }
            auto head = split_english_word_syllables(orig.substr(0, cut), 0);
            head.push_back(orig.substr(cut));
            if (target_count <= 0 || static_cast<int>(head.size()) == target_count) {
                return attach_edges(std::move(head));
            }
        }
    }

    auto nuclei = find_vowel_nuclei(low);
    if (nuclei.size() <= 1) {
        return attach_edges({orig});
    }

    // Place cuts between vowel nuclei using English maximal valid onset rules
    std::vector<size_t> cuts;
    for (size_t k = 0; k + 1 < nuclei.size(); ++k) {
        size_t left_end = nuclei[k].second;
        size_t right_start = nuclei[k + 1].first;
        size_t gap = (right_start > left_end) ? (right_start - left_end) : 0;
        if (gap == 0) {
            cuts.push_back(right_start);
        } else if (gap == 1) {
            // V-CV: keep single consonant with following vowel onset (unless -le or -er/-ing handled above)
            cuts.push_back(left_end);
        } else if (gap == 2) {
            std::string cl = low.substr(left_end, 2);
            if (cl == "ch" || cl == "sh" || cl == "th" || cl == "ph" || cl == "wh") {
                cuts.push_back(left_end);
            } else if (cl[1] == 'l' && right_start == low.size() - 1 && low.back() == 'e') {
                cuts.push_back(left_end);
            } else {
                // Keep first consonant as coda on left syllable (e.g. mid-night, con-tact, un-der)
                cuts.push_back(left_end + 1);
            }
        } else {
            // 3+ intervening consonants: keep ONLY the longest valid English onset on the right
            // while ensuring at least 1 coda consonant remains on the left!
            // Example: "Heart-beat" (rtb -> "b"), "con-crete" (ncr -> "cr"), "in-struct" (nstr -> "str")
            size_t onset_len = 1;
            if (gap >= 4 && is_valid_onset_3(low.substr(right_start - 3, 3))) {
                onset_len = 3;
            } else if (gap >= 3 && is_valid_onset_2(low.substr(right_start - 2, 2))) {
                onset_len = 2;
            }
            cuts.push_back(right_start - onset_len);
        }
    }

    std::vector<std::string> chunks;
    size_t prev = 0;
    for (size_t c : cuts) {
        if (c > prev && c < orig.size()) {
            chunks.push_back(orig.substr(prev, c - prev));
            prev = c;
        }
    }
    if (prev < orig.size()) chunks.push_back(orig.substr(prev));
    if (chunks.empty()) chunks.push_back(orig);

    // If caller requested a specific count > 1 and we produced more, merge shortest adjacent pair
    while (target_count > 1 && static_cast<int>(chunks.size()) > target_count) {
        size_t best_i = 0;
        size_t best_len = 999999;
        for (size_t i = 0; i + 1 < chunks.size(); ++i) {
            size_t cl = chunks[i].size() + chunks[i + 1].size();
            if (cl < best_len) { best_len = cl; best_i = i; }
        }
        chunks[best_i] += chunks[best_i + 1];
        chunks.erase(chunks.begin() + static_cast<std::ptrdiff_t>(best_i + 1));
    }
    return attach_edges(std::move(chunks));
}

namespace {
bool is_midi_note_token(const std::string& raw) {
    std::string w = strip_edge_hyphens(raw);
    size_t s = w.find_first_not_of(" \t\r\n");
    if (s == std::string::npos) return false;
    size_t e = w.find_last_not_of(" \t\r\n");
    w = w.substr(s, e - s + 1);
    if (w.size() < 2 || w.size() > 3) return false;
    char p = w[0];
    if (!((p >= 'A' && p <= 'G') || (p >= 'a' && p <= 'g'))) return false;
    size_t idx = 1;
    if (w.size() == 3) {
        if (w[1] != '#' && w[1] != 'b') return false;
        idx = 2;
    }
    return (w[idx] >= '0' && w[idx] <= '9');
}
} // namespace

void normalize_vocal_phrase_syllables(VocalPhrase& phrase) {
    if (phrase.syllables.empty()) return;

    // Step 1: Detect if all word_idx are 0 while lyric_display has multiple words -> recover word_idx!
    bool all_zero_widx = (phrase.syllables.size() > 1);
    for (const auto& s : phrase.syllables) {
        if (s.word_idx != 0) { all_zero_widx = false; break; }
    }
    if (all_zero_widx && !phrase.lyric_display.empty()) {
        std::vector<std::string> disp_words;
        std::istringstream iss(phrase.lyric_display);
        std::string w;
        while (iss >> w) disp_words.push_back(syl_to_lower(strip_alpha_core(w)));
        if (disp_words.size() > 1) {
            size_t wi = 0;
            std::string acc;
            for (size_t i = 0; i < phrase.syllables.size(); ++i) {
                std::string tok = syl_to_lower(strip_alpha_core(strip_edge_hyphens(phrase.syllables[i].text)));
                phrase.syllables[i].word_idx = static_cast<int>(wi);
                acc += tok;
                if (wi < disp_words.size() && (acc == disp_words[wi] || acc.size() >= disp_words[wi].size())) {
                    ++wi;
                    acc.clear();
                }
            }
        }
    }

    // Step 2: Group consecutive syllables belonging to the same word (matching word_idx or continuation hyphen)
    std::vector<VocalSyllable> healed;
    healed.reserve(phrase.syllables.size());
    int next_word_idx = 0;
    size_t i = 0;
    while (i < phrase.syllables.size()) {
        size_t j = i + 1;
        auto is_stutter_pair_fn = [](const VocalSyllable& a, const VocalSyllable& b) -> bool {
            // Pitch-named hum tokens (e.g. "F3", "G3", "A#3") are ALWAYS standalone space-separated notes!
            if (is_midi_note_token(a.text) || is_midi_note_token(b.text)) return false;
            if (a.is_stutter_hit || b.is_stutter_hit) return true;
            if (!a.phonetic_slice.empty() || !b.phonetic_slice.empty()) return true;
            std::string ac = syl_to_lower(strip_edge_hyphens(a.text));
            std::string bc = syl_to_lower(strip_edge_hyphens(b.text));
            if (ac.empty() || bc.empty()) return false;
            const bool a_has_hyph = (a.text.size() >= 2 && a.text.back() == '-');
            const bool b_has_hyph = (b.text.size() >= 2 && b.text.front() == '-');
            if (ac == bc && ac.size() <= 3 && (a_has_hyph || b_has_hyph)) return true;
            if (a_has_hyph && ac.size() <= 2 &&
                bc.size() > ac.size() && bc.rfind(ac, 0) == 0) {
                return true;
            }
            return false;
        };
        while (j < phrase.syllables.size()) {
            const auto& prev = phrase.syllables[j - 1];
            const auto& cur = phrase.syllables[j];
            if (is_midi_note_token(prev.text) || is_midi_note_token(cur.text)) {
                break;
            }
            bool same_w = (cur.word_idx == prev.word_idx && (prev.word_idx > 0 || !all_zero_widx));
            // Only join on explicit hyphenated syllables (size > 1), never treating standalone melisma "-" as a joiner to the NEXT word!
            bool prev_hyph = (prev.text.size() > 1 && prev.text.back() == '-');
            bool cur_hyph = (cur.text.size() > 1 && cur.text.front() == '-');
            bool cur_melisma = (cur.text == "-" || cur.is_melisma);
            bool stutter_pair = is_stutter_pair_fn(prev, cur);
            if (stutter_pair || same_w || prev_hyph || cur_hyph || cur_melisma) {
                ++j;
            } else {
                break;
            }
        }

        const size_t group_n = j - i;
        if (group_n == 1) {
            VocalSyllable sy = phrase.syllables[i];
            if (is_midi_note_token(sy.text)) {
                sy.text = strip_edge_hyphens(sy.text);
                if (!sy.display_text.empty()) sy.display_text = strip_edge_hyphens(sy.display_text);
                sy.is_stutter_hit = false;
            } else if (sy.text != "-" && !sy.is_stutter_hit) {
                sy.text = strip_edge_hyphens(sy.text);
            }
            sy.word_idx = next_word_idx;
            sy.syl_idx = 0;
            healed.push_back(std::move(sy));
            ++next_word_idx;
            i = j;
            continue;
        }

        bool has_melisma = false;
        bool has_stutter = false;
        std::string joined;
        for (size_t k = i; k < j; ++k) {
            const auto& s = phrase.syllables[k];
            if (s.is_stutter_hit) has_stutter = true;
            if (s.text == "-" || s.is_melisma) {
                has_melisma = true;
            } else {
                joined += strip_edge_hyphens(s.text);
            }
        }
        if (!has_stutter) {
            for (size_t k = i; k + 1 < j; ++k) {
                if (is_stutter_pair_fn(phrase.syllables[k], phrase.syllables[k + 1])) {
                    has_stutter = true;
                    break;
                }
            }
        }

        // Preserve explicit melisma "-" continuations AND stutter throws ("st-st-stay", "b-b-burn") as distinct notes!
        if (has_melisma || has_stutter) {
            for (size_t k = 0; k < group_n; ++k) {
                VocalSyllable sy = phrase.syllables[i + k];
                if (sy.text != "-" && !has_stutter) sy.text = strip_edge_hyphens(sy.text);
                sy.word_idx = next_word_idx;
                sy.syl_idx = static_cast<int>(k);
                healed.push_back(std::move(sy));
            }
            ++next_word_idx;
            i = j;
            continue;
        }

        // Auto-heal accidentally split 1-syllable words (e.g. "gr"+"ey" -> "grey")!
        if (is_single_syllable_english_word(joined)) {
            VocalSyllable merged = phrase.syllables[i];
            const VocalSyllable& last = phrase.syllables[j - 1];
            double end_b = last.p_center_beat + std::max(0.08, last.duration_beats);
            merged.text = joined;
            merged.word_idx = next_word_idx;
            merged.syl_idx = 0;
            merged.duration_beats = std::max(merged.duration_beats, end_b - merged.p_center_beat);
            merged.breath_after_beats = last.breath_after_beats;
            double best_dur = merged.duration_beats;
            for (size_t k = i; k < j; ++k) {
                if (phrase.syllables[k].vibrato_target) merged.vibrato_target = true;
                if (phrase.syllables[k].stress == 1) merged.stress = 1;
                if (phrase.syllables[k].duration_beats > best_dur && phrase.syllables[k].midi_pitch > 12.0f) {
                    best_dur = phrase.syllables[k].duration_beats;
                    merged.midi_pitch = phrase.syllables[k].midi_pitch;
                }
                if (merged.vowel_mod_hint.empty() && !phrase.syllables[k].vowel_mod_hint.empty()) {
                    merged.vowel_mod_hint = phrase.syllables[k].vowel_mod_hint;
                }
            }
            healed.push_back(std::move(merged));
            ++next_word_idx;
            i = j;
            continue;
        }

        // Auto-heal broken multi-syllable splits (e.g. "Hear"+"tbeat" -> "Heart"+"beat", "sha"+"king" -> "shak"+"ing")
        auto clean_chunks = split_english_word_syllables(joined, static_cast<int>(group_n));
        if (clean_chunks.size() == group_n) {
            for (size_t k = 0; k < group_n; ++k) {
                VocalSyllable sy = phrase.syllables[i + k];
                sy.text = clean_chunks[k];
                sy.word_idx = next_word_idx;
                sy.syl_idx = static_cast<int>(k);
                healed.push_back(std::move(sy));
            }
        } else {
            for (size_t k = 0; k < group_n; ++k) {
                VocalSyllable sy = phrase.syllables[i + k];
                sy.text = strip_edge_hyphens(sy.text);
                sy.word_idx = next_word_idx;
                sy.syl_idx = static_cast<int>(k);
                healed.push_back(std::move(sy));
            }
        }
        ++next_word_idx;
        i = j;
    }

    phrase.syllables = std::move(healed);

    // Ensure lyric_display has cleanly assembled intact words when empty (and auto-heal legacy glued pitch labels!)
    bool all_pitch_notes = !phrase.syllables.empty();
    for (const auto& s : phrase.syllables) {
        if (!is_midi_note_token(s.text)) { all_pitch_notes = false; break; }
    }
    if ((phrase.lyric_display.empty() || all_pitch_notes) && !phrase.syllables.empty()) {
        auto words = assemble_choir_phrase_words(phrase);
        std::string disp;
        for (size_t wi = 0; wi < words.size(); ++wi) {
            if (wi > 0) disp.push_back(' ');
            disp += words[wi].display_word;
        }
        phrase.lyric_display = std::move(disp);
    }
}

void normalize_vocal_guide_syllables(VocalGuide& guide) {
    for (auto& var : guide.variations) {
        for (auto& layer : var.layers) {
            for (auto& ph : layer.phrases) {
                normalize_vocal_phrase_syllables(ph);
            }
        }
    }
}

std::vector<ChoirWordSpan> assemble_choir_phrase_words(const VocalPhrase& phrase) {
    std::vector<ChoirWordSpan> out;
    if (phrase.syllables.empty()) return out;

    size_t i = 0;
    while (i < phrase.syllables.size()) {
        size_t j = i + 1;
        while (j < phrase.syllables.size()) {
            const auto& prev = phrase.syllables[j - 1];
            const auto& cur = phrase.syllables[j];
            // Never glue pitch-named hum tokens ("F3" + "F3") into "F3F3" in the teleprompter!
            if (is_midi_note_token(prev.text) || is_midi_note_token(cur.text)) {
                break;
            }
            bool same_w = (cur.word_idx == prev.word_idx);
            bool prev_hyph = (prev.text.size() > 1 && prev.text.back() == '-');
            bool cur_hyph = (cur.text.size() > 1 && cur.text.front() == '-');
            bool cur_melisma = (cur.text == "-");
            if (same_w || prev_hyph || cur_hyph || cur_melisma) {
                ++j;
            } else {
                break;
            }
        }
        ChoirWordSpan w;
        for (size_t k = i; k < j; ++k) {
            const auto& cur = phrase.syllables[k];
            const bool is_mel = (cur.text == "-");
            std::string seg = is_mel ? "" : strip_edge_hyphens(cur.text);
            bool is_stut = cur.is_stutter_hit;
            if (!is_stut && !is_mel && k + 1 < j && cur.text.size() >= 2 && cur.text.back() == '-') {
                std::string next_clean = syl_to_lower(strip_edge_hyphens(phrase.syllables[k + 1].text));
                std::string seg_low = syl_to_lower(seg);
                if (!seg_low.empty() && seg_low.size() <= 3 && !next_clean.empty() &&
                    (next_clean == seg_low || (next_clean.size() > seg_low.size() && next_clean.rfind(seg_low, 0) == 0))) {
                    is_stut = true;
                }
            }
            if (is_stut && k + 1 < j && !seg.empty()) {
                seg += "- ";
            }
            size_t off = w.display_word.size();
            w.display_word += seg;
            w.syl_indices.push_back(static_cast<int>(k));
            w.char_ranges.push_back({off, seg.size()});
        }
        out.push_back(std::move(w));
        i = j;
    }
    return out;
}

std::string format_pitch_pill_syllable(const VocalPhrase& phrase, size_t syl_idx) {
    if (syl_idx >= phrase.syllables.size()) return "";
    const auto& cur = phrase.syllables[syl_idx];
    // Cycle 3: always prefer clean orthographic display_text (never expose raw ARPAbet phonetic_slice!)
    if (!cur.display_text.empty()) {
        return is_midi_note_token(cur.display_text) ? strip_edge_hyphens(cur.display_text) : cur.display_text;
    }
    const int widx = cur.word_idx;
    if (cur.text == "-") return "";
    if (is_midi_note_token(cur.text)) return strip_edge_hyphens(cur.text);
    if (cur.is_stutter_hit) return cur.text;
    std::string clean = strip_edge_hyphens(cur.text);
    if (clean.empty()) return "";

    size_t first = syl_idx;
    size_t last = syl_idx;
    size_t scan = syl_idx;
    while (scan > 0 && phrase.syllables[scan - 1].word_idx == widx) {
        --scan;
        if (phrase.syllables[scan].text != "-" && !strip_edge_hyphens(phrase.syllables[scan].text).empty()) {
            first = scan;
        }
    }
    scan = syl_idx;
    while (scan + 1 < phrase.syllables.size() && phrase.syllables[scan + 1].word_idx == widx) {
        ++scan;
        if (phrase.syllables[scan].text != "-" && !strip_edge_hyphens(phrase.syllables[scan].text).empty()) {
            last = scan;
        }
    }

    if (first == last) return clean; // Single-syllable word (even with melisma "-" continuations): no hyphens!
    if (syl_idx == first) return clean + "-";
    if (syl_idx == last) return "-" + clean;
    return "-" + clean + "-";
}

ChoirPhraseSelection select_choir_teleprompter_phrases(const VocalLayer& layer, double now_beat) {
    ChoirPhraseSelection sel;
    if (layer.phrases.empty()) return sel;

    struct PhraseSpan {
        int idx;
        double start_beat;
        double end_beat;
    };
    std::vector<PhraseSpan> spans;
    spans.reserve(layer.phrases.size());
    for (size_t i = 0; i < layer.phrases.size(); ++i) {
        const auto& ph = layer.phrases[i];
        double sb = static_cast<double>((ph.bar - 1) * 4);
        double eb = sb + std::max(0.25, ph.bars) * 4.0;
        if (!ph.syllables.empty()) {
            double s_min = ph.syllables.front().p_center_beat;
            double e_max = s_min + std::max(0.08, ph.syllables.front().duration_beats);
            for (const auto& sy : ph.syllables) {
                s_min = std::min(s_min, sy.p_center_beat);
                e_max = std::max(e_max, sy.p_center_beat + std::max(0.08, sy.duration_beats));
            }
            sb = s_min;
            eb = e_max;
        }
        spans.push_back({static_cast<int>(i), sb, eb});
    }
    std::stable_sort(spans.begin(), spans.end(), [](const PhraseSpan& a, const PhraseSpan& b) {
        return a.start_beat < b.start_beat;
    });

    // Immediate Early Phrase Promotion: pick the FIRST phrase whose final syllable has not yet ended.
    // The exact instant playhead passes phrase[i].end_beat, phrase[i+1] jumps into the main line
    // and phrase[i+2] moves into NEXT with zero delay!
    size_t chosen = spans.size() - 1;
    bool found = false;
    for (size_t k = 0; k < spans.size(); ++k) {
        if (now_beat < spans[k].end_beat) {
            chosen = k;
            found = true;
            break;
        }
    }

    const auto& cur = spans[chosen];
    sel.current_idx = cur.idx;
    sel.current_start_beat = cur.start_beat;
    sel.current_end_beat = cur.end_beat;
    if (chosen + 1 < spans.size()) {
        sel.next_idx = spans[chosen + 1].idx;
    }

    if (found && now_beat < cur.start_beat) {
        sel.in_breath_leadin = true;
        sel.beats_until_start = cur.start_beat - now_beat;
        if (chosen > 0) {
            sel.leadin_window_beats = std::max(0.25, cur.start_beat - spans[chosen - 1].end_beat);
        } else {
            sel.leadin_window_beats = std::max(1.0, cur.start_beat);
        }
    }
    return sel;
}

std::vector<SheetLyricLabelPlacement> layout_sheet_music_lyric_labels(
    const std::vector<SheetLyricLabelInput>& inputs,
    float canvas_x0,
    float canvas_x1,
    float canvas_y0,
    float canvas_y1,
    float tier_step_y,
    float h_pad,
    float min_gap_x)
{
    std::vector<SheetLyricLabelPlacement> placed;
    if (inputs.empty()) return placed;
    placed.reserve(inputs.size());

    std::vector<size_t> order(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (std::fabs(inputs[a].note_x0 - inputs[b].note_x0) > 0.5f) {
            return inputs[a].note_x0 < inputs[b].note_x0;
        }
        return inputs[a].note_bottom_y < inputs[b].note_bottom_y;
    });

    const float pad_h = std::max(2.0f, h_pad);
    const float gap_x = std::max(1.0f, min_gap_x);
    const float top_safe = canvas_y0 + 22.0f; // Keep clear of top bar labels & ceiling legend
    const float bot_safe = canvas_y1 - 2.0f;

    auto overlaps_placed = [&](float x0, float y0, float x1, float y1) -> bool {
        for (const auto& p : placed) {
            if (x0 < p.pill_x + p.pill_w + gap_x && x1 + gap_x > p.pill_x &&
                y0 < p.pill_y + p.pill_h + 0.5f  && y1 + 0.5f > p.pill_y) {
                return true;
            }
        }
        return false;
    };

    auto overlaps_other_note = [&](size_t self_idx, float x0, float y0, float x1, float y1) -> bool {
        for (size_t j = 0; j < inputs.size(); ++j) {
            if (j == self_idx) continue;
            const auto& o = inputs[j];
            if (x0 < o.note_x1 + 1.0f && x1 > o.note_x0 - 1.0f &&
                y0 < o.note_bottom_y + 1.0f && y1 > o.note_top_y - 1.0f) {
                return true;
            }
        }
        return false;
    };

    for (size_t idx : order) {
        const auto& in = inputs[idx];
        if (in.text.empty()) continue;

        const float note_w = std::max(1.0f, in.note_x1 - in.note_x0);
        const float note_cx = 0.5f * (in.note_x0 + in.note_x1);
        const float pill_w = std::max(14.0f, in.text_w + pad_h * 2.0f);
        const float pill_h = std::max(15.0f, in.text_h + 2.0f);
        const float eff_step = std::max(tier_step_y, pill_h + 1.0f);

        float pill_x = (note_w >= pill_w) ? (in.note_x0 + 2.0f) : (note_cx - pill_w * 0.5f);
        if (note_cx >= canvas_x0 && note_cx <= canvas_x1 && (canvas_x1 - canvas_x0) > pill_w + 4.0f) {
            pill_x = std::clamp(pill_x, canvas_x0 + 2.0f, canvas_x1 - pill_w - 2.0f);
        }

        const float base_y = in.note_bottom_y + 3.0f;
        float best_y = base_y;
        int best_tier = 0;
        bool best_above = false;
        bool picked = false;

        // Pass 1: Preferred below-note tiers (0..3) avoiding BOTH placed labels AND other note capsules
        for (int t = 0; t <= 3; ++t) {
            float cy = base_y + static_cast<float>(t) * eff_step;
            if (cy + pill_h > bot_safe) break;
            if (cy < top_safe) continue;
            if (!overlaps_placed(pill_x, cy, pill_x + pill_w, cy + pill_h) &&
                !overlaps_other_note(idx, pill_x, cy, pill_x + pill_w, cy + pill_h)) {
                best_y = cy;
                best_tier = t;
                best_above = false;
                picked = true;
                break;
            }
        }

        // Pass 2: Below-note tiers (0..12) guaranteeing ZERO label-label overlap
        if (!picked) {
            for (int t = 0; t <= 12; ++t) {
                float cy = base_y + static_cast<float>(t) * eff_step;
                if (cy + pill_h > bot_safe) break;
                if (cy < top_safe) continue;
                if (!overlaps_placed(pill_x, cy, pill_x + pill_w, cy + pill_h)) {
                    best_y = cy;
                    best_tier = t;
                    best_above = false;
                    picked = true;
                    break;
                }
            }
        }

        // Pass 3: Fallback above-note tiers when note sits near canvas bottom edge
        // Avoid BOTH placed labels AND other note capsules first so lyrics never jump randomly over neighbor notes.
        if (!picked) {
            for (int k = 0; k <= 3; ++k) {
                float cy = in.note_top_y - 3.0f - pill_h - static_cast<float>(k) * eff_step;
                if (cy < top_safe) break;
                if (cy + pill_h > bot_safe) continue;
                if (!overlaps_placed(pill_x, cy, pill_x + pill_w, cy + pill_h) &&
                    !overlaps_other_note(idx, pill_x, cy, pill_x + pill_w, cy + pill_h)) {
                    best_y = cy;
                    best_tier = k + 1;
                    best_above = true;
                    picked = true;
                    break;
                }
            }
        }
        if (!picked) {
            for (int k = 0; k <= 6; ++k) {
                float cy = in.note_top_y - 3.0f - pill_h - static_cast<float>(k) * eff_step;
                if (cy < top_safe) break;
                if (cy + pill_h > bot_safe) continue;
                if (!overlaps_placed(pill_x, cy, pill_x + pill_w, cy + pill_h)) {
                    best_y = cy;
                    best_tier = k + 1;
                    best_above = true;
                    picked = true;
                    break;
                }
            }
        }

        // Pass 4: Last-resort non-overlapping scan across canvas height (prefer avoiding notes first, nearest to note)
        if (!picked) {
            float best_dist = 1e9f;
            for (int avoid_notes = 1; avoid_notes >= 0 && !picked; --avoid_notes) {
                for (float cy = top_safe; cy + pill_h <= bot_safe; cy += eff_step) {
                    if (overlaps_placed(pill_x, cy, pill_x + pill_w, cy + pill_h)) continue;
                    if (avoid_notes && overlaps_other_note(idx, pill_x, cy, pill_x + pill_w, cy + pill_h)) continue;
                    float dist = std::fabs(cy - base_y);
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_y = cy;
                        best_tier = std::max(1, static_cast<int>(std::round(dist / eff_step)));
                        best_above = (cy + pill_h <= in.note_top_y);
                        picked = true;
                    }
                }
            }
        }

        if (!picked) {
            best_y = std::clamp(base_y, top_safe, std::max(top_safe, bot_safe - pill_h));
        }

        SheetLyricLabelPlacement p;
        p.phrase_idx = in.phrase_idx;
        p.syl_idx = in.syl_idx;
        p.text = in.text; // Guaranteed 100% untruncated!
        p.pill_x = pill_x;
        p.pill_y = best_y;
        p.pill_w = pill_w;
        p.pill_h = pill_h;
        p.text_x = pill_x + pad_h;
        p.text_y = best_y + std::max(0.0f, (pill_h - in.text_h) * 0.5f - 0.5f);
        p.anchor_x = std::clamp(note_cx, p.pill_x + 4.0f, p.pill_x + p.pill_w - 4.0f);
        p.anchor_y = in.note_bottom_y;
        p.note_top_y = in.note_top_y;
        p.tier = best_tier;
        p.placed_above = best_above;
        p.needs_leader = (best_tier > 0) ||
                         (!best_above && (best_y - in.note_bottom_y) > 5.0f) ||
                         (best_above && (in.note_top_y - (best_y + pill_h)) > 5.0f);
        p.stressed = in.stressed;
        p.active = in.active;
        placed.push_back(std::move(p));
    }

    return placed;
}

// ---------------------------------------------------------------------------
// SingGuide Interactive Piano-Roll Editor Operations & 64-Step Undo/Redo Stack
// ---------------------------------------------------------------------------
void GuideUndoStack::push(const VocalGuide& current) {
    undo_states.push_back(current);
    if (undo_states.size() > max_steps) {
        undo_states.erase(undo_states.begin());
    }
    redo_states.clear();
}

bool GuideUndoStack::undo(VocalGuide& guide) {
    if (undo_states.empty()) return false;
    redo_states.push_back(guide);
    if (redo_states.size() > max_steps) {
        redo_states.erase(redo_states.begin());
    }
    guide = std::move(undo_states.back());
    undo_states.pop_back();
    return true;
}

bool GuideUndoStack::redo(VocalGuide& guide) {
    if (redo_states.empty()) return false;
    undo_states.push_back(guide);
    if (undo_states.size() > max_steps) {
        undo_states.erase(undo_states.begin());
    }
    guide = std::move(redo_states.back());
    redo_states.pop_back();
    return true;
}

void GuideUndoStack::clear() {
    undo_states.clear();
    redo_states.clear();
}

double snap_beat_value(double beat, double snap_beats) {
    double b = std::max(0.0, beat);
    if (snap_beats <= 1e-6) return b;
    double snapped = std::round(b / snap_beats) * snap_beats;
    return std::max(0.0, snapped);
}

void rebuild_phrase_metadata(VocalPhrase& phrase) {
    if (phrase.syllables.empty()) {
        phrase.lyric_display.clear();
        return;
    }
    std::stable_sort(phrase.syllables.begin(), phrase.syllables.end(),
                     [](const VocalSyllable& a, const VocalSyllable& b) {
                         return a.p_center_beat < b.p_center_beat;
                     });
    double min_b = phrase.syllables.front().p_center_beat;
    double max_e = min_b;
    for (const auto& sy : phrase.syllables) {
        min_b = std::min(min_b, sy.p_center_beat);
        max_e = std::max(max_e, sy.p_center_beat + std::max(0.03125, sy.duration_beats));
    }
    phrase.bar = std::max(1, 1 + static_cast<int>(std::floor(std::max(0.0, min_b) / 4.0)));
    double bar_start_b = static_cast<double>(phrase.bar - 1) * 4.0;
    phrase.bars = std::max(0.25, std::ceil(std::max(0.25, max_e - bar_start_b) * 2.0) / 8.0);

    auto words = assemble_choir_phrase_words(phrase);
    std::string disp;
    for (size_t wi = 0; wi < words.size(); ++wi) {
        if (wi > 0) disp.push_back(' ');
        disp += words[wi].display_word;
    }
    phrase.lyric_display = std::move(disp);
}

void normalize_layer_phrases_after_edit(VocalLayer& layer) {
    layer.phrases.erase(
        std::remove_if(layer.phrases.begin(), layer.phrases.end(),
                       [](const VocalPhrase& ph) { return ph.syllables.empty(); }),
        layer.phrases.end());
    for (auto& ph : layer.phrases) {
        rebuild_phrase_metadata(ph);
    }
    std::stable_sort(layer.phrases.begin(), layer.phrases.end(),
                     [](const VocalPhrase& a, const VocalPhrase& b) {
                         double ba = a.syllables.empty() ? static_cast<double>((a.bar - 1) * 4) : a.syllables.front().p_center_beat;
                         double bb = b.syllables.empty() ? static_cast<double>((b.bar - 1) * 4) : b.syllables.front().p_center_beat;
                         return ba < bb;
                     });
}

bool guide_move_notes(VocalLayer& layer,
                      const std::vector<GuideNoteRef>& refs,
                      double delta_beats,
                      float delta_semitones,
                      double snap_beats,
                      float min_midi,
                      float max_midi,
                      std::vector<GuideNoteRef>* out_updated_refs) {
    if (refs.empty()) return false;

    // Deduplicate & validate refs
    std::vector<GuideNoteRef> valid;
    for (const auto& r : refs) {
        if (r.phrase_idx < 0 || r.phrase_idx >= static_cast<int>(layer.phrases.size())) continue;
        const auto& ph = layer.phrases[static_cast<size_t>(r.phrase_idx)];
        if (r.syl_idx < 0 || r.syl_idx >= static_cast<int>(ph.syllables.size())) continue;
        if (std::find(valid.begin(), valid.end(), r) == valid.end()) valid.push_back(r);
    }
    if (valid.empty()) return false;

    // Snap delta_beats relative to the first (anchor) note while clamping so NO note goes negative!
    const auto& anchor_sy = layer.phrases[static_cast<size_t>(valid.front().phrase_idx)]
                                .syllables[static_cast<size_t>(valid.front().syl_idx)];
    double eff_db = delta_beats;
    if (snap_beats > 1e-6 && std::fabs(delta_beats) > 1e-9) {
        double target_anchor = snap_beat_value(anchor_sy.p_center_beat + delta_beats, snap_beats);
        eff_db = target_anchor - anchor_sy.p_center_beat;
    }
    double min_start = 1e18;
    for (const auto& r : valid) {
        min_start = std::min(min_start, layer.phrases[static_cast<size_t>(r.phrase_idx)]
                                            .syllables[static_cast<size_t>(r.syl_idx)].p_center_beat);
    }
    if (min_start + eff_db < 0.0) {
        eff_db = -min_start;
    }

    float eff_dst = std::round(delta_semitones);
    if (std::fabs(eff_db) < 1e-7 && std::fabs(eff_dst) < 1e-5f) {
        if (out_updated_refs) *out_updated_refs = valid;
        return false;
    }

    // Tag moved syllables with temporary unique IDs via pointer/order tracking so we can recover post-sort refs
    struct TrackTag {
        int phrase_idx = -1;
        uint64_t token = 0;
    };
    std::vector<std::vector<uint64_t>> tokens(layer.phrases.size());
    uint64_t next_tok = 1;
    std::vector<uint64_t> selected_tokens;
    selected_tokens.reserve(valid.size());
    for (size_t pi = 0; pi < layer.phrases.size(); ++pi) {
        tokens[pi].resize(layer.phrases[pi].syllables.size(), 0);
    }
    for (const auto& r : valid) {
        uint64_t tok = next_tok++;
        tokens[static_cast<size_t>(r.phrase_idx)][static_cast<size_t>(r.syl_idx)] = tok;
        selected_tokens.push_back(tok);
        auto& sy = layer.phrases[static_cast<size_t>(r.phrase_idx)].syllables[static_cast<size_t>(r.syl_idx)];
        sy.p_center_beat = std::max(0.0, sy.p_center_beat + eff_db);
        if (sy.midi_pitch > 12.0f) {
            sy.midi_pitch = std::clamp(std::round(sy.midi_pitch + eff_dst), min_midi, max_midi);
        }
    }

    // Re-sort syllables within each phrase while preserving token map
    for (size_t pi = 0; pi < layer.phrases.size(); ++pi) {
        auto& ph = layer.phrases[pi];
        if (ph.syllables.empty()) continue;
        std::vector<size_t> order(ph.syllables.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return ph.syllables[a].p_center_beat < ph.syllables[b].p_center_beat;
        });
        std::vector<VocalSyllable> sorted_syls;
        std::vector<uint64_t> sorted_toks;
        sorted_syls.reserve(order.size());
        sorted_toks.reserve(order.size());
        for (size_t idx : order) {
            sorted_syls.push_back(std::move(ph.syllables[idx]));
            sorted_toks.push_back(tokens[pi][idx]);
        }
        ph.syllables = std::move(sorted_syls);
        tokens[pi] = std::move(sorted_toks);
        rebuild_phrase_metadata(ph);
    }

    // Sort phrases by first syllable beat while tracking token rows
    std::vector<size_t> porder(layer.phrases.size());
    std::iota(porder.begin(), porder.end(), 0);
    std::stable_sort(porder.begin(), porder.end(), [&](size_t a, size_t b) {
        double ba = layer.phrases[a].syllables.empty() ? static_cast<double>((layer.phrases[a].bar - 1) * 4)
                                                       : layer.phrases[a].syllables.front().p_center_beat;
        double bb = layer.phrases[b].syllables.empty() ? static_cast<double>((layer.phrases[b].bar - 1) * 4)
                                                       : layer.phrases[b].syllables.front().p_center_beat;
        return ba < bb;
    });
    std::vector<VocalPhrase> sorted_phrases;
    std::vector<std::vector<uint64_t>> sorted_tokens;
    sorted_phrases.reserve(porder.size());
    sorted_tokens.reserve(porder.size());
    for (size_t idx : porder) {
        sorted_phrases.push_back(std::move(layer.phrases[idx]));
        sorted_tokens.push_back(std::move(tokens[idx]));
    }
    layer.phrases = std::move(sorted_phrases);

    if (out_updated_refs) {
        out_updated_refs->clear();
        for (uint64_t tok : selected_tokens) {
            for (size_t pi = 0; pi < sorted_tokens.size(); ++pi) {
                for (size_t si = 0; si < sorted_tokens[pi].size(); ++si) {
                    if (sorted_tokens[pi][si] == tok) {
                        out_updated_refs->push_back({static_cast<int>(pi), static_cast<int>(si)});
                    }
                }
            }
        }
    }
    return true;
}

bool guide_resize_note_left(VocalLayer& layer,
                            GuideNoteRef ref,
                            double new_start_beat,
                            double snap_beats,
                            double min_dur_beats,
                            GuideNoteRef* out_updated_ref) {
    if (ref.phrase_idx < 0 || ref.phrase_idx >= static_cast<int>(layer.phrases.size())) return false;
    auto& ph = layer.phrases[static_cast<size_t>(ref.phrase_idx)];
    if (ref.syl_idx < 0 || ref.syl_idx >= static_cast<int>(ph.syllables.size())) return false;

    auto& sy = ph.syllables[static_cast<size_t>(ref.syl_idx)];
    const double min_d = std::max(0.03125, min_dur_beats);
    const double fixed_end = sy.p_center_beat + std::max(min_d, sy.duration_beats);
    double cand_start = snap_beat_value(new_start_beat, snap_beats);
    cand_start = std::clamp(cand_start, 0.0, std::max(0.0, fixed_end - min_d));
    double new_dur = std::max(min_d, fixed_end - cand_start);
    if (std::fabs(cand_start - sy.p_center_beat) < 1e-7 && std::fabs(new_dur - sy.duration_beats) < 1e-7) {
        if (out_updated_ref) *out_updated_ref = ref;
        return false;
    }

    // Track this syllable across sort
    std::vector<uint8_t> mark(ph.syllables.size(), 0);
    mark[static_cast<size_t>(ref.syl_idx)] = 1;
    sy.p_center_beat = cand_start;
    sy.duration_beats = new_dur;

    std::vector<size_t> order(ph.syllables.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return ph.syllables[a].p_center_beat < ph.syllables[b].p_center_beat;
    });
    std::vector<VocalSyllable> sorted_syls;
    sorted_syls.reserve(order.size());
    int new_si = ref.syl_idx;
    for (size_t k = 0; k < order.size(); ++k) {
        if (mark[order[k]]) new_si = static_cast<int>(k);
        sorted_syls.push_back(std::move(ph.syllables[order[k]]));
    }
    ph.syllables = std::move(sorted_syls);
    rebuild_phrase_metadata(ph);
    if (out_updated_ref) *out_updated_ref = {ref.phrase_idx, new_si};
    return true;
}

bool guide_resize_note_right(VocalLayer& layer,
                             GuideNoteRef ref,
                             double new_end_beat,
                             double snap_beats,
                             double min_dur_beats) {
    if (ref.phrase_idx < 0 || ref.phrase_idx >= static_cast<int>(layer.phrases.size())) return false;
    auto& ph = layer.phrases[static_cast<size_t>(ref.phrase_idx)];
    if (ref.syl_idx < 0 || ref.syl_idx >= static_cast<int>(ph.syllables.size())) return false;

    auto& sy = ph.syllables[static_cast<size_t>(ref.syl_idx)];
    const double min_d = std::max(0.03125, min_dur_beats);
    double cand_end = snap_beat_value(new_end_beat, snap_beats);
    double new_dur = std::max(min_d, cand_end - sy.p_center_beat);
    if (std::fabs(new_dur - sy.duration_beats) < 1e-7) return false;

    sy.duration_beats = new_dur;
    rebuild_phrase_metadata(ph);
    return true;
}

namespace {

std::string infer_vowel_from_text(const std::string& text) {
    std::string low;
    low.reserve(text.size());
    for (char c : text) {
        if (std::isalpha(static_cast<unsigned char>(c))) {
            low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
    }
    if (low.find("igh") != std::string::npos || low.find('y') != std::string::npos) return "AY";
    if (low.find("ee") != std::string::npos || low.find("ea") != std::string::npos) return "IY";
    if (low.find("oo") != std::string::npos) return "UW";
    if (low.find("oa") != std::string::npos || low.find("ow") != std::string::npos || low.find('o') != std::string::npos) return "OW";
    if (low.find('u') != std::string::npos) return "UW";
    if (low.find('e') != std::string::npos) return "EH";
    if (low.find('a') != std::string::npos) return "AA";
    return "AH";
}

bool is_melisma_lyric_token(const std::string& tok) {
    return tok == "-" || tok == "~" || (!tok.empty() && tok.back() == '~');
}

void renormalize_phrase_word_and_syl_indices(VocalPhrase& phrase, const std::vector<int>& orig_widx) {
    int cur_widx = 0;
    int cur_sidx = 0;
    for (size_t i = 0; i < phrase.syllables.size(); ++i) {
        auto& cur = phrase.syllables[i];
        if (i == 0) {
            cur.word_idx = 0;
            cur.syl_idx = 0;
            continue;
        }
        const auto& prev = phrase.syllables[i - 1];
        const bool prev_hyph = (prev.text.size() > 1 && prev.text.back() == '-');
        const bool cur_hyph = (cur.text.size() > 1 && cur.text.front() == '-');
        const bool cur_mel = (cur.text == "-" || cur.text == "~" || cur.is_melisma);
        const bool same_orig_word = (i < orig_widx.size() && orig_widx[i] == orig_widx[i - 1]);
        if (prev_hyph || cur_hyph || cur_mel || same_orig_word) {
            cur.word_idx = cur_widx;
            cur.syl_idx = ++cur_sidx;
        } else {
            cur.word_idx = ++cur_widx;
            cur_sidx = 0;
            cur.syl_idx = 0;
        }
    }
}

} // namespace

GuideNoteRef guide_add_note(VocalLayer& layer,
                            double start_beat,
                            double duration_beats,
                            float midi_pitch,
                            const std::string& text,
                            double snap_beats) {
    double s_beat = snap_beat_value(start_beat, snap_beats);
    double dur = std::max(0.03125, duration_beats);
    float pitch = std::clamp(std::round(midi_pitch), 36.0f, 84.0f);

    // Choose nearest phrase within <= 2.5 beats of [phrase_start, phrase_end], else create new phrase
    int target_pi = -1;
    double best_dist = 2.51;
    for (int pi = 0; pi < static_cast<int>(layer.phrases.size()); ++pi) {
        const auto& ph = layer.phrases[static_cast<size_t>(pi)];
        if (ph.syllables.empty()) {
            double pb = static_cast<double>(std::max(0, ph.bar - 1) * 4);
            double d = std::fabs(s_beat - pb);
            if (d < best_dist) { best_dist = d; target_pi = pi; }
            continue;
        }
        double p0 = ph.syllables.front().p_center_beat;
        double p1 = ph.syllables.back().p_center_beat + std::max(0.03125, ph.syllables.back().duration_beats);
        double d = 0.0;
        if (s_beat < p0) d = p0 - s_beat;
        else if (s_beat > p1) d = s_beat - p1;
        if (d < best_dist) { best_dist = d; target_pi = pi; }
    }

    if (target_pi < 0) {
        VocalPhrase nph;
        nph.id = "ph_" + std::to_string(layer.phrases.size() + 1);
        nph.section = layer.phrases.empty() ? "verse" : layer.phrases.back().section;
        nph.bar = std::max(1, 1 + static_cast<int>(std::floor(s_beat / 4.0)));
        nph.bars = std::max(0.25, std::ceil(dur * 2.0) / 8.0);
        layer.phrases.push_back(std::move(nph));
        target_pi = static_cast<int>(layer.phrases.size()) - 1;
    }

    auto& ph = layer.phrases[static_cast<size_t>(target_pi)];
    int max_widx = -1;
    for (const auto& s : ph.syllables) max_widx = std::max(max_widx, s.word_idx);

    VocalSyllable ns;
    ns.text = text.empty() ? "la" : text;
    ns.display_text = ns.text;
    ns.is_melisma = (ns.text == "-" || ns.text == "~");
    ns.source_word = ns.is_melisma ? "" : ns.text;
    ns.vowel = infer_vowel_from_text(ns.text);
    ns.word_idx = max_widx + 1;
    ns.syl_idx = 0;
    ns.p_center_beat = s_beat;
    ns.duration_beats = dur;
    ns.midi_pitch = pitch;
    ns.stress = 1;
    ns.pre_beat_offset_ms = compute_pre_beat_offset_ms_for_text(ns.text, &ns.onset_c);

    // Track exact newly added syllable across phrase & syllable sorting
    const int sentinel_widx = ns.word_idx;
    ph.syllables.push_back(std::move(ns));
    normalize_layer_phrases_after_edit(layer);

    for (int pi = 0; pi < static_cast<int>(layer.phrases.size()); ++pi) {
        const auto& cph = layer.phrases[static_cast<size_t>(pi)];
        for (int si = 0; si < static_cast<int>(cph.syllables.size()); ++si) {
            const auto& csy = cph.syllables[static_cast<size_t>(si)];
            if (csy.word_idx == sentinel_widx &&
                std::fabs(csy.p_center_beat - s_beat) < 1e-6 &&
                std::fabs(csy.midi_pitch - pitch) < 1e-3f) {
                return {pi, si};
            }
        }
    }
    return {std::min(target_pi, static_cast<int>(layer.phrases.size()) - 1), 0};
}

bool guide_split_note(VocalLayer& layer,
                      GuideNoteRef ref,
                      double split_beat,
                      double min_dur_beats,
                      GuideNoteRef* out_second_ref) {
    if (ref.phrase_idx < 0 || ref.phrase_idx >= static_cast<int>(layer.phrases.size())) return false;
    auto& ph = layer.phrases[static_cast<size_t>(ref.phrase_idx)];
    if (ref.syl_idx < 0 || ref.syl_idx >= static_cast<int>(ph.syllables.size())) return false;

    const double min_d = std::max(0.03125, min_dur_beats);
    auto orig = ph.syllables[static_cast<size_t>(ref.syl_idx)];
    if (orig.duration_beats < min_d * 2.0 - 1e-6) return false;

    double s0 = orig.p_center_beat;
    double s1 = s0 + orig.duration_beats;
    double mid = split_beat;
    if (mid <= s0 + min_d || mid >= s1 - min_d) {
        mid = s0 + orig.duration_beats * 0.5;
    }

    VocalSyllable left = orig;
    VocalSyllable right = orig;
    left.duration_beats = mid - s0;
    right.p_center_beat = mid;
    right.duration_beats = s1 - mid;

    // Split multi-syllable words cleanly; on 1-syllable words or existing melisma slices,
    // emit a true vowel-sustain melisma ("-", is_melisma=true, same word_idx) so lyric_display stays intact!
    bool split_as_syllables = false;
    if (orig.text != "-" && !orig.is_melisma) {
        auto parts = split_english_word_syllables(orig.text, 2);
        if (parts.size() >= 2 && !parts[0].empty() && !parts[1].empty() && parts[0] != orig.text) {
            left.text = parts[0];
            left.display_text.clear();
            right.text = parts[1];
            right.display_text.clear();
            right.word_idx = left.word_idx;
            right.syl_idx = left.syl_idx + 1;
            right.is_melisma = false;
            split_as_syllables = true;
        }
    }
    if (!split_as_syllables) {
        left.text = orig.text.empty() ? "la" : orig.text;
        right.text = "-";
        right.display_text.clear();
        right.is_melisma = true;
        right.word_idx = left.word_idx;
        right.syl_idx = left.syl_idx + 1;
        right.onset_c.clear();
        right.pre_beat_offset_ms = 0.0f;
    }
    // Keep syl_idx strictly increasing for any subsequent slices belonging to the same word
    for (size_t si = static_cast<size_t>(ref.syl_idx) + 1; si < ph.syllables.size(); ++si) {
        if (ph.syllables[si].word_idx == left.word_idx) {
            ++ph.syllables[si].syl_idx;
        }
    }
    left.pre_beat_offset_ms = (left.text == "-") ? 0.0f : compute_pre_beat_offset_ms_for_text(left.text, &left.onset_c);
    if (!right.is_melisma) {
        right.pre_beat_offset_ms = compute_pre_beat_offset_ms_for_text(right.text, &right.onset_c);
    }
    left.breath_after_beats = 0.0f;

    ph.syllables[static_cast<size_t>(ref.syl_idx)] = std::move(left);
    ph.syllables.insert(ph.syllables.begin() + ref.syl_idx + 1, std::move(right));
    rebuild_phrase_metadata(ph);
    if (out_second_ref) {
        *out_second_ref = {ref.phrase_idx, ref.syl_idx + 1};
    }
    return true;
}

int guide_split_range_edges(VocalLayer& layer,
                            double range_start_beat,
                            double range_end_beat,
                            double min_dur_beats,
                            std::vector<GuideNoteRef>* out_inside_refs) {
    if (range_end_beat <= range_start_beat + 1e-6) return 0;
    const double min_d = std::max(0.03125, min_dur_beats);
    int splits = 0;

    for (int pi = 0; pi < static_cast<int>(layer.phrases.size()); ++pi) {
        auto& ph = layer.phrases[static_cast<size_t>(pi)];
        // Split right edge first, then left edge, iterating backwards so indices stay valid
        for (int si = static_cast<int>(ph.syllables.size()) - 1; si >= 0; --si) {
            const auto& sy = ph.syllables[static_cast<size_t>(si)];
            double s0 = sy.p_center_beat;
            double s1 = s0 + std::max(min_d, sy.duration_beats);
            if (s0 < range_end_beat - min_d && s1 > range_end_beat + min_d) {
                if (guide_split_note(layer, {pi, si}, range_end_beat, min_d, nullptr)) ++splits;
            }
        }
        for (int si = static_cast<int>(ph.syllables.size()) - 1; si >= 0; --si) {
            const auto& sy = ph.syllables[static_cast<size_t>(si)];
            double s0 = sy.p_center_beat;
            double s1 = s0 + std::max(min_d, sy.duration_beats);
            if (s0 < range_start_beat - min_d && s1 > range_start_beat + min_d) {
                if (guide_split_note(layer, {pi, si}, range_start_beat, min_d, nullptr)) ++splits;
            }
        }
    }

    if (out_inside_refs) {
        out_inside_refs->clear();
        for (int pi = 0; pi < static_cast<int>(layer.phrases.size()); ++pi) {
            const auto& ph = layer.phrases[static_cast<size_t>(pi)];
            for (int si = 0; si < static_cast<int>(ph.syllables.size()); ++si) {
                const auto& sy = ph.syllables[static_cast<size_t>(si)];
                double s0 = sy.p_center_beat;
                double s1 = s0 + std::max(min_d, sy.duration_beats);
                if (s1 > range_start_beat + 1e-4 && s0 < range_end_beat - 1e-4) {
                    out_inside_refs->push_back({pi, si});
                }
            }
        }
    }
    return splits;
}

int guide_delete_notes(VocalLayer& layer, const std::vector<GuideNoteRef>& refs) {
    if (refs.empty()) return 0;
    std::vector<GuideNoteRef> sorted = refs;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

    int deleted = 0;
    for (auto it = sorted.rbegin(); it != sorted.rend(); ++it) {
        if (it->phrase_idx < 0 || it->phrase_idx >= static_cast<int>(layer.phrases.size())) continue;
        auto& ph = layer.phrases[static_cast<size_t>(it->phrase_idx)];
        if (it->syl_idx < 0 || it->syl_idx >= static_cast<int>(ph.syllables.size())) continue;
        ph.syllables.erase(ph.syllables.begin() + it->syl_idx);
        ++deleted;
    }
    if (deleted > 0) {
        normalize_layer_phrases_after_edit(layer);
    }
    return deleted;
}

bool guide_snap_notes_to_key(VocalLayer& layer,
                             const std::vector<GuideNoteRef>& refs,
                             int32_t root_pc,
                             int32_t scale_kind) {
    bool changed = false;
    for (const auto& r : refs) {
        if (r.phrase_idx < 0 || r.phrase_idx >= static_cast<int>(layer.phrases.size())) continue;
        auto& ph = layer.phrases[static_cast<size_t>(r.phrase_idx)];
        if (r.syl_idx < 0 || r.syl_idx >= static_cast<int>(ph.syllables.size())) continue;
        auto& sy = ph.syllables[static_cast<size_t>(r.syl_idx)];
        if (sy.midi_pitch <= 12.0f) continue;
        float snapped = nova_align_snap_midi(sy.midi_pitch, root_pc, scale_kind);
        if (std::fabs(snapped - sy.midi_pitch) > 1e-3f) {
            sy.midi_pitch = snapped;
            changed = true;
        }
    }
    return changed;
}

GuideNoteRef guide_duplicate_note(VocalLayer& layer, GuideNoteRef ref) {
    if (ref.phrase_idx < 0 || ref.phrase_idx >= static_cast<int>(layer.phrases.size())) return {-1, -1};
    const auto& ph = layer.phrases[static_cast<size_t>(ref.phrase_idx)];
    if (ref.syl_idx < 0 || ref.syl_idx >= static_cast<int>(ph.syllables.size())) return {-1, -1};
    const auto src = ph.syllables[static_cast<size_t>(ref.syl_idx)];
    double new_start = src.p_center_beat + std::max(0.125, src.duration_beats);
    return guide_add_note(layer, new_start, std::max(0.125, src.duration_beats), src.midi_pitch, src.text, 0.0);
}

int update_guide_syllable_lyric(VocalPhrase& phrase, int syl_idx, const std::string& new_text) {
    if (syl_idx < 0 || syl_idx >= static_cast<int>(phrase.syllables.size())) return 0;

    const size_t first = new_text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return 0;
    const size_t last = new_text.find_last_not_of(" \t\r\n");
    const std::string trimmed = new_text.substr(first, last - first + 1);
    if (trimmed.empty()) return 0;

    std::vector<std::string> words;
    size_t pos = 0;
    while (pos < trimmed.size()) {
        while (pos < trimmed.size() && std::isspace(static_cast<unsigned char>(trimmed[pos]))) ++pos;
        if (pos >= trimmed.size()) break;
        size_t end = pos;
        while (end < trimmed.size() && !std::isspace(static_cast<unsigned char>(trimmed[end]))) ++end;
        words.push_back(trimmed.substr(pos, end - pos));
        pos = end;
    }
    if (words.empty()) return 0;

    int max_widx = 0;
    for (const auto& s : phrase.syllables) {
        max_widx = std::max(max_widx, s.word_idx);
    }
    int next_sentinel = max_widx + 100;

    if (words.size() == 1) {
        auto& sy = phrase.syllables[static_cast<size_t>(syl_idx)];
        const bool new_mel = is_melisma_lyric_token(trimmed);
        const std::string new_src = new_mel ? "" : trimmed;
        if (sy.text == trimmed && sy.display_text == trimmed && sy.is_melisma == new_mel && sy.source_word == new_src) {
            return 0;
        }
        std::vector<int> orig_widx;
        orig_widx.reserve(phrase.syllables.size());
        for (const auto& s : phrase.syllables) orig_widx.push_back(s.word_idx);

        sy.text = trimmed;
        sy.display_text = trimmed;
        sy.is_melisma = new_mel;
        sy.source_word = new_src;
        sy.pre_beat_offset_ms = compute_pre_beat_offset_ms_for_text(sy.text, &sy.onset_c);
        sy.vowel = infer_vowel_from_text(sy.text);
        if (!new_mel) {
            orig_widx[static_cast<size_t>(syl_idx)] = next_sentinel++;
        }
        renormalize_phrase_word_and_syl_indices(phrase, orig_widx);
        rebuild_phrase_metadata(phrase);
        return 1;
    }

    const VocalSyllable orig = phrase.syllables[static_cast<size_t>(syl_idx)];
    const double orig_dur = std::max(0.125, orig.duration_beats);
    double step_b = std::max(0.25, orig_dur);
    if (static_cast<size_t>(syl_idx + 1) < phrase.syllables.size()) {
        const double next_beat = phrase.syllables[static_cast<size_t>(syl_idx + 1)].p_center_beat;
        const double avail = next_beat - orig.p_center_beat;
        if (avail >= 0.25 * static_cast<double>(words.size()) &&
            avail < step_b * static_cast<double>(words.size())) {
            step_b = std::max(0.25, avail / static_cast<double>(words.size()));
        }
    }

    std::vector<int> orig_widx;
    orig_widx.reserve(phrase.syllables.size() + words.size() - 1);
    for (const auto& s : phrase.syllables) orig_widx.push_back(s.word_idx);

    {
        auto& sy0 = phrase.syllables[static_cast<size_t>(syl_idx)];
        const std::string& w0 = words[0];
        const bool w0_mel = is_melisma_lyric_token(w0);
        sy0.text = w0;
        sy0.display_text = w0;
        sy0.is_melisma = w0_mel;
        sy0.source_word = w0_mel ? "" : w0;
        sy0.pre_beat_offset_ms = compute_pre_beat_offset_ms_for_text(sy0.text, &sy0.onset_c);
        sy0.vowel = infer_vowel_from_text(sy0.text);
        sy0.duration_beats = std::min(orig_dur, step_b);
        sy0.breath_after_beats = 0.0f;
        if (!w0_mel) {
            orig_widx[static_cast<size_t>(syl_idx)] = next_sentinel++;
        }
    }

    std::vector<VocalSyllable> inserted;
    std::vector<int> inserted_widx;
    inserted.reserve(words.size() - 1);
    inserted_widx.reserve(words.size() - 1);
    for (size_t k = 1; k < words.size(); ++k) {
        const std::string& wk = words[k];
        const bool wk_mel = is_melisma_lyric_token(wk);
        VocalSyllable ns;
        ns.text = wk;
        ns.display_text = wk;
        ns.is_melisma = wk_mel;
        ns.source_word = wk_mel ? "" : wk;
        ns.pre_beat_offset_ms = compute_pre_beat_offset_ms_for_text(ns.text, &ns.onset_c);
        ns.vowel = infer_vowel_from_text(ns.text);
        ns.p_center_beat = orig.p_center_beat + static_cast<double>(k) * step_b;
        ns.duration_beats = step_b;
        ns.midi_pitch = orig.midi_pitch;
        ns.glide_ms = orig.glide_ms;
        ns.drift_pct = orig.drift_pct;
        ns.vibrato_target = orig.vibrato_target;
        ns.vibrato_depth_cents = orig.vibrato_depth_cents;
        ns.vibrato_rate_hz = orig.vibrato_rate_hz;
        ns.stress = orig.stress;
        ns.layer_role = orig.layer_role;
        ns.breath_after_beats = (k + 1 == words.size()) ? orig.breath_after_beats : 0.0f;
        int wtag = wk_mel ? orig_widx[static_cast<size_t>(syl_idx)] : (next_sentinel++);
        ns.word_idx = wtag;
        inserted_widx.push_back(wtag);
        inserted.push_back(std::move(ns));
    }

    phrase.syllables.insert(phrase.syllables.begin() + syl_idx + 1, inserted.begin(), inserted.end());
    orig_widx.insert(orig_widx.begin() + syl_idx + 1, inserted_widx.begin(), inserted_widx.end());
    renormalize_phrase_word_and_syl_indices(phrase, orig_widx);
    rebuild_phrase_metadata(phrase);
    return static_cast<int>(words.size());
}

namespace {

bool is_midi_note_placeholder(const std::string& raw) {
    size_t s = raw.find_first_not_of(" \t\r\n");
    if (s == std::string::npos) return true;
    size_t e = raw.find_last_not_of(" \t\r\n");
    std::string w = raw.substr(s, e - s + 1);
    if (w.empty()) return true;
    bool all_dash = true;
    for (char c : w) {
        if (c != '-' && c != '_') { all_dash = false; break; }
    }
    if (all_dash) return true;
    // Reject MIDI note-name placeholders matching ^[A-Ga-g][#b]?[0-9]$
    if (w.size() >= 2 && w.size() <= 3) {
        char p = w[0];
        bool is_note = (p >= 'A' && p <= 'G') || (p >= 'a' && p <= 'g');
        if (is_note) {
            size_t idx = 1;
            if (w.size() == 3) {
                if (w[1] != '#' && w[1] != 'b') return false;
                idx = 2;
            }
            if (w[idx] >= '0' && w[idx] <= '9') return true;
        }
    }
    return false;
}

// 16-band log-Mel SuperFlux (3-bin max-filtered 20ms lag) — vibrato-proof syllable onset detector
std::vector<float> compute_16band_superflux(const std::vector<float>& mono_48k, int n_frames) {
    std::vector<float> flux_sm(static_cast<size_t>(std::max(0, n_frames)), 0.0f);
    if (n_frames <= 4 || static_cast<int>(mono_48k.size()) < FFT_SIZE) return flux_sm;

    constexpr int NUM_MEL = 16;
    const float bin_hz = static_cast<float>(SAMPLE_RATE) / static_cast<float>(FFT_SIZE);
    std::vector<int> bin_mel(FFT_SIZE / 2 + 1, -1);
    auto hz_to_mel = [](float hz) { return 2595.0f * std::log10(1.0f + hz / 700.0f); };
    const float mel_lo = hz_to_mel(180.0f);
    const float mel_hi = hz_to_mel(8500.0f);
    for (int k = 2; k <= FFT_SIZE / 2; ++k) {
        float hz = static_cast<float>(k) * bin_hz;
        if (hz >= 180.0f && hz <= 8500.0f) {
            int mb = static_cast<int>(std::floor(((hz_to_mel(hz) - mel_lo) / (mel_hi - mel_lo)) * NUM_MEL));
            bin_mel[static_cast<size_t>(k)] = std::clamp(mb, 0, NUM_MEL - 1);
        }
    }

    std::vector<float> win(FFT_SIZE);
    for (int i = 0; i < FFT_SIZE; ++i) {
        win[static_cast<size_t>(i)] = 0.5f * (1.0f - std::cos(2.0f * PI_F * static_cast<float>(i) / static_cast<float>(FFT_SIZE - 1)));
    }

    float* fft_in = fftwf_alloc_real(FFT_SIZE);
    fftwf_complex* fft_out = fftwf_alloc_complex(FFT_SIZE / 2 + 1);
    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_fftw_plan_mutex);
        plan = fftwf_plan_dft_r2c_1d(FFT_SIZE, fft_in, fft_out, FFTW_ESTIMATE);
    }

    std::vector<std::array<float, NUM_MEL>> log_mel(static_cast<size_t>(n_frames));
    for (int f = 0; f < n_frames; ++f) {
        size_t s0 = static_cast<size_t>(f) * HOP_SAMPLES;
        if (s0 + static_cast<size_t>(FFT_SIZE) > mono_48k.size()) {
            log_mel[static_cast<size_t>(f)].fill(0.0f);
            continue;
        }
        const float* seg = mono_48k.data() + s0;
        for (int i = 0; i < FFT_SIZE; ++i) {
            fft_in[i] = seg[i] * win[static_cast<size_t>(i)];
        }
        fftwf_execute(plan);
        std::array<float, NUM_MEL> mel_e{};
        for (int k = 2; k <= FFT_SIZE / 2; ++k) {
            int mb = bin_mel[static_cast<size_t>(k)];
            if (mb >= 0) {
                float re = fft_out[k][0], im = fft_out[k][1];
                mel_e[static_cast<size_t>(mb)] += re * re + im * im;
            }
        }
        for (int b = 0; b < NUM_MEL; ++b) {
            log_mel[static_cast<size_t>(f)][static_cast<size_t>(b)] = std::log1p(mel_e[static_cast<size_t>(b)] * 6.0f);
        }
    }

    {
        std::lock_guard<std::mutex> lk(g_fftw_plan_mutex);
        fftwf_destroy_plan(plan);
    }
    fftwf_free(fft_in);
    fftwf_free(fft_out);

    std::vector<float> flux(static_cast<size_t>(n_frames), 0.0f);
    for (int f = 4; f < n_frames; ++f) {
        const auto& prev_m = log_mel[static_cast<size_t>(f - 4)];
        const auto& cur_m = log_mel[static_cast<size_t>(f)];
        float fl = 0.0f;
        for (int b = 0; b < NUM_MEL; ++b) {
            float ref = prev_m[static_cast<size_t>(b)];
            if (b > 0) ref = std::max(ref, prev_m[static_cast<size_t>(b - 1)]);
            if (b + 1 < NUM_MEL) ref = std::max(ref, prev_m[static_cast<size_t>(b + 1)]);
            float diff = cur_m[static_cast<size_t>(b)] - ref;
            if (diff > 0.0f) fl += diff;
        }
        flux[static_cast<size_t>(f)] = fl;
    }

    flux_sm = flux;
    for (int f = 1; f + 1 < n_frames; ++f) {
        flux_sm[static_cast<size_t>(f)] = 0.25f * flux[static_cast<size_t>(f - 1)]
                                        + 0.50f * flux[static_cast<size_t>(f)]
                                        + 0.25f * flux[static_cast<size_t>(f + 1)];
    }
    return flux_sm;
}

} // namespace

// ---------------------------------------------------------------------------
// Studio-Grade Vocal / Hum Audio-to-MIDI Guide Layer Converter
// ---------------------------------------------------------------------------
AudioToGuideResult convert_audio_to_vocal_guide_layer(
    const std::vector<float>& mono_48k,
    const AudioToGuideOptions& opts,
    const VocalLayer* existing_lyrics_source) {
    AudioToGuideResult res;
    res.layer.id = "lead";
    res.layer.role = "lead";
    res.layer.name = "Main Lead";
    res.layer.delivery = "sung_chest_mix";

    if (static_cast<int>(mono_48k.size()) < FFT_SIZE * 2) {
        res.ok = false;
        res.message = "Audio take is too short for vocal pitch transcription.";
        return res;
    }

    // 1. Run high-accuracy 5 ms hop F0 (HP65 + FFT-pYIN + Viterbi + Blood 8-pass octave/harmonic smoother)
    Take tmp;
    tmp.raw_audio = mono_48k;
    tmp.track_mode = TrackMode::VocalMono;
    tmp.pitch_backend = PitchBackend::Auto;
    analyze_take(tmp, opts.key_root_pc, opts.scale_kind);

    const int n_frames = tmp.num_frames;
    if (n_frames < 12) {
        res.ok = false;
        res.message = "No pitched vocal frames found in audio.";
        return res;
    }

    // 2. Stage 2: Dynamic voicing mask (reading Blood-repaired tmp.smooth_midi!) + consonant/fry bridging
    float peak_db = -90.0f;
    for (float r : tmp.rms_db) peak_db = std::max(peak_db, r);
    const float noise_db = lin_to_db(std::max(1e-5f, tmp.noise_floor_rms));
    const float rms_thresh = std::clamp(std::max(noise_db + 9.0f, peak_db - 38.0f), -58.0f, -18.0f);

    std::vector<uint8_t> voiced(static_cast<size_t>(n_frames), 0);
    std::vector<float> f0_midi(static_cast<size_t>(n_frames), 0.0f);
    for (int f = 0; f < n_frames; ++f) {
        float m = tmp.smooth_midi[static_cast<size_t>(f)];
        if (m >= 33.0f && m <= 86.0f &&
            tmp.rms_db[static_cast<size_t>(f)] >= rms_thresh &&
            tmp.voiced_conf[static_cast<size_t>(f)] >= 0.22f) {
            voiced[static_cast<size_t>(f)] = 1;
            f0_midi[static_cast<size_t>(f)] = m;
        }
    }

    const int max_bridge_frames = std::max(1, static_cast<int>(std::round(opts.max_unvoiced_bridge_ms / (HOP_SEC * 1000.0))));
    for (int f = 1; f < n_frames - 1; ++f) {
        if (voiced[static_cast<size_t>(f)]) continue;
        if (!voiced[static_cast<size_t>(f - 1)]) continue;
        int g_end = f;
        while (g_end < n_frames && !voiced[static_cast<size_t>(g_end)]) ++g_end;
        int gap_len = g_end - f;
        if (g_end < n_frames && gap_len <= max_bridge_frames) {
            float m0 = f0_midi[static_cast<size_t>(f - 1)];
            float m1 = f0_midi[static_cast<size_t>(g_end)];
            float min_gap_rms = tmp.rms_db[static_cast<size_t>(f)];
            for (int k = f + 1; k < g_end; ++k) {
                min_gap_rms = std::min(min_gap_rms, tmp.rms_db[static_cast<size_t>(k)]);
            }
            float edge_rms = 0.5f * (tmp.rms_db[static_cast<size_t>(f - 1)] + tmp.rms_db[static_cast<size_t>(g_end)]);
            // Bridge consonant/vocal-fry dips (<= 70 ms) when pitch is continuous (< 1.55st) and dip < 23 dB
            if (std::fabs(m1 - m0) < 1.55f && (edge_rms - min_gap_rms) < 23.0f) {
                for (int k = f; k < g_end; ++k) {
                    float u = static_cast<float>(k - f + 1) / static_cast<float>(gap_len + 1);
                    voiced[static_cast<size_t>(k)] = 1;
                    f0_midi[static_cast<size_t>(k)] = m0 + (m1 - m0) * u;
                }
            }
        }
        f = g_end;
    }

    // 3. Stage 3: 11-frame (55 ms) edge-preserving voiced median pre-filter + 16-band SuperFlux onset detector
    auto median_of_vec = [](std::vector<float>& v) -> float {
        if (v.empty()) return 0.0f;
        std::sort(v.begin(), v.end());
        size_t mid = v.size() / 2;
        return (v.size() & 1u) ? v[mid] : 0.5f * (v[mid - 1] + v[mid]);
    };

    std::vector<float> med_midi(static_cast<size_t>(n_frames), 0.0f);
    std::vector<float> win_buf;
    win_buf.reserve(16);
    for (int f = 0; f < n_frames; ++f) {
        if (!voiced[static_cast<size_t>(f)]) continue;
        win_buf.clear();
        for (int k = std::max(0, f - 5); k <= std::min(n_frames - 1, f + 5); ++k) {
            if (voiced[static_cast<size_t>(k)]) win_buf.push_back(f0_midi[static_cast<size_t>(k)]);
        }
        med_midi[static_cast<size_t>(f)] = median_of_vec(win_buf);
    }

    const std::vector<float> superflux = compute_16band_superflux(mono_48k, n_frames);
    float flux_thresh = 0.0f;
    {
        std::vector<float> vf;
        vf.reserve(static_cast<size_t>(n_frames));
        for (int f = 0; f < n_frames; ++f) {
            if (voiced[static_cast<size_t>(f)]) vf.push_back(superflux[static_cast<size_t>(f)]);
        }
        if (vf.size() > 20) {
            std::sort(vf.begin(), vf.end());
            double pos = 0.78 * static_cast<double>(vf.size() - 1);
            size_t lo = static_cast<size_t>(std::floor(pos));
            size_t hi = std::min(vf.size() - 1, lo + 1);
            double frac = pos - static_cast<double>(lo);
            flux_thresh = static_cast<float>(vf[lo] * (1.0 - frac) + vf[hi] * frac);
        }
    }

    // 4. Musical Note Segmentation: vibrato-adaptive pitch jumps + SuperFlux/energy-valley syllable re-attacks
    const int min_note_frames = std::max(4, static_cast<int>(std::round(opts.min_note_ms / (HOP_SEC * 1000.0))));
    const int hold_frames = std::max(4, static_cast<int>(std::round(opts.pitch_jump_hold_ms / (HOP_SEC * 1000.0))));

    struct RawSeg {
        int f0 = 0;
        int f1 = 0; // exclusive
        float core_midi = 60.0f;
        float pitch_std = 0.0f;
        bool had_energy_split = false;
    };
    std::vector<RawSeg> raw_segs;

    // Asymmetric IQR pitch estimator: trims legato onset scoop (min(45ms, 28%)) & release tail (min(20ms, 14%))
    auto compute_note_pitch = [&](const std::vector<float>& src_f0, int s0, int s1,
                                  double head_trim_ms, double tail_trim_ms,
                                  float* out_std) -> float {
        int len = s1 - s0;
        if (len <= 0) {
            if (out_std) *out_std = 0.0f;
            return 0.0f;
        }
        int head_trim = std::min(static_cast<int>(std::round(head_trim_ms / (HOP_SEC * 1000.0))),
                                 static_cast<int>(std::floor(static_cast<double>(len) * 0.28)));
        int tail_trim = std::min(static_cast<int>(std::round(tail_trim_ms / (HOP_SEC * 1000.0))),
                                 static_cast<int>(std::floor(static_cast<double>(len) * 0.14)));
        if (len - head_trim - tail_trim < 4) {
            head_trim = std::max(0, (len - 4) / 2);
            tail_trim = std::max(0, len - 4 - head_trim);
        }
        std::vector<float> vals;
        vals.reserve(static_cast<size_t>(std::max(1, len - head_trim - tail_trim)));
        for (int k = s0 + head_trim; k < s1 - tail_trim; ++k) {
            if (voiced[static_cast<size_t>(k)] && src_f0[static_cast<size_t>(k)] > 24.0f) {
                vals.push_back(src_f0[static_cast<size_t>(k)]);
            }
        }
        if (vals.size() < 3) {
            vals.clear();
            for (int k = s0; k < s1; ++k) {
                if (voiced[static_cast<size_t>(k)] && src_f0[static_cast<size_t>(k)] > 24.0f) {
                    vals.push_back(src_f0[static_cast<size_t>(k)]);
                }
            }
        }
        if (vals.empty()) {
            if (out_std) *out_std = 0.0f;
            return 0.0f;
        }
        std::sort(vals.begin(), vals.end());
        // Interquartile mean (25th..75th percentile): immune to outliers AND averages symmetric 5 Hz vibrato
        size_t i0 = vals.size() / 4;
        size_t i1 = std::max(i0 + 1, (vals.size() * 3 + 3) / 4);
        double sum = 0.0;
        for (size_t i = i0; i < i1; ++i) sum += static_cast<double>(vals[i]);
        float mean_iqr = static_cast<float>(sum / static_cast<double>(i1 - i0));
        if (out_std) {
            double full_mean = 0.0;
            for (float v : vals) full_mean += static_cast<double>(v);
            full_mean /= static_cast<double>(vals.size());
            double vsum = 0.0;
            for (float v : vals) {
                double d = static_cast<double>(v) - full_mean;
                vsum += d * d;
            }
            *out_std = static_cast<float>(std::sqrt(vsum / static_cast<double>(vals.size())));
        }
        return mean_iqr;
    };

    const float base_jump_st = std::max(0.45f, opts.pitch_jump_semitones);
    std::vector<float> ahead_v;
    ahead_v.reserve(static_cast<size_t>(hold_frames) + 4);

    int f = 0;
    while (f < n_frames) {
        while (f < n_frames && !voiced[static_cast<size_t>(f)]) ++f;
        if (f >= n_frames) break;
        int span_start = f;
        while (f < n_frames && voiced[static_cast<size_t>(f)]) ++f;
        int span_end = f;

        // Sub-segment continuous voiced span [span_start, span_end)
        int cur_start = span_start;
        float run_peak = tmp.rms_db[static_cast<size_t>(cur_start)];
        float val_min = run_peak;
        int val_len = 0;
        bool in_val = false;

        for (int k = cur_start; k < span_end; ++k) {
            float rdb = tmp.rms_db[static_cast<size_t>(k)];
            int cur_len = k - cur_start;
            int rem_len = span_end - k;

            if (cur_len >= min_note_frames && rem_len >= min_note_frames) {
                // Check A: Vibrato-adaptive sustained pitch jump anchored to trailing <= 185 ms (37 frames)
                int back_lo = std::max(cur_start, k - 37);
                float cur_std = 0.0f;
                float cur_core = compute_note_pitch(med_midi, back_lo, k,
                                                    std::min(opts.scoop_trim_head_ms, 30.0), 0.0, &cur_std);
                float eff_jump = (cur_len >= 28)
                    ? std::max(base_jump_st, 0.58f + 1.15f * std::min(cur_std, 0.65f))
                    : base_jump_st;

                int ahead_hi = std::min(span_end, k + hold_frames);
                if (ahead_hi - k >= std::min(hold_frames, min_note_frames)) {
                    ahead_v.clear();
                    int dep_cnt = 0;
                    const float dep_thresh = 0.68f * eff_jump;
                    for (int j = k; j < ahead_hi; ++j) {
                        float mv = med_midi[static_cast<size_t>(j)];
                        ahead_v.push_back(mv);
                        if (std::fabs(mv - cur_core) >= dep_thresh) ++dep_cnt;
                    }
                    float ahead_med = median_of_vec(ahead_v);
                    float frac_dep = static_cast<float>(dep_cnt) / static_cast<float>(ahead_hi - k);
                    if (std::fabs(ahead_med - cur_core) >= eff_jump && frac_dep >= 0.75f) {
                        // Ensure current frame has crossed halfway toward the new pitch (sharp boundary!)
                        float d_to_ahead = std::fabs(med_midi[static_cast<size_t>(k)] - ahead_med);
                        float d_to_cur = std::fabs(med_midi[static_cast<size_t>(k)] - cur_core);
                        if (d_to_ahead <= d_to_cur) {
                            RawSeg seg;
                            seg.f0 = cur_start;
                            seg.f1 = k;
                            seg.core_midi = compute_note_pitch(f0_midi, seg.f0, seg.f1,
                                                               opts.scoop_trim_head_ms, opts.scoop_trim_tail_ms,
                                                               &seg.pitch_std);
                            seg.had_energy_split = false;
                            raw_segs.push_back(seg);
                            cur_start = k;
                            run_peak = rdb;
                            val_min = rdb;
                            val_len = 0;
                            in_val = false;
                            continue;
                        }
                    }
                }

                // Check B: Syllable-aware re-attack splitting (decaying peak kills vowel-fade false splits!)
                constexpr float dip_req = 7.5f;
                constexpr float rise_req = 5.0f;
                if (!in_val) {
                    run_peak = std::max(rdb, run_peak - 0.12f); // 24 dB/s decay
                    if (rdb <= run_peak - dip_req) {
                        in_val = true;
                        val_min = rdb;
                        val_len = 1;
                    }
                } else {
                    val_min = std::min(val_min, rdb);
                    if (rdb <= run_peak - (dip_req * 0.55f)) {
                        ++val_len;
                    } else if (val_len >= 3 && (rdb - val_min) >= rise_req) {
                        float local_flux = 0.0f;
                        for (int jf = std::max(0, k - 4); jf <= std::min(n_frames - 1, k + 4); ++jf) {
                            local_flux = std::max(local_flux, superflux[static_cast<size_t>(jf)]);
                        }
                        bool ok_split = (local_flux >= flux_thresh) || ((run_peak - val_min) >= 12.0f);
                        if (ok_split) {
                            RawSeg seg;
                            seg.f0 = cur_start;
                            seg.f1 = k;
                            seg.core_midi = compute_note_pitch(f0_midi, seg.f0, seg.f1,
                                                               opts.scoop_trim_head_ms, opts.scoop_trim_tail_ms,
                                                               &seg.pitch_std);
                            seg.had_energy_split = true;
                            raw_segs.push_back(seg);
                            cur_start = k;
                            run_peak = rdb;
                            val_min = rdb;
                            val_len = 0;
                            in_val = false;
                            continue;
                        } else {
                            in_val = false;
                            run_peak = rdb;
                        }
                    } else if (rdb > run_peak - (dip_req * 0.35f)) {
                        in_val = false;
                        run_peak = std::max(rdb, run_peak - 0.12f);
                    }
                }
            } else {
                run_peak = std::max(rdb, run_peak - 0.12f);
            }
        }

        if (span_end > cur_start) {
            RawSeg seg;
            seg.f0 = cur_start;
            seg.f1 = span_end;
            seg.core_midi = compute_note_pitch(f0_midi, seg.f0, seg.f1,
                                               opts.scoop_trim_head_ms, opts.scoop_trim_tail_ms,
                                               &seg.pitch_std);
            raw_segs.push_back(seg);
        }
    }

    // 5. Stage 4: Micro-blip drop (< min_note_ms) & iterative scoop/transition-blip absorption (<= 130 ms)
    std::vector<RawSeg> clean_segs;
    clean_segs.reserve(raw_segs.size());
    for (const auto& seg : raw_segs) {
        int len = seg.f1 - seg.f0;
        if (len < min_note_frames) {
            if (!clean_segs.empty() && (seg.f0 - clean_segs.back().f1) <= 6 &&
                std::fabs(seg.core_midi - clean_segs.back().core_midi) < 1.35f) {
                clean_segs.back().f1 = seg.f1;
                clean_segs.back().core_midi = compute_note_pitch(f0_midi, clean_segs.back().f0, clean_segs.back().f1,
                                                                 opts.scoop_trim_head_ms, opts.scoop_trim_tail_ms,
                                                                 &clean_segs.back().pitch_std);
            }
            continue;
        }
        clean_segs.push_back(seg);
    }

    if (opts.absorb_transition_ms > 0.0 && clean_segs.size() >= 2) {
        const int absorb_f = std::max(4, static_cast<int>(std::round(opts.absorb_transition_ms / (HOP_SEC * 1000.0))));
        auto med_slice = [&](int a, int b) -> float {
            std::vector<float> tmp_v;
            tmp_v.reserve(static_cast<size_t>(std::max(1, b - a)));
            for (int j = a; j < b; ++j) tmp_v.push_back(med_midi[static_cast<size_t>(j)]);
            return median_of_vec(tmp_v);
        };
        bool changed = true;
        while (changed && clean_segs.size() >= 2) {
            changed = false;
            std::vector<RawSeg> next_segs;
            next_segs.reserve(clean_segs.size());
            size_t i = 0;
            while (i < clean_segs.size()) {
                auto s = clean_segs[i];
                int L = s.f1 - s.f0;
                // Case 1: Leading monotonic onset scoop into >= 2x longer note (gap <= 20 ms, <= 2.5st)
                if (i + 1 < clean_segs.size()) {
                    auto& nxt = clean_segs[i + 1];
                    int nL = nxt.f1 - nxt.f0;
                    int gap_n = nxt.f0 - s.f1;
                    if (L <= absorb_f && nL >= std::max(min_note_frames * 2, L * 2) &&
                        gap_n <= 4 && std::fabs(s.core_midi - nxt.core_midi) <= 2.5f && !s.had_energy_split) {
                        float p_st = med_slice(s.f0, std::min(s.f1, s.f0 + 4));
                        float p_en = med_slice(std::max(s.f0, s.f1 - 4), s.f1);
                        if (std::fabs(p_en - nxt.core_midi) < std::fabs(p_st - nxt.core_midi) + 0.35f ||
                            L <= min_note_frames + 3) {
                            nxt.f0 = s.f0;
                            nxt.core_midi = compute_note_pitch(f0_midi, nxt.f0, nxt.f1,
                                                               opts.scoop_trim_head_ms, opts.scoop_trim_tail_ms,
                                                               &nxt.pitch_std);
                            changed = true;
                            ++i;
                            continue;
                        }
                    }
                }
                // Case 2: Trailing release droop after >= 2x longer note (gap <= 30 ms, <= 1.35st)
                if (!next_segs.empty()) {
                    auto& prv = next_segs.back();
                    int pL = prv.f1 - prv.f0;
                    int gap_p = s.f0 - prv.f1;
                    if (L <= absorb_f && pL >= std::max(min_note_frames * 2, L * 2) &&
                        gap_p <= 6 && std::fabs(s.core_midi - prv.core_midi) <= 1.35f && !prv.had_energy_split) {
                        prv.f1 = s.f1;
                        prv.core_midi = compute_note_pitch(f0_midi, prv.f0, prv.f1,
                                                           opts.scoop_trim_head_ms, opts.scoop_trim_tail_ms,
                                                           &prv.pitch_std);
                        changed = true;
                        ++i;
                        continue;
                    }
                }
                // Case 3: Mid-glide bridge strictly between prev & next (gap <= 20 ms each side)
                if (!next_segs.empty() && i + 1 < clean_segs.size()) {
                    auto& prv = next_segs.back();
                    auto& nxt = clean_segs[i + 1];
                    if (L <= absorb_f && (s.f0 - prv.f1) <= 4 && (nxt.f0 - s.f1) <= 4) {
                        float lo_p = std::min(prv.core_midi, nxt.core_midi);
                        float hi_p = std::max(prv.core_midi, nxt.core_midi);
                        if (s.core_midi >= lo_p - 0.3f && s.core_midi <= hi_p + 0.3f && (hi_p - lo_p) >= 1.5f) {
                            int mid_f = (s.f0 + s.f1) / 2;
                            prv.f1 = mid_f;
                            prv.core_midi = compute_note_pitch(f0_midi, prv.f0, prv.f1,
                                                               opts.scoop_trim_head_ms, opts.scoop_trim_tail_ms,
                                                               &prv.pitch_std);
                            nxt.f0 = mid_f;
                            nxt.core_midi = compute_note_pitch(f0_midi, nxt.f0, nxt.f1,
                                                               opts.scoop_trim_head_ms, opts.scoop_trim_tail_ms,
                                                               &nxt.pitch_std);
                            changed = true;
                            ++i;
                            continue;
                        }
                    }
                }
                next_segs.push_back(s);
                ++i;
            }
            clean_segs.swap(next_segs);
        }
    }

    const double bpm = std::max(40.0, opts.bpm);
    const double spb = 60.0 / bpm;

    // Compute take's overall voiced median pitch for isolated harmonic-spike guarding
    std::vector<float> all_voiced_m;
    all_voiced_m.reserve(static_cast<size_t>(n_frames));
    for (int fi = 0; fi < n_frames; ++fi) {
        if (voiced[static_cast<size_t>(fi)] && f0_midi[static_cast<size_t>(fi)] > 24.0f) {
            all_voiced_m.push_back(f0_midi[static_cast<size_t>(fi)]);
        }
    }
    const bool has_any_voiced = !all_voiced_m.empty();
    const float take_voiced_med_midi = has_any_voiced ? median_of_vec(all_voiced_m) : 60.0f;

    // Guard genuine isolated +12st tracker spikes (> take_med + 11.5st) without folding real D4-C5 singing
    if (!opts.fold_to_vocal_profile && has_any_voiced) {
        for (size_t i = 0; i < clean_segs.size(); ++i) {
            auto& seg = clean_segs[i];
            if (seg.core_midi > take_voiced_med_midi + 11.5f && (seg.core_midi - 12.0f) >= 36.0f) {
                int len = seg.f1 - seg.f0;
                bool prev_supports = (i > 0 && std::fabs(clean_segs[i - 1].core_midi - seg.core_midi) <= 4.5f);
                bool next_supports = (i + 1 < clean_segs.size() && std::fabs(clean_segs[i + 1].core_midi - seg.core_midi) <= 4.5f);
                if (len <= 90 && !prev_supports && !next_supports) {
                    seg.core_midi -= 12.0f;
                }
            }
        }
    }

    // Stage 5: SoftScaleBias + 22-cent consecutive-note hysteresis (NO default D4 octave folding!)
    auto snap_soft_bias = [&](float p) -> float {
        float ch = std::round(p);
        if (opts.scale_kind == SCALE_CHROMATIC) return ch;
        float sc_of_ch = nova_align_snap_midi(ch, opts.key_root_pc, opts.scale_kind);
        if (std::fabs(sc_of_ch - ch) < 0.1f) {
            return ch; // nearest chromatic pitch is already in-scale
        }
        // Keep chromatic pitch when solidly centered (protects blue notes AND wrong DAW key!)
        if (std::fabs(p - ch) <= opts.soft_bias_keep_st) {
            return ch;
        }
        // Ambiguous 0.35..0.50st crack: nudge to adjacent scale tone within max_pull_st (0.62st)
        float sc = nova_align_snap_midi(p, opts.key_root_pc, opts.scale_kind);
        if (std::fabs(sc - p) <= opts.soft_bias_max_pull_st) {
            return sc;
        }
        return ch;
    };

    auto quantize_pitch = [&](float p, bool has_prev_q, float prev_q) -> float {
        const float floor_m = static_cast<float>(opts.profile_floor_midi);
        const float soft_ceil = static_cast<float>(opts.profile_soft_ceiling_midi);
        if (opts.fold_to_vocal_profile && soft_ceil >= floor_m) {
            while (p > soft_ceil + 0.5f && (p - 12.0f) >= floor_m && take_voiced_med_midi < 66.0f) {
                p -= 12.0f;
            }
            while (p < floor_m - 1.0f && (p + 12.0f) <= soft_ceil) {
                p += 12.0f;
            }
        }
        float q = 0.0f;
        if (!opts.snap_to_scale) {
            q = std::round(p);
        } else if (opts.strict_scale_snap) {
            q = nova_align_snap_midi(p, opts.key_root_pc, opts.scale_kind);
        } else {
            q = snap_soft_bias(p);
        }
        // 22-cent consecutive-note hysteresis lock (prevents semitone boundary chatter)
        if (has_prev_q && opts.hysteresis_st > 0.0f && std::fabs(q - prev_q) <= 1.5f) {
            if (std::fabs(p - q) + opts.hysteresis_st >= std::fabs(p - prev_q)) {
                q = prev_q;
            }
        }
        if (opts.fold_to_vocal_profile && soft_ceil >= floor_m && take_voiced_med_midi < 66.0f && q > soft_ceil) {
            if (q - 12.0f >= floor_m) {
                q -= 12.0f;
            } else {
                q = soft_ceil;
                if (opts.snap_to_scale) {
                    for (int step = 0; step < 12; ++step) {
                        float cand = nova_align_snap_midi(soft_ceil - static_cast<float>(step), opts.key_root_pc, opts.scale_kind);
                        if (cand <= soft_ceil && cand >= floor_m) { q = cand; break; }
                    }
                }
            }
        }
        return std::clamp(q, 36.0f, 84.0f);
    };

    // 5b. Fast Exact CTC Word-Timing Path (when external forced-alignment word timings are supplied!)
    std::vector<ExternalWordTiming> valid_ctc;
    if (opts.map_existing_lyrics && !opts.external_word_timings.empty()) {
        int short_collapsed = 0;
        for (const auto& wt : opts.external_word_timings) {
            if (is_midi_note_placeholder(wt.word)) continue;
            valid_ctc.push_back(wt);
            if ((wt.end_beat - wt.start_beat) < 0.10) ++short_collapsed;
        }
        const bool too_collapsed = !valid_ctc.empty() &&
            (static_cast<double>(short_collapsed) / static_cast<double>(valid_ctc.size()) > 0.60);
        if (valid_ctc.size() < 2 || too_collapsed || !has_any_voiced) {
            valid_ctc.clear(); // Reject collapsed/placeholder/silent CTC timings -> fall through cleanly
        }
    }

    if (opts.map_existing_lyrics && !valid_ctc.empty()) {
        int span_voiced_hits = 0;
        auto extract_pitch_for_span = [&](double s_beat, double e_beat, float fallback_midi, bool& out_vib) -> float {
            double s_sec = std::max(0.0, (s_beat - opts.start_beat) * spb);
            double e_sec = std::max(s_sec + 0.04, (e_beat - opts.start_beat) * spb);
            int f0 = std::clamp(static_cast<int>(std::floor((s_sec * SAMPLE_RATE - FFT_SIZE * 0.5) / HOP_SAMPLES)), 0, std::max(0, n_frames - 1));
            int f1 = std::clamp(static_cast<int>(std::ceil((e_sec * SAMPLE_RATE - FFT_SIZE * 0.5) / HOP_SAMPLES)), f0 + 1, n_frames);
            float pstd = 0.0f;
            float p = compute_note_pitch(f0_midi, f0, f1, opts.scoop_trim_head_ms, opts.scoop_trim_tail_ms, &pstd);
            if (p <= 24.0f) {
                int wf0 = std::max(0, f0 - 12);
                int wf1 = std::min(n_frames, f1 + 12);
                p = compute_note_pitch(f0_midi, wf0, wf1, opts.scoop_trim_head_ms, opts.scoop_trim_tail_ms, &pstd);
            }
            if (p > 24.0f) {
                ++span_voiced_hits;
            } else {
                p = fallback_midi;
            }
            out_vib = ((e_beat - s_beat) >= 1.0 && pstd >= 0.18f);
            return quantize_pitch(p, false, 0.0f);
        };

        float last_midi = take_voiced_med_midi;
        VocalPhrase cur_ph;
        cur_ph.id = "ph_1";
        cur_ph.section = valid_ctc.front().section.empty() ? "verse" : valid_ctc.front().section;
        int next_word_id = 0;
        int prev_src_ph = valid_ctc.front().phrase_idx;
        int total_notes = 0;

        for (size_t wi = 0; wi < valid_ctc.size(); ++wi) {
            const auto& wt = valid_ctc[wi];
            double sb = std::max(0.0, wt.start_beat);
            double eb = std::max(sb + 0.125, wt.end_beat);

            bool start_new = false;
            double gap_b = 0.0;
            if (!cur_ph.syllables.empty()) {
                double prev_end = cur_ph.syllables.back().p_center_beat + cur_ph.syllables.back().duration_beats;
                gap_b = sb - prev_end;
                bool src_ph_changed = (wt.phrase_idx >= 0 && prev_src_ph >= 0 && wt.phrase_idx != prev_src_ph);
                if (gap_b >= opts.phrase_gap_beats || src_ph_changed) {
                    cur_ph.syllables.back().breath_after_beats = static_cast<float>(std::max(0.0, gap_b));
                    start_new = true;
                }
            }
            if (start_new) {
                rebuild_phrase_metadata(cur_ph);
                res.layer.phrases.push_back(std::move(cur_ph));
                cur_ph = VocalPhrase{};
                cur_ph.id = "ph_" + std::to_string(res.layer.phrases.size() + 1);
                cur_ph.section = wt.section.empty() ? "verse" : wt.section;
                next_word_id = 0;
            }
            prev_src_ph = wt.phrase_idx;

            bool vib = false;
            float pitch = extract_pitch_for_span(sb, eb, last_midi, vib);
            last_midi = pitch;

            VocalSyllable sy;
            sy.text = strip_edge_hyphens(wt.word);
            if (sy.text.empty()) sy.text = wt.word;
            sy.p_center_beat = sb;
            sy.duration_beats = std::max(0.125, eb - sb);
            sy.midi_pitch = pitch;
            sy.vibrato_target = vib;
            sy.word_idx = next_word_id++;
            sy.syl_idx = 0;
            sy.stress = (cur_ph.syllables.empty() || sy.duration_beats >= 0.65) ? 1 : 0;
            sy.pre_beat_offset_ms = compute_pre_beat_offset_ms_for_text(sy.text, &sy.onset_c);
            cur_ph.syllables.push_back(std::move(sy));
            ++total_notes;
            ++res.lyrics_mapped;
        }
        if (!cur_ph.syllables.empty()) {
            rebuild_phrase_metadata(cur_ph);
            res.layer.phrases.push_back(std::move(cur_ph));
        }

        if (span_voiced_hits == 0) {
            // Silent CTC span — discard blindly stamped pitches and fall through to DP
            res.layer.phrases.clear();
            res.lyrics_mapped = 0;
        } else {
            // Merge any tiny trailing 1-word orphan phrase back into previous phrase if close enough
            if (res.layer.phrases.size() >= 2 && res.layer.phrases.back().syllables.size() <= 1) {
                auto& prev_p = res.layer.phrases[res.layer.phrases.size() - 2];
                auto& last_p = res.layer.phrases.back();
                if (!prev_p.syllables.empty() && prev_p.syllables.size() < 20 && !last_p.syllables.empty()) {
                    double gap = last_p.syllables.front().p_center_beat -
                                 (prev_p.syllables.back().p_center_beat + prev_p.syllables.back().duration_beats);
                    if (gap < opts.phrase_gap_beats * 1.4) {
                        int base_w = prev_p.syllables.back().word_idx + 1;
                        for (auto& s : last_p.syllables) { s.word_idx = base_w++; prev_p.syllables.push_back(std::move(s)); }
                        rebuild_phrase_metadata(prev_p);
                        res.layer.phrases.pop_back();
                    }
                }
            }

            res.ok = !res.layer.phrases.empty();
            res.align_engine = "mms_fa";
            res.notes_detected = total_notes;
            res.phrases_created = static_cast<int>(res.layer.phrases.size());
            char mb[160];
            std::snprintf(mb, sizeof(mb),
                          "Audio -> Guide (CTC): %d words across %d phrase(s) (%s).",
                          res.notes_detected, res.phrases_created,
                          opts.snap_to_scale ? "key-snapped" : "chromatic");
            res.message = mb;
            return res;
        }
    }

    if (clean_segs.empty()) {
        res.ok = false;
        res.message = "No sustained vocal notes (>= 120 ms) detected in audio.";
        return res;
    }

    // 6. Stage 5 Post-Quantization Same-Pitch Merge (<= 80 ms / 16 frames unless had_energy_split) + Onset Comp (-10 ms)
    const int post_gap_frames = std::max(1, static_cast<int>(std::round(opts.post_merge_gap_ms / (HOP_SEC * 1000.0))));
    struct QuantSeg {
        int f0 = 0;
        int f1 = 0;
        float raw_core = 60.0f;
        float quant_midi = 60.0f;
        float pitch_std = 0.0f;
        bool had_energy_split = false;
    };
    std::vector<QuantSeg> qsegs;
    qsegs.reserve(clean_segs.size());
    for (const auto& seg : clean_segs) {
        bool has_prev_q = (!qsegs.empty() && (seg.f0 - qsegs.back().f1) <= post_gap_frames);
        float prev_q = has_prev_q ? qsegs.back().quant_midi : 0.0f;
        float qm = quantize_pitch(seg.core_midi, has_prev_q, prev_q);
        if (!qsegs.empty()) {
            auto& prv = qsegs.back();
            int gap_f = seg.f0 - prv.f1;
            if (std::fabs(qm - prv.quant_midi) < 0.5f && gap_f <= post_gap_frames && !prv.had_energy_split) {
                prv.f1 = seg.f1;
                prv.raw_core = compute_note_pitch(f0_midi, prv.f0, prv.f1,
                                                  opts.scoop_trim_head_ms, opts.scoop_trim_tail_ms,
                                                  &prv.pitch_std);
                prv.quant_midi = quantize_pitch(prv.raw_core, false, 0.0f);
                prv.had_energy_split = seg.had_energy_split;
                continue;
            }
        }
        qsegs.push_back({seg.f0, seg.f1, seg.core_midi, qm, seg.pitch_std, seg.had_energy_split});
    }

    struct DetNote {
        double start_beat = 0.0;
        double duration_beats = 0.5;
        float midi_pitch = 60.0f;
        bool vibrato = false;
        double prev_gap_beats = 0.0;
        bool has_cons_onset = false;
        float mean_rms_norm = 0.5f;
        bool is_phrase_start = false;
    };
    std::vector<DetNote> notes;
    notes.reserve(qsegs.size());
    float max_note_rms_db = -90.0f;
    std::vector<float> note_rms_dbs(qsegs.size(), -40.0f);
    for (size_t idx = 0; idx < qsegs.size(); ++idx) {
        const auto& seg = qsegs[idx];
        double rsum = 0.0;
        int rcnt = 0;
        for (int k = seg.f0; k < seg.f1 && k < n_frames; ++k) {
            rsum += tmp.rms_db[static_cast<size_t>(k)];
            ++rcnt;
        }
        note_rms_dbs[idx] = (rcnt > 0) ? static_cast<float>(rsum / rcnt) : -40.0f;
        max_note_rms_db = std::max(max_note_rms_db, note_rms_dbs[idx]);
    }
    const double onset_comp_sec = std::max(0.0, opts.onset_comp_ms) * 0.001;
    for (size_t idx = 0; idx < qsegs.size(); ++idx) {
        const auto& seg = qsegs[idx];
        double start_sec = (static_cast<double>(seg.f0) * HOP_SAMPLES + static_cast<double>(FFT_SIZE) * 0.5) / static_cast<double>(SAMPLE_RATE);
        if (seg.f0 == 0 || !voiced[static_cast<size_t>(seg.f0 - 1)]) {
            start_sec = std::max(0.0, start_sec - onset_comp_sec);
        }
        if (!notes.empty()) {
            double prev_end_sec = (notes.back().start_beat + notes.back().duration_beats - opts.start_beat) * spb;
            if (start_sec < prev_end_sec) start_sec = prev_end_sec;
        }
        double end_sec = (static_cast<double>(seg.f1) * HOP_SAMPLES + static_cast<double>(FFT_SIZE) * 0.5) / static_cast<double>(SAMPLE_RATE);
        double sb = std::max(0.0, opts.start_beat + start_sec / spb);
        double eb = std::max(sb + 0.125, opts.start_beat + end_sec / spb);

        DetNote dn;
        dn.start_beat = sb;
        dn.duration_beats = std::max(0.125, eb - sb);
        dn.midi_pitch = seg.quant_midi;
        dn.vibrato = (dn.duration_beats >= 1.0 && seg.pitch_std >= 0.18f);
        dn.prev_gap_beats = notes.empty() ? 99.0 : std::max(0.0, sb - (notes.back().start_beat + notes.back().duration_beats));
        dn.is_phrase_start = notes.empty() || (dn.prev_gap_beats >= opts.phrase_gap_beats);
        for (int k = std::max(0, seg.f0 - 6); k <= std::min(n_frames - 1, seg.f0); ++k) {
            if (tmp.zones[static_cast<size_t>(k)] == ZONE_CONSONANT) { dn.has_cons_onset = true; break; }
        }
        dn.mean_rms_norm = std::clamp(1.0f - (max_note_rms_db - note_rms_dbs[idx]) / 24.0f, 0.0f, 1.0f);
        notes.push_back(dn);
    }

    // 7. C++20 Monotone DP Lyric-to-Sung-Note Forced Alignment (Needleman-Wunsch with breath, consonant, stress & melisma costs!)
    struct SrcSyl {
        std::string text;
        std::string section;
        double orig_beat = 0.0;
        float expected_midi = 0.0f;
        int stress = 0;
        bool has_cons_onset = false;
        bool is_phrase_start = false;
        std::string vowel;
        std::string vowel_mod_hint;
        int orig_word_idx = 0;
        int orig_syl_idx = 0;
        int orig_phrase_idx = 0;
    };
    std::vector<SrcSyl> src_syls;
    if (opts.map_existing_lyrics && existing_lyrics_source) {
        double prev_s_end = -1e9;
        for (int pi = 0; pi < static_cast<int>(existing_lyrics_source->phrases.size()); ++pi) {
            const auto& ph = existing_lyrics_source->phrases[static_cast<size_t>(pi)];
            bool first_in_ph = true;
            for (const auto& sy : ph.syllables) {
                if (sy.text.empty()) continue;
                SrcSyl ss;
                ss.text = sy.text;
                ss.section = ph.section;
                ss.orig_beat = sy.p_center_beat;
                ss.expected_midi = sy.midi_pitch;
                ss.stress = sy.stress;
                ss.has_cons_onset = (compute_pre_beat_offset_ms_for_text(sy.text) >= 35.0f);
                ss.is_phrase_start = first_in_ph || ((sy.p_center_beat - prev_s_end) >= opts.phrase_gap_beats);
                first_in_ph = false;
                prev_s_end = sy.p_center_beat + std::max(0.125, sy.duration_beats);
                ss.vowel = sy.vowel;
                ss.vowel_mod_hint = sy.vowel_mod_hint;
                ss.orig_word_idx = sy.word_idx;
                ss.orig_syl_idx = sy.syl_idx;
                ss.orig_phrase_idx = pi;
                src_syls.push_back(std::move(ss));
            }
        }
    }

    // Solve optimal monotone alignment: aligned_syl[ni] >= 0 maps note ni to src_syls[idx]; -1 = melisma "-"; -2 = insertion/unmapped
    std::vector<int> aligned_syl(notes.size(), -2);
    if (!src_syls.empty()) {
        const size_t M = notes.size();
        const size_t K = src_syls.size();

        // Robust nearest-anchor median offset: pair each detected phrase start with its nearest expected phrase start within +/- 6 beats
        std::vector<double> n_starts, s_starts;
        for (const auto& n : notes) if (n.is_phrase_start) n_starts.push_back(n.start_beat);
        for (const auto& s : src_syls) if (s.is_phrase_start) s_starts.push_back(s.orig_beat);
        double delta_b = 0.0;
        if (!n_starts.empty() && !s_starts.empty()) {
            std::vector<double> diffs;
            for (double ns : n_starts) {
                double best_abs = 6.01;
                double best_d = 0.0;
                for (double ss : s_starts) {
                    double d = ns - ss;
                    if (std::fabs(d) < best_abs) {
                        best_abs = std::fabs(d);
                        best_d = d;
                    }
                }
                if (best_abs <= 6.0) diffs.push_back(best_d);
            }
            if (diffs.size() >= 2) {
                std::sort(diffs.begin(), diffs.end());
                delta_b = std::clamp(diffs[diffs.size() / 2], -3.0, 3.0);
            } else if (diffs.size() == 1 && std::fabs(diffs[0]) <= 2.5) {
                delta_b = diffs[0];
            }
        }

        constexpr float INF_C = 1e9f;
        const size_t cols = K + 1;
        std::vector<float> dp((M + 1) * cols, INF_C);
        std::vector<uint8_t> bt((M + 1) * cols, 0);

        dp[0] = 0.0f;
        for (size_t j = 1; j <= K; ++j) {
            // Only allow cheap phrase-prefix skip if the recording genuinely begins AFTER that earlier phrase (> 2.0b later)!
            bool audio_starts_after = (!notes.empty() && notes[0].start_beat > (src_syls[j - 1].orig_beat + delta_b + 2.0));
            dp[j] = (audio_starts_after && src_syls[j - 1].is_phrase_start)
                ? (0.18f * static_cast<float>(src_syls[j - 1].orig_phrase_idx + 1))
                : (0.55f * static_cast<float>(j));
            bt[j] = 4;
        }
        for (size_t i = 1; i <= M; ++i) {
            dp[i * cols + 0] = dp[(i - 1) * cols + 0] + 1.25f;
            bt[i * cols + 0] = 3;
        }

        for (size_t i = 1; i <= M; ++i) {
            const auto& N = notes[i - 1];
            for (size_t j = 1; j <= K; ++j) {
                const auto& S = src_syls[j - 1];
                float best = INF_C;
                uint8_t best_op = 1;

                // 1) 1-to-1 Match (i-1, j-1) -> (i, j)
                {
                    float w_ph = (N.is_phrase_start == S.is_phrase_start) ? 0.0f : 1.35f;
                    float pre_ms = compute_pre_beat_offset_ms_for_text(S.text);
                    float w_cons = (N.has_cons_onset && S.has_cons_onset) ? -0.35f
                                 : ((!N.has_cons_onset && pre_ms >= 60.0f) ? 0.45f : 0.0f);
                    float target_dur_norm = (S.stress == 1) ? 1.1f : 0.55f;
                    float dur_norm = std::clamp(static_cast<float>(N.duration_beats / 0.65), 0.0f, 1.5f);
                    float w_str = 0.55f * std::fabs(dur_norm - target_dur_norm)
                                + 0.25f * ((S.stress == 1) ? (1.0f - N.mean_rms_norm) : 0.0f);
                    float w_time = 0.85f * static_cast<float>(std::min(5.0, std::fabs(N.start_beat - (S.orig_beat + delta_b)) / 1.0));
                    float w_dir = 0.0f;
                    if (i > 1 && j > 1 && S.expected_midi > 12.0f && src_syls[j - 2].expected_midi > 12.0f) {
                        float dn_m = N.midi_pitch - notes[i - 2].midi_pitch;
                        float ds_m = S.expected_midi - src_syls[j - 2].expected_midi;
                        if (dn_m * ds_m > 0.25f) w_dir = -0.12f;
                    }
                    float c = dp[(i - 1) * cols + (j - 1)] + std::max(0.0f, w_ph + w_cons + w_str + w_time + w_dir);
                    if (c < best) { best = c; best_op = 1; }
                }

                // 2) Melisma / Slurred Continuation (i-1, j) -> (i, j)
                {
                    float c = dp[(i - 1) * cols + j] + 1.55f
                            + (N.has_cons_onset ? 2.5f : 0.0f)
                            + (N.is_phrase_start ? 3.5f : 0.0f)
                            + ((N.prev_gap_beats > 0.25) ? 2.5f : 0.0f)
                            + ((N.duration_beats > 0.45) ? 1.0f : 0.0f);
                    if (c < best) { best = c; best_op = 2; }
                }

                // 3) Note Insertion / Pickup / Ad-Lib (i-1, j) -> (i, j)
                {
                    float c = dp[(i - 1) * cols + j] + ((N.is_phrase_start || i == M) ? 1.15f : 1.75f);
                    if (c < best) { best = c; best_op = 3; }
                }

                // 4) Syllable Skip (i, j-1) -> (i, j)
                {
                    float c = dp[i * cols + (j - 1)] + ((S.stress == 0 && !S.is_phrase_start) ? 1.45f : 2.15f);
                    if (c < best) { best = c; best_op = 4; }
                }

                dp[i * cols + j] = best;
                bt[i * cols + j] = best_op;
            }
        }

        size_t best_j = K;
        float best_end = INF_C;
        for (size_t j = 1; j <= K; ++j) {
            if (dp[M * cols + j] < best_end) {
                best_end = dp[M * cols + j];
                best_j = j;
            }
        }
        size_t ci = M, cj = best_j;
        while (ci > 0) {
            uint8_t op = bt[ci * cols + cj];
            if (op == 1 && cj > 0) {
                aligned_syl[ci - 1] = static_cast<int>(cj - 1);
                --ci; --cj;
            } else if (op == 2) {
                aligned_syl[ci - 1] = -1;
                --ci;
            } else if (op == 4 && cj > 0) {
                --cj;
            } else {
                aligned_syl[ci - 1] = -2;
                --ci;
            }
        }
    }

    // 8. Group consecutive notes separated by >= phrase_gap_beats into clean VocalPhrases
    VocalPhrase cur_ph;
    cur_ph.id = "ph_1";
    cur_ph.section = "verse";
    for (int idx : aligned_syl) {
        if (idx >= 0 && !src_syls[static_cast<size_t>(idx)].section.empty()) {
            cur_ph.section = src_syls[static_cast<size_t>(idx)].section;
            break;
        }
    }
    int next_word_id = 0;
    int prev_src_phrase = -1;
    int prev_src_word = -1;
    int mapped_word_id = -1;

    for (size_t ni = 0; ni < notes.size(); ++ni) {
        const auto& dn = notes[ni];
        bool start_new_phrase = false;
        double gap_b = 0.0;
        if (!cur_ph.syllables.empty()) {
            const auto& prev_sy = cur_ph.syllables.back();
            double prev_end = prev_sy.p_center_beat + prev_sy.duration_beats;
            gap_b = dn.start_beat - prev_end;
            double ph_span = (dn.start_beat + dn.duration_beats) - cur_ph.syllables.front().p_center_beat;
            size_t rem_notes = notes.size() - ni;
            bool soft_len_break = (cur_ph.syllables.size() >= 18 && rem_notes >= 3 && gap_b >= 0.35);
            bool hard_len_break = (cur_ph.syllables.size() >= 22 && rem_notes >= 3);
            if (gap_b >= opts.phrase_gap_beats || soft_len_break || hard_len_break || (ph_span > 16.0 && rem_notes >= 3)) {
                cur_ph.syllables.back().breath_after_beats = static_cast<float>(std::max(0.0, gap_b));
                start_new_phrase = true;
            }
        }
        if (start_new_phrase) {
            rebuild_phrase_metadata(cur_ph);
            res.layer.phrases.push_back(std::move(cur_ph));
            cur_ph = VocalPhrase{};
            cur_ph.id = "ph_" + std::to_string(res.layer.phrases.size() + 1);
            cur_ph.section = "verse";
            next_word_id = 0;
            prev_src_phrase = -1;
            prev_src_word = -1;
            mapped_word_id = -1;
        }

        VocalSyllable sy;
        sy.p_center_beat = dn.start_beat;
        sy.duration_beats = dn.duration_beats;
        sy.midi_pitch = dn.midi_pitch;
        sy.vibrato_target = dn.vibrato;

        int mapped_idx = aligned_syl[ni];
        if (mapped_idx >= 0 && mapped_idx < static_cast<int>(src_syls.size())) {
            const auto& ss = src_syls[static_cast<size_t>(mapped_idx)];
            sy.text = ss.text;
            sy.stress = ss.stress;
            sy.vowel = ss.vowel;
            sy.vowel_mod_hint = ss.vowel_mod_hint;
            if (cur_ph.syllables.empty() && !ss.section.empty()) cur_ph.section = ss.section;
            if (ss.orig_phrase_idx == prev_src_phrase && ss.orig_word_idx == prev_src_word && mapped_word_id >= 0) {
                sy.word_idx = mapped_word_id;
                sy.syl_idx = cur_ph.syllables.empty() ? 0 : (cur_ph.syllables.back().syl_idx + 1);
            } else {
                mapped_word_id = next_word_id++;
                sy.word_idx = mapped_word_id;
                sy.syl_idx = 0;
            }
            prev_src_phrase = ss.orig_phrase_idx;
            prev_src_word = ss.orig_word_idx;
            ++res.lyrics_mapped;
        } else if ((mapped_idx == -1 || (opts.map_existing_lyrics && !src_syls.empty())) && !cur_ph.syllables.empty()) {
            // In lyric-mapping mode, treat extra/unmapped vocal sub-notes strictly as melisma sustain "-"
            // (never splicing raw MIDI note labels like "G3" into English lyrics or splitting multi-syllable words!)
            sy.text = "-";
            sy.word_idx = cur_ph.syllables.back().word_idx;
            sy.syl_idx = cur_ph.syllables.back().syl_idx + 1;
            sy.stress = 0;
        } else {
            if (!opts.default_hum_label.empty()) {
                sy.text = strip_edge_hyphens(opts.default_hum_label);
                if (sy.text.empty()) sy.text = opts.default_hum_label;
            } else {
                int mi = static_cast<int>(std::round(dn.midi_pitch));
                char nb[12];
                std::snprintf(nb, sizeof(nb), "%s%d", note_name_pc(mi), (mi / 12) - 1);
                sy.text = nb;
            }
            sy.display_text = sy.text;
            sy.is_stutter_hit = false;
            sy.is_melisma = false;
            sy.word_idx = next_word_id++;
            sy.syl_idx = 0;
            sy.stress = (cur_ph.syllables.empty() ? 1 : 0);
        }
        sy.pre_beat_offset_ms = compute_pre_beat_offset_ms_for_text(sy.text, &sy.onset_c);
        cur_ph.syllables.push_back(std::move(sy));
    }

    if (!cur_ph.syllables.empty()) {
        rebuild_phrase_metadata(cur_ph);
        res.layer.phrases.push_back(std::move(cur_ph));
    }

    // Merge tiny trailing 1-syllable orphan phrase into previous phrase ONLY if not separated by a real breath gap
    if (res.layer.phrases.size() >= 2 && res.layer.phrases.back().syllables.size() <= 1) {
        auto& prev_p = res.layer.phrases[res.layer.phrases.size() - 2];
        auto& last_p = res.layer.phrases.back();
        if (!prev_p.syllables.empty() && prev_p.syllables.size() < 20 && !last_p.syllables.empty()) {
            double gap = last_p.syllables.front().p_center_beat -
                         (prev_p.syllables.back().p_center_beat + prev_p.syllables.back().duration_beats);
            if (gap < opts.phrase_gap_beats) {
                int base_w = prev_p.syllables.back().word_idx + 1;
                for (auto& s : last_p.syllables) {
                    s.word_idx = base_w++;
                    prev_p.syllables.push_back(std::move(s));
                }
                rebuild_phrase_metadata(prev_p);
                res.layer.phrases.pop_back();
            }
        }
    }

    res.ok = !res.layer.phrases.empty();
    res.align_engine = "dp";
    res.notes_detected = static_cast<int>(notes.size());
    res.phrases_created = static_cast<int>(res.layer.phrases.size());
    char mb[160];
    if (res.lyrics_mapped > 0) {
        std::snprintf(mb, sizeof(mb),
                      "Audio -> Guide: %d notes across %d phrase(s) (%d lyrics mapped, %s).",
                      res.notes_detected, res.phrases_created, res.lyrics_mapped,
                      opts.snap_to_scale ? "key-snapped" : "chromatic");
    } else {
        std::snprintf(mb, sizeof(mb),
                      "Audio -> Guide: %d hum/scratch notes across %d phrase(s) (%s).",
                      res.notes_detected, res.phrases_created,
                      opts.snap_to_scale ? "key-snapped" : "chromatic");
    }
    res.message = mb;
    return res;
}

bool run_optional_ctc_word_aligner(
    const std::string& wav_path,
    const VocalLayer& lyrics_source,
    double start_beat,
    double bpm,
    std::vector<ExternalWordTiming>& out_timings,
    std::string* engine_out,
    double take_duration_beats,
    int timeout_ms,
    std::atomic<bool>* cancel_flag,
    std::atomic<pid_t>* child_pid_out)
{
    out_timings.clear();
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) return false;
    if (wav_path.empty() || !std::filesystem::exists(wav_path)) return false;

    // Locate scripts/forced_align_words.py relative to binary or working directory
    std::filesystem::path script_path;
    {
        std::vector<std::filesystem::path> cands;
        char exe_buf[4096];
        ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
        if (n > 0) {
            exe_buf[n] = '\0';
            std::filesystem::path exe_dir = std::filesystem::path(exe_buf).parent_path();
            cands.push_back(exe_dir.parent_path() / "scripts" / "forced_align_words.py");
            cands.push_back(exe_dir / "scripts" / "forced_align_words.py");
        }
        cands.push_back(std::filesystem::current_path() / "scripts" / "forced_align_words.py");
        for (const auto& c : cands) {
            if (std::filesystem::is_regular_file(c)) {
                script_path = c;
                break;
            }
        }
    }
    if (script_path.empty()) return false;

    // Locate Python interpreter (env override -> sibling AI venv -> system python3)
    std::string py_bin;
    {
        std::vector<std::filesystem::path> py_cands;
        if (const char* env_p = std::getenv("NOVA_ALIGN_PYTHON"); env_p && *env_p) py_cands.emplace_back(env_p);
        if (const char* env_p = std::getenv("NOVA_AI_PYTHON"); env_p && *env_p) py_cands.emplace_back(env_p);
        std::filesystem::path repo_root = script_path.parent_path().parent_path();
        py_cands.push_back(repo_root.parent_path() / "nova" / ".venv-ai" / "bin" / "python");
        py_cands.push_back("/usr/bin/python3");
        for (const auto& pc : py_cands) {
            if (std::filesystem::is_regular_file(pc) && access(pc.c_str(), X_OK) == 0) {
                py_bin = pc.string();
                break;
            }
        }
    }
    if (py_bin.empty()) return false;

    // Infer take end beat from explicit duration or WAV header
    const double eff_bpm = std::max(40.0, bpm);
    double take_dur_b = take_duration_beats;
    if (take_dur_b <= 0.0) {
        SF_INFO sfi{};
        if (SNDFILE* sf = sf_open(wav_path.c_str(), SFM_READ, &sfi)) {
            if (sfi.samplerate > 0 && sfi.frames > 0) {
                double dur_sec = static_cast<double>(sfi.frames) / static_cast<double>(sfi.samplerate);
                take_dur_b = dur_sec * (eff_bpm / 60.0);
            }
            sf_close(sf);
        }
    }
    const double win_lo = start_beat - 2.0;
    const double win_hi = (take_dur_b > 0.0) ? (start_beat + take_dur_b + 2.0) : 1e12;

    // Assemble sanitized words from overlapping phrases (fallback to full sanitized list if empty)
    struct WordReq { std::string word; std::string section; int phrase_idx; };
    std::vector<WordReq> words_overlap;
    std::vector<WordReq> words_all;
    for (int pi = 0; pi < static_cast<int>(lyrics_source.phrases.size()); ++pi) {
        const auto& ph = lyrics_source.phrases[static_cast<size_t>(pi)];
        double ph_s = 1e12;
        double ph_e = -1e12;
        for (const auto& sy : ph.syllables) {
            ph_s = std::min(ph_s, sy.p_center_beat);
            ph_e = std::max(ph_e, sy.p_center_beat + std::max(0.125, sy.duration_beats));
        }
        if (ph_e < ph_s) {
            ph_s = static_cast<double>(std::max(0, ph.bar - 1)) * 4.0;
            ph_e = ph_s + std::max(0.5, ph.bars) * 4.0;
        }
        const bool overlaps = (ph_e >= win_lo && ph_s <= win_hi);
        auto spans = assemble_choir_phrase_words(ph);
        for (const auto& sp : spans) {
            if (sp.display_word.empty() || is_midi_note_placeholder(sp.display_word)) continue;
            WordReq wr{sp.display_word, ph.section.empty() ? "verse" : ph.section, pi};
            if (overlaps) words_overlap.push_back(wr);
            words_all.push_back(std::move(wr));
        }
    }
    std::vector<WordReq>& words = words_overlap.empty() ? words_all : words_overlap;
    if (words.size() < 2) return false;

    // Write temporary words JSON file
    std::string tmp_in = "/tmp/nova-align-ctc-words-" + std::to_string(getpid()) + "-" +
                         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json";
    {
        std::ofstream ofs(tmp_in);
        if (!ofs) return false;
        ofs << "{\"words\":[";
        for (size_t i = 0; i < words.size(); ++i) {
            if (i > 0) ofs << ",";
            ofs << "{\"word\":\"" << json_escape(words[i].word)
                << "\",\"section\":\"" << json_escape(words[i].section)
                << "\",\"phrase_idx\":" << words[i].phrase_idx << "}";
        }
        ofs << "]}\n";
    }

    auto cleanup_tmp = [&]() {
        std::error_code ec;
        std::filesystem::remove(tmp_in, ec);
    };

    int pipefd[2] = {-1, -1};
    if (pipe(pipefd) != 0) {
        cleanup_tmp();
        return false;
    }

    char bpm_buf[32], sb_buf[32];
    std::snprintf(bpm_buf, sizeof(bpm_buf), "%.4f", eff_bpm);
    std::snprintf(sb_buf, sizeof(sb_buf), "%.4f", start_beat);
    std::string s_script = script_path.string();
    char* const argv_exec[] = {
        const_cast<char*>(py_bin.c_str()),
        const_cast<char*>(s_script.c_str()),
        const_cast<char*>("--wav"), const_cast<char*>(wav_path.c_str()),
        const_cast<char*>("--words-json"), const_cast<char*>(tmp_in.c_str()),
        const_cast<char*>("--bpm"), bpm_buf,
        const_cast<char*>("--start-beat"), sb_buf,
        nullptr
    };

    // Spawn cleanly in its own process group with zero post-fork heap allocations!
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addclose(&fa, pipefd[0]);
    posix_spawn_file_actions_adddup2(&fa, pipefd[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&fa, pipefd[1]);

    posix_spawnattr_t attr;
    posix_spawnattr_init(&attr);
    posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP);
    posix_spawnattr_setpgroup(&attr, 0);

    pid_t pid = -1;
    int sp_rc = posix_spawn(&pid, py_bin.c_str(), &fa, &attr, argv_exec, environ);
    posix_spawnattr_destroy(&attr);
    posix_spawn_file_actions_destroy(&fa);
    close(pipefd[1]);

    if (sp_rc != 0 || pid <= 0) {
        close(pipefd[0]);
        cleanup_tmp();
        return false;
    }
    if (child_pid_out) child_pid_out->store(pid, std::memory_order_release);

    // Non-blocking poll() loop honoring timeout_ms and cancel_flag
    int fl = fcntl(pipefd[0], F_GETFL, 0);
    if (fl >= 0) fcntl(pipefd[0], F_SETFL, fl | O_NONBLOCK);

    const int eff_timeout_ms = (timeout_ms > 0) ? timeout_ms : 12000;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(eff_timeout_ms);
    std::string stdout_str;
    bool aborted = false;
    bool eof = false;
    char buf[4096];

    while (!eof) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            aborted = true;
            break;
        }
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            aborted = true;
            break;
        }
        int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        int wait_ms = std::clamp(rem_ms, 1, 25);
        pollfd pfd{};
        pfd.fd = pipefd[0];
        pfd.events = POLLIN | POLLHUP | POLLERR;
        int pr = poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            aborted = true;
            break;
        }
        if (pr > 0) {
            while (true) {
                ssize_t r = read(pipefd[0], buf, sizeof(buf));
                if (r > 0) {
                    if (stdout_str.size() < 4u * 1024u * 1024u) {
                        stdout_str.append(buf, static_cast<size_t>(r));
                    }
                } else if (r == 0) {
                    eof = true;
                    break;
                } else {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    if (errno == EINTR) continue;
                    eof = true;
                    break;
                }
            }
        }
    }

    close(pipefd[0]);
    int status = 0;
    if (aborted) {
        kill(-pid, SIGTERM);
        auto term_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
        bool reaped = false;
        while (std::chrono::steady_clock::now() < term_deadline) {
            pid_t w = waitpid(pid, &status, WNOHANG);
            if (w == pid || (w < 0 && errno == ECHILD)) { reaped = true; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!reaped) {
            kill(-pid, SIGKILL);
            waitpid(pid, &status, 0);
        }
        if (child_pid_out) child_pid_out->store(-1, std::memory_order_release);
        cleanup_tmp();
        return false;
    }

    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (child_pid_out) child_pid_out->store(-1, std::memory_order_release);
    cleanup_tmp();

    // Parse last non-empty JSON line from stdout (never rfind('{') which lands inside the last word object!)
    size_t end_pos = stdout_str.find_last_not_of(" \t\r\n");
    if (end_pos == std::string::npos) return false;
    size_t line_start = stdout_str.rfind('\n', end_pos);
    line_start = (line_start == std::string::npos) ? 0 : (line_start + 1);
    size_t lpos = stdout_str.find('{', line_start);
    if (lpos == std::string::npos || lpos > end_pos) return false;
    std::string json_line = stdout_str.substr(lpos, end_pos - lpos + 1);
    JsonParser jp{json_line, 0};
    JsonVal root;
    if (!jp.parse_val(root) || root.type != JsonVal::Object) return false;
    if (!root.boolean("ok", false)) return false;
    if (engine_out) *engine_out = root.str("engine", "mms_fa");

    int short_collapsed = 0;
    if (const JsonVal* arr = root.get("words"); arr && arr->type == JsonVal::Array) {
        out_timings.reserve(arr->arr.size());
        for (const auto& wv : arr->arr) {
            if (wv.type != JsonVal::Object) continue;
            ExternalWordTiming et;
            et.word = wv.str("word");
            et.start_beat = wv.num("start_beat", start_beat);
            et.end_beat = wv.num("end_beat", et.start_beat + 0.25);
            et.section = wv.str("section", "verse");
            et.phrase_idx = static_cast<int>(wv.num("phrase_idx", -1.0));
            if (is_midi_note_placeholder(et.word)) continue;
            if ((et.end_beat - et.start_beat) < 0.10) ++short_collapsed;
            out_timings.push_back(std::move(et));
        }
    }
    if (out_timings.size() < 2 ||
        (static_cast<double>(short_collapsed) / static_cast<double>(out_timings.size()) > 0.60)) {
        out_timings.clear();
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Generic Anonymized Phrasing-Reference Export (Zero PII, 100% OSS-safe!)
// ---------------------------------------------------------------------------
bool export_user_phrasing_reference(const Session& session, const std::string& out_path) {
    const VocalLayer* layer = session.vocal_guide.find_layer(session.vocal_guide.active_variation_id, "lead");
    if (!layer) layer = session.vocal_guide.active_layer();
    if (!layer) return false;

    std::vector<double> iois;
    std::vector<double> durs;
    std::vector<double> fill_ratios;
    std::map<int, int> interval_hist;

    struct FlatNote {
        int phrase_idx = 0;
        double start_beat = 0.0;
        double duration_beats = 0.5;
        float midi_pitch = 60.0f;
        std::string text;
    };
    std::vector<FlatNote> flat_notes;

    for (int pi = 0; pi < static_cast<int>(layer->phrases.size()); ++pi) {
        const auto& ph = layer->phrases[static_cast<size_t>(pi)];
        if (ph.syllables.empty()) continue;
        double sum_dur = 0.0;
        double p0 = ph.syllables.front().p_center_beat;
        double p1 = p0;
        for (size_t si = 0; si < ph.syllables.size(); ++si) {
            const auto& sy = ph.syllables[si];
            double d = std::max(0.125, sy.duration_beats);
            durs.push_back(d);
            sum_dur += d;
            p0 = std::min(p0, sy.p_center_beat);
            p1 = std::max(p1, sy.p_center_beat + d);
            if (si > 0) {
                double ioi = sy.p_center_beat - ph.syllables[si - 1].p_center_beat;
                if (ioi > 0.01) iois.push_back(ioi);
                if (sy.midi_pitch > 12.0f && ph.syllables[si - 1].midi_pitch > 12.0f) {
                    int iv = static_cast<int>(std::round(sy.midi_pitch - ph.syllables[si - 1].midi_pitch));
                    iv = std::clamp(iv, -24, 24);
                    interval_hist[iv]++;
                }
            }
            flat_notes.push_back({pi, sy.p_center_beat, d, sy.midi_pitch, sy.text});
        }
        double span = std::max(0.25, p1 - p0);
        fill_ratios.push_back(std::clamp(sum_dur / span, 0.0, 2.0));
    }
    if (flat_notes.empty()) return false;

    auto median_d = [](std::vector<double> v) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        size_t m = v.size() / 2;
        return (v.size() & 1u) ? v[m] : 0.5 * (v[m - 1] + v[m]);
    };

    std::filesystem::path target;
    if (!out_path.empty()) {
        target = out_path;
    } else {
        const char* xdg = std::getenv("XDG_STATE_HOME");
        const char* home = std::getenv("HOME");
        std::filesystem::path state_root = (xdg && xdg[0] != '\0')
            ? std::filesystem::path(xdg)
            : ((home && home[0] != '\0') ? (std::filesystem::path(home) / ".local" / "state") : std::filesystem::path("/tmp"));
        target = state_root / "nova-align" / "user-phrasing-ref.json";
    }
    std::error_code ec;
    if (target.has_parent_path()) std::filesystem::create_directories(target.parent_path(), ec);

    std::ofstream ofs(target);
    if (!ofs) return false;

    std::string key_lbl = std::string(note_name_pc(session.key_root_pc)) + " " + scale_name(session.scale_kind);
    ofs << std::fixed << std::setprecision(4)
        << "{\n"
        << "  \"schema\": \"nova.align.phrasing_ref.v1\",\n"
        << "  \"key_root_pc\": " << session.key_root_pc << ",\n"
        << "  \"scale_kind\": " << session.scale_kind << ",\n"
        << "  \"key_label\": \"" << json_escape(key_lbl) << "\",\n"
        << "  \"bpm\": " << session.bpm << ",\n"
        << "  \"time_sig\": [" << session.time_sig_num << ", " << session.time_sig_denom << "],\n"
        << "  \"note_count\": " << flat_notes.size() << ",\n"
        << "  \"phrase_count\": " << fill_ratios.size() << ",\n"
        << "  \"median_ioi_beats\": " << median_d(iois) << ",\n"
        << "  \"median_duration_beats\": " << median_d(durs) << ",\n"
        << "  \"phrase_fill_ratios\": [";
    for (size_t i = 0; i < fill_ratios.size(); ++i) {
        if (i > 0) ofs << ", ";
        ofs << fill_ratios[i];
    }
    ofs << "],\n  \"interval_histogram\": {";
    bool first_iv = true;
    for (const auto& kv : interval_hist) {
        if (!first_iv) ofs << ", ";
        first_iv = false;
        ofs << "\"" << kv.first << "\": " << kv.second;
    }
    ofs << "},\n  \"notes\": [\n";
    for (size_t i = 0; i < flat_notes.size(); ++i) {
        const auto& n = flat_notes[i];
        ofs << "    {\"phrase_idx\": " << n.phrase_idx
            << ", \"start_beat\": " << n.start_beat
            << ", \"duration_beats\": " << n.duration_beats
            << ", \"midi_pitch\": " << n.midi_pitch
            << ", \"text\": \"" << json_escape(n.text) << "\"}"
            << (i + 1 < flat_notes.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return ofs.good();
}

} // namespace nova_align
