#pragma once

// Clean-room GPLv3 Vocal DSP Upgrades for NOVA Align (Phase 1 & Phase 4 helpers):
//   1. Commit-edge cross-correlation phase alignment (eliminates splice dips/comb at blob edges)
//   2. Pitch-adaptive cepstral spectral-envelope formant shifter (exact bypass at 0 st)
//   3. Relative-floor 3-band context-aware breath & sibilance zone refinement
//   4. Interior-faded noise protection blend mask (keeps sibilants/breaths 100% original)
//   5. Consonant-anchored syllable edge attachment & interactive BreathBlob extraction
//   6. Vowel-preserving piecewise BlobTimeMap (consonants stay 1:1 until vowel shrinks to 30%)

#include "nova_align_types.h"

#include <fftw3.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace nova_align {
namespace vocal_dsp {

static constexpr float kPiF = 3.14159265358979323846f;
static constexpr double kPiD = 3.14159265358979323846;

// ---------------------------------------------------------------------------
// 1. Commit-Edge Phase Alignment
// ---------------------------------------------------------------------------
struct EdgePhaseAlignment {
    double left_lag = 0.0;
    double right_lag = 0.0;
    bool is_identity() const { return std::abs(left_lag) < 1e-6 && std::abs(right_lag) < 1e-6; }
};

inline double compute_edge_rms(const float* buf, int n, int center, int half_w) {
    int lo = std::max(0, center - half_w);
    int hi = std::min(n, center + half_w);
    if (hi <= lo) return 0.0;
    double acc = 0.0;
    for (int i = lo; i < hi; ++i) acc += static_cast<double>(buf[i]) * buf[i];
    return std::sqrt(acc / static_cast<double>(hi - lo));
}

inline double compute_edge_ncc(const float* existing, const float* rendered, int n,
                               int center, int half_w, int lag) {
    double dot = 0.0, ee = 0.0, rr = 0.0;
    int lo = std::max(0, center - half_w);
    int hi = std::min(n, center + half_w);
    int cnt = 0;
    for (int s = lo; s < hi; ++s) {
        int r = s - lag;
        if (r < 0 || r >= n) continue;
        double e = static_cast<double>(existing[s]);
        double v = static_cast<double>(rendered[r]);
        dot += e * v;
        ee += e * e;
        rr += v * v;
        ++cnt;
    }
    if (cnt < std::max(16, half_w / 2) || ee <= 1e-12 || rr <= 1e-12) return 0.0;
    return dot / std::sqrt(ee * rr);
}

inline bool search_edge_lag(const float* existing, const float* rendered, int n,
                            int edge, int half_w, int max_lag, double prefer, int& out_lag) {
    std::vector<double> corr(static_cast<size_t>(2 * max_lag + 1), 0.0);
    double best = -2.0;
    for (int l = -max_lag; l <= max_lag; ++l) {
        double c = compute_edge_ncc(existing, rendered, n, edge, half_w, l);
        corr[static_cast<size_t>(l + max_lag)] = c;
        if (c > best) best = c;
    }
    // Skip non-periodic regions (noise, silence, unvoiced transients)
    if (best < 0.50) return false;
    const double zero_corr = corr[static_cast<size_t>(max_lag)];
    double best_dist = 1e30;
    out_lag = 0;
    for (int l = -max_lag; l <= max_lag; ++l) {
        double c = corr[static_cast<size_t>(l + max_lag)];
        bool ok = (c >= best - 0.02) || (l == 0 && zero_corr >= best - 0.05);
        if (ok) {
            double d = std::abs(static_cast<double>(l) - prefer);
            if (d < best_dist) {
                best_dist = d;
                out_lag = l;
            }
        }
    }
    return true;
}

inline EdgePhaseAlignment find_commit_phase_alignment(
    const float* existing, const float* rendered, int n,
    int left_edge, int right_edge, int fade_half,
    int max_lag = 300, double max_stretch_cents = 3.0
) {
    EdgePhaseAlignment res;
    if (!existing || !rendered || n <= 0 || fade_half <= 0) return res;

    // Ignore edges more than 30 dB quieter than the opposite edge
    constexpr double kQuietRatio = 0.0316227766; // 10^(-30/20)
    if (left_edge >= 0 && right_edge >= 0) {
        double rl = compute_edge_rms(existing, n, left_edge, fade_half);
        double rr = compute_edge_rms(existing, n, right_edge, fade_half);
        if (rr < kQuietRatio * rl) right_edge = -1;
        else if (rl < kQuietRatio * rr) left_edge = -1;
    }

    int lag_l = 0, lag_r = 0;
    bool has_l = (left_edge >= 0) && search_edge_lag(existing, rendered, n, left_edge, fade_half, max_lag, 0.0, lag_l);
    bool has_r = (right_edge >= 0) && search_edge_lag(existing, rendered, n, right_edge, fade_half, max_lag,
                                                      has_l ? static_cast<double>(lag_l) : 0.0, lag_r);
    if (!has_l && !has_r) return res;
    if (!has_l || !has_r) {
        res.left_lag = res.right_lag = has_l ? static_cast<double>(lag_l) : static_cast<double>(lag_r);
        return res;
    }

    res.left_lag = static_cast<double>(lag_l);
    res.right_lag = static_cast<double>(lag_r);
    // Cap body stretch below audibility (<= 3 cents), splitting any remainder evenly
    const double body = static_cast<double>(std::max(1, right_edge - left_edge));
    const double max_delta = body * (std::pow(2.0, max_stretch_cents / 1200.0) - 1.0);
    const double delta = res.right_lag - res.left_lag;
    if (std::abs(delta) > max_delta) {
        double excess = (std::abs(delta) - max_delta) * 0.5;
        double sign = (delta >= 0.0) ? 1.0 : -1.0;
        res.left_lag += sign * excess;
        res.right_lag -= sign * excess;
    }
    return res;
}

inline void apply_commit_phase_alignment(
    const float* existing, std::vector<float>& rendered,
    int left_edge, int right_edge, int fade_half, int max_lag = 300
) {
    const int n = static_cast<int>(rendered.size());
    if (!existing || n < 64) return;
    EdgePhaseAlignment a = find_commit_phase_alignment(existing, rendered.data(), n, left_edge, right_edge, fade_half, max_lag);
    if (a.is_identity()) return;

    std::vector<float> src = rendered;
    auto at = [&](int idx) -> double {
        return static_cast<double>(src[static_cast<size_t>(std::clamp(idx, 0, n - 1))]);
    };
    const double span = static_cast<double>(std::max(1, right_edge - left_edge));
    for (int s = 0; s < n; ++s) {
        double t = std::clamp(static_cast<double>(s - left_edge) / span, 0.0, 1.0);
        double lag = a.left_lag + (a.right_lag - a.left_lag) * t;
        double pos = static_cast<double>(s) - lag;
        int i = static_cast<int>(std::floor(pos));
        double f = pos - static_cast<double>(i);
        double y0 = at(i - 1), y1 = at(i), y2 = at(i + 1), y3 = at(i + 2);
        // Catmull-Rom cubic interpolation
        double v = y1 + 0.5 * f * (y2 - y0 + f * (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3 +
                                                  f * (3.0 * (y1 - y2) + y3 - y0)));
        rendered[static_cast<size_t>(s)] = static_cast<float>(v);
    }
}

// ---------------------------------------------------------------------------
// 2. Pitch-Adaptive Cepstral Spectral-Envelope Formant Shifter
// ---------------------------------------------------------------------------
inline void apply_cepstral_formant_shift(
    std::vector<float>& audio,
    float constant_shift_st,
    const std::vector<float>& f0_midi_frames,
    int frame_offset,
    int hop_samples,
    int sample_rate,
    std::mutex& fftw_mutex
) {
    // Exact bit-transparent bypass at 0 semitones!
    if (audio.empty() || std::abs(constant_shift_st) <= 0.01f) return;

    constexpr int N = 4096;
    constexpr int HOP = N / 8; // 512 samples (8x Hann OLA)
    constexpr int BINS = N / 2 + 1;
    const int n_samps = static_cast<int>(audio.size());
    const float ratio = std::pow(2.0f, std::clamp(constant_shift_st, -18.0f, 18.0f) / 12.0f);

    std::vector<float> win(N);
    for (int i = 0; i < N; ++i) {
        win[i] = 0.5f * (1.0f - std::cos(2.0f * kPiF * static_cast<float>(i) / static_cast<float>(N)));
    }

    float* real_buf = fftwf_alloc_real(N);
    fftwf_complex* spec_buf = fftwf_alloc_complex(BINS);
    float* log_mag = fftwf_alloc_real(N);
    fftwf_complex* cep_spec = fftwf_alloc_complex(BINS);
    float* env_real = fftwf_alloc_real(N);
    fftwf_plan p_fwd = nullptr, p_inv = nullptr, p_log_fwd = nullptr, p_env_inv = nullptr;
    {
        std::lock_guard<std::mutex> lk(fftw_mutex);
        p_fwd = fftwf_plan_dft_r2c_1d(N, real_buf, spec_buf, FFTW_ESTIMATE);
        p_inv = fftwf_plan_dft_c2r_1d(N, spec_buf, real_buf, FFTW_ESTIMATE);
        p_log_fwd = fftwf_plan_dft_r2c_1d(N, log_mag, cep_spec, FFTW_ESTIMATE);
        p_env_inv = fftwf_plan_dft_c2r_1d(N, cep_spec, env_real, FFTW_ESTIMATE);
    }

    std::vector<float> out(static_cast<size_t>(n_samps), 0.0f);
    std::vector<float> norm(static_cast<size_t>(n_samps), 0.0f);
    const float inv_N = 1.0f / static_cast<float>(N);

    auto f0_at_sample = [&](int s) -> float {
        if (f0_midi_frames.empty() || hop_samples <= 0) return 160.0f;
        int f = std::clamp(frame_offset + s / hop_samples, 0, static_cast<int>(f0_midi_frames.size()) - 1);
        float m = f0_midi_frames[static_cast<size_t>(f)];
        if (m <= 24.0f) return 160.0f;
        return std::clamp(440.0f * std::pow(2.0f, (m - 69.0f) / 12.0f), 70.0f, 950.0f);
    };

    for (int center = 0; center < n_samps + N / 2; center += HOP) {
        for (int i = 0; i < N; ++i) {
            int si = center + i - N / 2;
            real_buf[i] = (si >= 0 && si < n_samps) ? (audio[static_cast<size_t>(si)] * win[i]) : 0.0f;
        }
        fftwf_execute(p_fwd);

        // Even-symmetric log magnitude across full N bins for real cepstrum
        for (int k = 0; k < BINS; ++k) {
            float mag = std::hypot(spec_buf[k][0], spec_buf[k][1]);
            float lm = std::log(std::max(1.0e-7f, mag));
            log_mag[k] = lm;
            if (k > 0 && k < N / 2) log_mag[N - k] = lm;
        }
        fftwf_execute(p_log_fwd);

        // Pitch-adaptive raised-cosine low-quefrency lifter (strips F0 harmonic comb, keeps vocal-tract formants!)
        float pitch_hz = f0_at_sample(center);
        int cutoff = std::clamp(
            static_cast<int>(std::min(static_cast<float>(sample_rate) * 0.0025f,
                                      static_cast<float>(sample_rate) * 0.60f / pitch_hz)),
            8, N / 4);
        for (int q = 1; q < BINS; ++q) {
            float taper = (q < cutoff) ? (0.5f + 0.5f * std::cos(kPiF * static_cast<float>(q) / static_cast<float>(cutoff))) : 0.0f;
            cep_spec[q][0] *= taper;
            cep_spec[q][1] *= taper;
        }
        fftwf_execute(p_env_inv);

        // Apply warped smooth envelope gain to complex spectrum while preserving 100% original bin phases!
        for (int k = 0; k < BINS; ++k) {
            float src_k = std::min(static_cast<float>(k) / ratio, static_cast<float>(BINS - 1));
            int k0 = static_cast<int>(src_k);
            int k1 = std::min(k0 + 1, BINS - 1);
            float frac = src_k - static_cast<float>(k0);
            float env_cur = env_real[k] * inv_N;
            float env_tgt = (env_real[k0] + (env_real[k1] - env_real[k0]) * frac) * inv_N;
            // Clamp boost/cut to +/-24 dB (+/-2.7631 nepers) to avoid amplifying spectral nulls
            float gain = std::exp(std::clamp(env_tgt - env_cur, -2.7631f, 2.7631f));
            spec_buf[k][0] *= gain;
            spec_buf[k][1] *= gain;
        }

        fftwf_execute(p_inv);
        for (int i = 0; i < N; ++i) {
            int di = center + i - N / 2;
            if (di < 0 || di >= n_samps) continue;
            float w = win[i];
            out[static_cast<size_t>(di)] += (real_buf[i] * inv_N) * w;
            norm[static_cast<size_t>(di)] += w * w;
        }
    }

    {
        std::lock_guard<std::mutex> lk(fftw_mutex);
        fftwf_destroy_plan(p_fwd);
        fftwf_destroy_plan(p_inv);
        fftwf_destroy_plan(p_log_fwd);
        fftwf_destroy_plan(p_env_inv);
    }
    fftwf_free(real_buf);
    fftwf_free(spec_buf);
    fftwf_free(log_mag);
    fftwf_free(cep_spec);
    fftwf_free(env_real);

    for (int i = 0; i < n_samps; ++i) {
        audio[static_cast<size_t>(i)] = out[static_cast<size_t>(i)] / std::max(1.0e-8f, norm[static_cast<size_t>(i)]);
    }
}

// ---------------------------------------------------------------------------
// 3. Relative-Floor Context-Aware Breath & Sibilance Zone Refinement
// ---------------------------------------------------------------------------
inline float percentile_val(std::vector<float> vals, float pct) {
    if (vals.empty()) return -90.0f;
    std::sort(vals.begin(), vals.end());
    size_t idx = std::min(vals.size() - 1,
                          static_cast<size_t>(std::floor((pct * 0.01f) * static_cast<float>(vals.size() - 1))));
    return vals[idx];
}

inline void refine_breath_sibilance_zones(
    const std::vector<float>& mono,
    int sample_rate,
    int hop_samples,
    int fft_size,
    const std::vector<float>& voiced_conf,
    const std::vector<float>& raw_midi,
    std::vector<uint8_t>& zones,
    std::mutex& fftw_mutex
) {
    const int n_frames = static_cast<int>(zones.size());
    const int n_samps = static_cast<int>(mono.size());
    if (n_frames < 8 || n_samps < fft_size) return;

    const float bin_hz = static_cast<float>(sample_rate) / static_cast<float>(fft_size);
    const int k_lo0 = std::max(1, static_cast<int>(std::floor(80.0f / bin_hz)));
    const int k_mid0 = std::max(k_lo0 + 1, static_cast<int>(std::floor(900.0f / bin_hz)));
    const int k_hi0 = std::max(k_mid0 + 1, static_cast<int>(std::floor(3500.0f / bin_hz)));
    const int k_hi1 = std::min(fft_size / 2, static_cast<int>(std::ceil(16000.0f / bin_hz)));

    std::vector<float> win(static_cast<size_t>(fft_size));
    for (int i = 0; i < fft_size; ++i) {
        win[static_cast<size_t>(i)] = 0.5f * (1.0f - std::cos(2.0f * kPiF * i / static_cast<float>(fft_size - 1)));
    }
    float* fft_in = fftwf_alloc_real(static_cast<size_t>(fft_size));
    fftwf_complex* fft_out = fftwf_alloc_complex(static_cast<size_t>(fft_size / 2 + 1));
    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lk(fftw_mutex);
        plan = fftwf_plan_dft_r2c_1d(fft_size, fft_in, fft_out, FFTW_ESTIMATE);
    }

    std::vector<float> db_hi(static_cast<size_t>(n_frames), -100.0f);
    std::vector<float> db_mh(static_cast<size_t>(n_frames), -100.0f);
    std::vector<float> db_tot(static_cast<size_t>(n_frames), -100.0f);
    std::vector<float> hi_share(static_cast<size_t>(n_frames), 0.0f);
    std::vector<float> lo_share(static_cast<size_t>(n_frames), 0.0f);
    std::vector<float> centroid_hz(static_cast<size_t>(n_frames), 0.0f);

    std::vector<float> audible_hi, audible_mh, voiced_tot;
    audible_hi.reserve(static_cast<size_t>(n_frames));
    audible_mh.reserve(static_cast<size_t>(n_frames));
    voiced_tot.reserve(static_cast<size_t>(n_frames));

    for (int f = 0; f < n_frames; ++f) {
        int s0 = f * hop_samples;
        if (s0 + fft_size > n_samps) break;
        for (int i = 0; i < fft_size; ++i) fft_in[i] = mono[static_cast<size_t>(s0 + i)] * win[static_cast<size_t>(i)];
        fftwf_execute(plan);

        double e_lo = 1e-14, e_mid = 1e-14, e_hi = 1e-14, c_num = 0.0, c_den = 1e-14;
        for (int k = k_lo0; k <= k_hi1; ++k) {
            double p = static_cast<double>(fft_out[k][0]) * fft_out[k][0] +
                       static_cast<double>(fft_out[k][1]) * fft_out[k][1];
            if (k < k_mid0) e_lo += p;
            else if (k < k_hi0) e_mid += p;
            else e_hi += p;
            c_num += p * (static_cast<double>(k) * bin_hz);
            c_den += p;
        }
        double e_tot = e_lo + e_mid + e_hi;
        float d_hi = 10.0f * std::log10(static_cast<float>(e_hi) + 1e-14f);
        float d_mh = 10.0f * std::log10(static_cast<float>(e_mid + e_hi) + 1e-14f);
        float d_tot = 10.0f * std::log10(static_cast<float>(e_tot) + 1e-14f);
        db_hi[static_cast<size_t>(f)] = d_hi;
        db_mh[static_cast<size_t>(f)] = d_mh;
        db_tot[static_cast<size_t>(f)] = d_tot;
        hi_share[static_cast<size_t>(f)] = static_cast<float>(e_hi / e_tot);
        lo_share[static_cast<size_t>(f)] = static_cast<float>(e_lo / e_tot);
        centroid_hz[static_cast<size_t>(f)] = static_cast<float>(c_num / c_den);

        if (d_tot > -85.0f) {
            audible_hi.push_back(d_hi);
            audible_mh.push_back(d_mh);
        }
        bool is_v = (f < static_cast<int>(raw_midi.size()) && raw_midi[static_cast<size_t>(f)] > 24.0f) &&
                    (zones[static_cast<size_t>(f)] == ZONE_VOWEL);
        if (is_v) voiced_tot.push_back(d_tot);
    }

    {
        std::lock_guard<std::mutex> lk(fftw_mutex);
        fftwf_destroy_plan(plan);
    }
    fftwf_free(fft_in);
    fftwf_free(fft_out);

    if (voiced_tot.empty()) return;

    const float ref_vox = percentile_val(voiced_tot, 95.0f);
    // Cap noise floors relative to ref_vox so digital-silence/gated tracks never inflate floor_hi!
    const float floor_hi = std::min(percentile_val(audible_hi, 10.0f), ref_vox - 38.0f);
    const float floor_mh = std::min(percentile_val(audible_mh, 10.0f), ref_vox - 38.0f);

    // Per-frame preliminary labels: 0=none/voiced, 1=sib_cand, 2=breath_cand
    std::vector<uint8_t> cand(static_cast<size_t>(n_frames), 0);
    std::vector<uint8_t> is_voiced(static_cast<size_t>(n_frames), 0);
    for (int f = 0; f < n_frames; ++f) {
        float vc = (f < static_cast<int>(voiced_conf.size())) ? voiced_conf[static_cast<size_t>(f)] : 0.0f;
        bool v = (zones[static_cast<size_t>(f)] == ZONE_VOWEL) &&
                 (f < static_cast<int>(raw_midi.size()) && raw_midi[static_cast<size_t>(f)] > 24.0f);

        // Voiced-override when high-frequency sibilance leaks into a voiced edge!
        if (v && hi_share[static_cast<size_t>(f)] >= 0.65f && vc < 0.45f &&
            db_hi[static_cast<size_t>(f)] >= floor_hi + 9.0f) {
            v = false;
            cand[static_cast<size_t>(f)] = 1;
        }
        is_voiced[static_cast<size_t>(f)] = v ? 1u : 0u;
        if (v) continue;

        bool sib = (hi_share[static_cast<size_t>(f)] >= 0.35f) &&
                   (db_hi[static_cast<size_t>(f)] >= floor_hi + 9.0f) &&
                   (db_tot[static_cast<size_t>(f)] >= ref_vox - 50.0f);
        bool br = (db_mh[static_cast<size_t>(f)] >= floor_mh + 9.0f) &&
                  (db_tot[static_cast<size_t>(f)] >= ref_vox - 55.0f) &&
                  (centroid_hz[static_cast<size_t>(f)] >= 1000.0f && centroid_hz[static_cast<size_t>(f)] <= 4500.0f) &&
                  (lo_share[static_cast<size_t>(f)] <= 0.55f) &&
                  (vc <= 0.72f);

        if (sib) cand[static_cast<size_t>(f)] = 1;
        else if (br) cand[static_cast<size_t>(f)] = 2;
    }

    // Bridge short unvoiced gaps (<= 45 ms = 9 frames @ 5ms hop) inside noise regions
    const int bridge_f = std::max(1, static_cast<int>(std::round(0.045 * sample_rate / hop_samples)));
    for (int f = 0; f < n_frames; ) {
        if (cand[static_cast<size_t>(f)] == 0) { ++f; continue; }
        int j = f;
        while (j < n_frames && cand[static_cast<size_t>(j)] != 0) ++j;
        int k = j;
        while (k < n_frames && k - j <= bridge_f && cand[static_cast<size_t>(k)] == 0 && !is_voiced[static_cast<size_t>(k)]) ++k;
        if (k < n_frames && k - j <= bridge_f && cand[static_cast<size_t>(k)] != 0) {
            uint8_t fill_lbl = (cand[static_cast<size_t>(j - 1)] == 1 || cand[static_cast<size_t>(k)] == 1) ? 1u : 2u;
            for (int m = j; m < k; ++m) cand[static_cast<size_t>(m)] = fill_lbl;
            f = k;
        } else {
            f = j;
        }
    }

    // Distance to nearest voiced frame (left & right) for proximity/duration classification
    std::vector<int> dist_v(static_cast<size_t>(n_frames), 100000);
    int last_v = -100000;
    for (int f = 0; f < n_frames; ++f) {
        if (is_voiced[static_cast<size_t>(f)]) last_v = f;
        dist_v[static_cast<size_t>(f)] = std::min(dist_v[static_cast<size_t>(f)], f - last_v);
    }
    int next_v = 1000000;
    for (int f = n_frames - 1; f >= 0; --f) {
        if (is_voiced[static_cast<size_t>(f)]) next_v = f;
        dist_v[static_cast<size_t>(f)] = std::min(dist_v[static_cast<size_t>(f)], next_v - f);
    }

    const int min_sib_f = std::max(2, static_cast<int>(std::round(0.030 * sample_rate / hop_samples)));
    const int min_br_f = std::max(4, static_cast<int>(std::round(0.065 * sample_rate / hop_samples)));
    const int long_br_f = std::max(10, static_cast<int>(std::round(0.150 * sample_rate / hop_samples)));
    const int touch_f = std::max(2, static_cast<int>(std::round(0.025 * sample_rate / hop_samples)));
    const int sib_max_gap = std::max(10, static_cast<int>(std::round(0.175 * sample_rate / hop_samples)));
    const int br_max_gap = std::max(40, static_cast<int>(std::round(1.000 * sample_rate / hop_samples)));

    // Context-aware region shaping: upgrade/demote unvoiced regions cleanly
    for (int f = 0; f < n_frames; ) {
        if (cand[static_cast<size_t>(f)] == 0) { ++f; continue; }
        int s = f;
        int sib_cnt = 0;
        int min_d = 100000;
        while (f < n_frames && cand[static_cast<size_t>(f)] != 0) {
            if (cand[static_cast<size_t>(f)] == 1) ++sib_cnt;
            min_d = std::min(min_d, dist_v[static_cast<size_t>(f)]);
            ++f;
        }
        int e = f;
        int len = e - s;
        bool touches_v = (min_d <= touch_f);

        if (len >= long_br_f) {
            // Long noise span (>= 150ms): Breath by default, except a crisp sibilant edge touching voicing!
            if (min_d <= br_max_gap) {
                for (int k = s; k < e; ++k) {
                    bool sib_edge = (cand[static_cast<size_t>(k)] == 1) && (dist_v[static_cast<size_t>(k)] <= touch_f + 4);
                    zones[static_cast<size_t>(k)] = sib_edge ? ZONE_CONSONANT : ZONE_BREATH;
                }
            }
        } else if (sib_cnt * 2 >= len && len >= min_sib_f && min_d <= sib_max_gap) {
            for (int k = s; k < e; ++k) zones[static_cast<size_t>(k)] = ZONE_CONSONANT;
        } else if (touches_v && len >= min_sib_f && sib_cnt > 0) {
            for (int k = s; k < e; ++k) zones[static_cast<size_t>(k)] = ZONE_CONSONANT;
        } else if (len >= min_br_f && min_d <= br_max_gap) {
            for (int k = s; k < e; ++k) zones[static_cast<size_t>(k)] = ZONE_BREATH;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Interior-Faded Sibilance/Breath Protection Blend Mask
//    Returns per-sample weight in [0, 1] (1 = synthesized, 0 = untouched original).
//    Fades stay strictly inside each noise run so pitch-shifted voice never combs with dry!
// ---------------------------------------------------------------------------
inline std::vector<float> build_noise_protection_mask(
    const std::vector<uint8_t>& zones,
    int start_frame,
    int end_frame,
    int hop_samples,
    int region_samples,
    int fade_samples = 192,
    const std::vector<float>* voiced_conf = nullptr,
    const std::vector<float>* hf_ratio = nullptr
) {
    std::vector<float> mask(static_cast<size_t>(std::max(0, region_samples)), 1.0f);
    if (zones.empty() || region_samples <= 0 || hop_samples <= 0 || end_frame <= start_frame) return mask;

    const int n_f = end_frame - start_frame;
    const int half_hop = hop_samples / 2;
    auto is_noise_zone = [&](int abs_f) -> bool {
        if (abs_f < 0 || abs_f >= static_cast<int>(zones.size())) return false;
        uint8_t z = zones[static_cast<size_t>(abs_f)];
        if (z == ZONE_CONSONANT || z == ZONE_BREATH) return true;
        // Intra-blob sibilance gate: protect unvoiced high-HF consonant bursts trapped at blob edges!
        if (voiced_conf && hf_ratio &&
            abs_f < static_cast<int>(voiced_conf->size()) &&
            abs_f < static_cast<int>(hf_ratio->size())) {
            if ((*voiced_conf)[static_cast<size_t>(abs_f)] < 0.35f &&
                (*hf_ratio)[static_cast<size_t>(abs_f)] > 0.32f) {
                return true;
            }
        }
        return false;
    };

    int f = 0;
    while (f < n_f) {
        if (!is_noise_zone(start_frame + f)) { ++f; continue; }
        int rs = f;
        while (f < n_f && is_noise_zone(start_frame + f)) ++f;
        int re = f;

        bool fade_in = (rs > 0);
        bool fade_out = (re < n_f);
        int s0 = fade_in ? std::clamp(rs * hop_samples - half_hop, 0, region_samples) : 0;
        int s1 = fade_out ? std::clamp(re * hop_samples - half_hop, 0, region_samples) : region_samples;
        int len = s1 - s0;
        if (len <= 0) continue;

        int fade = std::min(fade_samples, len / 4);
        for (int s = s0; s < s1; ++s) {
            float keep_orig = 1.0f;
            if (fade_in && fade > 0 && s < s0 + fade) {
                keep_orig = static_cast<float>(s - s0 + 1) / static_cast<float>(fade + 1);
            }
            if (fade_out && fade > 0 && s >= s1 - fade) {
                keep_orig = std::min(keep_orig, static_cast<float>(s1 - s) / static_cast<float>(fade + 1));
            }
            mask[static_cast<size_t>(s)] *= (1.0f - keep_orig);
        }
    }
    return mask;
}

// ---------------------------------------------------------------------------
// 5. Consonant-Anchored Note Edges & Interactive BreathBlob Extraction
// ---------------------------------------------------------------------------
inline void attach_consonant_edges_to_blobs(
    std::vector<PitchBlob>& blobs,
    const std::vector<uint8_t>& zones,
    int num_frames
) {
    if (blobs.empty() || zones.empty() || num_frames <= 0) return;
    constexpr int kMaxOnset = 60;  // 300 ms @ 5ms hop
    constexpr int kMaxCoda = 50;   // 250 ms @ 5ms hop
    constexpr int kMaxClosure = 9; // 45 ms stop closure inside clusters ("st", "ks")

    for (size_t i = 0; i < blobs.size(); ++i) {
        int v_start = std::clamp(blobs[i].start_frame, 0, num_frames);
        int v_end = std::clamp(blobs[i].end_frame, v_start, num_frames);
        int prev_end = (i > 0) ? std::clamp(blobs[i - 1].end_frame, 0, v_start) : 0;
        int next_start = (i + 1 < blobs.size()) ? std::clamp(blobs[i + 1].start_frame, v_end, num_frames) : num_frames;

        // Scan backward from vowel onset for leading consonant cluster (bridging stop closures
        // or brief <= 25ms vowel-onset transition frames, while stopping at prev blob or >= 50ms breaths!)
        int floor_f = std::max({prev_end, v_start - kMaxOnset, 0});
        int onset_s = v_start;
        int closure_run = 0;
        for (int f = v_start - 1; f >= floor_f; --f) {
            uint8_t z = zones[static_cast<size_t>(f)];
            if (z == ZONE_CONSONANT) {
                onset_s = f;
                closure_run = 0;
            } else if (closure_run < kMaxClosure) {
                // Stop if we hit a real sustained breath (>= 6 frames = 30ms)
                if (z == ZONE_BREATH) {
                    int b_run = 0;
                    for (int bf = f; bf >= floor_f && zones[static_cast<size_t>(bf)] == ZONE_BREATH && b_run < 6; --bf) ++b_run;
                    if (b_run >= 6) break;
                }
                ++closure_run;
            } else {
                break;
            }
        }
        blobs[i].onset_start_frame = onset_s;

        // Scan forward from vowel end for coda consonants (only before breath/silence, never stealing next onset!)
        int ceil_f = std::min({next_start, v_end + kMaxCoda, num_frames});
        int coda_e = v_end;
        closure_run = 0;
        for (int f = v_end; f < ceil_f; ++f) {
            uint8_t z = zones[static_cast<size_t>(f)];
            if (z == ZONE_CONSONANT) {
                coda_e = f + 1;
                closure_run = 0;
            } else if (z == ZONE_SILENCE && closure_run < kMaxClosure) {
                ++closure_run;
            } else {
                break;
            }
        }
        blobs[i].coda_end_frame = coda_e;
    }

    // Ensure consecutive syllables never overlap: next syllable's onset wins shared consonants!
    for (size_t i = 0; i + 1 < blobs.size(); ++i) {
        if (blobs[i].coda_end_frame > blobs[i + 1].onset_start_frame) {
            blobs[i].coda_end_frame = std::max(blobs[i].end_frame, blobs[i + 1].onset_start_frame);
        }
    }
}

inline std::vector<BreathBlob> extract_breath_blobs(
    const std::vector<uint8_t>& zones,
    const std::vector<PitchBlob>& blobs,
    int num_frames
) {
    std::vector<BreathBlob> out;
    if (zones.empty() || num_frames <= 0) return out;
    constexpr int kMinBreathFrames = 10; // 50 ms
    constexpr int kBridgeFrames = 6;     // 30 ms

    for (int f = 0; f < num_frames; ) {
        if (zones[static_cast<size_t>(f)] != ZONE_BREATH) { ++f; continue; }
        int s = f;
        while (f < num_frames) {
            if (zones[static_cast<size_t>(f)] == ZONE_BREATH) { ++f; continue; }
            int g = f;
            while (g < num_frames && g - f <= kBridgeFrames && zones[static_cast<size_t>(g)] == ZONE_SILENCE) ++g;
            if (g < num_frames && g - f <= kBridgeFrames && zones[static_cast<size_t>(g)] == ZONE_BREATH) {
                f = g;
            } else {
                break;
            }
        }
        int e = f;
        if (e - s < kMinBreathFrames) continue;

        // Anchor to nearest pitched blob (preferring the syllable the inhale leads into within 0.6 s)
        float anchor_m = 60.0f;
        int best_dist = 1000000;
        for (const auto& b : blobs) {
            int d = (b.start_frame >= e) ? (b.start_frame - e) : ((s >= b.end_frame) ? (s - b.end_frame) * 2 : 0);
            if (d < best_dist) {
                best_dist = d;
                anchor_m = b.orig_midi;
            }
        }
        BreathBlob bb;
        bb.start_frame = s;
        bb.end_frame = e;
        bb.anchor_midi = anchor_m;
        bb.gain_db = 0.0f;
        out.push_back(bb);
    }
    return out;
}

// ---------------------------------------------------------------------------
// 6. Vowel-Preserving Piecewise BlobTimeMap (for Timing Edge Trims & Curves)
// ---------------------------------------------------------------------------
class BlobTimeMap {
public:
    struct Seg {
        double src_s = 0.0, src_e = 0.0;
        double dst_s = 0.0, dst_e = 0.0;
        bool is_vowel = false;
    };

    static BlobTimeMap build(
        const std::vector<uint8_t>& zones,
        int src_start, int src_end,
        double dst_start, double dst_end,
        double min_vowel_share = 0.30
    ) {
        BlobTimeMap map;
        const int src_len = src_end - src_start;
        const double dst_len = dst_end - dst_start;
        if (src_len <= 0 || dst_len <= 0.0) return map;
        if (std::abs(dst_len - static_cast<double>(src_len)) < 1e-6) {
            map.segs_.push_back({static_cast<double>(src_start), static_cast<double>(src_end), dst_start, dst_end, false});
            return map;
        }

        struct Run { int s, e; bool vowel; };
        std::vector<Run> runs;
        double total_vowel = 0.0, total_cons = 0.0;
        for (int i = 0; i < src_len; ) {
            int af = src_start + i;
            bool v = (af >= 0 && af < static_cast<int>(zones.size()) && zones[static_cast<size_t>(af)] == ZONE_VOWEL);
            int j = i + 1;
            while (j < src_len) {
                int af2 = src_start + j;
                bool v2 = (af2 >= 0 && af2 < static_cast<int>(zones.size()) && zones[static_cast<size_t>(af2)] == ZONE_VOWEL);
                if (v2 != v) break;
                ++j;
            }
            runs.push_back({src_start + i, src_start + j, v});
            if (v) total_vowel += static_cast<double>(j - i);
            else total_cons += static_cast<double>(j - i);
            i = j;
        }

        if (total_vowel < 3.0) {
            map.segs_.push_back({static_cast<double>(src_start), static_cast<double>(src_end), dst_start, dst_end, false});
            return map;
        }

        // Keep consonants strictly 1:1 unless squeezing vowel below `min_vowel_share` (30%)!
        double cons_scale = 1.0;
        double vowel_dst = dst_len - total_cons;
        double min_vowel_dst = std::max(3.0, total_vowel * min_vowel_share);
        if (vowel_dst < min_vowel_dst) {
            vowel_dst = std::min(min_vowel_dst, dst_len * (total_vowel / static_cast<double>(src_len)));
            double rem_cons = std::max(1.0, dst_len - vowel_dst);
            cons_scale = (total_cons > 0.0) ? (rem_cons / total_cons) : 1.0;
        }
        double vowel_scale = vowel_dst / total_vowel;

        double cur_dst = dst_start;
        for (const auto& r : runs) {
            double rlen = static_cast<double>(r.e - r.s);
            double dlen = rlen * (r.vowel ? vowel_scale : cons_scale);
            map.segs_.push_back({static_cast<double>(r.s), static_cast<double>(r.e), cur_dst, cur_dst + dlen, r.vowel});
            cur_dst += dlen;
        }
        if (!map.segs_.empty()) map.segs_.back().dst_e = dst_end;
        return map;
    }

    double source_at(double dst_frame) const {
        if (segs_.empty()) return dst_frame;
        if (dst_frame <= segs_.front().dst_s) return segs_.front().src_s;
        for (const auto& s : segs_) {
            if (dst_frame <= s.dst_e) {
                double span = std::max(1e-9, s.dst_e - s.dst_s);
                double u = (dst_frame - s.dst_s) / span;
                return s.src_s + u * (s.src_e - s.src_s);
            }
        }
        return segs_.back().src_e;
    }

    double dest_at(double src_frame) const {
        if (segs_.empty()) return src_frame;
        if (src_frame <= segs_.front().src_s) return segs_.front().dst_s;
        for (const auto& s : segs_) {
            if (src_frame <= s.src_e) {
                double span = std::max(1e-9, s.src_e - s.src_s);
                double u = (src_frame - s.src_s) / span;
                return s.dst_s + u * (s.dst_e - s.dst_s);
            }
        }
        return segs_.back().dst_e;
    }

    bool is_unscaled_consonant(double dst_frame) const {
        for (const auto& s : segs_) {
            if (dst_frame >= s.dst_s && dst_frame <= s.dst_e) {
                if (s.is_vowel) return false;
                double src_len = s.src_e - s.src_s;
                double dst_len = s.dst_e - s.dst_s;
                return std::abs(dst_len - src_len) < 1e-3;
            }
        }
        return false;
    }

    std::vector<float> resample_curve(const std::vector<float>& src_curve, int src_origin, int dst_start, int dst_len) const {
        std::vector<float> out(static_cast<size_t>(std::max(0, dst_len)), 0.0f);
        if (src_curve.empty() || dst_len <= 0) return out;
        int last = static_cast<int>(src_curve.size()) - 1;
        for (int i = 0; i < dst_len; ++i) {
            double sf = source_at(static_cast<double>(dst_start + i) + 0.5) - 0.5 - static_cast<double>(src_origin);
            double clamped = std::clamp(sf, 0.0, static_cast<double>(last));
            int i0 = static_cast<int>(std::floor(clamped));
            int i1 = std::min(i0 + 1, last);
            float frac = static_cast<float>(clamped - i0);
            out[static_cast<size_t>(i)] = src_curve[static_cast<size_t>(i0)] * (1.0f - frac) +
                                          src_curve[static_cast<size_t>(i1)] * frac;
        }
        return out;
    }

    const std::vector<Seg>& segments() const { return segs_; }

private:
    std::vector<Seg> segs_;
};

} // namespace vocal_dsp
} // namespace nova_align
