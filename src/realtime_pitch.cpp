#include "realtime_pitch.h"

#include <fftw3.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>

namespace nova_align {

namespace {

static constexpr float PI_F = 3.14159265358979323846f;
static std::mutex g_rt_fftw_mutex;

inline float lin_to_dbfs(float x) {
    return 20.0f * std::log10(std::max(x, 1e-6f));
}

inline float hz_to_midi_rt(float hz) {
    if (hz <= 20.0f) return 0.0f;
    return 69.0f + 12.0f * std::log2(hz / 440.0f);
}

inline float midi_to_hz_rt(float midi) {
    return 440.0f * std::pow(2.0f, (midi - 69.0f) / 12.0f);
}

inline float median3_rt(float a, float b, float c) noexcept {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return b;
}

inline std::string midi_to_note_label(int midi) {
    static const char* NAMES[12] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
    int pc = ((midi % 12) + 12) % 12;
    int oct = (midi / 12) - 1;
    return std::string(NAMES[pc]) + std::to_string(oct);
}

} // namespace

RealtimePitchTracker::RealtimePitchTracker(double sample_rate)
    : sample_rate_(sample_rate > 8000.0 ? sample_rate : 48000.0) {
    std::lock_guard<std::mutex> lk(g_rt_fftw_mutex);
    fft_time_ = fftwf_alloc_real(FFT_LEN);
    fft_freq_ = reinterpret_cast<float*>(fftwf_alloc_complex(FFT_LEN / 2 + 1));
    fft_acf_  = fftwf_alloc_real(FFT_LEN);
    if (fft_time_ && fft_freq_ && fft_acf_) {
        plan_fwd_ = fftwf_plan_dft_r2c_1d(FFT_LEN, fft_time_, reinterpret_cast<fftwf_complex*>(fft_freq_), FFTW_ESTIMATE);
        plan_inv_ = fftwf_plan_dft_c2r_1d(FFT_LEN, reinterpret_cast<fftwf_complex*>(fft_freq_), fft_acf_, FFTW_ESTIMATE);
    }
    update_prefilter_coeffs();
    reset();
}

RealtimePitchTracker::~RealtimePitchTracker() {
    std::lock_guard<std::mutex> lk(g_rt_fftw_mutex);
    if (plan_fwd_) fftwf_destroy_plan(plan_fwd_);
    if (plan_inv_) fftwf_destroy_plan(plan_inv_);
    if (fft_time_) fftwf_free(fft_time_);
    if (fft_freq_) fftwf_free(fft_freq_);
    if (fft_acf_)  fftwf_free(fft_acf_);
}

void RealtimePitchTracker::update_prefilter_coeffs() {
    const double sr = std::max(8000.0, sample_rate_);
    // Analysis-only 2nd-order Butterworth 60 Hz HPF (strips DC, 50/60 Hz hum, mic thumps & sub-rumble;
    // < 0.6 dB attenuation at G2/98 Hz, ~0 dB above 120 Hz, preserves D4-F4 upper harmonics intact)
    const double fc_hp = std::clamp(60.0, 20.0, sr * 0.25);
    const double w0 = 2.0 * static_cast<double>(PI_F) * fc_hp / sr;
    const double cos_w0 = std::cos(w0);
    const double sin_w0 = std::sin(w0);
    const double alpha = sin_w0 / std::sqrt(2.0);
    const double inv_a0 = 1.0 / (1.0 + alpha);
    hpf_b0_ = static_cast<float>(((1.0 + cos_w0) * 0.5) * inv_a0);
    hpf_b1_ = static_cast<float>((-(1.0 + cos_w0)) * inv_a0);
    hpf_b2_ = static_cast<float>(((1.0 + cos_w0) * 0.5) * inv_a0);
    hpf_a1_ = static_cast<float>((-2.0 * cos_w0) * inv_a0);
    hpf_a2_ = static_cast<float>((1.0 - alpha) * inv_a0);
}

void RealtimePitchTracker::reset() {
    std::memset(ring_, 0, sizeof(ring_));
    std::memset(nsdf_, 0, sizeof(nsdf_));
    std::memset(med_buf_, 0, sizeof(med_buf_));
    std::memset(center_win_, 0, sizeof(center_win_));
    hpf_z1_ = 0.0f;
    hpf_z2_ = 0.0f;
    ring_pos_ = 0;
    hop_accum_ = 0;
    samples_seen_ = 0;
    prev_voiced_midi_ = 0.0f;
    raw_last_midi_ = 0.0f;
    smooth_midi_ = 0.0f;
    last_voiced_conf_ = 0.0f;
    voiced_hold_hops_ = 0;
    unvoiced_streak_ = 0;
    octave_jump_streak_ = 0;
    med_idx_ = 0;
    med_init_ = false;
    center_head_ = 0;
    center_count_ = 0;
    center_sum_ = 0.0;
    center_midi_ = 0.0f;
    pitch_dev_ema_ = 0.0f;
    jump_confirm_hops_ = 0;
    peak_hold_lin_ = 0.0f;
    consec_clip_ = 0;
    inst_peak_db_.store(-96.0f, std::memory_order_relaxed);
    hold_peak_db_.store(-96.0f, std::memory_order_relaxed);
    rms_db_.store(-96.0f, std::memory_order_relaxed);
    live_rms_.store(0.0f, std::memory_order_relaxed);
    clip_count_.store(0u, std::memory_order_relaxed);
    headroom_state_.store(static_cast<uint8_t>(HeadroomState::Quiet), std::memory_order_relaxed);
    latest_midi_.store(0.0f, std::memory_order_relaxed);
    latest_hz_.store(0.0f, std::memory_order_relaxed);
    latest_conf_.store(0.0f, std::memory_order_relaxed);
    latest_beat_.store(0.0, std::memory_order_relaxed);
    latest_center_midi_.store(0.0f, std::memory_order_relaxed);
    latest_stability_st_.store(0.0f, std::memory_order_relaxed);
    trail_write_.store(0u, std::memory_order_release);
}

void RealtimePitchTracker::set_sample_rate(double sr) {
    if (sr > 8000.0 && std::fabs(sr - sample_rate_) > 1e-3) {
        sample_rate_ = sr;
        update_prefilter_coeffs();
    }
}

void RealtimePitchTracker::set_noise_gate_db(float db) {
    float lin = std::pow(10.0f, std::clamp(db, -80.0f, -12.0f) / 20.0f);
    gate_lin_.store(lin, std::memory_order_relaxed);
}

void RealtimePitchTracker::reset_peak_hold() {
    peak_reset_req_.store(true, std::memory_order_release);
    hold_peak_db_.store(-96.0f, std::memory_order_relaxed);
    clip_count_.store(0u, std::memory_order_relaxed);
    headroom_state_.store(static_cast<uint8_t>(HeadroomState::Quiet), std::memory_order_relaxed);
}

void RealtimePitchTracker::push_samples(const float* mono, int count, double start_beat, double beats_per_sample) {
    if (!mono || count <= 0) return;

    if (peak_reset_req_.exchange(false, std::memory_order_acquire)) {
        peak_hold_lin_ = 0.0f;
        consec_clip_ = 0u;
    }

    float block_peak = 0.0f;
    double block_sq = 0.0;
    uint32_t new_clips = 0;

    // Window-center beat offset: WIN_SIZE/2 (analysis window midpoint) + HOP_LEN (median3 center)
    // aligns live SingGuide pitch ribbon dead-on with Guide notes instead of trailing-edge lag.
    const double win_center_samples = 0.5 * static_cast<double>(WIN_SIZE - 1) + static_cast<double>(HOP_LEN);

    for (int i = 0; i < count; ++i) {
        float x = std::isfinite(mono[i]) ? mono[i] : 0.0f;
        float ax = std::fabs(x);
        if (ax > block_peak) block_peak = ax;
        block_sq += static_cast<double>(x) * static_cast<double>(x);

        if (ax >= 0.999f) {
            ++consec_clip_;
            if (consec_clip_ >= 3u) ++new_clips;
        } else {
            consec_clip_ = 0u;
        }

        // Analysis-only 60 Hz 2nd-order Butterworth HPF (DF2T)
        float hp = hpf_b0_ * x + hpf_z1_;
        hpf_z1_ = hpf_b1_ * x - hpf_a1_ * hp + hpf_z2_;
        hpf_z2_ = hpf_b2_ * x - hpf_a2_ * hp;
        if (!std::isfinite(hpf_z1_) || std::fabs(hpf_z1_) < 1e-20f) hpf_z1_ = 0.0f;
        if (!std::isfinite(hpf_z2_) || std::fabs(hpf_z2_) < 1e-20f) hpf_z2_ = 0.0f;

        ring_[ring_pos_] = hp;
        ring_pos_ = (ring_pos_ + 1) & (WIN_SIZE - 1);
        ++samples_seen_;
        ++hop_accum_;

        if (hop_accum_ >= HOP_LEN) {
            hop_accum_ = 0;
            if (samples_seen_ >= WIN_SIZE) {
                double beat_center = start_beat + (static_cast<double>(i) - win_center_samples) * beats_per_sample;
                if (beats_per_sample > 0.0 && beat_center < 0.0) {
                    beat_center = 0.0;
                }
                analyze_window(beat_center);
            }
        }
    }

    float block_rms = std::sqrt(static_cast<float>(block_sq / static_cast<double>(count)));
    float decay = std::pow(10.0f, (-18.0f * (static_cast<float>(count) / static_cast<float>(sample_rate_))) / 20.0f);
    peak_hold_lin_ = std::max(block_peak, peak_hold_lin_ * decay);

    float inst_db = lin_to_dbfs(block_peak);
    float hold_db = lin_to_dbfs(peak_hold_lin_);
    float r_db = lin_to_dbfs(block_rms);

    live_rms_.store(block_rms, std::memory_order_relaxed);
    inst_peak_db_.store(inst_db, std::memory_order_relaxed);
    hold_peak_db_.store(hold_db, std::memory_order_relaxed);
    rms_db_.store(r_db, std::memory_order_relaxed);
    if (new_clips > 0u) {
        clip_count_.fetch_add(new_clips, std::memory_order_relaxed);
    }

    HeadroomState hs = HeadroomState::Optimal;
    if (new_clips > 0u || hold_db > -3.0f) {
        hs = HeadroomState::Clip;
    } else if (hold_db > -6.0f) {
        hs = HeadroomState::Hot;
    } else if (hold_db < -24.0f) {
        hs = HeadroomState::Quiet;
    }
    headroom_state_.store(static_cast<uint8_t>(hs), std::memory_order_relaxed);
}

void RealtimePitchTracker::analyze_window(double beat_center) {
    if (!plan_fwd_ || !plan_inv_ || !fft_time_ || !fft_freq_ || !fft_acf_) return;

    // 1. Copy latest WIN_SIZE prefiltered samples in chronological order, remove residual DC, compute RMS & energy
    double mean = 0.0;
    for (int i = 0; i < WIN_SIZE; ++i) {
        mean += ring_[(ring_pos_ + i) & (WIN_SIZE - 1)];
    }
    mean /= static_cast<double>(WIN_SIZE);

    double e0 = 0.0;
    for (int i = 0; i < WIN_SIZE; ++i) {
        float v = ring_[(ring_pos_ + i) & (WIN_SIZE - 1)] - static_cast<float>(mean);
        fft_time_[i] = v;
        e0 += static_cast<double>(v) * static_cast<double>(v);
    }
    std::memset(fft_time_ + WIN_SIZE, 0, (FFT_LEN - WIN_SIZE) * sizeof(float));

    float rms = std::sqrt(static_cast<float>(e0 / static_cast<double>(WIN_SIZE)));
    float rms_db = lin_to_dbfs(rms);
    const float gate = gate_lin_.load(std::memory_order_relaxed);

    // Voicing hysteresis: slightly lower RMS & NSDF clarity thresholds while already voiced
    const bool prev_voiced = (voiced_hold_hops_ > 0);
    const float eff_gate = prev_voiced ? (gate * 0.72f) : gate;
    const float voice_nsdf_thresh = prev_voiced ? 0.44f : 0.56f;
    const int hold_hops_max = std::clamp(
        static_cast<int>(std::lround(0.021 * sample_rate_ / static_cast<double>(HOP_LEN))),
        4, 16); // ~21 ms hangover (8 hops @ 48 kHz / 128 hop)

    float out_hz = 0.0f;
    float out_midi = 0.0f;
    float out_conf = 0.0f;
    bool got_voiced = false;

    if (rms >= eff_gate && e0 > 1e-9) {
        // 2. FFT-accelerated autocorrelation r(tau) via Wiener-Khinchin theorem
        fftwf_execute(plan_fwd_);
        const int n_bins = FFT_LEN / 2 + 1;
        for (int b = 0; b < n_bins; ++b) {
            float re = fft_freq_[b * 2 + 0];
            float im = fft_freq_[b * 2 + 1];
            fft_freq_[b * 2 + 0] = re * re + im * im;
            fft_freq_[b * 2 + 1] = 0.0f;
        }
        fftwf_execute(plan_inv_);

        const double inv_fft = 1.0 / static_cast<double>(FFT_LEN);
        const int min_tau = std::max(16, static_cast<int>(std::floor(sample_rate_ / 950.0)));
        const int max_tau = std::min(WIN_SIZE - 32, static_cast<int>(std::ceil(sample_rate_ / 75.0)));

        // 3. Exact McLeod NSDF: nsdf(tau) = 2 * r(tau) / m(tau), O(N) running m(tau)
        double m_tau = 2.0 * e0;
        nsdf_[0] = 1.0f;
        for (int tau = 1; tau <= max_tau + 1 && tau < WIN_SIZE; ++tau) {
            float xl = fft_time_[tau - 1];
            float xr = fft_time_[WIN_SIZE - tau];
            m_tau -= static_cast<double>(xl) * xl + static_cast<double>(xr) * xr;
            if (m_tau > 1e-10) {
                double r_tau = static_cast<double>(fft_acf_[tau]) * inv_fft;
                nsdf_[tau] = static_cast<float>(std::clamp((2.0 * r_tau) / m_tau, -1.0, 1.0));
            } else {
                nsdf_[tau] = 0.0f;
            }
        }

        // 4. Key-maximum lobe extraction (McLeod & Wyvill 2005)
        struct Peak { int tau; float val; };
        Peak peaks[32];
        int n_peaks = 0;

        int t = 1;
        // Skip initial positive lobe starting from tau=0 until first non-positive crossing
        while (t <= max_tau && nsdf_[t] > 0.0f) ++t;

        bool in_pos = false;
        int cur_best_tau = 0;
        float cur_best_val = -1.0f;
        for (; t <= max_tau; ++t) {
            float v = nsdf_[t];
            if (v > 0.0f) {
                if (!in_pos) {
                    in_pos = true;
                    cur_best_tau = t;
                    cur_best_val = v;
                } else if (v > cur_best_val) {
                    cur_best_tau = t;
                    cur_best_val = v;
                }
            } else if (in_pos) {
                if (cur_best_tau >= min_tau && cur_best_tau <= max_tau && cur_best_val > 0.25f && n_peaks < 32) {
                    peaks[n_peaks++] = {cur_best_tau, cur_best_val};
                }
                in_pos = false;
            }
        }
        if (in_pos && cur_best_tau >= min_tau && cur_best_tau <= max_tau && cur_best_val > 0.25f && n_peaks < 32) {
            peaks[n_peaks++] = {cur_best_tau, cur_best_val};
        }

        if (n_peaks > 0) {
            float n_max = 0.0f;
            for (int i = 0; i < n_peaks; ++i) n_max = std::max(n_max, peaks[i].val);

            if (n_max >= voice_nsdf_thresh) {
                const float k_thresh = 0.88f * n_max;
                int chosen_idx = -1;
                for (int i = 0; i < n_peaks; ++i) {
                    if (peaks[i].val >= k_thresh) {
                        chosen_idx = i;
                        break;
                    }
                }
                if (chosen_idx < 0) chosen_idx = 0;

                auto refine_midi = [&](int tau_i) -> float {
                    float rt = static_cast<float>(tau_i);
                    if (tau_i > 1 && tau_i + 1 < WIN_SIZE) {
                        float y0 = nsdf_[tau_i - 1], y1 = nsdf_[tau_i], y2 = nsdf_[tau_i + 1];
                        float denom = 2.0f * (2.0f * y1 - y2 - y0);
                        if (std::fabs(denom) > 1e-8f) {
                            float delta = (y2 - y0) / denom;
                            if (std::fabs(delta) < 1.0f) rt += delta;
                        }
                    }
                    return hz_to_midi_rt(static_cast<float>(sample_rate_) / std::max(1.0f, rt));
                };

                float cand_midi = refine_midi(peaks[chosen_idx].tau);
                float cand_val = peaks[chosen_idx].val;
                bool octave_leap_confirmed = false;

                // 5. Streak-confirmed (>= 3 hops) octave-jump / subharmonic continuity guard:
                // Hold continuous track across 1..2 frame +/-12 st glitches when a clear
                // candidate within 2.8 st exists; commit genuine octave leaps on hop 3 (~8 ms).
                if (prev_voiced && raw_last_midi_ > 24.0f && n_peaks > 1) {
                    float jump_st = std::fabs(cand_midi - raw_last_midi_);
                    if (jump_st > 9.5f && jump_st < 14.5f) {
                        const float cont_min_val = std::max(0.42f, 0.65f * n_max);
                        int cont_idx = -1;
                        float cont_midi = 0.0f;
                        float cont_val = -1.0f;
                        for (int i = 0; i < n_peaks; ++i) {
                            if (i == chosen_idx || peaks[i].val < cont_min_val) continue;
                            float alt_m = refine_midi(peaks[i].tau);
                            if (std::fabs(alt_m - raw_last_midi_) < 2.8f && peaks[i].val > cont_val) {
                                cont_idx = i;
                                cont_midi = alt_m;
                                cont_val = peaks[i].val;
                            }
                        }
                        if (cont_idx >= 0) {
                            ++octave_jump_streak_;
                            // Hold continuous pitch across 1..2 frame glitches, OR whenever the
                            // continuous fundamental peak still has strictly higher NSDF clarity
                            // than the octave harmonic peak (prevents +12st F1/H2 formant flips
                            // while still committing real octave leaps on hop 3).
                            if (octave_jump_streak_ < 3 || cont_val > cand_val * 1.015f) {
                                cand_midi = cont_midi;
                                cand_val = cont_val;
                            } else {
                                octave_leap_confirmed = true;
                                octave_jump_streak_ = 0;
                            }
                        } else {
                            octave_jump_streak_ = 0;
                        }
                    } else {
                        octave_jump_streak_ = 0;
                    }
                } else {
                    octave_jump_streak_ = 0;
                }

                float cand_hz = midi_to_hz_rt(cand_midi);
                if (cand_hz >= 75.0f && cand_hz <= 950.0f) {
                    const bool is_new_onset = (!prev_voiced && unvoiced_streak_ > 4) || !med_init_;
                    voiced_hold_hops_ = hold_hops_max;
                    unvoiced_streak_ = 0;
                    raw_last_midi_ = cand_midi;

                    // 6. 3-frame zero-lag median3 spike filter
                    if (is_new_onset || octave_leap_confirmed) {
                        med_buf_[0] = med_buf_[1] = med_buf_[2] = cand_midi;
                        med_idx_ = 0;
                        med_init_ = true;
                    } else {
                        med_buf_[med_idx_] = cand_midi;
                        med_idx_ = (med_idx_ + 1) % 3;
                    }
                    const float p_inst = median3_rt(med_buf_[0], med_buf_[1], med_buf_[2]);

                    // 7. Vibrato-aware note-center & gentle display smoothing (~185 ms vibrato notch,
                    //    instant reset on onsets/leaps so live visual feedback has zero heavy lag)
                    const int win_len = std::clamp(
                        static_cast<int>(std::lround(0.185 * sample_rate_ / static_cast<double>(HOP_LEN))),
                        16, CENTER_WIN_MAX);
                    if (is_new_onset || octave_leap_confirmed || center_count_ == 0) {
                        center_win_[0] = p_inst;
                        center_head_ = 1 % win_len;
                        center_count_ = 1;
                        center_sum_ = static_cast<double>(p_inst);
                        center_midi_ = p_inst;
                        pitch_dev_ema_ = 0.0f;
                        jump_confirm_hops_ = 0;
                        smooth_midi_ = p_inst;
                    } else {
                        const float dev = p_inst - center_midi_;
                        const float adev = std::fabs(dev);
                        bool do_jump = false;
                        if (adev > 1.35f) {
                            do_jump = true;
                        } else if (adev > 0.78f) {
                            if (++jump_confirm_hops_ >= 2) do_jump = true;
                        } else {
                            jump_confirm_hops_ = 0;
                        }

                        if (do_jump) {
                            center_win_[0] = p_inst;
                            center_head_ = 1 % win_len;
                            center_count_ = 1;
                            center_sum_ = static_cast<double>(p_inst);
                            center_midi_ = p_inst;
                            jump_confirm_hops_ = 0;
                            pitch_dev_ema_ *= 0.5f;
                            // Instant step on melodic leaps; snappy transition on semitone steps
                            smooth_midi_ = (adev >= 1.5f) ? p_inst : (smooth_midi_ * 0.25f + p_inst * 0.75f);
                        } else {
                            if (center_count_ < win_len) {
                                center_win_[center_head_] = p_inst;
                                center_sum_ += static_cast<double>(p_inst);
                                ++center_count_;
                                center_head_ = (center_head_ + 1) % win_len;
                            } else {
                                center_sum_ -= static_cast<double>(center_win_[center_head_]);
                                center_win_[center_head_] = p_inst;
                                center_sum_ += static_cast<double>(p_inst);
                                center_head_ = (center_head_ + 1) % win_len;
                                // Periodic exact re-sum on wrap prevents any long-run float drift
                                if (center_head_ == 0) {
                                    double s = 0.0;
                                    for (int k = 0; k < center_count_; ++k) s += static_cast<double>(center_win_[k]);
                                    center_sum_ = s;
                                }
                            }
                            center_midi_ = static_cast<float>(center_sum_ / static_cast<double>(std::max(1, center_count_)));

                            const float cur_dev = p_inst - center_midi_;
                            pitch_dev_ema_ = pitch_dev_ema_ * 0.85f + std::fabs(cur_dev) * 0.15f;

                            // Gentle vibrato-aware display pitch: preserves live pitch feel & natural
                            // vibrato motion while calming jitter (~28% excursion softening + ~4 ms EMA)
                            const float target_disp = center_midi_ + cur_dev * 0.72f;
                            smooth_midi_ = smooth_midi_ * 0.45f + target_disp * 0.55f;
                        }
                    }

                    prev_voiced_midi_ = smooth_midi_;
                    out_midi = smooth_midi_;
                    out_hz = midi_to_hz_rt(out_midi);
                    out_conf = std::clamp(cand_val, 0.0f, 1.0f);
                    last_voiced_conf_ = out_conf;
                    got_voiced = true;
                }
            }
        }
    }

    if (!got_voiced) {
        octave_jump_streak_ = 0;
        if (voiced_hold_hops_ > 0 && smooth_midi_ > 24.0f) {
            // ~21 ms voicing hangover bridges brief consonant/fry dropouts without ribbon flicker
            --voiced_hold_hops_;
            out_midi = smooth_midi_;
            out_hz = midi_to_hz_rt(out_midi);
            last_voiced_conf_ = std::max(0.46f, last_voiced_conf_ * 0.95f);
            out_conf = last_voiced_conf_;
        } else {
            ++unvoiced_streak_;
            const int reset_hops = std::clamp(
                static_cast<int>(std::lround(0.027 * sample_rate_ / static_cast<double>(HOP_LEN))),
                6, 20);
            if (unvoiced_streak_ > reset_hops) {
                smooth_midi_ = 0.0f;
                prev_voiced_midi_ = 0.0f;
                raw_last_midi_ = 0.0f;
                last_voiced_conf_ = 0.0f;
                med_init_ = false;
                center_count_ = 0;
                center_head_ = 0;
                center_sum_ = 0.0;
                center_midi_ = 0.0f;
                pitch_dev_ema_ = 0.0f;
                jump_confirm_hops_ = 0;
            }
        }
    }

    latest_beat_.store(beat_center, std::memory_order_relaxed);
    latest_midi_.store(out_midi, std::memory_order_relaxed);
    latest_hz_.store(out_hz, std::memory_order_relaxed);
    latest_center_midi_.store(out_midi > 0.0f ? center_midi_ : 0.0f, std::memory_order_relaxed);
    latest_stability_st_.store(out_midi > 0.0f ? pitch_dev_ema_ : 0.0f, std::memory_order_relaxed);
    latest_conf_.store(out_conf, std::memory_order_release);

    uint32_t w = trail_write_.load(std::memory_order_relaxed);
    trail_[w & (TRAIL_CAP - 1u)] = PitchSample{beat_center, out_midi, out_hz, out_conf, rms_db};
    trail_write_.store(w + 1u, std::memory_order_release);
}

PitchSample RealtimePitchTracker::latest_pitch() const {
    PitchSample ps;
    ps.confidence = latest_conf_.load(std::memory_order_acquire);
    ps.midi = latest_midi_.load(std::memory_order_relaxed);
    ps.hz = latest_hz_.load(std::memory_order_relaxed);
    ps.beat = latest_beat_.load(std::memory_order_relaxed);
    ps.rms_db = rms_db_.load(std::memory_order_relaxed);
    return ps;
}

HeadroomSnapshot RealtimePitchTracker::headroom() const {
    HeadroomSnapshot hs;
    hs.inst_peak_dbfs = inst_peak_db_.load(std::memory_order_relaxed);
    hs.hold_peak_dbfs = hold_peak_db_.load(std::memory_order_relaxed);
    hs.rms_dbfs = rms_db_.load(std::memory_order_relaxed);
    hs.clip_count = clip_count_.load(std::memory_order_relaxed);
    hs.state = static_cast<HeadroomState>(headroom_state_.load(std::memory_order_relaxed));
    return hs;
}

size_t RealtimePitchTracker::read_trail(PitchSample* dst, size_t max_count) const {
    if (!dst || max_count == 0) return 0;
    uint32_t w = trail_write_.load(std::memory_order_acquire);
    uint32_t avail = std::min<uint32_t>(w, TRAIL_CAP);
    uint32_t n = std::min<uint32_t>(avail, static_cast<uint32_t>(max_count));
    uint32_t start = w - n;
    for (uint32_t i = 0; i < n; ++i) {
        dst[i] = trail_[(start + i) & (TRAIL_CAP - 1u)];
    }
    return static_cast<size_t>(n);
}

// ---------------------------------------------------------------------------
// 8-Metric Post-Take AKG P120 + Behringer UMC404HD Mic Diagnostics
// ---------------------------------------------------------------------------
MicDiag analyze_mic_diagnostics(
    const std::vector<float>& mono_48k,
    const Take* analyzed_take,
    const std::string& delivery_mode,
    double bpm,
    double start_beat,
    int session_grit_takes,
    float session_grit_sec
) {
    MicDiag d;
    if (mono_48k.size() < 1024) return d;

    const size_t N = mono_48k.size();
    const float sr = static_cast<float>(SAMPLE_RATE);

    // 1. Sample-level peak, RMS & consecutive-sample hard-clip detection
    float peak_lin = 0.0f;
    double sq_all = 0.0;
    int consec_clip = 0;
    for (size_t i = 0; i < N; ++i) {
        float x = std::isfinite(mono_48k[i]) ? mono_48k[i] : 0.0f;
        float ax = std::fabs(x);
        if (ax > peak_lin) peak_lin = ax;
        sq_all += static_cast<double>(x) * x;
        if (ax >= 0.999f) {
            ++consec_clip;
            if (consec_clip >= 3) ++d.clip_samples;
        } else {
            consec_clip = 0;
        }
    }
    d.peak_dbfs = lin_to_dbfs(peak_lin);
    d.rms_dbfs = lin_to_dbfs(std::sqrt(static_cast<float>(sq_all / static_cast<double>(N))));

    // 2. Frame-by-frame STFT (1024-pt Hann, 240-sample = 5ms hop) for bands 2..5, 7, 8
    constexpr int W = 1024;
    constexpr int H = 240;
    const int n_frames = static_cast<int>((N - W) / H) + 1;
    if (n_frames <= 0) return d;

    float* in_buf = nullptr;
    fftwf_complex* spec = nullptr;
    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_rt_fftw_mutex);
        in_buf = fftwf_alloc_real(W);
        spec = fftwf_alloc_complex(W / 2 + 1);
        plan = fftwf_plan_dft_r2c_1d(W, in_buf, spec, FFTW_ESTIMATE);
    }

    std::vector<float> hann(W);
    for (int i = 0; i < W; ++i) {
        hann[i] = 0.5f * (1.0f - std::cos(2.0f * PI_F * static_cast<float>(i) / static_cast<float>(W - 1)));
    }

    auto bin_of = [&](float hz) -> int {
        return std::clamp(static_cast<int>(std::round(hz * static_cast<float>(W) / sr)), 0, W / 2);
    };
    const int b20 = std::max(1, bin_of(20.0f));
    const int b90 = bin_of(90.0f);
    const int b100 = bin_of(100.0f);
    const int b250 = bin_of(250.0f);
    const int b300 = bin_of(300.0f);
    const int b1000 = bin_of(1000.0f);
    const int b4000 = bin_of(4000.0f);
    const int b5000 = bin_of(5000.0f);
    const int b9500 = bin_of(9500.0f);

    std::vector<float> frame_rms_db(static_cast<size_t>(n_frames), -96.0f);
    std::vector<float> sub_band_db(static_cast<size_t>(n_frames), -96.0f);
    std::vector<float> voiced_rms_dbs;
    std::vector<float> sib_ratios;
    double prox_lo_sum = 0.0, prox_mid_sum = 0.0;
    int prox_cnt = 0;
    double centroid_num = 0.0, centroid_den = 0.0;
    double flatness_sum = 0.0;
    int active_frames = 0;

    for (int f = 0; f < n_frames; ++f) {
        const size_t base = static_cast<size_t>(f) * H;
        double fsq = 0.0;
        int zc = 0;
        for (int i = 0; i < W; ++i) {
            float s = mono_48k[base + i];
            fsq += static_cast<double>(s) * s;
            if (i > 0 && ((s >= 0.0f) != (mono_48k[base + i - 1] >= 0.0f))) ++zc;
            in_buf[i] = s * hann[i];
        }
        float frms = std::sqrt(static_cast<float>(fsq / W));
        float fdb = lin_to_dbfs(frms);
        frame_rms_db[static_cast<size_t>(f)] = fdb;
        float zcr = static_cast<float>(zc) / static_cast<float>(W);

        fftwf_execute(plan);

        auto band_energy = [&](int b0, int b1) -> double {
            double e = 0.0;
            for (int b = b0; b <= b1; ++b) {
                double re = spec[b][0], im = spec[b][1];
                e += re * re + im * im;
            }
            return e;
        };

        double e_sub = band_energy(b20, b90);
        // Approximate time-domain sub-band RMS using Parseval scaling
        float sub_rms = std::sqrt(static_cast<float>((2.0 * e_sub) / (static_cast<double>(W) * W * 0.375)));
        sub_band_db[static_cast<size_t>(f)] = lin_to_dbfs(sub_rms);

        if (fdb > -34.0f) {
            ++active_frames;
            double e_tot = 1e-12;
            double log_sum = 0.0;
            int flat_bins = 0;
            for (int b = b100; b <= b9500; ++b) {
                double p = static_cast<double>(spec[b][0]) * spec[b][0] +
                           static_cast<double>(spec[b][1]) * spec[b][1];
                double hz = static_cast<double>(b) * sr / static_cast<double>(W);
                centroid_num += hz * p;
                centroid_den += p;
                e_tot += p;
                log_sum += std::log(p + 1e-12);
                ++flat_bins;
            }
            if (flat_bins > 0) {
                double gm = std::exp(log_sum / flat_bins);
                double am = e_tot / flat_bins;
                flatness_sum += (am > 1e-12) ? (gm / am) : 0.0;
            }

            bool is_vowel = (zcr < 0.12f);
            if (analyzed_take && f < static_cast<int>(analyzed_take->zones.size())) {
                is_vowel = (analyzed_take->zones[static_cast<size_t>(f)] == ZONE_VOWEL);
            }
            if (is_vowel) {
                voiced_rms_dbs.push_back(fdb);
                prox_lo_sum += band_energy(b100, b250);
                prox_mid_sum += band_energy(b1000, b4000);
                ++prox_cnt;
            }
            if (zcr > 0.14f) {
                double e_sib = band_energy(b5000, b9500);
                double e_body = band_energy(b300, b4000);
                float r_sib = static_cast<float>(10.0 * std::log10((e_sib + 1e-9) / (e_body + 1e-9)));
                sib_ratios.push_back(r_sib);
            }
        }
    }

    {
        std::lock_guard<std::mutex> lk(g_rt_fftw_mutex);
        if (plan) fftwf_destroy_plan(plan);
        if (in_buf) fftwf_free(in_buf);
        if (spec) fftwf_free(spec);
    }

    if (active_frames > 0 && centroid_den > 1e-12) {
        d.centroid_hz = static_cast<float>(centroid_num / centroid_den);
    }
    if (prox_cnt > 0) {
        d.proximity_ratio_db = static_cast<float>(10.0 * std::log10((prox_lo_sum + 1e-9) / (prox_mid_sum + 1e-9)));
    }
    if (!sib_ratios.empty()) {
        std::sort(sib_ratios.begin(), sib_ratios.end());
        size_t p95_i = std::min(sib_ratios.size() - 1, static_cast<size_t>(std::floor(0.95 * (sib_ratios.size() - 1))));
        d.sibilance_ratio_db = sib_ratios[p95_i];
    }

    // Active RMS over voiced frames (more accurate than whole-file RMS with silences)
    if (!voiced_rms_dbs.empty()) {
        std::sort(voiced_rms_dbs.begin(), voiced_rms_dbs.end());
        d.rms_dbfs = voiced_rms_dbs[voiced_rms_dbs.size() / 2];
        size_t i15 = static_cast<size_t>(std::floor(0.15 * (voiced_rms_dbs.size() - 1)));
        size_t i95 = static_cast<size_t>(std::floor(0.95 * (voiced_rms_dbs.size() - 1)));
        d.dynamic_swing_db = std::max(0.0f, voiced_rms_dbs[i95] - voiced_rms_dbs[i15]);
    }

    // 3. Blind DRR Room-Tail Decay Time (-15 dB drop after sharp phrase endings)
    {
        std::vector<float> decays_ms;
        for (int f = 6; f + 45 < n_frames; ++f) {
            if (frame_rms_db[f] > -26.0f && frame_rms_db[f + 1] < frame_rms_db[f] - 2.5f) {
                float ref_db = frame_rms_db[f];
                int drop_frames = -1;
                for (int k = 1; k <= 44; ++k) {
                    if (frame_rms_db[f + k] <= ref_db - 15.0f) {
                        drop_frames = k;
                        break;
                    }
                    // Abort if a new syllable starts during decay
                    if (k > 2 && frame_rms_db[f + k] > frame_rms_db[f + k - 1] + 3.0f) {
                        drop_frames = -1;
                        break;
                    }
                }
                if (drop_frames > 0) {
                    decays_ms.push_back(static_cast<float>(drop_frames) * 5.0f);
                    f += drop_frames + 4;
                }
            }
        }
        if (!decays_ms.empty()) {
            std::sort(decays_ms.begin(), decays_ms.end());
            d.room_decay_ms = decays_ms[decays_ms.size() / 2];
        }
    }

    // 5. Plosive Air-Blast Detector (20-90 Hz sub-band burst > +14 dB over preceding 50 ms & > -18 dBFS)
    {
        int last_plosive_f = -20;
        for (int f = 10; f < n_frames; ++f) {
            float prev_max = -96.0f;
            for (int k = 1; k <= 10; ++k) prev_max = std::max(prev_max, sub_band_db[f - k]);
            if (sub_band_db[f] > -18.0f && (sub_band_db[f] - prev_max) > 14.0f && (f - last_plosive_f) > 16) {
                ++d.plosive_count;
                last_plosive_f = f;
            }
        }
    }

    // 6. Passaggio Breath-Support Sag (E4+ / MIDI >= 64 sustained >= 0.5 beat)
    float max_sung_midi = 0.0f;
    if (analyzed_take && !analyzed_take->blobs.empty()) {
        const double spb = 60.0 / std::max(40.0, bpm);
        const int min_sustain_frames = std::max(20, static_cast<int>(std::round(0.5 * spb / HOP_SEC)));
        for (const auto& b : analyzed_take->blobs) {
            if (b.orig_midi > max_sung_midi) max_sung_midi = b.orig_midi;
            int len = b.end_frame - b.start_frame;
            if (b.orig_midi >= 64.0f && len >= min_sustain_frames && !analyzed_take->smooth_midi.empty()) {
                int f0 = std::clamp(b.start_frame, 0, static_cast<int>(analyzed_take->smooth_midi.size()));
                int f1 = std::clamp(b.end_frame, f0, static_cast<int>(analyzed_take->smooth_midi.size()));
                int span = f1 - f0;
                int seg = std::max(4, span * 3 / 10);
                double head_sum = 0.0, tail_sum = 0.0;
                int head_c = 0, tail_c = 0;
                for (int i = f0; i < f0 + seg; ++i) {
                    if (analyzed_take->smooth_midi[i] > 24.0f) { head_sum += analyzed_take->smooth_midi[i]; ++head_c; }
                }
                for (int i = f1 - seg; i < f1; ++i) {
                    if (analyzed_take->smooth_midi[i] > 24.0f) { tail_sum += analyzed_take->smooth_midi[i]; ++tail_c; }
                }
                if (head_c > 0 && tail_c > 0) {
                    float sag_c = static_cast<float>((tail_sum / tail_c - head_sum / head_c) * 100.0);
                    if (sag_c < d.passaggio_sag_cents) {
                        d.passaggio_sag_cents = sag_c;
                        double blob_beat = start_beat + (static_cast<double>(b.start_frame) * HOP_SEC) / spb;
                        d.passaggio_sag_bar = std::max(1, static_cast<int>(std::floor(blob_beat / 4.0)) + 1);
                    }
                }
            }
        }
    }

    // 8. Grit-Take Detector & Session Vocal-Health Guard
    double mean_flatness = (active_frames > 0) ? (flatness_sum / active_frames) : 0.0;
    d.is_grit_take = (delivery_mode == "distorted_scream") ||
                     (d.centroid_hz > 6500.0f && mean_flatness > 0.18 && d.rms_dbfs > -20.0f);

    // Build actionable AKG P120 + UMC404HD coaching warnings
    auto fmt1 = [](float v) {
        std::ostringstream os;
        os << std::fixed << std::setprecision(1) << v;
        return os.str();
    };

    if (d.clip_samples >= 3 || d.peak_dbfs > -3.0f) {
        d.warnings.push_back("Peak hit " + fmt1(d.peak_dbfs) +
            " dBFS — back up 2-3 in and drop UMC404HD Ch 1 gain (or flip AKG P120 -20 dB pad ON for shouts/screams).");
    } else if (d.peak_dbfs < -24.0f) {
        d.warnings.push_back("Signal too quiet (" + fmt1(d.peak_dbfs) +
            " dBFS) — move closer to 4-6 in or raise UMC404HD Ch 1 gain +6 dB.");
    }

    if (d.proximity_ratio_db > 8.5f && delivery_mode != "whisper_breathy") {
        d.warnings.push_back("Heavy proximity boom (" + fmt1(d.proximity_ratio_db) +
            " dB at 100-250 Hz) — step back 2-3 in to 6-8 in, or flip AKG P120 300 Hz bass-cut ON if close/breathy.");
    }

    if (d.room_decay_ms > 110.0f && d.rms_dbfs < -22.0f) {
        d.warnings.push_back("Hearing room reflections (tail " + fmt1(d.room_decay_ms) +
            " ms) — move closer to 6-8 in, aim P120 back toward soft furnishings, and lower gain slightly.");
    }

    if (d.sibilance_ratio_db > 2.5f || (d.centroid_hz > 6500.0f && delivery_mode != "distorted_scream")) {
        d.warnings.push_back("Sharp 5-9.5 kHz sibilance/bite — rotate AKG P120 15-20 deg off-axis or aim slightly above mouth toward nose.");
    }

    if (d.plosive_count >= 2) {
        d.warnings.push_back("Plosive air thumps (" + std::to_string(d.plosive_count) +
            " hits at 20-90 Hz) — set pop filter 2-3 in in front of P120 and angle capsule slightly down/off-axis.");
    }

    if (d.passaggio_sag_cents < -18.0f) {
        d.warnings.push_back("Sustained E4+ note sagged " + fmt1(-d.passaggio_sag_cents) +
            " cents near Bar " + std::to_string(d.passaggio_sag_bar) +
            " — take a fuller low-rib breath, narrow vowel toward UH/AW, and pull back 2 in.");
    } else if (max_sung_midi > 67.3f) {
        d.warnings.push_back("Peak reached " + midi_to_note_label(static_cast<int>(std::round(max_sung_midi))) +
            " (above G4 hard cap) — let NOVA Align layer octaves/harmonies instead of straining past G4.");
    }

    if (d.dynamic_swing_db > 16.0f) {
        d.warnings.push_back("Wide " + fmt1(d.dynamic_swing_db) +
            " dB volume swing — lean in 2 in on soft endings and pull back 3 in on loud chorus peaks.");
    }

    float take_sec = static_cast<float>(N) / sr;
    int total_grit = session_grit_takes + (d.is_grit_take ? 1 : 0);
    float total_grit_sec = session_grit_sec + (d.is_grit_take ? take_sec : 0.0f);
    if (d.is_grit_take && (total_grit >= 4 || total_grit_sec >= 720.0f)) {
        d.warnings.push_back(std::to_string(total_grit) +
            " gritty takes logged — do a quick clean falsetto check & drink water. If clean head voice feels fuzzy, stop and let NOVA double/saturate your best take.");
    }

    return d;
}

// ---------------------------------------------------------------------------
// Fast (<40 ms, pure C++/FFTW3f) Calibrated Consonant Diction,
// Vowel Formant Tone, Short-Window HNR & 4-Style FX-Rack Compatibility Analyzer
// ---------------------------------------------------------------------------
namespace {

float vec_percentile(std::vector<float> vals, double q_pct, float def_val = 0.0f) {
    if (vals.empty()) return def_val;
    std::sort(vals.begin(), vals.end());
    double pos = std::clamp(q_pct * 0.01, 0.0, 1.0) * static_cast<double>(vals.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(pos));
    size_t hi = std::min(vals.size() - 1, lo + 1);
    double frac = pos - static_cast<double>(lo);
    return static_cast<float>(vals[lo] * (1.0 - frac) + vals[hi] * frac);
}

float vec_median(const std::vector<float>& vals, float def_val = 0.0f) {
    return vec_percentile(vals, 50.0, def_val);
}

float vec_stddev(const std::vector<float>& vals) {
    if (vals.size() < 2) return 0.0f;
    double sum = 0.0;
    for (float v : vals) sum += v;
    double mean = sum / static_cast<double>(vals.size());
    double var = 0.0;
    for (float v : vals) {
        double d = v - mean;
        var += d * d;
    }
    return static_cast<float>(std::sqrt(var / static_cast<double>(vals.size())));
}

int max_consec_clip_slice(const float* data, size_t n) {
    int cur = 0, best = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::fabs(data[i]) >= 0.999f) {
            ++cur;
            if (cur > best) best = cur;
        } else {
            cur = 0;
        }
    }
    return best;
}

struct DictionSliceResult {
    float cvr_db = -24.0f;
    float onset_flux_p95 = 0.0f;
    float sib_vs_clarity_db = -12.0f;
    float sib_rel_vowel_db = -30.0f;
    float diction_presence_db = -28.0f;
    float ending_dropoff_db = 0.0f;
    float tail_hf_collapse_db = 0.0f;
    bool ending_swallowed = false;
    float consonant_ratio = 0.0f;
    float diction_score = 50.0f;
    bool flag_mumbled = false;
    bool flag_swallowed = false;
    bool flag_sibilant = false;
    bool flag_crisp = false;
};

struct VowelSliceResult {
    int vowel_frame_count = 0;
    float low_body_db = -6.0f;
    float boxy_mud_db = -8.0f;
    float nasal_pinch_db = -14.0f;
    float presence_ring_db = -22.0f;
    float air_db = -28.0f;
    float hnr_db = 18.0f;
    float f1_f2_tilt_db = -8.0f;
    float vowel_centroid_hz = 2000.0f;
    float median_midi = 0.0f;
    float passaggio_f0f1_db = -4.0f;
    float passaggio_nasal_db = -14.0f;
    bool passaggio_thin = false;
    float vowel_score = 55.0f;
    bool flag_dark = false;
    bool flag_nasal = false;
    bool flag_thin_passaggio = false;
    bool flag_breathy = false;
    bool flag_balanced = false;
};

DictionSliceResult compute_diction_slice(
    int s_f, int e_f,
    const std::vector<float>& frame_rms_db,
    const std::vector<float>& frame_zcr,
    const std::vector<float>& e_low,
    const std::vector<float>& e_body,
    const std::vector<float>& e_dict,
    const std::vector<float>& e_sib,
    const std::vector<float>& e_total,
    const std::vector<float>& rel_flux_2_6k,
    const std::vector<uint8_t>& is_vowel,
    int n_total,
    float hop_sec
) {
    DictionSliceResult r;
    const int n_len = e_f - s_f;
    if (n_len < 3) {
        r.flag_mumbled = true;
        return r;
    }

    std::vector<float> v_rms_vals, v_tot_vals, p_rms_vals, p_tot_vals, p_flux_vals, p_dict_vals;
    p_rms_vals.reserve(static_cast<size_t>(n_len));
    p_tot_vals.reserve(static_cast<size_t>(n_len));
    p_flux_vals.reserve(static_cast<size_t>(n_len));
    p_dict_vals.reserve(static_cast<size_t>(n_len));
    for (int f = s_f; f < e_f; ++f) {
        p_rms_vals.push_back(frame_rms_db[f]);
        p_tot_vals.push_back(e_total[f]);
        p_flux_vals.push_back(rel_flux_2_6k[f]);
        p_dict_vals.push_back(e_dict[f]);
        if (is_vowel[f]) {
            v_rms_vals.push_back(frame_rms_db[f]);
            v_tot_vals.push_back(e_total[f]);
        }
    }

    float v_rms_db = (v_rms_vals.size() >= 3) ? vec_median(v_rms_vals, -20.0f) : vec_percentile(p_rms_vals, 65.0, -20.0f);
    float v_tot_db = (v_tot_vals.size() >= 3) ? vec_median(v_tot_vals, -20.0f) : vec_percentile(p_tot_vals, 65.0, -20.0f);

    float cons_floor_db = std::max(-46.0f, v_rms_db - 20.0f);
    std::vector<float> c_rms_vals, c_dict_vals;
    std::vector<float> hf_sib_diff_vals, hf_sib_vals;
    for (int f = s_f; f < e_f; ++f) {
        if (!is_vowel[f]) {
            if (frame_rms_db[f] >= cons_floor_db && (frame_zcr[f] >= 0.105f || (e_dict[f] - e_low[f]) >= -12.5f)) {
                c_rms_vals.push_back(frame_rms_db[f]);
                c_dict_vals.push_back(e_dict[f]);
            }
            if (frame_rms_db[f] >= (v_rms_db - 26.0f) && (frame_zcr[f] >= 0.12f || (e_sib[f] - e_low[f]) >= -14.0f)) {
                hf_sib_diff_vals.push_back(e_sib[f] - e_dict[f]);
                hf_sib_vals.push_back(e_sib[f]);
            }
        }
    }

    r.consonant_ratio = static_cast<float>(c_rms_vals.size()) / static_cast<float>(std::max(1, n_len));
    if (c_rms_vals.size() >= 2) {
        float c_rms_db = vec_percentile(c_rms_vals, 75.0, -40.0f);
        r.cvr_db = std::min(1.0f, c_rms_db - v_rms_db);
        r.diction_presence_db = vec_percentile(c_dict_vals, 80.0, -45.0f) - v_tot_db;
    } else if (c_rms_vals.size() == 1) {
        r.cvr_db = std::min(0.0f, c_rms_vals[0] - v_rms_db - 2.0f);
        r.diction_presence_db = c_dict_vals[0] - v_tot_db - 2.0f;
    } else {
        r.cvr_db = -24.0f;
        r.diction_presence_db = vec_percentile(p_dict_vals, 85.0, -45.0f) - v_tot_db;
    }

    r.onset_flux_p95 = vec_percentile(p_flux_vals, 95.0, 0.0f);

    if (hf_sib_diff_vals.size() >= 2) {
        r.sib_vs_clarity_db = vec_percentile(hf_sib_diff_vals, 90.0, -12.0f);
        r.sib_rel_vowel_db = vec_percentile(hf_sib_vals, 90.0, -50.0f) - v_tot_db;
    } else if (hf_sib_diff_vals.size() == 1) {
        r.sib_vs_clarity_db = hf_sib_diff_vals[0];
        r.sib_rel_vowel_db = hf_sib_vals[0] - v_tot_db;
    } else {
        r.sib_vs_clarity_db = -12.0f;
        r.sib_rel_vowel_db = -32.0f;
    }

    // Ending-consonant dropoff (last ~180-240 ms + 50 ms release tail)
    float dur_s = static_cast<float>(n_len) * hop_sec;
    if (dur_s >= 0.45f && n_len >= 10) {
        int tail_f = std::max(3, std::min(static_cast<int>(std::round(0.24f / hop_sec)),
                                          std::max(3, static_cast<int>(std::round(n_len * 0.24f)))));
        int int_a = std::max(1, static_cast<int>(std::round(n_len * 0.15f)));
        int int_b = std::max(int_a + 3, n_len - tail_f);
        if (int_b > int_a + 2) {
            std::vector<float> int_rms, int_db;
            for (int i = int_a; i < int_b; ++i) {
                int f = s_f + i;
                int_rms.push_back(frame_rms_db[f]);
                int_db.push_back(e_dict[f] - e_body[f]);
            }
            float interior_rms = vec_median(int_rms, -20.0f);
            float interior_dict_rel_body = vec_median(int_db, -15.0f);

            int ext_end = std::min(n_total, e_f + std::max(1, static_cast<int>(std::round(0.05f / hop_sec))));
            int late_k = std::max(2, tail_f / 2);
            int late_start = std::max(s_f, e_f - late_k);

            std::vector<float> late_rms, late_db;
            float tail_dict_max = -120.0f;
            float tail_flux_max = 0.0f;
            for (int f = late_start; f < e_f; ++f) {
                late_rms.push_back(frame_rms_db[f]);
                late_db.push_back(e_dict[f] - e_body[f]);
            }
            for (int f = late_start; f < ext_end; ++f) {
                tail_dict_max = std::max(tail_dict_max, e_dict[f]);
                tail_flux_max = std::max(tail_flux_max, rel_flux_2_6k[f]);
            }
            float tail_rms = vec_median(late_rms, -35.0f);
            float tail_dict_rel_body = vec_median(late_db, -20.0f);

            r.ending_dropoff_db = tail_rms - interior_rms;
            r.tail_hf_collapse_db = tail_dict_rel_body - interior_dict_rel_body;
            bool no_closing_burst = (tail_flux_max < 0.068f) && ((tail_dict_max - interior_rms) < -13.0f);
            bool steep_tail_fade = r.ending_dropoff_db < -8.0f;
            bool muffled_tail_fade = (r.tail_hf_collapse_db < -5.5f) && (r.ending_dropoff_db < -3.5f);
            r.ending_swallowed = no_closing_burst && (steep_tail_fade || muffled_tail_fade);
        }
    }

    r.flag_mumbled = (r.cvr_db < -12.0f)
                  || (r.onset_flux_p95 < 0.062f && r.cvr_db < -9.5f)
                  || (r.consonant_ratio < 0.03f && r.onset_flux_p95 < 0.065f)
                  || (r.diction_presence_db < -24.5f && r.onset_flux_p95 < 0.070f);
    r.flag_swallowed = r.ending_swallowed;
    r.flag_sibilant = (r.sib_vs_clarity_db > 10.5f && r.sib_rel_vowel_db > -17.0f);

    float sc = 90.0f;
    if (r.cvr_db < -10.0f) sc -= std::min(34.0f, (-10.0f - r.cvr_db) * 3.6f);
    if (r.onset_flux_p95 < 0.082f) sc -= std::min(24.0f, (0.082f - r.onset_flux_p95) * 420.0f);
    if (r.diction_presence_db < -20.5f) sc -= std::min(14.0f, (-20.5f - r.diction_presence_db) * 1.4f);
    if (r.ending_swallowed) sc -= 14.0f;
    if (r.sib_vs_clarity_db > 9.5f && r.sib_rel_vowel_db > -17.0f) {
        sc -= std::min(18.0f, (r.sib_vs_clarity_db - 9.5f) * 1.8f);
    }
    bool any_flag = r.flag_mumbled || r.flag_swallowed || r.flag_sibilant;
    if (!any_flag && r.cvr_db >= -9.0f && r.onset_flux_p95 >= 0.095f && r.sib_vs_clarity_db <= 8.0f) {
        sc += 7.0f;
    }
    r.diction_score = std::clamp(std::round(sc), 0.0f, 100.0f);
    r.flag_crisp = (!any_flag && r.diction_score >= 70.0f);
    return r;
}

VowelSliceResult compute_vowel_slice(
    const std::vector<int>& v_idx,
    const std::vector<float>& e_body,
    const std::vector<float>& e_boxy,
    const std::vector<float>& e_pass_f0f1,
    const std::vector<float>& e_nasal,
    const std::vector<float>& e_pres,
    const std::vector<float>& e_air,
    const std::vector<float>& e_total,
    const std::vector<float>& e_f1,
    const std::vector<float>& e_f2,
    const std::vector<float>& frame_centroid_hz,
    const std::vector<float>& frame_rms_db,
    const std::vector<float>& hnr_all,
    const std::vector<float>& midi_all,
    float phrase_peak_db
) {
    VowelSliceResult r;
    r.vowel_frame_count = static_cast<int>(v_idx.size());
    if (v_idx.size() < 2) return r;

    std::vector<float> body_v, boxy_v, nasal_v, pres_v, air_v, tilt_v, rms_v, cent_v, hnr_v, midi_v;
    std::vector<float> pass_f0f1_all, pass_f0f1_hi, pass_nasal_hi;
    body_v.reserve(v_idx.size());
    for (int f : v_idx) {
        body_v.push_back(e_body[f] - e_total[f]);
        boxy_v.push_back(e_boxy[f] - e_total[f]);
        nasal_v.push_back(e_nasal[f] - e_total[f]);
        pres_v.push_back(e_pres[f] - e_total[f]);
        air_v.push_back(e_air[f] - e_total[f]);
        tilt_v.push_back(e_f2[f] - e_f1[f]);
        rms_v.push_back(frame_rms_db[f]);
        cent_v.push_back(frame_centroid_hz[f]);
        pass_f0f1_all.push_back(e_pass_f0f1[f] - e_total[f]);
        if (std::isfinite(hnr_all[f])) hnr_v.push_back(hnr_all[f]);
        if (midi_all[f] > 0.0f) {
            midi_v.push_back(midi_all[f]);
            if (midi_all[f] >= 63.5f) {
                pass_f0f1_hi.push_back(e_pass_f0f1[f] - e_total[f]);
                pass_nasal_hi.push_back(e_nasal[f] - e_total[f]);
            }
        }
    }

    r.low_body_db = vec_median(body_v, -6.0f);
    r.boxy_mud_db = vec_median(boxy_v, -8.0f);
    r.nasal_pinch_db = vec_median(nasal_v, -14.0f);
    r.presence_ring_db = vec_median(pres_v, -22.0f);
    r.air_db = vec_median(air_v, -28.0f);
    r.f1_f2_tilt_db = vec_median(tilt_v, -8.0f);
    float vowel_rms_db = vec_median(rms_v, -20.0f);
    r.vowel_centroid_hz = vec_median(cent_v, 2000.0f);
    r.hnr_db = (hnr_v.size() >= 2) ? vec_median(hnr_v, 18.5f) : 18.5f;
    r.median_midi = (midi_v.size() >= 2) ? vec_median(midi_v, 0.0f) : 0.0f;

    r.passaggio_f0f1_db = vec_median(pass_f0f1_all, -4.0f);
    r.passaggio_nasal_db = r.nasal_pinch_db;
    if (pass_f0f1_hi.size() >= 4) {
        r.passaggio_f0f1_db = vec_median(pass_f0f1_hi, -4.0f);
        r.passaggio_nasal_db = vec_median(pass_nasal_hi, -14.0f);
        if (r.passaggio_f0f1_db < -7.2f ||
            (r.passaggio_nasal_db > -9.0f && (r.passaggio_nasal_db - r.passaggio_f0f1_db) > -3.5f) ||
            r.passaggio_nasal_db > -7.8f) {
            r.passaggio_thin = true;
        }
    }

    if ((r.presence_ring_db < -24.5f && r.vowel_centroid_hz < 2350.0f) || r.presence_ring_db < -27.5f) {
        r.flag_dark = true;
    }
    float ref_body = (r.median_midi < 63.0f) ? r.low_body_db : r.passaggio_f0f1_db;
    if (r.nasal_pinch_db > -9.0f &&
        ((r.nasal_pinch_db - ref_body) > -3.5f || (r.nasal_pinch_db - r.presence_ring_db) > 11.5f)) {
        r.flag_nasal = true;
    }
    r.flag_thin_passaggio = r.passaggio_thin;

    bool is_loud_grit = (vowel_rms_db > -15.5f) || (phrase_peak_db > -3.5f && vowel_rms_db > -17.5f);
    if (r.hnr_db < 14.5f && !is_loud_grit && (r.air_db > -25.5f || vowel_rms_db < -18.5f || r.hnr_db < 11.5f)) {
        r.flag_breathy = true;
    }

    float sc = 92.0f;
    if (r.presence_ring_db < -23.5f) sc -= std::min(24.0f, (-23.5f - r.presence_ring_db) * 2.4f);
    else if (r.presence_ring_db > -10.5f) sc -= std::min(10.0f, (r.presence_ring_db + 10.5f) * 1.5f);
    if (r.flag_nasal) sc -= std::min(22.0f, std::max(8.0f, (r.nasal_pinch_db + 9.2f) * 4.0f));
    if (r.boxy_mud_db > -4.0f && (r.boxy_mud_db - r.presence_ring_db) > 16.0f) {
        sc -= std::min(12.0f, (r.boxy_mud_db + 4.0f) * 3.0f);
    }
    if (r.median_midi < 63.0f && r.low_body_db < -10.5f) {
        sc -= std::min(14.0f, (-10.5f - r.low_body_db) * 2.2f);
    }
    if (r.flag_breathy) sc -= std::min(22.0f, (15.0f - r.hnr_db) * 2.8f);
    if (r.passaggio_thin) sc -= 16.0f;

    r.vowel_score = std::clamp(std::round(sc), 0.0f, 100.0f);
    r.flag_balanced = (!r.flag_dark && !r.flag_nasal && !r.flag_thin_passaggio && !r.flag_breathy && r.vowel_score >= 70.0f);
    return r;
}

} // namespace

VocalAuditMetrics analyze_vocal_diction_and_vowels(
    const std::vector<float>& audio,
    int sr,
    float bpm,
    double /*start_beat*/,
    const MicDiag* mic_diag,
    const Take* /*analyzed_take*/
) {
    VocalAuditMetrics out;
    const int sample_rate = (sr >= 8000) ? sr : SAMPLE_RATE;
    const float bpm_val = std::clamp(bpm > 20.0f ? bpm : 128.0f, 40.0f, 260.0f);

    float max_abs = 0.0f;
    for (float s : audio) {
        float a = std::isfinite(s) ? std::fabs(s) : 0.0f;
        if (a > max_abs) max_abs = a;
    }
    if (audio.size() < 1024 || max_abs < 1e-4f) {
        out.valid = true;
        out.diction_score = 0.0f;
        out.vowel_score = 0.0f;
        out.cvr_db = -24.0f;
        out.onset_flux = 0.0f;
        out.sibilance_ratio_db = -12.0f;
        out.body_db = -12.0f;
        out.boxy_db = -12.0f;
        out.nasal_db = -18.0f;
        out.presence_db = -30.0f;
        out.air_db = -35.0f;
        out.hnr_db = 0.0f;
        out.diction_tag = "mumbled_consonants";
        out.vowel_tag = "dark_muffled_vowels";
        out.fx_scores[0] = 40.0f;
        out.fx_scores[1] = 60.0f;
        out.fx_scores[2] = 40.0f;
        out.fx_scores[3] = 35.0f;
        out.best_fx_rack = "vox-velvet-cloud";
        return out;
    }

    const double dur_sec = static_cast<double>(audio.size()) / static_cast<double>(sample_rate);
    const int win = (sample_rate >= 32000) ? 2048 : 1024;
    const int hop = (dur_sec <= 12.0) ? (win / 4) : (win / 2);
    const float hop_sec = static_cast<float>(hop) / static_cast<float>(sample_rate);
    const int n_frames = (static_cast<int>(audio.size()) < win)
        ? 1
        : (1 + (static_cast<int>(audio.size()) - win) / hop);

    std::vector<float> hann(static_cast<size_t>(win));
    double win_e = 0.0;
    for (int i = 0; i < win; ++i) {
        hann[i] = 0.5f * (1.0f - std::cos(2.0f * PI_F * static_cast<float>(i) / static_cast<float>(win - 1)));
        win_e += static_cast<double>(hann[i]) * hann[i];
    }
    const double scale_msq = 2.0 / (static_cast<double>(win) * std::max(1e-12, win_e));

    const int n_bins = win / 2 + 1;
    const float bin_hz = static_cast<float>(sample_rate) / static_cast<float>(win);
    auto b_lo = [&](float hz) { return std::clamp(static_cast<int>(std::ceil(hz / bin_hz)), 0, n_bins - 1); };
    auto b_hi = [&](float hz) { return std::clamp(static_cast<int>(std::floor(hz / bin_hz)), 0, n_bins - 1); };

    const int k80 = b_lo(80.0f), k12k = b_hi(12000.0f);
    const int k100 = b_lo(100.0f), k950 = b_hi(950.0f);
    const int k140 = b_lo(140.0f), k320 = b_hi(320.0f);
    const int k320l = b_lo(320.0f), k650 = b_hi(650.0f);
    const int k300 = b_lo(300.0f), k750 = b_hi(750.0f);
    const int k850 = b_lo(850.0f), k1800 = b_hi(1800.0f);
    const int k2200 = b_lo(2200.0f), k4200 = b_hi(4200.0f);
    const int k2000 = b_lo(2000.0f), k5000 = b_hi(5000.0f);
    const int k5500 = b_lo(5500.0f), k9500 = b_hi(9500.0f);
    const int k6000 = b_lo(6000.0f);
    const int k250 = b_lo(250.0f), k950l = b_lo(950.0f), k2800 = b_hi(2800.0f);
    const int k6000h = b_hi(6000.0f);

    float* fft_in = nullptr;
    fftwf_complex* fft_out = nullptr;
    fftwf_plan stft_plan = nullptr;

    // Secondary short-window autocorrelation FFT for fast YIN F0 + full-band HNR
    const int sub_win = std::min(win, (sample_rate >= 32000) ? 1024 : 512);
    const int acf_fft_n = sub_win * 2;
    float* acf_in = nullptr;
    fftwf_complex* acf_spec = nullptr;
    float* acf_out = nullptr;
    fftwf_plan acf_fwd = nullptr;
    fftwf_plan acf_inv = nullptr;

    {
        std::lock_guard<std::mutex> lk(g_rt_fftw_mutex);
        fft_in = fftwf_alloc_real(win);
        fft_out = fftwf_alloc_complex(n_bins);
        stft_plan = fftwf_plan_dft_r2c_1d(win, fft_in, fft_out, FFTW_ESTIMATE);

        acf_in = fftwf_alloc_real(acf_fft_n);
        acf_spec = fftwf_alloc_complex(acf_fft_n / 2 + 1);
        acf_out = fftwf_alloc_real(acf_fft_n);
        acf_fwd = fftwf_plan_dft_r2c_1d(acf_fft_n, acf_in, acf_spec, FFTW_ESTIMATE);
        acf_inv = fftwf_plan_dft_c2r_1d(acf_fft_n, acf_spec, acf_out, FFTW_ESTIMATE);
    }

    std::vector<float> frame_rms(n_frames, 0.0f);
    std::vector<float> frame_rms_db(n_frames, -120.0f);
    std::vector<float> frame_zcr(n_frames, 0.0f);
    std::vector<float> frame_centroid(n_frames, 2000.0f);
    std::vector<float> e_total(n_frames, -120.0f), e_low(n_frames, -120.0f), e_body(n_frames, -120.0f);
    std::vector<float> e_boxy(n_frames, -120.0f), e_pass_f0f1(n_frames, -120.0f), e_nasal(n_frames, -120.0f);
    std::vector<float> e_pres(n_frames, -120.0f), e_dict(n_frames, -120.0f), e_sib(n_frames, -120.0f);
    std::vector<float> e_air(n_frames, -120.0f), e_f1(n_frames, -120.0f), e_f2(n_frames, -120.0f);
    std::vector<float> rel_flux_2_6k(n_frames, 0.0f);

    std::vector<float> prev_mag26(static_cast<size_t>(std::max(1, k6000h - k2000 + 1)), 0.0f);
    std::vector<float> cur_mag(static_cast<size_t>(n_bins), 0.0f);
    std::vector<float> cur_pow(static_cast<size_t>(n_bins), 0.0f);

    auto band_db = [&](int b0, int b1) -> float {
        if (b1 < b0) return -120.0f;
        double sum = 0.0;
        for (int b = b0; b <= b1; ++b) sum += cur_pow[b];
        double p = std::max(1e-12, sum * scale_msq);
        return static_cast<float>(10.0 * std::log10(p));
    };

    for (int f = 0; f < n_frames; ++f) {
        size_t base = static_cast<size_t>(f) * static_cast<size_t>(hop);
        double sq = 0.0;
        int zc = 0;
        bool prev_pos = false;
        for (int i = 0; i < win; ++i) {
            float s = (base + static_cast<size_t>(i) < audio.size()) ? audio[base + static_cast<size_t>(i)] : 0.0f;
            if (!std::isfinite(s)) s = 0.0f;
            sq += static_cast<double>(s) * s;
            bool cur_pos = (s >= 0.0f);
            if (i > 0 && cur_pos != prev_pos) ++zc;
            prev_pos = cur_pos;
            fft_in[i] = s * hann[i];
        }
        float rms = std::sqrt(static_cast<float>(std::max(sq / static_cast<double>(win), 1e-12)));
        frame_rms[f] = rms;
        frame_rms_db[f] = static_cast<float>(20.0 * std::log10(std::max(rms, 1e-6f)));
        frame_zcr[f] = static_cast<float>(zc) / static_cast<float>(win - 1);

        fftwf_execute(stft_plan);
        double mag_sum = 0.0;
        double cent_num = 0.0;
        for (int b = 0; b < n_bins; ++b) {
            float re = fft_out[b][0];
            float im = fft_out[b][1];
            float pw = re * re + im * im;
            float mg = std::sqrt(pw);
            cur_pow[b] = pw;
            cur_mag[b] = mg;
            mag_sum += mg;
            cent_num += static_cast<double>(mg) * (static_cast<double>(b) * bin_hz);
        }
        frame_centroid[f] = static_cast<float>(cent_num / std::max(1e-12, mag_sum));

        e_total[f]     = band_db(k80, k12k);
        e_low[f]       = band_db(k100, k950);
        e_body[f]      = band_db(k140, k320);
        e_boxy[f]      = band_db(k320l, k650);
        e_pass_f0f1[f] = band_db(k300, k750);
        e_nasal[f]     = band_db(k850, k1800);
        e_pres[f]      = band_db(k2200, k4200);
        e_dict[f]      = band_db(k2000, k5000);
        e_sib[f]       = band_db(k5500, k9500);
        e_air[f]       = band_db(k6000, k12k);
        e_f1[f]        = band_db(k250, k950);
        e_f2[f]        = band_db(k950l, k2800);

        if (f > 0 && k6000h >= k2000) {
            double flux_sum = 0.0;
            for (int b = k2000; b <= k6000h; ++b) {
                float d = cur_mag[b] - prev_mag26[static_cast<size_t>(b - k2000)];
                if (d > 0.0f) flux_sum += d;
                prev_mag26[static_cast<size_t>(b - k2000)] = cur_mag[b];
            }
            rel_flux_2_6k[f] = static_cast<float>(flux_sum / std::max(1e-6, mag_sum));
        } else if (k6000h >= k2000) {
            for (int b = k2000; b <= k6000h; ++b) {
                prev_mag26[static_cast<size_t>(b - k2000)] = cur_mag[b];
            }
        }
    }

    // Segment phrases (matching _segment_phrases in vocal_audit.py)
    float p95_rms = vec_percentile(frame_rms, 95.0, 0.0f);
    std::vector<std::pair<int, int>> phrase_spans;
    if (p95_rms >= 0.002f && n_frames >= 4) {
        float gate = std::max(0.0025f, p95_rms * 0.10f);
        int gap_f = std::max(2, static_cast<int>(std::round(0.28f / hop_sec)));
        int min_f = std::max(3, static_cast<int>(std::round(0.28f / hop_sec)));
        std::vector<std::pair<int, int>> merged;
        int run_s = -1;
        for (int f = 0; f <= n_frames; ++f) {
            bool act = (f < n_frames) && (frame_rms[f] >= gate);
            if (act && run_s < 0) {
                run_s = f;
            } else if (!act && run_s >= 0) {
                if (!merged.empty() && (run_s - merged.back().second) <= gap_f) {
                    merged.back().second = f;
                } else {
                    merged.push_back({run_s, f});
                }
                run_s = -1;
            }
        }
        std::vector<std::pair<int, int>> filtered;
        for (const auto& sp : merged) {
            if (sp.second - sp.first >= min_f) filtered.push_back(sp);
        }
        if (filtered.empty() && !merged.empty()) {
            auto best_it = std::max_element(merged.begin(), merged.end(), [](const auto& a, const auto& b) {
                return (a.second - a.first) < (b.second - b.first);
            });
            if (best_it->second - best_it->first >= 3) filtered.push_back(*best_it);
        }
        float sec_per_bar = 4.0f * (60.0f / bpm_val);
        float max_phrase_sec = std::max(7.5f, std::min(10.0f, 4.0f * sec_per_bar));
        int max_phrase_f = std::max(20, static_cast<int>(std::round(max_phrase_sec / hop_sec)));
        for (const auto& sp : filtered) {
            int cur_s = sp.first;
            while (sp.second - cur_s > max_phrase_f) {
                int lo = cur_s + std::max(min_f, static_cast<int>(max_phrase_f * 0.45f));
                int hi = std::min(sp.second - min_f, cur_s + max_phrase_f);
                if (hi <= lo) break;
                int best_v = lo;
                for (int f = lo + 1; f < hi; ++f) {
                    if (frame_rms[f] < frame_rms[best_v]) best_v = f;
                }
                phrase_spans.push_back({cur_s, best_v});
                cur_s = best_v;
            }
            if (sp.second - cur_s >= 3) phrase_spans.push_back({cur_s, sp.second});
        }
    }
    if (phrase_spans.empty()) phrase_spans.push_back({0, n_frames});

    // Fast strided FFT-YIN F0 & Short-Window Full-Band HNR on voiced candidates
    float voiced_gate = std::max(0.0025f, p95_rms * 0.12f);
    std::vector<uint8_t> voiced_cand(n_frames, 0u);
    std::vector<int> cand_idx;
    cand_idx.reserve(static_cast<size_t>(n_frames));
    for (int f = 0; f < n_frames; ++f) {
        if (frame_rms[f] >= voiced_gate && frame_zcr[f] < 0.145f && e_low[f] > (e_sib[f] - 6.0f)) {
            voiced_cand[f] = 1u;
            cand_idx.push_back(f);
        }
    }

    std::vector<float> f0_all(n_frames, 0.0f);
    std::vector<float> cmin_all(n_frames, 1.0f);
    std::vector<float> hnr_all(n_frames, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> midi_all(n_frames, 0.0f);

    if (!cand_idx.empty() && acf_fwd && acf_inv) {
        int stride = std::max(1, static_cast<int>(std::ceil(static_cast<double>(cand_idx.size()) / 360.0)));
        const int min_tau = std::max(12, static_cast<int>(std::floor(static_cast<double>(sample_rate) / 980.0)));
        const int max_tau = std::min(sub_win - 24, static_cast<int>(std::ceil(static_cast<double>(sample_rate) / 75.0)));
        const int acf_bins = acf_fft_n / 2 + 1;
        const double inv_acf_n = 1.0 / static_cast<double>(acf_fft_n);
        const int sub_off = (win - sub_win) / 2;

        std::vector<double> cs(static_cast<size_t>(sub_win + 1), 0.0);
        std::vector<double> cmnd(static_cast<size_t>(max_tau + 2), 1.0);

        for (size_t ci = 0; ci < cand_idx.size(); ci += static_cast<size_t>(stride)) {
            int f = cand_idx[ci];
            size_t base = static_cast<size_t>(f) * static_cast<size_t>(hop) + static_cast<size_t>(sub_off);
            double mean = 0.0;
            for (int i = 0; i < sub_win; ++i) {
                float s = (base + static_cast<size_t>(i) < audio.size()) ? audio[base + static_cast<size_t>(i)] : 0.0f;
                if (!std::isfinite(s)) s = 0.0f;
                acf_in[i] = s;
                mean += s;
            }
            mean /= static_cast<double>(sub_win);
            cs[0] = 0.0;
            for (int i = 0; i < sub_win; ++i) {
                double v = static_cast<double>(acf_in[i]) - mean;
                acf_in[i] = static_cast<float>(v);
                cs[i + 1] = cs[i] + v * v;
            }
            std::memset(acf_in + sub_win, 0, static_cast<size_t>(acf_fft_n - sub_win) * sizeof(float));
            double total_e = cs[sub_win];
            if (total_e <= 1e-10) continue;

            fftwf_execute(acf_fwd);
            for (int b = 0; b < acf_bins; ++b) {
                float re = acf_spec[b][0];
                float im = acf_spec[b][1];
                acf_spec[b][0] = re * re + im * im;
                acf_spec[b][1] = 0.0f;
            }
            fftwf_execute(acf_inv);

            // YIN CMND over [min_tau..max_tau]
            double running_sum = 0.0;
            cmnd[0] = 1.0;
            int best_tau = -1;
            double best_cmnd = 1.0;
            for (int tau = 1; tau <= max_tau; ++tau) {
                double ea = cs[sub_win - tau];
                double eb = total_e - cs[tau];
                double r_tau = static_cast<double>(acf_out[tau]) * inv_acf_n;
                double diff = std::max(0.0, ea + eb - 2.0 * r_tau);
                running_sum += diff;
                cmnd[tau] = (running_sum > 1e-12) ? (diff * static_cast<double>(tau) / running_sum) : 1.0;
            }
            for (int tau = min_tau; tau <= max_tau; ++tau) {
                if (cmnd[tau] < 0.22) {
                    while (tau + 1 <= max_tau && cmnd[tau + 1] < cmnd[tau]) ++tau;
                    best_tau = tau;
                    best_cmnd = cmnd[tau];
                    break;
                }
            }
            if (best_tau < 0) {
                for (int tau = min_tau; tau <= max_tau; ++tau) {
                    if (cmnd[tau] < best_cmnd) {
                        best_cmnd = cmnd[tau];
                        best_tau = tau;
                    }
                }
            }

            float f0_hz = 0.0f;
            float hnr_val = std::numeric_limits<float>::quiet_NaN();
            if (best_tau >= min_tau && best_cmnd < 0.35) {
                double rt = static_cast<double>(best_tau);
                if (best_tau > 1 && best_tau < max_tau) {
                    double y0 = cmnd[best_tau - 1], y1 = cmnd[best_tau], y2 = cmnd[best_tau + 1];
                    double denom = 2.0 * (2.0 * y1 - y2 - y0);
                    if (std::fabs(denom) > 1e-12) {
                        double delta = (y2 - y0) / denom;
                        if (std::fabs(delta) < 1.0) rt += delta;
                    }
                }
                f0_hz = static_cast<float>(static_cast<double>(sample_rate) / std::max(1.0, rt));
                if (f0_hz >= 70.0f && f0_hz <= 1050.0f) {
                    int lo = std::max(4, best_tau - 2);
                    int hi = std::min(sub_win - 16, best_tau + 2);
                    double best_rho = -1.0;
                    for (int t = lo; t <= hi; ++t) {
                        double ea = cs[sub_win - t];
                        double eb = total_e - cs[t];
                        double denom = std::sqrt(std::max(1e-18, ea * eb));
                        double rho = (static_cast<double>(acf_out[t]) * inv_acf_n) / denom;
                        if (rho > best_rho) best_rho = rho;
                    }
                    double rho_c = std::clamp(best_rho, 0.01, 0.9997);
                    hnr_val = static_cast<float>(std::clamp(10.0 * std::log10(rho_c / (1.0 - rho_c)), -6.0, 35.0));
                } else {
                    f0_hz = 0.0f;
                }
            }

            float midi_v = (f0_hz > 0.0f) ? hz_to_midi_rt(f0_hz) : 0.0f;
            f0_all[f] = f0_hz;
            cmin_all[f] = static_cast<float>(best_cmnd);
            hnr_all[f] = hnr_val;
            midi_all[f] = midi_v;

            for (int k = 1; k < stride; ++k) {
                int nb = f + k;
                if (nb < n_frames && voiced_cand[nb]) {
                    f0_all[nb] = f0_hz;
                    cmin_all[nb] = static_cast<float>(best_cmnd);
                    hnr_all[nb] = hnr_val;
                    midi_all[nb] = midi_v;
                }
            }
        }
    }

    {
        std::lock_guard<std::mutex> lk(g_rt_fftw_mutex);
        if (stft_plan) fftwf_destroy_plan(stft_plan);
        if (fft_in) fftwf_free(fft_in);
        if (fft_out) fftwf_free(fft_out);
        if (acf_fwd) fftwf_destroy_plan(acf_fwd);
        if (acf_inv) fftwf_destroy_plan(acf_inv);
        if (acf_in) fftwf_free(acf_in);
        if (acf_spec) fftwf_free(acf_spec);
        if (acf_out) fftwf_free(acf_out);
    }

    std::vector<uint8_t> is_vowel(n_frames, 0u);
    std::vector<int> all_vowel_idx;
    all_vowel_idx.reserve(static_cast<size_t>(n_frames));
    for (int f = 0; f < n_frames; ++f) {
        if (voiced_cand[f] &&
            ((f0_all[f] > 0.0f && cmin_all[f] < 0.30f) ||
             (frame_zcr[f] < 0.095f && (e_body[f] + 8.0f) > e_sib[f] && frame_rms[f] >= std::max(0.003f, p95_rms * 0.18f)))) {
            is_vowel[f] = 1u;
            all_vowel_idx.push_back(f);
        }
    }

    // Per-phrase aggregation
    std::vector<float> p_cvrs, p_fluxes, p_sibs;
    std::vector<float> p_centroids, p_tilts;
    int swallowed_cnt = 0;
    float take_peak_db = mic_diag ? mic_diag->peak_dbfs : lin_to_dbfs(max_abs);

    for (const auto& sp : phrase_spans) {
        DictionSliceResult pd = compute_diction_slice(
            sp.first, sp.second, frame_rms_db, frame_zcr,
            e_low, e_body, e_dict, e_sib, e_total, rel_flux_2_6k,
            is_vowel, n_frames, hop_sec);
        p_cvrs.push_back(pd.cvr_db);
        p_fluxes.push_back(pd.onset_flux_p95);
        p_sibs.push_back(pd.sib_vs_clarity_db);
        if (pd.ending_swallowed) ++swallowed_cnt;

        std::vector<int> pv_idx;
        for (int f = sp.first; f < sp.second; ++f) {
            if (is_vowel[f]) pv_idx.push_back(f);
        }
        size_t sa = std::min(audio.size(), static_cast<size_t>(sp.first) * static_cast<size_t>(hop));
        size_t sb = std::min(audio.size(), static_cast<size_t>(sp.second) * static_cast<size_t>(hop) + static_cast<size_t>(win));
        float ppk = 0.0f;
        for (size_t i = sa; i < sb; ++i) ppk = std::max(ppk, std::fabs(audio[i]));
        VowelSliceResult pv = compute_vowel_slice(
            pv_idx, e_body, e_boxy, e_pass_f0f1, e_nasal, e_pres, e_air,
            e_total, e_f1, e_f2, frame_centroid, frame_rms_db, hnr_all, midi_all,
            lin_to_dbfs(ppk));
        if (pv.vowel_frame_count >= 3) {
            p_centroids.push_back(pv.vowel_centroid_hz);
            p_tilts.push_back(pv.f1_f2_tilt_db);
        }
    }

    DictionSliceResult span_dict = compute_diction_slice(
        phrase_spans.front().first, phrase_spans.back().second,
        frame_rms_db, frame_zcr, e_low, e_body, e_dict, e_sib, e_total, rel_flux_2_6k,
        is_vowel, n_frames, hop_sec);

    float glob_cvr = vec_median(p_cvrs, -24.0f);
    float glob_flux = vec_percentile(p_fluxes, 75.0, 0.0f);
    float glob_sib = vec_percentile(p_sibs, 85.0, -12.0f);
    float swallowed_ratio = static_cast<float>(swallowed_cnt) / static_cast<float>(std::max<size_t>(1, phrase_spans.size()));

    float eff_cvr = 0.65f * glob_cvr + 0.35f * span_dict.cvr_db;
    float eff_flux = std::max(glob_flux, span_dict.onset_flux_p95 * 0.90f);
    float eff_sib_diff = std::max(glob_sib, span_dict.sib_vs_clarity_db);
    float eff_sib_rel = span_dict.sib_rel_vowel_db;
    float eff_dict_pres = span_dict.diction_presence_db;

    bool d_mumbled = (eff_cvr < -12.0f)
                  || (eff_flux < 0.062f && eff_cvr < -9.5f)
                  || (eff_dict_pres < -24.5f && eff_flux < 0.070f);
    bool d_swallowed = (swallowed_ratio >= 0.35f) || (phrase_spans.size() == 1 && swallowed_cnt == 1);
    bool d_sibilant = (eff_sib_diff > 10.5f && eff_sib_rel > -17.0f);

    float d_score = 90.0f;
    if (eff_cvr < -10.0f) d_score -= std::min(34.0f, (-10.0f - eff_cvr) * 3.6f);
    if (eff_flux < 0.082f) d_score -= std::min(24.0f, (0.082f - eff_flux) * 420.0f);
    if (eff_dict_pres < -20.5f) d_score -= std::min(14.0f, (-20.5f - eff_dict_pres) * 1.4f);
    d_score -= std::min(22.0f, swallowed_ratio * 24.0f);
    if (eff_sib_diff > 9.5f && eff_sib_rel > -17.0f) d_score -= std::min(18.0f, (eff_sib_diff - 9.5f) * 1.8f);
    bool any_d_flag = d_mumbled || d_swallowed || d_sibilant;
    if (!any_d_flag && eff_cvr >= -9.0f && eff_flux >= 0.095f && eff_sib_diff <= 8.0f) d_score += 7.0f;
    d_score = std::clamp(std::round(d_score), 0.0f, 100.0f);
    bool d_crisp = (!any_d_flag && d_score >= 70.0f);

    // Global vowel tone & cross-phrase consistency
    VowelSliceResult glob_vow = compute_vowel_slice(
        all_vowel_idx, e_body, e_boxy, e_pass_f0f1, e_nasal, e_pres, e_air,
        e_total, e_f1, e_f2, frame_centroid, frame_rms_db, hnr_all, midi_all, take_peak_db);

    float centroid_std_hz = vec_stddev(p_centroids);
    float tilt_std_db = vec_stddev(p_tilts);
    bool v_inconsistent = (p_centroids.size() >= 2) &&
                          (centroid_std_hz > 380.0f || (tilt_std_db > 6.5f && centroid_std_hz > 260.0f));
    float v_score = glob_vow.vowel_score;
    if (v_inconsistent) {
        float pen = std::max((centroid_std_hz - 380.0f) / 28.0f, (tilt_std_db - 6.5f) * 3.0f);
        v_score -= std::min(16.0f, std::max(6.0f, pen));
    }
    v_score = std::clamp(std::round(v_score), 0.0f, 100.0f);

    // Populate primary tags
    if (d_mumbled) out.diction_tag = "mumbled_consonants";
    else if (d_sibilant) out.diction_tag = "over_sibilant_consonants";
    else if (d_swallowed) out.diction_tag = "swallowed_word_endings";
    else out.diction_tag = "crisp_diction";

    if (glob_vow.flag_thin_passaggio) out.vowel_tag = "thin_passaggio_vowels";
    else if (glob_vow.flag_nasal) out.vowel_tag = "nasal_pinched_vowels";
    else if (glob_vow.flag_dark) out.vowel_tag = "dark_muffled_vowels";
    else if (glob_vow.flag_breathy) out.vowel_tag = "overly_breathy_for_rock";
    else if (v_inconsistent) out.vowel_tag = "inconsistent_vowel_tone";
    else out.vowel_tag = "balanced_resonant_vowels";

    // 4-Style FX-Rack Compatibility Predictor (matching vocal_audit.py::_predict_fx_compatibility)
    bool hard_clip = mic_diag ? (mic_diag->clip_samples >= 3) : (max_consec_clip_slice(audio.data(), audio.size()) >= 3);
    bool tp_over = (!hard_clip && take_peak_db > -1.0f);
    bool room_bleed = mic_diag && (mic_diag->room_decay_ms > 110.0f && mic_diag->rms_dbfs < -22.0f);
    bool prox_boom = mic_diag && (mic_diag->proximity_ratio_db > 8.5f);
    float rms_db = mic_diag ? mic_diag->rms_dbfs : vec_median(frame_rms_db, -20.0f);

    // [0] Pop-Punk / Rock Wall -> nsfx-punk-shout-vocal
    float s_rock = 88.0f;
    if (hard_clip) s_rock -= 24.0f;
    else if (tp_over) s_rock -= 10.0f;
    if (d_mumbled) s_rock -= 24.0f;
    if (d_swallowed) s_rock -= 12.0f;
    if (glob_vow.flag_dark) s_rock -= 18.0f;
    if (glob_vow.flag_breathy) s_rock -= 22.0f;
    if (glob_vow.flag_nasal) s_rock -= 12.0f;
    if (d_sibilant) s_rock -= 14.0f;
    if (glob_vow.flag_thin_passaggio) s_rock -= 10.0f;
    if (d_crisp && glob_vow.presence_ring_db >= -21.5f && glob_vow.hnr_db >= 17.0f) s_rock += 8.0f;
    s_rock = std::clamp(std::round(s_rock), 0.0f, 100.0f);

    // [1] Velvet / Dream Relic Cloud -> vox-velvet-cloud
    float s_velv = 88.0f;
    if (hard_clip) s_velv -= 22.0f;
    if (d_sibilant) s_velv -= 20.0f;
    if (glob_vow.flag_nasal) s_velv -= 16.0f;
    if (v_inconsistent) s_velv -= 14.0f;
    if (glob_vow.flag_thin_passaggio) s_velv -= 10.0f;
    if (prox_boom) s_velv -= 8.0f;
    if (d_mumbled) s_velv -= 6.0f;
    if (glob_vow.flag_breathy && !hard_clip) s_velv += 6.0f;
    if (glob_vow.low_body_db >= -6.8f && glob_vow.nasal_pinch_db <= -10.0f && eff_sib_diff <= 9.0f) s_velv += 7.0f;
    s_velv = std::clamp(std::round(s_velv), 0.0f, 100.0f);

    // [2] Hyperpop / Glaive Chop -> vox-glaive-effortless
    float s_hyp = 88.0f;
    if (hard_clip) s_hyp -= 18.0f;
    if (room_bleed) s_hyp -= 20.0f;
    if (glob_vow.hnr_db < 16.0f) s_hyp -= std::min(24.0f, (16.0f - glob_vow.hnr_db) * 3.5f);
    if (d_mumbled) s_hyp -= 15.0f;
    if (d_sibilant) s_hyp -= 16.0f;
    if (glob_vow.flag_dark) s_hyp -= 10.0f;
    if (glob_vow.hnr_db >= 18.5f && !room_bleed && eff_flux >= 0.085f && !hard_clip) s_hyp += 8.0f;
    s_hyp = std::clamp(std::round(s_hyp), 0.0f, 100.0f);

    // [3] Gritty Punk Shout -> vox-demon-double
    float s_grit = 85.0f;
    if (hard_clip) s_grit -= 18.0f;
    if (glob_vow.flag_breathy || rms_db < -22.0f) s_grit -= 26.0f;
    if (glob_vow.flag_dark) s_grit -= 16.0f;
    if (glob_vow.hnr_db > 23.0f && glob_vow.presence_ring_db < -23.0f) s_grit -= 14.0f;
    if (prox_boom || glob_vow.boxy_mud_db > -4.0f) s_grit -= 14.0f;
    if (d_mumbled) s_grit -= 18.0f;
    if (d_swallowed) s_grit -= 10.0f;
    if (d_sibilant && eff_sib_rel > -14.0f) s_grit -= 10.0f;
    if (rms_db >= -18.0f && eff_flux >= 0.095f && glob_vow.presence_ring_db >= -21.5f) s_grit += 10.0f;
    if (rms_db >= -15.0f && glob_vow.hnr_db <= 17.5f) s_grit += 8.0f;
    s_grit = std::clamp(std::round(s_grit), 0.0f, 100.0f);

    static const char* STYLE_RACKS[4] = {
        "nsfx-punk-shout-vocal",
        "vox-velvet-cloud",
        "vox-glaive-effortless",
        "vox-demon-double",
    };

    out.valid = true;
    out.diction_score = d_score;
    out.vowel_score = v_score;
    out.cvr_db = eff_cvr;
    out.onset_flux = eff_flux;
    out.sibilance_ratio_db = eff_sib_diff;
    out.swallowed_endings_ratio = swallowed_ratio;
    out.body_db = glob_vow.low_body_db;
    out.boxy_db = glob_vow.boxy_mud_db;
    out.nasal_db = glob_vow.nasal_pinch_db;
    out.presence_db = glob_vow.presence_ring_db;
    out.air_db = glob_vow.air_db;
    out.hnr_db = glob_vow.hnr_db;
    out.fx_scores[0] = s_rock;
    out.fx_scores[1] = s_velv;
    out.fx_scores[2] = s_hyp;
    out.fx_scores[3] = s_grit;

    int best_si = 0;
    for (int i = 1; i < 4; ++i) {
        if (out.fx_scores[i] > out.fx_scores[best_si]) best_si = i;
    }
    out.best_fx_rack = STYLE_RACKS[best_si];
    return out;
}

} // namespace nova_align
