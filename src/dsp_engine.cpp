#include "dsp_engine.h"
#include "nova_align_brain.h"

#include <fftw3.h>
#include <rubberband/RubberBandStretcher.h>
#include <samplerate.h>
#include <sndfile.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>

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

// Fast YIN CMNDF pitch detector (supports vocal 75..920 Hz OR extended bass 38..480 Hz!)
void detect_pitch_yin(const float* frame, int win_len, float sr, float min_hz, float max_hz,
                      float& out_midi, float& out_conf) {
    const int min_tau = std::max(16, static_cast<int>(sr / max_hz));
    const int max_tau = std::min(win_len / 2 - 2, static_cast<int>(sr / min_hz));
    if (max_tau <= min_tau + 2) {
        out_midi = 0.0f;
        out_conf = 0.0f;
        return;
    }

    // Energy check
    float e = 0.0f;
    for (int i = 0; i < win_len; ++i) e += frame[i] * frame[i];
    if (e < 1e-7f) {
        out_midi = 0.0f;
        out_conf = 0.0f;
        return;
    }

    // Difference function d(tau)
    std::vector<float> d(max_tau + 1, 0.0f);
    const int half = win_len / 2;
    for (int tau = 1; tau <= max_tau; ++tau) {
        float sum = 0.0f;
        for (int j = 0; j < half; ++j) {
            float diff = frame[j] - frame[j + tau];
            sum += diff * diff;
        }
        d[tau] = sum;
    }

    // Cumulative mean normalized difference function (CMNDF)
    std::vector<float> cmndf(max_tau + 1, 1.0f);
    float running = 0.0f;
    for (int tau = 1; tau <= max_tau; ++tau) {
        running += d[tau];
        cmndf[tau] = (running > 1e-12f) ? (d[tau] * static_cast<float>(tau) / running) : 1.0f;
    }

    // Absolute threshold search (classic YIN threshold = 0.16, fallback global min < 0.38)
    int best_tau = -1;
    float best_val = 1.0f;
    for (int tau = min_tau; tau <= max_tau; ++tau) {
        if (cmndf[tau] < 0.16f) {
            while (tau + 1 <= max_tau && cmndf[tau + 1] < cmndf[tau]) {
                ++tau;
            }
            best_tau = tau;
            best_val = cmndf[tau];
            break;
        }
    }
    if (best_tau < 0) {
        for (int tau = min_tau; tau <= max_tau; ++tau) {
            if (cmndf[tau] < best_val) {
                best_val = cmndf[tau];
                best_tau = tau;
            }
        }
    }

    if (best_tau < min_tau || best_val > 0.42f) {
        out_midi = 0.0f;
        out_conf = std::clamp(1.0f - best_val, 0.0f, 1.0f);
        return;
    }

    // Parabolic sub-sample refinement
    float refined_tau = static_cast<float>(best_tau);
    if (best_tau > min_tau && best_tau < max_tau) {
        float s0 = cmndf[best_tau - 1];
        float s1 = cmndf[best_tau];
        float s2 = cmndf[best_tau + 1];
        float denom = 2.0f * (2.0f * s1 - s2 - s0);
        if (std::abs(denom) > 1e-9f) {
            float delta = (s2 - s0) / denom;
            if (std::abs(delta) < 1.0f) refined_tau += delta;
        }
    }

    float hz = sr / refined_tau;
    out_midi = hz_to_midi(hz);
    out_conf = std::clamp(1.0f - best_val, 0.0f, 1.0f);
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

    // 1. Detect glottal pitch marks (local positive peak within each fundamental period)
    std::vector<int> marks;
    marks.reserve(static_cast<size_t>(region_len / 120) + 16);
    int cur = 0;
    {
        float p0 = get_src_period(0);
        int search_end = std::min(region_len - 1, static_cast<int>(p0));
        int best_i = 0;
        float best_v = -1e9f;
        for (int i = 0; i <= search_end; ++i) {
            if (src[i] > best_v) {
                best_v = src[i];
                best_i = i;
            }
        }
        cur = best_i;
        marks.push_back(cur);
    }

    while (cur < region_len - 32) {
        float T = get_src_period(cur);
        int lo = cur + std::max(24, static_cast<int>(T * 0.72f));
        int hi = cur + std::min(region_len - 1 - cur, static_cast<int>(T * 1.28f));
        if (lo >= region_len - 1 || lo >= hi) break;
        int best_i = lo;
        float best_v = -1e9f;
        for (int i = lo; i <= hi; ++i) {
            // Slight bias toward predicted period center for rock-solid epoch continuity
            float dist = std::abs(static_cast<float>(i - cur) - T) / std::max(T, 1.0f);
            float score = src[i] * (1.0f - 0.18f * dist);
            if (score > best_v) {
                best_v = score;
                best_i = i;
            }
        }
        cur = best_i;
        marks.push_back(cur);
    }

    if (marks.size() < 3) {
        std::memcpy(dst_out.data(), src, static_cast<size_t>(region_len) * sizeof(float));
        return;
    }

    // 2. Overlap-add synthesis at target pitch marks!
    // Formant shift factor: resampling each Hanning grain by `formant_ratio` shifts formants
    // independently while spacing grains at `T_dst` keeps pitch locked!
    const float formant_ratio = std::pow(2.0f, std::clamp(formant_shift_st, -12.0f, 12.0f) / 12.0f);
    std::vector<float> norm(static_cast<size_t>(region_len), 0.0f);

    float syn_pos = static_cast<float>(marks[0]);
    size_t m_idx = 0;
    while (syn_pos < static_cast<float>(region_len - 1)) {
        // Find nearest analysis mark to `syn_pos`
        while (m_idx + 1 < marks.size() &&
               std::abs(static_cast<float>(marks[m_idx + 1]) - syn_pos) <
               std::abs(static_cast<float>(marks[m_idx]) - syn_pos)) {
            ++m_idx;
        }
        int ana_center = marks[m_idx];
        float T_src = get_src_period(ana_center);
        float T_dst = get_dst_period(static_cast<int>(syn_pos));

        // Window half-width guarantees smooth overlap even for -12st (-Octave) harmonies!
        int half_w = std::max(28, static_cast<int>(std::round(T_src)));
        int out_half_w = std::max(28, static_cast<int>(std::round(std::max(static_cast<float>(half_w) / formant_ratio, T_dst * 0.90f))));
        int syn_i = static_cast<int>(std::round(syn_pos));

        for (int k = -out_half_w; k <= out_half_w; ++k) {
            int oi = syn_i + k;
            if (oi < 0 || oi >= region_len) continue;
            float u = static_cast<float>(k) / static_cast<float>(out_half_w); // -1..+1
            float w = 0.5f * (1.0f + std::cos(PI_F * u));
            float src_f = static_cast<float>(ana_center) + static_cast<float>(k) * formant_ratio;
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

bool load_backing_track(Session& session, const std::string& path, std::string* err) {
    std::vector<float> audio;
    if (!load_audio_file_mono_48k(path, audio, err)) {
        return false;
    }
    session.backing_path = path;
    session.backing_audio = std::move(audio);
    session.backing_muted = false;
    return true;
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
static void apply_poly_chord_note_edits(std::vector<float>& audio, const ChordBlob& cb) {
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
    std::vector<std::array<bool, MAX_H>> phase_init(n_notes);
    for (size_t ni = 0; ni < n_notes; ++ni) {
        syn_phase[ni].fill(0.0);
        phase_init[ni].fill(false);
    }

    std::vector<float> orig_re(NUM_BINS), orig_im(NUM_BINS), out_re(NUM_BINS), out_im(NUM_BINS);

    struct PartialOsc {
        double omega; // rad/sample
        double phi0;  // rad at sample 0 of frame
        float amp;
    };
    std::vector<PartialOsc> oscs;

    for (int pos = 0; pos + N <= work_len; pos += HOP) {
        for (int i = 0; i < N; ++i) fft_in[i] = work_in[pos + i] * win[i];
        fftwf_execute(plan_fwd);

        for (int k = 0; k < NUM_BINS; ++k) {
            orig_re[k] = fft_spec[k][0];
            orig_im[k] = fft_spec[k][1];
            out_re[k] = orig_re[k];
            out_im[k] = orig_im[k];
        }

        oscs.clear();
        for (size_t ni = 0; ni < n_notes; ++ni) {
            const auto& note = cb.notes[ni];
            bool edited = (std::abs(note.pitch_offset_st) > 0.005f || std::abs(note.gain_db) > 0.05f || note.muted);
            if (!edited) continue;

            float f_orig = midi_to_hz(note.orig_midi);
            float f_new = midi_to_hz(note.orig_midi + note.pitch_offset_st);
            float gain_lin = note.muted ? 0.0f : db_to_lin(note.gain_db);

            for (int h = 1; h <= MAX_H; ++h) {
                float fh = f_orig * static_cast<float>(h);
                if (fh >= 10500.0f) break;
                int k_nom = static_cast<int>(std::round(fh / bin_hz));
                if (k_nom < 2 || k_nom >= NUM_BINS - 3) continue;

                int k_pk = k_nom;
                float pk_m2 = orig_re[k_nom] * orig_re[k_nom] + orig_im[k_nom] * orig_im[k_nom];
                for (int dk = -1; dk <= 1; ++dk) {
                    int kk = k_nom + dk;
                    float m2 = orig_re[kk] * orig_re[kk] + orig_im[kk] * orig_im[kk];
                    if (m2 > pk_m2) { pk_m2 = m2; k_pk = kk; }
                }

                // Protect shared harmonics belonging to any unedited note in the same chord
                float other_share = 0.0f;
                for (size_t oj = 0; oj < n_notes; ++oj) {
                    if (oj == ni) continue;
                    const auto& onote = cb.notes[oj];
                    bool o_edited = (std::abs(onote.pitch_offset_st) > 0.005f || std::abs(onote.gain_db) > 0.05f || onote.muted);
                    if (o_edited) continue;
                    float fo = midi_to_hz(onote.orig_midi);
                    float nearest_h = std::round(fh / std::max(20.0f, fo));
                    if (nearest_h >= 1.0f && nearest_h <= 14.0f) {
                        float dist_bins = std::abs(fh - nearest_h * fo) / bin_hz;
                        if (dist_bins < 1.35f) {
                            other_share += onote.energy * (1.0f - dist_bins / 1.35f);
                        }
                    }
                }
                float mask_scale = note.energy / std::max(1e-4f, note.energy + other_share);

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
                float fh_new = f_new * static_cast<float>(h);
                if (fh_new >= 12000.0f) continue;

                // Parseval-exact time-domain cosine amplitude `A`!
                float amp = std::sqrt(energy_sum / parseval_den) * gain_lin;
                if (amp < 1e-6f) continue;

                double omega = 2.0 * static_cast<double>(PI_F) * static_cast<double>(fh_new) / static_cast<double>(SAMPLE_RATE);
                if (!phase_init[ni][h - 1]) {
                    syn_phase[ni][h - 1] = std::atan2(static_cast<double>(orig_im[k_pk]), static_cast<double>(orig_re[k_pk]));
                    phase_init[ni][h - 1] = true;
                } else {
                    syn_phase[ni][h - 1] = std::fmod(syn_phase[ni][h - 1] + omega * HOP, 2.0 * static_cast<double>(PI_F));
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
        return;
    }

    const int n_frames = 1 + (n_samps - FFT_SIZE) / HOP_SAMPLES;
    take.num_frames = n_frames;
    take.features.assign(static_cast<size_t>(n_frames) * 6, 0.0f);
    take.chroma.assign(static_cast<size_t>(n_frames) * 12, 0.0f);
    take.rms_db.assign(static_cast<size_t>(n_frames), -90.0f);
    take.hf_ratio.assign(static_cast<size_t>(n_frames), 0.0f);
    take.zcr.assign(static_cast<size_t>(n_frames), 0.0f);
    take.voiced_conf.assign(static_cast<size_t>(n_frames), 0.0f);
    take.raw_midi.assign(static_cast<size_t>(n_frames), 0.0f);
    take.smooth_midi.assign(static_cast<size_t>(n_frames), 0.0f);
    take.zones.assign(static_cast<size_t>(n_frames), ZONE_SILENCE);

    // Precompute FFT bin -> pitch class mapping for 12-bin harmonic chroma (75 Hz .. 2600 Hz)
    const float bin_hz = static_cast<float>(SAMPLE_RATE) / static_cast<float>(FFT_SIZE);
    std::vector<int> bin_pc(FFT_SIZE / 2 + 1, -1);
    for (int k = 2; k <= FFT_SIZE / 2; ++k) {
        float hz = k * bin_hz;
        if (hz >= 75.0f && hz <= 2600.0f) {
            int midi = static_cast<int>(std::round(69.0f + 12.0f * std::log2(hz / 440.0f)));
            bin_pc[k] = ((midi % 12) + 12) % 12;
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

    for (int f = 0; f < n_frames; ++f) {
        const float* seg = take.raw_audio.data() + static_cast<size_t>(f) * HOP_SAMPLES;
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
        }
        eb[f] = std::log1p((sum_bb / std::max(1, b_7500 - b_220)) * 2.0f);
        em[f] = std::log1p((sum_mid / std::max(1, b_4200 - b_700)) * 2.0f);
        eh[f] = std::log1p((sum_hi / std::max(1, b_9500 - b_4200)) * 2.0f);
        take.hf_ratio[f] = std::clamp(sum_hf35 / (sum_all + 1e-12f), 0.0f, 1.0f);

        // Run YIN pitch tracker (extended 38..480 Hz 2048-sample window for Bass; 75..920 Hz for Vocals/Lead)
        if (rms > 0.002f) {
            float m = 0.0f, conf = 0.0f;
            if (is_bass && (static_cast<size_t>(f) * HOP_SAMPLES + 2560 <= take.raw_audio.size())) {
                detect_pitch_yin(seg, 2560, static_cast<float>(SAMPLE_RATE), 38.0f, 480.0f, m, conf);
            } else {
                detect_pitch_yin(seg, FFT_SIZE, static_cast<float>(SAMPLE_RATE), 75.0f, 920.0f, m, conf);
            }
            take.raw_midi[f] = m;
            take.voiced_conf[f] = conf;
        }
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

    // Build 6-channel pitch-invariant feature matrix:
    //   [linear_rms, mid_log, hi_log, linear_onset, hi_onset, linear_release]
    // Linear RMS + onset/release stay 100% pitch/falsetto-invariant and immune to room noise!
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

    const float col_w[6] = {1.85f, 0.45f, 0.55f, 2.35f, 1.35f, 1.65f};
    const std::vector<float>* cols[6] = {&rms_lin, &em, &eh, &onset, &onset_hi, &rel};
    for (int c = 0; c < 6; ++c) {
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
            take.features[static_cast<size_t>(f) * 6 + c] =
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
    } else {
        std::vector<float> norm_onset(static_cast<size_t>(n_frames), 0.0f);
        for (int f = 0; f < n_frames; ++f) {
            norm_onset[f] = take.features[static_cast<size_t>(f) * 6 + 3];
        }
        nova_align_classify_instrument_zones(
            take.rms_db.data(), take.rms_db.size(),
            norm_onset.data(), norm_onset.size(),
            take.hf_ratio.data(), take.hf_ratio.size(),
            take.zones.data(), take.zones.size()
        );
    }

    // Call Blood Viterbi/median pitch smoother!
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

    // Call Blood Polyphonic Chord Segmenter (populates ChordBlobs for Guitar/Poly takes!)
    take.chords.clear();
    if (take.track_mode == TrackMode::GuitarPoly) {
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
            extract_notes_for_chord(take.raw_audio, cb);
            take.chords.push_back(std::move(cb));
        }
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

    take.rendered_audio = take.raw_audio;
    take.dirty_render = false;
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

    // Determine active frame scope (full clip or user time-range selection)
    int scope_f0 = 0;
    int scope_f1 = M;
    if (range_end > range_start) {
        scope_f0 = std::clamp(static_cast<int>(range_start / HOP_SAMPLES), 0, M);
        scope_f1 = std::clamp(static_cast<int>(range_end / HOP_SAMPLES), scope_f0, M);
    }

    // Phrase-by-phrase Blood DTW with phrase-local Z-score normalization solves 100-300ms
    // word-ending drifts & Verse/Build/Drop level differences cleanly without cross-phrase bleed!
    auto phrases = detect_active_phrases(guide, 22, 55);
    if (phrases.empty()) {
        phrases.push_back({scope_f0, scope_f1});
    }

    const float feat_w[6] = {1.85f, 0.45f, 0.55f, 2.35f, 1.35f, 1.65f};
    auto normalize_phrase_feats = [&](std::vector<float>& fbuf, int n_fr) {
        if (n_fr < 4) return;
        for (int c = 0; c < 6; ++c) {
            double mean = 0.0;
            for (int f = 0; f < n_fr; ++f) mean += fbuf[static_cast<size_t>(f) * 6 + c];
            mean /= static_cast<double>(n_fr);
            double var = 0.0;
            for (int f = 0; f < n_fr; ++f) {
                double d = fbuf[static_cast<size_t>(f) * 6 + c] - mean;
                var += d * d;
            }
            double sd = std::sqrt(var / static_cast<double>(n_fr));
            float inv_sd = (sd > 1e-5) ? static_cast<float>(1.0 / sd) : 0.0f;
            for (int f = 0; f < n_fr; ++f) {
                fbuf[static_cast<size_t>(f) * 6 + c] =
                    static_cast<float>(fbuf[static_cast<size_t>(f) * 6 + c] - mean) * inv_sd * feat_w[c];
            }
        }
    };

    std::vector<uint8_t> covered(static_cast<size_t>(M), 0u);
    const int max_shift = 72; // +/- 360 ms search window!
    for (const auto& ph : phrases) {
        int r0 = std::max(scope_f0, ph.start_frame);
        int r1 = std::min(scope_f1, ph.end_frame);
        int rlen = r1 - r0;
        if (rlen < 8) continue;

        int w0 = std::max(0, r0 - 16);
        int w1 = std::min(std::min(M, N), r1 + 16);
        int wlen = w1 - w0;
        if (wlen < 8) continue;

        std::vector<float> ref_f(guide.features.begin() + static_cast<ptrdiff_t>(w0) * 6,
                                 guide.features.begin() + static_cast<ptrdiff_t>(w1) * 6);
        std::vector<float> src_f(take.features.begin() + static_cast<ptrdiff_t>(w0) * 6,
                                 take.features.begin() + static_cast<ptrdiff_t>(w1) * 6);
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
                    0.0f,
                    static_cast<float>(N - 1)
                );
                covered[static_cast<size_t>(w0 + k)] = 1u;
            }
        }
    }

    // Smoothly bridge uncovered silence gaps between phrases so dtw_map_src is 100% monotone & click-free!
    {
        int i = 0;
        while (i < M) {
            if (covered[static_cast<size_t>(i)]) { ++i; continue; }
            int g0 = i;
            while (i < M && !covered[static_cast<size_t>(i)]) ++i;
            int g1 = i;
            if (g0 > 0 && g1 < M) {
                float y0 = take.dtw_map_src[static_cast<size_t>(g0 - 1)];
                float y1 = take.dtw_map_src[static_cast<size_t>(g1)];
                float span = static_cast<float>(g1 - g0 + 1);
                for (int k = g0; k < g1; ++k) {
                    float u = static_cast<float>(k - g0 + 1) / span;
                    take.dtw_map_src[static_cast<size_t>(k)] = y0 + u * (y1 - y0);
                }
            }
        }
        for (int f = 1; f < M; ++f) {
            if (take.dtw_map_src[static_cast<size_t>(f)] < take.dtw_map_src[static_cast<size_t>(f - 1)]) {
                take.dtw_map_src[static_cast<size_t>(f)] = take.dtw_map_src[static_cast<size_t>(f - 1)];
            }
        }
    }

    // Post-DTW 2-Pass Median-Filtered Coarse-to-Fine Linear-Envelope Anchor Refinement!
    // Combines Blood DTW's global monotone + 1:1 consonant path with razor-sharp linear RMS + onset
    // Pearson correlation locks across Verse, Build, Drop, Chest Lead, and octave-higher Falsettos!
    if (take.vowel_tightness > 0.20f || take.consonant_tightness > 0.20f) {
        std::vector<float> e_ref(static_cast<size_t>(M), 0.0f), d_ref(static_cast<size_t>(M), 0.0f);
        std::vector<float> e_src(static_cast<size_t>(N), 0.0f), d_src(static_cast<size_t>(N), 0.0f);
        for (int f = 0; f < M; ++f) {
            e_ref[static_cast<size_t>(f)] = db_to_lin(guide.rms_db[static_cast<size_t>(f)]);
            if (f > 0) d_ref[static_cast<size_t>(f)] = std::max(0.0f, e_ref[static_cast<size_t>(f)] - e_ref[static_cast<size_t>(f - 1)]);
        }
        for (int f = 0; f < N; ++f) {
            e_src[static_cast<size_t>(f)] = db_to_lin(take.rms_db[static_cast<size_t>(f)]);
            if (f > 0) d_src[static_cast<size_t>(f)] = std::max(0.0f, e_src[static_cast<size_t>(f)] - e_src[static_cast<size_t>(f - 1)]);
        }

        auto run_anchor_pass = [&](int hw, int step, int sr, float min_c) {
            std::vector<int> xs;
            std::vector<float> shifts;
            int lo_c = std::max(scope_f0 + hw, hw);
            int hi_c = std::min(scope_f1 - hw, M - hw);
            for (int c = lo_c; c < hi_c; c += step) {
                int w0 = c - hw;
                int w1 = c + hw;
                int wlen = w1 - w0;
                float pk = 0.0f;
                double mr = 0.0;
                for (int k = 0; k < wlen; ++k) {
                    float v = e_ref[static_cast<size_t>(w0 + k)];
                    if (v > pk) pk = v;
                    mr += v;
                }
                if (pk < 0.016f) continue;
                mr /= static_cast<double>(wlen);
                double var_r = 0.0;
                for (int k = 0; k < wlen; ++k) {
                    double dv = e_ref[static_cast<size_t>(w0 + k)] - mr;
                    var_r += dv * dv;
                }
                if (std::sqrt(var_r / wlen) < 0.007) continue;

                int j0 = static_cast<int>(std::round(take.dtw_map_src[static_cast<size_t>(c)]));
                int best_l = 0;
                float best_sc = -1e9f;
                float best_raw_c = -1e9f;
                for (int l = -sr; l <= sr; ++l) {
                    int s0 = j0 - hw + l;
                    if (s0 < 0 || s0 + wlen > N) continue;
                    double ms = 0.0;
                    for (int k = 0; k < wlen; ++k) ms += e_src[static_cast<size_t>(s0 + k)];
                    ms /= static_cast<double>(wlen);
                    double dot_e = 0.0, ns = 1e-12;
                    double dot_d = 0.0, ndr = 1e-12, nds = 1e-12;
                    for (int k = 0; k < wlen; ++k) {
                        double er = e_ref[static_cast<size_t>(w0 + k)] - mr;
                        double es = e_src[static_cast<size_t>(s0 + k)] - ms;
                        dot_e += er * es;
                        ns += es * es;
                        double dr = d_ref[static_cast<size_t>(w0 + k)];
                        double ds = d_src[static_cast<size_t>(s0 + k)];
                        dot_d += dr * ds;
                        ndr += dr * dr;
                        nds += ds * ds;
                    }
                    double ce = dot_e / std::sqrt(var_r * ns);
                    double cd = dot_d / std::sqrt(ndr * nds);
                    float raw_c = static_cast<float>(0.58 * ce + 0.42 * cd);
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

            // 3-point median filter on neighboring anchor shifts eliminates isolated syllable-mismatch spikes!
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

            // Piecewise-linear interpolation of refined shifts across [scope_f0 .. scope_f1)
            size_t seg = 0;
            for (int f = scope_f0; f < scope_f1; ++f) {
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
                // Soft-knee pocket preserves natural <4ms micro-groove while pulling 40..250ms drifts dead-tight!
                float ad = std::abs(ref_shift);
                float lin_res = (1.0f - alpha) * ad;
                float max_res = (1.0f - alpha) * 4.0f;
                float blend = std::clamp((alpha - 0.35f) / 0.45f, 0.0f, 1.0f);
                float resid = lin_res * (1.0f - blend) + std::min(lin_res, max_res) * blend;
                float mag = std::max(0.0f, ad - resid);
                float eff = (ref_shift >= 0.0f) ? mag : -mag;
                take.dtw_map_src[static_cast<size_t>(f)] = std::clamp(
                    static_cast<float>(f) + eff, 0.0f, static_cast<float>(N - 1));
            }

            // Re-enforce strict 1:1 consonant slope + natural vocal stretch bounds [0.56 .. 1.78]
            for (int f = 1; f < M; ++f) {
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
                take.dtw_map_src[static_cast<size_t>(f)] = std::clamp(prev + delta, 0.0f, static_cast<float>(N - 1));
            }
        };

        // Pass 1: 450 ms coarse phrase lock (+/- 220 ms around DTW map)
        run_anchor_pass(45, 18, 44, 0.58f);
        // Pass 2: 280 ms fine syllable/consonant lock (+/- 60 ms)
        run_anchor_pass(28, 12, 12, 0.66f);
    }

    // Apply any user-dragged manual WarpPin overrides cleanly via smooth piecewise linear offsets!
    if (!manual_pins.empty()) {
        std::sort(manual_pins.begin(), manual_pins.end(),
                  [](const WarpPin& a, const WarpPin& b) { return a.dst_sample < b.dst_sample; });
        for (const auto& mp : manual_pins) {
            int dst_f = std::clamp(static_cast<int>(mp.dst_sample / HOP_SAMPLES), 0, M - 1);
            float target_src_f = std::clamp(static_cast<float>(mp.src_sample) / HOP_SAMPLES, 0.0f, static_cast<float>(N - 1));
            float delta = target_src_f - take.dtw_map_src[dst_f];
            // Gaussian influence radius +/- 40 frames (200 ms) around manual pin
            const float sigma = 20.0f;
            int lo = std::max(0, dst_f - 60);
            int hi = std::min(M - 1, dst_f + 60);
            for (int f = lo; f <= hi; ++f) {
                float d = static_cast<float>(f - dst_f) / sigma;
                float w = std::exp(-0.5f * d * d);
                take.dtw_map_src[f] = std::clamp(take.dtw_map_src[f] + delta * w, 0.0f, static_cast<float>(N - 1));
            }
        }
        // Re-enforce monotonicity after manual pin deformation
        for (int f = 1; f < M; ++f) {
            if (take.dtw_map_src[f] < take.dtw_map_src[f - 1]) {
                take.dtw_map_src[f] = take.dtw_map_src[f - 1];
            }
        }
    }

    // Rebuild visual warp pins (auto pins from Guide transients + preserved manual pins)
    take.warp_pins = manual_pins;
    for (int f = 1; f < M; ++f) {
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

        float snap_pct = std::clamp(std::max(blob.pitch_snap_pct, take.pitch_correct_pct), 0.0f, 100.0f) * 0.01f;
        float drift_pct = std::clamp(std::max(blob.drift_smooth_pct, take.pitch_drift_pct), 0.0f, 100.0f) * 0.01f;
        float vib_scale = std::clamp((blob.vibrato_scale_pct / 100.0f) * (take.vibrato_scale_pct / 100.0f), 0.0f, 2.5f);
        float vib_add_c = std::max(blob.vib_add_depth_c, take.vib_add_depth_c);
        float vib_rate = (blob.vib_add_depth_c > 0.1f) ? blob.vib_add_rate_hz : take.vib_add_rate_hz;
        float vib_delay_s = ((blob.vib_add_depth_c > 0.1f) ? blob.vib_add_delay_ms : take.vib_add_delay_ms) * 0.001f;

        // Target center pitch: optionally snap to key/scale, apply harmony mode, plus user manual blob drag
        float base_center = blob.orig_midi;
        float snapped_center = nova_align_snap_midi(base_center, root_pc, scale_kind);
        float target_center = base_center + snap_pct * (snapped_center - base_center);

        // Apply harmony transposition (diatonic interval in active project key/scale!)
        if (take.harmony_mode != HARM_UNISON) {
            target_center = nova_align_harmony_midi(target_center, root_pc, scale_kind, take.harmony_mode);
        }
        target_center += blob.pitch_offset_st + detune_st;

        // Linear drift slope in semitones per frame
        float mid_t = static_cast<float>(len - 1) * 0.5f;
        float slope_st = (blob.drift_cents * 0.01f) / std::max(1.0f, static_cast<float>(len));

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

            // Decompose frame pitch into: center + linear_drift + vibrato_residual
            float t = static_cast<float>(k) - mid_t;
            float drift_part = slope_st * t;
            float vib_part = (orig - blob.orig_midi) - drift_part;

            float new_drift = drift_part * (1.0f - drift_pct);
            float new_vib = vib_part * vib_scale;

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

void render_take(Take& take, const Take* guide, int32_t root_pc, int32_t scale_kind) {
    ensure_blood_thread();
    if (take.raw_audio.empty()) {
        take.rendered_audio.clear();
        take.dirty_render = false;
        return;
    }

    // 1. Update edited pitch contour from blobs & harmony settings
    compute_edited_pitch_contour(take, guide, root_pc, scale_kind);

    // 2. Step A — Pitch, Vibrato, Formant & Blob Gain synthesis on source audio (before time warp)
    std::vector<float> pitched_audio = take.raw_audio;

    // Polyphonic Guitar / Chord Path:
    //   1. Individual-note spectral pitch shift / gain / mute inside each chord (STFT partial resynthesis!)
    //   2. Whole-chord RubberBand R3 Finer laminar pitch shift & gain!
    if (take.track_mode == TrackMode::GuitarPoly) {
        const int xfade = 288; // 6 ms equal-power crossfade
        for (const auto& cb : take.chords) {
            apply_poly_chord_note_edits(pitched_audio, cb);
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

    bool needs_pitch_or_gain = (take.track_mode != TrackMode::GuitarPoly) && (
                               (take.harmony_mode != HARM_UNISON)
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
                std::abs(b.gain_db) > 0.05f) {
                needs_pitch_or_gain = true;
                break;
            }
        }
    }

    if (needs_pitch_or_gain) {
        const int xfade = 192; // 4 ms click-free boundary crossfade
        for (const auto& blob : take.blobs) {
            int s_samp = std::max(0, blob.start_frame * HOP_SAMPLES);
            int e_samp = std::min(static_cast<int>(take.raw_audio.size()), blob.end_frame * HOP_SAMPLES + FFT_SIZE / 2);
            int rlen = e_samp - s_samp;
            if (rlen < 64) continue;

            // Check if pitch actually differs across this blob + compute mean shift for Auto Formant Naturalizer!
            float max_st_diff = 0.0f;
            double shift_sum = 0.0;
            int shift_cnt = 0;
            for (int f = blob.start_frame; f < blob.end_frame && f < take.num_frames; ++f) {
                if (take.smooth_midi[f] > 0.0f && take.edited_midi[f] > 0.0f) {
                    float d = take.edited_midi[f] - take.smooth_midi[f];
                    max_st_diff = std::max(max_st_diff, std::abs(d));
                    shift_sum += d;
                    ++shift_cnt;
                }
            }
            float mean_shift_st = (shift_cnt > 0) ? static_cast<float>(shift_sum / shift_cnt) : 0.0f;
            float f_shift = blob.formant_shift_st + take.formant_shift_st;
            // Feature 4: Auto Formant Naturalizer on Big Harmonies (>= 5 semitones)
            // Applies gentle natural larynx tracking (~22% above 4st, max +/-2.2st) so +5th/+Oct/-Oct sound naturally sung!
            if (take.auto_formant_harmony && std::abs(mean_shift_st) >= 5.0f) {
                float sign = (mean_shift_st >= 0.0f) ? 1.0f : -1.0f;
                f_shift += sign * std::clamp((std::abs(mean_shift_st) - 4.0f) * 0.22f, 0.0f, 2.2f);
            }
            float g_lin = db_to_lin(blob.gain_db);

            if (max_st_diff > 0.015f || std::abs(f_shift) > 0.05f) {
                std::vector<float> resyn;
                apply_td_psola_region(
                    take.raw_audio.data() + s_samp,
                    rlen,
                    take.smooth_midi,
                    take.edited_midi,
                    blob.start_frame,
                    f_shift,
                    resyn
                );
                for (int i = 0; i < rlen; ++i) {
                    float w = 1.0f;
                    if (i < xfade) w = 0.5f * (1.0f - std::cos(PI_F * i / static_cast<float>(xfade)));
                    if (i >= rlen - xfade) w = 0.5f * (1.0f - std::cos(PI_F * (rlen - 1 - i) / static_cast<float>(xfade)));
                    pitched_audio[s_samp + i] = pitched_audio[s_samp + i] * (1.0f - w) + (resyn[i] * g_lin) * w;
                }
            } else if (std::abs(blob.gain_db) > 0.05f) {
                for (int i = 0; i < rlen; ++i) {
                    float w = 1.0f;
                    if (i < xfade) w = 0.5f * (1.0f - std::cos(PI_F * i / static_cast<float>(xfade)));
                    if (i >= rlen - xfade) w = 0.5f * (1.0f - std::cos(PI_F * (rlen - 1 - i) / static_cast<float>(xfade)));
                    pitched_audio[s_samp + i] *= (1.0f + w * (g_lin - 1.0f));
                }
            }
        }
    }

    // 3. Step B — Consonant-Protected 3-Zone Time Alignment, Breath Tamer, Tail Gate & Sibilant Ducking!
    const bool do_warp = (!take.is_guide && take.align_enabled && guide && !take.dtw_map_src.empty());
    if (!do_warp) {
        // Apply Feature 1 (Breath Level Tamer) AND Feature 2 (Match Guide Tail Gate) even when align is bypassed!
        const bool do_breath = (take.breath_gain_db < -0.05f && !take.zones.empty());
        const bool do_tail_gate = (!take.is_guide && take.match_guide_tail && guide && guide->num_frames > 0);
        if (do_breath || do_tail_gate) {
            const int n_s = static_cast<int>(pitched_audio.size());
            const int n_f = std::max(1, std::max(take.num_frames, guide ? guide->num_frames : 0));
            const float bg = db_to_lin(std::clamp(take.breath_gain_db, -24.0f, 0.0f));
            std::vector<float> frame_gain(static_cast<size_t>(n_f), 1.0f);

            if (do_breath) {
                for (int fr = 0; fr < n_f; ++fr) {
                    if (fr < static_cast<int>(take.zones.size()) && take.zones[static_cast<size_t>(fr)] == ZONE_BREATH) {
                        frame_gain[static_cast<size_t>(fr)] *= bg;
                    }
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

    // Feature 1 (Breath Level Tamer) & Feature 2 (Match Guide Tail Gate) post-warp smooth envelope pass!
    const bool do_breath = (take.breath_gain_db < -0.05f && !take.zones.empty());
    const bool do_tail_gate = (!take.is_guide && take.match_guide_tail && guide && guide->num_frames > 0);
    if (do_breath || do_tail_gate) {
        const float breath_g = db_to_lin(std::clamp(take.breath_gain_db, -24.0f, 0.0f));

        // Precompute frame-level target gain for O(N) zero-artifact sample smoothing
        std::vector<float> frame_gain(static_cast<size_t>(M), 1.0f);

        if (do_breath) {
            for (int fr = 0; fr < M; ++fr) {
                int ms = std::clamp(static_cast<int>(std::round(take.dtw_map_src[static_cast<size_t>(fr)])),
                                    0, std::max(0, take.num_frames - 1));
                bool is_br = (ms < static_cast<int>(take.zones.size()) && take.zones[static_cast<size_t>(ms)] == ZONE_BREATH);
                if (!is_br && fr < guide->num_frames && guide->zones[static_cast<size_t>(fr)] == ZONE_BREATH) {
                    is_br = true;
                }
                if (is_br) frame_gain[static_cast<size_t>(fr)] *= breath_g;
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
    take.metrics = measure_alignment_metrics(*guide, take, true);
    take.metrics.consonant_spans = consonant_runs;
    take.metrics.vowel_spans = vowel_runs;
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
            if (tk.is_harmony_clone || tk.muted) continue;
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
            if (tk.is_harmony_clone || tk.muted) continue;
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
    for (size_t i = 0; i < take.blobs.size(); ++i) {
        auto& b = take.blobs[i];
        if (frame > b.start_frame + 4 && frame < b.end_frame - 4) {
            PitchBlob right = b;
            b.end_frame = frame;
            right.start_frame = frame;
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
                else out.push_back(c);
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

bool save_session_json(const Session& session, const std::string& path, std::string* err) {
    std::ofstream ofs(path);
    if (!ofs) {
        if (err) *err = "Cannot open session file for write: " + path;
        return false;
    }
    ofs << std::fixed << std::setprecision(4);
    ofs << "{\n";
    ofs << "  \"schema\": \"nova.align.session.v2\",\n";
    ofs << "  \"title\": \"" << json_escape(session.title) << "\",\n";
    ofs << "  \"project_dir\": \"" << json_escape(session.project_dir) << "\",\n";
    ofs << "  \"bpm\": " << session.bpm << ",\n";
    ofs << "  \"timeline_start_beat\": " << session.timeline_start_beat << ",\n";
    ofs << "  \"key_root_pc\": " << session.key_root_pc << ",\n";
    ofs << "  \"scale_kind\": " << session.scale_kind << ",\n";
    ofs << "  \"return_mode\": " << static_cast<int>(session.return_mode) << ",\n";
    ofs << "  \"view_mode\": " << static_cast<int>(session.view_mode) << ",\n";
    ofs << "  \"bypass_processed\": " << (session.bypass_processed ? "true" : "false") << ",\n";
    ofs << "  \"show_ghost_takes\": " << (session.show_ghost_takes ? "true" : "false") << ",\n";
    ofs << "  \"selected_take_idx\": " << session.selected_take_idx << ",\n";
    ofs << "  \"next_take_id\": " << session.next_take_id << ",\n";
    ofs << "  \"sel_start_sample\": " << session.sel_start_sample << ",\n";
    ofs << "  \"sel_end_sample\": " << session.sel_end_sample << ",\n";
    ofs << "  \"comp_enabled\": " << (session.comp_enabled ? "true" : "false") << ",\n";
    ofs << "  \"comp_solo\": " << (session.comp_solo ? "true" : "false") << ",\n";
    ofs << "  \"backing_path\": \"" << json_escape(session.backing_path) << "\",\n";
    ofs << "  \"backing_gain_db\": " << session.backing_gain_db << ",\n";
    ofs << "  \"backing_muted\": " << (session.backing_muted ? "true" : "false") << ",\n";

    // Comp slices
    ofs << "  \"comp_slices\": [\n";
    for (size_t i = 0; i < session.comp_slices.size(); ++i) {
        const auto& cs = session.comp_slices[i];
        ofs << "    {\"start_sample\": " << cs.start_sample
            << ", \"end_sample\": " << cs.end_sample
            << ", \"take_idx\": " << cs.take_idx
            << ", \"score\": " << cs.score
            << ", \"user_manual\": " << (cs.user_manual ? "true" : "false")
            << "}" << (i + 1 < session.comp_slices.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    // Takes
    ofs << "  \"takes\": [\n";
    for (size_t i = 0; i < session.takes.size(); ++i) {
        const auto& t = session.takes[i];
        ofs << "    {\n";
        ofs << "      \"id\": " << t.id << ",\n";
        ofs << "      \"name\": \"" << json_escape(t.name) << "\",\n";
        ofs << "      \"source_wav_path\": \"" << json_escape(t.source_wav_path) << "\",\n";
        ofs << "      \"bw_track_id\": \"" << json_escape(t.bw_track_id) << "\",\n";
        ofs << "      \"bw_track_name\": \"" << json_escape(t.bw_track_name) << "\",\n";
        ofs << "      \"bw_clip_name\": \"" << json_escape(t.bw_clip_name) << "\",\n";
        ofs << "      \"bw_clip_start_beat\": " << t.bw_clip_start_beat << ",\n";
        ofs << "      \"bw_clip_length_beats\": " << t.bw_clip_length_beats << ",\n";
        ofs << "      \"parent_take_id\": " << t.parent_take_id << ",\n";
        ofs << "      \"color_r\": " << t.color_r << ", \"color_g\": " << t.color_g << ", \"color_b\": " << t.color_b << ",\n";
        ofs << "      \"track_mode\": " << static_cast<int>(t.track_mode) << ",\n";
        ofs << "      \"is_guide\": " << (t.is_guide ? "true" : "false") << ",\n";
        ofs << "      \"is_harmony_clone\": " << (t.is_harmony_clone ? "true" : "false") << ",\n";
        ofs << "      \"muted\": " << (t.muted ? "true" : "false") << ",\n";
        ofs << "      \"solo\": " << (t.solo ? "true" : "false") << ",\n";
        ofs << "      \"locked\": " << (t.locked ? "true" : "false") << ",\n";
        ofs << "      \"gain_db\": " << t.gain_db << ",\n";
        ofs << "      \"pan\": " << t.pan << ",\n";
        ofs << "      \"phase_lock_enabled\": " << (t.phase_lock_enabled ? "true" : "false") << ",\n";
        ofs << "      \"polarity_inverted\": " << (t.polarity_inverted ? "true" : "false") << ",\n";
        ofs << "      \"phase_shift_ms\": " << t.phase_shift_ms << ",\n";
        ofs << "      \"consonant_tightness\": " << t.consonant_tightness << ",\n";
        ofs << "      \"vowel_tightness\": " << t.vowel_tightness << ",\n";
        ofs << "      \"sibilant_duck_db\": " << t.sibilant_duck_db << ",\n";
        ofs << "      \"breath_gain_db\": " << t.breath_gain_db << ",\n";
        ofs << "      \"match_guide_tail\": " << (t.match_guide_tail ? "true" : "false") << ",\n";
        ofs << "      \"align_enabled\": " << (t.align_enabled ? "true" : "false") << ",\n";
        ofs << "      \"pitch_correct_pct\": " << t.pitch_correct_pct << ",\n";
        ofs << "      \"pitch_drift_pct\": " << t.pitch_drift_pct << ",\n";
        ofs << "      \"pitch_transition_pct\": " << t.pitch_transition_pct << ",\n";
        ofs << "      \"vibrato_scale_pct\": " << t.vibrato_scale_pct << ",\n";
        ofs << "      \"vib_add_depth_c\": " << t.vib_add_depth_c << ",\n";
        ofs << "      \"vib_add_rate_hz\": " << t.vib_add_rate_hz << ",\n";
        ofs << "      \"vib_add_delay_ms\": " << t.vib_add_delay_ms << ",\n";
        ofs << "      \"formant_shift_st\": " << t.formant_shift_st << ",\n";
        ofs << "      \"auto_formant_harmony\": " << (t.auto_formant_harmony ? "true" : "false") << ",\n";
        ofs << "      \"harmony_mode\": " << t.harmony_mode << ",\n";
        ofs << "      \"match_guide_pitch\": " << (t.match_guide_pitch ? "true" : "false") << ",\n";
        ofs << "      \"micro_detune_cents\": " << t.micro_detune_cents << ",\n";
        ofs << "      \"timeline_offset_samples\": " << t.timeline_offset_samples << ",\n";

        // Multi-clip origins
        ofs << "      \"bw_clips\": [";
        for (size_t c = 0; c < t.bw_clips.size(); ++c) {
            const auto& cl = t.bw_clips[c];
            if (c > 0) ofs << ", ";
            ofs << "{\"clip_name\": \"" << json_escape(cl.clip_name)
                << "\", \"start_beat\": " << cl.start_beat
                << ", \"length_beats\": " << cl.length_beats << "}";
        }
        ofs << "],\n";

        // Pitch blobs (full non-destructive edit state)
        ofs << "      \"blobs\": [\n";
        for (size_t b = 0; b < t.blobs.size(); ++b) {
            const auto& pb = t.blobs[b];
            ofs << "        {\"start_frame\": " << pb.start_frame
                << ", \"end_frame\": " << pb.end_frame
                << ", \"orig_midi\": " << pb.orig_midi
                << ", \"drift_cents\": " << pb.drift_cents
                << ", \"vib_rate_hz\": " << pb.vib_rate_hz
                << ", \"vib_depth_c\": " << pb.vib_depth_c
                << ", \"avg_rms_db\": " << pb.avg_rms_db
                << ", \"pitch_offset_st\": " << pb.pitch_offset_st
                << ", \"pitch_snap_pct\": " << pb.pitch_snap_pct
                << ", \"drift_smooth_pct\": " << pb.drift_smooth_pct
                << ", \"vibrato_scale_pct\": " << pb.vibrato_scale_pct
                << ", \"vib_add_depth_c\": " << pb.vib_add_depth_c
                << ", \"vib_add_rate_hz\": " << pb.vib_add_rate_hz
                << ", \"vib_add_delay_ms\": " << pb.vib_add_delay_ms
                << ", \"formant_shift_st\": " << pb.formant_shift_st
                << ", \"gain_db\": " << pb.gain_db
                << ", \"time_start_offset_ms\": " << pb.time_start_offset_ms
                << ", \"time_end_offset_ms\": " << pb.time_end_offset_ms
                << ", \"transition_pct\": " << pb.transition_pct
                << "}" << (b + 1 < t.blobs.size() ? "," : "") << "\n";
        }
        ofs << "      ],\n";

        // Polyphonic chord blobs
        ofs << "      \"chords\": [\n";
        for (size_t c = 0; c < t.chords.size(); ++c) {
            const auto& cb = t.chords[c];
            ofs << "        {\"start_frame\": " << cb.start_frame
                << ", \"end_frame\": " << cb.end_frame
                << ", \"root_pc\": " << cb.root_pc
                << ", \"quality\": " << cb.quality
                << ", \"confidence\": " << cb.confidence
                << ", \"avg_rms_db\": " << cb.avg_rms_db
                << ", \"strum_count\": " << cb.strum_count
                << ", \"pitch_shift_st\": " << cb.pitch_shift_st
                << ", \"gain_db\": " << cb.gain_db
                << ", \"notes\": [";
            for (size_t ni = 0; ni < cb.notes.size(); ++ni) {
                const auto& cn = cb.notes[ni];
                if (ni > 0) ofs << ", ";
                ofs << "{\"orig_midi\": " << cn.orig_midi
                    << ", \"energy\": " << cn.energy
                    << ", \"pitch_offset_st\": " << cn.pitch_offset_st
                    << ", \"gain_db\": " << cn.gain_db
                    << ", \"muted\": " << (cn.muted ? "true" : "false") << "}";
            }
            ofs << "]}" << (c + 1 < t.chords.size() ? "," : "") << "\n";
        }
        ofs << "      ],\n";

        // Warp pins (all pins, preserving manual user overrides!)
        ofs << "      \"warp_pins\": [\n";
        for (size_t p_i = 0; p_i < t.warp_pins.size(); ++p_i) {
            const auto& wp = t.warp_pins[p_i];
            ofs << "        {\"src_sample\": " << wp.src_sample
                << ", \"dst_sample\": " << wp.dst_sample
                << ", \"zone_kind\": " << static_cast<int>(wp.zone_kind)
                << ", \"user_manual\": " << (wp.user_manual ? "true" : "false")
                << "}" << (p_i + 1 < t.warp_pins.size() ? "," : "") << "\n";
        }
        ofs << "      ]\n";
        ofs << "    }" << (i + 1 < session.takes.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return ofs.good();
}

bool load_session_json(Session& session, const std::string& path, std::string* err) {
    std::ifstream ifs(path);
    if (!ifs) {
        if (err) *err = "Cannot open session file: " + path;
        return false;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string body = ss.str();

    JsonParser parser{body, 0};
    JsonVal root;
    if (!parser.parse_val(root) || root.type != JsonVal::Object) {
        if (err) *err = "Invalid JSON in session file: " + path;
        return false;
    }

    session.session_file = path;
    std::string title = root.str("title");
    if (!title.empty()) session.title = title;
    session.project_dir = root.str("project_dir");
    session.bpm = root.num("bpm", 128.0);
    session.timeline_start_beat = root.num("timeline_start_beat", 0.0);
    session.key_root_pc = static_cast<int32_t>(root.num("key_root_pc", 0));
    session.scale_kind = static_cast<int32_t>(root.num("scale_kind", SCALE_MINOR));
    session.return_mode = static_cast<ReturnMode>(static_cast<int>(root.num("return_mode", 0)));
    session.view_mode = static_cast<ViewMode>(static_cast<int>(root.num("view_mode", 0)));
    session.bypass_processed = root.boolean("bypass_processed", false);
    session.show_ghost_takes = root.boolean("show_ghost_takes", true);
    session.selected_take_idx = static_cast<int>(root.num("selected_take_idx", -1));
    session.next_take_id = static_cast<int>(root.num("next_take_id", 1));
    session.sel_start_sample = static_cast<int64_t>(root.num("sel_start_sample", 0));
    session.sel_end_sample = static_cast<int64_t>(root.num("sel_end_sample", 0));
    session.comp_enabled = root.boolean("comp_enabled", false);
    session.comp_solo = root.boolean("comp_solo", false);
    session.backing_path = root.str("backing_path");
    session.backing_gain_db = static_cast<float>(root.num("backing_gain_db", -6.0));
    session.backing_muted = root.boolean("backing_muted", false);
    session.backing_audio.clear();
    if (!session.backing_path.empty()) {
        std::vector<float> bg;
        if (load_audio_file_mono_48k(session.backing_path, bg)) {
            session.backing_audio = std::move(bg);
        }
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

    session.takes.clear();
    if (const JsonVal* takes_arr = root.get("takes"); takes_arr && takes_arr->type == JsonVal::Array) {
        for (const auto& item : takes_arr->arr) {
            if (item.type != JsonVal::Object) continue;
            Take tk;
            tk.id = static_cast<int>(item.num("id", session.next_take_id++));
            tk.name = item.str("name");
            tk.source_wav_path = item.str("source_wav_path");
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

            // Load audio & analyze if source WAV is reachable, preserving saved breath/tail settings
            float saved_breath = tk.breath_gain_db;
            bool saved_tail = tk.match_guide_tail;
            if (!tk.source_wav_path.empty() && load_audio_file_mono_48k(tk.source_wav_path, tk.raw_audio)) {
                analyze_take(tk, session.key_root_pc, session.scale_kind);
                tk.breath_gain_db = saved_breath;
                tk.match_guide_tail = saved_tail;
            }

            // Restore saved PitchBlobs (overrides auto-detected blobs so manual pitch/split/merge/gain edits survive 100%!)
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

            // Restore saved WarpPins (especially manual overrides!)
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

    if (session.comp_enabled && !session.comp_slices.empty()) {
        render_master_comp(session);
    }
    return !session.takes.empty() || !session.backing_path.empty();
}

} // namespace nova_align
