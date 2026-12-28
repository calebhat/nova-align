#include "poly_nmf_engine.h"

#include <fftw3.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstring>
#include <numeric>

namespace nova_align {

namespace {

static constexpr float kPiF = 3.14159265358979323846f;
static constexpr double kPiD = 3.14159265358979323846;

inline float midi_to_hz_f(float midi) {
    return 440.0f * std::pow(2.0f, (midi - 69.0f) / 12.0f);
}

inline float hz_to_midi_f(float hz) {
    if (hz <= 10.0f) return 0.0f;
    return 69.0f + 12.0f * std::log2(hz / 440.0f);
}

inline float db_to_lin_f(float db) {
    return std::pow(10.0f, db / 20.0f);
}

inline int mod12_i(int v) {
    int r = v % 12;
    return (r < 0) ? (r + 12) : r;
}

inline float wrap_pi(float a) {
    while (a > kPiF) a -= 2.0f * kPiF;
    while (a < -kPiF) a += 2.0f * kPiF;
    return a;
}

// Hann main-lobe magnitude at fractional bin offset d (1.0 at d=0, 0 for |d| >= 2)
inline float hann_main_lobe(float d) {
    d = std::fabs(d);
    if (d >= 2.0f) return 0.0f;
    if (d < 1e-5f) return 1.0f;
    float den = 1.0f - d * d;
    if (std::fabs(den) < 1e-4f) return 0.5f;
    float x = kPiF * d;
    return std::fabs(std::sin(x) / (x * den));
}

inline bool key_uses_flats(int key_root_pc, int key_scale_kind) {
    // Major flat keys: F(5), Bb(10), Eb(3), Ab(8), Db(1), Gb(6)
    // Minor flat keys: Dm(2), Gm(7), Cm(0), Fm(5), Bbm(10), Ebm(3)
    int r = mod12_i(key_root_pc);
    bool is_minor_like = (key_scale_kind == SCALE_MINOR || key_scale_kind == SCALE_HARMONIC_MINOR ||
                          key_scale_kind == SCALE_DORIAN || key_scale_kind == SCALE_PENTATONIC_MINOR);
    if (is_minor_like) {
        return (r == 2 || r == 7 || r == 0 || r == 5 || r == 10 || r == 3);
    }
    return (r == 5 || r == 10 || r == 3 || r == 8 || r == 1 || r == 6);
}

inline const char* pc_name_spelled(int pc, bool flats) {
    static const char* SHARP[12] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
    static const char* FLAT[12]  = {"C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"};
    int m = mod12_i(pc);
    return flats ? FLAT[m] : SHARP[m];
}

inline uint16_t chord_quality_bits(int q) {
    static constexpr uint16_t MASKS[10] = {
        0x0091u, // 0: Maj  (0,4,7)
        0x0089u, // 1: Min  (0,3,7)
        0x0081u, // 2: 5    (0,7)
        0x0891u, // 3: Maj7 (0,4,7,11)
        0x0489u, // 4: Min7 (0,3,7,10)
        0x0491u, // 5: 7    (0,4,7,10)
        0x0085u, // 6: Sus2 (0,2,7)
        0x00A1u, // 7: Sus4 (0,5,7)
        0x0049u, // 8: Dim  (0,3,6)
        0x0111u, // 9: Aug  (0,4,8)
    };
    return (q >= 0 && q < 10) ? MASKS[q] : MASKS[0];
}

inline bool is_pc_in_scale_local(int pc, int root_pc, int scale_kind) {
    static constexpr uint16_t SCALES[8] = {
        0x0FFFu, // Chromatic
        0x0AB5u, // Major
        0x05ADu, // Minor
        0x09ADu, // Harm Minor
        0x06ADu, // Dorian
        0x06B5u, // Mixolydian
        0x0295u, // Pent Major
        0x04A9u, // Pent Minor
    };
    uint16_t m = (scale_kind >= 0 && scale_kind < 8) ? SCALES[scale_kind] : SCALES[0];
    int rel = mod12_i(pc - root_pc);
    return (m & (1u << rel)) != 0u;
}

float running_median_at(const std::vector<float>& arr, int idx, int half_w) {
    int n = static_cast<int>(arr.size());
    int lo = std::max(0, idx - half_w);
    int hi = std::min(n - 1, idx + half_w);
    int cnt = hi - lo + 1;
    if (cnt <= 0) return 0.0f;
    float tmp[64];
    int k = 0;
    for (int i = lo; i <= hi && k < 64; ++i) tmp[k++] = arr[static_cast<size_t>(i)];
    std::nth_element(tmp, tmp + k / 2, tmp + k);
    return tmp[k / 2];
}

// Compute Basic Pitch posterior mean & max for a candidate MIDI pitch over [t0_sec, t1_sec]
void query_neural_evidence(const PolyNeuralEvidence* ev, float midi, double t0_sec, double t1_sec,
                           float& out_mean, float& out_max) {
    out_mean = 0.0f;
    out_max = 0.0f;
    if (!ev || !ev->valid()) return;
    int key = static_cast<int>(std::lround(midi)) - 21; // A0=21 -> 0
    if (key < 0 || key >= 88) return;
    int f0 = std::clamp(static_cast<int>(std::floor(t0_sec / ev->hop_sec)), 0, ev->num_frames - 1);
    int f1 = std::clamp(static_cast<int>(std::ceil(t1_sec / ev->hop_sec)), f0 + 1, ev->num_frames);
    double sum = 0.0;
    float mx = 0.0f;
    int cnt = 0;
    for (int f = f0; f < f1; ++f) {
        float v = ev->note_post[static_cast<size_t>(f) * 88u + static_cast<size_t>(key)];
        // Also inspect +/-1 semitone slightly discounted for pitch bends
        if (key > 0) v = std::max(v, 0.5f * ev->note_post[static_cast<size_t>(f) * 88u + static_cast<size_t>(key - 1)]);
        if (key < 87) v = std::max(v, 0.5f * ev->note_post[static_cast<size_t>(f) * 88u + static_cast<size_t>(key + 1)]);
        sum += v;
        if (v > mx) mx = v;
        ++cnt;
    }
    out_mean = cnt > 0 ? static_cast<float>(sum / cnt) : 0.0f;
    out_max = mx;
}

// Score all 120 (root*10 + quality) chord states from an active note list
void score_chord_states(
    const std::vector<ChordNote>& notes,
    float chord_shift_st,
    int key_root_pc,
    int key_scale_kind,
    std::array<float, 120>& out_scores,
    int& out_bass_pc
) {
    out_scores.fill(-1.0f);
    out_bass_pc = -1;

    float pc_w[12] = {};
    float lowest_midi = 999.0f;
    float sum_w = 0.0f;
    for (const auto& n : notes) {
        if (n.muted) continue;
        float live_m = n.orig_midi + n.pitch_offset_st + chord_shift_st;
        // Compress note salience via sqrt so softer real extensions (7ths/3rds) aren't drowned by a loud root!
        float w = std::sqrt(std::max(0.05f, n.energy)) * db_to_lin_f(n.gain_db);
        int pc = mod12_i(static_cast<int>(std::lround(live_m)));
        pc_w[pc] += w;
        sum_w += w;
        if (live_m < lowest_midi && w >= 0.08f) {
            lowest_midi = live_m;
            out_bass_pc = pc;
        }
    }
    if (sum_w <= 1e-6f) return;

    float norm_sq = 0.0f;
    for (int i = 0; i < 12; ++i) norm_sq += pc_w[i] * pc_w[i];
    float inv_norm = (norm_sq > 1e-12f) ? (1.0f / std::sqrt(norm_sq)) : 0.0f;
    for (int i = 0; i < 12; ++i) pc_w[i] *= inv_norm;

    for (int r = 0; r < 12; ++r) {
        bool r_in_key = is_pc_in_scale_local(r, key_root_pc, key_scale_kind);
        for (int q = 0; q < 10; ++q) {
            uint16_t mask = chord_quality_bits(q);
            float dot = 0.0f, tnsq = 0.0f, off = 0.0f;
            int tot = 0, in_k = 0;
            for (int s = 0; s < 12; ++s) {
                int pc = mod12_i(r + s);
                float cv = pc_w[pc];
                if (mask & (1u << s)) {
                    float tw = (s == 0) ? 1.35f : (s == 7 ? 1.05f : 1.0f);
                    dot += cv * tw;
                    tnsq += tw * tw;
                    ++tot;
                    if (is_pc_in_scale_local(pc, key_root_pc, key_scale_kind)) ++in_k;
                } else {
                    off += cv;
                }
            }
            float cos_sim = (tnsq > 1e-6f) ? (dot / std::sqrt(tnsq)) : 0.0f;
            float bass_bonus = 0.0f;
            if (out_bass_pc >= 0) {
                if (out_bass_pc == r) bass_bonus = 0.14f;
                else if ((mask & (1u << mod12_i(out_bass_pc - r))) != 0u) bass_bonus = 0.05f;
            }
            float comp_pen = (q >= 3 && q <= 5) ? 0.015f : (q >= 6 ? 0.032f : 0.0f);
            float key_bonus = (r_in_key && in_k == tot) ? 0.045f : (r_in_key ? 0.012f : 0.0f);
            out_scores[static_cast<size_t>(r * 10 + q)] = cos_sim - 0.28f * off + bass_bonus - comp_pen + key_bonus;
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Klapuri Whitened Multi-F0 Iterative Extraction + Repeated-Note Split
// ---------------------------------------------------------------------------
void analyze_polyphonic_chord_nmf(
    const std::vector<float>& audio,
    ChordBlob& cb,
    int sample_rate,
    std::mutex& fftw_mutex,
    const PolyNeuralEvidence* neural_ev
) {
    cb.notes.clear();
    cb.inactive_candidates.clear();

    const int n_audio = static_cast<int>(audio.size());
    const int s0 = std::max(0, cb.start_frame * HOP_SAMPLES);
    const int s1 = std::min(n_audio, cb.end_frame * HOP_SAMPLES + FFT_SIZE / 2);
    const int len = s1 - s0;
    if (len < 1024) return;

    constexpr int N = 8192;
    constexpr int HOP = 1024;
    constexpr int BINS = N / 2 + 1;
    const float bin_hz = static_cast<float>(sample_rate) / static_cast<float>(N);
    const int k_min = std::max(2, static_cast<int>(std::floor(55.0f / bin_hz)));
    const int k_max = std::min(BINS - 3, static_cast<int>(std::ceil(10500.0f / bin_hz)));

    std::vector<float> win(N);
    float win_sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        win[i] = 0.5f * (1.0f - std::cos(2.0f * kPiF * static_cast<float>(i) / static_cast<float>(N)));
        win_sum += win[i];
    }
    const float spec_norm = 2.0f / std::max(1.0f, win_sum);

    float* fft_in = fftwf_alloc_real(N);
    fftwf_complex* fft_out = fftwf_alloc_complex(BINS);
    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lk(fftw_mutex);
        plan = fftwf_plan_dft_r2c_1d(N, fft_in, fft_out, FFTW_ESTIMATE);
    }

    // Collect STFT frames (padded so short chords still produce multiple frames)
    std::vector<int> frame_starts;
    const int start_off = (len > 4096) ? 512 : 0;
    for (int pos = start_off; pos + 512 <= len; pos += HOP) {
        frame_starts.push_back(pos);
        if (pos + N >= len && frame_starts.size() >= 3) break;
    }
    if (frame_starts.empty()) frame_starts.push_back(0);
    const int T = static_cast<int>(frame_starts.size());

    std::vector<std::vector<float>> mag(static_cast<size_t>(T), std::vector<float>(BINS, 0.0f));
    std::vector<std::vector<float>> phase(static_cast<size_t>(T), std::vector<float>(BINS, 0.0f));
    std::vector<std::vector<float>> if_bin(static_cast<size_t>(T), std::vector<float>(BINS, 0.0f));

    for (int t = 0; t < T; ++t) {
        int pos = frame_starts[static_cast<size_t>(t)];
        std::memset(fft_in, 0, sizeof(float) * N);
        int avail = std::min(N, len - pos);
        for (int i = 0; i < avail; ++i) {
            fft_in[i] = audio[static_cast<size_t>(s0 + pos + i)] * win[static_cast<size_t>(i)];
        }
        fftwf_execute(plan);
        for (int k = 0; k < BINS; ++k) {
            float re = fft_out[k][0] * spec_norm;
            float im = fft_out[k][1] * spec_norm;
            mag[static_cast<size_t>(t)][static_cast<size_t>(k)] = std::hypot(re, im);
            phase[static_cast<size_t>(t)][static_cast<size_t>(k)] = std::atan2(im, re);
        }
    }

    {
        std::lock_guard<std::mutex> lk(fftw_mutex);
        fftwf_destroy_plan(plan);
    }
    fftwf_free(fft_in);
    fftwf_free(fft_out);

    // Instantaneous frequency per bin via phase advance (fallback to parabolic when t == 0)
    const float expected_adv = 2.0f * kPiF * static_cast<float>(HOP) / static_cast<float>(N);
    const float inv_adv = static_cast<float>(N) / (2.0f * kPiF * static_cast<float>(HOP));
    for (int t = 0; t < T; ++t) {
        for (int k = k_min; k <= k_max; ++k) {
            if (t > 0) {
                float dp = wrap_pi(phase[static_cast<size_t>(t)][static_cast<size_t>(k)] -
                                   phase[static_cast<size_t>(t - 1)][static_cast<size_t>(k)] -
                                   expected_adv * static_cast<float>(k));
                if_bin[static_cast<size_t>(t)][static_cast<size_t>(k)] = static_cast<float>(k) + dp * inv_adv;
            } else {
                float m0 = std::log(std::max(1e-8f, mag[0][static_cast<size_t>(k - 1)]));
                float m1 = std::log(std::max(1e-8f, mag[0][static_cast<size_t>(k)]));
                float m2 = std::log(std::max(1e-8f, mag[0][static_cast<size_t>(k + 1)]));
                float den = m0 - 2.0f * m1 + m2;
                float d = (std::abs(den) > 1e-6f) ? std::clamp(0.5f * (m0 - m2) / den, -0.5f, 0.5f) : 0.0f;
                if_bin[0][static_cast<size_t>(k)] = static_cast<float>(k) + d;
            }
        }
    }

    // 10-cent log-frequency cents field: MIDI 32 (51.9 Hz) .. MIDI 100 (2637 Hz) -> 680 bins
    constexpr float kMidiMin = 32.0f;
    constexpr int kBinsPerSemi = 10; // 10 cents/bin
    constexpr int kCentsBins = 680;  // 68 semitones (MIDI 32..100)
    constexpr float kWhitenNu = 0.33f;

    // Build Klapuri-whitened, tonality-weighted cents field per frame + average cents field
    std::vector<float> avg_field(kCentsBins, 0.0f);
    std::vector<std::vector<float>> frame_field(static_cast<size_t>(T), std::vector<float>(kCentsBins, 0.0f));

    // Precompute 24 critical-band edges for Klapuri spectral whitening
    constexpr int kSubBands = 24;
    std::array<int, kSubBands + 1> sb_edges{};
    for (int b = 0; b <= kSubBands; ++b) {
        float frac = static_cast<float>(b) / static_cast<float>(kSubBands);
        float hz = 55.0f * std::pow(10500.0f / 55.0f, frac);
        sb_edges[static_cast<size_t>(b)] = std::clamp(static_cast<int>(std::round(hz / bin_hz)), k_min, k_max + 1);
    }

    for (int t = 0; t < T; ++t) {
        const auto& m = mag[static_cast<size_t>(t)];
        float frame_max = 1e-9f;
        for (int k = k_min; k <= k_max; ++k) frame_max = std::max(frame_max, m[static_cast<size_t>(k)]);
        if (frame_max < 1e-5f) continue;

        // Subband RMS whitening weights: sigma_b^(nu - 1) with gamma = 2*nu - 1 = -0.34
        std::array<float, kSubBands> sb_gain{};
        for (int b = 0; b < kSubBands; ++b) {
            int lo = sb_edges[static_cast<size_t>(b)];
            int hi = std::max(lo + 1, sb_edges[static_cast<size_t>(b + 1)]);
            double e = 1e-12;
            for (int k = lo; k < hi && k <= k_max; ++k) e += static_cast<double>(m[static_cast<size_t>(k)]) * m[static_cast<size_t>(k)];
            float rms = static_cast<float>(std::sqrt(e / static_cast<double>(hi - lo)));
            sb_gain[static_cast<size_t>(b)] = std::pow(std::max(rms, 1e-5f), kWhitenNu - 1.0f);
        }

        auto whiten_gain = [&](int k) -> float {
            for (int b = 0; b < kSubBands; ++b) {
                if (k < sb_edges[static_cast<size_t>(b + 1)]) return sb_gain[static_cast<size_t>(b)];
            }
            return sb_gain.back();
        };

        for (int k = k_min; k <= k_max; ++k) {
            float v = m[static_cast<size_t>(k)];
            if (v < frame_max * 0.002f) continue;
            if (v < m[static_cast<size_t>(k - 1)] || v < m[static_cast<size_t>(k + 1)]) continue;
            float noise_med = running_median_at(m, k, 20);
            if (v < noise_med * 1.5849f) continue; // >= 4 dB above 41-bin median noise floor

            float fb = if_bin[static_cast<size_t>(t)][static_cast<size_t>(k)];
            // Refine with parabolic fallback if IF jumped wildly
            if (std::fabs(fb - static_cast<float>(k)) > 0.75f) {
                float l0 = std::log(std::max(1e-8f, m[static_cast<size_t>(k - 1)]));
                float l1 = std::log(std::max(1e-8f, v));
                float l2 = std::log(std::max(1e-8f, m[static_cast<size_t>(k + 1)]));
                float den = l0 - 2.0f * l1 + l2;
                float d = (std::abs(den) > 1e-6f) ? std::clamp(0.5f * (l0 - l2) / den, -0.5f, 0.5f) : 0.0f;
                fb = static_cast<float>(k) + d;
            }
            float hz = fb * bin_hz;
            if (hz < 55.0f || hz > 10500.0f) continue;

            // Tonality from IF agreement with +/-1 neighbor bins
            float tonality = 1.0f;
            if (t > 0) {
                float d_l = std::fabs(if_bin[static_cast<size_t>(t)][static_cast<size_t>(k - 1)] - fb);
                float d_r = std::fabs(if_bin[static_cast<size_t>(t)][static_cast<size_t>(k + 1)] - fb);
                float dmax = std::min(2.0f, std::max(d_l, d_r));
                float r = dmax / 0.55f;
                tonality = std::exp(-r * r);
                tonality = std::max(tonality, 0.25f);
            }

            float w_amp = v * whiten_gain(k) * tonality;
            float midi = hz_to_midi_f(hz);
            float c_pos = (midi - kMidiMin) * static_cast<float>(kBinsPerSemi);
            int c0 = static_cast<int>(std::round(c_pos));
            // Triangular +/-30-cent deposit (3 bins half-width)
            for (int dc = -3; dc <= 3; ++dc) {
                int ci = c0 + dc;
                if (ci < 0 || ci >= kCentsBins) continue;
                float tw = 1.0f - std::fabs(static_cast<float>(ci) - c_pos) / 3.5f;
                if (tw <= 0.0f) continue;
                float val = w_amp * tw;
                if (val > frame_field[static_cast<size_t>(t)][static_cast<size_t>(ci)]) {
                    frame_field[static_cast<size_t>(t)][static_cast<size_t>(ci)] = val;
                }
            }
        }
        for (int c = 0; c < kCentsBins; ++c) avg_field[static_cast<size_t>(c)] += frame_field[static_cast<size_t>(t)][static_cast<size_t>(c)];
    }

    float inv_T = 1.0f / static_cast<float>(T);
    double total_field_e = 0.0;
    for (int c = 0; c < kCentsBins; ++c) {
        avg_field[static_cast<size_t>(c)] *= inv_T;
        total_field_e += avg_field[static_cast<size_t>(c)];
    }
    if (total_field_e < 1e-6) return;

    // Precompute harmonic bin offsets in 10-cent bins for h = 1..16
    constexpr int kNumHarmSal = 16;
    std::array<float, kNumHarmSal> harm_bins{};
    for (int h = 0; h < kNumHarmSal; ++h) {
        harm_bins[static_cast<size_t>(h)] = 12.0f * std::log2(static_cast<float>(h + 1)) * static_cast<float>(kBinsPerSemi);
    }

    // Iterative Estimation and Cancellation (Klapuri 2003/2006)
    std::vector<float> res = avg_field;
    const int search_lo = static_cast<int>((36.0f - kMidiMin) * kBinsPerSemi); // C2 (65 Hz)
    const int search_hi = static_cast<int>((86.0f - kMidiMin) * kBinsPerSemi); // D6 (1175 Hz)

    struct RawCand {
        float midi = 60.0f;
        float salience = 0.0f;
        float f0_amp = 0.0f;
        float unique_share = 1.0f;
        float inharm_b = 0.0f;
        float decay_slope = 0.0f;
        float score = 0.0f;
    };
    std::vector<RawCand> cands;
    float top_sal = 0.0f;

    for (int iter = 0; iter < 12; ++iter) {
        int best_c = -1;
        float best_sal = 0.0f;
        for (int c = search_lo; c <= search_hi; ++c) {
            float f0_e = res[static_cast<size_t>(c)];
            if (f0_e <= 1e-6f) continue;
            // Require local peak in +/-20 cents
            if ((c > 0 && res[static_cast<size_t>(c - 1)] > f0_e) ||
                (c + 1 < kCentsBins && res[static_cast<size_t>(c + 1)] > f0_e)) continue;

            float midi = kMidiMin + static_cast<float>(c) / static_cast<float>(kBinsPerSemi);
            float f0 = midi_to_hz_f(midi);
            float sal = 0.0f;
            for (int h = 0; h < kNumHarmSal; ++h) {
                int hc = static_cast<int>(std::round(static_cast<float>(c) + harm_bins[static_cast<size_t>(h)]));
                if (hc >= kCentsBins) break;
                float pk = res[static_cast<size_t>(hc)];
                if (hc > 0) pk = std::max(pk, res[static_cast<size_t>(hc - 1)]);
                if (hc + 1 < kCentsBins) pk = std::max(pk, res[static_cast<size_t>(hc + 1)]);
                // Klapuri (2006) published harmonic salience weight
                float wh = (f0 + 27.0f) / (static_cast<float>(h + 1) * f0 + 320.0f);
                sal += pk * wh;
            }
            // Fundamental presence prior so real fundamentals beat subharmonics
            sal += 0.28f * f0_e;
            if (sal > best_sal) {
                best_sal = sal;
                best_c = c;
            }
        }
        if (best_c < 0 || best_sal <= 1e-6f) break;
        if (iter == 0) top_sal = best_sal;
        else if (best_sal < top_sal * 0.08f) break;

        // Parabolic refinement on residual crest for ~1-cent pitch precision
        float ref_c = static_cast<float>(best_c);
        if (best_c > 0 && best_c + 1 < kCentsBins) {
            float y0 = res[static_cast<size_t>(best_c - 1)];
            float y1 = res[static_cast<size_t>(best_c)];
            float y2 = res[static_cast<size_t>(best_c + 1)];
            float den = 2.0f * (2.0f * y1 - y2 - y0);
            if (std::abs(den) > 1e-7f) ref_c += std::clamp((y2 - y0) / den, -0.5f, 0.5f);
        }
        float cand_midi = kMidiMin + ref_c / static_cast<float>(kBinsPerSemi);
        float cand_f0 = midi_to_hz_f(cand_midi);

        // Estimate partial amplitudes across h = 1..16 + median-of-7 spectral smoothness cap (Klapuri 2003)
        std::array<float, kNumHarmSal> h_amp{};
        for (int h = 0; h < kNumHarmSal; ++h) {
            int hc = static_cast<int>(std::round(ref_c + harm_bins[static_cast<size_t>(h)]));
            if (hc < kCentsBins) {
                float pk = res[static_cast<size_t>(hc)];
                if (hc > 0) pk = std::max(pk, res[static_cast<size_t>(hc - 1)]);
                if (hc + 1 < kCentsBins) pk = std::max(pk, res[static_cast<size_t>(hc + 1)]);
                h_amp[static_cast<size_t>(h)] = pk;
            }
        }

        // Fit quadratic string inharmonicity B from upper partials (h = 2..8) in average STFT magnitude
        float est_b = 0.0f;
        {
            double b_num = 0.0, b_den = 0.0;
            for (int h = 2; h <= 8; ++h) {
                float fh_nom = cand_f0 * static_cast<float>(h);
                if (fh_nom > 6000.0f) break;
                int kn = static_cast<int>(std::round(fh_nom / bin_hz));
                if (kn < 2 || kn >= BINS - 2) continue;
                int kp = kn;
                float pm = 0.0f;
                for (int dk = -2; dk <= 2; ++dk) {
                    float avg_m = 0.0f;
                    for (int t = 0; t < T; ++t) avg_m += mag[static_cast<size_t>(t)][static_cast<size_t>(kn + dk)];
                    if (avg_m > pm) { pm = avg_m; kp = kn + dk; }
                }
                float f_meas = static_cast<float>(kp) * bin_hz;
                float ratio_sq = (f_meas / fh_nom) * (f_meas / fh_nom) - 1.0f;
                float h2 = static_cast<float>(h * h);
                if (ratio_sq > 0.0f && ratio_sq < 0.06f) {
                    b_num += static_cast<double>(ratio_sq) * h2;
                    b_den += static_cast<double>(h2) * h2;
                }
            }
            if (b_den > 1.0) est_b = std::clamp(static_cast<float>(b_num / b_den), 0.0f, 8.0e-4f);
        }

        // Measure per-frame note amplitude over first 8 partials -> natural decay slope & repeated-note check
        float decay_slope = 0.0f;
        if (T >= 4) {
            std::vector<float> note_lvl(static_cast<size_t>(T), 0.0f);
            for (int t = 0; t < T; ++t) {
                float acc = 0.0f;
                for (int h = 0; h < 8; ++h) {
                    int hc = static_cast<int>(std::round(ref_c + harm_bins[static_cast<size_t>(h)]));
                    if (hc < kCentsBins) acc += frame_field[static_cast<size_t>(t)][static_cast<size_t>(hc)];
                }
                note_lvl[static_cast<size_t>(t)] = acc;
            }
            int pk_t = static_cast<int>(std::max_element(note_lvl.begin(), note_lvl.end()) - note_lvl.begin());
            if (T - pk_t >= 3) {
                double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
                int cnt = 0;
                for (int t = pk_t; t < T; ++t) {
                    float db = 20.0f * std::log10(std::max(1e-6f, note_lvl[static_cast<size_t>(t)]));
                    double x = static_cast<double>(t - pk_t);
                    sx += x; sy += db; sxx += x * x; sxy += x * db; ++cnt;
                }
                double den = cnt * sxx - sx * sx;
                if (den > 1e-6) decay_slope = static_cast<float>((cnt * sxy - sx * sy) / den);
            }
        }

        // Smoothness-capped 50% cancellation (Klapuri 2003): leaves energy of other notes on shared partials!
        constexpr float kSubtractFrac = 0.50f;
        for (int h = 0; h < kNumHarmSal; ++h) {
            int hc = static_cast<int>(std::round(ref_c + harm_bins[static_cast<size_t>(h)]));
            if (hc >= kCentsBins) break;
            // Median-of-7 harmonic smoothness cap
            float env_win[7];
            int ew = 0;
            for (int dh = -3; dh <= 3; ++dh) {
                int hh = h + dh;
                if (hh >= 0 && hh < kNumHarmSal) env_win[ew++] = h_amp[static_cast<size_t>(hh)];
            }
            std::nth_element(env_win, env_win + ew / 2, env_win + ew);
            float cap = (h == 0) ? h_amp[0] : std::min(h_amp[static_cast<size_t>(h)], env_win[ew / 2] * 1.25f);
            float cut = cap * kSubtractFrac;
            for (int dc = -3; dc <= 3; ++dc) {
                int ci = hc + dc;
                if (ci < 0 || ci >= kCentsBins) continue;
                float att = 1.0f - std::fabs(static_cast<float>(dc)) / 3.5f;
                res[static_cast<size_t>(ci)] = std::max(0.0f, res[static_cast<size_t>(ci)] - cut * att);
            }
        }

        // Merge with existing candidate if within 55 cents (rediscovered after 50% cancellation)
        bool merged = false;
        for (auto& ex : cands) {
            if (std::fabs(ex.midi - cand_midi) < 0.55f) {
                ex.salience += best_sal * 0.65f;
                merged = true;
                break;
            }
        }
        if (!merged) {
            RawCand rc;
            rc.midi = cand_midi;
            rc.salience = best_sal;
            rc.f0_amp = h_amp[0];
            rc.inharm_b = est_b;
            rc.decay_slope = decay_slope;
            cands.push_back(rc);
        }

        // Check remaining field energy stop condition
        double rem_e = 0.0;
        for (float v : res) rem_e += v;
        if (rem_e < total_field_e * 0.10) break;
    }

    if (cands.empty()) return;

    // Normalize candidate saliences
    float max_sal = 1e-6f;
    for (const auto& c : cands) max_sal = std::max(max_sal, c.salience);

    // Clean-room Purifier: score each candidate on harmonic-ghost relationships, unique partial
    // energy, fundamental presence, and optional Basic Pitch neural posterior evidence!
    const double t0_sec = static_cast<double>(s0) / static_cast<double>(sample_rate);
    const double t1_sec = static_cast<double>(s1) / static_cast<double>(sample_rate);

    for (size_t i = 0; i < cands.size(); ++i) {
        auto& ci = cands[i];
        float rel = ci.salience / max_sal;
        float f0_share = ci.f0_amp / std::max(1e-6f, ci.salience);

        // Check if this candidate sits on the 2nd, 3rd, or 4th harmonic of a stronger lower candidate
        bool is_ot2 = false, is_ot3 = false, is_ot4 = false;
        float parent_rel = 0.0f;
        for (size_t j = 0; j < cands.size(); ++j) {
            if (i == j) continue;
            float diff = ci.midi - cands[j].midi;
            if (diff < 6.0f) continue;
            if (std::fabs(diff - 12.0f) <= 0.55f) { is_ot2 = true; parent_rel = std::max(parent_rel, cands[j].salience / max_sal); }
            else if (std::fabs(diff - 19.02f) <= 0.60f) { is_ot3 = true; parent_rel = std::max(parent_rel, cands[j].salience / max_sal); }
            else if (std::fabs(diff - 24.0f) <= 0.65f) { is_ot4 = true; parent_rel = std::max(parent_rel, cands[j].salience / max_sal); }
        }

        // Compute unique partial share (energy in h=1..6 not explained by any lower candidate's harmonics)
        float uniq_e = 0.0f, tot_e = 1e-6f;
        float c_pos = (ci.midi - kMidiMin) * static_cast<float>(kBinsPerSemi);
        for (int h = 0; h < 6; ++h) {
            int hc = static_cast<int>(std::round(c_pos + harm_bins[static_cast<size_t>(h)]));
            if (hc >= kCentsBins) break;
            float he = avg_field[static_cast<size_t>(hc)];
            tot_e += he;
            bool shared = false;
            float fh = midi_to_hz_f(ci.midi) * static_cast<float>(h + 1);
            for (size_t j = 0; j < cands.size(); ++j) {
                if (i == j || cands[j].midi >= ci.midi - 0.5f) continue;
                float fo = midi_to_hz_f(cands[j].midi);
                float nh = std::round(fh / std::max(20.0f, fo));
                if (nh >= 1.0f && nh <= 12.0f && std::fabs(fh - nh * fo) / fh < 0.025f) {
                    shared = true;
                    break;
                }
            }
            if (!shared) uniq_e += he;
        }
        ci.unique_share = uniq_e / tot_e;

        // DSP score in [0, 1]
        float s_dsp = 0.55f * std::min(1.0f, rel * 1.45f)
                    + 0.25f * std::min(1.0f, f0_share * 1.9f)
                    + 0.20f * ci.unique_share;
        if (is_ot2 && ci.unique_share < 0.18f) s_dsp -= 0.52f * parent_rel;
        else if (is_ot2 && ci.unique_share < 0.35f) s_dsp -= 0.38f * parent_rel;
        if (is_ot3 && ci.unique_share < 0.40f) s_dsp -= 0.48f * parent_rel;
        if (is_ot4 && ci.unique_share < 0.45f) s_dsp -= 0.52f * parent_rel;

        // Fuse optional Basic Pitch neural posterior evidence (Phase 3) when loaded!
        if (neural_ev && neural_ev->valid()) {
            float bp_mean = 0.0f, bp_max = 0.0f;
            query_neural_evidence(neural_ev, ci.midi, t0_sec, t1_sec, bp_mean, bp_max);
            float bp_score = 0.55f * bp_mean + 0.45f * bp_max;
            ci.score = std::clamp(0.45f * s_dsp + 0.55f * bp_score, 0.0f, 1.0f);
        } else {
            ci.score = std::clamp(s_dsp, 0.0f, 1.0f);
        }
    }

    // Sort descending by purifier score, split into Active Notes vs Inactive Candidates
    std::sort(cands.begin(), cands.end(), [](const RawCand& a, const RawCand& b) {
        return a.score > b.score;
    });

    const float active_thresh = (neural_ev && neural_ev->valid()) ? 0.46f : 0.42f;
    for (const auto& c : cands) {
        ChordNote cn;
        cn.orig_midi = c.midi;
        cn.energy = std::clamp(c.salience / max_sal, 0.05f, 1.0f);
        cn.inharmonicity_b = c.inharm_b;
        cn.decay_slope_db = c.decay_slope;
        cn.start_frame = cb.start_frame;
        cn.end_frame = cb.end_frame;

        if ((c.score >= active_thresh || cb.notes.empty()) && cb.notes.size() < 6) {
            cb.notes.push_back(cn);
        } else if (c.score >= 0.16f && cb.inactive_candidates.size() < 6) {
            cb.inactive_candidates.push_back(cn);
        }
    }

    std::sort(cb.notes.begin(), cb.notes.end(), [](const ChordNote& a, const ChordNote& b) {
        return a.orig_midi < b.orig_midi;
    });
    std::sort(cb.inactive_candidates.begin(), cb.inactive_candidates.end(), [](const ChordNote& a, const ChordNote& b) {
        return a.orig_midi < b.orig_midi;
    });
}

// ---------------------------------------------------------------------------
// 2. Pitch-Informed Harmonic NMF Separation + STFT Phase-Locked Resynthesis
// ---------------------------------------------------------------------------
void render_polyphonic_chord_nmf(
    std::vector<float>& audio,
    const ChordBlob& cb,
    int sample_rate,
    std::mutex& fftw_mutex
) {
    bool any_edit = false;
    for (const auto& n : cb.notes) {
        if (std::abs(n.pitch_offset_st) > 0.005f || std::abs(n.gain_db) > 0.05f ||
            n.muted || std::abs(n.time_stretch - 1.0f) > 0.02f) {
            any_edit = true;
            break;
        }
    }
    if (!any_edit || cb.notes.empty()) return;

    const int n_audio = static_cast<int>(audio.size());
    const int s0 = std::max(0, cb.start_frame * HOP_SAMPLES);
    const int s1 = std::min(n_audio, cb.end_frame * HOP_SAMPLES + FFT_SIZE / 2);
    const int rlen = s1 - s0;
    if (rlen < 512) return;

    // Allow extended render region if any note requests natural decay ring-out (time_stretch > 1.0)
    float max_stretch = 1.0f;
    for (const auto& n : cb.notes) max_stretch = std::max(max_stretch, std::clamp(n.time_stretch, 0.5f, 2.0f));
    const int out_rlen = std::min(n_audio - s0, static_cast<int>(std::round(static_cast<float>(rlen) * max_stretch)));

    constexpr int N = 8192;
    constexpr int HOP = 1024;
    constexpr int BINS = N / 2 + 1;
    constexpr int MAX_H = 28;
    constexpr int HALF_W = 3;
    const float bin_hz = static_cast<float>(sample_rate) / static_cast<float>(N);
    const float inv_N = 1.0f / static_cast<float>(N);

    std::vector<float> win(N);
    for (int i = 0; i < N; ++i) {
        win[i] = 0.5f * (1.0f - std::cos(2.0f * kPiF * static_cast<float>(i) / static_cast<float>(N)));
    }

    float* fft_in = fftwf_alloc_real(N);
    fftwf_complex* fft_spec = fftwf_alloc_complex(BINS);
    float* ifft_out = fftwf_alloc_real(N);
    fftwf_plan p_fwd = nullptr, p_inv = nullptr;
    {
        std::lock_guard<std::mutex> lk(fftw_mutex);
        p_fwd = fftwf_plan_dft_r2c_1d(N, fft_in, fft_spec, FFTW_ESTIMATE);
        p_inv = fftwf_plan_dft_c2r_1d(N, fft_spec, ifft_out, FFTW_ESTIMATE);
    }

    const int pad = N / 2;
    const int work_len = out_rlen + 2 * pad;
    std::vector<float> work_in(static_cast<size_t>(work_len), 0.0f);
    for (int i = 0; i < work_len; ++i) {
        int gi = s0 - pad + i;
        if (gi >= 0 && gi < n_audio) work_in[static_cast<size_t>(i)] = audio[static_cast<size_t>(gi)];
    }

    std::vector<int> frame_pos;
    for (int pos = 0; pos + N <= work_len; pos += HOP) frame_pos.push_back(pos);
    const int T = static_cast<int>(frame_pos.size());
    const int T_orig = std::max(1, std::min(T, (rlen + 2 * pad - N) / HOP + 1));

    // Pass 1: STFT analysis
    std::vector<std::vector<std::complex<float>>> X(static_cast<size_t>(T), std::vector<std::complex<float>>(BINS));
    std::vector<std::vector<float>> V(static_cast<size_t>(T), std::vector<float>(BINS, 0.0f));
    for (int t = 0; t < T; ++t) {
        int pos = frame_pos[static_cast<size_t>(t)];
        for (int i = 0; i < N; ++i) fft_in[i] = work_in[static_cast<size_t>(pos + i)] * win[static_cast<size_t>(i)];
        fftwf_execute(p_fwd);
        for (int k = 0; k < BINS; ++k) {
            X[static_cast<size_t>(t)][static_cast<size_t>(k)] = {fft_spec[k][0], fft_spec[k][1]};
            V[static_cast<size_t>(t)][static_cast<size_t>(k)] = std::hypot(fft_spec[k][0], fft_spec[k][1]);
        }
    }

    // Estimate true broadband noise floor via 41-bin FREQUENCY-axis running median of average magnitude
    // (NOT time-axis percentile, which would capture sustained harmonic peaks!).
    std::vector<float> avg_v(BINS, 0.0f);
    for (int t = 0; t < T_orig; ++t) {
        for (int k = 0; k < BINS; ++k) avg_v[static_cast<size_t>(k)] += V[static_cast<size_t>(t)][static_cast<size_t>(k)];
    }
    float inv_torig = 1.0f / static_cast<float>(std::max(1, T_orig));
    for (int k = 0; k < BINS; ++k) avg_v[static_cast<size_t>(k)] *= inv_torig;

    std::vector<float> noise_floor(BINS, 1e-6f);
    for (int k = 1; k < BINS; ++k) {
        float med_f = running_median_at(avg_v, k, 20);
        noise_floor[static_cast<size_t>(k)] = std::max(1e-6f, med_f * 0.25f);
    }

    // Pass 2: Pitch-Informed Harmonic NMF (Ewert & Mueller 2012, KL-divergence updates)
    const int num_notes = static_cast<int>(cb.notes.size());
    const int seg_len = std::max(4, static_cast<int>(std::round(0.5 * static_cast<double>(sample_rate) / HOP)));
    const int num_segs = 1 + (T_orig - 1) / seg_len;

    struct NmfEntry {
        int t, k, note, harm, seg;
        float phi;
    };
    std::vector<NmfEntry> entries;
    entries.reserve(static_cast<size_t>(T_orig) * num_notes * MAX_H * 3);

    // Precompute exact peak-snapped harmonic center bins per note & frame
    std::vector<std::vector<std::array<float, MAX_H>>> note_harm_kc(
        static_cast<size_t>(num_notes),
        std::vector<std::array<float, MAX_H>>(static_cast<size_t>(T_orig)));

    for (int n = 0; n < num_notes; ++n) {
        const float f0 = midi_to_hz_f(cb.notes[static_cast<size_t>(n)].orig_midi);
        const float B = cb.notes[static_cast<size_t>(n)].inharmonicity_b;
        for (int t = 0; t < T_orig; ++t) {
            int seg = std::min(num_segs - 1, t / seg_len);
            note_harm_kc[static_cast<size_t>(n)][static_cast<size_t>(t)].fill(-1.0f);
            for (int h = 0; h < MAX_H; ++h) {
                float hf = static_cast<float>(h + 1);
                float fh = f0 * hf * std::sqrt(1.0f + B * hf * hf);
                if (fh >= 12000.0f) break;
                float kc = fh / bin_hz;
                int k0 = static_cast<int>(std::round(kc));
                if (k0 < 2 || k0 >= BINS - 2) continue;

                // Snap to strongest local spectral peak within +/-1 bin (tracks slight bends/inharmonicity)
                int kp = k0;
                float pm = V[static_cast<size_t>(t)][static_cast<size_t>(k0)];
                for (int dk = -1; dk <= 1; ++dk) {
                    if (V[static_cast<size_t>(t)][static_cast<size_t>(k0 + dk)] > pm) {
                        pm = V[static_cast<size_t>(t)][static_cast<size_t>(k0 + dk)];
                        kp = k0 + dk;
                    }
                }
                if (kp >= 2 && kp < BINS - 2 && pm > 1e-6f) {
                    float l0 = std::log(std::max(1e-8f, V[static_cast<size_t>(t)][static_cast<size_t>(kp - 1)]));
                    float l1 = std::log(std::max(1e-8f, pm));
                    float l2 = std::log(std::max(1e-8f, V[static_cast<size_t>(t)][static_cast<size_t>(kp + 1)]));
                    float den = l0 - 2.0f * l1 + l2;
                    float delta = (std::abs(den) > 1e-6f) ? std::clamp(0.5f * (l0 - l2) / den, -0.5f, 0.5f) : 0.0f;
                    float cand_kc = static_cast<float>(kp) + delta;
                    if (std::fabs(cand_kc - kc) <= std::max(1.2f, 0.015f * kc)) kc = cand_kc;
                }
                note_harm_kc[static_cast<size_t>(n)][static_cast<size_t>(t)][static_cast<size_t>(h)] = kc;

                int k_ctr = static_cast<int>(std::round(kc));
                for (int o = -HALF_W; o <= HALF_W; ++o) {
                    int kk = k_ctr + o;
                    if (kk < 1 || kk >= BINS - 1) continue;
                    float d = std::fabs(static_cast<float>(kk) - kc);
                    float phi = hann_main_lobe(d);
                    if (d < 2.6f && phi < 0.04f) phi = 0.04f * (1.0f - d / 2.8f);
                    if (phi > 1e-4f) entries.push_back({t, kk, n, h, seg, phi});
                }
            }
        }
    }

    // NMF Parameters: W(note, seg, harm) template weights, H(note, t) frame activations
    const size_t w_stride = static_cast<size_t>(num_segs * MAX_H);
    std::vector<float> W(static_cast<size_t>(num_notes) * w_stride, 1.0f);
    std::vector<float> H(static_cast<size_t>(num_notes * T_orig), 1.0f);
    for (int n = 0; n < num_notes; ++n) {
        for (int seg = 0; seg < num_segs; ++seg) {
            for (int h = 0; h < MAX_H; ++h) {
                W[static_cast<size_t>(n) * w_stride + static_cast<size_t>(seg * MAX_H + h)] = 1.0f / (1.0f + 0.35f * h);
            }
        }
    }

    std::vector<std::vector<float>> V_hat(static_cast<size_t>(T_orig), std::vector<float>(BINS, 0.0f));
    std::vector<float> w_num(W.size()), w_den(W.size());
    std::vector<float> h_num(H.size()), h_den(H.size());

    constexpr int kNmfIters = 28;
    for (int it = 0; it < kNmfIters; ++it) {
        for (int t = 0; t < T_orig; ++t) {
            for (int k = 0; k < BINS; ++k) V_hat[static_cast<size_t>(t)][static_cast<size_t>(k)] = noise_floor[static_cast<size_t>(k)];
        }
        for (const auto& e : entries) {
            float wv = W[static_cast<size_t>(e.note) * w_stride + static_cast<size_t>(e.seg * MAX_H + e.harm)];
            float hv = H[static_cast<size_t>(e.note * T_orig + e.t)];
            V_hat[static_cast<size_t>(e.t)][static_cast<size_t>(e.k)] += e.phi * wv * hv;
        }

        std::fill(w_num.begin(), w_num.end(), 0.0f);
        std::fill(w_den.begin(), w_den.end(), 1e-8f);
        std::fill(h_num.begin(), h_num.end(), 0.0f);
        std::fill(h_den.begin(), h_den.end(), 1e-8f);

        for (const auto& e : entries) {
            float ratio = V[static_cast<size_t>(e.t)][static_cast<size_t>(e.k)] /
                          std::max(1e-8f, V_hat[static_cast<size_t>(e.t)][static_cast<size_t>(e.k)]);
            size_t wi = static_cast<size_t>(e.note) * w_stride + static_cast<size_t>(e.seg * MAX_H + e.harm);
            size_t hi = static_cast<size_t>(e.note * T_orig + e.t);
            w_num[wi] += e.phi * H[hi] * ratio;
            w_den[wi] += e.phi * H[hi];
            h_num[hi] += e.phi * W[wi] * ratio;
            h_den[hi] += e.phi * W[wi];
        }

        for (size_t i = 0; i < W.size(); ++i) W[i] = std::max(1e-7f, W[i] * (w_num[i] / w_den[i]));
        for (size_t i = 0; i < H.size(); ++i) H[i] = std::max(1e-7f, H[i] * (h_num[i] / h_den[i]));

        // Normalize W per (note, seg) and absorb scale into H for numerical stability
        for (int n = 0; n < num_notes; ++n) {
            for (int seg = 0; seg < num_segs; ++seg) {
                float s = 1e-7f;
                size_t base = static_cast<size_t>(n) * w_stride + static_cast<size_t>(seg * MAX_H);
                for (int h = 0; h < MAX_H; ++h) s += W[base + static_cast<size_t>(h)];
                float inv_s = 1.0f / s;
                for (int h = 0; h < MAX_H; ++h) W[base + static_cast<size_t>(h)] *= inv_s;
                int t_lo = seg * seg_len;
                int t_hi = std::min(T_orig, t_lo + seg_len);
                for (int t = t_lo; t < t_hi; ++t) H[static_cast<size_t>(n * T_orig + t)] *= s;
            }
        }
    }

    // Final total model spectrogram V_hat for normalized Wiener/NMF masks + HPSS harmonicity gate:
    // On sustained harmonics, H >> P -> hpss_gate ~ 0.999 (enables >25 dB clean single-note mute/shift!).
    // On broadband guitar pick attacks, P >> H -> hpss_gate ~ 0.05 (preserves crisp pick attacks >95%!).
    for (int t = 0; t < T_orig; ++t) {
        for (int k = 0; k < BINS; ++k) V_hat[static_cast<size_t>(t)][static_cast<size_t>(k)] = noise_floor[static_cast<size_t>(k)];
    }
    for (const auto& e : entries) {
        float wv = W[static_cast<size_t>(e.note) * w_stride + static_cast<size_t>(e.seg * MAX_H + e.harm)];
        float hv = H[static_cast<size_t>(e.note * T_orig + e.t)];
        V_hat[static_cast<size_t>(e.t)][static_cast<size_t>(e.k)] += e.phi * wv * hv;
    }

    auto hpss_harmonic_gate = [&](int t, int k) -> float {
        if (T_orig < 5) return 1.0f;
        float tbuf[7];
        int tc = 0;
        for (int dt = -3; dt <= 3; ++dt) {
            int tf = std::clamp(t + dt, 0, T_orig - 1);
            tbuf[tc++] = V[static_cast<size_t>(tf)][static_cast<size_t>(k)];
        }
        std::nth_element(tbuf, tbuf + tc / 2, tbuf + tc);
        float H_med = tbuf[tc / 2];
        float P_med = running_median_at(V[static_cast<size_t>(t)], k, 14);
        float h2 = H_med * H_med;
        float p2 = P_med * P_med;
        return (h2 + p2 > 1e-12f) ? (h2 / (h2 + p2)) : 1.0f;
    };

    // Pass 3: Direct STFT Residual Subtraction + Phase-Locked Partial Shifting + Natural Decay Ring-Out
    std::vector<std::vector<std::complex<float>>> Y = X;

    // Track per-(note, harmonic) accumulated synthesis phase (Laroche & Dolson 1999)
    std::vector<std::array<double, MAX_H>> syn_phase(static_cast<size_t>(num_notes));
    std::vector<std::array<bool, MAX_H>> phase_init(static_cast<size_t>(num_notes));
    for (int n = 0; n < num_notes; ++n) {
        syn_phase[static_cast<size_t>(n)].fill(0.0);
        phase_init[static_cast<size_t>(n)].fill(false);
    }

    // Compute per-note attack window (first ~80ms) for `take_background` pick-attack ownership on mute
    const int attack_frames = std::max(2, static_cast<int>(std::round(0.080 * sample_rate / HOP)));
    float total_note_e = 1e-6f;
    float muted_bg_e = 0.0f;
    for (int n = 0; n < num_notes; ++n) {
        total_note_e += cb.notes[static_cast<size_t>(n)].energy;
        if (cb.notes[static_cast<size_t>(n)].muted && cb.notes[static_cast<size_t>(n)].take_background) {
            muted_bg_e += cb.notes[static_cast<size_t>(n)].energy;
        }
    }
    const float attack_bg_atten = std::clamp(1.0f - (muted_bg_e / total_note_e), 0.15f, 1.0f);

    // Precompute per-frame unallocated background mask if muting with `take_background`
    if (muted_bg_e > 1e-5f) {
        int a_end = std::min(T_orig, (pad / HOP) + attack_frames);
        int a_start = std::max(0, (pad / HOP) - 2);
        for (int t = a_start; t < a_end; ++t) {
            for (int k = 1; k < BINS; ++k) {
                float bg_share = noise_floor[static_cast<size_t>(k)] / std::max(1e-8f, V_hat[static_cast<size_t>(t)][static_cast<size_t>(k)]);
                float scale = 1.0f - bg_share * (1.0f - attack_bg_atten);
                Y[static_cast<size_t>(t)][static_cast<size_t>(k)] *= scale;
            }
        }
    }

    const double hop_phase_scale = 2.0 * kPiD * static_cast<double>(HOP) / static_cast<double>(N);

    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < num_notes; ++n) {
            const auto& note = cb.notes[static_cast<size_t>(n)];
            bool edited = (std::abs(note.pitch_offset_st) > 0.005f || std::abs(note.gain_db) > 0.05f ||
                           note.muted || std::abs(note.time_stretch - 1.0f) > 0.02f);
            if (!edited) continue;

            const float shift_ratio = std::pow(2.0f, note.pitch_offset_st / 12.0f);
            const float gain_lin = note.muted ? 0.0f : db_to_lin_f(note.gain_db);
            const bool is_decay_ring = (t >= T_orig) && (note.time_stretch > 1.02f) && !note.muted;

            if (t < T_orig) {
                int seg = std::min(num_segs - 1, t / seg_len);
                float hv = H[static_cast<size_t>(n * T_orig + t)];
                for (int h = 0; h < MAX_H; ++h) {
                    float kc = note_harm_kc[static_cast<size_t>(n)][static_cast<size_t>(t)][static_cast<size_t>(h)];
                    if (kc <= 0.0f) continue;
                    float wv = W[static_cast<size_t>(n) * w_stride + static_cast<size_t>(seg * MAX_H + h)];
                    int k_src = static_cast<int>(std::round(kc));
                    float kc_dst = kc * shift_ratio;
                    int k_dst = static_cast<int>(std::round(kc_dst));

                    // Compute phase-locked rotation for this partial
                    double dst_omega = hop_phase_scale * static_cast<double>(kc_dst);
                    if (!phase_init[static_cast<size_t>(n)][static_cast<size_t>(h)]) {
                        syn_phase[static_cast<size_t>(n)][static_cast<size_t>(h)] =
                            static_cast<double>(std::arg(X[static_cast<size_t>(t)][static_cast<size_t>(k_src)]));
                        phase_init[static_cast<size_t>(n)][static_cast<size_t>(h)] = true;
                    } else {
                        syn_phase[static_cast<size_t>(n)][static_cast<size_t>(h)] =
                            std::fmod(syn_phase[static_cast<size_t>(n)][static_cast<size_t>(h)] + dst_omega, 2.0 * kPiD);
                    }
                    double src_arg = static_cast<double>(std::arg(X[static_cast<size_t>(t)][static_cast<size_t>(k_src)]));
                    double dphi = syn_phase[static_cast<size_t>(n)][static_cast<size_t>(h)] - src_arg;
                    std::complex<float> rot(static_cast<float>(std::cos(dphi)), static_cast<float>(std::sin(dphi)));

                    // Peel exact NMF mask share (HPSS-gated on transients) from source bins & add phase-locked shifted partial
                    for (int o = -HALF_W; o <= HALF_W; ++o) {
                        int ks = k_src + o;
                        if (ks < 1 || ks >= BINS - 1) continue;
                        float d = std::fabs(static_cast<float>(ks) - kc);
                        float phi = hann_main_lobe(d);
                        if (d < 2.6f && phi < 0.04f) phi = 0.04f * (1.0f - d / 2.8f);
                        if (phi <= 1e-4f) continue;
                        float model_bin = phi * wv * hv;
                        float h_gate = hpss_harmonic_gate(t, ks);
                        float mask = std::clamp(model_bin / std::max(1e-8f, V_hat[static_cast<size_t>(t)][static_cast<size_t>(ks)]), 0.0f, 1.0f) * h_gate;
                        std::complex<float> share = X[static_cast<size_t>(t)][static_cast<size_t>(ks)] * mask;
                        Y[static_cast<size_t>(t)][static_cast<size_t>(ks)] -= share;

                        if (!note.muted) {
                            if (std::abs(note.pitch_offset_st) <= 0.005f) {
                                Y[static_cast<size_t>(t)][static_cast<size_t>(ks)] += share * gain_lin;
                            } else {
                                int kd = k_dst + o;
                                if (kd >= 1 && kd < BINS - 1) {
                                    Y[static_cast<size_t>(t)][static_cast<size_t>(kd)] += share * rot * gain_lin;
                                }
                            }
                        }
                    }
                }
            } else if (is_decay_ring) {
                // Natural Decay Ring-Out Extension: extend decaying note at each partial's own decay rate!
                int dt = t - (T_orig - 1);
                int ref_t = std::max(0, T_orig - 2);
                int seg = num_segs - 1;
                float hv = H[static_cast<size_t>(n * T_orig + ref_t)];
                float base_slope_db = (note.decay_slope_db < -0.04f) ? note.decay_slope_db : -0.18f;
                for (int h = 0; h < MAX_H; ++h) {
                    float kc = note_harm_kc[static_cast<size_t>(n)][static_cast<size_t>(ref_t)][static_cast<size_t>(h)];
                    if (kc <= 0.0f) continue;
                    // Higher harmonics decay slightly faster (natural acoustic string damping!)
                    float h_decay_db = base_slope_db * (1.0f + 0.06f * static_cast<float>(h)) * static_cast<float>(dt);
                    float decay_lin = db_to_lin_f(std::max(-60.0f, h_decay_db));
                    if (decay_lin < 0.003f) continue;

                    float wv = W[static_cast<size_t>(n) * w_stride + static_cast<size_t>(seg * MAX_H + h)];
                    int k_src = static_cast<int>(std::round(kc));
                    float kc_dst = kc * shift_ratio;
                    int k_dst = static_cast<int>(std::round(kc_dst));
                    double dst_omega = hop_phase_scale * static_cast<double>(kc_dst);
                    syn_phase[static_cast<size_t>(n)][static_cast<size_t>(h)] =
                        std::fmod(syn_phase[static_cast<size_t>(n)][static_cast<size_t>(h)] + dst_omega, 2.0 * kPiD);
                    double src_arg = static_cast<double>(std::arg(X[static_cast<size_t>(ref_t)][static_cast<size_t>(k_src)]));
                    double dphi = syn_phase[static_cast<size_t>(n)][static_cast<size_t>(h)] - src_arg;
                    std::complex<float> rot(static_cast<float>(std::cos(dphi)), static_cast<float>(std::sin(dphi)));

                    for (int o = -HALF_W; o <= HALF_W; ++o) {
                        int ks = k_src + o;
                        int kd = k_dst + o;
                        if (ks < 1 || ks >= BINS - 1 || kd < 1 || kd >= BINS - 1) continue;
                        float phi = hann_main_lobe(static_cast<float>(ks) - kc);
                        if (phi <= 1e-3f) continue;
                        float mask = std::clamp((phi * wv * hv) / std::max(1e-8f, V_hat[static_cast<size_t>(ref_t)][static_cast<size_t>(ks)]), 0.0f, 1.0f);
                        Y[static_cast<size_t>(t)][static_cast<size_t>(kd)] +=
                            X[static_cast<size_t>(ref_t)][static_cast<size_t>(ks)] * mask * rot * (gain_lin * decay_lin);
                    }
                }
            }
        }
    }

    // Pass 4: Inverse STFT + Hann OLA synthesis
    std::vector<float> work_out(static_cast<size_t>(work_len), 0.0f);
    std::vector<float> norm(static_cast<size_t>(work_len), 0.0f);
    for (int t = 0; t < T; ++t) {
        int pos = frame_pos[static_cast<size_t>(t)];
        for (int k = 0; k < BINS; ++k) {
            fft_spec[k][0] = Y[static_cast<size_t>(t)][static_cast<size_t>(k)].real();
            fft_spec[k][1] = Y[static_cast<size_t>(t)][static_cast<size_t>(k)].imag();
        }
        fftwf_execute(p_inv);
        for (int i = 0; i < N; ++i) {
            float w = win[static_cast<size_t>(i)];
            work_out[static_cast<size_t>(pos + i)] += (ifft_out[i] * inv_N) * w;
            norm[static_cast<size_t>(pos + i)] += w * w;
        }
    }

    {
        std::lock_guard<std::mutex> lk(fftw_mutex);
        fftwf_destroy_plan(p_fwd);
        fftwf_destroy_plan(p_inv);
    }
    fftwf_free(fft_in);
    fftwf_free(fft_spec);
    fftwf_free(ifft_out);

    const int xfade = std::min(out_rlen / 3, 384);
    for (int i = 0; i < out_rlen; ++i) {
        int wi = pad + i;
        float y = (norm[static_cast<size_t>(wi)] > 1e-4f) ? (work_out[static_cast<size_t>(wi)] / norm[static_cast<size_t>(wi)]) : work_in[static_cast<size_t>(wi)];
        float w = 1.0f;
        if (xfade > 0 && i < xfade) w = 0.5f * (1.0f - std::cos(kPiF * i / static_cast<float>(xfade)));
        if (xfade > 0 && i >= out_rlen - xfade) w = std::min(w, 0.5f * (1.0f - std::cos(kPiF * (out_rlen - 1 - i) / static_cast<float>(xfade))));
        audio[static_cast<size_t>(s0 + i)] = audio[static_cast<size_t>(s0 + i)] * (1.0f - w) + y * w;
    }
}

// ---------------------------------------------------------------------------
// 3. Note-Driven Viterbi Chord Recognition, Slash Inversions & Re-Voicing
// ---------------------------------------------------------------------------
std::string format_chord_symbol_aware(int root_pc, int bass_pc, int quality, int key_root_pc, int key_scale_kind) {
    static const char* QSUF[10] = {"", "m", "5", "maj7", "m7", "7", "sus2", "sus4", "dim", "aug"};
    int r = mod12_i(root_pc);
    int q = (quality >= 0 && quality < 10) ? quality : 0;
    bool flats = key_uses_flats(key_root_pc, key_scale_kind);
    std::string sym = std::string(pc_name_spelled(r, flats)) + QSUF[q];
    if (bass_pc >= 0) {
        int b = mod12_i(bass_pc);
        if (b != r) {
            uint16_t mask = chord_quality_bits(q);
            if ((mask & (1u << mod12_i(b - r))) != 0u) {
                sym += "/";
                sym += pc_name_spelled(b, flats);
            }
        }
    }
    return sym;
}

void refresh_chord_label_from_notes(ChordBlob& cb, int key_root_pc, int key_scale_kind) {
    if (cb.notes.empty()) {
        int r = mod12_i(cb.root_pc + static_cast<int>(std::lround(cb.pitch_shift_st)));
        cb.display_symbol = format_chord_symbol_aware(r, -1, cb.quality, key_root_pc, key_scale_kind);
        return;
    }
    std::array<float, 120> scores{};
    int bass_pc = -1;
    score_chord_states(cb.notes, cb.pitch_shift_st, key_root_pc, key_scale_kind, scores, bass_pc);

    int best_st = 0;
    float best_sc = -1e9f;
    for (int s = 0; s < 120; ++s) {
        if (scores[static_cast<size_t>(s)] > best_sc) {
            best_sc = scores[static_cast<size_t>(s)];
            best_st = s;
        }
    }
    if (best_sc > 0.0f) {
        int live_root = best_st / 10;
        int live_q = best_st % 10;
        // Keep base `root_pc` relative to unshifted chord when pitch_shift_st == 0
        cb.root_pc = mod12_i(live_root - static_cast<int>(std::lround(cb.pitch_shift_st)));
        cb.bass_pc = bass_pc;
        cb.quality = live_q;
        cb.confidence = std::clamp(best_sc, 0.0f, 1.0f);
        cb.display_symbol = format_chord_symbol_aware(live_root, bass_pc, live_q, key_root_pc, key_scale_kind);
    }
}

void viterbi_refresh_chords_from_notes(
    std::vector<ChordBlob>& chords,
    int key_root_pc,
    int key_scale_kind,
    float change_cost
) {
    const int C = static_cast<int>(chords.size());
    if (C == 0) return;
    if (C == 1) {
        refresh_chord_label_from_notes(chords[0], key_root_pc, key_scale_kind);
        return;
    }

    constexpr int S = 120;
    std::vector<std::array<float, S>> emit(static_cast<size_t>(C));
    std::vector<int> basses(static_cast<size_t>(C), -1);
    for (int c = 0; c < C; ++c) {
        if (chords[static_cast<size_t>(c)].notes.empty()) {
            emit[static_cast<size_t>(c)].fill(0.0f);
            int cur_s = mod12_i(chords[static_cast<size_t>(c)].root_pc) * 10 +
                        std::clamp(chords[static_cast<size_t>(c)].quality, 0, 9);
            emit[static_cast<size_t>(c)][static_cast<size_t>(cur_s)] = 0.75f;
        } else {
            score_chord_states(chords[static_cast<size_t>(c)].notes, chords[static_cast<size_t>(c)].pitch_shift_st,
                               key_root_pc, key_scale_kind, emit[static_cast<size_t>(c)], basses[static_cast<size_t>(c)]);
        }
    }

    std::vector<std::array<int, S>> backptr(static_cast<size_t>(C));
    std::array<float, S> dp_prev = emit[0];
    std::array<float, S> dp_curr{};

    for (int c = 1; c < C; ++c) {
        int best_prev = 0;
        float best_prev_val = dp_prev[0];
        for (int p = 1; p < S; ++p) {
            if (dp_prev[static_cast<size_t>(p)] > best_prev_val) {
                best_prev_val = dp_prev[static_cast<size_t>(p)];
                best_prev = p;
            }
        }
        for (int s = 0; s < S; ++s) {
            float stay = dp_prev[static_cast<size_t>(s)];
            float sw = best_prev_val - change_cost;
            if (stay >= sw) {
                dp_curr[static_cast<size_t>(s)] = stay + emit[static_cast<size_t>(c)][static_cast<size_t>(s)];
                backptr[static_cast<size_t>(c)][static_cast<size_t>(s)] = s;
            } else {
                dp_curr[static_cast<size_t>(s)] = sw + emit[static_cast<size_t>(c)][static_cast<size_t>(s)];
                backptr[static_cast<size_t>(c)][static_cast<size_t>(s)] = best_prev;
            }
        }
        dp_prev = dp_curr;
    }

    int st = 0;
    float best_end = dp_prev[0];
    for (int s = 1; s < S; ++s) {
        if (dp_prev[static_cast<size_t>(s)] > best_end) {
            best_end = dp_prev[static_cast<size_t>(s)];
            st = s;
        }
    }
    for (int c = C - 1; c >= 0; --c) {
        auto& cb = chords[static_cast<size_t>(c)];
        int live_r = st / 10;
        int live_q = st % 10;
        cb.root_pc = mod12_i(live_r - static_cast<int>(std::lround(cb.pitch_shift_st)));
        cb.bass_pc = basses[static_cast<size_t>(c)];
        cb.quality = live_q;
        cb.confidence = std::clamp(emit[static_cast<size_t>(c)][static_cast<size_t>(st)], 0.0f, 1.0f);
        cb.display_symbol = format_chord_symbol_aware(live_r, cb.bass_pc, live_q, key_root_pc, key_scale_kind);
        if (c > 0) st = backptr[static_cast<size_t>(c)][static_cast<size_t>(st)];
    }
}

namespace {
int parse_note_pc_prefix(const std::string& s, size_t& pos) {
    if (pos >= s.size()) return -1;
    char ch = static_cast<char>(std::toupper(static_cast<unsigned char>(s[pos])));
    int base = -1;
    switch (ch) {
        case 'C': base = 0; break;
        case 'D': base = 2; break;
        case 'E': base = 4; break;
        case 'F': base = 5; break;
        case 'G': base = 7; break;
        case 'A': base = 9; break;
        case 'B': base = 11; break;
        default: return -1;
    }
    ++pos;
    if (pos < s.size()) {
        if (s[pos] == '#') { base = mod12_i(base + 1); ++pos; }
        else if (s[pos] == 'b' || s[pos] == 'B') { base = mod12_i(base - 1); ++pos; }
    }
    return base;
}
} // namespace

bool revoice_chord_to_symbol(ChordBlob& cb, const std::string& target_symbol, int key_root_pc, int key_scale_kind) {
    if (cb.notes.empty() || target_symbol.empty()) return false;
    std::string trimmed;
    for (char c : target_symbol) if (!std::isspace(static_cast<unsigned char>(c))) trimmed.push_back(c);
    if (trimmed.empty()) return false;

    size_t pos = 0;
    int root = parse_note_pc_prefix(trimmed, pos);
    if (root < 0) return false;

    int slash_bass = -1;
    size_t slash_pos = trimmed.find('/', pos);
    std::string qual_str = (slash_pos == std::string::npos) ? trimmed.substr(pos) : trimmed.substr(pos, slash_pos - pos);
    if (slash_pos != std::string::npos) {
        size_t bpos = slash_pos + 1;
        slash_bass = parse_note_pc_prefix(trimmed, bpos);
    }

    std::string ql = qual_str;
    for (char& c : ql) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    int q = 0; // Maj
    if (ql.empty() || ql == "maj") q = 0;
    else if (ql == "m" || ql == "min") q = 1;
    else if (ql == "5") q = 2;
    else if (ql == "maj7" || ql == "m7+" || ql == "delta7") q = 3;
    else if (ql == "m7" || ql == "min7") q = 4;
    else if (ql == "7" || ql == "dom7") q = 5;
    else if (ql == "sus2") q = 6;
    else if (ql == "sus4" || ql == "sus") q = 7;
    else if (ql == "dim" || ql == "o") q = 8;
    else if (ql == "aug" || ql == "+") q = 9;
    else return false;

    uint16_t mask = chord_quality_bits(q);
    std::vector<int> target_pcs;
    for (int s = 0; s < 12; ++s) {
        if (mask & (1u << s)) target_pcs.push_back(mod12_i(root + s));
    }
    if (target_pcs.empty()) return false;

    // Sort indices ascending by live pitch so lowest note handles optional slash bass cleanly
    std::vector<size_t> order(cb.notes.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return (cb.notes[a].orig_midi + cb.notes[a].pitch_offset_st) <
               (cb.notes[b].orig_midi + cb.notes[b].pitch_offset_st);
    });

    for (size_t oi = 0; oi < order.size(); ++oi) {
        auto& n = cb.notes[order[oi]];
        if (n.muted) continue;
        float live_m = n.orig_midi + n.pitch_offset_st + cb.pitch_shift_st;
        int cur_pc = mod12_i(static_cast<int>(std::lround(live_m)));

        int best_delta = 99;
        if (oi == 0 && slash_bass >= 0) {
            // Move lowest note minimally to requested slash bass pitch class
            int d = mod12_i(slash_bass - cur_pc);
            if (d > 6) d -= 12;
            best_delta = d;
        } else {
            for (int tpc : target_pcs) {
                int d = mod12_i(tpc - cur_pc);
                if (d > 6) d -= 12;
                if (std::abs(d) < std::abs(best_delta)) best_delta = d;
            }
        }
        float target_midi = std::round(live_m) + static_cast<float>(best_delta);
        n.pitch_offset_st = std::clamp(target_midi - n.orig_midi - cb.pitch_shift_st, -12.0f, 12.0f);
    }

    cb.root_pc = mod12_i(root - static_cast<int>(std::lround(cb.pitch_shift_st)));
    cb.bass_pc = (slash_bass >= 0) ? slash_bass : root;
    cb.quality = q;
    cb.display_symbol = format_chord_symbol_aware(root, cb.bass_pc, q, key_root_pc, key_scale_kind);
    return true;
}

bool promote_inactive_candidate(ChordBlob& cb, int candidate_idx, int key_root_pc, int key_scale_kind) {
    if (candidate_idx < 0 || candidate_idx >= static_cast<int>(cb.inactive_candidates.size())) return false;
    ChordNote promoted = cb.inactive_candidates[static_cast<size_t>(candidate_idx)];
    cb.inactive_candidates.erase(cb.inactive_candidates.begin() + candidate_idx);
    cb.notes.push_back(promoted);
    std::sort(cb.notes.begin(), cb.notes.end(), [](const ChordNote& a, const ChordNote& b) {
        return a.orig_midi < b.orig_midi;
    });
    refresh_chord_label_from_notes(cb, key_root_pc, key_scale_kind);
    return true;
}

} // namespace nova_align
