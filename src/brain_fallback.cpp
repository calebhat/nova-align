// Pure C++20 drop-in fallback for `brain/nova_align_brain.h`.
// Used automatically when the Blood v0.0.24 toolchain is not installed (or USE_BLOOD=0),
// so anyone on Linux can clone and build NOVA Align with standard g++/clang++ in one command.

#include "nova_align_brain.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr uint8_t ZONE_SILENCE = 0;
constexpr uint8_t ZONE_VOWEL = 1;
constexpr uint8_t ZONE_CONSONANT = 2;
constexpr uint8_t ZONE_BREATH = 3;

constexpr uint16_t MASK_CHROMATIC = 0x0FFFu;
constexpr uint16_t MASK_MAJOR = 0x0AB5u;
constexpr uint16_t MASK_MINOR = 0x05ADu;
constexpr uint16_t MASK_HARMONIC_MINOR = 0x09ADu;
constexpr uint16_t MASK_DORIAN = 0x06ADu;
constexpr uint16_t MASK_MIXOLYDIAN = 0x06B5u;
constexpr uint16_t MASK_PENT_MAJOR = 0x0295u;
constexpr uint16_t MASK_PENT_MINOR = 0x04A9u;

inline int mod12(int n) {
    int r = n % 12;
    return r < 0 ? r + 12 : r;
}

inline uint16_t scale_mask(int32_t sk) {
    switch (sk) {
        case 1: return MASK_MAJOR;
        case 2: return MASK_MINOR;
        case 3: return MASK_HARMONIC_MINOR;
        case 4: return MASK_DORIAN;
        case 5: return MASK_MIXOLYDIAN;
        case 6: return MASK_PENT_MAJOR;
        case 7: return MASK_PENT_MINOR;
        default: return MASK_CHROMATIC;
    }
}

inline bool is_in_scale(int pc, int32_t root_pc, int32_t sk) {
    int rel = mod12(pc - root_pc);
    return (scale_mask(sk) & (1u << rel)) != 0u;
}

inline uint16_t chord_mask(int q) {
    static constexpr uint16_t MASKS[10] = {
        0x0091u, 0x0089u, 0x0081u, 0x0891u, 0x0489u,
        0x0491u, 0x0085u, 0x00A1u, 0x0049u, 0x0111u
    };
    return (q >= 0 && q < 10) ? MASKS[q] : 0x0091u;
}

constexpr size_t FEAT_DIM = 8;

inline float feat_dist(const float* rf, size_t ri, const float* sf, size_t si) {
    const float* a = rf + ri * FEAT_DIM;
    const float* b = sf + si * FEAT_DIM;
    float s = 0.0f;
    for (size_t k = 0; k < FEAT_DIM; ++k) {
        float d = a[k] - b[k];
        s += d * d;
    }
    return std::sqrt(s);
}

} // namespace

extern "C" {

int32_t blood_thread_enter(void) { return 0; }
void blood_thread_leave(void) {}
int32_t blood_last_trap_code(void) { return 0; }
const char* blood_last_trap_msg(void) { return ""; }
int32_t blood_cdylib_last_trap(void) { return 0; }

float nova_align_snap_midi(float midi, int32_t root_pc, int32_t scale_kind) {
    if (midi <= 0.0f) return 0.0f;
    if (scale_mask(scale_kind) == MASK_CHROMATIC) return std::round(midi);
    int center = static_cast<int>(std::round(midi));
    int best = center;
    float best_d = 999.0f;
    for (int d = -6; d <= 6; ++d) {
        int c = center + d;
        if (c >= 12 && c <= 120 && is_in_scale(c, root_pc, scale_kind)) {
            float dist = std::abs(midi - static_cast<float>(c));
            if (dist < best_d) { best_d = dist; best = c; }
        }
    }
    return static_cast<float>(best);
}

float nova_align_harmony_midi(float midi, int32_t root_pc, int32_t scale_kind, int32_t harmony_mode) {
    if (midi <= 0.0f) return 0.0f;
    if (harmony_mode == 7) return std::clamp(midi + 12.0f, 12.0f, 120.0f);
    if (harmony_mode == 8) return std::clamp(midi - 12.0f, 12.0f, 120.0f);
    int steps = 0;
    switch (harmony_mode) {
        case 1: steps = 2; break;
        case 2: steps = -2; break;
        case 3: steps = 4; break;
        case 4: steps = -4; break;
        case 5: steps = 5; break;
        case 6: steps = -5; break;
        default: return midi;
    }
    float snapped = nova_align_snap_midi(midi, root_pc, scale_kind);
    float frac = midi - snapped;
    int cur = static_cast<int>(snapped);
    int dir = steps > 0 ? 1 : -1;
    int rem = std::abs(steps);
    int moved = 0;
    for (int s = 0; s < 48 && moved < rem; ++s) {
        cur = std::clamp(cur + dir, 12, 120);
        if (is_in_scale(cur, root_pc, scale_kind)) ++moved;
    }
    return static_cast<float>(cur) + frac;
}

uint64_t nova_align_classify_zones(
    const float* rms_db, size_t n,
    const float* hf_ratio, size_t hf_len,
    const float* zcr, size_t zcr_len,
    const float* vc, size_t vc_len,
    uint8_t* out_zones, size_t out_len
) {
    if (n == 0 || hf_len < n || zcr_len < n || vc_len < n || out_len < n) return 0;
    std::vector<float> sr(rms_db, rms_db + n);
    std::sort(sr.begin(), sr.end());
    float p20 = sr[n / 5];
    float p98 = sr[(n * 98) / 100];
    float sil_thr = std::max(p20 + 6.0f, p98 - 36.0f);
    sil_thr = std::clamp(sil_thr, -64.0f, p98 - 14.0f);
    float breath_ceil = p98 - 22.0f;

    for (size_t i = 0; i < n; ++i) {
        float d = rms_db[i], hf = hf_ratio[i], z = zcr[i], v = vc[i];
        if (d < sil_thr) out_zones[i] = ZONE_SILENCE;
        else if (v >= 0.48f && hf < 0.62f && z < 0.28f) out_zones[i] = ZONE_VOWEL;
        else if ((hf >= 0.36f || z >= 0.16f) && d >= sil_thr + 4.0f) {
            if (v >= 0.68f && hf < 0.50f) out_zones[i] = ZONE_VOWEL;
            else if (d < breath_ceil && hf < 0.44f && z < 0.22f) out_zones[i] = ZONE_BREATH;
            else out_zones[i] = ZONE_CONSONANT;
        } else if (v >= 0.34f && d >= breath_ceil) out_zones[i] = ZONE_VOWEL;
        else out_zones[i] = ZONE_BREATH;
    }
    for (size_t k = 1; k + 1 < n; ++k) {
        if (out_zones[k - 1] == out_zones[k + 1] && out_zones[k] != out_zones[k - 1]) out_zones[k] = out_zones[k - 1];
    }
    for (size_t k = 1; k + 1 < n; ++k) {
        if (out_zones[k] == ZONE_BREATH && (hf_ratio[k] >= 0.32f || zcr[k] >= 0.15f) &&
            (out_zones[k - 1] == ZONE_VOWEL || out_zones[k + 1] == ZONE_VOWEL)) {
            out_zones[k] = ZONE_CONSONANT;
        }
    }
    return n;
}

uint64_t nova_align_classify_instrument_zones(
    const float* rms_db, size_t n,
    const float* onset_flux, size_t on_len,
    const float* hf_ratio, size_t hf_len,
    uint8_t* out_zones, size_t out_len
) {
    if (n == 0 || on_len < n || hf_len < n || out_len < n) return 0;
    std::vector<float> sr(rms_db, rms_db + n);
    std::sort(sr.begin(), sr.end());
    float p20 = sr[n / 5];
    float p98 = sr[(n * 98) / 100];
    float sil_thr = std::clamp(std::max(p20 + 6.0f, p98 - 38.0f), -64.0f, p98 - 14.0f);
    for (size_t i = 0; i < n; ++i) {
        if (rms_db[i] < sil_thr) out_zones[i] = 0;
        else if (onset_flux[i] >= 1.55f && rms_db[i] >= sil_thr + 6.0f) out_zones[i] = 2;
        else if (hf_ratio[i] < 0.08f && rms_db[i] < p98 - 18.0f) out_zones[i] = 3;
        else out_zones[i] = 1;
    }
    for (size_t k = n; k-- > 2;) {
        if (out_zones[k - 1] == 2 && rms_db[k] >= sil_thr) out_zones[k] = 2;
    }
    return n;
}

uint64_t nova_align_solve_dtw(
    const float* ref_feats, size_t ref_feats_len, uint64_t ref_len,
    const float* src_feats, size_t src_feats_len, uint64_t src_len,
    const uint8_t* ref_zones, size_t ref_zones_len,
    const uint8_t* src_zones, size_t src_zones_len,
    int32_t max_shift_frames,
    float consonant_tightness,
    float vowel_tightness,
    float* out_map_src, size_t out_len
) {
    if (ref_len < 4 || src_len < 4 || ref_feats_len < ref_len * FEAT_DIM || src_feats_len < src_len * FEAT_DIM ||
        ref_zones_len < ref_len || src_zones_len < src_len || out_len < ref_len) return 0;

    float c_tight = std::clamp(consonant_tightness, 0.0f, 1.0f);
    float v_tight = std::clamp(vowel_tightness, 0.0f, 1.0f);
    int band = std::clamp(max_shift_frames, 8, 120);
    size_t stride = static_cast<size_t>(2 * band + 1);

    int best_lag = 0;
    float best_corr = -1e20f;
    int lag_lim = std::min(band, 60);
    for (int lag = -lag_lim; lag <= lag_lim; ++lag) {
        float de = 0, d_o = 0, df = 0, nre = 1e-6f, nse = 1e-6f, nro = 1e-6f, nso = 1e-6f, nrf = 1e-6f, nsf = 1e-6f;
        for (uint64_t i = 0; i < ref_len; i += 2) {
            int sj = static_cast<int>(i) + lag;
            if (sj >= 0 && sj < static_cast<int>(src_len)) {
                float re = ref_feats[i * FEAT_DIM], se = src_feats[sj * FEAT_DIM];
                float ro = ref_feats[i * FEAT_DIM + 3], so = src_feats[sj * FEAT_DIM + 3];
                float rf = ref_feats[i * FEAT_DIM + 6], sf = src_feats[sj * FEAT_DIM + 6];
                de += re * se; nre += re * re; nse += se * se;
                d_o += ro * so; nro += ro * ro; nso += so * so;
                df += rf * sf; nrf += rf * rf; nsf += sf * sf;
            }
        }
        float sc = 0.38f * (de / std::sqrt(nre * nse)) +
                   0.40f * (d_o / std::sqrt(nro * nso)) +
                   0.22f * (df / std::sqrt(nrf * nsf));
        if (sc > best_corr) { best_corr = sc; best_lag = lag; }
    }

    constexpr float INF = 1e20f;
    std::vector<float> dp_prev(stride, INF), dp_curr(stride, INF), dp_prev2(stride, INF);
    std::vector<uint8_t> bt(ref_len * stride, 0);

    int start_lim = std::min(band, 24);
    for (int off = -start_lim; off <= start_lim; ++off) {
        int j = best_lag + off;
        if (j >= 0 && j < static_cast<int>(src_len)) {
            size_t slot = static_cast<size_t>(off + band);
            dp_prev[slot] = feat_dist(ref_feats, 0, src_feats, static_cast<size_t>(j)) + 0.015f * std::abs(off);
        }
    }

    const float pen_warp = 0.055f;
    for (uint64_t i = 1; i < ref_len; ++i) {
        int jc = best_lag + static_cast<int>(i);
        uint8_t rz = ref_zones[i];
        std::fill(dp_curr.begin(), dp_curr.end(), INF);
        for (int off = -band; off <= band; ++off) {
            int j = jc + off;
            if (j < 0 || j >= static_cast<int>(src_len)) continue;
            size_t ju = static_cast<size_t>(j);
            size_t slot = static_cast<size_t>(off + band);
            uint8_t sz = src_zones[ju];

            float ld = (rz == ZONE_SILENCE && sz == ZONE_SILENCE) ? 0.0f : feat_dist(ref_feats, i, src_feats, ju);
            if (rz == ZONE_CONSONANT && sz == ZONE_CONSONANT) ld *= 0.50f;
            else if ((rz == ZONE_CONSONANT && sz == ZONE_VOWEL) || (rz == ZONE_VOWEL && sz == ZONE_CONSONANT)) ld += 1.8f;
            else if ((rz == ZONE_SILENCE && sz == ZONE_VOWEL) || (rz == ZONE_VOWEL && sz == ZONE_SILENCE)) ld += 1.4f;

            float c_diag = dp_prev[slot] + ld;
            float c_skip_s = (slot >= 1) ? (dp_prev[slot - 1] + ld + pen_warp) : INF;
            float c_skip_r = (i >= 2 && slot + 1 < stride) ? (dp_prev2[slot + 1] + 2.0f * ld + pen_warp) : INF;
            if (sz == ZONE_CONSONANT) { c_skip_s += 1.2f; c_skip_r += 1.2f; }

            float best = c_diag; uint8_t mv = 1;
            if (c_skip_s < best) { best = c_skip_s; mv = 2; }
            if (c_skip_r < best) { best = c_skip_r; mv = 3; }
            if (best < INF * 0.5f) {
                dp_curr[slot] = best + 0.0004f * std::abs(off);
                bt[i * stride + slot] = mv;
            }
        }
        dp_prev2 = dp_prev;
        dp_prev = dp_curr;
    }

    size_t best_end = static_cast<size_t>(band);
    float best_cost = INF;
    for (int off = -band; off <= band; ++off) {
        size_t slot = static_cast<size_t>(off + band);
        float c = dp_prev[slot] + 0.002f * std::abs(off);
        if (c < best_cost) { best_cost = c; best_end = slot; }
    }

    std::vector<float> raw(ref_len, -1.0f);
    uint64_t ci = ref_len - 1;
    size_t cs = best_end;
    float max_src = static_cast<float>(src_len - 1);
    while (ci > 0) {
        int cur_off = static_cast<int>(cs) - band;
        float cj = std::clamp(static_cast<float>(best_lag + static_cast<int>(ci) + cur_off), 0.0f, max_src);
        raw[ci] = cj;
        uint8_t mv = bt[ci * stride + cs];
        if (mv == 1) { --ci; }
        else if (mv == 2) { --ci; if (cs > 0) --cs; }
        else if (mv == 3 && ci >= 2) { raw[ci - 1] = std::clamp(cj - 0.5f, 0.0f, max_src); ci -= 2; if (cs + 1 < stride) ++cs; }
        else { --ci; }
    }
    raw[0] = std::clamp(static_cast<float>(best_lag + static_cast<int>(cs) - band), 0.0f, max_src);
    for (uint64_t i = 1; i < ref_len; ++i) {
        if (raw[i] < 0.0f) raw[i] = std::clamp(raw[i - 1] + 1.0f, 0.0f, max_src);
    }

    std::vector<float> sm = raw;
    for (uint64_t vi = 0; vi < ref_len;) {
        if (ref_zones[vi] != ZONE_VOWEL) { ++vi; continue; }
        uint64_t vs = vi;
        while (vi < ref_len && ref_zones[vi] == ZONE_VOWEL) ++vi;
        if (vi - vs >= 8 && vi - vs <= 90) {
            float y0 = raw[vs], y1 = raw[vi - 1], sp = static_cast<float>(vi - 1 - vs);
            for (uint64_t k = vs; k < vi; ++k) {
                float u = static_cast<float>(k - vs) / sp;
                sm[k] = 0.60f * raw[k] + 0.40f * (y0 + u * (y1 - y0));
            }
        }
    }

    static constexpr float W[5] = {0.06f, 0.24f, 0.40f, 0.24f, 0.06f};
    std::vector<float> tmp(ref_len);
    for (uint64_t i = 0; i < ref_len; ++i) {
        float acc = 0, ws = 0;
        for (int d = -2; d <= 2; ++d) {
            int idx = std::clamp(static_cast<int>(i) + d, 0, static_cast<int>(ref_len - 1));
            acc += sm[idx] * W[d + 2];
            ws += W[d + 2];
        }
        tmp[i] = acc / ws;
    }

    for (uint64_t i = 0; i < ref_len; ++i) {
        float id_j = std::clamp(static_cast<float>(i), 0.0f, max_src);
        float mj = tmp[i];
        size_t si = static_cast<size_t>(std::clamp(mj, 0.0f, max_src));
        bool is_c = (ref_zones[i] == ZONE_CONSONANT || src_zones[si] == ZONE_CONSONANT);
        float alpha = is_c ? c_tight : v_tight;
        out_map_src[i] = id_j + alpha * (mj - id_j);
    }

    out_map_src[0] = std::clamp(out_map_src[0], 0.0f, max_src);
    for (uint64_t i = 1; i < ref_len; ++i) {
        float prev = out_map_src[i - 1];
        size_t pu = static_cast<size_t>(std::clamp(prev, 0.0f, max_src));
        float delta = out_map_src[i] - prev;
        delta = (src_zones[pu] == ZONE_CONSONANT) ? 1.0f : std::clamp(delta, 0.64f, 1.56f);
        out_map_src[i] = std::clamp(prev + delta, 0.0f, max_src);
    }
    return ref_len;
}

uint64_t nova_align_smooth_pitch(const float* raw_midi, size_t n, const uint8_t* zones, size_t zlen, float* out_midi, size_t olen) {
    if (n == 0 || zlen < n || olen < n) return 0;
    for (size_t i = 0; i < n; ++i) {
        if (zones[i] != ZONE_VOWEL || raw_midi[i] <= 0.0f) {
            out_midi[i] = 0.0f;
            continue;
        }
        float buf[5]; int cnt = 0;
        for (int d = -2; d <= 2; ++d) {
            int idx = static_cast<int>(i) + d;
            if (idx >= 0 && idx < static_cast<int>(n) && raw_midi[idx] > 24.0f && raw_midi[idx] < 108.0f) {
                buf[cnt++] = raw_midi[idx];
            }
        }
        if (cnt >= 2) {
            for (int a = 0; a < cnt; ++a) {
                for (int b = a + 1; b < cnt; ++b) {
                    if (buf[b] < buf[a]) std::swap(buf[a], buf[b]);
                }
            }
            out_midi[i] = buf[cnt / 2];
        } else {
            out_midi[i] = raw_midi[i];
        }
    }

    auto octave_dir = [](float delta, float tol) -> int {
        if (std::abs(delta - 12.0f) <= tol) return 1;
        if (std::abs(delta + 12.0f) <= tol) return -1;
        return 0;
    };
    auto match_harm_st = [](float abs_delta, float tol) -> float {
        static constexpr float HARM_ST[14] = {
            19.01955f, 24.00000f, 27.86314f, 31.01955f, 33.68826f, 36.00000f, 38.03910f,
            39.86314f, 41.51318f, 43.01955f, 44.40528f, 45.68826f, 46.88269f, 48.00000f
        };
        for (float h : HARM_ST) {
            if (std::abs(abs_delta - h) <= tol) return h;
        }
        return 0.0f;
    };
    auto shift_range = [&](size_t b, size_t e, float delta_st) {
        for (size_t k = b; k < e; ++k) {
            if (out_midi[k] > 0.0f) out_midi[k] = std::clamp(out_midi[k] + delta_st, 24.0f, 108.0f);
        }
    };
    auto piece_end = [&](size_t s, size_t run_e) {
        size_t cur = s + 1;
        while (cur < run_e && std::abs(out_midi[cur] - out_midi[cur - 1]) < 7.0f) ++cur;
        return cur;
    };
    auto mean_range = [&](size_t b, size_t e) {
        double acc = 0.0; size_t cnt = 0;
        for (size_t k = b; k < e; ++k) {
            if (out_midi[k] > 0.0f) { acc += out_midi[k]; ++cnt; }
        }
        return cnt ? static_cast<float>(acc / cnt) : 0.0f;
    };

    constexpr size_t MAX_EXC = 150, MAX_EDGE = 30, MAX_SPIKE = 20, MAX_ISL = 16, MAX_GAP = 60, REF_W = 16;
    for (int pass = 0; pass < 8; ++pass) {
        bool changed = false;
        for (size_t r = 0; r < n;) {
            if (out_midi[r] <= 0.0f) { ++r; continue; }
            size_t run_s = r;
            while (r < n && out_midi[r] > 0.0f) ++r;
            size_t run_e = r;

            size_t prev_s = run_s, prev_e = run_s;
            size_t cur_s = run_s, cur_e = piece_end(cur_s, run_e);
            while (cur_s < run_e) {
                size_t next_s = cur_e;
                size_t next_e = (next_s < run_e) ? piece_end(next_s, run_e) : run_e;
                bool has_prev = prev_e > prev_s;
                bool has_next = next_e > next_s;
                size_t cur_len = cur_e - cur_s;
                bool did_fix = false;

                if (has_prev && has_next) {
                    float leap_in = out_midi[cur_s] - out_midi[cur_s - 1];
                    float leap_out = out_midi[next_s] - out_midi[cur_e - 1];
                    int oi = octave_dir(leap_in, 3.5f);
                    int oo = octave_dir(leap_out, 3.5f);
                    if (cur_len <= MAX_EXC && oi != 0 && oo == -oi) {
                        shift_range(cur_s, cur_e, oi > 0 ? -12.0f : 12.0f);
                        changed = true; did_fix = true;
                    }
                    if (!did_fix) {
                        float flank = std::abs(out_midi[next_s] - out_midi[cur_s - 1]);
                        float abs_in = std::abs(leap_in);
                        bool opp = (leap_in > 0.0f && leap_out < 0.0f) || (leap_in < 0.0f && leap_out > 0.0f);
                        size_t slim = (abs_in >= 15.0f) ? MAX_EXC : MAX_SPIKE;
                        if (cur_len <= slim && abs_in >= 10.0f && opp && flank <= 3.0f) {
                            float hst = match_harm_st(abs_in, 0.5f);
                            if (hst > 0.0f) {
                                shift_range(cur_s, cur_e, leap_in > 0.0f ? -hst : hst);
                            } else {
                                float p0 = out_midi[cur_s - 1], p1 = out_midi[next_s];
                                float sp = static_cast<float>(cur_len + 1);
                                for (size_t k = 0; k < cur_len; ++k) {
                                    out_midi[cur_s + k] = p0 + (p1 - p0) * (static_cast<float>(k + 1) / sp);
                                }
                            }
                            changed = true; did_fix = true;
                        }
                    }
                } else if (!has_prev && has_next) {
                    size_t next_len = next_e - next_s;
                    int oo = octave_dir(out_midi[next_s] - out_midi[cur_e - 1], 1.5f);
                    if (cur_len <= MAX_EDGE && cur_len < next_len && oo != 0) {
                        shift_range(cur_s, cur_e, oo > 0 ? 12.0f : -12.0f);
                        changed = true; did_fix = true;
                    }
                } else if (has_prev && !has_next) {
                    size_t prev_len = prev_e - prev_s;
                    int oi = octave_dir(out_midi[cur_s] - out_midi[cur_s - 1], 1.5f);
                    if (cur_len <= MAX_EDGE && cur_len < prev_len && oi != 0) {
                        shift_range(cur_s, cur_e, oi > 0 ? -12.0f : 12.0f);
                        changed = true; did_fix = true;
                    }
                }
                prev_s = cur_s; prev_e = cur_e;
                cur_s = next_s; cur_e = next_e;
            }
        }

        size_t pr_s = 0, pr_e = 0, cr_s = 0, cr_e = 0;
        for (size_t scan = 0; scan < n;) {
            if (out_midi[scan] <= 0.0f) { ++scan; continue; }
            size_t ns = scan;
            while (scan < n && out_midi[scan] > 0.0f) ++scan;
            size_t ne = scan;
            if (pr_e > pr_s && cr_e > cr_s) {
                size_t ilen = cr_e - cr_s, plen = pr_e - pr_s, nlen = ne - ns;
                size_t gl = cr_s - pr_e, gr = ns - cr_e;
                if (ilen <= MAX_ISL && gl <= MAX_GAP && gr <= MAX_GAP && plen >= ilen * 2 && nlen >= ilen * 2) {
                    size_t lrs = (pr_e > REF_W && pr_e - REF_W > pr_s) ? (pr_e - REF_W) : pr_s;
                    size_t rre = std::min(ne, ns + REF_W);
                    float ml = mean_range(lrs, pr_e), mc = mean_range(cr_s, cr_e), mr = mean_range(ns, rre);
                    if (ml > 0.0f && mc > 0.0f && mr > 0.0f) {
                        if (std::abs((mc - 12.0f) - ml) <= 4.0f && std::abs((mc - 12.0f) - mr) <= 4.0f) {
                            shift_range(cr_s, cr_e, -12.0f); changed = true;
                        } else if (std::abs((mc + 12.0f) - ml) <= 4.0f && std::abs((mc + 12.0f) - mr) <= 4.0f) {
                            shift_range(cr_s, cr_e, 12.0f); changed = true;
                        }
                    }
                }
            }
            pr_s = cr_s; pr_e = cr_e; cr_s = ns; cr_e = ne;
        }
        if (!changed) break;
    }
    return n;
}

uint64_t nova_align_segment_blobs(
    const float* smooth_midi, size_t n,
    const uint8_t* zones, size_t zlen,
    const float* rms_db, size_t rlen,
    const float* onset_flux, size_t olen,
    float hop_sec,
    float* out_blobs, size_t out_len
) {
    size_t max_b = out_len / 8;
    if (n == 0 || max_b == 0 || zlen < n || rlen < n || olen < n) return 0;
    float hs = hop_sec > 0.0005f ? hop_sec : 0.005f;
    size_t count = 0;
    for (size_t i = 0; i < n && count < max_b;) {
        if (smooth_midi[i] <= 0.0f || zones[i] != ZONE_VOWEL) { ++i; continue; }
        size_t s = i;
        float sum = smooth_midi[i]; size_t cnt = 1; ++i;
        while (i < n) {
            float m = smooth_midi[i];
            if (m <= 0.0f || zones[i] != ZONE_VOWEL) break;
            float c = sum / static_cast<float>(cnt);
            if (std::abs(m - c) >= 0.85f && cnt >= 6) {
                if (i + 1 >= n || smooth_midi[i + 1] <= 0.0f || std::abs(smooth_midi[i + 1] - c) >= 0.80f) break;
            }
            if (cnt >= 16 && onset_flux[i] >= 2.6f) break;
            sum += m; ++cnt; ++i;
        }
        size_t e = i;
        if (e - s < 6) continue;
        size_t len = e - s;
        float mean = sum / static_cast<float>(len);
        float mid_t = static_cast<float>(len - 1) * 0.5f;
        float num = 0, den = 1e-6f, rms_acc = 0;
        for (size_t k = 0; k < len; ++k) {
            float t = static_cast<float>(k) - mid_t;
            float dy = (smooth_midi[s + k] - mean) * 100.0f;
            num += t * dy; den += t * t; rms_acc += rms_db[s + k];
        }
        float slope = num / den;
        float drift = std::clamp(slope * static_cast<float>(len), -200.0f, 200.0f);
        float rsq = 0, prev_r = 0; size_t zc = 0;
        for (size_t k = 0; k < len; ++k) {
            float r = (smooth_midi[s + k] - mean) * 100.0f - slope * (static_cast<float>(k) - mid_t);
            rsq += r * r;
            if (k > 0 && ((prev_r < 0 && r >= 0) || (prev_r > 0 && r <= 0))) ++zc;
            prev_r = r;
        }
        float vdepth = std::clamp(std::sqrt(rsq / static_cast<float>(len)) * 1.4142135f, 0.0f, 150.0f);
        float dur = static_cast<float>(len) * hs;
        float vhz = (dur > 0.12f && vdepth >= 8.0f) ? (static_cast<float>(zc) * 0.5f / dur) : 0.0f;
        if (vhz < 3.0f || vhz > 9.5f) vhz = 0.0f;
        float* b = out_blobs + count * 8;
        b[0] = static_cast<float>(s); b[1] = static_cast<float>(e); b[2] = mean;
        b[3] = drift; b[4] = vhz; b[5] = vdepth; b[6] = rms_acc / static_cast<float>(len); b[7] = 1.0f;
        ++count;
    }
    return count;
}

uint64_t nova_align_segment_chords(
    const float* chroma, size_t clen, uint64_t num_frames,
    const float* rms_db, size_t rlen,
    const uint8_t* zones, size_t zlen,
    int32_t key_root_pc, int32_t key_scale_kind,
    float* out_chords, size_t out_len
) {
    size_t max_c = out_len / 8;
    if (num_frames < 8 || max_c == 0 || clen < num_frames * 12 || rlen < num_frames || zlen < num_frames) return 0;
    std::vector<int> codes(num_frames, -1);
    std::vector<float> confs(num_frames, 0.0f);

    for (uint64_t f = 0; f < num_frames; ++f) {
        if (zones[f] == 0) continue;
        float avg[12] = {};
        uint64_t w0 = f >= 3 ? f - 3 : 0, w1 = std::min(num_frames, f + 4);
        for (uint64_t k = w0; k < w1; ++k) for (int b = 0; b < 12; ++b) avg[b] += chroma[k * 12 + b];
        float nsq = 0; for (int b = 0; b < 12; ++b) nsq += avg[b] * avg[b];
        if (nsq < 1e-7f) continue;
        float inv = 1.0f / std::sqrt(nsq);
        int best = -1; float bsc = -1e9f;
        for (int r = 0; r < 12; ++r) {
            bool rik = is_in_scale(r, key_root_pc, key_scale_kind);
            for (int q = 0; q < 10; ++q) {
                uint16_t mask = chord_mask(q);
                float dot = 0, tnsq = 0, off = 0; int tik = 0, tot = 0;
                for (int s = 0; s < 12; ++s) {
                    int pc = mod12(r + s);
                    float cv = avg[pc] * inv;
                    if (mask & (1u << s)) {
                        float w = (s == 0) ? 1.35f : (s == 7 ? 1.05f : 1.0f);
                        dot += cv * w; tnsq += w * w; ++tot;
                        if (is_in_scale(pc, key_root_pc, key_scale_kind)) ++tik;
                    } else off += cv;
                }
                float pen = (q >= 3 && q <= 5) ? 0.035f : (q >= 6 ? 0.045f : 0.0f);
                float kb = (rik && tik == tot) ? 0.06f : (rik ? 0.02f : 0.0f);
                float sc = (dot / std::sqrt(tnsq)) - 0.14f * off - pen + kb;
                if (sc > bsc) { bsc = sc; best = (r << 8) | q; }
            }
        }
        codes[f] = best;
        confs[f] = std::clamp(bsc, 0.0f, 1.0f);
    }

    for (uint64_t i = 0; i < num_frames;) {
        int c = codes[i]; uint64_t j = i + 1;
        while (j < num_frames && codes[j] == c) ++j;
        if (c >= 0 && (j - i) < 16 && i > 0 && codes[i - 1] >= 0) {
            for (uint64_t m = i; m < j; ++m) codes[m] = codes[i - 1];
        }
        i = j;
    }

    size_t cnt = 0;
    for (uint64_t i = 0; i < num_frames && cnt < max_c;) {
        int c = codes[i]; if (c < 0) { ++i; continue; }
        uint64_t s = i, strums = 0; float ca = 0, ra = 0;
        while (i < num_frames && codes[i] == c) {
            ca += confs[i]; ra += rms_db[i];
            if (zones[i] == 2 && (i == s || zones[i - 1] != 2)) ++strums;
            ++i;
        }
        if (i - s < 16) continue;
        float lf = static_cast<float>(i - s);
        float* o = out_chords + cnt * 8;
        o[0] = static_cast<float>(s); o[1] = static_cast<float>(i);
        o[2] = static_cast<float>(c >> 8); o[3] = static_cast<float>(c & 0xFF);
        o[4] = ca / lf; o[5] = ra / lf; o[6] = static_cast<float>(strums); o[7] = 1.0f;
        ++cnt;
    }
    return cnt;
}

float nova_align_score_comp_region(float in_key_ratio, float mean_lag_ms, float snr_db, float peak_lin) {
    float ps = std::clamp(in_key_ratio, 0.0f, 1.0f) * 100.0f;
    float ks = std::clamp(1.0f - std::abs(mean_lag_ms) / 140.0f, 0.0f, 1.0f) * 100.0f;
    float ss = std::clamp(snr_db / 36.0f, 0.0f, 1.0f) * 100.0f;
    float hs = (peak_lin >= 0.995f) ? 25.0f : (peak_lin < 0.015f ? 15.0f : 100.0f);
    return std::clamp(0.45f * ps + 0.35f * ks + 0.12f * ss + 0.08f * hs, 0.0f, 100.0f);
}

uint64_t nova_align_extract_chord_notes(const float* log_spec, size_t spec_len, uint64_t max_notes,
                                        float* out_notes, size_t out_len) {
    constexpr size_t POLY_LEN = 240;
    size_t lim = std::min<size_t>(max_notes, 6);
    if (lim == 0 || spec_len < POLY_LEN || out_len < lim * 2) return 0;

    float res[POLY_LEN];
    float max_v = 0.0f;
    for (size_t i = 0; i < POLY_LEN; ++i) {
        res[i] = std::max(0.0f, log_spec[i]);
        if (res[i] > max_v) max_v = res[i];
    }
    if (max_v < 1e-5f) return 0;

    static constexpr size_t HARM_OFF[6] = {0, 48, 76, 96, 111, 124};
    static constexpr float HARM_W[6] = {1.00f, 0.72f, 0.54f, 0.40f, 0.30f, 0.22f};

    float fm[6] = {}, fe[6] = {};
    size_t n_found = 0;
    float top_sal = 0.0f;
    constexpr size_t SEARCH_BINS = 192;

    while (n_found < lim) {
        size_t best_b = 0;
        float best_sal = 0.0f;
        for (size_t b = 0; b < SEARCH_BINS; ++b) {
            float f0 = res[b];
            if (f0 < max_v * 0.09f) continue;
            if ((b > 0 && res[b - 1] > f0) || (b + 1 < SEARCH_BINS && res[b + 1] > f0)) continue;
            float sal = 0.35f * f0;
            for (int h = 0; h < 6; ++h) {
                size_t hb = b + HARM_OFF[h];
                if (hb < POLY_LEN) {
                    float pk = res[hb];
                    if (hb > 0 && res[hb - 1] > pk) pk = res[hb - 1];
                    if (hb + 1 < POLY_LEN && res[hb + 1] > pk) pk = res[hb + 1];
                    sal += pk * HARM_W[h];
                }
            }
            if (sal > best_sal) { best_sal = sal; best_b = b; }
        }
        if (best_sal <= 1e-5f) break;
        if (n_found == 0) top_sal = best_sal;
        else if (best_sal < top_sal * 0.22f) break;

        float rb = static_cast<float>(best_b);
        if (best_b > 0 && best_b + 1 < SEARCH_BINS) {
            float y0 = res[best_b - 1], y1 = res[best_b], y2 = res[best_b + 1];
            float den = 2.0f * (2.0f * y1 - y2 - y0);
            if (std::abs(den) > 1e-6f) rb += std::clamp((y2 - y0) / den, -0.5f, 0.5f);
        }
        float midi = 36.0f + rb * 0.25f;

        bool dup = false;
        for (size_t d = 0; d < n_found; ++d) {
            if (std::abs(fm[d] - midi) < 0.65f) { dup = true; break; }
        }
        float base_e = res[best_b];
        for (int h = 0; h < 6; ++h) {
            size_t hb = best_b + HARM_OFF[h];
            if (hb < POLY_LEN) {
                float cut = (h == 0) ? (base_e * 1.15f) : (base_e * HARM_W[h] * 0.85f);
                size_t lo = hb >= 2 ? hb - 2 : 0;
                size_t hi = std::min(POLY_LEN - 1, hb + 2);
                for (size_t k = lo; k <= hi; ++k) {
                    size_t dist = (k > hb) ? (k - hb) : (hb - k);
                    float att = (dist == 0) ? 1.0f : (dist == 1 ? 0.72f : 0.35f);
                    res[k] = std::max(0.0f, res[k] - cut * att);
                }
            }
        }
        if (!dup) {
            fm[n_found] = midi;
            fe[n_found] = std::clamp(best_sal / top_sal, 0.0f, 1.0f);
            ++n_found;
        }
    }

    for (size_t a = 0; a < n_found; ++a) {
        for (size_t b = a + 1; b < n_found; ++b) {
            if (fm[b] < fm[a]) { std::swap(fm[a], fm[b]); std::swap(fe[a], fe[b]); }
        }
    }
    for (size_t i = 0; i < n_found; ++i) {
        out_notes[i * 2] = fm[i];
        out_notes[i * 2 + 1] = fe[i];
    }
    return n_found;
}

} // extern "C"
