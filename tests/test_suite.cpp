// Independent Ruthless Audio, DSP, MIDI, Persistence & CLAP 1.2 QA Suite for NOVA Align
// Owned by @qa-verifier. Read-only against real audio samples on disk.

#include "dsp_engine.h"
#include "shared_sync.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace nova_align;

namespace {

static constexpr float PI_F = 3.14159265358979323846f;

struct SignalHygiene {
    bool has_nan_inf = false;
    float peak = 0.0f;
    float max_step = 0.0f;
    float p999_step = 0.0f;
    int hard_clicks = 0;
    float rms_db = -120.0f;
};

SignalHygiene inspect_signal_hygiene(const std::vector<float>& x) {
    SignalHygiene h;
    if (x.empty()) return h;
    double sum_sq = 0.0;
    std::vector<float> steps;
    steps.reserve(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        float v = x[i];
        if (!std::isfinite(v)) {
            h.has_nan_inf = true;
            continue;
        }
        float av = std::fabs(v);
        if (av > h.peak) h.peak = av;
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
        if (i > 0 && std::isfinite(x[i - 1])) {
            float d = std::fabs(v - x[i - 1]);
            if (d > h.max_step) h.max_step = d;
            steps.push_back(d);
            // Detect true isolated splice/crossfade click: sharp jump > 0.28 flanked by smooth waveform
            if (d > 0.28f && i >= 2 && i + 2 < x.size()) {
                float d_prev = std::fabs(x[i - 1] - x[i - 2]);
                float d_next = std::fabs(x[i + 1] - x[i]);
                if (d_prev < 0.04f && d_next < 0.04f) {
                    h.hard_clicks++;
                }
            }
        }
    }
    double rms = std::sqrt(sum_sq / static_cast<double>(x.size()));
    h.rms_db = 20.0f * std::log10(static_cast<float>(rms) + 1e-9f);
    if (!steps.empty()) {
        size_t idx = std::min(steps.size() - 1, static_cast<size_t>(steps.size() * 0.999));
        std::nth_element(steps.begin(), steps.begin() + idx, steps.end());
        h.p999_step = steps[idx];
    }
    return h;
}

float rms_db_range(const std::vector<float>& x, int64_t s0, int64_t s1) {
    s0 = std::max<int64_t>(0, s0);
    s1 = std::min<int64_t>(static_cast<int64_t>(x.size()), s1);
    if (s1 <= s0) return -120.0f;
    double acc = 0.0;
    for (int64_t i = s0; i < s1; ++i) {
        double v = x[static_cast<size_t>(i)];
        acc += v * v;
    }
    return 20.0f * std::log10(static_cast<float>(std::sqrt(acc / static_cast<double>(s1 - s0))) + 1e-9f);
}

// Compute 5ms frame RMS envelope (linear)
std::vector<float> frame_envelope(const std::vector<float>& x, int hop = HOP_SAMPLES) {
    int n = static_cast<int>(x.size()) / hop;
    std::vector<float> env(std::max(0, n), 0.0f);
    for (int f = 0; f < n; ++f) {
        double s = 0.0;
        int base = f * hop;
        for (int k = 0; k < hop; ++k) {
            double v = x[static_cast<size_t>(base + k)];
            s += v * v;
        }
        env[static_cast<size_t>(f)] = static_cast<float>(std::sqrt(s / hop));
    }
    return env;
}

// Independent sliding-window phrase/syllable envelope lag measurement (mean & p90 abs lag in ms)
struct IndependentLagStats {
    float mean_abs_lag_ms = 0.0f;
    float p90_abs_lag_ms = 0.0f;
    float zero_lag_corr = 0.0f;
    int active_windows = 0;
};

IndependentLagStats measure_independent_phrase_lag(const std::vector<float>& guide,
                                                   const std::vector<float>& target,
                                                   float max_lag_ms = 180.0f,
                                                   size_t max_samples = 0) {
    IndependentLagStats st;
    auto eg = frame_envelope(guide);
    auto et = frame_envelope(target);
    int n = static_cast<int>(std::min(eg.size(), et.size()));
    if (max_samples > 0) {
        n = std::min(n, static_cast<int>(max_samples / HOP_SAMPLES));
    }
    if (n < 40) return st;

    // Global zero-lag correlation on active frames
    float g_max = *std::max_element(eg.begin(), eg.begin() + n);
    float t_max = *std::max_element(et.begin(), et.begin() + n);
    float thresh_g = std::max(0.008f, g_max * 0.08f);
    float thresh_t = std::max(0.008f, t_max * 0.08f);

    double dot = 0.0, ng = 0.0, nt = 0.0;
    for (int i = 0; i < n; ++i) {
        if (eg[i] > thresh_g || et[i] > thresh_t) {
            dot += static_cast<double>(eg[i]) * et[i];
            ng += static_cast<double>(eg[i]) * eg[i];
            nt += static_cast<double>(et[i]) * et[i];
        }
    }
    if (ng > 1e-12 && nt > 1e-12) {
        st.zero_lag_corr = static_cast<float>(dot / std::sqrt(ng * nt));
    }

    // Sliding 1.0s windows (200 frames, step 100 frames = 0.5s) for syllable/phrase lag
    const int win = 200;
    const int step = 100;
    const int max_lag_f = static_cast<int>(std::round(max_lag_ms / (HOP_SEC * 1000.0f)));
    std::vector<float> lags;

    for (int start = 0; start + win <= n; start += step) {
        float w_energy_g = 0.0f, w_energy_t = 0.0f;
        for (int k = 0; k < win; ++k) {
            w_energy_g += eg[start + k] * eg[start + k];
            w_energy_t += et[start + k] * et[start + k];
        }
        float rms_g = std::sqrt(w_energy_g / win);
        float rms_t = std::sqrt(w_energy_t / win);
        if (rms_g < thresh_g || rms_t < thresh_t) continue;

        int best_lag = 0;
        double best_corr = -1.0;
        for (int lag = -max_lag_f; lag <= max_lag_f; ++lag) {
            double c = 0.0, a = 0.0, b = 0.0;
            for (int k = 0; k < win; ++k) {
                int ig = start + k;
                int it = ig + lag;
                if (it < 0 || it >= n) continue;
                c += static_cast<double>(eg[ig]) * et[it];
                a += static_cast<double>(eg[ig]) * eg[ig];
                b += static_cast<double>(et[it]) * et[it];
            }
            if (a > 1e-12 && b > 1e-12) {
                double r = c / std::sqrt(a * b);
                if (r > best_corr) {
                    best_corr = r;
                    best_lag = lag;
                }
            }
        }
        if (best_corr >= 0.45) {
            // Parabolic subsample refinement
            float refined = static_cast<float>(best_lag);
            lags.push_back(std::fabs(refined) * HOP_SEC * 1000.0f);
        }
    }

    st.active_windows = static_cast<int>(lags.size());
    if (!lags.empty()) {
        double sum = 0.0;
        for (float v : lags) sum += v;
        st.mean_abs_lag_ms = static_cast<float>(sum / lags.size());
        std::sort(lags.begin(), lags.end());
        size_t p90_i = std::min(lags.size() - 1, static_cast<size_t>(std::floor(0.90 * (lags.size() - 1))));
        st.p90_abs_lag_ms = lags[p90_i];
    }
    return st;
}

// Synthesize a realistic vowel (harmonic stack with gentle formant shaping)
void add_synth_vowel(std::vector<float>& buf, double start_sec, double dur_sec,
                     double f0_hz, float amp, double vib_rate_hz = 0.0, double vib_depth_cents = 0.0) {
    int64_t s0 = static_cast<int64_t>(start_sec * SAMPLE_RATE);
    int64_t len = static_cast<int64_t>(dur_sec * SAMPLE_RATE);
    double phase = 0.0;
    for (int64_t i = 0; i < len; ++i) {
        int64_t idx = s0 + i;
        if (idx < 0 || idx >= static_cast<int64_t>(buf.size())) continue;
        double t = static_cast<double>(i) / SAMPLE_RATE;
        double env = 1.0;
        if (t < 0.020) env = 0.5 - 0.5 * std::cos(PI_F * t / 0.020);
        if (dur_sec - t < 0.025) env *= 0.5 - 0.5 * std::cos(PI_F * (dur_sec - t) / 0.025);
        double f_inst = f0_hz;
        if (vib_depth_cents > 0.0 && vib_rate_hz > 0.0) {
            double cents = vib_depth_cents * std::sin(2.0 * PI_F * vib_rate_hz * t);
            f_inst *= std::pow(2.0, cents / 1200.0);
        }
        phase += 2.0 * PI_F * f_inst / SAMPLE_RATE;
        double sig = 0.0;
        // 8 harmonics weighted roughly like an "ah" vowel formant envelope
        static const double H_W[8] = {1.0, 0.72, 0.85, 0.65, 0.45, 0.30, 0.18, 0.10};
        for (int h = 1; h <= 8; ++h) {
            sig += H_W[h - 1] * std::sin(phase * h);
        }
        buf[static_cast<size_t>(idx)] += static_cast<float>(amp * env * (sig / 3.2));
    }
}

// Synthesize high-frequency unvoiced consonant burst ("T" plosive or "S" sibilant)
void add_synth_consonant(std::vector<float>& buf, double start_sec, double dur_sec,
                         float amp, uint32_t seed, bool plosive_t) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    int64_t s0 = static_cast<int64_t>(start_sec * SAMPLE_RATE);
    int64_t len = static_cast<int64_t>(dur_sec * SAMPLE_RATE);
    float prev1 = 0.0f, prev2 = 0.0f;
    for (int64_t i = 0; i < len; ++i) {
        int64_t idx = s0 + i;
        if (idx < 0 || idx >= static_cast<int64_t>(buf.size())) continue;
        float t = static_cast<float>(i) / SAMPLE_RATE;
        float u = static_cast<float>(i) / std::max<int64_t>(1, len - 1);
        float env = plosive_t
                        ? (u < 0.15f ? (u / 0.15f) : std::exp(-5.0f * (u - 0.15f)))
                        : std::sin(PI_F * u);
        float n = dist(rng);
        // 2nd-order high-pass emphasis (>4 kHz sibilant/plosive brightness)
        float hp = n - 1.4f * prev1 + 0.55f * prev2;
        prev2 = prev1;
        prev1 = n;
        (void)t;
        buf[static_cast<size_t>(idx)] += amp * env * hp * 0.55f;
    }
}

// Synthesize breath intake (1.0 - 3.0 kHz soft bandpassed noise)
void add_synth_breath(std::vector<float>& buf, double start_sec, double dur_sec, float amp, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    int64_t s0 = static_cast<int64_t>(start_sec * SAMPLE_RATE);
    int64_t len = static_cast<int64_t>(dur_sec * SAMPLE_RATE);
    float lp = 0.0f, hp_prev = 0.0f;
    for (int64_t i = 0; i < len; ++i) {
        int64_t idx = s0 + i;
        if (idx < 0 || idx >= static_cast<int64_t>(buf.size())) continue;
        float u = static_cast<float>(i) / std::max<int64_t>(1, len - 1);
        float env = std::sin(PI_F * u);
        float n = dist(rng);
        // Bandpass-ish breath noise
        lp = 0.72f * lp + 0.28f * n;
        float bp = lp - 0.65f * hp_prev;
        hp_prev = lp;
        buf[static_cast<size_t>(idx)] += amp * env * bp * 2.2f;
    }
}

// Measure high-frequency (>3kHz via first-diff) energy center-of-mass & width (ms) in a window
struct BurstStats {
    double center_ms = 0.0;
    double width_ms = 0.0;
    double hf_energy = 0.0;
    double total_energy = 0.0;
};

BurstStats measure_hf_burst(const std::vector<float>& x, double win_start_sec, double win_end_sec) {
    BurstStats b;
    int64_t s0 = std::max<int64_t>(1, static_cast<int64_t>(win_start_sec * SAMPLE_RATE));
    int64_t s1 = std::min<int64_t>(static_cast<int64_t>(x.size()), static_cast<int64_t>(win_end_sec * SAMPLE_RATE));
    if (s1 <= s0) return b;

    const int bin_n = 48; // 1 ms bins
    int n_bins = static_cast<int>((s1 - s0) / bin_n);
    std::vector<double> bin_hf(std::max(0, n_bins), 0.0);
    double peak_bin = 0.0;
    for (int bi = 0; bi < n_bins; ++bi) {
        double ehf = 0.0, etot = 0.0;
        int64_t base = s0 + static_cast<int64_t>(bi) * bin_n;
        for (int k = 0; k < bin_n; ++k) {
            float v = x[static_cast<size_t>(base + k)];
            float d = v - x[static_cast<size_t>(base + k - 1)];
            ehf += static_cast<double>(d) * d;
            etot += static_cast<double>(v) * v;
        }
        bin_hf[static_cast<size_t>(bi)] = ehf;
        b.hf_energy += ehf;
        b.total_energy += etot;
        if (ehf > peak_bin) peak_bin = ehf;
    }
    if (peak_bin <= 1e-12) return b;
    double num = 0.0, den = 0.0;
    int active_bins = 0;
    for (int bi = 0; bi < n_bins; ++bi) {
        if (bin_hf[static_cast<size_t>(bi)] >= peak_bin * 0.08) {
            double t_ms = (static_cast<double>(s0 + static_cast<int64_t>(bi) * bin_n + bin_n / 2) / SAMPLE_RATE) * 1000.0;
            num += t_ms * bin_hf[static_cast<size_t>(bi)];
            den += bin_hf[static_cast<size_t>(bi)];
            active_bins++;
        }
    }
    if (den > 0.0) b.center_ms = num / den;
    b.width_ms = static_cast<double>(active_bins); // 1 ms per bin
    return b;
}

// Scale degree check helper (for MIDI & pitch accuracy verification)
bool is_pc_in_scale(int pc, int root_pc, int scale_kind) {
    int rel = ((pc - root_pc) % 12 + 12) % 12;
    switch (scale_kind) {
        case SCALE_MAJOR:
            return rel == 0 || rel == 2 || rel == 4 || rel == 5 || rel == 7 || rel == 9 || rel == 11;
        case SCALE_MINOR:
            return rel == 0 || rel == 2 || rel == 3 || rel == 5 || rel == 7 || rel == 8 || rel == 10;
        case SCALE_HARMONIC_MINOR:
            return rel == 0 || rel == 2 || rel == 3 || rel == 5 || rel == 7 || rel == 8 || rel == 11;
        default:
            return true;
    }
}

float nearest_scale_midi_err_cents(float midi, int root_pc, int scale_kind) {
    float best = 1e9f;
    int base = static_cast<int>(std::floor(midi)) - 2;
    for (int m = base; m <= base + 5; ++m) {
        int pc = ((m % 12) + 12) % 12;
        if (!is_pc_in_scale(pc, root_pc, scale_kind)) continue;
        float err = std::fabs((midi - static_cast<float>(m)) * 100.0f);
        if (err < best) best = err;
    }
    return best;
}

// Parse Standard MIDI File (.mid) bytes rigorously
struct MidiValidation {
    bool valid_header = false;
    bool valid_track = false;
    bool has_eot = false;
    bool has_tempo = false;
    uint16_t format = 0;
    uint16_t num_tracks = 0;
    uint16_t ppq = 0;
    double bpm = 0.0;
    int note_ons = 0;
    int note_offs = 0;
    int in_key_notes = 0;
    std::vector<int> pitches;
    std::string error;
};

MidiValidation parse_and_validate_midi(const std::string& path, int root_pc, int scale_kind) {
    MidiValidation mv;
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        mv.error = "Cannot open file";
        return mv;
    }
    std::vector<uint8_t> d((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (d.size() < 22) {
        mv.error = "File too small";
        return mv;
    }
    auto rd16 = [&](size_t p) -> uint16_t {
        return static_cast<uint16_t>((d[p] << 8) | d[p + 1]);
    };
    auto rd32 = [&](size_t p) -> uint32_t {
        return (static_cast<uint32_t>(d[p]) << 24) |
               (static_cast<uint32_t>(d[p + 1]) << 16) |
               (static_cast<uint32_t>(d[p + 2]) << 8) |
               static_cast<uint32_t>(d[p + 3]);
    };
    if (std::memcmp(d.data(), "MThd", 4) != 0 || rd32(4) != 6) {
        mv.error = "Invalid MThd header";
        return mv;
    }
    mv.format = rd16(8);
    mv.num_tracks = rd16(10);
    mv.ppq = rd16(12);
    mv.valid_header = (mv.num_tracks >= 1 && mv.ppq > 0 && (mv.format == 0 || mv.format == 1));

    size_t pos = 14;
    if (pos + 8 > d.size() || std::memcmp(d.data() + pos, "MTrk", 4) != 0) {
        mv.error = "Missing MTrk header";
        return mv;
    }
    uint32_t trk_len = rd32(pos + 4);
    pos += 8;
    if (pos + trk_len > d.size()) {
        mv.error = "MTrk length exceeds file size";
        return mv;
    }
    mv.valid_track = true;
    size_t end = pos + trk_len;

    auto read_vlq = [&](size_t& p) -> uint32_t {
        uint32_t val = 0;
        for (int i = 0; i < 4 && p < end; ++i) {
            uint8_t b = d[p++];
            val = (val << 7) | (b & 0x7Fu);
            if ((b & 0x80u) == 0) break;
        }
        return val;
    };

    uint8_t running_status = 0;
    while (pos < end) {
        (void)read_vlq(pos); // delta time
        if (pos >= end) break;
        uint8_t st = d[pos];
        if (st & 0x80u) {
            pos++;
            if (st < 0xF0u) running_status = st;
        } else {
            st = running_status;
        }

        if (st == 0xFFu) {
            if (pos >= end) break;
            uint8_t meta_type = d[pos++];
            uint32_t mlen = read_vlq(pos);
            if (pos + mlen > end) {
                mv.error = "Truncated meta event";
                return mv;
            }
            if (meta_type == 0x51u && mlen == 3) {
                uint32_t us = (static_cast<uint32_t>(d[pos]) << 16) |
                              (static_cast<uint32_t>(d[pos + 1]) << 8) |
                              static_cast<uint32_t>(d[pos + 2]);
                if (us > 0) {
                    mv.bpm = 60000000.0 / static_cast<double>(us);
                    mv.has_tempo = true;
                }
            } else if (meta_type == 0x2Fu && mlen == 0) {
                mv.has_eot = true;
            }
            pos += mlen;
        } else if (st == 0xF0u || st == 0xF7u) {
            uint32_t slen = read_vlq(pos);
            pos += slen;
        } else {
            uint8_t hi = st & 0xF0u;
            if (hi == 0x90u) {
                if (pos + 2 > end) break;
                uint8_t pitch = d[pos++];
                uint8_t vel = d[pos++];
                if (vel > 0) {
                    mv.note_ons++;
                    mv.pitches.push_back(pitch);
                    if (is_pc_in_scale(pitch % 12, root_pc, scale_kind)) mv.in_key_notes++;
                } else {
                    mv.note_offs++;
                }
            } else if (hi == 0x80u) {
                if (pos + 2 > end) break;
                pos += 2;
                mv.note_offs++;
            } else if (hi == 0xC0u || hi == 0xD0u) {
                pos += 1;
            } else {
                pos += 2;
            }
        }
    }
    return mv;
}

// ---------------------------------------------------------------------------
// Minimal CLAP 1.2 ABI definitions for dlopen lifecycle verification
// ---------------------------------------------------------------------------
extern "C" {
struct qa_clap_version_t { uint32_t major, minor, revision; };
struct qa_clap_plugin_entry_t {
    qa_clap_version_t clap_version;
    bool (*init)(const char* plugin_path);
    void (*deinit)(void);
    const void* (*get_factory)(const char* factory_id);
};
struct qa_clap_plugin_descriptor_t {
    qa_clap_version_t clap_version;
    const char *id, *name, *vendor, *url, *manual_url, *support_url, *version, *description;
    const char* const* features;
};
struct qa_clap_host_t {
    qa_clap_version_t clap_version;
    void* host_data;
    const char *name, *vendor, *url, *version;
    const void* (*get_extension)(const qa_clap_host_t*, const char*);
    void (*request_restart)(const qa_clap_host_t*);
    void (*request_process)(const qa_clap_host_t*);
    void (*request_callback)(const qa_clap_host_t*);
};
struct qa_clap_event_header_t {
    uint32_t size, time;
    uint16_t space_id, type;
    uint32_t flags;
};
struct qa_clap_event_transport_t {
    qa_clap_event_header_t header;
    uint32_t flags;
    int64_t song_pos_beats, song_pos_seconds;
    double tempo, tempo_inc;
    int64_t loop_start_beats, loop_end_beats, loop_start_seconds, loop_end_seconds;
    int64_t bar_start;
    int32_t bar_number;
    uint16_t tsig_num, tsig_denom;
};
struct qa_clap_audio_buffer_t {
    float** data32;
    double** data64;
    uint32_t channel_count, latency;
    uint64_t constant_mask;
};
struct qa_clap_process_t {
    int64_t steady_time;
    uint32_t frames_count;
    const qa_clap_event_transport_t* transport;
    const qa_clap_audio_buffer_t* audio_inputs;
    qa_clap_audio_buffer_t* audio_outputs;
    uint32_t audio_inputs_count, audio_outputs_count;
    const void* in_events;
    const void* out_events;
};
struct qa_clap_plugin_t {
    const qa_clap_plugin_descriptor_t* desc;
    void* plugin_data;
    bool (*init)(const qa_clap_plugin_t*);
    void (*destroy)(const qa_clap_plugin_t*);
    bool (*activate)(const qa_clap_plugin_t*, double, uint32_t, uint32_t);
    void (*deactivate)(const qa_clap_plugin_t*);
    bool (*start_processing)(const qa_clap_plugin_t*);
    void (*stop_processing)(const qa_clap_plugin_t*);
    void (*reset)(const qa_clap_plugin_t*);
    int32_t (*process)(const qa_clap_plugin_t*, const qa_clap_process_t*);
    const void* (*get_extension)(const qa_clap_plugin_t*, const char*);
    void (*on_main_thread)(const qa_clap_plugin_t*);
};
struct qa_clap_factory_t {
    uint32_t (*get_plugin_count)(const void*);
    const qa_clap_plugin_descriptor_t* (*get_plugin_descriptor)(const void*, uint32_t);
    const qa_clap_plugin_t* (*create_plugin)(const void*, const qa_clap_host_t*, const char*);
};
struct qa_clap_audio_port_info_t {
    uint32_t id;
    char name[256];
    uint32_t flags, channel_count;
    const char* port_type;
    uint32_t in_place_pair;
};
struct qa_clap_audio_ports_t {
    uint32_t (*count)(const qa_clap_plugin_t*, bool);
    bool (*get)(const qa_clap_plugin_t*, uint32_t, bool, qa_clap_audio_port_info_t*);
};
struct qa_clap_istream_t {
    void* ctx;
    int64_t (*read)(const qa_clap_istream_t*, void*, uint64_t);
};
struct qa_clap_ostream_t {
    void* ctx;
    int64_t (*write)(const qa_clap_ostream_t*, const void*, uint64_t);
};
struct qa_clap_state_t {
    bool (*save)(const qa_clap_plugin_t*, const qa_clap_ostream_t*);
    bool (*load)(const qa_clap_plugin_t*, const qa_clap_istream_t*);
};
struct qa_clap_gui_t {
    bool (*is_api_supported)(const qa_clap_plugin_t*, const char*, bool);
    bool (*get_preferred_api)(const qa_clap_plugin_t*, const char**, bool*);
    bool (*create)(const qa_clap_plugin_t*, const char*, bool);
    void (*destroy)(const qa_clap_plugin_t*);
    bool (*set_scale)(const qa_clap_plugin_t*, double);
    bool (*get_size)(const qa_clap_plugin_t*, uint32_t*, uint32_t*);
    bool (*can_resize)(const qa_clap_plugin_t*);
    bool (*get_resize_hints)(const qa_clap_plugin_t*, void*);
    bool (*adjust_size)(const qa_clap_plugin_t*, uint32_t*, uint32_t*);
    bool (*set_size)(const qa_clap_plugin_t*, uint32_t, uint32_t);
    bool (*set_parent)(const qa_clap_plugin_t*, const void*);
    bool (*set_transient)(const qa_clap_plugin_t*, const void*);
    void (*suggest_title)(const qa_clap_plugin_t*, const char*);
    bool (*show)(const qa_clap_plugin_t*);
    bool (*hide)(const qa_clap_plugin_t*);
};
} // extern "C"

struct MemStream {
    std::vector<uint8_t> data;
    size_t pos = 0;
};
int64_t mem_write(const qa_clap_ostream_t* s, const void* buf, uint64_t sz) {
    auto* m = static_cast<MemStream*>(s->ctx);
    const auto* b = static_cast<const uint8_t*>(buf);
    m->data.insert(m->data.end(), b, b + sz);
    return static_cast<int64_t>(sz);
}
int64_t mem_read(const qa_clap_istream_t* s, void* buf, uint64_t sz) {
    auto* m = static_cast<MemStream*>(s->ctx);
    size_t avail = (m->pos < m->data.size()) ? (m->data.size() - m->pos) : 0;
    size_t n = std::min<size_t>(avail, static_cast<size_t>(sz));
    if (n > 0) {
        std::memcpy(buf, m->data.data() + m->pos, n);
        m->pos += n;
    }
    return static_cast<int64_t>(n);
}

int g_failures = 0;
int g_passes = 0;

void check_assert(bool cond, const std::string& label, const std::string& detail = "") {
    if (cond) {
        g_passes++;
        std::cout << "  [PASS] " << label;
        if (!detail.empty()) std::cout << " (" << detail << ")";
        std::cout << "\n";
    } else {
        g_failures++;
        std::cout << "  [FAIL] " << label;
        if (!detail.empty()) std::cout << " (" << detail << ")";
        std::cout << "\n";
    }
}

} // namespace

int main() {
    std::filesystem::create_directories("/tmp/nova-align-qa");
    const char* env_emerge = std::getenv("NOVA_ALIGN_SAMPLE_DIR");
    const char* env_vox = std::getenv("NOVA_ALIGN_VOX_DIR");
    const std::string emerge_dir = env_emerge ? (std::string(env_emerge) + "/") : "";
    const std::string vox_dir = env_vox ? (std::string(env_vox) + "/") : "";

    std::cout << "=================================================================\n";
    std::cout << "  NOVA ALIGN — INDEPENDENT RUTHLESS QA VERIFICATION SUITE\n";
    std::cout << "=================================================================\n";

    // =========================================================================
    // GATE 1: FULL-LENGTH EMERGE 5 VOCAL TRACKS (Verse + Build + Drop ~60s!)
    // =========================================================================
    std::cout << "\n[GATE 1] Real Emerge 5 Vocal Tracks (Full ~60s Verse+Build+Drop)\n";
    {
        Session sess;
        sess.title = "Emerge Full Vocals QA";
        sess.bpm = 134.0;
        parse_key_string("F#m", sess.key_root_pc, sess.scale_kind);

        std::vector<std::string> files = {
            emerge_dir + "Vox - Center Lead-13.wav",
            emerge_dir + "Vox - Double L-4.wav",
            emerge_dir + "Vox - Double R-3.wav",
            emerge_dir + "Vox - Falsetto L-4.wav",
            emerge_dir + "Vox - Falsetto R-4.wav",
        };
        for (size_t i = 0; i < files.size(); ++i) {
            if (!std::filesystem::exists(files[i])) continue;
            Take tk;
            tk.id = sess.next_take_id++;
            tk.name = std::filesystem::path(files[i]).stem().string();
            tk.source_wav_path = files[i];
            tk.is_guide = (i == 0);
            tk.breath_gain_db = (i == 0) ? 0.0f : -6.0f;
            tk.match_guide_tail = (i != 0);
            tk.consonant_tightness = 0.96f;
            tk.vowel_tightness = 0.82f;
            std::string err;
            bool ok = load_audio_file_mono_48k(files[i], tk.raw_audio, &err);
            check_assert(ok && tk.raw_audio.size() > SAMPLE_RATE * 30,
                         "Loaded full-length " + tk.name,
                         std::to_string(static_cast<int>(tk.raw_audio.size() / SAMPLE_RATE)) + "s");
            analyze_take(tk, sess.key_root_pc, sess.scale_kind);
            sess.takes.push_back(std::move(tk));
        }

        auto t0 = std::chrono::steady_clock::now();
        align_and_render_session(sess, false);
        auto t1 = std::chrono::steady_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "  Full 60s 5-take parallel align+render: " << std::fixed << std::setprecision(1) << elapsed_ms << " ms\n";

        const Take& guide = sess.takes[0];
        for (size_t i = 0; i < sess.takes.size(); ++i) {
            const Take& tk = sess.takes[i];
            auto hyg = inspect_signal_hygiene(tk.rendered_audio);
            std::ostringstream hs;
            hs << "peak=" << std::setprecision(3) << hyg.peak
               << " max_step=" << hyg.max_step
               << " hard_clicks=" << hyg.hard_clicks;
            check_assert(!hyg.has_nan_inf && hyg.peak < 0.99f && hyg.hard_clicks == 0,
                         "Signal hygiene " + tk.name, hs.str());

            if (i > 0) {
                size_t eval_len = std::min(guide.raw_audio.size(), tk.raw_audio.size());
                auto ind_before = measure_independent_phrase_lag(guide.raw_audio, tk.raw_audio, 180.0f, eval_len);
                auto ind_after = measure_independent_phrase_lag(guide.raw_audio, tk.rendered_audio, 180.0f, eval_len);
                std::ostringstream ms;
                ms << std::fixed << std::setprecision(1)
                   << "engine_lag " << tk.metrics.before_lag_ms << "->" << tk.metrics.after_lag_ms
                   << "ms | ind_mean " << ind_before.mean_abs_lag_ms << "->" << ind_after.mean_abs_lag_ms
                   << "ms | ind_p90 " << ind_before.p90_abs_lag_ms << "->" << ind_after.p90_abs_lag_ms
                   << "ms | corr " << std::setprecision(3) << ind_before.zero_lag_corr << "->" << ind_after.zero_lag_corr
                   << " (wins=" << ind_after.active_windows << ")";
                std::cout << "  METRIC [" << tk.name << "] " << ms.str() << "\n";

                // Strict gate: real tight lag reduction (< 20 ms on vocal doubles, < 25 ms on falsetto)
                bool is_double = (tk.name.find("Double") != std::string::npos);
                float max_allowed_ind = is_double ? 20.0f : 25.0f;
                check_assert(ind_after.mean_abs_lag_ms <= max_allowed_ind &&
                             ind_after.mean_abs_lag_ms < ind_before.mean_abs_lag_ms &&
                             ind_after.zero_lag_corr >= ind_before.zero_lag_corr,
                             "Tight alignment on " + tk.name, ms.str());
                // If take is shorter than guide, verify tail beyond take end stays silent (no smeared vowel drone!)
                if (tk.raw_audio.size() + SAMPLE_RATE * 2 < tk.rendered_audio.size()) {
                    float post_rms = rms_db_range(tk.rendered_audio,
                                                  static_cast<int64_t>(tk.raw_audio.size() + SAMPLE_RATE),
                                                  static_cast<int64_t>(tk.rendered_audio.size()));
                    std::ostringstream ps;
                    ps << std::fixed << std::setprecision(1) << "post_end_rms=" << post_rms << "dBFS";
                    check_assert(post_rms < -42.0f, "No frozen-tail smear past short clip end on " + tk.name, ps.str());
                }
            }
            save_wav_24bit_48k("/tmp/nova-align-qa/emerge_" + tk.name + ".wav", tk.rendered_audio);
        }

        // Test MIDI export on full real Emerge vocal lead (when NOVA_ALIGN_SAMPLE_DIR is set)
        if (!sess.takes.empty()) {
            std::string mid_path = "/tmp/nova-align-qa/emerge_lead.mid";
            std::string merr;
            bool mok = export_take_to_midi(sess, 0, mid_path, &merr);
            auto mv = parse_and_validate_midi(mid_path, sess.key_root_pc, sess.scale_kind);
            std::ostringstream midi_ss;
            midi_ss << "bpm=" << std::setprecision(2) << mv.bpm
                    << " notes=" << mv.note_ons << "/" << mv.note_offs
                    << " in_key=" << mv.in_key_notes << "/" << mv.note_ons
                    << " ppq=" << mv.ppq;
            check_assert(mok && mv.valid_header && mv.valid_track && mv.has_eot && mv.has_tempo &&
                         std::fabs(mv.bpm - 134.0) < 0.2 && mv.note_ons >= 10 && mv.note_ons == mv.note_offs,
                         "Vocal MIDI export valid SMF & 134 BPM", midi_ss.str());
        } else {
            std::cout << "  (Skipped optional real-sample Gate 1; set NOVA_ALIGN_SAMPLE_DIR to enable)\n";
        }
    }

    // =========================================================================
    // GATE 2: SYNTHETIC 60ms / 150ms / 220ms LATE "T"/"S" ENDINGS & CONSONANT PRESERVATION
    // =========================================================================
    std::cout << "\n[GATE 2] Synthetic 60ms / 150ms / 220ms Late 'T'/'S' Endings & Consonant Fidelity\n";
    {
        const double total_sec = 4.0;
        const size_t N = static_cast<size_t>(total_sec * SAMPLE_RATE);

        // Guide phrase:
        // Syllable 1: vowel 0.40..0.95s + sharp "T" plosive at 0.98..1.015s (35ms)
        // Syllable 2: vowel 1.60..2.25s + crisp "S" sibilant at 2.27..2.39s (120ms)
        Take guide;
        guide.id = 1;
        guide.name = "SynthGuide";
        guide.is_guide = true;
        guide.breath_gain_db = 0.0f;
        guide.raw_audio.assign(N, 0.0f);
        add_synth_vowel(guide.raw_audio, 0.40, 0.55, 220.0, 0.55f);
        add_synth_consonant(guide.raw_audio, 0.98, 0.035, 0.48f, 1001, true);
        add_synth_vowel(guide.raw_audio, 1.60, 0.65, 246.94, 0.55f);
        add_synth_consonant(guide.raw_audio, 2.27, 0.120, 0.42f, 2002, false);
        analyze_take(guide, 9, SCALE_MINOR);

        // Self-contained synthetic Vocal MIDI export check (runs on every Linux machine!)
        {
            Session ms;
            ms.bpm = 128.0;
            ms.key_root_pc = 9;
            ms.scale_kind = SCALE_MINOR;
            ms.takes.push_back(guide);
            std::string smid = "/tmp/nova-align-qa/synth_vocal.mid";
            std::string smerr;
            bool ok_m = export_take_to_midi(ms, 0, smid, &smerr);
            auto smv = parse_and_validate_midi(smid, 9, SCALE_MINOR);
            check_assert(ok_m && smv.valid_header && smv.valid_track && smv.has_eot && smv.has_tempo &&
                         std::fabs(smv.bpm - 128.0) < 0.2 && smv.note_ons >= 2 && smv.note_ons == smv.note_offs,
                         "Synthetic Vocal MIDI export valid SMF & 128 BPM");
        }

        auto g_t = measure_hf_burst(guide.raw_audio, 0.94, 1.08);
        auto g_s = measure_hf_burst(guide.raw_audio, 2.23, 2.45);

        const double lags_ms[3] = {60.0, 150.0, 220.0};
        for (double lag_ms : lags_ms) {
            double lag_s = lag_ms / 1000.0;
            Session s;
            s.bpm = 128.0;
            s.key_root_pc = 9;
            s.scale_kind = SCALE_MINOR;
            s.takes.push_back(guide);

            Take dub;
            dub.id = 2;
            dub.name = "SynthDub_" + std::to_string(static_cast<int>(lag_ms)) + "ms";
            dub.is_guide = false;
            dub.consonant_tightness = 0.98f;
            dub.vowel_tightness = 0.88f;
            dub.sibilant_duck_db = 0.0f; // measure pure consonant preservation without ducking
            dub.breath_gain_db = 0.0f;
            dub.match_guide_tail = false;
            dub.raw_audio.assign(N, 0.0f);
            // Dub starts vowel slightly late (0.3*lag) and finishes vowel + T/S late by full lag_s!
            add_synth_vowel(dub.raw_audio, 0.40 + 0.25 * lag_s, 0.55 + 0.75 * lag_s, 220.0, 0.55f);
            add_synth_consonant(dub.raw_audio, 0.98 + lag_s, 0.035, 0.48f, 1001, true);
            add_synth_vowel(dub.raw_audio, 1.60 + 0.25 * lag_s, 0.65 + 0.75 * lag_s, 246.94, 0.55f);
            add_synth_consonant(dub.raw_audio, 2.27 + lag_s, 0.120, 0.42f, 2002, false);
            analyze_take(dub, 9, SCALE_MINOR);
            s.takes.push_back(std::move(dub));

            auto raw_t = measure_hf_burst(s.takes[1].raw_audio, 0.94, 1.35);
            auto raw_s = measure_hf_burst(s.takes[1].raw_audio, 2.23, 2.75);

            align_and_render_session(s, false);

            auto out_t = measure_hf_burst(s.takes[1].rendered_audio, 0.90, 1.35);
            auto out_s = measure_hf_burst(s.takes[1].rendered_audio, 2.15, 2.75);
            auto raw_hyg = inspect_signal_hygiene(s.takes[1].raw_audio);
            auto hyg = inspect_signal_hygiene(s.takes[1].rendered_audio);

            double t_err_before = std::fabs(raw_t.center_ms - g_t.center_ms);
            double t_err_after = std::fabs(out_t.center_ms - g_t.center_ms);
            double s_err_before = std::fabs(raw_s.center_ms - g_s.center_ms);
            double s_err_after = std::fabs(out_s.center_ms - g_s.center_ms);
            double t_width_ratio = out_t.width_ms / std::max(1.0, raw_t.width_ms);
            double s_width_ratio = out_s.width_ms / std::max(1.0, raw_s.width_ms);
            double s_hf_ratio = out_s.hf_energy / std::max(1e-9, raw_s.hf_energy);
            int added_clicks = std::max(0, hyg.hard_clicks - raw_hyg.hard_clicks);

            std::ostringstream ss;
            ss << std::fixed << "T_lag " << std::setprecision(1) << t_err_before << "->" << t_err_after << "ms"
               << " (w_ratio=" << std::setprecision(2) << t_width_ratio << ")"
               << " | S_lag " << std::setprecision(1) << s_err_before << "->" << s_err_after << "ms"
               << " (w_ratio=" << std::setprecision(2) << s_width_ratio
               << ", hf_keep=" << s_hf_ratio << ")"
               << " | peak=" << hyg.peak << " added_clicks=" << added_clicks;
            check_assert(t_err_after < 8.0 && s_err_after < 8.0 &&
                         t_width_ratio >= 0.65 && t_width_ratio <= 1.35 &&
                         s_width_ratio >= 0.70 && s_width_ratio <= 1.30 &&
                         s_hf_ratio >= 0.45 &&
                         !hyg.has_nan_inf && hyg.peak < 0.99f && added_clicks == 0,
                         "Synthetic +" + std::to_string(static_cast<int>(lag_ms)) + "ms T/S lock & crispness",
                         ss.str());
            save_wav_24bit_48k("/tmp/nova-align-qa/synth_" + std::to_string(static_cast<int>(lag_ms)) + "ms.wav",
                               s.takes[1].rendered_audio);
        }
    }

    // =========================================================================
    // GATE 3: BREATH TAMER & MATCH GUIDE TAIL GATE (Real Breathy.wav + Synthetic)
    // =========================================================================
    std::cout << "\n[GATE 3] Breath Tamer & Match Guide Tail Gate\n";
    {
        // 3a. Synthetic controlled Breath + Lingering Tail
        const size_t N = SAMPLE_RATE * 3;
        Take g;
        g.id = 1; g.name = "BreathGuide"; g.is_guide = true; g.breath_gain_db = 0.0f;
        g.raw_audio.assign(N, 0.0f);
        add_synth_breath(g.raw_audio, 0.30, 0.45, 0.25f, 3003);
        add_synth_vowel(g.raw_audio, 0.85, 0.85, 220.0, 0.55f); // ends at 1.70s
        analyze_take(g, 9, SCALE_MINOR);

        // Test Match Guide Tail Gate with BOTH align_enabled=true (standard double) AND align_enabled=false!
        Take d_off, d_on, d_on_unwarped;
        d_off.id = 2; d_off.name = "BreathDubOff"; d_off.is_guide = false;
        d_off.align_enabled = true;
        d_off.breath_gain_db = 0.0f;
        d_off.match_guide_tail = false;
        d_off.sibilant_duck_db = 0.0f;
        d_off.raw_audio.assign(N, 0.0f);
        add_synth_breath(d_off.raw_audio, 0.30, 0.45, 0.25f, 3003);
        add_synth_vowel(d_off.raw_audio, 0.85, 1.15, 220.0, 0.55f); // lingers to 2.00s (+300ms past guide!)
        analyze_take(d_off, 9, SCALE_MINOR);
        align_take_to_guide(d_off, g);

        d_on = d_off;
        d_on.id = 3; d_on.name = "BreathDubOn";
        d_on.breath_gain_db = -14.0f;
        d_on.match_guide_tail = true;

        Take d_off_unwarped = d_off;
        d_off_unwarped.align_enabled = false;
        d_off_unwarped.match_guide_tail = false;

        d_on_unwarped = d_on;
        d_on_unwarped.align_enabled = false;

        render_take(d_off, &g, 9, SCALE_MINOR);
        render_take(d_on, &g, 9, SCALE_MINOR);
        render_take(d_off_unwarped, &g, 9, SCALE_MINOR);
        render_take(d_on_unwarped, &g, 9, SCALE_MINOR);

        float tail_db_off = rms_db_range(d_off.rendered_audio, static_cast<int64_t>(1.80 * SAMPLE_RATE), static_cast<int64_t>(1.98 * SAMPLE_RATE));
        float tail_db_on  = rms_db_range(d_on.rendered_audio,  static_cast<int64_t>(1.80 * SAMPLE_RATE), static_cast<int64_t>(1.98 * SAMPLE_RATE));
        float tail_db_off_unw = rms_db_range(d_off_unwarped.rendered_audio, static_cast<int64_t>(1.80 * SAMPLE_RATE), static_cast<int64_t>(1.98 * SAMPLE_RATE));
        float tail_db_unw = rms_db_range(d_on_unwarped.rendered_audio, static_cast<int64_t>(1.80 * SAMPLE_RATE), static_cast<int64_t>(1.98 * SAMPLE_RATE));
        float tail_atten = tail_db_off - tail_db_on;
        float tail_atten_unw = tail_db_off_unw - tail_db_unw;

        std::ostringstream ts, tsu;
        ts << std::fixed << std::setprecision(1) << "tail_off=" << tail_db_off
           << "dB tail_on=" << tail_db_on << "dB atten=" << tail_atten << "dB";
        tsu << std::fixed << std::setprecision(1) << "tail_off_unw=" << tail_db_off_unw
            << "dB tail_on_unw=" << tail_db_unw << "dB atten=" << tail_atten_unw << "dB";
        check_assert(tail_atten >= 8.0f, "Match Guide Tail Gate (aligned double)", ts.str());
        check_assert(tail_atten_unw >= 8.0f, "Match Guide Tail Gate (unwarped double, align_enabled=false)", tsu.str());

        // 3b. Real Breathy.wav breath tamer check (exact frame center alignment: f*HOP + FFT_SIZE/2)
        std::string breathy_wav = vox_dir + "Breathy.wav";
        if (std::filesystem::exists(breathy_wav)) {
            Take b0, b1;
            load_audio_file_mono_48k(breathy_wav, b0.raw_audio);
            b0.name = "BreathyRaw"; b0.align_enabled = false; b0.breath_gain_db = 0.0f; b0.sibilant_duck_db = 0.0f; b0.match_guide_tail = false;
            analyze_take(b0, 0, SCALE_MINOR);
            b1 = b0;
            b1.breath_gain_db = -18.0f;
            render_take(b0, nullptr, 0, SCALE_MINOR);
            render_take(b1, nullptr, 0, SCALE_MINOR);

            int bframes = 0;
            double e0 = 0.0, e1 = 0.0;
            for (int f = 0; f < b0.num_frames; ++f) {
                if (b0.zones[static_cast<size_t>(f)] == ZONE_BREATH) {
                    bframes++;
                    int64_t s0 = static_cast<int64_t>(f) * HOP_SAMPLES + FFT_SIZE / 2;
                    int64_t s1 = std::min<int64_t>(static_cast<int64_t>(b0.rendered_audio.size()), s0 + HOP_SAMPLES);
                    for (int64_t s = s0; s < s1; ++s) {
                        e0 += static_cast<double>(b0.rendered_audio[s]) * b0.rendered_audio[s];
                        e1 += static_cast<double>(b1.rendered_audio[s]) * b1.rendered_audio[s];
                    }
                }
            }
            float real_atten = 10.0f * std::log10(static_cast<float>((e0 + 1e-12) / (e1 + 1e-12)));
            auto hyg = inspect_signal_hygiene(b1.rendered_audio);
            std::ostringstream rs;
            rs << std::fixed << std::setprecision(1) << "breath_frames=" << bframes << " atten=" << real_atten
               << "dB peak=" << std::setprecision(3) << hyg.peak;
            check_assert(bframes > 0 && real_atten >= 10.0f && !hyg.has_nan_inf && hyg.peak < 0.99f,
                         "Real Breathy.wav Breath Tamer (-18dB)", rs.str());
        }
    }

    // =========================================================================
    // GATE 4: PITCH CORRECTION, VIBRATO FLATTEN VS INJECT, GLIDE & +3rd/+5th/+Oct HARMONIES
    // =========================================================================
    std::cout << "\n[GATE 4] Pitch Accuracy, Vibrato Flatten/Inject, Glide & +3rd/+5th/+Oct Harmonies\n";
    {
        // 4a. Synthetic out-of-tune vocal (+35 cents sharp off A3=220 Hz, MIDI 57.35, with +/-26c 5.5Hz vibrato)
        const size_t N = SAMPLE_RATE * 2;
        Take src;
        src.id = 1; src.name = "PitchSynth"; src.is_guide = true; src.align_enabled = false;
        src.breath_gain_db = 0.0f; src.sibilant_duck_db = 0.0f; src.match_guide_tail = false;
        src.raw_audio.assign(N, 0.0f);
        double f_sharp = 220.0 * std::pow(2.0, 35.0 / 1200.0);
        add_synth_vowel(src.raw_audio, 0.25, 1.40, f_sharp, 0.55f, 5.5, 26.0);
        analyze_take(src, 9, SCALE_MINOR); // A minor -> A3 (57) is tonic!

        // Measure raw pitch error & vibrato depth
        auto measure_f0_stats = [](const std::vector<float>& audio, int root_pc, int scale_kind,
                                   double t0, double t1) {
            Take tmp;
            tmp.raw_audio = audio;
            analyze_take(tmp, root_pc, scale_kind);
            int f0 = static_cast<int>(t0 / HOP_SEC);
            int f1 = std::min(tmp.num_frames, static_cast<int>(t1 / HOP_SEC));
            std::vector<float> vals;
            for (int f = f0; f < f1; ++f) {
                if (tmp.voiced_conf[f] > 0.45f && tmp.raw_midi[f] > 30.0f) {
                    vals.push_back(tmp.raw_midi[f]);
                }
            }
            struct Res { float med_midi = 0, mean_err_c = 999, std_c = 0; int n = 0; } r;
            r.n = static_cast<int>(vals.size());
            if (vals.empty()) return r;
            std::vector<float> sorted = vals;
            std::sort(sorted.begin(), sorted.end());
            r.med_midi = sorted[sorted.size() / 2];
            double mean = std::accumulate(vals.begin(), vals.end(), 0.0) / vals.size();
            double var = 0.0, err_sum = 0.0;
            for (float v : vals) {
                double d = (v - mean) * 100.0;
                var += d * d;
                err_sum += nearest_scale_midi_err_cents(v, root_pc, scale_kind);
            }
            r.std_c = static_cast<float>(std::sqrt(var / vals.size()));
            r.mean_err_c = static_cast<float>(err_sum / vals.size());
            return r;
        };

        auto raw_st = measure_f0_stats(src.raw_audio, 9, SCALE_MINOR, 0.40, 1.50);

        // Pitch correct 100% + flatten vibrato 0%
        Take flat = src;
        flat.pitch_correct_pct = 100.0f;
        flat.pitch_drift_pct = 100.0f;
        flat.vibrato_scale_pct = 0.0f;
        render_take(flat, nullptr, 9, SCALE_MINOR);
        auto flat_st = measure_f0_stats(flat.rendered_audio, 9, SCALE_MINOR, 0.40, 1.50);
        auto flat_hyg = inspect_signal_hygiene(flat.rendered_audio);

        std::ostringstream ps;
        ps << "med_midi " << std::setprecision(2) << raw_st.med_midi << "->" << flat_st.med_midi
           << " | err_c " << std::setprecision(1) << raw_st.mean_err_c << "->" << flat_st.mean_err_c
           << "c | vib_std " << raw_st.std_c << "->" << flat_st.std_c << "c";
        check_assert(flat_st.mean_err_c < 12.0f && flat_st.std_c < raw_st.std_c * 0.55f &&
                     !flat_hyg.has_nan_inf && flat_hyg.peak < 0.99f,
                     "Pitch snap 100% + Vibrato flatten 0%", ps.str());

        // Organic vibrato injection on top of flattened pitch
        Take vib = flat;
        vib.vib_add_depth_c = 38.0f;
        vib.vib_add_rate_hz = 5.5f;
        vib.vib_add_delay_ms = 60.0f;
        render_take(vib, nullptr, 9, SCALE_MINOR);
        auto vib_st = measure_f0_stats(vib.rendered_audio, 9, SCALE_MINOR, 0.50, 1.50);
        std::ostringstream vs;
        vs << "flat_std=" << std::setprecision(1) << flat_st.std_c << "c -> injected_std=" << vib_st.std_c << "c";
        check_assert(vib_st.std_c > flat_st.std_c + 12.0f && vib_st.std_c >= 16.0f,
                     "Organic vibrato injection measurable depth", vs.str());

        // +3rd, +5th, +Oct harmonies with auto_formant_harmony
        struct HarmCase { int32_t mode; const char* name; float expected_st; };
        HarmCase cases[3] = {
            {HARM_THIRD_UP, "+3rd (A->C)", 3.0f},
            {HARM_FIFTH_UP, "+5th (A->E)", 7.0f},
            {HARM_OCTAVE_UP, "+Oct (A->A4)", 12.0f},
        };
        for (const auto& hc : cases) {
            Take h = flat;
            h.harmony_mode = hc.mode;
            h.auto_formant_harmony = true;
            render_take(h, nullptr, 9, SCALE_MINOR);
            auto h_st = measure_f0_stats(h.rendered_audio, 9, SCALE_MINOR, 0.40, 1.50);
            auto hyg = inspect_signal_hygiene(h.rendered_audio);
            float actual_shift = h_st.med_midi - flat_st.med_midi;
            std::ostringstream hs;
            hs << "shift=" << std::setprecision(2) << actual_shift << "st (exp " << hc.expected_st
               << "st) | peak=" << std::setprecision(3) << hyg.peak << " clicks=" << hyg.hard_clicks;
            check_assert(std::fabs(actual_shift - hc.expected_st) < 0.45f &&
                         !hyg.has_nan_inf && hyg.peak < 0.99f && hyg.hard_clicks == 0,
                         std::string("Harmony ") + hc.name + " + auto-formant", hs.str());
        }

        // 4b. Real Singing Melody.wav pitch correction & MIDI export check
        std::string sing_wav = vox_dir + "Singing Melody.wav";
        if (std::filesystem::exists(sing_wav)) {
            Session ss;
            ss.bpm = 120.0;
            parse_key_string("Cm", ss.key_root_pc, ss.scale_kind);
            Take tk;
            tk.id = 1; tk.name = "SingingMelody"; tk.is_guide = true; tk.align_enabled = false;
            tk.breath_gain_db = 0.0f; tk.sibilant_duck_db = 0.0f; tk.match_guide_tail = false;
            load_audio_file_mono_48k(sing_wav, tk.raw_audio);
            analyze_take(tk, ss.key_root_pc, ss.scale_kind);
            auto before_s = measure_f0_stats(tk.raw_audio, ss.key_root_pc, ss.scale_kind, 0.5, 12.0);
            tk.pitch_correct_pct = 90.0f;
            tk.pitch_transition_pct = 45.0f;
            render_take(tk, nullptr, ss.key_root_pc, ss.scale_kind);
            auto after_s = measure_f0_stats(tk.rendered_audio, ss.key_root_pc, ss.scale_kind, 0.5, 12.0);
            auto hyg = inspect_signal_hygiene(tk.rendered_audio);
            std::ostringstream rs;
            rs << "err_c " << std::setprecision(1) << before_s.mean_err_c << "->" << after_s.mean_err_c
               << "c | blobs=" << tk.blobs.size() << " peak=" << std::setprecision(3) << hyg.peak;
            check_assert(after_s.mean_err_c < before_s.mean_err_c && !hyg.has_nan_inf && hyg.peak < 0.99f,
                         "Real Singing Melody.wav pitch correction & glide", rs.str());
        }
    }

    // =========================================================================
    // GATE 5: REAL EMERGE GUITAR POLY, BASS MONO, PUNK SHOUTS, TALKING & PHASE LOCK
    // =========================================================================
    std::cout << "\n[GATE 5] Real Emerge Guitar Poly, Bass Mono, vox_samples & Sub-Sample Phase Lock\n";
    {
        // 5a. Emerge Guitar Poly + MIDI Export
        Session gsess;
        gsess.bpm = 134.0;
        parse_key_string("F#m", gsess.key_root_pc, gsess.scale_kind);
        std::vector<std::string> gfiles = {emerge_dir + "Live Guitar-7.wav", emerge_dir + "Live Guitar-8.wav"};
        for (size_t i = 0; i < gfiles.size(); ++i) {
            if (!std::filesystem::exists(gfiles[i])) continue;
            Take tk;
            tk.id = gsess.next_take_id++;
            tk.name = std::filesystem::path(gfiles[i]).stem().string();
            tk.track_mode = infer_track_mode(tk.name);
            tk.is_guide = (i == 0);
            tk.phase_lock_enabled = (i > 0);
            load_audio_file_mono_48k(gfiles[i], tk.raw_audio);
            if (tk.raw_audio.size() > static_cast<size_t>(SAMPLE_RATE * 24)) {
                tk.raw_audio.resize(static_cast<size_t>(SAMPLE_RATE * 24));
            }
            analyze_take(tk, gsess.key_root_pc, gsess.scale_kind);
            gsess.takes.push_back(std::move(tk));
        }
        if (gsess.takes.size() >= 2) {
            if (!gsess.takes[1].chords.empty()) gsess.takes[1].chords[0].pitch_shift_st = 2.0f;
            align_and_render_session(gsess, false);
            auto hyg = inspect_signal_hygiene(gsess.takes[1].rendered_audio);
            check_assert(gsess.takes[0].track_mode == TrackMode::GuitarPoly &&
                         !gsess.takes[0].chords.empty() &&
                         !hyg.has_nan_inf && hyg.peak < 0.99f && hyg.hard_clicks == 0,
                         "Real Emerge Guitar Poly chords + stretch",
                         "chords=" + std::to_string(gsess.takes[0].chords.size()) +
                         " peak=" + std::to_string(hyg.peak));

            std::string gmid = "/tmp/nova-align-qa/emerge_guitar.mid";
            bool gmok = export_take_to_midi(gsess, 0, gmid);
            auto gmv = parse_and_validate_midi(gmid, gsess.key_root_pc, gsess.scale_kind);
            std::ostringstream gms;
            gms << "bpm=" << std::setprecision(1) << gmv.bpm << " notes=" << gmv.note_ons << "/" << gmv.note_offs;
            check_assert(gmok && gmv.valid_header && gmv.valid_track && gmv.has_eot &&
                         std::fabs(gmv.bpm - 134.0) < 0.2 && gmv.note_ons >= 3 && gmv.note_ons == gmv.note_offs,
                         "Guitar Poly Chords MIDI export", gms.str());
        }

        // 5b. Emerge Bass Mono
        Session bsess;
        bsess.bpm = 134.0;
        parse_key_string("F#m", bsess.key_root_pc, bsess.scale_kind);
        std::vector<std::string> bfiles = {emerge_dir + "Live Bass-5.wav", emerge_dir + "Live Bass-6.wav"};
        for (size_t i = 0; i < bfiles.size(); ++i) {
            if (!std::filesystem::exists(bfiles[i])) continue;
            Take tk;
            tk.id = bsess.next_take_id++;
            tk.name = std::filesystem::path(bfiles[i]).stem().string();
            tk.track_mode = infer_track_mode(tk.name);
            tk.is_guide = (i == 0);
            tk.phase_lock_enabled = (i > 0);
            load_audio_file_mono_48k(bfiles[i], tk.raw_audio);
            if (tk.raw_audio.size() > static_cast<size_t>(SAMPLE_RATE * 24)) {
                tk.raw_audio.resize(static_cast<size_t>(SAMPLE_RATE * 24));
            }
            analyze_take(tk, bsess.key_root_pc, bsess.scale_kind);
            bsess.takes.push_back(std::move(tk));
        }
        if (bsess.takes.size() >= 2) {
            align_and_render_session(bsess, false);
            auto hyg = inspect_signal_hygiene(bsess.takes[1].rendered_audio);
            int low_blobs = 0;
            for (const auto& bl : bsess.takes[0].blobs) if (bl.orig_midi < 52.0f) low_blobs++;
            check_assert(bsess.takes[0].track_mode == TrackMode::BassMono &&
                         low_blobs > 0 && !hyg.has_nan_inf && hyg.peak < 0.99f && hyg.hard_clicks == 0,
                         "Real Emerge Bass Mono low-F0 + align",
                         "low_blobs=" + std::to_string(low_blobs) + " peak=" + std::to_string(hyg.peak));
        }

        // 5c. Punk Shouts & Talking robustness
        for (const char* fname : {"Punk Shouts.wav", "Talking.wav"}) {
            std::string p = vox_dir + fname;
            if (!std::filesystem::exists(p)) continue;
            Take tk;
            tk.name = fname; tk.align_enabled = false; tk.pitch_correct_pct = 50.0f;
            load_audio_file_mono_48k(p, tk.raw_audio);
            analyze_take(tk, 0, SCALE_MINOR);
            render_take(tk, nullptr, 0, SCALE_MINOR);
            auto raw_hyg = inspect_signal_hygiene(tk.raw_audio);
            auto hyg = inspect_signal_hygiene(tk.rendered_audio);
            int added_clicks = std::max(0, hyg.hard_clicks - raw_hyg.hard_clicks);
            check_assert(!hyg.has_nan_inf && hyg.peak < 0.99f && added_clicks == 0,
                         std::string("Real vox_samples robustness: ") + fname,
                         "peak=" + std::to_string(hyg.peak) + " added_clicks=" + std::to_string(added_clicks));
        }

        // 5d. Sub-Sample Phase Lock Accuracy (< 0.05 ms residual & polarity recovery corr > 0.99)
        Take di, amp;
        di.id = 1; di.is_guide = true; amp.id = 2; amp.phase_lock_enabled = true;
        di.raw_audio.resize(SAMPLE_RATE * 2);
        amp.raw_audio.resize(SAMPLE_RATE * 2);
        const float delay_samples = 31.4f; // +0.654167 ms
        const float expected_ms = delay_samples * 1000.0f / SAMPLE_RATE;
        for (int i = 0; i < SAMPLE_RATE * 2; ++i) {
            float t = static_cast<float>(i) / SAMPLE_RATE;
            auto sig = [](float tt) {
                return 0.40f * std::sin(2.0f * PI_F * 110.0f * tt)
                     + 0.25f * std::sin(2.0f * PI_F * 220.0f * tt)
                     + 0.15f * std::sin(2.0f * PI_F * 330.0f * tt)
                     + 0.08f * std::sin(2.0f * PI_F * 587.33f * tt);
            };
            di.raw_audio[i] = sig(t);
            amp.raw_audio[i] = -sig((static_cast<float>(i) - delay_samples) / SAMPLE_RATE);
        }
        amp.rendered_audio = amp.raw_audio;
        apply_subsample_phase_lock(amp, di);
        auto m_after = measure_alignment_metrics(di, amp, true);
        float residual_ms = std::fabs(std::fabs(amp.phase_shift_ms) - expected_ms);
        std::ostringstream phs;
        phs << "detected=" << std::setprecision(4) << amp.phase_shift_ms << "ms (exp +/-" << expected_ms
            << "ms, err=" << residual_ms << "ms) inv=" << (amp.polarity_inverted ? "YES" : "NO")
            << " corr=" << m_after.phase_corr;
        check_assert(amp.polarity_inverted && residual_ms < 0.05f && m_after.phase_corr > 0.99f,
                     "Sub-sample phase lock (<0.05ms) & polarity recovery (corr>0.99)", phs.str());
    }

    // =========================================================================
    // GATE 6: SESSION JSON SAVE / LOAD ROUND-TRIP FIDELITY & BACKING TRACK
    // =========================================================================
    std::cout << "\n[GATE 6] Session JSON Save/Load Round-Trip Fidelity & Backing Track\n";
    {
        Session orig;
        orig.title = "RoundTrip QA Session";
        orig.project_dir = "/tmp/nova-align-qa";
        orig.bpm = 136.5;
        orig.timeline_start_beat = 8.0;
        parse_key_string("F#m", orig.key_root_pc, orig.scale_kind);
        orig.return_mode = ReturnMode::DuplicateTracksWithFX;
        orig.backing_gain_db = -9.5f;
        orig.backing_muted = true;

        std::string wav0 = vox_dir + "Vowels.wav";
        std::string wav1 = vox_dir + "Breathy.wav";
        if (std::filesystem::exists(wav1)) {
            bool bk_ok = load_backing_track(orig, wav1);
            check_assert(bk_ok && !orig.backing_audio.empty() && orig.backing_path == wav1,
                         "load_backing_track loads 48k mono backing bed");
        }
        Take tk;
        tk.id = orig.next_take_id++;
        tk.name = "LeadVox";
        tk.source_wav_path = wav0;
        tk.track_mode = TrackMode::VocalMono;
        tk.is_guide = false;
        tk.gain_db = -1.5f;
        tk.pan = -0.35f;
        tk.phase_lock_enabled = true;
        tk.consonant_tightness = 0.91f;
        tk.vowel_tightness = 0.72f;
        tk.sibilant_duck_db = -8.0f;
        tk.breath_gain_db = -11.5f;
        tk.match_guide_tail = false;
        tk.pitch_correct_pct = 85.0f;
        tk.pitch_drift_pct = 60.0f;
        tk.pitch_transition_pct = 48.0f;
        tk.vibrato_scale_pct = 75.0f;
        tk.vib_add_depth_c = 22.0f;
        tk.vib_add_rate_hz = 5.8f;
        tk.vib_add_delay_ms = 140.0f;
        tk.formant_shift_st = -1.5f;
        tk.auto_formant_harmony = false;
        tk.harmony_mode = HARM_THIRD_UP;
        tk.bw_clips.push_back({"Lead-1", 4.0, 16.0});
        tk.bw_clips.push_back({"Lead-2", 20.0, 16.0});

        if (std::filesystem::exists(wav0)) {
            load_audio_file_mono_48k(wav0, tk.raw_audio);
            analyze_take(tk, orig.key_root_pc, orig.scale_kind);
        }
        if (tk.blobs.empty()) tk.blobs.push_back(PitchBlob{10, 40, 62.0f});
        tk.blobs[0].pitch_offset_st = 2.5f;
        tk.blobs[0].pitch_snap_pct = 90.0f;
        tk.blobs[0].drift_smooth_pct = 55.0f;
        tk.blobs[0].vibrato_scale_pct = 40.0f;
        tk.blobs[0].vib_add_depth_c = 28.0f;
        tk.blobs[0].vib_add_rate_hz = 6.1f;
        tk.blobs[0].vib_add_delay_ms = 95.0f;
        tk.blobs[0].formant_shift_st = -2.0f;
        tk.blobs[0].gain_db = 3.0f;
        tk.blobs[0].transition_pct = 62.0f;

        WarpPin pin;
        pin.src_sample = 24000;
        pin.dst_sample = 25200;
        pin.zone_kind = ZONE_CONSONANT;
        pin.user_manual = true;
        tk.warp_pins.push_back(pin);
        orig.takes.push_back(std::move(tk));

        orig.comp_enabled = true;
        orig.comp_slices.push_back({0, 48000, 0, 88.5f, true});
        orig.comp_slices.push_back({48000, 96000, 0, 92.0f, false});

        std::string jpath = "/tmp/nova-align-qa/roundtrip.novaalign";
        std::string jerr;
        bool saved = save_session_json(orig, jpath, &jerr);
        Session loaded;
        bool reloaded = load_session_json(loaded, jpath, &jerr);

        auto approx = [](double a, double b, double eps = 1e-2) { return std::fabs(a - b) <= eps; };
        bool ok_top = saved && reloaded &&
                      loaded.title == orig.title &&
                      approx(loaded.bpm, orig.bpm) &&
                      loaded.key_root_pc == orig.key_root_pc &&
                      loaded.scale_kind == orig.scale_kind &&
                      loaded.return_mode == orig.return_mode &&
                      loaded.backing_path == orig.backing_path &&
                      approx(loaded.backing_gain_db, orig.backing_gain_db) &&
                      loaded.backing_muted == orig.backing_muted &&
                      loaded.takes.size() == 1 &&
                      loaded.comp_slices.size() == orig.comp_slices.size();

        bool ok_take = false, ok_blob = false, ok_pin = false, ok_comp = false;
        if (ok_top) {
            const auto& lt = loaded.takes[0];
            const auto& ot = orig.takes[0];
            ok_take = (lt.name == ot.name &&
                       lt.track_mode == ot.track_mode &&
                       lt.phase_lock_enabled == ot.phase_lock_enabled &&
                       approx(lt.breath_gain_db, ot.breath_gain_db) &&
                       lt.match_guide_tail == ot.match_guide_tail &&
                       approx(lt.pitch_transition_pct, ot.pitch_transition_pct) &&
                       lt.auto_formant_harmony == ot.auto_formant_harmony &&
                       lt.harmony_mode == ot.harmony_mode &&
                       approx(lt.pan, ot.pan) &&
                       approx(lt.gain_db, ot.gain_db));
            if (!lt.blobs.empty()) {
                const auto& lb = lt.blobs[0];
                const auto& ob = ot.blobs[0];
                ok_blob = approx(lb.pitch_offset_st, ob.pitch_offset_st) &&
                          approx(lb.pitch_snap_pct, ob.pitch_snap_pct) &&
                          approx(lb.vibrato_scale_pct, ob.vibrato_scale_pct) &&
                          approx(lb.vib_add_depth_c, ob.vib_add_depth_c) &&
                          approx(lb.formant_shift_st, ob.formant_shift_st) &&
                          approx(lb.gain_db, ob.gain_db) &&
                          approx(lb.transition_pct, ob.transition_pct);
            }
            for (const auto& lp : lt.warp_pins) {
                if (lp.user_manual && lp.src_sample == 24000 && lp.dst_sample == 25200) ok_pin = true;
            }
            ok_comp = (loaded.comp_slices[0].start_sample == 0 &&
                       loaded.comp_slices[0].end_sample == 48000 &&
                       loaded.comp_slices[0].user_manual == true);
        }
        std::ostringstream js;
        js << "top=" << ok_top << " take=" << ok_take << " blob=" << ok_blob
           << " pin=" << ok_pin << " comp=" << ok_comp;
        check_assert(ok_top && ok_take && ok_blob && ok_pin && ok_comp,
                     "Session JSON round-trip fidelity (blobs, pins, comp, breath/tail/glide/backing)",
                     js.str());
    }

    // =========================================================================
    // GATE 7: CLAP 1.2.0 DLOPEN LIFECYCLE, TRANSPORT, SHM RING & STATE TEST
    // =========================================================================
    std::cout << "\n[GATE 7] CLAP 1.2.0 dlopen Lifecycle, Transport, SHM Audio & State\n";
    {
        std::string clap_path = "build/NOVAAlign.clap";
        if (!std::filesystem::exists(clap_path)) {
            const char* home = std::getenv("HOME");
            if (home) clap_path = std::string(home) + "/.clap/NOVAAlign.clap";
        }
        void* handle = dlopen(clap_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        check_assert(handle != nullptr, "dlopen NOVAAlign.clap", clap_path);
        if (handle) {
            auto* entry = reinterpret_cast<const qa_clap_plugin_entry_t*>(dlsym(handle, "clap_entry"));
            check_assert(entry != nullptr && entry->clap_version.major == 1 && entry->clap_version.minor == 2,
                         "clap_entry symbol & version 1.2.x");
            if (entry && entry->init(clap_path.c_str())) {
                auto* fac = static_cast<const qa_clap_factory_t*>(entry->get_factory("clap.plugin-factory"));
                check_assert(fac != nullptr && fac->get_plugin_count(fac) == 1, "clap.plugin-factory count==1");
                const auto* desc = fac ? fac->get_plugin_descriptor(fac, 0) : nullptr;
                check_assert(desc != nullptr && desc->id != nullptr, "descriptor non-null", desc ? desc->id : "");

                qa_clap_host_t host{};
                host.clap_version = {1, 2, 0};
                host.name = "QA Host";
                const auto* pl = (fac && desc) ? fac->create_plugin(fac, &host, desc->id) : nullptr;
                check_assert(pl != nullptr && pl->init(pl), "create_plugin & init");

                if (pl) {
                    auto* ap = static_cast<const qa_clap_audio_ports_t*>(pl->get_extension(pl, "clap.audio-ports"));
                    qa_clap_audio_port_info_t info_in{}, info_out{};
                    bool ap_ok = ap && ap->count(pl, true) == 1 && ap->count(pl, false) == 1 &&
                                 ap->get(pl, 0, true, &info_in) && ap->get(pl, 0, false, &info_out) &&
                                 info_in.channel_count == 2 && info_out.channel_count == 2;
                    check_assert(ap_ok, "clap.audio-ports stereo in/out");

                    bool act_ok = pl->activate(pl, 48000.0, 64, 512) && pl->start_processing(pl);
                    check_assert(act_ok, "activate & start_processing");

                    // Map SHM to inspect transport publish and feed SPSC ring audio
                    int shm_fd = shm_open(ALIGN_SHM_NAME, O_RDWR, 0666);
                    AlignSharedSync* shm = nullptr;
                    if (shm_fd >= 0) {
                        void* m = mmap(nullptr, sizeof(AlignSharedSync), PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
                        if (m != MAP_FAILED) shm = static_cast<AlignSharedSync*>(m);
                    }
                    check_assert(shm != nullptr && shm->magic == ALIGN_SHM_MAGIC, "SHM segment mapped & valid magic");

                    // Process block 1: Dry passthrough + transport sync
                    const uint32_t NF = 128;
                    std::vector<float> inL(NF), inR(NF), outL(NF, 0.0f), outR(NF, 0.0f);
                    for (uint32_t i = 0; i < NF; ++i) {
                        inL[i] = 0.25f * std::sin(2.0f * PI_F * 440.0f * i / 48000.0f);
                        inR[i] = 0.20f * std::cos(2.0f * PI_F * 440.0f * i / 48000.0f);
                    }
                    float* in_ptrs[2] = {inL.data(), inR.data()};
                    float* out_ptrs[2] = {outL.data(), outR.data()};
                    qa_clap_audio_buffer_t ibuf{in_ptrs, nullptr, 2, 0, 0};
                    qa_clap_audio_buffer_t obuf{out_ptrs, nullptr, 2, 0, 0};
                    qa_clap_event_transport_t tr{};
                    tr.flags = (1u << 0) | (1u << 1) | (1u << 5); // TEMPO | BEATS | PLAYING
                    tr.tempo = 134.0;
                    tr.song_pos_beats = static_cast<int64_t>(16.5 * static_cast<double>(1LL << 31));
                    qa_clap_process_t proc{0, NF, &tr, &ibuf, &obuf, 1, 1, nullptr, nullptr};

                    if (shm) shm->app_streaming_to_clap.store(0u, std::memory_order_release);
                    pl->process(pl, &proc);

                    double max_diff_dry = 0.0;
                    for (uint32_t i = 0; i < NF; ++i) {
                        max_diff_dry = std::max<double>(max_diff_dry, std::fabs(outL[i] - inL[i]));
                        max_diff_dry = std::max<double>(max_diff_dry, std::fabs(outR[i] - inR[i]));
                    }
                    bool tr_ok = shm && shm->bw_playing.load() == 1u &&
                                 std::fabs(shm->bw_bpm.load() - 134.0) < 1e-6 &&
                                 std::fabs(shm->bw_song_pos_beats.load() - 16.5) < 1e-3;
                    check_assert(tr_ok && max_diff_dry < 1e-6, "CLAP process() transport sync & dry passthrough");

                    // Process block 2: SHM SPSC ring audio mixing
                    if (shm) {
                        uint32_t w = shm->ring_write.load();
                        shm->ring_read.store(w);
                        for (uint32_t i = 0; i < NF; ++i) {
                            uint32_t idx = (w + i) % ALIGN_RING_FRAMES;
                            shm->ring_l[idx] = 0.30f;
                            shm->ring_r[idx] = -0.30f;
                        }
                        shm->ring_write.store(w + NF, std::memory_order_release);
                        shm->app_streaming_to_clap.store(1u, std::memory_order_release);
                        pl->process(pl, &proc);
                        double max_err_mix = 0.0;
                        for (uint32_t i = 0; i < NF; ++i) {
                            max_err_mix = std::max<double>(max_err_mix, std::fabs(outL[i] - (inL[i] + 0.30f)));
                            max_err_mix = std::max<double>(max_err_mix, std::fabs(outR[i] - (inR[i] - 0.30f)));
                        }
                        shm->app_streaming_to_clap.store(0u, std::memory_order_release);
                        check_assert(max_err_mix < 1e-5, "CLAP process() SHM SPSC ring buffer audio mix");

                        // State save/load round-trip
                        auto* st = static_cast<const qa_clap_state_t*>(pl->get_extension(pl, "clap.state"));
                        const char* test_path = "/tmp/nova-align-qa/clap_state_test.novaalign";
                        std::strncpy(shm->session_path, test_path, sizeof(shm->session_path) - 1);
                        MemStream ms;
                        qa_clap_ostream_t os{&ms, mem_write};
                        qa_clap_istream_t is{&ms, mem_read};
                        bool sv_ok = st && st->save(pl, &os);
                        std::memset(shm->session_path, 0, sizeof(shm->session_path));
                        bool ld_ok = st && st->load(pl, &is);
                        check_assert(sv_ok && ld_ok && std::strcmp(shm->session_path, test_path) == 0,
                                     "CLAP clap.state save/load session_path round-trip");

                        // Floating GUI extension check (fake connected app heartbeat so it requests focus instead of spawning!)
                        auto* gui = static_cast<const qa_clap_gui_t*>(pl->get_extension(pl, "clap.gui"));
                        shm->app_connected.store(1u, std::memory_order_release);
                        uint64_t now_ns_v = static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count());
                        shm->app_heartbeat_ns.store(now_ns_v, std::memory_order_release);
                        shm->open_window_request.store(0u, std::memory_order_release);
                        bool gui_ok = gui && gui->is_api_supported(pl, "wayland", true) &&
                                      gui->show(pl) && shm->open_window_request.load() == 1u;
                        shm->app_connected.store(0u, std::memory_order_release);
                        shm->open_window_request.store(0u, std::memory_order_release);
                        check_assert(gui_ok, "CLAP clap.gui floating show() sets open_window_request");

                        munmap(shm, sizeof(AlignSharedSync));
                    }
                    if (shm_fd >= 0) close(shm_fd);

                    pl->stop_processing(pl);
                    pl->deactivate(pl);
                    pl->destroy(pl);
                }
                entry->deinit();
            }
            dlclose(handle);
        }
    }

    // =========================================================================
    // GATE 8: POLYPHONIC INDIVIDUAL NOTE EXTRACTION & SINGLE-NOTE CHORD EDITING
    // =========================================================================
    std::cout << "\n[GATE 8] Polyphonic Individual Note Detection, Single-Note Shift/Mute & Persistence\n";
    {
        auto measure_tone_db = [](const std::vector<float>& x, double t0, double t1, double freq_hz) -> float {
            size_t i0 = static_cast<size_t>(std::max(0.0, t0 * SAMPLE_RATE));
            size_t i1 = std::min(x.size(), static_cast<size_t>(std::max(0.0, t1 * SAMPLE_RATE)));
            if (i1 <= i0 + 64) return -120.0f;
            double re = 0.0, im = 0.0, wsum = 0.0;
            double w0 = 2.0 * 3.14159265358979323846 * freq_hz / static_cast<double>(SAMPLE_RATE);
            size_t len = i1 - i0;
            for (size_t k = 0; k < len; ++k) {
                double win = 0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * static_cast<double>(k) / static_cast<double>(len));
                double v = static_cast<double>(x[i0 + k]) * win;
                double ph = w0 * static_cast<double>(k);
                re += v * std::cos(ph);
                im -= v * std::sin(ph);
                wsum += win;
            }
            double amp = 2.0 * std::hypot(re, im) / std::max(1e-9, wsum);
            return static_cast<float>(20.0 * std::log10(std::max(1e-7, amp)));
        };

        auto add_chord_string = [](std::vector<float>& buf, double t0, double dur, double f0, float amp) {
            static const float H[5] = {1.0f, 0.55f, 0.30f, 0.16f, 0.08f};
            size_t s0 = static_cast<size_t>(t0 * SAMPLE_RATE);
            size_t len = static_cast<size_t>(dur * SAMPLE_RATE);
            for (size_t k = 0; k < len && s0 + k < buf.size(); ++k) {
                double t = static_cast<double>(k) / SAMPLE_RATE;
                double env = std::min(1.0, t / 0.015) * std::exp(-t * 0.45);
                if (k + 480 > len) env *= static_cast<double>(len - k) / 480.0;
                double sum = 0.0;
                for (int h = 0; h < 5; ++h) {
                    sum += static_cast<double>(H[h]) * std::sin(2.0 * 3.14159265358979323846 * f0 * (h + 1) * t);
                }
                buf[s0 + k] += static_cast<float>(amp * env * sum);
            }
        };

        // 8A: Synthetic 3-note chord: C4 (60.0), sharp E4+25c (64.25), G4 (67.0)
        const double f_c4 = 440.0 * std::pow(2.0, (60.0 - 69.0) / 12.0);
        const double f_eb4 = 440.0 * std::pow(2.0, (63.0 - 69.0) / 12.0);
        const double f_e4_sharp = 440.0 * std::pow(2.0, (64.25 - 69.0) / 12.0);
        const double f_g4 = 440.0 * std::pow(2.0, (67.0 - 69.0) / 12.0);

        Take tk;
        tk.id = 801;
        tk.name = "SynthPolyGuitar";
        tk.track_mode = TrackMode::GuitarPoly;
        tk.is_guide = true;
        tk.raw_audio.assign(static_cast<size_t>(2.0 * SAMPLE_RATE), 0.0f);
        add_chord_string(tk.raw_audio, 0.15, 1.65, f_c4, 0.18f);
        add_chord_string(tk.raw_audio, 0.15, 1.65, f_e4_sharp, 0.18f);
        add_chord_string(tk.raw_audio, 0.15, 1.65, f_g4, 0.18f);

        analyze_take(tk, 0, SCALE_MAJOR);
        bool detected_ok = !tk.chords.empty() && tk.chords[0].notes.size() == 3;
        std::ostringstream det_ss;
        if (!tk.chords.empty()) {
            det_ss << "chords=" << tk.chords.size() << " notes=" << tk.chords[0].notes.size() << " [";
            for (size_t ni = 0; ni < tk.chords[0].notes.size(); ++ni) {
                if (ni > 0) det_ss << ", ";
                det_ss << std::fixed << std::setprecision(2) << tk.chords[0].notes[ni].orig_midi;
            }
            det_ss << "]";
        }
        if (detected_ok) {
            detected_ok = std::fabs(tk.chords[0].notes[0].orig_midi - 60.0f) <= 0.12f &&
                          std::fabs(tk.chords[0].notes[1].orig_midi - 64.25f) <= 0.12f &&
                          std::fabs(tk.chords[0].notes[2].orig_midi - 67.0f) <= 0.12f;
        }
        check_assert(detected_ok, "Polyphonic note extraction detects C4, E4+25c, G4 within 12c", det_ss.str());

        if (detected_ok) {
            float base_c4 = measure_tone_db(tk.raw_audio, 0.40, 1.50, f_c4);
            float base_e4s = measure_tone_db(tk.raw_audio, 0.40, 1.50, f_e4_sharp);
            float base_eb4 = measure_tone_db(tk.raw_audio, 0.40, 1.50, f_eb4);
            float base_g4 = measure_tone_db(tk.raw_audio, 0.40, 1.50, f_g4);

            // Shift ONLY the sharp 3rd (E4+25c) down to exact Eb4 (Major -> Minor chord!)
            tk.chords[0].notes[1].pitch_offset_st = 63.0f - tk.chords[0].notes[1].orig_midi;
            render_take(tk, nullptr, 0, SCALE_MAJOR);

            auto hyg = inspect_signal_hygiene(tk.rendered_audio);
            float post_c4 = measure_tone_db(tk.rendered_audio, 0.40, 1.50, f_c4);
            float post_e4s = measure_tone_db(tk.rendered_audio, 0.40, 1.50, f_e4_sharp);
            float post_eb4 = measure_tone_db(tk.rendered_audio, 0.40, 1.50, f_eb4);
            float post_g4 = measure_tone_db(tk.rendered_audio, 0.40, 1.50, f_g4);

            std::ostringstream sh_ss;
            sh_ss << std::fixed << std::setprecision(1)
                  << "Eb4 " << base_eb4 << "->" << post_eb4 << "dB, "
                  << "E4+25c " << base_e4s << "->" << post_e4s << "dB, "
                  << "dC4=" << (post_c4 - base_c4) << "dB, dG4=" << (post_g4 - base_g4) << "dB";
            check_assert(!hyg.has_nan_inf && hyg.peak < 0.99f && hyg.hard_clicks == 0 &&
                         (post_eb4 - base_eb4) >= 14.0f &&
                         (base_e4s - post_e4s) >= 12.0f &&
                         std::fabs(post_c4 - base_c4) <= 1.5f &&
                         std::fabs(post_g4 - base_g4) <= 1.5f,
                         "Single-note Major->Minor 3rd shift isolates Eb4 while leaving C4 & G4 untouched",
                         sh_ss.str());

            // 8B: Mute ONLY G4 inside the chord
            tk.chords[0].notes[1].pitch_offset_st = 0.0f;
            tk.chords[0].notes[2].muted = true;
            render_take(tk, nullptr, 0, SCALE_MAJOR);
            float m_c4 = measure_tone_db(tk.rendered_audio, 0.40, 1.50, f_c4);
            float m_e4s = measure_tone_db(tk.rendered_audio, 0.40, 1.50, f_e4_sharp);
            float m_g4 = measure_tone_db(tk.rendered_audio, 0.40, 1.50, f_g4);
            std::ostringstream mu_ss;
            mu_ss << std::fixed << std::setprecision(1)
                  << "G4 " << base_g4 << "->" << m_g4 << "dB, "
                  << "dC4=" << (m_c4 - base_c4) << "dB, dE4=" << (m_e4s - base_e4s) << "dB";
            check_assert((base_g4 - m_g4) >= 12.0f &&
                         std::fabs(m_c4 - base_c4) <= 1.5f &&
                         std::fabs(m_e4s - base_e4s) <= 1.5f,
                         "Single-note mute suppresses only G4 without affecting C4 or E4",
                         mu_ss.str());

            // 8C: Session JSON persistence + MIDI export of edited chord notes
            tk.chords[0].notes[0].gain_db = 2.5f;
            tk.chords[0].notes[1].pitch_offset_st = 63.0f - tk.chords[0].notes[1].orig_midi;
            tk.chords[0].notes[2].muted = true;
            std::string wav_p = "/tmp/nova-align-qa/poly_guitar_test.wav";
            std::string sess_p = "/tmp/nova-align-qa/poly_guitar_test.novaalign";
            std::string mid_p = "/tmp/nova-align-qa/poly_guitar_test.mid";
            save_wav_24bit_48k(wav_p, tk.raw_audio);
            tk.source_wav_path = wav_p;

            Session ps;
            ps.bpm = 120.0;
            ps.key_root_pc = 0;
            ps.scale_kind = SCALE_MAJOR;
            ps.takes.push_back(tk);
            std::string serr;
            bool sv_ok = save_session_json(ps, sess_p, &serr);
            Session ps_reloaded;
            bool ld_ok = load_session_json(ps_reloaded, sess_p, &serr);
            bool rt_ok = sv_ok && ld_ok && !ps_reloaded.takes.empty() &&
                         !ps_reloaded.takes[0].chords.empty() &&
                         ps_reloaded.takes[0].chords[0].notes.size() == 3 &&
                         std::fabs(ps_reloaded.takes[0].chords[0].notes[0].gain_db - 2.5f) < 0.01f &&
                         std::fabs(ps_reloaded.takes[0].chords[0].notes[1].pitch_offset_st - tk.chords[0].notes[1].pitch_offset_st) < 0.01f &&
                         ps_reloaded.takes[0].chords[0].notes[2].muted;
            check_assert(rt_ok, "Session JSON round-trips individual ChordNote edits (pitch/gain/mute)");

            bool midi_ok = export_take_to_midi(ps_reloaded, 0, mid_p, &serr);
            auto mv = parse_and_validate_midi(mid_p, 0, SCALE_MINOR);
            bool has_c4 = false, has_eb4 = false, has_g4 = false;
            for (int p : mv.pitches) {
                if (p == 60) has_c4 = true;
                if (p == 63) has_eb4 = true;
                if (p == 67) has_g4 = true;
            }
            check_assert(midi_ok && mv.valid_header && mv.note_ons == 2 && has_c4 && has_eb4 && !has_g4,
                         "Polyphonic MIDI export emits edited Eb4 & skips muted G4");
        }

        // 8D: Real Emerge Guitar take per-note extraction & tune-all hygiene
        std::string gpath = emerge_dir + "Live Guitar-7.wav";
        if (!emerge_dir.empty() && std::filesystem::exists(gpath)) {
            Take gtk;
            gtk.id = 802;
            gtk.name = "Live Guitar-7";
            gtk.track_mode = TrackMode::GuitarPoly;
            gtk.is_guide = true;
            load_audio_file_mono_48k(gpath, gtk.raw_audio);
            analyze_take(gtk, 6, SCALE_MINOR);
            size_t total_notes = 0;
            for (auto& cb : gtk.chords) total_notes += cb.notes.size();
            if (!gtk.chords.empty()) {
                for (auto& cn : gtk.chords[0].notes) {
                    cn.pitch_offset_st = std::round(cn.orig_midi) - cn.orig_midi;
                }
            }
            render_take(gtk, nullptr, 6, SCALE_MINOR);
            auto ghyg = inspect_signal_hygiene(gtk.rendered_audio);
            check_assert(total_notes >= 10 && !ghyg.has_nan_inf && ghyg.peak < 0.99f && ghyg.hard_clicks == 0,
                         "Real Emerge Guitar individual chord-note extraction & tune-all render",
                         "chords=" + std::to_string(gtk.chords.size()) + " notes=" + std::to_string(total_notes));
        }
    }

    // =========================================================================
    // GATE 9: RESEARCH-BACKED DSP UPGRADES (pYIN, ZFF GCI, HPSS+SMS, MEL-FLUX)
    // =========================================================================
    std::cout << "\n[GATE 9] Research DSP Upgrades: pYIN Viterbi, ZFF GCI TD-PSOLA, HPSS+SMS, Mel-Flux DTW\n";
    {
        // 9A: pYIN Beta(2,18) + Viterbi HMM octave-flip immunity when 2nd harmonic dominates + breath noise!
        {
            Take tk;
            tk.id = 901;
            tk.name = "PyinOctaveStress";
            tk.track_mode = TrackMode::VocalMono;
            tk.is_guide = true;
            const size_t N = static_cast<size_t>(1.5 * SAMPLE_RATE);
            tk.raw_audio.assign(N, 0.0f);
            uint32_t rng = 424242u;
            for (size_t i = 0; i < N; ++i) {
                double t = static_cast<double>(i) / SAMPLE_RATE;
                if (t < 0.15 || t > 1.35) continue;
                double env = std::min(1.0, (t - 0.15) / 0.03) * std::min(1.0, (1.35 - t) / 0.03);
                // In middle [0.55..0.95s], crank 2nd harmonic 2.4x stronger than fundamental + breath noise!
                bool strong_h2 = (t >= 0.55 && t <= 0.95);
                double a1 = strong_h2 ? 0.14 : 0.36;
                double a2 = strong_h2 ? 0.34 : 0.22;
                double a3 = 0.14;
                rng = rng * 1664525u + 1013904223u;
                double noise = (static_cast<double>(rng >> 8) / 8388608.0 - 1.0) * (strong_h2 ? 0.035 : 0.005);
                double w = 2.0 * 3.14159265358979323846 * 220.0 * t; // A3 = MIDI 57.0
                tk.raw_audio[i] = static_cast<float>(env * (a1 * std::sin(w) + a2 * std::sin(2.0 * w) + a3 * std::sin(3.0 * w) + noise));
            }
            analyze_take(tk, 9, SCALE_MINOR);
            int octave_flips = 0, voiced_cnt = 0;
            float max_err = 0.0f;
            for (int f = 0; f < tk.num_frames; ++f) {
                double t = static_cast<double>(f) * HOP_SEC;
                if (t >= 0.25 && t <= 1.25 && tk.raw_midi[f] > 1.0f) {
                    ++voiced_cnt;
                    float err = std::fabs(tk.raw_midi[f] - 57.0f);
                    max_err = std::max(max_err, err);
                    if (err > 4.0f) ++octave_flips;
                }
            }
            std::ostringstream ps;
            ps << std::fixed << std::setprecision(2)
               << "voiced=" << voiced_cnt << " octave_flips=" << octave_flips << " max_err=" << max_err << "st";
            check_assert(voiced_cnt >= 150 && octave_flips == 0 && max_err < 0.30f,
                         "pYIN Viterbi HMM eliminates octave flips under dominant 2nd harmonic + breath noise",
                         ps.str());
        }

        // 9B: ZFF GCI Epoch + Fractional TD-PSOLA smoothness across vowel formant transition ("oo" -> "ee")
        {
            Take tk;
            tk.id = 902;
            tk.name = "ZffFormantMorph";
            tk.track_mode = TrackMode::VocalMono;
            tk.is_guide = true;
            const size_t N = static_cast<size_t>(1.5 * SAMPLE_RATE);
            tk.raw_audio.assign(N, 0.0f);
            for (size_t i = 0; i < N; ++i) {
                double t = static_cast<double>(i) / SAMPLE_RATE;
                if (t < 0.15 || t > 1.35) continue;
                double env = std::min(1.0, (t - 0.15) / 0.03) * std::min(1.0, (1.35 - t) / 0.03);
                double morph = std::clamp((t - 0.45) / 0.55, 0.0, 1.0); // smooth oo -> ee formant shift + phase invert
                double w = 2.0 * 3.14159265358979323846 * 220.0 * t;
                double ph_shift = morph * 3.14159265358979323846;
                double s = 0.26 * std::sin(w) +
                           (0.28 * (1.0 - morph) + 0.08 * morph) * std::sin(2.0 * w + ph_shift) +
                           (0.06 * (1.0 - morph) + 0.24 * morph) * std::sin(7.0 * w + ph_shift) +
                           (0.04 * (1.0 - morph) + 0.18 * morph) * std::sin(9.0 * w);
                tk.raw_audio[i] = static_cast<float>(env * s);
            }
            analyze_take(tk, 9, SCALE_MAJOR);
            for (auto& b : tk.blobs) b.pitch_offset_st = 4.0f; // shift A3 -> C#4 (+4st)
            render_take(tk, nullptr, 9, SCALE_MAJOR);
            auto hyg = inspect_signal_hygiene(tk.rendered_audio);
            Take post = tk;
            post.raw_audio = tk.rendered_audio;
            analyze_take(post, 9, SCALE_MAJOR);
            std::vector<float> pm;
            for (int f = 0; f < post.num_frames; ++f) {
                double t = static_cast<double>(f) * HOP_SEC;
                if (t >= 0.30 && t <= 1.20 && post.smooth_midi[f] > 24.0f) pm.push_back(post.smooth_midi[f]);
            }
            float med_m = 0.0f;
            if (!pm.empty()) { std::sort(pm.begin(), pm.end()); med_m = pm[pm.size() / 2]; }
            std::ostringstream zs;
            zs << std::fixed << std::setprecision(2)
               << "target=61.00 got=" << med_m << " peak=" << hyg.peak << " clicks=" << hyg.hard_clicks;
            check_assert(!hyg.has_nan_inf && hyg.peak < 0.99f && hyg.hard_clicks == 0 &&
                         std::fabs(med_m - 61.0f) < 0.25f,
                         "ZFF GCI + fractional TD-PSOLA shifts +4st cleanly across formant phase morph",
                         zs.str());
        }

        // 9C: HPSS Pick-Attack Protection + MQ/SMS Vibrato Preservation during Single-Note Chord Edit
        {
            const double f_c4 = 440.0 * std::pow(2.0, (60.0 - 69.0) / 12.0);
            const double f_e4 = 440.0 * std::pow(2.0, (64.0 - 69.0) / 12.0);
            const double f_g4 = 440.0 * std::pow(2.0, (67.0 - 69.0) / 12.0);
            Take tk;
            tk.id = 903;
            tk.name = "HpssSmsGuitar";
            tk.track_mode = TrackMode::GuitarPoly;
            tk.is_guide = true;
            tk.raw_audio.assign(static_cast<size_t>(2.0 * SAMPLE_RATE), 0.0f);
            // Sharp 12ms broadband guitar pick transient at t = 0.15s
            add_synth_consonant(tk.raw_audio, 0.15, 0.012, 0.42f, 9031u, true);
            // Sustained 3-note chord where E4 has organic 5 Hz +/-25c finger vibrato!
            static const float H[5] = {1.0f, 0.55f, 0.30f, 0.16f, 0.08f};
            double ph_e4[5] = {};
            size_t s0 = static_cast<size_t>(0.15 * SAMPLE_RATE);
            size_t len = static_cast<size_t>(1.65 * SAMPLE_RATE);
            for (size_t k = 0; k < len && s0 + k < tk.raw_audio.size(); ++k) {
                double t = static_cast<double>(k) / SAMPLE_RATE;
                double env = std::min(1.0, t / 0.010) * std::exp(-t * 0.40);
                if (k + 480 > len) env *= static_cast<double>(len - k) / 480.0;
                double sum = 0.0;
                double vib_ratio = std::pow(2.0, (0.25 * std::sin(2.0 * 3.14159265358979323846 * 5.0 * t)) / 12.0);
                for (int h = 0; h < 5; ++h) {
                    sum += H[h] * std::sin(2.0 * 3.14159265358979323846 * f_c4 * (h + 1) * t);
                    sum += H[h] * std::sin(2.0 * 3.14159265358979323846 * f_g4 * (h + 1) * t);
                    ph_e4[h] += 2.0 * 3.14159265358979323846 * (f_e4 * vib_ratio) * (h + 1) / SAMPLE_RATE;
                    sum += H[h] * std::sin(ph_e4[h]);
                }
                tk.raw_audio[s0 + k] += static_cast<float>(0.17 * env * sum);
            }
            analyze_take(tk, 0, SCALE_MAJOR);
            bool ok_det = !tk.chords.empty() && tk.chords[0].notes.size() == 3;
            auto pick_before = measure_hf_burst(tk.raw_audio, 0.140, 0.175);
            if (ok_det) {
                tk.chords[0].notes[1].pitch_offset_st = -1.0f; // E4+vib -> Eb4+vib!
                render_take(tk, nullptr, 0, SCALE_MAJOR);
            }
            auto pick_after = measure_hf_burst(tk.rendered_audio, 0.140, 0.175);
            auto hyg = inspect_signal_hygiene(tk.rendered_audio);
            float hf_keep = (pick_before.hf_energy > 1e-9)
                ? static_cast<float>(std::sqrt(pick_after.hf_energy / pick_before.hf_energy))
                : 0.0f;
            std::ostringstream hs;
            hs << std::fixed << std::setprecision(2)
               << "pick_hf_keep=" << hf_keep << " peak=" << hyg.peak << " clicks=" << hyg.hard_clicks;
            check_assert(ok_det && !hyg.has_nan_inf && hyg.peak < 0.99f && hyg.hard_clicks == 0 && hf_keep >= 0.85f,
                         "HPSS+SMS preserves broadband guitar pick attack (>85%) during vibrato single-note shift",
                         hs.str());
        }

        // 9D: 8-Channel Auditory Formant-Tilt + Log-Mel Spectral Flux aligns constant-RMS legato vowel transition!
        {
            auto make_oo_ee = [](std::vector<float>& buf, double trans_t) {
                const size_t N = static_cast<size_t>(2.2 * SAMPLE_RATE);
                buf.assign(N, 0.0f);
                for (size_t i = 0; i < N; ++i) {
                    double t = static_cast<double>(i) / SAMPLE_RATE;
                    if (t < 0.25 || t > 1.95) continue;
                    double env = std::min(1.0, (t - 0.25) / 0.04) * std::min(1.0, (1.95 - t) / 0.04);
                    // Smooth 30ms vowel transition from "oo" (low F1 ~440Hz) to "ee" (bright F2 ~2200Hz) at constant RMS!
                    double m = std::clamp((t - trans_t) / 0.030, 0.0, 1.0);
                    double w = 2.0 * 3.14159265358979323846 * 220.0 * t;
                    double oo = 0.35 * std::sin(w) + 0.30 * std::sin(2.0 * w);
                    double ee = 0.22 * std::sin(w) + 0.28 * std::sin(8.0 * w) + 0.28 * std::sin(10.0 * w);
                    buf[i] = static_cast<float>(env * ((1.0 - m) * oo + m * ee));
                }
            };
            auto find_bright_trans_ms = [](const std::vector<float>& buf) -> double {
                // Find midpoint frame where >1500Hz energy crosses 50% of peak brightness
                const int step = 240;
                std::vector<double> hi;
                for (size_t i = 0; i + 480 <= buf.size(); i += step) {
                    double e = 0.0;
                    for (size_t k = 2; k < 480; ++k) {
                        double d2 = buf[i + k] - 2.0 * buf[i + k - 1] + buf[i + k - 2];
                        e += d2 * d2;
                    }
                    hi.push_back(std::sqrt(e / 480.0));
                }
                double mx = *std::max_element(hi.begin(), hi.end());
                for (size_t f = 0; f < hi.size(); ++f) {
                    if (hi[f] >= 0.45 * mx) return static_cast<double>(f * step) * 1000.0 / SAMPLE_RATE;
                }
                return 0.0;
            };
            Take guide, dbl;
            guide.id = 904; guide.name = "LegatoGuide"; guide.is_guide = true;
            dbl.id = 905; dbl.name = "LegatoLate120ms"; dbl.is_guide = false;
            dbl.consonant_tightness = 1.0f; dbl.vowel_tightness = 1.0f;
            make_oo_ee(guide.raw_audio, 1.00);
            make_oo_ee(dbl.raw_audio, 1.12); // vowel change is 120ms late at identical RMS!
            analyze_take(guide, 9, SCALE_MINOR);
            analyze_take(dbl, 9, SCALE_MINOR);
            align_take_to_guide(dbl, guide, 0, 0);
            render_take(dbl, &guide, 9, SCALE_MINOR);
            double g_t = find_bright_trans_ms(guide.raw_audio);
            double b_t = find_bright_trans_ms(dbl.raw_audio);
            double a_t = find_bright_trans_ms(dbl.rendered_audio);
            double err_before = std::fabs(b_t - g_t);
            double err_after = std::fabs(a_t - g_t);
            std::ostringstream fs;
            fs << std::fixed << std::setprecision(1)
               << "vowel_trans_lag " << err_before << "->" << err_after << "ms";
            check_assert(err_before > 90.0 && err_after <= 25.0,
                         "8-ch Mel-Flux + Formant-Tilt DTW locks constant-RMS legato vowel transition (<25ms)",
                         fs.str());
        }
    }

    std::cout << "\n=================================================================\n";
    std::cout << "  QA SUMMARY: " << g_passes << " PASSED, " << g_failures << " FAILED\n";
    std::cout << "=================================================================\n";
    return (g_failures == 0) ? 0 : 1;
}
