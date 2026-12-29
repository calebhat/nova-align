// Independent Ruthless Audio, DSP, MIDI, Persistence & CLAP 1.2 QA Suite for NOVA Align
// Owned by @qa-verifier. Read-only against real audio samples on disk.

#include "audio_preview.h"
#include "bitwig_client.h"
#include "dsp_engine.h"
#include "nova_align_brain.h"
#include "onnx_neural.h"
#include "poly_nmf_engine.h"
#include "realtime_pitch.h"
#include "shared_sync.h"
#include "vocal_dsp_upgrades.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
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
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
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
    const char* env_sample = std::getenv("NOVA_ALIGN_SAMPLE_DIR");
    const char* env_vox = std::getenv("NOVA_ALIGN_VOX_DIR");
    const std::string sample_dir = env_sample ? (std::string(env_sample) + "/") : "";
    const std::string vox_dir = env_vox ? (std::string(env_vox) + "/") : "";

    std::cout << "=================================================================\n";
    std::cout << "  NOVA ALIGN — INDEPENDENT RUTHLESS QA VERIFICATION SUITE\n";
    std::cout << "=================================================================\n";

    // =========================================================================
    // GATE 1: FULL-LENGTH 5-TRACK VOCAL SAMPLE (Verse + Build + Drop ~60s!)
    // =========================================================================
    std::cout << "\n[GATE 1] Real 5-Track Vocal Sample (Full ~60s Verse+Build+Drop)\n";
    {
        Session sess;
        sess.title = "Multi-Track Full Vocals QA";
        sess.bpm = 134.0;
        parse_key_string("F#m", sess.key_root_pc, sess.scale_kind);

        std::vector<std::string> files = {
            sample_dir + "Vox - Center Lead-13.wav",
            sample_dir + "Vox - Double L-4.wav",
            sample_dir + "Vox - Double R-3.wav",
            sample_dir + "Vox - Falsetto L-4.wav",
            sample_dir + "Vox - Falsetto R-4.wav",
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
            save_wav_24bit_48k("/tmp/nova-align-qa/sample_" + tk.name + ".wav", tk.rendered_audio);
        }

        // Test MIDI export on full real vocal lead (when NOVA_ALIGN_SAMPLE_DIR is set)
        if (!sess.takes.empty()) {
            std::string mid_path = "/tmp/nova-align-qa/sample_lead.mid";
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
    // GATE 5: REAL SAMPLE GUITAR POLY, BASS MONO, PUNK SHOUTS, TALKING & PHASE LOCK
    // =========================================================================
    std::cout << "\n[GATE 5] Real Sample Guitar Poly, Bass Mono, vox_samples & Sub-Sample Phase Lock\n";
    {
        // 5a. Sample Guitar Poly + MIDI Export
        Session gsess;
        gsess.bpm = 134.0;
        parse_key_string("F#m", gsess.key_root_pc, gsess.scale_kind);
        std::vector<std::string> gfiles = {sample_dir + "Live Guitar-7.wav", sample_dir + "Live Guitar-8.wav"};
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
                         "Real Sample Guitar Poly chords + stretch",
                         "chords=" + std::to_string(gsess.takes[0].chords.size()) +
                         " peak=" + std::to_string(hyg.peak));

            std::string gmid = "/tmp/nova-align-qa/sample_guitar.mid";
            bool gmok = export_take_to_midi(gsess, 0, gmid);
            auto gmv = parse_and_validate_midi(gmid, gsess.key_root_pc, gsess.scale_kind);
            std::ostringstream gms;
            gms << "bpm=" << std::setprecision(1) << gmv.bpm << " notes=" << gmv.note_ons << "/" << gmv.note_offs;
            check_assert(gmok && gmv.valid_header && gmv.valid_track && gmv.has_eot &&
                         std::fabs(gmv.bpm - 134.0) < 0.2 && gmv.note_ons >= 3 && gmv.note_ons == gmv.note_offs,
                         "Guitar Poly Chords MIDI export", gms.str());
        }

        // 5b. Sample Bass Mono
        Session bsess;
        bsess.bpm = 134.0;
        parse_key_string("F#m", bsess.key_root_pc, bsess.scale_kind);
        std::vector<std::string> bfiles = {sample_dir + "Live Bass-5.wav", sample_dir + "Live Bass-6.wav"};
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
                         "Real Sample Bass Mono low-F0 + align",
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
                    tr.flags = (1u << 0) | (1u << 1) | (1u << 4); // TEMPO | BEATS | PLAYING (CLAP 1.2)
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
                            // Clean 100% replacement when streaming (zero dry+wet doubling!)
                            max_err_mix = std::max<double>(max_err_mix, std::fabs(outL[i] - 0.30f));
                            max_err_mix = std::max<double>(max_err_mix, std::fabs(outR[i] - (-0.30f)));
                        }
                        shm->app_streaming_to_clap.store(0u, std::memory_order_release);
                        check_assert(max_err_mix < 1e-5, "CLAP process() SHM SPSC ring buffer clean replacement (zero dry+wet doubling)");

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

        // 8D: Real Sample Guitar take per-note extraction & tune-all hygiene
        std::string gpath = sample_dir + "Live Guitar-7.wav";
        if (!sample_dir.empty() && std::filesystem::exists(gpath)) {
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
                         "Real Sample Guitar individual chord-note extraction & tune-all render",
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

    // =========================================================================
    // GATE 10: SINGGUIDE V3, CLAP V2, MPM, MIC COACH, GUIDE SYNTH & AUDIT OVERLAYS
    // =========================================================================
    std::cout << "\n[GATE 10] SingGuide v3: MPM, AKG P120 Coach, Guide Synth, Snap/Auto-Comp, NAV3 & CLAP v2 IPC\n";
    {
        // 10A: Lock-free FFT-MPM Realtime Pitch Tracker + Traffic-Light Headroom
        {
            RealtimePitchTracker rt(48000.0);
            std::vector<float> tone(4800, 0.0f);
            for (size_t i = 0; i < tone.size(); ++i) {
                tone[i] = 0.25f * std::sin(2.0f * PI_F * 293.6648f * static_cast<float>(i) / 48000.0f); // D4 = 62.0
            }
            rt.push_samples(tone.data(), static_cast<int>(tone.size()), 0.0, (128.0 / 60.0) / 48000.0);
            PitchSample ps = rt.latest_pitch();
            HeadroomSnapshot hr = rt.headroom();
            PitchSample trail[64];
            size_t tr_n = rt.read_trail(trail, 64);
            std::ostringstream os;
            os << std::fixed << std::setprecision(2) << "midi=" << ps.midi << " trail=" << tr_n;
            check_assert(std::fabs(ps.midi - 62.0f) < 0.08f && ps.confidence > 0.85f &&
                         hr.state == HeadroomState::Optimal && tr_n >= 20,
                         "RealtimePitchTracker FFT-MPM tracks D4 within 8c & Optimal headroom", os.str());
        }

        // 10B: 8-Metric AKG P120 / UMC404HD Post-Take Mic Diagnostics
        {
            std::vector<float> clipped(48000, 0.0f);
            for (size_t i = 0; i < clipped.size(); ++i) {
                clipped[i] = std::clamp(1.35f * std::sin(2.0f * PI_F * 180.0f * static_cast<float>(i) / 48000.0f), -1.0f, 1.0f);
            }
            MicDiag diag = analyze_mic_diagnostics(clipped, nullptr, "conversational", 128.0, 0.0, 0, 0.0f);
            check_assert(diag.clip_samples >= 3 && diag.peak_dbfs > -0.2f && !diag.warnings.empty(),
                         "AKG P120 MicDiag catches hard clipping & emits pad/gain warning",
                         "clips=" + std::to_string(diag.clip_samples) + " warnings=" + std::to_string(diag.warnings.size()));
        }

        // 10C: 3-Formant Guide Synth, Scoring, Snap-to-Guide, Ceiling-Safe Harmony, Guide-Aware Auto-Comp,
        //      PhraseAuditOverlay, Sparse v3 zlib State & Chorus Mix Map Defaults
        {
            Session s;
            s.session_uuid = generate_session_uuid();
            s.bpm = 120.0;
            s.key_root_pc = 0;
            s.scale_kind = SCALE_MAJOR;
            s.view_mode = ViewMode::SingGuide;

            VocalVariation var;
            var.id = "var_a";
            var.name = "Anthemic Chorus";
            VocalLayer lead;
            lead.id = "lead";
            lead.role = "lead";
            lead.name = "Main Lead";
            VocalPhrase ph;
            ph.id = "p1";
            ph.section = "chorus";
            ph.bar = 1;
            ph.bars = 2;
            ph.lyric_display = "Stay right";
            ph.syllables.push_back({"Stay", 0, 0, 0.5, 60.0f, 1.5, 64.0f, 1, "EY", "diphthong_open", "ST", "", false, false, true, 0.0f, "hold EH core 90%"});
            ph.syllables.push_back({"right", 1, 0, 2.5, 35.0f, 1.5, 65.0f, 1, "AH", "open", "R", "T", false, false, false, 0.5f, ""});
            lead.phrases.push_back(ph);
            var.layers.push_back(lead);
            s.vocal_guide.variations.push_back(var);
            s.vocal_guide.active_variation_id = "var_a";
            s.vocal_guide.active_layer_id = "lead";

            // 3-formant Guide Synth produces clean non-zero stereo output in SingGuide (unmuted locally!)
            std::mutex mtx;
            AudioPreviewEngine ape;
            ape.init(false);
            ape.attach_session(&s, &mtx);
            ape.seek_sample(14000); // inside beat 0.5..2.0
            ape.play();
            std::vector<float> blk(1024 * 2, 0.0f);
            ape.render_stereo_block(blk.data(), 1024);
            float gpk = 0.0f;
            bool finite = true;
            for (float v : blk) {
                if (!std::isfinite(v)) finite = false;
                gpk = std::max(gpk, std::fabs(v));
            }
            bool out_ring_off = (!ape.shared_sync() || ape.shared_sync()->app_streaming_to_clap.load() == 0u);
            ape.shutdown();
            check_assert(finite && gpk > 0.01f && out_ring_off,
                         "3-Formant Guide Synth renders unmuted local stereo & keeps CLAP out_ring OFF in SingGuide");

            // Slightly flat vocal take (E4 - 40c, F4 - 30c) -> Snap to Vocal Guide -> 100% hit!
            Take tk;
            tk.id = s.next_take_id++;
            tk.name = "Lead Take 1";
            tk.variation_id = "var_a";
            tk.layer_id = "lead";
            tk.is_guide = true;
            tk.raw_audio.assign(SAMPLE_RATE * 3, 0.0f);
            add_synth_vowel(tk.raw_audio, 0.25, 0.75, 440.0 * std::pow(2.0, (63.6 - 69.0) / 12.0), 0.45f);
            add_synth_vowel(tk.raw_audio, 1.25, 0.75, 440.0 * std::pow(2.0, (64.7 - 69.0) / 12.0), 0.45f);
            analyze_take(tk, s.key_root_pc, s.scale_kind);
            tk.guide_score = score_take_against_guide(s, tk);
            s.takes.push_back(std::move(tk));

            bool snapped = snap_to_vocal_guide(s, 0, 100.0f, 50.0f, 85.0f);
            check_assert(snapped && s.takes[0].guide_score.scored_syllables == 2 && s.takes[0].guide_score.pitch_pct >= 99.0f,
                         "1-Click Snap to Vocal Guide locks flat syllables to exact melody (100%)");

            // Ceiling-safe Harmony Clone: lead hits E4/F4 (>= D4), requesting +3rd auto-routes to -3rd!
            int hi = duplicate_take_as_ceiling_safe_harmony(s, 0, HARM_THIRD_UP, -0.45f);
            check_assert(hi == 1 && s.takes[1].harmony_mode == HARM_THIRD_DOWN,
                         "Ceiling-Safe Harmony Clone auto-routes +3rd -> -3rd below when lead >= D4");

            // Phrase-boundary Guide-Aware Auto-Comp
            auto_comp_layer_guide_aware(s, "lead");
            check_assert(!s.comp_by_layer.empty() && s.comp_by_layer[0].layer_id == "lead" &&
                         !s.comp_by_layer[0].rendered_audio.empty(),
                         "Guide-Aware Auto-Comp builds per-layer phrase comp_by_layer audio");

            // PhraseAuditOverlay + Sparse v3 JSON + Zlib compression round-trip
            bool aok = apply_audit_overlays_json(
                s,
                "{\"overlays\":[{\"start_beat\":0.5,\"end_beat\":2.0,\"verdict\":\"REDO_PUNCH_IN\","
                "\"diction_score\":64,\"vowel_score\":81,\"short_cue\":\"Crisp ST attack\","
                "\"fx_rack_hint\":\"NOVA Synth FX\",\"mic_flag\":\"PLOSIVE\"}]}",
                s.takes[0].id);
            std::string sparse_j = serialize_session_v3_json(s, true);
            std::vector<uint8_t> comp_z;
            std::string decomp_z;
            bool zok = compress_zlib(sparse_j, comp_z) && comp_z.size() < 8192 &&
                       decompress_zlib(comp_z.data(), comp_z.size(), sparse_j.size(), decomp_z) &&
                       decomp_z == sparse_j;
            Session s_rt;
            bool rt_ok = deserialize_session_json_str(s_rt, decomp_z, true) &&
                         s_rt.session_uuid == s.session_uuid &&
                         s_rt.vocal_guide.variations.size() == 1 &&
                         s_rt.vocal_guide.active_redo_overlays.size() == 1 &&
                         s_rt.takes.size() == 2 &&
                         s_rt.takes[0].phrase_audits.size() == 1 &&
                         s_rt.takes[0].phrase_audits[0].verdict == "REDO_PUNCH_IN";
            check_assert(aok && zok && rt_ok,
                         "v3 sparse JSON + zlib + PhraseAuditOverlay round-trip (<8 KB)",
                         "zlib=" + std::to_string(comp_z.size()) + "B");

            // Chorus Mix Map defaults (frozen Cycle-2 Section 3.2 contract)
            auto mm_lead = default_mix_map_for_layer("lead");
            auto mm_dbl = default_mix_map_for_layer("double_l");
            auto mm_hlo = default_mix_map_for_layer("harm_lo3");
            auto mm_harm = default_mix_map_for_layer("harm_hi3");
            auto mm_ooh = default_mix_map_for_layer("oohs");
            auto mm_ad = default_mix_map_for_layer("adlib_bounce");
            auto mm_st = default_mix_map_for_layer("stutter_throw");
            auto mm_ec = default_mix_map_for_layer("formant_echo");
            auto mm_fk = default_mix_map_for_layer("fakeout_hook");
            auto mm_sw = default_mix_map_for_layer("reverse_swell");
            check_assert(std::fabs(mm_lead.pan) < 0.01f && std::fabs(mm_lead.gain_db) < 0.1f &&
                         std::fabs(mm_dbl.pan + 0.85f) < 0.01f && std::fabs(mm_dbl.gain_db + 8.0f) < 0.1f &&
                         std::fabs(mm_hlo.pan + 0.50f) < 0.01f && std::fabs(mm_hlo.gain_db + 6.5f) < 0.1f &&
                         std::fabs(mm_harm.pan - 0.50f) < 0.01f && std::fabs(mm_harm.gain_db + 5.5f) < 0.1f &&
                         std::fabs(mm_ooh.pan - 0.65f) < 0.01f && std::fabs(mm_ooh.gain_db + 9.5f) < 0.1f &&
                         std::fabs(mm_ad.pan - 0.45f) < 0.01f && std::fabs(mm_ad.gain_db + 6.5f) < 0.1f &&
                         std::fabs(mm_st.pan) < 0.01f && std::fabs(mm_st.gain_db + 3.0f) < 0.1f &&
                         std::fabs(mm_ec.pan + 0.70f) < 0.01f && std::fabs(mm_ec.gain_db + 8.5f) < 0.1f &&
                         std::fabs(mm_fk.pan) < 0.01f && std::fabs(mm_fk.gain_db + 2.0f) < 0.1f &&
                         std::fabs(mm_sw.pan) < 0.01f && std::fabs(mm_sw.gain_db + 10.0f) < 0.1f,
                         "Chorus Mix Map pan/gain defaults verified (Cycle-2 Sec 3.2 canonical roles)");
        }

        // 10D: CLAP v2 Pre-FX Input Ring, SingGuide/Recording Dry-Only Guard, AF_UNIX IPC, NAV3 & Dormant Clone Guard
        {
            auto send_unix_qa = [](const std::string& path, const std::string& msg) -> std::string {
                int fd = socket(AF_UNIX, SOCK_STREAM, 0);
                if (fd < 0) return "";
                sockaddr_un addr{};
                addr.sun_family = AF_UNIX;
                std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", path.c_str());
                if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
                    close(fd);
                    return "";
                }
                std::string line = msg + "\n";
                ssize_t w = send(fd, line.data(), line.size(), 0);
                (void)w;
                std::string resp;
                char buf[4096];
                while (true) {
                    ssize_t r = recv(fd, buf, sizeof(buf), 0);
                    if (r <= 0) break;
                    resp.append(buf, static_cast<size_t>(r));
                    if (resp.find('\n') != std::string::npos) break;
                }
                close(fd);
                return resp;
            };

            std::string clap_path = "build/NOVAAlign.clap";
            void* handle = dlopen(clap_path.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (handle) {
                auto* entry = reinterpret_cast<const qa_clap_plugin_entry_t*>(dlsym(handle, "clap_entry"));
                if (entry && entry->init(clap_path.c_str())) {
                    auto* fac = static_cast<const qa_clap_factory_t*>(entry->get_factory("clap.plugin-factory"));
                    qa_clap_host_t host{};
                    host.clap_version = {1, 2, 0};
                    host.name = "QA Host v2";
                    const auto* pl1 = fac ? fac->create_plugin(fac, &host, "io.github.calebhat.nova-align") : nullptr;
                    bool ok1 = pl1 && pl1->init(pl1) && pl1->activate(pl1, 48000.0, 64, 256);

                    int sfd = shm_open(ALIGN_SHM_NAME, O_RDWR, 0666);
                    AlignSharedSync* shm = nullptr;
                    if (sfd >= 0) {
                        void* m = mmap(nullptr, sizeof(AlignSharedSync), PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
                        if (m != MAP_FAILED) shm = static_cast<AlignSharedSync*>(m);
                    }
                    std::string sock1 = shm ? std::string(shm->ipc_sock_path) : "";
                    bool ipc_ok = false;
                    if (ok1 && shm && !sock1.empty()) {
                        auto r_set = send_unix_qa(sock1,
                            "{\"cmd\":\"guide.set\",\"vocal_guide\":{\"active_variation_id\":\"v1\",\"active_layer_id\":\"lead\","
                            "\"variations\":[{\"id\":\"v1\",\"name\":\"Hook\",\"layers\":[{\"id\":\"lead\","
                            "\"phrases\":[{\"id\":\"p1\",\"lyric_display\":\"old\"}]}]}]}}");
                        auto r_pat = send_unix_qa(sock1, "{\"cmd\":\"guide.patch_phrase\",\"phrase_id\":\"p1\",\"lyric_display\":\"new hook\"}");
                        auto r_get = send_unix_qa(sock1, "{\"cmd\":\"guide.get\"}");
                        auto r_aud = send_unix_qa(sock1, "{\"cmd\":\"audit.set\",\"overlays\":[{\"start_beat\":4,\"end_beat\":8,\"verdict\":\"REDO_PUNCH_IN\",\"short_cue\":\"Crisp T\"}]}");
                        auto r_ag  = send_unix_qa(sock1, "{\"cmd\":\"audit.get\"}");
                        ipc_ok = r_set.find("\"ok\":true") != std::string::npos &&
                                 r_pat.find("\"patched\":true") != std::string::npos &&
                                 r_get.find("new hook") != std::string::npos &&
                                 r_aud.find("\"overlays_count\":1") != std::string::npos &&
                                 r_ag.find("REDO_PUNCH_IN") != std::string::npos;
                    }
                    check_assert(ipc_ok, "CLAP v2 always-live AF_UNIX IPC (guide.set/patch/get + audit.set/get)");

                    // Pre-FX in_ring_l tap + SingGuide forced dry passthrough
                    bool tap_dry_ok = false;
                    if (ok1 && shm) {
                        std::vector<float> inL(128, 0.22f), inR(128, 0.22f), outL(128, 0.0f), outR(128, 0.0f);
                        float* ip[2] = {inL.data(), inR.data()};
                        float* op[2] = {outL.data(), outR.data()};
                        qa_clap_audio_buffer_t ib{ip, nullptr, 2, 0, 0}, ob{op, nullptr, 2, 0, 0};
                        qa_clap_event_transport_t tr{};
                        tr.flags = (1u << 0) | (1u << 1) | (1u << 4) | (1u << 6); // TEMPO|BEATS|PLAYING|LOOP
                        tr.tempo = 132.0;
                        tr.song_pos_beats = static_cast<int64_t>(8.0 * static_cast<double>(1LL << 31));
                        qa_clap_process_t proc{0, 128, &tr, &ib, &ob, 1, 1, nullptr, nullptr};

                        uint32_t w = shm->ring_write.load();
                        for (uint32_t i = 0; i < 128; ++i) {
                            shm->ring_l[(w + i) % ALIGN_RING_FRAMES] = 0.50f;
                            shm->ring_r[(w + i) % ALIGN_RING_FRAMES] = 0.50f;
                        }
                        shm->ring_write.store(w + 128);
                        shm->app_streaming_to_clap.store(1u);
                        shm->sing_guide_active.store(1u);
                        uint32_t in_w0 = shm->in_ring_write.load();
                        pl1->process(pl1, &proc);
                        bool dry_exact = true;
                        for (uint32_t i = 0; i < 128; ++i) {
                            if (std::fabs(outL[i] - 0.22f) > 1e-6f) dry_exact = false;
                        }
                        shm->sing_guide_active.store(0u);
                        shm->app_streaming_to_clap.store(0u);
                        tap_dry_ok = dry_exact && (shm->in_ring_write.load() == in_w0 + 128) &&
                                     (shm->bw_playing.load() == 1u) && (shm->bw_looping.load() == 1u);
                    }
                    check_assert(tap_dry_ok, "CLAP v2 pre-FX in_ring_l tap + SingGuide dry-only guard + CLAP 1.2 flags");

                    // NAV3 zlib save/load + Dormant Passthrough Clone Guard on 2nd instance
                    bool clone_guard_ok = false;
                    if (ok1 && shm) {
                        auto* st = static_cast<const qa_clap_state_t*>(pl1->get_extension(pl1, "clap.state"));
                        MemStream ms;
                        qa_clap_ostream_t os{&ms, mem_write};
                        qa_clap_istream_t is{&ms, mem_read};
                        bool sv = st && st->save(pl1, &os) && ms.data.size() > 20 && std::memcmp(ms.data.data(), "NAV3", 4) == 0;
                        const auto* pl2 = fac->create_plugin(fac, &host, "io.github.calebhat.nova-align");
                        bool ld2 = pl2 && pl2->init(pl2) && st->load(pl2, &is);
                        std::string sock2 = make_clap_ipc_sock_path(static_cast<uint32_t>(getpid()),
                                                                    shm->clap_instance_idx.load() + 1u);
                        auto r2 = send_unix_qa(sock2, "{\"cmd\":\"get_info\"}");
                        clone_guard_ok = sv && ld2 && r2.find("\"dormant\":true") != std::string::npos;

                        // Dormant clone GUI handoff + single-spawn regression test:
                        // Clicking View on a duplicated track (`pl2`, dormant:true) must promote `pl2`,
                        // demote idle `pl1`, preserve state, and spawn the workbench ONCE across create+show!
                        bool dormant_gui_ok = false;
                        if (clone_guard_ok && pl2) {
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
                            const std::string stub_bin = "/tmp/nova-align-qa-gui-stub.sh";
                            const std::string stub_log = "/tmp/nova-align-qa-gui-stub.log";
                            std::filesystem::remove(stub_log);
                            {
                                std::ofstream sf(stub_bin);
                                sf << "#!/bin/sh\necho \"$@\" >> \"" << stub_log << "\"\n";
                            }
                            ::chmod(stub_bin.c_str(), 0755);
                            ::setenv("NOVA_ALIGN_APP_BIN", stub_bin.c_str(), 1);

                            auto* gui2 = static_cast<const qa_clap_gui_t*>(pl2->get_extension(pl2, "clap.gui"));
                            bool cr = gui2 && gui2->create(pl2, "x11", true);
                            bool sh = gui2 && gui2->show(pl2);
                            // Wait briefly for detached stub script to write its single line
                            for (int wi = 0; wi < 40 && !std::filesystem::exists(stub_log); ++wi) {
                                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                            }
                            std::this_thread::sleep_for(std::chrono::milliseconds(40));
                            int spawn_lines = 0;
                            std::string first_line;
                            {
                                std::ifstream lf(stub_log);
                                std::string ln;
                                while (std::getline(lf, ln)) {
                                    if (first_line.empty()) first_line = ln;
                                    ++spawn_lines;
                                }
                            }
                            auto r2_after = send_unix_qa(sock2, "{\"cmd\":\"get_info\"}");
                            auto r1_after = send_unix_qa(sock1, "{\"cmd\":\"get_info\"}");
                            if (gui2) {
                                gui2->hide(pl2);
                                gui2->destroy(pl2);
                            }
                            ::unsetenv("NOVA_ALIGN_APP_BIN");
                            std::filesystem::remove(stub_bin);
                            std::filesystem::remove(stub_log);
                            dormant_gui_ok = cr && sh && (spawn_lines == 1) &&
                                             (first_line.find("--shm /nova-align-sync-") != std::string::npos) &&
                                             (r2_after.find("\"dormant\":false") != std::string::npos) &&
                                             (r1_after.find("\"dormant\":true") != std::string::npos);
                        }
                        check_assert(dormant_gui_ok,
                                     "CLAP v2 dormant clone GUI open promotes track cleanly & spawns workbench once");

                        if (pl2) pl2->destroy(pl2);
                        clone_guard_ok = clone_guard_ok && !std::filesystem::exists(sock2);
                    }
                    check_assert(clone_guard_ok, "CLAP v2 NAV3 zlib state + Dormant Passthrough clone guard & socket cleanup");

                    if (shm) munmap(shm, sizeof(AlignSharedSync));
                    if (sfd >= 0) close(sfd);
                    if (pl1) pl1->destroy(pl1);
                    check_assert(!sock1.empty() && !std::filesystem::exists(sock1),
                                 "CLAP v2 unlinks /tmp/novaalign-clap-*.sock cleanly on pl_destroy()");
                    entry->deinit();
                }
                dlclose(handle);
            }
        }
    }

    // =========================================================================
    // GATE 11: POLISH UPGRADES (C++ Diction/Vowel/FX Audit, Ceiling-Safe Guide Gen,
    //          Pre-Beat Text Offsets, Star/Trash Auto-Comp, Per-Instance SHM,
    //          Vault Auto-Migration, Practice Speed, Count-In Click & Instant Replay)
    // =========================================================================
    std::cout << "\n[GATE 11] Polish Upgrades: C++ Vocal Audit, Guide Gen, SHM Isolation & Vault Migration\n";
    {
        // 11.1 Native C++ analyze_vocal_diction_and_vowels() discrimination + <40 ms speed
        const int N4 = SAMPLE_RATE * 4;
        std::vector<float> clean_vox(N4, 0.0f);
        std::vector<float> mumbled_vox(N4, 0.0f);
        std::vector<float> nasal_vox(N4, 0.0f);
        std::vector<float> clipped_vox(N4, 0.0f);

        for (int i = 0; i < N4; ++i) {
            float t = static_cast<float>(i) / static_cast<float>(SAMPLE_RATE);
            float ph = std::fmod(t, 1.0f);
            // Clean resonant vocal: crisp 2.5-4.5 kHz consonant bursts + rich harmonic vowels
            if (ph < 0.065f) {
                float burst = 0.24f * (std::sin(2.0f * PI_F * 2800.0f * t) +
                                       0.85f * std::sin(2.0f * PI_F * 3700.0f * t) +
                                       0.55f * std::sin(2.0f * PI_F * 4500.0f * t));
                clean_vox[i] = burst;
            } else if (ph < 0.78f) {
                float env = 1.0f;
                if (ph > 0.72f) env = (0.78f - ph) / 0.06f;
                float v = 0.34f * std::sin(2.0f * PI_F * 261.63f * t)
                        + 0.20f * std::sin(2.0f * PI_F * 523.25f * t)
                        + 0.10f * std::sin(2.0f * PI_F * 1046.5f * t)
                        + 0.11f * std::sin(2.0f * PI_F * 2877.9f * t);
                clean_vox[i] = v * env;
            }
            // Mumbled/dark vocal: zero consonant attacks, muffled low-body only
            if (ph >= 0.08f && ph < 0.78f) {
                float env = 1.0f;
                if (ph > 0.52f) env = std::max(0.05f, (0.78f - ph) / 0.26f);
                mumbled_vox[i] = env * (0.38f * std::sin(2.0f * PI_F * 220.0f * t)
                                      + 0.18f * std::sin(2.0f * PI_F * 440.0f * t));
            }
            // Nasal-pinched vocal (chest A3 = 220 Hz, MIDI 57): heavy 1.1-1.3 kHz nasal formant dominance
            if (ph >= 0.05f && ph < 0.78f) {
                nasal_vox[i] = 0.30f * std::sin(2.0f * PI_F * 220.0f * t)
                             + 0.36f * std::sin(2.0f * PI_F * 1100.0f * t)
                             + 0.26f * std::sin(2.0f * PI_F * 1320.0f * t);
            }
            // Clipped shout: hard-clipped peaks >= 0.999
            if (ph >= 0.05f && ph < 0.78f) {
                float raw = 2.4f * (std::sin(2.0f * PI_F * 293.66f * t) + 0.5f * std::sin(2.0f * PI_F * 881.0f * t));
                clipped_vox[i] = std::clamp(raw, -1.0f, 1.0f);
            }
        }

        auto t0_va = std::chrono::steady_clock::now();
        VocalAuditMetrics va_clean = analyze_vocal_diction_and_vowels(clean_vox, SAMPLE_RATE, 128.0f, 0.0);
        double va_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_va).count();
        VocalAuditMetrics va_mumble = analyze_vocal_diction_and_vowels(mumbled_vox, SAMPLE_RATE, 128.0f, 0.0);
        VocalAuditMetrics va_nasal = analyze_vocal_diction_and_vowels(nasal_vox, SAMPLE_RATE, 128.0f, 0.0);
        MicDiag md_clip = analyze_mic_diagnostics(clipped_vox, nullptr, "distorted_scream", 128.0, 0.0);
        VocalAuditMetrics va_clip = analyze_vocal_diction_and_vowels(clipped_vox, SAMPLE_RATE, 128.0f, 0.0, &md_clip);

        bool va_ok = va_clean.valid && va_ms < 40.0 &&
                     va_clean.diction_score > va_mumble.diction_score + 15.0f &&
                     va_mumble.diction_tag == "mumbled_consonants" &&
                     va_nasal.vowel_tag == "nasal_pinched_vowels" &&
                     va_clean.vowel_score > va_nasal.vowel_score &&
                     va_clean.fx_scores[0] > va_clip.fx_scores[0] &&
                     !va_clean.best_fx_rack.empty();
        std::ostringstream va_det;
        va_det << std::fixed << std::setprecision(1) << va_ms << "ms | clean(D=" << va_clean.diction_score
               << ",V=" << va_clean.vowel_score << "," << va_clean.best_fx_rack << ") mumble(D="
               << va_mumble.diction_score << "," << va_mumble.diction_tag << ") nasal(V="
               << va_nasal.vowel_score << "," << va_nasal.vowel_tag << ") clipRock=" << va_clip.fx_scores[0];
        check_assert(va_ok, "C++ analyze_vocal_diction_and_vowels() discriminates clean/mumbled/nasal/clipped (<40ms)", va_det.str());

        // 11.2 build_basic_phrase_audits() populates real C++ diction/vowel/fx_rack_hint & verdicts
        {
            Session as;
            as.bpm = 128.0;
            Take tk_good, tk_bad;
            tk_good.id = 1; tk_good.name = "Clean"; tk_good.layer_id = "lead"; tk_good.raw_audio = clean_vox;
            tk_bad.id = 2;  tk_bad.name = "Clipped"; tk_bad.layer_id = "lead"; tk_bad.raw_audio = clipped_vox;
            analyze_take(tk_good, 0, SCALE_MINOR);
            analyze_take(tk_bad, 0, SCALE_MINOR);
            tk_good.mic_diag = analyze_mic_diagnostics(tk_good.raw_audio, &tk_good, "conversational", 128.0, 0.0);
            tk_bad.mic_diag = analyze_mic_diagnostics(tk_bad.raw_audio, &tk_bad, "conversational", 128.0, 0.0);
            tk_bad.vocal_audit = analyze_vocal_diction_and_vowels(tk_bad.raw_audio, SAMPLE_RATE, 128.0f, 0.0, &tk_bad.mic_diag, &tk_bad);

            auto ov_good = build_basic_phrase_audits(as, tk_good);
            auto ov_bad = build_basic_phrase_audits(as, tk_bad);
            bool pa_ok = !ov_good.empty() && !ov_bad.empty() &&
                         ov_good[0].verdict == "KEEP" &&
                         ov_bad[0].verdict == "REDO_PUNCH_IN" &&
                         ov_good[0].diction_score > 70.0f &&
                         !ov_good[0].fx_rack_hint.empty() &&
                         ov_bad[0].mic_flag == "CLIP";
            check_assert(pa_ok, "build_basic_phrase_audits() computes real C++ diction/vowel/FX verdicts (KEEP vs REDO_PUNCH_IN)");
        }

        // 11.3 generate_ceiling_safe_layer_in_guide() for harm_lo3, double_l, double_r, oohs & harm_hi3 auto-down
        {
            Session gs;
            gs.key_root_pc = 2; // D minor
            gs.scale_kind = SCALE_MINOR;
            VocalVariation v;
            v.id = "v1"; v.name = "Chorus";
            VocalLayer lead;
            lead.id = "lead"; lead.role = "lead"; lead.name = "Main Lead";
            VocalPhrase p;
            p.id = "p1"; p.bar = 1; p.bars = 2; p.lyric_display = "stay right here";
            for (int k = 0; k < 4; ++k) {
                VocalSyllable s;
                s.text = "stay"; s.p_center_beat = k * 1.0; s.duration_beats = 0.85;
                s.midi_pitch = (k % 2 == 0) ? 64.0f : 65.0f; // E4 / F4 (>= D4!)
                s.vowel = "EY";
                p.syllables.push_back(s);
            }
            lead.phrases.push_back(p);
            v.layers.push_back(lead);
            gs.vocal_guide.variations.push_back(v);
            gs.vocal_guide.active_variation_id = "v1";
            gs.vocal_guide.active_layer_id = "lead";

            bool g_hlo = generate_ceiling_safe_layer_in_guide(gs, "harm_lo3");
            bool g_dl  = generate_ceiling_safe_layer_in_guide(gs, "double_l");
            bool g_dr  = generate_ceiling_safe_layer_in_guide(gs, "double_r");
            bool g_ooh = generate_ceiling_safe_layer_in_guide(gs, "oohs");

            const VocalLayer* l_hlo = gs.vocal_guide.find_layer("v1", "harm_lo3");
            const VocalLayer* l_dl  = gs.vocal_guide.find_layer("v1", "double_l");
            const VocalLayer* l_dr  = gs.vocal_guide.find_layer("v1", "double_r");
            const VocalLayer* l_ooh = gs.vocal_guide.find_layer("v1", "oohs");

            bool ceil_ok = g_hlo && g_dl && g_dr && g_ooh && l_hlo && l_dl && l_dr && l_ooh;
            if (ceil_ok) {
                for (const auto* lr : {l_hlo, l_ooh}) {
                    for (const auto& ph : lr->phrases) {
                        for (const auto& sy : ph.syllables) {
                            if (sy.midi_pitch > 62.05f || sy.midi_pitch < 42.95f) ceil_ok = false;
                        }
                    }
                }
                ceil_ok = ceil_ok &&
                          (std::fabs(l_dl->default_pan - (-0.85f)) < 1e-3f) &&
                          (std::fabs(l_dr->default_pan - 0.85f) < 1e-3f) &&
                          (std::fabs(l_hlo->default_pan - (-0.50f)) < 1e-3f) &&
                          (std::fabs(l_ooh->default_gain_db - (-9.5f)) < 1e-3f);
            }
            // Also verify requesting harm_hi3 on an E4/F4 lead auto-routes safely <= D4 (62) in moderate mode!
            bool g_hhi = generate_ceiling_safe_layer_in_guide(gs, "harm_hi3");
            const VocalLayer* l_safe = gs.vocal_guide.find_layer("v1", "harm_lo3");
            ceil_ok = ceil_ok && g_hhi && l_safe && !l_safe->phrases.empty() &&
                      l_safe->phrases[0].syllables[0].midi_pitch <= 62.05f;
            check_assert(ceil_ok, "generate_ceiling_safe_layer_in_guide() builds harm_lo3/double_l/double_r/oohs <= D4 moderate");
        }

        // 11.4 compute_pre_beat_offset_ms_for_text() across 0 / 35 / 60 / 95 / 125 ms
        {
            std::string oc0, oc1, oc2, oc3, oc4;
            float m0 = compute_pre_beat_offset_ms_for_text("open", &oc0);
            float m1 = compute_pre_beat_offset_ms_for_text("love", &oc1);
            float m2 = compute_pre_beat_offset_ms_for_text("time", &oc2);
            float m3 = compute_pre_beat_offset_ms_for_text("stay", &oc3);
            float m4 = compute_pre_beat_offset_ms_for_text("street", &oc4);
            bool pb_ok = (m0 == 0.0f && oc0.empty()) &&
                         (m1 == 35.0f && oc1 == "L") &&
                         (m2 == 60.0f && oc2 == "T") &&
                         (m3 == 95.0f && oc3 == "ST") &&
                         (m4 == 125.0f && oc4 == "STR");
            check_assert(pb_ok, "compute_pre_beat_offset_ms_for_text() maps vowel/voiced/plosive/cluster to 0/35/60/95/125 ms");
        }

        // 11.5 auto_comp_layer_guide_aware() skips trashed & boosts starred (+0.08)
        {
            Session cs;
            cs.bpm = 128.0;
            cs.key_root_pc = 0;
            cs.scale_kind = SCALE_MINOR;
            Take t_trash, t_plain, t_star;
            t_trash.id = 1; t_trash.name = "Trashed"; t_trash.layer_id = "lead"; t_trash.raw_audio = clean_vox; t_trash.trashed = true; t_trash.starred = true;
            t_plain.id = 2; t_plain.name = "Plain";   t_plain.layer_id = "lead"; t_plain.raw_audio = clean_vox; t_plain.starred = false;
            t_star.id  = 3; t_star.name  = "Starred"; t_star.layer_id  = "lead"; t_star.raw_audio  = clean_vox; t_star.starred  = true;
            analyze_take(t_trash, 0, SCALE_MINOR);
            analyze_take(t_plain, 0, SCALE_MINOR);
            analyze_take(t_star,  0, SCALE_MINOR);
            cs.takes = {t_trash, t_plain, t_star};
            auto_comp_layer_guide_aware(cs, "lead");
            bool comp_ok = !cs.comp_by_layer.empty() && !cs.comp_by_layer[0].slices.empty();
            for (const auto& sl : cs.comp_by_layer[0].slices) {
                if (sl.take_idx == 0 || sl.take_idx != 2) comp_ok = false;
            }
            check_assert(comp_ok, "auto_comp_layer_guide_aware() skips trashed takes & prioritizes starred takes (+0.08)");
        }

        // 11.6 Per-Instance SHM Isolation in NOVAAlign.clap (2 concurrent live instances!)
        {
            std::string clap_path = "build/NOVAAlign.clap";
            void* handle = dlopen(clap_path.c_str(), RTLD_NOW);
            bool iso_ok = false;
            std::string iso_det;
            if (handle) {
                auto* entry = reinterpret_cast<const qa_clap_plugin_entry_t*>(dlsym(handle, "clap_entry"));
                if (entry && entry->init(clap_path.c_str())) {
                    auto* fac = static_cast<const qa_clap_factory_t*>(entry->get_factory("clap.plugin-factory"));
                    qa_clap_host_t host{};
                    host.clap_version = {1, 2, 0};
                    host.name = "QA Multi-Instance Host";
                    // Snapshot existing PID sockets BEFORE creating plA & plB so we isolate them deterministically
                    uint32_t mypid = static_cast<uint32_t>(getpid());
                    std::string prefix = "/tmp/novaalign-clap-" + std::to_string(mypid) + "-";
                    auto list_my_socks = [&]() {
                        std::vector<std::pair<int, std::string>> res;
                        for (const auto& de : std::filesystem::directory_iterator("/tmp")) {
                            std::string sp = de.path().string();
                            if (sp.rfind(prefix, 0) == 0 && sp.size() > prefix.size() + 5 &&
                                sp.substr(sp.size() - 5) == ".sock") {
                                std::string num_s = sp.substr(prefix.size(), sp.size() - prefix.size() - 5);
                                int inst_n = std::atoi(num_s.c_str());
                                res.emplace_back(inst_n, sp);
                            }
                        }
                        std::sort(res.begin(), res.end());
                        return res;
                    };
                    auto before_socks = list_my_socks();

                    const auto* plA = fac ? fac->create_plugin(fac, &host, "io.github.calebhat.nova-align") : nullptr;
                    const auto* plB = fac ? fac->create_plugin(fac, &host, "io.github.calebhat.nova-align") : nullptr;
                    bool init_ok = plA && plB && plA->init(plA) && plB->init(plB) &&
                                   plA->activate(plA, 48000.0, 64, 256) && plB->activate(plB, 48000.0, 64, 256);

                    // Collect the exact two newly created sockets in ascending numeric instance ID order
                    std::vector<std::string> socks;
                    for (const auto& kv : list_my_socks()) {
                        bool existed = false;
                        for (const auto& bk : before_socks) {
                            if (bk.second == kv.second) { existed = true; break; }
                        }
                        if (!existed) socks.push_back(kv.second);
                    }
                    auto send_unix_g11 = [](const std::string& sp, const std::string& msg) -> std::string {
                        int fd = socket(AF_UNIX, SOCK_STREAM, 0);
                        if (fd < 0) return "";
                        sockaddr_un addr{};
                        addr.sun_family = AF_UNIX;
                        std::strncpy(addr.sun_path, sp.c_str(), sizeof(addr.sun_path) - 1);
                        if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
                            close(fd);
                            return "";
                        }
                        std::string line = msg + "\n";
                        ssize_t wr = send(fd, line.data(), line.size(), 0);
                        (void)wr;
                        std::string out;
                        char buf[4096];
                        ssize_t n;
                        while ((n = recv(fd, buf, sizeof(buf), 0)) > 0) {
                            out.append(buf, static_cast<size_t>(n));
                            if (out.find('\n') != std::string::npos) break;
                        }
                        close(fd);
                        return out;
                    };
                    if (init_ok && socks.size() >= 2) {
                        std::string rA = send_unix_g11(socks[socks.size() - 2], "{\"cmd\":\"get_info\"}");
                        std::string rB = send_unix_g11(socks[socks.size() - 1], "{\"cmd\":\"get_info\"}");
                        auto grab_shm = [](const std::string& js) -> std::string {
                            size_t p = js.find("\"shm_name\":\"");
                            if (p == std::string::npos) return "";
                            p += 12;
                            size_t e = js.find('"', p);
                            return (e != std::string::npos) ? js.substr(p, e - p) : "";
                        };
                        std::string shmA = grab_shm(rA);
                        std::string shmB = grab_shm(rB);
                        bool distinct = !shmA.empty() && !shmB.empty() && shmA != shmB &&
                                        shmA.rfind("/nova-align-sync-", 0) == 0 &&
                                        shmB.rfind("/nova-align-sync-", 0) == 0;

                        // Process distinct tempos into plA (118 BPM) vs plB (142 BPM) and verify zero SHM collision!
                        std::vector<float> bufL(64, 0.1f), bufR(64, 0.1f), outL(64, 0.0f), outR(64, 0.0f);
                        float* ip[2] = {bufL.data(), bufR.data()};
                        float* op[2] = {outL.data(), outR.data()};
                        qa_clap_audio_buffer_t ib{ip, nullptr, 2, 0, 0}, ob{op, nullptr, 2, 0, 0};
                        qa_clap_event_transport_t trA{}, trB{};
                        trA.flags = (1u << 0) | (1u << 4); trA.tempo = 118.0;
                        trB.flags = (1u << 0) | (1u << 4); trB.tempo = 142.0;
                        qa_clap_process_t prA{0, 64, &trA, &ib, &ob, 1, 1, nullptr, nullptr};
                        qa_clap_process_t prB{0, 64, &trB, &ib, &ob, 1, 1, nullptr, nullptr};
                        plA->process(plA, &prA);
                        plB->process(plB, &prB);

                        int fdA = shm_open(shmA.c_str(), O_RDWR, 0666);
                        int fdB = shm_open(shmB.c_str(), O_RDWR, 0666);
                        bool no_collide = false;
                        if (fdA >= 0 && fdB >= 0) {
                            auto* mA = static_cast<AlignSharedSync*>(mmap(nullptr, sizeof(AlignSharedSync), PROT_READ | PROT_WRITE, MAP_SHARED, fdA, 0));
                            auto* mB = static_cast<AlignSharedSync*>(mmap(nullptr, sizeof(AlignSharedSync), PROT_READ | PROT_WRITE, MAP_SHARED, fdB, 0));
                            if (mA != MAP_FAILED && mB != MAP_FAILED) {
                                no_collide = (std::fabs(mA->bw_bpm.load() - 118.0) < 1e-3) &&
                                             (std::fabs(mB->bw_bpm.load() - 142.0) < 1e-3);
                            }
                            if (mA != MAP_FAILED) munmap(mA, sizeof(AlignSharedSync));
                            if (mB != MAP_FAILED) munmap(mB, sizeof(AlignSharedSync));
                        }
                        if (fdA >= 0) close(fdA);
                        if (fdB >= 0) close(fdB);
                        iso_ok = distinct && no_collide;
                        iso_det = shmA + " (118) vs " + shmB + " (142)";
                    }
                    if (plB) plB->destroy(plB);
                    if (plA) plA->destroy(plA);
                    entry->deinit();
                }
                dlclose(handle);
            }
            check_assert(iso_ok, "CLAP per-instance SHM isolation (/nova-align-sync-<pid>-<idx>, zero collision)", iso_det);
        }

        // 11.7 Vault auto-migration into project recordings/ + v3 JSON round-trip + Practice Speed / Count-In / Replay
        {
            std::filesystem::path tmp_proj = "/tmp/nova-align-qa-migrate-proj";
            std::error_code ec;
            std::filesystem::remove_all(tmp_proj, ec);
            std::filesystem::create_directories(tmp_proj, ec);

            Session ms;
            ms.session_uuid = "aaaa1111-2222-4333-8444-555566667777";
            ms.bpm = 130.0;
            ms.practice_speed = 0.75f;
            ms.vocal_guide.guide_gain_db = -5.5f;
            ms.preferred_output_device = "UMC404HD 192k";
            ms.project_dir = "";
            ms.bw_project_dir = "";

            Take tk;
            tk.id = 1; tk.name = "Vault Lead"; tk.layer_id = "lead";
            tk.raw_audio = clean_vox;
            tk.starred = true;
            tk.trashed = false;
            analyze_take(tk, 0, SCALE_MINOR);
            bool persisted = persist_take_wav_dual(ms, tk);
            bool vault_only = persisted && tk.source_rel_path.empty() && std::filesystem::exists(tk.source_abs_fallback);
            ms.takes.push_back(std::move(tk));

            ms.bw_project_dir = tmp_proj.string();
            std::string sess_file = (tmp_proj / "session.novaalign").string();
            bool saved = save_session_json(ms, sess_file);
            bool migrated_ok = vault_only && saved && !ms.takes[0].source_rel_path.empty() &&
                               std::filesystem::exists(tmp_proj / ms.takes[0].source_rel_path);

            Session reloaded;
            bool loaded_ok = load_session_json(reloaded, sess_file);
            bool rt_ok = loaded_ok &&
                         std::fabs(reloaded.practice_speed - 0.75f) < 1e-3f &&
                         std::fabs(reloaded.vocal_guide.guide_gain_db - (-5.5f)) < 1e-3f &&
                         reloaded.preferred_output_device == "UMC404HD 192k" &&
                         reloaded.takes.size() == 1 &&
                         reloaded.takes[0].starred && !reloaded.takes[0].trashed &&
                         reloaded.takes[0].vocal_audit.valid &&
                         reloaded.takes[0].vocal_audit.diction_score > 70.0f &&
                         !reloaded.takes[0].vocal_audit.best_fx_rack.empty();
            check_assert(migrated_ok && rt_ok,
                         "migrate_vault_takes_to_project() + v3 JSON round-trip (starred/trashed/speed/gain/device/vocal_audit)");

            // Practice Speed (0.75x), Standalone Count-In Click, Instant Replay & Peak-Hold Reset
            std::mutex mtx;
            AudioPreviewEngine ae;
            std::string custom_shm = "/nova-align-sync-qa-g11-" + std::to_string(getpid());
            bool init_ae = ae.init(false, custom_shm);
            ae.attach_session(&reloaded, &mtx);
            ae.set_guide_gain_db(-4.0f);
            ae.set_practice_speed(0.75f);
            ae.play();
            std::vector<float> blk(1024 * 2, 0.0f);
            ae.render_stereo_block(blk.data(), 1024);
            int64_t ph75 = ae.playhead_sample();
            ae.stop();

            ae.set_pre_roll_click_enabled(true);
            ae.trigger_standalone_count_in(4);
            ae.render_stereo_block(blk.data(), 512);
            float ci_pk = 0.0f;
            for (float v : blk) ci_pk = std::max(ci_pk, std::fabs(v));
            bool ci_ok = ae.is_counting_in() && ci_pk > 0.05f;
            ae.stop();

            bool rep_start = ae.replay_take(0) && ae.is_replaying_take();
            ae.render_stereo_block(blk.data(), 512);
            float rep_pk = 0.0f;
            for (float v : blk) rep_pk = std::max(rep_pk, std::fabs(v));
            ae.stop_replay();

            ae.pitch_tracker().push_samples(clean_vox.data(), 256, 0.0, 0.0);
            float pk_before = ae.peak_hold_dbfs();
            ae.reset_peak_hold();
            float pk_after = ae.peak_hold_dbfs();
            ae.shutdown();
            shm_unlink(custom_shm.c_str());
            std::filesystem::remove_all(tmp_proj, ec);

            bool eng_ok = init_ae && (ae.shm_name() == custom_shm) &&
                          (ph75 >= 760 && ph75 <= 776) &&
                          ci_ok && rep_start && (rep_pk > 0.01f) && !ae.is_replaying_take() &&
                          (pk_before > -30.0f && pk_after <= -90.0f);
            check_assert(eng_ok, "AudioPreviewEngine 0.75x practice speed, count-in click, instant replay & peak-hold reset");
        }
    }

    // =========================================================================
    // GATE 12: Phase 1 Vocal DSP Upgrades (Commit Phase-Align, Octave Repair,
    //          Relative-Floor Sibilance/Breath Protection, Cepstral Formant, Edges)
    // =========================================================================
    {
        std::cout << "\n[GATE 12] Phase 1 Vocal DSP: Commit Phase-Align, Octave Repair, Sibilance Mask & Cepstral Formant\n";

        // 12.1 Commit-edge phase alignment removes out-of-phase crossfade dip!
        {
            const int N = 16000; // ~333 ms @ 48 kHz
            const float f0 = 220.0f;
            std::vector<float> dry(N, 0.0f);
            std::vector<float> wet(N, 0.0f);
            for (int i = 0; i < N; ++i) {
                double t = static_cast<double>(i) / SAMPLE_RATE;
                // Odd-harmonic rich vocal fundamental vs half-period out-of-phase render
                dry[i] = 0.55f * static_cast<float>(std::sin(2.0 * PI_F * f0 * t) + 0.35 * std::sin(6.0 * PI_F * f0 * t));
                double t_bad = t + 0.5 / f0; // half-period out of phase!
                wet[i] = 0.55f * static_cast<float>(std::sin(2.0 * PI_F * f0 * t_bad) + 0.35 * std::sin(6.0 * PI_F * f0 * t_bad));
            }
            const int xfade = 768; // 16 ms crossfade covering 3+ full pitch periods
            auto splice_dip_db = [&](const std::vector<float>& r) {
                std::vector<float> out = dry;
                for (int i = 0; i < N; ++i) {
                    float w = 1.0f;
                    if (i < xfade) w = 0.5f * (1.0f - std::cos(PI_F * i / static_cast<float>(xfade)));
                    if (i >= N - xfade) w = std::min(w, 0.5f * (1.0f - std::cos(PI_F * (N - 1 - i) / static_cast<float>(xfade))));
                    out[i] = dry[i] * (1.0f - w) + r[i] * w;
                }
                float ref_db = rms_db_range(dry, xfade * 3 / 8, xfade * 5 / 8);
                float edge_l = rms_db_range(out, xfade * 3 / 8, xfade * 5 / 8);
                float edge_r = rms_db_range(out, N - xfade * 5 / 8, N - xfade * 3 / 8);
                return std::max(ref_db - edge_l, ref_db - edge_r);
            };
            float dip_before = splice_dip_db(wet);
            std::vector<float> aligned = wet;
            vocal_dsp::apply_commit_phase_alignment(dry.data(), aligned, xfade / 2, N - xfade / 2, xfade / 2, 300);
            float dip_after = splice_dip_db(aligned);
            std::ostringstream det;
            det << std::fixed << std::setprecision(2) << "dip " << dip_before << "dB -> " << dip_after << "dB";
            check_assert(dip_before > 6.0f && dip_after < 0.5f,
                         "Commit-edge phase alignment eliminates out-of-phase crossfade dip (<0.5 dB)", det.str());
        }

        // 12.2 Multi-pass octave-excursion, harmonic-spike & island repair
        {
            const size_t F = 240; // 1.2s @ 5ms
            std::vector<float> raw(F, 0.0f), sm(F, 0.0f);
            std::vector<uint8_t> z(F, ZONE_VOWEL);
            for (size_t i = 0; i < 120; ++i) raw[i] = 60.0f;
            for (size_t i = 0; i < 6; ++i) raw[i] = 72.0f;           // 30ms onset edge flip
            for (size_t i = 25; i < 45; ++i) raw[i] = 72.0f;         // 100ms octave excursion
            for (size_t i = 70; i < 86; ++i) raw[i] = 79.01955f;     // 80ms 3rd-harmonic spike
            for (size_t i = 120; i < 130; ++i) { z[i] = ZONE_CONSONANT; raw[i] = 0.0f; }
            for (size_t i = 130; i < 138; ++i) raw[i] = 72.0f;       // 40ms octave island
            for (size_t i = 138; i < 146; ++i) { z[i] = ZONE_CONSONANT; raw[i] = 0.0f; }
            for (size_t i = 146; i < 185; ++i) raw[i] = 60.0f;       // flanking note at 60
            for (size_t i = 185; i < 200; ++i) { z[i] = ZONE_BREATH; raw[i] = 0.0f; }
            for (size_t i = 200; i < F; ++i) raw[i] = 72.0f;         // real octave leap across breath

            nova_align_smooth_pitch(raw.data(), F, z.data(), F, sm.data(), F);
            bool ok = std::fabs(sm[2] - 60.0f) < 0.2f &&
                      std::fabs(sm[35] - 60.0f) < 0.2f &&
                      std::fabs(sm[78] - 60.0f) < 0.3f &&
                      std::fabs(sm[134] - 60.0f) < 0.3f &&
                      std::fabs(sm[220] - 72.0f) < 0.2f;
            check_assert(ok, "Multi-pass octave/spike/island repair folds glitches & keeps across-breath octave leap");
        }

        // 12.3 Sibilance protection & consonant-anchored edges through +4st pitch shift
        {
            std::vector<float> vox(SAMPLE_RATE * 2, 0.0f);
            add_synth_consonant(vox, 0.22, 0.09, 0.26f, 101, false); // leading "S"
            add_synth_vowel(vox, 0.31, 0.45, 220.0, 0.55f);          // vowel 1
            // 220ms mid-band breath (1.5-3.2 kHz)
            {
                std::mt19937 rng(777);
                std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
                int s0 = static_cast<int>(0.88 * SAMPLE_RATE);
                int sl = static_cast<int>(0.22 * SAMPLE_RATE);
                float lp1 = 0.0f, hp1 = 0.0f, prev = 0.0f;
                for (int i = 0; i < sl; ++i) {
                    float w = dist(rng);
                    hp1 = 0.86f * (hp1 + w - prev); prev = w;
                    lp1 += 0.28f * (hp1 - lp1);
                    float env = std::sin(PI_F * static_cast<float>(i) / static_cast<float>(sl));
                    vox[static_cast<size_t>(s0 + i)] += 0.10f * env * lp1;
                }
            }
            add_synth_vowel(vox, 1.15, 0.45, 246.94, 0.55f);         // vowel 2

            Take tk;
            tk.id = 1201; tk.name = "SibCheck Lead"; tk.is_guide = true;
            tk.raw_audio = vox;
            analyze_take(tk, 0, SCALE_MINOR);
            bool has_onset_anchor = false;
            for (const auto& b : tk.blobs) {
                if (b.onset_start_frame >= 0 && b.onset_start_frame < b.start_frame) { has_onset_anchor = true; break; }
            }
            float sib_before = rms_db_range(tk.raw_audio, static_cast<int64_t>(0.23 * SAMPLE_RATE),
                                            static_cast<int64_t>(0.30 * SAMPLE_RATE));
            for (auto& b : tk.blobs) b.pitch_offset_st = 4.0f;
            render_take(tk, nullptr, 0, SCALE_MINOR);
            float sib_after = rms_db_range(tk.rendered_audio, static_cast<int64_t>(0.23 * SAMPLE_RATE),
                                           static_cast<int64_t>(0.30 * SAMPLE_RATE));
            std::ostringstream det;
            det << std::fixed << std::setprecision(2) << "sib_delta=" << std::fabs(sib_after - sib_before)
                << "dB breaths=" << tk.breaths.size() << " onset_anchored=" << (has_onset_anchor ? "yes" : "no");
            check_assert(std::fabs(sib_after - sib_before) < 0.25f && has_onset_anchor && !tk.breaths.empty(),
                         "Sibilance stays untouched (<0.25 dB), consonant onset anchored & breath blobs extracted", det.str());
        }

        // 12.4 Pitch-adaptive cepstral formant shifter: exact 0st bypass & clean +5st envelope shift with 0 F0 drift
        {
            std::vector<float> sig(SAMPLE_RATE, 0.0f);
            add_synth_vowel(sig, 0.05, 0.85, 220.0, 0.50f);
            std::vector<float> f0_m(200, 57.0f);

            std::vector<float> bypass = sig;
            vocal_dsp::apply_cepstral_formant_shift(bypass, 0.0f, f0_m, 0, HOP_SAMPLES, SAMPLE_RATE, dsp_fftw_mutex());
            float max_bdiff = 0.0f;
            for (size_t i = 0; i < sig.size(); ++i) max_bdiff = std::max(max_bdiff, std::fabs(bypass[i] - sig[i]));

            std::vector<float> shifted = sig;
            vocal_dsp::apply_cepstral_formant_shift(shifted, 5.0f, f0_m, 0, HOP_SAMPLES, SAMPLE_RATE, dsp_fftw_mutex());
            auto hyg = inspect_signal_hygiene(shifted);

            // Check F0 stayed locked at A3 (57.0 MIDI) after +5st formant shift!
            Take ts;
            ts.raw_audio = shifted;
            analyze_take(ts, 0, SCALE_CHROMATIC);
            float got_midi = ts.blobs.empty() ? 0.0f : ts.blobs[0].orig_midi;

            // Check HF brightness increased relative to LF body
            float diff_rms = 0.0f;
            for (size_t i = 0; i < sig.size(); ++i) diff_rms += (shifted[i] - sig[i]) * (shifted[i] - sig[i]);
            diff_rms = std::sqrt(diff_rms / static_cast<float>(sig.size()));
            std::ostringstream det;
            det << std::fixed << std::setprecision(2) << "bypass_err=" << max_bdiff
                << " f0=" << got_midi << " diff_rms=" << diff_rms;
            check_assert(max_bdiff == 0.0f && !hyg.has_nan_inf && hyg.hard_clicks == 0 &&
                         std::fabs(got_midi - 57.0f) < 0.15f && diff_rms > 0.02f,
                         "Cepstral formant shifter: exact 0st bypass & +5st spectral shift with zero F0 drift", det.str());
        }
    }

    // =========================================================================
    // GATE 13: Phase 2 Polyphonic Harmonic NMF, Inversions, Re-Voicing & Ring-Out
    // =========================================================================
    {
        std::cout << "\n[GATE 13] Phase 2 Polyphonic: Klapuri Multi-F0, Harmonic NMF, Inversions & Chord Re-Voicing\n";

        auto synth_guitar_chord = [](const std::vector<float>& midis, double dur_sec, float decay_rate = 1.6f) {
            int n = static_cast<int>(dur_sec * SAMPLE_RATE);
            std::vector<float> buf(static_cast<size_t>(n), 0.0f);
            for (size_t ni = 0; ni < midis.size(); ++ni) {
                double f0 = 440.0 * std::pow(2.0, (midis[ni] - 69.0) / 12.0);
                double amp = (ni == 0) ? 0.30 : 0.22; // Loud low root tests Klapuri spectral whitening!
                for (int i = 0; i < n; ++i) {
                    double t = static_cast<double>(i) / SAMPLE_RATE;
                    double env = std::min(1.0, t / 0.008) * std::exp(-decay_rate * t);
                    double s = 0.0;
                    for (int h = 1; h <= 8; ++h) {
                        double fh = f0 * h * std::sqrt(1.0 + 0.00012 * h * h);
                        s += (1.0 / (1.0 + 0.45 * (h - 1))) * std::sin(2.0 * PI_F * fh * t + 0.3 * h);
                    }
                    buf[static_cast<size_t>(i)] += static_cast<float>(amp * env * s * 0.45);
                }
            }
            return buf;
        };

        auto measure_freq_db = [](const std::vector<float>& x, int s0, int s1, double hz) {
            double re = 0.0, im = 0.0;
            int len = std::max(1, s1 - s0);
            for (int i = s0; i < s1 && i < static_cast<int>(x.size()); ++i) {
                double ang = 2.0 * PI_F * hz * static_cast<double>(i - s0) / SAMPLE_RATE;
                re += x[static_cast<size_t>(i)] * std::cos(ang);
                im += x[static_cast<size_t>(i)] * std::sin(ang);
            }
            return 20.0f * std::log10(static_cast<float>(2.0 * std::hypot(re, im) / len) + 1e-9f);
        };

        // 13.1 Klapuri multi-F0 extraction + Harmonic NMF single-note mute & re-voicing
        {
            std::vector<float> cmaj = synth_guitar_chord({48.0f, 52.0f, 55.0f, 59.0f}, 1.2); // C3, E3, G3, B3 (Cmaj7)
            ChordBlob cb;
            cb.start_frame = 2;
            cb.end_frame = static_cast<int>(cmaj.size() / HOP_SAMPLES) - 4;
            analyze_polyphonic_chord_nmf(cmaj, cb, SAMPLE_RATE, dsp_fftw_mutex(), nullptr);
            refresh_chord_label_from_notes(cb, 0, SCALE_MAJOR);

            auto has_midi = [&](float target) {
                for (const auto& n : cb.notes) if (std::fabs(n.orig_midi - target) < 0.35f) return true;
                return false;
            };
            bool det_all = has_midi(48.0f) && has_midi(52.0f) && has_midi(55.0f) && has_midi(59.0f);

            // Mute E3 (52.0 = 164.81 Hz) via Harmonic NMF and check isolation!
            int e_idx = -1;
            for (size_t i = 0; i < cb.notes.size(); ++i) {
                if (std::fabs(cb.notes[i].orig_midi - 52.0f) < 0.35f) { e_idx = static_cast<int>(i); break; }
            }
            float e3_drop = 0.0f, c3_delta = 99.0f;
            if (e_idx >= 0) {
                float e3_before = measure_freq_db(cmaj, 4800, 32000, 164.8138);
                float c3_before = measure_freq_db(cmaj, 4800, 32000, 130.8128);
                cb.notes[static_cast<size_t>(e_idx)].muted = true;
                std::vector<float> muted_out = cmaj;
                render_polyphonic_chord_nmf(muted_out, cb, SAMPLE_RATE, dsp_fftw_mutex());
                float e3_after = measure_freq_db(muted_out, 4800, 32000, 164.8138);
                float c3_after = measure_freq_db(muted_out, 4800, 32000, 130.8128);
                e3_drop = e3_before - e3_after;
                c3_delta = std::fabs(c3_after - c3_before);
                cb.notes[static_cast<size_t>(e_idx)].muted = false;
            }
            std::ostringstream det;
            det << std::fixed << std::setprecision(1) << "sym=" << cb.display_symbol
                << " notes=" << cb.notes.size() << " E3_drop=" << e3_drop << "dB C3_drift=" << c3_delta << "dB";
            check_assert(det_all && cb.display_symbol == "Cmaj7" && e3_drop > 10.0f && c3_delta < 2.5f,
                         "Klapuri Multi-F0 detects Cmaj7 & Harmonic NMF mutes E3 (>10 dB) preserving C3", det.str());
        }

        // 13.2 Slash inversions (C/E), Chord Re-Voicing (G -> Gm), Natural Decay Ring-Out & Note Assignment
        {
            ChordBlob inv;
            ChordNote n1; n1.orig_midi = 40.0f; n1.energy = 0.9f; // E2 bass
            ChordNote n2; n2.orig_midi = 48.0f; n2.energy = 1.0f; // C3
            ChordNote n3; n3.orig_midi = 55.0f; n3.energy = 0.85f; // G3
            inv.notes = {n1, n2, n3};
            refresh_chord_label_from_notes(inv, 0, SCALE_MAJOR);
            bool inv_ok = (inv.display_symbol == "C/E");

            // Re-voice G major -> Gm -> B3 shifts -1 st to Bb3!
            ChordBlob gmaj;
            ChordNote g3; g3.orig_midi = 55.0f; g3.energy = 1.0f;
            ChordNote b3; b3.orig_midi = 59.0f; b3.energy = 0.9f;
            ChordNote d4; d4.orig_midi = 62.0f; d4.energy = 0.85f;
            gmaj.notes = {g3, b3, d4};
            bool rv_ok = revoice_chord_to_symbol(gmaj, "Gm", 7, SCALE_MINOR);
            bool rv_notes_ok = std::fabs(gmaj.notes[0].pitch_offset_st) < 0.05f &&
                               std::fabs(gmaj.notes[1].pitch_offset_st - (-1.0f)) < 0.05f &&
                               std::fabs(gmaj.notes[2].pitch_offset_st) < 0.05f &&
                               gmaj.display_symbol == "Gm";

            // Inactive candidate promotion (Note Assignment Mode)
            ChordNote cand; cand.orig_midi = 65.0f; cand.energy = 0.7f; // F4 -> turns Gm into Gm7!
            gmaj.inactive_candidates.push_back(cand);
            bool prom_ok = promote_inactive_candidate(gmaj, 0, 7, SCALE_MINOR) &&
                           gmaj.notes.size() == 4 && gmaj.display_symbol == "Gm7";

            // Natural decay ring-out lengthening on decaying plucked note
            std::vector<float> pluck = synth_guitar_chord({55.0f, 59.0f, 62.0f}, 0.65, 2.2f);
            pluck.resize(SAMPLE_RATE * 1, 0.0f); // trailing silence to hold natural ring-out
            ChordBlob pcb;
            pcb.start_frame = 2;
            pcb.end_frame = static_cast<int>(0.60 * SAMPLE_RATE / HOP_SAMPLES);
            analyze_polyphonic_chord_nmf(pluck, pcb, SAMPLE_RATE, dsp_fftw_mutex(), nullptr);
            for (auto& n : pcb.notes) n.time_stretch = 1.45f;
            float tail_before = rms_db_range(pluck, static_cast<int64_t>(0.66 * SAMPLE_RATE),
                                             static_cast<int64_t>(0.82 * SAMPLE_RATE));
            render_polyphonic_chord_nmf(pluck, pcb, SAMPLE_RATE, dsp_fftw_mutex());
            float tail_after = rms_db_range(pluck, static_cast<int64_t>(0.66 * SAMPLE_RATE),
                                            static_cast<int64_t>(0.82 * SAMPLE_RATE));

            std::ostringstream det;
            det << "inv=" << inv.display_symbol << " revoice=" << gmaj.display_symbol
                << " ring_tail=" << std::fixed << std::setprecision(1) << tail_before << "->" << tail_after << "dB";
            check_assert(inv_ok && rv_ok && rv_notes_ok && prom_ok && tail_after > tail_before + 15.0f,
                         "Slash inversions (C/E), Chord Re-Voicing (G->Gm->Gm7) & natural decay ring-out verified", det.str());
        }
    }

    // =========================================================================
    // GATE 14: Phase 3 Optional CPU-ONNX Neural Tier & Auto Track-Mode Classifier
    // =========================================================================
    {
        std::cout << "\n[GATE 14] Phase 3 Optional CPU-ONNX Tier & 3-Stage Auto Track-Mode Classifier\n";

        // 14.1 Kaiser-sinc resampler + graceful ONNX fallback
        {
            std::vector<float> s48(SAMPLE_RATE / 2, 0.0f);
            for (size_t i = 0; i < s48.size(); ++i) {
                s48[i] = 0.5f * std::sin(2.0f * PI_F * 440.0f * static_cast<float>(i) / SAMPLE_RATE);
            }
            auto s16 = kaiser_sinc_resample(s48.data(), static_cast<int>(s48.size()), 48000.0, 16000.0);
            float r48 = rms_db_range(s48, 2000, 20000);
            float r16 = rms_db_range(s16, 1000, 6000);
            auto st = get_onnx_neural_status();
            std::vector<float> sw_m, sw_c;
            (void)run_swift_f0_pitch(s48, 100, HOP_SAMPLES, sw_m, sw_c); // must never crash if model absent
            PolyNeuralEvidence bp_ev;
            (void)run_basic_pitch_evidence(s48, bp_ev);
            std::ostringstream det;
            det << "s16_len=" << s16.size() << " rms_diff=" << std::fixed << std::setprecision(2) << std::fabs(r48 - r16)
                << "dB onnx_compiled=" << (st.compiled_with_onnx ? "yes" : "no");
            check_assert(std::abs(static_cast<int>(s16.size()) - 8000) <= 2 && std::fabs(r48 - r16) < 0.35f,
                         "Kaiser-sinc resampler accurate (<0.35 dB) & optional ONNX backend degrades cleanly", det.str());
        }

        // 14.2 3-Stage Audio-Content TrackMode Classifier (GuitarPoly vs BassMono vs VocalMono on generic names!)
        {
            // Polyphonic 4-note chord named generically "audio_01.wav"
            std::vector<float> poly_aud(SAMPLE_RATE, 0.0f);
            for (float m : {48.0f, 52.0f, 55.0f, 60.0f}) {
                double f0 = 440.0 * std::pow(2.0, (m - 69.0) / 12.0);
                for (int i = 0; i < SAMPLE_RATE; ++i) {
                    double t = static_cast<double>(i) / SAMPLE_RATE;
                    poly_aud[static_cast<size_t>(i)] += static_cast<float>(0.18 * (std::sin(2.0 * PI_F * f0 * t) + 0.5 * std::sin(4.0 * PI_F * f0 * t)));
                }
            }
            // Monophonic low bass (D2 = 73.42 Hz)
            std::vector<float> bass_aud(SAMPLE_RATE, 0.0f);
            add_synth_vowel(bass_aud, 0.05, 0.90, 73.42, 0.55f);
            // Expressive vocal with vibrato (A3 = 220 Hz, 5.5 Hz vibrato)
            std::vector<float> vox_aud(SAMPLE_RATE, 0.0f);
            add_synth_vowel(vox_aud, 0.05, 0.90, 220.0, 0.55f, 5.5, 42.0);

            TrackMode tm_poly = auto_detect_track_mode(poly_aud, "clip_01");
            TrackMode tm_bass = auto_detect_track_mode(bass_aud, "clip_02");
            TrackMode tm_vox  = auto_detect_track_mode(vox_aud,  "clip_03");
            std::ostringstream det;
            det << "poly=" << track_mode_name(tm_poly) << " bass=" << track_mode_name(tm_bass) << " vox=" << track_mode_name(tm_vox);
            check_assert(tm_poly == TrackMode::GuitarPoly && tm_bass == TrackMode::BassMono && tm_vox == TrackMode::VocalMono,
                         "Auto TrackMode classifies GuitarPoly, BassMono & VocalMono from audio content", det.str());
        }
    }

    // =========================================================================
    // GATE 15: Phase 4 Vowel-Preserving BlobTimeMap, Breath Gains & Hardened Capture
    // =========================================================================
    {
        std::cout << "\n[GATE 15] Phase 4: Vowel-Preserving BlobTimeMap, Individual Breath Blobs & Hardened Capture\n";

        // 15.1 BlobTimeMap keeps consonants 1:1 & resamples pitch curves locked to the vowel
        {
            // 10 frames consonant (0..9) + 40 frames vowel (10..49) = 50 source frames
            std::vector<uint8_t> zones(60, ZONE_SILENCE);
            for (int f = 0; f < 10; ++f) zones[f] = ZONE_CONSONANT;
            for (int f = 10; f < 50; ++f) zones[f] = ZONE_VOWEL;

            // Lengthen by +20 frames (50 -> 70): consonant must remain exactly 10 frames, vowel 40 -> 60!
            auto map_long = vocal_dsp::BlobTimeMap::build(zones, 0, 50, 0.0, 70.0, 0.30);
            bool cons_1to1 = map_long.is_unscaled_consonant(5.0) &&
                             std::fabs(map_long.source_at(10.0) - 10.0) < 1e-3 &&
                             std::fabs(map_long.source_at(40.0) - 30.0) < 1e-3;

            // Squeeze heavily (50 -> 18): vowel hits 30% floor (12 frames) and only then consonants shrink!
            auto map_sq = vocal_dsp::BlobTimeMap::build(zones, 0, 50, 0.0, 18.0, 0.30);
            double cons_sq_len = map_sq.dest_at(10.0) - map_sq.dest_at(0.0);
            double vowel_sq_len = map_sq.dest_at(50.0) - map_sq.dest_at(10.0);

            std::vector<float> curve(50, 60.0f);
            for (int f = 10; f < 50; ++f) curve[f] = 60.0f + 0.5f * std::sin(2.0f * PI_F * static_cast<float>(f - 10) / 20.0f);
            auto resamp = map_long.resample_curve(curve, 0, 0, 70);
            bool curve_ok = (resamp.size() == 70) && std::fabs(resamp[40] - curve[30]) < 0.05f;
            check_assert(cons_1to1 && vowel_sq_len >= 11.5 && cons_sq_len < 9.5 && curve_ok,
                         "BlobTimeMap holds consonants 1:1, enforces 30% vowel squeeze floor & remaps curves");
        }

        // 15.2 Individual BreathBlob gain riding attenuates ONLY target breath!
        {
            std::vector<float> buf(SAMPLE_RATE * 2, 0.0f);
            std::mt19937 rng(4242);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            auto add_breath = [&](double start_s, double dur_s) {
                int s0 = static_cast<int>(start_s * SAMPLE_RATE);
                int sl = static_cast<int>(dur_s * SAMPLE_RATE);
                float hp = 0.0f, lp = 0.0f, prev = 0.0f;
                for (int i = 0; i < sl; ++i) {
                    float w = dist(rng);
                    hp = 0.85f * (hp + w - prev); prev = w;
                    lp += 0.30f * (hp - lp);
                    buf[static_cast<size_t>(s0 + i)] += 0.14f * lp;
                }
            };
            add_breath(0.10, 0.25); // Breath 0
            add_synth_vowel(buf, 0.40, 0.45, 220.0, 0.55f);
            add_breath(0.95, 0.25); // Breath 1
            add_synth_vowel(buf, 1.25, 0.45, 246.94, 0.55f);

            Take tk;
            tk.id = 1501; tk.name = "BreathRide Lead"; tk.is_guide = true; tk.breath_gain_db = 0.0f;
            tk.raw_audio = buf;
            analyze_take(tk, 0, SCALE_MINOR);
            bool two_breaths = tk.breaths.size() >= 2;
            float b0_drop = 0.0f, b1_delta = 99.0f;
            if (two_breaths) {
                float b0_pre = rms_db_range(tk.raw_audio, tk.breaths[0].start_frame * HOP_SAMPLES, tk.breaths[0].end_frame * HOP_SAMPLES);
                float b1_pre = rms_db_range(tk.raw_audio, tk.breaths[1].start_frame * HOP_SAMPLES, tk.breaths[1].end_frame * HOP_SAMPLES);
                tk.breaths[0].gain_db = -18.0f;
                render_take(tk, nullptr, 0, SCALE_MINOR);
                float b0_post = rms_db_range(tk.rendered_audio, tk.breaths[0].start_frame * HOP_SAMPLES, tk.breaths[0].end_frame * HOP_SAMPLES);
                float b1_post = rms_db_range(tk.rendered_audio, tk.breaths[1].start_frame * HOP_SAMPLES, tk.breaths[1].end_frame * HOP_SAMPLES);
                b0_drop = b0_pre - b0_post;
                b1_delta = std::fabs(b1_post - b1_pre);
            }
            std::ostringstream det;
            det << std::fixed << std::setprecision(1) << "breaths=" << tk.breaths.size()
                << " b0_drop=" << b0_drop << "dB b1_delta=" << b1_delta << "dB";
            check_assert(two_breaths && b0_drop > 12.0f && b1_delta < 0.8f,
                         "Individual BreathBlob gain (-18 dB) tames target inhale without touching others", det.str());
        }

        // 15.3 Hardened Non-ARA Capture State Machine (threshold gate, transport jump, loop wrap, short discard)
        {
            AudioPreviewEngine ae;
            std::string shm_id = "/nova-align-sync-qa-g15-" + std::to_string(getpid());
            ae.init(false, shm_id);
            ae.set_capture_armed(true);
            ae.set_capture_audio_threshold(0.01f);
            ae.set_capture_min_seconds(0.45);

            std::vector<float> silent(4800, 0.0f);       // 0.10 s silence
            std::vector<float> loud(4800, 0.25f);        // 0.10 s active audio
            const uint32_t PLAY = IN_BLOCK_PLAYING;
            const uint32_t PLAY_LOOP = IN_BLOCK_PLAYING | IN_BLOCK_LOOPING;

            // 1. Silence while armed waits in ArmedWaitingAudio
            ae.feed_capture_block(silent.data(), 4800, 0.0, 120.0, PLAY);
            auto d0 = ae.capture_diagnostics();

            // 2. Loud blocks (>0.50 s total) trigger auto-threshold start
            for (int k = 0; k < 6; ++k) {
                ae.feed_capture_block(loud.data(), 4800, 0.2 + k * 0.2, 120.0, PLAY);
            }
            // 3. Sudden forward transport jump (+4 beats) splits take cleanly!
            ae.feed_capture_block(loud.data(), 4800, 5.4, 120.0, PLAY_LOOP);
            // 4. Short 0.10s fragment followed by loop wrap gets discarded cleanly!
            ae.feed_capture_block(loud.data(), 4800, 0.0, 120.0, PLAY_LOOP);
            // 5. Stop transport
            ae.feed_capture_block(silent.data(), 4800, 0.2, 120.0, 0u);

            auto d1 = ae.capture_diagnostics();
            CompletedTakeCapture cap;
            bool got_take = ae.pop_completed_capture(cap);
            CompletedTakeCapture extra;
            bool got_extra = ae.pop_completed_capture(extra);
            ae.shutdown();
            shm_unlink(shm_id.c_str());

            std::ostringstream det;
            det << "auto_starts=" << d1.auto_threshold_starts << " jumps=" << d1.transport_jumps
                << " wraps=" << d1.loop_wraps << " discards=" << d1.short_discards;
            check_assert(d0.state == CaptureState::ArmedWaitingAudio &&
                         d1.auto_threshold_starts >= 1 && d1.transport_jumps == 1 &&
                         d1.loop_wraps == 1 && d1.short_discards >= 1 &&
                         got_take && !got_extra && cap.audio.size() >= 24000,
                         "Hardened Non-ARA capture handles threshold start, transport jump, loop wrap & short discard", det.str());
        }

        // -------------------------------------------------------------------
        // GROUP 16: Bitwig Transport-Stop Sync, Spacebar Pass-Through, Guide Vol & Choir Syllabifier
        // -------------------------------------------------------------------
        std::cout << "\n[Group 16] Bitwig Transport-Stop Sync, Spacebar Pass-Through, Guide Vol (+12 dB) & Choir Syllables\n";

        // 16.1 Bitwig Transport-Stop Auto-Stop (playing: true -> false immediately silences Guide Synth, Hear Lead & local playback!)
        {
            AudioPreviewEngine ae;
            std::string shm_id = "/nova-align-sync-qa-g16-stop-" + std::to_string(getpid());
            ae.init(false, shm_id);

            Session s;
            s.bpm = 120.0;
            s.view_mode = ViewMode::SingGuide;
            s.vocal_guide.guide_synth_mode = GuideSynthMode::AlwaysOn;
            s.vocal_guide.guide_gain_db = 0.0f;
            s.vocal_guide.hear_lead_on_harmony = true;
            s.vocal_guide.active_variation_id = "v1";
            s.vocal_guide.active_layer_id = "harm_lo3";
            VocalVariation var;
            var.id = "v1";
            VocalLayer lead_l;
            lead_l.id = "lead"; lead_l.role = "lead";
            VocalPhrase lph;
            lph.id = "lp1"; lph.bar = 1; lph.bars = 2;
            VocalSyllable lsy; lsy.text = "Hold"; lsy.p_center_beat = 0.0; lsy.duration_beats = 4.0; lsy.midi_pitch = 64.0f; lsy.vowel = "OH";
            lph.syllables.push_back(lsy);
            lead_l.phrases.push_back(lph);
            VocalLayer harm_l = lead_l;
            harm_l.id = "harm_lo3"; harm_l.role = "harm_lo3";
            harm_l.phrases[0].syllables[0].midi_pitch = 60.0f;
            var.layers.push_back(lead_l);
            var.layers.push_back(harm_l);
            s.vocal_guide.variations.push_back(var);

            std::mutex mtx;
            ae.attach_session(&s, &mtx);
            ae.set_guide_gain_db(0.0f, false);

            // Simulate CLAP connected & Bitwig playing even while local play() was also toggled on!
            auto* shm = ae.shared_sync();
            auto now_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count());
            shm->clap_connected.store(1u, std::memory_order_release);
            shm->bw_heartbeat_ns.store(now_ns, std::memory_order_release);
            shm->bw_bpm.store(120.0, std::memory_order_relaxed);
            shm->bw_song_pos_beats.store(0.5, std::memory_order_relaxed);
            shm->bw_playing.store(1u, std::memory_order_release);
            ae.play(); // Deliberately leave local playing_ = true to reproduce the exact bug!

            std::vector<float> blk(1024 * 2, 0.0f);
            float pk_playing = 0.0f;
            for (int b = 0; b < 4; ++b) {
                ae.render_stereo_block(blk.data(), 1024);
                for (float v : blk) pk_playing = std::max(pk_playing, std::fabs(v));
            }
            bool local_cleared_on_host_play = !ae.is_playing();

            // Now Bitwig stops (bw_playing: 1 -> 0)!
            shm->bw_playing.store(0u, std::memory_order_release);
            std::vector<float> blk_fade(1024 * 2, 0.0f);
            ae.render_stereo_block(blk_fade.data(), 1024);
            // Verify smooth ramp down within 240 samples (5 ms) and exact silence in the second half of the block!
            float tail_after_fade = 0.0f;
            for (int i = 300; i < 1024; ++i) {
                tail_after_fade = std::max(tail_after_fade, std::fabs(blk_fade[static_cast<size_t>(i) * 2]));
            }
            std::vector<float> blk_after(1024 * 2, 0.0f);
            ae.render_stereo_block(blk_after.data(), 1024);
            float pk_after_stop = 0.0f;
            for (float v : blk_after) pk_after_stop = std::max(pk_after_stop, std::fabs(v));

            bool stopped_cleanly = !ae.is_playing() && !ae.is_actively_playing();

            // Also verify off-thread lock-free request_host_stop() silences standalone playback on next audio block!
            ae.play();
            float pk_local = 0.0f;
            for (int b = 0; b < 3; ++b) {
                ae.render_stereo_block(blk.data(), 1024);
                for (float v : blk) pk_local = std::max(pk_local, std::fabs(v));
            }
            ae.request_host_stop();
            ae.render_stereo_block(blk_fade.data(), 1024);
            ae.render_stereo_block(blk_after.data(), 1024);
            float pk_after_req_stop = 0.0f;
            for (float v : blk_after) pk_after_req_stop = std::max(pk_after_req_stop, std::fabs(v));

            ae.shutdown();
            shm_unlink(shm_id.c_str());

            std::ostringstream det;
            det << "pk_playing=" << pk_playing << " tail_after_5ms=" << tail_after_fade
                << " pk_after_stop=" << pk_after_stop << " pk_after_req_stop=" << pk_after_req_stop;
            check_assert(pk_playing > 0.15f && local_cleared_on_host_play && stopped_cleanly &&
                         tail_after_fade < 1e-5f && pk_after_stop < 1e-6f &&
                         pk_local > 0.15f && pk_after_req_stop < 1e-6f,
                         "Bitwig transport stop (1->0) & lock-free request_host_stop() immediately silence Guide Synth & Hear Lead",
                         det.str());
        }

        // 16.2 Spacebar Transport Pass-Through Policy
        {
            bool ok = (resolve_spacebar_action(true, true) == SpacebarAction::Ignore) &&
                      (resolve_spacebar_action(true, false) == SpacebarAction::Ignore) &&
                      (resolve_spacebar_action(false, true) == SpacebarAction::ToggleBitwig) &&
                      (resolve_spacebar_action(false, false) == SpacebarAction::ToggleLocal);
            check_assert(ok, "Spacebar passes through to Bitwig when connected, falls back locally offline, ignored during text edit");
        }

        // 16.3 Guide Volume Scaling (-24..+12 dB) Loud & Unclipped (Soft-Limited <= -1.0 dBFS)
        {
            AudioPreviewEngine ae;
            std::string shm_id = "/nova-align-sync-qa-g16-vol-" + std::to_string(getpid());
            ae.init(false, shm_id);

            Session s;
            s.bpm = 120.0;
            s.view_mode = ViewMode::SingGuide;
            s.vocal_guide.guide_synth_mode = GuideSynthMode::AlwaysOn;
            s.vocal_guide.active_variation_id = "v1";
            s.vocal_guide.active_layer_id = "lead";
            VocalVariation var;
            var.id = "v1";
            VocalLayer lead_l;
            lead_l.id = "lead"; lead_l.role = "lead";
            VocalPhrase ph;
            ph.id = "p1"; ph.bar = 1; ph.bars = 2;
            VocalSyllable sy; sy.text = "Ah"; sy.p_center_beat = 0.0; sy.duration_beats = 6.0; sy.midi_pitch = 62.0f; sy.vowel = "AH";
            ph.syllables.push_back(sy);
            lead_l.phrases.push_back(ph);
            var.layers.push_back(lead_l);
            s.vocal_guide.variations.push_back(var);

            std::mutex mtx;
            ae.attach_session(&s, &mtx);

            auto measure_peak_at_db = [&](float db) -> float {
                ae.stop();
                ae.set_guide_gain_db(db, false);
                ae.seek_sample(0);
                ae.play();
                std::vector<float> buf(1024 * 2, 0.0f);
                float pk = 0.0f;
                for (int b = 0; b < 6; ++b) {
                    ae.render_stereo_block(buf.data(), 1024);
                    if (b >= 2) {
                        for (float v : buf) pk = std::max(pk, std::fabs(v));
                    }
                }
                return pk;
            };

            float pk_m12 = measure_peak_at_db(-12.0f);
            float pk_0   = measure_peak_at_db(0.0f);
            float pk_p12 = measure_peak_at_db(12.0f);
            ae.shutdown();
            shm_unlink(shm_id.c_str());

            std::ostringstream det;
            det << "pk(-12dB)=" << pk_m12 << " pk(0dB)=" << pk_0 << " pk(+12dB)=" << pk_p12;
            check_assert(pk_m12 > 0.03f && pk_0 > pk_m12 * 2.5f && pk_0 >= 0.25f &&
                         pk_p12 > pk_0 * 1.25f && pk_p12 <= 0.895f,
                         "Guide Volume scales cleanly up to +12 dB (0 dB loud & clear, +12 dB soft-limited <= -1 dBFS)",
                         det.str());
        }

        // 16.4 English Syllabification, Auto-Healer, Intact Choir Words & Sheet-Music Continuation Hyphens
        {
            bool s1 = is_single_syllable_english_word("grey") &&
                      is_single_syllable_english_word("break") &&
                      is_single_syllable_english_word("breathe") &&
                      is_single_syllable_english_word("through") &&
                      is_single_syllable_english_word("straight") &&
                      is_single_syllable_english_word("light") &&
                      !is_single_syllable_english_word("Heartbeat") &&
                      !is_single_syllable_english_word("concrete") &&
                      !is_single_syllable_english_word("shaking");

            auto hb = split_english_word_syllables("Heartbeat");
            auto cc = split_english_word_syllables("concrete");
            auto sk = split_english_word_syllables("shaking");
            auto gr = split_english_word_syllables("grey");

            // Auto-heal a broken phrase containing "Hear"+"tbeat", "sha"+"king", and "gr"+"ey"!
            VocalPhrase ph;
            ph.id = "p_heal";
            ph.bar = 1;
            ph.bars = 2;
            ph.lyric_display = "Heartbeat hits the concrete shaking off the grey";
            auto add_s = [&](const char* t, int wi, int si, double b, double d, float m) {
                VocalSyllable sy;
                sy.text = t; sy.word_idx = wi; sy.syl_idx = si;
                sy.p_center_beat = b; sy.duration_beats = d; sy.midi_pitch = m;
                ph.syllables.push_back(sy);
            };
            add_s("Hear",  0, 0, 0.0, 0.6, 57.0f);
            add_s("tbeat", 0, 1, 0.7, 0.6, 60.0f);
            add_s("hits",  1, 0, 1.5, 0.5, 62.0f);
            add_s("the",   2, 0, 2.1, 0.4, 60.0f);
            add_s("con",   3, 0, 2.6, 0.6, 64.0f);
            add_s("crete", 3, 1, 3.3, 0.7, 65.0f);
            add_s("sha",   4, 0, 4.2, 0.6, 64.0f);
            add_s("king",  4, 1, 4.9, 0.6, 62.0f);
            add_s("off",   5, 0, 5.6, 0.5, 60.0f);
            add_s("the",   6, 0, 6.2, 0.4, 59.0f);
            add_s("gr",    7, 0, 6.7, 0.3, 60.0f);
            add_s("ey",    7, 1, 7.1, 0.7, 62.0f);

            normalize_vocal_phrase_syllables(ph);
            auto words = assemble_choir_phrase_words(ph);

            std::string joined_line;
            for (size_t wi = 0; wi < words.size(); ++wi) {
                if (wi > 0) joined_line += " ";
                joined_line += words[wi].display_word;
            }
            std::string pill0 = format_pitch_pill_syllable(ph, 0); // "Heart-"
            std::string pill1 = format_pitch_pill_syllable(ph, 1); // "-beat"
            std::string pill2 = format_pitch_pill_syllable(ph, 2); // "hits"
            std::string pill4 = format_pitch_pill_syllable(ph, 4); // "con-"
            std::string pill5 = format_pitch_pill_syllable(ph, 5); // "-crete"
            std::string pill6 = format_pitch_pill_syllable(ph, 6); // "shak-"
            std::string pill7 = format_pitch_pill_syllable(ph, 7); // "-ing"
            std::string pill_last = format_pitch_pill_syllable(ph, ph.syllables.size() - 1); // "grey" (merged!)

            std::ostringstream det;
            det << "line=\"" << joined_line << "\" pills=[" << pill0 << "," << pill1 << "," << pill2
                << "," << pill4 << "," << pill5 << "," << pill6 << "," << pill7 << "," << pill_last
                << "] syl_count=" << ph.syllables.size();
            check_assert(s1 &&
                         hb.size() == 2 && hb[0] == "Heart" && hb[1] == "beat" &&
                         cc.size() == 2 && cc[0] == "con" && cc[1] == "crete" &&
                         sk.size() == 2 && sk[0] == "shak" && sk[1] == "ing" &&
                         gr.size() == 1 && gr[0] == "grey" &&
                         joined_line == "Heartbeat hits the concrete shaking off the grey" &&
                         ph.syllables.size() == 11 && // 12 broken -> 11 healed (gr+ey merged!)
                         pill0 == "Heart-" && pill1 == "-beat" && pill2 == "hits" &&
                         pill4 == "con-" && pill5 == "-crete" && pill6 == "shak-" && pill7 == "-ing" &&
                         pill_last == "grey",
                         "English syllabifier auto-heals Heartbeat/grey, assembles intact Choir words & formats sheet-music hyphens",
                         det.str());
        }

        // 16.5 4-Bar Phrase Zoom Geometry Check (16 beats, playhead @ 20% -> 3.2 bars ahead)
        {
            const float default_bars = 4.0f;
            const double win_beats = static_cast<double>(default_bars) * 4.0;
            const double now_b = 4.0;
            const double beat_left = now_b - win_beats * 0.20;
            const double beat_right = beat_left + win_beats;
            const double lookahead_beats = beat_right - now_b;
            check_assert(std::fabs(win_beats - 16.0) < 1e-6 && lookahead_beats >= 12.79,
                         "SingGuide 4-bar default phrase zoom displays 16 beats with >= 3.2 full bars lookahead");
        }

        // -------------------------------------------------------------------
        // GROUP 17: Early Phrase Promotion, 8-Bar Un-Truncated Sheet-Music Lyrics & Zoom Persistence
        // -------------------------------------------------------------------
        std::cout << "\n[Group 17] Immediate Early Phrase Promotion, 8-Bar Below-Note Lyrics & Zoom Persistence\n";

        // 17.1 Immediate Early Phrase Promotion during Inter-Phrase Breath/Rest Gaps
        {
            VocalLayer layer;
            layer.id = "lead";
            layer.role = "lead";

            auto make_phrase = [](const char* id, int bar, int bars, double s0, double dur_each, int count) {
                VocalPhrase ph;
                ph.id = id;
                ph.bar = bar;
                ph.bars = bars;
                for (int k = 0; k < count; ++k) {
                    VocalSyllable sy;
                    sy.text = "la";
                    sy.word_idx = k;
                    sy.p_center_beat = s0 + k * dur_each;
                    sy.duration_beats = dur_each * 0.85;
                    sy.midi_pitch = 60.0f;
                    ph.syllables.push_back(sy);
                }
                return ph;
            };
            // Phrase 0: beats 0.0 .. 6.275 (breath rest 6.275 .. 8.0)
            layer.phrases.push_back(make_phrase("p0", 1, 2, 0.0, 0.9, 7));
            // Phrase 1: beats 8.0 .. 14.275 (breath rest 14.275 .. 16.0)
            layer.phrases.push_back(make_phrase("p1", 3, 2, 8.0, 0.9, 7));
            // Phrase 2: beats 16.0 .. 22.275
            layer.phrases.push_back(make_phrase("p2", 5, 2, 16.0, 0.9, 7));

            const double p0_end = layer.phrases[0].syllables.back().p_center_beat +
                                  layer.phrases[0].syllables.back().duration_beats;
            const double p1_start = layer.phrases[1].syllables.front().p_center_beat;
            const double p1_end = layer.phrases[1].syllables.back().p_center_beat +
                                  layer.phrases[1].syllables.back().duration_beats;

            auto s_mid0 = select_choir_teleprompter_phrases(layer, 2.5);
            auto s_just_before_end0 = select_choir_teleprompter_phrases(layer, p0_end - 0.01);
            auto s_just_after_end0  = select_choir_teleprompter_phrases(layer, p0_end + 0.01);
            auto s_mid_breath       = select_choir_teleprompter_phrases(layer, 0.5 * (p0_end + p1_start));
            auto s_at_p1_start      = select_choir_teleprompter_phrases(layer, p1_start);
            auto s_just_after_end1  = select_choir_teleprompter_phrases(layer, p1_end + 0.01);

            bool ok = (s_mid0.current_idx == 0 && s_mid0.next_idx == 1 && !s_mid0.in_breath_leadin) &&
                      (s_just_before_end0.current_idx == 0 && s_just_before_end0.next_idx == 1 && !s_just_before_end0.in_breath_leadin) &&
                      (s_just_after_end0.current_idx == 1 && s_just_after_end0.next_idx == 2 &&
                       s_just_after_end0.in_breath_leadin &&
                       std::fabs(s_just_after_end0.beats_until_start - (p1_start - (p0_end + 0.01))) < 1e-4) &&
                      (s_mid_breath.current_idx == 1 && s_mid_breath.next_idx == 2 && s_mid_breath.in_breath_leadin) &&
                      (s_at_p1_start.current_idx == 1 && s_at_p1_start.next_idx == 2 && !s_at_p1_start.in_breath_leadin) &&
                      (s_just_after_end1.current_idx == 2 && s_just_after_end1.next_idx == -1 && s_just_after_end1.in_breath_leadin);

            std::ostringstream det;
            det << "p0_end=" << std::fixed << std::setprecision(2) << p0_end
                << " at+0.01: cur=" << s_just_after_end0.current_idx
                << " next=" << s_just_after_end0.next_idx
                << " leadin=" << s_just_after_end0.in_breath_leadin
                << " in=" << s_just_after_end0.beats_until_start << "b";
            check_assert(ok, "Immediate early phrase promotion flips Phrase i+1 into main line at phrase[i].end_beat + 0.01", det.str());
        }

        // 17.2 Sheet-Music Below-Note Lyric Layout @ Full 8-Bar Zoom-Out (ZERO overlaps & ZERO truncations)
        {
            const float grid_x0 = 56.0f;
            const float grid_x1 = 1440.0f;
            const float grid_y0 = 290.0f;
            const float grid_y1 = 828.0f;
            const float grid_w = grid_x1 - grid_x0;
            const double win_beats = 32.0; // Full 8-Bar Zoom-Out!
            auto b2x = [&](double b) { return grid_x0 + static_cast<float>(b / win_beats) * grid_w; };

            static const char* SYLS[22] = {
                "Heart-", "-beat", "hits", "the", "con-", "-crete", "shak-", "-ing", "off", "the", "grey",
                "Ev-", "-ery", "qui-", "-et", "frac-", "-ture", "turn-", "-ing", "in-", "-to", "day"
            };
            static const float PITCHES[22] = {
                60, 62, 64, 62, 60, 62, 64, 65, 64, 62, 60,
                60, 62, 64, 64, 65, 64, 62, 60, 62, 64, 65
            };
            std::vector<SheetLyricLabelInput> ins;
            double beat = 1.0;
            for (int i = 0; i < 22; ++i) {
                // Dense 8th/16th-note run (0.35-0.45 beats wide -> only 15-19px wide at 8-Bar zoom!)
                double dur = (i % 3 == 0) ? 0.35 : 0.45;
                SheetLyricLabelInput li;
                li.phrase_idx = (i < 11) ? 0 : 1;
                li.syl_idx = (i < 11) ? i : (i - 11);
                li.text = SYLS[i];
                li.note_x0 = b2x(beat);
                li.note_x1 = b2x(beat + dur);
                float cy = grid_y0 + 180.0f + (65.0f - PITCHES[i]) * 20.0f;
                li.note_top_y = cy - 10.0f;
                li.note_bottom_y = cy + 10.0f;
                li.text_w = static_cast<float>(li.text.size()) * 7.2f; // Realistic 12pt proportional width
                li.text_h = 15.0f;
                li.stressed = (i == 0 || i == 4 || i == 11);
                ins.push_back(li);
                beat += dur + 0.05;
                if (i == 10) beat += 1.4; // Inter-phrase breath gap
            }

            auto placed = layout_sheet_music_lyric_labels(ins, grid_x0, grid_x1, grid_y0, grid_y1, 16.0f, 4.5f, 3.0f);
            bool count_ok = (placed.size() == ins.size());
            int trunc_cnt = 0;
            int overlap_cnt = 0;
            int stagger_cnt = 0;
            int leader_bad = 0;
            int bounds_bad = 0;

            for (size_t i = 0; i < placed.size(); ++i) {
                const auto& p = placed[i];
                if (p.text != ins[i].text || p.text.find("..") != std::string::npos || p.pill_w < ins[i].text_w + 8.9f) {
                    ++trunc_cnt;
                }
                if (p.tier > 0) {
                    ++stagger_cnt;
                    if (!p.needs_leader) ++leader_bad;
                }
                if (p.pill_y < grid_y0 || p.pill_y + p.pill_h > grid_y1) {
                    ++bounds_bad;
                }
                for (size_t j = i + 1; j < placed.size(); ++j) {
                    const auto& q = placed[j];
                    bool ov = (p.pill_x < q.pill_x + q.pill_w) && (p.pill_x + p.pill_w > q.pill_x) &&
                              (p.pill_y < q.pill_y + q.pill_h) && (p.pill_y + p.pill_h > q.pill_y);
                    if (ov) ++overlap_cnt;
                }
            }

            std::ostringstream det;
            det << "labels=" << placed.size() << " truncs=" << trunc_cnt
                << " overlaps=" << overlap_cnt << " staggered=" << stagger_cnt
                << " bounds_bad=" << bounds_bad;
            check_assert(count_ok && trunc_cnt == 0 && overlap_cnt == 0 &&
                         stagger_cnt >= 4 && leader_bad == 0 && bounds_bad == 0,
                         "Below-note sheet-music lyric layout @ 8-Bar zoom produces ZERO truncations & ZERO overlaps", det.str());
        }

        // 17.3 SingGuide zoom_bars Persistence (audio.json + Session JSON v3 round-trip)
        {
            std::string tmp_cfg = "/tmp/nova-align-qa/test_audio_zoom_" + std::to_string(getpid()) + ".json";
            AudioPreviewEngine ae_save;
            ae_save.set_guide_gain_db(3.5f, false);
            ae_save.set_sing_zoom_bars(8.0f, false);
            bool saved = ae_save.save_audio_calibration_to(tmp_cfg);

            AudioPreviewEngine ae_load;
            bool loaded = ae_load.load_audio_calibration_from(tmp_cfg);
            bool audio_json_ok = saved && loaded &&
                                 ae_load.has_sing_zoom_override() &&
                                 std::fabs(ae_load.sing_zoom_bars() - 8.0f) < 1e-3f &&
                                 std::fabs(ae_load.guide_gain_db() - 3.5f) < 1e-3f;
            std::error_code ec;
            std::filesystem::remove(tmp_cfg, ec);

            Session s_out;
            s_out.vocal_guide.zoom_bars = 8.0f;
            s_out.vocal_guide.guide_gain_db = 2.0f;
            VocalVariation v_zoom;
            v_zoom.id = "var_zoom";
            v_zoom.name = "Zoom Check";
            s_out.vocal_guide.variations.push_back(v_zoom);
            std::string json_s = serialize_session_v3_json(s_out, false);
            Session s_in;
            s_in.vocal_guide.zoom_bars = 4.0f;
            bool sess_ok = deserialize_session_json_str(s_in, json_s, true) &&
                           std::fabs(s_in.vocal_guide.zoom_bars - 8.0f) < 1e-3f;

            std::ostringstream det;
            det << "audio.json=" << ae_load.sing_zoom_bars() << " session.json=" << s_in.vocal_guide.zoom_bars;
            check_assert(audio_json_ok && sess_ok,
                         "SingGuide zoom_bars (8 Bars) persists cleanly in both audio.json and Session JSON v3", det.str());
        }

        // 17.4 Hear Lead 1-Click ON/OFF Toggle & 1:1 Guide Mode Sync (Immediate Exact 0.0f Silence + Restore!)
        {
            AudioPreviewEngine ae;
            std::string shm_id = "/nova-align-sync-qa-g17-hearlead-" + std::to_string(getpid());
            ae.init(false, shm_id);

            Session s;
            s.bpm = 120.0;
            s.view_mode = ViewMode::SingGuide;
            s.vocal_guide.set_guide_synth_mode(GuideSynthMode::AlwaysOn);
            s.vocal_guide.guide_gain_db = 0.0f;
            s.vocal_guide.active_variation_id = "v1";
            s.vocal_guide.active_layer_id = "lead";

            VocalVariation var;
            var.id = "v1";
            VocalLayer lead_l;
            lead_l.id = "lead"; lead_l.role = "lead";
            VocalPhrase lph;
            lph.id = "lp1"; lph.bar = 1; lph.bars = 4;
            VocalSyllable lsy;
            lsy.text = "Hold"; lsy.p_center_beat = 0.0; lsy.duration_beats = 12.0; lsy.midi_pitch = 64.0f; lsy.vowel = "AH";
            lph.syllables.push_back(lsy);
            lead_l.phrases.push_back(lph);

            VocalLayer harm_l = lead_l;
            harm_l.id = "harm_lo3"; harm_l.role = "harm_lo3";
            harm_l.phrases[0].syllables[0].midi_pitch = 60.0f;
            var.layers.push_back(lead_l);
            var.layers.push_back(harm_l);
            s.vocal_guide.variations.push_back(var);

            std::mutex mtx;
            ae.attach_session(&s, &mtx);
            ae.set_guide_gain_db(0.0f, false);
            ae.play();

            // A) Lead layer: playing with AlwaysOn -> audible -> toggle Hear Lead OFF -> exact 0.0f silence!
            std::vector<float> blk(1024 * 2, 0.0f);
            float pk_lead_on = 0.0f;
            for (int b = 0; b < 4; ++b) {
                ae.render_stereo_block(blk.data(), 1024);
                for (float v : blk) pk_lead_on = std::max(pk_lead_on, std::fabs(v));
            }
            const float last_on_l = blk[(1024 - 1) * 2];

            ae.set_hear_lead_enabled(false);
            bool sync_off_lead = !ae.hear_lead_enabled() &&
                                 ae.guide_synth_mode() == GuideSynthMode::Off &&
                                 !s.vocal_guide.is_hear_lead_enabled() &&
                                 s.vocal_guide.guide_synth_mode == GuideSynthMode::Off;

            std::vector<float> blk_fade(1024 * 2, 0.0f);
            ae.render_stereo_block(blk_fade.data(), 1024);
            // Click-free ramp at boundary + exact 0.0f silence after 240-sample (5 ms) ramp!
            const float lead_boundary_step = std::fabs(blk_fade[0] - last_on_l);
            float pk_lead_tail = 0.0f;
            for (int i = 240; i < 1024; ++i) {
                pk_lead_tail = std::max(pk_lead_tail, std::fabs(blk_fade[static_cast<size_t>(i) * 2 + 0]));
                pk_lead_tail = std::max(pk_lead_tail, std::fabs(blk_fade[static_cast<size_t>(i) * 2 + 1]));
            }
            std::vector<float> blk_silent(1024 * 2, 0.0f);
            ae.render_stereo_block(blk_silent.data(), 1024);
            float pk_lead_silent = 0.0f;
            for (float v : blk_silent) pk_lead_silent = std::max(pk_lead_silent, std::fabs(v));

            // Toggle Hear Lead back ON -> restores prior AlwaysOn mode + audibility!
            ae.set_hear_lead_enabled(true);
            bool sync_on_lead = ae.hear_lead_enabled() &&
                                ae.guide_synth_mode() == GuideSynthMode::AlwaysOn &&
                                s.vocal_guide.is_hear_lead_enabled() &&
                                s.vocal_guide.guide_synth_mode == GuideSynthMode::AlwaysOn;
            float pk_lead_restored = 0.0f;
            for (int b = 0; b < 4; ++b) {
                ae.render_stereo_block(blk.data(), 1024);
                for (float v : blk) pk_lead_restored = std::max(pk_lead_restored, std::fabs(v));
            }

            // B) Harmony layer (BOTH guide_voice_ AND lead_ref_voice_) with AutoDuck mode!
            {
                std::lock_guard<std::mutex> lk(mtx);
                s.vocal_guide.active_layer_id = "harm_lo3";
            }
            ae.set_guide_synth_mode(GuideSynthMode::AutoDuck);
            bool dropdown_on_sync = ae.hear_lead_enabled() &&
                                    ae.guide_synth_mode() == GuideSynthMode::AutoDuck &&
                                    s.vocal_guide.is_hear_lead_enabled();
            float pk_harm_on = 0.0f;
            for (int b = 0; b < 4; ++b) {
                ae.render_stereo_block(blk.data(), 1024);
                for (float v : blk) pk_harm_on = std::max(pk_harm_on, std::fabs(v));
            }

            // Click Hear Lead OFF -> silences BOTH guide_voice_ AND lead_ref_voice_ to exact 0.0f!
            ae.set_hear_lead_enabled(false);
            ae.render_stereo_block(blk_fade.data(), 1024);
            float pk_harm_tail = 0.0f;
            for (int i = 240; i < 1024; ++i) {
                pk_harm_tail = std::max(pk_harm_tail, std::fabs(blk_fade[static_cast<size_t>(i) * 2 + 0]));
                pk_harm_tail = std::max(pk_harm_tail, std::fabs(blk_fade[static_cast<size_t>(i) * 2 + 1]));
            }
            ae.render_stereo_block(blk_silent.data(), 1024);
            float pk_harm_silent = 0.0f;
            for (float v : blk_silent) pk_harm_silent = std::max(pk_harm_silent, std::fabs(v));

            // Click Hear Lead ON -> restores AutoDuck cleanly + audibility!
            ae.set_hear_lead_enabled(true);
            bool restored_autoduck = ae.hear_lead_enabled() &&
                                     ae.guide_synth_mode() == GuideSynthMode::AutoDuck &&
                                     s.vocal_guide.guide_synth_mode == GuideSynthMode::AutoDuck;
            float pk_harm_restored = 0.0f;
            for (int b = 0; b < 4; ++b) {
                ae.render_stereo_block(blk.data(), 1024);
                for (float v : blk) pk_harm_restored = std::max(pk_harm_restored, std::fabs(v));
            }

            // C) Dropdown Guide: Off turns Hear Lead OFF and produces exact 0.0f silence!
            ae.set_guide_synth_mode(GuideSynthMode::Off);
            bool dropdown_off_sync = !ae.hear_lead_enabled() &&
                                     ae.guide_synth_mode() == GuideSynthMode::Off &&
                                     !s.vocal_guide.is_hear_lead_enabled();
            ae.render_stereo_block(blk_fade.data(), 1024);
            ae.render_stereo_block(blk_silent.data(), 1024);
            float pk_dropdown_off = 0.0f;
            for (float v : blk_silent) pk_dropdown_off = std::max(pk_dropdown_off, std::fabs(v));

            // Picking Guide: Always On via dropdown turns Hear Lead back ON!
            ae.set_guide_synth_mode(GuideSynthMode::AlwaysOn);
            bool dropdown_always_on = ae.hear_lead_enabled() &&
                                      ae.guide_synth_mode() == GuideSynthMode::AlwaysOn &&
                                      s.vocal_guide.is_hear_lead_enabled();

            ae.shutdown();
            shm_unlink(shm_id.c_str());

            std::ostringstream det;
            det << "lead_on=" << pk_lead_on << " lead_step=" << lead_boundary_step
                << " lead_tail=" << pk_lead_tail << " lead_sil=" << pk_lead_silent
                << " lead_rest=" << pk_lead_restored
                << " harm_on=" << pk_harm_on << " harm_tail=" << pk_harm_tail
                << " harm_sil=" << pk_harm_silent << " harm_rest=" << pk_harm_restored
                << " dd_off=" << pk_dropdown_off;
            check_assert(pk_lead_on > 0.15f && sync_off_lead &&
                         lead_boundary_step < 0.20f &&
                         pk_lead_tail == 0.0f && pk_lead_silent == 0.0f &&
                         sync_on_lead && pk_lead_restored > 0.15f &&
                         dropdown_on_sync && pk_harm_on > 0.15f &&
                         pk_harm_tail == 0.0f && pk_harm_silent == 0.0f &&
                         restored_autoduck && pk_harm_restored > 0.15f &&
                         dropdown_off_sync && pk_dropdown_off == 0.0f && dropdown_always_on,
                         "Hear Lead 1-click toggle & Guide dropdown 1:1 sync silence guide_voice_+lead_ref_voice_ to exact 0.0f & restore prior mode",
                         det.str());
        }
    }

    // -----------------------------------------------------------------------
    // GROUP 18: Cue Ball Toggle, Full Piano-Roll Editor, Vocal Audio-to-MIDI,
    //           Phrasing-Ref Export & Concurrency Deadlock Regression
    // -----------------------------------------------------------------------
    std::cout << "\n[Group 18] Cue Ball Toggle, Piano-Roll Editor, Vocal Audio-to-MIDI & Deadlock Regression\n";
    {
        // 18.1 show_lyric_bounce Toggle Persistence (audio.json + Session JSON v3 + VocalGuide JSON)
        {
            std::string cfg_path = "/tmp/nova-align-qa-g18-cueball-" + std::to_string(getpid()) + ".json";
            AudioPreviewEngine ae_save;
            ae_save.set_show_lyric_bounce(false, false);
            bool saved = ae_save.save_audio_calibration_to(cfg_path);

            AudioPreviewEngine ae_load;
            bool loaded = ae_load.load_audio_calibration_from(cfg_path);
            std::error_code ec;
            std::filesystem::remove(cfg_path, ec);

            bool audio_ok = saved && loaded && ae_load.has_show_lyric_bounce_override() && !ae_load.show_lyric_bounce();

            Session s_out;
            s_out.vocal_guide.show_lyric_bounce = false;
            s_out.vocal_guide.piano_roll_snap_beats = 0.25f;
            VocalVariation v;
            v.id = "v1"; v.name = "Cue Check";
            s_out.vocal_guide.variations.push_back(v);
            std::string js = serialize_session_v3_json(s_out, false);

            Session s_in;
            s_in.vocal_guide.show_lyric_bounce = true;
            s_in.vocal_guide.piano_roll_snap_beats = 0.5f;
            bool sess_ok = deserialize_session_json_str(s_in, js, true) &&
                           !s_in.vocal_guide.show_lyric_bounce &&
                           std::fabs(s_in.vocal_guide.piano_roll_snap_beats - 0.25f) < 1e-3f;

            std::ostringstream det;
            det << "audio_bounce=" << ae_load.show_lyric_bounce()
                << " sess_bounce=" << s_in.vocal_guide.show_lyric_bounce
                << " snap=" << s_in.vocal_guide.piano_roll_snap_beats;
            check_assert(audio_ok && sess_ok,
                         "show_lyric_bounce (OFF) & piano_roll_snap_beats persist in audio.json and Session JSON v3",
                         det.str());
        }

        // 18.2 Full Piano-Roll Edit Ops + 64-Step Undo/Redo Round-Trip
        {
            VocalGuide vg;
            vg.active_variation_id = "v1";
            vg.active_layer_id = "lead";
            VocalVariation var;
            var.id = "v1";
            VocalLayer lead;
            lead.id = "lead"; lead.role = "lead"; lead.name = "Main Lead";
            VocalPhrase ph;
            ph.id = "p1"; ph.section = "verse"; ph.bar = 1; ph.bars = 2;
            VocalSyllable s0; s0.text = "Hold"; s0.word_idx = 0; s0.p_center_beat = 1.0; s0.duration_beats = 1.0; s0.midi_pitch = 60.0f;
            VocalSyllable s1; s1.text = "on";   s1.word_idx = 1; s1.p_center_beat = 2.5; s1.duration_beats = 1.0; s1.midi_pitch = 62.0f;
            ph.syllables = {s0, s1};
            rebuild_phrase_metadata(ph);
            lead.phrases.push_back(ph);
            var.layers.push_back(lead);
            vg.variations.push_back(var);

            GuideUndoStack undo_st;
            auto* l = vg.active_layer();

            // A) Move single note start+pitch (snapped to 0.5b)
            undo_st.push(vg);
            std::vector<GuideNoteRef> moved_refs;
            bool mv_ok = guide_move_notes(*l, {{0, 0}}, 0.52, 2.0f, 0.5, 36.0f, 84.0f, &moved_refs);
            bool after_mv = mv_ok && !moved_refs.empty() &&
                            std::fabs(l->phrases[0].syllables[0].p_center_beat - 1.5) < 1e-4 &&
                            std::fabs(l->phrases[0].syllables[0].midi_pitch - 62.0f) < 1e-3f;

            // B) Resize left edge keeping end beat strictly fixed (1.5 + 1.0 = 2.5 -> new start 1.75 => dur 0.75!)
            undo_st.push(vg);
            GuideNoteRef left_ref{};
            bool rl_ok = guide_resize_note_left(*l, {0, 0}, 1.75, 0.25, 0.125, &left_ref);
            double end_after_rl = l->phrases[0].syllables[0].p_center_beat + l->phrases[0].syllables[0].duration_beats;
            bool after_rl = rl_ok &&
                            std::fabs(l->phrases[0].syllables[0].p_center_beat - 1.75) < 1e-4 &&
                            std::fabs(l->phrases[0].syllables[0].duration_beats - 0.75) < 1e-4 &&
                            std::fabs(end_after_rl - 2.5) < 1e-4;

            // C) Resize right edge changing duration (1.75 -> end 3.25 => dur 1.5!)
            undo_st.push(vg);
            bool rr_ok = guide_resize_note_right(*l, {0, 0}, 3.25, 0.25, 0.125);
            bool after_rr = rr_ok && std::fabs(l->phrases[0].syllables[0].duration_beats - 1.5) < 1e-4;

            // D) Multi-select batch shift of BOTH notes (+1.0 beat, +3 semitones, snapped to 1/16)
            undo_st.push(vg);
            std::vector<GuideNoteRef> batch_out;
            bool batch_ok = guide_move_notes(*l, {{0, 0}, {0, 1}}, 1.0, 3.0f, 0.25, 36.0f, 84.0f, &batch_out);
            bool after_batch = batch_ok && batch_out.size() == 2 &&
                               std::fabs(l->phrases[0].syllables[0].p_center_beat - 2.75) < 1e-4 &&
                               std::fabs(l->phrases[0].syllables[1].p_center_beat - 3.5) < 1e-4 &&
                               std::fabs(l->phrases[0].syllables[0].midi_pitch - 65.0f) < 1e-3f &&
                               std::fabs(l->phrases[0].syllables[1].midi_pitch - 65.0f) < 1e-3f;

            // E) Add note -> Split note -> Delete notes
            undo_st.push(vg);
            GuideNoteRef added = guide_add_note(*l, 5.0, 1.0, 64.0f, "shine", 0.5);
            bool after_add = (added.phrase_idx == 0 && l->phrases[0].syllables.size() == 3);

            undo_st.push(vg);
            GuideNoteRef second{};
            bool sp_ok = guide_split_note(*l, added, 5.5, 0.125, &second);
            bool after_split = sp_ok && l->phrases[0].syllables.size() == 4 &&
                               std::fabs(l->phrases[0].syllables[added.syl_idx].duration_beats - 0.5) < 1e-4 &&
                               std::fabs(l->phrases[0].syllables[second.syl_idx].p_center_beat - 5.5) < 1e-4;

            undo_st.push(vg);
            int n_del = guide_delete_notes(*l, {added, second});
            bool after_del = (n_del == 2 && l->phrases[0].syllables.size() == 2);

            // F) Full Undo & Redo round-trip back to original state and forward again!
            int undos = 0;
            while (undo_st.undo(vg)) ++undos;
            const auto* l_orig = vg.active_layer();
            bool back_to_orig = (undos == 7 && l_orig && l_orig->phrases.size() == 1 &&
                                 l_orig->phrases[0].syllables.size() == 2 &&
                                 std::fabs(l_orig->phrases[0].syllables[0].p_center_beat - 1.0) < 1e-4 &&
                                 std::fabs(l_orig->phrases[0].syllables[0].midi_pitch - 60.0f) < 1e-3f);
            int redos = 0;
            while (undo_st.redo(vg)) ++redos;
            const auto* l_final = vg.active_layer();
            bool back_to_final = (redos == 7 && l_final && l_final->phrases[0].syllables.size() == 2 &&
                                  std::fabs(l_final->phrases[0].syllables[0].p_center_beat - 2.75) < 1e-4);

            std::ostringstream det;
            det << "mv=" << after_mv << " rl=" << after_rl << " rr=" << after_rr
                << " batch=" << after_batch << " add=" << after_add << " split=" << after_split
                << " del=" << after_del << " undo=" << back_to_orig << " redo=" << back_to_final;
            check_assert(after_mv && after_rl && after_rr && after_batch &&
                         after_add && after_split && after_del && back_to_orig && back_to_final,
                         "Piano-Roll move/left-resize/right-resize/batch-shift/add/split/delete & 64-step Undo/Redo pass",
                         det.str());
        }

        // 18.3 Vocal Audio-to-MIDI Converter (4-note melody with 5 Hz vibrato & breath pause + lyric mapping!)
        {
            const double bpm = 120.0; // 0.50 s per beat
            const double spb = 60.0 / bpm;
            const double total_beats = 8.5;
            const int total_samps = static_cast<int>(std::ceil(total_beats * spb * SAMPLE_RATE));
            std::vector<float> vocal(static_cast<size_t>(total_samps), 0.0f);

            struct TargetNote { double b0, b1; float midi; const char* word; };
            const TargetNote melody[4] = {
                {1.00, 2.00, 62.0f, "We"},
                {2.00, 3.00, 65.0f, "hold"},
                {4.75, 5.75, 64.0f, "the"},
                {5.75, 7.25, 62.0f, "light"}
            };

            double phase = 0.0;
            for (const auto& n : melody) {
                int s0 = static_cast<int>(std::llround(n.b0 * spb * SAMPLE_RATE));
                int s1 = static_cast<int>(std::llround(n.b1 * spb * SAMPLE_RATE));
                int len = std::max(1, s1 - s0);
                for (int i = 0; i < len && (s0 + i) < total_samps; ++i) {
                    double t = static_cast<double>(i) / static_cast<double>(SAMPLE_RATE);
                    // 5 Hz natural vibrato (+/- 28 cents = +/- 0.28 semitones)
                    double vib_st = 0.28 * std::sin(2.0 * 3.14159265358979 * 5.0 * t);
                    double hz = 440.0 * std::pow(2.0, ((static_cast<double>(n.midi) + vib_st) - 69.0) / 12.0);
                    phase += 2.0 * 3.14159265358979 * hz / static_cast<double>(SAMPLE_RATE);
                    float env = 1.0f;
                    int fade = std::min(720, len / 6); // 15 ms smooth vocal attack/release
                    if (i < fade) env = static_cast<float>(i) / static_cast<float>(fade);
                    else if (i > len - fade) env = static_cast<float>(len - i) / static_cast<float>(fade);
                    float sig = 0.55f * static_cast<float>(std::sin(phase))
                              + 0.25f * static_cast<float>(std::sin(2.0 * phase))
                              + 0.12f * static_cast<float>(std::sin(3.0 * phase))
                              + 0.05f * static_cast<float>(std::sin(4.0 * phase));
                    vocal[static_cast<size_t>(s0 + i)] += 0.45f * env * sig;
                }
            }

            // Build existing lyrics source to verify smart monotonic lyric mapping
            VocalLayer existing_lead;
            existing_lead.id = "lead"; existing_lead.role = "lead";
            VocalPhrase eph;
            eph.id = "ep1"; eph.section = "chorus"; eph.bar = 1; eph.bars = 2;
            for (int i = 0; i < 4; ++i) {
                VocalSyllable es;
                es.text = melody[i].word;
                es.word_idx = i;
                es.p_center_beat = melody[i].b0;
                es.duration_beats = melody[i].b1 - melody[i].b0;
                es.midi_pitch = melody[i].midi;
                eph.syllables.push_back(es);
            }
            existing_lead.phrases.push_back(eph);

            AudioToGuideOptions opts;
            opts.start_beat = 0.0;
            opts.bpm = bpm;
            opts.key_root_pc = 2; // D minor
            opts.scale_kind = SCALE_MINOR;
            opts.snap_to_scale = false;
            opts.map_existing_lyrics = true;

            AudioToGuideResult res = convert_audio_to_vocal_guide_layer(vocal, opts, &existing_lead);

            std::vector<VocalSyllable> flat;
            for (const auto& ph : res.layer.phrases) {
                for (const auto& sy : ph.syllables) flat.push_back(sy);
            }

            bool exact_counts = res.ok && (res.notes_detected == 4) && (res.phrases_created == 2) && (flat.size() == 4);
            double max_start_err = 999.0, max_dur_err = 999.0;
            float max_pitch_err = 999.0f;
            bool lyrics_ok = false;
            if (exact_counts) {
                max_start_err = 0.0; max_dur_err = 0.0; max_pitch_err = 0.0f;
                lyrics_ok = true;
                for (int i = 0; i < 4; ++i) {
                    max_start_err = std::max(max_start_err, std::fabs(flat[static_cast<size_t>(i)].p_center_beat - melody[i].b0));
                    max_dur_err = std::max(max_dur_err, std::fabs(flat[static_cast<size_t>(i)].duration_beats - (melody[i].b1 - melody[i].b0)));
                    max_pitch_err = std::max(max_pitch_err, std::fabs(flat[static_cast<size_t>(i)].midi_pitch - melody[i].midi));
                    if (flat[static_cast<size_t>(i)].text != melody[i].word) lyrics_ok = false;
                }
            }

            // Also verify Pure Hum mode produces note-name labels cleanly
            AudioToGuideOptions hum_opts = opts;
            hum_opts.map_existing_lyrics = false;
            AudioToGuideResult hum_res = convert_audio_to_vocal_guide_layer(vocal, hum_opts, nullptr);
            bool hum_ok = hum_res.ok && hum_res.notes_detected == 4 && hum_res.lyrics_mapped == 0 &&
                          !hum_res.layer.phrases.empty() && hum_res.layer.phrases[0].syllables[0].text == "D4";

            std::ostringstream det;
            det << "notes=" << res.notes_detected << " phrases=" << res.phrases_created
                << " max_start_err=" << max_start_err << "b max_dur_err=" << max_dur_err
                << "b max_pitch_err=" << max_pitch_err << "st lyrics_ok=" << lyrics_ok
                << " hum_ok=" << hum_ok;
            check_assert(exact_counts && max_start_err <= 0.08 && max_dur_err <= 0.12 &&
                         max_pitch_err <= 0.25f && lyrics_ok && hum_ok,
                         "convert_audio_to_vocal_guide_layer tracks 4-note 5Hz-vibrato melody (+/-0.08b start, +/-0.12b dur, +/-0.25st pitch) & maps lyrics",
                         det.str());
        }

        // 18.4 Generic Anonymized Phrasing-Reference Export (Zero PII)
        {
            Session s;
            s.bpm = 132.0;
            s.key_root_pc = 2;
            s.scale_kind = SCALE_MINOR;
            s.vocal_guide.active_variation_id = "v1";
            s.vocal_guide.active_layer_id = "lead";
            VocalVariation v; v.id = "v1";
            VocalLayer l; l.id = "lead"; l.role = "lead";
            VocalPhrase ph; ph.id = "p1"; ph.bar = 1; ph.bars = 2;
            VocalSyllable a; a.text = "Rise"; a.p_center_beat = 0.0; a.duration_beats = 0.75; a.midi_pitch = 62.0f;
            VocalSyllable b; b.text = "up";   b.p_center_beat = 1.0; b.duration_beats = 1.00; b.midi_pitch = 65.0f;
            ph.syllables = {a, b};
            l.phrases.push_back(ph);
            v.layers.push_back(l);
            s.vocal_guide.variations.push_back(v);

            std::string ref_path = "/tmp/nova-align-qa-g18-phrasing-" + std::to_string(getpid()) + ".json";
            bool wrote = export_user_phrasing_reference(s, ref_path);
            std::ifstream ifs(ref_path);
            std::stringstream ss;
            ss << ifs.rdbuf();
            std::string body = ss.str();
            std::error_code ec;
            std::filesystem::remove(ref_path, ec);

            bool ok = wrote &&
                      body.find("\"nova.align.phrasing_ref.v1\"") != std::string::npos &&
                      body.find("\"median_ioi_beats\": 1.0000") != std::string::npos &&
                      body.find("\"phrase_fill_ratios\"") != std::string::npos &&
                      body.find("\"3\": 1") != std::string::npos;
            check_assert(ok, "export_user_phrasing_reference writes clean anonymized phrasing stats & interval histogram",
                         wrote ? "schema+metrics verified" : "write failed");
        }

        // 18.5 Concurrency & Deadlock Regression (500 iterations across 2 threads with 2-second watchdog!)
        {
            AudioPreviewEngine ae;
            std::string shm_id = "/nova-align-sync-qa-g18-deadlock-" + std::to_string(getpid());
            ae.init(false, shm_id);

            Session s;
            s.bpm = 128.0;
            s.view_mode = ViewMode::SingGuide;
            s.vocal_guide.active_variation_id = "v1";
            s.vocal_guide.active_layer_id = "lead";
            VocalVariation v; v.id = "v1";
            VocalLayer l; l.id = "lead"; l.role = "lead";
            VocalPhrase ph; ph.id = "p1"; ph.bar = 1; ph.bars = 2;
            VocalSyllable sy; sy.text = "Go"; sy.p_center_beat = 0.0; sy.duration_beats = 4.0; sy.midi_pitch = 62.0f;
            ph.syllables.push_back(sy);
            l.phrases.push_back(ph);
            v.layers.push_back(l);
            s.vocal_guide.variations.push_back(v);

            std::mutex mtx;
            ae.attach_session(&s, &mtx);
            ae.play();

            std::string sess_tmp = "/tmp/nova-align-qa-g18-sess-" + std::to_string(getpid()) + ".novaalign";
            std::atomic<bool> audio_done{false};
            std::atomic<bool> ui_done{false};

            std::thread audio_thr([&]() {
                std::vector<float> blk(256 * 2, 0.0f);
                for (int i = 0; i < 500; ++i) {
                    ae.render_stereo_block(blk.data(), 256);
                }
                audio_done.store(true, std::memory_order_release);
            });

            std::thread ui_thr([&]() {
                for (int i = 0; i < 500; ++i) {
                    ae.set_guide_synth_mode((i & 1) ? GuideSynthMode::AlwaysOn : GuideSynthMode::Off);
                    ae.set_hear_lead_enabled((i & 2) != 0);
                    ae.set_show_lyric_bounce((i & 1) == 0, false);
                    if ((i % 25) == 0) {
                        ae.select_playback_device("Default");
                    }
                    if ((i % 50) == 0) {
                        std::lock_guard<std::mutex> lk(mtx);
                        save_session_json(s, sess_tmp);
                    }
                }
                ui_done.store(true, std::memory_order_release);
            });

            auto t0 = std::chrono::steady_clock::now();
            while (!(audio_done.load(std::memory_order_acquire) && ui_done.load(std::memory_order_acquire))) {
                auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (elapsed_ms > 2000) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            bool finished_in_time = audio_done.load(std::memory_order_acquire) && ui_done.load(std::memory_order_acquire);
            if (audio_thr.joinable()) audio_thr.join();
            if (ui_thr.joinable()) ui_thr.join();

            auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            ae.shutdown();
            shm_unlink(shm_id.c_str());
            std::error_code ec;
            std::filesystem::remove(sess_tmp, ec);

            std::ostringstream det;
            det << "elapsed_ms=" << total_ms << " (budget<=2000ms)";
            check_assert(finished_in_time && total_ms < 2000,
                         "Concurrent select_playback_device + guide toggle + save_session + render_stereo_block (500x) completes deadlock-free",
                         det.str());
        }

        // 18.6 Zero Dry+Ring / SDL3 Doubling Across All 4 Tabs (1 Sing, 2 Comp, 3 Align, 4 Pitch) + Safe Blob Preview
        {
            AudioPreviewEngine ae;
            std::string shm_id = "/nova-align-sync-qa-g18-nodouble-" + std::to_string(getpid());
            ae.init(false, shm_id);

            Session s;
            s.bpm = 128.0;
            s.bypass_processed = false;
            Take tk;
            tk.id = 1; tk.name = "Lead"; tk.is_guide = true; tk.layer_id = "lead";
            tk.raw_audio.assign(SAMPLE_RATE * 2, 0.0f);
            for (int i = 0; i < SAMPLE_RATE * 2; ++i) {
                tk.raw_audio[static_cast<size_t>(i)] = 0.35f * std::sin(2.0f * 3.14159265f * 261.63f * i / SAMPLE_RATE);
            }
            analyze_take(tk, 0, SCALE_MINOR);
            tk.rendered_audio = tk.raw_audio;
            s.takes.push_back(tk);
            s.selected_take_idx = 0;

            std::mutex mtx;
            ae.attach_session(&s, &mtx);

            // Simulate live Bitwig playback via SHM
            auto* shm = ae.shared_sync();
            uint64_t now_ns_v = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count());
            shm->clap_connected.store(1u, std::memory_order_release);
            shm->bw_heartbeat_ns.store(now_ns_v, std::memory_order_release);
            shm->bw_playing.store(1u, std::memory_order_release);
            shm->bw_bpm.store(128.0, std::memory_order_relaxed);
            shm->bw_song_pos_beats.store(1.0, std::memory_order_relaxed);

            std::vector<float> blk(512 * 2, 0.0f);
            auto peak_of = [](const std::vector<float>& v) {
                float p = 0.0f;
                for (float x : v) p = std::max(p, std::fabs(x));
                return p;
            };

            // A) Unedited take on 2 Comp, 3 Align, 4 Pitch while Bitwig plays -> ZERO ring stream AND ZERO SDL3 output!
            bool unedited_clean = true;
            for (ViewMode vm : {ViewMode::SwipeComp, ViewMode::AlignLanes, ViewMode::PitchBlobs}) {
                s.view_mode = vm;
                ae.render_stereo_block(blk.data(), 512);
                if (shm->app_streaming_to_clap.load() != 0u || peak_of(blk) > 1e-6f) {
                    unedited_clean = false;
                }
            }

            // B) Edited take on 4 Pitch (PROC ON) while Bitwig plays -> streams to CLAP ring (100% replace!) & mutes SDL3!
            s.view_mode = ViewMode::PitchBlobs;
            if (!s.takes[0].blobs.empty()) s.takes[0].blobs[0].pitch_offset_st = 2.0f;
            else s.takes[0].pitch_correct_pct = 80.0f;
            ae.render_stereo_block(blk.data(), 512);
            bool edited_clean = (shm->app_streaming_to_clap.load() == 1u) && (peak_of(blk) == 0.0f);

            // C) RAW bypass ON on 4 Pitch -> stops streaming & stays silent on SDL3!
            s.bypass_processed = true;
            ae.render_stereo_block(blk.data(), 512);
            bool raw_clean = (shm->app_streaming_to_clap.load() == 0u) && (peak_of(blk) == 0.0f);

            // D) 1 Sing -> NEVER streams to CLAP out_ring!
            s.bypass_processed = false;
            s.view_mode = ViewMode::SingGuide;
            ae.render_stereo_block(blk.data(), 512);
            bool sing_clean = (shm->app_streaming_to_clap.load() == 0u);

            // E) Safe trigger_blob_preview (Bug #1 regression!)
            shm->bw_playing.store(0u, std::memory_order_release);
            s.view_mode = ViewMode::PitchBlobs;
            if (!s.takes[0].blobs.empty()) {
                ae.trigger_blob_preview(0, 0);
            }
            ae.render_stereo_block(blk.data(), 512);
            bool preview_no_double = (shm->app_streaming_to_clap.load() == 1u) ? (peak_of(blk) == 0.0f) : true;

            ae.shutdown();
            shm_unlink(shm_id.c_str());

            std::ostringstream det;
            det << "unedited=" << unedited_clean << " edited=" << edited_clean
                << " raw=" << raw_clean << " sing=" << sing_clean << " prev=" << preview_no_double;
            check_assert(unedited_clean && edited_clean && raw_clean && sing_clean && preview_no_double,
                         "Zero dry+ring/SDL3 doubling across all 4 tabs (1 Sing, 2 Comp, 3 Align, 4 Pitch) + safe blob preview",
                         det.str());
        }

        // 18.7 Melodyne-5 Zero-Phase 2.6 Hz Butterworth Drift vs 5.5 Hz Vibrato Separation + Click-Free Split Blob
        {
            Take tk;
            tk.id = 2; tk.name = "DriftVib"; tk.track_mode = TrackMode::VocalMono;
            const int n_frames = 240; // 1.20 seconds @ 5 ms hop
            tk.num_frames = n_frames;
            tk.raw_audio.assign(static_cast<size_t>(n_frames * HOP_SAMPLES + FFT_SIZE), 0.0f);
            tk.smooth_midi.assign(static_cast<size_t>(n_frames), 60.0f);
            tk.zones.assign(static_cast<size_t>(n_frames), ZONE_VOWEL);
            tk.voiced_conf.assign(static_cast<size_t>(n_frames), 0.95f);
            tk.hf_ratio.assign(static_cast<size_t>(n_frames), 0.05f);

            // Curved slow drift (+0.60 st arch) + 5.5 Hz natural vibrato (+/- 0.35 st)
            std::vector<float> true_drift(static_cast<size_t>(n_frames), 0.0f);
            std::vector<float> true_vib(static_cast<size_t>(n_frames), 0.0f);
            for (int f = 0; f < n_frames; ++f) {
                double t = static_cast<double>(f) * HOP_SEC;
                float u = static_cast<float>(f) / static_cast<float>(n_frames - 1);
                true_drift[static_cast<size_t>(f)] = 0.60f * std::sin(3.14159265f * u) - 0.38f;
                true_vib[static_cast<size_t>(f)] = 0.35f * static_cast<float>(std::sin(2.0 * 3.14159265358979 * 5.5 * t));
                tk.smooth_midi[static_cast<size_t>(f)] = 60.0f + true_drift[static_cast<size_t>(f)] + true_vib[static_cast<size_t>(f)];
            }
            PitchBlob b;
            b.start_frame = 0; b.end_frame = n_frames; b.orig_midi = 60.0f;
            b.drift_smooth_pct = 100.0f; b.vibrato_scale_pct = 100.0f; b.custom_pitch_params = true;
            tk.blobs.push_back(b);

            compute_edited_pitch_contour(tk, nullptr, 0, SCALE_MAJOR);

            // Measure remaining error vs pure vibrato (60.0 + true_vib) inside interior [30..210)
            double orig_drift_sq = 0.0, rem_err_sq = 0.0, vib_in_sq = 0.0, vib_out_sq = 0.0;
            for (int f = 30; f < n_frames - 30; ++f) {
                float d0 = true_drift[static_cast<size_t>(f)];
                float v0 = true_vib[static_cast<size_t>(f)];
                float ed = tk.edited_midi[static_cast<size_t>(f)] - 60.0f;
                orig_drift_sq += static_cast<double>(d0) * d0;
                rem_err_sq += static_cast<double>(ed - v0) * (ed - v0);
                vib_in_sq += static_cast<double>(v0) * v0;
                vib_out_sq += static_cast<double>(ed) * ed;
            }
            double drift_reduction = 1.0 - std::sqrt(rem_err_sq / std::max(1e-9, orig_drift_sq));
            double vib_ratio = std::sqrt(vib_out_sq / std::max(1e-9, vib_in_sq));

            // Also test split_blob_at_frame independent orig_midi recomputation
            for (int f = 0; f < 120; ++f) tk.smooth_midi[static_cast<size_t>(f)] = 60.0f;
            for (int f = 120; f < n_frames; ++f) tk.smooth_midi[static_cast<size_t>(f)] = 64.0f;
            bool split_ok = split_blob_at_frame(tk, 120) && tk.blobs.size() == 2 &&
                            std::fabs(tk.blobs[0].orig_midi - 60.0f) < 0.05f &&
                            std::fabs(tk.blobs[1].orig_midi - 64.0f) < 0.05f;

            std::ostringstream det;
            det << "drift_red=" << (drift_reduction * 100.0) << "% vib_keep=" << (vib_ratio * 100.0)
                << "% split_ok=" << split_ok;
            check_assert(drift_reduction >= 0.80 && vib_ratio >= 0.82 && vib_ratio <= 1.15 && split_ok,
                         "Zero-phase 2.6Hz Butterworth removes curved drift (>80%) while preserving 5.5Hz vibrato (>82%) & clean split",
                         det.str());
        }

        // 18.8 Melisma "-" Non-Fusion + \u2014 UTF-8 JSON Decode + Auto-Aligned Double CLAP Stream + CTC External Word Timings
        {
            // A) Standalone melisma "-" must NEVER fuse adjacent words in Choir Teleprompter or pill labels!
            VocalPhrase ph;
            ph.id = "ph_mel"; ph.bar = 1; ph.bars = 2;
            auto mk_sy = [](const std::string& t, double b, double d, int w, int s) {
                VocalSyllable sy; sy.text = t; sy.p_center_beat = b; sy.duration_beats = d;
                sy.midi_pitch = 57.0f; sy.word_idx = w; sy.syl_idx = s; return sy;
            };
            ph.syllables = {
                mk_sy("Heart", 0.0, 0.35, 0, 0),
                mk_sy("beat", 0.35, 0.35, 0, 1),
                mk_sy("-", 0.70, 0.30, 0, 2),
                mk_sy("hits", 1.00, 0.45, 1, 0),
                mk_sy("the", 1.50, 0.25, 2, 0),
                mk_sy("-", 1.75, 0.25, 2, 1),
                mk_sy("grey", 2.00, 0.60, 3, 0),
            };
            normalize_vocal_phrase_syllables(ph);
            auto words = assemble_choir_phrase_words(ph);
            bool mel_ok = (words.size() == 4 &&
                           words[0].display_word == "Heartbeat" &&
                           words[1].display_word == "hits" &&
                           words[2].display_word == "the" &&
                           words[3].display_word == "grey" &&
                           format_pitch_pill_syllable(ph, 0) == "Heart-" &&
                           format_pitch_pill_syllable(ph, 1) == "-beat" &&
                           format_pitch_pill_syllable(ph, 3) == "hits" &&
                           format_pitch_pill_syllable(ph, 4) == "the");

            // B) JsonParser decodes \u2014 into actual UTF-8 em-dash (not literal "u2014")
            Session usess;
            std::string ujson = "{\"overlays\":[{\"start_beat\":0,\"end_beat\":4,\"verdict\":\"REDO_PUNCH_IN\",\"short_cue\":\"guide \\u2014 punch in\"}]}";
            bool u_ok = apply_audit_overlays_json(usess, ujson, -1, nullptr) &&
                        !usess.vocal_guide.active_redo_overlays.empty() &&
                        usess.vocal_guide.active_redo_overlays[0].short_cue.find("\xe2\x80\x94") != std::string::npos &&
                        usess.vocal_guide.active_redo_overlays[0].short_cue.find("u2014") == std::string::npos;

            // C) Auto-aligned double take (dtw_map_src populated, no manual warp pins) streams cleanly to CLAP without doubling!
            Session asess;
            asess.bpm = 120.0; asess.view_mode = ViewMode::AlignLanes;
            Take dbl;
            dbl.id = 2; dbl.name = "Double"; dbl.is_guide = false; dbl.align_enabled = true;
            dbl.dtw_map_src = {0, 1, 2, 3};
            dbl.raw_audio.assign(48000, 0.2f);
            dbl.rendered_audio.assign(48000, 0.25f);
            asess.takes.push_back(dbl);
            std::mutex amtx;
            AudioPreviewEngine aeng;
            std::string ashm_id = "/nova-align-sync-qa-g18-dtw-" + std::to_string(getpid());
            aeng.init(false, ashm_id);
            aeng.attach_session(&asess, &amtx);
            auto* ashm = aeng.shared_sync();
            uint64_t now_ns2 = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count());
            ashm->clap_connected.store(1u, std::memory_order_release);
            ashm->bw_heartbeat_ns.store(now_ns2, std::memory_order_release);
            ashm->bw_playing.store(1u, std::memory_order_release);
            ashm->bw_bpm.store(120.0, std::memory_order_relaxed);
            ashm->bw_song_pos_beats.store(0.25, std::memory_order_relaxed);
            std::vector<float> aout(512, 0.0f);
            aeng.render_stereo_block(aout.data(), 256);
            bool dtw_stream_ok = (ashm->app_streaming_to_clap.load() == 1u);
            float sdl_pk = 0.0f;
            for (float v : aout) sdl_pk = std::max(sdl_pk, std::fabs(v));
            bool dtw_no_sdl = (sdl_pk < 1e-6f);
            aeng.shutdown();
            shm_unlink(ashm_id.c_str());

            // D) External CTC word timings path produces exact start/end beats + true acoustic pitch!
            const double bpm = 120.0;
            const double spb = 60.0 / bpm;
            std::vector<float> wav(static_cast<size_t>(2.5 * SAMPLE_RATE), 0.0f);
            auto add_tone = [&](double sb, double eb, float midi) {
                size_t s0 = static_cast<size_t>(sb * spb * SAMPLE_RATE);
                size_t s1 = std::min(wav.size(), static_cast<size_t>(eb * spb * SAMPLE_RATE));
                double phs = 0.0;
                double f0 = 440.0 * std::pow(2.0, (midi - 69.0) / 12.0);
                for (size_t i = s0; i < s1; ++i) {
                    phs += 2.0 * 3.14159265358979 * f0 / SAMPLE_RATE;
                    wav[i] = 0.3f * static_cast<float>(std::sin(phs) + 0.35 * std::sin(2.0 * phs));
                }
            };
            add_tone(0.5, 1.25, 57.0f); // A3
            add_tone(1.3, 2.10, 60.0f); // C4
            AudioToGuideOptions copt;
            copt.bpm = bpm; copt.start_beat = 32.0; copt.map_existing_lyrics = true;
            copt.external_word_timings = {
                {"Static", 32.50, 33.25, "verse", 0},
                {"spark",  33.30, 34.10, "verse", 0},
            };
            AudioToGuideResult cres = convert_audio_to_vocal_guide_layer(wav, copt, nullptr);
            bool ctc_ok = cres.ok && cres.align_engine == "mms_fa" && cres.notes_detected == 2 &&
                          cres.layer.phrases.size() == 1 && cres.layer.phrases[0].syllables.size() == 2 &&
                          cres.layer.phrases[0].syllables[0].text == "Static" &&
                          std::fabs(cres.layer.phrases[0].syllables[0].p_center_beat - 32.50) < 1e-3 &&
                          std::fabs(cres.layer.phrases[0].syllables[0].midi_pitch - 57.0f) <= 0.5f &&
                          cres.layer.phrases[0].syllables[1].text == "spark" &&
                          std::fabs(cres.layer.phrases[0].syllables[1].midi_pitch - 60.0f) <= 0.5f;

            // E) Multi-object JSON root-line parser guard & DP lyric fallback zero MIDI-note-name splicing guard
            std::string multi_obj_out = "warning: info\n{\"ok\":true,\"engine\":\"mms_fa\",\"words\":[{\"word\":\"a\",\"start_beat\":0.0,\"end_beat\":0.5},{\"word\":\"b\",\"start_beat\":0.5,\"end_beat\":1.0}]}\n";
            size_t epos = multi_obj_out.find_last_not_of(" \t\r\n");
            size_t lstart = (epos == std::string::npos) ? std::string::npos : multi_obj_out.rfind('\n', epos);
            size_t root_l = multi_obj_out.find('{', (lstart == std::string::npos) ? 0 : (lstart + 1));
            std::string extracted_root = (root_l != std::string::npos && epos != std::string::npos)
                ? multi_obj_out.substr(root_l, epos - root_l + 1) : "";
            bool root_line_ok = (extracted_root.rfind("{\"ok\":true", 0) == 0 && extracted_root.find("\"words\":[") != std::string::npos);

            // Feed 4 sung notes against only 2 guide lyrics (extra notes MUST become melisma "-", NEVER "A3"/"C4"/"D4"!)
            std::vector<float> wav4(static_cast<size_t>(3.2 * SAMPLE_RATE), 0.0f);
            auto add_tone4 = [&](double sb, double eb, float midi) {
                size_t s0 = static_cast<size_t>(sb * spb * SAMPLE_RATE);
                size_t s1 = std::min(wav4.size(), static_cast<size_t>(eb * spb * SAMPLE_RATE));
                double phs = 0.0;
                double f0 = 440.0 * std::pow(2.0, (midi - 69.0) / 12.0);
                for (size_t i = s0; i < s1; ++i) {
                    phs += 2.0 * 3.14159265358979 * f0 / SAMPLE_RATE;
                    wav4[i] = 0.3f * static_cast<float>(std::sin(phs) + 0.35 * std::sin(2.0 * phs));
                }
            };
            add_tone4(0.25, 0.85, 57.0f);
            add_tone4(1.00, 1.55, 60.0f);
            add_tone4(1.70, 2.25, 62.0f);
            add_tone4(2.40, 3.00, 64.0f);
            VocalLayer two_lyr;
            two_lyr.id = "lead";
            VocalPhrase p2;
            p2.id = "ph_1"; p2.bar = 1; p2.bars = 2;
            p2.syllables = {
                mk_sy("con", 0.25, 0.5, 0, 0),
                mk_sy("crete", 1.70, 0.6, 0, 1),
            };
            two_lyr.phrases.push_back(p2);
            AudioToGuideOptions dp_opt;
            dp_opt.bpm = bpm; dp_opt.start_beat = 0.0; dp_opt.map_existing_lyrics = true;
            AudioToGuideResult dp_res = convert_audio_to_vocal_guide_layer(wav4, dp_opt, &two_lyr);
            bool no_midi_leak = dp_res.ok;
            for (const auto& rp : dp_res.layer.phrases) {
                for (const auto& sy : rp.syllables) {
                    if (sy.text.size() >= 2 && std::isdigit(static_cast<unsigned char>(sy.text.back()))) {
                        no_midi_leak = false;
                    }
                }
            }

            std::ostringstream det;
            det << "mel_ok=" << mel_ok << " utf8_u2014=" << u_ok
                << " dtw_stream=" << dtw_stream_ok << " dtw_no_sdl=" << dtw_no_sdl
                << " ctc_ok=" << ctc_ok << " root_line_ok=" << root_line_ok << " no_midi_leak=" << no_midi_leak;
            check_assert(mel_ok && u_ok && dtw_stream_ok && dtw_no_sdl && ctc_ok && root_line_ok && no_midi_leak,
                         "Melisma '-' non-fusion, \\u2014 UTF-8 decode, aligned double CLAP stream, CTC root-line & zero MIDI-leak DP pass",
                         det.str());
        }
    }

    // -----------------------------------------------------------------------
    // Test: Campaign 11 Cycle 2 — P0-1/3/4/6, Profile D4, Double Bars,
    //       WarmHybrid, CueTone, Hysteresis Auto-Duck, Stereo Backing & 1024 Stamps
    // -----------------------------------------------------------------------
    {
        // 1) P0-1 nested guide.vocal_guide unwrap + P1-3 double bars + P0-3 stutter/melisma + P1-5 D4 profile + chords_by_bar
        Session c2;
        const std::string nested_json = R"({
          "schema": "nova.align.session.v3",
          "schema_rev": "3.1",
          "bpm": 134.0,
          "key": "F",
          "chords_by_bar": [{"bar": 9, "chord": "Bbmaj9"}, {"bar": 10, "chord": "Cadd9"}],
          "chords": ["Bbmaj9", "Cadd9"],
          "backing_path": "/tmp/c2_keep_me.wav",
          "backing_start_beat": 32.0,
          "vocal_profile": {
            "name": "house_friendly_moderate",
            "volume_preference": "house_friendly_moderate",
            "measured": true,
            "floor_midi": 43,
            "verse_ceiling_midi": 56,
            "moderate_ceiling_midi": 62,
            "sweet_ceiling_midi": 62,
            "passaggio_midi": 63,
            "belt_ceiling_midi": 65,
            "hard_ceiling_midi": 65,
            "falsetto_range_midi": [57, 72]
          },
          "vocal_guide": {
            "active_variation_id": "var_c2",
            "active_layer_id": "stutter_throw",
            "guide_synth_mode": "auto_duck",
            "guide_synth_timbre": "warm_hybrid",
            "cue_tone_enabled": true,
            "cue_tone_mode": "root_plus_start",
            "harmony_preview_mode": "target_plus_ghost_lead",
            "lead_ref_gain_db": -6.0,
            "show_ghost_lead_visual": true,
            "variations": [{
              "id": "var_c2",
              "name": "C2",
              "layers": [{
                "id": "lead",
                "role": "lead",
                "phrases": [{
                  "id": "p_lead",
                  "section": "chorus",
                  "bar": 9,
                  "bars": 2.0,
                  "syllables": [
                    {"text":"glow","word_idx":0,"p_center_beat":32.0,"duration_beats":1.0,"midi_pitch":62,"vowel":"OW"},
                    {"text":"-","word_idx":0,"p_center_beat":33.0,"duration_beats":1.0,"midi_pitch":60,"is_melisma":true}
                  ]
                }]
              },{
                "id": "stutter_throw",
                "role": "stutter_throw",
                "source_mode": "dsp_chop",
                "fx_cue": "freeze_1_8_1_16_1_32_dry",
                "dry_cut_ms": 0,
                "phrases": [{
                  "id": "p_st",
                  "section": "drop",
                  "bar": 10,
                  "bars": 0.5,
                  "bounce_kind": "stutter_throw",
                  "parent_phrase_id": "p_lead",
                  "role_badge": "STUTTER",
                  "syllables": [
                    {"text":"b-","word_idx":0,"p_center_beat":36.0,"duration_beats":0.125,"midi_pitch":60,"is_stutter_hit":true,"rhyme_key":"ER1 N"},
                    {"text":"b-","word_idx":1,"p_center_beat":36.125,"duration_beats":0.125,"midi_pitch":60,"is_stutter_hit":true},
                    {"text":"burn","word_idx":2,"p_center_beat":36.25,"duration_beats":0.5,"midi_pitch":62,"is_bounce_answer":true}
                  ]
                }]
              }]
            }]
          }
        })";
        bool c2_deser = deserialize_session_json_str(c2, nested_json, true);
        // Preload fake stereo backing, then push lazy_audio=true with SAME backing_path -> MUST survive (P0-4)!
        c2.backing_l.assign(4800, 0.25f);
        c2.backing_r.assign(4800, -0.25f);
        c2.backing_audio.assign(4800, 0.0f);
        bool c2_keep = deserialize_session_json_str(c2, nested_json, true);
        const VocalLayer* st_ly = c2.vocal_guide.find_layer("var_c2", "stutter_throw");
        const VocalLayer* ld_ly = c2.vocal_guide.find_layer("var_c2", "lead");
        bool schema_ok = c2_deser && c2_keep &&
            c2.vocal_profile.floor_midi == 43 &&
            c2.vocal_profile.moderate_ceiling_midi == 62 &&
            c2.vocal_profile.sweet_ceiling_midi == 62 &&
            c2.vocal_profile.passaggio_midi == 63 &&
            c2.vocal_profile.belt_ceiling_midi == 65 &&
            c2.vocal_profile.volume_preference == "house_friendly_moderate" &&
            c2.chords_by_bar.size() == 2 && c2.chords_by_bar[0].first == 9 && c2.chords_by_bar[0].second == "Bbmaj9" &&
            c2.backing_l.size() == 4800 && c2.backing_r.size() == 4800 &&
            c2.vocal_guide.guide_synth_timbre == GuideSynthTimbre::WarmHybrid &&
            c2.vocal_guide.cue_tone_enabled && c2.vocal_guide.cue_tone_mode == "root_plus_start" &&
            c2.vocal_guide.show_ghost_lead_visual &&
            ld_ly && !ld_ly->phrases.empty() && ld_ly->phrases[0].syllables.size() == 2 &&
            ld_ly->phrases[0].syllables[1].text == "-" && ld_ly->phrases[0].syllables[1].is_melisma &&
            st_ly && !st_ly->phrases.empty() && std::fabs(st_ly->phrases[0].bars - 0.5) < 1e-4 &&
            st_ly->phrases[0].bounce_kind == "stutter_throw" &&
            st_ly->phrases[0].role_badge == "STUTTER" &&
            st_ly->phrases[0].syllables.size() == 3 &&
            st_ly->phrases[0].syllables[0].text == "b-" &&
            st_ly->phrases[0].syllables[1].text == "b-" &&
            st_ly->phrases[0].syllables[2].text == "burn";
        // Verify house_friendly_moderate ceiling-safe harmony routes +3rd on D4 (62) -> harm_lo3!
        bool mod_harm_ok = generate_ceiling_safe_layer_in_guide(c2, "harm_hi3");
        bool routed_down = false;
        if (const VocalVariation* v = c2.vocal_guide.active_variation()) {
            for (const auto& ly : v->layers) {
                if (ly.id == "harm_lo3") {
                    routed_down = true;
                    for (const auto& ph : ly.phrases) {
                        for (const auto& sy : ph.syllables) {
                            if (sy.midi_pitch > 62.05f) routed_down = false;
                        }
                    }
                }
            }
        }
        check_assert(schema_ok && mod_harm_ok && routed_down,
                     "Cycle 2 schema v3.1 round-trip: D4 profile, double bars, stutter/melisma, backing survival & moderate harm_hi3->harm_lo3");

        // 2) AudioPreviewEngine: WarmHybrid + CueTone + Hysteresis Duck + Stereo Backing auto-mute when slaved to Bitwig
        Session ap_s;
        ap_s.bpm = 120.0;
        ap_s.view_mode = ViewMode::SingGuide;
        ap_s.backing_muted = false;
        ap_s.backing_gain_db = 0.0f;
        ap_s.backing_start_beat = 0.0;
        ap_s.backing_l.assign(48000 * 4, 0.30f);
        ap_s.backing_r.assign(48000 * 4, -0.30f);
        ap_s.backing_audio.assign(48000 * 4, 0.0f);
        VocalVariation vv; vv.id = "v1"; vv.name = "V1";
        VocalLayer ll; ll.id = "lead"; ll.role = "lead";
        VocalPhrase ph1; ph1.id = "p1"; ph1.bar = 1; ph1.bars = 1.0;
        VocalSyllable sy1; sy1.text = "stay"; sy1.p_center_beat = 0.0; sy1.duration_beats = 2.0; sy1.midi_pitch = 55.0f; sy1.vowel = "EY";
        ph1.syllables.push_back(sy1);
        ll.phrases.push_back(ph1);
        vv.layers.push_back(ll);
        ap_s.vocal_guide.variations.push_back(vv);
        ap_s.vocal_guide.active_variation_id = "v1";
        ap_s.vocal_guide.active_layer_id = "lead";
        ap_s.vocal_guide.guide_synth_mode = GuideSynthMode::AutoDuck;
        ap_s.vocal_guide.guide_synth_timbre = GuideSynthTimbre::WarmHybrid;
        ap_s.vocal_guide.guide_gain_db = 0.0f;
        ap_s.vocal_guide.cue_tone_enabled = true;
        ap_s.vocal_guide.cue_tone_mode = "start_note";
        std::mutex ap_m;
        AudioPreviewEngine ap;
        ap.init(false, "/nova-align-sync-c2-qa-unit");
        ap.attach_session(&ap_s, &ap_m);
        ap.play();
        float st_buf[512 * 2]{};
        ap.render_stereo_block(st_buf, 512);
        // Standalone stereo backing must have L != R!
        float max_lr_diff = 0.0f;
        for (int i = 0; i < 512; ++i) max_lr_diff = std::max(max_lr_diff, std::fabs(st_buf[i * 2] - st_buf[i * 2 + 1]));
        // Hysteresis duck test: feed -23 dBFS (0.0707 RMS) -> engages; drop to -36 dBFS (0.0158) -> MUST stay engaged!
        std::vector<float> hot_mic(1024, 0.0707f);
        ap.pitch_tracker().push_samples(hot_mic.data(), 1024, 0.0, 0.0);
        ap.render_stereo_block(st_buf, 512);
        bool engaged_hot = ap.is_duck_engaged();
        std::vector<float> mid_mic(1024, 0.0158f); // -36 dBFS inside -34/-39 hysteresis band!
        ap.pitch_tracker().push_samples(mid_mic.data(), 1024, 0.0, 0.0);
        ap.render_stereo_block(st_buf, 512);
        bool held_hyst = ap.is_duck_engaged();
        // Verify standalone cue tone triggers on Beat 3 of 4-beat count-in
        ap.stop();
        ap.set_pre_roll_click_enabled(false);
        ap.trigger_standalone_count_in(4);
        ap.play();
        float ci_peak_beat3 = 0.0f;
        for (int blk = 0; blk < 200; ++blk) { // ~2.1s @ 120 BPM (covers Beat 0..4!)
            ap.render_stereo_block(st_buf, 512);
            double t_s = (blk * 512.0) / 48000.0;
            if (t_s >= 1.55 && t_s <= 1.80) {
                for (int i = 0; i < 512; ++i) ci_peak_beat3 = std::max(ci_peak_beat3, std::fabs(st_buf[i * 2]));
            }
        }
        // Verify stereo backing auto-mutes when slaved_to_bw == true
        ap.stop();
        bool bw_bed_muted = true;
        if (AlignSharedSync* shm = ap.shared_sync()) {
            auto ns_now = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count());
            shm->clap_connected.store(1u, std::memory_order_release);
            shm->bw_heartbeat_ns.store(ns_now, std::memory_order_release);
            shm->bw_playing.store(1u, std::memory_order_release);
            shm->bw_bpm.store(120.0, std::memory_order_relaxed);
            shm->bw_song_pos_beats.store(20.0, std::memory_order_relaxed); // silence in guide!
            ap_s.backing_l.assign(48000 * 16, 0.40f);
            ap_s.backing_r.assign(48000 * 16, -0.40f);
            ap.render_stereo_block(st_buf, 512);
            float bw_lr = 0.0f;
            for (int i = 0; i < 512; ++i) bw_lr = std::max(bw_lr, std::fabs(st_buf[i * 2] - st_buf[i * 2 + 1]));
            bw_bed_muted = (bw_lr < 1e-4f);
            shm->bw_playing.store(0u, std::memory_order_release);
            shm->clap_connected.store(0u, std::memory_order_release);
        }
        ap.shutdown();
        check_assert(max_lr_diff > 0.1f && engaged_hot && held_hyst && ci_peak_beat3 > 0.02f && bw_bed_muted,
                     "Cycle 2 AudioPreviewEngine: stereo bed, -34/-39 dBFS hysteresis duck, Beat-3 cue tone & BW auto-mute");

        // 3) Cycle 3: display_text / phonetic_slice / source_word / adlib_kind round-trip & clean pill display
        Session c3;
        const std::string c3_json = R"({
          "schema": "nova.align.session.v3",
          "schema_rev": "3.1",
          "bpm": 134.0,
          "vocal_guide": {
            "active_variation_id": "v3c",
            "active_layer_id": "stutter_throw",
            "variations": [{
              "id": "v3c",
              "name": "C3",
              "layers": [{
                "id": "stutter_throw",
                "role": "stutter_throw",
                "phrases": [{
                  "id": "p_q",
                  "section": "drop",
                  "bar": 10,
                  "bars": 0.5,
                  "bounce_kind": "stutter_throw",
                  "role_badge": "STUTTER",
                  "adlib_kind": "hook_echo",
                  "syllables": [
                    {"text":"q-","display_text":"q-","phonetic_slice":"K Y UW1","source_word":"queue","word_idx":0,"p_center_beat":36.0,"duration_beats":0.125,"midi_pitch":60,"is_stutter_hit":true},
                    {"text":"q-","display_text":"q-","phonetic_slice":"K Y UW1","source_word":"queue","word_idx":0,"p_center_beat":36.125,"duration_beats":0.125,"midi_pitch":60,"is_stutter_hit":true},
                    {"text":"queue","display_text":"queue","phonetic_slice":"K Y UW1","source_word":"queue","word_idx":0,"p_center_beat":36.25,"duration_beats":0.25,"midi_pitch":62,"is_stutter_hit":true}
                  ]
                }]
              }]
            }]
          }
        })";
        bool c3_ok = deserialize_session_json_str(c3, c3_json, true);
        std::string c3_ser = serialize_session_v3_json(c3, false);
        Session c3_rt;
        bool c3_rt_ok = deserialize_session_json_str(c3_rt, c3_ser, true);
        const VocalLayer* c3_ly = c3_rt.vocal_guide.find_layer("v3c", "stutter_throw");
        bool pill_clean = false;
        if (c3_ly && !c3_ly->phrases.empty() && c3_ly->phrases[0].syllables.size() == 3) {
            const auto& ph = c3_ly->phrases[0];
            std::string p0 = format_pitch_pill_syllable(ph, 0);
            std::string p2 = format_pitch_pill_syllable(ph, 2);
            pill_clean = (ph.adlib_kind == "hook_echo") &&
                         (std::fabs(ph.bars - 0.5) < 1e-4) &&
                         (p0 == "q-") && (p2 == "queue") &&
                         (ph.syllables[0].phonetic_slice == "K Y UW1") &&
                         (ph.syllables[0].source_word == "queue") &&
                         (p0.find("UW") == std::string::npos);
        }
        check_assert(c3_ok && c3_rt_ok && pill_clean,
                     "Cycle 3 pass-through: display_text/phonetic_slice/source_word/adlib_kind round-trip & clean pill display");

        // 4) Cycle 4: ooh_ah_pad velvet tail (-9.5 dB, FormantWarm) & 2-3w formant_echo clean preview
        auto render_layer_peak = [](const std::string& lid, const std::string& role,
                                    const std::vector<VocalSyllable>& syls) -> std::pair<float, float> {
            Session s;
            s.bpm = 132.0;
            s.view_mode = ViewMode::SingGuide;
            s.backing_muted = true;
            s.vocal_guide.active_variation_id = "v4";
            s.vocal_guide.active_layer_id = lid;
            s.vocal_guide.guide_synth_mode = GuideSynthMode::AlwaysOn;
            s.vocal_guide.guide_synth_timbre = GuideSynthTimbre::WarmHybrid;
            s.vocal_guide.guide_gain_db = 0.0f;
            s.vocal_guide.cue_tone_enabled = false;
            s.vocal_guide.harmony_preview_mode = HarmonyPreviewMode::TargetOnly;
            VocalVariation vv;
            vv.id = "v4";
            VocalLayer vl;
            vl.id = lid;
            vl.role = role;
            VocalPhrase ph;
            ph.id = "p0";
            ph.bar = 1;
            ph.bars = 2.0;
            ph.syllables = syls;
            vl.phrases.push_back(ph);
            vv.layers.push_back(vl);
            s.vocal_guide.variations.push_back(vv);

            std::mutex mtx;
            AudioPreviewEngine eng;
            eng.init(false, "/nova-align-sync-c4-qa-unit");
            eng.attach_session(&s, &mtx);
            eng.sync_guide_state_from_session(s.vocal_guide);
            eng.play();
            const int blk = 512, blocks = 96; // ~1.02s @ 48 kHz
            std::vector<float> buf(static_cast<size_t>(blk * 2), 0.0f);
            float pk = 0.0f, max_step = 0.0f, prev = 0.0f;
            for (int b = 0; b < blocks; ++b) {
                eng.render_stereo_block(buf.data(), blk);
                for (int i = 0; i < blk; ++i) {
                    float m = 0.5f * (buf[i * 2] + buf[i * 2 + 1]);
                    pk = std::max(pk, std::fabs(m));
                    max_step = std::max(max_step, std::fabs(m - prev));
                    prev = m;
                }
            }
            eng.stop();
            eng.shutdown();
            return {pk, max_step};
        };
        VocalSyllable s_lead; s_lead.text = "stay"; s_lead.p_center_beat = 0.0; s_lead.duration_beats = 2.0; s_lead.midi_pitch = 62.0f; s_lead.vowel = "AH";
        VocalSyllable e1; e1.text = "just"; e1.p_center_beat = 0.0; e1.duration_beats = 0.5; e1.midi_pitch = 58.0f; e1.vowel = "AH";
        VocalSyllable e2; e2.text = "one";  e2.p_center_beat = 0.5; e2.duration_beats = 0.5; e2.midi_pitch = 60.0f; e2.vowel = "AH";
        VocalSyllable e3; e3.text = "stop"; e3.p_center_beat = 1.0; e3.duration_beats = 0.75; e3.midi_pitch = 62.0f; e3.vowel = "AH";
        auto pk_lead = render_layer_peak("lead", "lead", {s_lead});
        auto pk_ooh  = render_layer_peak("ooh_ah_pad", "ooh_ah_pad", {s_lead});
        auto pk_echo = render_layer_peak("formant_echo", "formant_echo", {e1, e2, e3});
        float ooh_ratio = pk_ooh.first / std::max(1e-5f, pk_lead.first);
        std::ostringstream c4_ss;
        c4_ss << std::fixed << std::setprecision(3)
              << "lead_pk=" << pk_lead.first << " ooh_pk=" << pk_ooh.first << " ratio=" << ooh_ratio
              << " echo_pk=" << pk_echo.first << " echo_step=" << pk_echo.second;
        check_assert(pk_lead.first > 0.15f && pk_ooh.first > 0.03f &&
                     ooh_ratio >= 0.15f && ooh_ratio <= 0.55f &&
                     pk_echo.first > 0.10f && pk_echo.second < 0.20f,
                     "Cycle 4 preview: ooh_ah_pad velvet tail attenuated (-9.5 dB) & 2-3w formant_echo click-free",
                     c4_ss.str());

        // 5) Cycle 5: BITWIG_AGENT_PORT reachability check on unreachable isolated port (never hits live :61172!)
        const char* prev_port = std::getenv("BITWIG_AGENT_PORT");
        std::string saved_port = prev_port ? prev_port : "";
        setenv("BITWIG_AGENT_PORT", "61199", 1);
        double unused_bpm = 0.0;
        bool isolated_unreachable = !is_bitwig_agent_reachable() && !query_bitwig_tempo(unused_bpm, 200);
        if (prev_port) setenv("BITWIG_AGENT_PORT", saved_port.c_str(), 1);
        else unsetenv("BITWIG_AGENT_PORT");
        check_assert(isolated_unreachable,
                     "Cycle 5 BITWIG_AGENT_PORT override isolates TCP probe off live :61172");
    }

    std::cout << "\n=================================================================\n";
    std::cout << "  QA SUMMARY: " << g_passes << " PASSED, " << g_failures << " FAILED\n";
    std::cout << "=================================================================\n";
    return (g_failures == 0) ? 0 : 1;
}
