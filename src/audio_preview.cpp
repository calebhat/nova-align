#include "audio_preview.h"
#include "dsp_engine.h"
#include "nova_align_brain.h"

#include <SDL3/SDL.h>
#include <fcntl.h>
#include <rubberband/RubberBandStretcher.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

namespace nova_align {

namespace {

static constexpr float PI_F = 3.14159265358979323846f;

void try_mlockall_once_audio() {
#if defined(__linux__)
    static std::once_flag s_once;
    std::call_once(s_once, []() {
        if (::mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
            (void)errno; // Non-fatal: ignore EPERM/ENOMEM under restricted RLIMIT_MEMLOCK.
        }
    });
#endif
}

uint64_t steady_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

struct VowelFormants {
    float f1, f2, f3;
    float q1, q2, q3;
};

// Male low-tenor vowel formant table (Hz) for realistic 3-formant Guide Synth
// Zero-allocation ASCII case-insensitive matcher (safe on real-time audio thread)
inline bool contains_ci_2(const std::string& s, char a, char b) {
    if (s.size() < 2) return false;
    for (size_t i = 0; i + 1 < s.size(); ++i) {
        char c0 = static_cast<char>(std::toupper(static_cast<unsigned char>(s[i])));
        char c1 = static_cast<char>(std::toupper(static_cast<unsigned char>(s[i + 1])));
        if (c0 == a && c1 == b) return true;
    }
    return false;
}

inline bool equals_ci_2(const std::string& s, char a, char b) {
    if (s.size() != 2) return false;
    char c0 = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
    char c1 = static_cast<char>(std::toupper(static_cast<unsigned char>(s[1])));
    return c0 == a && c1 == b;
}

int classify_vowel_id(const std::string& vowel) {
    if (vowel.empty()) return 0;
    if (contains_ci_2(vowel, 'E', 'E') || equals_ci_2(vowel, 'I', 'Y')) return 1;
    if (contains_ci_2(vowel, 'I', 'H')) return 2;
    if (contains_ci_2(vowel, 'E', 'H') || contains_ci_2(vowel, 'E', 'Y')) return 3;
    if (contains_ci_2(vowel, 'O', 'O') || equals_ci_2(vowel, 'U', 'W')) return 4;
    if (contains_ci_2(vowel, 'O', 'H') || contains_ci_2(vowel, 'O', 'W') || contains_ci_2(vowel, 'A', 'W')) return 5;
    if (contains_ci_2(vowel, 'U', 'H')) return 6;
    return 0; // AH / open default
}

VowelFormants formants_for_vowel(int id, GuideSynthTimbre timbre) {
    static const VowelFormants TABLE[7] = {
        {730.0f, 1090.0f, 2440.0f, 7.0f, 9.0f, 11.0f},  // 0: AH
        {290.0f, 2250.0f, 2950.0f, 8.0f, 10.0f, 12.0f}, // 1: EE
        {400.0f, 1920.0f, 2560.0f, 7.5f, 9.5f, 11.0f},  // 2: IH
        {530.0f, 1840.0f, 2480.0f, 7.0f, 9.0f, 11.0f},  // 3: EH/EY
        {320.0f, 870.0f,  2240.0f, 8.0f, 9.0f, 11.0f},  // 4: OO
        {500.0f, 840.0f,  2410.0f, 7.0f, 9.0f, 11.0f},  // 5: OH/AW
        {600.0f, 1170.0f, 2390.0f, 7.0f, 9.0f, 11.0f},  // 6: UH
    };
    VowelFormants vf = TABLE[std::clamp(id, 0, 6)];
    if (timbre == GuideSynthTimbre::FormantBright) {
        vf.f2 *= 1.08f;
        vf.f3 *= 1.06f;
    } else if (timbre == GuideSynthTimbre::FormantWarm || timbre == GuideSynthTimbre::WarmHybrid) {
        vf.f2 *= 0.94f;
        vf.f3 *= 0.92f;
    }
    return vf;
}

std::filesystem::path audio_calib_config_path() {
    const char* home = std::getenv("HOME");
    std::filesystem::path base = home ? (std::filesystem::path(home) / ".config" / "nova-align")
                                      : std::filesystem::path("/tmp/nova-align-config");
    return base / "audio.json";
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string json_escape_cfg(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

// Phrase-aware legato syllable lookup bridging intra-phrase gaps < 0.45 beats
// when breath_after_beats < 0.45 so Guide Synth phrases connect smoothly.
struct LegatoSyllableQuery {
    bool active = false;
    float midi = 60.0f;
    int vowel_id = 0;
    bool vibrato = false;
    bool is_phrase_start = false;
    bool is_new_word = false;
    bool is_stressed = false;
};

LegatoSyllableQuery query_layer_syllable_legato(const VocalLayer* layer, double beat) {
    LegatoSyllableQuery q;
    if (!layer) return q;
    for (const auto& ph : layer->phrases) {
        const size_t ns = ph.syllables.size();
        for (size_t si = 0; si < ns; ++si) {
            const auto& syl = ph.syllables[si];
            if (syl.midi_pitch <= 12.0f || syl.duration_beats <= 0.0) continue;
            double s0 = syl.p_center_beat;
            double s1 = syl.p_center_beat + syl.duration_beats;
            if (beat >= s0 && beat < s1) {
                q.active = true;
                q.midi = syl.midi_pitch;
                q.vowel_id = classify_vowel_id(syl.vowel);
                q.vibrato = (syl.vibrato_depth_cents > 0.5f);
                q.is_phrase_start = (si == 0);
                q.is_new_word = (si == 0) ||
                    (syl.word_idx != ph.syllables[si - 1].word_idx) ||
                    (syl.is_stutter_hit);
                q.is_stressed = (syl.stress == 1);
                return q;
            }
            // Bridge short intra-phrase gap (< 0.45 beats) when breath_after_beats < 0.45
            if (si + 1 < ns && syl.breath_after_beats < 0.45f) {
                const auto& nxt = ph.syllables[si + 1];
                if (nxt.midi_pitch > 12.0f && nxt.duration_beats > 0.0) {
                    double gap = nxt.p_center_beat - s1;
                    if (gap > 0.0 && gap < 0.45 && beat >= s1 && beat < nxt.p_center_beat) {
                        q.active = true;
                        q.midi = syl.midi_pitch;
                        q.vowel_id = classify_vowel_id(syl.vowel);
                        q.vibrato = false;
                        q.is_phrase_start = false;
                        q.is_new_word = false;
                        q.is_stressed = false;
                        return q;
                    }
                }
            }
        }
    }
    return q;
}

bool lookup_layer_syllable_at_beat(const VocalLayer* layer, double beat,
                                   float& out_midi, int& out_vowel_id, bool& out_vibrato) {
    LegatoSyllableQuery q = query_layer_syllable_legato(layer, beat);
    if (!q.active) return false;
    out_midi = q.midi;
    out_vowel_id = q.vowel_id;
    out_vibrato = q.vibrato;
    return true;
}

std::string write_app_overflow_sidecar(const std::string& uuid, const std::string& json) {
    namespace fs = std::filesystem;
    const char* home = std::getenv("HOME");
    fs::path dir = (home && home[0] != '\0')
        ? (fs::path(home) / ".local" / "state" / "nova-align")
        : fs::path("/tmp/nova-align-state");
    std::error_code ec;
    fs::create_directories(dir, ec);
    std::string tag = uuid.empty() ? "default" : uuid;
    fs::path out_path = dir / ("shm-overflow-" + tag + ".novaalign");
    fs::path tmp_path = out_path;
    tmp_path += ".tmp";
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) return "";
    ofs.write(json.data(), static_cast<std::streamsize>(json.size()));
    ofs.close();
    if (!ofs) return "";
    fs::rename(tmp_path, out_path, ec);
    return ec ? "" : out_path.string();
}

bool find_first_layer_syllable(const VocalLayer* layer, float& out_midi, double& out_beat) {
    if (!layer) return false;
    bool found = false;
    double best_b = 1e18;
    for (const auto& ph : layer->phrases) {
        for (const auto& syl : ph.syllables) {
            if (syl.midi_pitch > 12.0f && syl.duration_beats > 0.0 && syl.p_center_beat < best_b) {
                best_b = syl.p_center_beat;
                out_midi = syl.midi_pitch;
                out_beat = syl.p_center_beat;
                found = true;
            }
        }
    }
    return found;
}

float fold_root_to_chest_midi(int32_t root_pc) {
    int pc = ((root_pc % 12) + 12) % 12;
    int m = 48 + pc; // C3..B3 (48..59)
    return static_cast<float>(m);
}

bool is_bounce_layer_role(const VocalLayer* layer) {
    if (!layer) return false;
    const std::string& id = layer->id;
    const std::string& role = layer->role;
    auto has_tok = [](const std::string& s) {
        return s.find("adlib") != std::string::npos || s.find("stutter") != std::string::npos ||
               s.find("formant_echo") != std::string::npos || s.find("echo") != std::string::npos ||
               s.find("fakeout") != std::string::npos || s.find("swell") != std::string::npos ||
               s.find("vocal_answer") != std::string::npos || s.find("reverse") != std::string::npos;
    };
    return has_tok(id) || has_tok(role);
}

bool is_ooh_pad_layer_role(const VocalLayer* layer) {
    if (!layer) return false;
    const std::string& id = layer->id;
    const std::string& role = layer->role;
    auto has_tok = [](const std::string& s) {
        return s.find("ooh") != std::string::npos || s.find("velvet") != std::string::npos ||
               s.find("soaring") != std::string::npos || s.find("pad") != std::string::npos;
    };
    return has_tok(id) || has_tok(role);
}

// Lookup upcoming inter-phrase starting-pitch cue (gap >= 1.25b -> fires 1.0b before next phrase,
// or 0.5b before a Beat 4.5-4.9 pickup!)
bool find_upcoming_phrase_cue(const VocalLayer* layer, double beat_now,
                              int& out_phrase_idx, float& out_midi, double& out_start_beat) {
    if (!layer) return false;
    double prev_end = -1e9;
    for (size_t pi = 0; pi < layer->phrases.size(); ++pi) {
        const auto& ph = layer->phrases[pi];
        double ph_s = 1e18;
        double ph_e = -1e9;
        float ph_midi = 0.0f;
        bool ph_pickup = false;
        for (const auto& syl : ph.syllables) {
            if (syl.midi_pitch <= 12.0f || syl.duration_beats <= 0.0) continue;
            if (syl.p_center_beat < ph_s) {
                ph_s = syl.p_center_beat;
                ph_midi = syl.midi_pitch;
                ph_pickup = syl.is_pickup;
            }
            ph_e = std::max(ph_e, syl.p_center_beat + syl.duration_beats);
        }
        if (ph_midi <= 12.0f) continue;
        double gap = (prev_end > -1e8) ? (ph_s - prev_end) : 99.0;
        if (gap >= 1.25) {
            double bib = std::fmod(std::fmod(ph_s, 4.0) + 4.0, 4.0);
            double lead_b = (ph_pickup || bib >= 3.4) ? 0.5 : 1.0;
            double cue_b = ph_s - lead_b;
            if (beat_now >= cue_b && beat_now < cue_b + 0.08) {
                out_phrase_idx = static_cast<int>(pi);
                out_midi = ph_midi;
                out_start_beat = ph_s;
                return true;
            }
        }
        if (ph_e > prev_end) prev_end = ph_e;
    }
    return false;
}

std::vector<float> td_psola_shift_snippet(const std::vector<float>& snippet,
                                          float src_midi,
                                          float dst_midi,
                                          float formant_st,
                                          float gain_lin) {
    const int N = static_cast<int>(snippet.size());
    std::vector<float> out(static_cast<size_t>(N), 0.0f);
    if (N <= 0) return out;

    const float shift_st = dst_midi - src_midi;
    if (std::abs(shift_st) > 0.02f || std::abs(formant_st) > 0.05f) {
        auto m2hz = [](float m) { return 440.0f * std::pow(2.0f, (m - 69.0f) / 12.0f); };
        float T_src = static_cast<float>(SAMPLE_RATE) / std::clamp(m2hz(src_midi), 65.0f, 1000.0f);
        float T_dst = static_cast<float>(SAMPLE_RATE) / std::clamp(m2hz(dst_midi), 55.0f, 1200.0f);
        float fr = std::pow(2.0f, std::clamp(formant_st, -12.0f, 12.0f) / 12.0f);

        std::vector<int> marks;
        int cur = 0;
        {
            int se = std::min(N - 1, static_cast<int>(T_src));
            float bv = -1e9f;
            for (int i = 0; i <= se; ++i) {
                if (snippet[static_cast<size_t>(i)] > bv) { bv = snippet[static_cast<size_t>(i)]; cur = i; }
            }
            marks.push_back(cur);
        }
        while (cur < N - 32) {
            int lo = cur + std::max(24, static_cast<int>(T_src * 0.72f));
            int hi = std::min(N - 1, cur + static_cast<int>(T_src * 1.28f));
            if (lo >= hi) break;
            int bi = lo;
            float bv = -1e9f;
            for (int i = lo; i <= hi; ++i) {
                float dist = std::abs(static_cast<float>(i - cur) - T_src) / std::max(T_src, 1.0f);
                float sc = snippet[static_cast<size_t>(i)] * (1.0f - 0.18f * dist);
                if (sc > bv) { bv = sc; bi = i; }
            }
            cur = bi;
            marks.push_back(cur);
        }

        if (marks.size() >= 2) {
            std::vector<float> norm(static_cast<size_t>(N), 0.0f);
            int half_w = std::max(28, static_cast<int>(std::round(T_src)));
            int out_half_w = std::max(28, static_cast<int>(std::round(std::max(static_cast<float>(half_w) / fr, T_dst * 0.90f))));
            float syn_pos = static_cast<float>(marks[0]);
            size_t mi = 0;
            while (syn_pos < static_cast<float>(N - 1)) {
                while (mi + 1 < marks.size() &&
                       std::abs(static_cast<float>(marks[mi + 1]) - syn_pos) <
                       std::abs(static_cast<float>(marks[mi]) - syn_pos)) {
                    ++mi;
                }
                int ana = marks[mi];
                int syn_i = static_cast<int>(std::round(syn_pos));
                for (int k = -out_half_w; k <= out_half_w; ++k) {
                    int oi = syn_i + k;
                    if (oi < 0 || oi >= N) continue;
                    float u = static_cast<float>(k) / static_cast<float>(out_half_w);
                    float w = 0.5f * (1.0f + std::cos(PI_F * u));
                    float sf = static_cast<float>(ana) + static_cast<float>(k) * fr;
                    int s0 = static_cast<int>(std::floor(sf));
                    float frac = sf - static_cast<float>(s0);
                    float sample = (s0 >= 0 && s0 + 1 < N)
                        ? (snippet[static_cast<size_t>(s0)] * (1.0f - frac) + snippet[static_cast<size_t>(s0 + 1)] * frac)
                        : 0.0f;
                    out[static_cast<size_t>(oi)] += sample * w;
                    norm[static_cast<size_t>(oi)] += w;
                }
                syn_pos += std::max(32.0f, T_dst);
            }
            for (int i = 0; i < N; ++i) {
                out[static_cast<size_t>(i)] = (norm[static_cast<size_t>(i)] > 0.08f)
                    ? (out[static_cast<size_t>(i)] / norm[static_cast<size_t>(i)])
                    : snippet[static_cast<size_t>(i)];
            }
        } else {
            out = snippet;
        }
    } else {
        out = snippet;
    }

    const int fade_in = std::min(N / 3, 576);
    const int fade_out = std::min(N / 2, 1344);
    for (int i = 0; i < N; ++i) {
        float env = 1.0f;
        if (fade_in > 0 && i < fade_in) {
            env *= 0.5f * (1.0f - std::cos(PI_F * static_cast<float>(i) / static_cast<float>(fade_in)));
        }
        if (fade_out > 0 && i >= N - fade_out) {
            env *= 0.5f * (1.0f - std::cos(PI_F * static_cast<float>(N - 1 - i) / static_cast<float>(fade_out)));
        }
        float v = out[static_cast<size_t>(i)] * gain_lin * env;
        out[static_cast<size_t>(i)] = std::isfinite(v) ? std::tanh(v * 0.9f) * 0.92f : 0.0f;
    }
    return out;
}

bool take_has_active_edits_impl(const Take& tk) {
    if (tk.solo || tk.is_harmony_clone || tk.harmony_mode != HARM_UNISON) return true;
    if (!tk.is_guide && tk.align_enabled && !tk.dtw_map_src.empty()) return true;
    if (tk.breath_gain_db < -6.05f || (!tk.is_guide && tk.sibilant_duck_db < -6.05f)) return true;
    for (const auto& br : tk.breaths) {
        if (std::fabs(br.gain_db) > 0.05f) return true;
    }
    if (tk.pitch_correct_pct > 0.5f || tk.pitch_drift_pct > 0.5f) return true;
    if (std::fabs(tk.vibrato_scale_pct - 100.0f) > 0.5f || tk.vib_add_depth_c > 0.5f) return true;
    if (std::fabs(tk.formant_shift_st) > 0.05f || std::fabs(tk.micro_detune_cents) > 0.5f) return true;
    if (tk.phase_lock_enabled || tk.polarity_inverted || tk.match_guide_pitch) return true;
    if (!tk.warp_pins.empty()) return true;
    for (const auto& b : tk.blobs) {
        if (std::fabs(b.pitch_offset_st) > 0.01f || b.pitch_snap_pct > 0.5f ||
            b.drift_smooth_pct > 0.5f || std::fabs(b.vibrato_scale_pct - 100.0f) > 0.5f ||
            b.vib_add_depth_c > 0.5f || std::fabs(b.formant_shift_st) > 0.05f ||
            std::fabs(b.gain_db) > 0.05f || std::fabs(b.time_start_offset_ms) > 0.5f ||
            std::fabs(b.time_end_offset_ms) > 0.5f) {
            return true;
        }
    }
    for (const auto& ch : tk.chords) {
        if (std::fabs(ch.pitch_shift_st) > 0.01f || std::fabs(ch.gain_db) > 0.05f) return true;
        for (const auto& cn : ch.notes) {
            if (cn.muted || std::fabs(cn.pitch_offset_st) > 0.01f || std::fabs(cn.gain_db) > 0.05f) return true;
        }
    }
    return false;
}

bool session_meta_differs_from_snap(const Session& s, const AudioPlaybackSnapshot& sn) {
    const double eff_bpm = (s.bpm > 20.0) ? s.bpm : 128.0;
    if (s.view_mode != sn.view_mode ||
        s.bypass_processed != sn.bypass_processed ||
        s.comp_enabled != sn.comp_enabled ||
        s.comp_solo != sn.comp_solo ||
        s.backing_muted != sn.backing_muted ||
        std::fabs(s.backing_gain_db - sn.backing_gain_db) > 1e-4f ||
        std::fabs(s.backing_start_beat - sn.backing_start_beat) > 1e-6 ||
        std::max(1, s.time_sig_num) != sn.time_sig_num ||
        s.key_root_pc != sn.key_root_pc ||
        s.scale_kind != sn.scale_kind ||
        std::fabs(eff_bpm - sn.bpm) > 1e-4 ||
        std::fabs(s.timeline_start_beat - sn.timeline_start_beat) > 1e-6) {
        return true;
    }
    const size_t mc_sz = sn.master_comp_audio ? sn.master_comp_audio->size() : 0u;
    const size_t ba_sz = sn.backing_audio ? sn.backing_audio->size() : 0u;
    const size_t bl_sz = sn.backing_l ? sn.backing_l->size() : 0u;
    const size_t br_sz = sn.backing_r ? sn.backing_r->size() : 0u;
    if (s.master_comp_audio.size() != mc_sz ||
        s.backing_audio.size() != ba_sz ||
        s.backing_l.size() != bl_sz ||
        s.backing_r.size() != br_sz) {
        return true;
    }
    if (s.takes.size() != sn.takes.size()) return true;
    for (size_t i = 0; i < s.takes.size(); ++i) {
        const Take& t = s.takes[i];
        const AudioPlaybackTakeSnap& st = sn.takes[i];
        if (t.id != st.id ||
            t.muted != st.muted ||
            t.solo != st.solo ||
            t.is_guide != st.is_guide ||
            t.is_harmony_clone != st.is_harmony_clone ||
            t.align_enabled != st.align_enabled ||
            std::fabs(t.gain_db - st.gain_db) > 1e-4f ||
            std::fabs(t.pan - st.pan) > 1e-4f ||
            t.clip_start_sample != st.clip_start_sample ||
            t.clip_end_sample != st.clip_end_sample ||
            take_has_active_edits_impl(t) != st.has_active_edits) {
            return true;
        }
        const size_t raw_sz = st.raw ? st.raw->size() : 0u;
        const size_t ren_sz = st.rendered ? st.rendered->size() : 0u;
        if (t.raw_audio.size() != raw_sz || t.rendered_audio.size() != ren_sz) return true;
        if (t.raw_audio_snap && t.raw_audio_snap.get() != st.raw.get()) return true;
        if (t.rendered_audio_snap && t.rendered_audio_snap.get() != st.rendered.get()) return true;
    }
    return false;
}

inline void mix_snapshot_post_tracking_sample(const AudioPlaybackSnapshot& snap,
                                              int64_t pos,
                                              bool use_comp_solo,
                                              float ens_scale,
                                              float& sum_l,
                                              float& sum_r) {
    if (pos < 0) return;
    if (use_comp_solo && snap.master_comp_audio &&
        pos < static_cast<int64_t>(snap.master_comp_audio->size())) {
        const float cs = (*snap.master_comp_audio)[static_cast<size_t>(pos)];
        sum_l += cs * 0.7071f;
        sum_r += cs * 0.7071f;
        return;
    }
    for (const auto& t : snap.takes) {
        if (t.muted) continue;
        if (snap.any_solo && !t.solo) continue;
        const auto& buf_ptr = (snap.bypass_processed || !t.rendered || t.rendered->empty())
            ? t.raw : t.rendered;
        if (!buf_ptr || buf_ptr->empty()) continue;
        const int64_t buf_len = static_cast<int64_t>(buf_ptr->size());
        const int64_t eff_start = std::max<int64_t>(0, t.clip_start_sample);
        const int64_t eff_end = (t.clip_end_sample > 0)
            ? std::min<int64_t>(t.clip_end_sample, buf_len) : buf_len;
        if (pos < eff_start || pos >= eff_end) continue;

        const float g = std::pow(10.0f, t.gain_db / 20.0f) * ens_scale;
        const float p = std::clamp(t.pan, -1.0f, 1.0f);
        const float angle = (p + 1.0f) * 0.25f * PI_F;
        const float s = (*buf_ptr)[static_cast<size_t>(pos)] * g;
        sum_l += s * std::cos(angle);
        sum_r += s * std::sin(angle);
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Pre-Phrase Starting-Pitch Cue Voice (soft warm bell, zero scoop)
// ---------------------------------------------------------------------------
void AudioPreviewEngine::CueToneVoice::reset() {
    phase = 0.0;
    samples_left = 0;
    total_samples = 0;
    has_next = false;
    next_delay_samples = 0;
}

void AudioPreviewEngine::CueToneVoice::trigger(float midi, float gain_lin, int dur_samples) {
    freq_hz = 440.0f * std::pow(2.0f, (midi - 69.0f) / 12.0f);
    gain = gain_lin;
    total_samples = std::max(1024, dur_samples);
    samples_left = total_samples;
    attack_samples = 384; // 8 ms @ 48 kHz
    phase = 0.0;
    has_next = false;
}

void AudioPreviewEngine::CueToneVoice::trigger_interval(float lead_midi, float target_midi,
                                                        float gain_lin, int note_samples, int gap_samples) {
    trigger(lead_midi, gain_lin * 0.85f, note_samples);
    has_next = true;
    next_delay_samples = std::max(1200, gap_samples);
    next_freq_hz = 440.0f * std::pow(2.0f, (target_midi - 69.0f) / 12.0f);
    next_gain = gain_lin;
    next_dur_samples = std::max(1024, note_samples);
}

float AudioPreviewEngine::CueToneVoice::tick(float sr) {
    if (has_next) {
        --next_delay_samples;
        if (next_delay_samples <= 0) {
            freq_hz = next_freq_hz;
            gain = next_gain;
            total_samples = next_dur_samples;
            samples_left = next_dur_samples;
            attack_samples = 384;
            phase = 0.0;
            has_next = false;
        }
    }
    if (samples_left <= 0) return 0.0f;
    int elapsed = total_samples - samples_left;
    --samples_left;
    float t = static_cast<float>(elapsed) / sr;
    float atk = std::min(1.0f, static_cast<float>(elapsed) / static_cast<float>(std::max(1, attack_samples)));
    float dec = std::exp(-t / 0.320f);
    float tail = (samples_left < 240) ? (static_cast<float>(samples_left) / 240.0f) : 1.0f;
    phase += static_cast<double>(freq_hz) / static_cast<double>(sr);
    if (phase >= 1.0) phase -= std::floor(phase);
    double w = 2.0 * static_cast<double>(PI_F) * phase;
    float tone = static_cast<float>(0.78 * std::sin(w) + 0.18 * std::exp(-t / 0.090f) * std::sin(2.0 * w) +
                                    0.04 * std::exp(-t / 0.035f) * std::sin(3.0 * w));
    return tone * atk * dec * tail * gain * 0.52f;
}

// ---------------------------------------------------------------------------
// 3-Formant Vocal Guide Synth Voice (zero-alloc biquads)
// ---------------------------------------------------------------------------
void AudioPreviewEngine::FormantBiquad::set_bandpass(float freq_hz, float q, float sr) {
    float f = std::clamp(freq_hz, 80.0f, sr * 0.42f);
    float w0 = 2.0f * PI_F * f / sr;
    float cs = std::cos(w0);
    float sn = std::sin(w0);
    float alpha = sn / (2.0f * std::max(0.5f, q));
    float a0 = 1.0f + alpha;
    b0 = alpha / a0;
    b1 = 0.0f;
    b2 = -alpha / a0;
    a1 = (-2.0f * cs) / a0;
    a2 = (1.0f - alpha) / a0;
}

float AudioPreviewEngine::FormantBiquad::process(float x) {
    float y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    return y;
}

void AudioPreviewEngine::GuideSynthVoice::reset() {
    phase = 0.0;
    vib_phase = 0.0;
    env = 0.0f;
    duck_gain = 1.0f;
    smooth_midi = 60.0f;
    last_target_midi_ = 60.0f;
    note_age_sec = 0.0f;
    last_vowel_id = -1;
    target_f1_ = cur_f1_ = 730.0f;
    target_f2_ = cur_f2_ = 1090.0f;
    target_f3_ = cur_f3_ = 2440.0f;
    biquad_update_ctr_ = 0;
    reartic_dip_rem_ = 0;
    prev_active_ = false;
    f1.reset();
    f2.reset();
    f3.reset();
}

float AudioPreviewEngine::GuideSynthVoice::tick(bool active, float target_midi, int vowel_id, bool vibrato_on,
                                                GuideSynthTimbre timbre, float duck_target, float sr,
                                                bool is_phrase_start, bool is_new_word, bool is_stressed) {
    // Smooth per-voice gain target (hysteresis is applied upstream in AudioPreviewEngine!)
    float duck_coeff = (duck_target < duck_gain) ? (1.0f / (0.030f * sr)) : (1.0f / (0.360f * sr));
    duck_gain += (duck_target - duck_gain) * duck_coeff;

    float env_target = active ? 1.0f : 0.0f;
    float env_coeff = active ? (1.0f / (0.012f * sr)) : (1.0f / (0.032f * sr));
    env += (env_target - env) * env_coeff;
    if (env < 1e-5f) {
        note_age_sec = 0.0f;
        prev_active_ = false;
        reartic_dip_rem_ = 0;
        return 0.0f;
    }

    const bool note_changed = active && (!prev_active_ || is_phrase_start || is_new_word ||
                                         std::fabs(target_midi - last_target_midi_) >= 0.1f);
    if (active) {
        if (env < 0.05f) {
            // Zero-scoop dead-center snap ONLY when entering from silence
            smooth_midi = target_midi;
            note_age_sec = 0.0f;
        } else {
            // True 35 ms legato portamento between connected notes!
            smooth_midi += (target_midi - smooth_midi) * (1.0f / (0.035f * sr));
        }
        if (note_changed) {
            // Gentle 22 ms -2.5 dB re-articulation dip on repeated same-pitch syllables
            if (is_new_word && env >= 0.05f && std::fabs(target_midi - last_target_midi_) < 0.1f) {
                reartic_dip_rem_ = static_cast<int>(0.022f * sr);
            }
            if (is_phrase_start || is_new_word) {
                note_age_sec = 0.0f;
            }
            last_target_midi_ = target_midi;
        }
        note_age_sec += 1.0f / sr;
    }
    prev_active_ = active;

    if (vowel_id != last_vowel_id && timbre != GuideSynthTimbre::SoftBell) {
        VowelFormants vf = formants_for_vowel(vowel_id, timbre);
        target_f1_ = vf.f1;
        target_f2_ = vf.f2;
        target_f3_ = vf.f3;
        if (last_vowel_id < 0 || env < 0.05f) {
            cur_f1_ = target_f1_;
            cur_f2_ = target_f2_;
            cur_f3_ = target_f3_;
            biquad_update_ctr_ = 0;
        }
        last_vowel_id = vowel_id;
    }
    // Smooth 40 ms formant slew, updating biquads every 16 samples with softer Q={4.8,6.2,7.5}
    if (timbre != GuideSynthTimbre::SoftBell) {
        const float f_slew = 1.0f / (0.040f * sr);
        cur_f1_ += (target_f1_ - cur_f1_) * f_slew;
        cur_f2_ += (target_f2_ - cur_f2_) * f_slew;
        cur_f3_ += (target_f3_ - cur_f3_) * f_slew;
        if ((biquad_update_ctr_ & 15) == 0) {
            f1.set_bandpass(cur_f1_, 4.8f, sr);
            f2.set_bandpass(cur_f2_, 6.2f, sr);
            f3.set_bandpass(cur_f3_, 7.5f, sr);
        }
        ++biquad_update_ctr_;
    }

    // Brief 22 ms -2.5 dB dip envelope for repeated same-pitch syllable separation
    float reartic_gain = 1.0f;
    if (reartic_dip_rem_ > 0) {
        const int dip_total = std::max(1, static_cast<int>(0.022f * sr));
        float u = static_cast<float>(dip_total - reartic_dip_rem_) / static_cast<float>(dip_total);
        float dip_depth = 0.2501f; // 1.0 - 10^(-2.5/20) ~= 0.25
        reartic_gain = 1.0f - dip_depth * std::sin(PI_F * u);
        --reartic_dip_rem_;
    }

    // Subtle 5.2 Hz vibrato blooming after 180 ms when vibrato_target is enabled
    float vib_cents = 0.0f;
    if (vibrato_on && note_age_sec > 0.18f) {
        float bloom = std::clamp((note_age_sec - 0.18f) / 0.16f, 0.0f, 1.0f);
        vib_phase += 2.0 * static_cast<double>(PI_F) * 5.2 / static_cast<double>(sr);
        if (vib_phase > 2.0 * PI_F) vib_phase -= 2.0 * PI_F;
        vib_cents = 12.0f * bloom * static_cast<float>(std::sin(vib_phase));
    }

    float hz = 440.0f * std::pow(2.0f, (smooth_midi + vib_cents * 0.01f - 69.0f) / 12.0f);
    phase += static_cast<double>(hz) / static_cast<double>(sr);
    if (phase >= 1.0) phase -= std::floor(phase);

    float sig = 0.0f;
    if (timbre == GuideSynthTimbre::SoftBell) {
        // Warm Rhodes / soft bell pitch guide (calibrated ~-6 dBFS @ 0 dB gain)
        double w = 2.0 * static_cast<double>(PI_F) * phase;
        float bell_decay = std::exp(-note_age_sec * 2.2f);
        float raw = static_cast<float>(0.68 * std::sin(w) + 0.24 * bell_decay * std::sin(2.0 * w) +
                                       0.08 * bell_decay * std::sin(3.0 * w));
        sig = raw * 0.56f;
    } else if (timbre == GuideSynthTimbre::WarmHybrid || timbre == GuideSynthTimbre::SungVocal) {
        // WarmHybrid fallback: strong f0 anchor + soft smooth vowel body + phrase-start-only bell ping!
        double w = 2.0 * static_cast<double>(PI_F) * phase;
        float fund = static_cast<float>(std::sin(w));
        float h2 = static_cast<float>(std::sin(2.0 * w));
        float glottal = static_cast<float>(
            0.72 * fund +
            0.34 * h2 +
            0.22 * std::sin(3.0 * w) +
            0.14 * std::sin(4.0 * w) +
            0.09 * std::sin(5.0 * w) +
            0.05 * std::sin(6.0 * w));
        float y1 = f1.process(glottal);
        float y2 = f2.process(glottal);
        float y3 = f3.process(glottal);
        float body = (y1 * 1.45f + y2 * 0.85f + y3 * 0.30f + 0.72f * fund) * 0.82f;
        // Rhodes bell ping ONLY on is_phrase_start (0.30), gentle 0.10 on stressed new words, 0 on continuations!
        float bell_amp = is_phrase_start ? 0.30f : ((is_new_word && is_stressed) ? 0.10f : 0.0f);
        float bell = 0.0f;
        if (bell_amp > 0.0f) {
            float bell_atk = std::min(1.0f, note_age_sec / 0.0015f);
            float bell_env = bell_atk * std::exp(-note_age_sec / 0.028f);
            bell = bell_env * (0.75f * fund + 0.25f * h2) * bell_amp;
        }
        float warmth = (smooth_midi < 58.0f) ? 1.12f : 1.0f;
        sig = std::tanh((body * warmth + bell) * 0.92f) * 0.78f;
    } else {
        double w = 2.0 * static_cast<double>(PI_F) * phase;
        float fund = static_cast<float>(std::sin(w));
        float glottal = static_cast<float>(
            0.55 * fund +
            0.38 * std::sin(2.0 * w) +
            0.28 * std::sin(3.0 * w) +
            0.20 * std::sin(4.0 * w) +
            0.14 * std::sin(5.0 * w) +
            0.10 * std::sin(6.0 * w) +
            0.07 * std::sin(7.0 * w) +
            0.05 * std::sin(8.0 * w));
        float y1 = f1.process(glottal);
        float y2 = f2.process(glottal);
        float y3 = f3.process(glottal);
        float bright = (timbre == GuideSynthTimbre::FormantBright) ? 0.78f : 0.52f;
        float raw = (y1 * 2.15f + y2 * (1.85f * bright + 0.72f) + y3 * (0.95f * bright) + 0.24f * fund) * 1.05f;
        sig = std::tanh(raw * 0.85f) * 0.58f;
    }

    return sig * env * duck_gain * reartic_gain;
}

// ---------------------------------------------------------------------------
// AudioPreviewEngine Lifecycle & Calibration Persistence
// ---------------------------------------------------------------------------
AudioPreviewEngine::AudioPreviewEngine()
    : loader_stop_(std::make_shared<std::atomic<bool>>(false)) {
    capture_min_seconds_ = 0.75;
    load_audio_calibration();
}

AudioPreviewEngine::~AudioPreviewEngine() {
    shutdown();
}

std::vector<std::string> AudioPreviewEngine::list_playback_devices() const {
    std::vector<std::string> names;
    int count = 0;
    SDL_AudioDeviceID* devs = SDL_GetAudioPlaybackDevices(&count);
    if (!devs || count <= 0) {
        if (devs) SDL_free(devs);
        return names;
    }
    names.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        const char* nm = SDL_GetAudioDeviceName(devs[i]);
        if (nm && nm[0] != '\0') {
            names.emplace_back(nm);
        }
    }
    SDL_free(devs);
    return names;
}

std::string AudioPreviewEngine::resolve_playback_device_name(const std::string& preferred_name,
                                                           uint32_t* out_device_id) const {
    SDL_AudioDeviceID chosen_id = SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK;
    std::string chosen_name = "Default";

    int count = 0;
    SDL_AudioDeviceID* devs = SDL_GetAudioPlaybackDevices(&count);
    if (devs && count > 0) {
        std::string pref_low = to_lower_ascii(preferred_name);
        bool want_explicit = (!pref_low.empty() && pref_low != "default");

        if (want_explicit) {
            // 1. Exact case-insensitive match
            for (int i = 0; i < count; ++i) {
                const char* nm = SDL_GetAudioDeviceName(devs[i]);
                if (!nm) continue;
                if (to_lower_ascii(nm) == pref_low) {
                    chosen_id = devs[i];
                    chosen_name = nm;
                    break;
                }
            }
            // 2. Substring match
            if (chosen_id == SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK) {
                for (int i = 0; i < count; ++i) {
                    const char* nm = SDL_GetAudioDeviceName(devs[i]);
                    if (!nm) continue;
                    if (to_lower_ascii(nm).find(pref_low) != std::string::npos) {
                        chosen_id = devs[i];
                        chosen_name = nm;
                        break;
                    }
                }
            }
        }

        // 3. Auto-prefer Behringer UMC404HD / U192k interface when no explicit match was requested/found
        if (chosen_id == SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK) {
            for (int i = 0; i < count; ++i) {
                const char* nm = SDL_GetAudioDeviceName(devs[i]);
                if (!nm) continue;
                std::string low = to_lower_ascii(nm);
                if (low.find("umc404hd") != std::string::npos ||
                    low.find("u192k") != std::string::npos ||
                    low.find("behringer") != std::string::npos) {
                    chosen_id = devs[i];
                    chosen_name = nm;
                    break;
                }
            }
        }
        SDL_free(devs);
    } else if (devs) {
        SDL_free(devs);
    }

    if (out_device_id) *out_device_id = static_cast<uint32_t>(chosen_id);
    return chosen_name;
}

bool AudioPreviewEngine::open_playback_stream_for_name_locked(const std::string& preferred_name) {
    SDL_AudioSpec spec{};
    spec.format = SDL_AUDIO_F32;
    spec.channels = 2;
    spec.freq = SAMPLE_RATE;

    uint32_t raw_id = static_cast<uint32_t>(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK);
    std::string chosen_name = resolve_playback_device_name(preferred_name, &raw_id);
    SDL_AudioDeviceID chosen_id = static_cast<SDL_AudioDeviceID>(raw_id);

    SDL_AudioStream* new_stream = SDL_OpenAudioDeviceStream(chosen_id, &spec, sdl_audio_cb, this);
    if (!new_stream && chosen_id != SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK) {
        chosen_id = SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK;
        chosen_name = "Default";
        new_stream = SDL_OpenAudioDeviceStream(chosen_id, &spec, sdl_audio_cb, this);
    }
    if (!new_stream) {
        return false;
    }

    if (stream_) {
        SDL_DestroyAudioStream(stream_);
        stream_ = nullptr;
    }
    stream_ = new_stream;
    last_audio_active_ns_.store(steady_ns(), std::memory_order_release);
    stream_paused_.store(false, std::memory_order_release);
    SDL_ResumeAudioStreamDevice(stream_);
    {
        std::lock_guard<std::mutex> dlk(device_mutex_);
        active_output_device_ = chosen_name;
    }
    return true;
}

bool AudioPreviewEngine::open_playback_stream_for_name(const std::string& preferred_name) {
    std::lock_guard<std::mutex> stream_lk(stream_mutex_);
    return open_playback_stream_for_name_locked(preferred_name);
}

bool AudioPreviewEngine::wants_audio_stream() const {
    if (playing_.load(std::memory_order_acquire)) return true;
    if (bw_playing()) return true;
    if (replay_active_.load(std::memory_order_acquire)) return true;
    if (preview_active_atomic_.load(std::memory_order_acquire)) return true;
    if (count_in_active_.load(std::memory_order_acquire)) return true;
    if (count_in_pending_beats_.load(std::memory_order_acquire) > 0) return true;
    if (capturing_now_.load(std::memory_order_acquire)) return true;
    if (calib_state_.load(std::memory_order_acquire) == static_cast<uint8_t>(CalibrationState::Running)) return true;
    if (stop_fade_active_.load(std::memory_order_acquire)) return true;
    if (shm_ && shm_->app_streaming_to_clap.load(std::memory_order_acquire) != 0u) return true;
    return false;
}

void AudioPreviewEngine::ensure_stream_active() {
    if (!audio_device_enabled_) return;
    last_audio_active_ns_.store(steady_ns(), std::memory_order_release);
    std::string pref;
    {
        std::lock_guard<std::mutex> dlk(device_mutex_);
        pref = preferred_output_device_;
    }
    std::lock_guard<std::mutex> stream_lk(stream_mutex_);
    if (!stream_) {
        open_playback_stream_for_name_locked(pref);
    } else if (stream_paused_.exchange(false, std::memory_order_acq_rel)) {
        SDL_ResumeAudioStreamDevice(stream_);
    }
}

void AudioPreviewEngine::update_stream_power_state() {
    if (!audio_device_enabled_) return;
    if (wants_audio_stream()) {
        ensure_stream_active();
        return;
    }
    const uint64_t now = steady_ns();
    const uint64_t last = last_audio_active_ns_.load(std::memory_order_acquire);
    const uint64_t idle_ms = (last > 0u && now >= last) ? ((now - last) / 1'000'000ULL) : 999999ULL;
    if (idle_ms < 350ULL) return;

    std::lock_guard<std::mutex> stream_lk(stream_mutex_);
    if (!stream_) return;
    if (idle_ms >= 1500ULL) {
        SDL_DestroyAudioStream(stream_);
        stream_ = nullptr;
        stream_paused_.store(true, std::memory_order_release);
        sdl_queued_before_frames_.store(0, std::memory_order_relaxed);
        sdl_queued_after_frames_.store(0, std::memory_order_relaxed);
        sdl_last_cb_ns_.store(0u, std::memory_order_release);
    } else if (!stream_paused_.exchange(true, std::memory_order_acq_rel)) {
        SDL_PauseAudioStreamDevice(stream_);
        sdl_queued_before_frames_.store(0, std::memory_order_relaxed);
        sdl_queued_after_frames_.store(0, std::memory_order_relaxed);
        sdl_last_cb_ns_.store(0u, std::memory_order_release);
    }
}

bool AudioPreviewEngine::is_stream_open() const {
    std::lock_guard<std::mutex> stream_lk(stream_mutex_);
    return stream_ != nullptr;
}

bool AudioPreviewEngine::select_playback_device(const std::string& name) {
    std::string normalized = (to_lower_ascii(name) == "default") ? "" : name;
    {
        std::lock_guard<std::mutex> dlk(device_mutex_);
        preferred_output_device_ = normalized;
    }
    if (session_ && sess_mutex_) {
        std::unique_lock<std::mutex> slk(*sess_mutex_, std::try_to_lock);
        if (slk.owns_lock()) {
            session_->preferred_output_device = normalized;
        }
    }
    save_audio_calibration();
    bool has_stream = false;
    {
        std::lock_guard<std::mutex> stream_lk(stream_mutex_);
        has_stream = (stream_ != nullptr);
    }
    if (!audio_device_enabled_ && !has_stream) {
        std::lock_guard<std::mutex> dlk(device_mutex_);
        active_output_device_ = normalized.empty() ? "Default" : normalized;
        return true;
    }
    if (audio_device_enabled_ && !has_stream) {
        uint32_t raw_id = 0;
        std::string resolved = resolve_playback_device_name(normalized, &raw_id);
        std::lock_guard<std::mutex> dlk(device_mutex_);
        active_output_device_ = resolved;
        return true;
    }
    return open_playback_stream_for_name(normalized);
}

std::string AudioPreviewEngine::active_playback_device() const {
    std::lock_guard<std::mutex> dlk(device_mutex_);
    return active_output_device_;
}

std::string AudioPreviewEngine::preferred_playback_device() const {
    std::lock_guard<std::mutex> dlk(device_mutex_);
    return preferred_output_device_;
}

bool AudioPreviewEngine::init(bool open_audio_device, const std::string& shm_name) {
    if (!shm_name.empty()) {
        shm_name_ = (shm_name[0] == '/') ? shm_name : ("/" + shm_name);
    } else if (const char* env_shm = std::getenv("NOVA_ALIGN_SHM_NAME");
               env_shm && env_shm[0] == '/' && env_shm[1] != '\0' &&
               std::strlen(env_shm) < sizeof(AlignSharedSync::shm_name)) {
        shm_name_ = env_shm;
    } else {
        shm_name_ = ALIGN_SHM_NAME;
    }

    shm_fd_ = shm_open(shm_name_.c_str(), O_CREAT | O_RDWR, 0666);
    if (shm_fd_ >= 0) {
        (void)::fcntl(shm_fd_, F_SETFD, FD_CLOEXEC);
        if (ftruncate(shm_fd_, sizeof(AlignSharedSync)) == 0) {
            void* p = mmap(nullptr, sizeof(AlignSharedSync), PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd_, 0);
            if (p != MAP_FAILED) {
                shm_ = static_cast<AlignSharedSync*>(p);
                if (shm_->magic != ALIGN_SHM_MAGIC || shm_->version != ALIGN_SHM_VERSION) {
                    std::memset(static_cast<void*>(shm_), 0, sizeof(AlignSharedSync));
                    shm_->magic = ALIGN_SHM_MAGIC;
                    shm_->version = ALIGN_SHM_VERSION;
                }
                std::snprintf(shm_->shm_name, sizeof(shm_->shm_name), "%s", shm_name_.c_str());
                shm_->app_connected.store(1u, std::memory_order_release);
                shm_->app_pid.store(static_cast<uint32_t>(getpid()), std::memory_order_release);
                shm_->app_heartbeat_ns.store(steady_ns(), std::memory_order_release);
                // Sync initial in_ring_read to current write head so we don't ingest stale audio
                shm_->in_ring_read.store(shm_->in_ring_write.load(std::memory_order_acquire), std::memory_order_release);
            }
        }
    }

    audio_device_enabled_ = open_audio_device;
    stream_paused_.store(true, std::memory_order_release);
    last_audio_active_ns_.store(0u, std::memory_order_release);
    if (!open_audio_device) return true;

    try_mlockall_once_audio();

    // Lazy PipeWire/SDL stream creation: resolve preferred output device name without
    // keeping an idle 1024-frame PipeWire stream running until playback/audition starts!
    std::string pref;
    {
        std::lock_guard<std::mutex> dlk(device_mutex_);
        pref = preferred_output_device_;
    }
    uint32_t raw_id = 0;
    std::string resolved = resolve_playback_device_name(pref, &raw_id);
    {
        std::lock_guard<std::mutex> dlk(device_mutex_);
        active_output_device_ = resolved;
    }
    return true;
}

void AudioPreviewEngine::shutdown() {
    if (loader_stop_) loader_stop_->store(true, std::memory_order_release);
    clap_feeder_stop_.store(true, std::memory_order_release);
    if (clap_feeder_thread_.joinable()) {
        clap_feeder_thread_.join();
    }
    {
        std::lock_guard<std::mutex> stream_lk(stream_mutex_);
        if (stream_) {
            SDL_DestroyAudioStream(stream_);
            stream_ = nullptr;
        }
        stream_paused_.store(true, std::memory_order_release);
    }
    if (shm_) {
        shm_->app_connected.store(0u, std::memory_order_release);
        shm_->app_pid.store(0u, std::memory_order_release);
        shm_->open_window_request.store(0u, std::memory_order_release);
        shm_->app_streaming_to_clap.store(0u, std::memory_order_release);
        shm_->sing_guide_active.store(0u, std::memory_order_release);
        shm_->capture_armed.store(0u, std::memory_order_release);
        munmap(shm_, sizeof(AlignSharedSync));
        shm_ = nullptr;
    }
    if (shm_fd_ >= 0) {
        close(shm_fd_);
        shm_fd_ = -1;
    }
}

void AudioPreviewEngine::publish_playback_snapshot(const Session& session) {
    auto snap = std::make_shared<AudioPlaybackSnapshot>();
    snap->view_mode = session.view_mode;
    snap->bypass_processed = session.bypass_processed;
    snap->bpm = (session.bpm > 20.0) ? session.bpm : 128.0;
    snap->timeline_start_beat = session.timeline_start_beat;
    snap->time_sig_num = std::max(1, session.time_sig_num);
    snap->key_root_pc = session.key_root_pc;
    snap->scale_kind = session.scale_kind;
    snap->comp_enabled = session.comp_enabled;
    snap->comp_solo = session.comp_solo;
    if (!session.master_comp_audio.empty()) {
        snap->master_comp_audio = std::make_shared<const std::vector<float>>(session.master_comp_audio);
    }
    snap->backing_muted = session.backing_muted;
    snap->backing_gain_db = session.backing_gain_db;
    snap->backing_start_beat = session.backing_start_beat;
    if (!session.backing_audio.empty()) {
        snap->backing_audio = std::make_shared<const std::vector<float>>(session.backing_audio);
    }
    if (!session.backing_l.empty()) {
        snap->backing_l = std::make_shared<const std::vector<float>>(session.backing_l);
    }
    if (!session.backing_r.empty()) {
        snap->backing_r = std::make_shared<const std::vector<float>>(session.backing_r);
    }

    bool any_solo = false;
    int unmuted_count = 0;
    bool any_edited_unmuted = false;
    size_t max_len = 0u;
    snap->takes.reserve(session.takes.size());
    for (const auto& t : session.takes) {
        AudioPlaybackTakeSnap ts;
        ts.id = t.id;
        ts.muted = t.muted;
        ts.solo = t.solo;
        ts.is_guide = t.is_guide;
        ts.is_harmony_clone = t.is_harmony_clone;
        ts.align_enabled = t.align_enabled;
        ts.gain_db = t.gain_db;
        ts.pan = t.pan;
        ts.has_active_edits = take_has_active_edits_impl(t);
        if (t.raw_audio_snap && t.raw_audio_snap->size() == t.raw_audio.size()) {
            ts.raw = t.raw_audio_snap;
        } else if (!t.raw_audio.empty()) {
            ts.raw = std::make_shared<const std::vector<float>>(t.raw_audio);
        }
        if (t.rendered_audio_snap && t.rendered_audio_snap->size() == t.rendered_audio.size()) {
            ts.rendered = t.rendered_audio_snap;
        } else if (!t.rendered_audio.empty()) {
            ts.rendered = std::make_shared<const std::vector<float>>(t.rendered_audio);
        }
        ts.clip_start_sample = t.clip_start_sample;
        ts.clip_end_sample = t.clip_end_sample;

        if (t.solo) any_solo = true;
        if (!t.muted) {
            ++unmuted_count;
            if (ts.rendered && !ts.rendered->empty() && ts.has_active_edits) {
                any_edited_unmuted = true;
            }
        }
        const size_t len = (snap->bypass_processed || !ts.rendered || ts.rendered->empty())
            ? (ts.raw ? ts.raw->size() : 0u)
            : ts.rendered->size();
        max_len = std::max(max_len, len);
        snap->takes.push_back(std::move(ts));
    }

    const size_t bg_frames = (snap->backing_l && !snap->backing_l->empty())
        ? std::min(snap->backing_l->size(), snap->backing_r ? snap->backing_r->size() : 0u)
        : (snap->backing_audio ? snap->backing_audio->size() : 0u);
    if (max_len == 0u && bg_frames > 0u) {
        max_len = bg_frames;
    }

    const bool comp_ready = snap->comp_enabled && snap->master_comp_audio && !snap->master_comp_audio->empty();
    const bool has_proc = !snap->bypass_processed && (comp_ready || any_edited_unmuted);
    const bool is_multi_mode = (snap->view_mode == ViewMode::AlignLanes || snap->view_mode == ViewMode::SwipeComp);
    snap->any_solo = any_solo;
    snap->unmuted_count = unmuted_count;
    snap->has_audition_replacement = (snap->view_mode != ViewMode::SingGuide) &&
        (any_solo || has_proc || (is_multi_mode && unmuted_count > 1));
    snap->max_len = max_len;

    const uint64_t gen = session_audio_gen_.load(std::memory_order_acquire);
    snap->generation = gen;
    cached_bpm_.store(snap->bpm, std::memory_order_relaxed);
    cached_timeline_start_beat_.store(snap->timeline_start_beat, std::memory_order_relaxed);
    playback_snap_.store(snap, std::memory_order_release);
    snapshot_published_gen_.store(gen, std::memory_order_release);
}

void AudioPreviewEngine::attach_session(Session* sess, std::mutex* sess_mutex) {
    session_ = sess;
    sess_mutex_ = sess_mutex;
    if (sess) {
        cached_bpm_.store(sess->bpm > 20.0 ? sess->bpm : 128.0, std::memory_order_relaxed);
        cached_timeline_start_beat_.store(sess->timeline_start_beat, std::memory_order_relaxed);
        capture_mode_.store(static_cast<uint8_t>(sess->capture_mode), std::memory_order_release);
        if (!guide_gain_override_.load(std::memory_order_relaxed)) {
            guide_gain_db_.store(std::clamp(sess->vocal_guide.guide_gain_db, -24.0f, 12.0f), std::memory_order_relaxed);
        } else {
            sess->vocal_guide.guide_gain_db = guide_gain_db_.load(std::memory_order_relaxed);
        }
        if (!sing_zoom_override_.load(std::memory_order_relaxed)) {
            sing_zoom_bars_.store(std::clamp(sess->vocal_guide.zoom_bars, 0.5f, 12.0f), std::memory_order_relaxed);
        } else {
            sess->vocal_guide.zoom_bars = sing_zoom_bars_.load(std::memory_order_relaxed);
        }
        if (!show_lyric_bounce_override_.load(std::memory_order_relaxed)) {
            show_lyric_bounce_.store(sess->vocal_guide.show_lyric_bounce, std::memory_order_relaxed);
        } else {
            sess->vocal_guide.show_lyric_bounce = show_lyric_bounce_.load(std::memory_order_relaxed);
        }
        if (sess->practice_speed >= 0.5f && sess->practice_speed <= 1.5f) {
            practice_speed_.store(sess->practice_speed, std::memory_order_relaxed);
        }
        sync_guide_state_from_session(sess->vocal_guide);
        publish_playback_snapshot(*sess);
    }
}

void AudioPreviewEngine::sync_guide_state_from_session(const VocalGuide& vg) {
    GuideSynthMode remembered = (vg.last_active_guide_mode != GuideSynthMode::Off)
        ? vg.last_active_guide_mode
        : ((vg.guide_synth_mode != GuideSynthMode::Off) ? vg.guide_synth_mode : GuideSynthMode::AutoDuck);
    const bool enabled = vg.is_hear_lead_enabled();
    const GuideSynthMode eff_mode = enabled ? vg.guide_synth_mode : GuideSynthMode::Off;
    last_active_guide_mode_.store(static_cast<int32_t>(remembered), std::memory_order_relaxed);
    guide_synth_mode_.store(static_cast<int32_t>(eff_mode), std::memory_order_release);
    hear_lead_active_.store(enabled, std::memory_order_release);
    show_lyric_bounce_.store(vg.show_lyric_bounce, std::memory_order_relaxed);
}

void AudioPreviewEngine::set_guide_synth_mode(GuideSynthMode mode) {
    if (mode != GuideSynthMode::Off) {
        last_active_guide_mode_.store(static_cast<int32_t>(mode), std::memory_order_relaxed);
        guide_synth_mode_.store(static_cast<int32_t>(mode), std::memory_order_release);
        hear_lead_active_.store(true, std::memory_order_release);
    } else {
        int32_t prev = guide_synth_mode_.load(std::memory_order_relaxed);
        if (prev != static_cast<int32_t>(GuideSynthMode::Off)) {
            last_active_guide_mode_.store(prev, std::memory_order_relaxed);
        }
        guide_synth_mode_.store(static_cast<int32_t>(GuideSynthMode::Off), std::memory_order_release);
        hear_lead_active_.store(false, std::memory_order_release);
    }
    if (session_ && sess_mutex_) {
        std::unique_lock<std::mutex> lk(*sess_mutex_, std::try_to_lock);
        if (lk.owns_lock()) {
            session_->vocal_guide.set_guide_synth_mode(mode);
        }
    }
}

void AudioPreviewEngine::set_hear_lead_enabled(bool enabled) {
    if (enabled) {
        int32_t prev = last_active_guide_mode_.load(std::memory_order_relaxed);
        GuideSynthMode restored = (prev == static_cast<int32_t>(GuideSynthMode::AlwaysOn))
            ? GuideSynthMode::AlwaysOn
            : GuideSynthMode::AutoDuck;
        guide_synth_mode_.store(static_cast<int32_t>(restored), std::memory_order_release);
        hear_lead_active_.store(true, std::memory_order_release);
    } else {
        int32_t prev = guide_synth_mode_.load(std::memory_order_relaxed);
        if (prev != static_cast<int32_t>(GuideSynthMode::Off)) {
            last_active_guide_mode_.store(prev, std::memory_order_relaxed);
        }
        guide_synth_mode_.store(static_cast<int32_t>(GuideSynthMode::Off), std::memory_order_release);
        hear_lead_active_.store(false, std::memory_order_release);
    }
    if (session_ && sess_mutex_) {
        std::unique_lock<std::mutex> lk(*sess_mutex_, std::try_to_lock);
        if (lk.owns_lock()) {
            session_->vocal_guide.set_hear_lead_enabled(enabled);
        }
    }
}

void AudioPreviewEngine::set_guide_gain_db(float db, bool persist_config) {
    float c = std::clamp(db, -24.0f, 12.0f);
    guide_gain_db_.store(c, std::memory_order_relaxed);
    guide_gain_override_.store(true, std::memory_order_release);
    if (session_ && sess_mutex_) {
        std::unique_lock<std::mutex> lk(*sess_mutex_, std::try_to_lock);
        if (lk.owns_lock()) session_->vocal_guide.guide_gain_db = c;
    }
    if (persist_config) {
        save_audio_calibration();
    }
}

void AudioPreviewEngine::set_sing_zoom_bars(float bars, bool persist_config) {
    float c = std::clamp(bars, 0.5f, 12.0f);
    sing_zoom_bars_.store(c, std::memory_order_relaxed);
    sing_zoom_override_.store(true, std::memory_order_release);
    if (session_ && sess_mutex_) {
        std::unique_lock<std::mutex> lk(*sess_mutex_, std::try_to_lock);
        if (lk.owns_lock()) session_->vocal_guide.zoom_bars = c;
    }
    if (persist_config) {
        save_audio_calibration();
    }
}

void AudioPreviewEngine::set_show_lyric_bounce(bool show, bool persist_config) {
    show_lyric_bounce_.store(show, std::memory_order_relaxed);
    show_lyric_bounce_override_.store(true, std::memory_order_release);
    if (session_ && sess_mutex_) {
        std::unique_lock<std::mutex> lk(*sess_mutex_, std::try_to_lock);
        if (lk.owns_lock()) session_->vocal_guide.show_lyric_bounce = show;
    }
    if (persist_config) {
        save_audio_calibration();
    }
}

void AudioPreviewEngine::set_practice_speed(float speed) {
    float c = std::clamp(speed, 0.5f, 1.5f);
    practice_speed_.store(c, std::memory_order_relaxed);
    if (session_ && sess_mutex_) {
        std::unique_lock<std::mutex> lk(*sess_mutex_, std::try_to_lock);
        if (lk.owns_lock()) session_->practice_speed = c;
    }
    if (std::fabs(c - 1.0f) > 0.01f) {
        ensure_guide_vocal_stretched_async(c);
    }
}

void AudioPreviewEngine::touch_app_heartbeat() {
    if (shm_) {
        shm_->app_heartbeat_ns.store(steady_ns(), std::memory_order_release);
    }
    update_stream_power_state();
}

void AudioPreviewEngine::request_guide_voice_reset() {
    voices_reset_requested_.store(true, std::memory_order_release);
}

void AudioPreviewEngine::ensure_guide_vocal_stretched_async(float speed) {
    if (!session_ || !sess_mutex_ || std::fabs(speed - 1.0f) <= 0.01f) return;
    std::string var_id, layer_id, path;
    std::vector<float> src_copy;
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        const VocalVariation* v = session_->vocal_guide.active_variation();
        const VocalLayer* l = session_->vocal_guide.active_layer();
        if (!v || !l || l->guide_vocal_audio.empty()) return;
        if (std::fabs(l->guide_vocal_speed_cached - speed) <= 0.005f && !l->guide_vocal_stretched.empty()) return;
        var_id = v->id;
        layer_id = l->id;
        path = l->guide_vocal_path;
        src_copy = l->guide_vocal_audio;
    }
    if (guide_stretch_inflight_.exchange(true, std::memory_order_acq_rel)) return;
    auto stop_flag = loader_stop_;
    std::thread([this, var_id, layer_id, path, speed, stop_flag, src = std::move(src_copy)]() mutable {
        auto guard_clear = [&]() { guide_stretch_inflight_.store(false, std::memory_order_release); };
        if (stop_flag && stop_flag->load(std::memory_order_acquire)) { guard_clear(); return; }
        using RB = RubberBand::RubberBandStretcher;
        const double time_ratio = std::clamp(1.0 / static_cast<double>(speed), 0.5, 2.5);
        RB::Options opts = RB::OptionProcessOffline | RB::OptionEngineFiner |
                           RB::OptionPhaseLaminar | RB::OptionPitchHighQuality;
        RB stretcher(static_cast<size_t>(SAMPLE_RATE), 1, opts, time_ratio, 1.0);
        const size_t in_len = src.size();
        const size_t out_est = static_cast<size_t>(std::ceil(static_cast<double>(in_len) * time_ratio));
        stretcher.setExpectedInputDuration(in_len);
        const float* in_ptr = src.data();
        stretcher.study(&in_ptr, in_len, true);
        stretcher.process(&in_ptr, in_len, true);
        std::vector<float> stretched;
        stretched.reserve(out_est + 4096u);
        std::vector<float> chunk(4096u);
        float* cptr = chunk.data();
        while (stretcher.available() > 0) {
            if (stop_flag && stop_flag->load(std::memory_order_acquire)) { guard_clear(); return; }
            size_t got = stretcher.retrieve(&cptr, chunk.size());
            if (got == 0) break;
            stretched.insert(stretched.end(), chunk.begin(), chunk.begin() + static_cast<std::ptrdiff_t>(got));
        }
        if (stop_flag && stop_flag->load(std::memory_order_acquire)) { guard_clear(); return; }
        if (!stretched.empty() && session_ && sess_mutex_) {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            if (!(stop_flag && stop_flag->load(std::memory_order_acquire))) {
                for (auto& v : session_->vocal_guide.variations) {
                    if (v.id != var_id) continue;
                    for (auto& l : v.layers) {
                        if (l.id == layer_id && l.guide_vocal_path == path) {
                            l.guide_vocal_stretched = std::move(stretched);
                            l.guide_vocal_speed_cached = speed;
                            break;
                        }
                    }
                    break;
                }
            }
        }
        guard_clear();
    }).detach();
}

void AudioPreviewEngine::set_pre_roll_click_enabled(bool enabled) {
    pre_roll_click_enabled_.store(enabled, std::memory_order_relaxed);
}

void AudioPreviewEngine::trigger_standalone_count_in(int beats) {
    stop_replay();
    count_in_pending_beats_.store(std::clamp(beats, 1, 8), std::memory_order_release);
    playing_.store(true, std::memory_order_release);
    ensure_stream_active();
}

bool AudioPreviewEngine::replay_take(int take_idx) {
    if (!session_ || !sess_mutex_) return false;
    std::vector<float> clip;
    float gain_lin = 1.0f;
    int resolved_idx = take_idx;
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        if (session_->takes.empty()) return false;
        if (resolved_idx < 0 || resolved_idx >= static_cast<int>(session_->takes.size())) {
            if (session_->selected_take_idx >= 0 && session_->selected_take_idx < static_cast<int>(session_->takes.size())) {
                resolved_idx = session_->selected_take_idx;
            } else {
                resolved_idx = static_cast<int>(session_->takes.size()) - 1;
            }
        }
        const auto& tk = session_->takes[static_cast<size_t>(resolved_idx)];
        const auto& src = (session_->bypass_processed || tk.rendered_audio.empty()) ? tk.raw_audio : tk.rendered_audio;
        if (src.empty()) return false;

        size_t start_i = (tk.timeline_offset_samples > 0 && tk.timeline_offset_samples < static_cast<int64_t>(src.size()))
            ? static_cast<size_t>(tk.timeline_offset_samples)
            : 0u;
        // Trim leading dead silence (>50 ms) so pressing R immediately plays the vocal phrase!
        size_t first_sig = start_i;
        while (first_sig < src.size() && std::fabs(src[first_sig]) < 0.002f) ++first_sig;
        if (first_sig < src.size() && first_sig > start_i + 2400u) {
            start_i = (first_sig > 960u) ? (first_sig - 960u) : 0u;
        }
        clip.assign(src.begin() + static_cast<std::ptrdiff_t>(start_i), src.end());
        gain_lin = std::pow(10.0f, tk.gain_db / 20.0f);
    }
    if (clip.empty()) return false;

    const size_t N = clip.size();
    const size_t fi = std::min<size_t>(240, N / 4);
    const size_t fo = std::min<size_t>(480, N / 4);
    for (size_t i = 0; i < N; ++i) {
        float env = 1.0f;
        if (fi > 0 && i < fi) env *= static_cast<float>(i) / static_cast<float>(fi);
        if (fo > 0 && i >= N - fo) env *= static_cast<float>(N - 1 - i) / static_cast<float>(fo);
        float v = clip[i] * gain_lin * env;
        clip[i] = std::isfinite(v) ? std::tanh(v * 0.9f) * 0.94f : 0.0f;
    }

    playing_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> rlk(replay_mutex_);
        replay_buf_ = std::move(clip);
        replay_pos_ = 0;
    }
    replaying_take_idx_.store(resolved_idx, std::memory_order_relaxed);
    replay_progress_.store(0.0f, std::memory_order_relaxed);
    replay_active_.store(true, std::memory_order_release);
    ensure_stream_active();
    return true;
}

void AudioPreviewEngine::stop_replay() {
    replay_active_.store(false, std::memory_order_release);
    replaying_take_idx_.store(-1, std::memory_order_relaxed);
    replay_progress_.store(0.0f, std::memory_order_relaxed);
    std::lock_guard<std::mutex> rlk(replay_mutex_);
    replay_pos_ = 0;
    replay_buf_.clear();
}

float AudioPreviewEngine::replay_progress() const {
    return replay_progress_.load(std::memory_order_relaxed);
}

void AudioPreviewEngine::play() {
    stop_replay();
    playing_.store(true, std::memory_order_release);
    ensure_stream_active();
}
void AudioPreviewEngine::pause() {
    playing_.store(false, std::memory_order_release);
    count_in_active_.store(false, std::memory_order_release);
    count_in_beat_idx_.store(-1, std::memory_order_relaxed);
    count_in_pending_beats_.store(0, std::memory_order_release);
    if (play_start_anchor_beat_.load(std::memory_order_acquire) >= 0.0) {
        snap_playhead_to_anchor();
    }
}
void AudioPreviewEngine::stop() {
    stop_replay();
    playing_.store(false, std::memory_order_release);
    count_in_active_.store(false, std::memory_order_release);
    count_in_beat_idx_.store(-1, std::memory_order_relaxed);
    count_in_pending_beats_.store(0, std::memory_order_release);
    if (play_start_anchor_beat_.load(std::memory_order_acquire) >= 0.0) {
        snap_playhead_to_anchor();
    } else {
        playhead_.store(0, std::memory_order_release);
        playhead_seek_gen_.fetch_add(1u, std::memory_order_release);
    }
    pending_bw_seek_beat_.store(-1.0, std::memory_order_release);
    holdoff_target_beat_.store(-1.0, std::memory_order_release);
    user_seek_holdoff_until_ns_.store(0ULL, std::memory_order_release);
    voices_reset_requested_.store(true, std::memory_order_release);
}
void AudioPreviewEngine::toggle_play() {
    bool next = !playing_.load(std::memory_order_relaxed);
    if (next) {
        stop_replay();
        if (play_start_anchor_beat_.load(std::memory_order_acquire) >= 0.0) {
            snap_playhead_to_anchor();
        }
        playing_.store(true, std::memory_order_release);
        ensure_stream_active();
    } else {
        playing_.store(false, std::memory_order_release);
        if (play_start_anchor_beat_.load(std::memory_order_acquire) >= 0.0) {
            snap_playhead_to_anchor();
        }
    }
}
void AudioPreviewEngine::seek_sample(int64_t sample) {
    const int64_t clamped = std::max<int64_t>(0, sample);
    playhead_.store(clamped, std::memory_order_release);
    playhead_seek_gen_.fetch_add(1u, std::memory_order_release);
    last_cue_phrase_idx_.store(-999, std::memory_order_relaxed);

    double bpm = cached_bpm_.load(std::memory_order_relaxed);
    if (clap_linked()) {
        double bw_bpm = shm_->bw_bpm.load(std::memory_order_relaxed);
        if (bw_bpm > 20.0) bpm = bw_bpm;
        last_bw_observed_beat_.store(shm_->bw_song_pos_beats.load(std::memory_order_relaxed), std::memory_order_release);
    }
    if (bpm <= 20.0) bpm = 128.0;
    const double start_b = cached_timeline_start_beat_.load(std::memory_order_relaxed);
    const double beat = std::max(0.0, start_b + (static_cast<double>(clamped) / static_cast<double>(SAMPLE_RATE)) * (bpm / 60.0));
    play_start_anchor_beat_.store(beat, std::memory_order_release);
    pending_bw_seek_beat_.store(beat, std::memory_order_release);
    holdoff_target_beat_.store(beat, std::memory_order_release);
    user_seek_holdoff_until_ns_.store(steady_ns() + 650'000'000ULL, std::memory_order_release);
}
void AudioPreviewEngine::seek_song_beat(double song_beat) {
    const double clamped_beat = std::isfinite(song_beat) ? std::max(0.0, song_beat) : 0.0;
    double bpm = cached_bpm_.load(std::memory_order_relaxed);
    double start_b = cached_timeline_start_beat_.load(std::memory_order_relaxed);
    if (session_ && sess_mutex_) {
        std::unique_lock<std::mutex> slk(*sess_mutex_, std::try_to_lock);
        if (slk.owns_lock()) {
            if (session_->bpm > 20.0) bpm = session_->bpm;
            start_b = session_->timeline_start_beat;
            cached_bpm_.store(bpm, std::memory_order_relaxed);
            cached_timeline_start_beat_.store(start_b, std::memory_order_relaxed);
        }
    }
    if (clap_linked()) {
        double bw_bpm = shm_->bw_bpm.load(std::memory_order_relaxed);
        if (bw_bpm > 20.0) bpm = bw_bpm;
        last_bw_observed_beat_.store(shm_->bw_song_pos_beats.load(std::memory_order_relaxed), std::memory_order_release);
    }
    if (bpm <= 20.0) bpm = 128.0;
    const double rel_sec = std::max(0.0, (clamped_beat - start_b) * (60.0 / bpm));
    const int64_t sample = std::max<int64_t>(0, static_cast<int64_t>(std::llround(rel_sec * static_cast<double>(SAMPLE_RATE))));
    playhead_.store(sample, std::memory_order_release);
    playhead_seek_gen_.fetch_add(1u, std::memory_order_release);
    last_cue_phrase_idx_.store(-999, std::memory_order_relaxed);
    play_start_anchor_beat_.store(clamped_beat, std::memory_order_release);
    pending_bw_seek_beat_.store(clamped_beat, std::memory_order_release);
    holdoff_target_beat_.store(clamped_beat, std::memory_order_release);
    user_seek_holdoff_until_ns_.store(steady_ns() + 650'000'000ULL, std::memory_order_release);
}
double AudioPreviewEngine::play_start_anchor_beat() const {
    return play_start_anchor_beat_.load(std::memory_order_acquire);
}
void AudioPreviewEngine::snap_playhead_to_anchor() {
    const double anchor = play_start_anchor_beat_.load(std::memory_order_acquire);
    if (anchor < 0.0 || !std::isfinite(anchor)) return;
    double bpm = cached_bpm_.load(std::memory_order_relaxed);
    double start_b = cached_timeline_start_beat_.load(std::memory_order_relaxed);
    if (session_ && sess_mutex_) {
        std::unique_lock<std::mutex> slk(*sess_mutex_, std::try_to_lock);
        if (slk.owns_lock()) {
            if (session_->bpm > 20.0) bpm = session_->bpm;
            start_b = session_->timeline_start_beat;
            cached_bpm_.store(bpm, std::memory_order_relaxed);
            cached_timeline_start_beat_.store(start_b, std::memory_order_relaxed);
        }
    }
    if (clap_linked()) {
        const double bw_bpm = shm_->bw_bpm.load(std::memory_order_relaxed);
        if (bw_bpm > 20.0) bpm = bw_bpm;
    }
    if (bpm <= 20.0) bpm = 128.0;
    const double rel_sec = std::max(0.0, (anchor - start_b) * (60.0 / bpm));
    const int64_t sample = std::max<int64_t>(0, static_cast<int64_t>(std::llround(rel_sec * static_cast<double>(SAMPLE_RATE))));
    playhead_.store(sample, std::memory_order_release);
    playhead_seek_gen_.fetch_add(1u, std::memory_order_release);
    last_cue_phrase_idx_.store(-999, std::memory_order_relaxed);
}
double AudioPreviewEngine::current_song_beat() const {
    return interpolated_song_beat();
}
double AudioPreviewEngine::consume_pending_bitwig_seek_beat() {
    return pending_bw_seek_beat_.exchange(-1.0, std::memory_order_acq_rel);
}
void AudioPreviewEngine::set_loop(bool enabled, int64_t start_sample, int64_t end_sample) {
    loop_start_.store(std::max<int64_t>(0, start_sample), std::memory_order_relaxed);
    loop_end_.store(std::max<int64_t>(0, end_sample), std::memory_order_relaxed);
    loop_enabled_.store(enabled && end_sample > start_sample, std::memory_order_release);
}

bool AudioPreviewEngine::clap_linked() const {
    if (!shm_) return false;
    if (shm_->clap_connected.load(std::memory_order_acquire) == 0u) return false;
    uint64_t age = steady_ns() - shm_->bw_heartbeat_ns.load(std::memory_order_acquire);
    return age < 2'000'000'000ULL;
}

bool AudioPreviewEngine::bw_playing() const {
    return clap_linked() && shm_->bw_playing.load(std::memory_order_acquire) != 0u;
}
void AudioPreviewEngine::request_host_stop() {
    playing_.store(false, std::memory_order_release);
    count_in_active_.store(false, std::memory_order_release);
    count_in_beat_idx_.store(-1, std::memory_order_relaxed);
    count_in_pending_beats_.store(0, std::memory_order_release);
    replay_active_.store(false, std::memory_order_release);
    replaying_take_idx_.store(-1, std::memory_order_relaxed);
    replay_progress_.store(0.0f, std::memory_order_relaxed);
    host_stop_requested_.store(true, std::memory_order_release);
    if (play_start_anchor_beat_.load(std::memory_order_acquire) >= 0.0) {
        snap_playhead_to_anchor();
    }
}
void AudioPreviewEngine::halt_all_playback_on_host_stop() {
    playing_.store(false, std::memory_order_release);
    count_in_active_.store(false, std::memory_order_release);
    count_in_beat_idx_.store(-1, std::memory_order_relaxed);
    count_in_pending_beats_.store(0, std::memory_order_release);
    count_in_samples_left_ = 0;
    replay_active_.store(false, std::memory_order_release);
    replaying_take_idx_.store(-1, std::memory_order_relaxed);
    replay_progress_.store(0.0f, std::memory_order_relaxed);
    {
        std::unique_lock<std::mutex> rlk(replay_mutex_, std::try_to_lock);
        if (rlk.owns_lock()) {
            replay_pos_ = 0;
            replay_buf_.clear();
        }
    }
    {
        std::unique_lock<std::mutex> plk(preview_mutex_, std::try_to_lock);
        if (plk.owns_lock()) {
            preview_active_ = false;
            preview_active_atomic_.store(false, std::memory_order_release);
            preview_pos_ = 0;
        }
    }
    if (shm_) {
        if (shm_->app_streaming_to_clap.exchange(0u, std::memory_order_release) != 0u) {
            shm_->ring_read.store(shm_->ring_write.load(std::memory_order_relaxed), std::memory_order_release);
        }
    }
    if (std::fabs(last_out_l_) > 1e-5f || std::fabs(last_out_r_) > 1e-5f) {
        stop_fade_l_ = last_out_l_;
        stop_fade_r_ = last_out_r_;
        stop_fade_total_ = 240; // 5 ms smooth click-free ramp @ 48 kHz
        stop_fade_samples_ = stop_fade_total_;
        stop_fade_active_.store(true, std::memory_order_release);
    } else {
        stop_fade_samples_ = 0;
        stop_fade_active_.store(false, std::memory_order_release);
    }
    guide_voice_.reset();
    lead_ref_voice_.reset();
    cue_voice_.reset();
    guide_wav_locked_ = false;
    guide_wav_xfade_rem_ = 0;
    last_guide_wav_ptr_ = nullptr;
    last_guide_wav_sample_ = 0.0f;
    guide_wav_last_beat_ = -1e9;
    duck_engaged_ = false;
    duck_hold_samples_ = 0;
    duck_env_ = 1.0f;
    last_cue_phrase_idx_.store(-999, std::memory_order_relaxed);
    last_preroll_cue_beat_ = -999999;
    last_ci_cue_beat_ = -999;
    guide_master_gain_ = 0.0f;
    guide_ramp_initialized_ = false;
}
bool AudioPreviewEngine::bw_recording() const {
    return clap_linked() && shm_->bw_recording.load(std::memory_order_acquire) != 0u;
}
bool AudioPreviewEngine::bw_looping() const {
    return clap_linked() && shm_->bw_looping.load(std::memory_order_acquire) != 0u;
}
bool AudioPreviewEngine::bw_pre_roll() const {
    return clap_linked() && shm_->bw_pre_roll.load(std::memory_order_acquire) != 0u;
}
double AudioPreviewEngine::bw_loop_start_beats() const {
    return clap_linked() ? shm_->bw_loop_start_beats.load(std::memory_order_relaxed) : 0.0;
}
double AudioPreviewEngine::bw_loop_end_beats() const {
    return clap_linked() ? shm_->bw_loop_end_beats.load(std::memory_order_relaxed) : 0.0;
}

double AudioPreviewEngine::interpolated_song_beat() const {
    const bool local_active =
        playing_.load(std::memory_order_acquire) ||
        count_in_active_.load(std::memory_order_acquire);
    if (clap_linked()) {
        const uint64_t now_ns = steady_ns();
        const uint64_t holdoff_until = user_seek_holdoff_until_ns_.load(std::memory_order_acquire);
        const double hold_beat = holdoff_target_beat_.load(std::memory_order_acquire);
        const bool bw_play = (shm_->bw_playing.load(std::memory_order_acquire) != 0u);
        const double bw_beat = shm_->bw_song_pos_beats.load(std::memory_order_relaxed);
        if (bw_play) {
            if (hold_beat >= 0.0 && now_ns < holdoff_until) {
                if (bw_beat >= hold_beat - 0.12 && bw_beat <= hold_beat + 0.65) {
                    user_seek_holdoff_until_ns_.store(0ULL, std::memory_order_release);
                    holdoff_target_beat_.store(-1.0, std::memory_order_release);
                } else {
                    return hold_beat;
                }
            }
            last_bw_observed_beat_.store(bw_beat, std::memory_order_release);
            if (play_start_anchor_beat_.load(std::memory_order_acquire) < 0.0) {
                play_start_anchor_beat_.store(bw_beat, std::memory_order_release);
            }
            double beat = bw_beat;
            const double bpm = shm_->bw_bpm.load(std::memory_order_relaxed);
            if (bpm > 20.0) {
                const uint64_t hb = shm_->bw_heartbeat_ns.load(std::memory_order_acquire);
                if (now_ns > hb) {
                    const double dt_sec = std::min(0.08, static_cast<double>(now_ns - hb) * 1e-9);
                    beat += dt_sec * (bpm / 60.0);
                }
            }
            return beat;
        }
        if (!local_active) {
            if (hold_beat >= 0.0 && now_ns >= holdoff_until) {
                user_seek_holdoff_until_ns_.store(0ULL, std::memory_order_release);
                holdoff_target_beat_.store(-1.0, std::memory_order_release);
            } else if (hold_beat >= 0.0 && now_ns < holdoff_until) {
                if (std::fabs(bw_beat - hold_beat) <= 0.15) {
                    user_seek_holdoff_until_ns_.store(0ULL, std::memory_order_release);
                    holdoff_target_beat_.store(-1.0, std::memory_order_release);
                    last_bw_observed_beat_.store(bw_beat, std::memory_order_release);
                } else {
                    return hold_beat;
                }
            }
            const double prev_obs = last_bw_observed_beat_.load(std::memory_order_acquire);
            if (prev_obs < -1e8) {
                last_bw_observed_beat_.store(bw_beat, std::memory_order_release);
                if (play_start_anchor_beat_.load(std::memory_order_acquire) < 0.0) {
                    play_start_anchor_beat_.store(bw_beat, std::memory_order_release);
                }
            } else if (std::fabs(bw_beat - prev_obs) > 0.02) {
                // Bitwig stopped position moved externally -> follow user seek & update anchor
                last_bw_observed_beat_.store(bw_beat, std::memory_order_release);
                play_start_anchor_beat_.store(bw_beat, std::memory_order_release);
                double bpm = shm_->bw_bpm.load(std::memory_order_relaxed);
                if (bpm <= 20.0) bpm = cached_bpm_.load(std::memory_order_relaxed);
                if (bpm <= 20.0) bpm = 128.0;
                const double start_b = cached_timeline_start_beat_.load(std::memory_order_relaxed);
                const double rel_sec = std::max(0.0, (bw_beat - start_b) * (60.0 / bpm));
                const int64_t sample = std::max<int64_t>(0, static_cast<int64_t>(std::llround(rel_sec * static_cast<double>(SAMPLE_RATE))));
                playhead_.store(sample, std::memory_order_release);
                playhead_seek_gen_.fetch_add(1u, std::memory_order_release);
            }
            const double anchor = play_start_anchor_beat_.load(std::memory_order_acquire);
            return (anchor >= 0.0) ? anchor : bw_beat;
        }
    }
    double bpm = cached_bpm_.load(std::memory_order_relaxed);
    if (bpm <= 20.0) bpm = 128.0;
    double start_b = cached_timeline_start_beat_.load(std::memory_order_relaxed);
    double ph = static_cast<double>(playhead_.load(std::memory_order_relaxed));
    if (playing_.load(std::memory_order_relaxed) && !count_in_active_.load(std::memory_order_relaxed)) {
        int q_after = std::clamp(sdl_queued_after_frames_.load(std::memory_order_relaxed), 0, 16384);
        uint64_t cb_ns = sdl_last_cb_ns_.load(std::memory_order_acquire);
        uint64_t now = steady_ns();
        double dt_cb = (cb_ns > 0 && now > cb_ns) ? std::min(0.10, static_cast<double>(now - cb_ns) * 1e-9) : 0.0;
        double eff_sp = std::clamp(static_cast<double>(practice_speed_.load(std::memory_order_relaxed)), 0.5, 1.5);
        double q_rem = std::max(0.0, static_cast<double>(q_after) - dt_cb * static_cast<double>(SAMPLE_RATE));
        ph = std::max(0.0, ph - q_rem * eff_sp);
    }
    double sec = ph / static_cast<double>(SAMPLE_RATE);
    return start_b + sec * (bpm / 60.0);
}

void AudioPreviewEngine::set_capture_mode(CaptureMode m) {
    capture_mode_.store(static_cast<uint8_t>(m), std::memory_order_release);
    const bool armed = capture_armed_.load(std::memory_order_acquire);
    if (m == CaptureMode::Off) {
        capture_armed_.store(false, std::memory_order_release);
        if (shm_) shm_->capture_armed.store(0u, std::memory_order_release);
    } else if (shm_) {
        shm_->capture_armed.store((armed || m == CaptureMode::LoopComp) ? 1u : 0u, std::memory_order_release);
    }
    if (session_ && sess_mutex_) {
        std::unique_lock<std::mutex> lk(*sess_mutex_, std::try_to_lock);
        if (lk.owns_lock()) session_->capture_mode = m;
    }
}

void AudioPreviewEngine::set_capture_armed(bool armed) {
    capture_armed_.store(armed, std::memory_order_release);
    CaptureMode cm = static_cast<CaptureMode>(capture_mode_.load(std::memory_order_acquire));
    if (armed && cm == CaptureMode::Off) {
        cm = CaptureMode::ManualArm;
        capture_mode_.store(static_cast<uint8_t>(cm), std::memory_order_release);
        if (session_ && sess_mutex_) {
            std::unique_lock<std::mutex> lk(*sess_mutex_, std::try_to_lock);
            if (lk.owns_lock()) session_->capture_mode = cm;
        }
    }
    if (shm_) {
        shm_->capture_armed.store((cm != CaptureMode::Off && (armed || cm == CaptureMode::LoopComp)) ? 1u : 0u,
                                  std::memory_order_release);
    }
}

void AudioPreviewEngine::set_on_take_captured(std::function<void(CompletedTakeCapture&&)> cb) {
    std::lock_guard<std::mutex> lk(capture_mutex_);
    on_take_captured_ = std::move(cb);
}

bool AudioPreviewEngine::pop_completed_capture(CompletedTakeCapture& out) {
    std::lock_guard<std::mutex> lk(capture_mutex_);
    if (completed_captures_.empty()) return false;
    out = std::move(completed_captures_.front());
    completed_captures_.pop_front();
    return true;
}

void AudioPreviewEngine::set_input_latency_samples(int samples) {
    input_latency_samples_.store(std::clamp(samples, 0, 19200), std::memory_order_relaxed);
}

void AudioPreviewEngine::set_manual_latency_nudge_ms(float ms) {
    manual_latency_nudge_ms_.store(std::clamp(ms, -50.0f, 50.0f), std::memory_order_relaxed);
}

bool AudioPreviewEngine::load_audio_calibration() {
    return load_audio_calibration_from(audio_calib_config_path().string());
}

bool AudioPreviewEngine::load_audio_calibration_from(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string body = ss.str();

    auto read_num = [&](const std::string& key, double def) -> double {
        std::string pat = "\"" + key + "\"";
        size_t p = body.find(pat);
        if (p == std::string::npos) return def;
        p = body.find(':', p + pat.size());
        if (p == std::string::npos) return def;
        ++p;
        while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
        try { return std::stod(body.substr(p)); } catch (...) { return def; }
    };
    auto read_str = [&](const std::string& key) -> std::string {
        std::string pat = "\"" + key + "\"";
        size_t p = body.find(pat);
        if (p == std::string::npos) return "";
        p = body.find(':', p + pat.size());
        if (p == std::string::npos) return "";
        p = body.find('"', p + 1);
        if (p == std::string::npos) return "";
        ++p;
        std::string out;
        while (p < body.size() && body[p] != '"') {
            if (body[p] == '\\' && p + 1 < body.size()) ++p;
            out.push_back(body[p++]);
        }
        return out;
    };
    int lat = static_cast<int>(std::llround(read_num("input_latency_samples", 0.0)));
    float nudge = static_cast<float>(read_num("manual_offset_ms", 0.0));
    std::string pref_dev = read_str("preferred_output_device");
    if (body.find("\"guide_gain_db\"") != std::string::npos) {
        float gg = std::clamp(static_cast<float>(read_num("guide_gain_db", 0.0)), -24.0f, 12.0f);
        guide_gain_db_.store(gg, std::memory_order_relaxed);
        guide_gain_override_.store(true, std::memory_order_release);
    }
    if (body.find("\"zoom_bars\"") != std::string::npos) {
        float zb = std::clamp(static_cast<float>(read_num("zoom_bars", 4.0)), 0.5f, 12.0f);
        sing_zoom_bars_.store(zb, std::memory_order_relaxed);
        sing_zoom_override_.store(true, std::memory_order_release);
    }
    if (size_t p_lb = body.find("\"show_lyric_bounce\""); p_lb != std::string::npos) {
        size_t colon = body.find(':', p_lb + 19);
        if (colon != std::string::npos) {
            size_t q = colon + 1;
            while (q < body.size() && (body[q] == ' ' || body[q] == '\t')) ++q;
            bool val = (body.compare(q, 4, "true") == 0);
            bool valid_bool = val || (body.compare(q, 5, "false") == 0);
            if (valid_bool) {
                show_lyric_bounce_.store(val, std::memory_order_relaxed);
                show_lyric_bounce_override_.store(true, std::memory_order_release);
            }
        }
    }
    set_input_latency_samples(lat);
    set_manual_latency_nudge_ms(nudge);
    last_calib_ms_.store(static_cast<float>(lat) * 1000.0f / static_cast<float>(SAMPLE_RATE), std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> dlk(device_mutex_);
        preferred_output_device_ = pref_dev;
    }
    return true;
}

bool AudioPreviewEngine::save_audio_calibration() const {
    return save_audio_calibration_to(audio_calib_config_path().string());
}

bool AudioPreviewEngine::save_audio_calibration_to(const std::string& path_str) const {
    std::filesystem::path path(path_str);
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path);
    if (!ofs) return false;
    int lat = input_latency_samples_.load(std::memory_order_relaxed);
    float nudge = manual_latency_nudge_ms_.load(std::memory_order_relaxed);
    std::string pref_dev;
    {
        std::lock_guard<std::mutex> dlk(device_mutex_);
        pref_dev = preferred_output_device_;
    }
    ofs << std::fixed << std::setprecision(2)
        << "{\n"
        << "  \"input_latency_samples\": " << lat << ",\n"
        << "  \"input_latency_ms\": " << (static_cast<float>(lat) * 1000.0f / static_cast<float>(SAMPLE_RATE)) << ",\n"
        << "  \"manual_offset_ms\": " << nudge << ",\n"
        << "  \"guide_gain_db\": " << guide_gain_db_.load(std::memory_order_relaxed) << ",\n"
        << "  \"zoom_bars\": " << sing_zoom_bars_.load(std::memory_order_relaxed) << ",\n"
        << "  \"show_lyric_bounce\": " << (show_lyric_bounce_.load(std::memory_order_relaxed) ? "true" : "false") << ",\n"
        << "  \"preferred_output_device\": \"" << json_escape_cfg(pref_dev) << "\"\n"
        << "}\n";
    return ofs.good();
}

void AudioPreviewEngine::start_latency_calibration() {
    std::lock_guard<std::mutex> lk(calib_mutex_);
    calib_out_clock_ = 0;
    calib_in_clock_ = 0;
    calib_clicks_emitted_ = 0;
    calib_total_samples_ = 0;
    for (int i = 0; i < 3; ++i) {
        calib_click_out_samples_[i] = -1;
        calib_click_detected_[i] = false;
        calib_click_lags_[i] = 0;
    }
    calib_state_.store(static_cast<uint8_t>(CalibrationState::Running), std::memory_order_release);
    ensure_stream_active();
}

// ---------------------------------------------------------------------------
// CLAP->App Pre-FX Input Ring Consumer (MPM Tracker + Loop-Wrap Take Capture + Calibrator)
// ---------------------------------------------------------------------------
void AudioPreviewEngine::set_capture_audio_threshold(float lin_thresh) {
    std::lock_guard<std::mutex> lk(capture_mutex_);
    capture_audio_threshold_ = std::clamp(lin_thresh, 0.0f, 0.5f);
}

void AudioPreviewEngine::set_capture_min_seconds(double sec) {
    std::lock_guard<std::mutex> lk(capture_mutex_);
    capture_min_seconds_ = std::clamp(sec, 0.05, 10.0);
}

CaptureDiagnostics AudioPreviewEngine::capture_diagnostics() const {
    std::lock_guard<std::mutex> lk(capture_mutex_);
    CaptureDiagnostics d = capture_diag_;
    d.active_samples = capture_buf_.size();
    return d;
}

void AudioPreviewEngine::feed_capture_block(const float* samples, int count, double block_beat,
                                            double bpm, uint32_t block_flags) {
    if (!samples || count <= 0) return;
    process_input_samples_for_capture(samples, count, block_beat, bpm, block_flags);
}

void AudioPreviewEngine::flush_active_capture_locked(double /*end_beat*/) {
    if (!capture_in_progress_) return;
    capture_in_progress_ = false;
    capturing_now_.store(false, std::memory_order_release);

    // Require minimum capture duration to avoid accidental micro-clicks creating empty takes
    const size_t min_samps = static_cast<size_t>(std::llround(static_cast<double>(SAMPLE_RATE) * capture_min_seconds_));
    if (capture_buf_.size() < min_samps) {
        capture_buf_.clear();
        capture_diag_.short_discards++;
        capture_diag_.state = CaptureState::Holding;
        capture_diag_.last_hold_reason = "too_short";
        return;
    }
    // Drop near-silent accidental captures (< -46 dBFS peak)
    float cap_peak = 0.0f;
    for (float v : capture_buf_) {
        if (std::isfinite(v)) cap_peak = std::max(cap_peak, std::fabs(v));
    }
    if (cap_peak < 0.005f) {
        capture_buf_.clear();
        capture_diag_.short_discards++;
        capture_diag_.state = CaptureState::Holding;
        capture_diag_.last_hold_reason = "too_quiet";
        return;
    }

    // Apply persisted hardware ADC + PipeWire round-trip latency compensation + user micro-nudge
    int total_shift = input_latency_samples_.load(std::memory_order_relaxed) +
                      static_cast<int>(std::llround(manual_latency_nudge_ms_.load(std::memory_order_relaxed) * 0.001f * SAMPLE_RATE));
    if (total_shift > 0 && static_cast<size_t>(total_shift) < capture_buf_.size()) {
        capture_buf_.erase(capture_buf_.begin(), capture_buf_.begin() + total_shift);
    } else if (total_shift < 0) {
        int pad = std::min(9600, -total_shift);
        capture_buf_.insert(capture_buf_.begin(), static_cast<size_t>(pad), 0.0f);
    }

    CompletedTakeCapture cap;
    cap.audio = std::move(capture_buf_);
    cap.start_beat = capture_start_beat_;
    cap.bpm = capture_bpm_;
    cap.variation_id = capture_var_id_;
    cap.layer_id = capture_layer_id_;
    capture_buf_.clear();
    capture_diag_.state = CaptureState::Idle;

    if (on_take_captured_) {
        auto cb = on_take_captured_;
        cb(std::move(cap));
    } else {
        completed_captures_.push_back(std::move(cap));
    }
}

void AudioPreviewEngine::process_input_samples_for_capture(const float* samples, int count, double block_beat,
                                                           double bpm, uint32_t block_flags) {
    const bool playing = (block_flags & IN_BLOCK_PLAYING) != 0u;
    const bool recording = (block_flags & IN_BLOCK_RECORDING) != 0u;
    const bool looping = (block_flags & IN_BLOCK_LOOPING) != 0u;
    const bool pre_roll = (block_flags & IN_BLOCK_PRE_ROLL) != 0u;
    const bool armed = capture_armed_.load(std::memory_order_acquire);
    const CaptureMode mode = static_cast<CaptureMode>(capture_mode_.load(std::memory_order_acquire));
    bool want_capture = false;
    if (mode == CaptureMode::LoopComp) {
        want_capture = playing && !pre_roll && looping && (recording || armed);
    } else if (mode == CaptureMode::ManualArm) {
        want_capture = playing && !pre_roll && (recording || armed);
    }

    std::lock_guard<std::mutex> lk(capture_mutex_);
    if (!want_capture) {
        if (capture_in_progress_ && !pre_roll) {
            flush_active_capture_locked(capture_prev_beat_);
        }
        capture_diag_.state = (mode != CaptureMode::Off && armed)
            ? CaptureState::ArmedWaitingAudio : CaptureState::Idle;
        capture_prev_beat_ = block_beat;
        return;
    }

    // Hardened Non-ARA Transport Discontinuity & Loop-Wrap Detection:
    //   1. Clean loop wrap (backward jump >= 0.25 beats while looping) -> flush take cleanly
    //   2. Arbitrary DAW transport jump (backward without loop OR forward jump > 0.75 beats) -> split/hold cleanly!
    if (capture_in_progress_ && capture_prev_beat_ >= 0.0) {
        double beat_delta = block_beat - capture_prev_beat_;
        if (looping && beat_delta < -0.25) {
            capture_diag_.loop_wraps++;
            capture_diag_.last_hold_reason = "loop_wrap";
            flush_active_capture_locked(capture_prev_beat_);
        } else if ((!looping && beat_delta < -0.25) || beat_delta > 0.75) {
            capture_diag_.transport_jumps++;
            capture_diag_.last_hold_reason = "transport_jump";
            flush_active_capture_locked(capture_prev_beat_);
        }
    }

    // Audio-threshold auto-start gate when armed without DAW Record active:
    // prevents padding takes with dead silence before the vocalist starts singing!
    if (!capture_in_progress_ && !recording && armed && capture_audio_threshold_ > 0.0f) {
        float blk_pk = 0.0f;
        for (int i = 0; i < count; ++i) blk_pk = std::max(blk_pk, std::fabs(samples[i]));
        if (blk_pk < capture_audio_threshold_) {
            capture_diag_.state = CaptureState::ArmedWaitingAudio;
            capture_prev_beat_ = block_beat + (static_cast<double>(count) / static_cast<double>(SAMPLE_RATE)) *
                                              (((bpm > 20.0) ? bpm : 128.0) / 60.0);
            return;
        }
        capture_diag_.auto_threshold_starts++;
    }

    if (!capture_in_progress_) {
        capture_in_progress_ = true;
        capturing_now_.store(true, std::memory_order_release);
        capture_diag_.state = CaptureState::Capturing;
        capture_buf_.clear();
        capture_buf_.reserve(static_cast<size_t>(SAMPLE_RATE) * 16);
        capture_start_beat_ = block_beat;
        capture_bpm_ = (bpm > 20.0) ? bpm : 128.0;
        if (session_ && sess_mutex_) {
            std::unique_lock<std::mutex> slk(*sess_mutex_, std::try_to_lock);
            if (slk.owns_lock()) {
                capture_var_id_ = session_->vocal_guide.active_variation_id;
                capture_layer_id_ = session_->vocal_guide.active_layer_id;
            }
        }
    }

    capture_buf_.insert(capture_buf_.end(), samples, samples + count);
    capture_prev_beat_ = block_beat + (static_cast<double>(count) / static_cast<double>(SAMPLE_RATE)) * (capture_bpm_ / 60.0);
}

void AudioPreviewEngine::poll_clap_input_ring() {
    if (!shm_ || !clap_linked()) return;

    uint32_t w = shm_->in_ring_write.load(std::memory_order_acquire);
    uint32_t r = shm_->in_ring_read.load(std::memory_order_relaxed);
    uint32_t avail = w - r;
    if (avail == 0u) return;
    if (avail > ALIGN_IN_RING_FRAMES) {
        r = w - ALIGN_IN_RING_FRAMES;
        avail = ALIGN_IN_RING_FRAMES;
    }

    double sr = shm_->bw_sample_rate.load(std::memory_order_relaxed);
    if (sr < 8000.0) sr = static_cast<double>(SAMPLE_RATE);
    pitch_tracker_.set_sample_rate(sr);

    double bpm = shm_->bw_bpm.load(std::memory_order_relaxed);
    if (bpm < 20.0) bpm = (session_ && session_->bpm > 20.0) ? session_->bpm : 128.0;
    double beats_per_sample = (bpm / 60.0) / sr;

    // Locate latest matching InBlockStamp covering our read cursor
    uint32_t sw = shm_->in_stamp_write.load(std::memory_order_acquire);
    double cur_beat = shm_->bw_song_pos_beats.load(std::memory_order_relaxed);
    uint32_t cur_flags = (shm_->bw_playing.load(std::memory_order_relaxed) ? IN_BLOCK_PLAYING : 0u)
                       | (shm_->bw_recording.load(std::memory_order_relaxed) ? IN_BLOCK_RECORDING : 0u)
                       | (shm_->bw_looping.load(std::memory_order_relaxed) ? IN_BLOCK_LOOPING : 0u)
                       | (shm_->bw_pre_roll.load(std::memory_order_relaxed) ? IN_BLOCK_PRE_ROLL : 0u);

    float tmp[1024];
    while (avail > 0u) {
        uint32_t chunk = std::min<uint32_t>(avail, 1024u);
        // P1-6: search full ALIGN_IN_STAMPS (1024) circular ring so >85 ms UI stalls never trigger false transport_jump splits!
        const uint32_t stamp_count = std::min<uint32_t>(sw, ALIGN_IN_STAMPS);
        if (stamp_count > 0u) {
            uint32_t lo = 0u;
            uint32_t hi = stamp_count;
            while (lo < hi) {
                uint32_t mid = lo + (hi - lo) / 2u;
                const InBlockStamp& mst = shm_->in_stamps[(sw - stamp_count + mid) & (ALIGN_IN_STAMPS - 1u)];
                if (mst.ring_pos + mst.frames <= r) lo = mid + 1u;
                else hi = mid;
            }
            if (lo < stamp_count) {
                const InBlockStamp& st = shm_->in_stamps[(sw - stamp_count + lo) & (ALIGN_IN_STAMPS - 1u)];
                if (r >= st.ring_pos && r < st.ring_pos + st.frames) {
                    cur_beat = st.song_pos_beats + static_cast<double>(r - st.ring_pos) * beats_per_sample;
                    cur_flags = st.flags;
                    chunk = std::min<uint32_t>(chunk, (st.ring_pos + st.frames) - r);
                }
            }
        }
        {
            const uint64_t holdoff_until = user_seek_holdoff_until_ns_.load(std::memory_order_acquire);
            const double hold_beat = holdoff_target_beat_.load(std::memory_order_acquire);
            if (hold_beat >= 0.0 && steady_ns() < holdoff_until) {
                if (std::fabs(cur_beat - hold_beat) <= 0.15) {
                    user_seek_holdoff_until_ns_.store(0ULL, std::memory_order_release);
                    holdoff_target_beat_.store(-1.0, std::memory_order_release);
                } else {
                    cur_beat = hold_beat;
                }
            }
        }
        for (uint32_t i = 0; i < chunk; ++i) {
            tmp[i] = shm_->in_ring_l[(r + i) & (ALIGN_IN_RING_FRAMES - 1u)];
        }
        pitch_tracker_.push_samples(tmp, static_cast<int>(chunk), cur_beat, beats_per_sample);
        process_input_samples_for_capture(tmp, static_cast<int>(chunk), cur_beat, bpm, cur_flags);

        // Click-loopback calibration detector (looks for returned click peak within 32..9600 samples)
        if (calib_state_.load(std::memory_order_relaxed) == static_cast<uint8_t>(CalibrationState::Running)) {
            std::lock_guard<std::mutex> clk(calib_mutex_);
            for (uint32_t i = 0; i < chunk; ++i) {
                int64_t t_in = calib_in_clock_++;
                float ax = std::fabs(tmp[i]);
                if (ax > 0.14f) {
                    for (int k = 0; k < calib_clicks_emitted_; ++k) {
                        if (!calib_click_detected_[k] && calib_click_out_samples_[k] >= 0) {
                            int64_t lag = t_in - calib_click_out_samples_[k];
                            if (lag >= 32 && lag <= 9600) {
                                calib_click_detected_[k] = true;
                                calib_click_lags_[k] = static_cast<int>(lag);
                                break;
                            }
                        }
                    }
                }
            }
            // Complete once all 3 clicks detected or timeout (~1.8s)
            int det_cnt = 0;
            int det_lags[3]{};
            for (int k = 0; k < 3; ++k) {
                if (calib_click_detected_[k]) det_lags[det_cnt++] = calib_click_lags_[k];
            }
            if (det_cnt == 3 || calib_in_clock_ > static_cast<int64_t>(SAMPLE_RATE * 1.8)) {
                if (det_cnt >= 2) {
                    if (det_lags[0] > det_lags[1]) std::swap(det_lags[0], det_lags[1]);
                    if (det_cnt == 3) {
                        if (det_lags[1] > det_lags[2]) std::swap(det_lags[1], det_lags[2]);
                        if (det_lags[0] > det_lags[1]) std::swap(det_lags[0], det_lags[1]);
                    }
                    int med = det_lags[det_cnt / 2];
                    input_latency_samples_.store(med, std::memory_order_relaxed);
                    last_calib_ms_.store(static_cast<float>(med) * 1000.0f / static_cast<float>(SAMPLE_RATE),
                                         std::memory_order_relaxed);
                    save_audio_calibration();
                    calib_state_.store(static_cast<uint8_t>(CalibrationState::Done), std::memory_order_release);
                } else {
                    calib_state_.store(static_cast<uint8_t>(CalibrationState::Failed), std::memory_order_release);
                }
            }
        }

        r += chunk;
        avail -= chunk;
    }
    shm_->in_ring_read.store(r, std::memory_order_release);
}

int AudioPreviewEngine::finalize_captured_take(Session& session, CompletedTakeCapture&& cap) {
    if (cap.audio.empty()) return -1;
    if (session.session_uuid.empty()) session.session_uuid = generate_session_uuid();

    Take tk;
    tk.id = session.next_take_id++;
    tk.variation_id = cap.variation_id.empty() ? session.vocal_guide.active_variation_id : cap.variation_id;
    tk.layer_id = cap.layer_id.empty() ? session.vocal_guide.active_layer_id : cap.layer_id;
    if (tk.layer_id.empty()) tk.layer_id = "lead";

    int layer_take_num = 1;
    for (const auto& existing : session.takes) {
        if (existing.layer_id == tk.layer_id) ++layer_take_num;
    }
    tk.name = tk.layer_id + " Take " + std::to_string(layer_take_num);
    tk.track_mode = TrackMode::VocalMono;
    tk.bw_clip_start_beat = cap.start_beat;
    const double bpm = (cap.bpm > 20.0) ? cap.bpm : std::max(40.0, session.bpm);
    const double spb = 60.0 / bpm;
    // Note: flush_active_capture_locked already strips input_latency_samples_ + manual_latency_nudge_ms_
    // from the front of cap.audio, so index 0 aligns directly to cap.start_beat without double-shifting.
    if (cap.start_beat < session.timeline_start_beat) {
        const double old_start_beat = session.timeline_start_beat;
        const double new_start_beat = std::max(0.0, std::floor(cap.start_beat / 4.0) * 4.0);
        const double shift_sec = (old_start_beat - new_start_beat) * spb;
        const int64_t shift_samps = std::max<int64_t>(0, static_cast<int64_t>(std::llround(shift_sec * static_cast<double>(SAMPLE_RATE))));
        if (shift_samps > 0) {
            const int shift_frames = static_cast<int>(shift_samps / HOP_SAMPLES);
            for (auto& existing : session.takes) {
                if (!existing.raw_audio.empty()) {
                    existing.raw_audio.insert(existing.raw_audio.begin(), static_cast<size_t>(shift_samps), 0.0f);
                    existing.raw_audio_snap = std::make_shared<const std::vector<float>>(existing.raw_audio);
                }
                if (!existing.rendered_audio.empty()) {
                    existing.rendered_audio.insert(existing.rendered_audio.begin(), static_cast<size_t>(shift_samps), 0.0f);
                    existing.rendered_audio_snap = std::make_shared<const std::vector<float>>(existing.rendered_audio);
                }
                existing.timeline_offset_samples += shift_samps;
                existing.clip_start_sample += shift_samps;
                existing.clip_end_sample = (existing.clip_end_sample > 0)
                    ? (existing.clip_end_sample + shift_samps)
                    : static_cast<int64_t>(existing.raw_audio.size());
                existing.sample_count = static_cast<int64_t>(existing.raw_audio.size());
                for (auto& wp : existing.warp_pins) {
                    wp.src_sample += shift_samps;
                    wp.dst_sample += shift_samps;
                }
                if (shift_frames > 0) {
                    for (auto& b : existing.blobs) {
                        b.start_frame += shift_frames;
                        b.end_frame += shift_frames;
                        if (b.onset_start_frame >= 0) b.onset_start_frame += shift_frames;
                        if (b.coda_end_frame >= 0) b.coda_end_frame += shift_frames;
                    }
                    for (auto& br : existing.breaths) {
                        br.start_frame += shift_frames;
                        br.end_frame += shift_frames;
                    }
                    for (auto& ch : existing.chords) {
                        ch.start_frame += shift_frames;
                        ch.end_frame += shift_frames;
                        for (auto& cn : ch.notes) {
                            if (cn.start_frame >= 0) cn.start_frame += shift_frames;
                            if (cn.end_frame >= 0) cn.end_frame += shift_frames;
                        }
                    }
                    if (!existing.dtw_map_src.empty()) {
                        std::vector<float> shifted_dtw(static_cast<size_t>(shift_frames) + existing.dtw_map_src.size(), 0.0f);
                        for (int k = 0; k < shift_frames; ++k) shifted_dtw[static_cast<size_t>(k)] = static_cast<float>(k);
                        for (size_t k = 0; k < existing.dtw_map_src.size(); ++k) {
                            shifted_dtw[static_cast<size_t>(shift_frames) + k] = existing.dtw_map_src[k] + static_cast<float>(shift_frames);
                        }
                        existing.dtw_map_src = std::move(shifted_dtw);
                    }
                }
                update_take_waveform_peaks(existing);
                existing.dirty_render = true;
            }
            for (auto& sl : session.comp_slices) {
                sl.start_sample += shift_samps;
                sl.end_sample += shift_samps;
            }
            if (!session.master_comp_audio.empty()) {
                session.master_comp_audio.insert(session.master_comp_audio.begin(), static_cast<size_t>(shift_samps), 0.0f);
            }
            if (session.sel_end_sample > session.sel_start_sample) {
                session.sel_start_sample += shift_samps;
                session.sel_end_sample += shift_samps;
            }
            session.timeline_start_beat = new_start_beat;
            cached_timeline_start_beat_.store(new_start_beat, std::memory_order_relaxed);
        }
    }
    tk.bw_clip_length_beats = (static_cast<double>(cap.audio.size()) / static_cast<double>(SAMPLE_RATE)) / spb;
    double off_sec = std::max(0.0, (cap.start_beat - session.timeline_start_beat) * spb);
    tk.timeline_offset_samples = static_cast<int64_t>(std::llround(off_sec * SAMPLE_RATE));

    // Align raw_audio onto session timeline
    if (tk.timeline_offset_samples > 0) {
        tk.raw_audio.assign(static_cast<size_t>(tk.timeline_offset_samples), 0.0f);
        tk.raw_audio.insert(tk.raw_audio.end(), cap.audio.begin(), cap.audio.end());
    } else {
        tk.raw_audio = std::move(cap.audio);
    }
    tk.sample_count = static_cast<int64_t>(tk.raw_audio.size());
    tk.clip_start_sample = tk.timeline_offset_samples;
    tk.clip_end_sample = tk.sample_count;
    tk.audio_loaded = true;
    tk.raw_audio_snap = std::make_shared<const std::vector<float>>(tk.raw_audio);
    tk.rendered_audio_snap = tk.raw_audio_snap;
    update_take_waveform_peaks(tk);

    tk.is_guide = false;
    tk.sibilant_duck_db = -6.0f;
    tk.breath_gain_db = -6.0f;
    tk.match_guide_tail = true;

    // Color by layer role
    static const float PAL[6][3] = {
        {0.00f, 0.88f, 1.00f}, {0.20f, 0.94f, 0.68f}, {1.00f, 0.68f, 0.18f},
        {0.72f, 0.50f, 1.00f}, {1.00f, 0.42f, 0.62f}, {0.35f, 0.78f, 1.00f},
    };
    int ci = static_cast<int>(session.takes.size()) % 6;
    tk.color_r = PAL[ci][0];
    tk.color_g = PAL[ci][1];
    tk.color_b = PAL[ci][2];

    persist_take_wav_dual(session, tk);
    analyze_take(tk, session.key_root_pc, session.scale_kind);

    const VocalLayer* target_layer = session.vocal_guide.find_layer(tk.variation_id, tk.layer_id);
    tk.guide_score = score_take_against_guide(session, tk, target_layer);

    std::string delivery = "conversational";
    if (target_layer && !target_layer->phrases.empty()) {
        delivery = target_layer->phrases[0].mic_coaching.delivery_mode;
    } else {
        delivery = session.vocal_guide.default_mic_coaching.delivery_mode;
    }
    tk.mic_diag = analyze_mic_diagnostics(tk.raw_audio, &tk, delivery, bpm,
                                          session.timeline_start_beat,
                                          session.grit_takes_count, session.grit_cumulative_sec);
    if (tk.mic_diag.is_grit_take) {
        ++session.grit_takes_count;
        session.grit_cumulative_sec += static_cast<float>(tk.raw_audio.size()) / static_cast<float>(SAMPLE_RATE);
    }

    // Native C++ Calibrated Consonant Diction, Vowel Formant Tone & FX-Rack Compatibility Audit
    tk.vocal_audit = analyze_vocal_diction_and_vowels(
        tk.raw_audio, SAMPLE_RATE, static_cast<float>(bpm),
        session.timeline_start_beat, &tk.mic_diag, &tk);

    // Auto-populate per-phrase Keep / Fix-in-Align / Redo-Punch-In coaching overlays!
    tk.phrase_audits = build_basic_phrase_audits(session, tk);
    session.vocal_guide.active_redo_overlays.clear();
    for (const auto& ov : tk.phrase_audits) {
        if (ov.verdict != "KEEP") {
            session.vocal_guide.active_redo_overlays.push_back(ov);
        }
    }

    const std::string tk_layer_id = tk.layer_id;
    session.takes.push_back(std::move(tk));
    int idx = static_cast<int>(session.takes.size()) - 1;
    auto_promote_best_guide_take(session, tk_layer_id);
    if (idx >= 0 && idx < static_cast<int>(session.takes.size()) && session.takes[static_cast<size_t>(idx)].is_guide) {
        auto& g = session.takes[static_cast<size_t>(idx)];
        g.sibilant_duck_db = 0.0f;
        g.breath_gain_db = 0.0f;
        g.match_guide_tail = false;
    }
    session.selected_take_idx = idx;
    bump_session_audio_gen();
    publish_playback_snapshot(session);
    return idx;
}

void AudioPreviewEngine::sync_state_with_clap_shm(Session& session, std::mutex& sess_mutex, bool push_app_to_clap) {
    if (!shm_) return;
    std::lock_guard<std::mutex> shm_lk(shm_state_mutex_);
    if (push_app_to_clap) {
        std::string compact;
        std::string uuid;
        {
            std::lock_guard<std::mutex> lk(sess_mutex);
            if (session.session_uuid.empty()) session.session_uuid = generate_session_uuid();
            uuid = session.session_uuid;
            cached_bpm_.store(session.bpm > 20.0 ? session.bpm : 128.0, std::memory_order_relaxed);
            cached_timeline_start_beat_.store(session.timeline_start_beat, std::memory_order_relaxed);
            compact = serialize_session_v3_json(session, true);
        }
        if (shm_write_state_json(shm_, compact)) {
            std::snprintf(shm_->session_uuid, sizeof(shm_->session_uuid), "%s", uuid.c_str());
            last_clap_state_gen_.store(shm_->state_generation.fetch_add(1u, std::memory_order_acq_rel) + 1u,
                                       std::memory_order_release);
            shm_->app_state_dirty.store(1u, std::memory_order_release);
        } else if (compact.size() >= ALIGN_STATE_JSON_CAP) {
            std::string sidecar = write_app_overflow_sidecar(uuid, compact);
            std::fprintf(stderr, "[nova-align] SHM state overflow (%zu >= %u bytes); wrote sidecar: %s\n",
                         compact.size(), ALIGN_STATE_JSON_CAP, sidecar.c_str());
            if (!sidecar.empty()) {
                std::snprintf(shm_->session_path, sizeof(shm_->session_path), "%s", sidecar.c_str());
            }
        }
        return;
    }

    uint32_t dirty = shm_->clap_state_dirty.load(std::memory_order_acquire);
    uint32_t gen = shm_->state_generation.load(std::memory_order_acquire);
    uint32_t last_gen = last_clap_state_gen_.load(std::memory_order_acquire);
    if (dirty != 0u || (gen != 0u && gen != last_gen)) {
        std::string body;
        uint32_t read_gen = gen;
        if (shm_read_state_json(shm_, body, &read_gen) && !body.empty()) {
            bool need_async_audio = false;
            {
                std::lock_guard<std::mutex> lk(sess_mutex);
                if (deserialize_session_json_str(session, body, true)) {
                    cached_bpm_.store(session.bpm > 20.0 ? session.bpm : 128.0, std::memory_order_relaxed);
                    cached_timeline_start_beat_.store(session.timeline_start_beat, std::memory_order_relaxed);
                    sync_guide_state_from_session(session.vocal_guide);
                    for (const auto& tk : session.takes) {
                        if (!tk.audio_loaded) { need_async_audio = true; break; }
                    }
                    if (!need_async_audio) {
                        for (const auto& v : session.vocal_guide.variations) {
                            for (const auto& l : v.layers) {
                                if (!l.guide_vocal_path.empty() && l.guide_vocal_audio.empty()) {
                                    need_async_audio = true;
                                    break;
                                }
                            }
                            if (need_async_audio) break;
                        }
                    }
                }
            }
            if (need_async_audio) {
                load_session_audio_async(session, sess_mutex, nullptr, loader_stop_);
            }
            last_clap_state_gen_.store(read_gen, std::memory_order_release);
            if (dirty != 0u) shm_->clap_state_dirty.store(0u, std::memory_order_release);
        }
    }
}

void AudioPreviewEngine::trigger_blob_preview(int take_idx, int blob_idx) {
    if (!session_ || !sess_mutex_) return;
    std::vector<float> snippet;
    float src_midi = 60.0f;
    float dst_midi = 60.0f;
    float formant_st = 0.0f;
    float gain_lin = 1.0f;

    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        if (take_idx < 0 || take_idx >= static_cast<int>(session_->takes.size())) return;
        const auto& tk = session_->takes[static_cast<size_t>(take_idx)];
        if (blob_idx < 0 || blob_idx >= static_cast<int>(tk.blobs.size())) return;
        if (tk.raw_audio.empty()) return;

        const auto& blob = tk.blobs[static_cast<size_t>(blob_idx)];
        int s0 = std::max(0, blob.start_frame * HOP_SAMPLES);
        int s1 = std::min(static_cast<int>(tk.raw_audio.size()), blob.end_frame * HOP_SAMPLES + FFT_SIZE / 2);
        int blen = s1 - s0;
        if (blen < 256) return;

        const int target_len = static_cast<int>(SAMPLE_RATE * 0.240);
        int pick_len = std::min(blen, target_len);
        int pick_start = s0 + (blen - pick_len) / 3;
        snippet.assign(tk.raw_audio.begin() + pick_start, tk.raw_audio.begin() + pick_start + pick_len);

        src_midi = (blob.orig_midi > 24.0f) ? blob.orig_midi : 60.0f;
        float snap_pct = std::clamp(std::max(blob.pitch_snap_pct, tk.pitch_correct_pct), 0.0f, 100.0f) * 0.01f;
        float snapped = nova_align_snap_midi(src_midi, session_->key_root_pc, session_->scale_kind);
        dst_midi = src_midi + snap_pct * (snapped - src_midi);
        if (tk.harmony_mode != HARM_UNISON) {
            dst_midi = nova_align_harmony_midi(dst_midi, session_->key_root_pc, session_->scale_kind, tk.harmony_mode);
        }
        dst_midi = std::clamp(dst_midi + blob.pitch_offset_st + tk.micro_detune_cents * 0.01f, 24.0f, 108.0f);

        formant_st = blob.formant_shift_st + tk.formant_shift_st;
        float shift_st = dst_midi - src_midi;
        if (tk.auto_formant_harmony && std::abs(shift_st) >= 5.0f) {
            float sign = (shift_st >= 0.0f) ? 1.0f : -1.0f;
            formant_st += sign * std::clamp((std::abs(shift_st) - 4.0f) * 0.22f, 0.0f, 2.2f);
        }
        gain_lin = std::pow(10.0f, (blob.gain_db + tk.gain_db) / 20.0f);
    }

    std::vector<float> out = td_psola_shift_snippet(snippet, src_midi, dst_midi, formant_st, gain_lin);
    {
        std::lock_guard<std::mutex> plk(preview_mutex_);
        preview_buf_ = std::move(out);
        preview_pos_ = 0;
        preview_active_ = true;
        preview_active_atomic_.store(true, std::memory_order_release);
    }
    ensure_stream_active();
}

void AudioPreviewEngine::trigger_midi_tone_preview(float target_midi, const std::string& vowel_hint, int duration_ms) {
    const float midi = std::clamp(target_midi, 24.0f, 108.0f);
    const int dur_ms = std::clamp(duration_ms, 60, 800);
    const int N = std::max(256, static_cast<int>(std::llround(static_cast<double>(SAMPLE_RATE) * static_cast<double>(dur_ms) * 0.001)));
    const int vowel_id = classify_vowel_id(vowel_hint);

    GuideSynthVoice voice;
    voice.reset();
    std::vector<float> out(static_cast<size_t>(N), 0.0f);
    const int fade_in = std::min(N / 4, 480);   // 10 ms
    const int fade_out = std::min(N / 2, 1920); // 40 ms
    for (int i = 0; i < N; ++i) {
        const bool active = (i < N - fade_out);
        float s = voice.tick(active, midi, vowel_id, false, GuideSynthTimbre::WarmHybrid, 1.0f,
                             static_cast<float>(SAMPLE_RATE), i == 0, i == 0, true);
        float env = 1.0f;
        if (fade_in > 0 && i < fade_in) {
            env *= 0.5f * (1.0f - std::cos(PI_F * static_cast<float>(i) / static_cast<float>(fade_in)));
        }
        if (fade_out > 0 && i >= N - fade_out) {
            env *= 0.5f * (1.0f - std::cos(PI_F * static_cast<float>(N - 1 - i) / static_cast<float>(fade_out)));
        }
        float v = s * env * 1.15f;
        out[static_cast<size_t>(i)] = std::isfinite(v) ? std::tanh(v * 0.9f) * 0.92f : 0.0f;
    }

    {
        std::lock_guard<std::mutex> plk(preview_mutex_);
        preview_buf_ = std::move(out);
        preview_pos_ = 0;
        preview_active_ = true;
        preview_active_atomic_.store(true, std::memory_order_release);
    }
    ensure_stream_active();
}

void AudioPreviewEngine::trigger_guide_note_preview(int phrase_idx, int syl_idx,
                                                    float target_midi, float base_midi_override) {
    if (!session_ || !sess_mutex_) {
        trigger_midi_tone_preview(target_midi, "AH", 200);
        return;
    }

    std::vector<float> snippet;
    std::string vowel_hint = "AH";
    float src_midi = target_midi;
    bool have_snippet = false;

    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        const VocalLayer* layer = session_->vocal_guide.active_layer();
        if (!layer || phrase_idx < 0 || phrase_idx >= static_cast<int>(layer->phrases.size())) {
            // Fall through outside lock to tone preview
        } else {
            const auto& ph = layer->phrases[static_cast<size_t>(phrase_idx)];
            if (syl_idx >= 0 && syl_idx < static_cast<int>(ph.syllables.size())) {
                const auto& sy = ph.syllables[static_cast<size_t>(syl_idx)];
                vowel_hint = sy.vowel.empty() ? "AH" : sy.vowel;
                src_midi = (base_midi_override > 12.0f)
                    ? base_midi_override
                    : ((sy.midi_pitch > 12.0f) ? sy.midi_pitch : target_midi);

                if (!layer->guide_vocal_audio.empty()) {
                    const double wb = (layer->guide_vocal_bpm > 0.0)
                        ? layer->guide_vocal_bpm
                        : ((session_->bpm > 20.0) ? session_->bpm : 128.0);
                    const double spb = 60.0 / std::max(20.0, wb);
                    const double s_rel_sec = (sy.p_center_beat - layer->guide_vocal_start_beat) * spb;
                    const double e_rel_sec = (sy.p_center_beat + std::max(0.08, sy.duration_beats) - layer->guide_vocal_start_beat) * spb;
                    int64_t s0 = static_cast<int64_t>(std::llround(s_rel_sec * static_cast<double>(SAMPLE_RATE)));
                    int64_t s1 = static_cast<int64_t>(std::llround(e_rel_sec * static_cast<double>(SAMPLE_RATE)));
                    const int64_t buf_n = static_cast<int64_t>(layer->guide_vocal_audio.size());
                    const int64_t cs0 = std::max<int64_t>(0, s0);
                    const int64_t cs1 = std::min<int64_t>(buf_n, s1);
                    if (cs0 < cs1 && cs1 - cs0 >= 256) {
                        const int64_t blen = cs1 - cs0;
                        const int max_len = static_cast<int>(SAMPLE_RATE * ((base_midi_override < 0.0f) ? 0.380 : 0.220));
                        const int pick_len = static_cast<int>(std::min<int64_t>(blen, max_len));
                        const int64_t pick_start = (base_midi_override < 0.0f)
                            ? cs0
                            : (cs0 + (blen - pick_len) / 3);
                        snippet.assign(layer->guide_vocal_audio.begin() + pick_start,
                                       layer->guide_vocal_audio.begin() + pick_start + pick_len);
                        float pk = 0.0f;
                        for (float x : snippet) pk = std::max(pk, std::fabs(x));
                        if (pk > 0.004f) {
                            have_snippet = true;
                        } else {
                            snippet.clear();
                        }
                    }
                }
            }
        }
    }

    if (!have_snippet) {
        trigger_midi_tone_preview(target_midi, vowel_hint, 200);
        return;
    }

    const float dst_midi = std::clamp(target_midi, 24.0f, 108.0f);
    const float shift_st = dst_midi - src_midi;
    float formant_st = 0.0f;
    if (std::abs(shift_st) >= 5.0f) {
        const float sign = (shift_st >= 0.0f) ? 1.0f : -1.0f;
        formant_st = sign * std::clamp((std::abs(shift_st) - 4.0f) * 0.18f, 0.0f, 1.8f);
    }
    std::vector<float> out = td_psola_shift_snippet(snippet, src_midi, dst_midi, formant_st, 1.0f);
    {
        std::lock_guard<std::mutex> plk(preview_mutex_);
        preview_buf_ = std::move(out);
        preview_pos_ = 0;
        preview_active_ = true;
        preview_active_atomic_.store(true, std::memory_order_release);
    }
    ensure_stream_active();
}

void AudioPreviewEngine::render_stereo_block(float* out_interleaved, int frames) {
    std::memset(out_interleaved, 0, static_cast<size_t>(frames) * 2 * sizeof(float));

    if (shm_) {
        shm_->app_heartbeat_ns.store(steady_ns(), std::memory_order_release);
    }

    // Note: CLAP->App pre-FX mic tap (`poll_clap_input_ring()`) is drained exclusively on the
    // main UI thread (120 Hz) to keep the SDL3 audio callback 100% lock-free & allocation-free!

    // Emit Click-Loopback Calibration pulses on local SDL3 stereo output when active!
    if (calib_state_.load(std::memory_order_relaxed) == static_cast<uint8_t>(CalibrationState::Running)) {
        std::unique_lock<std::mutex> clk(calib_mutex_, std::try_to_lock);
        if (!clk.owns_lock()) return;
        // 3 crisp 1.5ms 2kHz bursts at t = 0.05s, 0.40s, 0.75s
        static const int64_t CLICK_AT[3] = {2400, 19200, 36000};
        for (int i = 0; i < frames; ++i) {
            int64_t t = calib_out_clock_++;
            float pulse = 0.0f;
            for (int k = 0; k < 3; ++k) {
                if (t == CLICK_AT[k]) {
                    calib_click_out_samples_[k] = calib_in_clock_;
                    calib_clicks_emitted_ = std::max(calib_clicks_emitted_, k + 1);
                }
                if (t >= CLICK_AT[k] && t < CLICK_AT[k] + 72) {
                    float u = static_cast<float>(t - CLICK_AT[k]) / 72.0f;
                    pulse = 0.80f * std::sin(PI_F * u) * std::sin(2.0f * PI_F * 2000.0f * static_cast<float>(t - CLICK_AT[k]) / SAMPLE_RATE);
                }
            }
            out_interleaved[i * 2 + 0] = pulse;
            out_interleaved[i * 2 + 1] = pulse;
        }
        if (shm_) shm_->app_streaming_to_clap.store(0u, std::memory_order_release);
        return;
    }

    if (!session_ || !sess_mutex_) return;

    // Publish SingGuide mode flag to CLAP so Slot-0 forces out_ring OFF (pure dry mic -> NOVASynthFX!)
    // Refresh immutable playback snapshot only when gen changed or uncontended Session metadata changed;
    // NEVER block or return silence on *sess_mutex_!
    auto snap = playback_snap_.load(std::memory_order_acquire);
    const uint64_t cur_gen = session_audio_gen_.load(std::memory_order_acquire);
    const uint64_t pub_gen = snapshot_published_gen_.load(std::memory_order_relaxed);
    const bool need_gen_refresh = (!snap || cur_gen != pub_gen);
    {
        std::unique_lock<std::mutex> slk(*sess_mutex_, std::try_to_lock);
        if (slk.owns_lock() && (need_gen_refresh || session_meta_differs_from_snap(*session_, *snap))) {
            publish_playback_snapshot(*session_);
            snap = playback_snap_.load(std::memory_order_acquire);
        }
    }
    const bool sing_guide_mode = snap ? (snap->view_mode == ViewMode::SingGuide) : false;
    if (shm_) {
        shm_->sing_guide_active.store(sing_guide_mode ? 1u : 0u, std::memory_order_release);
    }

    const bool linked = clap_linked();
    const bool host_playing_now = linked && (shm_->bw_playing.load(std::memory_order_acquire) != 0u);

    // Consume lock-free voice reset requests (e.g. from stop() on UI thread) strictly on the audio thread
    if (voices_reset_requested_.exchange(false, std::memory_order_acq_rel)) {
        guide_voice_.reset();
        lead_ref_voice_.reset();
        cue_voice_.reset();
        guide_wav_locked_ = false;
        guide_wav_xfade_rem_ = 0;
        last_guide_wav_ptr_ = nullptr;
        last_guide_wav_sample_ = 0.0f;
        guide_wav_last_beat_ = -1e9;
        duck_engaged_ = false;
        duck_hold_samples_ = 0;
        duck_env_ = 1.0f;
        last_cue_phrase_idx_.store(-999, std::memory_order_relaxed);
        last_preroll_cue_beat_ = -999999;
        last_ci_cue_beat_ = -999;
        guide_master_gain_ = 0.0f;
        guide_ramp_initialized_ = false;
    }

    // Strict Bitwig Transport-Stop Sync (audio-thread-only state reset & click-free 5ms ramp):
    // Consumes both live CLAP falling edge (bw_playing: 1 -> 0) and lock-free off-thread request_host_stop()!
    const bool explicit_stop = host_stop_requested_.exchange(false, std::memory_order_acq_rel);
    if (explicit_stop || (prev_bw_playing_ && !host_playing_now)) {
        halt_all_playback_on_host_stop();
        if (linked) {
            last_bw_observed_beat_.store(shm_->bw_song_pos_beats.load(std::memory_order_relaxed), std::memory_order_release);
        }
        snap_playhead_to_anchor();
    }
    prev_bw_playing_ = host_playing_now;

    bool play_now = playing_.load(std::memory_order_acquire);
    bool slaved_to_bw = false;
    bool bw_is_rec = false;
    double cur_bpm = 128.0;
    double cur_beat_start = 0.0;

    if (host_playing_now) {
        // Slave cleanly to Bitwig without double-triggering local standalone playback or leaving
        // local `playing_` armed after Bitwig stops!
        playing_.store(false, std::memory_order_release);
        if (replay_active_.load(std::memory_order_relaxed)) {
            replay_active_.store(false, std::memory_order_release);
            replaying_take_idx_.store(-1, std::memory_order_relaxed);
            replay_progress_.store(0.0f, std::memory_order_relaxed);
        }
        bw_is_rec = (shm_->bw_recording.load(std::memory_order_acquire) != 0u);
        double bw_bpm = shm_->bw_bpm.load(std::memory_order_relaxed);
        double bw_beat = shm_->bw_song_pos_beats.load(std::memory_order_relaxed);
        uint64_t hb_ns = shm_->bw_heartbeat_ns.load(std::memory_order_acquire);
        uint64_t now_ns_val = steady_ns();
        double dt_hb = (now_ns_val > hb_ns)
            ? std::clamp(static_cast<double>(now_ns_val - hb_ns) * 1e-9, 0.0, 0.045)
            : 0.0;
        if (bw_bpm <= 20.0) bw_bpm = std::max(40.0, cached_bpm_.load(std::memory_order_relaxed));
        if (bw_bpm > 20.0) {
            cur_bpm = bw_bpm;
            const uint64_t holdoff_until = user_seek_holdoff_until_ns_.load(std::memory_order_acquire);
            const double hold_beat = holdoff_target_beat_.load(std::memory_order_acquire);
            bool holdoff_active = false;
            if (hold_beat >= 0.0 && now_ns_val < holdoff_until) {
                if (bw_beat >= hold_beat - 0.12 && bw_beat <= hold_beat + 0.65) {
                    user_seek_holdoff_until_ns_.store(0ULL, std::memory_order_release);
                    holdoff_target_beat_.store(-1.0, std::memory_order_release);
                } else {
                    holdoff_active = true;
                }
            }
            if (holdoff_active) {
                play_now = false;
                slaved_to_bw = true;
                guide_wav_locked_ = false;
            } else {
                last_bw_observed_beat_.store(bw_beat, std::memory_order_release);
                if (play_start_anchor_beat_.load(std::memory_order_acquire) < 0.0) {
                    play_start_anchor_beat_.store(bw_beat, std::memory_order_release);
                }
                cur_beat_start = bw_beat + dt_hb * (bw_bpm / 60.0);
                double rel_sec = (cur_beat_start - cached_timeline_start_beat_.load(std::memory_order_relaxed)) * (60.0 / bw_bpm);
                if (rel_sec >= 0.0) {
                    playhead_.store(static_cast<int64_t>(std::round(rel_sec * SAMPLE_RATE)), std::memory_order_relaxed);
                }
                play_now = true;
                slaved_to_bw = true;
            }
        }
    }

    // Smooth click-free fade-out whenever active playback transitions playing -> stopped locally too
    if (prev_play_active_ && !play_now && stop_fade_samples_ <= 0) {
        if (std::fabs(last_out_l_) > 1e-5f || std::fabs(last_out_r_) > 1e-5f) {
            stop_fade_l_ = last_out_l_;
            stop_fade_r_ = last_out_r_;
            stop_fade_total_ = 240;
            stop_fade_samples_ = stop_fade_total_;
            stop_fade_active_.store(true, std::memory_order_release);
        }
        guide_voice_.reset();
        lead_ref_voice_.reset();
        guide_wav_locked_ = false;
        guide_wav_xfade_rem_ = 0;
        last_guide_wav_ptr_ = nullptr;
        last_guide_wav_sample_ = 0.0f;
        guide_wav_last_beat_ = -1e9;
        guide_master_gain_ = 0.0f;
        guide_ramp_initialized_ = false;
    }
    prev_play_active_ = play_now;

    // Clean Monitoring Split: in SingGuide OR while Bitwig is recording / pre-rolling, NEVER push to CLAP out_ring!
    const bool bw_in_preroll = slaved_to_bw && bw_pre_roll();
    const bool allow_clap_out_ring = linked && !sing_guide_mode && !bw_is_rec && !bw_in_preroll;

    if (!play_now) {
        if (shm_ && !allow_clap_out_ring) {
            if (shm_->app_streaming_to_clap.exchange(0u, std::memory_order_release) != 0u) {
                shm_->ring_read.store(shm_->ring_write.load(std::memory_order_relaxed), std::memory_order_release);
            }
        }
        float pk = 0.0f;
        if (stop_fade_samples_ > 0) {
            const float inv_tot = 1.0f / static_cast<float>(std::max(1, stop_fade_total_));
            for (int i = 0; i < frames && stop_fade_samples_ > 0; ++i) {
                --stop_fade_samples_;
                float g = static_cast<float>(stop_fade_samples_) * inv_tot;
                float fl = stop_fade_l_ * g;
                float fr = stop_fade_r_ * g;
                out_interleaved[i * 2 + 0] += fl;
                out_interleaved[i * 2 + 1] += fr;
                pk = std::max(pk, std::max(std::abs(fl), std::abs(fr)));
            }
            if (stop_fade_samples_ <= 0) {
                stop_fade_l_ = 0.0f;
                stop_fade_r_ = 0.0f;
                last_out_l_ = 0.0f;
                last_out_r_ = 0.0f;
                stop_fade_active_.store(false, std::memory_order_release);
            }
        } else {
            last_out_l_ = 0.0f;
            last_out_r_ = 0.0f;
            stop_fade_active_.store(false, std::memory_order_release);
        }
        bool had_preview = false;
        bool had_replay = false;
        if (replay_active_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> rlk(replay_mutex_, std::try_to_lock);
            if (rlk.owns_lock() && !replay_buf_.empty()) {
                had_replay = true;
                for (int i = 0; i < frames; ++i) {
                    if (replay_pos_ < replay_buf_.size()) {
                        float s = replay_buf_[replay_pos_++] * 0.85f;
                        out_interleaved[i * 2 + 0] += s;
                        out_interleaved[i * 2 + 1] += s;
                        pk = std::max(pk, std::abs(out_interleaved[i * 2 + 0]));
                    } else {
                        replay_active_.store(false, std::memory_order_release);
                        replaying_take_idx_.store(-1, std::memory_order_relaxed);
                        replay_progress_.store(1.0f, std::memory_order_relaxed);
                        break;
                    }
                }
                if (replay_active_.load(std::memory_order_relaxed)) {
                    replay_progress_.store(
                        static_cast<float>(replay_pos_) / static_cast<float>(std::max<size_t>(1, replay_buf_.size())),
                        std::memory_order_relaxed);
                }
            }
        }
        {
            std::unique_lock<std::mutex> plk(preview_mutex_, std::try_to_lock);
            if (plk.owns_lock() && preview_active_) {
                had_preview = true;
                for (int i = 0; i < frames; ++i) {
                    if (preview_pos_ < preview_buf_.size()) {
                        float s = preview_buf_[preview_pos_++] * 0.78f;
                        out_interleaved[i * 2 + 0] += s;
                        out_interleaved[i * 2 + 1] += s;
                        pk = std::max(pk, std::abs(out_interleaved[i * 2 + 0]));
                    } else {
                        preview_active_ = false;
                        preview_active_atomic_.store(false, std::memory_order_release);
                        break;
                    }
                }
            }
        }
        if (had_preview || had_replay) {
            // Pitch previews & take replays always play directly out of local SDL3 stereo output
            // (never set app_streaming_to_clap solely for had_preview, never mute SDL3!)
            if (shm_) {
                shm_->app_streaming_to_clap.store(0u, std::memory_order_release);
            }
            meter_l_.store(pk, std::memory_order_relaxed);
            meter_r_.store(pk, std::memory_order_relaxed);
            phase_corr_.store(1.0f, std::memory_order_relaxed);
        } else {
            if (shm_ && shm_->app_streaming_to_clap.exchange(0u, std::memory_order_release) != 0u) {
                shm_->ring_read.store(shm_->ring_write.load(std::memory_order_relaxed), std::memory_order_release);
            }
            meter_l_.store(meter_l_.load(std::memory_order_relaxed) * 0.85f, std::memory_order_relaxed);
            meter_r_.store(meter_r_.load(std::memory_order_relaxed) * 0.85f, std::memory_order_relaxed);
        }
        return;
    }

    if (!snap) return;

    cached_bpm_.store(snap->bpm, std::memory_order_relaxed);
    cached_timeline_start_beat_.store(snap->timeline_start_beat, std::memory_order_relaxed);
    if (!slaved_to_bw) {
        cur_bpm = snap->bpm;
        double sec = static_cast<double>(playhead_.load(std::memory_order_relaxed)) / static_cast<double>(SAMPLE_RATE);
        cur_beat_start = snap->timeline_start_beat + sec * (cur_bpm / 60.0);
    }

    const size_t bg_frames = (snap->backing_l && !snap->backing_l->empty())
        ? std::min(snap->backing_l->size(), snap->backing_r ? snap->backing_r->size() : 0u)
        : (snap->backing_audio ? snap->backing_audio->size() : 0u);
    int64_t max_len = static_cast<int64_t>(snap->max_len);

    // Strictly lock *sess_mutex_ with try_to_lock ONLY when SingGuide needs live VocalLayer* pointers!
    // AlignLanes / SwipeComp / PitchBlobs render 100% lock-free from immutable AudioPlaybackSnapshot.
    std::unique_lock<std::mutex> sg_lk;
    const VocalLayer* active_layer = nullptr;
    const VocalLayer* lead_layer = nullptr;
    bool have_sg_session = false;
    if (sing_guide_mode) {
        sg_lk = std::unique_lock<std::mutex>(*sess_mutex_, std::try_to_lock);
        if (sg_lk.owns_lock()) {
            have_sg_session = true;
            active_layer = session_->vocal_guide.active_layer();
            lead_layer = session_->vocal_guide.find_layer(session_->vocal_guide.active_variation_id, "lead");
            if (active_layer) {
                double max_beat = 0.0;
                for (const auto& ph : active_layer->phrases) {
                    for (const auto& syl : ph.syllables) {
                        max_beat = std::max(max_beat, syl.p_center_beat + syl.duration_beats + 1.0);
                    }
                    max_beat = std::max(max_beat, static_cast<double>(ph.bar - 1) * 4.0 + ph.bars * 4.0);
                }
                if (max_beat > snap->timeline_start_beat) {
                    double dur_sec = (max_beat - snap->timeline_start_beat) * (60.0 / cur_bpm);
                    max_len = std::max<int64_t>(max_len, static_cast<int64_t>(std::ceil(dur_sec * SAMPLE_RATE)));
                }
                if (!active_layer->guide_vocal_audio.empty()) {
                    double wb = (active_layer->guide_vocal_bpm > 20.0) ? active_layer->guide_vocal_bpm : cur_bpm;
                    double gv_end_beat = active_layer->guide_vocal_start_beat +
                        (static_cast<double>(active_layer->guide_vocal_audio.size()) / static_cast<double>(SAMPLE_RATE)) * (wb / 60.0);
                    if (gv_end_beat > snap->timeline_start_beat) {
                        double dur_sec = (gv_end_beat - snap->timeline_start_beat) * (60.0 / cur_bpm);
                        max_len = std::max<int64_t>(max_len, static_cast<int64_t>(std::ceil(dur_sec * SAMPLE_RATE)));
                    }
                }
            }
        }
    }

    if (max_len <= 0 && !slaved_to_bw && (!sing_guide_mode || have_sg_session)) {
        playing_.store(false, std::memory_order_release);
        return;
    }

    int64_t pos = playhead_.load(std::memory_order_relaxed);
    const int64_t pos_start = pos;
    uint32_t seek_g = playhead_seek_gen_.load(std::memory_order_acquire);
    const bool seek_occurred = (seek_g != last_seek_gen_);
    if (seek_occurred || slaved_to_bw) {
        playhead_frac_ = static_cast<double>(pos);
        last_seek_gen_ = seek_g;
        if (seek_occurred) {
            last_cue_phrase_idx_.store(-999, std::memory_order_relaxed);
            if (guide_wav_locked_) {
                guide_wav_xfade_prev_ = last_guide_wav_sample_;
                guide_wav_xfade_rem_ = GUIDE_WAV_XFADE_LEN;
            }
            guide_wav_locked_ = false;
        }
    }
    const double eff_speed = slaved_to_bw
        ? 1.0
        : std::clamp(static_cast<double>(practice_speed_.load(std::memory_order_relaxed)), 0.5, 1.5);
    const bool click_enabled = pre_roll_click_enabled_.load(std::memory_order_relaxed);
    const int sig_num = std::max(1, snap->time_sig_num);

    // Initialize standalone 4-beat count-in if triggered
    int pend_ci = count_in_pending_beats_.exchange(0, std::memory_order_acq_rel);
    if (!slaved_to_bw && pend_ci > 0) {
        count_in_total_beats_ = pend_ci;
        double beat_samps = (60.0 / std::max(40.0, cur_bpm * eff_speed)) * static_cast<double>(SAMPLE_RATE);
        count_in_samples_left_ = static_cast<int64_t>(std::llround(beat_samps * static_cast<double>(pend_ci)));
        count_in_active_.store(true, std::memory_order_release);
        last_click_beat_ = -999999;
    } else if (slaved_to_bw && count_in_active_.load(std::memory_order_relaxed)) {
        count_in_samples_left_ = 0;
        count_in_active_.store(false, std::memory_order_release);
        count_in_beat_idx_.store(-1, std::memory_order_relaxed);
    }

    auto trigger_click = [&](bool accent_beat1) {
        click_freq_hz_ = accent_beat1 ? 1200.0f : 880.0f;
        click_phase_ = 0.0f;
        click_total_samples_ = 864; // 18 ms crisp woody tick @ 48 kHz
        click_samples_left_ = click_total_samples_;
    };
    auto tick_click = [&]() -> float {
        if (click_samples_left_ <= 0) return 0.0f;
        int elapsed = click_total_samples_ - click_samples_left_;
        --click_samples_left_;
        float t = static_cast<float>(elapsed) / static_cast<float>(SAMPLE_RATE);
        float env = std::exp(-t / 0.0045f);
        if (elapsed < 24) env *= static_cast<float>(elapsed) / 24.0f; // 0.5 ms de-pop attack
        click_phase_ += 2.0f * PI_F * click_freq_hz_ / static_cast<float>(SAMPLE_RATE);
        if (click_phase_ > 2.0f * PI_F) click_phase_ -= 2.0f * PI_F;
        return 0.32f * env * std::sin(click_phase_);
    };

    bool do_loop = loop_enabled_.load(std::memory_order_relaxed);
    int64_t l_start = loop_start_.load(std::memory_order_relaxed);
    int64_t l_end = loop_end_.load(std::memory_order_relaxed);
    if (do_loop && l_end <= l_start) do_loop = false;

    // Never double local backing bed when Bitwig transport is rolling (slaved_to_bw == true)!
    const bool mix_backing = (!slaved_to_bw && !snap->backing_muted && bg_frames > 0 && !snap->any_solo);
    const bool bg_is_stereo = (snap->backing_l && !snap->backing_l->empty() &&
                               snap->backing_r && snap->backing_r->size() >= bg_frames);
    const float backing_g = mix_backing ? std::pow(10.0f, std::clamp(snap->backing_gain_db, -36.0f, 12.0f) / 20.0f) : 0.0f;

    // Ignore comp_solo outside SwipeComp (or when comp is disabled / empty)
    const bool use_comp_solo = (snap->view_mode == ViewMode::SwipeComp) && snap->comp_enabled &&
                               snap->comp_solo && snap->master_comp_audio && !snap->master_comp_audio->empty();
    // Multi-take headroom scaling (1 / sqrt(N)) so 4-11 concurrent takes never slam tanh into fuzz
    int unmuted_matching_count = 0;
    for (const auto& t : snap->takes) {
        if (t.muted) continue;
        if (snap->any_solo && !t.solo) continue;
        ++unmuted_matching_count;
    }
    const float ens_scale = (unmuted_matching_count >= 2)
        ? (1.0f / std::sqrt(static_cast<float>(unmuted_matching_count)))
        : 1.0f;

    // Lock-free atomic Guide Synth & Hear Lead configuration (-24..+12 dB)
    const bool hear_lead_on = hear_lead_active_.load(std::memory_order_acquire);
    const GuideSynthMode eff_guide_mode = static_cast<GuideSynthMode>(
        guide_synth_mode_.load(std::memory_order_acquire));
    const bool guide_pitch_enabled = sing_guide_mode && have_sg_session && active_layer && hear_lead_on &&
                                     (eff_guide_mode != GuideSynthMode::Off);
    if (!sing_guide_mode) {
        if (guide_ramp_initialized_) {
            guide_voice_.reset();
            lead_ref_voice_.reset();
            cue_voice_.reset();
            guide_master_gain_ = 0.0f;
            guide_ramp_initialized_ = false;
        }
    } else if (!guide_ramp_initialized_) {
        guide_master_gain_ = guide_pitch_enabled ? 1.0f : 0.0f;
        guide_ramp_initialized_ = true;
    }
    const float eff_guide_db = (guide_gain_override_.load(std::memory_order_acquire) || !have_sg_session)
        ? guide_gain_db_.load(std::memory_order_relaxed)
        : session_->vocal_guide.guide_gain_db;
    const float guide_gain = std::pow(10.0f, std::clamp(eff_guide_db, -24.0f, 12.0f) / 20.0f);
    // Hysteresis Schmitt-trigger auto_duck calibrated to house_friendly_moderate vocals
    constexpr float DUCK_OPEN_RMS  = 0.0200f; // -34 dBFS (catches soft moderate chest consonants)
    constexpr float DUCK_CLOSE_RMS = 0.0112f; // -39 dBFS (5 dB hysteresis band, zero pumping!)
    constexpr int   DUCK_HOLD_SAMPS = static_cast<int>(0.160f * static_cast<float>(SAMPLE_RATE));
    constexpr float DUCK_ATK_COEFF = 1.0f / (0.030f * static_cast<float>(SAMPLE_RATE));
    constexpr float DUCK_REL_COEFF = 1.0f / (0.360f * static_cast<float>(SAMPLE_RATE));
    const float duck_floor_lin = std::pow(10.0f, std::clamp(have_sg_session ? session_->vocal_guide.guide_duck_floor_db : -10.0f, -24.0f, 0.0f) / 20.0f);
    const float live_rms = pitch_tracker_.live_rms_linear();

    const bool is_non_lead_layer = active_layer && (active_layer->id != "lead" && active_layer->role != "lead");
    const bool is_bounce_layer = is_bounce_layer_role(active_layer);
    const bool is_ooh_pad_layer = is_ooh_pad_layer_role(active_layer);
    // Velvet ooh_ah_pad preview sits softly at -9.5 dB with smooth FormantWarm vowels (no sharp bell ping!)
    const float target_layer_gain = is_ooh_pad_layer ? 0.334965f : 1.0f;
    const GuideSynthTimbre target_layer_timbre = is_ooh_pad_layer
        ? GuideSynthTimbre::FormantWarm
        : (have_sg_session ? session_->vocal_guide.guide_synth_timbre : GuideSynthTimbre::WarmHybrid);
    const HarmonyPreviewMode hmode = (have_sg_session && is_non_lead_layer)
        ? session_->vocal_guide.harmony_preview_mode
        : HarmonyPreviewMode::TargetOnly;
    const bool play_target_voice = (hmode != HarmonyPreviewMode::LeadOnly);
    const bool play_ghost_lead = is_non_lead_layer &&
        (hmode == HarmonyPreviewMode::TargetPlusGhostLead || hmode == HarmonyPreviewMode::LeadOnly);
    const float lead_ref_g = std::pow(10.0f, std::clamp(have_sg_session ? session_->vocal_guide.lead_ref_gain_db : -6.0f, -30.0f, 6.0f) / 20.0f)
        * (is_bounce_layer ? 0.7071f : 1.0f);
    const bool cue_enabled = sing_guide_mode && have_sg_session && active_layer && session_->vocal_guide.cue_tone_enabled &&
        (session_->vocal_guide.cue_tone_mode != "off");
    const float cue_gain_lin = std::pow(10.0f, std::clamp(have_sg_session ? session_->vocal_guide.cue_tone_gain_db : -9.0f, -30.0f, 6.0f) / 20.0f);
    const bool cue_include_root = have_sg_session && (session_->vocal_guide.cue_tone_mode == "root_plus_start");
    float first_target_midi = 0.0f, first_lead_midi = 0.0f;
    double first_target_beat = 0.0, first_lead_beat = 0.0;
    const bool has_first_target = find_first_layer_syllable(active_layer, first_target_midi, first_target_beat);
    const bool has_first_lead = find_first_layer_syllable(lead_layer, first_lead_midi, first_lead_beat);

    const bool hear_lead_ref = guide_pitch_enabled && play_ghost_lead;
    const bool need_lead_ref_lookup = sing_guide_mode && have_sg_session && play_ghost_lead &&
                                      (hear_lead_ref || guide_master_gain_ > 0.0f);

    // Locate best Lead audio buffer (comped Lead -> Lead guide_vocal_audio -> Lead guide take) for Ghost Lead
    const std::vector<float>* lead_audio_ref = nullptr;
    if (need_lead_ref_lookup) {
        for (const auto& lc : session_->comp_by_layer) {
            if (lc.layer_id == "lead" && lc.comp_enabled && !lc.rendered_audio.empty()) {
                lead_audio_ref = &lc.rendered_audio;
                break;
            }
        }
        if (!lead_audio_ref && session_->comp_enabled && !session_->master_comp_audio.empty()) {
            lead_audio_ref = &session_->master_comp_audio;
        }
        if (!lead_audio_ref) {
            for (const auto& tk : session_->takes) {
                if ((tk.layer_id == "lead" || tk.is_guide) && !tk.muted) {
                    const auto& b = tk.rendered_audio.empty() ? tk.raw_audio : tk.rendered_audio;
                    if (!b.empty()) { lead_audio_ref = &b; break; }
                }
            }
        }
        if (!lead_audio_ref && lead_layer && !lead_layer->guide_vocal_audio.empty()) {
            lead_audio_ref = &lead_layer->guide_vocal_audio;
        }
    }

    const double beats_per_sample = (cur_bpm / 60.0) / static_cast<double>(SAMPLE_RATE);
    const double ci_beat_samps = (60.0 / std::max(40.0, cur_bpm * eff_speed)) * static_cast<double>(SAMPLE_RATE);

    float pk_l = 0.0f, pk_r = 0.0f;
    double dot_lr = 0.0, e_l = 1e-12, e_r = 1e-12;
    std::unique_lock<std::mutex> plk(preview_mutex_, std::try_to_lock);

    for (int i = 0; i < frames; ++i) {
        // Per-sample hysteresis Schmitt-trigger duck envelope (zero pumping at -23 dBFS moderate singing!)
        if (eff_guide_mode == GuideSynthMode::AutoDuck) {
            if (live_rms >= DUCK_OPEN_RMS) {
                duck_engaged_ = true;
                duck_hold_samples_ = DUCK_HOLD_SAMPS;
            } else if (duck_engaged_) {
                if (live_rms <= DUCK_CLOSE_RMS) {
                    if (duck_hold_samples_ > 0) --duck_hold_samples_;
                    else duck_engaged_ = false;
                } else {
                    duck_hold_samples_ = DUCK_HOLD_SAMPS;
                }
            }
            const float tgt = duck_engaged_ ? duck_floor_lin : 1.0f;
            duck_env_ += (tgt - duck_env_) * ((tgt < duck_env_) ? DUCK_ATK_COEFF : DUCK_REL_COEFF);
        } else {
            duck_engaged_ = false;
            duck_hold_samples_ = 0;
            duck_env_ += (1.0f - duck_env_) * DUCK_REL_COEFF;
        }

        // Standalone 4-beat count-in before advancing playhead!
        if (!slaved_to_bw && count_in_samples_left_ > 0) {
            int64_t total_ci_samps = static_cast<int64_t>(std::llround(ci_beat_samps * static_cast<double>(count_in_total_beats_)));
            int64_t elapsed_ci = std::max<int64_t>(0, total_ci_samps - count_in_samples_left_);
            int bi = static_cast<int>(std::floor(static_cast<double>(elapsed_ci) / std::max(1.0, ci_beat_samps)));
            count_in_beat_idx_.store(bi, std::memory_order_relaxed);
            if (bi != last_click_beat_) {
                last_click_beat_ = bi;
                if (click_enabled) trigger_click((bi % sig_num) == 0);
            }
            if (cue_enabled && bi != last_ci_cue_beat_) {
                last_ci_cue_beat_ = bi;
                int cue_dur = std::max(4096, static_cast<int>(std::llround(ci_beat_samps * 0.55)));
                if (cue_include_root && bi == std::max(0, count_in_total_beats_ - 2)) {
                    cue_voice_.trigger(fold_root_to_chest_midi(snap->key_root_pc), cue_gain_lin * 0.50f, cue_dur);
                } else if (bi == std::max(0, count_in_total_beats_ - 1) && has_first_target) {
                    if (hmode == HarmonyPreviewMode::IntervalCue && has_first_lead) {
                        cue_voice_.trigger_interval(first_lead_midi, first_target_midi, cue_gain_lin,
                                                    cue_dur / 2, static_cast<int>(std::llround(ci_beat_samps * 0.45)));
                    } else {
                        cue_voice_.trigger(first_target_midi, cue_gain_lin, cue_dur);
                    }
                }
            }
            float cs = tick_click();
            float qs = (cue_enabled && !duck_engaged_) ? cue_voice_.tick(static_cast<float>(SAMPLE_RATE)) : 0.0f;
            float mix_s = cs + qs;
            out_interleaved[i * 2 + 0] = mix_s;
            out_interleaved[i * 2 + 1] = mix_s;
            pk_l = std::max(pk_l, std::abs(mix_s));
            pk_r = std::max(pk_r, std::abs(mix_s));
            --count_in_samples_left_;
            if (count_in_samples_left_ <= 0) {
                count_in_active_.store(false, std::memory_order_release);
                count_in_beat_idx_.store(-1, std::memory_order_relaxed);
                last_click_beat_ = -999999;
                last_ci_cue_beat_ = -999;
            }
            continue;
        }

        if (!slaved_to_bw) {
            pos = static_cast<int64_t>(std::llround(playhead_frac_));
            if (do_loop && pos >= l_end) {
                pos = l_start;
                playhead_frac_ = static_cast<double>(l_start);
                last_cue_phrase_idx_.store(-999, std::memory_order_relaxed);
            }
            if (!do_loop && max_len > 0 && pos >= max_len) {
                playing_.store(false, std::memory_order_release);
                break;
            }
        }

        const double sdl_lead_beats = (slaved_to_bw && sing_guide_mode)
            ? (static_cast<double>(std::clamp(sdl_queued_before_frames_.load(std::memory_order_relaxed), 0, 8192)) * beats_per_sample)
            : 0.0;
        double beat_now = slaved_to_bw
            ? (cur_beat_start + sdl_lead_beats + static_cast<double>(i) * beats_per_sample)
            : (snap->timeline_start_beat + playhead_frac_ * beats_per_sample);

        float sum_l = 0.0f, sum_r = 0.0f;

        // Bitwig Pre-Roll Count-In Click + Starting-Pitch Cue Tone (headphones only)
        if (bw_in_preroll) {
            int bi = static_cast<int>(std::floor(beat_now));
            int mod_b = ((bi % sig_num) + sig_num) % sig_num;
            if (click_enabled && bi != last_click_beat_) {
                last_click_beat_ = bi;
                trigger_click(mod_b == 0);
            }
            if (cue_enabled && bi != last_preroll_cue_beat_) {
                last_preroll_cue_beat_ = bi;
                int cue_dur = std::max(4096, static_cast<int>(std::llround(ci_beat_samps * 0.55)));
                if (cue_include_root && mod_b == std::max(0, sig_num - 2)) {
                    cue_voice_.trigger(fold_root_to_chest_midi(snap->key_root_pc), cue_gain_lin * 0.50f, cue_dur);
                } else if (mod_b == std::max(0, sig_num - 1) && has_first_target) {
                    if (hmode == HarmonyPreviewMode::IntervalCue && has_first_lead) {
                        cue_voice_.trigger_interval(first_lead_midi, first_target_midi, cue_gain_lin,
                                                    cue_dur / 2, static_cast<int>(std::llround(ci_beat_samps * 0.45)));
                    } else {
                        cue_voice_.trigger(first_target_midi, cue_gain_lin, cue_dur);
                    }
                }
            }
        } else if (!bw_in_preroll && slaved_to_bw) {
            last_click_beat_ = -999999;
            last_preroll_cue_beat_ = -999999;
        }
        if (click_samples_left_ > 0) {
            float cs = tick_click();
            sum_l += cs;
            sum_r += cs;
        }

        if (sing_guide_mode) {
            // Inter-phrase rest starting-pitch cue (fires 1.0b before post-rest entries, ducked -3 dB!)
            if (cue_enabled && !bw_in_preroll) {
                int c_pi = -1;
                float c_midi = 0.0f;
                double c_sb = 0.0;
                if (find_upcoming_phrase_cue(active_layer, beat_now, c_pi, c_midi, c_sb) && c_pi != last_cue_phrase_idx_.load(std::memory_order_relaxed)) {
                    last_cue_phrase_idx_.store(c_pi, std::memory_order_relaxed);
                    int cue_dur = std::max(4096, static_cast<int>(std::llround(ci_beat_samps * 0.55)));
                    if (hmode == HarmonyPreviewMode::IntervalCue && lead_layer) {
                        float lm = c_midi; int lv = 0; bool lvib = false;
                        if (lookup_layer_syllable_at_beat(lead_layer, c_sb, lm, lv, lvib)) {
                            cue_voice_.trigger_interval(lm, c_midi, cue_gain_lin * 0.7071f,
                                                        cue_dur / 2, static_cast<int>(std::llround(ci_beat_samps * 0.40)));
                        } else {
                            cue_voice_.trigger(c_midi, cue_gain_lin * 0.7071f, cue_dur);
                        }
                    } else {
                        cue_voice_.trigger(c_midi, cue_gain_lin * 0.7071f, cue_dur);
                    }
                }
            }
            // Full mute cue_voice_ whenever Schmitt trigger duck_engaged_ is hot!
            if (cue_enabled) {
                float qs = cue_voice_.tick(static_cast<float>(SAMPLE_RATE));
                if (!duck_engaged_) {
                    sum_l += qs;
                    sum_r += qs;
                }
            }

            // Click-free 5 ms (240 samples @ 48 kHz) master mute/unmute ramp for Hear Lead / Guide Synth
            constexpr float GUIDE_RAMP_STEP = 1.0f / 240.0f;
            if (guide_pitch_enabled) {
                guide_master_gain_ = std::min(1.0f, guide_master_gain_ + GUIDE_RAMP_STEP);
            } else if (guide_master_gain_ > 0.0f) {
                guide_master_gain_ = std::max(0.0f, guide_master_gain_ - GUIDE_RAMP_STEP);
                if (guide_master_gain_ <= 0.0f) {
                    guide_master_gain_ = 0.0f;
                    guide_voice_.reset();
                    lead_ref_voice_.reset();
                }
            }

            if (guide_master_gain_ > 0.0f) {
                const float g_scale = guide_gain * guide_master_gain_;
                // Equal-power micro-panning when TargetPlusGhostLead separates Lead (-0.25) & Target (+0.25)!
                const bool micro_pan = (hmode == HarmonyPreviewMode::TargetPlusGhostLead);
                const float tgt_ang = ((micro_pan ? 0.25f : 0.0f) + 1.0f) * 0.25f * PI_F;
                const float tgt_gl = std::cos(tgt_ang);
                const float tgt_gr = std::sin(tgt_ang);
                const float lead_ang = ((micro_pan ? -0.25f : 0.0f) + 1.0f) * 0.25f * PI_F;
                const float lead_gl = std::cos(lead_ang);
                const float lead_gr = std::sin(lead_ang);

                // 1. Sample-Accurate SungVocal Soft-PLL Playback OR Legato Formant Guide Synth!
                if (active_layer && play_target_voice) {
                    const bool want_sung_vocal = (target_layer_timbre == GuideSynthTimbre::SungVocal) &&
                                                 !active_layer->guide_vocal_audio.empty();
                    if (want_sung_vocal) {
                        const bool use_stretched = (!slaved_to_bw &&
                                                    std::fabs(eff_speed - 1.0) > 0.01 &&
                                                    std::fabs(active_layer->guide_vocal_speed_cached - static_cast<float>(eff_speed)) <= 0.005f &&
                                                    !active_layer->guide_vocal_stretched.empty());
                        const auto& gv_buf = use_stretched ? active_layer->guide_vocal_stretched
                                                           : active_layer->guide_vocal_audio;
                        const double gv_len = static_cast<double>(gv_buf.size());
                        const float* gv_ptr = gv_buf.data();
                        const double wav_bpm = (active_layer->guide_vocal_bpm > 20.0)
                            ? active_layer->guide_vocal_bpm
                            : cur_bpm;
                        const double eff_wav_bpm = use_stretched ? (wav_bpm * eff_speed) : wav_bpm;
                        const double target_pos = (beat_now - active_layer->guide_vocal_start_beat) *
                            (60.0 / std::max(20.0, eff_wav_bpm)) * static_cast<double>(SAMPLE_RATE);
                        const double base_rate = use_stretched ? (cur_bpm / std::max(20.0, wav_bpm))
                                                               : (eff_speed * (cur_bpm / std::max(20.0, wav_bpm)));
                        const bool loop_wrapped = (guide_wav_last_beat_ > -1e8 && beat_now < guide_wav_last_beat_ - 0.50);
                        const double err_samps = target_pos - guide_wav_cursor_;
                        const bool large_err = (std::fabs(err_samps) >
                            (guide_wav_locked_ ? 0.120 : 0.030) * static_cast<double>(SAMPLE_RATE));

                        if (!guide_wav_locked_ || last_guide_wav_ptr_ != gv_ptr || loop_wrapped || large_err) {
                            if (guide_wav_locked_) {
                                guide_wav_xfade_prev_ = last_guide_wav_sample_;
                                guide_wav_xfade_rem_ = GUIDE_WAV_XFADE_LEN;
                            }
                            guide_wav_cursor_ = target_pos;
                            last_guide_wav_ptr_ = gv_ptr;
                            guide_wav_locked_ = true;
                            guide_wav_slew_ = 1.0f;
                        } else {
                            // Gentle ±0.6% soft-PLL slew to absorb PipeWire/Bitwig jitter with zero pitch wobble!
                            double slew = std::clamp(1.0 + err_samps / (0.18 * static_cast<double>(SAMPLE_RATE)),
                                                     0.994, 1.006);
                            guide_wav_slew_ = static_cast<float>(slew);
                        }
                        guide_wav_last_beat_ = beat_now;

                        float raw_s = 0.0f;
                        if (guide_pitch_enabled && guide_wav_cursor_ >= 0.0 && guide_wav_cursor_ < gv_len - 1.0) {
                            size_t i0 = static_cast<size_t>(std::floor(guide_wav_cursor_));
                            float frac = static_cast<float>(guide_wav_cursor_ - static_cast<double>(i0));
                            raw_s = gv_ptr[i0] * (1.0f - frac) + gv_ptr[i0 + 1] * frac;
                        }
                        if (guide_wav_xfade_rem_ > 0) {
                            float u = 1.0f - static_cast<float>(guide_wav_xfade_rem_) / static_cast<float>(GUIDE_WAV_XFADE_LEN);
                            float w = 0.5f * (1.0f - std::cos(PI_F * u));
                            raw_s = guide_wav_xfade_prev_ * (1.0f - w) + raw_s * w;
                            --guide_wav_xfade_rem_;
                        }
                        last_guide_wav_sample_ = raw_s;
                        guide_wav_cursor_ += base_rate * static_cast<double>(guide_wav_slew_);
                        float gs = raw_s * duck_env_ * g_scale * target_layer_gain;
                        sum_l += gs * tgt_gl;
                        sum_r += gs * tgt_gr;
                    } else {
                        LegatoSyllableQuery lq = guide_pitch_enabled
                            ? query_layer_syllable_legato(active_layer, beat_now)
                            : LegatoSyllableQuery{};
                        GuideSynthTimbre eff_t = (target_layer_timbre == GuideSynthTimbre::SungVocal)
                            ? GuideSynthTimbre::WarmHybrid
                            : target_layer_timbre;
                        float gs = guide_voice_.tick(lq.active, lq.midi, lq.vowel_id, lq.vibrato,
                                                     eff_t, 1.0f, static_cast<float>(SAMPLE_RATE),
                                                     lq.is_phrase_start, lq.is_new_word, lq.is_stressed)
                                   * duck_env_ * g_scale * target_layer_gain;
                        sum_l += gs * tgt_gl;
                        sum_r += gs * tgt_gr;
                    }
                }
                // 2. Ghost Lead reference (harmony / bounce modes) — ALSO hysteresis-ducked & micro-panned!
                if (play_ghost_lead) {
                    if (lead_audio_ref && pos >= 0 && pos < static_cast<int64_t>(lead_audio_ref->size())) {
                        float ls = (*lead_audio_ref)[static_cast<size_t>(pos)] * lead_ref_g * duck_env_ * g_scale;
                        sum_l += ls * lead_gl;
                        sum_r += ls * lead_gr;
                    } else if (lead_layer && !is_bounce_layer) {
                        LegatoSyllableQuery lq = guide_pitch_enabled
                            ? query_layer_syllable_legato(lead_layer, beat_now)
                            : LegatoSyllableQuery{};
                        float ls = lead_ref_voice_.tick(lq.active, lq.midi, lq.vowel_id, lq.vibrato,
                                                        GuideSynthTimbre::WarmHybrid,
                                                        1.0f, static_cast<float>(SAMPLE_RATE),
                                                        lq.is_phrase_start, lq.is_new_word, lq.is_stressed)
                                   * duck_env_ * g_scale * lead_ref_g;
                        sum_l += ls * lead_gl;
                        sum_r += ls * lead_gr;
                    }
                }
            }
        } else {
            // Post-tracking audition (COMP / ALIGN / PITCH) — 100% lock-free from AudioPlaybackSnapshot!
            mix_snapshot_post_tracking_sample(*snap, pos, use_comp_solo, ens_scale, sum_l, sum_r);
        }

        // Mix standalone stereo Backing Instrumental Reference Track (auto-muted when slaved_to_bw == true, NEVER exported!)
        if (mix_backing) {
            int64_t bg_pos = (snap->backing_start_beat > 0.0)
                ? static_cast<int64_t>(std::llround(((beat_now - snap->backing_start_beat) * (60.0 / cur_bpm)) * static_cast<double>(SAMPLE_RATE)))
                : pos;
            if (bg_pos >= 0 && static_cast<size_t>(bg_pos) < bg_frames) {
                if (bg_is_stereo) {
                    sum_l += (*snap->backing_l)[static_cast<size_t>(bg_pos)] * backing_g;
                    sum_r += (*snap->backing_r)[static_cast<size_t>(bg_pos)] * backing_g;
                } else if (snap->backing_audio) {
                    float bs = (*snap->backing_audio)[static_cast<size_t>(bg_pos)] * backing_g * 0.7071f;
                    sum_l += bs;
                    sum_r += bs;
                }
            }
        }

        // Clean soft-clip safety limiter at -1.0 dBFS (~0.89125 linear) so +12 dB never clips harshly
        constexpr float LIM_CEIL = 0.89125f;
        sum_l = LIM_CEIL * std::tanh(sum_l / LIM_CEIL);
        sum_r = LIM_CEIL * std::tanh(sum_r / LIM_CEIL);

        out_interleaved[i * 2 + 0] = sum_l;
        out_interleaved[i * 2 + 1] = sum_r;
        last_out_l_ = sum_l;
        last_out_r_ = sum_r;

        pk_l = std::max(pk_l, std::abs(sum_l));
        pk_r = std::max(pk_r, std::abs(sum_r));
        dot_lr += static_cast<double>(sum_l) * static_cast<double>(sum_r);
        e_l += static_cast<double>(sum_l) * static_cast<double>(sum_l);
        e_r += static_cast<double>(sum_r) * static_cast<double>(sum_r);
        if (!slaved_to_bw) {
            playhead_frac_ += eff_speed;
            pos = static_cast<int64_t>(std::llround(playhead_frac_));
        } else {
            ++pos;
        }
    }

    if (!slaved_to_bw) {
        playhead_.store(static_cast<int64_t>(std::llround(playhead_frac_)), std::memory_order_relaxed);
    }

    // Clean Zero-Doubling Monitoring Split:
    //   - During SingGuide OR recording: keep local SDL3/PipeWire stereo output UNMUTED (guide/click) and force out_ring OFF!
    //   - Outside SingGuide when Bitwig is playing:
    //       * If PROC has active processed/comped/edited replacement audio: stream cleanly to CLAP (100% replace!) & mute SDL3!
    //       * If RAW bypass or unedited takes: set app_streaming_to_clap=0 AND mute SDL3 so Bitwig plays 100% pure dry!
    //   - Live pitch previews (preview_buf_) always render directly to local SDL3 AFTER this split so they are
    //     100% audible in both Guide & Sing and Tune Vocal without doubling Bitwig or setting app_streaming_to_clap!
    const bool wants_clap_stream = allow_clap_out_ring && (!slaved_to_bw || snap->has_audition_replacement);
    if (wants_clap_stream && shm_) {
        if (slaved_to_bw) {
            // Single-producer glitch-free out_ring cushion (1536..2560 frames ~32..53 ms ahead of Bitwig ring_read)
            // so PipeWire's 21 ms burst clock never starves Bitwig's 5 ms audio clock — zero cross-thread race!
            constexpr uint32_t CUSHION_LOW = 1536u;
            constexpr uint32_t CUSHION_HIGH = 2560u;
            constexpr float LIM_CEIL = 0.89125f;
            uint32_t w = shm_->ring_write.load(std::memory_order_relaxed);
            uint32_t r = shm_->ring_read.load(std::memory_order_acquire);
            uint32_t avail = w - r;
            if (seek_occurred || avail > ALIGN_RING_FRAMES) {
                r = w;
                avail = 0u;
                shm_->ring_read.store(w, std::memory_order_release);
            }
            if (avail < CUSHION_LOW) {
                const uint32_t max_fill = (ALIGN_RING_FRAMES > avail + 64u) ? (ALIGN_RING_FRAMES - avail - 64u) : 0u;
                const uint32_t fill = std::min<uint32_t>(CUSHION_HIGH - avail, max_fill);
                uint32_t written = 0u;
                if (avail == 0u) {
                    const uint32_t first_n = std::min<uint32_t>(static_cast<uint32_t>(frames), fill);
                    for (uint32_t i = 0u; i < first_n; ++i) {
                        uint32_t idx = (w + i) % ALIGN_RING_FRAMES;
                        shm_->ring_l[idx] = out_interleaved[i * 2u + 0u];
                        shm_->ring_r[idx] = out_interleaved[i * 2u + 1u];
                    }
                    written = first_n;
                }
                const bool bw_loop = (shm_->bw_looping.load(std::memory_order_relaxed) != 0u);
                int64_t bw_loop_s = 0;
                int64_t bw_loop_e = 0;
                if (bw_loop && cur_bpm > 20.0) {
                    const double lb0 = shm_->bw_loop_start_beats.load(std::memory_order_relaxed);
                    const double lb1 = shm_->bw_loop_end_beats.load(std::memory_order_relaxed);
                    if (lb1 > lb0) {
                        const double spb_bw = 60.0 / cur_bpm;
                        bw_loop_s = static_cast<int64_t>(std::llround((lb0 - snap->timeline_start_beat) * spb_bw * SAMPLE_RATE));
                        bw_loop_e = static_cast<int64_t>(std::llround((lb1 - snap->timeline_start_beat) * spb_bw * SAMPLE_RATE));
                    }
                }
                int64_t fill_pos = pos_start + static_cast<int64_t>(avail + written);
                while (written < fill) {
                    if (bw_loop && bw_loop_e > bw_loop_s && fill_pos >= bw_loop_e) {
                        fill_pos = bw_loop_s + ((fill_pos - bw_loop_s) % (bw_loop_e - bw_loop_s));
                    }
                    float fl = 0.0f, fr = 0.0f;
                    mix_snapshot_post_tracking_sample(*snap, fill_pos, use_comp_solo, ens_scale, fl, fr);
                    fl = LIM_CEIL * std::tanh(fl / LIM_CEIL);
                    fr = LIM_CEIL * std::tanh(fr / LIM_CEIL);
                    uint32_t idx = (w + written) % ALIGN_RING_FRAMES;
                    shm_->ring_l[idx] = fl;
                    shm_->ring_r[idx] = fr;
                    ++written;
                    ++fill_pos;
                }
                if (written > 0u) {
                    shm_->ring_write.store(w + written, std::memory_order_release);
                }
            }
            shm_->app_streaming_to_clap.store(1u, std::memory_order_release);
        } else {
            uint32_t w = shm_->ring_write.load(std::memory_order_relaxed);
            for (int i = 0; i < frames; ++i) {
                uint32_t idx = (w + static_cast<uint32_t>(i)) % ALIGN_RING_FRAMES;
                shm_->ring_l[idx] = out_interleaved[i * 2 + 0];
                shm_->ring_r[idx] = out_interleaved[i * 2 + 1];
            }
            shm_->ring_write.store(w + static_cast<uint32_t>(frames), std::memory_order_release);
            shm_->app_streaming_to_clap.store(1u, std::memory_order_release);
        }
        // Always mute local SDL3 when streaming into CLAP so audio NEVER plays twice!
        std::memset(out_interleaved, 0, static_cast<size_t>(frames) * 2 * sizeof(float));
    } else {
        if (shm_ && shm_->app_streaming_to_clap.exchange(0u, std::memory_order_release) != 0u) {
            shm_->ring_read.store(shm_->ring_write.load(std::memory_order_relaxed), std::memory_order_release);
        }
        if (slaved_to_bw && !sing_guide_mode) {
            // Pure Bitwig dry passthrough — mute SDL3 dry mix so Bitwig + SDL3 NEVER double!
            std::memset(out_interleaved, 0, static_cast<size_t>(frames) * 2 * sizeof(float));
        }
    }

    // Mix single-blob / guide-note live pitch audition directly onto local SDL3 stereo output
    if (plk.owns_lock() && preview_active_) {
        constexpr float LIM_CEIL = 0.89125f;
        for (int i = 0; i < frames; ++i) {
            if (preview_pos_ < preview_buf_.size()) {
                float ps = preview_buf_[preview_pos_++] * 0.78f;
                float ol = LIM_CEIL * std::tanh((out_interleaved[i * 2 + 0] + ps) / LIM_CEIL);
                float or_ = LIM_CEIL * std::tanh((out_interleaved[i * 2 + 1] + ps) / LIM_CEIL);
                out_interleaved[i * 2 + 0] = ol;
                out_interleaved[i * 2 + 1] = or_;
                pk_l = std::max(pk_l, std::abs(ol));
                pk_r = std::max(pk_r, std::abs(or_));
                dot_lr += static_cast<double>(ol) * static_cast<double>(or_);
                e_l += static_cast<double>(ol) * static_cast<double>(ol);
                e_r += static_cast<double>(or_) * static_cast<double>(or_);
            } else {
                preview_active_ = false;
                preview_active_atomic_.store(false, std::memory_order_release);
                break;
            }
        }
    }

    meter_l_.store(pk_l, std::memory_order_relaxed);
    meter_r_.store(pk_r, std::memory_order_relaxed);
    phase_corr_.store(static_cast<float>(dot_lr / std::sqrt(e_l * e_r)), std::memory_order_relaxed);
}

void AudioPreviewEngine::sdl_audio_cb(void* userdata, SDL_AudioStream* stream,
                                      int additional_amount, int /*total_amount*/) {
    auto* self = static_cast<AudioPreviewEngine*>(userdata);
    if (!self || additional_amount <= 0) return;
    int total_frames = additional_amount / (2 * static_cast<int>(sizeof(float)));
    if (total_frames <= 0) return;
    int remaining = std::min(total_frames, 2048);
    int q_frames = std::max(0, SDL_GetAudioStreamQueued(stream) / static_cast<int>(2 * sizeof(float)));
    float buf[512 * 2];
    while (remaining > 0) {
        self->sdl_queued_before_frames_.store(q_frames, std::memory_order_relaxed);
        int slice = std::min(remaining, 512);
        self->render_stereo_block(buf, slice);
        SDL_PutAudioStreamData(stream, buf, slice * 2 * static_cast<int>(sizeof(float)));
        q_frames += slice;
        self->sdl_queued_after_frames_.store(q_frames, std::memory_order_relaxed);
        self->sdl_last_cb_ns_.store(steady_ns(), std::memory_order_release);
        remaining -= slice;
    }
}

} // namespace nova_align
