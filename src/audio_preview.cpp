#include "audio_preview.h"
#include "dsp_engine.h"
#include "nova_align_brain.h"

#include <SDL3/SDL.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <vector>

namespace nova_align {

namespace {

static constexpr float PI_F = 3.14159265358979323846f;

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

// Query active syllable at `beat` inside `layer`
bool lookup_layer_syllable_at_beat(const VocalLayer* layer, double beat,
                                   float& out_midi, int& out_vowel_id, bool& out_vibrato) {
    if (!layer) return false;
    for (const auto& ph : layer->phrases) {
        for (const auto& syl : ph.syllables) {
            if (syl.midi_pitch <= 12.0f || syl.duration_beats <= 0.0) continue;
            // Lead in by consonant pre-beat offset only marginally for smooth synth glide
            double s0 = syl.p_center_beat;
            double s1 = syl.p_center_beat + syl.duration_beats;
            if (beat >= s0 && beat < s1) {
                out_midi = syl.midi_pitch;
                out_vowel_id = classify_vowel_id(syl.vowel);
                out_vibrato = syl.vibrato_target;
                return true;
            }
        }
    }
    return false;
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
    note_age_sec = 0.0f;
    last_vowel_id = -1;
    f1.reset();
    f2.reset();
    f3.reset();
}

float AudioPreviewEngine::GuideSynthVoice::tick(bool active, float target_midi, int vowel_id, bool vibrato_on,
                                                GuideSynthTimbre timbre, float duck_target, float sr) {
    // Smooth per-voice gain target (hysteresis is applied upstream in AudioPreviewEngine!)
    float duck_coeff = (duck_target < duck_gain) ? (1.0f / (0.030f * sr)) : (1.0f / (0.360f * sr));
    duck_gain += (duck_target - duck_gain) * duck_coeff;

    float env_target = active ? 1.0f : 0.0f;
    float env_coeff = active ? (1.0f / (0.012f * sr)) : (1.0f / (0.032f * sr));
    env += (env_target - env) * env_coeff;
    if (env < 1e-5f) {
        note_age_sec = 0.0f;
        return 0.0f;
    }

    if (active) {
        if (note_age_sec < 1e-4f) {
            // Zero-scoop dead-center intonation on WarmHybrid & SoftBell!
            const bool zero_scoop = (timbre == GuideSynthTimbre::WarmHybrid || timbre == GuideSynthTimbre::SoftBell);
            smooth_midi = zero_scoop ? target_midi : (target_midi - 0.18f);
        } else {
            smooth_midi += (target_midi - smooth_midi) * (1.0f / (0.010f * sr));
        }
        note_age_sec += 1.0f / sr;
    }

    if (vowel_id != last_vowel_id && timbre != GuideSynthTimbre::SoftBell) {
        VowelFormants vf = formants_for_vowel(vowel_id, timbre);
        f1.set_bandpass(vf.f1, vf.q1, sr);
        f2.set_bandpass(vf.f2, vf.q2, sr);
        f3.set_bandpass(vf.f3, vf.q3, sr);
        last_vowel_id = vowel_id;
    }

    // Subtle 5.2 Hz vibrato blooming after 180 ms when vibrato_target is enabled
    float vib_cents = 0.0f;
    if (vibrato_on && note_age_sec > 0.18f) {
        float bloom = std::clamp((note_age_sec - 0.18f) / 0.16f, 0.0f, 1.0f);
        vib_phase += 2.0 * static_cast<double>(PI_F) * 5.2 / static_cast<double>(sr);
        if (vib_phase > 2.0 * PI_F) vib_phase -= 2.0 * PI_F;
        vib_cents = 22.0f * bloom * static_cast<float>(std::sin(vib_phase));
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
    } else if (timbre == GuideSynthTimbre::WarmHybrid) {
        // Default octave-locked C3-D4 WarmHybrid guide: strong f0 anchor + soft vowel body + 12ms bell ping!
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
        // Strong fundamental prevents F1 masking true C3-G3 octave!
        float body = (y1 * 1.45f + y2 * 0.85f + y3 * 0.30f + 0.72f * fund) * 0.82f;
        // 12 ms Rhodes/marimba onset bell ping (1.5 ms attack / 28 ms decay) on EVERY syllable onset
        float bell_atk = std::min(1.0f, note_age_sec / 0.0015f);
        float bell_env = bell_atk * std::exp(-note_age_sec / 0.028f);
        float bell = bell_env * (0.75f * fund + 0.25f * h2) * 0.30f;
        // Gentle low-shelf warmth emphasis for chest register
        float warmth = (smooth_midi < 58.0f) ? 1.12f : 1.0f;
        sig = std::tanh((body * warmth + bell) * 0.92f) * 0.78f;
    } else {
        // Rich band-limited glottal harmonic source -> 3 parallel vowel formant resonators
        // Calibrated so 0 dB gain peaks clearly around -6 dBFS (~0.50 linear) over dense mixes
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

    return sig * env * duck_gain;
}

// ---------------------------------------------------------------------------
// AudioPreviewEngine Lifecycle & Calibration Persistence
// ---------------------------------------------------------------------------
AudioPreviewEngine::AudioPreviewEngine() {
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

bool AudioPreviewEngine::open_playback_stream_for_name(const std::string& preferred_name) {
    std::lock_guard<std::mutex> stream_lk(stream_mutex_);
    SDL_AudioSpec spec{};
    spec.format = SDL_AUDIO_F32;
    spec.channels = 2;
    spec.freq = SAMPLE_RATE;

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
    SDL_ResumeAudioStreamDevice(stream_);
    {
        std::lock_guard<std::mutex> dlk(device_mutex_);
        active_output_device_ = chosen_name;
    }
    return true;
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
    } else {
        shm_name_ = ALIGN_SHM_NAME;
    }

    shm_fd_ = shm_open(shm_name_.c_str(), O_CREAT | O_RDWR, 0666);
    if (shm_fd_ >= 0) {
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
    if (!open_audio_device) return true;

    std::string pref;
    {
        std::lock_guard<std::mutex> dlk(device_mutex_);
        pref = preferred_output_device_;
    }
    return open_playback_stream_for_name(pref);
}

void AudioPreviewEngine::shutdown() {
    {
        std::lock_guard<std::mutex> stream_lk(stream_mutex_);
        if (stream_) {
            SDL_DestroyAudioStream(stream_);
            stream_ = nullptr;
        }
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

void AudioPreviewEngine::attach_session(Session* sess, std::mutex* sess_mutex) {
    session_ = sess;
    sess_mutex_ = sess_mutex;
    if (sess) {
        if (!guide_gain_override_.load(std::memory_order_relaxed)) {
            guide_gain_db_.store(std::clamp(sess->vocal_guide.guide_gain_db, -24.0f, 12.0f), std::memory_order_relaxed);
        } else {
            sess->vocal_guide.guide_gain_db = guide_gain_db_.load(std::memory_order_relaxed);
        }
        if (!sing_zoom_override_.load(std::memory_order_relaxed)) {
            sing_zoom_bars_.store(std::clamp(sess->vocal_guide.zoom_bars, 1.5f, 12.0f), std::memory_order_relaxed);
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
    float c = std::clamp(bars, 1.5f, 12.0f);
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
}

void AudioPreviewEngine::set_pre_roll_click_enabled(bool enabled) {
    pre_roll_click_enabled_.store(enabled, std::memory_order_relaxed);
}

void AudioPreviewEngine::trigger_standalone_count_in(int beats) {
    stop_replay();
    count_in_pending_beats_.store(std::clamp(beats, 1, 8), std::memory_order_release);
    playing_.store(true, std::memory_order_release);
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
}
void AudioPreviewEngine::pause() {
    playing_.store(false, std::memory_order_release);
    count_in_active_.store(false, std::memory_order_release);
    count_in_beat_idx_.store(-1, std::memory_order_relaxed);
    count_in_pending_beats_.store(0, std::memory_order_release);
}
void AudioPreviewEngine::stop() {
    stop_replay();
    playing_.store(false, std::memory_order_release);
    count_in_active_.store(false, std::memory_order_release);
    count_in_beat_idx_.store(-1, std::memory_order_relaxed);
    count_in_pending_beats_.store(0, std::memory_order_release);
    playhead_.store(0, std::memory_order_release);
    playhead_seek_gen_.fetch_add(1u, std::memory_order_release);
    voices_reset_requested_.store(true, std::memory_order_release);
}
void AudioPreviewEngine::toggle_play() {
    bool next = !playing_.load(std::memory_order_relaxed);
    if (next) stop_replay();
    playing_.store(next, std::memory_order_release);
}
void AudioPreviewEngine::seek_sample(int64_t sample) {
    playhead_.store(std::max<int64_t>(0, sample), std::memory_order_release);
    playhead_seek_gen_.fetch_add(1u, std::memory_order_release);
    last_cue_phrase_idx_ = -999;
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
            preview_pos_ = 0;
        }
    }
    if (shm_) {
        shm_->app_streaming_to_clap.store(0u, std::memory_order_release);
    }
    if (std::fabs(last_out_l_) > 1e-5f || std::fabs(last_out_r_) > 1e-5f) {
        stop_fade_l_ = last_out_l_;
        stop_fade_r_ = last_out_r_;
        stop_fade_total_ = 240; // 5 ms smooth click-free ramp @ 48 kHz
        stop_fade_samples_ = stop_fade_total_;
    } else {
        stop_fade_samples_ = 0;
    }
    guide_voice_.reset();
    lead_ref_voice_.reset();
    cue_voice_.reset();
    duck_engaged_ = false;
    duck_hold_samples_ = 0;
    duck_env_ = 1.0f;
    last_cue_phrase_idx_ = -999;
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
    if (clap_linked()) {
        double beat = shm_->bw_song_pos_beats.load(std::memory_order_relaxed);
        double bpm = shm_->bw_bpm.load(std::memory_order_relaxed);
        if (shm_->bw_playing.load(std::memory_order_acquire) != 0u && bpm > 20.0) {
            uint64_t hb = shm_->bw_heartbeat_ns.load(std::memory_order_acquire);
            uint64_t now = steady_ns();
            if (now > hb) {
                double dt_sec = std::min(0.08, static_cast<double>(now - hb) * 1e-9);
                beat += dt_sec * (bpm / 60.0);
            }
        }
        return beat;
    }
    double bpm = (session_ && session_->bpm > 20.0) ? session_->bpm : 128.0;
    double start_b = session_ ? session_->timeline_start_beat : 0.0;
    double sec = static_cast<double>(playhead_.load(std::memory_order_relaxed)) / static_cast<double>(SAMPLE_RATE);
    return start_b + sec * (bpm / 60.0);
}

void AudioPreviewEngine::set_capture_armed(bool armed) {
    capture_armed_.store(armed, std::memory_order_release);
    if (shm_) shm_->capture_armed.store(armed ? 1u : 0u, std::memory_order_release);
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
        float zb = std::clamp(static_cast<float>(read_num("zoom_bars", 4.0)), 1.5f, 12.0f);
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
    const bool want_capture = playing && !pre_roll && (recording || armed);

    std::lock_guard<std::mutex> lk(capture_mutex_);
    if (!want_capture) {
        if (capture_in_progress_ && !pre_roll) {
            flush_active_capture_locked(capture_prev_beat_);
        }
        capture_diag_.state = armed ? CaptureState::ArmedWaitingAudio : CaptureState::Idle;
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
    tk.audio_loaded = true;

    bool has_guide = false;
    for (const auto& t : session.takes) if (t.is_guide) has_guide = true;
    tk.is_guide = (!has_guide && tk.layer_id == "lead");
    tk.sibilant_duck_db = tk.is_guide ? 0.0f : -6.0f;
    tk.breath_gain_db = tk.is_guide ? 0.0f : -6.0f;
    tk.match_guide_tail = !tk.is_guide;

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

    session.takes.push_back(std::move(tk));
    int idx = static_cast<int>(session.takes.size()) - 1;
    session.selected_take_idx = idx;
    return idx;
}

void AudioPreviewEngine::sync_state_with_clap_shm(Session& session, std::mutex& sess_mutex, bool push_app_to_clap) {
    if (!shm_) return;
    if (push_app_to_clap) {
        std::string compact;
        std::string uuid;
        {
            std::lock_guard<std::mutex> lk(sess_mutex);
            if (session.session_uuid.empty()) session.session_uuid = generate_session_uuid();
            uuid = session.session_uuid;
            compact = serialize_session_v3_json(session, true);
        }
        if (compact.size() < ALIGN_STATE_JSON_CAP) {
            std::snprintf(shm_->session_uuid, sizeof(shm_->session_uuid), "%s", uuid.c_str());
            std::memcpy(shm_->state_json, compact.data(), compact.size());
            shm_->state_json[compact.size()] = '\0';
            shm_->state_json_len.store(static_cast<uint32_t>(compact.size()), std::memory_order_release);
            last_clap_state_gen_ = shm_->state_generation.fetch_add(1u, std::memory_order_acq_rel) + 1u;
            shm_->app_state_dirty.store(1u, std::memory_order_release);
        }
        return;
    }

    uint32_t dirty = shm_->clap_state_dirty.load(std::memory_order_acquire);
    uint32_t gen = shm_->state_generation.load(std::memory_order_acquire);
    if (dirty != 0u || (gen != 0u && gen != last_clap_state_gen_)) {
        uint32_t len = shm_->state_json_len.load(std::memory_order_acquire);
        if (len > 0 && len < ALIGN_STATE_JSON_CAP) {
            std::string body(shm_->state_json, len);
            bool need_async_audio = false;
            {
                std::lock_guard<std::mutex> lk(sess_mutex);
                if (deserialize_session_json_str(session, body, true)) {
                    sync_guide_state_from_session(session.vocal_guide);
                    for (const auto& tk : session.takes) {
                        if (!tk.audio_loaded) { need_async_audio = true; break; }
                    }
                }
            }
            if (need_async_audio) {
                load_session_audio_async(session, sess_mutex);
            }
        }
        last_clap_state_gen_ = gen;
        if (dirty != 0u) shm_->clap_state_dirty.store(0u, std::memory_order_release);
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

    const int N = static_cast<int>(snippet.size());
    std::vector<float> out(static_cast<size_t>(N), 0.0f);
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

    std::lock_guard<std::mutex> plk(preview_mutex_);
    preview_buf_ = std::move(out);
    preview_pos_ = 0;
    preview_active_ = true;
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
    bool sing_guide_mode = false;
    {
        std::unique_lock<std::mutex> slk(*sess_mutex_, std::try_to_lock);
        if (slk.owns_lock()) {
            sing_guide_mode = (session_->view_mode == ViewMode::SingGuide);
        }
    }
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
        duck_engaged_ = false;
        duck_hold_samples_ = 0;
        duck_env_ = 1.0f;
        last_cue_phrase_idx_ = -999;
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
        if (bw_bpm <= 20.0 && session_) bw_bpm = std::max(40.0, session_->bpm);
        if (bw_bpm > 20.0) {
            cur_bpm = bw_bpm;
            cur_beat_start = bw_beat;
            double rel_sec = (bw_beat - session_->timeline_start_beat) * (60.0 / bw_bpm);
            if (rel_sec >= 0.0) {
                playhead_.store(static_cast<int64_t>(std::round(rel_sec * SAMPLE_RATE)), std::memory_order_relaxed);
            }
            play_now = true;
            slaved_to_bw = true;
        }
    }

    // Smooth click-free fade-out whenever active playback transitions playing -> stopped locally too
    if (prev_play_active_ && !play_now && stop_fade_samples_ <= 0) {
        if (std::fabs(last_out_l_) > 1e-5f || std::fabs(last_out_r_) > 1e-5f) {
            stop_fade_l_ = last_out_l_;
            stop_fade_r_ = last_out_r_;
            stop_fade_total_ = 240;
            stop_fade_samples_ = stop_fade_total_;
        }
        guide_voice_.reset();
        lead_ref_voice_.reset();
        guide_master_gain_ = 0.0f;
        guide_ramp_initialized_ = false;
    }
    prev_play_active_ = play_now;

    // Clean Monitoring Split: in SingGuide OR while Bitwig is recording, NEVER push to CLAP out_ring!
    const bool allow_clap_out_ring = linked && !sing_guide_mode && !bw_is_rec;

    if (!play_now) {
        if (shm_ && !allow_clap_out_ring) {
            shm_->app_streaming_to_clap.store(0u, std::memory_order_release);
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
            }
        } else {
            last_out_l_ = 0.0f;
            last_out_r_ = 0.0f;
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
                        break;
                    }
                }
            }
        }
        if (had_preview || had_replay) {
            if (allow_clap_out_ring && shm_ && had_preview && !had_replay) {
                shm_->app_streaming_to_clap.store(1u, std::memory_order_release);
                uint32_t w = shm_->ring_write.load(std::memory_order_relaxed);
                for (int i = 0; i < frames; ++i) {
                    uint32_t idx = (w + static_cast<uint32_t>(i)) % ALIGN_RING_FRAMES;
                    shm_->ring_l[idx] = out_interleaved[i * 2 + 0];
                    shm_->ring_r[idx] = out_interleaved[i * 2 + 1];
                }
                shm_->ring_write.store(w + static_cast<uint32_t>(frames), std::memory_order_release);
                // Mute local SDL3 so blob preview plays cleanly ONCE through CLAP (never doubled!)
                std::memset(out_interleaved, 0, static_cast<size_t>(frames) * 2 * sizeof(float));
            } else if (shm_) {
                shm_->app_streaming_to_clap.store(0u, std::memory_order_release);
            }
            meter_l_.store(pk, std::memory_order_relaxed);
            meter_r_.store(pk, std::memory_order_relaxed);
            phase_corr_.store(1.0f, std::memory_order_relaxed);
        } else {
            if (shm_) shm_->app_streaming_to_clap.store(0u, std::memory_order_release);
            meter_l_.store(meter_l_.load(std::memory_order_relaxed) * 0.85f, std::memory_order_relaxed);
            meter_r_.store(meter_r_.load(std::memory_order_relaxed) * 0.85f, std::memory_order_relaxed);
        }
        return;
    }

    std::unique_lock<std::mutex> lk(*sess_mutex_, std::try_to_lock);
    if (!lk.owns_lock()) return;

    sing_guide_mode = (session_->view_mode == ViewMode::SingGuide);
    if (!slaved_to_bw) {
        cur_bpm = (session_->bpm > 20.0) ? session_->bpm : 128.0;
        double sec = static_cast<double>(playhead_.load(std::memory_order_relaxed)) / static_cast<double>(SAMPLE_RATE);
        cur_beat_start = session_->timeline_start_beat + sec * (cur_bpm / 60.0);
    }

    // Check whether non-SingGuide tabs actually have processed/edited/comped/soloed audio to replace Bitwig dry!
    // Prevents unintended doubling when merely viewing 2 Comp / 3 Align / 4 Pitch with unmodified raw takes or RAW bypass!
    auto take_has_active_edits = [](const Take& tk) -> bool {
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
    };

    bool any_solo = false;
    bool has_processed_replacement = false;
    if (!session_->bypass_processed) {
        if (session_->comp_enabled && !session_->master_comp_audio.empty()) {
            has_processed_replacement = true;
        }
    }
    int64_t max_len = 0;
    for (const auto& t : session_->takes) {
        if (t.solo) any_solo = true;
        if (!session_->bypass_processed && !t.muted && !t.rendered_audio.empty() && take_has_active_edits(t)) {
            has_processed_replacement = true;
        }
        int64_t len = static_cast<int64_t>(
            (session_->bypass_processed || t.rendered_audio.empty()) ? t.raw_audio.size() : t.rendered_audio.size());
        max_len = std::max(max_len, len);
    }
    const size_t bg_frames = !session_->backing_l.empty()
        ? std::min(session_->backing_l.size(), session_->backing_r.size())
        : session_->backing_audio.size();
    if (max_len <= 0 && bg_frames > 0) {
        max_len = static_cast<int64_t>(bg_frames);
    }

    // In SingGuide mode, derive timeline length from VocalGuide phrases even if zero takes recorded yet!
    const VocalLayer* active_layer = session_->vocal_guide.active_layer();
    const VocalLayer* lead_layer = session_->vocal_guide.find_layer(session_->vocal_guide.active_variation_id, "lead");
    if (sing_guide_mode && active_layer) {
        double max_beat = 0.0;
        for (const auto& ph : active_layer->phrases) {
            for (const auto& syl : ph.syllables) {
                max_beat = std::max(max_beat, syl.p_center_beat + syl.duration_beats + 1.0);
            }
            max_beat = std::max(max_beat, static_cast<double>(ph.bar - 1) * 4.0 + ph.bars * 4.0);
        }
        if (max_beat > session_->timeline_start_beat) {
            double dur_sec = (max_beat - session_->timeline_start_beat) * (60.0 / cur_bpm);
            max_len = std::max<int64_t>(max_len, static_cast<int64_t>(std::ceil(dur_sec * SAMPLE_RATE)));
        }
    }

    if (max_len <= 0 && !slaved_to_bw) {
        playing_.store(false, std::memory_order_release);
        return;
    }

    int64_t pos = playhead_.load(std::memory_order_relaxed);
    uint32_t seek_g = playhead_seek_gen_.load(std::memory_order_acquire);
    if (seek_g != last_seek_gen_ || slaved_to_bw) {
        playhead_frac_ = static_cast<double>(pos);
        last_seek_gen_ = seek_g;
    }
    const double eff_speed = slaved_to_bw
        ? 1.0
        : std::clamp(static_cast<double>(practice_speed_.load(std::memory_order_relaxed)), 0.5, 1.5);
    const bool click_enabled = pre_roll_click_enabled_.load(std::memory_order_relaxed);
    const bool bw_in_preroll = slaved_to_bw && bw_pre_roll();
    const int sig_num = std::max(1, session_->time_sig_num);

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
    const bool mix_backing = (!slaved_to_bw && !session_->backing_muted && bg_frames > 0 && !any_solo);
    const bool bg_is_stereo = (!session_->backing_l.empty() && session_->backing_r.size() >= bg_frames);
    const float backing_g = mix_backing ? std::pow(10.0f, std::clamp(session_->backing_gain_db, -36.0f, 12.0f) / 20.0f) : 0.0f;

    // Lock-free atomic Guide Synth & Hear Lead configuration (-24..+12 dB)
    const bool hear_lead_on = hear_lead_active_.load(std::memory_order_acquire);
    const GuideSynthMode eff_guide_mode = static_cast<GuideSynthMode>(
        guide_synth_mode_.load(std::memory_order_acquire));
    const bool guide_pitch_enabled = sing_guide_mode && active_layer && hear_lead_on &&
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
    const float eff_guide_db = guide_gain_override_.load(std::memory_order_acquire)
        ? guide_gain_db_.load(std::memory_order_relaxed)
        : session_->vocal_guide.guide_gain_db;
    const float guide_gain = std::pow(10.0f, std::clamp(eff_guide_db, -24.0f, 12.0f) / 20.0f);
    // Hysteresis Schmitt-trigger auto_duck calibrated to house_friendly_moderate vocals
    constexpr float DUCK_OPEN_RMS  = 0.0200f; // -34 dBFS (catches soft moderate chest consonants)
    constexpr float DUCK_CLOSE_RMS = 0.0112f; // -39 dBFS (5 dB hysteresis band, zero pumping!)
    constexpr int   DUCK_HOLD_SAMPS = static_cast<int>(0.160f * static_cast<float>(SAMPLE_RATE));
    constexpr float DUCK_ATK_COEFF = 1.0f / (0.030f * static_cast<float>(SAMPLE_RATE));
    constexpr float DUCK_REL_COEFF = 1.0f / (0.360f * static_cast<float>(SAMPLE_RATE));
    const float duck_floor_lin = std::pow(10.0f, std::clamp(session_->vocal_guide.guide_duck_floor_db, -24.0f, 0.0f) / 20.0f);
    const float live_rms = pitch_tracker_.live_rms_linear();

    const bool is_non_lead_layer = active_layer && (active_layer->id != "lead" && active_layer->role != "lead");
    const bool is_bounce_layer = is_bounce_layer_role(active_layer);
    const bool is_ooh_pad_layer = is_ooh_pad_layer_role(active_layer);
    // Velvet ooh_ah_pad preview sits softly at -9.5 dB with smooth FormantWarm vowels (no sharp bell ping!)
    const float target_layer_gain = is_ooh_pad_layer ? 0.334965f : 1.0f;
    const GuideSynthTimbre target_layer_timbre = is_ooh_pad_layer
        ? GuideSynthTimbre::FormantWarm
        : session_->vocal_guide.guide_synth_timbre;
    const HarmonyPreviewMode hmode = is_non_lead_layer
        ? session_->vocal_guide.harmony_preview_mode
        : HarmonyPreviewMode::TargetOnly;
    const bool play_target_voice = (hmode != HarmonyPreviewMode::LeadOnly);
    const bool play_ghost_lead = is_non_lead_layer &&
        (hmode == HarmonyPreviewMode::TargetPlusGhostLead || hmode == HarmonyPreviewMode::LeadOnly);
    const float lead_ref_g = std::pow(10.0f, std::clamp(session_->vocal_guide.lead_ref_gain_db, -30.0f, 6.0f) / 20.0f)
        * (is_bounce_layer ? 0.7071f : 1.0f);
    const bool cue_enabled = sing_guide_mode && active_layer && session_->vocal_guide.cue_tone_enabled &&
        (session_->vocal_guide.cue_tone_mode != "off");
    const float cue_gain_lin = std::pow(10.0f, std::clamp(session_->vocal_guide.cue_tone_gain_db, -30.0f, 6.0f) / 20.0f);
    const bool cue_include_root = (session_->vocal_guide.cue_tone_mode == "root_plus_start");
    float first_target_midi = 0.0f, first_lead_midi = 0.0f;
    double first_target_beat = 0.0, first_lead_beat = 0.0;
    const bool has_first_target = find_first_layer_syllable(active_layer, first_target_midi, first_target_beat);
    const bool has_first_lead = find_first_layer_syllable(lead_layer, first_lead_midi, first_lead_beat);

    const bool hear_lead_ref = guide_pitch_enabled && play_ghost_lead;
    const bool need_lead_ref_lookup = sing_guide_mode && play_ghost_lead &&
                                      (hear_lead_ref || guide_master_gain_ > 0.0f);

    // Locate best Lead audio buffer (comped Lead -> Lead guide take) for "Hear Lead While Singing Harmony"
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
                    cue_voice_.trigger(fold_root_to_chest_midi(session_->key_root_pc), cue_gain_lin * 0.50f, cue_dur);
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
                last_cue_phrase_idx_ = -999;
            }
            if (!do_loop && max_len > 0 && pos >= max_len) {
                playing_.store(false, std::memory_order_release);
                break;
            }
        }

        double beat_now = slaved_to_bw
            ? (cur_beat_start + static_cast<double>(i) * beats_per_sample)
            : (session_->timeline_start_beat + playhead_frac_ * beats_per_sample);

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
                    cue_voice_.trigger(fold_root_to_chest_midi(session_->key_root_pc), cue_gain_lin * 0.50f, cue_dur);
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
                if (find_upcoming_phrase_cue(active_layer, beat_now, c_pi, c_midi, c_sb) && c_pi != last_cue_phrase_idx_) {
                    last_cue_phrase_idx_ = c_pi;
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

                // 1. Real-time Octave-Locked Vocal Guide Synth (hysteresis duck_env_ applied uniformly!)
                if (active_layer && play_target_voice) {
                    float t_midi = 60.0f;
                    int t_vowel = 0;
                    bool t_vib = false;
                    bool has_note = guide_pitch_enabled &&
                        lookup_layer_syllable_at_beat(active_layer, beat_now, t_midi, t_vowel, t_vib);
                    float gs = guide_voice_.tick(has_note, t_midi, t_vowel, t_vib,
                                                 target_layer_timbre,
                                                 1.0f, static_cast<float>(SAMPLE_RATE)) * duck_env_ * g_scale * target_layer_gain;
                    sum_l += gs * tgt_gl;
                    sum_r += gs * tgt_gr;
                }
                // 2. Ghost Lead reference (harmony / bounce modes) — ALSO hysteresis-ducked & micro-panned!
                if (play_ghost_lead) {
                    if (lead_audio_ref && pos >= 0 && pos < static_cast<int64_t>(lead_audio_ref->size())) {
                        float ls = (*lead_audio_ref)[static_cast<size_t>(pos)] * lead_ref_g * duck_env_ * g_scale;
                        sum_l += ls * lead_gl;
                        sum_r += ls * lead_gr;
                    } else if (lead_layer && !is_bounce_layer) {
                        float l_midi = 60.0f;
                        int l_vowel = 0;
                        bool l_vib = false;
                        bool l_on = guide_pitch_enabled &&
                            lookup_layer_syllable_at_beat(lead_layer, beat_now, l_midi, l_vowel, l_vib);
                        float ls = lead_ref_voice_.tick(l_on, l_midi, l_vowel, l_vib,
                                                        GuideSynthTimbre::WarmHybrid,
                                                        1.0f, static_cast<float>(SAMPLE_RATE)) * duck_env_ * g_scale * lead_ref_g;
                        sum_l += ls * lead_gl;
                        sum_r += ls * lead_gr;
                    }
                }
            }
        } else {
            // Post-tracking audition (COMP / ALIGN / PITCH)
            if (session_->comp_enabled && session_->comp_solo && pos >= 0 &&
                pos < static_cast<int64_t>(session_->master_comp_audio.size())) {
                float cs = session_->master_comp_audio[static_cast<size_t>(pos)];
                sum_l = cs * 0.7071f;
                sum_r = cs * 0.7071f;
            } else {
                for (const auto& t : session_->takes) {
                    if (t.muted) continue;
                    if (any_solo && !t.solo) continue;
                    const auto& buf = (session_->bypass_processed || t.rendered_audio.empty()) ? t.raw_audio : t.rendered_audio;
                    if (pos < 0 || pos >= static_cast<int64_t>(buf.size())) continue;

                    float g = std::pow(10.0f, t.gain_db / 20.0f);
                    float p = std::clamp(t.pan, -1.0f, 1.0f);
                    float angle = (p + 1.0f) * 0.25f * PI_F;
                    float s = buf[static_cast<size_t>(pos)] * g;
                    sum_l += s * std::cos(angle);
                    sum_r += s * std::sin(angle);
                }
            }
        }

        // Mix standalone stereo Backing Instrumental Reference Track (auto-muted when slaved_to_bw == true, NEVER exported!)
        if (mix_backing) {
            int64_t bg_pos = (session_->backing_start_beat > 0.0)
                ? static_cast<int64_t>(std::llround(((beat_now - session_->backing_start_beat) * (60.0 / cur_bpm)) * static_cast<double>(SAMPLE_RATE)))
                : pos;
            if (bg_pos >= 0 && static_cast<size_t>(bg_pos) < bg_frames) {
                if (bg_is_stereo) {
                    sum_l += session_->backing_l[static_cast<size_t>(bg_pos)] * backing_g;
                    sum_r += session_->backing_r[static_cast<size_t>(bg_pos)] * backing_g;
                } else {
                    float bs = session_->backing_audio[static_cast<size_t>(bg_pos)] * backing_g * 0.7071f;
                    sum_l += bs;
                    sum_r += bs;
                }
            }
        }

        // Mix single-blob live pitch audition if active
        if (plk.owns_lock() && preview_active_) {
            if (preview_pos_ < preview_buf_.size()) {
                float ps = preview_buf_[preview_pos_++] * 0.75f;
                sum_l += ps;
                sum_r += ps;
            } else {
                preview_active_ = false;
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
    const bool wants_clap_stream = allow_clap_out_ring && (!slaved_to_bw || has_processed_replacement);
    if (wants_clap_stream && shm_) {
        shm_->app_streaming_to_clap.store(1u, std::memory_order_release);
        uint32_t w = shm_->ring_write.load(std::memory_order_relaxed);
        for (int i = 0; i < frames; ++i) {
            uint32_t idx = (w + static_cast<uint32_t>(i)) % ALIGN_RING_FRAMES;
            shm_->ring_l[idx] = out_interleaved[i * 2 + 0];
            shm_->ring_r[idx] = out_interleaved[i * 2 + 1];
        }
        shm_->ring_write.store(w + static_cast<uint32_t>(frames), std::memory_order_release);
        // Always mute local SDL3 when streaming into CLAP so audio NEVER plays twice!
        std::memset(out_interleaved, 0, static_cast<size_t>(frames) * 2 * sizeof(float));
    } else {
        if (shm_) shm_->app_streaming_to_clap.store(0u, std::memory_order_release);
        if (slaved_to_bw && !sing_guide_mode) {
            // Pure Bitwig dry passthrough — mute SDL3 so Bitwig + SDL3 NEVER double!
            std::memset(out_interleaved, 0, static_cast<size_t>(frames) * 2 * sizeof(float));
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
    int frames = additional_amount / (2 * static_cast<int>(sizeof(float)));
    if (frames <= 0) return;
    frames = std::min(frames, 2048);
    float buf[2048 * 2];
    self->render_stereo_block(buf, frames);
    SDL_PutAudioStreamData(stream, buf, frames * 2 * static_cast<int>(sizeof(float)));
}

} // namespace nova_align
