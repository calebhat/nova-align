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
#include <cstring>
#include <vector>

namespace nova_align {

namespace {
uint64_t steady_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}
} // namespace

AudioPreviewEngine::AudioPreviewEngine() = default;

AudioPreviewEngine::~AudioPreviewEngine() {
    shutdown();
}

bool AudioPreviewEngine::init(bool open_audio_device) {
    // Open or create POSIX shared memory bridge for Bitwig CLAP transport & audio sync
    shm_fd_ = shm_open(ALIGN_SHM_NAME, O_CREAT | O_RDWR, 0666);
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
                shm_->app_connected.store(1u, std::memory_order_release);
                shm_->app_heartbeat_ns.store(steady_ns(), std::memory_order_release);
            }
        }
    }

    if (!open_audio_device) return true;

    SDL_AudioSpec spec{};
    spec.format = SDL_AUDIO_F32;
    spec.channels = 2;
    spec.freq = SAMPLE_RATE;

    stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, sdl_audio_cb, this);
    if (!stream_) {
        return false;
    }
    SDL_ResumeAudioStreamDevice(stream_);
    return true;
}

void AudioPreviewEngine::shutdown() {
    if (stream_) {
        SDL_DestroyAudioStream(stream_);
        stream_ = nullptr;
    }
    if (shm_) {
        shm_->app_connected.store(0u, std::memory_order_release);
        shm_->app_streaming_to_clap.store(0u, std::memory_order_release);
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
}

void AudioPreviewEngine::play() { playing_.store(true, std::memory_order_release); }
void AudioPreviewEngine::pause() { playing_.store(false, std::memory_order_release); }
void AudioPreviewEngine::stop() {
    playing_.store(false, std::memory_order_release);
    playhead_.store(0, std::memory_order_release);
}
void AudioPreviewEngine::toggle_play() {
    playing_.store(!playing_.load(std::memory_order_relaxed), std::memory_order_release);
}
void AudioPreviewEngine::seek_sample(int64_t sample) {
    playhead_.store(std::max<int64_t>(0, sample), std::memory_order_release);
}
void AudioPreviewEngine::set_loop(bool enabled, int64_t start_sample, int64_t end_sample) {
    loop_start_.store(std::max<int64_t>(0, start_sample), std::memory_order_relaxed);
    loop_end_.store(std::max<int64_t>(0, end_sample), std::memory_order_relaxed);
    loop_enabled_.store(enabled && end_sample > start_sample, std::memory_order_release);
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

        // Play a crisp ~240 ms audition burst centered on the syllable body
        const int target_len = static_cast<int>(SAMPLE_RATE * 0.240); // 11520 samples = 240 ms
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

    // Fast standalone TD-PSOLA pitch resynthesis of the 240 ms audition snippet!
    const int N = static_cast<int>(snippet.size());
    std::vector<float> out(static_cast<size_t>(N), 0.0f);
    const float shift_st = dst_midi - src_midi;
    if (std::abs(shift_st) > 0.02f || std::abs(formant_st) > 0.05f) {
        constexpr float PI_F = 3.14159265358979323846f;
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

    // Apply click-free 12 ms fade-in and 28 ms fade-out envelope + gain
    constexpr float PI_F = 3.14159265358979323846f;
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

bool AudioPreviewEngine::clap_linked() const {
    if (!shm_) return false;
    if (shm_->clap_connected.load(std::memory_order_acquire) == 0u) return false;
    uint64_t age = steady_ns() - shm_->bw_heartbeat_ns.load(std::memory_order_acquire);
    return age < 2'000'000'000ULL;
}

void AudioPreviewEngine::render_stereo_block(float* out_interleaved, int frames) {
    std::memset(out_interleaved, 0, static_cast<size_t>(frames) * 2 * sizeof(float));
    if (!session_ || !sess_mutex_) return;

    if (shm_) {
        shm_->app_heartbeat_ns.store(steady_ns(), std::memory_order_release);
    }

    // If Bitwig CLAP bridge is actively playing, slave playhead to Bitwig's exact song beat!
    bool play_now = playing_.load(std::memory_order_acquire);
    bool slaved_to_bw = false;
    if (clap_linked() && shm_->bw_playing.load(std::memory_order_acquire) != 0u) {
        double bw_bpm = shm_->bw_bpm.load(std::memory_order_relaxed);
        double bw_beat = shm_->bw_song_pos_beats.load(std::memory_order_relaxed);
        if (bw_bpm > 20.0) {
            double rel_sec = (bw_beat - session_->timeline_start_beat) * (60.0 / bw_bpm);
            if (rel_sec >= 0.0) {
                playhead_.store(static_cast<int64_t>(std::round(rel_sec * SAMPLE_RATE)), std::memory_order_relaxed);
                play_now = true;
                slaved_to_bw = true;
            }
        }
    }

    if (!play_now) {
        // Still mix any active single-blob pitch audition burst when stopped in View 2!
        float pk = 0.0f;
        bool had_preview = false;
        {
            std::unique_lock<std::mutex> plk(preview_mutex_, std::try_to_lock);
            if (plk.owns_lock() && preview_active_) {
                had_preview = true;
                for (int i = 0; i < frames; ++i) {
                    if (preview_pos_ < preview_buf_.size()) {
                        float s = preview_buf_[preview_pos_++] * 0.78f;
                        out_interleaved[i * 2 + 0] = s;
                        out_interleaved[i * 2 + 1] = s;
                        pk = std::max(pk, std::abs(s));
                    } else {
                        preview_active_ = false;
                        break;
                    }
                }
            }
        }
        if (had_preview) {
            if (clap_linked() && shm_) {
                shm_->app_streaming_to_clap.store(1u, std::memory_order_release);
                uint32_t w = shm_->ring_write.load(std::memory_order_relaxed);
                for (int i = 0; i < frames; ++i) {
                    uint32_t idx = (w + static_cast<uint32_t>(i)) % ALIGN_RING_FRAMES;
                    shm_->ring_l[idx] = out_interleaved[i * 2 + 0];
                    shm_->ring_r[idx] = out_interleaved[i * 2 + 1];
                }
                shm_->ring_write.store(w + static_cast<uint32_t>(frames), std::memory_order_release);
            }
            meter_l_.store(pk, std::memory_order_relaxed);
            meter_r_.store(pk, std::memory_order_relaxed);
            phase_corr_.store(1.0f, std::memory_order_relaxed);
        } else {
            meter_l_.store(meter_l_.load(std::memory_order_relaxed) * 0.85f, std::memory_order_relaxed);
            meter_r_.store(meter_r_.load(std::memory_order_relaxed) * 0.85f, std::memory_order_relaxed);
        }
        return;
    }

    std::unique_lock<std::mutex> lk(*sess_mutex_, std::try_to_lock);
    if (!lk.owns_lock()) return;

    bool any_solo = false;
    int64_t max_len = 0;
    for (const auto& t : session_->takes) {
        if (t.solo) any_solo = true;
        int64_t len = static_cast<int64_t>(
            (session_->bypass_processed || t.rendered_audio.empty()) ? t.raw_audio.size() : t.rendered_audio.size());
        max_len = std::max(max_len, len);
    }
    if (max_len <= 0 && !session_->backing_audio.empty()) {
        max_len = static_cast<int64_t>(session_->backing_audio.size());
    }
    if (max_len <= 0) {
        playing_.store(false, std::memory_order_release);
        return;
    }

    int64_t pos = playhead_.load(std::memory_order_relaxed);
    bool do_loop = loop_enabled_.load(std::memory_order_relaxed);
    int64_t l_start = loop_start_.load(std::memory_order_relaxed);
    int64_t l_end = loop_end_.load(std::memory_order_relaxed);
    if (do_loop && l_end <= l_start) do_loop = false;

    const bool mix_backing = (!session_->backing_muted && !session_->backing_audio.empty() && !any_solo);
    const float backing_g = mix_backing ? (std::pow(10.0f, session_->backing_gain_db / 20.0f) * 0.7071f) : 0.0f;

    float pk_l = 0.0f, pk_r = 0.0f;
    double dot_lr = 0.0, e_l = 1e-12, e_r = 1e-12;

    std::unique_lock<std::mutex> plk(preview_mutex_, std::try_to_lock);

    for (int i = 0; i < frames; ++i) {
        if (do_loop && pos >= l_end) pos = l_start;
        if (!do_loop && pos >= max_len) {
            if (!slaved_to_bw) playing_.store(false, std::memory_order_release);
            break;
        }

        float sum_l = 0.0f, sum_r = 0.0f;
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
                float angle = (p + 1.0f) * 0.25f * 3.14159265f;
                float s = buf[static_cast<size_t>(pos)] * g;
                sum_l += s * std::cos(angle);
                sum_r += s * std::sin(angle);
            }
        }

        // Mix standalone Backing Instrumental Reference Track (preview context only, NEVER exported!)
        if (mix_backing && pos >= 0 && pos < static_cast<int64_t>(session_->backing_audio.size())) {
            float bs = session_->backing_audio[static_cast<size_t>(pos)] * backing_g;
            sum_l += bs;
            sum_r += bs;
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

        // Soft-clip safety limiter at -0.5 dBFS
        sum_l = std::tanh(sum_l * 0.9f) * 0.95f;
        sum_r = std::tanh(sum_r * 0.9f) * 0.95f;

        out_interleaved[i * 2 + 0] = sum_l;
        out_interleaved[i * 2 + 1] = sum_r;

        pk_l = std::max(pk_l, std::abs(sum_l));
        pk_r = std::max(pk_r, std::abs(sum_r));
        dot_lr += static_cast<double>(sum_l) * static_cast<double>(sum_r);
        e_l += static_cast<double>(sum_l) * static_cast<double>(sum_l);
        e_r += static_cast<double>(sum_r) * static_cast<double>(sum_r);
        ++pos;
    }

    if (!slaved_to_bw) {
        playhead_.store(pos, std::memory_order_relaxed);
    }

    // If CLAP bridge is connected, stream stereo preview straight into Bitwig's Vocal Bus ring buffer!
    if (clap_linked() && shm_) {
        shm_->app_streaming_to_clap.store(1u, std::memory_order_release);
        uint32_t w = shm_->ring_write.load(std::memory_order_relaxed);
        for (int i = 0; i < frames; ++i) {
            uint32_t idx = (w + static_cast<uint32_t>(i)) % ALIGN_RING_FRAMES;
            shm_->ring_l[idx] = out_interleaved[i * 2 + 0];
            shm_->ring_r[idx] = out_interleaved[i * 2 + 1];
        }
        shm_->ring_write.store(w + static_cast<uint32_t>(frames), std::memory_order_release);
        // Mute local SDL speaker when Bitwig CLAP is outputting through Bitwig's vocal chain (zero double audio!)
        if (slaved_to_bw) {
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
    std::vector<float> buf(static_cast<size_t>(frames) * 2, 0.0f);
    self->render_stereo_block(buf.data(), frames);
    SDL_PutAudioStreamData(stream, buf.data(), frames * 2 * static_cast<int>(sizeof(float)));
}

} // namespace nova_align
