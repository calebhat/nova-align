#pragma once

#include "nova_align_types.h"
#include "shared_sync.h"
#include <atomic>
#include <mutex>
#include <vector>

struct SDL_AudioStream;

namespace nova_align {

class AudioPreviewEngine {
public:
    AudioPreviewEngine();
    ~AudioPreviewEngine();

    bool init(bool open_audio_device = true);
    void shutdown();

    void attach_session(Session* sess, std::mutex* sess_mutex);

    void play();
    void pause();
    void stop();
    void toggle_play();
    void seek_sample(int64_t sample);
    void set_loop(bool enabled, int64_t start_sample, int64_t end_sample);

    // Live single-blob pitch audition: plays a crisp ~240 ms preview of that syllable at its live edited pitch
    void trigger_blob_preview(int take_idx, int blob_idx);

    bool is_playing() const { return playing_.load(std::memory_order_relaxed); }
    int64_t playhead_sample() const { return playhead_.load(std::memory_order_relaxed); }
    bool loop_enabled() const { return loop_enabled_.load(std::memory_order_relaxed); }
    int64_t loop_start_sample() const { return loop_start_.load(std::memory_order_relaxed); }
    int64_t loop_end_sample() const { return loop_end_.load(std::memory_order_relaxed); }
    float meter_l() const { return meter_l_.load(std::memory_order_relaxed); }
    float meter_r() const { return meter_r_.load(std::memory_order_relaxed); }
    float phase_corr() const { return phase_corr_.load(std::memory_order_relaxed); }
    bool clap_linked() const;
    AlignSharedSync* shared_sync() const { return shm_; }

    // Called from SDL3 audio thread (or SHM bridge feeder)
    void render_stereo_block(float* out_interleaved, int frames);

private:
    static void sdl_audio_cb(void* userdata, SDL_AudioStream* stream, int additional_amount, int total_amount);

    SDL_AudioStream* stream_ = nullptr;
    Session* session_ = nullptr;
    std::mutex* sess_mutex_ = nullptr;

    std::atomic<bool> playing_{false};
    std::atomic<bool> loop_enabled_{false};
    std::atomic<int64_t> playhead_{0};
    std::atomic<int64_t> loop_start_{0};
    std::atomic<int64_t> loop_end_{0};
    std::atomic<float> meter_l_{0.0f};
    std::atomic<float> meter_r_{0.0f};
    std::atomic<float> phase_corr_{1.0f};

    int shm_fd_ = -1;
    AlignSharedSync* shm_ = nullptr;

    std::mutex preview_mutex_;
    std::vector<float> preview_buf_;
    size_t preview_pos_ = 0;
    bool preview_active_ = false;
};

} // namespace nova_align
