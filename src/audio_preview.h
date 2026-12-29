#pragma once

#include "nova_align_types.h"
#include "realtime_pitch.h"
#include "shared_sync.h"
#include <atomic>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

struct SDL_AudioStream;

namespace nova_align {

enum class CalibrationState : uint8_t {
    Idle = 0,
    Running = 1,
    Done = 2,
    Failed = 3,
};

enum class CaptureState : uint8_t {
    Idle = 0,
    ArmedWaitingAudio = 1,
    Capturing = 2,
    Holding = 3,
};

struct CaptureDiagnostics {
    CaptureState state = CaptureState::Idle;
    uint32_t loop_wraps = 0;
    uint32_t transport_jumps = 0;
    uint32_t short_discards = 0;
    uint32_t auto_threshold_starts = 0;
    size_t active_samples = 0;
    std::string last_hold_reason;
};

struct CompletedTakeCapture {
    std::vector<float> audio;
    double start_beat = 0.0;
    double bpm = 128.0;
    std::string variation_id;
    std::string layer_id;
};

class AudioPreviewEngine {
public:
    AudioPreviewEngine();
    ~AudioPreviewEngine();

    bool init(bool open_audio_device = true, const std::string& shm_name = "");
    void shutdown();

    const std::string& shm_name() const { return shm_name_; }

    // SDL3 Headphone Output Device Enumeration & Live Hot-Switching (UMC404HD Auto-Preference)
    std::vector<std::string> list_playback_devices() const;
    bool select_playback_device(const std::string& name);
    std::string active_playback_device() const;
    std::string preferred_playback_device() const;

    // Live Guide Synth Volume (-24..+12 dB), Hear Lead / Guide Mode (lock-free 1:1 sync), Zoom, Speed & Click
    void set_guide_gain_db(float db, bool persist_config = false);
    float guide_gain_db() const { return guide_gain_db_.load(std::memory_order_relaxed); }
    void set_guide_synth_mode(GuideSynthMode mode);
    GuideSynthMode guide_synth_mode() const {
        return static_cast<GuideSynthMode>(guide_synth_mode_.load(std::memory_order_acquire));
    }
    void set_hear_lead_enabled(bool enabled);
    bool hear_lead_enabled() const { return hear_lead_active_.load(std::memory_order_acquire); }
    void sync_guide_state_from_session(const VocalGuide& vg);
    void set_sing_zoom_bars(float bars, bool persist_config = false);
    float sing_zoom_bars() const { return sing_zoom_bars_.load(std::memory_order_relaxed); }
    bool has_sing_zoom_override() const { return sing_zoom_override_.load(std::memory_order_acquire); }
    void set_show_lyric_bounce(bool show, bool persist_config = false);
    bool show_lyric_bounce() const { return show_lyric_bounce_.load(std::memory_order_relaxed); }
    bool has_show_lyric_bounce_override() const { return show_lyric_bounce_override_.load(std::memory_order_acquire); }
    void set_practice_speed(float speed);
    float practice_speed() const { return practice_speed_.load(std::memory_order_relaxed); }
    void set_pre_roll_click_enabled(bool enabled);
    bool pre_roll_click_enabled() const { return pre_roll_click_enabled_.load(std::memory_order_relaxed); }
    void trigger_standalone_count_in(int beats = 4);
    bool is_counting_in() const { return count_in_active_.load(std::memory_order_relaxed); }
    int count_in_beat_index() const { return count_in_beat_idx_.load(std::memory_order_relaxed); }

    // Instant Take Replay inside SingGuide (R key -> immediate local headphone audition)
    bool replay_take(int take_idx = -1);
    void stop_replay();
    bool is_replaying_take() const { return replay_active_.load(std::memory_order_relaxed); }
    int replaying_take_idx() const { return replaying_take_idx_.load(std::memory_order_relaxed); }
    float replay_progress() const;

    // Live Peak-Hold Meter Getter, Clip-Hold Reset & Duck State (QA-observable)
    float peak_hold_dbfs() const { return pitch_tracker_.peak_hold_dbfs(); }
    void reset_peak_hold() { pitch_tracker_.reset_peak_hold(); }
    bool is_duck_engaged() const { return duck_engaged_; }
    float current_duck_gain() const { return duck_env_; }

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
    bool bw_playing() const;
    bool is_actively_playing() const { return is_playing() || bw_playing(); }
    // Thread-safe off-audio-thread stop request (consumed lock-free at top of render_stereo_block)
    void request_host_stop();
    int64_t playhead_sample() const { return playhead_.load(std::memory_order_relaxed); }
    bool loop_enabled() const { return loop_enabled_.load(std::memory_order_relaxed); }
    int64_t loop_start_sample() const { return loop_start_.load(std::memory_order_relaxed); }
    int64_t loop_end_sample() const { return loop_end_.load(std::memory_order_relaxed); }
    float meter_l() const { return meter_l_.load(std::memory_order_relaxed); }
    float meter_r() const { return meter_r_.load(std::memory_order_relaxed); }
    float phase_corr() const { return phase_corr_.load(std::memory_order_relaxed); }
    bool clap_linked() const;
    AlignSharedSync* shared_sync() const { return shm_; }

    // Extended Bitwig transport & 120 Hz micro-interpolated beat getters for SingGuide UI
    bool bw_recording() const;
    bool bw_looping() const;
    bool bw_pre_roll() const;
    double bw_loop_start_beats() const;
    double bw_loop_end_beats() const;
    double interpolated_song_beat() const;

    // Live MPM Pitch Tracker + Headroom Meter
    RealtimePitchTracker& pitch_tracker() { return pitch_tracker_; }
    const RealtimePitchTracker& pitch_tracker() const { return pitch_tracker_; }

    // Loop-Wrap & Non-ARA Hardened Take Capture controls
    void set_capture_armed(bool armed);
    bool capture_armed() const { return capture_armed_.load(std::memory_order_relaxed); }
    bool is_recording_take() const { return capturing_now_.load(std::memory_order_relaxed); }
    void set_capture_audio_threshold(float lin_thresh);
    void set_capture_min_seconds(double sec);
    CaptureDiagnostics capture_diagnostics() const;
    void feed_capture_block(const float* samples, int count, double block_beat, double bpm, uint32_t block_flags);
    bool pop_completed_capture(CompletedTakeCapture& out);
    void set_on_take_captured(std::function<void(CompletedTakeCapture&&)> cb);

    // Persist captured take dual-path WAV, analyze, score vs guide, run 8-metric mic coach & append to session
    int finalize_captured_take(Session& session, CompletedTakeCapture&& cap);

    // 1-Click Click-Loopback Hardware ADC Latency Calibration (~/.config/nova-align/audio.json)
    int input_latency_samples() const { return input_latency_samples_.load(std::memory_order_relaxed); }
    void set_input_latency_samples(int samples);
    float manual_latency_nudge_ms() const { return manual_latency_nudge_ms_.load(std::memory_order_relaxed); }
    void set_manual_latency_nudge_ms(float ms);
    bool load_audio_calibration();
    bool save_audio_calibration() const;
    bool load_audio_calibration_from(const std::string& path);
    bool save_audio_calibration_to(const std::string& path) const;
    void start_latency_calibration();
    CalibrationState calibration_state() const { return static_cast<CalibrationState>(calib_state_.load(std::memory_order_relaxed)); }
    float last_calibration_ms() const { return last_calib_ms_.load(std::memory_order_relaxed); }

    // Drain CLAP->App in_ring_l into MPM pitch tracker, calibrator & loop-wrap take capturer
    void poll_clap_input_ring();

    // Bidirectional inline v3 JSON sync between CLAP SHM and Workbench Session
    void sync_state_with_clap_shm(Session& session, std::mutex& sess_mutex, bool push_app_to_clap = false);

    // Called from SDL3 audio thread (or SHM bridge feeder)
    void render_stereo_block(float* out_interleaved, int frames);

private:
    struct FormantBiquad {
        float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        float z1 = 0.0f, z2 = 0.0f;
        void set_bandpass(float freq_hz, float q, float sr);
        float process(float x);
        void reset() { z1 = z2 = 0.0f; }
    };

    struct CueToneVoice {
        double phase = 0.0;
        int samples_left = 0;
        int total_samples = 0;
        int attack_samples = 384; // 8 ms @ 48 kHz
        float freq_hz = 261.63f;
        float gain = 0.35f;
        // Optional second note for IntervalCue arpeggio (Lead -> Harmony!)
        bool has_next = false;
        int next_delay_samples = 0;
        float next_freq_hz = 329.63f;
        float next_gain = 0.35f;
        int next_dur_samples = 22000;
        void reset();
        void trigger(float midi, float gain_lin, int dur_samples);
        void trigger_interval(float lead_midi, float target_midi, float gain_lin, int note_samples, int gap_samples);
        float tick(float sr);
    };

    struct GuideSynthVoice {
        double phase = 0.0;
        double vib_phase = 0.0;
        float env = 0.0f;
        float duck_gain = 1.0f;
        float smooth_midi = 60.0f;
        float note_age_sec = 0.0f;
        int last_vowel_id = -1;
        FormantBiquad f1, f2, f3;
        void reset();
        float tick(bool active, float target_midi, int vowel_id, bool vibrato_on,
                   GuideSynthTimbre timbre, float duck_target, float sr);
    };

    static void sdl_audio_cb(void* userdata, SDL_AudioStream* stream, int additional_amount, int total_amount);
    bool open_playback_stream_for_name(const std::string& preferred_name);
    void flush_active_capture_locked(double end_beat);
    void halt_all_playback_on_host_stop(); // Audio-thread-only! Off-thread callers use request_host_stop().
    void process_input_samples_for_capture(const float* samples, int count, double block_beat,
                                           double bpm, uint32_t block_flags);

    SDL_AudioStream* stream_ = nullptr;
    Session* session_ = nullptr;
    std::mutex* sess_mutex_ = nullptr;
    mutable std::mutex device_mutex_;
    std::mutex stream_mutex_; // Guards stream_ open/reopen/destroy (never locked inside sdl_audio_cb)
    std::string shm_name_ = ALIGN_SHM_NAME;
    std::string preferred_output_device_;
    std::string active_output_device_ = "Default";
    bool audio_device_enabled_ = false;

    std::atomic<bool> playing_{false};
    std::atomic<bool> loop_enabled_{false};
    std::atomic<int64_t> playhead_{0};
    double playhead_frac_ = 0.0;
    std::atomic<uint32_t> playhead_seek_gen_{0u};
    uint32_t last_seek_gen_ = 0u;
    std::atomic<int64_t> loop_start_{0};
    std::atomic<int64_t> loop_end_{0};
    std::atomic<float> meter_l_{0.0f};
    std::atomic<float> meter_r_{0.0f};
    std::atomic<float> phase_corr_{1.0f};

    // Guide Synth gain (-24..+12 dB), lock-free Hear Lead / Guide Mode, SingGuide zoom, speed & click state
    std::atomic<float> guide_gain_db_{0.0f};
    std::atomic<bool> guide_gain_override_{false};
    std::atomic<int32_t> guide_synth_mode_{static_cast<int32_t>(GuideSynthMode::AutoDuck)};
    std::atomic<int32_t> last_active_guide_mode_{static_cast<int32_t>(GuideSynthMode::AutoDuck)};
    std::atomic<bool> hear_lead_active_{true};
    std::atomic<bool> voices_reset_requested_{false};
    float guide_master_gain_ = 1.0f;
    bool guide_ramp_initialized_ = false;
    std::atomic<float> sing_zoom_bars_{4.0f};
    std::atomic<bool> sing_zoom_override_{false};
    std::atomic<bool> show_lyric_bounce_{true};
    std::atomic<bool> show_lyric_bounce_override_{false};
    std::atomic<bool> host_stop_requested_{false};
    bool prev_bw_playing_ = false;
    bool prev_play_active_ = false;
    int stop_fade_samples_ = 0;
    int stop_fade_total_ = 240;
    float stop_fade_l_ = 0.0f;
    float stop_fade_r_ = 0.0f;
    float last_out_l_ = 0.0f;
    float last_out_r_ = 0.0f;
    std::atomic<float> practice_speed_{1.0f};
    std::atomic<bool> pre_roll_click_enabled_{true};
    std::atomic<bool> count_in_active_{false};
    std::atomic<int> count_in_beat_idx_{-1};
    std::atomic<int> count_in_pending_beats_{0};
    int64_t count_in_samples_left_ = 0;
    int count_in_total_beats_ = 4;
    int last_click_beat_ = -999999;
    float click_phase_ = 0.0f;
    float click_freq_hz_ = 880.0f;
    int click_samples_left_ = 0;
    int click_total_samples_ = 864;

    // Instant Take Replay state
    std::mutex replay_mutex_;
    std::vector<float> replay_buf_;
    size_t replay_pos_ = 0;
    std::atomic<bool> replay_active_{false};
    std::atomic<int> replaying_take_idx_{-1};
    std::atomic<float> replay_progress_{0.0f};

    int shm_fd_ = -1;
    AlignSharedSync* shm_ = nullptr;
    uint32_t last_clap_state_gen_ = 0u;

    // Live MPM Pitch Tracker + Guide Synth voices (primary target + Ghost Lead ref + starting-pitch cue!)
    RealtimePitchTracker pitch_tracker_{static_cast<double>(SAMPLE_RATE)};
    GuideSynthVoice guide_voice_;
    GuideSynthVoice lead_ref_voice_;
    CueToneVoice cue_voice_;

    // Hysteresis Schmitt-trigger Auto-Duck state (calibrated to house_friendly_moderate)
    bool duck_engaged_ = false;
    int duck_hold_samples_ = 0;
    float duck_env_ = 1.0f;
    int last_cue_phrase_idx_ = -999;
    int last_preroll_cue_beat_ = -999999;
    int last_ci_cue_beat_ = -999;

    // Loop-wrap & non-ARA hardened capture state
    std::atomic<bool> capture_armed_{false};
    std::atomic<bool> capturing_now_{false};
    mutable std::mutex capture_mutex_;
    std::vector<float> capture_buf_;
    double capture_start_beat_ = 0.0;
    double capture_prev_beat_ = -1.0;
    double capture_bpm_ = 128.0;
    bool capture_in_progress_ = false;
    float capture_audio_threshold_ = 0.001f;
    double capture_min_seconds_ = 0.45;
    CaptureDiagnostics capture_diag_;
    std::string capture_var_id_;
    std::string capture_layer_id_;
    std::deque<CompletedTakeCapture> completed_captures_;
    std::function<void(CompletedTakeCapture&&)> on_take_captured_;

    // Click-loopback calibration state
    std::atomic<int> input_latency_samples_{0};
    std::atomic<float> manual_latency_nudge_ms_{0.0f};
    std::atomic<uint8_t> calib_state_{static_cast<uint8_t>(CalibrationState::Idle)};
    std::atomic<float> last_calib_ms_{0.0f};
    std::mutex calib_mutex_;
    int64_t calib_out_clock_ = 0;
    int64_t calib_in_clock_ = 0;
    int64_t calib_click_out_samples_[3]{};
    bool calib_click_detected_[3]{};
    int calib_click_lags_[3]{};
    int calib_clicks_emitted_ = 0;
    int calib_total_samples_ = 0;

    std::mutex preview_mutex_;
    std::vector<float> preview_buf_;
    size_t preview_pos_ = 0;
    bool preview_active_ = false;
};

} // namespace nova_align
