#pragma once

#include "audio_preview.h"
#include "dsp_engine.h"
#include "nova_align_types.h"

#include <SDL3/SDL.h>
#include <SDL3_ttf/SDL_ttf.h>
#include <algorithm>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <sys/types.h>
#include <thread>
#include <unordered_map>
#include <vector>

namespace nova_align {

struct RectF {
    float x = 0, y = 0, w = 0, h = 0;
    bool contains(float px, float py) const {
        return px >= x && px <= x + w && py >= y && py <= y + h;
    }
    bool intersects(const RectF& o) const {
        return x < o.x + o.w && x + w > o.x && y < o.y + o.h && y + h > o.y;
    }
};

struct Color4 {
    float r = 1, g = 1, b = 1, a = 1;
};

struct CachedGlyphText {
    unsigned int tex_id = 0;
    int w = 0;
    int h = 0;
    uint64_t last_used_frame = 0;
};

class WorkbenchUI {
public:
    WorkbenchUI();
    ~WorkbenchUI();

    bool init(int width, int height, bool hidden_offscreen = false);
    void shutdown();

    void attach(Session* session, std::mutex* sess_mutex, AudioPreviewEngine* audio);
    void set_status(const std::string& msg);
    std::string get_status() const;
    void set_on_cue_bitwig_loop(std::function<void(double, double)> cb) { on_cue_bitwig_loop_ = std::move(cb); }
    void set_on_toggle_transport(std::function<void()> cb) { on_toggle_transport_ = std::move(cb); }
    void set_on_seek_transport(std::function<void(double, bool)> cb) { on_seek_transport_ = std::move(cb); }
    void set_sing_zoom_bars(float bars) { sg_zoom_bars_ = std::clamp(bars, 0.5f, 12.0f); }
    float sing_zoom_bars() const { return sg_zoom_bars_; }
    void notify_take_captured(const std::string& summary_toast);

    // Load WAV files dropped onto window or passed on CLI (sync_now=true for CLI/screenshot startup)
    void load_audio_files(const std::vector<std::string>& paths, bool sync_now = false);
    bool load_backing_file(const std::string& path, bool sync_now = false);

    // Session persistence, take management & MIDI export
    bool save_session();
    bool reload_session();
    bool export_selected_midi();
    bool delete_take_at(int idx);
    int clean_short_or_silent_takes(double min_sec = 2.0, float min_peak = 0.005f);
    void clear_all_solos();

    // Event handling & frame rendering
    bool process_event(const SDL_Event& ev);
    void handle_text_input(const char* utf8_text);
    void render_frame();

    // Capture current OpenGL backbuffer as PNG (for automated visual QA)
    bool save_screenshot_png(const std::string& path);
    bool run_qa_vocal_walkthrough(const std::string& out_dir);
    void select_chord_note(int chord_idx, int note_idx = -1);
    void set_view_range_sec(double start_sec, double end_sec);
    void set_open_select(const std::string& id);
    void set_poly_assign_mode(bool on) { poly_assign_mode_ = on; }
    void set_demo_sg_selection(int count);

    SDL_Window* window() const { return window_; }
    bool should_quit() const { return should_quit_; }
    bool has_active_animations() const {
        return any_anim_active_ || sg_needs_phrase_resynth_ ||
               sg_resynth_busy_.load(std::memory_order_relaxed);
    }
    bool has_pending_chart_sync() const { return sg_chart_dirty_.load(std::memory_order_acquire); }
    void flush_pending_chart_sync();
    double resolve_snap_beats(float px_per_beat) const;
    double last_render_cpu_ms() const { return last_render_cpu_ms_; }

private:
    struct SelectOption {
        std::string label;
        std::string sublabel;
        bool checked = false;
    };

    struct ActiveSelectOverlay {
        std::string id;
        RectF trigger_rect;
        std::vector<SelectOption> options;
        int current_index = 0;
        Color4 accent = {0.08f, 0.84f, 1.0f, 1.0f};
        float menu_min_w = 0.0f;
        std::function<void(int)> on_select;
    };

    // Low-level OpenGL 2D drawing helpers
    void begin_2d();
    void fill_rect(float x, float y, float w, float h, Color4 c);
    void stroke_rect(float x, float y, float w, float h, Color4 c, float lw = 1.0f);
    void fill_rounded_rect(float x, float y, float w, float h, float r, Color4 c);
    void fill_rounded_rect_grad(float x, float y, float w, float h, float r, Color4 top_c, Color4 bot_c);
    void stroke_rounded_rect(float x, float y, float w, float h, float r, Color4 c, float lw = 1.0f);
    void draw_shadow_rect(float x, float y, float w, float h, float r, float spread = 10.0f, float alpha = 0.36f);
    void fill_circle(float cx, float cy, float radius, Color4 c, int segs = 16);
    void draw_line(float x0, float y0, float x1, float y1, Color4 c, float lw = 1.0f);
    void draw_chevron(float cx, float cy, float size, float open_t, Color4 c);
    void draw_checkmark(float cx, float cy, float size, Color4 c);
    void draw_star_icon(float cx, float cy, float radius, bool filled, Color4 c);
    void draw_close_icon(float cx, float cy, float radius, Color4 c);
    void draw_play_icon(float cx, float cy, float size, bool playing, Color4 c);
    void draw_text(const std::string& text, float x, float y, Color4 c, bool small = false, bool bold = false);
    void draw_text_font(TTF_Font* font, const char* key_pfx, const std::string& text, float x, float y, Color4 c);
    float measure_text_w(const std::string& text, bool small = false, bool bold = false);
    float measure_text_w_font(TTF_Font* font, const char* key_pfx, const std::string& text);
    float text_line_h(bool small = false, bool bold = false) const;
    std::string truncate_to_width(const std::string& text, float max_w, bool small = false, bool bold = false);
    std::string truncate_to_width_font(TTF_Font* font, const char* key_pfx, const std::string& text, float max_w);
    std::string truncate_keep_suffix(const std::string& text, float max_w, bool small = false, bool bold = false);
    void reload_fonts_for_scale(float scale);
    void push_clip(float x, float y, float w, float h);
    void pop_clip();

    // 60fps UI-thread-only micro-animation helpers
    float animate_scalar(const std::string& key, float target, float speed = 18.0f);
    bool is_select_open() const { return !open_select_id_.empty(); }
    bool modal_overlay_open() const { return is_select_open() || sg_ctx_menu_open_ || pb_ctx_menu_open_ || take_ctx_menu_open_; }

    // Single-flight managed background job runner (snapshot under <1ms lock -> lock-free worker -> <2ms UI commit)
    struct AsyncJobState {
        std::atomic<bool> running{false};
        std::atomic<bool> cancel_requested{false};
        std::atomic<float> progress{0.0f};
        std::atomic<pid_t> active_child_pid{-1};
        std::mutex mutex;
        std::string stage_label;
        std::function<void()> pending_commit;
        std::thread worker;
    };
    bool start_async_job(const std::string& label,
                         std::function<std::function<void()>(AsyncJobState&)> work);
    void cancel_async_job();
    void drain_async_job_commit();
    void join_async_job();
    void dispatch_async_a2m(bool pull_first, bool keep_lyrics, bool use_current_take,
                            const std::string& explicit_audio_file = "");
    std::string resolve_hosted_or_selected_track_name() const;
    static int pick_best_lead_take_idx(const Session& sess);
    static std::string format_variation_source_badge(const VocalVariation& v);

    // Reusable UI widgets (immediate mode with hit-testing & smooth animations)
    bool draw_button(const std::string& id, RectF r, const std::string& label,
                     bool active = false, Color4 accent = {0.08f, 0.84f, 1.0f, 1.0f},
                     bool small = false, bool allow_input = true);
    bool draw_icon_button(const std::string& id, RectF r, int icon_kind,
                          bool active = false, Color4 accent = {0.08f, 0.84f, 1.0f, 1.0f},
                          bool allow_input = true);
    bool draw_toggle_switch(const std::string& id, RectF r, const std::string& label,
                            bool value, Color4 accent = {0.14f, 0.88f, 0.64f, 1.0f},
                            bool allow_input = true);
    void draw_select(const std::string& id, RectF r, const std::string& display_text,
                     const std::vector<SelectOption>& options, int current_index,
                     std::function<void(int)> on_select,
                     Color4 accent = {0.08f, 0.84f, 1.0f, 1.0f},
                     float menu_min_w = 0.0f, bool allow_input = true);
    void render_active_select_overlay();
    bool draw_slider(const std::string& id, RectF r, const std::string& label,
                     float& val, float vmin, float vmax, const std::string& unit_fmt,
                     Color4 accent = {0.08f, 0.84f, 1.0f, 1.0f}, bool allow_input = true);
    bool draw_strip_slider(const std::string& id, RectF r, const std::string& label,
                           float& val, float vmin, float vmax, const std::string& unit_fmt,
                           Color4 accent, bool allow_input, bool& out_started, bool& out_released);
    void draw_scrollbar(const std::string& id, RectF track, float& scroll_y,
                        float view_h, float content_h);
    void draw_loop_overlay(RectF area);

    // Layout & sub-view renderers
    void render_top_bar();
    void render_mode_strip(RectF area);
    void render_sidebar();
    void render_ruler(RectF area);
    void render_align_lanes(RectF area);
    void render_pitch_blobs(RectF area);
    void render_swipe_comp(RectF area);
    void render_sing_guide(RectF area);
    void render_bottom_bar();

    // Undo / Redo stack
    struct UndoEntry {
        int take_idx = -1;
        std::vector<PitchBlob> blobs;
        std::vector<BreathBlob> breaths;
        std::vector<WarpPin> pins;
        std::vector<ChordBlob> chords;
        float consonant_tightness = 0.95f;
        float vowel_tightness = 0.78f;
        float sibilant_duck_db = -6.0f;
        float breath_gain_db = -6.0f;
        bool match_guide_tail = true;
        float pitch_correct_pct = 0.0f;
        float pitch_drift_pct = 0.0f;
        float pitch_transition_pct = 35.0f;
        float vibrato_scale_pct = 100.0f;
        float vib_add_depth_c = 0.0f;
        float formant_shift_st = 0.0f;
        bool auto_formant_harmony = true;
        int32_t harmony_mode = HARM_UNISON;
        float transient_snap_pct = 0.0f;
        bool custom_transient_snap = false;
        float global_transient_snap_pct = 0.0f;
    };
    UndoEntry capture_undo_entry(int take_idx) const;
    void apply_undo_entry(const UndoEntry& e);
    void push_undo_snapshot(int take_idx = -1);
    void undo();
    void redo();

    // Selection & SHM helpers
    static int count_selected_blobs(const Take& tk);
    static void clear_blob_selection(Take& tk);
    void sync_shm_session_path(const std::string& path);
    static void SDLCALL on_backing_dialog_cb(void* userdata, const char* const* filelist, int filter);
    static void SDLCALL on_import_takes_dialog_cb(void* userdata, const char* const* filelist, int filter);
    static void SDLCALL on_guide_audio_dialog_cb(void* userdata, const char* const* filelist, int filter);

    // Coordinate conversions (locked variant expects caller holds *sess_mutex_)
    int64_t total_timeline_samples() const;
    int64_t total_timeline_samples_locked() const;
    float sample_to_x(int64_t samp, RectF canvas) const;
    int64_t x_to_sample(float x, RectF canvas) const;
    float midi_to_y(float midi, RectF canvas) const;
    float y_to_midi(float y, RectF canvas) const;

    SDL_Window* window_ = nullptr;
    SDL_GLContext gl_ctx_ = nullptr;
    TTF_Font* font_reg_ = nullptr;
    TTF_Font* font_bold_ = nullptr;
    TTF_Font* font_small_ = nullptr;
    TTF_Font* font_small_bold_ = nullptr;
    TTF_Font* font_choir_cur_ = nullptr;
    TTF_Font* font_choir_med_ = nullptr;
    TTF_Font* font_choir_next_ = nullptr;
    float font_scale_ = 1.0f;
    std::string font_path_reg_;
    std::string font_path_bold_;
    std::vector<RectF> clip_stack_;
    bool snap_animations_ = false;
    bool any_anim_active_ = false;
    double last_render_cpu_ms_ = 0.0;
    uint64_t last_frame_ns_ = 0;
    float anim_dt_ = 1.0f / 60.0f;
    std::unordered_map<std::string, float> anim_state_;
    std::unordered_map<std::string, float> text_w_cache_;

    // Segmented top-bar view pill spring animation
    float seg_pill_x_ = 0.0f;
    float seg_pill_w_ = 0.0f;
    bool seg_pill_init_ = false;

    // Unified animated Select dropdown state (rendered top-most outside all clips)
    std::string open_select_id_;
    float select_open_anim_ = 0.0f;
    float select_scroll_y_ = 0.0f;
    float select_max_scroll_ = 0.0f;
    bool select_sb_dragging_ = false;
    float select_sb_drag_off_ = 0.0f;
    ActiveSelectOverlay pending_select_overlay_{};
    bool has_pending_select_overlay_ = false;
    bool select_just_toggled_ = false;
    bool suppress_mouse_until_release_ = false;
    bool comp_swiping_ = false;
    AsyncJobState async_job_;
    RectF cancel_job_btn_rect_{};

    // Pitch view display mode (0=Ghosts+Rails, 1=Rails Only, 2=Clean Grid)
    int pitch_overlay_mode_ = 0;

    // Smooth UI-thread-only meter decay state
    float meter_l_smooth_ = 0.0f;
    float meter_r_smooth_ = 0.0f;
    float headroom_smooth_frac_ = 0.0f;

    Session* session_ = nullptr;
    std::mutex* sess_mutex_ = nullptr;
    AudioPreviewEngine* audio_ = nullptr;

    int win_w_ = 1440;
    int win_h_ = 860;
    uint64_t frame_num_ = 0;
    bool should_quit_ = false;
    bool drag_drop_hover_ = false;
    std::vector<std::string> pending_drop_files_;

    // Async native file dialog callback handoff (for + BED)
    std::mutex dialog_mutex_;
    std::string pending_backing_file_;
    std::vector<std::string> pending_import_take_files_;
    std::string pending_guide_audio_file_;

    // Viewport (time in samples, pitch in MIDI notes)
    double view_start_samp_ = 0.0;
    double view_end_samp_ = 48000.0 * 16.0;
    float pitch_min_midi_ = 45.0f; // A2
    float pitch_max_midi_ = 79.0f; // G5

    // Scrollable regions (persisted across frames, clamped against content height)
    float takes_scroll_y_ = 0.0f;
    float takes_max_scroll_ = 0.0f;
    int last_selected_take_idx_ = -1;
    RectF takes_list_rect_{};

    float inspector_scroll_y_ = 0.0f;
    float inspector_max_scroll_ = 0.0f;
    RectF inspector_rect_{};

    float align_scroll_y_ = 0.0f;
    float align_max_scroll_ = 0.0f;

    float comp_scroll_y_ = 0.0f;
    float comp_max_scroll_ = 0.0f;

    std::string active_scrollbar_id_;
    float scrollbar_drag_offset_y_ = 0.0f;

    // Mouse / interaction state
    float mouse_x_ = 0.0f;
    float mouse_y_ = 0.0f;
    bool mouse_down_ = false;
    bool mouse_just_pressed_ = false;
    bool mouse_double_clicked_ = false;
    bool mouse_just_released_ = false;
    bool mouse_right_pressed_ = false;
    bool shift_held_ = false;
    bool ctrl_held_ = false;
    bool alt_held_ = false;

    std::string active_slider_id_;
    enum class TransientSnapScope { Auto = 0, Track = 1, Global = 2 };
    TransientSnapScope transient_snap_scope_ = TransientSnapScope::Auto;
    bool slider_dirty_align_ = false;
    bool slider_dirty_pitch_ = false;
    bool slider_dirty_global_snap_ = false;

    // Ruler playhead seek & loop bracket drag
    bool dragging_ruler_ = false;
    bool dragging_loop_ = false;
    int64_t loop_drag_anchor_ = 0;

    bool panning_canvas_ = false;
    float pan_start_x_ = 0.0f;
    float pan_start_y_ = 0.0f;
    double pan_orig_start_ = 0.0;
    double pan_orig_end_ = 0.0;
    float pan_orig_pitch_min_ = 45.0f;
    float pan_orig_pitch_max_ = 79.0f;
    float pan_orig_scroll_y_ = 0.0f;
    double pan_orig_sg_beat_left_ = 0.0;
    float pan_orig_sg_pitch_pan_ = 0.0f;
    bool sg_manual_pan_ = false;
    double sg_manual_beat_left_ = 0.0;
    float sg_pitch_pan_st_ = 0.0f;
    double sg_last_computed_beat_left_ = 0.0;
    RectF sg_ruler_rect_{};
    bool sg_dragging_ruler_ = false;
    double last_ruler_seek_beat_ = -1e9;
    bool pending_seek_transport_ = false;
    double pending_seek_beat_ = 0.0;
    bool pending_seek_play_ = false;

    // Warp pin tool & drag state (View 1)
    AlignPinTool align_pin_tool_ = AlignPinTool::StretchAudio;
    int drag_pin_take_ = -1;
    int drag_pin_idx_ = -1;
    int64_t drag_pin_min_dst_ = 0;
    int64_t drag_pin_max_dst_ = 0;
    int64_t drag_pin_orig_dst_ = 0;
    int64_t drag_pin_orig_src_ = 0;

    // Pitch / Chord / Breath blob drag & marquee multi-select state (View 2)
    int drag_blob_idx_ = -1;
    int drag_chord_note_idx_ = -1;
    int drag_blob_mode_ = 0; // 1=pitch, 2=vibrato, 3=chord transpose, 4=chord note pitch, 5=breath gain, 6=blob left time, 7=blob right time
    float drag_blob_start_x_ = 0.0f;
    float drag_blob_start_y_ = 0.0f;
    float drag_blob_orig_val_ = 0.0f;
    std::vector<std::pair<int, float>> drag_multi_orig_vals_;
    int last_audition_st_ = -9999;
    float last_audition_midi_ = -9999.0f;
    uint64_t last_audition_ms_ = 0;
    int sg_last_audition_st_ = -9999;
    uint64_t sg_last_audition_ms_ = 0;
    int selected_breath_idx_ = -1;
    bool poly_assign_mode_ = false;

    bool marquee_active_ = false;
    float marquee_x0_ = 0.0f;
    float marquee_y0_ = 0.0f;
    float marquee_x1_ = 0.0f;
    float marquee_y1_ = 0.0f;

    int selected_blob_idx_ = -1;
    int selected_chord_idx_ = -1;
    int selected_chord_note_idx_ = -1;
    int pb_hover_blob_idx_ = -1;
    int pb_hover_frame_ = -1;
    bool pb_ctx_menu_open_ = false;
    float pb_ctx_x_ = 0.0f;
    float pb_ctx_y_ = 0.0f;
    int pb_ctx_blob_idx_ = -1;
    int pb_ctx_frame_ = -1;
    bool take_ctx_menu_open_ = false;
    float take_ctx_menu_x_ = 0.0f;
    float take_ctx_menu_y_ = 0.0f;
    int take_ctx_menu_idx_ = -1;

    // Apple-quality hover tooltip state (~350ms dwell, zero flicker, clamped in viewport)
    struct TooltipSpec {
        std::string id;
        RectF anchor;
        std::string title;
        std::string desc;
        std::string shortcut;
    };
    TooltipSpec frame_tooltip_{};
    bool has_frame_tooltip_ = false;
    std::string active_tooltip_id_;
    uint64_t tooltip_hover_start_ms_ = 0;

    // Deferred actions triggered during immediate-mode draw
    std::string pending_action_;
    std::string pending_switch_var_id_;
    std::string pending_switch_layer_id_;
    bool pending_clear_audits_ = false;
    int pending_take_idx_ = -1;
    bool needs_re_render_take_ = false;
    int re_render_take_idx_ = -1;
    int pending_blob_preview_take_ = -1;
    int pending_blob_preview_idx_ = -1;
    bool pending_sg_preview_ = false;
    int pending_sg_preview_pi_ = -1;
    int pending_sg_preview_si_ = -1;
    float pending_sg_preview_midi_ = 60.0f;
    float pending_sg_preview_base_midi_ = -1.0f;
    bool pending_tone_preview_ = false;
    float pending_tone_preview_midi_ = 60.0f;
    std::string pending_tone_preview_vowel_ = "AH";
    int pending_tone_preview_ms_ = 200;
    void queue_sg_preview(int phrase_idx, int syl_idx, float target_midi, float base_midi_override = -1.0f);
    void queue_tone_preview(float target_midi, const std::string& vowel_hint = "AH", int duration_ms = 200);

    // SingGuide & In-Comp coaching state
    void commit_sg_lyric_edit(bool advance_next = false);
    void commit_sg_lyric_edit_locked(bool advance_next = false);
    void cancel_sg_lyric_edit();
    void render_sg_context_menu();
    void render_pb_context_menu();
    void register_tooltip(const std::string& id, RectF anchor, const std::string& title,
                          const std::string& desc, const std::string& shortcut = "");
    void render_hover_tooltip();
    void update_cursor_kind(int kind);
    void apply_sg_from_take_locked(int take_idx, bool keep_lyrics);
    float sing_min_midi_ = 48.0f;
    float sing_max_midi_ = 69.0f;
    float sg_zoom_bars_ = 4.0f; // Default 4 full bars (16 beats) phrase window!
    RectF sg_highway_rect_{};
    RectF sg_guide_vol_rect_{};
    RectF sg_bed_vol_rect_{};
    bool sg_guide_vol_dirty_save_ = false;
    bool sg_prefs_dirty_save_ = false;
    std::string active_comp_layer_ = "lead";
    std::function<void(double, double)> on_cue_bitwig_loop_;
    std::function<void()> on_toggle_transport_;
    std::function<void(double, bool)> on_seek_transport_;
    PhraseAuditOverlay pending_redo_overlay_;
    std::string pending_gen_layer_role_;
    std::string pending_remove_layer_id_;
    std::string belt_interval_ = "+3rd";
    std::vector<std::string> sg_flash_layer_ids_;
    uint64_t sg_flash_until_ms_ = 0;
    std::string pending_output_device_;
    std::mutex toast_mutex_;
    std::string coach_toast_;
    uint64_t coach_toast_until_ms_ = 0;

    // SingGuide Piano-Roll Editor state (Grab/Slice/Range + move/resize/marquee/split/undo + live resynth + BW Sync)
    void mark_sg_phrase_dirty(int phrase_idx);
    void mark_sg_selected_phrases_dirty();
    void poll_sg_background_resynth();
    bool start_resynth_worker_locked(const std::string& py_bin, const std::string& script_path);
    void stop_resynth_worker_locked();
    void stop_resynth_worker();
    bool run_resynth_request_warm(const std::string& py_bin, const std::string& script_path,
                                  const std::string& req_json, std::string& resp_out);
    void queue_bw_section_punch(const std::string& track_name, bool ensure_guide_track,
                                const std::string& wav_path, double start_beat, double len_beats);
    void trigger_pb_section_punch_async(const Take& tk, int min_frame, int max_frame);

    PianoRollTool editor_tool_ = PianoRollTool::Grabber;
    bool inspector_show_advanced_ = false;
    bool sg_show_audit_hints_ = false;
    bool sg_range_dragging_ = false;
    bool sg_has_range_ = false;
    double sg_range_b0_ = 0.0;
    double sg_range_b1_ = 0.0;
    bool pb_range_dragging_ = false;
    bool pb_has_range_ = false;
    int64_t pb_range_s0_ = 0;
    int64_t pb_range_s1_ = 0;
    int pb_edit_min_frame_ = -1;
    int pb_edit_max_frame_ = -1;
    bool pb_glide_drift_dirty_ = false;
    bool sg_glide_drift_dirty_ = false;

    bool auto_punch_bitwig_ = false;
    std::set<int> sg_dirty_phrases_;
    uint64_t sg_dirty_since_ms_ = 0;
    bool sg_needs_phrase_resynth_ = false;
    std::atomic<uint64_t> sg_resynth_ticket_{0};
    std::atomic<bool> sg_resynth_busy_{false};
    std::atomic<bool> shutting_down_{false};
    std::atomic<int> resynth_threads_active_{0};
    std::mutex resynth_pipe_mutex_;
    pid_t resynth_pid_ = -1;
    int resynth_in_fd_ = -1;
    int resynth_out_fd_ = -1;
    std::string resynth_py_bin_;
    std::string resynth_script_path_;
    std::mutex sg_pending_audition_mutex_;
    GuideNoteRef sg_pending_audition_after_resynth_{-1, -1};
    bool sg_edit_is_new_note_ = false;
    bool sg_vib_slider_dirty_ = false;
    struct PendingBwPunch {
        bool active = false;
        std::string track_name;
        bool ensure_guide_track = false;
        std::string wav_path;
        double start_beat = 0.0;
        double len_beats = 4.0;
    };
    std::mutex bw_punch_mutex_;
    PendingBwPunch pending_bw_punch_;
    uint64_t bw_punch_retry_ms_ = 0;

    SDL_Cursor* cursor_default_ = nullptr;
    SDL_Cursor* cursor_ew_resize_ = nullptr;
    SDL_Cursor* cursor_move_ = nullptr;
    int current_cursor_kind_ = 0;
    int desired_cursor_kind_ = 0;

    bool output_picker_open_ = false;
    RectF output_picker_btn_rect_{};
    std::vector<std::string> cached_output_devices_;
    GuideUndoStack sg_undo_stack_;
    std::vector<GuideNoteRef> sg_selected_notes_;
    int sg_drag_mode_ = 0; // 0=none, 1=move_body, 2=resize_left, 3=resize_right, 4=marquee
    GuideNoteRef sg_drag_anchor_{};
    float sg_drag_start_x_ = 0.0f;
    float sg_drag_start_y_ = 0.0f;
    double sg_drag_orig_beat_ = 0.0;
    double sg_drag_orig_dur_ = 0.5;
    float sg_drag_orig_midi_ = 60.0f;
    int sg_drag_axis_lock_ = 0; // 0=free, 1=horiz, 2=vert (Shift lock)
    bool sg_slicer_pitch_drag_ = false;
    bool sg_drag_changed_ = false;
    VocalGuide sg_drag_base_guide_{};
    std::vector<GuideNoteRef> sg_drag_base_selected_;
    float sg_marquee_x0_ = 0.0f;
    float sg_marquee_y0_ = 0.0f;
    float sg_marquee_x1_ = 0.0f;
    float sg_marquee_y1_ = 0.0f;
    bool sg_marquee_additive_ = false;
    std::vector<GuideNoteRef> sg_marquee_base_selected_;
    GuideNoteRef sg_hover_note_{};
    int sg_hover_edge_ = 0;
    double sg_hover_beat_ = 0.0;
    bool sg_ctx_menu_open_ = false;
    float sg_ctx_x_ = 0.0f;
    float sg_ctx_y_ = 0.0f;
    GuideNoteRef sg_ctx_note_{};
    double sg_ctx_beat_ = 0.0;
    bool sg_a2m_snap_scale_ = true;
    bool sg_a2m_fold_range_ = true;
    bool sg_show_demo_tooltip_ = false;
    std::atomic<bool> sg_chart_dirty_{false};
    bool sg_edit_lyric_active_ = false;
    int sg_edit_phrase_idx_ = -1;
    int sg_edit_syl_idx_ = -1;
    std::string sg_edit_buf_;
    RectF sg_edit_rect_{};

    mutable std::mutex status_mutex_;
    std::string status_msg_ = "Import Audio, arm Track Capture, or drop WAV/FLAC onto this window.";
    std::unordered_map<std::string, CachedGlyphText> text_cache_;

    std::vector<UndoEntry> undo_stack_;
    std::vector<UndoEntry> redo_stack_;
    std::vector<Take> deleted_takes_undo_;
};

} // namespace nova_align
