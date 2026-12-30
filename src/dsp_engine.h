#pragma once

#include "nova_align_types.h"
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <sys/types.h>
#include <vector>

namespace nova_align {

// Audio I/O (auto-resamples to 48 kHz mono/stereo float32; writes 24-bit 48 kHz WAV)
bool load_audio_file_mono_48k(const std::string& path, std::vector<float>& out_mono, std::string* err = nullptr);
bool load_audio_file_stereo_48k(const std::string& path, std::vector<float>& out_l, std::vector<float>& out_r, std::string* err = nullptr);
bool save_wav_24bit_48k(const std::string& path, const std::vector<float>& mono, std::string* err = nullptr);

// Backing Instrumental Reference Track (stereo planar previewed in AudioPreviewEngine only, NEVER exported with vocals)
bool load_backing_track(Session& session, const std::string& path, std::string* err = nullptr);
bool load_backing_track_stereo(Session& session, const std::string& path,
                               double start_beat = 0.0, float gain_db = -6.0f,
                               bool override_mix = true, std::string* err = nullptr);

// Decode and attach a 48 kHz mono float32 guide vocal WAV directly onto a VocalLayer (lock-free, decodes in caller thread)
bool load_layer_guide_vocal(VocalLayer& layer, const std::string& path,
                            double start_beat, double wav_bpm,
                            const std::string& source, std::string* err = nullptr);

// Hash active variation's phrase beats/pitches/lyrics into a deterministic 16-hex string
std::string compute_variation_chart_hash(const VocalVariation& var);
std::string compute_active_guide_chart_hash(const VocalGuide& guide);

// Vocal-to-MIDI & Guitar-Chords-to-MIDI Exporter (Standard MIDI File Type-0 with exact BPM tempo meta-event)
bool export_take_to_midi(const Session& session, int take_idx, const std::string& out_mid_path, std::string* err = nullptr);

// Feature extraction, YIN F0 tracking, 12-bin chroma, Blood 3-zone / pick-transient
// classification, interactive pitch blobs, & Polyphonic chord segmentation
void analyze_take(Take& take, int32_t root_pc = 0, int32_t scale_kind = SCALE_MINOR);

// Recompute take.waveform_peaks (2048 min/max bins) from current raw/rendered audio
void update_take_waveform_peaks(Take& take);

// Auto-infer VocalMono / GuitarPoly / BassMono from take/track name
TrackMode infer_track_mode(const std::string& name);

// Audio-content auto-classification (Basic Pitch polyphony gate + pitch cues + filename fallback)
TrackMode auto_detect_track_mode(const std::vector<float>& mono_48k, const std::string& name_hint);

// Expose shared FFTW plan mutex for clean-room DSP submodules & tests
std::mutex& dsp_fftw_mutex();

// Sub-sample phase alignment + polarity flip check (for Guitar DI+Amp or tight L/R doubles!)
void apply_subsample_phase_lock(Take& take, const Take& guide);

// Phase 2 Swipe-Comp Engine: auto-pick highest-scoring take per bar/phrase or swipe manually
void auto_pick_swipe_comp(Session& session, double beats_per_slice = 4.0);
void set_comp_slice_take(Session& session, int slice_idx, int take_idx);
void render_master_comp(Session& session);

// Align `take` against `guide` using Blood consonant-protected DTW + manual warp pin overrides
void align_take_to_guide(Take& take, const Take& guide, int64_t range_start = 0, int64_t range_end = 0);

// Clear manual warp pins on `take` and re-align cleanly against `guide`
void reset_take_alignment(Take& take, const Take* guide, int32_t root_pc, int32_t scale_kind);

// Rebuild `take.dtw_map_src` piecewise linearly from `take.warp_pins`
void rebuild_dtw_map_from_warp_pins(Take& take);

// Rebuild `take.edited_midi` from its PitchBlobs + take pitch/harmony/vibrato settings + optional Guide pitch
void compute_edited_pitch_contour(Take& take, const Take* guide, int32_t root_pc, int32_t scale_kind);

// Render `take.rendered_audio`:
//   1. Consonant-protected 3-zone time stretching (rigid T/S/K/P translation + vowel stretch + room-tone gap fill)
//   2. Optional double-take sibilant/consonant ducking
//   3. Formant-preserving TD-PSOLA pitch/drift/vibrato/harmony/formant & per-blob gain synthesis
void render_take(Take& take, const Take* guide, int32_t root_pc, int32_t scale_kind);

// Incrementally re-render destination sample span [dst_s0, dst_s1) into `take.rendered_audio`
void render_take_span(Take& take, const Take* guide, int32_t root_pc, int32_t scale_kind, int64_t dst_s0, int64_t dst_s1);

// Parallel multi-threaded batch align & render across all unlocked takes
void align_and_render_session(Session& session, bool only_selected = false);

// Re-render all unlocked takes in parallel (without re-running DTW alignment)
void render_all_takes_session(Session& session);

// 3-tier (Global -> Per-Track -> Per-Selected-Note) word start/end Transient Snap helpers
struct EffectiveBlobTimeOffsets {
    float start_offset_ms = 0.0f;
    float end_offset_ms = 0.0f;
    float snap_start_ms = 0.0f;
    float snap_end_ms = 0.0f;
    float eff_snap_pct = 0.0f;
    int src_f0 = 0;
    int src_f1 = 0;
    int dst_f0 = 0;
    int dst_f1 = 0;
};
double resolve_transient_snap_grid_beats(float piano_roll_snap_beats);
float effective_take_transient_snap_pct(const Session& session, const Take& take);
float effective_blob_transient_snap_pct(const Take& take, const PitchBlob& blob);
void sync_transient_snap_context(Session& session);
std::vector<EffectiveBlobTimeOffsets> compute_effective_blob_time_offsets(const Take& take);

// Promote the highest-scoring eligible take (optionally filtered by layer_id) as session guide; returns promoted take index or -1
int auto_promote_best_guide_take(Session& session, const std::string& layer_id = "");

// Duplicate an existing take into a new Harmony Clone lane ready for instant harmony shaping
int duplicate_take_as_harmony(Session& session, int source_idx, int32_t harmony_mode, float pan = 0.0f);

// Ceiling-safe Harmony Clone: auto-avoids sung notes > F4/G4 by routing to -3rd/-6th below or DSP sheen
int duplicate_take_as_ceiling_safe_harmony(Session& session, int source_idx, int32_t requested_harmony_mode, float pan = 0.0f);

// Clone active Lead phrases/syllables into a ceiling-safe VocalLayer inside VocalGuide
// (target_role: "harm_lo3" | "double_l" | "double_r" | "oohs" | "harm_hi3")
bool generate_ceiling_safe_layer_in_guide(Session& sess, const std::string& target_role);

// Auto-compute consonant lead-in pre_beat_offset_ms (0/35/60/95/125 ms) & optional onset_c from lyric text
float compute_pre_beat_offset_ms_for_text(const std::string& text, std::string* out_onset_c = nullptr);

// English Syllabification, Auto-Healer & Sheet-Music Choir Teleprompter Word Assembler
struct ChoirWordSpan {
    std::string display_word;
    std::vector<int> syl_indices;
    std::vector<std::pair<size_t, size_t>> char_ranges; // (offset, length) in display_word per syllable
};
bool is_single_syllable_english_word(const std::string& word);
std::vector<std::string> split_english_word_syllables(const std::string& word, int target_count = 0);
void normalize_vocal_phrase_syllables(VocalPhrase& phrase);
void normalize_vocal_guide_syllables(VocalGuide& guide);
std::vector<ChoirWordSpan> assemble_choir_phrase_words(const VocalPhrase& phrase);
std::string format_pitch_pill_syllable(const VocalPhrase& phrase, size_t syl_idx);

// Immediate Early Phrase Promotion selector for the top Choir Teleprompter:
// promotes Phrase i+1 into the main line the instant playhead passes Phrase i's final syllable end.
struct ChoirPhraseSelection {
    int current_idx = -1;
    int next_idx = -1;
    bool in_breath_leadin = false;
    double beats_until_start = 0.0;
    double leadin_window_beats = 0.0;
    double current_start_beat = 0.0;
    double current_end_beat = 0.0;
};
ChoirPhraseSelection select_choir_teleprompter_phrases(const VocalLayer& layer, double now_beat);

// Sheet-Music Below-Note Lyric Layout with Smart Horizontal Anti-Overlap Stagger
// Guarantees ZERO ".." truncation and ZERO overlapping labels even at full 8-Bar zoom-out.
struct SheetLyricLabelInput {
    int phrase_idx = 0;
    int syl_idx = 0;
    std::string text;
    float note_x0 = 0.0f;
    float note_x1 = 0.0f;
    float note_top_y = 0.0f;
    float note_bottom_y = 0.0f;
    float text_w = 0.0f;
    float text_h = 14.0f;
    bool stressed = false;
    bool active = false;
};

struct SheetLyricLabelPlacement {
    int phrase_idx = 0;
    int syl_idx = 0;
    std::string text;
    float pill_x = 0.0f;
    float pill_y = 0.0f;
    float pill_w = 0.0f;
    float pill_h = 0.0f;
    float text_x = 0.0f;
    float text_y = 0.0f;
    float anchor_x = 0.0f;
    float anchor_y = 0.0f;
    float note_top_y = 0.0f;
    int tier = 0;
    bool placed_above = false;
    bool needs_leader = false;
    bool stressed = false;
    bool active = false;
};

std::vector<SheetLyricLabelPlacement> layout_sheet_music_lyric_labels(
    const std::vector<SheetLyricLabelInput>& inputs,
    float canvas_x0,
    float canvas_x1,
    float canvas_y0,
    float canvas_y1,
    float tier_step_y = 16.0f,
    float h_pad = 4.0f,
    float min_gap_x = 3.0f);

// Auto-migrate vault takes into <project_dir>/recordings/nova-align/takes/ (hardlink or copy fallback)
#ifndef NOVA_ALIGN_MIGRATE_VAULT_DECLARED
#define NOVA_ALIGN_MIGRATE_VAULT_DECLARED
int migrate_vault_takes_to_project(Session& sess, const std::string& project_dir = "");
#endif

// Interactive blob editing helpers
bool split_blob_at_frame(Take& take, int frame);
int split_blobs_at_sample_range(Take& take, int64_t start_samp, int64_t end_samp);
bool merge_blob_with_next(Take& take, int blob_idx);

// Diagnostic alignment lag & phase correlation verifier
AlignMetrics measure_alignment_metrics(const Take& guide, const Take& take, bool use_rendered);

// ---------------------------------------------------------------------------
// SingGuide v3 Engine: Scoring, Guide-Aware Auto-Comp, Snap-to-Guide, Vault & v3 State
// ---------------------------------------------------------------------------
std::string generate_session_uuid();
std::string compute_audio_sha256_16(const std::vector<float>& mono);

bool compress_zlib(const std::string& raw, std::vector<uint8_t>& out_comp);
bool decompress_zlib(const uint8_t* comp, size_t comp_len, size_t expected_raw_len, std::string& out_raw);

// Dual-path WAV vault persistence (<project_dir>/recordings/nova-align/takes/ + ~/.local/share/nova-align/vault/<uuid>/)
bool persist_take_wav_dual(const Session& session, Take& take, std::string* err = nullptr);
std::string resolve_take_wav_path(const Session& session, const Take& take);
bool load_take_audio_and_apply_deltas(const Session& session, Take& take, std::string* err = nullptr);
void load_session_audio_async(Session& session, std::mutex& sess_mutex,
                              std::function<void()> on_done = nullptr,
                              std::shared_ptr<std::atomic<bool>> stop_flag = nullptr);

// Score a recorded take against its target VocalGuide layer (pitch %, P-center pocket ms, composite 0..1)
GuideScore score_take_against_guide(const Session& session, const Take& take, const VocalLayer* layer = nullptr);

// In-Take / In-Comp / In-Process Phrase Audit Overlays (auto-populated after capture or pushed via audit.set IPC)
std::vector<PhraseAuditOverlay> build_basic_phrase_audits(const Session& session, const Take& take);
bool apply_audit_overlays_json(Session& session, const std::string& json_body, int take_id = -1, std::string* err = nullptr);

// Phrase-boundary Guide-Aware Auto-Comp per layer (updates session.comp_by_layer and mirrors lead -> master_comp)
void auto_comp_layer_guide_aware(Session& session, const std::string& layer_id);
void render_layer_comp(Session& session, const std::string& layer_id);

// 1-Click "Snap to Vocal Guide" tuning preserving organic vibrato & applying drift smoothing
bool snap_to_vocal_guide(Session& session, int take_idx, float amount_pct = 80.0f, float drift_pct = 50.0f, float preserve_vibrato_pct = 85.0f, bool only_selected = false);
int snap_layer_to_vocal_guide(Session& session, const std::string& layer_id, float amount_pct = 80.0f, float drift_pct = 50.0f, float preserve_vibrato_pct = 85.0f);

// Session JSON v3 persistence (.novaalign sidecar + compact sparse string for CLAP 'NAV3' state)
std::string serialize_session_v3_json(const Session& session, bool sparse_for_clap_state = false);
bool deserialize_session_json_str(Session& session, const std::string& json_body, bool lazy_audio = false, std::string* err = nullptr);
std::string serialize_vocal_guide_json(const VocalGuide& guide);
bool deserialize_vocal_guide_json_str(VocalGuide& out_guide, const std::string& json_body, std::string* err = nullptr);

bool save_session_json(Session& session, const std::string& path, std::string* err = nullptr);
bool save_session_json(const Session& session, const std::string& path, std::string* err = nullptr);
bool load_session_json(Session& session, const std::string& path, std::string* err = nullptr);

// Key string parser ("Dm", "C#m", "F", "Gb major", etc.)
void parse_key_string(const std::string& key_str, int32_t& out_root_pc, int32_t& out_scale_kind);

// DAW-agnostic audio key estimation fallback (FFTW3f chroma histogram + Krumhansl-Schmuckler major/minor).
// Accurate on harmonic chords, backing beds, or tonal vocal takes; returns false on silence/noise.
bool detect_key_from_audio(const std::vector<float>& audio, int sample_rate,
                           int32_t& out_root_pc, int32_t& out_scale_kind);

// ---------------------------------------------------------------------------
// SingGuide Interactive Piano-Roll Editor Operations & 64-Step Undo/Redo Stack
// ---------------------------------------------------------------------------
struct GuideNoteRef {
    int phrase_idx = -1;
    int syl_idx = -1;
    bool operator==(const GuideNoteRef& o) const {
        return phrase_idx == o.phrase_idx && syl_idx == o.syl_idx;
    }
    bool operator<(const GuideNoteRef& o) const {
        return (phrase_idx != o.phrase_idx) ? (phrase_idx < o.phrase_idx) : (syl_idx < o.syl_idx);
    }
};

struct GuideUndoStack {
    std::vector<VocalGuide> undo_states;
    std::vector<VocalGuide> redo_states;
    size_t max_steps = 64;

    void push(const VocalGuide& current);
    bool can_undo() const { return !undo_states.empty(); }
    bool can_redo() const { return !redo_states.empty(); }
    bool undo(VocalGuide& guide);
    bool redo(VocalGuide& guide);
    void clear();
};

double snap_beat_value(double beat, double snap_beats);
void rebuild_phrase_metadata(VocalPhrase& phrase);
void normalize_layer_phrases_after_edit(VocalLayer& layer);

bool guide_move_notes(VocalLayer& layer,
                      const std::vector<GuideNoteRef>& refs,
                      double delta_beats,
                      float delta_semitones,
                      double snap_beats,
                      float min_midi = 36.0f,
                      float max_midi = 84.0f,
                      std::vector<GuideNoteRef>* out_updated_refs = nullptr);

bool guide_resize_note_left(VocalLayer& layer,
                            GuideNoteRef ref,
                            double new_start_beat,
                            double snap_beats,
                            double min_dur_beats = 0.125,
                            GuideNoteRef* out_updated_ref = nullptr);

bool guide_resize_note_right(VocalLayer& layer,
                             GuideNoteRef ref,
                             double new_end_beat,
                             double snap_beats,
                             double min_dur_beats = 0.125);

GuideNoteRef guide_add_note(VocalLayer& layer,
                            double start_beat,
                            double duration_beats,
                            float midi_pitch,
                            const std::string& text = "la",
                            double snap_beats = 0.5);

bool guide_split_note(VocalLayer& layer,
                      GuideNoteRef ref,
                      double split_beat = -1.0,
                      double min_dur_beats = 0.125,
                      GuideNoteRef* out_second_ref = nullptr);

int guide_split_range_edges(VocalLayer& layer,
                            double range_start_beat,
                            double range_end_beat,
                            double min_dur_beats = 0.125,
                            std::vector<GuideNoteRef>* out_inside_refs = nullptr);

int guide_delete_notes(VocalLayer& layer, const std::vector<GuideNoteRef>& refs);

bool guide_snap_notes_to_key(VocalLayer& layer,
                             const std::vector<GuideNoteRef>& refs,
                             int32_t root_pc,
                             int32_t scale_kind);

GuideNoteRef guide_duplicate_note(VocalLayer& layer, GuideNoteRef ref);

int update_guide_syllable_lyric(VocalPhrase& phrase, int syl_idx, const std::string& new_text);

// ---------------------------------------------------------------------------
// Vocal / Hum Audio-to-MIDI Guide Layer Converter & Phrasing Reference Export
// ---------------------------------------------------------------------------
struct ExternalWordTiming {
    std::string word;
    double start_beat = 0.0;
    double end_beat = 0.0;
    std::string section;
    int phrase_idx = -1;
};

struct AudioToGuideOptions {
    double start_beat = 0.0;
    double bpm = 128.0;
    int32_t key_root_pc = 0;
    int32_t scale_kind = SCALE_MINOR;
    bool snap_to_scale = true;
    bool map_existing_lyrics = true;
    bool fold_to_vocal_profile = false;
    int profile_floor_midi = 43;
    int profile_soft_ceiling_midi = 62;
    int profile_hard_ceiling_midi = 65;
    double phrase_gap_beats = 1.5;
    double min_note_ms = 120.0;
    double max_unvoiced_bridge_ms = 70.0;
    float pitch_jump_semitones = 0.82f;
    double pitch_jump_hold_ms = 85.0;
    std::string default_hum_label;
    std::vector<ExternalWordTiming> external_word_timings;
    bool strict_scale_snap = false;
    float soft_bias_keep_st = 0.35f;
    float soft_bias_max_pull_st = 0.62f;
    float hysteresis_st = 0.22f;
    double scoop_trim_head_ms = 45.0;
    double scoop_trim_tail_ms = 20.0;
    double absorb_transition_ms = 130.0;
    double post_merge_gap_ms = 80.0;
    double onset_comp_ms = 10.0;
};

struct AudioToGuideResult {
    bool ok = false;
    std::string message;
    std::string align_engine = "dp";
    int notes_detected = 0;
    int phrases_created = 0;
    int lyrics_mapped = 0;
    VocalLayer layer;
};

bool run_optional_ctc_word_aligner(
    const std::string& wav_path,
    const VocalLayer& lyrics_source,
    double start_beat,
    double bpm,
    std::vector<ExternalWordTiming>& out_timings,
    std::string* engine_out = nullptr,
    double take_duration_beats = 0.0,
    int timeout_ms = 12000,
    std::atomic<bool>* cancel_flag = nullptr,
    std::atomic<pid_t>* child_pid_out = nullptr);

AudioToGuideResult convert_audio_to_vocal_guide_layer(
    const std::vector<float>& mono_48k,
    const AudioToGuideOptions& opts,
    const VocalLayer* existing_lyrics_source = nullptr);

// Generic anonymized phrasing-reference export (~/.local/state/nova-align/user-phrasing-ref.json)
bool export_user_phrasing_reference(const Session& session, const std::string& out_path = "");

} // namespace nova_align
