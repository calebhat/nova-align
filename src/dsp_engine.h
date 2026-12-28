#pragma once

#include "nova_align_types.h"
#include <string>
#include <vector>

namespace nova_align {

// Audio I/O (auto-resamples to 48 kHz mono float32; writes 24-bit 48 kHz WAV)
bool load_audio_file_mono_48k(const std::string& path, std::vector<float>& out_mono, std::string* err = nullptr);
bool save_wav_24bit_48k(const std::string& path, const std::vector<float>& mono, std::string* err = nullptr);

// Backing Instrumental Reference Track (mixed in AudioPreviewEngine only, NEVER exported with vocals)
bool load_backing_track(Session& session, const std::string& path, std::string* err = nullptr);

// Vocal-to-MIDI & Guitar-Chords-to-MIDI Exporter (Standard MIDI File Type-0 with exact BPM tempo meta-event)
bool export_take_to_midi(const Session& session, int take_idx, const std::string& out_mid_path, std::string* err = nullptr);

// Feature extraction, YIN F0 tracking, 12-bin chroma, Blood 3-zone / pick-transient
// classification, interactive pitch blobs, & Polyphonic chord segmentation
void analyze_take(Take& take, int32_t root_pc = 0, int32_t scale_kind = SCALE_MINOR);

// Auto-infer VocalMono / GuitarPoly / BassMono from take/track name
TrackMode infer_track_mode(const std::string& name);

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

// Rebuild `take.edited_midi` from its PitchBlobs + take pitch/harmony/vibrato settings + optional Guide pitch
void compute_edited_pitch_contour(Take& take, const Take* guide, int32_t root_pc, int32_t scale_kind);

// Render `take.rendered_audio`:
//   1. Consonant-protected 3-zone time stretching (rigid T/S/K/P translation + vowel stretch + room-tone gap fill)
//   2. Optional double-take sibilant/consonant ducking
//   3. Formant-preserving TD-PSOLA pitch/drift/vibrato/harmony/formant & per-blob gain synthesis
void render_take(Take& take, const Take* guide, int32_t root_pc, int32_t scale_kind);

// Parallel multi-threaded batch align & render across all unlocked takes
void align_and_render_session(Session& session, bool only_selected = false);

// Duplicate an existing take into a new Harmony Clone lane ready for instant harmony shaping
int duplicate_take_as_harmony(Session& session, int source_idx, int32_t harmony_mode, float pan = 0.0f);

// Interactive blob editing helpers
bool split_blob_at_frame(Take& take, int frame);
bool merge_blob_with_next(Take& take, int blob_idx);

// Diagnostic alignment lag & phase correlation verifier
AlignMetrics measure_alignment_metrics(const Take& guide, const Take& take, bool use_rendered);

// Session JSON persistence (.novaalign sidecar)
bool save_session_json(const Session& session, const std::string& path, std::string* err = nullptr);
bool load_session_json(Session& session, const std::string& path, std::string* err = nullptr);

// Key string parser ("Dm", "C#m", "F", "Gb major", etc.)
void parse_key_string(const std::string& key_str, int32_t& out_root_pc, int32_t& out_scale_kind);

} // namespace nova_align
