#pragma once

#include "nova_align_types.h"
#include <string>
#include <vector>

namespace nova_align {

struct BitwigResult {
    bool ok = false;
    std::string message;
    int tracks_processed = 0;
    int tracks_created = 0;
    std::string exported_path;
};

struct LayerMixDefaults {
    float pan = 0.0f;       // -1..+1
    float gain_db = 0.0f;   // dB relative to 0 dB lead
};

// Default Chorus Mix Map pan/gain lookup (frozen Section 3.2 canonical vocabulary)
LayerMixDefaults default_mix_map_for_layer(const std::string& layer_id_or_name);

// Read active session key & BPM (prefers live DAW bridge tempo & key over stale session-context.json)
bool query_bitwig_tempo(double& out_bpm, int timeout_ms = 350);
bool query_bitwig_key(int32_t& out_root_pc, int32_t& out_scale_kind, int timeout_ms = 350);
bool query_session_context_file_key(int32_t& out_root_pc, int32_t& out_scale_kind, int64_t* inout_mtime_ns = nullptr);
bool parse_daw_key_json(const std::string& json, int32_t& out_root_pc, int32_t& out_scale_kind);
void sync_session_context_from_nova(Session& session);
bool auto_resolve_session_key(Session& session, const std::vector<float>* audio_hint = nullptr);

// Resolve a DAW arranger clip to its source WAV/FLAC/AIFF file in project recordings/ (recursive).
// For unnamed/generic clips, matches <TrackName>-*.wav / _*.wav /  *.wav by exact audio duration.
std::string resolve_clip_wav_path(const std::string& clip_name,
                                  const std::string& track_name,
                                  const std::string& preferred_project_dir,
                                  double expected_duration_sec = -1.0,
                                  const std::vector<std::string>* used_paths = nullptr,
                                  bool allow_fallback = true);

struct DetachedBitwigPull {
    BitwigResult result;
    double bpm = 128.0;
    double timeline_start_beat = 0.0;
    int32_t key_root_pc = 0;
    int32_t scale_kind = SCALE_MINOR;
    bool has_key = false;
    std::string project_dir;
    std::string title;
    int total_clips_composited = 0;
    std::vector<Take> takes;
};

// Lock-free DAW pull: fetch, composite, decode & analyze takes completely detached from Session mutex.
// target_track_name: "" = vocal tracks sweep; "__selected__" = active DAW selected track; else exact track name.
// include_comp_takes: when true, also loads recorded <TrackName>-<N>.wav comp takes as separate take lanes.
DetachedBitwigPull fetch_takes_from_bitwig_detached(const std::string& initial_project_dir = "",
                                                     double initial_bpm = 128.0,
                                                     int32_t initial_key_root = 0,
                                                     int32_t initial_scale_kind = SCALE_MINOR,
                                                     bool vocal_tracks_only = true,
                                                     const std::string& target_track_name = "",
                                                     bool include_comp_takes = false);

// Discover recorded comp take WAVs (<TrackName>-<N>.wav) in <project_dir>/recordings/
std::vector<std::string> discover_track_comp_take_wavs(const std::string& project_dir,
                                                       const std::string& track_name,
                                                       int max_takes = 12);

// Query currently selected track name from DAW bridge (empty if unavailable)
std::string query_daw_selected_track_name(int timeout_ms = 600);

// Merge a detached Bitwig pull into Session (upsert by bw_track_id/bw_track_name, preserving captured SingGuide takes)
BitwigResult merge_pulled_bitwig_takes(Session& session, DetachedBitwigPull&& pulled,
                                       bool preserve_captured_takes = true);

// Query Bitwig's native agent (127.0.0.1:61172) for audio tracks/clips,
// composite ALL unmuted punch-in clips per track onto unified track lanes,
// locate source WAVs in project recordings/, load & analyze all takes!
BitwigResult pull_takes_from_bitwig(Session& session, bool vocal_tracks_only = true);

// Render all unlocked takes to 24-bit 48 kHz WAVs and push back to Bitwig:
//   - Stops Bitwig transport via :61172 before any clips.import(stretch="raw")
//   - Strips cloned Slot 0 NOVAAlign.clap & disarms duplicated tracks via :61172 devices.list + UDP :50701
//     (preserving Live Vocals arm and 100% of downstream NOVASynthFX!)
//   - Applies Chorus Mix Map pan/gain defaults when duplicating layer/harmony tracks
BitwigResult render_back_to_bitwig(Session& session);

// Multi-layer SingGuide 1-click export: exports all comped/aligned layers (or specified layer_ids)
// onto duplicated Live Vocals tracks (or optional session.export_template_track_id), strips Slot 0
// NOVAAlign.clap, disarms duplicates, restores Live Vocals arm, and applies default Chorus Mix Map!
BitwigResult export_layers_to_bitwig(Session& session,
                                     const std::vector<std::string>& layer_ids = {},
                                     bool apply_mix_map = true,
                                     bool reuse_fresh_lanes = false);

// Export a take's vocal melody or guitar chords as a Standard MIDI File (.mid)
// into <project_dir>/recordings/nova-align/ (or /tmp/nova-align-export/), and
// optionally import the MIDI notes onto a new Bitwig instrument track if bitwig-agent is reachable.
BitwigResult export_midi_to_bitwig(Session& session, int take_idx, std::string* out_mid_path = nullptr);

// Live transport-safe in-place section clip punch onto Bitwig arranger track.
// Returns {ok:false, message:"DEFERRED_WHILE_PLAYING"} when Bitwig transport is actively playing.
BitwigResult punch_section_wav_in_place_to_bitwig(const std::string& target_track_name,
                                                  bool ensure_guide_track,
                                                  const std::string& wav_path,
                                                  double start_beat,
                                                  double len_beats);

// Quick health check for Bitwig native agent (:61172)
bool is_bitwig_agent_reachable();

// Spacebar / Transport pass-through decision & Bitwig Play/Pause RPCs (:61172 TCP + :50701 UDP fallback)
enum class SpacebarAction : int {
    Ignore = 0,
    ToggleBitwig = 1,
    ToggleLocal = 2,
};
SpacebarAction resolve_spacebar_action(bool text_edit_active, bool bitwig_connected);
bool query_bitwig_transport_playing(bool& out_playing, int timeout_ms = 350);
bool set_bitwig_transport_position(double position_beats, int set_playing = -1, int timeout_ms = 400);
bool set_bitwig_transport_playing(bool playing, int timeout_ms = 450, double position_beats = -1.0);
bool toggle_bitwig_transport(int known_playing_hint = -1, bool* out_new_playing = nullptr, int timeout_ms = 450, double position_beats = -1.0);

// Query active Bitwig project directory via :61172 (or empty if offline/unsaved)
std::string query_bitwig_project_dir();

// Migrate vault takes into <project_dir>/recordings/nova-align/takes/ via hardlink (or copy fallback)
#ifndef NOVA_ALIGN_MIGRATE_VAULT_DECLARED
#define NOVA_ALIGN_MIGRATE_VAULT_DECLARED
int migrate_vault_takes_to_project(Session& sess, const std::string& project_dir = "");
#endif

} // namespace nova_align
