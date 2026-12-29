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

// Read active session key & BPM (prefers live Bitwig :61172 tempo over stale session-context.json)
bool query_bitwig_tempo(double& out_bpm, int timeout_ms = 350);
void sync_session_context_from_nova(Session& session);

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
bool set_bitwig_transport_playing(bool playing, int timeout_ms = 450);
bool toggle_bitwig_transport(int known_playing_hint = -1, bool* out_new_playing = nullptr, int timeout_ms = 450);

// Query active Bitwig project directory via :61172 (or empty if offline/unsaved)
std::string query_bitwig_project_dir();

// Migrate vault takes into <project_dir>/recordings/nova-align/takes/ via hardlink (or copy fallback)
#ifndef NOVA_ALIGN_MIGRATE_VAULT_DECLARED
#define NOVA_ALIGN_MIGRATE_VAULT_DECLARED
int migrate_vault_takes_to_project(Session& sess, const std::string& project_dir = "");
#endif

} // namespace nova_align
