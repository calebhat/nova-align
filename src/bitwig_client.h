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

// Read active session key & BPM from ~/.local/state/nova/session-context.json
void sync_session_context_from_nova(Session& session);

// Query Bitwig's native agent (127.0.0.1:61172) for audio tracks/clips,
// composite ALL unmuted punch-in clips per track onto unified track lanes,
// locate source WAVs in project recordings/, load & analyze all takes!
BitwigResult pull_takes_from_bitwig(Session& session, bool vocal_tracks_only = true);

// Render all unlocked takes to 24-bit 48 kHz WAVs and push back to Bitwig:
//   - ReturnMode::ReplaceInPlace (default): mute ALL original raw clips in Take::bw_clips,
//     import aligned WAVs onto exact same tracks at earliest clip beat with stretch="raw"
//   - ReturnMode::DuplicateTracksWithFX: duplicate source tracks (preserving full FX chains),
//     mute ALL duplicated raw clips, set track name & pan, and import rendered WAVs
//   - Harmony Clones AND Master Comp ALWAYS duplicate their parent track to inherit the full vocal FX chain!
BitwigResult render_back_to_bitwig(Session& session);

// Export a take's vocal melody or guitar chords as a Standard MIDI File (.mid)
// into <project_dir>/recordings/nova-align/ (or /tmp/nova-align-export/), and
// optionally import the MIDI notes onto a new Bitwig instrument track if bitwig-agent is reachable.
BitwigResult export_midi_to_bitwig(Session& session, int take_idx, std::string* out_mid_path = nullptr);

// Quick health check for Bitwig native agent (:61172)
bool is_bitwig_agent_reachable();

} // namespace nova_align
