#pragma once

// Clean-room GPLv3 Polyphonic Analysis, Harmonic NMF Separation, STFT Resynthesis
// & Note-Driven Viterbi Chord Recognition for NOVA Align (Phase 2).
// Published methods:
//   - Klapuri (2003, 2006) whitened harmonic-sum salience & iterative cancellation
//   - Ewert & Mueller (2012) pitch-informed harmonic NMF (KL divergence)
//   - Laroche & Dolson (1999) phase-locked STFT partial shifting
//   - Fujishima (1999) / Bello & Pickens (2005) Viterbi HMM chord recognition

#include "nova_align_types.h"

#include <mutex>
#include <string>
#include <vector>

namespace nova_align {

// Optional 88-key neural note posteriorgram (A0=MIDI 21 .. C8=MIDI 108) from Basic Pitch (Phase 3)
struct PolyNeuralEvidence {
    int num_frames = 0;
    double hop_sec = 256.0 / 22050.0;
    std::vector<float> note_post; // num_frames * 88, values in [0, 1]

    bool valid() const { return num_frames > 0 && static_cast<int>(note_post.size()) >= num_frames * 88; }
};

// Klapuri whitened multi-F0 iterative extraction + repeated-note detection + candidate purifier.
// Populates `cb.notes` (active) and `cb.inactive_candidates` (for View 2 Note Assignment Mode).
void analyze_polyphonic_chord_nmf(
    const std::vector<float>& audio,
    ChordBlob& cb,
    int sample_rate,
    std::mutex& fftw_mutex,
    const PolyNeuralEvidence* neural_ev = nullptr
);

// Pitch-informed harmonic NMF separation + direct STFT phase-locked partial shifting,
// optional pick-attack background ownership, and natural decay ring-out lengthening.
// Bit-exact no-op when no note in `cb.notes` is edited.
void render_polyphonic_chord_nmf(
    std::vector<float>& audio,
    const ChordBlob& cb,
    int sample_rate,
    std::mutex& fftw_mutex
);

// Key-aware chord naming with flat spelling in flat keys and slash inversions (e.g. "C/E", "Bb/D")
std::string format_chord_symbol_aware(int root_pc, int bass_pc, int quality, int key_root_pc, int key_scale_kind);

// Classify a single ChordBlob directly from its active (edited) notes
void refresh_chord_label_from_notes(ChordBlob& cb, int key_root_pc, int key_scale_kind);

// Run Viterbi HMM chord smoothing across a sequence of ChordBlobs from their active notes
void viterbi_refresh_chords_from_notes(
    std::vector<ChordBlob>& chords,
    int key_root_pc,
    int key_scale_kind,
    float change_cost = 0.18f
);

// Parse a user-typed chord symbol ("Gm", "Gmaj7", "D/F#", "Asus4", "Bb") and minimally
// shift the chord's constituent notes to realize the new voicing!
bool revoice_chord_to_symbol(ChordBlob& cb, const std::string& target_symbol, int key_root_pc, int key_scale_kind);

// Promote an inactive candidate note into active `cb.notes` (Note Assignment Mode)
bool promote_inactive_candidate(ChordBlob& cb, int candidate_idx, int key_root_pc, int key_scale_kind);

} // namespace nova_align
