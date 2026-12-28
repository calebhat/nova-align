#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace nova_align {

static constexpr int SAMPLE_RATE = 48000;
static constexpr int HOP_SAMPLES = 240;     // 5.0 ms @ 48 kHz
static constexpr int FFT_SIZE = 1024;       // 21.3 ms window
static constexpr float HOP_SEC = static_cast<float>(HOP_SAMPLES) / static_cast<float>(SAMPLE_RATE);

enum ZoneKind : uint8_t {
    ZONE_SILENCE = 0,
    ZONE_VOWEL = 1,
    ZONE_CONSONANT = 2,
    ZONE_BREATH = 3,
};

enum ScaleKind : int32_t {
    SCALE_CHROMATIC = 0,
    SCALE_MAJOR = 1,
    SCALE_MINOR = 2,
    SCALE_HARMONIC_MINOR = 3,
    SCALE_DORIAN = 4,
    SCALE_MIXOLYDIAN = 5,
    SCALE_PENTATONIC_MAJOR = 6,
    SCALE_PENTATONIC_MINOR = 7,
};

enum HarmonyMode : int32_t {
    HARM_UNISON = 0,
    HARM_THIRD_UP = 1,
    HARM_THIRD_DOWN = 2,
    HARM_FIFTH_UP = 3,
    HARM_FIFTH_DOWN = 4,
    HARM_SIXTH_UP = 5,
    HARM_SIXTH_DOWN = 6,
    HARM_OCTAVE_UP = 7,
    HARM_OCTAVE_DOWN = 8,
};

enum class ReturnMode : int32_t {
    ReplaceInPlace = 0,       // Default: mute original raw clips, import aligned WAVs onto same tracks
    DuplicateTracksWithFX = 1 // Option: duplicate source tracks (preserving FX chains) & import there
};

enum class ViewMode : int32_t {
    AlignLanes = 0,
    PitchBlobs = 1,
    SwipeComp = 2,
};

enum class TrackMode : int32_t {
    VocalMono = 0,   // Formant-preserving TD-PSOLA + 3-zone vowel/consonant/breath
    GuitarPoly = 1,  // Polyphonic chord detection + pick-transient protected R3 Finer stretch
    BassMono = 2,    // Extended low-freq 38Hz YIN + pick-transient + sub-sample phase lock
};

struct ChordNote {
    float orig_midi = 60.0f;      // exact detected polyphonic partial fundamental (with sub-semitone cents!)
    float energy = 1.0f;          // relative harmonic salience 0..1
    float pitch_offset_st = 0.0f; // per-note pitch adjustment (semitones/cents, e.g. fix flat string or Maj3->Min3!)
    float gain_db = 0.0f;         // -18..+12 dB individual note level inside the chord
    bool muted = false;           // remove/mute this single note from the chord
    bool selected = false;
};

struct ChordBlob {
    int start_frame = 0;
    int end_frame = 0;       // exclusive
    int root_pc = 0;         // 0..11
    int quality = 0;         // 0..9 (Maj, Min, 5, Maj7, Min7, 7, Sus2, Sus4, Dim, Aug)
    float confidence = 0.0f;
    float avg_rms_db = -20.0f;
    int strum_count = 0;

    // Non-destructive per-chord user edits
    float pitch_shift_st = 0.0f; // -12..+12 semitones whole-chord transpose
    float gain_db = 0.0f;        // -18..+12 dB whole-chord gain riding
    bool selected = false;

    // Individual editable polyphonic notes inside this chord / vocal stack!
    std::vector<ChordNote> notes;
};

struct CompSlice {
    int64_t start_sample = 0;
    int64_t end_sample = 0;
    int take_idx = 0;
    float score = 0.0f;
    bool user_manual = false;
};

struct ClipOrigin {
    std::string clip_name;
    double start_beat = 0.0;
    double length_beats = 0.0;
};

struct WarpPin {
    int64_t src_sample = 0;
    int64_t dst_sample = 0;
    uint8_t zone_kind = ZONE_CONSONANT;
    bool user_manual = false;
    bool selected = false;
};

struct PitchBlob {
    int start_frame = 0;
    int end_frame = 0;          // exclusive
    float orig_midi = 60.0f;    // detected median MIDI pitch
    float drift_cents = 0.0f;   // detected linear drift across blob
    float vib_rate_hz = 0.0f;   // detected natural vibrato rate
    float vib_depth_c = 0.0f;   // detected natural vibrato depth (cents)
    float avg_rms_db = -20.0f;

    // Non-destructive per-blob user edits
    float pitch_offset_st = 0.0f;      // manual semitone/cent offset (dragged on piano roll)
    float pitch_snap_pct = 0.0f;       // 0..100% pull toward nearest scale/harmony note
    float drift_smooth_pct = 0.0f;     // 0..100% flatten slow pitch drift
    float vibrato_scale_pct = 100.0f;  // 0..200% scale natural vibrato (0 = glassy, 100 = orig, >100 = boost)
    float vib_add_depth_c = 0.0f;      // 0..80 cents organic synthetic vibrato added
    float vib_add_rate_hz = 5.4f;      // 3.5..8.0 Hz vibrato speed
    float vib_add_delay_ms = 120.0f;   // onset delay before added vibrato blooms
    float formant_shift_st = 0.0f;     // -12..+12 semitones independent formant shift
    float gain_db = 0.0f;              // -24..+12 dB per-word amplitude riding
    float time_start_offset_ms = 0.0f; // manual blob left-edge micro-trim
    float time_end_offset_ms = 0.0f;   // manual blob right-edge micro-trim
    float transition_pct = 35.0f;      // 0..100% smooth pitch glide entering/exiting adjacent blobs
    bool selected = false;
};

struct AlignMetrics {
    float before_lag_ms = 0.0f;
    float after_lag_ms = 0.0f;
    float consonant_before_ms = 0.0f;
    float consonant_after_ms = 0.0f;
    float zero_lag_corr_before = 0.0f;
    float zero_lag_corr_after = 0.0f;
    float phase_corr = 0.0f;
    int consonant_spans = 0;
    int vowel_spans = 0;
};

struct Take {
    int id = 0;
    std::string name;
    std::string source_wav_path;
    std::string rendered_wav_path;

    // Bitwig home-track metadata (for exact round-trip Return Back)
    std::string bw_track_id;
    std::string bw_track_name;
    std::string bw_clip_name;
    double bw_clip_start_beat = 0.0;
    double bw_clip_length_beats = 0.0;
    std::vector<ClipOrigin> bw_clips;  // All original clips composited onto this unified lane
    int parent_take_id = -1;     // >= 0 when duplicated as a Harmony Clone of another take

    // Visual lane color (RGB 0..1)
    float color_r = 0.0f;
    float color_g = 0.85f;
    float color_b = 1.0f;

    // Mixer & workflow state
    TrackMode track_mode = TrackMode::VocalMono;
    bool is_guide = false;
    bool is_harmony_clone = false;
    bool muted = false;
    bool solo = false;
    bool locked = false;
    bool selected = false;
    float gain_db = 0.0f;
    float pan = 0.0f; // -1..+1

    // Phase-Lock (DI + Amp or tight L/R guitar/bass doubles)
    bool phase_lock_enabled = false;
    bool polarity_inverted = false;
    float phase_shift_ms = 0.0f;

    // Alignment controls (per take)
    float consonant_tightness = 0.95f; // 0..1 (locks T/S/K/P/F bursts tightly!)
    float vowel_tightness = 0.78f;     // 0..1 (smooth natural vowel lock)
    float sibilant_duck_db = -6.0f;    // -12..0 dB automatic consonant/sibilant duck on non-guide doubles
    float breath_gain_db = -6.0f;      // -24..0 dB breath level tamer (-6 dB default on doubles / 0 dB on guide)
    bool match_guide_tail = true;      // smoothly fade backing tails lingering >55 ms after Guide cutoff
    bool align_enabled = true;

    // Global take pitch / harmony / vibrato overrides (applied to blobs or when batch-editing)
    float pitch_correct_pct = 0.0f;    // 0..100% scale correction
    float pitch_drift_pct = 0.0f;      // 0..100% drift smoothing
    float pitch_transition_pct = 35.0f;// 0..100% smooth pitch scoop/glide between adjacent blobs
    float vibrato_scale_pct = 100.0f;  // 0..200%
    float vib_add_depth_c = 0.0f;      // 0..60 cents
    float vib_add_rate_hz = 5.4f;
    float vib_add_delay_ms = 120.0f;
    float formant_shift_st = 0.0f;
    bool auto_formant_harmony = true;  // auto-apply gentle formant compensation when shifting >= 5 semitones
    int32_t harmony_mode = HARM_UNISON;
    bool match_guide_pitch = false;
    float micro_detune_cents = 0.0f;   // +/- 15 cents anti-comb stereo spread

    // Raw & rendered audio buffers (mono 48 kHz float32, aligned to session timeline start)
    int64_t timeline_offset_samples = 0;
    std::vector<float> raw_audio;
    std::vector<float> rendered_audio;
    float noise_floor_rms = 1e-4f;

    // Frame-level analysis arrays (5 ms hop)
    int num_frames = 0;
    std::vector<float> features;       // num_frames * 6 (eb, em, eh, onset, onset_hi, release)
    std::vector<float> chroma;         // num_frames * 12 (harmonic 12-bin chroma for polyphonic chords)
    std::vector<float> rms_db;
    std::vector<float> hf_ratio;
    std::vector<float> zcr;
    std::vector<float> voiced_conf;
    std::vector<float> raw_midi;
    std::vector<float> smooth_midi;
    std::vector<float> edited_midi;    // post-blob-edit target MIDI contour
    std::vector<uint8_t> zones;

    // Alignment, pitch & polyphonic chord edit graph
    std::vector<float> dtw_map_src;    // ref_frame -> continuous src_frame
    std::vector<WarpPin> warp_pins;
    std::vector<PitchBlob> blobs;
    std::vector<ChordBlob> chords;
    AlignMetrics metrics;
    bool dirty_render = true;
};

struct Session {
    std::string title = "NOVA Align Session";
    std::string project_dir;
    std::string session_file;
    double bpm = 128.0;
    double timeline_start_beat = 0.0;
    int32_t key_root_pc = 0;           // 0=C .. 11=B
    int32_t scale_kind = SCALE_MINOR;
    ReturnMode return_mode = ReturnMode::ReplaceInPlace;
    ViewMode view_mode = ViewMode::AlignLanes;
    bool bypass_processed = false;     // Instant A/B raw vs processed
    bool show_ghost_takes = true;      // Overlay other takes' pitch curves in Blob View

    std::vector<Take> takes;
    int selected_take_idx = -1;
    int next_take_id = 1;

    // Time selection range in samples (sel_end > sel_start => selective alignment scope)
    int64_t sel_start_sample = 0;
    int64_t sel_end_sample = 0;

    // Phase 2: Master Swipe-Comp Lane ("Best-Of" comp stitched cleanly across takes!)
    bool comp_enabled = false;
    bool comp_solo = false;
    std::vector<CompSlice> comp_slices;
    std::vector<float> master_comp_audio;
    std::string master_comp_wav_path;

    // Backing Instrumental Reference Track (previewed for standalone context, NEVER exported!)
    std::string backing_path;
    std::vector<float> backing_audio;
    float backing_gain_db = -6.0f;
    bool backing_muted = false;
};

inline const char* track_mode_name(TrackMode tm) {
    switch (tm) {
        case TrackMode::GuitarPoly: return "GUITAR POLY";
        case TrackMode::BassMono: return "BASS MONO";
        default: return "VOCAL MONO";
    }
}

inline const char* note_name_pc(int pc) {
    static const char* NAMES[12] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
    int m = ((pc % 12) + 12) % 12;
    return NAMES[m];
}

inline std::string chord_symbol(int root_pc, int quality) {
    static const char* QSUF[10] = {"", "m", "5", "maj7", "m7", "7", "sus2", "sus4", "dim", "aug"};
    int q = (quality >= 0 && quality < 10) ? quality : 0;
    return std::string(note_name_pc(root_pc)) + QSUF[q];
}

inline const char* scale_name(int32_t sk) {
    switch (sk) {
        case SCALE_MAJOR: return "Major";
        case SCALE_MINOR: return "Minor";
        case SCALE_HARMONIC_MINOR: return "Harm Minor";
        case SCALE_DORIAN: return "Dorian";
        case SCALE_MIXOLYDIAN: return "Mixolydian";
        case SCALE_PENTATONIC_MAJOR: return "Maj Pent";
        case SCALE_PENTATONIC_MINOR: return "Min Pent";
        default: return "Chromatic";
    }
}

inline const char* harmony_name(int32_t hm) {
    switch (hm) {
        case HARM_THIRD_UP: return "+3rd";
        case HARM_THIRD_DOWN: return "-3rd";
        case HARM_FIFTH_UP: return "+5th";
        case HARM_FIFTH_DOWN: return "-5th";
        case HARM_SIXTH_UP: return "+6th";
        case HARM_SIXTH_DOWN: return "-6th";
        case HARM_OCTAVE_UP: return "+Oct";
        case HARM_OCTAVE_DOWN: return "-Oct";
        default: return "Unison";
    }
}

} // namespace nova_align
