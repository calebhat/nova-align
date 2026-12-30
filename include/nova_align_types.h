#pragma once

#include <cstdint>
#include <memory>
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
    SingGuide = 3,
};

enum class TrackMode : int32_t {
    VocalMono = 0,   // Formant-preserving TD-PSOLA + 3-zone vowel/consonant/breath
    GuitarPoly = 1,  // Polyphonic chord detection + pick-transient protected R3 Finer stretch
    BassMono = 2,    // Extended low-freq 38Hz YIN + pick-transient + sub-sample phase lock
};

enum class PitchBackend : int32_t {
    Auto = 0,    // Uses SwiftF0 CPU ONNX when available, else pYIN Viterbi
    Pyin = 1,    // Pure DSP Mauch & Dixon pYIN + Viterbi HMM
    SwiftF0 = 2, // MIT SwiftF0 ~135 KB CPU ONNX (falls back to pYIN if unavailable)
};

enum class GuideSynthMode : int32_t {
    Off = 0,
    AutoDuck = 1,
    AlwaysOn = 2,
};

enum class GuideSynthTimbre : int32_t {
    FormantWarm = 0,
    FormantBright = 1,
    SoftBell = 2,
    WarmHybrid = 3,
    SungVocal = 4,
};

enum class HarmonyPreviewMode : int32_t {
    TargetOnly = 0,
    TargetPlusGhostLead = 1,
    LeadOnly = 2,
    IntervalCue = 3,
};

enum class PianoRollTool : int32_t {
    Grabber = 0,
    Slicer = 1,
    TimeRange = 2,
};

enum class CaptureMode : uint8_t {
    Off = 0,
    LoopComp = 1,
    ManualArm = 2,
};

enum class AlignPinTool : uint8_t {
    StretchAudio = 0,
    EditMarkers = 1,
};

struct WaveformPeakBin {
    float mn = 0.0f;
    float mx = 0.0f;
};

// ---------------------------------------------------------------------------
// SingGuide Vocal Chart, Mic Coaching & Diagnostics Types (v3 / rev 3.1)
// ---------------------------------------------------------------------------
struct VocalProfile {
    std::string name = "house_friendly_moderate";
    std::string volume_preference = "house_friendly_moderate";
    bool measured = true;
    int floor_midi = 43;             // G2 (measured chest floor)
    int verse_ceiling_midi = 56;     // Ab3
    int moderate_ceiling_midi = 62;  // D4 (house_friendly_moderate default chorus cap!)
    int sweet_ceiling_midi = 62;     // D4 in moderate mode (F4=65 when loud_belt unlocked)
    int passaggio_midi = 63;         // Eb4
    int belt_ceiling_midi = 65;      // F4 (loud-belt max)
    int hard_ceiling_midi = 65;      // F4 in moderate mode (G4=67 when loud_belt unlocked)
    int falsetto_min_midi = 57;      // A3
    int falsetto_max_midi = 72;      // C5
};

struct MicCoaching {
    std::string delivery_mode = "conversational"; // whisper_breathy | conversational | full_anthemic | distorted_scream
    std::string distance_in = "6-8 in";
    std::string angle_deg = "0-10 deg off-axis";
    bool hpf_300hz_on = false;
    bool pad_20db_on = false;
    std::string preamp_gain_hint = "baseline (peaks -10..-6 dBFS)";
    std::string technique_cue = "Speak it on pitch; tall sternum, steady distance.";
};

struct VocalSyllable {
    std::string text;
    int word_idx = 0;
    int syl_idx = 0;
    double p_center_beat = 0.0;        // Vowel nucleus beat (visual bar start!)
    float pre_beat_offset_ms = 0.0f;   // Consonant lead-in before p_center_beat
    double duration_beats = 0.5;
    float midi_pitch = 60.0f;          // Target MIDI pitch (<= 0 for unpitched/spoken)
    int stress = 0;                    // 0=unstressed, 1=primary, 2=secondary
    std::string vowel;                 // e.g. "AH", "EH", "EY", "OO"
    std::string vowel_class;           // e.g. "open", "mid_open", "diphthong_open", "closed"
    std::string onset_c;               // e.g. "ST", "P", ""
    std::string coda_c;                // e.g. "T", "S", ""
    bool is_pickup = false;
    bool is_anticipation = false;
    bool vibrato_target = false;
    float breath_after_beats = 0.0f;
    std::string vowel_mod_hint;        // e.g. "hold EH core 90%, snap Y glide late"
    std::string rhyme_key;
    std::string arpabet;
    std::string layer_role;            // canonical role: lead | double_l | adlib_bounce | stutter_throw | formant_echo ...
    bool is_stutter_hit = false;       // Exempts repeated fragments ("b-","b-","burn") from merger!
    bool is_melisma = false;           // Exempts melisma ("-") continuations from collapse!
    bool is_content_word = true;
    bool is_bounce_answer = false;
    std::string display_text;          // Clean orthographic pill label (never raw ARPAbet!)
    std::string phonetic_slice;        // ARPAbet onset/slice for stutter bursts (e.g. "K Y UW1", "S T")
    std::string source_word;           // Full intact English source word (e.g. "queue", "dial")
    float glide_ms = 75.0f;            // Per-slice portamento glide duration (0=hard step, 0..240 ms)
    float drift_pct = 100.0f;          // Per-slice pitch drift/scoop/vibrato expressiveness (0..180%)
    float vibrato_depth_cents = -1.0f; // <0 = auto/legacy default, >=0 = explicit depth (cents)
    float vibrato_rate_hz = 5.4f;      // 3.5..8.0 Hz vibrato speed
};

struct VocalPhrase {
    std::string id;
    std::string section = "verse";     // verse | pre_chorus | chorus | bridge | drop | outro
    int bar = 1;
    double bars = 2.0;                 // Supports 0.5-bar stutter throws, 1.5-bar pickups & fractional bounce answers!
    std::string entry_class = "on_beat_1"; // on_beat_1 | after_beat_1 | pickup
    std::string contour = "arch";
    std::string lyric_display;
    std::string bounce_kind;           // "" | "lead_call" | "double" | "velvet_bloom" | "vocal_answer" | "stutter_throw" | "formant_echo" | "fakeout_hook" | "reverse_swell"
    std::string parent_phrase_id;
    std::string role_badge;            // e.g. "ADLIB" | "STUTTER" | "ECHO" | "FAKEOUT" | "SWELL"
    std::string adlib_kind;            // "" | "interjection" | "hook_echo" | "imperative"
    MicCoaching mic_coaching;
    std::vector<VocalSyllable> syllables;
};

struct VocalLayer {
    std::string id = "lead";           // lead | double_l | double_r | harm_lo3 | harm_hi3 | harm_oct | ooh_ah_pad | adlib_bounce | stutter_throw | formant_echo | fakeout_hook | reverse_swell
    std::string role = "lead";
    std::string name = "Main Lead";
    float default_pan = 0.0f;
    float default_gain_db = 0.0f;
    std::string delivery = "sung_chest_mix"; // sung_chest_mix | whisper | falsetto | ooh_ah_pad | sweep | gang_shout
    std::string source_mode;           // live_take | nova_align_gen | dsp_chop
    std::string fx_cue;
    int dry_cut_ms = -1;
    int trigger_pocket_bar = 0;
    bool muted = false;
    bool solo = false;
    bool ghost_overlay = false;
    std::string guide_vocal_path;
    std::string guide_vocal_source;       // "" | "tts_psola" | "ace_step_demo" | "user_ref"
    double guide_vocal_start_beat = 0.0;
    double guide_vocal_bpm = 0.0;         // 0 => inherit session.bpm
    std::vector<float> guide_vocal_audio; // 48 kHz mono float32, RAM-only, never serialized
    float guide_vocal_speed_cached = 1.0f;
    std::vector<float> guide_vocal_stretched; // RAM-only RubberBand R3 copy when standalone speed != 1.0
    std::vector<VocalPhrase> phrases;
};

struct VocalVariationMetrics {
    float prosody_score = 0.0f;
    float chord_tone_ratio = 0.0f;
    int max_midi = 65;
};

struct VocalVariation {
    std::string id = "var_a";
    std::string name = "Variation A";
    std::string source = "ai:nova";
    std::vector<std::string> vibe_tags;
    VocalVariationMetrics metrics;
    std::vector<VocalLayer> layers;
};

struct PhraseAuditOverlay {
    double start_beat = 0.0;
    double end_beat = 0.0;
    std::string verdict = "KEEP"; // KEEP | FIX_IN_ALIGN | REDO_PUNCH_IN
    float diction_score = 100.0f;
    float vowel_score = 100.0f;
    std::string short_cue;
    std::string fx_rack_hint;
    std::string mic_flag;
};

struct VocalGuide {
    std::string active_variation_id;
    std::string active_layer_id = "lead";
    GuideSynthMode guide_synth_mode = GuideSynthMode::AutoDuck;
    GuideSynthMode last_active_guide_mode = GuideSynthMode::AutoDuck;
    GuideSynthTimbre guide_synth_timbre = GuideSynthTimbre::SungVocal;
    float guide_gain_db = -6.0f;
    bool cue_tone_enabled = true;
    std::string cue_tone_mode = "start_note"; // "start_note" | "root_plus_start" | "off"
    float cue_tone_gain_db = -9.0f;
    float guide_duck_floor_db = -10.0f;
    HarmonyPreviewMode harmony_preview_mode = HarmonyPreviewMode::TargetPlusGhostLead;
    float lead_ref_gain_db = -6.0f;
    bool show_ghost_lead_visual = true; // Decoupled from audio Guide Pitch ON/OFF!
    float zoom_bars = 4.0f;            // Persisted SingGuide phrase zoom window (1.5..12.0 bars)
    float tolerance_cents = 35.0f;
    bool hear_lead_on_harmony = true;
    bool show_lyric_bounce = true;     // Toggle bouncing conductor ball + per-word highlight on teleprompter
    float piano_roll_snap_beats = -1.0f;// <0=Auto (zoom-adaptive), 0.0=Off, 1.0=1/4, 0.5=1/8, 0.25=1/16, 0.125=1/32, 0.0625=1/64
    MicCoaching default_mic_coaching;
    std::vector<VocalVariation> variations;
    std::vector<PhraseAuditOverlay> active_redo_overlays;

    bool is_hear_lead_enabled() const {
        return guide_synth_mode != GuideSynthMode::Off && hear_lead_on_harmony;
    }
    void set_guide_synth_mode(GuideSynthMode mode) {
        if (mode != GuideSynthMode::Off) {
            last_active_guide_mode = mode;
            guide_synth_mode = mode;
            hear_lead_on_harmony = true;
        } else {
            if (guide_synth_mode != GuideSynthMode::Off) {
                last_active_guide_mode = guide_synth_mode;
            }
            guide_synth_mode = GuideSynthMode::Off;
            hear_lead_on_harmony = false;
        }
    }
    void set_hear_lead_enabled(bool enabled) {
        if (enabled) {
            GuideSynthMode restored = (last_active_guide_mode == GuideSynthMode::AlwaysOn)
                ? GuideSynthMode::AlwaysOn
                : GuideSynthMode::AutoDuck;
            guide_synth_mode = restored;
            last_active_guide_mode = restored;
            hear_lead_on_harmony = true;
        } else {
            if (guide_synth_mode != GuideSynthMode::Off) {
                last_active_guide_mode = guide_synth_mode;
            }
            guide_synth_mode = GuideSynthMode::Off;
            hear_lead_on_harmony = false;
        }
    }

    const VocalVariation* active_variation() const {
        if (variations.empty()) return nullptr;
        for (const auto& v : variations) {
            if (v.id == active_variation_id) return &v;
        }
        return &variations[0];
    }
    VocalVariation* active_variation() {
        if (variations.empty()) return nullptr;
        for (auto& v : variations) {
            if (v.id == active_variation_id) return &v;
        }
        return &variations[0];
    }
    const VocalLayer* find_layer(const std::string& var_id, const std::string& layer_id) const {
        const VocalVariation* var = nullptr;
        for (const auto& v : variations) {
            if (!var_id.empty() && v.id == var_id) { var = &v; break; }
        }
        if (!var) var = active_variation();
        if (!var || var->layers.empty()) return nullptr;
        for (const auto& l : var->layers) {
            if (!layer_id.empty() && l.id == layer_id) return &l;
        }
        return &var->layers[0];
    }
    const VocalLayer* active_layer() const {
        return find_layer(active_variation_id, active_layer_id);
    }
    VocalLayer* active_layer() {
        VocalVariation* var = active_variation();
        if (!var || var->layers.empty()) return nullptr;
        for (auto& l : var->layers) {
            if (l.id == active_layer_id) return &l;
        }
        return &var->layers[0];
    }
};

struct GuideScore {
    float pitch_pct = 0.0f;        // 0..100 % of target syllables within tolerance
    float pocket_ms = 0.0f;        // mean abs P-center timing offset (ms)
    float mean_cents_err = 0.0f;   // mean abs pitch error (cents)
    float composite = 0.0f;        // 0..1 overall quality score
    int scored_syllables = 0;
};

struct MicDiag {
    float peak_dbfs = -120.0f;
    float rms_dbfs = -120.0f;
    int clip_samples = 0;              // samples with |x| >= 0.999
    float proximity_ratio_db = 0.0f;   // dB(RMS[100..250Hz]) - dB(RMS[1..4kHz])
    float room_decay_ms = 0.0f;        // blind DRR -15dB post-phonation tail time
    float sibilance_ratio_db = 0.0f;   // p95 high-ZCR dB(RMS[5..9.5kHz]) - dB(RMS[0.3..4kHz])
    int plosive_count = 0;             // 20..90Hz transient burst hits
    float passaggio_sag_cents = 0.0f;  // worst E4+ sustain sag (negative = flat)
    int passaggio_sag_bar = 0;
    float dynamic_swing_db = 0.0f;     // p95 - p15 voiced frame RMS dB
    bool is_grit_take = false;         // aggressive shout/grit take detector
    float centroid_hz = 0.0f;
    float systematic_lag_ms = 0.0f;    // constant timing offset across take (>12ms calibration hint)
    std::vector<std::string> warnings; // actionable AKG P120 / UMC404HD coaching messages
};

struct VocalAuditMetrics {
    bool valid = false;
    float diction_score = 100.0f;           // 0..100 consonant articulation score
    float vowel_score = 100.0f;             // 0..100 sustained vowel formant/HNR score
    float cvr_db = -10.0f;                  // Consonant-to-Vowel Energy Ratio (dB)
    float onset_flux = 0.08f;               // 2-6 kHz normalized positive onset spectral flux (p95)
    float sibilance_ratio_db = 0.0f;        // 5.5-9.5 kHz vs 2-5 kHz diction separation (dB)
    float swallowed_endings_ratio = 0.0f;   // 0..1 fraction of phrases with swallowed endings
    float body_db = -6.0f;                  // 140-320 Hz relative to total (dB)
    float boxy_db = -8.0f;                  // 320-650 Hz relative to total (dB)
    float nasal_db = -14.0f;                // 850-1800 Hz relative to total (dB)
    float presence_db = -18.0f;             // 2.2-4.2 kHz relative to total (dB)
    float air_db = -26.0f;                  // 6-12 kHz relative to total (dB)
    float hnr_db = 18.5f;                   // Full-band short-window Harmonic-to-Noise Ratio (dB)
    std::string best_fx_rack = "nsfx-punk-shout-vocal";
    // [0]=pop_punk_rock_wall, [1]=velvet_dream_relic, [2]=hyperpop_glaive_chop, [3]=gritty_punk_shout
    float fx_scores[4] = {88.0f, 88.0f, 88.0f, 85.0f};
    std::string diction_tag = "crisp_diction";
    std::string vowel_tag = "balanced_resonant_vowels";
};

// Sparse user-edit delta persisted in clap.state ('NAV3') instead of full baseline blobs[]
struct BlobDelta {
    int blob_index = -1;
    int start_frame = 0;
    int end_frame = 0;
    float orig_midi = 60.0f;
    float pitch_offset_st = 0.0f;
    float pitch_snap_pct = 0.0f;
    float drift_smooth_pct = 0.0f;
    float vibrato_scale_pct = 100.0f;
    float vib_add_depth_c = 0.0f;
    float vib_add_rate_hz = 5.4f;
    float vib_add_delay_ms = 120.0f;
    float formant_shift_st = 0.0f;
    float gain_db = 0.0f;
    float time_start_offset_ms = 0.0f;
    float time_end_offset_ms = 0.0f;
    float transition_pct = 35.0f;
    bool custom_pitch_params = false;
    float transient_snap_pct = 0.0f;
    bool custom_transient_snap = false;
};

struct ChordNote {
    float orig_midi = 60.0f;      // exact detected polyphonic partial fundamental (with sub-semitone cents!)
    float energy = 1.0f;          // relative harmonic salience 0..1
    float pitch_offset_st = 0.0f; // per-note pitch adjustment (semitones/cents, e.g. fix flat string or Maj3->Min3!)
    float gain_db = 0.0f;         // -18..+12 dB individual note level inside the chord
    bool muted = false;           // remove/mute this single note from the chord
    bool selected = false;
    // Phase 2 polyphonic NMF & ring-out metadata (appended to preserve aggregate initializers)
    float inharmonicity_b = 0.0f; // fitted quadratic string inharmonicity coefficient B
    float decay_slope_db = 0.0f;  // natural per-frame decay slope (dB/frame, negative for decaying plucks)
    int start_frame = -1;         // optional note-specific start frame (-1 = inherit chord start)
    int end_frame = -1;           // optional note-specific end frame (-1 = inherit chord end)
    float time_stretch = 1.0f;    // 0.5..2.0 per-note length scale (uses natural decay ring-out when >1 on plucks)
    bool take_background = true;  // attach proportional unpitched/pick-attack energy when muting/moving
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
    // Phase 2/4 extensions (appended to preserve aggregate initializers)
    int bass_pc = -1;           // 0..11 lowest sounding pitch class (-1 or == root_pc for root position, else slash chord!)
    std::string display_symbol; // key-aware note-driven chord symbol with inversions (e.g. "Bb/D", "F#m7")
    std::vector<ChordNote> inactive_candidates; // rejected candidates kept for View 2 Note Assignment Mode
};

struct BreathBlob {
    int start_frame = 0;
    int end_frame = 0;       // exclusive
    float anchor_midi = 60.0f;
    float gain_db = 0.0f;    // -24..+6 dB individual breath gain ride (stacks with take.breath_gain_db)
    bool selected = false;
};

struct CompSlice {
    int64_t start_sample = 0;
    int64_t end_sample = 0;
    int take_idx = 0;
    float score = 0.0f;
    bool user_manual = false;
};

struct LayerCompState {
    std::string layer_id;
    bool comp_enabled = false;
    std::vector<CompSlice> slices;
    std::vector<float> rendered_audio;
    std::string rendered_wav_path;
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
    int end_frame = 0;          // exclusive (voiced vowel nucleus)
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
    // Phase 1/4 consonant-anchored syllable bounds (appended to preserve aggregate initializers)
    int onset_start_frame = -1; // consonant-anchored syllable start (<= start_frame; -1 = same as start_frame)
    int coda_end_frame = -1;    // consonant-anchored phrase coda end (>= end_frame; -1 = same as end_frame)
    bool custom_pitch_params = false; // true => per-blob bidirectional override of take-wide pitch/drift/vib/glide/formant
    float transient_snap_pct = 0.0f;  // 0..100% per-note override of word start/end transient snap
    bool custom_transient_snap = false; // true => per-note override of track/global transient snap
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

    // v3 Dual-path audio persistence & SingGuide tagging
    std::string source_rel_path;       // project-relative: recordings/nova-align/takes/...
    std::string source_abs_fallback;   // ~/.local/share/nova-align/vault/<uuid>/...
    std::string sha256_16;             // 16-hex audio integrity fingerprint
    int64_t sample_count = 0;
    std::string variation_id;          // VocalVariation::id (e.g. "var_a")
    std::string layer_id;              // VocalLayer::id (e.g. "lead", "double_l")
    std::string guide_chart_hash;      // 16-hex hash of active variation chart at capture/audit time
    GuideScore guide_score;
    MicDiag mic_diag;
    VocalAuditMetrics vocal_audit;
    std::vector<PhraseAuditOverlay> phrase_audits;
    std::vector<BlobDelta> pending_blob_deltas;
    bool audio_loaded = true;
    bool starred = false;
    bool trashed = false;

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
    PitchBackend pitch_backend = PitchBackend::Auto;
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
    float transient_snap_pct = 0.0f;   // 0..100% per-track word start/end transient quantize override
    bool custom_transient_snap = false;// false => inherit Session::global_transient_snap_pct
    // Synced session grid context (populated automatically before render_take so async copies stay exact!)
    double grid_bpm = 128.0;
    double grid_timeline_start_beat = 0.0;
    float grid_snap_beats = 0.25f;
    float session_transient_snap_pct = 0.0f;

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
    std::vector<BreathBlob> breaths;
    std::vector<ChordBlob> chords;
    AlignMetrics metrics;
    bool dirty_render = true;

    // Non-destructive clip window & cached immutable audio/peak snapshots
    int64_t clip_start_sample = 0;
    int64_t clip_end_sample = 0; // Backward-compatible: 0 means full sample_count
    std::vector<WaveformPeakBin> waveform_peaks; // 2048 min/max bins
    std::shared_ptr<const std::vector<float>> raw_audio_snap;
    std::shared_ptr<const std::vector<float>> rendered_audio_snap;
};

struct Session {
    std::string title = "NOVA Align Session";
    std::string session_uuid;
    std::string project_dir;
    std::string bw_project_dir;
    std::string session_file;
    float practice_speed = 1.0f;
    std::string preferred_output_device;
    double bpm = 128.0;
    int time_sig_num = 4;
    int time_sig_denom = 4;
    double timeline_start_beat = 0.0;
    int32_t key_root_pc = 0;           // 0=C .. 11=B
    int32_t scale_kind = SCALE_MINOR;
    bool follow_daw_key = true;        // Default true: inherit live DAW key automatically unless user sets manual key
    ReturnMode return_mode = ReturnMode::ReplaceInPlace;
    ViewMode view_mode = ViewMode::AlignLanes;
    bool bypass_processed = false;     // Instant A/B raw vs processed
    bool show_ghost_takes = true;      // Overlay other takes' pitch curves in Blob View
    float global_transient_snap_pct = 0.0f; // 0..100% global word start/end transient snap default across all tracks

    // v3 SingGuide Vocal Chart, Profile & Per-Layer Comping
    VocalProfile vocal_profile;
    VocalGuide vocal_guide;
    uint64_t guide_revision = 0;
    std::vector<LayerCompState> comp_by_layer;
    int grit_takes_count = 0;
    float grit_cumulative_sec = 0.0f;
    std::string export_template_track_id; // Optional unarmed template track with NOVASynthFX (no NOVAAlign.clap)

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

    // Backing Instrumental Reference Track (stereo planar previewed for standalone context, NEVER exported!)
    // `backing_audio` stores mono sum in sync for legacy waveform drawing & backwards compatibility.
    std::string backing_path;
    std::vector<float> backing_audio;
    std::vector<float> backing_l;
    std::vector<float> backing_r;
    double backing_start_beat = 0.0;
    std::string backing_hash_16;
    float backing_gain_db = -6.0f;
    bool backing_muted = false;

    // Song chord progression (bar 1-based -> chord symbol)
    std::vector<std::pair<int, std::string>> chords_by_bar;
    std::vector<std::string> chords;

    // Default Off so NOVA Align never silently captures takes without explicit arming
    CaptureMode capture_mode = CaptureMode::Off;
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

inline const char* view_mode_name(ViewMode vm) {
    switch (vm) {
        case ViewMode::SingGuide: return "sing_guide";
        case ViewMode::PitchBlobs: return "pitch_blobs";
        case ViewMode::SwipeComp: return "swipe_comp";
        default: return "align_lanes";
    }
}

inline const char* guide_synth_mode_name(GuideSynthMode m) {
    switch (m) {
        case GuideSynthMode::AlwaysOn: return "always_on";
        case GuideSynthMode::Off: return "off";
        default: return "auto_duck";
    }
}

inline const char* guide_synth_timbre_name(GuideSynthTimbre t) {
    switch (t) {
        case GuideSynthTimbre::WarmHybrid: return "warm_hybrid";
        case GuideSynthTimbre::FormantBright: return "formant_bright";
        case GuideSynthTimbre::SoftBell: return "soft_bell";
        case GuideSynthTimbre::SungVocal: return "sung_vocal";
        default: return "formant_warm";
    }
}

inline const char* harmony_preview_mode_name(HarmonyPreviewMode m) {
    switch (m) {
        case HarmonyPreviewMode::TargetOnly: return "target_only";
        case HarmonyPreviewMode::LeadOnly: return "lead_only";
        case HarmonyPreviewMode::IntervalCue: return "interval_cue";
        default: return "target_plus_ghost_lead";
    }
}

inline const char* capture_mode_name(CaptureMode m) {
    switch (m) {
        case CaptureMode::LoopComp: return "loop_comp";
        case CaptureMode::ManualArm: return "manual_arm";
        default: return "off";
    }
}

} // namespace nova_align
