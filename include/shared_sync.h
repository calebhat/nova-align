#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>

namespace nova_align {

static constexpr const char* ALIGN_SHM_NAME = "/nova-align-sync";
static constexpr const char* ALIGN_IPC_SOCK = "/tmp/nova-align.sock";
static constexpr uint32_t ALIGN_SHM_MAGIC = 0x4E414C47u; // 'NALG'
static constexpr uint32_t ALIGN_SHM_VERSION = 4u;
static constexpr uint32_t ALIGN_RING_FRAMES = 16384u;       // ~341ms @ 48 kHz (App -> CLAP)
static constexpr uint32_t ALIGN_IN_RING_FRAMES = 262144u;   // ~5.46s @ 48 kHz (CLAP -> App pre-FX mic tap)
static constexpr uint32_t ALIGN_IN_STAMPS = 1024u;          // Per-block transport stamps for in_ring_l
static constexpr uint32_t ALIGN_STATE_JSON_CAP = 524288u;   // 512 KB inline v3 JSON bidirectional sync buffer

// Bitflags packed into InBlockStamp::flags
enum InBlockFlags : uint32_t {
    IN_BLOCK_PLAYING   = 1u << 0,
    IN_BLOCK_RECORDING = 1u << 1,
    IN_BLOCK_LOOPING   = 1u << 2,
    IN_BLOCK_PRE_ROLL  = 1u << 3,
};

struct InBlockStamp {
    uint32_t ring_pos;          // Monotonic in_ring_write index at start of this audio block
    uint32_t frames;            // Block frame count written into in_ring_l
    double song_pos_beats;      // Bitwig song beat at start of this block
    double loop_start_beats;    // Active loop start beat
    double loop_end_beats;      // Active loop end beat
    uint32_t flags;             // InBlockFlags bitmask
    uint32_t reserved;
};

// Lock-free POSIX shared-memory bridge (v2) between `NOVAAlign.clap` (inside Bitwig)
// and `nova-align-app` (native SDL3/OpenGL workbench).
struct AlignSharedSync {
    uint32_t magic;
    uint32_t version;
    std::atomic<uint32_t> clap_connected;
    std::atomic<uint32_t> app_connected;

    // Bitwig transport state (written by CLAP plugin on audio thread)
    std::atomic<uint32_t> bw_playing;
    std::atomic<double> bw_bpm;
    std::atomic<double> bw_song_pos_beats;
    std::atomic<uint64_t> bw_heartbeat_ns;

    // App preview state (written by workbench)
    std::atomic<uint32_t> app_streaming_to_clap;
    std::atomic<uint32_t> bypass_raw;
    std::atomic<uint32_t> open_window_request;
    std::atomic<uint64_t> app_heartbeat_ns;

    // Project session path persisted across Bitwig project save/load by CLAP plugin
    char session_path[512];

    // Lock-free stereo SPSC ring buffer (App -> CLAP plugin -> Bitwig Vocal Bus)
    // Forced OFF inside CLAP whenever sing_guide_active != 0 or bw_recording != 0!
    std::atomic<uint32_t> ring_write;
    std::atomic<uint32_t> ring_read;
    float ring_l[ALIGN_RING_FRAMES];
    float ring_r[ALIGN_RING_FRAMES];

    // -----------------------------------------------------------------------
    // v2 Extensions: Instance Metadata, Full Transport, Pre-FX Tap & Inline State
    // -----------------------------------------------------------------------
    char session_uuid[64];
    char ipc_sock_path[256];
    char track_name[128];
    char shm_name[96];
    std::atomic<uint32_t> clap_pid;
    std::atomic<uint32_t> clap_instance_idx;
    std::atomic<uint32_t> dormant_clone;

    // Extended Bitwig transport state (CLAP 1.2 accurate flags)
    std::atomic<uint32_t> bw_recording;
    std::atomic<uint32_t> bw_looping;
    std::atomic<uint32_t> bw_pre_roll;
    std::atomic<double> bw_loop_start_beats;
    std::atomic<double> bw_loop_end_beats;
    std::atomic<double> bw_sample_rate;
    std::atomic<uint32_t> bw_block_size;

    // SingGuide / Live Capture coordination
    // When sing_guide_active != 0 OR bw_recording != 0, CLAP forces out_ring mix-in OFF
    // so downstream NOVASynthFX receives ONLY pure dry mic!
    std::atomic<uint32_t> sing_guide_active;
    std::atomic<uint32_t> capture_armed;

    // Lock-free mono SPSC pre-FX input audio ring (CLAP -> App, tapped BEFORE out_ring mix!)
    std::atomic<uint32_t> in_ring_write;
    std::atomic<uint32_t> in_ring_read;
    float in_ring_l[ALIGN_IN_RING_FRAMES];
    std::atomic<uint32_t> in_stamp_write;
    InBlockStamp in_stamps[ALIGN_IN_STAMPS];

    // Bidirectional inline nova.align.session.v3 JSON state sync (CLAP <-> App)
    std::atomic<uint32_t> state_generation;
    std::atomic<uint32_t> clap_state_dirty; // Set by CLAP IPC or st_load; cleared by App
    std::atomic<uint32_t> app_state_dirty;  // Set by App on edits; cleared by CLAP
    std::atomic<uint32_t> state_json_len;
    char state_json[ALIGN_STATE_JSON_CAP];
    std::atomic<uint32_t> app_pid;
};

inline std::string make_instance_shm_name(uint32_t pid, uint32_t instance_idx) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "/nova-align-sync-%u-%u", pid, instance_idx);
    return std::string(buf);
}

inline std::string make_clap_ipc_sock_path(uint32_t pid, uint32_t instance_idx) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "/tmp/novaalign-clap-%u-%u.sock", pid, instance_idx);
    return std::string(buf);
}

} // namespace nova_align
