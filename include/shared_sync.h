#pragma once

#include <atomic>
#include <cstdint>

namespace nova_align {

static constexpr const char* ALIGN_SHM_NAME = "/nova-align-sync";
static constexpr const char* ALIGN_IPC_SOCK = "/tmp/nova-align.sock";
static constexpr uint32_t ALIGN_SHM_MAGIC = 0x4E414C47u; // 'NALG'
static constexpr uint32_t ALIGN_SHM_VERSION = 1u;
static constexpr uint32_t ALIGN_RING_FRAMES = 16384u;    // ~341ms @ 48 kHz

// Lock-free POSIX shared-memory bridge between `NOVAAlign.clap` (inside Bitwig)
// and `nova-align-app` (native SDL3/OpenGL workbench) — exact proven NOVA Riff pattern!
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

    // Lock-free stereo SPSC ring buffer (App -> CLAP plugin -> Bitwig Vocal Bus!)
    std::atomic<uint32_t> ring_write;
    std::atomic<uint32_t> ring_read;
    float ring_l[ALIGN_RING_FRAMES];
    float ring_r[ALIGN_RING_FRAMES];
};

} // namespace nova_align
