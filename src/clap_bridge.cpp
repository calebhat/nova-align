// Lightweight CLAP 1.2.0 Bridge Plugin (`NOVAAlign.clap`) for Bitwig Studio 6.
// Links Bitwig's transport, tempo, song position, project state, and Vocal Bus audio
// directly to the native `nova-align-app` GPU workbench over POSIX shared memory!

#include "shared_sync.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

// ---------------------------------------------------------------------------
// Minimal ABI-exact CLAP 1.2.0 C definitions (MIT-licensed specification)
// ---------------------------------------------------------------------------
extern "C" {

#define CLAP_EXPORT __attribute__((visibility("default")))

typedef struct {
    uint32_t major;
    uint32_t minor;
    uint32_t revision;
} clap_version_t;

typedef struct {
    clap_version_t clap_version;
    bool (*init)(const char* plugin_path);
    void (*deinit)(void);
    const void* (*get_factory)(const char* factory_id);
} clap_plugin_entry_t;

typedef struct {
    clap_version_t clap_version;
    const char* id;
    const char* name;
    const char* vendor;
    const char* url;
    const char* manual_url;
    const char* support_url;
    const char* version;
    const char* description;
    const char* const* features;
} clap_plugin_descriptor_t;

typedef struct clap_host {
    clap_version_t clap_version;
    void* host_data;
    const char* name;
    const char* vendor;
    const char* url;
    const char* version;
    const void* (*get_extension)(const struct clap_host* host, const char* extension_id);
    void (*request_restart)(const struct clap_host* host);
    void (*request_process)(const struct clap_host* host);
    void (*request_callback)(const struct clap_host* host);
} clap_host_t;

typedef struct {
    uint32_t size;
    uint32_t time;
    uint16_t space_id;
    uint16_t type;
    uint32_t flags;
} clap_event_header_t;

typedef int64_t clap_beattime;
typedef int64_t clap_sectime;
static constexpr double CLAP_BEATTIME_FACTOR = static_cast<double>(1LL << 31);

enum {
    CLAP_TRANSPORT_HAS_TEMPO = 1 << 0,
    CLAP_TRANSPORT_HAS_BEATS_TIMELINE = 1 << 1,
    CLAP_TRANSPORT_IS_PLAYING = 1 << 5,
};

typedef struct {
    clap_event_header_t header;
    uint32_t flags;
    clap_beattime song_pos_beats;
    clap_sectime song_pos_seconds;
    double tempo;
    double tempo_inc;
    clap_beattime loop_start_beats;
    clap_beattime loop_end_beats;
    clap_sectime loop_start_seconds;
    clap_sectime loop_end_seconds;
    clap_beattime bar_start;
    int32_t bar_number;
    uint16_t tsig_num;
    uint16_t tsig_denom;
} clap_event_transport_t;

typedef struct {
    float** data32;
    double** data64;
    uint32_t channel_count;
    uint32_t latency;
    uint64_t constant_mask;
} clap_audio_buffer_t;

typedef struct clap_input_events {
    void* ctx;
    uint32_t (*size)(const struct clap_input_events* list);
    const clap_event_header_t* (*get)(const struct clap_input_events* list, uint32_t index);
} clap_input_events_t;

typedef struct clap_output_events {
    void* ctx;
    bool (*try_push)(const struct clap_output_events* list, const clap_event_header_t* event);
} clap_output_events_t;

typedef int32_t clap_process_status;
enum { CLAP_PROCESS_CONTINUE = 1 };

typedef struct {
    int64_t steady_time;
    uint32_t frames_count;
    const clap_event_transport_t* transport;
    const clap_audio_buffer_t* audio_inputs;
    clap_audio_buffer_t* audio_outputs;
    uint32_t audio_inputs_count;
    uint32_t audio_outputs_count;
    const clap_input_events_t* in_events;
    const clap_output_events_t* out_events;
} clap_process_t;

typedef struct clap_plugin {
    const clap_plugin_descriptor_t* desc;
    void* plugin_data;
    bool (*init)(const struct clap_plugin* plugin);
    void (*destroy)(const struct clap_plugin* plugin);
    bool (*activate)(const struct clap_plugin* plugin, double sample_rate, uint32_t min_frames_count, uint32_t max_frames_count);
    void (*deactivate)(const struct clap_plugin* plugin);
    bool (*start_processing)(const struct clap_plugin* plugin);
    void (*stop_processing)(const struct clap_plugin* plugin);
    void (*reset)(const struct clap_plugin* plugin);
    clap_process_status (*process)(const struct clap_plugin* plugin, const clap_process_t* process);
    const void* (*get_extension)(const struct clap_plugin* plugin, const char* id);
    void (*on_main_thread)(const struct clap_plugin* plugin);
} clap_plugin_t;

typedef struct {
    uint32_t (*get_plugin_count)(const void* factory);
    const clap_plugin_descriptor_t* (*get_plugin_descriptor)(const void* factory, uint32_t index);
    const clap_plugin_t* (*create_plugin)(const void* factory, const clap_host_t* host, const char* plugin_id);
} clap_plugin_factory_t;

typedef uint32_t clap_id;
enum { CLAP_AUDIO_PORT_IS_MAIN = 1 << 0 };

typedef struct {
    clap_id id;
    char name[256];
    uint32_t flags;
    uint32_t channel_count;
    const char* port_type;
    clap_id in_place_pair;
} clap_audio_port_info_t;

typedef struct {
    uint32_t (*count)(const clap_plugin_t* plugin, bool is_input);
    bool (*get)(const clap_plugin_t* plugin, uint32_t index, bool is_input, clap_audio_port_info_t* info);
} clap_plugin_audio_ports_t;

typedef struct clap_istream {
    void* ctx;
    int64_t (*read)(const struct clap_istream* stream, void* buffer, uint64_t size);
} clap_istream_t;

typedef struct clap_ostream {
    void* ctx;
    int64_t (*write)(const struct clap_ostream* stream, const void* buffer, uint64_t size);
} clap_ostream_t;

typedef struct {
    bool (*save)(const clap_plugin_t* plugin, const clap_ostream_t* stream);
    bool (*load)(const clap_plugin_t* plugin, const clap_istream_t* stream);
} clap_plugin_state_t;

typedef struct {
    bool can_resize;
    bool preserve_aspect_ratio;
    uint32_t aspect_ratio_width;
    uint32_t aspect_ratio_height;
} clap_gui_resize_hints_t;

typedef struct {
    const char* api;
    union {
        void* cocoa;
        unsigned long x11;
        void* win32;
        void* ptr;
    };
} clap_window_t;

typedef struct {
    bool (*is_api_supported)(const clap_plugin_t* plugin, const char* api, bool is_floating);
    bool (*get_preferred_api)(const clap_plugin_t* plugin, const char** api, bool* is_floating);
    bool (*create)(const clap_plugin_t* plugin, const char* api, bool is_floating);
    void (*destroy)(const clap_plugin_t* plugin);
    bool (*set_scale)(const clap_plugin_t* plugin, double scale);
    bool (*get_size)(const clap_plugin_t* plugin, uint32_t* width, uint32_t* height);
    bool (*can_resize)(const clap_plugin_t* plugin);
    bool (*get_resize_hints)(const clap_plugin_t* plugin, clap_gui_resize_hints_t* hints);
    bool (*adjust_size)(const clap_plugin_t* plugin, uint32_t* width, uint32_t* height);
    bool (*set_size)(const clap_plugin_t* plugin, uint32_t width, uint32_t height);
    bool (*set_parent)(const clap_plugin_t* plugin, const clap_window_t* window);
    bool (*set_transient)(const clap_plugin_t* plugin, const clap_window_t* window);
    void (*suggest_title)(const clap_plugin_t* plugin, const char* title);
    bool (*show)(const clap_plugin_t* plugin);
    bool (*hide)(const clap_plugin_t* plugin);
} clap_plugin_gui_t;

} // extern "C"

namespace {

using namespace nova_align;

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

void copy_cstr(char* dst, size_t dst_size, const char* src, size_t src_cap) {
    if (!dst || dst_size == 0) return;
    if (!src || src_cap == 0) {
        dst[0] = '\0';
        return;
    }
    size_t len = ::strnlen(src, src_cap);
    if (len >= dst_size) len = dst_size - 1;
    if (len > 0) std::memcpy(dst, src, len);
    dst[len] = '\0';
}

struct NovaAlignClap {
    clap_plugin_t plugin{};
    const clap_host_t* host = nullptr;
    int shm_fd = -1;
    AlignSharedSync* shm = nullptr;
    char saved_session_path[512]{};
};

void open_shm(NovaAlignClap* p) {
    if (p->shm) return;
    p->shm_fd = shm_open(ALIGN_SHM_NAME, O_CREAT | O_RDWR, 0666);
    if (p->shm_fd < 0) return;
    if (ftruncate(p->shm_fd, sizeof(AlignSharedSync)) != 0) {
        close(p->shm_fd);
        p->shm_fd = -1;
        return;
    }
    void* m = mmap(nullptr, sizeof(AlignSharedSync), PROT_READ | PROT_WRITE, MAP_SHARED, p->shm_fd, 0);
    if (m == MAP_FAILED) {
        close(p->shm_fd);
        p->shm_fd = -1;
        return;
    }
    p->shm = static_cast<AlignSharedSync*>(m);
    if (p->shm->magic != ALIGN_SHM_MAGIC || p->shm->version != ALIGN_SHM_VERSION) {
        std::memset(static_cast<void*>(p->shm), 0, sizeof(AlignSharedSync));
        p->shm->magic = ALIGN_SHM_MAGIC;
        p->shm->version = ALIGN_SHM_VERSION;
    }
    p->shm->clap_connected.store(1u, std::memory_order_release);
    p->shm->bw_heartbeat_ns.store(now_ns(), std::memory_order_release);
}

void close_shm(NovaAlignClap* p) {
    if (p->shm) {
        p->shm->clap_connected.store(0u, std::memory_order_release);
        munmap(p->shm, sizeof(AlignSharedSync));
        p->shm = nullptr;
    }
    if (p->shm_fd >= 0) {
        close(p->shm_fd);
        p->shm_fd = -1;
    }
}

void launch_or_focus_workbench(NovaAlignClap* p) {
    if (p->shm && p->shm->app_connected.load(std::memory_order_acquire) != 0u) {
        uint64_t age = now_ns() - p->shm->app_heartbeat_ns.load(std::memory_order_acquire);
        if (age < 3'000'000'000ULL) {
            p->shm->open_window_request.store(1u, std::memory_order_release);
            return;
        }
    }
    // Spawn native workbench detached cleanly
    const char* env_bin = std::getenv("NOVA_ALIGN_APP_BIN");
    const char* home = std::getenv("HOME");
    std::string bin = env_bin ? env_bin
                              : (home ? (std::string(home) + "/.local/bin/nova-align-app") : "nova-align-app");
    std::string cmd = "\"" + bin + "\"";
    if (p->saved_session_path[0] != '\0') {
        cmd += " --session \"" + std::string(p->saved_session_path) + "\"";
    }
    cmd += " >/dev/null 2>&1 &";
    int rc = std::system(cmd.c_str());
    (void)rc;
}

// --- Audio Ports Extension ---
uint32_t ap_count(const clap_plugin_t*, bool) { return 1; }
bool ap_get(const clap_plugin_t*, uint32_t index, bool is_input, clap_audio_port_info_t* info) {
    if (index != 0 || !info) return false;
    std::memset(info, 0, sizeof(*info));
    info->id = is_input ? 0 : 1;
    const char* port_name = is_input ? "Audio In" : "Audio Out";
    copy_cstr(info->name, sizeof(info->name), port_name, std::strlen(port_name));
    info->flags = CLAP_AUDIO_PORT_IS_MAIN;
    info->channel_count = 2;
    info->port_type = "stereo";
    info->in_place_pair = is_input ? 1 : 0;
    return true;
}
static const clap_plugin_audio_ports_t g_ext_audio_ports = {ap_count, ap_get};

// --- State Extension (persists .novaalign session path in Bitwig project!) ---
bool st_save(const clap_plugin_t* plugin, const clap_ostream_t* stream) {
    auto* p = static_cast<NovaAlignClap*>(plugin->plugin_data);
    if (!p || !stream) return false;
    if (p->shm && p->shm->session_path[0] != '\0') {
        copy_cstr(p->saved_session_path, sizeof(p->saved_session_path),
                  p->shm->session_path, sizeof(p->shm->session_path));
    }
    uint32_t len = static_cast<uint32_t>(::strnlen(p->saved_session_path, sizeof(p->saved_session_path)));
    if (stream->write(stream, &len, sizeof(len)) != sizeof(len)) return false;
    if (len > 0 && stream->write(stream, p->saved_session_path, len) != static_cast<int64_t>(len)) return false;
    return true;
}
bool st_load(const clap_plugin_t* plugin, const clap_istream_t* stream) {
    auto* p = static_cast<NovaAlignClap*>(plugin->plugin_data);
    if (!p || !stream) return false;
    uint32_t len = 0;
    if (stream->read(stream, &len, sizeof(len)) != sizeof(len)) return false;
    uint32_t to_read = (len >= sizeof(p->saved_session_path)) ? (sizeof(p->saved_session_path) - 1) : len;
    std::memset(p->saved_session_path, 0, sizeof(p->saved_session_path));
    if (to_read > 0 && stream->read(stream, p->saved_session_path, to_read) != static_cast<int64_t>(to_read)) {
        return false;
    }
    p->saved_session_path[to_read] = '\0';
    if (p->shm) {
        copy_cstr(p->shm->session_path, sizeof(p->shm->session_path),
                  p->saved_session_path, sizeof(p->saved_session_path));
    }
    return true;
}
static const clap_plugin_state_t g_ext_state = {st_save, st_load};

// --- Floating GUI Extension (clicks in Bitwig launch/focus native GPU workbench!) ---
bool gui_is_api_supported(const clap_plugin_t*, const char* api, bool is_floating) {
    return is_floating && api && (std::strcmp(api, "x11") == 0 || std::strcmp(api, "wayland") == 0);
}
bool gui_get_preferred_api(const clap_plugin_t*, const char** api, bool* is_floating) {
    *api = "x11";
    *is_floating = true;
    return true;
}
bool gui_create(const clap_plugin_t* plugin, const char*, bool is_floating) {
    if (!is_floating) return false;
    auto* p = static_cast<NovaAlignClap*>(plugin->plugin_data);
    if (p) launch_or_focus_workbench(p);
    return true;
}
void gui_destroy(const clap_plugin_t*) {}
bool gui_set_scale(const clap_plugin_t*, double) { return true; }
bool gui_get_size(const clap_plugin_t*, uint32_t* w, uint32_t* h) { *w = 1440; *h = 860; return true; }
bool gui_can_resize(const clap_plugin_t*) { return true; }
bool gui_get_resize_hints(const clap_plugin_t*, clap_gui_resize_hints_t* hints) {
    if (!hints) return false;
    hints->can_resize = true;
    hints->preserve_aspect_ratio = false;
    hints->aspect_ratio_width = 16;
    hints->aspect_ratio_height = 9;
    return true;
}
bool gui_adjust_size(const clap_plugin_t*, uint32_t*, uint32_t*) { return true; }
bool gui_set_size(const clap_plugin_t*, uint32_t, uint32_t) { return true; }
bool gui_set_parent(const clap_plugin_t*, const clap_window_t*) { return false; }
bool gui_set_transient(const clap_plugin_t*, const clap_window_t*) { return true; }
void gui_suggest_title(const clap_plugin_t*, const char*) {}
bool gui_show(const clap_plugin_t* plugin) {
    auto* p = static_cast<NovaAlignClap*>(plugin->plugin_data);
    if (p) launch_or_focus_workbench(p);
    return true;
}
bool gui_hide(const clap_plugin_t*) { return true; }
static const clap_plugin_gui_t g_ext_gui = {
    gui_is_api_supported, gui_get_preferred_api, gui_create, gui_destroy,
    gui_set_scale, gui_get_size, gui_can_resize, gui_get_resize_hints,
    gui_adjust_size, gui_set_size, gui_set_parent, gui_set_transient,
    gui_suggest_title, gui_show, gui_hide
};

// --- Core Plugin Lifecycle ---
bool pl_init(const clap_plugin_t* plugin) {
    open_shm(static_cast<NovaAlignClap*>(plugin->plugin_data));
    return true;
}
void pl_destroy(const clap_plugin_t* plugin) {
    auto* p = static_cast<NovaAlignClap*>(plugin->plugin_data);
    if (p) {
        close_shm(p);
        delete p;
    }
}
bool pl_activate(const clap_plugin_t* plugin, double, uint32_t, uint32_t) {
    open_shm(static_cast<NovaAlignClap*>(plugin->plugin_data));
    return true;
}
void pl_deactivate(const clap_plugin_t*) {}
bool pl_start_processing(const clap_plugin_t*) { return true; }
void pl_stop_processing(const clap_plugin_t*) {}
void pl_reset(const clap_plugin_t*) {}

clap_process_status pl_process(const clap_plugin_t* plugin, const clap_process_t* proc) {
    auto* p = static_cast<NovaAlignClap*>(plugin->plugin_data);
    const uint32_t n = proc->frames_count;

    // 1. Publish Bitwig transport state to workbench over lock-free SHM
    if (p && p->shm) {
        p->shm->bw_heartbeat_ns.store(now_ns(), std::memory_order_release);
        if (proc->transport) {
            uint32_t flags = proc->transport->flags;
            p->shm->bw_playing.store((flags & CLAP_TRANSPORT_IS_PLAYING) ? 1u : 0u, std::memory_order_relaxed);
            if (flags & CLAP_TRANSPORT_HAS_TEMPO) {
                p->shm->bw_bpm.store(proc->transport->tempo, std::memory_order_relaxed);
            }
            if (flags & CLAP_TRANSPORT_HAS_BEATS_TIMELINE) {
                double beat = static_cast<double>(proc->transport->song_pos_beats) / CLAP_BEATTIME_FACTOR;
                p->shm->bw_song_pos_beats.store(beat, std::memory_order_relaxed);
            }
        }
    }

    // 2. Pass through Bitwig audio cleanly + mix in workbench stereo preview when streaming!
    if (proc->audio_inputs_count > 0 && proc->audio_outputs_count > 0 &&
        proc->audio_inputs[0].data32 && proc->audio_outputs[0].data32) {
        float* in_l = proc->audio_inputs[0].data32[0];
        float* in_r = (proc->audio_inputs[0].channel_count > 1) ? proc->audio_inputs[0].data32[1] : in_l;
        float* out_l = proc->audio_outputs[0].data32[0];
        float* out_r = (proc->audio_outputs[0].channel_count > 1) ? proc->audio_outputs[0].data32[1] : out_l;

        bool streaming = p && p->shm && p->shm->app_streaming_to_clap.load(std::memory_order_acquire) != 0u;
        uint32_t r = streaming ? p->shm->ring_read.load(std::memory_order_relaxed) : 0u;
        uint32_t w = streaming ? p->shm->ring_write.load(std::memory_order_acquire) : 0u;
        uint32_t avail = streaming ? (w - r) : 0u;
        if (avail > ALIGN_RING_FRAMES) {
            r = w - n;
            avail = n;
        }

        for (uint32_t i = 0; i < n; ++i) {
            float l = in_l[i];
            float rv = in_r[i];
            if (streaming && i < avail) {
                uint32_t idx = (r + i) % ALIGN_RING_FRAMES;
                l += p->shm->ring_l[idx];
                rv += p->shm->ring_r[idx];
            }
            out_l[i] = l;
            if (out_r != out_l) out_r[i] = rv;
        }
        if (streaming && avail > 0) {
            uint32_t consumed = (avail < n) ? avail : n;
            p->shm->ring_read.store(r + consumed, std::memory_order_release);
        }
    }

    return CLAP_PROCESS_CONTINUE;
}

const void* pl_get_extension(const clap_plugin_t*, const char* id) {
    if (!id) return nullptr;
    if (std::strcmp(id, "clap.audio-ports") == 0) return &g_ext_audio_ports;
    if (std::strcmp(id, "clap.state") == 0) return &g_ext_state;
    if (std::strcmp(id, "clap.gui") == 0) return &g_ext_gui;
    return nullptr;
}
void pl_on_main_thread(const clap_plugin_t*) {}

static const char* const g_features[] = {"audio-effect", "utility", "pitch-correction", "mixing", nullptr};

static const clap_plugin_descriptor_t g_desc = {
    {1, 2, 0},
    "io.github.calebhat.nova-align",
    "NOVA Align",
    "NOVA Studio",
    "https://github.com/calebhat/nova",
    "",
    "",
    "0.1.0",
    "Multi-take consonant-protected vocal alignment, interactive pitch/vibrato editor & harmony workbench bridge",
    g_features
};

uint32_t fac_count(const void*) { return 1; }
const clap_plugin_descriptor_t* fac_desc(const void*, uint32_t index) {
    return (index == 0) ? &g_desc : nullptr;
}
const clap_plugin_t* fac_create(const void*, const clap_host_t* host, const char* plugin_id) {
    if (!plugin_id || std::strcmp(plugin_id, g_desc.id) != 0) return nullptr;
    auto* p = new NovaAlignClap();
    p->host = host;
    p->plugin.desc = &g_desc;
    p->plugin.plugin_data = p;
    p->plugin.init = pl_init;
    p->plugin.destroy = pl_destroy;
    p->plugin.activate = pl_activate;
    p->plugin.deactivate = pl_deactivate;
    p->plugin.start_processing = pl_start_processing;
    p->plugin.stop_processing = pl_stop_processing;
    p->plugin.reset = pl_reset;
    p->plugin.process = pl_process;
    p->plugin.get_extension = pl_get_extension;
    p->plugin.on_main_thread = pl_on_main_thread;
    return &p->plugin;
}

static const clap_plugin_factory_t g_factory = {fac_count, fac_desc, fac_create};

bool entry_init(const char*) { return true; }
void entry_deinit(void) {}
const void* entry_get_factory(const char* factory_id) {
    if (factory_id && std::strcmp(factory_id, "clap.plugin-factory") == 0) return &g_factory;
    return nullptr;
}

} // namespace

extern "C" CLAP_EXPORT const clap_plugin_entry_t clap_entry = {
    {1, 2, 0},
    entry_init,
    entry_deinit,
    entry_get_factory
};
