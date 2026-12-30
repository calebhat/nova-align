// Lightweight CLAP 1.2.0 Bridge Plugin (`NOVAAlign.clap`) for Bitwig Studio 6.
// Links Bitwig's transport, tempo, loop/record/pre-roll state, pre-FX dry mic tap,
// inline zlib-compressed `'NAV3'` project state, always-on AF_UNIX AI Agent IPC,
// and Vocal Bus audio directly to the native `nova-align-app` GPU workbench!

#include "shared_sync.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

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

// CLAP 1.2.0 specification (clap/events.h) exact bitflags:
enum {
    CLAP_TRANSPORT_HAS_TEMPO = 1 << 0,
    CLAP_TRANSPORT_HAS_BEATS_TIMELINE = 1 << 1,
    CLAP_TRANSPORT_HAS_SECONDS_TIMELINE = 1 << 2,
    CLAP_TRANSPORT_HAS_TIME_SIGNATURE = 1 << 3,
    CLAP_TRANSPORT_IS_PLAYING = 1 << 4,
    CLAP_TRANSPORT_IS_RECORDING = 1 << 5,
    CLAP_TRANSPORT_IS_LOOP_ACTIVE = 1 << 6,
    CLAP_TRANSPORT_IS_WITHIN_PRE_ROLL = 1 << 7,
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

// CLAP 1.2.0 track-info extension (DAW-agnostic hosted track name discovery)
static constexpr const char* CLAP_EXT_TRACK_INFO_ID = "clap.track-info/1";
static constexpr const char* CLAP_EXT_TRACK_INFO_COMPAT_ID = "clap.track-info.draft/1";
enum {
    CLAP_TRACK_INFO_HAS_TRACK_NAME = 1u << 0,
    CLAP_TRACK_INFO_HAS_TRACK_COLOR = 1u << 1,
    CLAP_TRACK_INFO_HAS_AUDIO_CHANNEL = 1u << 2,
    CLAP_TRACK_INFO_IS_FOR_RETURN_TRACK = 1u << 3,
    CLAP_TRACK_INFO_IS_FOR_BUS = 1u << 4,
    CLAP_TRACK_INFO_IS_FOR_MASTER = 1u << 5,
};
typedef struct {
    uint8_t alpha;
    uint8_t red;
    uint8_t green;
    uint8_t blue;
} clap_color_t;
typedef struct {
    uint64_t flags;
    char name[256];
    clap_color_t color;
    int32_t audio_channel_count;
    const char* audio_port_type;
} clap_track_info_t;
typedef struct {
    bool (*get)(const clap_host_t* host, clap_track_info_t* info);
} clap_host_track_info_t;
typedef struct {
    void (*changed)(const clap_plugin_t* plugin);
} clap_plugin_track_info_t;

typedef struct {
    bool can_resize_horizontally;
    bool can_resize_vertically;
    bool preserve_aspect_ratio;
    uint32_t aspect_ratio_width;
    uint32_t aspect_ratio_height;
} clap_gui_resize_hints_t;

typedef struct clap_host_gui {
    void (*resize_hints_changed)(const clap_host_t* host);
    bool (*request_resize)(const clap_host_t* host, uint32_t width, uint32_t height);
    bool (*request_show)(const clap_host_t* host);
    bool (*request_hide)(const clap_host_t* host);
    void (*closed)(const clap_host_t* host, bool was_destroyed);
} clap_host_gui_t;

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

static constexpr uint32_t CLAP_NAME_SIZE_VAL = 256u;
static constexpr uint32_t CLAP_PATH_SIZE_VAL = 1024u;
static constexpr clap_id CLAP_INVALID_ID_VAL = 0xFFFFFFFFu;
static constexpr uint16_t CLAP_CORE_EVENT_SPACE_ID_VAL = 0u;
enum { CLAP_EVENT_PARAM_VALUE_VAL = 5 };

// CLAP 1.2.0 params extension (exact ABI match with clap/ext/params.h)
static constexpr const char* CLAP_EXT_PARAMS_ID = "clap.params";
enum {
    CLAP_PARAM_IS_STEPPED = 1u << 0,
    CLAP_PARAM_IS_BYPASS = 1u << 4,
    CLAP_PARAM_IS_AUTOMATABLE = 1u << 5,
    CLAP_PARAM_REQUIRES_PROCESS = 1u << 15,
};
typedef struct {
    clap_event_header_t header;
    clap_id param_id;
    void* cookie;
    int32_t note_id;
    int16_t port_index;
    int16_t channel;
    int16_t key;
    double value;
} clap_event_param_value_t;
typedef struct {
    clap_id id;
    uint32_t flags;
    void* cookie;
    char name[CLAP_NAME_SIZE_VAL];
    char module[CLAP_PATH_SIZE_VAL];
    double min_value;
    double max_value;
    double default_value;
} clap_param_info_t;
typedef struct {
    uint32_t (*count)(const clap_plugin_t* plugin);
    bool (*get_info)(const clap_plugin_t* plugin, uint32_t param_index, clap_param_info_t* param_info);
    bool (*get_value)(const clap_plugin_t* plugin, clap_id param_id, double* out_value);
    bool (*value_to_text)(const clap_plugin_t* plugin, clap_id param_id, double value, char* out_buffer, uint32_t out_buffer_capacity);
    bool (*text_to_value)(const clap_plugin_t* plugin, clap_id param_id, const char* param_value_text, double* out_value);
    void (*flush)(const clap_plugin_t* plugin, const clap_input_events_t* in, const clap_output_events_t* out);
} clap_plugin_params_t;

// CLAP 1.2.0 remote-controls extension (exact ABI match with clap/ext/remote-controls.h)
static constexpr const char* CLAP_EXT_REMOTE_CONTROLS_ID = "clap.remote-controls/2";
static constexpr const char* CLAP_EXT_REMOTE_CONTROLS_COMPAT_ID = "clap.remote-controls.draft/2";
enum { CLAP_REMOTE_CONTROLS_COUNT_VAL = 8 };
typedef struct {
    char section_name[CLAP_NAME_SIZE_VAL];
    clap_id page_id;
    char page_name[CLAP_NAME_SIZE_VAL];
    clap_id param_ids[CLAP_REMOTE_CONTROLS_COUNT_VAL];
    bool is_for_preset;
} clap_remote_controls_page_t;
typedef struct {
    uint32_t (*count)(const clap_plugin_t* plugin);
    bool (*get)(const clap_plugin_t* plugin, uint32_t page_index, clap_remote_controls_page_t* page);
} clap_plugin_remote_controls_t;

// CLAP 1.2.0 latency extension (exact ABI match with clap/ext/latency.h)
static constexpr const char* CLAP_EXT_LATENCY_ID = "clap.latency";
typedef struct {
    uint32_t (*get)(const clap_plugin_t* plugin);
} clap_plugin_latency_t;

// CLAP 1.2.0 transport-control host extension (exact ABI match with clap/ext/draft/transport-control.h)
static constexpr const char* CLAP_EXT_TRANSPORT_CONTROL_ID = "clap.transport-control/2";
typedef struct {
    void (*request_start)(const clap_host_t* host);
    void (*request_stop)(const clap_host_t* host);
    void (*request_continue)(const clap_host_t* host);
    void (*request_pause)(const clap_host_t* host);
    void (*request_toggle_play)(const clap_host_t* host);
    void (*request_jump)(const clap_host_t* host, clap_beattime position);
    void (*request_loop_region)(const clap_host_t* host, clap_beattime start, clap_beattime duration);
    void (*request_toggle_loop)(const clap_host_t* host);
    void (*request_enable_loop)(const clap_host_t* host, bool is_enabled);
    void (*request_record)(const clap_host_t* host, bool is_recording);
    void (*request_toggle_record)(const clap_host_t* host);
    void (*request_tempo)(const clap_host_t* host, double tempo);
    void (*request_time_signature)(const clap_host_t* host, uint16_t tsig_num, uint16_t tsig_denom);
} clap_host_transport_control_t;

// CLAP 1.2.0 project-location plugin extension (exact ABI match with clap/ext/draft/project-location.h)
static constexpr const char* CLAP_EXT_PROJECT_LOCATION_ID = "clap.project-location/2";
enum {
    CLAP_PROJECT_LOCATION_PROJECT = 1,
    CLAP_PROJECT_LOCATION_TRACK_GROUP = 2,
    CLAP_PROJECT_LOCATION_TRACK = 3,
    CLAP_PROJECT_LOCATION_DEVICE = 4,
    CLAP_PROJECT_LOCATION_NESTED_DEVICE_CHAIN = 5,
};
typedef struct {
    uint64_t flags;
    uint32_t kind;
    uint32_t track_kind;
    uint32_t index;
    char id[CLAP_PATH_SIZE_VAL];
    char name[CLAP_NAME_SIZE_VAL];
    clap_color_t color;
} clap_project_location_element_t;
typedef struct {
    void (*set)(const clap_plugin_t* plugin, const clap_project_location_element_t* path, uint32_t num_elements);
} clap_plugin_project_location_t;

} // extern "C"

namespace {

using namespace nova_align;

static constexpr uint32_t NAV3_MAX_JSON_BYTES = 1024u * 1024u; // 1 MB hard safety cap

enum : clap_id {
    PARAM_BYPASS = 0u,
    PARAM_SING_GUIDE = 1u,
    PARAM_GUIDE_GAIN_DB = 2u,
    PARAM_COUNT = 3u,
};

enum PendingTransportCmd : uint32_t {
    TR_CMD_NONE = 0u,
    TR_CMD_START = 1u,
    TR_CMD_STOP = 2u,
    TR_CMD_TOGGLE_PLAY = 3u,
    TR_CMD_TOGGLE_RECORD = 4u,
    TR_CMD_RECORD_ON = 5u,
    TR_CMD_RECORD_OFF = 6u,
};

static_assert(offsetof(clap_param_info_t, name) == 16u, "clap_param_info_t ABI mismatch");
static_assert(offsetof(clap_param_info_t, module) == 272u, "clap_param_info_t ABI mismatch");
static_assert(offsetof(clap_param_info_t, min_value) == 1296u, "clap_param_info_t ABI mismatch");
static_assert(sizeof(clap_param_info_t) == 1320u, "clap_param_info_t ABI mismatch");
static_assert(sizeof(clap_plugin_params_t) == 6u * sizeof(void*), "clap_plugin_params_t ABI mismatch");
static_assert(offsetof(clap_remote_controls_page_t, param_ids) == 516u, "clap_remote_controls_page_t ABI mismatch");
static_assert(sizeof(clap_plugin_remote_controls_t) == 2u * sizeof(void*), "clap_plugin_remote_controls_t ABI mismatch");
static_assert(sizeof(clap_plugin_latency_t) == sizeof(void*), "clap_plugin_latency_t ABI mismatch");
static_assert(sizeof(clap_host_transport_control_t) == 13u * sizeof(void*), "clap_host_transport_control_t ABI mismatch");
static_assert(offsetof(clap_project_location_element_t, id) == 20u, "clap_project_location_element_t ABI mismatch");
static_assert(offsetof(clap_project_location_element_t, name) == 1044u, "clap_project_location_element_t ABI mismatch");
static_assert(offsetof(clap_project_location_element_t, color) == 1300u, "clap_project_location_element_t ABI mismatch");
static_assert(sizeof(clap_project_location_element_t) == 1304u, "clap_project_location_element_t ABI mismatch");
static_assert(offsetof(clap_event_param_value_t, value) == 48u, "clap_event_param_value_t ABI mismatch");

std::string primary_shm_name() {
    const char* env_shm = std::getenv("NOVA_ALIGN_SHM_NAME");
    if (env_shm && env_shm[0] == '/' && env_shm[1] != '\0') {
        size_t len = std::strlen(env_shm);
        if (len < sizeof(AlignSharedSync::shm_name)) {
            return std::string(env_shm, len);
        }
    }
    return std::string(ALIGN_SHM_NAME);
}

void try_mlockall_once() {
#if defined(__linux__)
    static std::once_flag s_once;
    std::call_once(s_once, []() {
        if (::mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
            (void)errno; // Non-fatal: ignore EPERM/ENOMEM under restricted RLIMIT_MEMLOCK.
        }
    });
#endif
}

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

std::string gen_uuid_v4() {
    std::random_device rd;
    std::mt19937_64 rng(rd() ^ (now_ns() << 13));
    uint64_t a = rng();
    uint64_t b = rng();
    a = (a & 0xFFFFFFFFFFFF0FFFULL) | 0x0000000000004000ULL;
    b = (b & 0x3FFFFFFFFFFFFFFFULL) | 0x8000000000000000ULL;
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%08x-%04x-%04x-%04x-%012llx",
                  static_cast<uint32_t>(a >> 32),
                  static_cast<uint32_t>((a >> 16) & 0xFFFFu),
                  static_cast<uint32_t>(a & 0xFFFFu),
                  static_cast<uint32_t>(b >> 48),
                  static_cast<unsigned long long>(b & 0xFFFFFFFFFFFFULL));
    return std::string(buf);
}

// ---------------------------------------------------------------------------
// Self-contained JSON DOM (for zero-dependency CLAP IPC & inline v3 state)
// ---------------------------------------------------------------------------
std::string j_esc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char uc : s) {
        char c = static_cast<char>(uc);
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (uc < 0x20) {
            char b[8];
            std::snprintf(b, sizeof(b), "\\u%04x", static_cast<unsigned>(uc));
            out += b;
        } else {
            out.push_back(c);
        }
    }
    return out;
}

struct JVal {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<JVal> arr;
    std::vector<std::string> keys;
    std::vector<JVal> vals;

    static JVal make_obj() { JVal v; v.type = Object; return v; }
    static JVal make_arr() { JVal v; v.type = Array; return v; }
    static JVal make_str(const std::string& s) { JVal v; v.type = String; v.sval = s; return v; }
    static JVal make_num(double d) { JVal v; v.type = Number; v.nval = d; return v; }
    static JVal make_bool(bool b) { JVal v; v.type = Bool; v.bval = b; return v; }

    JVal* get(const std::string& k) {
        if (type != Object) return nullptr;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == k) return &vals[i];
        }
        return nullptr;
    }
    const JVal* get(const std::string& k) const {
        if (type != Object) return nullptr;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == k) return &vals[i];
        }
        return nullptr;
    }
    void set(const std::string& k, JVal v) {
        if (type != Object) { type = Object; keys.clear(); vals.clear(); }
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == k) { vals[i] = std::move(v); return; }
        }
        keys.push_back(k);
        vals.push_back(std::move(v));
    }
    std::string str(const std::string& k, const std::string& def = "") const {
        const JVal* v = get(k);
        return (v && v->type == String) ? v->sval : def;
    }
    double num(const std::string& k, double def = 0.0) const {
        const JVal* v = get(k);
        return (v && v->type == Number) ? v->nval : def;
    }
    bool boolean(const std::string& k, bool def = false) const {
        const JVal* v = get(k);
        return (v && v->type == Bool) ? v->bval : def;
    }
};

struct JParser {
    const std::string& s;
    size_t p = 0;

    void ws() {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    }
    bool parse_str(std::string& out) {
        ws();
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < s.size()) {
                ++p;
                char c = s[p++];
                if (c == 'n') out.push_back('\n');
                else if (c == 'r') out.push_back('\r');
                else if (c == 't') out.push_back('\t');
                else out.push_back(c);
            } else {
                out.push_back(s[p++]);
            }
        }
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        return true;
    }
    bool parse_val(JVal& out) {
        ws();
        if (p >= s.size()) return false;
        char c = s[p];
        if (c == '"') { out.type = JVal::String; return parse_str(out.sval); }
        if (c == '{') {
            out.type = JVal::Object;
            ++p;
            ws();
            if (p < s.size() && s[p] == '}') { ++p; return true; }
            while (p < s.size()) {
                std::string k;
                if (!parse_str(k)) return false;
                ws();
                if (p >= s.size() || s[p] != ':') return false;
                ++p;
                JVal v;
                if (!parse_val(v)) return false;
                out.keys.push_back(std::move(k));
                out.vals.push_back(std::move(v));
                ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.type = JVal::Array;
            ++p;
            ws();
            if (p < s.size() && s[p] == ']') { ++p; return true; }
            while (p < s.size()) {
                JVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (s.compare(p, 4, "true") == 0) { out.type = JVal::Bool; out.bval = true; p += 4; return true; }
        if (s.compare(p, 5, "false") == 0) { out.type = JVal::Bool; out.bval = false; p += 5; return true; }
        if (s.compare(p, 4, "null") == 0) { out.type = JVal::Null; p += 4; return true; }
        size_t start = p;
        if (s[p] == '-' || s[p] == '+') ++p;
        while (p < s.size() && ((s[p] >= '0' && s[p] <= '9') || s[p] == '.' || s[p] == 'e' || s[p] == 'E' || s[p] == '+' || s[p] == '-')) {
            ++p;
        }
        if (p == start) return false;
        try {
            out.type = JVal::Number;
            out.nval = std::stod(s.substr(start, p - start));
            return true;
        } catch (...) {
            return false;
        }
    }
};

void j_dump(const JVal& v, std::ostringstream& oss) {
    switch (v.type) {
        case JVal::Null: oss << "null"; break;
        case JVal::Bool: oss << (v.bval ? "true" : "false"); break;
        case JVal::Number: {
            if (std::floor(v.nval) == v.nval && std::abs(v.nval) < 1e14) {
                oss << static_cast<int64_t>(v.nval);
            } else {
                oss << std::setprecision(8) << v.nval;
            }
            break;
        }
        case JVal::String: oss << '"' << j_esc(v.sval) << '"'; break;
        case JVal::Array:
            oss << '[';
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i > 0) oss << ',';
                j_dump(v.arr[i], oss);
            }
            oss << ']';
            break;
        case JVal::Object:
            oss << '{';
            for (size_t i = 0; i < v.keys.size() && i < v.vals.size(); ++i) {
                if (i > 0) oss << ',';
                oss << '"' << j_esc(v.keys[i]) << "\":";
                j_dump(v.vals[i], oss);
            }
            oss << '}';
            break;
    }
}

std::string j_stringify(const JVal& v) {
    std::ostringstream oss;
    j_dump(v, oss);
    return oss.str();
}

JVal make_default_v3_state(const std::string& uuid) {
    JVal root = JVal::make_obj();
    root.set("schema", JVal::make_str("nova.align.session.v3"));
    root.set("session_uuid", JVal::make_str(uuid));
    root.set("bpm", JVal::make_num(128.0));
    root.set("key_root_pc", JVal::make_num(0));
    root.set("scale_kind", JVal::make_num(2));
    root.set("active_view", JVal::make_str("sing_guide"));

    JVal vg = JVal::make_obj();
    vg.set("active_variation_id", JVal::make_str(""));
    vg.set("active_layer_id", JVal::make_str("lead"));
    vg.set("guide_synth_mode", JVal::make_str("auto_duck"));
    vg.set("guide_synth_timbre", JVal::make_str("sung_vocal"));
    vg.set("guide_gain_db", JVal::make_num(-6.0));
    vg.set("cue_tone_enabled", JVal::make_bool(true));
    vg.set("cue_tone_mode", JVal::make_str("start_note"));
    vg.set("cue_tone_gain_db", JVal::make_num(-9.0));
    vg.set("guide_duck_floor_db", JVal::make_num(-10.0));
    vg.set("harmony_preview_mode", JVal::make_str("target_plus_ghost_lead"));
    vg.set("lead_ref_gain_db", JVal::make_num(-6.0));
    vg.set("show_ghost_lead_visual", JVal::make_bool(true));
    vg.set("tolerance_cents", JVal::make_num(35.0));
    vg.set("variations", JVal::make_arr());
    root.set("vocal_guide", std::move(vg));
    root.set("takes", JVal::make_arr());
    root.set("comp_by_layer", JVal::make_obj());
    return root;
}

// ---------------------------------------------------------------------------
// Process-local active instance registry (for Dormant Passthrough clone guard)
// ---------------------------------------------------------------------------
struct NovaAlignClap;
std::mutex g_reg_mutex;
std::atomic<uint32_t> g_next_instance_idx{1u};
std::atomic<uint64_t> g_last_launch_ns{0u};
std::vector<NovaAlignClap*> g_live_instances;

struct NovaAlignClap {
    clap_plugin_t plugin{};
    const clap_host_t* host = nullptr;
    const clap_host_gui_t* host_gui = nullptr;
    const clap_host_track_info_t* host_track_info = nullptr;
    const clap_host_transport_control_t* host_transport_control = nullptr;
    uint32_t pid = 0;
    uint32_t instance_idx = 0;

    int shm_fd = -1;
    AlignSharedSync* shm = nullptr;
    std::string shm_name = ALIGN_SHM_NAME;

    // Backwards-compatible primary legacy alias (/nova-align-sync) owned by the first active instance
    int legacy_shm_fd = -1;
    AlignSharedSync* legacy_shm = nullptr;
    bool owns_primary_shm = false;

    std::atomic<bool> dormant_passthrough{false};
    std::atomic<uint32_t> in_process{0u};
    std::atomic<uint32_t> param_bypass{0u};
    std::atomic<uint32_t> param_sing_guide{0u};
    std::atomic<double> param_guide_gain_db{-6.0};
    std::atomic<uint32_t> pending_transport_cmd{TR_CMD_NONE};
    bool gui_created = false;
    std::atomic<bool> gui_visible{false};
    std::atomic<bool> app_seen_connected{false};
    std::atomic<bool> pending_gui_closed_notify{false};
    double active_sample_rate = 48000.0;

    std::mutex state_mutex;
    char saved_session_path[512]{};
    std::string track_name;
    std::string track_group_name;
    std::string project_name;
    std::string session_uuid;
    std::string inline_state_json;
    uint32_t last_seen_gen = 0;

    // Always-live off-audio-thread AF_UNIX IPC socket
    std::string ipc_sock_path;
    int ipc_fd = -1;
    std::atomic<bool> ipc_running{false};
    std::thread ipc_thread;
};

bool is_uuid_owned_by_other_live_instance(NovaAlignClap* self, const std::string& uuid) {
    if (uuid.empty()) return false;
    {
        std::lock_guard<std::mutex> lk(g_reg_mutex);
        for (NovaAlignClap* inst : g_live_instances) {
            if (!inst || inst == self) continue;
            if (inst->dormant_passthrough.load(std::memory_order_acquire)) continue;
            std::lock_guard<std::mutex> slk(inst->state_mutex);
            if (inst->session_uuid == uuid) return true;
        }
    }
    // Also check primary SHM cross-process (e.g. Bitwig sandboxed per-plugin host processes)
    auto check_shm_uuid = [&](AlignSharedSync* s) -> bool {
        if (!s) return false;
        uint32_t owner_pid = s->clap_pid.load(std::memory_order_acquire);
        uint32_t owner_idx = s->clap_instance_idx.load(std::memory_order_acquire);
        bool is_self = (owner_pid == self->pid && owner_idx == self->instance_idx);
        if (!is_self && s->clap_connected.load(std::memory_order_acquire) != 0u) {
            uint64_t age = now_ns() - s->bw_heartbeat_ns.load(std::memory_order_acquire);
            if (age < 2'000'000'000ULL) {
                char shm_uuid[64]{};
                copy_cstr(shm_uuid, sizeof(shm_uuid), s->session_uuid, sizeof(s->session_uuid));
                if (shm_uuid[0] != '\0' && uuid == shm_uuid) {
                    return true;
                }
            }
        }
        return false;
    };
    if (check_shm_uuid(self->shm) || check_shm_uuid(self->legacy_shm)) {
        return true;
    }
    return false;
}

std::string write_shm_overflow_sidecar(const std::string& uuid, const std::string& json) {
    const char* home = std::getenv("HOME");
    std::string dir;
    if (home && home[0] != '\0') {
        std::string local_dir = std::string(home) + "/.local";
        mkdir(local_dir.c_str(), 0755);
        std::string state_dir = local_dir + "/state";
        mkdir(state_dir.c_str(), 0755);
        dir = state_dir + "/nova-align";
    } else {
        dir = "/tmp/nova-align-state";
    }
    mkdir(dir.c_str(), 0755);
    std::string tag = uuid.empty() ? "default" : uuid;
    std::string out_path = dir + "/shm-overflow-" + tag + ".novaalign";
    std::string tmp_path = out_path + ".tmp";
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return "";
    size_t written = 0;
    while (written < json.size()) {
        ssize_t w = ::write(fd, json.data() + written, json.size() - written);
        if (w <= 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            ::unlink(tmp_path.c_str());
            return "";
        }
        written += static_cast<size_t>(w);
    }
    ::close(fd);
    if (::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return "";
    }
    return out_path;
}

void push_state_to_one_shm(NovaAlignClap* p, AlignSharedSync* target, bool mark_clap_dirty, bool update_gen) {
    if (!p || !target) return;
    copy_cstr(target->session_uuid, sizeof(target->session_uuid),
              p->session_uuid.c_str(), p->session_uuid.size());
    if (p->saved_session_path[0] != '\0') {
        copy_cstr(target->session_path, sizeof(target->session_path),
                  p->saved_session_path, sizeof(p->saved_session_path));
    }
    if (p->inline_state_json.empty()) return;
    if (shm_write_state_json(target, p->inline_state_json)) {
        uint32_t g = target->state_generation.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        if (update_gen) p->last_seen_gen = g;
        if (mark_clap_dirty) {
            target->clap_state_dirty.store(1u, std::memory_order_release);
        }
    } else if (p->inline_state_json.size() >= ALIGN_STATE_JSON_CAP) {
        std::string sidecar = write_shm_overflow_sidecar(p->session_uuid, p->inline_state_json);
        std::fprintf(stderr, "[nova-align-clap] SHM state overflow (%zu >= %u bytes); wrote sidecar: %s\n",
                     p->inline_state_json.size(), ALIGN_STATE_JSON_CAP, sidecar.c_str());
        if (!sidecar.empty()) {
            copy_cstr(target->session_path, sizeof(target->session_path), sidecar.c_str(), sidecar.size());
            copy_cstr(p->saved_session_path, sizeof(p->saved_session_path), sidecar.c_str(), sidecar.size());
        }
    }
}

void push_state_to_shm_locked(NovaAlignClap* p, bool mark_clap_dirty) {
    if (!p || p->dormant_passthrough.load(std::memory_order_acquire)) return;
    push_state_to_one_shm(p, p->shm, mark_clap_dirty, true);
    push_state_to_one_shm(p, p->legacy_shm, mark_clap_dirty, p->shm == nullptr);
}

bool pull_state_from_one_shm(NovaAlignClap* p, AlignSharedSync* src) {
    if (!p || !src) return false;
    if (src->session_path[0] != '\0') {
        copy_cstr(p->saved_session_path, sizeof(p->saved_session_path),
                  src->session_path, sizeof(src->session_path));
    }
    uint32_t app_dirty = src->app_state_dirty.load(std::memory_order_acquire);
    if (app_dirty == 0u) return false;
    std::string body;
    uint32_t gen = 0u;
    if (shm_read_state_json(src, body, &gen) && !body.empty()) {
        p->inline_state_json = std::move(body);
        p->last_seen_gen = gen;
        if (src->session_uuid[0] != '\0') {
            p->session_uuid.assign(src->session_uuid, ::strnlen(src->session_uuid, sizeof(src->session_uuid)));
        }
        src->app_state_dirty.store(0u, std::memory_order_release);
        return true;
    }
    return false;
}

void pull_state_from_shm_locked(NovaAlignClap* p) {
    if (!p || p->dormant_passthrough.load(std::memory_order_acquire)) return;
    bool from_legacy = pull_state_from_one_shm(p, p->legacy_shm);
    if (from_legacy && p->shm) {
        push_state_to_one_shm(p, p->shm, false, true);
    }
    bool from_shm = pull_state_from_one_shm(p, p->shm);
    if (from_shm && p->legacy_shm) {
        push_state_to_one_shm(p, p->legacy_shm, false, false);
    }
}

AlignSharedSync* map_and_init_shm(const std::string& name, int& out_fd, NovaAlignClap* p) {
    out_fd = shm_open(name.c_str(), O_CREAT | O_RDWR, 0666);
    if (out_fd < 0) return nullptr;
    (void)::fcntl(out_fd, F_SETFD, FD_CLOEXEC);
    if (ftruncate(out_fd, sizeof(AlignSharedSync)) != 0) {
        close(out_fd);
        out_fd = -1;
        return nullptr;
    }
    void* m = mmap(nullptr, sizeof(AlignSharedSync), PROT_READ | PROT_WRITE, MAP_SHARED, out_fd, 0);
    if (m == MAP_FAILED) {
        close(out_fd);
        out_fd = -1;
        return nullptr;
    }
    auto* s = static_cast<AlignSharedSync*>(m);
    if (s->magic != ALIGN_SHM_MAGIC || s->version != ALIGN_SHM_VERSION) {
        std::memset(static_cast<void*>(s), 0, sizeof(AlignSharedSync));
        s->magic = ALIGN_SHM_MAGIC;
        s->version = ALIGN_SHM_VERSION;
    }
    // Clear stale app flags if no live workbench is connected (e.g. after a previous crash)
    bool app_alive = (s->app_connected.load(std::memory_order_acquire) != 0u) &&
                     ((now_ns() - s->app_heartbeat_ns.load(std::memory_order_acquire)) < 3'000'000'000ULL);
    if (!app_alive) {
        s->sing_guide_active.store(0u, std::memory_order_release);
        s->capture_armed.store(0u, std::memory_order_release);
        s->app_streaming_to_clap.store(0u, std::memory_order_release);
    }
    s->clap_pid.store(p->pid, std::memory_order_release);
    s->clap_instance_idx.store(p->instance_idx, std::memory_order_release);
    s->dormant_clone.store(0u, std::memory_order_release);
    s->bw_sample_rate.store(p->active_sample_rate, std::memory_order_relaxed);
    copy_cstr(s->ipc_sock_path, sizeof(s->ipc_sock_path),
              p->ipc_sock_path.c_str(), p->ipc_sock_path.size());
    copy_cstr(s->shm_name, sizeof(s->shm_name),
              p->shm_name.c_str(), p->shm_name.size());
    {
        std::lock_guard<std::mutex> slk(p->state_mutex);
        p->last_seen_gen = s->state_generation.load(std::memory_order_acquire);
        copy_cstr(s->session_uuid, sizeof(s->session_uuid),
                  p->session_uuid.c_str(), p->session_uuid.size());
    }
    s->clap_connected.store(1u, std::memory_order_release);
    s->bw_heartbeat_ns.store(now_ns(), std::memory_order_release);
    return s;
}

void open_shm(NovaAlignClap* p) {
    if (!p || p->shm || p->dormant_passthrough.load(std::memory_order_acquire)) return;

    // 1. Every non-dormant instance ALWAYS gets its own isolated POSIX SHM: /nova-align-sync-<pid>-<idx>
    p->shm_name = make_instance_shm_name(p->pid, p->instance_idx);
    p->shm = map_and_init_shm(p->shm_name, p->shm_fd, p);

    // 2. The primary active instance ALSO keeps canonical /nova-align-sync updated/aliased
    //    so legacy tools & single-instance launches remain 100% backwards-compatible!
    bool claim_primary = true;
    {
        std::lock_guard<std::mutex> lk(g_reg_mutex);
        for (NovaAlignClap* other : g_live_instances) {
            if (other && other != p && other->owns_primary_shm && !other->dormant_passthrough.load()) {
                claim_primary = false;
                break;
            }
        }
    }
    if (claim_primary) {
        p->legacy_shm = map_and_init_shm(primary_shm_name(), p->legacy_shm_fd, p);
        p->owns_primary_shm = (p->legacy_shm != nullptr);
    }
}

void close_shm(NovaAlignClap* p) {
    if (p->shm) {
        if (!p->dormant_passthrough.load(std::memory_order_acquire)) {
            p->shm->clap_connected.store(0u, std::memory_order_release);
        }
        munmap(p->shm, sizeof(AlignSharedSync));
        p->shm = nullptr;
    }
    if (p->shm_fd >= 0) {
        close(p->shm_fd);
        p->shm_fd = -1;
    }
    if (!p->shm_name.empty() && p->shm_name != primary_shm_name()) {
        shm_unlink(p->shm_name.c_str());
    }
    if (p->legacy_shm) {
        if (!p->dormant_passthrough.load(std::memory_order_acquire)) {
            p->legacy_shm->clap_connected.store(0u, std::memory_order_release);
        }
        munmap(p->legacy_shm, sizeof(AlignSharedSync));
        p->legacy_shm = nullptr;
    }
    if (p->legacy_shm_fd >= 0) {
        close(p->legacy_shm_fd);
        p->legacy_shm_fd = -1;
    }
    p->owns_primary_shm = false;
}

bool is_shm_app_alive(const AlignSharedSync* s) {
    if (!s || s->app_connected.load(std::memory_order_acquire) == 0u) return false;
    uint64_t hb = s->app_heartbeat_ns.load(std::memory_order_acquire);
    uint64_t now = now_ns();
    return (now >= hb) && ((now - hb) < 3'000'000'000ULL);
}

void spawn_detached_workbench(const std::string& bin,
                              const std::string& shm_name,
                              const std::string& session_path) {
    std::vector<std::string> args;
    args.reserve(5);
    args.push_back(bin);
    if (!shm_name.empty()) {
        args.push_back("--shm");
        args.push_back(shm_name);
    }
    if (!session_path.empty() && ::access(session_path.c_str(), R_OK) == 0) {
        args.push_back("--session");
        args.push_back(session_path);
    }

    // Pre-build argv BEFORE fork() so zero heap allocations occur in the child!
    char* argv[6];
    size_t argc = 0;
    for (auto& a : args) {
        if (argc < 5) argv[argc++] = a.data();
    }
    argv[argc] = nullptr;
    const char* bin_c = bin.c_str();

    const pid_t pid = ::fork();
    if (pid < 0) return;
    if (pid == 0) {
        (void)::setsid();
        const pid_t grandchild = ::fork();
        if (grandchild < 0) _exit(1);
        if (grandchild > 0) _exit(0);

        const int null_fd = ::open("/dev/null", O_RDWR | O_CLOEXEC);
        if (null_fd >= 0) {
            if (null_fd != STDIN_FILENO) (void)::dup2(null_fd, STDIN_FILENO);
            if (null_fd != STDOUT_FILENO) (void)::dup2(null_fd, STDOUT_FILENO);
            if (null_fd != STDERR_FILENO) (void)::dup2(null_fd, STDERR_FILENO);
            if (null_fd > STDERR_FILENO) ::close(null_fd);
            else (void)::fcntl(null_fd, F_SETFD, 0);
        }

#if defined(__linux__) && defined(SYS_close_range)
        if (::syscall(SYS_close_range, 3u, ~0U, 0u) != 0)
#endif
        {
            long max_fd = ::sysconf(_SC_OPEN_MAX);
            if (max_fd < 0 || max_fd > 65536) max_fd = 1024;
            for (int fd = 3; fd < static_cast<int>(max_fd); ++fd) {
                (void)::close(fd);
            }
        }

        ::execvp(bin_c, argv);
        _exit(127);
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) break;
    }
}

NovaAlignClap* resolve_or_promote_for_gui(NovaAlignClap* p) {
    if (!p) return nullptr;
    if (!p->dormant_passthrough.load(std::memory_order_acquire)) {
        if (!p->shm) open_shm(p);
        return p;
    }

    // Explicit user GUI open on a dormant cloned track (e.g. duplicated Live Vocals):
    // 1. If the active owner already has a live workbench window open, focus that owner.
    // 2. Otherwise cleanly hand off active ownership (preserving latest inline v3 state
    //    and transferring SHM + pre-FX mic tap) to the track the user actually opened!
    NovaAlignClap* owner = nullptr;
    std::string want_uuid;
    {
        std::lock_guard<std::mutex> slk(p->state_mutex);
        want_uuid = p->session_uuid;
    }
    {
        std::lock_guard<std::mutex> lk(g_reg_mutex);
        for (NovaAlignClap* inst : g_live_instances) {
            if (!inst || inst == p || inst->dormant_passthrough.load(std::memory_order_acquire)) continue;
            std::lock_guard<std::mutex> slk(inst->state_mutex);
            if (!want_uuid.empty() && inst->session_uuid == want_uuid) {
                owner = inst;
                break;
            }
            if (!owner) owner = inst;
        }
    }

    if (owner) {
        if (is_shm_app_alive(owner->shm) || is_shm_app_alive(owner->legacy_shm)) {
            return owner;
        }
        // Safe RT-thread handoff: mark owner dormant first, wait for any in-flight pl_process
        // block to finish before unmapping owner->shm, then promote `p` with owner's latest state.
        owner->dormant_passthrough.store(true, std::memory_order_release);
        owner->gui_visible.store(false, std::memory_order_release);
        const uint64_t spin_start = now_ns();
        while (owner->in_process.load(std::memory_order_acquire) != 0u &&
               (now_ns() - spin_start) < 20'000'000ULL) {
            std::this_thread::yield();
        }
        {
            std::scoped_lock slk(owner->state_mutex, p->state_mutex);
            pull_state_from_one_shm(owner, owner->legacy_shm);
            pull_state_from_one_shm(owner, owner->shm);
            if (!owner->inline_state_json.empty()) {
                p->inline_state_json = owner->inline_state_json;
            }
            if (owner->saved_session_path[0] != '\0') {
                copy_cstr(p->saved_session_path, sizeof(p->saved_session_path),
                          owner->saved_session_path, sizeof(owner->saved_session_path));
            }
            if (!owner->session_uuid.empty()) {
                p->session_uuid = owner->session_uuid;
            }
        }
        close_shm(owner);
        p->dormant_passthrough.store(false, std::memory_order_release);
        open_shm(p);
        {
            std::lock_guard<std::mutex> slk(p->state_mutex);
            push_state_to_shm_locked(p, true);
        }
        return p;
    }

    // Cross-process sandboxed owner: no in-process owner found, fall back to canonical /nova-align-sync.
    return nullptr;
}

void launch_or_focus_workbench(NovaAlignClap* p) {
    NovaAlignClap* target = resolve_or_promote_for_gui(p);
    bool signaled_existing = false;
    auto try_focus_shm = [&](AlignSharedSync* s) {
        if (is_shm_app_alive(s)) {
            s->open_window_request.store(1u, std::memory_order_release);
            signaled_existing = true;
        }
    };
    if (target) {
        try_focus_shm(target->shm);
        try_focus_shm(target->legacy_shm);
    } else {
        int lfd = shm_open(primary_shm_name().c_str(), O_RDWR, 0666);
        if (lfd >= 0) {
            (void)::fcntl(lfd, F_SETFD, FD_CLOEXEC);
            void* m = mmap(nullptr, sizeof(AlignSharedSync), PROT_READ | PROT_WRITE, MAP_SHARED, lfd, 0);
            if (m != MAP_FAILED) {
                auto* s = static_cast<AlignSharedSync*>(m);
                if (s->magic == ALIGN_SHM_MAGIC && s->version == ALIGN_SHM_VERSION) {
                    try_focus_shm(s);
                }
                munmap(m, sizeof(AlignSharedSync));
            }
            close(lfd);
        }
    }
    if (signaled_existing) {
        if (target) {
            target->gui_visible.store(true, std::memory_order_release);
            target->app_seen_connected.store(true, std::memory_order_release);
        }
        return;
    }

    // Debounce rapid duplicate launch triggers (e.g. host calling create+show or rapid double-click)
    const uint64_t now = now_ns();
    const uint64_t prev = g_last_launch_ns.load(std::memory_order_acquire);
    if (prev != 0u && now >= prev && (now - prev) < 1'500'000'000ULL) {
        return;
    }
    g_last_launch_ns.store(now, std::memory_order_release);

    // Clear any stale close/focus request before spawning a fresh workbench process
    if (target) {
        if (target->shm) target->shm->open_window_request.store(0u, std::memory_order_release);
        if (target->legacy_shm) target->legacy_shm->open_window_request.store(0u, std::memory_order_release);
        target->gui_visible.store(true, std::memory_order_release);
        target->app_seen_connected.store(false, std::memory_order_release);
    }

    const char* env_bin = std::getenv("NOVA_ALIGN_APP_BIN");
    const char* home = std::getenv("HOME");
    std::string bin = (env_bin && env_bin[0] != '\0')
                          ? std::string(env_bin)
                          : (home ? (std::string(home) + "/.local/bin/nova-align-app") : "nova-align-app");
    std::string shm_arg = (target && !target->shm_name.empty()) ? target->shm_name : primary_shm_name();
    std::string sess_arg;
    NovaAlignClap* state_src = target ? target : p;
    if (state_src) {
        std::lock_guard<std::mutex> slk(state_src->state_mutex);
        if (state_src->saved_session_path[0] != '\0') {
            sess_arg = state_src->saved_session_path;
        }
    }
    spawn_detached_workbench(bin, shm_arg, sess_arg);
}

void close_workbench_if_open(NovaAlignClap* p) {
    if (!p) return;
    p->gui_visible.store(false, std::memory_order_release);
    p->app_seen_connected.store(false, std::memory_order_release);
    p->pending_gui_closed_notify.store(false, std::memory_order_release);
    g_last_launch_ns.store(0u, std::memory_order_release);

    std::vector<pid_t> target_pids;
    auto collect_and_signal = [&](AlignSharedSync* s) {
        if (!s) return;
        const pid_t pid = static_cast<pid_t>(s->app_pid.load(std::memory_order_acquire));
        if (is_shm_app_alive(s) || (pid > 1 && pid != ::getpid() && ::kill(pid, 0) == 0)) {
            s->open_window_request.store(2u, std::memory_order_release);
        }
        if (pid > 1 && pid != ::getpid() && ::kill(pid, 0) == 0) {
            if (std::find(target_pids.begin(), target_pids.end(), pid) == target_pids.end()) {
                target_pids.push_back(pid);
            }
        }
    };
    collect_and_signal(p->shm);
    collect_and_signal(p->legacy_shm);

    // Wait up to 350 ms for graceful SHM close; if hung/deadlocked, escalate SIGTERM -> 250 ms -> SIGKILL!
    auto is_pid_alive = [](pid_t pid) -> bool {
        if (pid <= 1) return false;
        (void)::waitpid(pid, nullptr, WNOHANG);
        return (::kill(pid, 0) == 0) || (errno == EPERM);
    };

    for (pid_t pid : target_pids) {
        auto deadline_grace = std::chrono::steady_clock::now() + std::chrono::milliseconds(350);
        while (is_pid_alive(pid) && std::chrono::steady_clock::now() < deadline_grace) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        if (is_pid_alive(pid)) {
            (void)::kill(pid, SIGTERM);
            auto deadline_term = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
            while (is_pid_alive(pid) && std::chrono::steady_clock::now() < deadline_term) {
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
        }
        if (is_pid_alive(pid)) {
            (void)::kill(pid, SIGKILL);
            (void)::waitpid(pid, nullptr, WNOHANG);
        }
    }

    auto clear_stale = [&](AlignSharedSync* s) {
        if (!s) return;
        const pid_t pid = static_cast<pid_t>(s->app_pid.load(std::memory_order_acquire));
        if (pid <= 1 || !is_pid_alive(pid)) {
            s->app_connected.store(0u, std::memory_order_release);
            s->app_pid.store(0u, std::memory_order_release);
        }
    };
    clear_stale(p->shm);
    clear_stale(p->legacy_shm);
}

// ---------------------------------------------------------------------------
// Always-Live Off-Audio-Thread AF_UNIX JSON-Lines IPC Server
// ---------------------------------------------------------------------------
JVal ensure_state_dom_locked(NovaAlignClap* p) {
    pull_state_from_shm_locked(p);
    JVal root;
    if (!p->inline_state_json.empty()) {
        JParser parser{p->inline_state_json, 0};
        if (parser.parse_val(root) && root.type == JVal::Object) {
            if (!root.get("vocal_guide") || root.get("vocal_guide")->type != JVal::Object) {
                JVal def = make_default_v3_state(p->session_uuid);
                root.set("vocal_guide", *def.get("vocal_guide"));
            }
            if (root.str("session_uuid").empty() && !p->session_uuid.empty()) {
                root.set("session_uuid", JVal::make_str(p->session_uuid));
            } else if (!root.str("session_uuid").empty()) {
                p->session_uuid = root.str("session_uuid");
            }
            return root;
        }
    }
    return make_default_v3_state(p->session_uuid);
}

std::string handle_ipc_request(NovaAlignClap* p, const std::string& raw_req) {
    JVal req;
    {
        JParser parser{raw_req, 0};
        if (!parser.parse_val(req) || req.type != JVal::Object) {
            return "{\"ok\":false,\"error\":\"invalid_json\"}\n";
        }
    }
    std::string cmd = req.str("cmd");
    if (cmd.empty()) cmd = req.str("method");
    const JVal* params = req.get("params");
    const JVal& arg = (params && params->type == JVal::Object) ? *params : req;

    if (cmd == "ping") {
        return "{\"ok\":true,\"plugin\":\"NOVAAlign.clap\"}\n";
    }

    if (cmd == "set_track_meta") {
        std::string tn = arg.str("track_name");
        if (tn.empty()) tn = arg.str("track");
        std::lock_guard<std::mutex> slk(p->state_mutex);
        p->track_name = tn;
        if (p->shm) copy_cstr(p->shm->track_name, sizeof(p->shm->track_name), tn.c_str(), tn.size());
        if (p->legacy_shm) copy_cstr(p->legacy_shm->track_name, sizeof(p->legacy_shm->track_name), tn.c_str(), tn.size());
        JVal out = JVal::make_obj();
        out.set("ok", JVal::make_bool(true));
        out.set("track_name", JVal::make_str(p->track_name));
        return j_stringify(out) + "\n";
    }

    if (cmd == "get_info") {
        std::lock_guard<std::mutex> slk(p->state_mutex);
        pull_state_from_shm_locked(p);
        JVal root = ensure_state_dom_locked(p);
        std::string tn = p->track_name;
        if (tn.empty() && p->shm && p->shm->track_name[0] != '\0') {
            char tb[128]{};
            copy_cstr(tb, sizeof(tb), p->shm->track_name, sizeof(p->shm->track_name));
            tn = tb;
        }
        std::string active_vid, active_lid, gsm, gst;
        if (const JVal* vg = root.get("vocal_guide"); vg && vg->type == JVal::Object) {
            active_vid = vg->str("active_variation_id");
            active_lid = vg->str("active_layer_id");
            gsm = vg->str("guide_synth_mode");
            gst = vg->str("guide_synth_timbre");
        }
        std::string vm = root.str("active_view");
        std::string bp = root.str("backing_path");
        bool bg_loaded = !bp.empty() || root.boolean("backing_loaded", false);
        JVal out = JVal::make_obj();
        out.set("ok", JVal::make_bool(true));
        out.set("pid", JVal::make_num(static_cast<double>(p->pid)));
        out.set("instance_idx", JVal::make_num(static_cast<double>(p->instance_idx)));
        out.set("sock_path", JVal::make_str(p->ipc_sock_path));
        out.set("shm_name", JVal::make_str(p->shm_name));
        out.set("track_name", JVal::make_str(tn));
        out.set("track_group", JVal::make_str(p->track_group_name));
        out.set("project_name", JVal::make_str(p->project_name));
        out.set("has_transport_control", JVal::make_bool(p->host_transport_control != nullptr));
        out.set("session_uuid", JVal::make_str(p->session_uuid));
        out.set("session_path", JVal::make_str(p->saved_session_path));
        out.set("active_variation_id", JVal::make_str(active_vid));
        out.set("active_layer_id", JVal::make_str(active_lid));
        out.set("view_mode", JVal::make_str(vm));
        out.set("guide_synth_mode", JVal::make_str(gsm));
        out.set("guide_synth_timbre", JVal::make_str(gst));
        out.set("backing_loaded", JVal::make_bool(bg_loaded));
        out.set("backing_path", JVal::make_str(bp));
        out.set("dormant", JVal::make_bool(p->dormant_passthrough.load(std::memory_order_acquire)));
        if (p->shm) {
            out.set("playing", JVal::make_bool(p->shm->bw_playing.load(std::memory_order_acquire) != 0u));
            out.set("recording", JVal::make_bool(p->shm->bw_recording.load(std::memory_order_acquire) != 0u));
            out.set("looping", JVal::make_bool(p->shm->bw_looping.load(std::memory_order_acquire) != 0u));
            out.set("pre_roll", JVal::make_bool(p->shm->bw_pre_roll.load(std::memory_order_acquire) != 0u));
            out.set("bpm", JVal::make_num(p->shm->bw_bpm.load(std::memory_order_relaxed)));
            out.set("song_pos_beats", JVal::make_num(p->shm->bw_song_pos_beats.load(std::memory_order_relaxed)));
            out.set("loop_start_beats", JVal::make_num(p->shm->bw_loop_start_beats.load(std::memory_order_relaxed)));
            out.set("loop_end_beats", JVal::make_num(p->shm->bw_loop_end_beats.load(std::memory_order_relaxed)));
            out.set("sample_rate", JVal::make_num(p->shm->bw_sample_rate.load(std::memory_order_relaxed)));
            out.set("app_connected", JVal::make_bool(p->shm->app_connected.load(std::memory_order_acquire) != 0u));
            out.set("sing_guide_active", JVal::make_bool(p->shm->sing_guide_active.load(std::memory_order_acquire) != 0u));
            out.set("state_generation", JVal::make_num(static_cast<double>(p->shm->state_generation.load(std::memory_order_acquire))));
        }
        return j_stringify(out) + "\n";
    }

    if (cmd == "gui.open") {
        launch_or_focus_workbench(p);
        return "{\"ok\":true,\"opened\":true}\n";
    }

    if (cmd == "guide.get") {
        std::lock_guard<std::mutex> slk(p->state_mutex);
        JVal root = ensure_state_dom_locked(p);
        JVal out = JVal::make_obj();
        out.set("ok", JVal::make_bool(true));
        out.set("session_uuid", JVal::make_str(p->session_uuid));
        if (const JVal* vg = root.get("vocal_guide")) {
            out.set("vocal_guide", *vg);
        }
        return j_stringify(out) + "\n";
    }

    if (cmd == "state.get") {
        std::lock_guard<std::mutex> slk(p->state_mutex);
        JVal root = ensure_state_dom_locked(p);
        JVal out = JVal::make_obj();
        out.set("ok", JVal::make_bool(true));
        out.set("state", std::move(root));
        return j_stringify(out) + "\n";
    }

    if (cmd == "state.set") {
        const JVal* st = arg.get("state");
        if (!st || st->type != JVal::Object) {
            return "{\"ok\":false,\"error\":\"missing_state_object\"}\n";
        }
        std::lock_guard<std::mutex> slk(p->state_mutex);
        p->inline_state_json = j_stringify(*st);
        std::string u = st->str("session_uuid");
        if (!u.empty()) p->session_uuid = u;
        push_state_to_shm_locked(p, true);
        return "{\"ok\":true,\"generation\":" + std::to_string(p->last_seen_gen) + "}\n";
    }

    if (cmd == "guide.set") {
        const JVal* wrapper = nullptr;
        const JVal* vg = arg.get("vocal_guide");
        if (!vg) {
            if (const JVal* g = arg.get("guide"); g && g->type == JVal::Object) {
                if (const JVal* inner = g->get("vocal_guide"); inner && inner->type == JVal::Object) {
                    wrapper = g;
                    vg = inner;
                } else {
                    vg = g;
                }
            }
        } else if (const JVal* inner = vg->get("vocal_guide"); inner && inner->type == JVal::Object) {
            wrapper = vg;
            vg = inner;
        }
        if (!vg && arg.get("variations")) vg = &arg;
        if (!vg || vg->type != JVal::Object) {
            return "{\"ok\":false,\"error\":\"missing_vocal_guide\"}\n";
        }
        std::lock_guard<std::mutex> slk(p->state_mutex);
        JVal root = ensure_state_dom_locked(p);
        std::string prev_vg_json;
        if (const JVal* old_vg = root.get("vocal_guide")) {
            prev_vg_json = j_stringify(*old_vg);
        }
        JVal vg_copy = *vg;
        if (!vg_copy.get("active_redo_overlays")) {
            vg_copy.set("active_redo_overlays", JVal::make_arr());
        }
        const bool chart_changed = (j_stringify(vg_copy) != prev_vg_json);
        root.set("schema", JVal::make_str("nova.align.session.v3"));
        root.set("vocal_guide", vg_copy);
        if (chart_changed) {
            if (JVal* takes = root.get("takes"); takes && takes->type == JVal::Array) {
                for (auto& tk : takes->arr) {
                    if (tk.type == JVal::Object) {
                        tk.set("phrase_audits", JVal::make_arr());
                    }
                }
            }
        }
        // Inherit metadata from wrapper first, then let explicit top-level arg fields override
        auto inherit_meta = [&](const JVal* src) {
            if (!src || src->type != JVal::Object) return;
            if (const JVal* bpm_v = src->get("bpm"); bpm_v && bpm_v->type == JVal::Number && bpm_v->nval > 20.0) {
                root.set("bpm", *bpm_v);
            }
            if (const JVal* kv = src->get("key"); kv && kv->type == JVal::String && !kv->sval.empty()) {
                root.set("key", *kv);
            }
            for (const char* k : {"key_root_pc", "scale_kind", "vocal_profile", "chords_by_bar", "chords"}) {
                if (const JVal* fv = src->get(k)) {
                    root.set(k, *fv);
                }
            }
            // Protect existing backing bed: never blank backing_path when incoming string is empty
            if (const JVal* bp = src->get("backing_path"); bp && bp->type == JVal::String && !bp->sval.empty()) {
                root.set("backing_path", *bp);
                if (const JVal* bsb = src->get("backing_start_beat")) root.set("backing_start_beat", *bsb);
                if (const JVal* bgd = src->get("backing_gain_db")) root.set("backing_gain_db", *bgd);
            }
        };
        if (wrapper) inherit_meta(wrapper);
        inherit_meta(&arg);
        if (const JVal* tn_v = arg.get("track_name"); tn_v && tn_v->type == JVal::String && !tn_v->sval.empty()) {
            p->track_name = tn_v->sval;
            if (p->shm) copy_cstr(p->shm->track_name, sizeof(p->shm->track_name), p->track_name.c_str(), p->track_name.size());
            if (p->legacy_shm) copy_cstr(p->legacy_shm->track_name, sizeof(p->legacy_shm->track_name), p->track_name.c_str(), p->track_name.size());
        }
        p->inline_state_json = j_stringify(root);
        push_state_to_shm_locked(p, true);
        return "{\"ok\":true,\"generation\":" + std::to_string(p->last_seen_gen) + "}\n";
    }

    if (cmd == "guide.upsert_variation") {
        const JVal* var_in = arg.get("variation");
        if (!var_in && arg.get("id")) var_in = &arg;
        if (!var_in || var_in->type != JVal::Object || var_in->str("id").empty()) {
            return "{\"ok\":false,\"error\":\"missing_variation_with_id\"}\n";
        }
        std::string vid = var_in->str("id");
        std::lock_guard<std::mutex> slk(p->state_mutex);
        JVal root = ensure_state_dom_locked(p);
        JVal* vg = root.get("vocal_guide");
        JVal* vars = vg ? vg->get("variations") : nullptr;
        if (!vars || vars->type != JVal::Array) {
            vg->set("variations", JVal::make_arr());
            vars = vg->get("variations");
        }
        bool updated = false;
        for (auto& existing : vars->arr) {
            if (existing.type == JVal::Object && existing.str("id") == vid) {
                existing = *var_in;
                updated = true;
                break;
            }
        }
        if (!updated) vars->arr.push_back(*var_in);
        if (vg->str("active_variation_id").empty()) {
            vg->set("active_variation_id", JVal::make_str(vid));
        }
        p->inline_state_json = j_stringify(root);
        push_state_to_shm_locked(p, true);
        return "{\"ok\":true,\"variation_id\":\"" + j_esc(vid) + "\",\"updated\":" + (updated ? "true" : "false") + "}\n";
    }

    if (cmd == "guide.upsert_layer") {
        const JVal* layer_in = arg.get("layer");
        if (!layer_in && arg.get("id")) layer_in = &arg;
        if (!layer_in || layer_in->type != JVal::Object || layer_in->str("id").empty()) {
            return "{\"ok\":false,\"error\":\"missing_layer_with_id\"}\n";
        }
        std::string lid = layer_in->str("id");
        std::string vid = arg.str("variation_id");
        std::lock_guard<std::mutex> slk(p->state_mutex);
        JVal root = ensure_state_dom_locked(p);
        JVal* vg = root.get("vocal_guide");
        if (vid.empty()) vid = vg->str("active_variation_id");
        JVal* vars = vg->get("variations");
        if (!vars || vars->type != JVal::Array || vars->arr.empty()) {
            return "{\"ok\":false,\"error\":\"no_variation_found\"}\n";
        }
        JVal* target_var = nullptr;
        for (auto& v : vars->arr) {
            if (v.type == JVal::Object && (vid.empty() || v.str("id") == vid)) {
                target_var = &v;
                break;
            }
        }
        if (!target_var) target_var = &vars->arr[0];
        JVal* layers = target_var->get("layers");
        if (!layers || layers->type != JVal::Array) {
            target_var->set("layers", JVal::make_arr());
            layers = target_var->get("layers");
        }
        bool updated = false;
        for (auto& l : layers->arr) {
            if (l.type == JVal::Object && l.str("id") == lid) {
                l = *layer_in;
                updated = true;
                break;
            }
        }
        if (!updated) layers->arr.push_back(*layer_in);
        p->inline_state_json = j_stringify(root);
        push_state_to_shm_locked(p, true);
        return "{\"ok\":true,\"layer_id\":\"" + j_esc(lid) + "\",\"updated\":" + (updated ? "true" : "false") + "}\n";
    }

    if (cmd == "guide.patch_phrase") {
        const JVal* patch_obj = arg.get("phrase");
        const JVal& src = (patch_obj && patch_obj->type == JVal::Object) ? *patch_obj : arg;
        std::string pid = arg.str("phrase_id");
        if (pid.empty()) pid = src.str("id");
        if (pid.empty()) {
            return "{\"ok\":false,\"error\":\"missing_phrase_id\"}\n";
        }
        std::string vid = arg.str("variation_id");
        std::string lid = arg.str("layer_id");
        std::lock_guard<std::mutex> slk(p->state_mutex);
        JVal root = ensure_state_dom_locked(p);
        JVal* vg = root.get("vocal_guide");
        if (vid.empty()) vid = vg->str("active_variation_id");
        if (lid.empty()) lid = vg->str("active_layer_id");
        JVal* vars = vg->get("variations");
        if (!vars || vars->type != JVal::Array) {
            return "{\"ok\":false,\"error\":\"no_variations\"}\n";
        }
        bool patched = false;
        for (auto& v : vars->arr) {
            if (v.type != JVal::Object) continue;
            if (!vid.empty() && v.str("id") != vid) continue;
            JVal* layers = v.get("layers");
            if (!layers || layers->type != JVal::Array) continue;
            for (auto& l : layers->arr) {
                if (l.type != JVal::Object) continue;
                if (!lid.empty() && l.str("id") != lid) continue;
                JVal* phrases = l.get("phrases");
                if (!phrases || phrases->type != JVal::Array) continue;
                for (auto& ph : phrases->arr) {
                    if (ph.type == JVal::Object && ph.str("id") == pid) {
                        static const char* FIELDS[] = {
                            "section", "bar", "bars", "entry_class", "contour",
                            "lyric_display", "mic_coaching", "syllables",
                            "bounce_kind", "parent_phrase_id", "role_badge", "adlib_kind"
                        };
                        for (const char* f : FIELDS) {
                            if (const JVal* fv = src.get(f)) ph.set(f, *fv);
                        }
                        patched = true;
                        break;
                    }
                }
                if (patched) break;
            }
            if (patched) break;
        }
        if (!patched) {
            return "{\"ok\":false,\"error\":\"phrase_not_found\"}\n";
        }
        p->inline_state_json = j_stringify(root);
        push_state_to_shm_locked(p, true);
        return "{\"ok\":true,\"phrase_id\":\"" + j_esc(pid) + "\",\"patched\":true}\n";
    }

    if (cmd == "audit.get") {
        std::lock_guard<std::mutex> slk(p->state_mutex);
        JVal root = ensure_state_dom_locked(p);
        JVal out = JVal::make_obj();
        out.set("ok", JVal::make_bool(true));
        if (const JVal* vg = root.get("vocal_guide")) {
            if (const JVal* ov = vg->get("active_redo_overlays")) {
                out.set("overlays", *ov);
            } else {
                out.set("overlays", JVal::make_arr());
            }
        } else {
            out.set("overlays", JVal::make_arr());
        }
        return j_stringify(out) + "\n";
    }

    if (cmd == "audit.set") {
        const JVal* ovs = arg.get("overlays");
        if (!ovs) ovs = arg.get("phrase_audits");
        if (!ovs || ovs->type != JVal::Array) {
            return "{\"ok\":false,\"error\":\"missing_overlays_array\"}\n";
        }
        int target_tid = static_cast<int>(arg.num("take_id", -1.0));
        std::lock_guard<std::mutex> slk(p->state_mutex);
        JVal root = ensure_state_dom_locked(p);
        JVal* vg = root.get("vocal_guide");
        if (vg && vg->type == JVal::Object) {
            vg->set("active_redo_overlays", *ovs);
        }
        if (JVal* takes = root.get("takes"); takes && takes->type == JVal::Array && !takes->arr.empty()) {
            JVal* dst_tk = nullptr;
            if (target_tid >= 0) {
                for (auto& tk : takes->arr) {
                    if (tk.type == JVal::Object && static_cast<int>(tk.num("id", -1.0)) == target_tid) {
                        dst_tk = &tk;
                        break;
                    }
                }
            }
            if (!dst_tk) dst_tk = &takes->arr.back();
            if (dst_tk && dst_tk->type == JVal::Object) {
                dst_tk->set("phrase_audits", *ovs);
            }
        }
        p->inline_state_json = j_stringify(root);
        push_state_to_shm_locked(p, true);
        return "{\"ok\":true,\"overlays_count\":" + std::to_string(ovs->arr.size()) +
               ",\"generation\":" + std::to_string(p->last_seen_gen) + "}\n";
    }

    if (cmd == "guide.select") {
        std::lock_guard<std::mutex> slk(p->state_mutex);
        JVal root = ensure_state_dom_locked(p);
        JVal* vg = root.get("vocal_guide");
        std::string vid = arg.str("variation_id");
        std::string lid = arg.str("layer_id");
        std::string vm = arg.str("view_mode");
        if (vm.empty()) vm = arg.str("active_view");
        std::string gsm = arg.str("guide_synth_mode");
        std::string gst = arg.str("guide_synth_timbre");
        if (!vid.empty()) vg->set("active_variation_id", JVal::make_str(vid));
        if (!lid.empty()) vg->set("active_layer_id", JVal::make_str(lid));
        if (!gsm.empty()) {
            vg->set("guide_synth_mode", JVal::make_str(gsm));
            vg->set("hear_lead_on_harmony", JVal::make_bool(gsm != "off"));
        }
        if (const JVal* hl = arg.get("hear_lead"); hl && hl->type == JVal::Bool) {
            vg->set("hear_lead_on_harmony", JVal::make_bool(hl->bval));
            if (!hl->bval) {
                vg->set("guide_synth_mode", JVal::make_str("off"));
            } else if (vg->str("guide_synth_mode") == "off") {
                vg->set("guide_synth_mode", JVal::make_str("auto_duck"));
            }
        }
        if (!gst.empty() &&
            (gst == "warm_hybrid" || gst == "formant_warm" || gst == "formant_bright" ||
             gst == "soft_bell" || gst == "sung_vocal")) {
            vg->set("guide_synth_timbre", JVal::make_str(gst));
        }
        if (const JVal* hpm = arg.get("harmony_preview_mode"); hpm && hpm->type == JVal::String && !hpm->sval.empty()) {
            vg->set("harmony_preview_mode", *hpm);
        }
        if (const JVal* cte = arg.get("cue_tone_enabled"); cte && cte->type == JVal::Bool) {
            vg->set("cue_tone_enabled", *cte);
        }
        if (const JVal* ctm = arg.get("cue_tone_mode"); ctm && ctm->type == JVal::String && !ctm->sval.empty()) {
            vg->set("cue_tone_mode", *ctm);
        }
        if (const JVal* lrg = arg.get("lead_ref_gain_db"); lrg && lrg->type == JVal::Number) {
            vg->set("lead_ref_gain_db", *lrg);
        }
        if (const JVal* glv = arg.get("show_ghost_lead_visual"); glv && glv->type == JVal::Bool) {
            vg->set("show_ghost_lead_visual", *glv);
        }
        if (!vm.empty()) {
            root.set("active_view", JVal::make_str(vm));
            uint32_t sga_v = (vm == "sing_guide") ? 1u : 0u;
            if (p->shm) p->shm->sing_guide_active.store(sga_v, std::memory_order_release);
            if (p->legacy_shm) p->legacy_shm->sing_guide_active.store(sga_v, std::memory_order_release);
        }
        if (const JVal* sga = arg.get("sing_guide_active"); sga && sga->type == JVal::Bool) {
            uint32_t sga_v = sga->bval ? 1u : 0u;
            if (p->shm) p->shm->sing_guide_active.store(sga_v, std::memory_order_release);
            if (p->legacy_shm) p->legacy_shm->sing_guide_active.store(sga_v, std::memory_order_release);
        }
        p->inline_state_json = j_stringify(root);
        push_state_to_shm_locked(p, true);
        return "{\"ok\":true,\"variation_id\":\"" + j_esc(vg->str("active_variation_id")) +
               "\",\"layer_id\":\"" + j_esc(vg->str("active_layer_id")) + "\"}\n";
    }

    if (cmd == "transport.start" || cmd == "transport.stop" ||
        cmd == "transport.toggle" || cmd == "transport.toggle_play" ||
        cmd == "transport.record") {
        if (!p->host_transport_control) {
            return "{\"ok\":false,\"error\":\"transport_control_unavailable\"}\n";
        }
        uint32_t tc = TR_CMD_NONE;
        if (cmd == "transport.start") tc = TR_CMD_START;
        else if (cmd == "transport.stop") tc = TR_CMD_STOP;
        else if (cmd == "transport.toggle" || cmd == "transport.toggle_play") tc = TR_CMD_TOGGLE_PLAY;
        else if (cmd == "transport.record") {
            if (const JVal* rv = arg.get("recording"); rv && rv->type == JVal::Bool) {
                tc = rv->bval ? TR_CMD_RECORD_ON : TR_CMD_RECORD_OFF;
            } else if (const JVal* ev = arg.get("enabled"); ev && ev->type == JVal::Bool) {
                tc = ev->bval ? TR_CMD_RECORD_ON : TR_CMD_RECORD_OFF;
            } else {
                tc = TR_CMD_TOGGLE_RECORD;
            }
        }
        p->pending_transport_cmd.store(tc, std::memory_order_release);
        if (p->host && p->host->request_callback) {
            p->host->request_callback(p->host);
        }
        return "{\"ok\":true,\"queued\":true,\"cmd\":\"" + j_esc(cmd) + "\"}\n";
    }

    return "{\"ok\":false,\"error\":\"unknown_cmd\"}\n";
}

void ipc_thread_loop(NovaAlignClap* p) {
    while (p->ipc_running.load(std::memory_order_acquire)) {
        if (p->ipc_fd < 0) break;
        pollfd pfd{};
        pfd.fd = p->ipc_fd;
        pfd.events = POLLIN;
        int rc = poll(&pfd, 1, 50);

        // Poll app_state_dirty every 50ms & mirror cleanly across SHMs without bouncing clap_state_dirty!
        if (!p->dormant_passthrough.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> slk(p->state_mutex);
            pull_state_from_shm_locked(p);
        }

        // Keep Bitwig's floating window toggle button synchronized if the user closes
        // nova-align-app directly (via OS window close / Super+W) instead of Bitwig's button.
        if (p->gui_visible.load(std::memory_order_acquire) &&
            !p->dormant_passthrough.load(std::memory_order_acquire)) {
            const bool alive = is_shm_app_alive(p->shm) || is_shm_app_alive(p->legacy_shm);
            if (alive) {
                p->app_seen_connected.store(true, std::memory_order_release);
            } else if (p->app_seen_connected.exchange(false, std::memory_order_acq_rel)) {
                p->gui_visible.store(false, std::memory_order_release);
                g_last_launch_ns.store(0u, std::memory_order_release);
                if (p->host && p->host->request_callback && p->host_gui && p->host_gui->closed) {
                    p->pending_gui_closed_notify.store(true, std::memory_order_release);
                    p->host->request_callback(p->host);
                }
            }
        }

        if (rc <= 0 || !(pfd.revents & POLLIN)) continue;

        int cfd = ::accept4(p->ipc_fd, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
        if (cfd < 0) continue;

        struct timeval tv{};
        tv.tv_sec = 2;
        tv.tv_usec = 0;
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        std::string buf;
        char chunk[4096];
        const auto deadline_r = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
        while (buf.size() < NAV3_MAX_JSON_BYTES) {
            ssize_t n = recv(cfd, chunk, sizeof(chunk), 0);
            if (n > 0) {
                buf.append(chunk, static_cast<size_t>(n));
                if (buf.find('\n') != std::string::npos) break;
                continue;
            }
            if (n == 0) break;
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                auto now = std::chrono::steady_clock::now();
                if (now >= deadline_r) break;
                int wait_ms = static_cast<int>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(deadline_r - now).count());
                if (wait_ms <= 0) break;
                pollfd rpfd{};
                rpfd.fd = cfd;
                rpfd.events = POLLIN;
                if (poll(&rpfd, 1, wait_ms) <= 0) break;
                continue;
            }
            break;
        }
        if (!buf.empty()) {
            size_t nl = buf.find('\n');
            std::string line = (nl != std::string::npos) ? buf.substr(0, nl) : buf;
            std::string reply = handle_ipc_request(p, line);
            size_t sent = 0;
            const auto deadline_w = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
            while (sent < reply.size()) {
                ssize_t w = send(cfd, reply.data() + sent, reply.size() - sent, MSG_NOSIGNAL);
                if (w > 0) {
                    sent += static_cast<size_t>(w);
                    continue;
                }
                if (w < 0 && errno == EINTR) continue;
                if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                    auto now = std::chrono::steady_clock::now();
                    if (now >= deadline_w) break;
                    int wait_ms = static_cast<int>(
                        std::chrono::duration_cast<std::chrono::milliseconds>(deadline_w - now).count());
                    if (wait_ms <= 0) break;
                    pollfd wpfd{};
                    wpfd.fd = cfd;
                    wpfd.events = POLLOUT;
                    if (poll(&wpfd, 1, wait_ms) <= 0) break;
                    continue;
                }
                break;
            }
        }
        close(cfd);
    }
}

void start_ipc_server(NovaAlignClap* p) {
    if (!p || p->ipc_fd >= 0) return;
    p->ipc_sock_path = make_clap_ipc_sock_path(p->pid, p->instance_idx);
    unlink(p->ipc_sock_path.c_str());

    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (fd < 0) return;
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    copy_cstr(addr.sun_path, sizeof(addr.sun_path), p->ipc_sock_path.c_str(), p->ipc_sock_path.size());
    if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(fd, 8) != 0) {
        close(fd);
        return;
    }
    p->ipc_fd = fd;
    p->ipc_running.store(true, std::memory_order_release);
    p->ipc_thread = std::thread(ipc_thread_loop, p);
}

void stop_ipc_server(NovaAlignClap* p) {
    if (!p) return;
    p->ipc_running.store(false, std::memory_order_release);
    if (p->ipc_thread.joinable()) p->ipc_thread.join();
    if (p->ipc_fd >= 0) {
        close(p->ipc_fd);
        p->ipc_fd = -1;
    }
    if (!p->ipc_sock_path.empty()) {
        unlink(p->ipc_sock_path.c_str());
    }
}

// ---------------------------------------------------------------------------
// Stream helpers for CLAP state
// ---------------------------------------------------------------------------
bool write_all(const clap_ostream_t* s, const void* buf, uint64_t len) {
    const auto* ptr = static_cast<const uint8_t*>(buf);
    uint64_t off = 0;
    while (off < len) {
        int64_t w = s->write(s, ptr + off, len - off);
        if (w <= 0) return false;
        off += static_cast<uint64_t>(w);
    }
    return true;
}

bool read_all(const clap_istream_t* s, void* buf, uint64_t len) {
    auto* ptr = static_cast<uint8_t*>(buf);
    uint64_t off = 0;
    while (off < len) {
        int64_t r = s->read(s, ptr + off, len - off);
        if (r <= 0) return false;
        off += static_cast<uint64_t>(r);
    }
    return true;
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

// --- State Extension ('NAV3' zlib-compressed inline v3 JSON + legacy path fallback!) ---
bool st_save(const clap_plugin_t* plugin, const clap_ostream_t* stream) {
    auto* p = static_cast<NovaAlignClap*>(plugin->plugin_data);
    if (!p || !stream) return false;

    std::string path_str;
    std::string json_str;
    {
        std::lock_guard<std::mutex> slk(p->state_mutex);
        pull_state_from_shm_locked(p);
        path_str = p->saved_session_path;
        if (p->inline_state_json.empty()) {
            JVal def = make_default_v3_state(p->session_uuid);
            p->inline_state_json = j_stringify(def);
        }
        json_str = p->inline_state_json;
    }

    if (json_str.size() > NAV3_MAX_JSON_BYTES) {
        json_str.clear(); // Fallback cleanly to path-only if extreme state exceeds 1 MB cap
    }

    std::vector<uint8_t> comp;
    uint32_t raw_len = static_cast<uint32_t>(json_str.size());
    uint32_t comp_len = 0;
    if (raw_len > 0) {
        uLongf dest_len = compressBound(raw_len);
        comp.resize(dest_len);
        if (compress2(comp.data(), &dest_len,
                      reinterpret_cast<const Bytef*>(json_str.data()), raw_len,
                      Z_DEFAULT_COMPRESSION) == Z_OK) {
            comp.resize(dest_len);
            comp_len = static_cast<uint32_t>(dest_len);
        } else {
            comp.clear();
            raw_len = 0;
            comp_len = 0;
        }
    }

    const char magic[4] = {'N', 'A', 'V', '3'};
    const uint32_t version = 3u;
    const uint32_t path_len = static_cast<uint32_t>(std::min<size_t>(path_str.size(), sizeof(p->saved_session_path) - 1));

    if (!write_all(stream, magic, 4)) return false;
    if (!write_all(stream, &version, sizeof(version))) return false;
    if (!write_all(stream, &path_len, sizeof(path_len))) return false;
    if (path_len > 0 && !write_all(stream, path_str.data(), path_len)) return false;
    if (!write_all(stream, &raw_len, sizeof(raw_len))) return false;
    if (!write_all(stream, &comp_len, sizeof(comp_len))) return false;
    if (comp_len > 0 && !write_all(stream, comp.data(), comp_len)) return false;
    return true;
}

bool st_load(const clap_plugin_t* plugin, const clap_istream_t* stream) {
    auto* p = static_cast<NovaAlignClap*>(plugin->plugin_data);
    if (!p || !stream) return false;

    uint8_t head[4]{};
    if (!read_all(stream, head, 4)) return false;

    if (std::memcmp(head, "NAV3", 4) == 0) {
        uint32_t version = 0, path_len = 0, raw_len = 0, comp_len = 0;
        if (!read_all(stream, &version, sizeof(version))) return false;
        if (!read_all(stream, &path_len, sizeof(path_len))) return false;

        std::string path_str;
        if (path_len > 0) {
            if (path_len > 4096u) return false;
            path_str.resize(path_len);
            if (!read_all(stream, path_str.data(), path_len)) return false;
        }

        if (!read_all(stream, &raw_len, sizeof(raw_len))) return false;
        if (!read_all(stream, &comp_len, sizeof(comp_len))) return false;
        if (raw_len > NAV3_MAX_JSON_BYTES || comp_len > NAV3_MAX_JSON_BYTES) return false;

        std::string loaded_json;
        if (comp_len > 0 && raw_len > 0) {
            std::vector<uint8_t> comp(comp_len);
            if (!read_all(stream, comp.data(), comp_len)) return false;
            loaded_json.resize(raw_len);
            uLongf out_len = raw_len;
            if (uncompress(reinterpret_cast<Bytef*>(loaded_json.data()), &out_len,
                           comp.data(), comp_len) != Z_OK) {
                return false;
            }
            loaded_json.resize(out_len);
        }

        // Extract session_uuid to check Dormant Passthrough clone guard!
        std::string loaded_uuid;
        if (!loaded_json.empty()) {
            JVal dom;
            JParser parser{loaded_json, 0};
            if (parser.parse_val(dom) && dom.type == JVal::Object) {
                loaded_uuid = dom.str("session_uuid");
            }
        }

        if (!loaded_uuid.empty() && is_uuid_owned_by_other_live_instance(p, loaded_uuid)) {
            // Dormant Passthrough clone guard: Bitwig duplicated Live Vocals (cloning Slot 0 NOVAAlign.clap)!
            // Do NOT hijack SHM or overwrite active session state — stay pure dry passthrough until deleted!
            p->dormant_passthrough.store(true, std::memory_order_release);
            close_shm(p);
            std::lock_guard<std::mutex> slk(p->state_mutex);
            copy_cstr(p->saved_session_path, sizeof(p->saved_session_path), path_str.c_str(), path_str.size());
            p->session_uuid = loaded_uuid;
            p->inline_state_json = std::move(loaded_json);
            return true;
        }

        {
            std::lock_guard<std::mutex> slk(p->state_mutex);
            copy_cstr(p->saved_session_path, sizeof(p->saved_session_path), path_str.c_str(), path_str.size());
            if (!loaded_uuid.empty()) p->session_uuid = loaded_uuid;
            if (!loaded_json.empty()) p->inline_state_json = std::move(loaded_json);
            push_state_to_shm_locked(p, true);
        }
        return true;
    }

    // Legacy v1/v2 path-only fallback: first 4 bytes are uint32_t path length!
    uint32_t len = 0;
    std::memcpy(&len, head, sizeof(len));
    if (len > 4096u) return false;
    uint32_t to_read = (len >= sizeof(p->saved_session_path)) ? (sizeof(p->saved_session_path) - 1) : len;
    {
        std::lock_guard<std::mutex> slk(p->state_mutex);
        std::memset(p->saved_session_path, 0, sizeof(p->saved_session_path));
        if (to_read > 0 && !read_all(stream, p->saved_session_path, to_read)) return false;
        if (len > to_read) {
            std::vector<uint8_t> skip(len - to_read);
            if (!read_all(stream, skip.data(), skip.size())) return false;
        }
        p->saved_session_path[to_read] = '\0';
        if (!p->dormant_passthrough.load(std::memory_order_acquire)) {
            if (p->shm) {
                copy_cstr(p->shm->session_path, sizeof(p->shm->session_path),
                          p->saved_session_path, sizeof(p->saved_session_path));
            }
            if (p->legacy_shm) {
                copy_cstr(p->legacy_shm->session_path, sizeof(p->legacy_shm->session_path),
                          p->saved_session_path, sizeof(p->saved_session_path));
            }
        }
    }
    return true;
}
static const clap_plugin_state_t g_ext_state = {st_save, st_load};

// --- Floating GUI Extension (clicks in Bitwig launch/focus native GPU workbench!) ---
bool gui_is_api_supported(const clap_plugin_t*, const char* api, bool is_floating) {
    if (!is_floating) return false;
    if (!api || api[0] == '\0') return true;
    return std::strcmp(api, "x11") == 0 || std::strcmp(api, "wayland") == 0;
}
bool gui_get_preferred_api(const clap_plugin_t*, const char** api, bool* is_floating) {
    if (!api || !is_floating) return false;
    *api = "x11";
    *is_floating = true;
    return true;
}
bool gui_create(const clap_plugin_t* plugin, const char* api, bool is_floating) {
    auto* p = plugin ? static_cast<NovaAlignClap*>(plugin->plugin_data) : nullptr;
    if (!p || !gui_is_api_supported(plugin, api, is_floating)) return false;
    p->gui_created = true;
    return true;
}
void gui_destroy(const clap_plugin_t* plugin) {
    if (auto* p = plugin ? static_cast<NovaAlignClap*>(plugin->plugin_data) : nullptr) {
        p->gui_created = false;
        close_workbench_if_open(p);
    }
}
bool gui_set_scale(const clap_plugin_t*, double) { return true; }
bool gui_get_size(const clap_plugin_t*, uint32_t* w, uint32_t* h) { *w = 1440; *h = 860; return true; }
bool gui_can_resize(const clap_plugin_t*) { return true; }
bool gui_get_resize_hints(const clap_plugin_t*, clap_gui_resize_hints_t* hints) {
    if (!hints) return false;
    hints->can_resize_horizontally = true;
    hints->can_resize_vertically = true;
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
void refresh_host_track_info(NovaAlignClap* p);

bool gui_show(const clap_plugin_t* plugin) {
    auto* p = plugin ? static_cast<NovaAlignClap*>(plugin->plugin_data) : nullptr;
    if (!p) return false;
    refresh_host_track_info(p);
    launch_or_focus_workbench(p);
    return true;
}
bool gui_hide(const clap_plugin_t* plugin) {
    if (auto* p = plugin ? static_cast<NovaAlignClap*>(plugin->plugin_data) : nullptr) {
        close_workbench_if_open(p);
    }
    return true;
}
static const clap_plugin_gui_t g_ext_gui = {
    gui_is_api_supported, gui_get_preferred_api, gui_create, gui_destroy,
    gui_set_scale, gui_get_size, gui_can_resize, gui_get_resize_hints,
    gui_adjust_size, gui_set_size, gui_set_parent, gui_set_transient,
    gui_suggest_title, gui_show, gui_hide
};

void refresh_host_track_info(NovaAlignClap* p) {
    if (!p || !p->host || !p->host_track_info || !p->host_track_info->get) return;
    clap_track_info_t info{};
    if (!p->host_track_info->get(p->host, &info)) return;
    if ((info.flags & CLAP_TRACK_INFO_HAS_TRACK_NAME) != 0u && info.name[0] != '\0') {
        std::lock_guard<std::mutex> slk(p->state_mutex);
        p->track_name = info.name;
        if (p->shm) copy_cstr(p->shm->track_name, sizeof(p->shm->track_name), info.name, sizeof(info.name));
        if (p->legacy_shm) copy_cstr(p->legacy_shm->track_name, sizeof(p->legacy_shm->track_name), info.name, sizeof(info.name));
    }
}

void ti_changed(const clap_plugin_t* plugin) {
    auto* p = plugin ? static_cast<NovaAlignClap*>(plugin->plugin_data) : nullptr;
    refresh_host_track_info(p);
}

static const clap_plugin_track_info_t g_ext_track_info = { ti_changed };

// --- Zero-Allocation Parameter Handling (`clap.params`) ---
void apply_param_value_rt(NovaAlignClap* p, clap_id param_id, double value) {
    if (!p || !std::isfinite(value)) return;
    const bool active_shm = !p->dormant_passthrough.load(std::memory_order_acquire);
    switch (param_id) {
        case PARAM_BYPASS: {
            const uint32_t v = (value >= 0.5) ? 1u : 0u;
            p->param_bypass.store(v, std::memory_order_release);
            if (active_shm) {
                if (p->shm) p->shm->bypass_raw.store(v, std::memory_order_release);
                if (p->legacy_shm) p->legacy_shm->bypass_raw.store(v, std::memory_order_release);
            }
            break;
        }
        case PARAM_SING_GUIDE: {
            const uint32_t v = (value >= 0.5) ? 1u : 0u;
            p->param_sing_guide.store(v, std::memory_order_release);
            if (active_shm) {
                if (p->shm) p->shm->sing_guide_active.store(v, std::memory_order_release);
                if (p->legacy_shm) p->legacy_shm->sing_guide_active.store(v, std::memory_order_release);
            }
            break;
        }
        case PARAM_GUIDE_GAIN_DB: {
            const double clamped = std::clamp(value, -24.0, 12.0);
            p->param_guide_gain_db.store(clamped, std::memory_order_release);
            break;
        }
        default:
            break;
    }
}

void apply_input_events_rt(NovaAlignClap* p, const clap_input_events_t* in) {
    if (!p || !in || !in->size || !in->get) return;
    const uint32_t count = in->size(in);
    for (uint32_t i = 0; i < count; ++i) {
        const clap_event_header_t* hdr = in->get(in, i);
        if (!hdr) continue;
        if (hdr->space_id == CLAP_CORE_EVENT_SPACE_ID_VAL &&
            hdr->type == CLAP_EVENT_PARAM_VALUE_VAL &&
            hdr->size >= sizeof(clap_event_param_value_t)) {
            const auto* ev = reinterpret_cast<const clap_event_param_value_t*>(hdr);
            apply_param_value_rt(p, ev->param_id, ev->value);
        }
    }
}

uint32_t params_count(const clap_plugin_t*) { return PARAM_COUNT; }

bool params_get_info(const clap_plugin_t*, uint32_t param_index, clap_param_info_t* info) {
    if (!info || param_index >= PARAM_COUNT) return false;
    std::memset(info, 0, sizeof(*info));
    copy_cstr(info->module, sizeof(info->module), "NOVA Align", 10);
    switch (param_index) {
        case PARAM_BYPASS:
            info->id = PARAM_BYPASS;
            info->flags = CLAP_PARAM_IS_STEPPED | CLAP_PARAM_IS_BYPASS | CLAP_PARAM_IS_AUTOMATABLE;
            copy_cstr(info->name, sizeof(info->name), "Bypass / Raw", 12);
            info->min_value = 0.0;
            info->max_value = 1.0;
            info->default_value = 0.0;
            return true;
        case PARAM_SING_GUIDE:
            info->id = PARAM_SING_GUIDE;
            info->flags = CLAP_PARAM_IS_STEPPED | CLAP_PARAM_IS_AUTOMATABLE;
            copy_cstr(info->name, sizeof(info->name), "SingGuide Active", 16);
            info->min_value = 0.0;
            info->max_value = 1.0;
            info->default_value = 0.0;
            return true;
        case PARAM_GUIDE_GAIN_DB:
            info->id = PARAM_GUIDE_GAIN_DB;
            info->flags = CLAP_PARAM_IS_AUTOMATABLE;
            copy_cstr(info->name, sizeof(info->name), "Guide Gain", 10);
            info->min_value = -24.0;
            info->max_value = 12.0;
            info->default_value = -6.0;
            return true;
        default:
            return false;
    }
}

bool params_get_value(const clap_plugin_t* plugin, clap_id param_id, double* out_value) {
    auto* p = plugin ? static_cast<NovaAlignClap*>(plugin->plugin_data) : nullptr;
    if (!p || !out_value) return false;
    const bool active_shm = !p->dormant_passthrough.load(std::memory_order_acquire) && p->shm != nullptr;
    switch (param_id) {
        case PARAM_BYPASS:
            *out_value = active_shm
                ? (p->shm->bypass_raw.load(std::memory_order_acquire) != 0u ? 1.0 : 0.0)
                : (p->param_bypass.load(std::memory_order_acquire) != 0u ? 1.0 : 0.0);
            return true;
        case PARAM_SING_GUIDE:
            *out_value = active_shm
                ? (p->shm->sing_guide_active.load(std::memory_order_acquire) != 0u ? 1.0 : 0.0)
                : (p->param_sing_guide.load(std::memory_order_acquire) != 0u ? 1.0 : 0.0);
            return true;
        case PARAM_GUIDE_GAIN_DB:
            *out_value = p->param_guide_gain_db.load(std::memory_order_acquire);
            return true;
        default:
            return false;
    }
}

bool params_value_to_text(const clap_plugin_t*, clap_id param_id, double value,
                          char* out_buffer, uint32_t out_buffer_capacity) {
    if (!out_buffer || out_buffer_capacity == 0u || !std::isfinite(value)) return false;
    switch (param_id) {
        case PARAM_BYPASS:
        case PARAM_SING_GUIDE:
            std::snprintf(out_buffer, out_buffer_capacity, "%s", value >= 0.5 ? "On" : "Off");
            return true;
        case PARAM_GUIDE_GAIN_DB:
            std::snprintf(out_buffer, out_buffer_capacity, "%.1f dB", std::clamp(value, -24.0, 12.0));
            return true;
        default:
            return false;
    }
}

bool params_text_to_value(const clap_plugin_t*, clap_id param_id,
                          const char* param_value_text, double* out_value) {
    if (!param_value_text || !out_value) return false;
    const char* s = param_value_text;
    while (*s && std::isspace(static_cast<unsigned char>(*s))) ++s;
    if (*s == '\0') return false;

    if (param_id == PARAM_BYPASS || param_id == PARAM_SING_GUIDE) {
        char low[32]{};
        size_t n = 0;
        while (s[n] && !std::isspace(static_cast<unsigned char>(s[n])) && n < sizeof(low) - 1) {
            low[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[n])));
            ++n;
        }
        low[n] = '\0';
        if (std::strcmp(low, "on") == 0 || std::strcmp(low, "1") == 0 ||
            std::strcmp(low, "true") == 0 || std::strcmp(low, "yes") == 0 ||
            std::strcmp(low, "bypass") == 0) {
            *out_value = 1.0;
            return true;
        }
        if (std::strcmp(low, "off") == 0 || std::strcmp(low, "0") == 0 ||
            std::strcmp(low, "false") == 0 || std::strcmp(low, "no") == 0 ||
            std::strcmp(low, "active") == 0) {
            *out_value = 0.0;
            return true;
        }
        return false;
    }
    if (param_id == PARAM_GUIDE_GAIN_DB) {
        char* endp = nullptr;
        double v = std::strtod(s, &endp);
        if (endp == s || !std::isfinite(v)) return false;
        while (*endp && std::isspace(static_cast<unsigned char>(*endp))) ++endp;
        if (*endp != '\0') {
            char suf[8]{};
            size_t k = 0;
            while (endp[k] && !std::isspace(static_cast<unsigned char>(endp[k])) && k < sizeof(suf) - 1) {
                suf[k] = static_cast<char>(std::tolower(static_cast<unsigned char>(endp[k])));
                ++k;
            }
            suf[k] = '\0';
            if (std::strcmp(suf, "db") != 0) return false;
        }
        *out_value = std::clamp(v, -24.0, 12.0);
        return true;
    }
    return false;
}

void params_flush(const clap_plugin_t* plugin, const clap_input_events_t* in, const clap_output_events_t*) {
    auto* p = plugin ? static_cast<NovaAlignClap*>(plugin->plugin_data) : nullptr;
    apply_input_events_rt(p, in);
}

static const clap_plugin_params_t g_ext_params = {
    params_count, params_get_info, params_get_value,
    params_value_to_text, params_text_to_value, params_flush
};

// --- Remote Controls Extension (`clap.remote-controls/2`) ---
uint32_t rc_count(const clap_plugin_t*) { return 1u; }
bool rc_get(const clap_plugin_t*, uint32_t page_index, clap_remote_controls_page_t* page) {
    if (!page || page_index != 0u) return false;
    std::memset(page, 0, sizeof(*page));
    copy_cstr(page->section_name, sizeof(page->section_name), "Main", 4);
    page->page_id = 0u;
    copy_cstr(page->page_name, sizeof(page->page_name), "NOVA Align", 10);
    for (uint32_t i = 0; i < CLAP_REMOTE_CONTROLS_COUNT_VAL; ++i) {
        page->param_ids[i] = CLAP_INVALID_ID_VAL;
    }
    page->param_ids[0] = PARAM_BYPASS;
    page->param_ids[1] = PARAM_SING_GUIDE;
    page->param_ids[2] = PARAM_GUIDE_GAIN_DB;
    page->is_for_preset = false;
    return true;
}
static const clap_plugin_remote_controls_t g_ext_remote_controls = { rc_count, rc_get };

// --- Latency Extension (`clap.latency`) ---
uint32_t latency_get(const clap_plugin_t*) { return 0u; }
static const clap_plugin_latency_t g_ext_latency = { latency_get };

// --- Project Location Extension (`clap.project-location/2`) ---
void proj_loc_set(const clap_plugin_t* plugin, const clap_project_location_element_t* path, uint32_t num_elements) {
    auto* p = plugin ? static_cast<NovaAlignClap*>(plugin->plugin_data) : nullptr;
    if (!p || !path || num_elements == 0u) return;

    std::string proj;
    std::string group;
    std::string track;
    for (uint32_t i = 0; i < num_elements; ++i) {
        const auto& el = path[i];
        size_t len = ::strnlen(el.name, sizeof(el.name));
        if (len == 0u) continue;
        std::string nm(el.name, len);
        if (el.kind == CLAP_PROJECT_LOCATION_PROJECT) {
            proj = nm;
        } else if (el.kind == CLAP_PROJECT_LOCATION_TRACK_GROUP) {
            if (!group.empty()) group += "/";
            group += nm;
        } else if (el.kind == CLAP_PROJECT_LOCATION_TRACK) {
            track = nm;
        }
    }

    std::lock_guard<std::mutex> slk(p->state_mutex);
    if (!proj.empty()) p->project_name = proj;
    if (!group.empty()) p->track_group_name = group;
    if (!track.empty()) {
        p->track_name = track;
        if (!p->dormant_passthrough.load(std::memory_order_acquire)) {
            if (p->shm) copy_cstr(p->shm->track_name, sizeof(p->shm->track_name), track.c_str(), track.size());
            if (p->legacy_shm) copy_cstr(p->legacy_shm->track_name, sizeof(p->legacy_shm->track_name), track.c_str(), track.size());
        }
    }
}
static const clap_plugin_project_location_t g_ext_project_location = { proj_loc_set };

// --- Core Plugin Lifecycle ---
bool pl_init(const clap_plugin_t* plugin) {
    auto* p = static_cast<NovaAlignClap*>(plugin->plugin_data);
    if (!p) return false;
    p->pid = static_cast<uint32_t>(getpid());
    p->instance_idx = g_next_instance_idx.fetch_add(1u, std::memory_order_relaxed);
    if (p->host && p->host->get_extension) {
        p->host_gui = static_cast<const clap_host_gui_t*>(p->host->get_extension(p->host, "clap.gui"));
        p->host_track_info = static_cast<const clap_host_track_info_t*>(p->host->get_extension(p->host, CLAP_EXT_TRACK_INFO_ID));
        if (!p->host_track_info) {
            p->host_track_info = static_cast<const clap_host_track_info_t*>(p->host->get_extension(p->host, CLAP_EXT_TRACK_INFO_COMPAT_ID));
        }
        p->host_transport_control = static_cast<const clap_host_transport_control_t*>(
            p->host->get_extension(p->host, CLAP_EXT_TRANSPORT_CONTROL_ID));
    }
    {
        std::lock_guard<std::mutex> slk(p->state_mutex);
        if (p->session_uuid.empty()) p->session_uuid = gen_uuid_v4();
    }
    start_ipc_server(p);
    open_shm(p);
    refresh_host_track_info(p);
    {
        std::lock_guard<std::mutex> lk(g_reg_mutex);
        g_live_instances.push_back(p);
    }
    return true;
}

void pl_destroy(const clap_plugin_t* plugin) {
    auto* p = static_cast<NovaAlignClap*>(plugin->plugin_data);
    if (!p) return;
    {
        std::lock_guard<std::mutex> lk(g_reg_mutex);
        g_live_instances.erase(std::remove(g_live_instances.begin(), g_live_instances.end(), p),
                               g_live_instances.end());
    }
    stop_ipc_server(p);
    close_shm(p);
    delete p;
}

bool pl_activate(const clap_plugin_t* plugin, double sample_rate, uint32_t, uint32_t max_frames_count) {
    auto* p = static_cast<NovaAlignClap*>(plugin->plugin_data);
    if (!p) return false;
    try_mlockall_once();
    p->active_sample_rate = (sample_rate > 8000.0) ? sample_rate : 48000.0;
    if (!p->dormant_passthrough.load(std::memory_order_acquire)) {
        open_shm(p);
        if (p->shm) {
            p->shm->bw_sample_rate.store(p->active_sample_rate, std::memory_order_relaxed);
            p->shm->bw_block_size.store(max_frames_count, std::memory_order_relaxed);
        }
        if (p->legacy_shm) {
            p->legacy_shm->bw_sample_rate.store(p->active_sample_rate, std::memory_order_relaxed);
            p->legacy_shm->bw_block_size.store(max_frames_count, std::memory_order_relaxed);
        }
    }
    return true;
}

void pl_deactivate(const clap_plugin_t* plugin) {
    auto* p = plugin ? static_cast<NovaAlignClap*>(plugin->plugin_data) : nullptr;
    if (!p || p->dormant_passthrough.load(std::memory_order_relaxed)) return;
    if (p->shm) {
        p->shm->bw_playing.store(0u, std::memory_order_release);
        p->shm->bw_recording.store(0u, std::memory_order_release);
    }
    if (p->legacy_shm) {
        p->legacy_shm->bw_playing.store(0u, std::memory_order_release);
        p->legacy_shm->bw_recording.store(0u, std::memory_order_release);
    }
}
bool pl_start_processing(const clap_plugin_t*) { return true; }
void pl_stop_processing(const clap_plugin_t* plugin) {
    auto* p = plugin ? static_cast<NovaAlignClap*>(plugin->plugin_data) : nullptr;
    if (!p || p->dormant_passthrough.load(std::memory_order_relaxed)) return;
    if (p->shm) {
        p->shm->bw_playing.store(0u, std::memory_order_release);
        p->shm->bw_recording.store(0u, std::memory_order_release);
    }
    if (p->legacy_shm) {
        p->legacy_shm->bw_playing.store(0u, std::memory_order_release);
        p->legacy_shm->bw_recording.store(0u, std::memory_order_release);
    }
}
void pl_reset(const clap_plugin_t*) {}

// 100% LOCK-FREE, ZERO-ALLOCATION REAL-TIME AUDIO CALLBACK
clap_process_status pl_process(const clap_plugin_t* plugin, const clap_process_t* proc) {
    auto* p = static_cast<NovaAlignClap*>(plugin->plugin_data);
    const uint32_t n = proc->frames_count;

    const bool has_audio = (proc->audio_inputs_count > 0 && proc->audio_outputs_count > 0 &&
                            proc->audio_inputs[0].data32 && proc->audio_outputs[0].data32);

    struct InProcessGuard {
        std::atomic<uint32_t>* cnt = nullptr;
        explicit InProcessGuard(NovaAlignClap* inst) : cnt(inst ? &inst->in_process : nullptr) {
            if (cnt) cnt->fetch_add(1u, std::memory_order_acq_rel);
        }
        ~InProcessGuard() {
            if (cnt) cnt->fetch_sub(1u, std::memory_order_release);
        }
    } proc_guard(p);

    // Dormant Passthrough clone guard: zero SHM touches, pure bit-exact stereo passthrough!
    if (!p || p->dormant_passthrough.load(std::memory_order_acquire)) {
        if (has_audio) {
            const float* in_l = proc->audio_inputs[0].data32[0];
            const float* in_r = (proc->audio_inputs[0].channel_count > 1) ? proc->audio_inputs[0].data32[1] : in_l;
            float* out_l = proc->audio_outputs[0].data32[0];
            float* out_r = (proc->audio_outputs[0].channel_count > 1) ? proc->audio_outputs[0].data32[1] : out_l;
            if (out_l != in_l) std::memcpy(out_l, in_l, static_cast<size_t>(n) * sizeof(float));
            if (out_r != out_l && out_r != in_r) std::memcpy(out_r, in_r, static_cast<size_t>(n) * sizeof(float));
        }
        return CLAP_PROCESS_CONTINUE;
    }

    // 0. Apply incoming sample-block parameter automation events (RT-safe, zero allocations)
    apply_input_events_rt(p, proc->in_events);

    // 1. Publish accurate CLAP 1.2 transport state to per-instance SHM (+ primary legacy alias)
    bool is_playing = false;
    bool is_recording = false;
    bool is_looping = false;
    bool is_pre_roll = false;
    double song_beat = 0.0;
    double loop_start = 0.0;
    double loop_end = 0.0;
    bool has_tempo = false;
    bool has_beats = false;
    double tempo_val = 128.0;

    if (proc->transport) {
        const uint32_t flags = proc->transport->flags;
        is_playing   = (flags & CLAP_TRANSPORT_IS_PLAYING) != 0u;
        is_recording = (flags & CLAP_TRANSPORT_IS_RECORDING) != 0u;
        is_looping   = (flags & CLAP_TRANSPORT_IS_LOOP_ACTIVE) != 0u;
        is_pre_roll  = (flags & CLAP_TRANSPORT_IS_WITHIN_PRE_ROLL) != 0u;
        has_tempo    = (flags & CLAP_TRANSPORT_HAS_TEMPO) != 0u;
        has_beats    = (flags & CLAP_TRANSPORT_HAS_BEATS_TIMELINE) != 0u;
        if (has_tempo) tempo_val = proc->transport->tempo;
        if (has_beats) {
            song_beat = static_cast<double>(proc->transport->song_pos_beats) / CLAP_BEATTIME_FACTOR;
            loop_start = static_cast<double>(proc->transport->loop_start_beats) / CLAP_BEATTIME_FACTOR;
            loop_end = static_cast<double>(proc->transport->loop_end_beats) / CLAP_BEATTIME_FACTOR;
        }
    }

    const uint64_t hb_ns = now_ns();
    auto publish_transport = [&](AlignSharedSync* s) {
        if (!s) return;
        s->bw_heartbeat_ns.store(hb_ns, std::memory_order_release);
        s->bw_block_size.store(n, std::memory_order_relaxed);
        if (proc->transport) {
            s->bw_playing.store(is_playing ? 1u : 0u, std::memory_order_release);
            s->bw_recording.store(is_recording ? 1u : 0u, std::memory_order_release);
            s->bw_looping.store(is_looping ? 1u : 0u, std::memory_order_relaxed);
            s->bw_pre_roll.store(is_pre_roll ? 1u : 0u, std::memory_order_relaxed);
            if (has_tempo) s->bw_bpm.store(tempo_val, std::memory_order_relaxed);
            if (has_beats) {
                s->bw_song_pos_beats.store(song_beat, std::memory_order_relaxed);
                s->bw_loop_start_beats.store(loop_start, std::memory_order_relaxed);
                s->bw_loop_end_beats.store(loop_end, std::memory_order_relaxed);
            }
        } else {
            s->bw_playing.store(0u, std::memory_order_release);
            s->bw_recording.store(0u, std::memory_order_release);
        }
    };
    publish_transport(p->shm);
    publish_transport(p->legacy_shm);

    // 2. Tap raw pre-FX audio_inputs[0] into 262k in_ring_l BEFORE any out_ring mix-in!
    if (has_audio) {
        const float* in_l = proc->audio_inputs[0].data32[0];
        const float* in_r = (proc->audio_inputs[0].channel_count > 1) ? proc->audio_inputs[0].data32[1] : in_l;
        float* out_l = proc->audio_outputs[0].data32[0];
        float* out_r = (proc->audio_outputs[0].channel_count > 1) ? proc->audio_outputs[0].data32[1] : out_l;

        auto tap_in_ring = [&](AlignSharedSync* s) {
            if (!s || n == 0) return;
            const uint32_t in_w = s->in_ring_write.load(std::memory_order_relaxed);
            for (uint32_t i = 0; i < n; ++i) {
                s->in_ring_l[(in_w + i) & (ALIGN_IN_RING_FRAMES - 1u)] = in_l[i];
            }
            uint32_t sw = s->in_stamp_write.load(std::memory_order_relaxed);
            InBlockStamp& st = s->in_stamps[sw & (ALIGN_IN_STAMPS - 1u)];
            st.ring_pos = in_w;
            st.frames = n;
            st.song_pos_beats = song_beat;
            st.loop_start_beats = loop_start;
            st.loop_end_beats = loop_end;
            st.flags = (is_playing ? IN_BLOCK_PLAYING : 0u)
                     | (is_recording ? IN_BLOCK_RECORDING : 0u)
                     | (is_looping ? IN_BLOCK_LOOPING : 0u)
                     | (is_pre_roll ? IN_BLOCK_PRE_ROLL : 0u);
            st.reserved = 0u;
            s->in_stamp_write.store(sw + 1u, std::memory_order_release);
            s->in_ring_write.store(in_w + n, std::memory_order_release);
        };
        tap_in_ring(p->shm);
        tap_in_ring(p->legacy_shm);

        // 3. Clean Monitoring Split:
        //    When SingGuide is active OR Bitwig is recording, FORCE out_ring mix-in OFF
        //    so downstream NOVASynthFX receives ONLY pure dry mic audio!
        const bool bypassed =
            (p->param_bypass.load(std::memory_order_acquire) != 0u) ||
            (p->shm && p->shm->bypass_raw.load(std::memory_order_acquire) != 0u) ||
            (p->legacy_shm && p->legacy_shm->bypass_raw.load(std::memory_order_acquire) != 0u);
        const bool sing_guide =
            (p->shm && p->shm->sing_guide_active.load(std::memory_order_acquire) != 0u) ||
            (p->legacy_shm && p->legacy_shm->sing_guide_active.load(std::memory_order_acquire) != 0u);
        const bool force_dry = bypassed || sing_guide || is_recording;

        AlignSharedSync* stream_shm = nullptr;
        if (!force_dry) {
            if (p->shm && p->shm->app_streaming_to_clap.load(std::memory_order_acquire) != 0u) {
                stream_shm = p->shm;
            } else if (p->legacy_shm && p->legacy_shm->app_streaming_to_clap.load(std::memory_order_acquire) != 0u) {
                stream_shm = p->legacy_shm;
            }
        }
        const bool streaming = (stream_shm != nullptr);

        if (force_dry) {
            // Drain any stale App->CLAP ring frames silently so nothing bursts when leaving SingGuide
            if (p->shm) p->shm->ring_read.store(p->shm->ring_write.load(std::memory_order_acquire), std::memory_order_release);
            if (p->legacy_shm) p->legacy_shm->ring_read.store(p->legacy_shm->ring_write.load(std::memory_order_acquire), std::memory_order_release);
        }

        uint32_t r = streaming ? stream_shm->ring_read.load(std::memory_order_relaxed) : 0u;
        uint32_t w = streaming ? stream_shm->ring_write.load(std::memory_order_acquire) : 0u;
        uint32_t avail = streaming ? (w - r) : 0u;
        if (avail > ALIGN_RING_FRAMES) {
            r = w - n;
            avail = n;
        }

        for (uint32_t i = 0; i < n; ++i) {
            if (streaming && i < avail) {
                uint32_t idx = (r + i) % ALIGN_RING_FRAMES;
                // Clean 100% replacement (NEVER sum dry in_l + delayed ring_l — eliminates doubling/flanging!)
                out_l[i] = stream_shm->ring_l[idx];
                if (out_r != out_l) out_r[i] = stream_shm->ring_r[idx];
            } else {
                out_l[i] = in_l[i];
                if (out_r != out_l) out_r[i] = in_r[i];
            }
        }
        if (streaming && avail > 0) {
            uint32_t consumed = (avail < n) ? avail : n;
            stream_shm->ring_read.store(r + consumed, std::memory_order_release);
        }
    }

    return CLAP_PROCESS_CONTINUE;
}

const void* pl_get_extension(const clap_plugin_t*, const char* id) {
    if (!id) return nullptr;
    if (std::strcmp(id, "clap.audio-ports") == 0) return &g_ext_audio_ports;
    if (std::strcmp(id, "clap.state") == 0) return &g_ext_state;
    if (std::strcmp(id, "clap.gui") == 0) return &g_ext_gui;
    if (std::strcmp(id, CLAP_EXT_PARAMS_ID) == 0) return &g_ext_params;
    if (std::strcmp(id, CLAP_EXT_REMOTE_CONTROLS_ID) == 0 || std::strcmp(id, CLAP_EXT_REMOTE_CONTROLS_COMPAT_ID) == 0) return &g_ext_remote_controls;
    if (std::strcmp(id, CLAP_EXT_LATENCY_ID) == 0) return &g_ext_latency;
    if (std::strcmp(id, CLAP_EXT_PROJECT_LOCATION_ID) == 0) return &g_ext_project_location;
    if (std::strcmp(id, CLAP_EXT_TRACK_INFO_ID) == 0 || std::strcmp(id, CLAP_EXT_TRACK_INFO_COMPAT_ID) == 0) return &g_ext_track_info;
    return nullptr;
}
void pl_on_main_thread(const clap_plugin_t* plugin) {
    auto* p = plugin ? static_cast<NovaAlignClap*>(plugin->plugin_data) : nullptr;
    if (!p) return;
    if (p->pending_gui_closed_notify.exchange(false, std::memory_order_acq_rel)) {
        p->gui_created = false;
        if (p->host && p->host_gui && p->host_gui->closed) {
            p->host_gui->closed(p->host, false);
        }
    }
    const uint32_t tc = p->pending_transport_cmd.exchange(TR_CMD_NONE, std::memory_order_acq_rel);
    if (tc != TR_CMD_NONE && p->host && p->host_transport_control) {
        switch (tc) {
            case TR_CMD_START:
                if (p->host_transport_control->request_start) p->host_transport_control->request_start(p->host);
                break;
            case TR_CMD_STOP:
                if (p->host_transport_control->request_stop) p->host_transport_control->request_stop(p->host);
                break;
            case TR_CMD_TOGGLE_PLAY:
                if (p->host_transport_control->request_toggle_play) p->host_transport_control->request_toggle_play(p->host);
                break;
            case TR_CMD_TOGGLE_RECORD:
                if (p->host_transport_control->request_toggle_record) p->host_transport_control->request_toggle_record(p->host);
                break;
            case TR_CMD_RECORD_ON:
                if (p->host_transport_control->request_record) p->host_transport_control->request_record(p->host, true);
                break;
            case TR_CMD_RECORD_OFF:
                if (p->host_transport_control->request_record) p->host_transport_control->request_record(p->host, false);
                break;
            default:
                break;
        }
    }
}

static const char* const g_features[] = {"audio-effect", "utility", "pitch-correction", "mixing", nullptr};

static const clap_plugin_descriptor_t g_desc = {
    {1, 2, 0},
    "io.github.calebhat.nova-align",
    "NOVA Align",
    "NOVA Studio",
    "https://github.com/calebhat/nova-align",
    "",
    "",
    "0.2.0",
    "SingGuide vocal workbench, multi-take consonant-protected alignment, interactive pitch/vibrato & harmony bridge",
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
