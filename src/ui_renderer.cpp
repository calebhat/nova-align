#include "ui_renderer.h"
#include "nova_align_brain.h"
#include "bitwig_client.h"
#include "dsp_engine.h"
#include "poly_nmf_engine.h"

#include <GL/gl.h>
#include <SDL3/SDL_dialog.h>
#include <SDL3/SDL_opengl.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <poll.h>
#include <sstream>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <zlib.h>

namespace nova_align {

namespace fs = std::filesystem;

namespace {

static constexpr float TOP_BAR_H = 56.0f;
static constexpr float MODE_STRIP_H = 38.0f;
static constexpr float BOTTOM_BAR_H = 32.0f;
static constexpr float SIDEBAR_W = 326.0f;
static constexpr float RULER_H = 34.0f;
static constexpr float PIANO_W = 56.0f;
static constexpr float SCROLLBAR_W = 7.0f;
static constexpr float BACKING_STRIP_H = 58.0f;

static void write_file_atomic_ui(const std::string& path, const std::string& body) {
    if (path.empty()) return;
    std::error_code ec;
    fs::path dest(path);
    if (dest.has_parent_path()) fs::create_directories(dest.parent_path(), ec);
    fs::path tmp = dest;
    tmp += ".tmp";
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return;
    ofs.write(body.data(), static_cast<std::streamsize>(body.size()));
    ofs.close();
    if (ofs) fs::rename(tmp, dest, ec);
    else fs::remove(tmp, ec);
}

static const char* cli_scale_name(int32_t sk) {
    switch (sk) {
        case SCALE_MAJOR: return "major";
        case SCALE_MINOR: return "minor";
        case SCALE_HARMONIC_MINOR: return "harmonic_minor";
        case SCALE_DORIAN: return "dorian";
        case SCALE_MIXOLYDIAN: return "mixolydian";
        case SCALE_PENTATONIC_MAJOR: return "pentatonic_major";
        case SCALE_PENTATONIC_MINOR: return "pentatonic_minor";
        default: return "chromatic";
    }
}

static std::string find_nova_align_cli_path() {
    if (const char* env_cli = std::getenv("NOVA_ALIGN_CLI")) {
        if (*env_cli && fs::exists(env_cli)) return std::string(env_cli);
    }
    char exe_buf[4096]{};
    ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) {
        exe_buf[n] = '\0';
        fs::path exe_dir = fs::path(exe_buf).parent_path();
        fs::path cand = exe_dir.parent_path() / "cli" / "nova-align";
        if (fs::is_regular_file(cand)) return cand.string();
    }
    if (const char* home = std::getenv("HOME")) {
        fs::path cand = fs::path(home) / ".local" / "bin" / "nova-align";
        if (fs::is_regular_file(cand)) return cand.string();
        fs::path repo_cand = fs::path(home) / "Work" / "nova-align" / "cli" / "nova-align";
        if (fs::is_regular_file(repo_cand)) return repo_cand.string();
    }
    return "nova-align";
}

static bool json_extract_bool(const std::string& js, const char* key, bool fallback = false) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = js.find(pat);
    if (p == std::string::npos) return fallback;
    p = js.find(':', p + pat.size());
    if (p == std::string::npos) return fallback;
    ++p;
    while (p < js.size() && std::isspace(static_cast<unsigned char>(js[p]))) ++p;
    if (js.compare(p, 4, "true") == 0) return true;
    if (js.compare(p, 5, "false") == 0) return false;
    return fallback;
}

static std::string json_extract_str(const std::string& js, const char* key) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = js.find(pat);
    if (p == std::string::npos) return "";
    p = js.find(':', p + pat.size());
    if (p == std::string::npos) return "";
    ++p;
    while (p < js.size() && std::isspace(static_cast<unsigned char>(js[p]))) ++p;
    if (p >= js.size() || js[p] != '"') return "";
    ++p;
    std::string out;
    while (p < js.size() && js[p] != '"') {
        if (js[p] == '\\' && p + 1 < js.size()) { ++p; }
        out.push_back(js[p++]);
    }
    return out;
}

static double json_extract_num(const std::string& js, const char* key, double fallback = 0.0) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = js.find(pat);
    if (p == std::string::npos) return fallback;
    p = js.find(':', p + pat.size());
    if (p == std::string::npos) return fallback;
    ++p;
    while (p < js.size() && std::isspace(static_cast<unsigned char>(js[p]))) ++p;
    char* endp = nullptr;
    double val = std::strtod(js.c_str() + p, &endp);
    return (endp && endp != js.c_str() + p) ? val : fallback;
}

static bool run_nova_align_cli_json(const std::vector<std::string>& args,
                                    std::atomic<pid_t>& active_pid,
                                    std::atomic<bool>& cancel_req,
                                    std::string& stdout_out,
                                    std::string& stderr_out) {
    stdout_out.clear();
    stderr_out.clear();
    int out_fd[2]{-1, -1};
    int err_fd[2]{-1, -1};
    if (::pipe(out_fd) != 0) return false;
    if (::pipe(err_fd) != 0) {
        ::close(out_fd[0]);
        ::close(out_fd[1]);
        return false;
    }
    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(out_fd[0]); ::close(out_fd[1]);
        ::close(err_fd[0]); ::close(err_fd[1]);
        return false;
    }
    if (pid == 0) {
        ::setpgid(0, 0);
        ::dup2(out_fd[1], STDOUT_FILENO);
        ::dup2(err_fd[1], STDERR_FILENO);
        ::close(out_fd[0]); ::close(out_fd[1]);
        ::close(err_fd[0]); ::close(err_fd[1]);
        std::vector<char*> cargv;
        cargv.reserve(args.size() + 2);
        cargv.push_back(const_cast<char*>("python3"));
        for (const auto& a : args) cargv.push_back(const_cast<char*>(a.c_str()));
        cargv.push_back(nullptr);
        ::execvp("python3", cargv.data());
        ::_exit(127);
    }
    ::close(out_fd[1]);
    ::close(err_fd[1]);
    active_pid.store(pid, std::memory_order_release);

    struct pollfd pfds[2]{};
    pfds[0].fd = out_fd[0]; pfds[0].events = POLLIN;
    pfds[1].fd = err_fd[0]; pfds[1].events = POLLIN;
    bool open_out = true, open_err = true;
    char buf[4096];
    while (open_out || open_err) {
        if (cancel_req.load(std::memory_order_acquire)) {
            ::kill(-pid, SIGTERM);
            break;
        }
        int pr = ::poll(pfds, 2, 100);
        if (pr < 0) break;
        if (open_out && (pfds[0].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t r = ::read(out_fd[0], buf, sizeof(buf));
            if (r > 0) stdout_out.append(buf, static_cast<size_t>(r));
            else { open_out = false; pfds[0].fd = -1; }
        }
        if (open_err && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t r = ::read(err_fd[0], buf, sizeof(buf));
            if (r > 0) stderr_out.append(buf, static_cast<size_t>(r));
            else { open_err = false; pfds[1].fd = -1; }
        }
    }
    ::close(out_fd[0]);
    ::close(err_fd[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    active_pid.store(-1, std::memory_order_release);
    if (cancel_req.load(std::memory_order_acquire)) return false;
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static const char* snap_beats_label(float v) {
    if (v < -0.01f) return "Auto";
    if (v >= 0.75f) return "1/4";
    if (v >= 0.35f) return "1/8";
    if (v >= 0.18f) return "1/16";
    if (v >= 0.09f) return "1/32";
    if (v >= 0.03f) return "1/64";
    return "Off";
}

static const char* snap_div_name(double d) {
    if (d <= 1e-6) return "Off";
    if (d >= 0.75) return "1/4";
    if (d >= 0.35) return "1/8";
    if (d >= 0.18) return "1/16";
    if (d >= 0.09) return "1/32";
    return "1/64";
}

static constexpr Color4 COL_BG        = {0.052f, 0.060f, 0.078f, 1.0f};
static constexpr Color4 COL_PANEL     = {0.078f, 0.088f, 0.112f, 1.0f};
static constexpr Color4 COL_SURFACE   = {0.098f, 0.112f, 0.144f, 1.0f};
static constexpr Color4 COL_CARD      = {0.124f, 0.142f, 0.182f, 1.0f};
static constexpr Color4 COL_CARD_HI   = {0.165f, 0.190f, 0.244f, 1.0f};
static constexpr Color4 COL_POPOVER   = {0.092f, 0.106f, 0.140f, 0.98f};
static constexpr Color4 COL_BORDER    = {0.215f, 0.252f, 0.324f, 0.82f};
static constexpr Color4 COL_BORDER_HI = {0.380f, 0.442f, 0.560f, 0.92f};
static constexpr Color4 COL_TEXT      = {0.955f, 0.968f, 0.992f, 1.0f};
static constexpr Color4 COL_TEXT_SUB  = {0.750f, 0.802f, 0.880f, 1.0f};
static constexpr Color4 COL_TEXT_DIM  = {0.555f, 0.618f, 0.720f, 1.0f};
static constexpr Color4 COL_CYAN      = {0.080f, 0.840f, 1.000f, 1.0f};
static constexpr Color4 COL_EMERALD   = {0.140f, 0.890f, 0.640f, 1.0f};
static constexpr Color4 COL_AMBER     = {1.000f, 0.690f, 0.200f, 1.0f};
static constexpr Color4 COL_VIOLET    = {0.690f, 0.490f, 1.000f, 1.0f};
static constexpr Color4 COL_ROSE      = {1.000f, 0.365f, 0.515f, 1.0f};
static constexpr Color4 COL_SLATE     = {0.540f, 0.635f, 0.920f, 1.0f};

inline Color4 lerp_col(Color4 a, Color4 b, float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t,
            a.b + (b.b - a.b) * t, a.a + (b.a - a.a) * t};
}

inline Color4 lift_col(Color4 c, float delta) {
    return {std::clamp(c.r + delta, 0.0f, 1.0f),
            std::clamp(c.g + delta, 0.0f, 1.0f),
            std::clamp(c.b + delta, 0.0f, 1.0f), c.a};
}

static const SDL_DialogFileFilter BACKING_FILE_FILTERS[] = {
    {"Audio Files", "wav;flac;aif;aiff;ogg"},
    {"All Files", "*"}
};

static int64_t take_wav_timeline_offset(const Take& tk, int64_t buf_len) {
    if (tk.timeline_offset_samples <= 0) return 0;
    if (buf_len <= 0) return tk.timeline_offset_samples;
    if (tk.sample_count > 0) {
        // Padded buffers contain timeline_offset_samples leading zeros + clip samples;
        // unpadded buffers contain only the clip samples (~sample_count).
        if (buf_len >= tk.timeline_offset_samples + tk.sample_count - 1024) return 0;
        if (buf_len <= tk.sample_count + 1024) return tk.timeline_offset_samples;
    }
    if (buf_len < tk.timeline_offset_samples) return tk.timeline_offset_samples;
    if (tk.clip_start_sample >= tk.timeline_offset_samples) return 0;
    if (!tk.waveform_peaks.empty()) {
        const size_t nb = tk.waveform_peaks.size();
        const size_t end_b = std::min(nb, static_cast<size_t>((static_cast<double>(tk.timeline_offset_samples) * nb) / buf_len));
        for (size_t b = 0; b < end_b; ++b) {
            float p = std::max(std::fabs(tk.waveform_peaks[b].mn), std::fabs(tk.waveform_peaks[b].mx));
            if (p > 1e-4f) return tk.timeline_offset_samples;
        }
        return 0;
    }
    return 0;
}

static int64_t sample_dtw_src_at_dst(const Take& tk, int64_t dst_samp) {
    if (tk.dtw_map_src.empty()) return dst_samp;
    double df = static_cast<double>(dst_samp) / HOP_SAMPLES;
    int f0 = std::clamp(static_cast<int>(std::floor(df)), 0, static_cast<int>(tk.dtw_map_src.size()) - 1);
    int f1 = std::min(f0 + 1, static_cast<int>(tk.dtw_map_src.size()) - 1);
    double frac = std::clamp(df - f0, 0.0, 1.0);
    double sf = tk.dtw_map_src[static_cast<size_t>(f0)] * (1.0 - frac) +
                tk.dtw_map_src[static_cast<size_t>(f1)] * frac;
    return static_cast<int64_t>(std::round(sf * HOP_SAMPLES));
}

static std::pair<int64_t, int64_t> active_clip_bounds_samples(const Take& tk, const std::vector<float>* active_wav = nullptr) {
    const std::vector<float>& wav = active_wav ? *active_wav : (tk.rendered_audio.empty() ? tk.raw_audio : tk.rendered_audio);
    int64_t buf_len = static_cast<int64_t>(wav.size());
    if (buf_len == 0 && tk.raw_audio_snap) buf_len = static_cast<int64_t>(tk.raw_audio_snap->size());
    if (buf_len == 0 && tk.sample_count > 0) buf_len = tk.sample_count;
    const int64_t wav_off = take_wav_timeline_offset(tk, buf_len);

    if (tk.clip_end_sample > tk.clip_start_sample && tk.clip_start_sample >= 0) {
        if (wav_off > 0) {
            // Already stored in absolute timeline space: never double-offset.
            if (tk.clip_start_sample >= wav_off && (buf_len <= 0 || tk.clip_end_sample <= wav_off + buf_len)) {
                return {tk.clip_start_sample, tk.clip_end_sample};
            }
            int64_t c0 = wav_off + tk.clip_start_sample;
            int64_t c1 = wav_off + ((buf_len > 0) ? std::min<int64_t>(tk.clip_end_sample, buf_len) : tk.clip_end_sample);
            if (c1 > c0) return {c0, c1};
        } else {
            int64_t c0 = tk.clip_start_sample;
            int64_t c1 = (buf_len > 0) ? std::min<int64_t>(tk.clip_end_sample, buf_len) : tk.clip_end_sample;
            if (c0 == 0 && tk.timeline_offset_samples > 0 && tk.sample_count > 0 &&
                tk.clip_end_sample <= tk.sample_count + 1024 &&
                buf_len >= tk.timeline_offset_samples + tk.sample_count - 1024) {
                c0 = tk.timeline_offset_samples;
                c1 = std::min<int64_t>(tk.timeline_offset_samples + tk.clip_end_sample, buf_len);
            }
            if (c1 > c0) return {c0, c1};
        }
    }

    if (buf_len <= 0) return {0, 0};

    if (!tk.waveform_peaks.empty()) {
        const size_t nb = tk.waveform_peaks.size();
        size_t b0 = nb, b1 = 0;
        for (size_t i = 0; i < nb; ++i) {
            float p = std::max(std::fabs(tk.waveform_peaks[i].mn), std::fabs(tk.waveform_peaks[i].mx));
            if (p > 1e-5f) { b0 = i; break; }
        }
        if (b0 < nb) {
            for (size_t i = nb; i > b0; --i) {
                float p = std::max(std::fabs(tk.waveform_peaks[i - 1].mn), std::fabs(tk.waveform_peaks[i - 1].mx));
                if (p > 1e-5f) { b1 = i; break; }
            }
            if (b1 > b0) {
                int64_t s0 = static_cast<int64_t>((static_cast<double>(b0) * buf_len) / nb);
                int64_t s1 = static_cast<int64_t>(std::ceil((static_cast<double>(b1) * buf_len) / nb));
                s0 = std::clamp<int64_t>(s0, 0, buf_len);
                s1 = std::clamp<int64_t>(s1, s0, buf_len);
                if (s1 > s0) return {wav_off + s0, wav_off + s1};
            }
        }
        return {0, 0};
    }

    if (!wav.empty()) {
        size_t first = wav.size(), last = 0;
        for (size_t i = 0; i < wav.size(); ++i) {
            if (std::fabs(wav[i]) > 1e-5f) { first = i; break; }
        }
        if (first < wav.size()) {
            for (size_t i = wav.size(); i > first; --i) {
                if (std::fabs(wav[i - 1]) > 1e-5f) { last = i; break; }
            }
            return {wav_off + static_cast<int64_t>(first), wav_off + static_cast<int64_t>(last)};
        }
        return {0, 0};
    }

    return {wav_off, wav_off + buf_len};
}

static float take_active_peak(const Take& tk) {
    float peak = 0.0f;
    if (!tk.waveform_peaks.empty()) {
        for (const auto& b : tk.waveform_peaks) {
            float p = std::max(std::fabs(b.mn), std::fabs(b.mx));
            if (p > peak) peak = p;
        }
        return peak;
    }
    const auto& wav = tk.raw_audio.empty() ? tk.rendered_audio : tk.raw_audio;
    for (float v : wav) {
        float av = std::fabs(v);
        if (av > peak) peak = av;
    }
    return peak;
}

static std::string format_bars_range_label(int64_t s0, int64_t s1, double bpm) {
    double samps_per_bar = (60.0 / std::max(40.0, bpm)) * 4.0 * SAMPLE_RATE;
    int bar0 = std::max(1, static_cast<int>(std::floor(static_cast<double>(s0) / samps_per_bar)) + 1);
    int bar1 = std::max(bar0, static_cast<int>(std::ceil(static_cast<double>(s1) / samps_per_bar)));
    if (bar0 == bar1) return "Bar " + std::to_string(bar0);
    return "Bars " + std::to_string(bar0) + "–" + std::to_string(bar1);
}

static std::string format_bar_beat_pos(int64_t samp, double bpm, int ts_num) {
    int ts = std::max(1, ts_num);
    double samps_per_beat = (60.0 / std::max(40.0, bpm)) * SAMPLE_RATE;
    double beats = std::max(0.0, static_cast<double>(samp) / samps_per_beat);
    int bar = static_cast<int>(std::floor(beats / ts)) + 1;
    int beat = static_cast<int>(std::floor(std::fmod(beats, static_cast<double>(ts)))) + 1;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%d.%d", bar, beat);
    return std::string(buf);
}

static void remap_comp_slices_after_delete(std::vector<CompSlice>& slices, int del_idx) {
    std::vector<CompSlice> out;
    out.reserve(slices.size());
    for (auto sl : slices) {
        if (sl.take_idx == del_idx) continue;
        if (sl.take_idx > del_idx) --sl.take_idx;
        out.push_back(sl);
    }
    slices.swap(out);
}

std::string find_font_path(bool bold) {
    if (const char* env_f = std::getenv(bold ? "NOVA_ALIGN_FONT_BOLD" : "NOVA_ALIGN_FONT_REG")) {
        if (fs::exists(env_f)) return env_f;
    }
    const char* candidates_bold[] = {
        "/usr/share/fonts/noto/NotoSans-SemiBold.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
    };
    const char* candidates_reg[] = {
        "/usr/share/fonts/noto/NotoSans-Medium.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    };
    const auto& list = bold ? candidates_bold : candidates_reg;
    for (const char* p : list) {
        if (fs::exists(p)) return p;
    }
    return "";
}

bool is_black_key(int midi) {
    int pc = ((midi % 12) + 12) % 12;
    return pc == 1 || pc == 3 || pc == 6 || pc == 8 || pc == 10;
}

bool pc_in_scale_ui(int midi, int root_pc, int32_t scale_kind) {
    int rel = ((midi - root_pc) % 12 + 12) % 12;
    uint16_t mask = 0x0FFFu;
    switch (scale_kind) {
        case SCALE_MAJOR: mask = 0x0AB5u; break;
        case SCALE_MINOR: mask = 0x05ADu; break;
        case SCALE_HARMONIC_MINOR: mask = 0x09ADu; break;
        case SCALE_DORIAN: mask = 0x06ADu; break;
        case SCALE_MIXOLYDIAN: mask = 0x06B5u; break;
        case SCALE_PENTATONIC_MAJOR: mask = 0x0295u; break;
        case SCALE_PENTATONIC_MINOR: mask = 0x04A9u; break;
        default: mask = 0x0FFFu; break;
    }
    return (mask & (1u << rel)) != 0;
}

float nearest_scale_midi(float midi, int root_pc, int32_t scale_kind) {
    int base = static_cast<int>(std::round(midi));
    if (pc_in_scale_ui(base, root_pc, scale_kind)) return static_cast<float>(base);
    float best = static_cast<float>(base);
    float best_d = 1e9f;
    for (int d = -6; d <= 6; ++d) {
        int cand = base + d;
        if (pc_in_scale_ui(cand, root_pc, scale_kind)) {
            float dist = std::abs(static_cast<float>(cand) - midi);
            if (dist < best_d) {
                best_d = dist;
                best = static_cast<float>(cand);
            }
        }
    }
    return best;
}

// Minimal CRC32 + PNG writer using zlib for automated visual QA screenshots
uint32_t png_crc32(const uint8_t* data, size_t len) {
    return static_cast<uint32_t>(crc32(crc32(0L, Z_NULL, 0), data, static_cast<uInt>(len)));
}

void write_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>(v & 0xFF));
}

void write_png_chunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
    write_be32(out, static_cast<uint32_t>(len));
    size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    if (len > 0) out.insert(out.end(), data, data + len);
    uint32_t crc = png_crc32(out.data() + start, 4 + len);
    write_be32(out, crc);
}

bool write_rgba_png(const std::string& path, int w, int h, const std::vector<uint8_t>& rgba_top_down) {
    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(h) * (1 + static_cast<size_t>(w) * 4));
    for (int y = 0; y < h; ++y) {
        raw.push_back(0);
        const uint8_t* row = rgba_top_down.data() + static_cast<size_t>(y) * w * 4;
        raw.insert(raw.end(), row, row + static_cast<size_t>(w) * 4);
    }

    uLongf comp_len = compressBound(static_cast<uLong>(raw.size()));
    std::vector<uint8_t> comp(comp_len);
    if (compress2(comp.data(), &comp_len, raw.data(), static_cast<uLong>(raw.size()), 6) != Z_OK) {
        return false;
    }
    comp.resize(comp_len);

    std::vector<uint8_t> png = {137, 80, 78, 71, 13, 10, 26, 10};
    std::vector<uint8_t> ihdr;
    write_be32(ihdr, static_cast<uint32_t>(w));
    write_be32(ihdr, static_cast<uint32_t>(h));
    ihdr.push_back(8);
    ihdr.push_back(6);
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    write_png_chunk(png, "IHDR", ihdr.data(), ihdr.size());
    write_png_chunk(png, "IDAT", comp.data(), comp.size());
    write_png_chunk(png, "IEND", nullptr, 0);

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    return ofs.good();
}

} // namespace

WorkbenchUI::WorkbenchUI() = default;

WorkbenchUI::~WorkbenchUI() {
    shutdown();
}

bool WorkbenchUI::init(int width, int height, bool hidden_offscreen) {
    win_w_ = width;
    win_h_ = height;
    snap_animations_ = hidden_offscreen;
    last_frame_ns_ = SDL_GetTicksNS();

    if (!TTF_Init()) {
        return false;
    }

    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 2);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 1);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 1);
    SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, 4);

    SDL_WindowFlags flags = SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
    if (hidden_offscreen) flags |= SDL_WINDOW_HIDDEN;

    window_ = SDL_CreateWindow("NOVA Align — Multi-Take Vocal Alignment, Pitch & Harmony", width, height, flags);
    if (!window_) return false;

    gl_ctx_ = SDL_GL_CreateContext(window_);
    if (!gl_ctx_) return false;
    SDL_GL_MakeCurrent(window_, gl_ctx_);
    // Ignore SIGPIPE so closed subprocess pipes never terminate the workbench
    std::signal(SIGPIPE, SIG_IGN);
    // Non-blocking swap prevents Wayland/Hyprland wl_surface_frame __futex_wait freezes when occluded!
    SDL_GL_SetSwapInterval(0);

    cursor_default_ = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_DEFAULT);
    cursor_ew_resize_ = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_EW_RESIZE);
    cursor_move_ = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_MOVE);

    font_path_reg_ = find_font_path(false);
    font_path_bold_ = find_font_path(true);
    int dw = width, dh = height;
    SDL_GetWindowSizeInPixels(window_, &dw, &dh);
    float init_scale = std::clamp(static_cast<float>(dw) / std::max(1, width), 1.0f, 3.0f);
    reload_fonts_for_scale(init_scale);
    return true;
}

void WorkbenchUI::reload_fonts_for_scale(float scale) {
    float s = std::clamp(scale, 1.0f, 3.0f);
    for (auto& kv : text_cache_) {
        if (kv.second.tex_id) glDeleteTextures(1, &kv.second.tex_id);
    }
    text_cache_.clear();
    text_w_cache_.clear();

    if (font_choir_next_ && font_choir_next_ != font_reg_) TTF_CloseFont(font_choir_next_);
    font_choir_next_ = nullptr;
    if (font_choir_med_ && font_choir_med_ != font_choir_cur_ && font_choir_med_ != font_bold_ && font_choir_med_ != font_reg_) {
        TTF_CloseFont(font_choir_med_);
    }
    font_choir_med_ = nullptr;
    if (font_choir_cur_ && font_choir_cur_ != font_bold_ && font_choir_cur_ != font_reg_) TTF_CloseFont(font_choir_cur_);
    font_choir_cur_ = nullptr;
    if (font_small_bold_ && font_small_bold_ != font_small_) TTF_CloseFont(font_small_bold_);
    font_small_bold_ = nullptr;
    if (font_small_) { TTF_CloseFont(font_small_); font_small_ = nullptr; }
    if (font_bold_ && font_bold_ != font_reg_) TTF_CloseFont(font_bold_);
    font_bold_ = nullptr;
    if (font_reg_) { TTF_CloseFont(font_reg_); font_reg_ = nullptr; }

    font_scale_ = s;
    if (!font_path_reg_.empty()) {
        font_reg_ = TTF_OpenFont(font_path_reg_.c_str(), 13.5f * s);
        font_small_ = TTF_OpenFont(font_path_reg_.c_str(), 12.0f * s);
        font_choir_next_ = TTF_OpenFont(font_path_reg_.c_str(), 18.0f * s);
    }
    if (!font_path_bold_.empty()) {
        font_bold_ = TTF_OpenFont(font_path_bold_.c_str(), 13.5f * s);
        font_small_bold_ = TTF_OpenFont(font_path_bold_.c_str(), 12.0f * s);
        font_choir_cur_ = TTF_OpenFont(font_path_bold_.c_str(), 28.0f * s);
        font_choir_med_ = TTF_OpenFont(font_path_bold_.c_str(), 22.0f * s);
    }
    if (!font_bold_) font_bold_ = font_reg_;
    if (!font_small_bold_) font_small_bold_ = font_small_;
    if (!font_choir_cur_) font_choir_cur_ = font_bold_;
    if (!font_choir_med_) font_choir_med_ = font_choir_cur_;
    if (!font_choir_next_) font_choir_next_ = font_reg_;
}

bool WorkbenchUI::start_async_job(const std::string& label,
                                  std::function<std::function<void()>(AsyncJobState&)> work) {
    if (async_job_.running.exchange(true, std::memory_order_acq_rel)) {
        set_status("Busy: another task is running — click Cancel to abort.");
        return false;
    }
    if (async_job_.worker.joinable()) {
        async_job_.worker.join();
    }
    async_job_.cancel_requested.store(false, std::memory_order_release);
    async_job_.progress.store(0.08f, std::memory_order_release);
    async_job_.active_child_pid.store(-1, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(async_job_.mutex);
        async_job_.stage_label = label;
        async_job_.pending_commit = nullptr;
    }
    set_status(label + "...");
    async_job_.worker = std::thread([this, work = std::move(work)]() {
        std::function<void()> commit_fn;
        try {
            commit_fn = work(async_job_);
        } catch (...) {
            commit_fn = nullptr;
        }
        {
            std::lock_guard<std::mutex> lk(async_job_.mutex);
            async_job_.pending_commit = std::move(commit_fn);
        }
        async_job_.progress.store(1.0f, std::memory_order_release);
        async_job_.running.store(false, std::memory_order_release);
    });
    return true;
}

void WorkbenchUI::cancel_async_job() {
    async_job_.cancel_requested.store(true, std::memory_order_release);
    pid_t pid = async_job_.active_child_pid.load(std::memory_order_acquire);
    if (pid > 0) {
        kill(-pid, SIGTERM);
    }
    set_status("Cancelling background task...");
}

void WorkbenchUI::drain_async_job_commit() {
    if (async_job_.running.load(std::memory_order_acquire)) return;
    std::function<void()> fn;
    {
        std::lock_guard<std::mutex> lk(async_job_.mutex);
        if (async_job_.pending_commit) {
            fn = std::move(async_job_.pending_commit);
            async_job_.pending_commit = nullptr;
        }
    }
    if (async_job_.worker.joinable()) {
        async_job_.worker.join();
    }
    if (fn && !async_job_.cancel_requested.load(std::memory_order_acquire)) {
        fn();
    } else if (async_job_.cancel_requested.exchange(false, std::memory_order_acq_rel)) {
        set_status("Background task cancelled.");
    }
}

void WorkbenchUI::join_async_job() {
    async_job_.cancel_requested.store(true, std::memory_order_release);
    pid_t pid = async_job_.active_child_pid.load(std::memory_order_acquire);
    if (pid > 0) {
        kill(-pid, SIGTERM);
    }
    if (async_job_.worker.joinable()) {
        async_job_.worker.join();
    }
    std::lock_guard<std::mutex> lk(async_job_.mutex);
    async_job_.pending_commit = nullptr;
    async_job_.running.store(false, std::memory_order_release);
}

int WorkbenchUI::pick_best_lead_take_idx(const Session& sess) {
    auto is_excluded = [](const std::string& name) {
        std::string low = name;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return low.find("falsetto") != std::string::npos ||
               low.find("double") != std::string::npos ||
               low.find("harm") != std::string::npos;
    };
    auto is_live_vox = [](const std::string& name) {
        std::string low = name;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return low.find("live vocal") != std::string::npos ||
               low.find("lead") != std::string::npos ||
               low.find("center") != std::string::npos;
    };
    // 1. Honor explicitly selected non-trashed take with audio
    if (sess.selected_take_idx >= 0 && sess.selected_take_idx < static_cast<int>(sess.takes.size())) {
        const auto& tk = sess.takes[static_cast<size_t>(sess.selected_take_idx)];
        if (!tk.trashed && !tk.raw_audio.empty()) return sess.selected_take_idx;
    }
    // 2. Prefer newest "Live Vocals" / "Lead" take excluding Falsetto/Double/Harm
    for (int i = static_cast<int>(sess.takes.size()) - 1; i >= 0; --i) {
        const auto& tk = sess.takes[static_cast<size_t>(i)];
        if (!tk.trashed && !tk.raw_audio.empty() && !is_excluded(tk.name) && is_live_vox(tk.name)) return i;
    }
    // 3. Any newest non-trashed take excluding Falsetto/Double/Harm
    for (int i = static_cast<int>(sess.takes.size()) - 1; i >= 0; --i) {
        const auto& tk = sess.takes[static_cast<size_t>(i)];
        if (!tk.trashed && !tk.raw_audio.empty() && !is_excluded(tk.name)) return i;
    }
    // 4. Fallback to any newest non-trashed take with audio
    for (int i = static_cast<int>(sess.takes.size()) - 1; i >= 0; --i) {
        const auto& tk = sess.takes[static_cast<size_t>(i)];
        if (!tk.trashed && !tk.raw_audio.empty()) return i;
    }
    return -1;
}

std::string WorkbenchUI::format_variation_source_badge(const VocalVariation& v) {
    if (v.source.find("from_audio") != std::string::npos ||
        v.source.find("audio:") != std::string::npos) {
        return "From Take";
    }
    if (v.source.rfind("user:", 0) == 0) {
        return "Custom";
    }
    if (v.source.rfind("ai:", 0) == 0) {
        return v.layers.empty() ? "AI" : ("AI · " + std::to_string(v.layers.size()) + "L");
    }
    if (v.source.find(':') != std::string::npos) {
        return "Custom";
    }
    return v.source;
}

void WorkbenchUI::shutdown() {
    shutting_down_.store(true, std::memory_order_release);
    join_async_job();
    stop_resynth_worker();
    for (int i = 0; i < 200 && resynth_threads_active_.load(std::memory_order_acquire) > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    for (auto& kv : text_cache_) {
        if (kv.second.tex_id) glDeleteTextures(1, &kv.second.tex_id);
    }
    text_cache_.clear();
    text_w_cache_.clear();
    if (font_choir_next_ && font_choir_next_ != font_reg_) { TTF_CloseFont(font_choir_next_); }
    font_choir_next_ = nullptr;
    if (font_choir_med_ && font_choir_med_ != font_choir_cur_ && font_choir_med_ != font_bold_ && font_choir_med_ != font_reg_) {
        TTF_CloseFont(font_choir_med_);
    }
    font_choir_med_ = nullptr;
    if (font_choir_cur_ && font_choir_cur_ != font_bold_ && font_choir_cur_ != font_reg_) { TTF_CloseFont(font_choir_cur_); }
    font_choir_cur_ = nullptr;
    if (font_small_bold_ && font_small_bold_ != font_small_) { TTF_CloseFont(font_small_bold_); }
    font_small_bold_ = nullptr;
    if (font_small_) { TTF_CloseFont(font_small_); font_small_ = nullptr; }
    if (font_bold_ && font_bold_ != font_reg_) { TTF_CloseFont(font_bold_); }
    font_bold_ = nullptr;
    if (font_reg_) { TTF_CloseFont(font_reg_); font_reg_ = nullptr; }
    if (gl_ctx_) { SDL_GL_DestroyContext(gl_ctx_); gl_ctx_ = nullptr; }
    if (cursor_move_) { SDL_DestroyCursor(cursor_move_); cursor_move_ = nullptr; }
    if (cursor_ew_resize_) { SDL_DestroyCursor(cursor_ew_resize_); cursor_ew_resize_ = nullptr; }
    if (cursor_default_) { SDL_DestroyCursor(cursor_default_); cursor_default_ = nullptr; }
    if (window_) { SDL_DestroyWindow(window_); window_ = nullptr; }
    TTF_Quit();
}

void WorkbenchUI::attach(Session* session, std::mutex* sess_mutex, AudioPreviewEngine* audio) {
    session_ = session;
    sess_mutex_ = sess_mutex;
    audio_ = audio;
    if (audio_ && audio_->has_sing_zoom_override()) {
        sg_zoom_bars_ = std::clamp(audio_->sing_zoom_bars(), 0.5f, 12.0f);
    } else if (session_) {
        sg_zoom_bars_ = std::clamp(session_->vocal_guide.zoom_bars, 0.5f, 12.0f);
    }
    int64_t total = total_timeline_samples();
    if (total > 0) {
        view_start_samp_ = 0.0;
        view_end_samp_ = static_cast<double>(total);
    }
}

void WorkbenchUI::set_status(const std::string& msg) {
    std::lock_guard<std::mutex> lk(status_mutex_);
    status_msg_ = msg;
}

std::string WorkbenchUI::get_status() const {
    std::lock_guard<std::mutex> lk(status_mutex_);
    return status_msg_;
}

void WorkbenchUI::notify_take_captured(const std::string& summary_toast) {
    std::lock_guard<std::mutex> lk(toast_mutex_);
    coach_toast_ = summary_toast;
    coach_toast_until_ms_ = SDL_GetTicks() + 8500ULL;
}

void SDLCALL WorkbenchUI::on_backing_dialog_cb(void* userdata, const char* const* filelist, int /*filter*/) {
    auto* self = static_cast<WorkbenchUI*>(userdata);
    if (!self || !filelist || !filelist[0]) return;
    std::lock_guard<std::mutex> lk(self->dialog_mutex_);
    self->pending_backing_file_ = filelist[0];
}

void SDLCALL WorkbenchUI::on_import_takes_dialog_cb(void* userdata, const char* const* filelist, int /*filter*/) {
    auto* self = static_cast<WorkbenchUI*>(userdata);
    if (!self || !filelist) return;
    std::vector<std::string> files;
    for (int i = 0; filelist[i] != nullptr; ++i) {
        if (filelist[i][0] != '\0') files.emplace_back(filelist[i]);
    }
    if (files.empty()) return;
    std::lock_guard<std::mutex> lk(self->dialog_mutex_);
    self->pending_import_take_files_ = std::move(files);
}

void SDLCALL WorkbenchUI::on_guide_audio_dialog_cb(void* userdata, const char* const* filelist, int /*filter*/) {
    auto* self = static_cast<WorkbenchUI*>(userdata);
    if (!self || !filelist || !filelist[0]) return;
    std::lock_guard<std::mutex> lk(self->dialog_mutex_);
    self->pending_guide_audio_file_ = filelist[0];
}

std::string WorkbenchUI::resolve_hosted_or_selected_track_name() const {
    if (audio_ && audio_->shared_sync()) {
        const AlignSharedSync* shm = audio_->shared_sync();
        char buf[128]{};
        std::memcpy(buf, shm->track_name, sizeof(buf) - 1);
        buf[sizeof(buf) - 1] = '\0';
        if (buf[0] != '\0') return std::string(buf);
    }
    return "__selected__";
}

void WorkbenchUI::sync_shm_session_path(const std::string& path) {
    if (audio_ && audio_->shared_sync()) {
        AlignSharedSync* shm = audio_->shared_sync();
        std::snprintf(shm->session_path, sizeof(shm->session_path), "%s", path.c_str());
    }
}

bool WorkbenchUI::load_backing_file(const std::string& path, bool sync_now) {
    if (!session_ || !sess_mutex_ || path.empty()) return false;
    if (sync_now) {
        std::string err;
        bool ok = false;
        bool want_follow = false;
        std::vector<float> mono_probe;
        {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            ok = load_backing_track(*session_, path, &err);
            if (ok) {
                want_follow = session_->follow_daw_key;
                if (want_follow) mono_probe = session_->backing_audio;
            }
        }
        if (ok) {
            std::string key_suffix;
            if (want_follow && !mono_probe.empty()) {
                int32_t live_rpc = 0, live_sk = 0;
                if (!query_bitwig_key(live_rpc, live_sk, 200)) {
                    int32_t det_rpc = 0, det_sk = 0;
                    if (detect_key_from_audio(mono_probe, SAMPLE_RATE, det_rpc, det_sk)) {
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        if (session_->follow_daw_key) {
                            session_->key_root_pc = std::clamp(det_rpc, 0, 11);
                            session_->scale_kind = std::clamp(det_sk, 0, 7);
                            sg_chart_dirty_ = true;
                            key_suffix = std::string(" · Auto Key -> ") + note_name_pc(session_->key_root_pc) +
                                         " " + scale_name(session_->scale_kind);
                        }
                    }
                }
            }
            double total = static_cast<double>(std::max<int64_t>(SAMPLE_RATE * 4, total_timeline_samples()));
            if (view_end_samp_ < total) view_end_samp_ = total;
            if (audio_) {
                audio_->bump_session_audio_gen();
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                audio_->publish_playback_snapshot(*session_);
            }
            set_status("Loaded Backing Reference Bed: " + fs::path(path).filename().string() + key_suffix + " (muted from export).");
        } else {
            set_status("Failed to load Backing Bed: " + (err.empty() ? path : err));
        }
        return ok;
    }
    bool want_follow = true;
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        want_follow = session_->follow_daw_key;
    }
    return start_async_job("Loading backing bed", [this, path, want_follow](AsyncJobState& js) -> std::function<void()> {
        std::vector<float> bl, br;
        std::string err;
        bool ok = load_audio_file_stereo_48k(path, bl, br, &err);
        if (!ok || js.cancel_requested.load(std::memory_order_acquire)) {
            return [this, ok, err, path]() {
                if (!ok) set_status("Failed to load Backing Bed: " + (err.empty() ? path : err));
            };
        }
        js.progress.store(0.8f, std::memory_order_release);
        std::vector<float> mono(bl.size(), 0.0f);
        for (size_t i = 0; i < bl.size(); ++i) mono[i] = 0.5f * (bl[i] + (i < br.size() ? br[i] : bl[i]));
        std::string h16 = compute_audio_sha256_16(mono);
        bool detected_key = false;
        int32_t det_rpc = 0, det_sk = 0;
        if (want_follow && !mono.empty()) {
            int32_t live_rpc = 0, live_sk = 0;
            if (!query_bitwig_key(live_rpc, live_sk, 200)) {
                detected_key = detect_key_from_audio(mono, SAMPLE_RATE, det_rpc, det_sk);
            }
        }
        return [this, path, h16, detected_key, det_rpc, det_sk,
                bl = std::move(bl), br = std::move(br), mono = std::move(mono)]() mutable {
            std::string key_suffix;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                session_->backing_path = path;
                session_->backing_l = std::move(bl);
                session_->backing_r = std::move(br);
                session_->backing_audio = std::move(mono);
                session_->backing_hash_16 = h16;
                session_->backing_muted = false;
                if (detected_key && session_->follow_daw_key) {
                    session_->key_root_pc = std::clamp(det_rpc, 0, 11);
                    session_->scale_kind = std::clamp(det_sk, 0, 7);
                    re_render_take_idx_ = session_->selected_take_idx;
                    needs_re_render_take_ = true;
                    key_suffix = std::string(" · Auto Key -> ") + note_name_pc(session_->key_root_pc) +
                                 " " + scale_name(session_->scale_kind);
                }
                if (audio_) {
                    audio_->bump_session_audio_gen();
                    audio_->publish_playback_snapshot(*session_);
                }
            }
            double total = static_cast<double>(std::max<int64_t>(SAMPLE_RATE * 4, total_timeline_samples()));
            if (view_end_samp_ < total) view_end_samp_ = total;
            sg_chart_dirty_ = true;
            set_status("Loaded Backing Reference Bed: " + fs::path(path).filename().string() + key_suffix + " (muted from export).");
        };
    });
}

bool WorkbenchUI::save_session() {
    if (!session_ || !sess_mutex_) return false;
    std::string path;
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        path = session_->session_file;
        if (path.empty()) {
            if (!session_->project_dir.empty()) {
                fs::path dir = fs::path(session_->project_dir) / "recordings" / "nova-align";
                std::error_code ec;
                fs::create_directories(dir, ec);
                path = (dir / "session.novaalign").string();
            } else {
                path = "/tmp/nova-align-session.novaalign";
            }
        }
        std::error_code ec;
        if (fs::path(path).has_parent_path()) {
            fs::create_directories(fs::path(path).parent_path(), ec);
        }
        std::string err;
        if (!save_session_json(*session_, path, &err)) {
            set_status("Save failed: " + (err.empty() ? path : err));
            return false;
        }
        session_->session_file = path;
    }
    sync_shm_session_path(path);
    set_status("Saved session -> " + fs::path(path).filename().string() + " (synced to CLAP state).");
    return true;
}

bool WorkbenchUI::reload_session() {
    if (!session_ || !sess_mutex_) return false;
    std::string path;
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        path = session_->session_file;
    }
    if (path.empty() && audio_ && audio_->shared_sync() && audio_->shared_sync()->session_path[0] != '\0') {
        path = audio_->shared_sync()->session_path;
    }
    if (path.empty()) {
        path = "/tmp/nova-align-session.novaalign";
    }
    if (!fs::exists(path)) {
        set_status("No saved session found at " + path);
        return false;
    }
    std::string err;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        ok = load_session_json(*session_, path, &err);
        if (ok) session_->session_file = path;
    }
    if (ok) {
        sync_shm_session_path(path);
        if (session_) {
            sg_zoom_bars_ = std::clamp(session_->vocal_guide.zoom_bars, 0.5f, 12.0f);
        }
        view_start_samp_ = 0.0;
        view_end_samp_ = static_cast<double>(std::max<int64_t>(SAMPLE_RATE * 4, total_timeline_samples()));
        selected_blob_idx_ = -1;
        selected_chord_idx_ = -1;
        selected_chord_note_idx_ = -1;
        undo_stack_.clear();
        redo_stack_.clear();
        sg_undo_stack_.clear();
        sg_selected_notes_.clear();
        if (audio_) {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            audio_->set_capture_mode(session_->capture_mode);
            audio_->bump_session_audio_gen();
            audio_->publish_playback_snapshot(*session_);
        }
        set_status("Reloaded session: " + fs::path(path).filename().string());
    } else {
        set_status("Reload failed: " + (err.empty() ? path : err));
    }
    return ok;
}

bool WorkbenchUI::export_selected_midi() {
    if (!session_ || !sess_mutex_) return false;
    std::lock_guard<std::mutex> lk(*sess_mutex_);
    if (session_->takes.empty()) {
        set_status("Load a vocal or guitar take before exporting MIDI.");
        return false;
    }
    int idx = session_->selected_take_idx;
    if (idx < 0 || idx >= static_cast<int>(session_->takes.size())) idx = 0;

    std::string out_path;
    BitwigResult r = export_midi_to_bitwig(*session_, idx, &out_path);
    set_status(r.message.empty()
               ? (r.ok ? ("Exported MIDI -> " + fs::path(out_path).filename().string())
                       : "MIDI export failed.")
               : r.message);
    return r.ok;
}

bool WorkbenchUI::delete_take_at(int idx) {
    if (!session_) return false;
    std::string del_name;
    auto do_delete = [&]() -> bool {
        if (idx < 0 || idx >= static_cast<int>(session_->takes.size())) return false;
        Take deleted = std::move(session_->takes[static_cast<size_t>(idx)]);
        del_name = deleted.name;
        const bool was_guide = deleted.is_guide;
        deleted_takes_undo_.push_back(std::move(deleted));
        while (deleted_takes_undo_.size() > 16) {
            deleted_takes_undo_.erase(deleted_takes_undo_.begin());
        }
        session_->takes.erase(session_->takes.begin() + idx);

        auto remap_undo = [idx](std::vector<UndoEntry>& st) {
            std::vector<UndoEntry> kept;
            kept.reserve(st.size());
            for (auto& e : st) {
                if (e.take_idx == idx) continue;
                if (e.take_idx > idx) --e.take_idx;
                kept.push_back(std::move(e));
            }
            st.swap(kept);
        };
        remap_undo(undo_stack_);
        remap_undo(redo_stack_);

        if (session_->takes.empty()) {
            session_->selected_take_idx = -1;
            session_->comp_slices.clear();
            session_->comp_enabled = false;
            session_->comp_solo = false;
            session_->master_comp_audio.clear();
            for (auto& lc : session_->comp_by_layer) {
                lc.slices.clear();
                lc.comp_enabled = false;
                lc.rendered_audio.clear();
            }
        } else {
            if (session_->selected_take_idx == idx) {
                session_->selected_take_idx = std::min(idx, static_cast<int>(session_->takes.size()) - 1);
            } else if (session_->selected_take_idx > idx) {
                --session_->selected_take_idx;
            }
            remap_comp_slices_after_delete(session_->comp_slices, idx);
            for (auto& lc : session_->comp_by_layer) {
                remap_comp_slices_after_delete(lc.slices, idx);
            }
            if (was_guide) {
                auto_promote_best_guide_take(*session_);
            }
        }

        selected_blob_idx_ = -1;
        selected_chord_idx_ = -1;
        selected_chord_note_idx_ = -1;
        selected_breath_idx_ = -1;
        drag_pin_take_ = -1;
        drag_pin_idx_ = -1;
        if (take_ctx_menu_idx_ == idx) {
            take_ctx_menu_open_ = false;
            take_ctx_menu_idx_ = -1;
        } else if (take_ctx_menu_idx_ > idx) {
            --take_ctx_menu_idx_;
        }

        if (audio_) {
            audio_->bump_session_audio_gen();
            audio_->publish_playback_snapshot(*session_);
        }
        sg_chart_dirty_ = true;
        return true;
    };

    bool ok = false;
    if (sess_mutex_) {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        ok = do_delete();
    } else {
        ok = do_delete();
    }
    if (ok) {
        set_status("Deleted " + del_name + " (Ctrl+Z to restore).");
    }
    return ok;
}

int WorkbenchUI::clean_short_or_silent_takes(double min_sec, float min_peak) {
    if (!session_) return 0;
    int removed = 0;
    auto do_clean = [&]() {
        const int64_t min_samples = static_cast<int64_t>(std::max(0.0, min_sec) * SAMPLE_RATE);
        bool deleted_guide = false;
        for (int i = static_cast<int>(session_->takes.size()) - 1; i >= 0; --i) {
            const auto& tk = session_->takes[static_cast<size_t>(i)];
            auto [c0, c1] = active_clip_bounds_samples(tk);
            int64_t dur = std::max<int64_t>(0, c1 - c0);
            float peak = take_active_peak(tk);
            if (dur < min_samples || peak < min_peak) {
                Take deleted = std::move(session_->takes[static_cast<size_t>(i)]);
                if (deleted.is_guide) deleted_guide = true;
                deleted_takes_undo_.push_back(std::move(deleted));
                while (deleted_takes_undo_.size() > 16) {
                    deleted_takes_undo_.erase(deleted_takes_undo_.begin());
                }
                session_->takes.erase(session_->takes.begin() + i);

                auto remap_undo = [i](std::vector<UndoEntry>& st) {
                    std::vector<UndoEntry> kept;
                    kept.reserve(st.size());
                    for (auto& e : st) {
                        if (e.take_idx == i) continue;
                        if (e.take_idx > i) --e.take_idx;
                        kept.push_back(std::move(e));
                    }
                    st.swap(kept);
                };
                remap_undo(undo_stack_);
                remap_undo(redo_stack_);
                remap_comp_slices_after_delete(session_->comp_slices, i);
                for (auto& lc : session_->comp_by_layer) {
                    remap_comp_slices_after_delete(lc.slices, i);
                }
                if (session_->selected_take_idx == i) {
                    session_->selected_take_idx = -1;
                } else if (session_->selected_take_idx > i) {
                    --session_->selected_take_idx;
                }
                ++removed;
            }
        }
        if (removed > 0) {
            if (session_->takes.empty()) {
                session_->selected_take_idx = -1;
                session_->comp_slices.clear();
                session_->comp_enabled = false;
                session_->comp_solo = false;
                session_->master_comp_audio.clear();
                for (auto& lc : session_->comp_by_layer) {
                    lc.slices.clear();
                    lc.comp_enabled = false;
                    lc.rendered_audio.clear();
                }
            } else {
                if (session_->selected_take_idx < 0 ||
                    session_->selected_take_idx >= static_cast<int>(session_->takes.size())) {
                    session_->selected_take_idx = 0;
                }
                if (deleted_guide) {
                    auto_promote_best_guide_take(*session_);
                }
            }
            selected_blob_idx_ = -1;
            selected_chord_idx_ = -1;
            selected_chord_note_idx_ = -1;
            selected_breath_idx_ = -1;
            drag_pin_take_ = -1;
            drag_pin_idx_ = -1;
            take_ctx_menu_open_ = false;
            take_ctx_menu_idx_ = -1;
            if (audio_) {
                audio_->bump_session_audio_gen();
                audio_->publish_playback_snapshot(*session_);
            }
            sg_chart_dirty_ = true;
        }
    };

    if (sess_mutex_) {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        do_clean();
    } else {
        do_clean();
    }
    if (removed > 0) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "Cleaned %d short/silent take(s) (< %.1fs). Ctrl+Z to restore.", removed, min_sec);
        set_status(buf);
    } else {
        set_status("No short or silent takes found.");
    }
    return removed;
}

void WorkbenchUI::clear_all_solos() {
    if (!session_) return;
    auto do_clear = [&]() {
        for (auto& tk : session_->takes) tk.solo = false;
        session_->comp_solo = false;
        if (audio_) {
            audio_->bump_session_audio_gen();
            audio_->publish_playback_snapshot(*session_);
        }
    };
    if (sess_mutex_) {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        do_clear();
    } else {
        do_clear();
    }
    set_status("Cleared all solos — monitoring full unmuted mix.");
}

void WorkbenchUI::load_audio_files(const std::vector<std::string>& paths, bool sync_now) {
    if (!session_ || !sess_mutex_ || paths.empty()) return;

    struct LoadedTakesBatch {
        std::vector<Take> takes;
        bool detected_key = false;
        int32_t det_rpc = 0;
        int32_t det_sk = SCALE_MINOR;
    };

    auto decode_and_analyze = [](const std::vector<std::string>& in_paths, int32_t rpc, int32_t sk,
                                 bool want_follow, bool has_backing,
                                 std::atomic<bool>* cancel, std::atomic<float>* prog) -> LoadedTakesBatch {
        LoadedTakesBatch batch;
        for (size_t pi = 0; pi < in_paths.size(); ++pi) {
            if (cancel && cancel->load(std::memory_order_acquire)) return {};
            const auto& p = in_paths[pi];
            if (!fs::exists(p)) continue;
            std::string ext = fs::path(p).extension().string();
            for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (ext != ".wav" && ext != ".flac" && ext != ".aif" && ext != ".aiff" && ext != ".ogg") continue;
            Take tk;
            tk.source_wav_path = p;
            tk.name = fs::path(p).stem().string();
            std::string err;
            if (load_audio_file_mono_48k(p, tk.raw_audio, &err)) {
                tk.track_mode = auto_detect_track_mode(tk.raw_audio, tk.name);
                tk.audio_loaded = true;
                batch.takes.push_back(std::move(tk));
            }
            if (prog) prog->store(0.15f + 0.35f * static_cast<float>(pi + 1) / static_cast<float>(in_paths.size()), std::memory_order_release);
        }
        if (batch.takes.empty() || (cancel && cancel->load(std::memory_order_acquire))) return {};
        if (want_follow && !has_backing && !batch.takes.front().raw_audio.empty()) {
            int32_t live_rpc = 0, live_sk = 0;
            if (!query_bitwig_key(live_rpc, live_sk, 200)) {
                int32_t d_rpc = 0, d_sk = 0;
                if (detect_key_from_audio(batch.takes.front().raw_audio, SAMPLE_RATE, d_rpc, d_sk)) {
                    rpc = std::clamp(d_rpc, 0, 11);
                    sk = std::clamp(d_sk, 0, 7);
                    batch.detected_key = true;
                    batch.det_rpc = rpc;
                    batch.det_sk = sk;
                }
            }
        }
        std::vector<std::thread> workers;
        for (size_t i = 0; i < batch.takes.size(); ++i) {
            workers.emplace_back([&, i, rpc, sk]() { analyze_take(batch.takes[i], rpc, sk); });
        }
        for (auto& w : workers) w.join();
        if (prog) prog->store(0.95f, std::memory_order_release);
        return batch;
    };

    auto commit_takes = [this](LoadedTakesBatch&& batch) {
        if (batch.takes.empty()) return;
        static const float PALETTE[6][3] = {
            {0.00f, 0.88f, 1.00f},
            {0.20f, 0.94f, 0.68f},
            {1.00f, 0.68f, 0.18f},
            {0.72f, 0.50f, 1.00f},
            {1.00f, 0.42f, 0.62f},
            {0.35f, 0.78f, 1.00f},
        };
        size_t cnt = batch.takes.size();
        std::string key_suffix;
        {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            if (batch.detected_key && session_->follow_daw_key) {
                session_->key_root_pc = std::clamp(batch.det_rpc, 0, 11);
                session_->scale_kind = std::clamp(batch.det_sk, 0, 7);
                sg_chart_dirty_ = true;
                key_suffix = std::string(" · Auto Key -> ") + note_name_pc(session_->key_root_pc) +
                             " " + scale_name(session_->scale_kind);
            }
            bool had_guide = false;
            for (const auto& t : session_->takes) if (t.is_guide) had_guide = true;
            for (auto& tk : batch.takes) {
                tk.id = session_->next_take_id++;
                int ci = static_cast<int>(session_->takes.size()) % 6;
                tk.color_r = PALETTE[ci][0];
                tk.color_g = PALETTE[ci][1];
                tk.color_b = PALETTE[ci][2];
                if (!had_guide) {
                    tk.is_guide = true;
                    tk.sibilant_duck_db = 0.0f;
                    tk.breath_gain_db = 0.0f;
                    tk.match_guide_tail = false;
                    had_guide = true;
                }
                session_->takes.push_back(std::move(tk));
            }
            if (session_->selected_take_idx < 0 && !session_->takes.empty()) {
                session_->selected_take_idx = 0;
            }
            if (audio_) {
                audio_->bump_session_audio_gen();
                audio_->publish_playback_snapshot(*session_);
            }
        }
        view_start_samp_ = 0.0;
        view_end_samp_ = static_cast<double>(std::max<int64_t>(SAMPLE_RATE * 4, total_timeline_samples()));
        set_status("Loaded " + std::to_string(cnt) + " take(s)" + key_suffix +
                   ". Click ALIGN ALL or double-click a lane to add warp pins.");
    };

    int32_t rpc = 0, sk = SCALE_MINOR;
    bool want_follow = true;
    bool has_backing = false;
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        rpc = session_->key_root_pc;
        sk = session_->scale_kind;
        want_follow = session_->follow_daw_key;
        has_backing = !session_->backing_audio.empty();
    }
    if (sync_now) {
        auto loaded = decode_and_analyze(paths, rpc, sk, want_follow, has_backing, nullptr, nullptr);
        commit_takes(std::move(loaded));
        return;
    }
    start_async_job("Loading & analyzing audio",
                    [paths, rpc, sk, want_follow, has_backing, decode_and_analyze, commit_takes](AsyncJobState& js) -> std::function<void()> {
        auto loaded = decode_and_analyze(paths, rpc, sk, want_follow, has_backing, &js.cancel_requested, &js.progress);
        return [commit_takes, l = std::move(loaded)]() mutable {
            commit_takes(std::move(l));
        };
    });
}

WorkbenchUI::UndoEntry WorkbenchUI::capture_undo_entry(int take_idx) const {
    UndoEntry e;
    if (!session_ || take_idx < 0 || take_idx >= static_cast<int>(session_->takes.size())) return e;
    const auto& tk = session_->takes[take_idx];
    e.take_idx = take_idx;
    e.blobs = tk.blobs;
    e.breaths = tk.breaths;
    e.pins = tk.warp_pins;
    e.chords = tk.chords;
    e.consonant_tightness = tk.consonant_tightness;
    e.vowel_tightness = tk.vowel_tightness;
    e.sibilant_duck_db = tk.sibilant_duck_db;
    e.breath_gain_db = tk.breath_gain_db;
    e.match_guide_tail = tk.match_guide_tail;
    e.pitch_correct_pct = tk.pitch_correct_pct;
    e.pitch_drift_pct = tk.pitch_drift_pct;
    e.pitch_transition_pct = tk.pitch_transition_pct;
    e.vibrato_scale_pct = tk.vibrato_scale_pct;
    e.vib_add_depth_c = tk.vib_add_depth_c;
    e.formant_shift_st = tk.formant_shift_st;
    e.auto_formant_harmony = tk.auto_formant_harmony;
    e.harmony_mode = tk.harmony_mode;
    e.transient_snap_pct = tk.transient_snap_pct;
    e.custom_transient_snap = tk.custom_transient_snap;
    e.global_transient_snap_pct = session_->global_transient_snap_pct;
    return e;
}

void WorkbenchUI::apply_undo_entry(const UndoEntry& e) {
    if (!session_ || e.take_idx < 0 || e.take_idx >= static_cast<int>(session_->takes.size())) return;
    auto& tk = session_->takes[e.take_idx];
    tk.blobs = e.blobs;
    tk.breaths = e.breaths;
    tk.warp_pins = e.pins;
    tk.chords = e.chords;
    tk.consonant_tightness = e.consonant_tightness;
    tk.vowel_tightness = e.vowel_tightness;
    tk.sibilant_duck_db = e.sibilant_duck_db;
    tk.breath_gain_db = e.breath_gain_db;
    tk.match_guide_tail = e.match_guide_tail;
    tk.pitch_correct_pct = e.pitch_correct_pct;
    tk.pitch_drift_pct = e.pitch_drift_pct;
    tk.pitch_transition_pct = e.pitch_transition_pct;
    tk.vibrato_scale_pct = e.vibrato_scale_pct;
    tk.vib_add_depth_c = e.vib_add_depth_c;
    tk.formant_shift_st = e.formant_shift_st;
    tk.auto_formant_harmony = e.auto_formant_harmony;
    tk.harmony_mode = e.harmony_mode;
    tk.transient_snap_pct = e.transient_snap_pct;
    tk.custom_transient_snap = e.custom_transient_snap;
    session_->global_transient_snap_pct = e.global_transient_snap_pct;
    sync_transient_snap_context(*session_);
    compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
    re_render_take_idx_ = e.take_idx;
    needs_re_render_take_ = true;
    if (audio_) audio_->bump_session_audio_gen();
}

void WorkbenchUI::push_undo_snapshot(int take_idx) {
    if (!session_) return;
    int ti = (take_idx >= 0) ? take_idx : session_->selected_take_idx;
    if (ti < 0 || ti >= static_cast<int>(session_->takes.size())) return;
    undo_stack_.push_back(capture_undo_entry(ti));
    if (undo_stack_.size() > 48) undo_stack_.erase(undo_stack_.begin());
    redo_stack_.clear();
}

namespace {

std::string ui_json_esc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) >= 0x20) out.push_back(c);
                break;
        }
    }
    return out;
}

std::string ui_jstr(const std::string& body, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return "";
    size_t col = body.find(':', p + pat.size());
    if (col == std::string::npos) return "";
    size_t q0 = body.find('"', col + 1);
    if (q0 == std::string::npos) return "";
    std::string out;
    for (size_t i = q0 + 1; i < body.size(); ++i) {
        char c = body[i];
        if (c == '\\' && i + 1 < body.size()) {
            char nx = body[++i];
            if (nx == 'n') out.push_back('\n');
            else if (nx == 't') out.push_back('\t');
            else out.push_back(nx);
        } else if (c == '"') {
            break;
        } else {
            out.push_back(c);
        }
    }
    return out;
}

double ui_jnum(const std::string& body, const std::string& key, double def = 0.0) {
    std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return def;
    size_t col = body.find(':', p + pat.size());
    if (col == std::string::npos) return def;
    size_t i = col + 1;
    while (i < body.size() && (body[i] == ' ' || body[i] == '\t')) ++i;
    try {
        size_t idx = 0;
        double v = std::stod(body.substr(i), &idx);
        return (idx > 0) ? v : def;
    } catch (...) {
        return def;
    }
}

bool ui_jbool(const std::string& body, const std::string& key, bool def = false) {
    std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return def;
    size_t col = body.find(':', p + pat.size());
    if (col == std::string::npos) return def;
    size_t i = col + 1;
    while (i < body.size() && (body[i] == ' ' || body[i] == '\t')) ++i;
    if (body.compare(i, 4, "true") == 0) return true;
    if (body.compare(i, 5, "false") == 0) return false;
    return def;
}

bool ui_run_pipe_cmd(const std::string& py_bin, const std::string& script_path,
                     const std::string& arg_flag, const std::string& stdin_json,
                     std::string& stdout_out) {
    stdout_out.clear();
    int in_fd[2]{-1, -1};
    int out_fd[2]{-1, -1};
    if (::pipe(in_fd) != 0) return false;
    if (::pipe(out_fd) != 0) {
        ::close(in_fd[0]);
        ::close(in_fd[1]);
        return false;
    }
    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_fd[0]); ::close(in_fd[1]);
        ::close(out_fd[0]); ::close(out_fd[1]);
        return false;
    }
    if (pid == 0) {
        ::dup2(in_fd[0], STDIN_FILENO);
        ::dup2(out_fd[1], STDOUT_FILENO);
        ::close(in_fd[0]); ::close(in_fd[1]);
        ::close(out_fd[0]); ::close(out_fd[1]);
        const char* argv[] = {py_bin.c_str(), script_path.c_str(), arg_flag.c_str(), nullptr};
        ::execv(py_bin.c_str(), const_cast<char* const*>(argv));
        ::_exit(127);
    }
    ::close(in_fd[0]);
    ::close(out_fd[1]);
    // Write stdin payload
    size_t off = 0;
    while (off < stdin_json.size()) {
        ssize_t n = ::write(in_fd[1], stdin_json.data() + off, stdin_json.size() - off);
        if (n <= 0) break;
        off += static_cast<size_t>(n);
    }
    ::close(in_fd[1]);
    // Read stdout payload
    char buf[4096];
    for (;;) {
        ssize_t n = ::read(out_fd[0], buf, sizeof(buf));
        if (n <= 0) break;
        stdout_out.append(buf, static_cast<size_t>(n));
    }
    ::close(out_fd[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

bool ui_find_singing_guide_env(std::string& out_py, std::string& out_script) {
    out_py.clear();
    out_script.clear();
    std::vector<fs::path> roots;
    if (const char* er = std::getenv("NOVA_REPO_ROOT"); er && er[0]) roots.emplace_back(er);
    if (const char* hm = std::getenv("HOME"); hm && hm[0]) roots.push_back(fs::path(hm) / "Work" / "nova");
    for (const auto& r : roots) {
        fs::path sc = r / "daemon" / "singing_guide.py";
        if (!fs::is_regular_file(sc)) continue;
        // Prefer .venv-ai (in-process Praat + edge_tts fast path!)
        fs::path py_ai = r / ".venv-ai" / "bin" / "python";
        fs::path py_std = r / ".venv" / "bin" / "python";
        if (fs::is_regular_file(py_ai)) out_py = py_ai.string();
        else if (fs::is_regular_file(py_std)) out_py = py_std.string();
        else continue;
        out_script = sc.string();
        return true;
    }
    return false;
}

std::set<int> diff_guide_phrase_indices(const VocalGuide& before, const VocalGuide& after) {
    std::set<int> changed;
    const VocalLayer* la = before.active_layer();
    const VocalLayer* lb = after.active_layer();
    if (!lb) return changed;
    if (!la || la->phrases.size() != lb->phrases.size()) {
        for (int i = 0; i < static_cast<int>(lb->phrases.size()); ++i) changed.insert(i);
        return changed;
    }
    for (size_t pi = 0; pi < lb->phrases.size(); ++pi) {
        const auto& pa = la->phrases[pi];
        const auto& pb = lb->phrases[pi];
        if (pa.lyric_display != pb.lyric_display || pa.syllables.size() != pb.syllables.size()) {
            changed.insert(static_cast<int>(pi));
            continue;
        }
        for (size_t si = 0; si < pb.syllables.size(); ++si) {
            const auto& sa = pa.syllables[si];
            const auto& sb = pb.syllables[si];
            if (sa.text != sb.text ||
                std::fabs(sa.p_center_beat - sb.p_center_beat) > 1e-4 ||
                std::fabs(sa.duration_beats - sb.duration_beats) > 1e-4 ||
                std::fabs(sa.midi_pitch - sb.midi_pitch) > 1e-3f ||
                std::fabs(sa.glide_ms - sb.glide_ms) > 0.1f ||
                std::fabs(sa.drift_pct - sb.drift_pct) > 0.1f ||
                sa.vibrato_target != sb.vibrato_target ||
                std::fabs(sa.vibrato_depth_cents - sb.vibrato_depth_cents) > 0.1f ||
                std::fabs(sa.vibrato_rate_hz - sb.vibrato_rate_hz) > 0.05f ||
                sa.stress != sb.stress ||
                sa.is_melisma != sb.is_melisma) {
                changed.insert(static_cast<int>(pi));
                break;
            }
        }
    }
    return changed;
}

} // namespace

void WorkbenchUI::queue_sg_preview(int phrase_idx, int syl_idx, float target_midi, float base_midi_override) {
    pending_sg_preview_ = true;
    pending_sg_preview_pi_ = phrase_idx;
    pending_sg_preview_si_ = syl_idx;
    pending_sg_preview_midi_ = target_midi;
    pending_sg_preview_base_midi_ = base_midi_override;
}

void WorkbenchUI::queue_tone_preview(float target_midi, const std::string& vowel_hint, int duration_ms) {
    pending_tone_preview_ = true;
    pending_tone_preview_midi_ = target_midi;
    pending_tone_preview_vowel_ = vowel_hint;
    pending_tone_preview_ms_ = duration_ms;
}

bool WorkbenchUI::start_resynth_worker_locked(const std::string& py_bin, const std::string& script_path) {
    stop_resynth_worker_locked();
    int in_fd[2]{-1, -1};
    int out_fd[2]{-1, -1};
    if (::pipe(in_fd) != 0) return false;
    if (::pipe(out_fd) != 0) {
        ::close(in_fd[0]);
        ::close(in_fd[1]);
        return false;
    }
    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_fd[0]); ::close(in_fd[1]);
        ::close(out_fd[0]); ::close(out_fd[1]);
        return false;
    }
    if (pid == 0) {
        ::dup2(in_fd[0], STDIN_FILENO);
        ::dup2(out_fd[1], STDOUT_FILENO);
        ::close(in_fd[0]); ::close(in_fd[1]);
        ::close(out_fd[0]); ::close(out_fd[1]);
        char* argv[] = {
            const_cast<char*>(py_bin.c_str()),
            const_cast<char*>(script_path.c_str()),
            const_cast<char*>("--resynth-loop"),
            nullptr
        };
        ::execvp(py_bin.c_str(), argv);
        ::_exit(127);
    }
    ::close(in_fd[0]);
    ::close(out_fd[1]);
    resynth_pid_ = pid;
    resynth_in_fd_ = in_fd[1];
    resynth_out_fd_ = out_fd[0];
    resynth_py_bin_ = py_bin;
    resynth_script_path_ = script_path;
    return true;
}

void WorkbenchUI::stop_resynth_worker_locked() {
    if (resynth_in_fd_ >= 0) { ::close(resynth_in_fd_); resynth_in_fd_ = -1; }
    if (resynth_out_fd_ >= 0) { ::close(resynth_out_fd_); resynth_out_fd_ = -1; }
    if (resynth_pid_ > 0) {
        pid_t pid = resynth_pid_;
        resynth_pid_ = -1;
        ::kill(pid, SIGTERM);
        int status = 0;
        bool reaped = false;
        for (int i = 0; i < 15; ++i) {
            pid_t r = ::waitpid(pid, &status, WNOHANG);
            if (r == pid || r < 0) { reaped = true; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        if (!reaped) {
            ::kill(pid, SIGKILL);
            ::waitpid(pid, &status, 0);
        }
    }
}

void WorkbenchUI::stop_resynth_worker() {
    std::lock_guard<std::mutex> lk(resynth_pipe_mutex_);
    stop_resynth_worker_locked();
}

bool WorkbenchUI::run_resynth_request_warm(const std::string& py_bin, const std::string& script_path,
                                           const std::string& req_json, std::string& resp_out) {
    resp_out.clear();
    std::lock_guard<std::mutex> lk(resynth_pipe_mutex_);
    if (shutting_down_.load(std::memory_order_acquire)) return false;

    auto ensure_alive = [&]() -> bool {
        if (resynth_pid_ > 0 && resynth_in_fd_ >= 0 && resynth_out_fd_ >= 0 &&
            resynth_py_bin_ == py_bin && resynth_script_path_ == script_path) {
            int status = 0;
            pid_t r = ::waitpid(resynth_pid_, &status, WNOHANG);
            if (r == 0) return true;
        }
        return start_resynth_worker_locked(py_bin, script_path);
    };

    if (!ensure_alive()) return false;

    std::string line = req_json;
    for (char& c : line) {
        if (c == '\n' || c == '\r') c = ' ';
    }
    line.push_back('\n');

    size_t off = 0;
    while (off < line.size()) {
        struct pollfd pfd{};
        pfd.fd = resynth_in_fd_;
        pfd.events = POLLOUT;
        int pr = ::poll(&pfd, 1, 2000);
        if (pr <= 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
            stop_resynth_worker_locked();
            return false;
        }
        ssize_t n = ::write(resynth_in_fd_, line.data() + off, line.size() - off);
        if (n <= 0) {
            stop_resynth_worker_locked();
            return false;
        }
        off += static_cast<size_t>(n);
    }

    char buf[4096];
    const uint64_t deadline_ms = SDL_GetTicks() + 15000u;
    for (;;) {
        if (shutting_down_.load(std::memory_order_acquire)) {
            stop_resynth_worker_locked();
            return false;
        }
        uint64_t now_ms = SDL_GetTicks();
        if (now_ms >= deadline_ms) {
            stop_resynth_worker_locked();
            return false;
        }
        int wait_ms = static_cast<int>(std::min<uint64_t>(250u, deadline_ms - now_ms));
        struct pollfd pfd{};
        pfd.fd = resynth_out_fd_;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, wait_ms);
        if (pr == 0) continue;
        if (pr < 0) {
            stop_resynth_worker_locked();
            return false;
        }
        ssize_t n = ::read(resynth_out_fd_, buf, sizeof(buf));
        if (n <= 0) {
            stop_resynth_worker_locked();
            return false;
        }
        resp_out.append(buf, static_cast<size_t>(n));
        size_t nl = resp_out.find('\n');
        if (nl != std::string::npos) {
            resp_out.resize(nl);
            return !resp_out.empty();
        }
        if (resp_out.size() > 1024u * 1024u) {
            stop_resynth_worker_locked();
            return false;
        }
    }
}

void WorkbenchUI::mark_sg_phrase_dirty(int phrase_idx) {
    if (phrase_idx < 0) return;
    sg_dirty_phrases_.insert(phrase_idx);
    sg_dirty_since_ms_ = SDL_GetTicks();
    sg_needs_phrase_resynth_ = true;
}

void WorkbenchUI::mark_sg_selected_phrases_dirty() {
    for (const auto& r : sg_selected_notes_) {
        if (r.phrase_idx >= 0) sg_dirty_phrases_.insert(r.phrase_idx);
    }
    if (sg_dirty_phrases_.empty() && session_) {
        if (const VocalLayer* l = session_->vocal_guide.active_layer()) {
            for (int pi = 0; pi < static_cast<int>(l->phrases.size()); ++pi) {
                sg_dirty_phrases_.insert(pi);
            }
        }
    }
    if (!sg_dirty_phrases_.empty()) {
        sg_dirty_since_ms_ = SDL_GetTicks();
        sg_needs_phrase_resynth_ = true;
    }
}

void WorkbenchUI::queue_bw_section_punch(const std::string& track_name, bool ensure_guide_track,
                                         const std::string& wav_path, double start_beat, double len_beats) {
    if (wav_path.empty()) return;
    {
        std::lock_guard<std::mutex> lk(bw_punch_mutex_);
        pending_bw_punch_ = {true, track_name, ensure_guide_track, wav_path, start_beat, std::max(0.5, len_beats)};
    }
    bw_punch_retry_ms_ = 0;
}

void WorkbenchUI::poll_sg_background_resynth() {
    const uint64_t now_ms = SDL_GetTicks();

    // 1. Flush any deferred in-place Bitwig section punch once Bitwig playback stops
    bool has_punch = false;
    {
        std::lock_guard<std::mutex> lk(bw_punch_mutex_);
        has_punch = pending_bw_punch_.active;
    }
    if (has_punch && (!audio_ || !audio_->bw_playing()) && now_ms >= bw_punch_retry_ms_) {
        PendingBwPunch p;
        {
            std::lock_guard<std::mutex> lk(bw_punch_mutex_);
            p = pending_bw_punch_;
            pending_bw_punch_.active = false;
        }
        bw_punch_retry_ms_ = now_ms + 450u;
        std::thread([this, p]() {
            BitwigResult r = punch_section_wav_in_place_to_bitwig(
                p.track_name, p.ensure_guide_track, p.wav_path, p.start_beat, p.len_beats);
            if (!r.ok && r.message == "DEFERRED_WHILE_PLAYING") {
                std::lock_guard<std::mutex> lk(bw_punch_mutex_);
                if (!pending_bw_punch_.active) pending_bw_punch_ = p;
                return;
            }
            if (!r.message.empty()) set_status(r.message);
        }).detach();
    }

    // 2. Dispatch debounced (<160 ms after drag/edit release, or immediate 0ms when sg_dirty_since_ms_ == 0) background phrase resynthesis
    if (!sg_needs_phrase_resynth_ || mouse_down_ || sg_dirty_phrases_.empty()) return;
    if (sg_dirty_since_ms_ != 0u && (now_ms - sg_dirty_since_ms_) < 160u) return;
    if (!session_ || !sess_mutex_ || shutting_down_.load(std::memory_order_acquire)) return;

    std::string py_bin, script_path;
    if (!ui_find_singing_guide_env(py_bin, script_path)) {
        sg_needs_phrase_resynth_ = false;
        sg_dirty_phrases_.clear();
        return;
    }

    std::string vid, lid, existing_wav, v3_json;
    std::vector<int> p_idxs(sg_dirty_phrases_.begin(), sg_dirty_phrases_.end());
    double sess_bpm = 128.0;
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        const VocalVariation* v = session_->vocal_guide.active_variation();
        const VocalLayer* l = session_->vocal_guide.active_layer();
        if (!v || !l || l->phrases.empty()) {
            sg_needs_phrase_resynth_ = false;
            sg_dirty_phrases_.clear();
            return;
        }
        if (l->id != "lead" && l->role != "lead") {
            // Keep synth tones on harmony/stutter layers per design
            sg_needs_phrase_resynth_ = false;
            sg_dirty_phrases_.clear();
            return;
        }
        vid = v->id;
        lid = l->id;
        existing_wav = l->guide_vocal_path;
        sess_bpm = session_->bpm;
        v3_json = serialize_session_v3_json(*session_, false);
    }

    sg_needs_phrase_resynth_ = false;
    sg_dirty_phrases_.clear();
    const uint64_t ticket = sg_resynth_ticket_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    sg_resynth_busy_.store(true, std::memory_order_release);

    std::ostringstream req;
    req << "{\"v3\":" << v3_json
        << ",\"phrase_indices\":[";
    for (size_t i = 0; i < p_idxs.size(); ++i) {
        if (i > 0) req << ",";
        req << p_idxs[i];
    }
    req << "],\"variation_id\":\"" << ui_json_esc(vid)
        << "\",\"layer_id\":\"" << ui_json_esc(lid)
        << "\",\"existing_wav_path\":\"" << ui_json_esc(existing_wav) << "\"}";

    const bool punch_bw = auto_punch_bitwig_;
    std::string req_str = req.str();
    resynth_threads_active_.fetch_add(1, std::memory_order_acq_rel);
    std::thread([this, py_bin, script_path, req_str = std::move(req_str), vid, lid, ticket, sess_bpm, punch_bw]() {
        struct ActiveGuard {
            std::atomic<int>& c;
            ~ActiveGuard() { c.fetch_sub(1, std::memory_order_acq_rel); }
        } guard{resynth_threads_active_};

        std::string resp;
        bool ok = run_resynth_request_warm(py_bin, script_path, req_str, resp);
        if (!ok || resp.empty()) {
            // Automatic fallback to one-shot --resynth-stdin if persistent pipe failed
            if (!shutting_down_.load(std::memory_order_acquire)) {
                ok = ui_run_pipe_cmd(py_bin, script_path, "--resynth-stdin", req_str, resp);
            }
        }
        if (shutting_down_.load(std::memory_order_acquire)) {
            sg_resynth_busy_.store(false, std::memory_order_release);
            return;
        }
        if (ticket != sg_resynth_ticket_.load(std::memory_order_acquire)) {
            return;
        }
        sg_resynth_busy_.store(false, std::memory_order_release);
        if (!ok || resp.empty() || !ui_jbool(resp, "ok", false)) {
            return;
        }
        std::string wav_path = ui_jstr(resp, "wav_path");
        double start_beat = ui_jnum(resp, "start_beat", 0.0);
        double wav_bpm = ui_jnum(resp, "bpm", sess_bpm);
        double elapsed_ms = ui_jnum(resp, "elapsed_ms", 0.0);
        std::string phrase_wav = ui_jstr(resp, "phrase_wav_path");
        double p_start = ui_jnum(resp, "phrase_start_beat", 0.0);
        double p_len = ui_jnum(resp, "phrase_len_beats", 4.0);
        bool spliced = ui_jbool(resp, "spliced", false);

        if (wav_path.empty()) return;
        VocalLayer decoded;
        std::string lerr;
        if (!load_layer_guide_vocal(decoded, wav_path, start_beat, wav_bpm, "tts_psola", &lerr)) {
            return;
        }
        if (shutting_down_.load(std::memory_order_acquire) ||
            ticket != sg_resynth_ticket_.load(std::memory_order_acquire)) {
            return;
        }

        std::string sess_file_save, sess_body_save;
        {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            for (auto& v : session_->vocal_guide.variations) {
                if (v.id != vid) continue;
                for (auto& l : v.layers) {
                    if (l.id != lid) continue;
                    l.guide_vocal_path = decoded.guide_vocal_path;
                    l.guide_vocal_source = "tts_psola";
                    l.guide_vocal_start_beat = decoded.guide_vocal_start_beat;
                    l.guide_vocal_bpm = decoded.guide_vocal_bpm;
                    l.guide_vocal_audio = std::move(decoded.guide_vocal_audio);
                    l.guide_vocal_speed_cached = 1.0f;
                    l.guide_vocal_stretched.clear();
                    break;
                }
                break;
            }
            session_->vocal_guide.guide_synth_timbre = GuideSynthTimbre::SungVocal;
            ++session_->guide_revision;
            if (audio_) {
                audio_->sync_guide_state_from_session(session_->vocal_guide);
                audio_->request_guide_voice_reset();
            }
            sg_chart_dirty_.store(true, std::memory_order_release);
            if (!session_->session_file.empty()) {
                sess_file_save = session_->session_file;
                sess_body_save = serialize_session_v3_json(*session_, false);
            }
        }
        if (!sess_file_save.empty() && !sess_body_save.empty()) {
            write_file_atomic_ui(sess_file_save, sess_body_save);
        }

        // Auto-audition newly added/edited sung word once freshly spliced guide audio lands!
        GuideNoteRef aud_ref{-1, -1};
        {
            std::lock_guard<std::mutex> alk(sg_pending_audition_mutex_);
            aud_ref = sg_pending_audition_after_resynth_;
            sg_pending_audition_after_resynth_ = {-1, -1};
        }
        if (aud_ref.phrase_idx >= 0 && audio_ && !audio_->is_actively_playing()) {
            float aud_midi = -1.0f;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (const VocalLayer* al = session_->vocal_guide.find_layer(vid, lid)) {
                    if (aud_ref.phrase_idx < static_cast<int>(al->phrases.size())) {
                        const auto& ph = al->phrases[static_cast<size_t>(aud_ref.phrase_idx)];
                        if (aud_ref.syl_idx >= 0 && aud_ref.syl_idx < static_cast<int>(ph.syllables.size())) {
                            aud_midi = ph.syllables[static_cast<size_t>(aud_ref.syl_idx)].midi_pitch;
                        }
                    }
                }
            }
            if (aud_midi > 12.0f) {
                audio_->trigger_guide_note_preview(aud_ref.phrase_idx, aud_ref.syl_idx, aud_midi, -1.0f);
            }
        }

        char sb[128];
        std::snprintf(sb, sizeof(sb), "%s sung phrase live in %.0f ms.",
                      spliced ? "Spliced" : "Re-sung", elapsed_ms);
        set_status(sb);

        if (punch_bw && !phrase_wav.empty()) {
            queue_bw_section_punch("Vocal Guide (Align)", true, phrase_wav, p_start, p_len);
        }
    }).detach();
}

void WorkbenchUI::trigger_pb_section_punch_async(const Take& tk, int min_frame, int max_frame) {
    if (!auto_punch_bitwig_ || tk.rendered_audio.empty() || tk.bw_track_name.empty()) return;
    if (min_frame < 0 || max_frame <= min_frame) return;
    double spb = 60.0 / std::max(40.0, session_ ? session_->bpm : 128.0);
    double tl0 = session_ ? session_->timeline_start_beat : 0.0;
    double s0_beat = tl0 + (static_cast<double>(min_frame) * HOP_SAMPLES / SAMPLE_RATE) / spb;
    double s1_beat = tl0 + (static_cast<double>(max_frame) * HOP_SAMPLES / SAMPLE_RATE) / spb;
    double bar_b0 = std::floor(std::max(0.0, s0_beat) / 4.0) * 4.0;
    double bar_b1 = std::max(bar_b0 + 4.0, std::ceil(s1_beat / 4.0) * 4.0);
    int64_t samp0 = std::max<int64_t>(0, static_cast<int64_t>(std::llround((bar_b0 - tl0) * spb * SAMPLE_RATE)));
    int64_t need = std::max<int64_t>(1, static_cast<int64_t>(std::llround((bar_b1 - bar_b0) * spb * SAMPLE_RATE)));
    std::vector<float> clip(static_cast<size_t>(need), 0.0f);
    if (samp0 < static_cast<int64_t>(tk.rendered_audio.size())) {
        int64_t n = std::min<int64_t>(need, static_cast<int64_t>(tk.rendered_audio.size()) - samp0);
        std::copy_n(tk.rendered_audio.begin() + samp0, static_cast<size_t>(n), clip.begin());
    }
    fs::path pdir = fs::temp_directory_path() / "nova-align-section-punch";
    std::error_code ec;
    fs::create_directories(pdir, ec);
    fs::path wav_out = pdir / ("pitch_bar" + std::to_string(static_cast<int>(std::floor(bar_b0 / 4.0)) + 1) + "_" + std::to_string(tk.id) + ".wav");
    std::string werr;
    if (save_wav_24bit_48k(wav_out.string(), clip, &werr)) {
        queue_bw_section_punch(tk.bw_track_name, false, wav_out.string(), bar_b0, bar_b1 - bar_b0);
    }
}

void WorkbenchUI::undo() {
    if (!session_) return;
    if (sess_mutex_) {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        if (session_->view_mode == ViewMode::SingGuide) {
            VocalGuide before = session_->vocal_guide;
            if (!sg_undo_stack_.undo(session_->vocal_guide)) {
                set_status("Nothing to undo in Piano Roll.");
                return;
            }
            for (int pi : diff_guide_phrase_indices(before, session_->vocal_guide)) mark_sg_phrase_dirty(pi);
            sg_selected_notes_.clear();
            sg_ctx_menu_open_ = false;
            ++session_->guide_revision;
            if (audio_) {
                audio_->sync_guide_state_from_session(session_->vocal_guide);
                audio_->request_guide_voice_reset();
            }
            sg_chart_dirty_ = true;
            set_status("Undid Piano Roll edit (" + std::to_string(sg_undo_stack_.undo_states.size()) + " undo left).");
            return;
        }
        if (undo_stack_.empty()) {
            if ((session_->view_mode == ViewMode::AlignLanes || session_->view_mode == ViewMode::SwipeComp) &&
                !deleted_takes_undo_.empty()) {
                Take restored = std::move(deleted_takes_undo_.back());
                deleted_takes_undo_.pop_back();
                restored.solo = false;
                bool has_guide = false;
                for (const auto& t : session_->takes) if (t.is_guide) { has_guide = true; break; }
                if (has_guide) restored.is_guide = false;
                std::string rname = restored.name;
                session_->takes.push_back(std::move(restored));
                session_->selected_take_idx = static_cast<int>(session_->takes.size()) - 1;
                if (audio_) {
                    audio_->bump_session_audio_gen();
                    audio_->publish_playback_snapshot(*session_);
                }
                sg_chart_dirty_ = true;
                set_status("Restored deleted take: " + rname);
                return;
            }
            set_status("Nothing to undo.");
            return;
        }
        UndoEntry e = std::move(undo_stack_.back());
        undo_stack_.pop_back();
        if (e.take_idx >= 0 && e.take_idx < static_cast<int>(session_->takes.size())) {
            redo_stack_.push_back(capture_undo_entry(e.take_idx));
            if (redo_stack_.size() > 48) redo_stack_.erase(redo_stack_.begin());
            apply_undo_entry(e);
            set_status("Undid last edit (" + std::to_string(undo_stack_.size()) + " remaining).");
        }
    }
}

void WorkbenchUI::redo() {
    if (!session_) return;
    if (sess_mutex_) {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        if (session_->view_mode == ViewMode::SingGuide) {
            VocalGuide before = session_->vocal_guide;
            if (!sg_undo_stack_.redo(session_->vocal_guide)) {
                set_status("Nothing to redo in Piano Roll.");
                return;
            }
            for (int pi : diff_guide_phrase_indices(before, session_->vocal_guide)) mark_sg_phrase_dirty(pi);
            sg_selected_notes_.clear();
            sg_ctx_menu_open_ = false;
            ++session_->guide_revision;
            if (audio_) {
                audio_->sync_guide_state_from_session(session_->vocal_guide);
                audio_->request_guide_voice_reset();
            }
            sg_chart_dirty_ = true;
            set_status("Redid Piano Roll edit (" + std::to_string(sg_undo_stack_.redo_states.size()) + " redo left).");
            return;
        }
        if (redo_stack_.empty()) {
            set_status("Nothing to redo.");
            return;
        }
        UndoEntry e = std::move(redo_stack_.back());
        redo_stack_.pop_back();
        if (e.take_idx >= 0 && e.take_idx < static_cast<int>(session_->takes.size())) {
            undo_stack_.push_back(capture_undo_entry(e.take_idx));
            if (undo_stack_.size() > 48) undo_stack_.erase(undo_stack_.begin());
            apply_undo_entry(e);
            set_status("Redid edit (" + std::to_string(redo_stack_.size()) + " redo left).");
        }
    }
}

int WorkbenchUI::count_selected_blobs(const Take& tk) {
    int c = 0;
    for (const auto& b : tk.blobs) if (b.selected) ++c;
    return c;
}

void WorkbenchUI::clear_blob_selection(Take& tk) {
    for (auto& b : tk.blobs) b.selected = false;
}

int64_t WorkbenchUI::total_timeline_samples_locked() const {
    if (!session_) return SAMPLE_RATE * 16;
    int64_t mx = static_cast<int64_t>(session_->backing_audio.size());
    for (const auto& t : session_->takes) {
        const int64_t raw_n = static_cast<int64_t>(t.raw_audio.size());
        const int64_t off = take_wav_timeline_offset(t, raw_n);
        const int64_t end_n = (raw_n > 0) ? (off + raw_n) : (t.timeline_offset_samples + t.sample_count);
        mx = std::max<int64_t>(mx, end_n);
    }
    return mx > 0 ? mx : SAMPLE_RATE * 16;
}

int64_t WorkbenchUI::total_timeline_samples() const {
    if (!session_) return SAMPLE_RATE * 16;
    if (sess_mutex_) {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        return total_timeline_samples_locked();
    }
    return total_timeline_samples_locked();
}

float WorkbenchUI::sample_to_x(int64_t samp, RectF canvas) const {
    double span = std::max(1000.0, view_end_samp_ - view_start_samp_);
    return canvas.x + static_cast<float>((static_cast<double>(samp) - view_start_samp_) / span) * canvas.w;
}

int64_t WorkbenchUI::x_to_sample(float x, RectF canvas) const {
    double span = std::max(1000.0, view_end_samp_ - view_start_samp_);
    double u = (x - canvas.x) / std::max(1.0f, canvas.w);
    return static_cast<int64_t>(std::round(view_start_samp_ + u * span));
}

float WorkbenchUI::midi_to_y(float midi, RectF canvas) const {
    float span = std::max(6.0f, pitch_max_midi_ - pitch_min_midi_);
    float u = (pitch_max_midi_ - midi) / span;
    return canvas.y + u * canvas.h;
}

float WorkbenchUI::y_to_midi(float y, RectF canvas) const {
    float span = std::max(6.0f, pitch_max_midi_ - pitch_min_midi_);
    float u = (y - canvas.y) / std::max(1.0f, canvas.h);
    return pitch_max_midi_ - u * span;
}

void WorkbenchUI::begin_2d() {
    int dw = win_w_, dh = win_h_;
    SDL_GetWindowSizeInPixels(window_, &dw, &dh);
    float cur_scale = std::clamp(static_cast<float>(dw) / std::max(1, win_w_), 1.0f, 3.0f);
    if (std::fabs(cur_scale - font_scale_) > 0.05f && font_reg_) {
        reload_fonts_for_scale(cur_scale);
    }
    clip_stack_.clear();
    glDisable(GL_SCISSOR_TEST);
    glViewport(0, 0, dw, dh);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0.0, static_cast<double>(win_w_), static_cast<double>(win_h_), 0.0, -1.0, 1.0);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_LINE_SMOOTH);
    glHint(GL_LINE_SMOOTH_HINT, GL_NICEST);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_TEXTURE_2D);
}

void WorkbenchUI::push_clip(float x, float y, float w, float h) {
    RectF nr{x, y, std::max(0.0f, w), std::max(0.0f, h)};
    if (!clip_stack_.empty()) {
        const RectF& p = clip_stack_.back();
        float x0 = std::max(p.x, nr.x);
        float y0 = std::max(p.y, nr.y);
        float x1 = std::min(p.x + p.w, nr.x + nr.w);
        float y1 = std::min(p.y + p.h, nr.y + nr.h);
        nr = {x0, y0, std::max(0.0f, x1 - x0), std::max(0.0f, y1 - y0)};
    }
    clip_stack_.push_back(nr);
    int dw = win_w_, dh = win_h_;
    SDL_GetWindowSizeInPixels(window_, &dw, &dh);
    float sx = static_cast<float>(dw) / std::max(1, win_w_);
    float sy = static_cast<float>(dh) / std::max(1, win_h_);
    glEnable(GL_SCISSOR_TEST);
    glScissor(static_cast<GLint>(std::round(nr.x * sx)),
              static_cast<GLint>(std::round(dh - (nr.y + nr.h) * sy)),
              static_cast<GLsizei>(std::max(0.0f, std::round(nr.w * sx))),
              static_cast<GLsizei>(std::max(0.0f, std::round(nr.h * sy))));
}

void WorkbenchUI::pop_clip() {
    if (!clip_stack_.empty()) clip_stack_.pop_back();
    if (clip_stack_.empty()) {
        glDisable(GL_SCISSOR_TEST);
        return;
    }
    const RectF& nr = clip_stack_.back();
    int dw = win_w_, dh = win_h_;
    SDL_GetWindowSizeInPixels(window_, &dw, &dh);
    float sx = static_cast<float>(dw) / std::max(1, win_w_);
    float sy = static_cast<float>(dh) / std::max(1, win_h_);
    glEnable(GL_SCISSOR_TEST);
    glScissor(static_cast<GLint>(std::round(nr.x * sx)),
              static_cast<GLint>(std::round(dh - (nr.y + nr.h) * sy)),
              static_cast<GLsizei>(std::max(0.0f, std::round(nr.w * sx))),
              static_cast<GLsizei>(std::max(0.0f, std::round(nr.h * sy))));
}

void WorkbenchUI::fill_rect(float x, float y, float w, float h, Color4 c) {
    if (w <= 0.0f || h <= 0.0f) return;
    glColor4f(c.r, c.g, c.b, c.a);
    glBegin(GL_QUADS);
    glVertex2f(x, y);
    glVertex2f(x + w, y);
    glVertex2f(x + w, y + h);
    glVertex2f(x, y + h);
    glEnd();
}

void WorkbenchUI::stroke_rect(float x, float y, float w, float h, Color4 c, float lw) {
    stroke_rounded_rect(x, y, w, h, 4.0f, c, lw);
}

void WorkbenchUI::fill_rounded_rect(float x, float y, float w, float h, float r, Color4 c) {
    if (w <= 0.0f || h <= 0.0f) return;
    r = std::min(r, std::min(w * 0.5f, h * 0.5f));
    glColor4f(c.r, c.g, c.b, c.a);
    glBegin(GL_POLYGON);
    const int segs = 8;
    float cx[4] = {x + w - r, x + w - r, x + r,     x + r};
    float cy[4] = {y + r,     y + h - r, y + h - r, y + r};
    float ang0[4] = {-1.570796f, 0.0f, 1.570796f, 3.1415926f};
    for (int corner = 0; corner < 4; ++corner) {
        for (int s = 0; s <= segs; ++s) {
            float a = ang0[corner] + (1.570796f * s / segs);
            glVertex2f(cx[corner] + std::cos(a) * r, cy[corner] + std::sin(a) * r);
        }
    }
    glEnd();
}

void WorkbenchUI::fill_rounded_rect_grad(float x, float y, float w, float h, float r, Color4 top_c, Color4 bot_c) {
    if (w <= 0.0f || h <= 0.0f) return;
    r = std::min(r, std::min(w * 0.5f, h * 0.5f));
    const int segs = 8;
    float cx[4] = {x + w - r, x + w - r, x + r,     x + r};
    float cy[4] = {y + r,     y + h - r, y + h - r, y + r};
    float ang0[4] = {-1.570796f, 0.0f, 1.570796f, 3.1415926f};
    glBegin(GL_POLYGON);
    for (int corner = 0; corner < 4; ++corner) {
        for (int s = 0; s <= segs; ++s) {
            float a = ang0[corner] + (1.570796f * s / segs);
            float vx = cx[corner] + std::cos(a) * r;
            float vy = cy[corner] + std::sin(a) * r;
            float u = std::clamp((vy - y) / std::max(1.0f, h), 0.0f, 1.0f);
            Color4 c = lerp_col(top_c, bot_c, u);
            glColor4f(c.r, c.g, c.b, c.a);
            glVertex2f(vx, vy);
        }
    }
    glEnd();
}

void WorkbenchUI::stroke_rounded_rect(float x, float y, float w, float h, float r, Color4 c, float lw) {
    if (w <= 0.0f || h <= 0.0f) return;
    float ix = x + 0.5f, iy = y + 0.5f;
    float iw = std::max(1.0f, w - 1.0f), ih = std::max(1.0f, h - 1.0f);
    r = std::min(r, std::min(iw * 0.5f, ih * 0.5f));
    glLineWidth(lw);
    glColor4f(c.r, c.g, c.b, c.a);
    glBegin(GL_LINE_LOOP);
    const int segs = 8;
    float cx[4] = {ix + iw - r, ix + iw - r, ix + r,      ix + r};
    float cy[4] = {iy + r,      iy + ih - r, iy + ih - r, iy + r};
    float ang0[4] = {-1.570796f, 0.0f, 1.570796f, 3.1415926f};
    for (int corner = 0; corner < 4; ++corner) {
        for (int s = 0; s <= segs; ++s) {
            float a = ang0[corner] + (1.570796f * s / segs);
            glVertex2f(cx[corner] + std::cos(a) * r, cy[corner] + std::sin(a) * r);
        }
    }
    glEnd();
}

void WorkbenchUI::draw_shadow_rect(float x, float y, float w, float h, float r, float spread, float alpha) {
    for (int i = 3; i >= 1; --i) {
        float pad = spread * (static_cast<float>(i) / 3.0f);
        float a = alpha * (0.28f / static_cast<float>(i));
        fill_rounded_rect(x - pad * 0.5f, y + pad * 0.45f, w + pad, h + pad * 0.8f, r + pad * 0.35f,
                          {0.0f, 0.0f, 0.02f, a});
    }
}

void WorkbenchUI::fill_circle(float cx, float cy, float radius, Color4 c, int segs) {
    if (radius <= 0.0f) return;
    glColor4f(c.r, c.g, c.b, c.a);
    glBegin(GL_POLYGON);
    for (int i = 0; i < segs; ++i) {
        float a = (6.2831853f * static_cast<float>(i)) / static_cast<float>(segs);
        glVertex2f(cx + std::cos(a) * radius, cy + std::sin(a) * radius);
    }
    glEnd();
}

void WorkbenchUI::draw_line(float x0, float y0, float x1, float y1, Color4 c, float lw) {
    glLineWidth(lw);
    glColor4f(c.r, c.g, c.b, c.a);
    glBegin(GL_LINES);
    glVertex2f(x0, y0);
    glVertex2f(x1, y1);
    glEnd();
}

void WorkbenchUI::draw_chevron(float cx, float cy, float size, float open_t, Color4 c) {
    // Smoothly rotates chevron from down-pointing (open_t=0) to up-pointing (open_t=1)
    float flip = 1.0f - 2.0f * std::clamp(open_t, 0.0f, 1.0f);
    float hw = size * 0.52f;
    float hh = size * 0.28f * flip;
    glLineWidth(1.6f);
    glColor4f(c.r, c.g, c.b, c.a);
    glBegin(GL_LINE_STRIP);
    glVertex2f(cx - hw, cy - hh);
    glVertex2f(cx,      cy + hh);
    glVertex2f(cx + hw, cy - hh);
    glEnd();
}

void WorkbenchUI::draw_checkmark(float cx, float cy, float size, Color4 c) {
    glLineWidth(1.9f);
    glColor4f(c.r, c.g, c.b, c.a);
    glBegin(GL_LINE_STRIP);
    glVertex2f(cx - size * 0.45f, cy + size * 0.02f);
    glVertex2f(cx - size * 0.12f, cy + size * 0.36f);
    glVertex2f(cx + size * 0.48f, cy - size * 0.34f);
    glEnd();
}

void WorkbenchUI::draw_star_icon(float cx, float cy, float radius, bool filled, Color4 c) {
    float pts_x[10], pts_y[10];
    for (int i = 0; i < 10; ++i) {
        float r = (i % 2 == 0) ? radius : (radius * 0.44f);
        float a = -1.5707963f + static_cast<float>(i) * 0.6283185f;
        pts_x[i] = cx + std::cos(a) * r;
        pts_y[i] = cy + std::sin(a) * r;
    }
    glColor4f(c.r, c.g, c.b, c.a);
    if (filled) {
        glBegin(GL_TRIANGLE_FAN);
        glVertex2f(cx, cy);
        for (int i = 0; i <= 10; ++i) {
            glVertex2f(pts_x[i % 10], pts_y[i % 10]);
        }
        glEnd();
    } else {
        glLineWidth(1.3f);
        glBegin(GL_LINE_LOOP);
        for (int i = 0; i < 10; ++i) glVertex2f(pts_x[i], pts_y[i]);
        glEnd();
    }
}

void WorkbenchUI::draw_close_icon(float cx, float cy, float radius, Color4 c) {
    glLineWidth(1.7f);
    glColor4f(c.r, c.g, c.b, c.a);
    glBegin(GL_LINES);
    glVertex2f(cx - radius, cy - radius);
    glVertex2f(cx + radius, cy + radius);
    glVertex2f(cx + radius, cy - radius);
    glVertex2f(cx - radius, cy + radius);
    glEnd();
}

void WorkbenchUI::draw_play_icon(float cx, float cy, float size, bool playing, Color4 c) {
    glColor4f(c.r, c.g, c.b, c.a);
    if (playing) {
        float h = size * 0.44f;
        fill_rounded_rect(cx - h, cy - h, h * 2.0f, h * 2.0f, 1.5f, c);
    } else {
        float h = size * 0.50f;
        glBegin(GL_TRIANGLES);
        glVertex2f(cx - h * 0.65f, cy - h);
        glVertex2f(cx + h * 0.95f, cy);
        glVertex2f(cx - h * 0.65f, cy + h);
        glEnd();
    }
}

float WorkbenchUI::text_line_h(bool small, bool /*bold*/) const {
    return small ? 14.0f : 16.0f;
}

float WorkbenchUI::measure_text_w_font(TTF_Font* font, const char* key_pfx, const std::string& text) {
    if (!font || text.empty()) return 0.0f;
    std::string key = std::string(key_pfx) + text;
    auto it = text_w_cache_.find(key);
    if (it != text_w_cache_.end()) return it->second;
    int w = 0, h = 0;
    TTF_GetStringSize(font, text.c_str(), text.size(), &w, &h);
    float fw = static_cast<float>(w) / std::max(1.0f, font_scale_);
    if (text_w_cache_.size() > 2800) text_w_cache_.clear();
    text_w_cache_.emplace(std::move(key), fw);
    return fw;
}

float WorkbenchUI::measure_text_w(const std::string& text, bool small, bool bold) {
    TTF_Font* font = small ? (bold ? font_small_bold_ : font_small_) : (bold ? font_bold_ : font_reg_);
    if (!font || text.empty()) return text.size() * 6.8f;
    const char* pfx = small ? (bold ? "SB:" : "S:") : (bold ? "B:" : "R:");
    return measure_text_w_font(font, pfx, text);
}

std::string WorkbenchUI::truncate_to_width_font(TTF_Font* font, const char* key_pfx, const std::string& text, float max_w) {
    if (text.empty() || max_w <= 6.0f) return "";
    if (!font) return text;
    if (measure_text_w_font(font, key_pfx, text) <= max_w) return text;
    const char* ell = TTF_FontHasGlyph(font, 0x2026) ? "\xE2\x80\xA6" : "...";
    float ell_w = measure_text_w_font(font, key_pfx, ell);
    if (ell_w > max_w) return "";
    std::string out = text;
    while (!out.empty() && measure_text_w_font(font, key_pfx, out + ell) > max_w) {
        while (!out.empty() && (static_cast<unsigned char>(out.back()) & 0xC0u) == 0x80u) {
            out.pop_back();
        }
        if (!out.empty()) out.pop_back();
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out.empty() ? std::string(ell) : (out + ell);
}

std::string WorkbenchUI::truncate_to_width(const std::string& text, float max_w, bool small, bool bold) {
    TTF_Font* font = small ? (bold ? font_small_bold_ : font_small_) : (bold ? font_bold_ : font_reg_);
    if (!font) return text;
    const char* pfx = small ? (bold ? "SB:" : "S:") : (bold ? "B:" : "R:");
    return truncate_to_width_font(font, pfx, text, max_w);
}

std::string WorkbenchUI::truncate_keep_suffix(const std::string& text, float max_w, bool small, bool bold) {
    if (text.empty() || max_w <= 10.0f) return "";
    if (measure_text_w(text, small, bold) <= max_w) return text;
    TTF_Font* font = small ? (bold ? font_small_bold_ : font_small_) : (bold ? font_bold_ : font_reg_);
    const char* ell = (font && TTF_FontHasGlyph(font, 0x2026)) ? "\xE2\x80\xA6" : "...";
    // Preserve trailing take/channel suffix such as " L-4", " R-3", "-2", "_v2", " (2)"
    size_t split = text.find_last_of(" -_");
    if (split != std::string::npos && split > 2 && text.size() - split <= 7) {
        if (split >= 2 && (text[split - 1] == 'L' || text[split - 1] == 'R') && text[split - 2] == ' ') {
            split -= 2;
        }
        std::string suf = text.substr(split);
        float suf_w = measure_text_w(std::string(ell) + suf, small, bold);
        if (suf_w < max_w - 16.0f) {
            std::string pre = text.substr(0, split);
            while (!pre.empty() && measure_text_w(pre + ell + suf, small, bold) > max_w) {
                while (!pre.empty() && (static_cast<unsigned char>(pre.back()) & 0xC0u) == 0x80u) pre.pop_back();
                if (!pre.empty()) pre.pop_back();
            }
            while (!pre.empty() && pre.back() == ' ') pre.pop_back();
            if (!pre.empty()) return pre + ell + suf;
        }
    }
    return truncate_to_width(text, max_w, small, bold);
}

void WorkbenchUI::draw_text_font(TTF_Font* font, const char* key_pfx, const std::string& text, float x, float y, Color4 c) {
    if (!font || text.empty()) return;

    std::string key = std::string(key_pfx) + text;
    auto it = text_cache_.find(key);
    if (it == text_cache_.end()) {
        SDL_Color white = {255, 255, 255, 255};
        SDL_Surface* surf = TTF_RenderText_Blended(font, text.c_str(), text.size(), white);
        if (!surf) return;
        SDL_Surface* rgba = SDL_ConvertSurface(surf, SDL_PIXELFORMAT_ABGR8888);
        SDL_DestroySurface(surf);
        if (!rgba) return;

        GLuint tid = 0;
        glGenTextures(1, &tid);
        glBindTexture(GL_TEXTURE_2D, tid);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, rgba->w, rgba->h, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba->pixels);

        CachedGlyphText gt{tid, rgba->w, rgba->h, frame_num_};
        SDL_DestroySurface(rgba);
        it = text_cache_.emplace(key, gt).first;

        if (text_cache_.size() > 1600) {
            for (auto cit = text_cache_.begin(); cit != text_cache_.end();) {
                if (frame_num_ - cit->second.last_used_frame > 180) {
                    glDeleteTextures(1, &cit->second.tex_id);
                    cit = text_cache_.erase(cit);
                } else {
                    ++cit;
                }
            }
        }
    }

    it->second.last_used_frame = frame_num_;
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, it->second.tex_id);
    glColor4f(c.r, c.g, c.b, c.a);
    float inv_s = 1.0f / std::max(1.0f, font_scale_);
    float rx = std::round(x * font_scale_) * inv_s;
    float ry = std::round(y * font_scale_) * inv_s;
    float rw = static_cast<float>(it->second.w) * inv_s;
    float rh = static_cast<float>(it->second.h) * inv_s;
    glBegin(GL_QUADS);
    glTexCoord2f(0.0f, 0.0f); glVertex2f(rx, ry);
    glTexCoord2f(1.0f, 0.0f); glVertex2f(rx + rw, ry);
    glTexCoord2f(1.0f, 1.0f); glVertex2f(rx + rw, ry + rh);
    glTexCoord2f(0.0f, 1.0f); glVertex2f(rx, ry + rh);
    glEnd();
    glDisable(GL_TEXTURE_2D);
}

void WorkbenchUI::draw_text(const std::string& text, float x, float y, Color4 c, bool small, bool bold) {
    TTF_Font* font = small ? (bold ? font_small_bold_ : font_small_) : (bold ? font_bold_ : font_reg_);
    if (!font || text.empty()) return;
    const char* pfx = small ? (bold ? "SB:" : "S:") : (bold ? "B:" : "R:");
    draw_text_font(font, pfx, text, x, y, c);
}

float WorkbenchUI::animate_scalar(const std::string& key, float target, float speed) {
    if (snap_animations_) {
        anim_state_[key] = target;
        return target;
    }
    auto it = anim_state_.find(key);
    if (it == anim_state_.end()) {
        if (anim_state_.size() > 512) anim_state_.clear();
        anim_state_[key] = target;
        return target;
    }
    float cur = it->second;
    float diff = target - cur;
    if (std::fabs(diff) < 0.004f) {
        it->second = target;
        return target;
    }
    float alpha = 1.0f - std::exp(-speed * anim_dt_);
    cur += diff * alpha;
    it->second = cur;
    any_anim_active_ = true;
    return cur;
}

bool WorkbenchUI::draw_button(const std::string& id, RectF r, const std::string& label,
                              bool active, Color4 accent, bool small, bool allow_input) {
    bool can_hit = allow_input && !is_select_open();
    bool hov = can_hit && r.contains(mouse_x_, mouse_y_);
    bool pressed = hov && mouse_down_;
    float ht = animate_scalar("h:" + id, hov ? 1.0f : 0.0f, 20.0f);
    float pt = animate_scalar("p:" + id, pressed ? 1.0f : 0.0f, 28.0f);
    float at = animate_scalar("a:" + id, active ? 1.0f : 0.0f, 18.0f);

    Color4 idle_top = lerp_col(COL_CARD, COL_CARD_HI, ht * 0.85f);
    Color4 idle_bot = lift_col(idle_top, -0.018f);
    Color4 act_top  = {accent.r * 0.30f + 0.03f, accent.g * 0.30f + 0.03f, accent.b * 0.30f + 0.04f, 1.0f};
    Color4 act_bot  = {accent.r * 0.20f + 0.02f, accent.g * 0.20f + 0.02f, accent.b * 0.20f + 0.03f, 1.0f};

    Color4 bg_top = lerp_col(idle_top, act_top, at);
    Color4 bg_bot = lerp_col(idle_bot, act_bot, at);
    if (pt > 0.01f) {
        bg_top = lift_col(bg_top, -0.03f * pt);
        bg_bot = lift_col(bg_bot, -0.02f * pt);
    }

    Color4 bd_idle = lerp_col(COL_BORDER, COL_BORDER_HI, ht);
    Color4 bd = lerp_col(bd_idle, accent, at * 0.92f + ht * at * 0.08f);

    float rad = std::min(7.0f, r.h * 0.30f);
    if (at > 0.15f) {
        fill_rounded_rect(r.x - 1.0f, r.y - 1.0f, r.w + 2.0f, r.h + 2.0f, rad + 1.0f,
                          {accent.r, accent.g, accent.b, 0.10f * at});
    }
    fill_rounded_rect_grad(r.x, r.y, r.w, r.h, rad, bg_top, bg_bot);
    // Subtle top specular hairline for Apple glass feel
    draw_line(r.x + rad, r.y + 1.0f, r.x + r.w - rad, r.y + 1.0f,
              {1.0f, 1.0f, 1.0f, 0.05f + 0.04f * ht + 0.04f * at}, 1.0f);
    stroke_rounded_rect(r.x, r.y, r.w, r.h, rad, bd, active ? 1.35f : 1.0f);

    bool use_bold = active || ht > 0.5f;
    std::string fit = truncate_to_width(label, std::max(8.0f, r.w - 10.0f), small, use_bold);
    float tw = measure_text_w(fit, small, use_bold);
    float ty = r.y + (r.h - text_line_h(small, use_bold)) * 0.5f - 0.5f;
    Color4 tc = lerp_col(COL_TEXT_SUB, COL_TEXT, std::max(at, ht));
    draw_text(fit, r.x + (r.w - tw) * 0.5f, ty, tc, small, use_bold);
    return hov && mouse_just_pressed_;
}

bool WorkbenchUI::draw_icon_button(const std::string& id, RectF r, int icon_kind,
                                   bool active, Color4 accent, bool allow_input) {
    bool can_hit = allow_input && !is_select_open();
    bool hov = can_hit && r.contains(mouse_x_, mouse_y_);
    float ht = animate_scalar("ih:" + id, hov ? 1.0f : 0.0f, 20.0f);
    float at = animate_scalar("ia:" + id, active ? 1.0f : 0.0f, 18.0f);

    Color4 bg_top = lerp_col(lerp_col(COL_CARD, COL_CARD_HI, ht),
                             {accent.r * 0.28f + 0.02f, accent.g * 0.28f + 0.02f, accent.b * 0.28f + 0.03f, 1.0f}, at);
    Color4 bg_bot = lift_col(bg_top, -0.02f);
    Color4 bd = lerp_col(lerp_col(COL_BORDER, COL_BORDER_HI, ht), accent, at);
    float rad = std::min(6.0f, r.h * 0.30f);

    fill_rounded_rect_grad(r.x, r.y, r.w, r.h, rad, bg_top, bg_bot);
    stroke_rounded_rect(r.x, r.y, r.w, r.h, rad, bd, active ? 1.3f : 1.0f);

    float cx = r.x + r.w * 0.5f;
    float cy = r.y + r.h * 0.5f;
    Color4 ic = lerp_col(COL_TEXT_DIM, active ? accent : COL_TEXT, std::max(at, ht));
    if (icon_kind == 0) {
        draw_star_icon(cx, cy, std::min(r.w, r.h) * 0.30f, active, ic);
    } else if (icon_kind == 1) {
        draw_close_icon(cx, cy, std::min(r.w, r.h) * 0.21f, ic);
    } else if (icon_kind == 2) {
        draw_play_icon(cx, cy, std::min(r.w, r.h) * 0.44f, active, ic);
    }
    return hov && mouse_just_pressed_;
}

bool WorkbenchUI::draw_toggle_switch(const std::string& id, RectF r, const std::string& label,
                                     bool value, Color4 accent, bool allow_input) {
    bool can_hit = allow_input && !is_select_open();
    bool hov = can_hit && r.contains(mouse_x_, mouse_y_);
    float ht = animate_scalar("th:" + id, hov ? 1.0f : 0.0f, 20.0f);
    float vt = animate_scalar("tv:" + id, value ? 1.0f : 0.0f, 22.0f);

    const float sw_w = 32.0f;
    const float sw_h = 18.0f;
    float sw_x = r.x + r.w - sw_w;
    float sw_y = r.y + (r.h - sw_h) * 0.5f;

    std::string fit = truncate_to_width(label, std::max(24.0f, sw_x - r.x - 8.0f), true, false);
    draw_text(fit, r.x, r.y + (r.h - 14.0f) * 0.5f, lerp_col(COL_TEXT_SUB, COL_TEXT, std::max(ht, vt * 0.6f)), true, false);

    Color4 track_c = lerp_col({0.16f, 0.19f, 0.25f, 1.0f}, {accent.r * 0.72f, accent.g * 0.72f, accent.b * 0.72f, 1.0f}, vt);
    fill_rounded_rect(sw_x, sw_y, sw_w, sw_h, sw_h * 0.5f, track_c);
    stroke_rounded_rect(sw_x, sw_y, sw_w, sw_h, sw_h * 0.5f,
                        lerp_col(COL_BORDER, accent, vt * 0.75f + ht * 0.25f), 1.0f);

    float knob_r = 6.8f;
    float kx = sw_x + 9.0f + vt * (sw_w - 18.0f);
    float ky = sw_y + sw_h * 0.5f;
    fill_circle(kx, ky + 0.8f, knob_r, {0.0f, 0.0f, 0.0f, 0.25f}, 14);
    fill_circle(kx, ky, knob_r, COL_TEXT, 16);

    return hov && mouse_just_pressed_;
}

void WorkbenchUI::draw_select(const std::string& id, RectF r, const std::string& display_text,
                              const std::vector<SelectOption>& options, int current_index,
                              std::function<void(int)> on_select, Color4 accent,
                              float menu_min_w, bool allow_input) {
    bool is_open = (open_select_id_ == id);
    bool can_hit = allow_input && (!is_select_open() || is_open);
    bool hov = can_hit && r.contains(mouse_x_, mouse_y_);
    float ht = animate_scalar("sh:" + id, hov ? 1.0f : 0.0f, 20.0f);
    float ot = animate_scalar("so:" + id, is_open ? 1.0f : 0.0f, 22.0f);

    Color4 bg_top = lerp_col(COL_CARD, COL_CARD_HI, std::max(ht * 0.85f, ot * 0.75f));
    if (ot > 0.05f) {
        bg_top = lerp_col(bg_top, {accent.r * 0.22f + 0.06f, accent.g * 0.22f + 0.07f, accent.b * 0.22f + 0.09f, 1.0f}, ot * 0.6f);
    }
    Color4 bg_bot = lift_col(bg_top, -0.02f);
    Color4 bd = lerp_col(lerp_col(COL_BORDER, COL_BORDER_HI, ht), accent, ot);
    float rad = std::min(7.0f, r.h * 0.28f);

    if (ot > 0.1f) {
        fill_rounded_rect(r.x - 1.0f, r.y - 1.0f, r.w + 2.0f, r.h + 2.0f, rad + 1.0f,
                          {accent.r, accent.g, accent.b, 0.14f * ot});
    }
    fill_rounded_rect_grad(r.x, r.y, r.w, r.h, rad, bg_top, bg_bot);
    draw_line(r.x + rad, r.y + 1.0f, r.x + r.w - rad, r.y + 1.0f,
              {1.0f, 1.0f, 1.0f, 0.06f + 0.04f * ht}, 1.0f);
    stroke_rounded_rect(r.x, r.y, r.w, r.h, rad, bd, is_open ? 1.35f : 1.0f);

    // Current value text (left aligned with clean room for right chevron)
    float text_max_w = std::max(14.0f, r.w - 26.0f);
    std::string fit = truncate_to_width(display_text, text_max_w, true, true);
    float ty = r.y + (r.h - 14.0f) * 0.5f - 0.5f;
    draw_text(fit, r.x + 9.0f, ty, lerp_col(COL_TEXT_SUB, COL_TEXT, std::max(0.65f, std::max(ht, ot))), true, true);

    // Animated right vector chevron
    draw_chevron(r.x + r.w - 11.5f, r.y + r.h * 0.5f, 7.5f, ot,
                 lerp_col(COL_TEXT_DIM, accent, std::max(ot, ht * 0.5f)));

    if (hov && mouse_just_pressed_) {
        if (is_open) {
            open_select_id_.clear();
            select_open_anim_ = 0.0f;
            select_sb_dragging_ = false;
        } else {
            open_select_id_ = id;
            select_open_anim_ = snap_animations_ ? 1.0f : 0.0f;
            select_scroll_y_ = 0.0f;
            select_sb_dragging_ = false;
        }
        select_just_toggled_ = true;
    }

    if (open_select_id_ == id) {
        pending_select_overlay_.id = id;
        pending_select_overlay_.trigger_rect = r;
        pending_select_overlay_.options = options;
        pending_select_overlay_.current_index = current_index;
        pending_select_overlay_.accent = accent;
        pending_select_overlay_.menu_min_w = menu_min_w;
        pending_select_overlay_.on_select = std::move(on_select);
        has_pending_select_overlay_ = true;
    }
}

void WorkbenchUI::render_active_select_overlay() {
    if (!has_pending_select_overlay_ || open_select_id_.empty()) return;

    const auto& ov = pending_select_overlay_;
    if (ov.options.empty()) {
        open_select_id_.clear();
        return;
    }

    // Smooth ease-out open animation
    if (snap_animations_) {
        select_open_anim_ = 1.0f;
    } else if (select_open_anim_ < 0.996f) {
        select_open_anim_ += (1.0f - select_open_anim_) * (1.0f - std::exp(-24.0f * anim_dt_));
        if (select_open_anim_ > 0.995f) select_open_anim_ = 1.0f;
        any_anim_active_ = true;
    }
    float ease = 1.0f - std::pow(1.0f - std::clamp(select_open_anim_, 0.0f, 1.0f), 3.0f);

    const float item_h = 28.0f;
    const float pad_v = 6.0f;
    const float max_popup_w = std::min(540.0f, std::max(160.0f, static_cast<float>(win_w_) - 24.0f));
    float full_h = static_cast<float>(ov.options.size()) * item_h + pad_v * 2.0f;
    float space_below = static_cast<float>(win_h_) - (ov.trigger_rect.y + ov.trigger_rect.h + 13.0f);
    float space_above = ov.trigger_rect.y - 13.0f;
    bool open_up = (space_below < std::min(full_h, 420.0f) && space_above > space_below);
    float avail_h = std::max(96.0f, open_up ? space_above : space_below);
    float max_menu_h = std::min(std::min(420.0f, static_cast<float>(win_h_) - 24.0f), avail_h);
    if (full_h > max_menu_h + 1.0f) {
        // Snap scrolling viewport to exact whole rows so bottom row is never sliced in half
        int vis_rows = std::max(3, static_cast<int>(std::floor((max_menu_h - pad_v * 2.0f) / item_h)));
        max_menu_h = static_cast<float>(vis_rows) * item_h + pad_v * 2.0f;
    }
    float target_h = std::min(full_h, max_menu_h);
    bool has_sb = (full_h > target_h + 1.0f);
    float sb_pad = has_sb ? (SCROLLBAR_W + 9.0f) : 0.0f;

    float max_opt_w = std::max(ov.trigger_rect.w, ov.menu_min_w);
    for (const auto& opt : ov.options) {
        float lw = measure_text_w(opt.label, true, true);
        float sw = opt.sublabel.empty() ? 0.0f : (std::min(168.0f, measure_text_w(opt.sublabel, true, false)) + 16.0f);
        float w = 36.0f + lw + 18.0f + sw + sb_pad;
        max_opt_w = std::max(max_opt_w, w);
    }
    float menu_w = std::clamp(max_opt_w, 136.0f, max_popup_w);
    float draw_h = std::max(24.0f, target_h * (0.25f + 0.75f * ease));

    float menu_x = std::clamp(ov.trigger_rect.x, 8.0f, std::max(8.0f, static_cast<float>(win_w_) - menu_w - 8.0f));
    float menu_y = open_up
        ? (ov.trigger_rect.y - 5.0f - draw_h)
        : (ov.trigger_rect.y + ov.trigger_rect.h + 5.0f);
    menu_y = std::clamp(menu_y, 8.0f, std::max(8.0f, static_cast<float>(win_h_) - draw_h - 8.0f));

    RectF menu_r{menu_x, menu_y, menu_w, draw_h};

    draw_shadow_rect(menu_r.x, menu_r.y, menu_r.w, menu_r.h, 9.0f, 14.0f, 0.48f * ease);
    fill_rounded_rect_grad(menu_r.x, menu_r.y, menu_r.w, menu_r.h, 9.0f,
                           {COL_POPOVER.r, COL_POPOVER.g, COL_POPOVER.b, 0.98f * ease},
                           {COL_POPOVER.r * 0.88f, COL_POPOVER.g * 0.88f, COL_POPOVER.b * 0.90f, 0.98f * ease});
    stroke_rounded_rect(menu_r.x, menu_r.y, menu_r.w, menu_r.h, 9.0f,
                        {ov.accent.r * 0.55f + 0.16f, ov.accent.g * 0.55f + 0.18f, ov.accent.b * 0.55f + 0.22f, 0.90f * ease}, 1.2f);

    select_max_scroll_ = std::max(0.0f, full_h - target_h);
    select_scroll_y_ = std::clamp(select_scroll_y_, 0.0f, select_max_scroll_);
    RectF sb_track{menu_r.x + menu_r.w - SCROLLBAR_W - 4.0f, menu_r.y + 6.0f, SCROLLBAR_W, std::max(16.0f, menu_r.h - 12.0f)};
    bool over_sb = has_sb && sb_track.contains(mouse_x_, mouse_y_);

    push_clip(menu_r.x + 2.0f, menu_r.y + 2.0f, menu_r.w - 4.0f, menu_r.h - 4.0f);
    int chosen = -1;
    for (int i = 0; i < static_cast<int>(ov.options.size()); ++i) {
        float iy = menu_r.y + pad_v + static_cast<float>(i) * item_h - select_scroll_y_;
        RectF ir{menu_r.x + 5.0f, iy, menu_r.w - 10.0f - sb_pad, item_h - 2.0f};
        if (ir.y + ir.h < menu_r.y || ir.y > menu_r.y + menu_r.h) continue;
        bool is_cur = (i == ov.current_index) || ov.options[i].checked;
        bool hov = !over_sb && !select_sb_dragging_ && menu_r.contains(mouse_x_, mouse_y_) && ir.contains(mouse_x_, mouse_y_);
        float rht = animate_scalar("sr:" + ov.id + ":" + std::to_string(i), hov ? 1.0f : 0.0f, 24.0f);

        if (is_cur || rht > 0.02f) {
            Color4 cur_bg = {ov.accent.r * 0.24f, ov.accent.g * 0.24f, ov.accent.b * 0.24f, 0.92f * ease};
            Color4 hov_bg = {0.20f, 0.24f, 0.32f, 0.88f * ease};
            Color4 row_bg = is_cur ? lerp_col(cur_bg, lift_col(cur_bg, 0.06f), rht)
                                   : Color4{hov_bg.r, hov_bg.g, hov_bg.b, hov_bg.a * rht};
            fill_rounded_rect(ir.x, ir.y, ir.w, ir.h, 6.0f, row_bg);
        }

        if (is_cur) {
            draw_checkmark(ir.x + 12.0f, ir.y + ir.h * 0.5f, 9.5f,
                           {ov.accent.r, ov.accent.g, ov.accent.b, ease});
        }

        std::string fit_sub;
        float sub_alloc = 0.0f;
        if (!ov.options[i].sublabel.empty()) {
            float sub_cap = std::min(168.0f, ir.w * 0.42f);
            fit_sub = truncate_to_width(ov.options[i].sublabel, sub_cap, true, false);
            sub_alloc = measure_text_w(fit_sub, true, false) + 12.0f;
        }
        float lbl_max_w = std::max(30.0f, ir.w - 32.0f - sub_alloc);
        std::string fit_lbl = truncate_to_width(ov.options[i].label, lbl_max_w, true, is_cur);
        Color4 tc = is_cur ? Color4{COL_TEXT.r, COL_TEXT.g, COL_TEXT.b, ease}
                           : Color4{COL_TEXT_SUB.r + (COL_TEXT.r - COL_TEXT_SUB.r) * rht,
                                    COL_TEXT_SUB.g + (COL_TEXT.g - COL_TEXT_SUB.g) * rht,
                                    COL_TEXT_SUB.b + (COL_TEXT.b - COL_TEXT_SUB.b) * rht, ease};
        draw_text(fit_lbl, ir.x + 24.0f, ir.y + (ir.h - 14.0f) * 0.5f - 0.5f, tc, true, is_cur);

        if (!fit_sub.empty()) {
            float sw = measure_text_w(fit_sub, true, false);
            draw_text(fit_sub, ir.x + ir.w - sw - 8.0f, ir.y + (ir.h - 14.0f) * 0.5f - 0.5f,
                      {COL_TEXT_DIM.r, COL_TEXT_DIM.g, COL_TEXT_DIM.b, ease}, true, false);
        }

        if (hov && mouse_just_pressed_ && !select_just_toggled_) {
            chosen = i;
        }
    }

    // Subtle scroll fade edges & visible interactive scrollbar when menu overflows max height
    if (has_sb) {
        if (select_scroll_y_ > 1.0f) {
            fill_rounded_rect_grad(menu_r.x + 2.0f, menu_r.y + 2.0f, menu_r.w - 4.0f - sb_pad, 14.0f, 0.0f,
                                   {COL_POPOVER.r, COL_POPOVER.g, COL_POPOVER.b, 0.90f * ease},
                                   {COL_POPOVER.r, COL_POPOVER.g, COL_POPOVER.b, 0.0f});
        }
        if (select_scroll_y_ < select_max_scroll_ - 1.0f) {
            fill_rounded_rect_grad(menu_r.x + 2.0f, menu_r.y + menu_r.h - 14.0f, menu_r.w - 4.0f - sb_pad, 12.0f, 0.0f,
                                   {COL_POPOVER.r, COL_POPOVER.g, COL_POPOVER.b, 0.0f},
                                   {COL_POPOVER.r, COL_POPOVER.g, COL_POPOVER.b, 0.85f * ease});
        }
    }
    pop_clip();

    // Draw high-contrast interactive scrollbar outside item clip so thumb is unmistakably visible
    if (has_sb) {
        fill_rounded_rect(sb_track.x, sb_track.y, sb_track.w, sb_track.h, 3.5f, {0.14f, 0.18f, 0.25f, 0.94f * ease});
        float thumb_h = std::clamp(sb_track.h * (target_h / std::max(1.0f, full_h)), 28.0f, sb_track.h);
        float travel = std::max(1.0f, sb_track.h - thumb_h);
        float thumb_y = sb_track.y + (select_scroll_y_ / std::max(1.0f, select_max_scroll_)) * travel;
        RectF thumb{sb_track.x + 1.0f, thumb_y, std::max(5.0f, sb_track.w - 2.0f), thumb_h};
        if (mouse_just_pressed_ && !select_just_toggled_) {
            if (thumb.contains(mouse_x_, mouse_y_)) {
                select_sb_dragging_ = true;
                select_sb_drag_off_ = mouse_y_ - thumb_y;
            } else if (sb_track.contains(mouse_x_, mouse_y_)) {
                float u = std::clamp((mouse_y_ - sb_track.y - thumb_h * 0.5f) / travel, 0.0f, 1.0f);
                select_scroll_y_ = u * select_max_scroll_;
                select_sb_dragging_ = true;
                select_sb_drag_off_ = thumb_h * 0.5f;
            }
        }
        if (select_sb_dragging_) {
            if (mouse_down_) {
                float u = std::clamp((mouse_y_ - select_sb_drag_off_ - sb_track.y) / travel, 0.0f, 1.0f);
                select_scroll_y_ = u * select_max_scroll_;
                thumb.y = sb_track.y + u * travel;
            } else {
                select_sb_dragging_ = false;
            }
        }
        Color4 tc = select_sb_dragging_ ? ov.accent
                  : (over_sb ? Color4{0.58f, 0.78f, 0.94f, 0.98f * ease}
                             : Color4{0.46f, 0.64f, 0.82f, 0.95f * ease});
        fill_rounded_rect(thumb.x, thumb.y, thumb.w, thumb.h, 2.5f, tc);
    } else {
        select_sb_dragging_ = false;
    }

    if (chosen >= 0) {
        auto cb = ov.on_select;
        open_select_id_.clear();
        select_open_anim_ = 0.0f;
        select_sb_dragging_ = false;
        suppress_mouse_until_release_ = true;
        if (cb) cb(chosen);
    } else if (mouse_just_pressed_ && !select_just_toggled_ && !select_sb_dragging_ &&
               !menu_r.contains(mouse_x_, mouse_y_) && !ov.trigger_rect.contains(mouse_x_, mouse_y_)) {
        open_select_id_.clear();
        select_open_anim_ = 0.0f;
        select_sb_dragging_ = false;
        suppress_mouse_until_release_ = true;
    }
}

bool WorkbenchUI::draw_slider(const std::string& id, RectF r, const std::string& label,
                              float& val, float vmin, float vmax, const std::string& unit_fmt,
                              Color4 accent, bool allow_input) {
    bool changed = false;
    bool can_hit = allow_input && !is_select_open();
    char vbuf[48];
    std::snprintf(vbuf, sizeof(vbuf), unit_fmt.c_str(), val);
    float vw = measure_text_w(vbuf, true, true);
    std::string fit_lbl = truncate_to_width(label, std::max(24.0f, r.w - vw - 8.0f), true, false);
    draw_text(fit_lbl, r.x, r.y, COL_TEXT_SUB, true, false);
    draw_text(vbuf, r.x + r.w - vw, r.y, COL_TEXT, true, true);

    RectF track{r.x, r.y + 18.0f, r.w, 5.0f};
    RectF hit{r.x - 4.0f, r.y + 11.0f, r.w + 8.0f, 19.0f};

    bool hov = can_hit && hit.contains(mouse_x_, mouse_y_);
    bool active = (active_slider_id_ == id);
    if (hov && mouse_just_pressed_) {
        active_slider_id_ = id;
        active = true;
        push_undo_snapshot();
    }
    if (active && mouse_down_) {
        float u = std::clamp((mouse_x_ - track.x) / std::max(1.0f, track.w), 0.0f, 1.0f);
        float nv = vmin + u * (vmax - vmin);
        if (std::abs(nv - val) > 1e-4f) {
            val = nv;
            changed = true;
        }
    }

    float ht = animate_scalar("sl:" + id, (hov || active) ? 1.0f : 0.0f, 22.0f);
    float norm = std::clamp((val - vmin) / std::max(1e-5f, vmax - vmin), 0.0f, 1.0f);
    fill_rounded_rect(track.x, track.y, track.w, track.h, 2.5f, {0.15f, 0.18f, 0.24f, 1.0f});
    if (track.w * norm > 1.5f) {
        fill_rounded_rect(track.x, track.y, track.w * norm, track.h, 2.5f, accent);
    }
    float kx = track.x + track.w * norm;
    float ky = track.y + track.h * 0.5f;
    float kr = 5.6f + 1.4f * ht;
    if (ht > 0.05f) {
        fill_circle(kx, ky, kr + 3.2f, {accent.r, accent.g, accent.b, 0.24f * ht}, 16);
    }
    fill_circle(kx, ky + 0.8f, kr, {0.0f, 0.0f, 0.0f, 0.30f}, 14);
    fill_circle(kx, ky, kr, COL_TEXT, 16);
    return changed;
}

bool WorkbenchUI::draw_strip_slider(const std::string& id, RectF r, const std::string& label,
                                    float& val, float vmin, float vmax, const std::string& unit_fmt,
                                    Color4 accent, bool allow_input, bool& out_started, bool& out_released) {
    out_started = false;
    out_released = false;
    bool changed = false;
    bool can_hit = allow_input && !modal_overlay_open() && !suppress_mouse_until_release_;

    float lbl_w = measure_text_w(label, true, false);
    char vbuf[32];
    std::snprintf(vbuf, sizeof(vbuf), unit_fmt.c_str(), val);
    char maxbuf[32];
    std::snprintf(maxbuf, sizeof(maxbuf), unit_fmt.c_str(), vmax);
    float val_w = std::max(measure_text_w(vbuf, true, true), measure_text_w(maxbuf, true, true)) + 2.0f;

    float text_y = r.y + (r.h - 13.0f) * 0.5f - 0.5f;
    draw_text(label, r.x, text_y, COL_TEXT_SUB, true, false);
    float tr_x = r.x + lbl_w + 7.0f;
    float tr_w = std::max(36.0f, r.w - lbl_w - val_w - 14.0f);
    RectF track{tr_x, r.y + (r.h - 4.5f) * 0.5f, tr_w, 4.5f};
    RectF hit{tr_x - 5.0f, r.y, tr_w + 10.0f, r.h};

    bool hov = can_hit && hit.contains(mouse_x_, mouse_y_);
    bool active = (active_slider_id_ == id);
    if (hov && mouse_just_pressed_) {
        active_slider_id_ = id;
        active = true;
        out_started = true;
    }
    if (active && mouse_down_) {
        float u = std::clamp((mouse_x_ - track.x) / std::max(1.0f, track.w), 0.0f, 1.0f);
        float nv = vmin + u * (vmax - vmin);
        if (std::fabs(nv - val) > 1e-3f) {
            val = nv;
            changed = true;
        }
    }
    if (active && mouse_just_released_) {
        out_released = true;
    }

    float ht = animate_scalar("ssl:" + id, (hov || active) ? 1.0f : 0.0f, 22.0f);
    float norm = std::clamp((val - vmin) / std::max(1e-5f, vmax - vmin), 0.0f, 1.0f);
    fill_rounded_rect(track.x, track.y, track.w, track.h, 2.25f, {0.16f, 0.20f, 0.27f, 1.0f});
    if (track.w * norm > 1.5f) {
        fill_rounded_rect(track.x, track.y, track.w * norm, track.h, 2.25f, accent);
    }
    float kx = track.x + track.w * norm;
    float ky = track.y + track.h * 0.5f;
    float kr = 5.0f + 1.2f * ht;
    if (ht > 0.05f) {
        fill_circle(kx, ky, kr + 2.8f, {accent.r, accent.g, accent.b, 0.22f * ht}, 14);
    }
    fill_circle(kx, ky + 0.6f, kr, {0.0f, 0.0f, 0.0f, 0.28f}, 12);
    fill_circle(kx, ky, kr, COL_TEXT, 14);

    float cur_vw = measure_text_w(vbuf, true, true);
    draw_text(vbuf, r.x + r.w - cur_vw, text_y, COL_TEXT, true, true);
    return changed;
}

void WorkbenchUI::draw_scrollbar(const std::string& id, RectF track, float& scroll_y,
                                 float view_h, float content_h) {
    float max_scroll = std::max(0.0f, content_h - view_h);
    scroll_y = std::clamp(scroll_y, 0.0f, max_scroll);
    if (max_scroll <= 1.0f || track.h <= 16.0f) return;

    fill_rounded_rect(track.x, track.y, track.w, track.h, 3.0f, {0.10f, 0.12f, 0.16f, 0.85f});
    float thumb_h = std::clamp(track.h * (view_h / std::max(1.0f, content_h)), 24.0f, track.h);
    float travel = std::max(1.0f, track.h - thumb_h);
    float thumb_y = track.y + (scroll_y / max_scroll) * travel;
    RectF thumb{track.x + 1.0f, thumb_y, std::max(4.0f, track.w - 2.0f), thumb_h};

    bool hov = !modal_overlay_open() && !suppress_mouse_until_release_ &&
               (thumb.contains(mouse_x_, mouse_y_) || active_scrollbar_id_ == id);
    if (!modal_overlay_open() && !suppress_mouse_until_release_) {
        if (thumb.contains(mouse_x_, mouse_y_) && mouse_just_pressed_) {
            active_scrollbar_id_ = id;
            scrollbar_drag_offset_y_ = mouse_y_ - thumb_y;
        } else if (track.contains(mouse_x_, mouse_y_) && mouse_just_pressed_) {
            float target_u = std::clamp((mouse_y_ - track.y - thumb_h * 0.5f) / travel, 0.0f, 1.0f);
            scroll_y = target_u * max_scroll;
            active_scrollbar_id_ = id;
            scrollbar_drag_offset_y_ = thumb_h * 0.5f;
        }
    }

    if (active_scrollbar_id_ == id && mouse_down_) {
        float ny = mouse_y_ - scrollbar_drag_offset_y_;
        float u = std::clamp((ny - track.y) / travel, 0.0f, 1.0f);
        scroll_y = u * max_scroll;
        thumb.y = track.y + u * travel;
    }

    Color4 tc = (active_scrollbar_id_ == id) ? COL_CYAN
              : (hov ? Color4{0.38f, 0.48f, 0.62f, 0.95f}
                     : Color4{0.25f, 0.31f, 0.41f, 0.85f});
    fill_rounded_rect(thumb.x, thumb.y, thumb.w, thumb.h, 3.0f, tc);
}

void WorkbenchUI::draw_loop_overlay(RectF area) {
    if (!audio_ || !audio_->loop_enabled()) return;
    int64_t ls = audio_->loop_start_sample();
    int64_t le = audio_->loop_end_sample();
    if (le <= ls) return;
    float x0 = sample_to_x(ls, area);
    float x1 = sample_to_x(le, area);
    if (x1 < area.x || x0 > area.x + area.w) return;
    float cx0 = std::max(area.x, x0);
    float cx1 = std::min(area.x + area.w, x1);
    fill_rect(cx0, area.y, cx1 - cx0, area.h, {0.0f, 0.88f, 1.0f, 0.045f});
    if (x0 >= area.x && x0 <= area.x + area.w) {
        draw_line(x0, area.y, x0, area.y + area.h, {0.0f, 0.88f, 1.0f, 0.45f}, 1.2f);
    }
    if (x1 >= area.x && x1 <= area.x + area.w) {
        draw_line(x1, area.y, x1, area.y + area.h, {0.0f, 0.88f, 1.0f, 0.45f}, 1.2f);
    }
}

void WorkbenchUI::handle_text_input(const char* utf8_text) {
    if (!sg_edit_lyric_active_ || !utf8_text || utf8_text[0] == '\0') return;
    for (const char* p = utf8_text; *p != '\0'; ++p) {
        unsigned char uc = static_cast<unsigned char>(*p);
        if (uc >= 0x20 && sg_edit_buf_.size() < 40) {
            sg_edit_buf_.push_back(*p);
        }
    }
}

void WorkbenchUI::commit_sg_lyric_edit_locked(bool advance_next) {
    if (!sg_edit_lyric_active_) return;
    const int cur_pi = sg_edit_phrase_idx_;
    const int cur_si = sg_edit_syl_idx_;
    const bool was_new = sg_edit_is_new_note_;
    sg_edit_lyric_active_ = false;
    sg_edit_is_new_note_ = false;
    if (window_) SDL_StopTextInput(window_);
    if (!session_) return;

    std::string trimmed = sg_edit_buf_;
    while (!trimmed.empty() && trimmed.front() == ' ') trimmed.erase(trimmed.begin());
    while (!trimmed.empty() && trimmed.back() == ' ') trimmed.pop_back();
    int n_written = 0;
    VocalLayer* layer = session_->vocal_guide.active_layer();
    if (!trimmed.empty() && layer) {
        if (cur_pi >= 0 && cur_pi < static_cast<int>(layer->phrases.size())) {
            auto& ph = layer->phrases[static_cast<size_t>(cur_pi)];
            if (cur_si >= 0 && cur_si < static_cast<int>(ph.syllables.size())) {
                const std::string prev_text = ph.syllables[static_cast<size_t>(cur_si)].text;
                if (prev_text != trimmed || was_new) {
                    if (prev_text != trimmed) {
                        sg_undo_stack_.push(session_->vocal_guide);
                    }
                    n_written = update_guide_syllable_lyric(ph, cur_si, trimmed);
                    if (n_written > 0 || was_new) {
                        mark_sg_phrase_dirty(cur_pi);
                        sg_dirty_since_ms_ = 0u; // Immediate 0ms dispatch for live word resynthesis!
                        {
                            std::lock_guard<std::mutex> alk(sg_pending_audition_mutex_);
                            sg_pending_audition_after_resynth_ = {cur_pi, cur_si};
                        }
                        sg_chart_dirty_ = true;
                        const auto& sy = ph.syllables[static_cast<size_t>(cur_si)];
                        char mb[128];
                        if (n_written > 1) {
                            std::snprintf(mb, sizeof(mb), "Expanded lyric into %d notes (\"%s\"...).",
                                          n_written, sy.text.c_str());
                        } else {
                            std::snprintf(mb, sizeof(mb), "Updated word -> \"%s\" (resinging live...).",
                                          sy.text.c_str());
                        }
                        set_status(mb);
                    }
                }
            }
        }
    }
    sg_edit_phrase_idx_ = -1;
    sg_edit_syl_idx_ = -1;
    sg_edit_buf_.clear();

    // Tab advances directly to editing the next note's lyric!
    if (advance_next && layer && cur_pi >= 0 && cur_pi < static_cast<int>(layer->phrases.size())) {
        int next_pi = cur_pi;
        int next_si = cur_si + std::max(1, n_written);
        if (next_si >= static_cast<int>(layer->phrases[static_cast<size_t>(next_pi)].syllables.size())) {
            ++next_pi;
            next_si = 0;
            while (next_pi < static_cast<int>(layer->phrases.size()) &&
                   layer->phrases[static_cast<size_t>(next_pi)].syllables.empty()) {
                ++next_pi;
            }
        }
        if (next_pi < static_cast<int>(layer->phrases.size()) &&
            next_si < static_cast<int>(layer->phrases[static_cast<size_t>(next_pi)].syllables.size())) {
            sg_edit_lyric_active_ = true;
            sg_edit_is_new_note_ = false;
            sg_edit_phrase_idx_ = next_pi;
            sg_edit_syl_idx_ = next_si;
            sg_edit_buf_ = layer->phrases[static_cast<size_t>(next_pi)].syllables[static_cast<size_t>(next_si)].text;
            sg_selected_notes_ = {{next_pi, next_si}};
            if (window_) SDL_StartTextInput(window_);
        }
    }
}

void WorkbenchUI::commit_sg_lyric_edit(bool advance_next) {
    if (!sg_edit_lyric_active_) return;
    if (!session_ || !sess_mutex_) {
        cancel_sg_lyric_edit();
        return;
    }
    std::lock_guard<std::mutex> lk(*sess_mutex_);
    commit_sg_lyric_edit_locked(advance_next);
}

void WorkbenchUI::cancel_sg_lyric_edit() {
    if (!sg_edit_lyric_active_) return;
    sg_edit_lyric_active_ = false;
    sg_edit_is_new_note_ = false;
    if (window_) SDL_StopTextInput(window_);
    sg_edit_phrase_idx_ = -1;
    sg_edit_syl_idx_ = -1;
    sg_edit_buf_.clear();
}

bool WorkbenchUI::process_event(const SDL_Event& ev) {
    switch (ev.type) {
        case SDL_EVENT_TEXT_INPUT:
            handle_text_input(ev.text.text);
            break;
        case SDL_EVENT_QUIT:
        case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
            should_quit_ = true;
            return false;

        case SDL_EVENT_WINDOW_RESIZED:
            win_w_ = ev.window.data1;
            win_h_ = ev.window.data2;
            break;

        case SDL_EVENT_DROP_BEGIN:
            drag_drop_hover_ = true;
            pending_drop_files_.clear();
            break;

        case SDL_EVENT_DROP_FILE:
            if (ev.drop.data) {
                std::string p = ev.drop.data;
                if (p.rfind("file://", 0) == 0) p = p.substr(7);
                pending_drop_files_.push_back(p);
            }
            break;

        case SDL_EVENT_DROP_COMPLETE: {
            drag_drop_hover_ = false;
            SDL_Keymod mods = SDL_GetModState();
            alt_held_ = (mods & SDL_KMOD_ALT) != 0;
            if (!pending_drop_files_.empty()) {
                if (alt_held_) {
                    load_backing_file(pending_drop_files_.front());
                } else {
                    load_audio_files(pending_drop_files_);
                }
                pending_drop_files_.clear();
            }
            break;
        }

        case SDL_EVENT_MOUSE_MOTION:
            mouse_x_ = ev.motion.x;
            mouse_y_ = ev.motion.y;
            break;

        case SDL_EVENT_MOUSE_BUTTON_DOWN:
            mouse_x_ = ev.button.x;
            mouse_y_ = ev.button.y;
            if (ev.button.button == SDL_BUTTON_LEFT) {
                mouse_down_ = true;
                mouse_just_pressed_ = true;
                mouse_double_clicked_ = (ev.button.clicks >= 2);
            } else if (ev.button.button == SDL_BUTTON_RIGHT) {
                mouse_right_pressed_ = true;
            } else if (ev.button.button == SDL_BUTTON_MIDDLE) {
                ViewMode vm_now = ViewMode::AlignLanes;
                if (session_ && sess_mutex_) {
                    std::lock_guard<std::mutex> lk(*sess_mutex_);
                    vm_now = session_->view_mode;
                } else if (session_) {
                    vm_now = session_->view_mode;
                }
                if (vm_now == ViewMode::SingGuide && ev.button.clicks >= 2) {
                    sg_manual_pan_ = false;
                    sg_pitch_pan_st_ = 0.0f;
                    panning_canvas_ = false;
                    set_status("Playhead follow & pitch view centered.");
                } else {
                    panning_canvas_ = true;
                    pan_start_x_ = mouse_x_;
                    pan_start_y_ = mouse_y_;
                    pan_orig_start_ = view_start_samp_;
                    pan_orig_end_ = view_end_samp_;
                    pan_orig_pitch_min_ = pitch_min_midi_;
                    pan_orig_pitch_max_ = pitch_max_midi_;
                    pan_orig_scroll_y_ = (vm_now == ViewMode::AlignLanes) ? align_scroll_y_
                                       : (vm_now == ViewMode::SwipeComp ? comp_scroll_y_ : 0.0f);
                    pan_orig_sg_beat_left_ = sg_manual_pan_ ? sg_manual_beat_left_ : sg_last_computed_beat_left_;
                    pan_orig_sg_pitch_pan_ = sg_pitch_pan_st_;
                    if (vm_now == ViewMode::SingGuide) {
                        sg_manual_pan_ = true;
                        sg_manual_beat_left_ = std::max(-2.0, pan_orig_sg_beat_left_);
                    }
                }
            }
            break;

        case SDL_EVENT_MOUSE_BUTTON_UP:
            if (ev.button.button == SDL_BUTTON_LEFT) {
                mouse_down_ = false;
                mouse_just_released_ = true;
                suppress_mouse_until_release_ = false;
                comp_swiping_ = false;
                if (active_slider_id_ == "sg_guide_vol" && sg_guide_vol_dirty_save_ && audio_) {
                    audio_->save_audio_calibration();
                    sg_guide_vol_dirty_save_ = false;
                }
                if (sg_glide_drift_dirty_) {
                    sg_glide_drift_dirty_ = false;
                    mark_sg_selected_phrases_dirty();
                    sg_chart_dirty_ = true;
                }
                if (sg_vib_slider_dirty_) {
                    sg_vib_slider_dirty_ = false;
                    mark_sg_selected_phrases_dirty();
                    sg_chart_dirty_ = true;
                }
                if (sg_range_dragging_) {
                    sg_range_dragging_ = false;
                    sg_has_range_ = (sg_range_b1_ - sg_range_b0_ > 0.05);
                }
                if (pb_range_dragging_) {
                    pb_range_dragging_ = false;
                    pb_has_range_ = (pb_range_s1_ > pb_range_s0_);
                }
                active_slider_id_.clear();
                active_scrollbar_id_.clear();
                dragging_ruler_ = false;
                sg_dragging_ruler_ = false;
                last_ruler_seek_beat_ = -1e9;
                dragging_loop_ = false;
                if (marquee_active_) {
                    marquee_active_ = false;
                    if (session_ && sess_mutex_) {
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        if (session_->selected_take_idx >= 0 &&
                            session_->selected_take_idx < static_cast<int>(session_->takes.size())) {
                            auto& tk = session_->takes[session_->selected_take_idx];
                            selected_blob_idx_ = -1;
                            for (int bi = 0; bi < static_cast<int>(tk.blobs.size()); ++bi) {
                                if (tk.blobs[bi].selected) { selected_blob_idx_ = bi; break; }
                            }
                        }
                    }
                }
                if (drag_pin_take_ >= 0) {
                    const int pti = drag_pin_take_;
                    const int ppi = drag_pin_idx_;
                    const int64_t orig_dst = drag_pin_orig_dst_;
                    const int64_t orig_src = drag_pin_orig_src_;
                    const bool eff_edit_markers = (align_pin_tool_ == AlignPinTool::EditMarkers) ^ ctrl_held_;
                    bool should_stretch_render = false;
                    int64_t span_s0 = std::max<int64_t>(0, drag_pin_min_dst_ - 960);
                    int64_t span_s1 = std::max<int64_t>(span_s0 + 1, drag_pin_max_dst_ + 960);
                    if (session_ && sess_mutex_) {
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        if (pti >= 0 && pti < static_cast<int>(session_->takes.size()) &&
                            ppi >= 0 && ppi < static_cast<int>(session_->takes[static_cast<size_t>(pti)].warp_pins.size())) {
                            auto& tk = session_->takes[static_cast<size_t>(pti)];
                            const auto& pin = tk.warp_pins[static_cast<size_t>(ppi)];
                            const bool moved_dst = (pin.dst_sample != orig_dst);
                            const bool slipped_src = (pin.src_sample != orig_src);
                            auto [cs0, cs1] = active_clip_bounds_samples(tk);
                            if (cs1 <= cs0) { cs0 = 0; cs1 = total_timeline_samples_locked(); }
                            int64_t zl = (ppi > 0) ? std::max(cs0, tk.warp_pins[static_cast<size_t>(ppi - 1)].dst_sample) : cs0;
                            int64_t zr = (ppi + 1 < static_cast<int>(tk.warp_pins.size()))
                                ? std::min(cs1, tk.warp_pins[static_cast<size_t>(ppi + 1)].dst_sample) : cs1;
                            if (zr <= zl) { zl = std::max<int64_t>(0, pin.dst_sample - 960); zr = pin.dst_sample + 960; }
                            span_s0 = zl;
                            span_s1 = zr;
                            if (!eff_edit_markers && moved_dst && !slipped_src) {
                                rebuild_dtw_map_from_warp_pins(tk);
                                should_stretch_render = true;
                            } else if (eff_edit_markers && (moved_dst || slipped_src)) {
                                set_status("Slipped marker along " + tk.name + " (no stretch or re-render).");
                            }
                        }
                    }
                    drag_pin_take_ = -1;
                    drag_pin_idx_ = -1;
                    if (should_stretch_render) {
                        drag_pin_min_dst_ = span_s0;
                        drag_pin_max_dst_ = span_s1;
                        pending_take_idx_ = pti;
                        pending_action_ = "render_pin_span";
                    }
                }
                if (drag_blob_idx_ >= 0) {
                    if (session_ && sess_mutex_) {
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        if (session_->selected_take_idx >= 0 &&
                            session_->selected_take_idx < static_cast<int>(session_->takes.size())) {
                            const auto& tk = session_->takes[static_cast<size_t>(session_->selected_take_idx)];
                            int f_min = 1 << 30, f_max = -1;
                            for (const auto& b : tk.blobs) {
                                if (b.selected) {
                                    f_min = std::min(f_min, b.start_frame);
                                    f_max = std::max(f_max, b.end_frame);
                                }
                            }
                            if (f_max > f_min) {
                                pb_edit_min_frame_ = f_min;
                                pb_edit_max_frame_ = f_max;
                            }
                        }
                    }
                    re_render_take_idx_ = session_ ? session_->selected_take_idx : -1;
                    needs_re_render_take_ = true;
                    drag_blob_idx_ = -1;
                    drag_chord_note_idx_ = -1;
                    drag_blob_mode_ = 0;
                    drag_multi_orig_vals_.clear();
                }
                if (sg_drag_mode_ != 0) {
                    if (sg_drag_mode_ >= 1 && sg_drag_mode_ <= 3 && sg_drag_changed_) {
                        if (!sg_slicer_pitch_drag_) {
                            sg_undo_stack_.push(sg_drag_base_guide_);
                        }
                        mark_sg_selected_phrases_dirty();
                        sg_chart_dirty_.store(true, std::memory_order_release);
                    }
                    sg_drag_mode_ = 0;
                    sg_drag_axis_lock_ = 0;
                    sg_slicer_pitch_drag_ = false;
                    sg_drag_changed_ = false;
                    sg_drag_anchor_ = {};
                    sg_drag_base_selected_.clear();
                    sg_marquee_base_selected_.clear();
                    sg_last_audition_st_ = -9999;
                }
            } else if (ev.button.button == SDL_BUTTON_MIDDLE) {
                panning_canvas_ = false;
            }
            break;

        case SDL_EVENT_MOUSE_WHEEL: {
            SDL_Keymod mods = SDL_GetModState();
            shift_held_ = (mods & SDL_KMOD_SHIFT) != 0;
            ctrl_held_ = (mods & SDL_KMOD_CTRL) != 0;
            alt_held_ = (mods & SDL_KMOD_ALT) != 0;

            if (is_select_open()) {
                select_scroll_y_ = std::clamp(select_scroll_y_ - ev.wheel.y * 32.0f, 0.0f, select_max_scroll_);
                break;
            }

            if (session_ && sess_mutex_) {
                ViewMode vm_now = ViewMode::AlignLanes;
                {
                    std::lock_guard<std::mutex> lk(*sess_mutex_);
                    vm_now = session_->view_mode;
                }
                if (vm_now == ViewMode::SingGuide) {
                    if (sg_guide_vol_rect_.contains(mouse_x_, mouse_y_) && audio_) {
                        float cur_db = audio_->guide_gain_db();
                        float next_db = std::clamp(std::round((cur_db + ev.wheel.y * 1.0f) * 2.0f) * 0.5f, -24.0f, 12.0f);
                        audio_->set_guide_gain_db(next_db, true);
                        {
                            std::lock_guard<std::mutex> lk(*sess_mutex_);
                            session_->vocal_guide.guide_gain_db = next_db;
                        }
                        sg_chart_dirty_ = true;
                        break;
                    }
                    if (sg_highway_rect_.contains(mouse_x_, mouse_y_) || sg_ruler_rect_.contains(mouse_x_, mouse_y_)) {
                        if (shift_held_ || std::fabs(ev.wheel.x) > 0.01f) {
                            double dir = (std::fabs(ev.wheel.x) > 0.01f ? ev.wheel.x : -ev.wheel.y);
                            double cur_left = sg_manual_pan_ ? sg_manual_beat_left_ : sg_last_computed_beat_left_;
                            sg_manual_pan_ = true;
                            sg_manual_beat_left_ = std::max(-2.0, cur_left + dir * 2.0);
                            break;
                        }
                        float factor = (ev.wheel.y > 0.0f) ? 0.85f : 1.18f;
                        sg_zoom_bars_ = std::clamp(sg_zoom_bars_ * factor, 0.5f, 12.0f);
                        {
                            std::lock_guard<std::mutex> lk(*sess_mutex_);
                            session_->vocal_guide.zoom_bars = sg_zoom_bars_;
                        }
                        if (audio_) audio_->set_sing_zoom_bars(sg_zoom_bars_, false);
                        sg_prefs_dirty_save_ = true;
                        sg_chart_dirty_ = true;
                        break;
                    }
                }
            }

            if (takes_list_rect_.contains(mouse_x_, mouse_y_)) {
                takes_scroll_y_ = std::clamp(takes_scroll_y_ - ev.wheel.y * 42.0f, 0.0f, takes_max_scroll_);
                break;
            }
            if (inspector_rect_.contains(mouse_x_, mouse_y_)) {
                inspector_scroll_y_ = std::clamp(inspector_scroll_y_ - ev.wheel.y * 42.0f, 0.0f, inspector_max_scroll_);
                break;
            }

            RectF canvas{SIDEBAR_W, TOP_BAR_H + MODE_STRIP_H + RULER_H,
                         static_cast<float>(win_w_) - SIDEBAR_W,
                         static_cast<float>(win_h_) - TOP_BAR_H - MODE_STRIP_H - RULER_H - BOTTOM_BAR_H};
            if (canvas.contains(mouse_x_, mouse_y_)) {
                if (shift_held_ || std::abs(ev.wheel.x) > 0.01f) {
                    // Horizontal pan
                    double span = view_end_samp_ - view_start_samp_;
                    double shift = (std::abs(ev.wheel.x) > 0.01f ? ev.wheel.x : -ev.wheel.y) * span * 0.12;
                    double total = static_cast<double>(total_timeline_samples());
                    view_start_samp_ = std::clamp(view_start_samp_ + shift, 0.0, std::max(0.0, total - span));
                    view_end_samp_ = view_start_samp_ + span;
                } else if (!ctrl_held_ && session_ && session_->view_mode == ViewMode::AlignLanes &&
                           (align_max_scroll_ > 1.0f || alt_held_)) {
                    align_scroll_y_ = std::clamp(align_scroll_y_ - ev.wheel.y * 48.0f, 0.0f, align_max_scroll_);
                } else if (!ctrl_held_ && session_ && session_->view_mode == ViewMode::SwipeComp &&
                           (comp_max_scroll_ > 1.0f || alt_held_)) {
                    comp_scroll_y_ = std::clamp(comp_scroll_y_ - ev.wheel.y * 48.0f, 0.0f, comp_max_scroll_);
                } else if (ctrl_held_ && session_ && session_->view_mode == ViewMode::PitchBlobs) {
                    // Vertical pitch zoom (8..42 semitones) anchored around mouse MIDI pitch!
                    float cur_span = std::max(6.0f, pitch_max_midi_ - pitch_min_midi_);
                    float factor = (ev.wheel.y > 0.0f) ? 0.84f : 1.19f;
                    float new_span = std::clamp(cur_span * factor, 8.0f, 42.0f);
                    float u = std::clamp(1.0f - (mouse_y_ - canvas.y) / std::max(1.0f, canvas.h), 0.0f, 1.0f);
                    float anchor_m = pitch_min_midi_ + u * cur_span;
                    float new_min = std::clamp(anchor_m - u * new_span, 24.0f, 96.0f - new_span);
                    pitch_min_midi_ = new_min;
                    pitch_max_midi_ = new_min + new_span;
                } else if (alt_held_ && session_ && session_->view_mode == ViewMode::PitchBlobs) {
                    float shift_m = ev.wheel.y * 2.0f;
                    float span_m = pitch_max_midi_ - pitch_min_midi_;
                    pitch_min_midi_ = std::clamp(pitch_min_midi_ + shift_m, 24.0f, 96.0f - span_m);
                    pitch_max_midi_ = pitch_min_midi_ + span_m;
                } else {
                    // Cursor-anchored smooth time zoom (1x .. 64x)
                    double total = static_cast<double>(total_timeline_samples());
                    double span = view_end_samp_ - view_start_samp_;
                    double factor = (ev.wheel.y > 0) ? 0.80 : 1.25;
                    double new_span = std::clamp(span * factor, static_cast<double>(SAMPLE_RATE) * 0.25, total);
                    double u = std::clamp(static_cast<double>(mouse_x_ - canvas.x) / std::max(1.0, static_cast<double>(canvas.w)), 0.0, 1.0);
                    double anchor = view_start_samp_ + u * span;
                    view_start_samp_ = std::clamp(anchor - u * new_span, 0.0, std::max(0.0, total - new_span));
                    view_end_samp_ = view_start_samp_ + new_span;
                }
            }
            break;
        }

        case SDL_EVENT_KEY_DOWN: {
            SDL_Keymod mods = SDL_GetModState();
            shift_held_ = (mods & SDL_KMOD_SHIFT) != 0;
            ctrl_held_ = (mods & SDL_KMOD_CTRL) != 0;
            alt_held_ = (mods & SDL_KMOD_ALT) != 0;
            SDL_Keycode sym = ev.key.key;

            // Inline SingGuide syllable text editor captures keyboard input cleanly
            if (sg_edit_lyric_active_) {
                if (sym == SDLK_RETURN || sym == SDLK_KP_ENTER) {
                    commit_sg_lyric_edit(false);
                } else if (sym == SDLK_TAB) {
                    commit_sg_lyric_edit(true);
                } else if (sym == SDLK_ESCAPE) {
                    cancel_sg_lyric_edit();
                } else if (sym == SDLK_BACKSPACE && !sg_edit_buf_.empty()) {
                    // Pop one UTF-8 character safely
                    while (!sg_edit_buf_.empty() && (static_cast<unsigned char>(sg_edit_buf_.back()) & 0xC0u) == 0x80u) {
                        sg_edit_buf_.pop_back();
                    }
                    if (!sg_edit_buf_.empty()) sg_edit_buf_.pop_back();
                }
                break;
            }

            if (sym == SDLK_SPACE) {
                if (!ev.key.repeat) {
                    if (on_toggle_transport_) {
                        on_toggle_transport_();
                    } else if (audio_) {
                        audio_->toggle_play();
                    }
                }
            } else if (sym == SDLK_R && !ctrl_held_ && !alt_held_ && session_ && audio_ &&
                       session_->view_mode == ViewMode::SingGuide) {
                if (audio_->is_replaying_take()) {
                    audio_->stop_replay();
                    set_status("Stopped take replay.");
                } else {
                    int target_idx = -1;
                    {
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        const std::string& lid = session_->vocal_guide.active_layer_id;
                        for (int i = static_cast<int>(session_->takes.size()) - 1; i >= 0; --i) {
                            const auto& tk = session_->takes[static_cast<size_t>(i)];
                            if (!tk.trashed && (lid.empty() || tk.layer_id == lid)) { target_idx = i; break; }
                        }
                    }
                    if (audio_->replay_take(target_idx)) {
                        set_status("Replaying last take on headphones (press R to stop).");
                    } else {
                        set_status("No recorded take available to replay yet.");
                    }
                }
            } else if (sym == SDLK_ESCAPE && pb_ctx_menu_open_) {
                pb_ctx_menu_open_ = false;
            } else if (sym == SDLK_ESCAPE && take_ctx_menu_open_) {
                take_ctx_menu_open_ = false;
            } else if (sym == SDLK_ESCAPE && sg_ctx_menu_open_) {
                sg_ctx_menu_open_ = false;
            } else if (sym == SDLK_ESCAPE && is_select_open()) {
                open_select_id_.clear();
                select_open_anim_ = 0.0f;
                select_sb_dragging_ = false;
            } else if (sym == SDLK_ESCAPE && output_picker_open_) {
                output_picker_open_ = false;
            } else if (sym == SDLK_V && !ctrl_held_ && !alt_held_ && !sg_edit_lyric_active_) {
                editor_tool_ = PianoRollTool::Grabber;
                set_status("Tool -> Grabber [V] (drag pitch/timing, edges resize, marquee select)");
            } else if (sym == SDLK_C && !ctrl_held_ && !alt_held_ && !sg_edit_lyric_active_) {
                editor_tool_ = PianoRollTool::Slicer;
                set_status("Tool -> Slicer [C] (click-and-drag word/note to chop & bend pitch)");
            } else if (sym == SDLK_T && !ctrl_held_ && !alt_held_ && !sg_edit_lyric_active_) {
                editor_tool_ = PianoRollTool::TimeRange;
                set_status("Tool -> Time Range [T] (drag time span, press S to slice boundaries)");
            } else if (sym == SDLK_ESCAPE && session_ && session_->view_mode == ViewMode::SingGuide) {
                sg_selected_notes_.clear();
                sg_has_range_ = false;
                sg_show_demo_tooltip_ = false;
            } else if ((sym == SDLK_DELETE || sym == SDLK_BACKSPACE) && !ctrl_held_ && !alt_held_ &&
                       session_ && sess_mutex_ && session_->view_mode == ViewMode::SingGuide && !sg_selected_notes_.empty()) {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (VocalLayer* l = session_->vocal_guide.active_layer()) {
                    VocalGuide before = session_->vocal_guide;
                    sg_undo_stack_.push(before);
                    int n_del = guide_delete_notes(*l, sg_selected_notes_);
                    sg_selected_notes_.clear();
                    sg_show_demo_tooltip_ = false;
                    if (n_del > 0) {
                        for (int pi : diff_guide_phrase_indices(before, session_->vocal_guide)) mark_sg_phrase_dirty(pi);
                        sg_chart_dirty_ = true;
                        set_status("Deleted " + std::to_string(n_del) + " note(s) from Piano Roll (Ctrl+Z to undo).");
                    }
                }
            } else if ((sym == SDLK_DELETE || sym == SDLK_BACKSPACE) && !ctrl_held_ && !alt_held_ &&
                       !sg_edit_lyric_active_ && !modal_overlay_open() &&
                       session_ && sess_mutex_) {
                int del_idx = -1;
                {
                    std::lock_guard<std::mutex> lk(*sess_mutex_);
                    if ((session_->view_mode == ViewMode::AlignLanes || session_->view_mode == ViewMode::SwipeComp) &&
                        session_->selected_take_idx >= 0 &&
                        session_->selected_take_idx < static_cast<int>(session_->takes.size())) {
                        del_idx = session_->selected_take_idx;
                    }
                }
                if (del_idx >= 0) {
                    delete_take_at(del_idx);
                }
            } else if (sym == SDLK_S && !ctrl_held_ && !alt_held_ &&
                       session_ && sess_mutex_ && session_->view_mode == ViewMode::SingGuide) {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (VocalLayer* l = session_->vocal_guide.active_layer()) {
                    const float kb_win_b = std::clamp(sg_zoom_bars_, 0.5f, 12.0f) * 4.0f;
                    const float kb_px_b = (sg_highway_rect_.w > 1.0f ? sg_highway_rect_.w : static_cast<float>(win_w_) - 56.0f) / std::max(0.25f, kb_win_b);
                    const double kb_snap = resolve_snap_beats(kb_px_b);
                    const double kb_min_d = (kb_snap > 1e-6) ? std::clamp(kb_snap, 0.03125, 0.125) : 0.03125;
                    if (sg_has_range_ && sg_range_b1_ > sg_range_b0_ + 0.05) {
                        VocalGuide snap_before = session_->vocal_guide;
                        std::vector<GuideNoteRef> inside;
                        int n_sp = guide_split_range_edges(*l, sg_range_b0_, sg_range_b1_, kb_min_d, &inside);
                        if (n_sp > 0) {
                            sg_undo_stack_.push(snap_before);
                            sg_selected_notes_ = inside;
                            mark_sg_selected_phrases_dirty();
                            sg_chart_dirty_.store(true, std::memory_order_release);
                            set_status("Sliced " + std::to_string(n_sp) + " boundary cut(s) across Time Range.");
                        }
                    } else {
                        GuideNoteRef target = (sg_hover_note_.phrase_idx >= 0) ? sg_hover_note_
                                            : (!sg_selected_notes_.empty() ? sg_selected_notes_.front() : GuideNoteRef{});
                        double s_beat = (sg_hover_note_.phrase_idx >= 0) ? sg_hover_beat_ : -1.0;
                        if (target.phrase_idx >= 0) {
                            VocalGuide snap_before = session_->vocal_guide;
                            GuideNoteRef second{};
                            if (guide_split_note(*l, target, s_beat, kb_min_d, &second)) {
                                sg_undo_stack_.push(snap_before);
                                sg_selected_notes_ = {second};
                                mark_sg_phrase_dirty(target.phrase_idx);
                                sg_chart_dirty_.store(true, std::memory_order_release);
                                set_status("Sliced note into melisma segments (Ctrl+Z to undo).");
                            }
                        }
                    }
                }
            } else if (sym == SDLK_A && ctrl_held_ && session_ && sess_mutex_ && session_->view_mode == ViewMode::SingGuide) {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                sg_selected_notes_.clear();
                if (const VocalLayer* l = session_->vocal_guide.active_layer()) {
                    for (int pi = 0; pi < static_cast<int>(l->phrases.size()); ++pi) {
                        for (int si = 0; si < static_cast<int>(l->phrases[static_cast<size_t>(pi)].syllables.size()); ++si) {
                            sg_selected_notes_.push_back({pi, si});
                        }
                    }
                }
                set_status("Selected all " + std::to_string(sg_selected_notes_.size()) + " notes in Piano Roll.");
            } else if (sym == SDLK_1 && session_ && sess_mutex_) {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (session_->comp_solo) {
                    session_->comp_solo = false;
                    if (audio_) audio_->bump_session_audio_gen();
                }
                session_->view_mode = ViewMode::SingGuide;
                sg_chart_dirty_ = true;
            } else if (sym == SDLK_2 && session_ && sess_mutex_) {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (session_->comp_solo) {
                    session_->comp_solo = false;
                    if (audio_) audio_->bump_session_audio_gen();
                }
                session_->view_mode = ViewMode::PitchBlobs;
                sg_chart_dirty_ = true;
            } else if (sym == SDLK_3 && session_ && sess_mutex_) {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (session_->comp_solo) {
                    session_->comp_solo = false;
                    if (audio_) audio_->bump_session_audio_gen();
                }
                session_->view_mode = ViewMode::AlignLanes;
                sg_chart_dirty_ = true;
            } else if (sym == SDLK_4 && session_ && sess_mutex_) {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                session_->view_mode = ViewMode::SwipeComp;
                sg_chart_dirty_ = true;
                if (session_->comp_slices.empty() && !session_->takes.empty()) {
                    pending_action_ = "auto_comp";
                }
            } else if (sym == SDLK_B && session_ && sess_mutex_) {
                bool bp = false;
                {
                    std::lock_guard<std::mutex> lk(*sess_mutex_);
                    session_->bypass_processed = !session_->bypass_processed;
                    bp = session_->bypass_processed;
                    if (audio_) audio_->bump_session_audio_gen();
                }
                set_status(bp ? "BYPASS ON — Listening to RAW original takes."
                              : "PROCESSED ON — Listening to aligned & tuned takes.");
            } else if (sym == SDLK_G && session_ && sess_mutex_) {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                session_->show_ghost_takes = !session_->show_ghost_takes;
            } else if (sym == SDLK_Z && ctrl_held_ && shift_held_) {
                redo();
            } else if (sym == SDLK_Y && ctrl_held_) {
                redo();
            } else if (sym == SDLK_Z && ctrl_held_) {
                undo();
            } else if (sym == SDLK_S && ctrl_held_) {
                pending_action_ = "save_session";
            } else if (sym == SDLK_O && ctrl_held_) {
                pending_action_ = "reload_session";
            } else if (sym == SDLK_A && ctrl_held_ && session_ && sess_mutex_) {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (session_->view_mode == ViewMode::PitchBlobs &&
                    session_->selected_take_idx >= 0 &&
                    session_->selected_take_idx < static_cast<int>(session_->takes.size())) {
                    auto& tk = session_->takes[session_->selected_take_idx];
                    for (auto& b : tk.blobs) b.selected = true;
                    selected_blob_idx_ = tk.blobs.empty() ? -1 : 0;
                    set_status("Selected all " + std::to_string(tk.blobs.size()) + " pitch blobs.");
                }
            } else if (sym == SDLK_ESCAPE && session_ && session_->view_mode == ViewMode::PitchBlobs) {
                if (session_->selected_take_idx >= 0 &&
                    session_->selected_take_idx < static_cast<int>(session_->takes.size())) {
                    clear_blob_selection(session_->takes[session_->selected_take_idx]);
                    selected_blob_idx_ = -1;
                }
            } else if ((sym == SDLK_S || sym == SDLK_X) && !ctrl_held_ && !alt_held_ &&
                       session_ && sess_mutex_ && session_->view_mode == ViewMode::PitchBlobs) {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (session_->selected_take_idx >= 0 && session_->selected_take_idx < static_cast<int>(session_->takes.size())) {
                    auto& tk = session_->takes[session_->selected_take_idx];
                    if (sym == SDLK_S && pb_has_range_ && pb_range_s1_ > pb_range_s0_) {
                        push_undo_snapshot();
                        int n_sp = split_blobs_at_sample_range(tk, pb_range_s0_, pb_range_s1_);
                        if (n_sp > 0) {
                            compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
                            pb_edit_min_frame_ = static_cast<int>(pb_range_s0_ / HOP_SAMPLES);
                            pb_edit_max_frame_ = static_cast<int>(pb_range_s1_ / HOP_SAMPLES);
                            re_render_take_idx_ = session_->selected_take_idx;
                            needs_re_render_take_ = true;
                            set_status("Sliced " + std::to_string(n_sp) + " boundary cut(s) across Time Range.");
                        }
                    } else {
                        int split_f = -1;
                        if (sym == SDLK_S && pb_hover_blob_idx_ >= 0 && pb_hover_frame_ > 0) {
                            split_f = pb_hover_frame_;
                        } else if (sym == SDLK_S && selected_blob_idx_ >= 0 && selected_blob_idx_ < static_cast<int>(tk.blobs.size())) {
                            const auto& sb = tk.blobs[static_cast<size_t>(selected_blob_idx_)];
                            split_f = (sb.start_frame + sb.end_frame) / 2;
                        } else if (audio_) {
                            split_f = static_cast<int>(audio_->playhead_sample() / HOP_SAMPLES);
                        }
                        if (split_f > 0) {
                            push_undo_snapshot();
                            if (split_blob_at_frame(tk, split_f)) {
                                compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
                                re_render_take_idx_ = session_->selected_take_idx;
                                needs_re_render_take_ = true;
                                set_status("Split sung note into two editable segments (Ctrl+Z to undo).");
                            }
                        }
                    }
                }
            } else if ((sym == SDLK_J || sym == SDLK_M) && !ctrl_held_ && !alt_held_ &&
                       session_ && sess_mutex_ && session_->view_mode == ViewMode::PitchBlobs && selected_blob_idx_ >= 0) {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (session_->selected_take_idx >= 0 && session_->selected_take_idx < static_cast<int>(session_->takes.size())) {
                    auto& tk = session_->takes[session_->selected_take_idx];
                    push_undo_snapshot();
                    if (merge_blob_with_next(tk, selected_blob_idx_)) {
                        compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
                        re_render_take_idx_ = session_->selected_take_idx;
                        needs_re_render_take_ = true;
                        set_status("Merged pitch blob with next neighbor (Ctrl+Z to undo).");
                    }
                }
            } else if (sym == SDLK_0) {
                view_start_samp_ = 0.0;
                view_end_samp_ = static_cast<double>(total_timeline_samples());
            }
            break;
        }

        case SDL_EVENT_KEY_UP: {
            SDL_Keymod mods = SDL_GetModState();
            shift_held_ = (mods & SDL_KMOD_SHIFT) != 0;
            ctrl_held_ = (mods & SDL_KMOD_CTRL) != 0;
            alt_held_ = (mods & SDL_KMOD_ALT) != 0;
            break;
        }

        default:
            break;
    }
    return true;
}

void WorkbenchUI::render_top_bar() {
    fill_rounded_rect_grad(0, 0, static_cast<float>(win_w_), TOP_BAR_H, 0.0f,
                           {0.088f, 0.100f, 0.128f, 1.0f}, COL_PANEL);
    draw_line(0, TOP_BAR_H - 0.5f, static_cast<float>(win_w_), TOP_BAR_H - 0.5f, COL_BORDER, 1.0f);

    auto draw_vdiv = [&](float dx) {
        draw_line(dx, 14.0f, dx, TOP_BAR_H - 14.0f, {0.26f, 0.30f, 0.38f, 0.55f}, 1.0f);
    };

    const float by = 13.0f;
    const float bh = 30.0f;

    // -----------------------------------------------------------------------
    // Zone 1 (Left): Brand + Transport + Musical Key
    // -----------------------------------------------------------------------
    fill_rounded_rect_grad(12, by, 102, bh, 7.0f, {0.02f, 0.24f, 0.32f, 1.0f}, {0.01f, 0.16f, 0.22f, 1.0f});
    stroke_rounded_rect(12, by, 102, bh, 7.0f, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.85f}, 1.2f);
    fill_circle(24.0f, by + bh * 0.5f, 3.5f, COL_CYAN, 12);
    draw_text("NOVA ALIGN", 32.0f, by + 7.5f, COL_TEXT, true, true);

    float x = 122.0f;
    bool playing = audio_ && audio_->is_actively_playing();
    {
        RectF pr{x, by, 72.0f, bh};
        bool can_hit = !modal_overlay_open() && !suppress_mouse_until_release_;
        bool hov = can_hit && pr.contains(mouse_x_, mouse_y_);
        float ht = animate_scalar("h:play", hov ? 1.0f : 0.0f, 20.0f);
        float at = animate_scalar("a:play", playing ? 1.0f : 0.0f, 18.0f);
        Color4 bg_top = lerp_col(lerp_col(COL_CARD, COL_CARD_HI, ht), {0.06f, 0.30f, 0.22f, 1.0f}, at);
        Color4 bg_bot = lift_col(bg_top, -0.02f);
        Color4 bd = lerp_col(lerp_col(COL_BORDER, COL_BORDER_HI, ht), COL_EMERALD, at);
        fill_rounded_rect_grad(pr.x, pr.y, pr.w, pr.h, 7.0f, bg_top, bg_bot);
        stroke_rounded_rect(pr.x, pr.y, pr.w, pr.h, 7.0f, bd, playing ? 1.35f : 1.0f);
        draw_play_icon(pr.x + 16.0f, pr.y + pr.h * 0.5f, 11.0f, playing, playing ? COL_EMERALD : COL_TEXT);
        draw_text(playing ? "Stop" : "Play", pr.x + 28.0f, pr.y + 7.5f,
                  playing ? COL_TEXT : lerp_col(COL_TEXT_SUB, COL_TEXT, ht), true, true);
        if (hov && mouse_just_pressed_) {
            if (on_toggle_transport_) on_toggle_transport_();
            else if (audio_) audio_->toggle_play();
        }
    }
    x += 80.0f;
    draw_vdiv(x);
    x += 8.0f;

    static const std::vector<SelectOption> KEY_OPTS = {
        {"C", ""}, {"C#", "Db"}, {"D", ""}, {"D#", "Eb"}, {"E", ""}, {"F", ""},
        {"F#", "Gb"}, {"G", ""}, {"G#", "Ab"}, {"A", ""}, {"A#", "Bb"}, {"B", ""}
    };
    const bool key_auto = session_->follow_daw_key;
    const std::string key_mode_tag = key_auto ? "Auto" : "Manual";
    const std::string key_tip = key_auto
        ? "Auto — inheriting project key from your DAW (or detected from audio). Pick a key here to switch to Manual."
        : "Manual override — enable Follow DAW Key in Menu to re-sync automatically with your DAW.";
    RectF key_r{x, by, 48.0f, bh};
    draw_select("sel_key_root", key_r, note_name_pc(session_->key_root_pc),
                KEY_OPTS, std::clamp(session_->key_root_pc, 0, 11),
                [this](int idx) {
                    session_->key_root_pc = std::clamp(idx, 0, 11);
                    session_->follow_daw_key = false;
                    re_render_take_idx_ = session_->selected_take_idx;
                    needs_re_render_take_ = true;
                    sg_chart_dirty_ = true;
                    set_status(std::string("Project key -> ") + note_name_pc(session_->key_root_pc) + " " +
                               scale_name(session_->scale_kind) +
                               " (Manual — enable Follow DAW Key in Menu to re-sync)");
                }, COL_CYAN, 110.0f);
    register_tooltip("tip_key_root", key_r,
                     std::string("Project Key Root (") + key_mode_tag + ")", key_tip);
    x += 52.0f;

    static const std::vector<SelectOption> SCALE_OPTS = {
        {"Chromatic", "12-tone"}, {"Major", "Ionian"}, {"Minor", "Aeolian"},
        {"Harm Minor", "Raised 7"}, {"Dorian", "Minor 6"}, {"Mixolydian", "Flat 7"},
        {"Maj Pent", "5-note"}, {"Min Pent", "5-note"}
    };
    RectF scale_r{x, by, 92.0f, bh};
    draw_select("sel_scale", scale_r, scale_name(session_->scale_kind),
                SCALE_OPTS, std::clamp(static_cast<int>(session_->scale_kind), 0, 7),
                [this](int idx) {
                    session_->scale_kind = std::clamp(idx, 0, 7);
                    session_->follow_daw_key = false;
                    re_render_take_idx_ = session_->selected_take_idx;
                    needs_re_render_take_ = true;
                    sg_chart_dirty_ = true;
                    set_status(std::string("Project key -> ") + note_name_pc(session_->key_root_pc) + " " +
                               scale_name(session_->scale_kind) +
                               " (Manual — enable Follow DAW Key in Menu to re-sync)");
                }, COL_CYAN, 176.0f);
    register_tooltip("tip_scale", scale_r,
                     std::string("Project Scale (") + key_mode_tag + ")", key_tip);
    const float left_end = x + 92.0f;

    // -----------------------------------------------------------------------
    // Zone 3 (Right): Calm, max-3-item contextual cluster
    // -----------------------------------------------------------------------
    const ViewMode vm = session_->view_mode;
    const bool is_sing = (vm == ViewMode::SingGuide);
    float right_w = 54.0f + 6.0f + 82.0f; // Save + Menu v
    right_w += is_sing ? (96.0f + 6.0f) : (126.0f + 13.0f); // Mic Pill OR Render to Bitwig + divider
    const float right_start = static_cast<float>(win_w_) - 12.0f - right_w;

    // -----------------------------------------------------------------------
    // Zone 2 (Center): Guided 3-Mode Workflow Switcher (Comp hidden in Menu!)
    // -----------------------------------------------------------------------
    {
        struct ViewTab { ViewMode mode; const char* label; const char* short_lbl; Color4 accent; const char* tip; const char* key; };
        const bool show_comp_tab = (vm == ViewMode::SwipeComp);
        static const ViewTab ALL_TABS[4] = {
            {ViewMode::SingGuide,  "1 Guide & Sing", "1 Guide", COL_EMERALD, "Follow lyrics & edit melody notes.", "1"},
            {ViewMode::PitchBlobs, "2 Tune Vocal",   "2 Tune",  COL_VIOLET,  "Chop, bend & smooth recorded vocals.", "2"},
            {ViewMode::AlignLanes, "3 Align Layers", "3 Align", COL_CYAN,    "Time-lock doubles & harmonies to Guide.", "3"},
            {ViewMode::SwipeComp,  "4 Comp",         "4 Comp",  COL_AMBER,   "Pick best phrases across multiple takes.", "4"},
        };
        const int tab_count = show_comp_tab ? 4 : 3;
        const float pad = 3.0f;
        const float zone_l = left_end + 10.0f;
        const float zone_r = right_start - 10.0f;
        const float avail_center = std::max(120.0f, zone_r - zone_l);
        const float ideal_seg_w = show_comp_tab ? 104.0f : 114.0f;
        const float seg_w = std::clamp((avail_center - pad * 2.0f) / static_cast<float>(tab_count), 54.0f, ideal_seg_w);
        bool use_short_lbl = false;
        for (int i = 0; i < tab_count; ++i) {
            if (measure_text_w(ALL_TABS[i].label, true, true) + 12.0f > seg_w) {
                use_short_lbl = true;
                break;
            }
        }
        const float track_w = seg_w * static_cast<float>(tab_count) + pad * 2.0f;
        const float ideal_cx = (static_cast<float>(win_w_) - track_w) * 0.5f;
        const float max_tx = std::max(zone_l, zone_r - track_w);
        const float track_x = std::clamp(ideal_cx, zone_l, max_tx);

        RectF track{track_x, by, track_w, bh};
        fill_rounded_rect(track.x, track.y, track.w, track.h, 8.0f, {0.055f, 0.064f, 0.084f, 1.0f});
        stroke_rounded_rect(track.x, track.y, track.w, track.h, 8.0f, {0.18f, 0.21f, 0.28f, 0.9f}, 1.0f);

        int active_ti = 0;
        for (int i = 0; i < tab_count; ++i) {
            if (session_->view_mode == ALL_TABS[i].mode) { active_ti = i; break; }
        }
        float target_x = track.x + pad + active_ti * seg_w;
        float min_px = track.x + pad;
        float max_px = track.x + pad + (tab_count - 1) * seg_w;
        if (!seg_pill_init_ || snap_animations_) {
            seg_pill_x_ = target_x;
            seg_pill_w_ = seg_w;
            seg_pill_init_ = true;
        } else {
            seg_pill_x_ = std::clamp(seg_pill_x_, min_px, max_px);
            float dx = target_x - seg_pill_x_;
            if (std::fabs(dx) > 0.25f) {
                seg_pill_x_ += dx * (1.0f - std::exp(-22.0f * anim_dt_));
                any_anim_active_ = true;
            } else {
                seg_pill_x_ = target_x;
            }
            seg_pill_w_ = seg_w;
        }

        Color4 acc = ALL_TABS[active_ti].accent;
        fill_rounded_rect_grad(seg_pill_x_, track.y + pad, seg_pill_w_, track.h - pad * 2.0f, 6.0f,
                               {acc.r * 0.28f + 0.04f, acc.g * 0.28f + 0.05f, acc.b * 0.28f + 0.07f, 1.0f},
                               {acc.r * 0.18f + 0.03f, acc.g * 0.18f + 0.03f, acc.b * 0.18f + 0.05f, 1.0f});
        stroke_rounded_rect(seg_pill_x_, track.y + pad, seg_pill_w_, track.h - pad * 2.0f, 6.0f,
                            {acc.r, acc.g, acc.b, 0.85f}, 1.15f);

        for (int i = 0; i < tab_count; ++i) {
            RectF sr{track.x + pad + i * seg_w, track.y + pad, seg_w, track.h - pad * 2.0f};
            bool is_act = (i == active_ti);
            bool hov = !is_select_open() && sr.contains(mouse_x_, mouse_y_);
            float ht = animate_scalar("seg:" + std::to_string(i), hov ? 1.0f : 0.0f, 20.0f);
            if (!is_act && ht > 0.02f) {
                fill_rounded_rect(sr.x + 1.0f, sr.y + 1.0f, sr.w - 2.0f, sr.h - 2.0f, 5.0f,
                                  {1.0f, 1.0f, 1.0f, 0.05f * ht});
            }
            const char* raw_lbl = use_short_lbl ? ALL_TABS[i].short_lbl : ALL_TABS[i].label;
            std::string fit_lbl = truncate_to_width(raw_lbl, std::max(12.0f, sr.w - 8.0f), true, is_act);
            float tw = measure_text_w(fit_lbl, true, is_act);
            draw_text(fit_lbl, sr.x + (sr.w - tw) * 0.5f, sr.y + (sr.h - 14.0f) * 0.5f - 0.5f,
                      is_act ? COL_TEXT : lerp_col(COL_TEXT_DIM, COL_TEXT_SUB, ht), true, is_act);
            if (hov && mouse_just_pressed_) {
                if (ALL_TABS[i].mode != ViewMode::SwipeComp && session_->comp_solo) {
                    session_->comp_solo = false;
                    if (audio_) audio_->bump_session_audio_gen();
                }
                session_->view_mode = ALL_TABS[i].mode;
                sg_chart_dirty_ = true;
                if (ALL_TABS[i].mode == ViewMode::SwipeComp && session_->comp_slices.empty() && !session_->takes.empty()) {
                    pending_action_ = "auto_comp";
                }
            }
            register_tooltip("tab_" + std::to_string(i), sr, ALL_TABS[i].label, ALL_TABS[i].tip, ALL_TABS[i].key);
        }
    }

    // -----------------------------------------------------------------------
    // Zone 3 (Right): Compact Mic Pill (Sing) OR Render to Bitwig + Save + Menu
    // -----------------------------------------------------------------------
    float rx = right_start;
    if (is_sing) {
        HeadroomSnapshot hr = audio_ ? audio_->pitch_tracker().headroom() : HeadroomSnapshot{};
        float hold_db = audio_ ? audio_->peak_hold_dbfs() : hr.hold_peak_dbfs;
        Color4 hr_col = (hr.state == HeadroomState::Clip) ? COL_ROSE
                      : (hr.state == HeadroomState::Hot)  ? COL_AMBER
                      : (hr.state == HeadroomState::Optimal) ? COL_EMERALD : COL_SLATE;
        RectF mp{rx, by, 96.0f, bh};
        bool mp_hov = !is_select_open() && mp.contains(mouse_x_, mouse_y_);
        fill_rounded_rect_grad(mp.x, mp.y, mp.w, mp.h, 7.0f,
                               mp_hov ? COL_CARD_HI : COL_CARD, lift_col(COL_CARD, -0.02f));
        stroke_rounded_rect(mp.x, mp.y, mp.w, mp.h, 7.0f,
                            (hr.state == HeadroomState::Clip) ? COL_ROSE : (mp_hov ? COL_BORDER_HI : COL_BORDER),
                            (hr.state == HeadroomState::Clip) ? 1.4f : 1.0f);
        fill_circle(mp.x + 11.0f, mp.y + 11.0f, 3.2f, hr_col, 10);
        char mlbl[24];
        if (hr.state == HeadroomState::Clip) std::snprintf(mlbl, sizeof(mlbl), "CLIP!");
        else if (hold_db <= -90.0f) std::snprintf(mlbl, sizeof(mlbl), "Mic Ready");
        else std::snprintf(mlbl, sizeof(mlbl), "Mic %.0f dB", hold_db);
        draw_text(mlbl, mp.x + 19.0f, mp.y + 4.0f, (hr.state == HeadroomState::Clip) ? COL_ROSE : COL_TEXT_SUB, true, true);
        float fill_frac = std::clamp((hold_db + 48.0f) / 48.0f, 0.0f, 1.0f);
        if (snap_animations_ || fill_frac >= headroom_smooth_frac_) {
            headroom_smooth_frac_ = fill_frac;
        } else {
            headroom_smooth_frac_ += (fill_frac - headroom_smooth_frac_) * (1.0f - std::exp(-12.0f * anim_dt_));
            if (std::fabs(headroom_smooth_frac_ - fill_frac) > 0.002f) any_anim_active_ = true;
        }
        fill_rounded_rect(mp.x + 10.0f, mp.y + 21.0f, mp.w - 20.0f, 3.5f, 1.75f, {0.10f, 0.12f, 0.17f, 1.0f});
        if ((mp.w - 20.0f) * headroom_smooth_frac_ > 2.0f) {
            fill_rounded_rect(mp.x + 10.0f, mp.y + 21.0f, (mp.w - 20.0f) * headroom_smooth_frac_, 3.5f, 1.75f, hr_col);
        }
        if (mp_hov && mouse_just_pressed_ && audio_) {
            audio_->reset_peak_hold();
            headroom_smooth_frac_ = 0.0f;
            set_status("Reset mic peak-hold meter.");
        }
        const MicCoaching& mc = session_->vocal_guide.default_mic_coaching;
        std::string tip = "Target -14 to -8 dBFS. ";
        if (!mc.distance_in.empty()) tip += "AKG P120 " + mc.distance_in + ". ";
        tip += "Click to reset peak hold.";
        register_tooltip("mic_pill", mp, "Live Mic Headroom", tip);
        rx += mp.w + 6.0f;
    } else {
        RectF rr{rx, by, 126.0f, bh};
        if (draw_button("render_back", rr, "Return to DAW", true, COL_EMERALD, true)) {
            pending_action_ = "render_back";
        }
        register_tooltip("btn_render", rr, "Return to DAW", "Commits aligned & tuned audio cleanly back to your DAW tracks.");
        rx += 132.0f;
        draw_vdiv(rx);
        rx += 7.0f;
    }

    {
        RectF sr_btn{rx, by, 54.0f, bh};
        if (draw_button("save_btn", sr_btn, "Save", false, COL_CYAN, true)) {
            pending_action_ = "save_session";
        }
        register_tooltip("btn_save", sr_btn, "Save Session", "Saves project edits & vocal guide state.", "Ctrl+S");
    }
    rx += 60.0f;

    const bool has_bed = !session_->backing_audio.empty();
    const bool dup_mode = (session_->return_mode == ReturnMode::DuplicateTracksWithFX);
    const bool follow_key = session_->follow_daw_key;
    std::vector<SelectOption> sess_opts = {
        {"Import Audio / Comp...",   "WAV / FLAC"},
        {"Pull Current Track",       "Active track"},
        {"Pull Track Comp Takes",    "Comp lanes"},
        {"Pull All Vocal Tracks",    "Multi-track"},
        {"Guide from Hum / Take",    "Selected take"},
        {"Guide from Audio File...", "Hum -> Guide"},
        {"Multi-Take Comp View",     "[4]"},
        {"Import Backing Bed...",    has_bed ? "Loaded" : "WAV / FLAC"},
        {"Export MIDI...",           "Pitch -> SMF"},
        {"Export Guide Layers",      "To DAW"},
        {"Follow DAW Key",           follow_key ? "Auto" : "Manual", follow_key},
        {"Return: Replace In-Place", dup_mode ? "Mute raw" : "Active", !dup_mode},
        {"Return: Duplicate Tracks", dup_mode ? "Active" : "Keep FX", dup_mode}
    };
    if (has_bed) {
        sess_opts.push_back({"Clear Backing Bed", "Remove"});
    }
    draw_select("sel_session_menu", {rx, by, 82.0f, bh}, "Menu",
                sess_opts, -1,
                [this](int idx) {
                    if (idx == 0) {
                        pending_action_ = "open_import_takes_dialog";
                    } else if (idx == 1) {
                        pending_action_ = "pull_current_track";
                    } else if (idx == 2) {
                        pending_action_ = "pull_comp_takes";
                    } else if (idx == 3) {
                        pending_action_ = "pull_all_vocals";
                    } else if (idx == 4) {
                        pending_action_ = "a2m_current_take_hum";
                    } else if (idx == 5) {
                        pending_action_ = "open_guide_audio_dialog";
                    } else if (idx == 6) {
                        session_->view_mode = ViewMode::SwipeComp;
                        sg_chart_dirty_ = true;
                        if (session_->comp_slices.empty() && !session_->takes.empty()) {
                            pending_action_ = "auto_comp";
                        }
                    } else if (idx == 7) {
                        pending_action_ = "open_backing_dialog";
                    } else if (idx == 8) {
                        pending_action_ = "export_midi";
                    } else if (idx == 9) {
                        pending_action_ = "export_layers";
                    } else if (idx == 10) {
                        if (session_->follow_daw_key) {
                            session_->follow_daw_key = false;
                            set_status(std::string("Follow DAW Key OFF — Manual key (") +
                                       note_name_pc(session_->key_root_pc) + " " +
                                       scale_name(session_->scale_kind) + ").");
                        } else {
                            session_->follow_daw_key = true;
                            pending_action_ = "sync_daw_key";
                        }
                    } else if (idx == 11) {
                        session_->return_mode = ReturnMode::ReplaceInPlace;
                        set_status("Return Mode -> Replace In-Place (raw clips muted non-destructively).");
                    } else if (idx == 12) {
                        session_->return_mode = ReturnMode::DuplicateTracksWithFX;
                        set_status("Return Mode -> Duplicate Tracks (preserves original vocal FX chains).");
                    } else if (idx == 13) {
                        session_->backing_audio.clear();
                        session_->backing_l.clear();
                        session_->backing_r.clear();
                        session_->backing_path.clear();
                        if (audio_) audio_->bump_session_audio_gen();
                        set_status("Cleared Backing Reference Bed.");
                    }
                }, COL_CYAN, 276.0f);
}

void WorkbenchUI::render_mode_strip(RectF area) {
    fill_rounded_rect_grad(area.x, area.y, area.w, area.h, 0.0f,
                           {0.072f, 0.084f, 0.112f, 1.0f}, {0.060f, 0.070f, 0.095f, 1.0f});
    draw_line(area.x, area.y + area.h - 0.5f, area.x + area.w, area.y + area.h - 0.5f, COL_BORDER, 1.0f);

    const float by = area.y + 5.0f;
    const float bh = 28.0f;
    const bool can_hit = !modal_overlay_open() && !suppress_mouse_until_release_;
    const ViewMode vm = session_->view_mode;

    if (vm == ViewMode::PitchBlobs) {
        const bool compact_pb = (area.w < 700.0f);
        float rx = area.x + area.w - 12.0f;
        const float vl_w = compact_pb ? 96.0f : 126.0f;
        const float ab_w = compact_pb ? 62.0f : 74.0f;
        RectF vl_r{rx - vl_w, by, vl_w, bh};
        rx = vl_r.x - 6.0f;
        RectF ab_r{rx - ab_w, by, ab_w, bh};
        const float left_limit = ab_r.x - 8.0f;

        float lx = area.x + 12.0f;
        const float t_btn_w = compact_pb ? 54.0f : 68.0f;
        const float tool_w = t_btn_w * 3.0f + 10.0f;
        fill_rounded_rect(lx, by, tool_w, bh, 6.0f, {0.045f, 0.055f, 0.076f, 1.0f});
        stroke_rounded_rect(lx, by, tool_w, bh, 6.0f, COL_BORDER, 1.0f);
        const char* T_LABELS[3] = {compact_pb ? "Grab" : "Grab V", compact_pb ? "Slice" : "Slice C", compact_pb ? "Range" : "Range T"};
        const PianoRollTool T_KINDS[3] = {PianoRollTool::Grabber, PianoRollTool::Slicer, PianoRollTool::TimeRange};
        const Color4 T_COLS[3] = {COL_CYAN, COL_AMBER, COL_VIOLET};
        for (int ti = 0; ti < 3; ++ti) {
            RectF tr{lx + 2.0f + ti * (t_btn_w + 2.0f), by + 2.0f, t_btn_w, bh - 4.0f};
            if (draw_button("pb_tool_" + std::to_string(ti), tr, T_LABELS[ti], editor_tool_ == T_KINDS[ti], T_COLS[ti], true, can_hit)) {
                editor_tool_ = T_KINDS[ti];
            }
        }
        lx += tool_w + 8.0f;
        draw_line(lx, by + 5.0f, lx, by + bh - 5.0f, {0.26f, 0.30f, 0.38f, 0.55f}, 1.0f);
        lx += 8.0f;

        const float sg_w = compact_pb ? 78.0f : 108.0f;
        const float bws_w = compact_pb ? 68.0f : 86.0f;
        float rem_l = left_limit - lx;
        float eff_sg_w = std::min(sg_w, std::max(54.0f, rem_l - 6.0f - 52.0f));
        RectF sg_r{lx, by, eff_sg_w, bh};
        if (draw_button("snap_guide_btn", sg_r, compact_pb ? "Snap" : "Snap to Guide", false, COL_EMERALD, true, can_hit)) {
            pending_action_ = "snap_to_guide";
        }
        register_tooltip("pb_snap_g", sg_r, "Snap to Guide", "Locks selected or full take notes to your Guide melody.");
        lx += eff_sg_w + 6.0f;

        float eff_bws_w = std::min(bws_w, std::max(46.0f, left_limit - lx));
        if (eff_bws_w >= 46.0f) {
            RectF bws_r{lx, by, eff_bws_w, bh};
            if (draw_button("pb_bw_sync", bws_r, (eff_bws_w < 68.0f) ? "Sync" : "DAW Sync", auto_punch_bitwig_, COL_EMERALD, true, can_hit)) {
                auto_punch_bitwig_ = !auto_punch_bitwig_;
                set_status(auto_punch_bitwig_
                    ? "DAW Sync ON — edited vocal sections punch in-place onto your DAW track."
                    : "DAW Sync OFF — edits stay inside NOVA Align until Return to DAW.");
            }
            register_tooltip("pb_bw_sync_t", bws_r, "Live DAW Section Sync",
                             "Punches ONLY the edited bar section back into your DAW when playback stops.");
            lx += eff_bws_w + 8.0f;
        }

        // Right-aligned A/B Raw + View & Layers dropdown
        if (draw_button("bypass", ab_r, session_->bypass_processed ? "RAW" : (compact_pb ? "A/B" : "A/B Raw"),
                        session_->bypass_processed, COL_AMBER, true, can_hit)) {
            session_->bypass_processed = !session_->bypass_processed;
            if (audio_) audio_->bump_session_audio_gen();
        }
        register_tooltip("btn_bypass", ab_r, "Bypass Processed", "Instant A/B between tuned vocal and original raw take.", "B");

        const int cur_ov = session_->show_ghost_takes ? 0 : (pitch_overlay_mode_ == 2 ? 2 : 1);
        std::vector<SelectOption> vl_opts = {
            {"Zoom Pitch In",           "V+"},
            {"Zoom Pitch Out",          "V-"},
            {"Overlay: Ghosts + Rails", cur_ov == 0 ? "Active" : "Show all"},
            {"Overlay: Guide Rails",    cur_ov == 1 ? "Active" : "No ghosts"},
            {"Overlay: Clean Grid",     cur_ov == 2 ? "Active" : "Solo view"},
            {"+ Clone Safe Harmony",    "Diatonic"}
        };
        draw_select("sel_pb_view", vl_r, compact_pb ? "View" : "View & Layers", vl_opts, cur_ov + 2,
                    [this](int idx) {
                        if (idx == 0 || idx == 1) {
                            float factor = (idx == 0) ? 0.78f : 1.25f;
                            float mid = 0.5f * (pitch_min_midi_ + pitch_max_midi_);
                            if (session_->selected_take_idx >= 0 && session_->selected_take_idx < static_cast<int>(session_->takes.size())) {
                                const auto& tk = session_->takes[static_cast<size_t>(session_->selected_take_idx)];
                                std::vector<float> ms;
                                for (const auto& b : tk.blobs) {
                                    float bm = b.orig_midi + b.pitch_offset_st;
                                    if (bm >= 24.0f && bm <= 96.0f && b.selected) ms.push_back(bm);
                                }
                                if (ms.empty()) {
                                    for (const auto& b : tk.blobs) {
                                        float bm = b.orig_midi + b.pitch_offset_st;
                                        if (bm >= 24.0f && bm <= 96.0f) ms.push_back(bm);
                                    }
                                }
                                if (!ms.empty()) {
                                    std::sort(ms.begin(), ms.end());
                                    mid = ms[ms.size() / 2];
                                }
                            }
                            float ns = std::clamp((pitch_max_midi_ - pitch_min_midi_) * factor, 8.0f, 42.0f);
                            pitch_min_midi_ = std::clamp(mid - ns * 0.5f, 24.0f, 96.0f - ns);
                            pitch_max_midi_ = pitch_min_midi_ + ns;
                        } else if (idx >= 2 && idx <= 4) {
                            pitch_overlay_mode_ = idx - 2;
                            session_->show_ghost_takes = (pitch_overlay_mode_ == 0);
                        } else if (idx == 5) {
                            pending_action_ = "dup_safe_harmony";
                        }
                    }, COL_VIOLET, 224.0f);

        if (ab_r.x - lx > 250.0f) {
            const char* hint = (editor_tool_ == PianoRollTool::Slicer)
                ? "Click-drag any note to chop & bend pitch"
                : ((editor_tool_ == PianoRollTool::TimeRange) ? "Drag time span, press S to slice edges"
                                                              : "Chop & bend notes · Double-click to snap");
            draw_text(hint, lx + 8.0f, by + 6.5f, COL_TEXT_DIM, true, false);
        }
    } else if (vm == ViewMode::AlignLanes) {
        const bool eff_edit_markers = (align_pin_tool_ == AlignPinTool::EditMarkers) ^ ctrl_held_;
        const bool compact_al = (area.w < 680.0f);
        float rx = area.x + area.w - 12.0f;
        RectF ab_r{rx - (compact_al ? 60.0f : 74.0f), by, compact_al ? 60.0f : 74.0f, bh};
        RectF ar{ab_r.x - (compact_al ? 82.0f : 96.0f), by, compact_al ? 76.0f : 90.0f, bh};

        float lx = area.x + 12.0f;
        const char* hdr_lbl = compact_al ? "ALIGN" : "ALIGN LAYERS";
        draw_text(hdr_lbl, lx, by + 6.5f, COL_TEXT_SUB, true, true);
        lx += measure_text_w(hdr_lbl, true, true) + 10.0f;
        draw_line(lx, by + 5.0f, lx, by + bh - 5.0f, {0.26f, 0.30f, 0.38f, 0.55f}, 1.0f);
        lx += 8.0f;

        // Segmented 2-mode Warp Marker pill (holding Ctrl flips the lit pill live!)
        const float max_pill_w = std::max(120.0f, ar.x - lx - 10.0f);
        const float pill_w = std::min(compact_al ? 176.0f : 216.0f, max_pill_w);
        const float half_pw = (pill_w - 6.0f) * 0.5f;
        fill_rounded_rect(lx, by, pill_w, bh, 6.0f, {0.045f, 0.055f, 0.076f, 1.0f});
        stroke_rounded_rect(lx, by, pill_w, bh, 6.0f,
                            eff_edit_markers ? Color4{COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.55f}
                                             : Color4{COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.45f}, 1.0f);
        RectF str_r{lx + 2.0f, by + 2.0f, half_pw, bh - 4.0f};
        RectF edt_r{lx + 4.0f + half_pw, by + 2.0f, half_pw, bh - 4.0f};
        if (draw_button("align_tool_stretch", str_r, (half_pw < 86.0f) ? "Stretch" : "Stretch Audio", !eff_edit_markers, COL_CYAN, true, can_hit)) {
            align_pin_tool_ = AlignPinTool::StretchAudio;
            set_status("Marker Tool -> Stretch Audio (drag marker to time-warp phrase; hold Ctrl to edit markers).");
        }
        register_tooltip("al_tool_str_t", str_r, "Stretch Audio",
                         "Drag a marker to stretch audio between neighbors with fixed source anchor.", "Ctrl");
        if (draw_button("align_tool_edit", edt_r, (half_pw < 86.0f) ? "Markers" : "Edit Markers", eff_edit_markers, COL_AMBER, true, can_hit)) {
            align_pin_tool_ = AlignPinTool::EditMarkers;
            set_status("Marker Tool -> Edit Markers (click empty waveform to add, drag to slip without stretching).");
        }
        register_tooltip("al_tool_edt_t", edt_r, "Edit Markers",
                         "Click to drop a marker or drag to slip it along the audio without stretching.", "Ctrl");
        lx += pill_w + 10.0f;

        if (draw_button("bypass", ab_r, session_->bypass_processed ? "RAW" : (compact_al ? "A/B" : "A/B Raw"),
                        session_->bypass_processed, COL_AMBER, true, can_hit)) {
            session_->bypass_processed = !session_->bypass_processed;
            if (audio_) audio_->bump_session_audio_gen();
        }
        if (draw_button("align_all", ar, "Align All", true, COL_EMERALD, true, can_hit)) {
            pending_action_ = "align_all";
        }
        register_tooltip("btn_align", ar, "Align All Layers", "Time-aligns all unlocked takes to Guide while protecting consonants.");

        if (ar.x - lx > 250.0f) {
            draw_text("Hold Ctrl to toggle · R-click deletes marker", lx, by + 6.5f,
                      ctrl_held_ ? COL_AMBER : COL_TEXT_DIM, true, ctrl_held_);
        }
    } else {
        // ViewMode::SwipeComp (optional multi-take comping view) — right cluster computed first so hint never collides!
        const bool compact_cp = (area.w < 720.0f);
        float rx = area.x + area.w - 12.0f;
        std::vector<std::string> layers = {"lead"};
        if (const VocalVariation* v = session_->vocal_guide.active_variation()) {
            for (const auto& l : v->layers) {
                if (std::find(layers.begin(), layers.end(), l.id) == layers.end()) layers.push_back(l.id);
            }
        }
        for (const auto& tk : session_->takes) {
            if (!tk.layer_id.empty() && std::find(layers.begin(), layers.end(), tk.layer_id) == layers.end()) {
                layers.push_back(tk.layer_id);
            }
        }
        std::vector<SelectOption> cl_opts;
        int cl_cur = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            cl_opts.push_back({layers[i], ""});
            if (active_comp_layer_ == layers[i]) cl_cur = static_cast<int>(i);
        }
        const float cl_w = compact_cp ? 104.0f : 130.0f;
        const float sc_w = compact_cp ? 82.0f : 96.0f;
        const float ab_w = compact_cp ? 82.0f : 94.0f;
        const float ag_w = compact_cp ? 102.0f : 136.0f;
        RectF cl_r{rx - cl_w, by, cl_w, bh};
        rx = cl_r.x - 6.0f;
        RectF sc_r{rx - sc_w, by, sc_w, bh};
        rx = sc_r.x - 6.0f;
        RectF ab_r{rx - ab_w, by, ab_w, bh};
        rx = ab_r.x - 6.0f;
        RectF ag_r{rx - ag_w, by, ag_w, bh};

        const float hint_max_w = ag_r.x - (area.x + 14.0f) - 10.0f;
        if (hint_max_w >= 88.0f) {
            const char* hint_raw = (hint_max_w >= 340.0f)
                ? "MULTI-TAKE COMP  ·  Drag across takes to pick the best phrases"
                : "MULTI-TAKE COMP";
            draw_text(truncate_to_width(hint_raw, hint_max_w, true, true),
                      area.x + 14.0f, by + 6.5f, COL_TEXT_SUB, true, true);
        }

        draw_select("sel_comp_layer", cl_r, "Part: " + layers[cl_cur], cl_opts, cl_cur,
                    [this, layers](int idx) {
                        if (idx >= 0 && idx < static_cast<int>(layers.size())) {
                            active_comp_layer_ = layers[idx];
                            for (const auto& lc : session_->comp_by_layer) {
                                if (lc.layer_id == active_comp_layer_ && !lc.slices.empty()) {
                                    session_->comp_slices = lc.slices;
                                    session_->master_comp_audio = lc.rendered_audio;
                                    session_->comp_enabled = lc.comp_enabled;
                                    if (audio_) audio_->bump_session_audio_gen();
                                    break;
                                }
                            }
                            set_status("Comping layer: " + active_comp_layer_);
                        }
                    }, COL_VIOLET, 186.0f);
        if (draw_button("solo_comp_btn", sc_r, session_->comp_solo ? "Comp: Solo" : "Comp: Mix",
                        session_->comp_solo, COL_AMBER, true, can_hit)) {
            session_->comp_solo = !session_->comp_solo;
            if (audio_) audio_->bump_session_audio_gen();
        }
        if (draw_button("auto_comp_btn", ab_r, compact_cp ? "By Bar" : "Auto by Bar", false, COL_CYAN, true, can_hit)) {
            pending_action_ = "auto_comp";
        }
        if (draw_button("auto_comp_guide_btn", ag_r, compact_cp ? "Auto-Comp" : "Auto-Comp (Guide)", true, COL_EMERALD, true, can_hit)) {
            pending_action_ = "auto_comp_guide";
        }
    }
}

void WorkbenchUI::render_sidebar() {
    float sb_h = static_cast<float>(win_h_) - TOP_BAR_H - BOTTOM_BAR_H;
    fill_rect(0, TOP_BAR_H, SIDEBAR_W, sb_h, COL_PANEL);
    draw_line(SIDEBAR_W - 0.5f, TOP_BAR_H, SIDEBAR_W - 0.5f, TOP_BAR_H + sb_h, COL_BORDER);

    // 1. Fixed Tracks List Header + Quick "+ Import" + Global SOLO Clear pill
    float hdr_y = TOP_BAR_H + 10.0f;
    draw_text("TRACKS", 14, hdr_y, COL_TEXT_DIM, true, true);
    const bool sb_can_hit = !modal_overlay_open() && !suppress_mouse_until_release_;

    char cnt_buf[32];
    std::snprintf(cnt_buf, sizeof(cnt_buf), "%zu loaded", session_->takes.size());
    float cnt_w = measure_text_w(cnt_buf, true, true);
    float imp_w = 72.0f;
    RectF imp_btn{SIDEBAR_W - imp_w - 11.0f, hdr_y - 3.0f, imp_w, 20.0f};
    if (draw_button("sb_import_takes", imp_btn, "+ Import", false, COL_CYAN, true, sb_can_hit)) {
        pending_action_ = "open_import_takes_dialog";
    }
    register_tooltip("sb_imp_tip", imp_btn, "Import Audio / Comp Takes",
                     "Open file picker to load one or multiple WAV/FLAC vocal takes or comp layers.");

    float cnt_x = imp_btn.x - (cnt_w + 12.0f) - 5.0f;
    fill_rounded_rect(cnt_x, hdr_y - 2.0f, cnt_w + 12.0f, 18.0f, 9.0f, {0.06f, 0.20f, 0.26f, 0.85f});
    draw_text(cnt_buf, cnt_x + 6.0f, hdr_y, COL_CYAN, true, true);

    bool any_solo = session_->comp_solo;
    for (const auto& t : session_->takes) {
        if (t.solo) { any_solo = true; break; }
    }
    if (any_solo) {
        RectF sc_btn{cnt_x - 62.0f, hdr_y - 3.0f, 58.0f, 20.0f};
        if (draw_button("clear_solo_hdr", sc_btn, "Clear S", true, COL_AMBER, true, sb_can_hit)) {
            pending_action_ = "clear_all_solos";
        }
        register_tooltip("btn_clear_solo", sc_btn, "Clear All Solos",
                         "Disables Solo on all takes and Comp lane so the full mix plays.");
    }

    // 1b. Intentional 3-State Rec Mode strip: Rec: Off | Loop Comp | Armed
    {
        const float ry = TOP_BAR_H + 31.0f;
        const float rh = 22.0f;
        draw_text("REC", 14.0f, ry + 4.0f, COL_TEXT_DIM, true, true);
        const float seg_x = 46.0f;
        const float seg_w_total = SIDEBAR_W - seg_x - 11.0f;
        fill_rounded_rect(seg_x, ry, seg_w_total, rh, 6.0f, {0.045f, 0.055f, 0.076f, 1.0f});
        stroke_rounded_rect(seg_x, ry, seg_w_total, rh, 6.0f, COL_BORDER, 1.0f);
        const CaptureMode cm_now = session_->capture_mode;
        struct RecOpt { CaptureMode mode; const char* lbl; float frac; Color4 col; const char* tip; };
        const RecOpt REC_OPTS[3] = {
            {CaptureMode::Off,       "Off",       0.27f, COL_SLATE,
             "Off: DAW records alone without piling up Align takes."},
            {CaptureMode::LoopComp,  "Loop Comp", 0.41f, COL_EMERALD,
             "Loop Comp: auto-captures each DAW loop pass as a comp take."},
            {CaptureMode::ManualArm, "Armed",     0.32f, COL_ROSE,
             "Armed: transfers live track audio into NOVA Align whenever DAW plays/records."},
        };
        float ox = seg_x + 2.0f;
        float inner_w = seg_w_total - 4.0f;
        for (int ri = 0; ri < 3; ++ri) {
            float rw = (ri == 2) ? (seg_x + seg_w_total - 2.0f - ox) : std::round(inner_w * REC_OPTS[ri].frac);
            RectF rr{ox, ry + 2.0f, rw - (ri < 2 ? 2.0f : 0.0f), rh - 4.0f};
            if (draw_button("sb_rec_" + std::to_string(ri), rr, REC_OPTS[ri].lbl,
                            cm_now == REC_OPTS[ri].mode, REC_OPTS[ri].col, true, sb_can_hit)) {
                CaptureMode next_m = REC_OPTS[ri].mode;
                session_->capture_mode = next_m;
                if (audio_) {
                    audio_->set_capture_armed(next_m == CaptureMode::ManualArm);
                    audio_->set_capture_mode(next_m);
                }
                set_status(std::string("Rec Mode -> ") + REC_OPTS[ri].lbl);
            }
            register_tooltip("sb_rec_t" + std::to_string(ri), rr,
                             std::string("Rec: ") + REC_OPTS[ri].lbl, REC_OPTS[ri].tip);
            ox += rw;
        }
    }

    // 2. Auto-sized Scrollable Tracks List Viewport (compact when 0-1 tracks loaded, clean 4-card fit!)
    float takes_top = TOP_BAR_H + 58.0f;
    const float card_h = 44.0f;
    const float card_gap = 6.0f;
    const size_t n_takes_vis = session_->takes.size();
    float takes_content_h = (n_takes_vis > 0)
        ? (2.0f + static_cast<float>(n_takes_vis) * (card_h + card_gap) - card_gap + 4.0f)
        : 0.0f;
    float takes_view_h = std::clamp(n_takes_vis > 0 ? takes_content_h : 54.0f, 54.0f, 200.0f);
    takes_list_rect_ = {0.0f, takes_top, SIDEBAR_W, takes_view_h};
    takes_max_scroll_ = std::max(0.0f, takes_content_h - takes_view_h);
    if (session_->selected_take_idx != last_selected_take_idx_) {
        last_selected_take_idx_ = session_->selected_take_idx;
        if (last_selected_take_idx_ >= 0 && last_selected_take_idx_ < static_cast<int>(session_->takes.size())) {
            float sel_top = 2.0f + static_cast<float>(last_selected_take_idx_) * (card_h + card_gap);
            float sel_bot = sel_top + card_h + 4.0f;
            if (sel_top < takes_scroll_y_) takes_scroll_y_ = sel_top - 2.0f;
            else if (sel_bot > takes_scroll_y_ + takes_view_h) takes_scroll_y_ = sel_bot - takes_view_h;
        }
    }
    takes_scroll_y_ = std::clamp(takes_scroll_y_, 0.0f, takes_max_scroll_);

    bool has_takes_sb = (takes_max_scroll_ > 1.0f);
    float card_w = SIDEBAR_W - 22.0f - (has_takes_sb ? (SCROLLBAR_W + 4.0f) : 0.0f);
    bool in_takes_view = sb_can_hit && takes_list_rect_.contains(mouse_x_, mouse_y_);

    push_clip(takes_list_rect_.x, takes_list_rect_.y, takes_list_rect_.w, takes_list_rect_.h);
    for (int i = 0; i < static_cast<int>(session_->takes.size()); ++i) {
        float cy = takes_top + 2.0f + i * (card_h + card_gap) - takes_scroll_y_;
        if (cy + card_h < takes_top || cy > takes_top + takes_view_h) continue;

        auto& tk = session_->takes[i];
        bool sel = (i == session_->selected_take_idx);
        RectF card{11.0f, cy, card_w, card_h};
        bool chov = in_takes_view && card.contains(mouse_x_, mouse_y_);
        float cht = animate_scalar("tc:" + std::to_string(tk.id), chov ? 1.0f : 0.0f, 18.0f);

        Color4 tk_col{tk.color_r, tk.color_g, tk.color_b, 1.0f};
        Color4 card_top = sel ? COL_CARD_HI : lerp_col(COL_CARD, COL_CARD_HI, cht * 0.7f);
        fill_rounded_rect_grad(card.x, card.y, card.w, card.h, 8.0f, card_top, lift_col(card_top, -0.02f));
        stroke_rounded_rect(card.x, card.y, card.w, card.h, 8.0f,
                            sel ? tk_col : lerp_col(COL_BORDER, COL_BORDER_HI, cht), sel ? 1.4f : 1.0f);
        fill_rounded_rect(card.x + 4.0f, card.y + 7.0f, 3.5f, card.h - 14.0f, 2.0f, tk_col);

        float bx = card.x + card.w - 118.0f;
        float max_name_w = std::max(40.0f, bx - (card.x + 14.0f) - 4.0f);
        std::string disp = truncate_to_width(tk.name, max_name_w, true, true);
        draw_text(disp, card.x + 14.0f, card.y + 6.0f, COL_TEXT, true, true);

        std::string sub;
        if (tk.is_guide) {
            sub = "GUIDE REF";
        } else if (tk.is_harmony_clone) {
            sub = std::string("HARMONY ") + harmony_name(tk.harmony_mode);
        } else {
            char mb[48];
            std::snprintf(mb, sizeof(mb), "lag %.0f -> %.0f ms", tk.metrics.before_lag_ms, tk.metrics.after_lag_ms);
            sub = mb;
        }
        draw_text(truncate_to_width(sub, max_name_w, true, false),
                  card.x + 14.0f, card.y + 23.0f, tk.is_guide ? COL_CYAN : COL_TEXT_DIM, true, false);

        // Micro mixer badges: [G] Guide, [S] Solo, [M] Mute, [L] Lock, [×] Delete
        const float bsz = 21.0f;
        const float bstep = 23.0f;
        const float by_c = card.y + 11.5f;
        if (draw_button("g_" + std::to_string(i), {bx, by_c, bsz, bsz}, "G", tk.is_guide, COL_CYAN, true, in_takes_view)) {
            for (auto& ot : session_->takes) ot.is_guide = false;
            tk.is_guide = true;
            tk.sibilant_duck_db = 0.0f;
            tk.breath_gain_db = 0.0f;
            tk.match_guide_tail = false;
            if (audio_) audio_->bump_session_audio_gen();
            set_status("Set Guide reference take: " + tk.name);
        }
        if (draw_button("s_" + std::to_string(i), {bx + bstep, by_c, bsz, bsz}, "S", tk.solo, COL_AMBER, true, in_takes_view)) {
            tk.solo = !tk.solo;
            if (audio_) audio_->bump_session_audio_gen();
        }
        if (draw_button("m_" + std::to_string(i), {bx + bstep * 2.0f, by_c, bsz, bsz}, "M", tk.muted, COL_ROSE, true, in_takes_view)) {
            tk.muted = !tk.muted;
            if (audio_) audio_->bump_session_audio_gen();
        }
        if (draw_button("l_" + std::to_string(i), {bx + bstep * 3.0f, by_c, bsz, bsz}, "L", tk.locked, COL_VIOLET, true, in_takes_view)) {
            tk.locked = !tk.locked;
        }
        RectF del_r{bx + bstep * 4.0f, by_c, bsz, bsz};
        if (draw_icon_button("del_" + std::to_string(i), del_r, 1, false, COL_ROSE, in_takes_view)) {
            pending_action_ = "delete_take";
            pending_take_idx_ = i;
        }
        register_tooltip("del_tk_t" + std::to_string(i), del_r, "Delete Take",
                         "Removes this take from the session.", "Del");

        if (in_takes_view && card.contains(mouse_x_, mouse_y_) && mouse_right_pressed_) {
            session_->selected_take_idx = i;
            take_ctx_menu_open_ = true;
            take_ctx_menu_x_ = mouse_x_;
            take_ctx_menu_y_ = mouse_y_;
            take_ctx_menu_idx_ = i;
        }

        RectF body_hit{card.x, card.y, bx - card.x - 4.0f, card.h};
        if (in_takes_view && body_hit.contains(mouse_x_, mouse_y_) && mouse_just_pressed_) {
            session_->selected_take_idx = i;
            selected_blob_idx_ = -1;
            selected_chord_idx_ = -1;
            selected_chord_note_idx_ = -1;
        }
    }
    if (has_takes_sb) {
        draw_scrollbar("sb_takes", {SIDEBAR_W - SCROLLBAR_W - 4.0f, takes_top + 2.0f, SCROLLBAR_W, takes_view_h - 4.0f},
                       takes_scroll_y_, takes_view_h, takes_content_h);
    }
    pop_clip();

    // 3. Divider + Scrollable Sectioned Inspector Panel
    float div_y = takes_top + takes_view_h + 6.0f;
    draw_line(12, div_y, SIDEBAR_W - 12, div_y, COL_BORDER);

    float insp_top = div_y + 8.0f;
    float insp_h = std::max(80.0f, (TOP_BAR_H + sb_h) - insp_top);
    inspector_rect_ = {0.0f, insp_top, SIDEBAR_W, insp_h};

    bool has_insp_sb = (inspector_max_scroll_ > 1.0f);
    float outer_w = SIDEBAR_W - 22.0f - (has_insp_sb ? (SCROLLBAR_W + 4.0f) : 0.0f);
    float pad_x = 10.0f;
    float sw = outer_w - pad_x * 2.0f;
    float ix = 11.0f + pad_x;
    bool in_insp = !modal_overlay_open() && !suppress_mouse_until_release_ && inspector_rect_.contains(mouse_x_, mouse_y_);

    push_clip(inspector_rect_.x, inspector_rect_.y, inspector_rect_.w, inspector_rect_.h);

    if (session_->selected_take_idx < 0 || session_->selected_take_idx >= static_cast<int>(session_->takes.size())) {
        draw_text("Select a take to shape timing & pitch.", 14, insp_top + 10.0f, COL_TEXT_DIM, true, false);
        inspector_max_scroll_ = 0.0f;
        inspector_scroll_y_ = 0.0f;
        pop_clip();
        return;
    }

    Take& tk = session_->takes[session_->selected_take_idx];
    float y0 = insp_top + 2.0f - inspector_scroll_y_;
    float y = y0;

    bool trigger_instant_render = false;
    const bool is_poly_gtr = (tk.track_mode == TrackMode::GuitarPoly);
    const bool is_pitch_mode = (session_->view_mode == ViewMode::PitchBlobs);
    int cur_take_idx = session_->selected_take_idx;

    // Mode-aware Inspector Title Row
    draw_text(truncate_to_width(tk.name, outer_w, true, true), 12.0f, y + 4.0f, COL_CYAN, true, true);
    y += 26.0f;

    auto draw_adv_track_card = [&]() {
        float adv_t_h = tk.is_guide ? 62.0f : ((tk.track_mode != TrackMode::VocalMono) ? 124.0f : 96.0f);
        fill_rounded_rect(11.0f, y, outer_w, adv_t_h, 8.0f, COL_SURFACE);
        stroke_rounded_rect(11.0f, y, outer_w, adv_t_h, 8.0f, {COL_BORDER.r, COL_BORDER.g, COL_BORDER.b, 0.55f}, 1.0f);
        float half_w = (sw - 8.0f) * 0.5f;
        draw_text("TRACK MODE", ix, y + 8.0f, COL_TEXT_DIM, true, true);
        draw_text("PITCH ENGINE", ix + half_w + 8.0f, y + 8.0f, COL_TEXT_DIM, true, true);

        static const std::vector<SelectOption> TRACK_MODE_OPTS = {
            {"Vocal Mono",  "Formant PSOLA"},
            {"Guitar Poly", "Poly Chords"},
            {"Bass Mono",   "38Hz Sub-Lock"}
        };
        int tm_idx = (tk.track_mode == TrackMode::GuitarPoly) ? 1 : (tk.track_mode == TrackMode::BassMono ? 2 : 0);
        draw_select("sel_track_mode", {ix, y + 26.0f, half_w, 28.0f},
                    TRACK_MODE_OPTS[tm_idx].label, TRACK_MODE_OPTS, tm_idx,
                    [this, cur_take_idx](int idx) {
                        if (cur_take_idx >= 0 && cur_take_idx < static_cast<int>(session_->takes.size())) {
                            auto& t = session_->takes[cur_take_idx];
                            t.track_mode = (idx == 1) ? TrackMode::GuitarPoly
                                         : (idx == 2 ? TrackMode::BassMono : TrackMode::VocalMono);
                            pending_action_ = "reanalyze_one";
                            pending_take_idx_ = cur_take_idx;
                        }
                    },
                    tm_idx == 1 ? COL_AMBER : (tm_idx == 2 ? COL_EMERALD : COL_CYAN), 210.0f, in_insp || open_select_id_ == "sel_track_mode");

        static const std::vector<SelectOption> ENGINE_OPTS = {
            {"Auto (Best)", "Adaptive"},
            {"pYIN Viterbi", "Pure DSP"},
            {"SwiftF0 ONNX", "Neural CPU"}
        };
        int pe_idx = std::clamp(static_cast<int>(tk.pitch_backend), 0, 2);
        draw_select("sel_pitch_engine", {ix + half_w + 8.0f, y + 26.0f, half_w, 28.0f},
                    pe_idx == 0 ? "Auto" : (pe_idx == 1 ? "pYIN" : "SwiftF0"), ENGINE_OPTS, pe_idx,
                    [this, cur_take_idx](int idx) {
                        if (cur_take_idx >= 0 && cur_take_idx < static_cast<int>(session_->takes.size())) {
                            session_->takes[cur_take_idx].pitch_backend = static_cast<PitchBackend>(std::clamp(idx, 0, 2));
                            pending_action_ = "reanalyze_one";
                            pending_take_idx_ = cur_take_idx;
                        }
                    }, COL_VIOLET, 196.0f, in_insp || open_select_id_ == "sel_pitch_engine");

        float ay = y + 62.0f;
        if (!tk.is_guide && tk.track_mode != TrackMode::VocalMono) {
            char plbuf[48];
            if (tk.phase_lock_enabled) {
                std::snprintf(plbuf, sizeof(plbuf), "Phase Lock (%+.2fms%s)", tk.phase_shift_ms, tk.polarity_inverted ? " INV" : "");
            } else {
                std::snprintf(plbuf, sizeof(plbuf), "Sub-Sample Phase Lock");
            }
            if (draw_toggle_switch("ph_lock", {ix, ay, sw, 24.0f}, plbuf, tk.phase_lock_enabled, COL_EMERALD, in_insp)) {
                tk.phase_lock_enabled = !tk.phase_lock_enabled;
                trigger_instant_render = true;
            }
            ay += 28.0f;
        }
        if (!tk.is_guide) {
            if (draw_button("reset_align", {ix, ay, sw, 24.0f}, "Reset Alignment", false, COL_ROSE, true, in_insp)) {
                push_undo_snapshot();
                pending_action_ = "reset_align_one";
                pending_take_idx_ = session_->selected_take_idx;
            }
        }
        y += adv_t_h + 8.0f;
    };

    const int pb_sel_cnt = is_pitch_mode ? count_selected_blobs(tk) : 0;
    auto read_sel_avg = [&](auto getter, float fallback) -> float {
        if (pb_sel_cnt <= 0) return fallback;
        double sum = 0.0;
        int cnt = 0;
        for (const auto& b : tk.blobs) {
            if (!b.selected) continue;
            sum += getter(b);
            ++cnt;
        }
        return (cnt > 0) ? static_cast<float>(sum / cnt) : fallback;
    };
    auto init_custom_if_needed = [&](PitchBlob& b) {
        if (!b.custom_pitch_params) {
            b.pitch_snap_pct = std::max(b.pitch_snap_pct, tk.pitch_correct_pct);
            b.drift_smooth_pct = std::max(b.drift_smooth_pct, tk.pitch_drift_pct);
            b.vibrato_scale_pct = std::clamp((b.vibrato_scale_pct / 100.0f) * tk.vibrato_scale_pct, 0.0f, 200.0f);
            b.vib_add_depth_c = std::max(b.vib_add_depth_c, tk.vib_add_depth_c);
            b.formant_shift_st = b.formant_shift_st + tk.formant_shift_st;
            if (std::abs(b.transition_pct - 35.0f) < 0.5f) b.transition_pct = tk.pitch_transition_pct;
            b.custom_pitch_params = true;
        }
    };

    // Reusable 3-tier Transient Snap control (Global | Track | N Sel) for tightening word start/end points!
    auto draw_transient_snap_control = [&](float& sy, const char* id_prefix) {
        sync_transient_snap_context(*session_);
        const bool has_sel = (pb_sel_cnt > 0);
        // Active effective scope: Global | Track | Selected Notes (auto-uses Sel when notes are selected in Auto mode)
        int eff_scope = 1; // 0 = Global, 1 = Track, 2 = Sel
        if (transient_snap_scope_ == TransientSnapScope::Global) eff_scope = 0;
        else if (transient_snap_scope_ == TransientSnapScope::Track) eff_scope = 1;
        else eff_scope = has_sel ? 2 : 1;

        // Compact scope selector row
        draw_text("SCOPE", ix, sy + 2.0f, COL_TEXT_DIM, true, true);
        std::string sel_lbl = has_sel ? (std::to_string(pb_sel_cnt) + " Sel") : "Sel";
        float sel_w = std::max(44.0f, measure_text_w(sel_lbl, true, true) + 12.0f);
        struct ScopePill { int id; const char* lbl; float w; bool enabled; Color4 col; };
        ScopePill pills[3] = {
            {0, "Global", 46.0f, true, COL_AMBER},
            {1, "Track",  42.0f, true, COL_EMERALD},
            {2, sel_lbl.c_str(), sel_w, has_sel, COL_CYAN},
        };
        float total_pw = pills[0].w + pills[1].w + pills[2].w + 6.0f;
        float px_p = ix + sw - total_pw;
        for (int pi = 0; pi < 3; ++pi) {
            RectF pr{px_p, sy, pills[pi].w, 17.0f};
            bool active = (eff_scope == pills[pi].id);
            bool hov = in_insp && pills[pi].enabled && pr.contains(mouse_x_, mouse_y_);
            Color4 pc = pills[pi].col;
            if (active) {
                fill_rounded_rect(pr.x, pr.y, pr.w, pr.h, 4.0f, {pc.r * 0.22f, pc.g * 0.22f, pc.b * 0.22f, 0.96f});
                stroke_rounded_rect(pr.x, pr.y, pr.w, pr.h, 4.0f, {pc.r, pc.g, pc.b, 0.85f}, 1.1f);
            } else {
                fill_rounded_rect(pr.x, pr.y, pr.w, pr.h, 4.0f, hov ? COL_CARD_HI : Color4{0.10f, 0.12f, 0.16f, 0.80f});
                stroke_rounded_rect(pr.x, pr.y, pr.w, pr.h, 4.0f, {COL_BORDER.r, COL_BORDER.g, COL_BORDER.b, 0.45f}, 0.9f);
            }
            float tw = measure_text_w(pills[pi].lbl, true, active);
            Color4 tc = !pills[pi].enabled ? Color4{COL_TEXT_DIM.r, COL_TEXT_DIM.g, COL_TEXT_DIM.b, 0.45f}
                                           : (active ? pc : (hov ? COL_TEXT : COL_TEXT_DIM));
            draw_text(pills[pi].lbl, pr.x + (pr.w - tw) * 0.5f, pr.y + 1.5f, tc, true, active);
            if (hov && mouse_just_pressed_) {
                if (pills[pi].id == 0) transient_snap_scope_ = TransientSnapScope::Global;
                else if (pills[pi].id == 1) transient_snap_scope_ = TransientSnapScope::Track;
                else transient_snap_scope_ = TransientSnapScope::Auto;
            }
            px_p += pills[pi].w + 3.0f;
        }
        sy += 21.0f;

        float val_ts = 0.0f;
        if (eff_scope == 0) {
            val_ts = session_->global_transient_snap_pct;
        } else if (eff_scope == 2) {
            val_ts = read_sel_avg([&](const PitchBlob& b) { return effective_blob_transient_snap_pct(tk, b); },
                                  effective_take_transient_snap_pct(*session_, tk));
        } else {
            val_ts = effective_take_transient_snap_pct(*session_, tk);
        }

        double eff_grid_b = resolve_transient_snap_grid_beats(session_->vocal_guide.piano_roll_snap_beats);
        const char* grid_lbl = (eff_grid_b >= 0.99) ? "1/4" : (eff_grid_b >= 0.49) ? "1/8" :
                               (eff_grid_b >= 0.24) ? "1/16" : (eff_grid_b >= 0.12) ? "1/32" : "1/64";
        std::string ts_title = std::string("Transient Snap (") + grid_lbl + ")";
        Color4 ts_col = (eff_scope == 0) ? COL_AMBER : ((eff_scope == 2) ? COL_CYAN : COL_EMERALD);
        RectF r_ts{ix, sy, sw, 28.0f};
        std::string sl_id = std::string(id_prefix) + "_tsnap";
        if (draw_slider(sl_id.c_str(), r_ts, ts_title.c_str(), val_ts, 0.0f, 100.0f, "%.0f%%", ts_col, in_insp)) {
            if (eff_scope == 0) {
                session_->global_transient_snap_pct = std::clamp(val_ts, 0.0f, 100.0f);
                sync_transient_snap_context(*session_);
                slider_dirty_global_snap_ = true;
            } else if (eff_scope == 2) {
                for (auto& b : tk.blobs) {
                    if (b.selected) {
                        b.transient_snap_pct = std::clamp(val_ts, 0.0f, 100.0f);
                        b.custom_transient_snap = true;
                    }
                }
                sync_transient_snap_context(*session_);
                slider_dirty_pitch_ = true;
            } else {
                tk.transient_snap_pct = std::clamp(val_ts, 0.0f, 100.0f);
                tk.custom_transient_snap = true;
                sync_transient_snap_context(*session_);
                slider_dirty_pitch_ = true;
            }
        }
        register_tooltip(sl_id, r_ts, "Transient Snap (Word Start/End)",
                         "Tightens word onset & release points to the active SNAP grid while keeping consonants crisp. Switch Global, Track, or Selected Notes above.");
        sy += 34.0f;
    };

    if (is_pitch_mode) {
        if (is_poly_gtr) {
            float sec3_h = 104.0f;
            fill_rounded_rect(11.0f, y, outer_w, sec3_h, 8.0f, COL_SURFACE);
            stroke_rounded_rect(11.0f, y, outer_w, sec3_h, 8.0f, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.40f}, 1.0f);
            draw_text("DETECTED CHORDS (" + std::to_string(tk.chords.size()) + ")", ix, y + 8.0f, COL_AMBER, true, true);
            std::string chord_line;
            for (size_t ci = 0; ci < std::min<size_t>(tk.chords.size(), 10); ++ci) {
                if (!chord_line.empty()) chord_line += " · ";
                int tr = ((tk.chords[ci].root_pc + static_cast<int>(std::round(tk.chords[ci].pitch_shift_st))) % 12 + 12) % 12;
                chord_line += chord_symbol(tr, tk.chords[ci].quality);
            }
            if (chord_line.empty()) chord_line = "No chords detected yet";
            draw_text(truncate_to_width(chord_line, sw, true, true), ix, y + 28.0f, COL_TEXT, true, true);
            draw_text("Drag green note pills to edit single notes", ix, y + 52.0f, COL_TEXT_DIM, true, false);
            draw_text("(Shift = cents), or drag cyan frame to", ix, y + 68.0f, COL_TEXT_DIM, true, false);
            draw_text("transpose chord & re-voice via dropdown.", ix, y + 84.0f, COL_TEXT_DIM, true, false);
            y += sec3_h + 8.0f;
        } else {
            // Primary Card: Pitch Lock, Pitch Drift, Pitch Glide, Vibrato Depth + 3-Tier Transient Snap
            float sec3_h = 222.0f;
            fill_rounded_rect(11.0f, y, outer_w, sec3_h, 8.0f, COL_SURFACE);
            stroke_rounded_rect(11.0f, y, outer_w, sec3_h, 8.0f, {COL_BORDER.r, COL_BORDER.g, COL_BORDER.b, 0.55f}, 1.0f);
            draw_text("PITCH & FEEL", ix, y + 8.0f, COL_TEXT_DIM, true, true);
            {
                std::string sc_lbl = (pb_sel_cnt > 0) ? ("Scope: " + std::to_string(pb_sel_cnt) + " Sel") : "Full Track";
                float sc_w = measure_text_w(sc_lbl, true, true) + 12.0f;
                RectF sc_r{ix + sw - sc_w, y + 5.0f, sc_w, 18.0f};
                Color4 sc_c = (pb_sel_cnt > 0) ? COL_CYAN : COL_SLATE;
                fill_rounded_rect(sc_r.x, sc_r.y, sc_r.w, sc_r.h, 5.0f, {sc_c.r * 0.18f, sc_c.g * 0.18f, sc_c.b * 0.18f, 0.95f});
                stroke_rounded_rect(sc_r.x, sc_r.y, sc_r.w, sc_r.h, 5.0f, {sc_c.r, sc_c.g, sc_c.b, 0.72f}, 1.0f);
                draw_text(sc_lbl, sc_r.x + 6.0f, sc_r.y + 2.0f, sc_c, true, true);
            }
            float sy = y + 28.0f;

            float val_snap = read_sel_avg([&](const PitchBlob& b) { return b.custom_pitch_params ? b.pitch_snap_pct : std::max(b.pitch_snap_pct, tk.pitch_correct_pct); }, tk.pitch_correct_pct);
            RectF r_snap{ix, sy, sw, 28};
            if (draw_slider("p_snap", r_snap, "Pitch Lock", val_snap, 0.0f, 100.0f, "%.0f%%", COL_VIOLET, in_insp)) {
                if (pb_sel_cnt > 0) {
                    for (auto& b : tk.blobs) if (b.selected) { init_custom_if_needed(b); b.pitch_snap_pct = val_snap; }
                } else tk.pitch_correct_pct = val_snap;
                compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
                slider_dirty_pitch_ = true;
            }
            sy += 34.0f;

            float val_drift = read_sel_avg([&](const PitchBlob& b) { return b.custom_pitch_params ? b.drift_smooth_pct : std::max(b.drift_smooth_pct, tk.pitch_drift_pct); }, tk.pitch_drift_pct);
            RectF r_drift{ix, sy, sw, 28};
            if (draw_slider("p_drift", r_drift, "Pitch Drift", val_drift, 0.0f, 100.0f, "%.0f%%", COL_VIOLET, in_insp)) {
                if (pb_sel_cnt > 0) {
                    for (auto& b : tk.blobs) if (b.selected) { init_custom_if_needed(b); b.drift_smooth_pct = val_drift; }
                } else tk.pitch_drift_pct = val_drift;
                compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
                slider_dirty_pitch_ = true;
            }
            sy += 34.0f;

            float val_glide = read_sel_avg([&](const PitchBlob& b) { return b.custom_pitch_params ? b.transition_pct : tk.pitch_transition_pct; }, tk.pitch_transition_pct);
            RectF r_glide{ix, sy, sw, 28};
            if (draw_slider("p_glide", r_glide, "Pitch Glide", val_glide, 0.0f, 100.0f, "%.0f%%", COL_CYAN, in_insp)) {
                if (pb_sel_cnt > 0) {
                    for (auto& b : tk.blobs) if (b.selected) { init_custom_if_needed(b); b.transition_pct = val_glide; }
                } else tk.pitch_transition_pct = val_glide;
                compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
                slider_dirty_pitch_ = true;
            }
            sy += 34.0f;

            float val_vib = read_sel_avg([&](const PitchBlob& b) { return b.custom_pitch_params ? b.vibrato_scale_pct : (b.vibrato_scale_pct * tk.vibrato_scale_pct * 0.01f); }, tk.vibrato_scale_pct);
            RectF r_vib{ix, sy, sw, 28};
            if (draw_slider("v_scale", r_vib, "Vibrato Depth", val_vib, 0.0f, 200.0f, "%.0f%%", COL_CYAN, in_insp)) {
                if (pb_sel_cnt > 0) {
                    for (auto& b : tk.blobs) if (b.selected) { init_custom_if_needed(b); b.vibrato_scale_pct = val_vib; }
                } else tk.vibrato_scale_pct = val_vib;
                compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
                slider_dirty_pitch_ = true;
            }
            sy += 36.0f;
            draw_transient_snap_control(sy, "pb");
            y += sec3_h + 8.0f;

            // Zero-Re-Record Vocal Surgery & House-Friendly Belt Doubler card (exact 280px fit inside 326px sidebar!)
            float vs_h = 64.0f;
            fill_rounded_rect(11.0f, y, outer_w, vs_h, 8.0f, COL_SURFACE);
            stroke_rounded_rect(11.0f, y, outer_w, vs_h, 8.0f, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.42f}, 1.0f);
            draw_text("VOCAL SURGERY", ix, y + 7.0f, COL_TEXT_DIM, true, true);
            const char* vs_mode_lbl = (belt_interval_ == "+5th") ? "+5th" : ((belt_interval_ == "+8va") ? "+8va" : "+3rd");
            draw_text(std::string("Belt: ") + vs_mode_lbl, ix + sw - 54.0f, y + 7.0f, COL_VIOLET, true, false);
            const float vs_gap = 4.0f;
            const float vs_pill_w = 25.0f;
            const float vs_pill_gap = 3.0f;
            const float vs_pills_total = vs_pill_w * 3.0f + vs_pill_gap * 2.0f; // 81px
            const float vs_rem = std::max(100.0f, sw - vs_pills_total - vs_gap * 2.0f);
            const float vs_rw_w = std::floor(vs_rem * 0.58f);
            const float vs_bh_w = vs_rem - vs_rw_w;
            RectF rw_btn{ix, y + 26.0f, vs_rw_w, 28.0f};
            if (draw_button("vs_repair_word", rw_btn, "Repair Word", false, COL_CYAN, true, in_insp)) {
                pending_action_ = "repair_word";
            }
            register_tooltip("vs_rw_tip", rw_btn, "Repair Word",
                             "Repairs pitch drift, glitches, clicks & sibilance on selected note range (or full take). Uses Vulkan0 SVC/Vevo2 when present, else formant-safe DSP.");
            RectF bh_btn{ix + vs_rw_w + vs_gap, y + 26.0f, vs_bh_w, 28.0f};
            if (draw_button("vs_belt_harm", bh_btn, "+ Belt", true, COL_VIOLET, true, in_insp)) {
                pending_action_ = "belt_harmony";
            }
            register_tooltip("vs_bh_tip", bh_btn, "House-Friendly Belt Double",
                             "Turns a quiet vocal take into a formant-preserved +3rd/+5th/+8va belt harmony clone tucked cleanly under your lead.");
            const float vs_px0 = ix + vs_rw_w + vs_gap + vs_bh_w + vs_gap;
            static const char* B_PILLS[3] = {"+3", "+5", "+8"};
            static const char* B_VALS[3] = {"+3rd", "+5th", "+8va"};
            for (int bi = 0; bi < 3; ++bi) {
                RectF pr{vs_px0 + bi * (vs_pill_w + vs_pill_gap), y + 28.0f, vs_pill_w, 24.0f};
                bool sel = (belt_interval_ == B_VALS[bi]);
                if (draw_button(std::string("vs_bi_") + std::to_string(bi), pr, B_PILLS[bi], sel, COL_VIOLET, true, in_insp)) {
                    belt_interval_ = B_VALS[bi];
                }
            }
            y += vs_h + 8.0f;
        }

        // Collapsible Advanced Options toggle
        if (draw_button("insp_adv_toggle", {11.0f, y, outer_w, 26.0f},
                        inspector_show_advanced_ ? "Advanced Options  v" : "Advanced Options  >",
                        inspector_show_advanced_, COL_SLATE, true, in_insp)) {
            inspector_show_advanced_ = !inspector_show_advanced_;
        }
        y += 34.0f;

        if (inspector_show_advanced_) {
            if (!is_poly_gtr) {
                float adv_h = 232.0f;
                fill_rounded_rect(11.0f, y, outer_w, adv_h, 8.0f, COL_SURFACE);
                stroke_rounded_rect(11.0f, y, outer_w, adv_h, 8.0f, {COL_BORDER.r, COL_BORDER.g, COL_BORDER.b, 0.55f}, 1.0f);
                draw_text("VOICE & HARMONY", ix, y + 8.0f, COL_TEXT_DIM, true, true);
                float sy = y + 26.0f;

                float val_form = read_sel_avg([&](const PitchBlob& b) { return b.custom_pitch_params ? b.formant_shift_st : (b.formant_shift_st + tk.formant_shift_st); }, tk.formant_shift_st);
                if (draw_slider("formant", {ix, sy, sw, 28}, "Formant Shift", val_form, -6.0f, 6.0f, "%+.1f st", COL_VIOLET, in_insp)) {
                    if (pb_sel_cnt > 0) {
                        for (auto& b : tk.blobs) if (b.selected) { init_custom_if_needed(b); b.formant_shift_st = val_form; }
                    } else tk.formant_shift_st = val_form;
                    slider_dirty_pitch_ = true;
                }
                sy += 34.0f;

                float val_vadd = read_sel_avg([&](const PitchBlob& b) { return b.custom_pitch_params ? b.vib_add_depth_c : std::max(b.vib_add_depth_c, tk.vib_add_depth_c); }, tk.vib_add_depth_c);
                if (draw_slider("v_add", {ix, sy, sw, 28}, "Add Vibrato", val_vadd, 0.0f, 60.0f, "%.0f ct", COL_EMERALD, in_insp)) {
                    if (pb_sel_cnt > 0) {
                        for (auto& b : tk.blobs) if (b.selected) { init_custom_if_needed(b); b.vib_add_depth_c = val_vadd; }
                    } else tk.vib_add_depth_c = val_vadd;
                    compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
                    slider_dirty_pitch_ = true;
                }
                sy += 34.0f;

                if (draw_slider("breath_tame", {ix, sy, sw, 28}, "Breath Tamer", tk.breath_gain_db, -24.0f, 0.0f, "%.1f dB", COL_SLATE, in_insp)) {
                    slider_dirty_pitch_ = true;
                }
                sy += 34.0f;

                static const std::vector<SelectOption> HARM_OPTS = {
                    {"Unison", "0 st"}, {"+3rd (Up)", "Diatonic"}, {"-3rd (Down)", "Diatonic"},
                    {"+5th (Up)", "Diatonic"}, {"-5th (Down)", "Diatonic"}, {"+6th (Up)", "Diatonic"},
                    {"-6th (Down)", "Diatonic"}, {"+Octave", "+12 st"}, {"-Octave", "-12 st"}
                };
                int h_idx = std::clamp(static_cast<int>(tk.harmony_mode), 0, 8);
                draw_select("sel_harmony", {ix, sy, sw, 28.0f}, std::string("Harmony: ") + HARM_OPTS[h_idx].label, HARM_OPTS, h_idx,
                            [this, cur_take_idx](int idx) {
                                if (cur_take_idx >= 0 && cur_take_idx < static_cast<int>(session_->takes.size())) {
                                    push_undo_snapshot(cur_take_idx);
                                    session_->takes[cur_take_idx].harmony_mode = std::clamp(idx, 0, 8);
                                    re_render_take_idx_ = cur_take_idx;
                                    needs_re_render_take_ = true;
                                }
                            }, COL_VIOLET, sw, in_insp || open_select_id_ == "sel_harmony");
                sy += 35.0f;

                if (draw_toggle_switch("auto_formant", {ix, sy, sw, 24.0f}, "Auto Formant Harmony", tk.auto_formant_harmony, COL_VIOLET, in_insp)) {
                    push_undo_snapshot();
                    tk.auto_formant_harmony = !tk.auto_formant_harmony;
                    trigger_instant_render = true;
                }
                sy += 28.0f;
                if (draw_button("adv_clone_harm", {ix, sy, sw, 24.0f}, "+ Clone Safe Harmony", false, COL_CYAN, true, in_insp)) {
                    pending_action_ = "dup_safe_harmony";
                }
                y += adv_h + 8.0f;
            }
            draw_adv_track_card();
        }
    } else {
        // Align Layers / Comp: Timing & Tightness primary card + 3-Tier Transient Snap
        float sec2_h = tk.is_guide ? 124.0f : (is_poly_gtr ? 156.0f : 186.0f);
        fill_rounded_rect(11.0f, y, outer_w, sec2_h, 8.0f, COL_SURFACE);
        stroke_rounded_rect(11.0f, y, outer_w, sec2_h, 8.0f, {COL_BORDER.r, COL_BORDER.g, COL_BORDER.b, 0.55f}, 1.0f);
        draw_text(tk.is_guide ? "TIMING & BREATH" : "TIMING & TIGHTNESS", ix, y + 8.0f, COL_TEXT_DIM, true, true);
        float sy = y + 26.0f;
        if (!tk.is_guide) {
            float c_pct = tk.consonant_tightness * 100.0f;
            const char* c_lbl = is_poly_gtr ? "Pick Attack Lock" : "Consonant Lock (T/S/K)";
            if (draw_slider("c_tight", {ix, sy, sw, 28}, c_lbl, c_pct, 0.0f, 100.0f, "%.0f%%", COL_AMBER, in_insp)) {
                tk.consonant_tightness = c_pct * 0.01f;
                slider_dirty_align_ = true;
            }
            sy += 34.0f;

            float v_pct = tk.vowel_tightness * 100.0f;
            const char* v_lbl = is_poly_gtr ? "Chord Sustain Tightness" : "Vowel Pocket Tightness";
            if (draw_slider("v_tight", {ix, sy, sw, 28}, v_lbl, v_pct, 0.0f, 100.0f, "%.0f%%", COL_CYAN, in_insp)) {
                tk.vowel_tightness = v_pct * 0.01f;
                slider_dirty_align_ = true;
            }
            sy += 34.0f;

            if (!is_poly_gtr) {
                if (draw_toggle_switch("tail_gate", {ix, sy, sw, 24.0f}, "Match Guide Tail", tk.match_guide_tail, COL_EMERALD, in_insp)) {
                    push_undo_snapshot();
                    tk.match_guide_tail = !tk.match_guide_tail;
                    trigger_instant_render = true;
                }
                sy += 30.0f;
            }
        } else {
            if (draw_slider("breath_tame", {ix, sy, sw, 28}, "Breath Tamer", tk.breath_gain_db, -24.0f, 0.0f, "%.1f dB", COL_SLATE, in_insp)) {
                slider_dirty_pitch_ = true;
            }
            sy += 36.0f;
        }
        draw_transient_snap_control(sy, "al");
        y += sec2_h + 8.0f;

        if (draw_button("insp_adv_toggle", {11.0f, y, outer_w, 26.0f},
                        inspector_show_advanced_ ? "Advanced Options  v" : "Advanced Options  >",
                        inspector_show_advanced_, COL_SLATE, true, in_insp)) {
            inspector_show_advanced_ = !inspector_show_advanced_;
        }
        y += 34.0f;

        if (inspector_show_advanced_) {
            if (!tk.is_guide && !is_poly_gtr) {
                float adv_d_h = 98.0f;
                fill_rounded_rect(11.0f, y, outer_w, adv_d_h, 8.0f, COL_SURFACE);
                stroke_rounded_rect(11.0f, y, outer_w, adv_d_h, 8.0f, {COL_BORDER.r, COL_BORDER.g, COL_BORDER.b, 0.55f}, 1.0f);
                draw_text("DE-ESS & BREATH", ix, y + 8.0f, COL_TEXT_DIM, true, true);
                if (draw_slider("sib_duck", {ix, y + 26.0f, sw, 28}, "Double Sibilant Duck", tk.sibilant_duck_db, -15.0f, 0.0f, "%.1f dB", COL_AMBER, in_insp)) {
                    slider_dirty_pitch_ = true;
                }
                if (draw_slider("breath_tame", {ix, y + 60.0f, sw, 28}, "Breath Tamer", tk.breath_gain_db, -24.0f, 0.0f, "%.1f dB", COL_SLATE, in_insp)) {
                    slider_dirty_pitch_ = true;
                }
                y += adv_d_h + 8.0f;
            }
            draw_adv_track_card();
        }
    }

    // --- Section Card 4: MIXER ---
    fill_rounded_rect(11.0f, y, outer_w, 64.0f, 8.0f, COL_SURFACE);
    stroke_rounded_rect(11.0f, y, outer_w, 64.0f, 8.0f, {COL_BORDER.r, COL_BORDER.g, COL_BORDER.b, 0.55f}, 1.0f);
    draw_text("MIXER", ix, y + 8.0f, COL_TEXT_DIM, true, true);
    if (draw_slider("t_gain", {ix, y + 26.0f, sw * 0.47f, 28}, "Gain", tk.gain_db, -18.0f, 12.0f, "%+.1fdB", COL_EMERALD, in_insp)) {
        if (audio_) audio_->bump_session_audio_gen();
    }
    if (draw_slider("t_pan", {ix + sw * 0.53f, y + 26.0f, sw * 0.47f, 28}, "Pan", tk.pan, -1.0f, 1.0f, "%+.2f", COL_CYAN, in_insp)) {
        if (audio_) audio_->bump_session_audio_gen();
    }
    y += 72.0f;

    float insp_content_h = (y - y0) + 10.0f;
    inspector_max_scroll_ = std::max(0.0f, insp_content_h - insp_h);
    inspector_scroll_y_ = std::clamp(inspector_scroll_y_, 0.0f, inspector_max_scroll_);
    if (inspector_max_scroll_ > 1.0f) {
        draw_scrollbar("sb_insp", {SIDEBAR_W - SCROLLBAR_W - 4.0f, insp_top + 2.0f, SCROLLBAR_W, insp_h - 4.0f},
                       inspector_scroll_y_, insp_h, insp_content_h);
    }
    pop_clip();

    if (trigger_instant_render) {
        re_render_take_idx_ = session_->selected_take_idx;
        needs_re_render_take_ = true;
    } else if (mouse_just_released_) {
        if (slider_dirty_global_snap_) {
            slider_dirty_global_snap_ = false;
            slider_dirty_pitch_ = false;
            pending_action_ = "rerender_all_takes";
        } else if (slider_dirty_align_) {
            slider_dirty_align_ = false;
            slider_dirty_pitch_ = false;
            pending_action_ = "realign_one";
            pending_take_idx_ = session_->selected_take_idx;
        } else if (slider_dirty_pitch_) {
            slider_dirty_pitch_ = false;
            re_render_take_idx_ = session_->selected_take_idx;
            needs_re_render_take_ = true;
        }
    }
}

void WorkbenchUI::render_ruler(RectF area) {
    fill_rect(area.x, area.y, area.w, area.h, {0.075f, 0.088f, 0.115f, 1.0f});
    // Dedicated upper loop-bracket lane (16px) separated cleanly from lower bar-numbers lane (18px)
    const float loop_lane_h = 16.0f;
    fill_rect(area.x, area.y, area.w, loop_lane_h, {0.088f, 0.105f, 0.140f, 0.90f});
    draw_line(area.x, area.y + loop_lane_h, area.x + area.w, area.y + loop_lane_h, {0.14f, 0.17f, 0.23f, 0.9f});
    draw_line(area.x, area.y + area.h, area.x + area.w, area.y + area.h, COL_BORDER);

    double spb = 60.0 / std::max(40.0, session_->bpm);
    double samps_per_beat = spb * SAMPLE_RATE;
    int first_beat = std::max(0, static_cast<int>(std::floor(view_start_samp_ / samps_per_beat)));
    int last_beat = static_cast<int>(std::ceil(view_end_samp_ / samps_per_beat));

    double px_per_beat = (samps_per_beat / std::max(1000.0, view_end_samp_ - view_start_samp_)) * area.w;
    int step = 1;
    if (px_per_beat * 4.0 < 30.0) step = 16;
    else if (px_per_beat * 4.0 < 58.0) step = 8;
    else if (px_per_beat < 44.0) step = 4;
    else if (px_per_beat < 64.0) step = 2;

    push_clip(area.x, area.y, area.w, area.h);
    for (int b = first_beat; b <= last_beat; ++b) {
        if (b % step != 0) continue;
        int64_t samp = static_cast<int64_t>(std::round(b * samps_per_beat));
        float x = sample_to_x(samp, area);
        bool is_bar = (b % 4 == 0);
        draw_line(x, area.y + (is_bar ? loop_lane_h : loop_lane_h + 7.0f), x, area.y + area.h,
                  is_bar ? Color4{0.35f, 0.42f, 0.54f, 1.0f} : Color4{0.20f, 0.24f, 0.31f, 1.0f});
        if (is_bar || step == 1) {
            int bar_num = 1 + static_cast<int>(std::floor((session_->timeline_start_beat + b) / 4.0));
            char buf[24];
            if (is_bar) std::snprintf(buf, sizeof(buf), "Bar %d", bar_num);
            else std::snprintf(buf, sizeof(buf), ".%d", (b % 4) + 1);
            float lbl_w = measure_text_w(buf, true, is_bar);
            if (x + 4.0f + lbl_w <= area.x + area.w - 4.0f) {
                draw_text(buf, x + 4.0f, area.y + loop_lane_h + 2.0f, is_bar ? COL_TEXT : COL_TEXT_DIM, true, is_bar);
            }
        }
    }

    // Luminous Cyan Loop Region Bracket (zero clipping, crisp separation from bar numbers!)
    if (audio_ && audio_->loop_enabled() && audio_->loop_end_sample() > audio_->loop_start_sample()) {
        float lx0 = sample_to_x(audio_->loop_start_sample(), area);
        float lx1 = sample_to_x(audio_->loop_end_sample(), area);
        if (lx1 >= area.x && lx0 <= area.x + area.w) {
            float bx0 = std::max(area.x, lx0);
            float bx1 = std::min(area.x + area.w, lx1);
            float bw = std::max(6.0f, bx1 - bx0);
            fill_rounded_rect(bx0, area.y + 1.0f, bw, loop_lane_h - 2.0f, 3.0f, {0.0f, 0.72f, 0.92f, 0.38f});
            draw_line(bx0, area.y + 1.5f, bx1, area.y + 1.5f, COL_CYAN, 2.0f);
            fill_rect(bx0, area.y + 1.0f, 3.0f, loop_lane_h - 1.0f, COL_CYAN);
            fill_rect(bx1 - 3.0f, area.y + 1.0f, 3.0f, loop_lane_h - 1.0f, COL_CYAN);
            if (bw > 44.0f) {
                double bars = static_cast<double>(audio_->loop_end_sample() - audio_->loop_start_sample()) /
                              std::max(1.0, samps_per_beat * 4.0);
                char lbuf[32];
                std::snprintf(lbuf, sizeof(lbuf), "LOOP %.1f bars", bars);
                float lw = measure_text_w(lbuf, true, true);
                if (bw > lw + 12.0f) {
                    draw_text(lbuf, bx0 + (bw - lw) * 0.5f, area.y + 1.5f, COL_TEXT, true, true);
                } else {
                    std::snprintf(lbuf, sizeof(lbuf), "%.1f BAR", bars);
                    lw = measure_text_w(lbuf, true, true);
                    if (bw > lw + 10.0f) {
                        draw_text(lbuf, bx0 + (bw - lw) * 0.5f, area.y + 1.5f, COL_TEXT, true, true);
                    }
                }
            }
        }
    }

    // Playhead indicator + persistent Play-Start Cue Anchor triangle
    if (audio_) {
        const float px = sample_to_x(audio_->playhead_sample(), area);
        const double anchor_b = audio_->play_start_anchor_beat();
        if (anchor_b >= 0.0) {
            const double rel_sec = std::max(0.0, (anchor_b - session_->timeline_start_beat) * spb);
            const int64_t anchor_samp = static_cast<int64_t>(std::llround(rel_sec * SAMPLE_RATE));
            const float ax = sample_to_x(anchor_samp, area);
            if (ax >= area.x - 6.0f && ax <= area.x + area.w + 6.0f) {
                if (std::fabs(ax - px) > 3.0f) {
                    draw_line(ax, area.y + loop_lane_h, ax, area.y + area.h,
                              {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.72f}, 1.2f);
                }
                // Keep cue anchor triangle tucked at bottom of ruler lane so it never overlaps "Bar N" text
                glColor4f(COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.94f);
                glBegin(GL_TRIANGLES);
                glVertex2f(ax - 4.5f, area.y + area.h - 0.5f);
                glVertex2f(ax + 4.5f, area.y + area.h - 0.5f);
                glVertex2f(ax, area.y + area.h - 6.5f);
                glEnd();
            }
        }
        fill_rect(px - 4.0f, area.y + area.h - 9.0f, 8.0f, 9.0f, COL_CYAN);
    }
    pop_clip();

    // Right-click ruler clears loop
    if (!modal_overlay_open() && !suppress_mouse_until_release_ &&
        area.contains(mouse_x_, mouse_y_) && mouse_right_pressed_ && audio_) {
        audio_->set_loop(false, 0, 0);
        session_->sel_start_sample = 0;
        session_->sel_end_sample = 0;
        set_status("Loop region cleared.");
    }

    // Shift-drag or upper loop-lane drag draws Loop Region bracket; lower lane seeks playhead + Bitwig!
    if (!modal_overlay_open() && !suppress_mouse_until_release_ &&
        area.contains(mouse_x_, mouse_y_) && (mouse_just_pressed_ || mouse_double_clicked_)) {
        if (shift_held_ || mouse_y_ < area.y + loop_lane_h) {
            dragging_loop_ = true;
            loop_drag_anchor_ = std::clamp<int64_t>(x_to_sample(mouse_x_, area), 0, total_timeline_samples_locked());
        } else {
            dragging_ruler_ = true;
            int64_t samp = std::clamp<int64_t>(x_to_sample(mouse_x_, area), 0, total_timeline_samples_locked());
            double rel_sec = static_cast<double>(samp) / static_cast<double>(SAMPLE_RATE);
            double seek_b = std::max(0.0, session_->timeline_start_beat + rel_sec * (std::max(40.0, session_->bpm) / 60.0));
            if (audio_) audio_->seek_song_beat(seek_b);
            pending_seek_transport_ = true;
            pending_seek_beat_ = seek_b;
            pending_seek_play_ = mouse_double_clicked_;
            last_ruler_seek_beat_ = seek_b;
        }
    }
    if (dragging_loop_ && mouse_down_ && audio_) {
        int64_t cur = std::clamp<int64_t>(x_to_sample(mouse_x_, area), 0, total_timeline_samples_locked());
        int64_t s0 = std::min(loop_drag_anchor_, cur);
        int64_t s1 = std::max(loop_drag_anchor_, cur);
        if (s1 - s0 > SAMPLE_RATE / 20) {
            audio_->set_loop(true, s0, s1);
            session_->sel_start_sample = s0;
            session_->sel_end_sample = s1;
        }
    } else if (dragging_ruler_ && mouse_down_) {
        int64_t samp = std::clamp<int64_t>(x_to_sample(mouse_x_, area), 0, total_timeline_samples_locked());
        double rel_sec = static_cast<double>(samp) / static_cast<double>(SAMPLE_RATE);
        double seek_b = std::max(0.0, session_->timeline_start_beat + rel_sec * (std::max(40.0, session_->bpm) / 60.0));
        if (std::fabs(seek_b - last_ruler_seek_beat_) >= 0.02) {
            if (audio_) audio_->seek_song_beat(seek_b);
            pending_seek_transport_ = true;
            pending_seek_beat_ = seek_b;
            pending_seek_play_ = false;
            last_ruler_seek_beat_ = seek_b;
        }
    }
}

void WorkbenchUI::render_align_lanes(RectF area) {
    fill_rect(area.x, area.y, area.w, area.h, COL_BG);

    bool has_bed = !session_->backing_audio.empty();
    float bed_h = has_bed ? BACKING_STRIP_H : 0.0f;
    RectF lanes_area{area.x, area.y, area.w, std::max(80.0f, area.h - bed_h)};

    push_clip(lanes_area.x, lanes_area.y, lanes_area.w, lanes_area.h);

    if (session_->takes.empty()) {
        const bool can_empty_hit = !modal_overlay_open() && !suppress_mouse_until_release_;
        std::string h1 = "LOAD VOCAL TAKES OR COMP LAYERS";
        std::string h2a = "Import WAV/FLAC files or Arm Track Capture to transfer from your DAW,";
        std::string h2b = "or drop audio files directly onto this window.";
        std::string h1_fit = truncate_to_width(h1, lanes_area.w - 32.0f, false, true);
        float bw_imp = 176.0f, bw_cap = 152.0f, bw_pull = 156.0f, bw_comp = 156.0f;
        float tot_w = bw_imp + bw_cap + bw_pull + bw_comp + 24.0f;
        bool wrap_2x2 = (tot_w + 32.0f > lanes_area.w);
        float cy = lanes_area.y + lanes_area.h * (wrap_2x2 ? 0.32f : 0.38f);
        draw_text(h1_fit, lanes_area.x + (lanes_area.w - measure_text_w(h1_fit, false, true)) * 0.5f, cy, COL_CYAN, false, true);
        draw_text(h2a, lanes_area.x + (lanes_area.w - measure_text_w(h2a, true, false)) * 0.5f, cy + 26.0f, COL_TEXT_DIM, true, false);
        draw_text(h2b, lanes_area.x + (lanes_area.w - measure_text_w(h2b, true, false)) * 0.5f, cy + 43.0f, COL_TEXT_DIM, true, false);
        float by_btn = cy + 70.0f;
        RectF r_imp, r_cap, r_pull, r_comp;
        if (!wrap_2x2) {
            float bx = lanes_area.x + (lanes_area.w - tot_w) * 0.5f;
            r_imp  = {bx, by_btn, bw_imp, 30.0f}; bx += bw_imp + 8.0f;
            r_cap  = {bx, by_btn, bw_cap, 30.0f}; bx += bw_cap + 8.0f;
            r_pull = {bx, by_btn, bw_pull, 30.0f}; bx += bw_pull + 8.0f;
            r_comp = {bx, by_btn, bw_comp, 30.0f};
        } else {
            float cw = std::min(190.0f, std::max(120.0f, (lanes_area.w - 48.0f) * 0.5f));
            float row_w = cw * 2.0f + 10.0f;
            float bx0 = lanes_area.x + (lanes_area.w - row_w) * 0.5f;
            r_imp  = {bx0, by_btn, cw, 30.0f};
            r_cap  = {bx0 + cw + 10.0f, by_btn, cw, 30.0f};
            r_pull = {bx0, by_btn + 38.0f, cw, 30.0f};
            r_comp = {bx0 + cw + 10.0f, by_btn + 38.0f, cw, 30.0f};
        }
        if (draw_button("empty_import_audio", r_imp, "Import Audio / Comp...", true, COL_CYAN, true, can_empty_hit)) {
            pending_action_ = "open_import_takes_dialog";
        }
        if (draw_button("empty_arm_cap", r_cap, "Arm Track Capture", session_->capture_mode == CaptureMode::ManualArm, COL_ROSE, true, can_empty_hit)) {
            session_->capture_mode = CaptureMode::ManualArm;
            if (audio_) {
                audio_->set_capture_armed(true);
                audio_->set_capture_mode(CaptureMode::ManualArm);
            }
            set_status("Track Capture Armed — press Play in your DAW to transfer track audio cleanly into NOVA Align.");
        }
        if (draw_button("empty_pull_track", r_pull, "Pull Current Track", false, COL_EMERALD, true, can_empty_hit)) {
            pending_action_ = "pull_current_track";
        }
        if (draw_button("empty_pull_comp", r_comp, "Pull Comp Takes", false, COL_AMBER, true, can_empty_hit)) {
            pending_action_ = "pull_comp_takes";
        }
        pop_clip();
    } else {
        draw_loop_overlay(lanes_area);

        // Subtle vertical bar gridlines
        double samps_per_bar = (60.0 / std::max(40.0, session_->bpm)) * 4.0 * SAMPLE_RATE;
        int b0 = std::max(0, static_cast<int>(std::floor(view_start_samp_ / samps_per_bar)));
        int b1 = static_cast<int>(std::ceil(view_end_samp_ / samps_per_bar));
        for (int b = b0; b <= b1; ++b) {
            float gx = sample_to_x(static_cast<int64_t>(b * samps_per_bar), lanes_area);
            draw_line(gx, lanes_area.y, gx, lanes_area.y + lanes_area.h, {0.13f, 0.16f, 0.21f, 0.7f});
        }

        // Guide vertical consonant/vowel onset guidelines across all lanes
        const Take* guide = nullptr;
        for (const auto& t : session_->takes) if (t.is_guide) { guide = &t; break; }
        if (guide) {
            for (const auto& pin : guide->warp_pins) {
                float px = sample_to_x(pin.dst_sample, lanes_area);
                if (px < lanes_area.x || px > lanes_area.x + lanes_area.w) continue;
                Color4 gc = (pin.zone_kind == ZONE_CONSONANT)
                    ? Color4{1.0f, 0.68f, 0.16f, 0.20f}
                    : Color4{0.0f, 0.88f, 1.0f, 0.14f};
                draw_line(px, lanes_area.y, px, lanes_area.y + lanes_area.h, gc, 1.0f);
            }
        }

        const int n_takes = static_cast<int>(session_->takes.size());
        float lane_h = std::clamp((lanes_area.h - 12.0f) / std::max(1, n_takes), 84.0f, 160.0f);
        float content_h = 10.0f + n_takes * (lane_h + 4.0f);
        align_max_scroll_ = std::max(0.0f, content_h - lanes_area.h);
        align_scroll_y_ = std::clamp(align_scroll_y_, 0.0f, align_max_scroll_);
        bool has_sb = (align_max_scroll_ > 1.0f);
        float lane_w = lanes_area.w - 12.0f - (has_sb ? (SCROLLBAR_W + 4.0f) : 0.0f);
        bool in_lanes = !modal_overlay_open() && !suppress_mouse_until_release_ && lanes_area.contains(mouse_x_, mouse_y_);
        const bool eff_edit_markers = (align_pin_tool_ == AlignPinTool::EditMarkers) ^ ctrl_held_;

        // Hover tooltip state (drawn on top after all lanes)
        bool show_pin_tooltip = false;
        float tip_x = 0.0f, tip_y = 0.0f;
        std::string tip_text;
        Color4 tip_border = COL_AMBER;

        for (int ti = 0; ti < n_takes; ++ti) {
            auto& tk = session_->takes[ti];
            float ly = lanes_area.y + 6.0f + ti * (lane_h + 4.0f) - align_scroll_y_;
            if (ly + lane_h < lanes_area.y || ly > lanes_area.y + lanes_area.h) continue;

            RectF lane{lanes_area.x + 6.0f, ly, lane_w, lane_h - 4.0f};
            bool sel = (ti == session_->selected_take_idx);

            // Always draw dimmed full-width empty track bed first
            fill_rounded_rect(lane.x, lane.y, lane.w, lane.h, 6.0f,
                              sel ? Color4{0.078f, 0.090f, 0.120f, 1.0f} : Color4{0.064f, 0.074f, 0.098f, 1.0f});
            stroke_rounded_rect(lane.x, lane.y, lane.w, lane.h, 6.0f,
                                sel ? Color4{tk.color_r, tk.color_g, tk.color_b, 0.42f} : Color4{COL_BORDER.r, COL_BORDER.g, COL_BORDER.b, 0.45f},
                                sel ? 1.2f : 1.0f);

            const auto& wav = (session_->bypass_processed || tk.rendered_audio.empty()) ? tk.raw_audio : tk.rendered_audio;
            const int64_t wav_len = static_cast<int64_t>(wav.size());
            const int64_t wav_off = take_wav_timeline_offset(tk, wav_len);
            const int64_t raw_off = take_wav_timeline_offset(tk, static_cast<int64_t>(tk.raw_audio.size()));
            auto [clip_s0, clip_s1] = active_clip_bounds_samples(tk, &wav);
            const bool has_clip = (clip_s1 > clip_s0) && (!wav.empty() || !tk.waveform_peaks.empty());
            const bool overlaps_view = has_clip &&
                (static_cast<double>(clip_s1) > view_start_samp_) &&
                (static_cast<double>(clip_s0) < view_end_samp_);

            if (!overlaps_view) {
                // Dimmed track bed + compact left lane title + clickable centered Jump Pill + × delete
                std::string lane_title = truncate_to_width(tk.name, 166.0f, true, true);
                fill_rounded_rect(lane.x + 8, lane.y + 9, 178, 20, 4, {0.06f, 0.075f, 0.105f, 0.78f});
                draw_text(lane_title, lane.x + 14, lane.y + 11,
                          {tk.color_r, tk.color_g, tk.color_b, 0.70f}, true, true);
                if (tk.is_guide) {
                    fill_rounded_rect(lane.x + 190, lane.y + 9, 54, 20, 4, {0.00f, 0.24f, 0.30f, 0.85f});
                    draw_text("GUIDE", lane.x + 198, lane.y + 11, COL_CYAN, true, true);
                } else if (tk.is_harmony_clone) {
                    fill_rounded_rect(lane.x + 190, lane.y + 9, 82, 20, 4, {0.22f, 0.14f, 0.34f, 0.85f});
                    draw_text(std::string("HARM ") + harmony_name(tk.harmony_mode), lane.x + 196, lane.y + 11, COL_VIOLET, true, true);
                }

                bool clicked_offscreen_ctrl = false;
                if (has_clip) {
                    std::string jlbl = "Recorded at " + format_bars_range_label(clip_s0, clip_s1, session_->bpm) + "  ·  Click to Jump";
                    float jw = std::clamp(measure_text_w(jlbl, true, true) + 24.0f, 180.0f, std::max(180.0f, lane.w - 310.0f));
                    float group_w = jw + 30.0f;
                    float min_jx = lane.x + (tk.is_guide ? 252.0f : (tk.is_harmony_clone ? 280.0f : 194.0f));
                    float jx = std::max(min_jx, lane.x + (lane.w - group_w) * 0.5f);
                    float jy = lane.y + (lane.h - 24.0f) * 0.5f;
                    RectF jp{jx, jy, jw, 24.0f};
                    if (draw_button("jump_take_" + std::to_string(ti), jp, jlbl, false,
                                    Color4{tk.color_r, tk.color_g, tk.color_b, 1.0f}, true, in_lanes)) {
                        double clip_len = std::max(static_cast<double>(SAMPLE_RATE), static_cast<double>(clip_s1 - clip_s0));
                        double cur_span = std::max(static_cast<double>(SAMPLE_RATE), view_end_samp_ - view_start_samp_);
                        double target_span = std::max(cur_span, clip_len * 1.15);
                        double total = static_cast<double>(std::max<int64_t>(total_timeline_samples_locked(), clip_s1));
                        target_span = std::min(target_span, std::max(static_cast<double>(SAMPLE_RATE), total));
                        double center = 0.5 * static_cast<double>(clip_s0 + clip_s1);
                        view_start_samp_ = std::clamp(center - target_span * 0.5, 0.0, std::max(0.0, total - target_span));
                        view_end_samp_ = view_start_samp_ + target_span;
                        session_->selected_take_idx = ti;
                        clicked_offscreen_ctrl = true;
                    }
                    RectF jd{jp.x + jp.w + 6.0f, jy, 24.0f, 24.0f};
                    if (draw_icon_button("jump_del_" + std::to_string(ti), jd, 1, false, COL_ROSE, in_lanes)) {
                        pending_action_ = "delete_take";
                        pending_take_idx_ = ti;
                        clicked_offscreen_ctrl = true;
                    }
                    register_tooltip("jump_del_t" + std::to_string(ti), jd, "Delete Take",
                                     "Removes this take from the session.", "Del");
                } else {
                    std::string elbl = "Empty take";
                    float ew = measure_text_w(elbl, true, false);
                    float ex = lane.x + (lane.w - ew - 30.0f) * 0.5f;
                    float ey = lane.y + (lane.h - 24.0f) * 0.5f;
                    draw_text(elbl, ex, ey + 5.0f, COL_TEXT_DIM, true, false);
                    RectF ed{ex + ew + 8.0f, ey, 24.0f, 24.0f};
                    if (draw_icon_button("empty_del_" + std::to_string(ti), ed, 1, false, COL_ROSE, in_lanes)) {
                        pending_action_ = "delete_take";
                        pending_take_idx_ = ti;
                        clicked_offscreen_ctrl = true;
                    }
                }
                if (in_lanes && !clicked_offscreen_ctrl && lane.contains(mouse_x_, mouse_y_) &&
                    mouse_just_pressed_ && drag_pin_take_ < 0 && !mouse_double_clicked_) {
                    session_->selected_take_idx = ti;
                }
                continue;
            }

            // Elevated colored Clip Card strictly inside [clip_s0, clip_s1]
            float raw_cx0 = sample_to_x(clip_s0, lanes_area);
            float raw_cx1 = sample_to_x(clip_s1, lanes_area);
            float cx0 = std::max(lane.x + 2.0f, raw_cx0);
            float cx1 = std::min(lane.x + lane.w - 2.0f, raw_cx1);
            RectF clip_rect{cx0, lane.y + 1.0f, std::max(4.0f, cx1 - cx0), lane.h - 2.0f};

            fill_rounded_rect(clip_rect.x, clip_rect.y, clip_rect.w, clip_rect.h, 6.0f,
                              sel ? Color4{0.105f, 0.128f, 0.172f, 1.0f} : Color4{0.088f, 0.104f, 0.140f, 1.0f});
            fill_rect(clip_rect.x + 1.0f, clip_rect.y + 1.0f, std::max(0.0f, clip_rect.w - 2.0f), clip_rect.h - 2.0f,
                      {tk.color_r, tk.color_g, tk.color_b, sel ? 0.06f : 0.03f});
            stroke_rounded_rect(clip_rect.x, clip_rect.y, clip_rect.w, clip_rect.h, 6.0f,
                                sel ? Color4{tk.color_r, tk.color_g, tk.color_b, 0.92f}
                                    : Color4{tk.color_r, tk.color_g, tk.color_b, 0.48f},
                                sel ? 1.6f : 1.1f);

            push_clip(clip_rect.x, clip_rect.y, clip_rect.w, clip_rect.h);

            // 3-zone syllable strip STRICTLY inside [clip_s0, clip_s1]
            if (!tk.zones.empty() && tk.num_frames > 0) {
                int64_t vis_s0 = std::max<int64_t>(clip_s0, static_cast<int64_t>(std::max(0.0, view_start_samp_)));
                int64_t vis_s1 = std::min<int64_t>(clip_s1, static_cast<int64_t>(std::max(0.0, view_end_samp_)));
                int max_f = std::min(tk.num_frames, static_cast<int>(tk.zones.size()));
                int f_start = std::clamp(static_cast<int>((vis_s0 - raw_off) / HOP_SAMPLES), 0, std::max(0, max_f - 1));
                int f_end = std::clamp(static_cast<int>((vis_s1 - raw_off) / HOP_SAMPLES) + 1, f_start, max_f);
                for (int f = f_start; f < f_end;) {
                    uint8_t z = tk.zones[f];
                    int f2 = f + 1;
                    while (f2 < f_end && tk.zones[f2] == z) ++f2;
                    if (z == ZONE_VOWEL || z == ZONE_CONSONANT || z == ZONE_BREATH) {
                        float x0 = sample_to_x(std::max<int64_t>(clip_s0, raw_off + static_cast<int64_t>(f) * HOP_SAMPLES), lanes_area);
                        float x1 = sample_to_x(std::min<int64_t>(clip_s1, raw_off + static_cast<int64_t>(f2) * HOP_SAMPLES), lanes_area);
                        Color4 zc = (z == ZONE_CONSONANT) ? Color4{1.0f, 0.68f, 0.16f, 0.85f}
                                  : (z == ZONE_BREATH)    ? Color4{0.54f, 0.60f, 0.88f, 0.55f}
                                                          : Color4{0.0f, 0.85f, 1.0f, 0.45f};
                        float sx0 = std::max(clip_rect.x + 2.0f, x0);
                        float sx1 = std::min(clip_rect.x + clip_rect.w - 2.0f, x1);
                        if (sx1 > sx0) fill_rect(sx0, clip_rect.y + 2.0f, std::max(1.5f, sx1 - sx0), 4.0f, zc);
                    }
                    f = f2;
                }
            }

            // Peak-preserving waveform using fast 2048-bin mipmap when zoomed out!
            if (!wav.empty()) {
                float mid_y = clip_rect.y + clip_rect.h * 0.55f;
                float amp_h = clip_rect.h * 0.39f;
                draw_line(clip_rect.x + 2.0f, mid_y, clip_rect.x + clip_rect.w - 2.0f, mid_y, {0.22f, 0.26f, 0.34f, 0.5f});

                int cols = std::max(1, std::min(static_cast<int>(lane.w), 1200));
                double span = std::max(1000.0, view_end_samp_ - view_start_samp_);
                double samps_per_col = span / static_cast<double>(cols);
                const bool peaks_match = !tk.waveform_peaks.empty() &&
                                         (!session_->bypass_processed || tk.rendered_audio.empty());
                const bool use_mipmap = peaks_match &&
                    (samps_per_col > (static_cast<double>(wav.size()) / static_cast<double>(tk.waveform_peaks.size())) * 1.5);
                const int c_start = std::clamp(static_cast<int>(std::floor((clip_rect.x - lane.x) * cols / std::max(1.0f, lane.w))), 0, cols - 1);
                const int c_end = std::clamp(static_cast<int>(std::ceil((clip_rect.x + clip_rect.w - lane.x) * cols / std::max(1.0f, lane.w))) + 1, c_start, cols);

                glColor4f(tk.color_r, tk.color_g, tk.color_b, tk.muted ? 0.22f : 0.84f);
                glBegin(GL_LINES);
                for (int c = c_start; c < c_end; ++c) {
                    float cx = lane.x + (lane.w * c) / static_cast<float>(cols);
                    int64_t s0 = static_cast<int64_t>(view_start_samp_ + (span * c) / cols);
                    int64_t s1 = static_cast<int64_t>(view_start_samp_ + (span * (c + 1)) / cols);
                    if (s1 <= clip_s0 || s0 >= clip_s1) continue;
                    int64_t ls0 = std::max(s0, clip_s0) - wav_off;
                    int64_t ls1 = std::min(std::max(s0 + 1, s1), clip_s1) - wav_off;
                    if (ls1 <= 0 || ls0 >= wav_len) continue;
                    ls0 = std::clamp<int64_t>(ls0, 0, wav_len - 1);
                    ls1 = std::clamp<int64_t>(ls1, ls0 + 1, wav_len);
                    float mn = 0.0f, mx = 0.0f;
                    if (use_mipmap) {
                        const size_t nb = tk.waveform_peaks.size();
                        int b0 = std::clamp<int>(static_cast<int>((static_cast<double>(ls0) * nb) / wav_len), 0, static_cast<int>(nb) - 1);
                        int b1 = std::clamp<int>(static_cast<int>(std::ceil((static_cast<double>(ls1) * nb) / wav_len)), b0 + 1, static_cast<int>(nb));
                        for (int bi = b0; bi < b1; ++bi) {
                            const auto& pb = tk.waveform_peaks[static_cast<size_t>(bi)];
                            if (pb.mn < mn) mn = pb.mn;
                            if (pb.mx > mx) mx = pb.mx;
                        }
                    } else {
                        int step_s = std::max<int>(1, static_cast<int>((ls1 - ls0) / 32));
                        for (int64_t s = ls0; s < ls1; s += step_s) {
                            float v = wav[static_cast<size_t>(s)];
                            if (v < mn) mn = v;
                            if (v > mx) mx = v;
                        }
                    }
                    glVertex2f(cx, mid_y - mx * amp_h);
                    glVertex2f(cx, mid_y - mn * amp_h);
                }
                glEnd();
            }

            // Inline FIX_IN_ALIGN / REDO_PUNCH_IN phrase diagnostic badges STRICTLY inside [clip_s0, clip_s1]
            if (!tk.phrase_audits.empty()) {
                double spb_a = 60.0 / std::max(40.0, session_->bpm);
                for (const auto& ov : tk.phrase_audits) {
                    if (ov.verdict == "KEEP") continue;
                    int64_t s0 = static_cast<int64_t>(std::llround((ov.start_beat - session_->timeline_start_beat) * spb_a * SAMPLE_RATE));
                    int64_t s1 = static_cast<int64_t>(std::llround((ov.end_beat - session_->timeline_start_beat) * spb_a * SAMPLE_RATE));
                    s0 = std::max(s0, clip_s0);
                    s1 = std::min(s1, clip_s1);
                    if (s1 <= s0) continue;
                    float ax0 = std::max(clip_rect.x + 2.0f, sample_to_x(s0, lanes_area));
                    float ax1 = std::min(clip_rect.x + clip_rect.w - 2.0f, sample_to_x(s1, lanes_area));
                    if (ax1 <= ax0 + 6.0f) continue;
                    bool is_redo = (ov.verdict == "REDO_PUNCH_IN");
                    Color4 ac = is_redo ? COL_ROSE : COL_CYAN;
                    fill_rect(ax0, clip_rect.y + 7.0f, ax1 - ax0, clip_rect.h - 10.0f, {ac.r, ac.g, ac.b, 0.08f});
                    float pw = std::min(ax1 - ax0, 74.0f);
                    RectF pill{ax0 + 2.0f, clip_rect.y + 8.0f, pw, 16.0f};
                    fill_rounded_rect(pill.x, pill.y, pill.w, pill.h, 3.0f, {ac.r * 0.25f, ac.g * 0.25f, ac.b * 0.25f, 0.92f});
                    stroke_rect(pill.x, pill.y, pill.w, pill.h, ac, 1.0f);
                    draw_text(is_redo ? "REDO" : "FIX ALIGN", pill.x + 5.0f, pill.y + 1.0f, ac, true, true);
                    if (in_lanes && pill.contains(mouse_x_, mouse_y_)) {
                        show_pin_tooltip = true;
                        tip_x = pill.x + pill.w + 6.0f;
                        tip_y = pill.y;
                        tip_text = ov.short_cue.empty() ? ov.verdict : ov.short_cue;
                        tip_border = ac;
                    }
                }
            }

            // Two-Mode Interactive Warp Anchor Pins (Stretch Audio vs Edit Markers, Hold Ctrl to toggle!)
            bool hit_existing_pin = false;
            int pin_to_delete = -1;
            int64_t del_span_s0 = clip_s0, del_span_s1 = clip_s1;
            auto pin_neighbor_bounds = [&](int pi) -> std::pair<int64_t, int64_t> {
                int64_t zl = (pi > 0) ? std::max(clip_s0, tk.warp_pins[static_cast<size_t>(pi - 1)].dst_sample) : clip_s0;
                int64_t zr = (pi + 1 < static_cast<int>(tk.warp_pins.size()))
                    ? std::min(clip_s1, tk.warp_pins[static_cast<size_t>(pi + 1)].dst_sample) : clip_s1;
                return {zl, std::max(zl, zr)};
            };

            if (!tk.is_guide) {
                // Draw bounded active warp zone highlight when hovering or dragging a marker in Stretch Audio mode
                int active_zone_pi = -1;
                if (drag_pin_take_ == ti && drag_pin_idx_ >= 0 && drag_pin_idx_ < static_cast<int>(tk.warp_pins.size())) {
                    active_zone_pi = drag_pin_idx_;
                } else if (in_lanes && !eff_edit_markers && drag_pin_take_ < 0 && clip_rect.contains(mouse_x_, mouse_y_)) {
                    for (int pi = 0; pi < static_cast<int>(tk.warp_pins.size()); ++pi) {
                        const auto& pin = tk.warp_pins[static_cast<size_t>(pi)];
                        if (pin.dst_sample < clip_s0 || pin.dst_sample > clip_s1) continue;
                        float px = sample_to_x(pin.dst_sample, lanes_area);
                        if (std::abs(mouse_x_ - px) < 8.0f) { active_zone_pi = pi; break; }
                    }
                }
                if (active_zone_pi >= 0 && !eff_edit_markers) {
                    auto [zl, zr] = pin_neighbor_bounds(active_zone_pi);
                    float zx0 = std::max(clip_rect.x + 1.0f, sample_to_x(zl, lanes_area));
                    float zx1 = std::min(clip_rect.x + clip_rect.w - 1.0f, sample_to_x(zr, lanes_area));
                    if (zx1 > zx0 + 2.0f) {
                        fill_rect(zx0, clip_rect.y + 6.0f, zx1 - zx0, clip_rect.h - 8.0f,
                                  {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, drag_pin_take_ == ti ? 0.14f : 0.08f});
                        draw_line(zx0, clip_rect.y + 6.0f, zx0, clip_rect.y + clip_rect.h - 2.0f,
                                  {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.72f}, 1.4f);
                        draw_line(zx1, clip_rect.y + 6.0f, zx1, clip_rect.y + clip_rect.h - 2.0f,
                                  {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.72f}, 1.4f);
                    }
                }

                float last_drawn_x = -1e9f;
                for (int pi = 0; pi < static_cast<int>(tk.warp_pins.size()); ++pi) {
                    auto& pin = tk.warp_pins[static_cast<size_t>(pi)];
                    if (pin.dst_sample < clip_s0 || pin.dst_sample > clip_s1) continue;
                    float px = sample_to_x(pin.dst_sample, lanes_area);
                    if (px < clip_rect.x + 2.0f || px > clip_rect.x + clip_rect.w - 2.0f) continue;
                    bool is_dragging = (drag_pin_take_ == ti && drag_pin_idx_ == pi && mouse_down_);
                    bool hov = in_lanes && (std::abs(mouse_x_ - px) < 8.0f && mouse_y_ >= clip_rect.y && mouse_y_ <= clip_rect.y + clip_rect.h);
                    if (!hov && !is_dragging && !pin.user_manual && (px - last_drawn_x) < 14.0f) continue;
                    last_drawn_x = px;

                    Color4 pc = eff_edit_markers
                        ? (pin.user_manual ? COL_AMBER : Color4{1.0f, 0.78f, 0.34f, 0.92f})
                        : (pin.user_manual ? COL_EMERALD : (pin.zone_kind == ZONE_CONSONANT ? COL_AMBER : COL_CYAN));
                    if (hov || is_dragging) pc = eff_edit_markers ? COL_AMBER : COL_TEXT;
                    draw_line(px, clip_rect.y + 8.0f, px, clip_rect.y + clip_rect.h - 4.0f,
                              {pc.r, pc.g, pc.b, (hov || is_dragging) ? 0.96f : 0.38f},
                              (hov || is_dragging) ? 2.0f : 1.0f);
                    fill_rounded_rect(px - 3.5f, clip_rect.y + 7.0f, 7.0f, 7.0f, 2.0f, pc);

                    if (hov && drag_pin_take_ < 0) {
                        hit_existing_pin = true;
                        desired_cursor_kind_ = 1;
                        float offset_ms = static_cast<float>(pin.src_sample - pin.dst_sample) * 1000.0f / static_cast<float>(SAMPLE_RATE);
                        char tbuf[128];
                        if (eff_edit_markers) {
                            std::snprintf(tbuf, sizeof(tbuf), "EDIT MARKER · %+.0fms · Drag slips, R-click deletes", offset_ms);
                            tip_border = COL_AMBER;
                        } else {
                            const char* kind_lbl = pin.user_manual ? "MANUAL" : (pin.zone_kind == ZONE_CONSONANT ? "CONS" : "VOWEL");
                            std::snprintf(tbuf, sizeof(tbuf), "STRETCH · %+.0fms · %s (Hold Ctrl: Edit · R-Click: Del)", offset_ms, kind_lbl);
                            tip_border = COL_CYAN;
                        }
                        show_pin_tooltip = true;
                        tip_x = px + 10.0f;
                        tip_y = clip_rect.y + 10.0f;
                        tip_text = tbuf;

                        if (mouse_right_pressed_) {
                            pin_to_delete = pi;
                            auto [zl, zr] = pin_neighbor_bounds(pi);
                            del_span_s0 = zl;
                            del_span_s1 = zr;
                        } else if (mouse_just_pressed_) {
                            push_undo_snapshot(ti);
                            session_->selected_take_idx = ti;
                            drag_pin_take_ = ti;
                            drag_pin_idx_ = pi;
                            drag_pin_orig_dst_ = pin.dst_sample;
                            drag_pin_orig_src_ = pin.src_sample;
                            auto [zl, zr] = pin_neighbor_bounds(pi);
                            constexpr int64_t GUARD_SAMPS = 960; // 20 ms neighbor guard
                            int64_t min_d = zl + GUARD_SAMPS;
                            int64_t max_d = zr - GUARD_SAMPS;
                            if (min_d > max_d) { min_d = max_d = pin.dst_sample; }
                            drag_pin_min_dst_ = min_d;
                            drag_pin_max_dst_ = max_d;
                        }
                    }
                }
            }

            if (pin_to_delete >= 0 && pin_to_delete < static_cast<int>(tk.warp_pins.size())) {
                push_undo_snapshot(ti);
                tk.warp_pins.erase(tk.warp_pins.begin() + pin_to_delete);
                rebuild_dtw_map_from_warp_pins(tk);
                drag_pin_min_dst_ = del_span_s0;
                drag_pin_max_dst_ = del_span_s1;
                pending_take_idx_ = ti;
                pending_action_ = "render_pin_span";
                set_status("Deleted warp marker on " + tk.name + " and re-rendered span.");
            }

            // Drop manual marker pin: single-click OR double-click in Edit Markers mode, double-click in Stretch Audio mode
            const bool allow_drop_click = eff_edit_markers
                ? ((mouse_just_pressed_ || mouse_double_clicked_) && drag_pin_take_ < 0)
                : mouse_double_clicked_;
            if (!tk.is_guide && !modal_overlay_open() && !suppress_mouse_until_release_ &&
                in_lanes && clip_rect.contains(mouse_x_, mouse_y_) &&
                allow_drop_click && !hit_existing_pin) {
                push_undo_snapshot(ti);
                int64_t dst_samp = std::clamp<int64_t>(x_to_sample(mouse_x_, lanes_area), clip_s0, clip_s1);
                int64_t src_samp = sample_dtw_src_at_dst(tk, dst_samp);
                WarpPin np;
                np.src_sample = src_samp;
                np.dst_sample = dst_samp;
                np.zone_kind = ZONE_CONSONANT;
                np.user_manual = true;
                auto it = std::lower_bound(tk.warp_pins.begin(), tk.warp_pins.end(), np.dst_sample,
                                           [](const WarpPin& a, int64_t b) { return a.dst_sample < b; });
                tk.warp_pins.insert(it, np);
                session_->selected_take_idx = ti;
                set_status("Dropped manual marker on " + tk.name + " — drag in Stretch mode to warp, or R-click to delete.");
            }

            // Active warp marker drag: Stretch Audio keeps src fixed; Edit Markers slips (dst, src) together!
            if (drag_pin_take_ == ti && drag_pin_idx_ >= 0 && drag_pin_idx_ < static_cast<int>(tk.warp_pins.size()) && mouse_down_) {
                desired_cursor_kind_ = 1;
                auto& dpin = tk.warp_pins[static_cast<size_t>(drag_pin_idx_)];
                int64_t new_dst = std::clamp<int64_t>(x_to_sample(mouse_x_, lanes_area), drag_pin_min_dst_, drag_pin_max_dst_);
                dpin.dst_sample = new_dst;
                dpin.user_manual = true;
                if (eff_edit_markers) {
                    int64_t delta = new_dst - drag_pin_orig_dst_;
                    int64_t raw_end = raw_off + static_cast<int64_t>(tk.raw_audio.size());
                    int64_t max_src = std::max<int64_t>({clip_s1, raw_end, tk.timeline_offset_samples + tk.sample_count});
                    int64_t slipped_src = !tk.dtw_map_src.empty()
                        ? sample_dtw_src_at_dst(tk, new_dst)
                        : (drag_pin_orig_src_ + delta);
                    dpin.src_sample = std::clamp<int64_t>(slipped_src, 0, max_src);
                    char tbuf[96];
                    double dms = static_cast<double>(delta) * 1000.0 / SAMPLE_RATE;
                    std::snprintf(tbuf, sizeof(tbuf), "Slip marker %+.0f ms (no stretch)", dms);
                    show_pin_tooltip = true;
                    tip_x = sample_to_x(new_dst, lanes_area) + 10.0f;
                    tip_y = clip_rect.y + 10.0f;
                    tip_text = tbuf;
                    tip_border = COL_AMBER;
                } else {
                    dpin.src_sample = drag_pin_orig_src_;
                    auto [zl, zr] = pin_neighbor_bounds(drag_pin_idx_);
                    int64_t orig_seg = drag_pin_orig_dst_ - zl;
                    int64_t new_seg = new_dst - zl;
                    if (orig_seg < 240) {
                        orig_seg = std::max<int64_t>(1, zr - drag_pin_orig_dst_);
                        new_seg = std::max<int64_t>(1, zr - new_dst);
                    }
                    double ratio = std::clamp(static_cast<double>(new_seg) / static_cast<double>(std::max<int64_t>(1, orig_seg)), 0.1, 8.0);
                    double delta_ms = static_cast<double>(new_dst - drag_pin_orig_dst_) * 1000.0 / SAMPLE_RATE;
                    std::string bb0 = format_bar_beat_pos(zl, session_->bpm, session_->time_sig_num);
                    std::string bb1 = format_bar_beat_pos(zr, session_->bpm, session_->time_sig_num);
                    char tbuf[128];
                    std::snprintf(tbuf, sizeof(tbuf), "%.2fx · %+.0f ms · Bars %s–%s",
                                  ratio, delta_ms, bb0.c_str(), bb1.c_str());
                    show_pin_tooltip = true;
                    tip_x = sample_to_x(new_dst, lanes_area) + 10.0f;
                    tip_y = clip_rect.y + 10.0f;
                    tip_text = tbuf;
                    tip_border = COL_CYAN;
                }
            }

            pop_clip();

            // Lane title pill + badges: anchored inside clip card when wide, or neatly beside narrow clips (< 70px)
            {
                const float badge_w = tk.is_guide ? 54.0f : (tk.is_harmony_clone ? 82.0f : 0.0f);
                const float raw_tw = measure_text_w(tk.name, true, true);
                const float desired_w = std::clamp(raw_tw + 16.0f, 52.0f, 178.0f);
                float title_x = clip_rect.x + 8.0f;
                float title_w = desired_w;
                float title_y = clip_rect.y + 8.0f;
                const bool fits_inside = (clip_rect.w >= 70.0f) && (clip_rect.w >= desired_w + 16.0f);
                if (!fits_inside) {
                    title_w = std::min(desired_w, std::max(48.0f, lane.w - 16.0f));
                    const float right_x = clip_rect.x + clip_rect.w + 6.0f;
                    const float left_x = clip_rect.x - title_w - 6.0f;
                    if (right_x + title_w + 6.0f <= lane.x + lane.w) {
                        title_x = right_x;
                    } else if (left_x >= lane.x + 6.0f) {
                        title_x = left_x;
                    } else {
                        title_x = std::clamp(clip_rect.x + 4.0f, lane.x + 6.0f,
                                             std::max(lane.x + 6.0f, lane.x + lane.w - title_w - 6.0f));
                    }
                    title_y = lane.y + 9.0f;
                }
                std::string lane_title = truncate_to_width(tk.name, std::max(28.0f, title_w - 12.0f), true, true);
                fill_rounded_rect(title_x, title_y, title_w, 20.0f, 4.0f, {0.06f, 0.075f, 0.105f, 0.90f});
                stroke_rounded_rect(title_x, title_y, title_w, 20.0f, 4.0f,
                                    {tk.color_r, tk.color_g, tk.color_b, fits_inside ? 0.18f : 0.45f}, 1.0f);
                draw_text(lane_title, title_x + 6.0f, title_y + 2.0f, {tk.color_r, tk.color_g, tk.color_b, 1.0f}, true, true);
                if (badge_w > 0.0f) {
                    const float bx = title_x + title_w + 6.0f;
                    const float max_bx = fits_inside ? (clip_rect.x + clip_rect.w - 6.0f) : (lane.x + lane.w - 6.0f);
                    if (bx + badge_w <= max_bx) {
                        if (tk.is_guide) {
                            fill_rounded_rect(bx, title_y, badge_w, 20.0f, 4.0f, {0.00f, 0.30f, 0.38f, 0.92f});
                            draw_text("GUIDE", bx + 8.0f, title_y + 2.0f, COL_CYAN, true, true);
                        } else if (tk.is_harmony_clone) {
                            fill_rounded_rect(bx, title_y, badge_w, 20.0f, 4.0f, {0.28f, 0.16f, 0.42f, 0.92f});
                            draw_text(std::string("HARM ") + harmony_name(tk.harmony_mode), bx + 6.0f, title_y + 2.0f, COL_VIOLET, true, true);
                        }
                    }
                }
            }

            if (in_lanes && lane.contains(mouse_x_, mouse_y_) && mouse_just_pressed_ && drag_pin_take_ < 0 && !mouse_double_clicked_) {
                session_->selected_take_idx = ti;
            }
        }

        // Hover Tooltip Pill for Warp Pin
        if (show_pin_tooltip && !tip_text.empty()) {
            float tw = measure_text_w(tip_text, true, true) + 16.0f;
            float tx = std::clamp(tip_x, lanes_area.x + 8.0f, lanes_area.x + lanes_area.w - tw - 16.0f);
            float ty = std::clamp(tip_y, lanes_area.y + 6.0f, lanes_area.y + lanes_area.h - 28.0f);
            fill_rounded_rect(tx, ty, tw, 22.0f, 4.0f, {0.05f, 0.07f, 0.11f, 0.96f});
            stroke_rect(tx, ty, tw, 22.0f, tip_border, 1.2f);
            draw_text(tip_text, tx + 8.0f, ty + 4.0f, COL_TEXT, true, true);
        }

        // Vertical scrollbar for Align Lanes (12-24 takes!)
        if (has_sb) {
            draw_scrollbar("sb_align", {lanes_area.x + lanes_area.w - SCROLLBAR_W - 3.0f, lanes_area.y + 4.0f,
                                        SCROLLBAR_W, lanes_area.h - 8.0f},
                           align_scroll_y_, lanes_area.h, content_h);
        }

        if (audio_) {
            float px = sample_to_x(audio_->playhead_sample(), lanes_area);
            if (px >= lanes_area.x && px <= lanes_area.x + lanes_area.w) {
                draw_line(px, lanes_area.y, px, lanes_area.y + lanes_area.h, COL_CYAN, 1.5f);
            }
        }
        pop_clip();
    }

    // Backing Instrumental Reference Bed Strip (pinned cleanly at bottom of Align View, muted from export!)
    if (has_bed) {
        RectF bed_box{area.x + 6.0f, area.y + area.h - bed_h + 3.0f, area.w - 12.0f, bed_h - 6.0f};
        push_clip(bed_box.x, bed_box.y, bed_box.w, bed_box.h);
        fill_rounded_rect(bed_box.x, bed_box.y, bed_box.w, bed_box.h, 6.0f, {0.075f, 0.084f, 0.128f, 1.0f});
        stroke_rect(bed_box.x, bed_box.y, bed_box.w, bed_box.h, {0.36f, 0.42f, 0.64f, 0.85f}, 1.2f);

        // Subtle Backing Waveform
        const auto& bwav = session_->backing_audio;
        float mid_y = bed_box.y + bed_box.h * 0.55f;
        float amp_h = bed_box.h * 0.36f;
        int cols = std::min(static_cast<int>(bed_box.w), 1100);
        double span = std::max(1000.0, view_end_samp_ - view_start_samp_);
        glColor4f(COL_SLATE.r, COL_SLATE.g, COL_SLATE.b, session_->backing_muted ? 0.18f : 0.48f);
        glBegin(GL_LINES);
        for (int c = 0; c < cols; ++c) {
            float cx = bed_box.x + (bed_box.w * c) / static_cast<float>(cols);
            int64_t s0 = static_cast<int64_t>(view_start_samp_ + (span * c) / cols);
            int64_t s1 = static_cast<int64_t>(view_start_samp_ + (span * (c + 1)) / cols);
            if (s0 >= static_cast<int64_t>(bwav.size())) continue;
            s0 = std::clamp<int64_t>(s0, 0, static_cast<int64_t>(bwav.size()) - 1);
            s1 = std::clamp<int64_t>(std::max(s0 + 1, s1), 1, static_cast<int64_t>(bwav.size()));
            int step_s = std::max<int>(1, static_cast<int>((s1 - s0) / 24));
            float mn = 0.0f, mx = 0.0f;
            for (int64_t s = s0; s < s1; s += step_s) {
                float v = bwav[static_cast<size_t>(s)];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            glVertex2f(cx, mid_y - mx * amp_h);
            glVertex2f(cx, mid_y - mn * amp_h);
        }
        glEnd();

        // Backing header badge + controls on left & right
        std::string bname = session_->backing_path.empty() ? "Backing Bed" : fs::path(session_->backing_path).stem().string();
        std::string blbl = "BED · " + truncate_to_width(bname, 145.0f, true, true) + " (NO EXPORT)";
        float blw = measure_text_w(blbl, true, true) + 16.0f;
        fill_rounded_rect(bed_box.x + 8.0f, bed_box.y + 6.0f, blw, 20.0f, 4.0f, {0.10f, 0.12f, 0.22f, 0.92f});
        draw_text(blbl, bed_box.x + 16.0f, bed_box.y + 8.0f, COL_SLATE, true, true);

        // Right-aligned Mute, Volume Slider, and Close button inside Backing strip
        float ctrl_w = 216.0f;
        float cx = bed_box.x + bed_box.w - ctrl_w - 8.0f;
        fill_rounded_rect(cx - 6.0f, bed_box.y + 5.0f, ctrl_w + 10.0f, bed_box.h - 10.0f, 5.0f, {0.06f, 0.075f, 0.115f, 0.92f});
        if (draw_button("bed_mute", {cx, bed_box.y + 13.0f, 26.0f, 24.0f}, "M", session_->backing_muted, COL_ROSE, true, !modal_overlay_open())) {
            session_->backing_muted = !session_->backing_muted;
            if (audio_) audio_->bump_session_audio_gen();
        }
        if (draw_slider("bed_gain", {cx + 32.0f, bed_box.y + 9.0f, 148.0f, 28.0f}, "Bed Vol",
                        session_->backing_gain_db, -24.0f, 6.0f, "%+.1fdB", COL_SLATE, !modal_overlay_open())) {
            if (audio_) audio_->bump_session_audio_gen();
        }
        if (draw_button("bed_clear", {cx + 186.0f, bed_box.y + 13.0f, 24.0f, 24.0f}, "X", false, COL_ROSE, true, !modal_overlay_open())) {
            session_->backing_audio.clear();
            session_->backing_l.clear();
            session_->backing_r.clear();
            session_->backing_path.clear();
            if (audio_) audio_->bump_session_audio_gen();
            set_status("Removed Backing Reference Bed.");
        }

        if (audio_) {
            float px = sample_to_x(audio_->playhead_sample(), area);
            if (px >= bed_box.x && px <= bed_box.x + bed_box.w) {
                draw_line(px, bed_box.y, px, bed_box.y + bed_box.h, COL_CYAN, 1.5f);
            }
        }
        pop_clip();
    }
}

void WorkbenchUI::render_pitch_blobs(RectF area) {
    fill_rect(area.x, area.y, area.w, area.h, COL_BG);
    RectF piano{area.x, area.y, PIANO_W, area.h};
    RectF grid{area.x + PIANO_W, area.y, area.w - PIANO_W, area.h};

    push_clip(area.x, area.y, area.w, area.h);

    // 1. Scale-highlighted Piano Roll rows & left keyboard
    int m_lo = static_cast<int>(std::floor(pitch_min_midi_));
    int m_hi = static_cast<int>(std::ceil(pitch_max_midi_));
    for (int m = m_lo; m <= m_hi; ++m) {
        float y_top = midi_to_y(m + 0.5f, grid);
        float y_bot = midi_to_y(m - 0.5f, grid);
        float rh = y_bot - y_top;
        bool in_sc = pc_in_scale_ui(m, session_->key_root_pc, session_->scale_kind);
        bool black = is_black_key(m);
        bool is_root = (((m - session_->key_root_pc) % 12 + 12) % 12) == 0;

        Color4 row_c = is_root ? Color4{0.09f, 0.14f, 0.19f, 1.0f}
                               : (in_sc ? Color4{0.075f, 0.090f, 0.120f, 1.0f}
                                        : Color4{0.052f, 0.060f, 0.080f, 1.0f});
        fill_rect(grid.x, y_top, grid.w, rh, row_c);
        draw_line(grid.x, y_bot, grid.x + grid.w, y_bot, {0.11f, 0.13f, 0.17f, 0.8f});

        Color4 key_c = black ? Color4{0.10f, 0.11f, 0.14f, 1.0f} : Color4{0.22f, 0.25f, 0.31f, 1.0f};
        if (is_root) key_c = {0.06f, 0.36f, 0.44f, 1.0f};
        fill_rect(piano.x, y_top + 0.5f, piano.w - 2.0f, std::max(1.0f, rh - 1.0f), key_c);
        if (m % 12 == 0 || is_root) {
            char nb[12];
            std::snprintf(nb, sizeof(nb), "%s%d", note_name_pc(m), (m / 12) - 1);
            draw_text(nb, piano.x + 6, y_top + (rh - 13.0f) * 0.5f, is_root ? COL_CYAN : COL_TEXT, true, is_root);
        }
    }

    draw_loop_overlay(grid);

    // 1B. Calibrated vocal ceiling reference rails (D4/Eb4/F4 moderate or F4/G4 belt)
    {
        const bool mod_mode = (session_->vocal_profile.volume_preference == "house_friendly_moderate");
        const int cap_lo_m = mod_mode ? session_->vocal_profile.moderate_ceiling_midi : session_->vocal_profile.sweet_ceiling_midi;
        const int cap_hi_m = mod_mode ? session_->vocal_profile.belt_ceiling_midi : session_->vocal_profile.hard_ceiling_midi;
        float y_lo = midi_to_y(static_cast<float>(cap_lo_m), grid);
        float y_hi = midi_to_y(static_cast<float>(cap_hi_m), grid);
        char lbl_lo[32], lbl_hi[32];
        std::snprintf(lbl_lo, sizeof(lbl_lo), "%s%d %s", note_name_pc(cap_lo_m), (cap_lo_m / 12) - 1, mod_mode ? "MOD" : "SWEET");
        std::snprintf(lbl_hi, sizeof(lbl_hi), "%s%d %s", note_name_pc(cap_hi_m), (cap_hi_m / 12) - 1, mod_mode ? "BELT" : "CAP");
        if (y_lo >= grid.y && y_lo <= grid.y + grid.h) {
            float lw = measure_text_w(lbl_lo, true, true) + 10.0f;
            float lx = grid.x + grid.w - lw - 6.0f;
            float ly = std::clamp(y_lo - 15.0f, grid.y + 2.0f, grid.y + grid.h - 16.0f);
            draw_line(grid.x, y_lo, grid.x + grid.w, y_lo, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.45f}, 1.2f);
            fill_rounded_rect(lx, ly, lw, 14.0f, 3.0f, {0.06f, 0.05f, 0.04f, 0.85f});
            draw_text(lbl_lo, lx + 5.0f, ly + 0.5f, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.92f}, true, true);
        }
        if (y_hi >= grid.y && y_hi <= grid.y + grid.h) {
            float hw = measure_text_w(lbl_hi, true, true) + 10.0f;
            float hx = grid.x + grid.w - hw - 6.0f;
            float hy = std::clamp(y_hi - 15.0f, grid.y + 2.0f, grid.y + grid.h - 16.0f);
            draw_line(grid.x, y_hi, grid.x + grid.w, y_hi, {COL_ROSE.r, COL_ROSE.g, COL_ROSE.b, 0.50f}, 1.2f);
            fill_rounded_rect(hx, hy, hw, 14.0f, 3.0f, {0.08f, 0.04f, 0.05f, 0.85f});
            draw_text(lbl_hi, hx + 5.0f, hy + 0.5f, {COL_ROSE.r, COL_ROSE.g, COL_ROSE.b, 0.94f}, true, true);
        }
    }

    // 1C. Translucent Target VocalGuide Pitch Rails behind PitchBlobs!
    if (pitch_overlay_mode_ != 2) {
        const VocalLayer* vlayer = nullptr;
        if (session_->selected_take_idx >= 0 && session_->selected_take_idx < static_cast<int>(session_->takes.size())) {
            const auto& stk = session_->takes[session_->selected_take_idx];
            vlayer = session_->vocal_guide.find_layer(stk.variation_id, stk.layer_id);
        }
        if (!vlayer) vlayer = session_->vocal_guide.active_layer();
        if (vlayer) {
            double spb_g = 60.0 / std::max(40.0, session_->bpm);
            for (const auto& ph : vlayer->phrases) {
                for (const auto& syl : ph.syllables) {
                    if (syl.midi_pitch <= 12.0f || syl.duration_beats <= 0.0) continue;
                    int64_t s0 = static_cast<int64_t>(std::llround((syl.p_center_beat - session_->timeline_start_beat) * spb_g * SAMPLE_RATE));
                    int64_t s1 = static_cast<int64_t>(std::llround((syl.p_center_beat + syl.duration_beats - session_->timeline_start_beat) * spb_g * SAMPLE_RATE));
                    float gx0 = sample_to_x(s0, grid);
                    float gx1 = sample_to_x(s1, grid);
                    if (gx1 < grid.x || gx0 > grid.x + grid.w) continue;
                    float gy = midi_to_y(syl.midi_pitch, grid);
                    float gh = std::max(10.0f, midi_to_y(syl.midi_pitch - 0.35f, grid) - midi_to_y(syl.midi_pitch + 0.35f, grid));
                    fill_rounded_rect(std::max(grid.x, gx0), gy - gh * 0.5f,
                                      std::max(4.0f, std::min(grid.x + grid.w, gx1) - std::max(grid.x, gx0)), gh,
                                      4.0f, {0.08f, 0.93f, 0.68f, 0.16f});
                    stroke_rounded_rect(std::max(grid.x, gx0), gy - gh * 0.5f,
                                        std::max(4.0f, std::min(grid.x + grid.w, gx1) - std::max(grid.x, gx0)), gh,
                                        4.0f, {0.08f, 0.93f, 0.68f, 0.48f}, 1.0f);
                }
            }
        }
    }

    // 2. Ghost overlay of other takes' pitch curves
    if (session_->show_ghost_takes && pitch_overlay_mode_ == 0) {
        for (int ti = 0; ti < static_cast<int>(session_->takes.size()); ++ti) {
            if (ti == session_->selected_take_idx) continue;
            const auto& ot = session_->takes[ti];
            if (ot.muted || ot.edited_midi.empty()) continue;
            glLineWidth(1.5f);
            glColor4f(ot.color_r, ot.color_g, ot.color_b, 0.36f);
            for (const auto& ob : ot.blobs) {
                int s = std::clamp(ob.start_frame, 0, ot.num_frames);
                int e = std::clamp(ob.end_frame, s, ot.num_frames);
                bool in_strip = false;
                float prev_m = 0.0f;
                for (int f = s; f < e; ++f) {
                    float m = ot.edited_midi[f];
                    if (m > 24.0f && (!in_strip || std::abs(m - prev_m) <= 3.5f)) {
                        if (!in_strip) { glBegin(GL_LINE_STRIP); in_strip = true; }
                        glVertex2f(sample_to_x(static_cast<int64_t>(f) * HOP_SAMPLES, grid), midi_to_y(m, grid));
                        prev_m = m;
                    } else if (in_strip) {
                        glEnd();
                        in_strip = false;
                    }
                }
                if (in_strip) glEnd();
            }
        }
    }

    // 3. Selected Take Pitch Blobs / Polyphonic Guitar Chords
    if (session_->selected_take_idx >= 0 && session_->selected_take_idx < static_cast<int>(session_->takes.size())) {
        Take& tk = session_->takes[session_->selected_take_idx];

        // Faint gray original F0 contour strictly inside monophonic blobs
        if (tk.track_mode != TrackMode::GuitarPoly) {
            glLineWidth(1.2f);
            glColor4f(0.65f, 0.70f, 0.80f, 0.32f);
            for (const auto& b : tk.blobs) {
                int s = std::clamp(b.start_frame, 0, tk.num_frames);
                int e = std::clamp(b.end_frame, s, tk.num_frames);
                bool in_strip = false;
                float prev_m = 0.0f;
                for (int f = s; f < e; ++f) {
                    float m = tk.smooth_midi[f];
                    if (m > 24.0f && (!in_strip || std::abs(m - prev_m) <= 3.5f)) {
                        if (!in_strip) { glBegin(GL_LINE_STRIP); in_strip = true; }
                        glVertex2f(sample_to_x(static_cast<int64_t>(f) * HOP_SAMPLES, grid), midi_to_y(m, grid));
                        prev_m = m;
                    } else if (in_strip) { glEnd(); in_strip = false; }
                }
                if (in_strip) glEnd();
            }
        }

        // Precompute micro-bar rect (all mode controls now live in the clean Mode Strip above ruler!)
        int sel_count = count_selected_blobs(tk);
        if (sel_count == 0 && selected_blob_idx_ >= 0 && selected_blob_idx_ < static_cast<int>(tk.blobs.size())) {
            tk.blobs[selected_blob_idx_].selected = true;
            sel_count = 1;
        }
        bool chord_bar_visible = (tk.track_mode == TrackMode::GuitarPoly &&
                                  selected_chord_idx_ >= 0 &&
                                  selected_chord_idx_ < static_cast<int>(tk.chords.size()));
        bool chord_note_bar_visible = (chord_bar_visible &&
                                       selected_chord_note_idx_ >= 0 &&
                                       selected_chord_note_idx_ < static_cast<int>(tk.chords[selected_chord_idx_].notes.size()));
        float mb_w = chord_note_bar_visible ? 610.0f : (chord_bar_visible ? 656.0f : 636.0f);
        RectF micro_bar_r{grid.x + 10.0f, grid.y + 8.0f, std::min(mb_w, grid.w - 24.0f), 32.0f};
        bool click_on_overlay = (is_select_open() || pb_ctx_menu_open_ ||
                                 ((sel_count > 0 || chord_bar_visible) && micro_bar_r.contains(mouse_x_, mouse_y_)));

        pb_hover_blob_idx_ = -1;
        pb_hover_frame_ = -1;
        if (tk.track_mode != TrackMode::GuitarPoly) {
            bool clicked_any_blob = false;
            std::vector<RectF> blob_rects(tk.blobs.size());

            // Phase 4: Interactive Breath Blobs anchored to neighbor pitch row (drag vertically for gain_db!)
            for (int bri = 0; bri < static_cast<int>(tk.breaths.size()); ++bri) {
                auto& bb = tk.breaths[bri];
                float bx0 = sample_to_x(static_cast<int64_t>(bb.start_frame) * HOP_SAMPLES, grid);
                float bx1 = sample_to_x(static_cast<int64_t>(bb.end_frame) * HOP_SAMPLES, grid);
                if (bx1 < grid.x || bx0 > grid.x + grid.w) continue;
                float by = midi_to_y(bb.anchor_midi, grid);
                float bh = std::max(16.0f, (midi_to_y(bb.anchor_midi - 0.36f, grid) - midi_to_y(bb.anchor_midi + 0.36f, grid)));
                RectF bbr{bx0, by - bh * 0.5f, std::max(10.0f, bx1 - bx0), bh};
                bool sel_br = (bri == selected_breath_idx_);
                bool hov_br = !click_on_overlay && bbr.contains(mouse_x_, mouse_y_);
                float bht = animate_scalar("br:" + std::to_string(bri), (hov_br || sel_br) ? 1.0f : 0.0f, 20.0f);
                float gain_norm = std::clamp((bb.gain_db + 24.0f) / 30.0f, 0.15f, 1.0f);
                if (bht > 0.05f) {
                    fill_rounded_rect(bbr.x - 2.0f, bbr.y - 2.0f, bbr.w + 4.0f, bbr.h + 4.0f, 7.0f,
                                      {COL_SLATE.r, COL_SLATE.g, COL_SLATE.b, 0.16f * bht});
                }
                fill_rounded_rect(bbr.x, bbr.y, bbr.w, bbr.h, 6.0f,
                                  {0.20f, 0.36f, 0.46f, 0.22f + 0.34f * gain_norm + 0.12f * bht});
                stroke_rounded_rect(bbr.x, bbr.y, bbr.w, bbr.h, 6.0f,
                                    lerp_col({0.38f, 0.64f, 0.78f, 0.68f}, sel_br ? COL_CYAN : COL_TEXT, bht),
                                    sel_br ? 1.7f : 1.1f);
                if (bbr.w >= 38.0f) {
                    float gdb = (std::fabs(bb.gain_db) < 0.5f) ? 0.0f : bb.gain_db;
                    char blbl[24];
                    std::snprintf(blbl, sizeof(blbl), "BR %+.0f", gdb);
                    std::string bfit = truncate_to_width(blbl, std::max(14.0f, bbr.w - 8.0f), true, sel_br);
                    draw_text(bfit, bbr.x + 4.0f, bbr.y + (bbr.h - 13.0f) * 0.5f,
                              lerp_col(COL_TEXT_SUB, COL_TEXT, bht), true, sel_br);
                }
                if (hov_br && mouse_just_pressed_) {
                    clicked_any_blob = true;
                    push_undo_snapshot();
                    selected_breath_idx_ = bri;
                    drag_blob_idx_ = bri;
                    drag_blob_mode_ = 5;
                    drag_blob_start_y_ = mouse_y_;
                    drag_blob_orig_val_ = bb.gain_db;
                }
            }

            sync_transient_snap_context(*session_);
            const auto eff_offsets = compute_effective_blob_time_offsets(tk);
            for (int bi = 0; bi < static_cast<int>(tk.blobs.size()); ++bi) {
                auto& b = tk.blobs[bi];
                const float eff_s_ms = (bi < static_cast<int>(eff_offsets.size())) ? eff_offsets[bi].start_offset_ms : b.time_start_offset_ms;
                const float eff_e_ms = (bi < static_cast<int>(eff_offsets.size())) ? eff_offsets[bi].end_offset_ms : b.time_end_offset_ms;
                int d_sf = static_cast<int>(std::lround(eff_s_ms / (HOP_SEC * 1000.0f)));
                int d_ef = static_cast<int>(std::lround(eff_e_ms / (HOP_SEC * 1000.0f)));
                float orig_bx0 = sample_to_x(static_cast<int64_t>(b.start_frame) * HOP_SAMPLES, grid);
                float orig_bx1 = sample_to_x(static_cast<int64_t>(b.end_frame) * HOP_SAMPLES, grid);
                float bx0 = sample_to_x(static_cast<int64_t>(b.start_frame + d_sf) * HOP_SAMPLES, grid);
                float bx1 = sample_to_x(static_cast<int64_t>(b.end_frame + d_ef) * HOP_SAMPLES, grid);
                if (bx1 < grid.x || bx0 > grid.x + grid.w) continue;

                int mid_f = std::clamp((b.start_frame + b.end_frame) / 2, 0, std::max(0, tk.num_frames - 1));
                float disp_midi = (mid_f < static_cast<int>(tk.edited_midi.size()) && tk.edited_midi[mid_f] > 24.0f)
                                  ? tk.edited_midi[mid_f] : (b.orig_midi + b.pitch_offset_st);

                float cy = midi_to_y(disp_midi, grid);
                float bh = std::max(20.0f, (midi_to_y(disp_midi - 0.55f, grid) - midi_to_y(disp_midi + 0.55f, grid)));
                RectF br{bx0, cy - bh * 0.5f, std::max(10.0f, bx1 - bx0), bh};
                blob_rects[bi] = br;

                // Subtle ghost original onset/release guide ticks when Transient Snap pulls word edges
                if (bi < static_cast<int>(eff_offsets.size())) {
                    const auto& eo = eff_offsets[bi];
                    if (std::abs(eo.snap_start_ms) >= 4.0f) {
                        draw_line(orig_bx0, br.y + 2.0f, orig_bx0, br.y + br.h - 2.0f, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.45f}, 1.2f);
                        draw_line(orig_bx0, cy, bx0, cy, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.55f}, 1.2f);
                    }
                    if (std::abs(eo.snap_end_ms) >= 4.0f) {
                        draw_line(orig_bx1, br.y + 2.0f, orig_bx1, br.y + br.h - 2.0f, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.45f}, 1.2f);
                        draw_line(orig_bx1, cy, bx1, cy, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.55f}, 1.2f);
                    }
                }

                bool sel_b = b.selected || (bi == selected_blob_idx_);
                bool hov_b = !click_on_overlay && br.contains(mouse_x_, mouse_y_);
                if (hov_b) {
                    pb_hover_blob_idx_ = bi;
                    pb_hover_frame_ = static_cast<int>(x_to_sample(mouse_x_, grid) / HOP_SAMPLES);
                    if (editor_tool_ == PianoRollTool::Slicer && !ctrl_held_) {
                        desired_cursor_kind_ = 1;
                    } else if (br.w >= 20.0f && (mouse_x_ <= br.x + 6.0f || mouse_x_ >= br.x + br.w - 6.0f)) {
                        desired_cursor_kind_ = 1;
                    } else {
                        desired_cursor_kind_ = 2;
                    }
                    if (mouse_right_pressed_) {
                        pb_ctx_menu_open_ = true;
                        pb_ctx_x_ = mouse_x_;
                        pb_ctx_y_ = mouse_y_;
                        pb_ctx_blob_idx_ = bi;
                        pb_ctx_frame_ = pb_hover_frame_;
                        if (!b.selected) {
                            clear_blob_selection(tk);
                            b.selected = true;
                        }
                        selected_blob_idx_ = bi;
                    }
                }
                float bht = animate_scalar("bl:" + std::to_string(bi), hov_b ? 1.0f : 0.0f, 20.0f);
                Color4 bc = sel_b ? COL_CYAN : Color4{tk.color_r, tk.color_g, tk.color_b, 1.0f};
                if (sel_b || bht > 0.05f) {
                    float ga = sel_b ? 0.22f : (0.16f * bht);
                    fill_rounded_rect(br.x - 2.5f, br.y - 2.5f, br.w + 5.0f, br.h + 5.0f, 9.0f,
                                      {bc.r, bc.g, bc.b, ga});
                }
                float fmul = (sel_b ? 0.42f : 0.30f) + 0.10f * bht;
                fill_rounded_rect_grad(br.x, br.y, br.w, br.h, 7.0f,
                                       {bc.r * (fmul + 0.08f), bc.g * (fmul + 0.08f), bc.b * (fmul + 0.08f), 0.90f},
                                       {bc.r * (fmul - 0.04f), bc.g * (fmul - 0.04f), bc.b * (fmul - 0.04f), 0.88f});
                stroke_rounded_rect(br.x, br.y, br.w, br.h, 7.0f, lerp_col(bc, COL_TEXT, bht * 0.85f), sel_b ? 2.0f : 1.25f);

                // Subtle trim edge handles on hover
                if (hov_b && br.w >= 26.0f) {
                    fill_rounded_rect(br.x + 2.0f, br.y + 4.0f, 2.5f, br.h - 8.0f, 1.0f, {COL_TEXT.r, COL_TEXT.g, COL_TEXT.b, 0.75f});
                    fill_rounded_rect(br.x + br.w - 4.5f, br.y + 4.0f, 2.5f, br.h - 8.0f, 1.0f, {COL_TEXT.r, COL_TEXT.g, COL_TEXT.b, 0.75f});
                }

                if (br.w > 34.0f) {
                    int nm = static_cast<int>(std::round(disp_midi));
                    char nb[12];
                    std::snprintf(nb, sizeof(nb), "%s%d", note_name_pc(nm), (nm / 12) - 1);
                    float nw = measure_text_w(nb, true, true);
                    fill_rounded_rect(br.x + 4.0f, br.y + (br.h - 15.0f) * 0.5f, nw + 8.0f, 15.0f, 4.0f,
                                      {0.05f, 0.07f, 0.11f, 0.72f});
                    draw_text(nb, br.x + 8.0f, br.y + (br.h - 14.0f) * 0.5f, COL_TEXT, true, true);
                }

                if (hov_b && mouse_just_pressed_) {
                    clicked_any_blob = true;
                    selected_breath_idx_ = -1;
                    if (editor_tool_ == PianoRollTool::Slicer && !ctrl_held_) {
                        // Click-Slice-Drag on real recorded vocal blob: chop & immediately bend right half pitch!
                        push_undo_snapshot();
                        int cut_f = std::clamp(pb_hover_frame_, b.start_frame + 5, b.end_frame - 5);
                        int target_bi = bi;
                        if (b.end_frame - b.start_frame > 10 && split_blob_at_frame(tk, cut_f)) {
                            compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
                            target_bi = std::min(bi + 1, static_cast<int>(tk.blobs.size()) - 1);
                            clear_blob_selection(tk);
                            tk.blobs[static_cast<size_t>(target_bi)].selected = true;
                            selected_blob_idx_ = target_bi;
                            pb_edit_min_frame_ = tk.blobs[static_cast<size_t>(target_bi)].start_frame;
                            pb_edit_max_frame_ = tk.blobs[static_cast<size_t>(target_bi)].end_frame;
                            set_status("Sliced vocal blob — drag up/down to bend pitch live (Ctrl+Z to undo).");
                        } else {
                            clear_blob_selection(tk);
                            tk.blobs[static_cast<size_t>(target_bi)].selected = true;
                            selected_blob_idx_ = target_bi;
                        }
                        drag_blob_idx_ = target_bi;
                        drag_blob_mode_ = 1;
                        drag_blob_start_x_ = mouse_x_;
                        drag_blob_start_y_ = mouse_y_;
                        drag_blob_orig_val_ = tk.blobs[static_cast<size_t>(target_bi)].pitch_offset_st;
                        drag_multi_orig_vals_.clear();
                        drag_multi_orig_vals_.emplace_back(target_bi, drag_blob_orig_val_);
                        if (audio_) {
                            const auto& s_b = tk.blobs[static_cast<size_t>(target_bi)];
                            pending_blob_preview_take_ = session_->selected_take_idx;
                            pending_blob_preview_idx_ = target_bi;
                            last_audition_midi_ = s_b.orig_midi + s_b.pitch_offset_st;
                            last_audition_st_ = static_cast<int>(std::round(last_audition_midi_));
                            last_audition_ms_ = SDL_GetTicks();
                        }
                        break;
                    }
                    if (shift_held_) {
                        b.selected = !b.selected;
                        if (b.selected) {
                            selected_blob_idx_ = bi;
                        } else {
                            selected_blob_idx_ = -1;
                            for (int k = 0; k < static_cast<int>(tk.blobs.size()); ++k) {
                                if (tk.blobs[k].selected) { selected_blob_idx_ = k; break; }
                            }
                        }
                    } else {
                        if (!b.selected) {
                            clear_blob_selection(tk);
                            b.selected = true;
                        }
                        selected_blob_idx_ = bi;
                        push_undo_snapshot();
                        drag_blob_idx_ = bi;
                        drag_blob_start_x_ = mouse_x_;
                        drag_blob_start_y_ = mouse_y_;
                        if (br.w >= 20.0f && mouse_x_ <= br.x + 6.0f) {
                            drag_blob_mode_ = 6; // Left edge vowel-preserving timing trim
                            drag_blob_orig_val_ = b.time_start_offset_ms;
                        } else if (br.w >= 20.0f && mouse_x_ >= br.x + br.w - 6.0f) {
                            drag_blob_mode_ = 7; // Right edge vowel-preserving timing trim
                            drag_blob_orig_val_ = b.time_end_offset_ms;
                        } else if (mouse_y_ < br.y + br.h * 0.25f || mouse_y_ > br.y + br.h * 0.75f) {
                            drag_blob_mode_ = 2;
                            drag_blob_orig_val_ = b.vibrato_scale_pct;
                        } else {
                            drag_blob_mode_ = 1;
                            drag_blob_orig_val_ = b.pitch_offset_st;
                            // Defer live single-blob pitch audition until AFTER releasing *sess_mutex_ (prevents AA self-deadlock!)
                            if (audio_) {
                                pending_blob_preview_take_ = session_->selected_take_idx;
                                pending_blob_preview_idx_ = bi;
                                last_audition_midi_ = b.orig_midi + b.pitch_offset_st;
                                last_audition_st_ = static_cast<int>(std::round(last_audition_midi_));
                                last_audition_ms_ = SDL_GetTicks();
                            }
                        }
                        // Snapshot original values of ALL selected blobs for multi-drag!
                        drag_multi_orig_vals_.clear();
                        for (int k = 0; k < static_cast<int>(tk.blobs.size()); ++k) {
                            if (tk.blobs[k].selected) {
                                float ov = (drag_blob_mode_ == 1) ? tk.blobs[k].pitch_offset_st
                                         : (drag_blob_mode_ == 2 ? tk.blobs[k].vibrato_scale_pct
                                         : (drag_blob_mode_ == 6 ? tk.blobs[k].time_start_offset_ms : tk.blobs[k].time_end_offset_ms));
                                drag_multi_orig_vals_.emplace_back(k, ov);
                            }
                        }
                    }
                }
            }

            // Start Time-Range or Marquee Box Multi-Select when dragging on empty grid space!
            if (!clicked_any_blob && !click_on_overlay && grid.contains(mouse_x_, mouse_y_) && mouse_just_pressed_) {
                if (editor_tool_ == PianoRollTool::TimeRange) {
                    pb_range_dragging_ = true;
                    pb_has_range_ = false;
                    pb_range_s0_ = std::max<int64_t>(0, x_to_sample(mouse_x_, grid));
                    pb_range_s1_ = pb_range_s0_;
                } else {
                    if (!shift_held_) {
                        clear_blob_selection(tk);
                        selected_blob_idx_ = -1;
                    }
                    marquee_active_ = true;
                    marquee_x0_ = mouse_x_;
                    marquee_y0_ = mouse_y_;
                    marquee_x1_ = mouse_x_;
                    marquee_y1_ = mouse_y_;
                }
            }

            if (pb_range_dragging_ && mouse_down_) {
                int64_t cur_s = std::max<int64_t>(0, x_to_sample(std::clamp(mouse_x_, grid.x, grid.x + grid.w), grid));
                if (cur_s >= pb_range_s0_) {
                    pb_range_s1_ = cur_s;
                } else {
                    pb_range_s1_ = pb_range_s0_;
                    pb_range_s0_ = cur_s;
                }
                int rf0 = static_cast<int>(pb_range_s0_ / HOP_SAMPLES);
                int rf1 = static_cast<int>(pb_range_s1_ / HOP_SAMPLES);
                for (auto& b : tk.blobs) b.selected = (b.end_frame > rf0 && b.start_frame < rf1);
            }
            if ((pb_range_dragging_ || pb_has_range_) && pb_range_s1_ > pb_range_s0_) {
                float rx0 = std::max(grid.x, sample_to_x(pb_range_s0_, grid));
                float rx1 = std::min(grid.x + grid.w, sample_to_x(pb_range_s1_, grid));
                if (rx1 > rx0 + 2.0f) {
                    fill_rect(rx0, grid.y, rx1 - rx0, grid.h, {COL_VIOLET.r, COL_VIOLET.g, COL_VIOLET.b, 0.10f});
                    draw_line(rx0, grid.y, rx0, grid.y + grid.h, {COL_VIOLET.r, COL_VIOLET.g, COL_VIOLET.b, 0.78f}, 1.5f);
                    draw_line(rx1, grid.y, rx1, grid.y + grid.h, {COL_VIOLET.r, COL_VIOLET.g, COL_VIOLET.b, 0.78f}, 1.5f);
                }
            }
            // Live Slicer razor cut line when hovering a PitchBlob
            if (editor_tool_ == PianoRollTool::Slicer && !ctrl_held_ && pb_hover_blob_idx_ >= 0 &&
                pb_hover_blob_idx_ < static_cast<int>(blob_rects.size())) {
                const auto& hbr = blob_rects[static_cast<size_t>(pb_hover_blob_idx_)];
                float rz_x = std::clamp(mouse_x_, hbr.x + 2.0f, hbr.x + hbr.w - 2.0f);
                draw_line(rz_x, hbr.y - 6.0f, rz_x, hbr.y + hbr.h + 6.0f, COL_AMBER, 2.0f);
                fill_circle(rz_x, hbr.y - 6.0f, 3.0f, COL_AMBER, 10);
            }

            if (marquee_active_ && mouse_down_) {
                marquee_x1_ = std::clamp(mouse_x_, grid.x, grid.x + grid.w);
                marquee_y1_ = std::clamp(mouse_y_, grid.y, grid.y + grid.h);
                RectF mbox{
                    std::min(marquee_x0_, marquee_x1_),
                    std::min(marquee_y0_, marquee_y1_),
                    std::abs(marquee_x1_ - marquee_x0_),
                    std::abs(marquee_y1_ - marquee_y0_)
                };
                if (mbox.w > 3.0f || mbox.h > 3.0f) {
                    for (int bi = 0; bi < static_cast<int>(tk.blobs.size()); ++bi) {
                        if (blob_rects[bi].w > 0.0f && mbox.intersects(blob_rects[bi])) {
                            tk.blobs[bi].selected = true;
                        } else if (!shift_held_) {
                            tk.blobs[bi].selected = false;
                        }
                    }
                    fill_rect(mbox.x, mbox.y, mbox.w, mbox.h, {0.0f, 0.88f, 1.0f, 0.14f});
                    stroke_rect(mbox.x, mbox.y, mbox.w, mbox.h, COL_CYAN, 1.5f);
                }
            }

            // Active pitch / vibrato / breath gain / timing-edge drag!
            if (drag_blob_mode_ == 5 && drag_blob_idx_ >= 0 && drag_blob_idx_ < static_cast<int>(tk.breaths.size()) && mouse_down_) {
                float dy = drag_blob_start_y_ - mouse_y_;
                tk.breaths[drag_blob_idx_].gain_db = std::clamp(drag_blob_orig_val_ + dy * 0.18f, -24.0f, 6.0f);
            } else if (drag_blob_idx_ >= 0 && drag_blob_idx_ < static_cast<int>(tk.blobs.size()) && mouse_down_) {
                float dy = drag_blob_start_y_ - mouse_y_;
                float dx = mouse_x_ - drag_blob_start_x_;
                if (drag_blob_mode_ == 1) {
                    float delta_st = (dy / std::max(1.0f, grid.h)) * (pitch_max_midi_ - pitch_min_midi_);
                    if (!shift_held_) delta_st = std::round(delta_st);
                    for (const auto& kv : drag_multi_orig_vals_) {
                        if (kv.first >= 0 && kv.first < static_cast<int>(tk.blobs.size())) {
                            tk.blobs[kv.first].pitch_offset_st = std::clamp(kv.second + delta_st, -24.0f, 24.0f);
                        }
                    }
                    compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);

                    // Live pitch audition whenever semitone (or >=0.5 st Shift-fine step) changes!
                    const auto& anchor = tk.blobs[drag_blob_idx_];
                    float cur_midi = anchor.orig_midi + anchor.pitch_offset_st;
                    int cur_st = static_cast<int>(std::round(cur_midi));
                    bool stepped = (cur_st != last_audition_st_) ||
                                   (shift_held_ && std::fabs(cur_midi - last_audition_midi_) >= 0.5f);
                    uint64_t now_ms = SDL_GetTicks();
                    if (audio_ && stepped && (now_ms - last_audition_ms_) >= 65) {
                        pending_blob_preview_take_ = session_->selected_take_idx;
                        pending_blob_preview_idx_ = drag_blob_idx_;
                        last_audition_st_ = cur_st;
                        last_audition_midi_ = cur_midi;
                        last_audition_ms_ = now_ms;
                    }
                } else if (drag_blob_mode_ == 2) {
                    float delta_vib = dy * 1.5f;
                    for (const auto& kv : drag_multi_orig_vals_) {
                        if (kv.first >= 0 && kv.first < static_cast<int>(tk.blobs.size())) {
                            tk.blobs[kv.first].vibrato_scale_pct = std::clamp(kv.second + delta_vib, 0.0f, 200.0f);
                        }
                    }
                    compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
                } else if (drag_blob_mode_ == 6 || drag_blob_mode_ == 7) {
                    double view_sec = std::max(0.05, (view_end_samp_ - view_start_samp_) / static_cast<double>(SAMPLE_RATE));
                    double spb = 60.0 / std::max(40.0, session_->bpm);
                    double px_per_b = static_cast<double>(std::max(1.0f, grid.w)) / std::max(0.05, view_sec / spb);
                    double eff_snap = resolve_snap_beats(static_cast<float>(px_per_b));
                    float delta_ms = static_cast<float>((dx / std::max(1.0f, grid.w)) * view_sec * 1000.0);
                    for (const auto& kv : drag_multi_orig_vals_) {
                        if (kv.first >= 0 && kv.first < static_cast<int>(tk.blobs.size())) {
                            auto& blk = tk.blobs[kv.first];
                            float next_ms = kv.second + delta_ms;
                            if (eff_snap > 1e-6) {
                                int edge_frame = (drag_blob_mode_ == 6) ? blk.start_frame : blk.end_frame;
                                double base_beat = session_->timeline_start_beat +
                                                   (static_cast<double>(edge_frame) * HOP_SAMPLES / static_cast<double>(SAMPLE_RATE)) / spb;
                                double target_beat = base_beat + (static_cast<double>(next_ms) * 0.001) / spb;
                                double snapped_beat = snap_beat_value(target_beat, eff_snap);
                                next_ms = static_cast<float>((snapped_beat - base_beat) * spb * 1000.0);
                            }
                            if (drag_blob_mode_ == 6) {
                                blk.time_start_offset_ms = std::clamp(next_ms, -250.0f, 250.0f);
                            } else {
                                blk.time_end_offset_ms = std::clamp(next_ms, -250.0f, 250.0f);
                            }
                        }
                    }
                }
            }

            // Luminous bright cyan edited pitch trace strictly inside blobs
            glLineWidth(2.2f);
            glColor4f(0.15f, 0.96f, 1.0f, 0.96f);
            for (const auto& b : tk.blobs) {
                int s = std::clamp(b.start_frame, 0, tk.num_frames);
                int e = std::clamp(b.end_frame, s, tk.num_frames);
                bool in_strip = false;
                float prev_m = 0.0f;
                for (int f = s; f < e; ++f) {
                    float m = tk.edited_midi[f];
                    if (m > 24.0f && (!in_strip || std::abs(m - prev_m) <= 3.5f)) {
                        if (!in_strip) { glBegin(GL_LINE_STRIP); in_strip = true; }
                        glVertex2f(sample_to_x(static_cast<int64_t>(f) * HOP_SAMPLES, grid), midi_to_y(m, grid));
                        prev_m = m;
                    } else if (in_strip) { glEnd(); in_strip = false; }
                }
                if (in_strip) glEnd();
            }
        }

        // Polyphonic Guitar / Stack Chord Ribbons + Individual Editable Note Pills inside each chord!
        if (tk.track_mode == TrackMode::GuitarPoly && !tk.chords.empty()) {
            float last_above_pill_right = -1e9f;
            int hovered_chord = -1;
            RectF hovered_chord_rect{};
            std::string hovered_chord_sym;

            bool clicked_any_chord = false;
            for (int ci = 0; ci < static_cast<int>(tk.chords.size()); ++ci) {
                auto& cb = tk.chords[ci];
                float cx0 = sample_to_x(static_cast<int64_t>(cb.start_frame) * HOP_SAMPLES, grid);
                float cx1 = sample_to_x(static_cast<int64_t>(cb.end_frame) * HOP_SAMPLES, grid);
                if (cx1 < grid.x || cx0 > grid.x + grid.w) continue;

                // Size chord ribbon container tightly around its actual detected individual notes!
                float lo_m = 48.0f + static_cast<float>(cb.root_pc) + cb.pitch_shift_st - 0.5f;
                float hi_m = lo_m + 8.0f;
                if (!cb.notes.empty()) {
                    lo_m = 120.0f;
                    hi_m = 0.0f;
                    for (const auto& cn : cb.notes) {
                        float m = cn.orig_midi + cn.pitch_offset_st + cb.pitch_shift_st;
                        lo_m = std::min(lo_m, m - 0.9f);
                        hi_m = std::max(hi_m, m + 0.9f);
                    }
                    if (hi_m - lo_m < 4.0f) { lo_m -= 1.5f; hi_m += 1.5f; }
                }
                float y_top = midi_to_y(hi_m, grid);
                float y_bot = midi_to_y(lo_m, grid);
                RectF cr{cx0, y_top, std::max(18.0f, cx1 - cx0 - 2.0f), std::max(34.0f, y_bot - y_top)};

                bool sel_c = (ci == selected_chord_idx_);
                bool hov_c = !click_on_overlay && cr.contains(mouse_x_, mouse_y_);
                Color4 cc = sel_c ? COL_CYAN : COL_AMBER;
                fill_rounded_rect(cr.x, cr.y, cr.w, cr.h, 6.0f, {cc.r * 0.16f, cc.g * 0.16f, cc.b * 0.16f, 0.78f});
                stroke_rect(cr.x, cr.y, cr.w, cr.h, hov_c ? COL_TEXT : cc, sel_c ? 1.8f : 1.1f);

                int trans_root = ((cb.root_pc + static_cast<int>(std::round(cb.pitch_shift_st))) % 12 + 12) % 12;
                std::string sym = !cb.display_symbol.empty()
                                  ? cb.display_symbol
                                  : format_chord_symbol_aware(trans_root, cb.bass_pc, cb.quality,
                                                              session_->key_root_pc, session_->scale_kind);
                float sw_txt = measure_text_w(sym, true, true);
                float px = cr.x - 1.0f;
                float pw = sw_txt + 8.0f;
                if (sel_c || px >= last_above_pill_right + 4.0f) {
                    fill_rounded_rect(px, cr.y - 20.0f, pw, 17.0f, 3.0f, {0.10f, 0.12f, 0.16f, 0.95f});
                    stroke_rect(px, cr.y - 20.0f, pw, 17.0f, sel_c ? COL_CYAN : Color4{0.42f, 0.34f, 0.16f, 0.9f}, 1.0f);
                    draw_text(sym, px + 4.0f, cr.y - 18.0f, sel_c ? COL_CYAN : COL_AMBER, true, true);
                    last_above_pill_right = px + pw;
                }
                if (hov_c) {
                    hovered_chord = ci;
                    hovered_chord_rect = cr;
                    hovered_chord_sym = sym;
                }

                // Draw & hit-test INDIVIDUAL editable polyphonic note pills inside this chord!
                bool clicked_note = false;
                for (int ni = 0; ni < static_cast<int>(cb.notes.size()); ++ni) {
                    auto& cn = cb.notes[ni];
                    float live_m = cn.orig_midi + cn.pitch_offset_st + cb.pitch_shift_st;
                    float ny = midi_to_y(live_m, grid);
                    float nh = std::clamp(midi_to_y(live_m - 0.45f, grid) - midi_to_y(live_m + 0.45f, grid), 11.0f, 19.0f);
                    RectF nr{cr.x + 2.0f, ny - nh * 0.5f, std::max(12.0f, cr.w - 4.0f), nh};

                    bool sel_n = (sel_c && ni == selected_chord_note_idx_);
                    bool hov_n = !click_on_overlay && nr.contains(mouse_x_, mouse_y_);
                    bool edited_n = (std::abs(cn.pitch_offset_st) > 0.01f || std::abs(cn.gain_db) > 0.1f || cn.muted);

                    Color4 nc = cn.muted ? COL_ROSE : (sel_n ? COL_CYAN : (edited_n ? COL_VIOLET : COL_EMERALD));
                    float alpha = cn.muted ? 0.22f : (sel_n ? 0.92f : 0.72f);
                    fill_rounded_rect(nr.x, nr.y, nr.w, nr.h, 4.0f, {nc.r * 0.34f, nc.g * 0.34f, nc.b * 0.34f, alpha});
                    stroke_rect(nr.x, nr.y, nr.w, nr.h, hov_n ? COL_TEXT : nc, sel_n ? 1.8f : 1.0f);

                    if (nr.w >= 26.0f) {
                        int nm = static_cast<int>(std::round(live_m));
                        char nbuf[16];
                        std::snprintf(nbuf, sizeof(nbuf), "%s%d", note_name_pc(nm), (nm / 12) - 1);
                        draw_text(nbuf, nr.x + 4.0f, nr.y + (nr.h - 12.0f) * 0.5f,
                                  cn.muted ? COL_TEXT_DIM : COL_TEXT, true, sel_n);
                    }

                    if (hov_n && mouse_just_pressed_) {
                        push_undo_snapshot();
                        selected_chord_idx_ = ci;
                        selected_chord_note_idx_ = ni;
                        drag_blob_idx_ = ci;
                        drag_chord_note_idx_ = ni;
                        drag_blob_mode_ = 4;
                        drag_blob_start_y_ = mouse_y_;
                        drag_blob_orig_val_ = cn.pitch_offset_st;
                        if (audio_) {
                            queue_tone_preview(live_m, "AH", 190);
                            last_audition_midi_ = live_m;
                            last_audition_st_ = static_cast<int>(std::round(live_m));
                            last_audition_ms_ = SDL_GetTicks();
                        }
                        clicked_note = true;
                        clicked_any_chord = true;
                    }
                }

                // Phase 2/4 Note Assignment Mode: draw rejected ghost candidates for 1-click promotion!
                if (poly_assign_mode_ && !cb.inactive_candidates.empty()) {
                    for (int cand_i = 0; cand_i < static_cast<int>(cb.inactive_candidates.size()); ++cand_i) {
                        const auto& cand = cb.inactive_candidates[cand_i];
                        float live_m = cand.orig_midi + cb.pitch_shift_st;
                        float ny = midi_to_y(live_m, grid);
                        float nh = std::clamp(midi_to_y(live_m - 0.42f, grid) - midi_to_y(live_m + 0.42f, grid), 10.0f, 17.0f);
                        RectF nr{cr.x + 2.0f, ny - nh * 0.5f, std::max(12.0f, cr.w - 4.0f), nh};
                        bool hov_cand = !click_on_overlay && nr.contains(mouse_x_, mouse_y_);
                        fill_rounded_rect(nr.x, nr.y, nr.w, nr.h, 4.0f, {0.55f, 0.48f, 0.24f, hov_cand ? 0.36f : 0.14f});
                        stroke_rect(nr.x, nr.y, nr.w, nr.h, hov_cand ? COL_AMBER : Color4{0.62f, 0.56f, 0.38f, 0.55f}, 1.0f);
                        if (nr.w >= 26.0f) {
                            int nm = static_cast<int>(std::round(live_m));
                            char nbuf[16];
                            std::snprintf(nbuf, sizeof(nbuf), "+%s%d", note_name_pc(nm), (nm / 12) - 1);
                            draw_text(nbuf, nr.x + 4.0f, nr.y + (nr.h - 12.0f) * 0.5f, COL_TEXT_DIM, true, false);
                        }
                        if (hov_cand && mouse_just_pressed_) {
                            push_undo_snapshot();
                            if (promote_inactive_candidate(cb, cand_i, session_->key_root_pc, session_->scale_kind)) {
                                selected_chord_idx_ = ci;
                                selected_chord_note_idx_ = -1;
                                re_render_take_idx_ = session_->selected_take_idx;
                                needs_re_render_take_ = true;
                                clicked_note = true;
                                clicked_any_chord = true;
                                set_status("Activated candidate note in " + cb.display_symbol + ".");
                                break;
                            }
                        }
                    }
                }

                fill_rect(cr.x + 3.0f, cr.y + cr.h - 3.5f, (cr.w - 6.0f) * std::clamp(cb.confidence, 0.1f, 1.0f), 2.0f, COL_EMERALD);

                if (hov_c && !clicked_note && mouse_just_pressed_) {
                    push_undo_snapshot();
                    selected_chord_idx_ = ci;
                    selected_chord_note_idx_ = -1;
                    drag_blob_idx_ = ci;
                    drag_chord_note_idx_ = -1;
                    drag_blob_mode_ = 3;
                    drag_blob_start_y_ = mouse_y_;
                    drag_blob_orig_val_ = cb.pitch_shift_st;
                    if (audio_) {
                        float aud_m = !cb.notes.empty()
                            ? (cb.notes.front().orig_midi + cb.notes.front().pitch_offset_st + cb.pitch_shift_st)
                            : (48.0f + static_cast<float>(trans_root));
                        queue_tone_preview(aud_m, "AH", 190);
                        last_audition_midi_ = aud_m;
                        last_audition_st_ = static_cast<int>(std::round(aud_m));
                        last_audition_ms_ = SDL_GetTicks();
                    }
                    clicked_any_chord = true;
                }
            }
            if (!clicked_any_chord && !click_on_overlay && grid.contains(mouse_x_, mouse_y_) && mouse_just_pressed_) {
                selected_chord_idx_ = -1;
                selected_chord_note_idx_ = -1;
            }
            if (hovered_chord >= 0) {
                float pw = measure_text_w(hovered_chord_sym, true, true) + 10.0f;
                float px = std::clamp(hovered_chord_rect.x - 1.0f, grid.x + 4.0f, grid.x + grid.w - pw - 4.0f);
                fill_rounded_rect(px, hovered_chord_rect.y - 21.0f, pw, 18.0f, 3.0f, {0.06f, 0.08f, 0.12f, 0.98f});
                stroke_rect(px, hovered_chord_rect.y - 21.0f, pw, 18.0f, COL_TEXT, 1.2f);
                draw_text(hovered_chord_sym, px + 5.0f, hovered_chord_rect.y - 19.0f, COL_TEXT, true, true);
            }
            if (drag_blob_mode_ == 3 && drag_blob_idx_ >= 0 && drag_blob_idx_ < static_cast<int>(tk.chords.size()) && mouse_down_) {
                float dy = drag_blob_start_y_ - mouse_y_;
                float delta_st = std::round((dy / std::max(1.0f, grid.h)) * (pitch_max_midi_ - pitch_min_midi_));
                auto& cb = tk.chords[drag_blob_idx_];
                cb.pitch_shift_st = std::clamp(drag_blob_orig_val_ + delta_st, -12.0f, 12.0f);
                refresh_chord_label_from_notes(cb, session_->key_root_pc, session_->scale_kind);
                float aud_m = !cb.notes.empty()
                    ? (cb.notes.front().orig_midi + cb.notes.front().pitch_offset_st + cb.pitch_shift_st)
                    : (48.0f + static_cast<float>(((cb.root_pc + static_cast<int>(std::round(cb.pitch_shift_st))) % 12 + 12) % 12));
                int cur_st = static_cast<int>(std::round(aud_m));
                uint64_t now_ms = SDL_GetTicks();
                if (audio_ && cur_st != last_audition_st_ && (now_ms - last_audition_ms_) >= 65) {
                    queue_tone_preview(aud_m, "AH", 180);
                    last_audition_midi_ = aud_m;
                    last_audition_st_ = cur_st;
                    last_audition_ms_ = now_ms;
                }
            } else if (drag_blob_mode_ == 4 && drag_blob_idx_ >= 0 && drag_blob_idx_ < static_cast<int>(tk.chords.size()) && mouse_down_) {
                auto& cb = tk.chords[drag_blob_idx_];
                if (drag_chord_note_idx_ >= 0 && drag_chord_note_idx_ < static_cast<int>(cb.notes.size())) {
                    float dy = drag_blob_start_y_ - mouse_y_;
                    float delta_st = (dy / std::max(1.0f, grid.h)) * (pitch_max_midi_ - pitch_min_midi_);
                    float nv = drag_blob_orig_val_ + delta_st;
                    if (!shift_held_) {
                        float target = std::round(cb.notes[drag_chord_note_idx_].orig_midi + nv);
                        nv = target - cb.notes[drag_chord_note_idx_].orig_midi;
                    }
                    cb.notes[drag_chord_note_idx_].pitch_offset_st = std::clamp(nv, -12.0f, 12.0f);
                    refresh_chord_label_from_notes(cb, session_->key_root_pc, session_->scale_kind);
                    float aud_m = cb.notes[drag_chord_note_idx_].orig_midi +
                                  cb.notes[drag_chord_note_idx_].pitch_offset_st + cb.pitch_shift_st;
                    int cur_st = static_cast<int>(std::round(aud_m));
                    bool stepped = (cur_st != last_audition_st_) ||
                                   (shift_held_ && std::fabs(aud_m - last_audition_midi_) >= 0.5f);
                    uint64_t now_ms = SDL_GetTicks();
                    if (audio_ && stepped && (now_ms - last_audition_ms_) >= 65) {
                        queue_tone_preview(aud_m, "AH", 180);
                        last_audition_midi_ = aud_m;
                        last_audition_st_ = cur_st;
                        last_audition_ms_ = now_ms;
                    }
                }
            }
        }

        // Floating Per-Blob / Multi-Blob / Per-Chord / Single-Chord-Note Micro-Inspector Bar
        sel_count = count_selected_blobs(tk);
        if (tk.track_mode == TrackMode::GuitarPoly && selected_chord_idx_ >= 0 && selected_chord_idx_ < static_cast<int>(tk.chords.size())) {
            auto& cb = tk.chords[selected_chord_idx_];
            int cur_ci = selected_chord_idx_;
            int cur_ti = session_->selected_take_idx;
            if (selected_chord_note_idx_ >= 0 && selected_chord_note_idx_ < static_cast<int>(cb.notes.size())) {
                auto& cn = cb.notes[selected_chord_note_idx_];
                RectF mb{grid.x + 10.0f, grid.y + 8.0f, std::min(610.0f, std::max(320.0f, grid.w - 20.0f)), 32.0f};
                draw_shadow_rect(mb.x, mb.y, mb.w, mb.h, 8.0f, 8.0f, 0.36f);
                fill_rounded_rect_grad(mb.x, mb.y, mb.w, mb.h, 8.0f, COL_POPOVER, lift_col(COL_POPOVER, -0.02f));
                stroke_rounded_rect(mb.x, mb.y, mb.w, mb.h, 8.0f, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.85f}, 1.2f);
                float live_m = cn.orig_midi + cn.pitch_offset_st + cb.pitch_shift_st;
                int nm = static_cast<int>(std::round(live_m));
                int cents = static_cast<int>(std::round((live_m - static_cast<float>(nm)) * 100.0f));
                const float btn_grp_w = 296.0f;
                float bx = std::max(mb.x + 120.0f, mb.x + mb.w - btn_grp_w);
                float info_max_w = std::max(40.0f, bx - (mb.x + 10.0f) - 8.0f);
                char info[128];
                std::snprintf(info, sizeof(info), "NOTE %s%d (%+dc)  %+.2fst  %+.1fdB",
                              note_name_pc(nm), (nm / 12) - 1, cents, cn.pitch_offset_st, cn.gain_db);
                draw_text(truncate_to_width(info, info_max_w, true, true), mb.x + 10.0f, mb.y + 8.5f, COL_TEXT, true, true);
                if (draw_button("cn_snap", {bx, mb.y + 5.0f, 68.0f, 22.0f}, "Snap 0c", false, COL_EMERALD, true)) {
                    push_undo_snapshot();
                    cn.pitch_offset_st = std::round(cn.orig_midi + cn.pitch_offset_st) - cn.orig_midi;
                    re_render_take_idx_ = cur_ti; needs_re_render_take_ = true;
                }
                if (draw_button("cn_gm", {bx + 72.0f, mb.y + 5.0f, 46.0f, 22.0f}, "-2dB", false, COL_CYAN, true)) {
                    push_undo_snapshot();
                    cn.gain_db = std::clamp(cn.gain_db - 2.0f, -18.0f, 12.0f);
                    re_render_take_idx_ = cur_ti; needs_re_render_take_ = true;
                }
                if (draw_button("cn_gp", {bx + 122.0f, mb.y + 5.0f, 46.0f, 22.0f}, "+2dB", false, COL_EMERALD, true)) {
                    push_undo_snapshot();
                    cn.gain_db = std::clamp(cn.gain_db + 2.0f, -18.0f, 12.0f);
                    re_render_take_idx_ = cur_ti; needs_re_render_take_ = true;
                }
                if (draw_button("cn_mute", {bx + 172.0f, mb.y + 5.0f, 60.0f, 22.0f}, cn.muted ? "Unmute" : "Mute", cn.muted, COL_ROSE, true)) {
                    push_undo_snapshot();
                    cn.muted = !cn.muted;
                    refresh_chord_label_from_notes(cb, session_->key_root_pc, session_->scale_kind);
                    re_render_take_idx_ = cur_ti; needs_re_render_take_ = true;
                }
                if (draw_button("cn_rst", {bx + 236.0f, mb.y + 5.0f, 54.0f, 22.0f}, "Reset", false, COL_AMBER, true)) {
                    push_undo_snapshot();
                    cn.pitch_offset_st = 0.0f; cn.gain_db = 0.0f; cn.muted = false;
                    refresh_chord_label_from_notes(cb, session_->key_root_pc, session_->scale_kind);
                    re_render_take_idx_ = cur_ti; needs_re_render_take_ = true;
                }
            } else {
                RectF mb{grid.x + 10.0f, grid.y + 8.0f, std::min(656.0f, std::max(360.0f, grid.w - 20.0f)), 32.0f};
                draw_shadow_rect(mb.x, mb.y, mb.w, mb.h, 8.0f, 8.0f, 0.36f);
                fill_rounded_rect_grad(mb.x, mb.y, mb.w, mb.h, 8.0f, COL_POPOVER, lift_col(COL_POPOVER, -0.02f));
                stroke_rounded_rect(mb.x, mb.y, mb.w, mb.h, 8.0f, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.85f}, 1.2f);
                int live_r = ((cb.root_pc + static_cast<int>(std::round(cb.pitch_shift_st))) % 12 + 12) % 12;
                std::string csym = !cb.display_symbol.empty() ? cb.display_symbol
                                 : format_chord_symbol_aware(live_r, cb.bass_pc, cb.quality, session_->key_root_pc, session_->scale_kind);
                const bool compact_cb = (mb.w < 610.0f);
                const float sel_w = compact_cb ? 104.0f : 118.0f;
                const float tune_w = compact_cb ? 46.0f : 54.0f;
                const float asgn_w = compact_cb ? 56.0f : 68.0f;
                const float db_w = compact_cb ? 40.0f : 46.0f;
                const float rst_w = compact_cb ? 46.0f : 54.0f;
                const float btn_grp_w = sel_w + tune_w + asgn_w + db_w * 2.0f + rst_w + 26.0f;
                float bx = std::max(mb.x + 8.0f, mb.x + mb.w - btn_grp_w - 6.0f);
                float info_max_w = std::max(36.0f, bx - (mb.x + 10.0f) - 8.0f);
                char info[128];
                std::snprintf(info, sizeof(info), "CHORD %s (%zu)  %+.0fst  %+.1fdB",
                              csym.c_str(), cb.notes.size(), cb.pitch_shift_st, cb.gain_db);
                draw_text(truncate_to_width(info, info_max_w, true, true), mb.x + 10.0f, mb.y + 8.5f, COL_TEXT, true, true);

                // Styled Chord Voicing Select Dropdown (ALL 10 qualities — replaces MAJ/MIN/7/SUS4!)
                static const std::vector<SelectOption> QUAL_OPTS = {
                    {"Major",   "1-3-5"},    {"Minor",   "1-b3-5"},
                    {"Power 5", "1-5"},      {"Maj7",    "1-3-5-7"},
                    {"Min7",    "1-b3-5-b7"},{"Dom 7",   "1-3-5-b7"},
                    {"Sus2",    "1-2-5"},    {"Sus4",    "1-4-5"},
                    {"Dim",     "1-b3-b5"},  {"Aug",     "1-3-#5"}
                };
                static const char* QSUF_UI[10] = {"", "m", "5", "maj7", "m7", "7", "sus2", "sus4", "dim", "aug"};
                int cur_q = std::clamp(cb.quality, 0, 9);
                std::string voice_lbl = compact_cb ? QUAL_OPTS[cur_q].label : ("Voice: " + QUAL_OPTS[cur_q].label);
                draw_select("sel_chord_quality", {bx, mb.y + 4.0f, sel_w, 24.0f},
                            voice_lbl, QUAL_OPTS, cur_q,
                            [this, cur_ti, cur_ci, live_r](int idx) {
                                if (cur_ti >= 0 && cur_ti < static_cast<int>(session_->takes.size())) {
                                    auto& t = session_->takes[cur_ti];
                                    if (cur_ci >= 0 && cur_ci < static_cast<int>(t.chords.size())) {
                                        push_undo_snapshot(cur_ti);
                                        int q = std::clamp(idx, 0, 9);
                                        revoice_chord_to_symbol(t.chords[cur_ci], std::string(note_name_pc(live_r)) + QSUF_UI[q],
                                                                session_->key_root_pc, session_->scale_kind);
                                        re_render_take_idx_ = cur_ti;
                                        needs_re_render_take_ = true;
                                    }
                                }
                            }, COL_VIOLET, 196.0f);
                bx += sel_w + 5.0f;
                if (draw_button("cg_tune", {bx, mb.y + 4.0f, tune_w, 24.0f}, "Tune", false, COL_EMERALD, true)) {
                    push_undo_snapshot();
                    for (auto& cn : cb.notes) {
                        cn.pitch_offset_st = std::round(cn.orig_midi) - cn.orig_midi;
                    }
                    refresh_chord_label_from_notes(cb, session_->key_root_pc, session_->scale_kind);
                    re_render_take_idx_ = cur_ti; needs_re_render_take_ = true;
                }
                bx += tune_w + 4.0f;
                if (draw_button("cg_assign", {bx, mb.y + 4.0f, asgn_w, 24.0f}, "Assign", poly_assign_mode_, COL_AMBER, true)) {
                    poly_assign_mode_ = !poly_assign_mode_;
                }
                bx += asgn_w + 4.0f;
                if (draw_button("cg_m", {bx, mb.y + 4.0f, db_w, 24.0f}, "-2dB", false, COL_CYAN, true)) {
                    push_undo_snapshot();
                    cb.gain_db = std::clamp(cb.gain_db - 2.0f, -18.0f, 12.0f);
                    re_render_take_idx_ = cur_ti; needs_re_render_take_ = true;
                }
                bx += db_w + 4.0f;
                if (draw_button("cg_p", {bx, mb.y + 4.0f, db_w, 24.0f}, "+2dB", false, COL_EMERALD, true)) {
                    push_undo_snapshot();
                    cb.gain_db = std::clamp(cb.gain_db + 2.0f, -18.0f, 12.0f);
                    re_render_take_idx_ = cur_ti; needs_re_render_take_ = true;
                }
                bx += db_w + 4.0f;
                if (draw_button("cg_r", {bx, mb.y + 4.0f, rst_w, 24.0f}, "Reset", false, COL_ROSE, true)) {
                    push_undo_snapshot();
                    cb.pitch_shift_st = 0.0f; cb.gain_db = 0.0f;
                    for (auto& cn : cb.notes) { cn.pitch_offset_st = 0.0f; cn.gain_db = 0.0f; cn.muted = false; }
                    refresh_chord_label_from_notes(cb, session_->key_root_pc, session_->scale_kind);
                    re_render_take_idx_ = cur_ti; needs_re_render_take_ = true;
                }
            }
        } else if (tk.track_mode != TrackMode::GuitarPoly && sel_count > 0) {
            RectF mb{grid.x + 10.0f, grid.y + 8.0f, std::min(636.0f, grid.w - 24.0f), 32.0f};
            draw_shadow_rect(mb.x, mb.y, mb.w, mb.h, 8.0f, 8.0f, 0.36f);
            fill_rounded_rect_grad(mb.x, mb.y, mb.w, mb.h, 8.0f, COL_POPOVER, lift_col(COL_POPOVER, -0.02f));
            stroke_rounded_rect(mb.x, mb.y, mb.w, mb.h, 8.0f, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.80f}, 1.2f);

            std::string info_str;
            int primary_bi = selected_blob_idx_;
            if (primary_bi < 0 || primary_bi >= static_cast<int>(tk.blobs.size()) || !tk.blobs[primary_bi].selected) {
                for (int k = 0; k < static_cast<int>(tk.blobs.size()); ++k) {
                    if (tk.blobs[k].selected) { primary_bi = k; break; }
                }
            }
            if (sel_count == 1 && primary_bi >= 0 && primary_bi < static_cast<int>(tk.blobs.size())) {
                const auto& b = tk.blobs[primary_bi];
                int mid_f = std::clamp((b.start_frame + b.end_frame) / 2, 0, std::max(0, tk.num_frames - 1));
                float eff_midi = (mid_f < static_cast<int>(tk.edited_midi.size()) && tk.edited_midi[mid_f] > 24.0f)
                                 ? tk.edited_midi[mid_f]
                                 : (b.orig_midi + b.pitch_offset_st);
                float raw_shifted = b.orig_midi + b.pitch_offset_st;
                float eff_snap = b.custom_pitch_params ? b.pitch_snap_pct : std::max(b.pitch_snap_pct, tk.pitch_correct_pct);
                float target_m = (session_->scale_kind != SCALE_CHROMATIC && eff_snap > 0.5f)
                                 ? nova_align_snap_midi(raw_shifted, session_->key_root_pc, session_->scale_kind)
                                 : std::round(eff_midi);
                int nm = static_cast<int>(std::round(target_m));
                int c_err = static_cast<int>(std::round((eff_midi - static_cast<float>(nm)) * 100.0f));
                float eff_drf = b.custom_pitch_params ? b.drift_smooth_pct : std::max(b.drift_smooth_pct, tk.pitch_drift_pct);
                float eff_vib = b.custom_pitch_params ? b.vibrato_scale_pct : tk.vibrato_scale_pct;
                char info[112];
                std::snprintf(info, sizeof(info), "%s%d (%+dc) · Drf %.0f%% · Vib %.0f%%",
                              note_name_pc(nm), (nm / 12) - 1, c_err, eff_drf, eff_vib);
                info_str = info;
            } else {
                info_str = "Scope: " + std::to_string(sel_count) + " Selected";
            }
            draw_text(truncate_to_width(info_str, std::max(80.0f, mb.w - 398.0f), true, true), mb.x + 10.0f, mb.y + 8.5f, COL_TEXT, true, true);

            bool did_batch_edit = false;
            float bx = mb.x + mb.w - 392.0f;
            RectF r_split{bx, mb.y + 4.0f, 46.0f, 24.0f};
            if (draw_button("bg_split", r_split, "Split", false, COL_AMBER, true)) {
                if (primary_bi >= 0 && primary_bi < static_cast<int>(tk.blobs.size())) {
                    push_undo_snapshot();
                    int mid_f = (tk.blobs[primary_bi].start_frame + tk.blobs[primary_bi].end_frame) / 2;
                    if (split_blob_at_frame(tk, mid_f)) {
                        did_batch_edit = true;
                        set_status("Split sung note into two independent editable notes (Ctrl+Z to undo).");
                    }
                }
            }
            register_tooltip("mb_split", r_split, "Split Note", "Splits the selected sung note into two independent notes with a click-free S-curve.", "S");

            RectF r_drf{bx + 50.0f, mb.y + 4.0f, 52.0f, 24.0f};
            if (draw_button("bg_drift", r_drf, "Drift", false, COL_VIOLET, true)) {
                push_undo_snapshot();
                for (auto& b : tk.blobs) {
                    if (!b.selected) continue;
                    b.custom_pitch_params = true;
                    b.drift_smooth_pct = (b.drift_smooth_pct >= 65.0f) ? 0.0f : 80.0f;
                }
                did_batch_edit = true;
            }
            register_tooltip("mb_drift", r_drf, "Smooth Drift (80%)", "Toggles slow <2.6 Hz pitch drift smoothing on selected notes while keeping vibrato.");

            RectF r_sn{bx + 106.0f, mb.y + 4.0f, 48.0f, 24.0f};
            if (draw_button("bg_snap", r_sn, "Snap", false, COL_VIOLET, true)) {
                push_undo_snapshot();
                for (auto& b : tk.blobs) {
                    if (!b.selected) continue;
                    float tgt = nearest_scale_midi(b.orig_midi + b.pitch_offset_st, session_->key_root_pc, session_->scale_kind);
                    b.pitch_offset_st = std::clamp(tgt - b.orig_midi, -24.0f, 24.0f);
                    b.pitch_snap_pct = 100.0f;
                    b.custom_pitch_params = true;
                }
                did_batch_edit = true;
            }
            register_tooltip("mb_snap", r_sn, "Snap to Key", "Snaps selected notes cleanly to the nearest scale degree in the project key.");

            RectF r_fv{bx + 158.0f, mb.y + 4.0f, 64.0f, 24.0f};
            if (draw_button("bg_flat", r_fv, "Flat Vib", false, COL_CYAN, true)) {
                push_undo_snapshot();
                for (auto& b : tk.blobs) if (b.selected) { b.custom_pitch_params = true; b.vibrato_scale_pct = 0.0f; }
                did_batch_edit = true;
            }
            register_tooltip("mb_fv", r_fv, "Flatten Vibrato", "Sets vibrato depth to 0% on selected notes for glassy pop/EDM polish.");

            if (draw_button("bg_m", {bx + 226.0f, mb.y + 4.0f, 48.0f, 24.0f}, "-2dB", false, COL_CYAN, true)) {
                push_undo_snapshot();
                for (auto& b : tk.blobs) if (b.selected) b.gain_db = std::clamp(b.gain_db - 2.0f, -24.0f, 12.0f);
                did_batch_edit = true;
            }
            if (draw_button("bg_p", {bx + 278.0f, mb.y + 4.0f, 48.0f, 24.0f}, "+2dB", false, COL_EMERALD, true)) {
                push_undo_snapshot();
                for (auto& b : tk.blobs) if (b.selected) b.gain_db = std::clamp(b.gain_db + 2.0f, -24.0f, 12.0f);
                did_batch_edit = true;
            }
            RectF r_rst{bx + 330.0f, mb.y + 4.0f, 54.0f, 24.0f};
            if (draw_button("bg_r", r_rst, "Reset", false, COL_ROSE, true)) {
                push_undo_snapshot();
                for (auto& b : tk.blobs) {
                    if (!b.selected) continue;
                    b.pitch_offset_st = 0.0f;
                    b.pitch_snap_pct = 0.0f;
                    b.drift_smooth_pct = 0.0f;
                    b.vibrato_scale_pct = 100.0f;
                    b.vib_add_depth_c = 0.0f;
                    b.formant_shift_st = 0.0f;
                    b.gain_db = 0.0f;
                    b.custom_pitch_params = false;
                }
                did_batch_edit = true;
            }
            register_tooltip("mb_rst", r_rst, "Reset Notes", "Restores original pitch, drift, vibrato, formant & gain on selected notes.");
            if (did_batch_edit) {
                compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
                re_render_take_idx_ = session_->selected_take_idx;
                needs_re_render_take_ = true;
            }
        }

        // All mode buttons & floating tool strips now live cleanly in render_mode_strip() above the ruler!
        // Inline FIX_IN_ALIGN coaching badge strip at bottom-left of pitch grid when flagged
        for (const auto& ov : tk.phrase_audits) {
            if (ov.verdict == "KEEP") continue;
            std::string hint = (ov.verdict == "REDO_PUNCH_IN" ? "REDO: " : "FIX: ") + ov.short_cue;
            float hw = std::min(grid.w - 24.0f, measure_text_w(hint, true, true) + 18.0f);
            Color4 hc = (ov.verdict == "REDO_PUNCH_IN") ? COL_ROSE : COL_CYAN;
            fill_rounded_rect(grid.x + 10.0f, grid.y + grid.h - 28.0f, hw, 22.0f, 4.0f, {0.06f, 0.08f, 0.12f, 0.94f});
            stroke_rect(grid.x + 10.0f, grid.y + grid.h - 28.0f, hw, 22.0f, hc, 1.1f);
            draw_text(truncate_to_width(hint, hw - 14.0f, true, true), grid.x + 18.0f, grid.y + grid.h - 24.0f, hc, true, true);
            break;
        }
    }

    if (session_->takes.empty()) {
        const bool can_empty_hit = !modal_overlay_open() && !suppress_mouse_until_release_;
        std::string h1 = "LOAD VOCAL TAKES TO TUNE PITCH";
        std::string h2a = "Import WAV/FLAC files or Arm Track Capture to transfer from your DAW,";
        std::string h2b = "or drop audio files directly onto this window.";
        float bw_imp = 176.0f, bw_cap = 152.0f, bw_pull = 156.0f, bw_comp = 156.0f;
        float tot_w = bw_imp + bw_cap + bw_pull + bw_comp + 24.0f;
        bool wrap_2x2 = (tot_w + 64.0f > grid.w);
        float card_w = std::min(grid.w - 32.0f, wrap_2x2 ? 460.0f : std::max(tot_w + 44.0f, measure_text_w(h2a, true, false) + 44.0f));
        float card_h = wrap_2x2 ? 192.0f : 152.0f;
        float card_x = grid.x + (grid.w - card_w) * 0.5f;
        float card_y = grid.y + (grid.h - card_h) * 0.44f;
        draw_shadow_rect(card_x, card_y, card_w, card_h, 12.0f, 14.0f, 0.42f);
        fill_rounded_rect_grad(card_x, card_y, card_w, card_h, 12.0f,
                               {0.052f, 0.064f, 0.090f, 0.94f}, {0.042f, 0.050f, 0.072f, 0.94f});
        stroke_rounded_rect(card_x, card_y, card_w, card_h, 12.0f, {0.22f, 0.28f, 0.38f, 0.85f}, 1.15f);

        float cy = card_y + 20.0f;
        std::string h1_fit = truncate_to_width(h1, card_w - 28.0f, false, true);
        draw_text(h1_fit, grid.x + (grid.w - measure_text_w(h1_fit, false, true)) * 0.5f, cy, COL_CYAN, false, true);
        std::string h2a_fit = truncate_to_width(h2a, card_w - 28.0f, true, false);
        std::string h2b_fit = truncate_to_width(h2b, card_w - 28.0f, true, false);
        draw_text(h2a_fit, grid.x + (grid.w - measure_text_w(h2a_fit, true, false)) * 0.5f, cy + 25.0f, COL_TEXT_DIM, true, false);
        draw_text(h2b_fit, grid.x + (grid.w - measure_text_w(h2b_fit, true, false)) * 0.5f, cy + 41.0f, COL_TEXT_DIM, true, false);
        float by_btn = cy + 68.0f;
        RectF r_imp, r_cap, r_pull, r_comp;
        if (!wrap_2x2) {
            float bx = grid.x + (grid.w - tot_w) * 0.5f;
            r_imp  = {bx, by_btn, bw_imp, 30.0f}; bx += bw_imp + 8.0f;
            r_cap  = {bx, by_btn, bw_cap, 30.0f}; bx += bw_cap + 8.0f;
            r_pull = {bx, by_btn, bw_pull, 30.0f}; bx += bw_pull + 8.0f;
            r_comp = {bx, by_btn, bw_comp, 30.0f};
        } else {
            float cw = std::max(120.0f, (card_w - 42.0f) * 0.5f);
            float bx0 = card_x + 16.0f;
            r_imp  = {bx0, by_btn, cw, 30.0f};
            r_cap  = {bx0 + cw + 10.0f, by_btn, cw, 30.0f};
            r_pull = {bx0, by_btn + 38.0f, cw, 30.0f};
            r_comp = {bx0 + cw + 10.0f, by_btn + 38.0f, cw, 30.0f};
        }
        if (draw_button("pb_empty_import_audio", r_imp, "Import Audio / Comp...", true, COL_CYAN, true, can_empty_hit)) {
            pending_action_ = "open_import_takes_dialog";
        }
        if (draw_button("pb_empty_arm_cap", r_cap, "Arm Track Capture", session_->capture_mode == CaptureMode::ManualArm, COL_ROSE, true, can_empty_hit)) {
            session_->capture_mode = CaptureMode::ManualArm;
            if (audio_) {
                audio_->set_capture_armed(true);
                audio_->set_capture_mode(CaptureMode::ManualArm);
            }
            set_status("Track Capture Armed — press Play in your DAW to transfer track audio cleanly into NOVA Align.");
        }
        if (draw_button("pb_empty_pull_track", r_pull, "Pull Current Track", false, COL_EMERALD, true, can_empty_hit)) {
            pending_action_ = "pull_current_track";
        }
        if (draw_button("pb_empty_pull_comp", r_comp, "Pull Comp Takes", false, COL_AMBER, true, can_empty_hit)) {
            pending_action_ = "pull_comp_takes";
        }
    } else if (audio_) {
        float px = sample_to_x(audio_->playhead_sample(), grid);
        if (px >= grid.x && px <= grid.x + grid.w) {
            draw_line(px, grid.y, px, grid.y + grid.h, COL_CYAN, 1.5f);
        }
    }
    pop_clip();
}

// BEGIN_SINGGUIDE_HUD_HELPERS
inline int hud_parse_chord_root_pc(const std::string& chord, bool& out_is_minor) {
    out_is_minor = false;
    if (chord.empty()) return -1;
    char l = static_cast<char>(std::toupper(static_cast<unsigned char>(chord[0])));
    int pc = -1;
    switch (l) {
        case 'C': pc = 0; break;
        case 'D': pc = 2; break;
        case 'E': pc = 4; break;
        case 'F': pc = 5; break;
        case 'G': pc = 7; break;
        case 'A': pc = 9; break;
        case 'B': pc = 11; break;
        default: return -1;
    }
    size_t idx = 1;
    if (idx < chord.size() && (chord[idx] == '#' || chord[idx] == 'b')) {
        pc = (chord[idx] == '#') ? ((pc + 1) % 12) : ((pc + 11) % 12);
        ++idx;
    }
    std::string qual = chord.substr(idx);
    if (!qual.empty()) {
        bool is_maj = (qual.rfind("maj", 0) == 0 || qual.rfind("MAJ", 0) == 0 || qual.rfind("M7", 0) == 0);
        if (!is_maj && (qual[0] == 'm' || qual[0] == '-' || qual.rfind("min", 0) == 0 || qual.rfind("dim", 0) == 0)) {
            out_is_minor = true;
        }
    }
    return pc;
}

inline std::string format_chord_interval_badge(
    float midi_pitch,
    double duration_beats,
    int bar_num,
    const std::vector<std::pair<int, std::string>>& chords_by_bar) {
    if (duration_beats < 1.0 || midi_pitch <= 12.0f || chords_by_bar.empty()) return "";
    int best_bar = -1;
    const std::string* best_chord = nullptr;
    for (const auto& kv : chords_by_bar) {
        if (kv.second.empty()) continue;
        if (kv.first == bar_num) {
            best_chord = &kv.second;
            break;
        }
        if (kv.first < bar_num && kv.first > best_bar) {
            best_bar = kv.first;
            best_chord = &kv.second;
        }
    }
    if (!best_chord) return "";
    bool is_minor = false;
    int root_pc = hud_parse_chord_root_pc(*best_chord, is_minor);
    if (root_pc < 0) return "";
    int note_pc = ((static_cast<int>(std::lround(midi_pitch)) % 12) + 12) % 12;
    int semi = (note_pc - root_pc + 12) % 12;
    switch (semi) {
        case 0:  return "R";
        case 1:  return "b9";
        case 2:  return "9";
        case 3:  return is_minor ? "b3" : "#9";
        case 4:  return "3";
        case 5:  return "11";
        case 6:  return "#4";
        case 7:  return "5";
        case 8:  return "b6";
        case 9:  return "6";
        case 10: return "b7";
        case 11: return "7";
        default: return "";
    }
}

inline std::string format_fakeout_countdown_badge(
    const VocalPhrase& ph,
    const std::string& layer_role,
    double now_beat,
    double next_drop_beat) {
    const bool is_fakeout = (ph.role_badge == "FAKEOUT" || ph.bounce_kind == "fakeout_hook" || layer_role == "fakeout_hook");
    if (!is_fakeout) return "";
    double ph_start = ph.syllables.empty()
        ? static_cast<double>(std::max(0, ph.bar - 1) * 4)
        : ph.syllables.front().p_center_beat;
    double ref_b = (now_beat >= ph_start - 1.0 && now_beat < next_drop_beat) ? now_beat : ph_start;
    double rem = next_drop_beat - ref_b;
    if (rem <= 0.05 || rem > 4.0) return "";
    char buf[32];
    std::snprintf(buf, sizeof(buf), "DROP IN %.1fb", rem);
    return std::string(buf);
}
// END_SINGGUIDE_HUD_HELPERS

void WorkbenchUI::render_sing_guide(RectF area) {
    fill_rect(area.x, area.y, area.w, area.h, COL_BG);
    push_clip(area.x, area.y, area.w, area.h);

    const float dock_h = 40.0f;
    const float prompter_h = 114.0f;

    RectF dock{area.x, area.y, area.w, dock_h};
    RectF prompter{area.x, area.y + dock_h, area.w, prompter_h};
    RectF highway{area.x, area.y + dock_h + prompter_h, area.w, std::max(160.0f, area.h - dock_h - prompter_h)};

    auto& vg = session_->vocal_guide;
    const double now_beat = audio_ ? audio_->interpolated_song_beat() : 0.0;
    const double bpm = std::max(40.0, session_->bpm);
    const double spb = 60.0 / bpm;

    // Resolve active layer & teleprompter phrases cleanly before drawing controls
    VocalLayer* active_layer = vg.active_layer();
    ChoirPhraseSelection phrase_sel;
    const VocalPhrase* cur_phrase = nullptr;
    const VocalPhrase* next_phrase = nullptr;
    if (active_layer && !active_layer->phrases.empty()) {
        phrase_sel = select_choir_teleprompter_phrases(*active_layer, now_beat);
        if (phrase_sel.current_idx >= 0 && phrase_sel.current_idx < static_cast<int>(active_layer->phrases.size())) {
            cur_phrase = &active_layer->phrases[static_cast<size_t>(phrase_sel.current_idx)];
        }
        if (phrase_sel.next_idx >= 0 && phrase_sel.next_idx < static_cast<int>(active_layer->phrases.size())) {
            next_phrase = &active_layer->phrases[static_cast<size_t>(phrase_sel.next_idx)];
        }
    }

    auto short_layer_label = [](const std::string& id, const std::string& name) -> std::string {
        if (id == "lead") return "Lead";
        if (id == "double_l") return "Double L";
        if (id == "double_r") return "Double R";
        if (id == "harm_lo3") return "Harmony -3rd";
        if (id == "harm_hi3") return "Harmony +3rd";
        if (id == "harm_oct") return "Harmony +12st";
        if (id == "ooh_ah_pad" || id == "oohs") return "Oohs";
        if (id == "adlib_bounce") return "Ad-Lib";
        if (id == "stutter_throw") return "Stutter";
        if (id == "formant_echo") return "Echo";
        if (id == "fakeout_hook") return "Fakeout";
        if (id == "reverse_swell") return "Swell";
        std::string s = name.empty() ? id : name;
        size_t paren = s.find(" (");
        if (paren != std::string::npos && paren > 0) {
            s = s.substr(0, paren);
        }
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
        return s.empty() ? id : s;
    };
    auto clean_layer_label = [&](const std::string& id, const std::string& name) -> std::string {
        if (name == "Main Lead" || (name.empty() && id == "lead")) return "Lead";
        if (name == "Harmony -3rd (Safe)") return "Harmony -3rd";
        if (!name.empty()) return name;
        return short_layer_label(id, name);
    };
    auto clean_var_label = [](const VocalVariation& v) -> std::string {
        std::string nm = v.name.empty() ? v.id : v.name;
        if (nm.size() > 26) nm = nm.substr(0, 24) + "..";
        return nm;
    };

    // Single calm 40 px Mode Toolbar (everything secondary tucked inside Part v & Options v!)
    fill_rounded_rect_grad(dock.x, dock.y, dock.w, dock.h, 0.0f, {0.072f, 0.084f, 0.112f, 1.0f}, {0.060f, 0.070f, 0.095f, 1.0f});
    draw_line(dock.x, dock.y + dock.h - 0.5f, dock.x + dock.w, dock.y + dock.h - 0.5f, COL_BORDER);

    const float tby = dock.y + 6.0f;
    const float tbh = 28.0f;
    const bool can_tb = !modal_overlay_open() && !sg_edit_lyric_active_;
    const bool compact_sg = (dock.w < 1180.0f);
    const bool ultra_compact_sg = (dock.w < 1010.0f);
    float lx = dock.x + 12.0f;

    // 1. Guide ON/OFF pill + Guide Vol slider
    const bool guide_pitch_on = vg.is_hear_lead_enabled();
    {
        RectF gp_r{lx, tby, ultra_compact_sg ? 58.0f : (compact_sg ? 62.0f : 74.0f), tbh};
        bool hov = can_tb && gp_r.contains(mouse_x_, mouse_y_);
        float ht = animate_scalar("h:sg_gp", hov ? 1.0f : 0.0f, 20.0f);
        float at = animate_scalar("a:sg_gp", guide_pitch_on ? 1.0f : 0.0f, 18.0f);
        Color4 bg_top = lerp_col(lerp_col(COL_CARD, COL_CARD_HI, ht), {0.05f, 0.28f, 0.24f, 1.0f}, at);
        Color4 bd = lerp_col(lerp_col(COL_BORDER, COL_BORDER_HI, ht), COL_EMERALD, at);
        fill_rounded_rect_grad(gp_r.x, gp_r.y, gp_r.w, gp_r.h, 7.0f, bg_top, lift_col(bg_top, -0.02f));
        stroke_rounded_rect(gp_r.x, gp_r.y, gp_r.w, gp_r.h, 7.0f, bd, guide_pitch_on ? 1.35f : 1.0f);
        fill_circle(gp_r.x + 11.0f, gp_r.y + gp_r.h * 0.5f, 3.2f,
                    guide_pitch_on ? COL_EMERALD : Color4{0.34f, 0.38f, 0.46f, 1.0f}, 12);
        draw_text("Guide", gp_r.x + 19.0f, gp_r.y + 6.5f,
                  guide_pitch_on ? COL_TEXT : lerp_col(COL_TEXT_DIM, COL_TEXT_SUB, ht), true, true);
        if (hov && mouse_just_pressed_) {
            const bool next_on = !guide_pitch_on;
            vg.set_hear_lead_enabled(next_on);
            if (audio_) audio_->set_hear_lead_enabled(next_on);
            sg_chart_dirty_ = true;
            set_status(next_on ? "Guide audio ON." : "Guide audio muted.");
        }
        register_tooltip("sg_gp_t", gp_r, "Sung Vocal Guide", "Toggle the follow-along sung guide track ON or OFF.");
        lx += gp_r.w + 5.0f;
    }

    {
        float g_db = audio_ ? audio_->guide_gain_db() : vg.guide_gain_db;
        RectF vol_r{lx, tby, ultra_compact_sg ? 78.0f : (compact_sg ? 88.0f : 104.0f), tbh};
        sg_guide_vol_rect_ = vol_r;
        bool vol_hov = can_tb && vol_r.contains(mouse_x_, mouse_y_);
        bool vol_act = (active_slider_id_ == "sg_guide_vol");
        fill_rounded_rect_grad(vol_r.x, vol_r.y, vol_r.w, vol_r.h, 7.0f,
                               (vol_hov || vol_act) ? COL_CARD_HI : COL_CARD, lift_col(COL_CARD, -0.02f));
        stroke_rounded_rect(vol_r.x, vol_r.y, vol_r.w, vol_r.h, 7.0f,
                            vol_act ? COL_EMERALD : (vol_hov ? COL_BORDER_HI : COL_BORDER), vol_act ? 1.3f : 1.0f);
        if (vol_hov && mouse_just_pressed_) {
            active_slider_id_ = "sg_guide_vol";
            vol_act = true;
        }
        const float tr_x = vol_r.x + 8.0f;
        const float tr_w = vol_r.w - 16.0f;
        const float tr_y = vol_r.y + 19.5f;
        if (vol_act && mouse_down_) {
            float u = std::clamp((mouse_x_ - tr_x) / std::max(1.0f, tr_w), 0.0f, 1.0f);
            float new_db = std::clamp(std::round((-24.0f + u * 36.0f) * 2.0f) * 0.5f, -24.0f, 12.0f);
            if (std::fabs(new_db - g_db) > 0.01f) {
                g_db = new_db;
                vg.guide_gain_db = g_db;
                if (audio_) audio_->set_guide_gain_db(g_db, false);
                sg_guide_vol_dirty_save_ = true;
                sg_chart_dirty_ = true;
            }
        }
        float norm = std::clamp((g_db + 24.0f) / 36.0f, 0.0f, 1.0f);
        fill_rounded_rect(tr_x, tr_y, tr_w, 4.0f, 2.0f, {0.13f, 0.16f, 0.22f, 1.0f});
        Color4 bar_c = !guide_pitch_on ? COL_SLATE : ((g_db > 6.0f) ? COL_AMBER : COL_EMERALD);
        fill_rounded_rect(tr_x, tr_y, std::max(2.0f, tr_w * norm), 4.0f, 2.0f, bar_c);
        float thumb_x = tr_x + tr_w * norm;
        fill_circle(thumb_x, tr_y + 2.0f, vol_act ? 5.2f : 4.2f, guide_pitch_on ? COL_TEXT : COL_TEXT_SUB, 12);
        fill_circle(thumb_x, tr_y + 2.0f, vol_act ? 2.4f : 2.0f, bar_c, 10);
        draw_text("Vol", vol_r.x + 8.0f, vol_r.y + 2.5f, guide_pitch_on ? COL_TEXT_SUB : COL_TEXT_DIM, true, true);
        char vb[20];
        int g_db_i = static_cast<int>(std::llround(g_db));
        if (g_db_i == 0) std::snprintf(vb, sizeof(vb), "0 dB");
        else std::snprintf(vb, sizeof(vb), "%+d dB", g_db_i);
        float vw = measure_text_w(vb, true, true);
        draw_text(vb, vol_r.x + vol_r.w - vw - 8.0f, vol_r.y + 2.5f, bar_c, true, true);
        lx += vol_r.w + 6.0f;
    }

    draw_line(lx, tby + 4.0f, lx, tby + tbh - 4.0f, {0.26f, 0.30f, 0.38f, 0.55f}, 1.0f);
    lx += 7.0f;

    // 2. Piano-Roll Tools: Grab [V] · Slice [C] · Range [T]
    const float sg_t_bw = ultra_compact_sg ? 51.0f : (compact_sg ? 54.0f : 68.0f);
    const float sg_tool_w = sg_t_bw * 3.0f + 10.0f;
    fill_rounded_rect(lx, tby, sg_tool_w, tbh, 6.0f, {0.045f, 0.055f, 0.076f, 1.0f});
    stroke_rounded_rect(lx, tby, sg_tool_w, tbh, 6.0f, COL_BORDER, 1.0f);
    {
        const char* T_LABELS[3] = {compact_sg ? "Grab" : "Grab V", compact_sg ? "Slice" : "Slice C", compact_sg ? "Range" : "Range T"};
        const PianoRollTool T_KINDS[3] = {PianoRollTool::Grabber, PianoRollTool::Slicer, PianoRollTool::TimeRange};
        const Color4 T_COLS[3] = {COL_CYAN, COL_AMBER, COL_VIOLET};
        const char* T_TIPS[3] = {
            "Move pitch/timing, resize edges, marquee select, double-click lyric.",
            "Click-and-drag any word/note to chop into melisma & bend pitch live.",
            "Drag a time span to select notes; press S to slice both boundaries."
        };
        for (int ti = 0; ti < 3; ++ti) {
            RectF tr{lx + 2.0f + ti * (sg_t_bw + 2.0f), tby + 2.0f, sg_t_bw, tbh - 4.0f};
            if (draw_button("sg_tool_" + std::to_string(ti), tr, T_LABELS[ti], editor_tool_ == T_KINDS[ti], T_COLS[ti], true, can_tb)) {
                editor_tool_ = T_KINDS[ti];
                set_status(std::string("Tool -> ") + T_LABELS[ti]);
            }
            register_tooltip("sg_tool_t" + std::to_string(ti), tr, T_LABELS[ti], T_TIPS[ti]);
        }
    }
    lx += sg_tool_w + 6.0f;
    draw_line(lx, tby + 4.0f, lx, tby + tbh - 4.0f, {0.26f, 0.30f, 0.38f, 0.55f}, 1.0f);
    lx += 7.0f;

    // Reserve exact width of right-side cluster BEFORE laying out Glide/Drift so zero collision is mathematically guaranteed!
    const bool show_resing = sg_resynth_busy_.load(std::memory_order_acquire);
    const float est_opt_w = ultra_compact_sg ? 56.0f : (compact_sg ? 72.0f : 88.0f);
    const float est_sync_w = ultra_compact_sg ? 50.0f : (compact_sg ? 64.0f : 86.0f);
    std::string est_part_lbl = "Lead";
    if (active_layer) est_part_lbl = short_layer_label(active_layer->id, active_layer->name);
    const float max_part_w = compact_sg ? 112.0f : 160.0f;
    const float est_part_w = std::clamp(measure_text_w(est_part_lbl, true, true) + 34.0f, 66.0f, max_part_w);
    const char* hg_lbl = ultra_compact_sg ? "Hum->G" : (compact_sg ? "Hum -> G" : "Hum -> Guide");
    const float est_hg_w = std::max(ultra_compact_sg ? 60.0f : 74.0f, measure_text_w(hg_lbl, true, true) + 16.0f);
    const float est_res_w = show_resing ? (measure_text_w("Resinging...", true, true) + 28.0f) : 0.0f;
    const float reserved_right = est_opt_w + 6.0f + est_sync_w + 6.0f + est_part_w + 6.0f + est_hg_w + 6.0f + est_res_w + 18.0f;
    const float max_left_x = dock.x + dock.w - reserved_right;

    // 3. Portamento Glide & Pitch Drift sliders (dynamically sized to stay strictly left of right cluster!)
    {
        auto read_sg_avg = [&](auto getter, float fallback) -> float {
            if (!active_layer) return fallback;
            double sum = 0.0;
            int cnt = 0;
            if (!sg_selected_notes_.empty()) {
                for (const auto& r : sg_selected_notes_) {
                    if (r.phrase_idx >= 0 && r.phrase_idx < static_cast<int>(active_layer->phrases.size())) {
                        const auto& ph = active_layer->phrases[static_cast<size_t>(r.phrase_idx)];
                        if (r.syl_idx >= 0 && r.syl_idx < static_cast<int>(ph.syllables.size())) {
                            sum += getter(ph.syllables[static_cast<size_t>(r.syl_idx)]);
                            ++cnt;
                        }
                    }
                }
            } else {
                for (const auto& ph : active_layer->phrases) {
                    for (const auto& sy : ph.syllables) {
                        sum += getter(sy);
                        ++cnt;
                    }
                }
            }
            return (cnt > 0) ? static_cast<float>(sum / cnt) : fallback;
        };
        auto write_sg_all_or_sel = [&](auto setter) {
            if (!active_layer) return;
            if (!sg_selected_notes_.empty()) {
                for (const auto& r : sg_selected_notes_) {
                    if (r.phrase_idx >= 0 && r.phrase_idx < static_cast<int>(active_layer->phrases.size())) {
                        auto& ph = active_layer->phrases[static_cast<size_t>(r.phrase_idx)];
                        if (r.syl_idx >= 0 && r.syl_idx < static_cast<int>(ph.syllables.size())) {
                            setter(ph.syllables[static_cast<size_t>(r.syl_idx)]);
                        }
                    }
                }
            } else {
                for (auto& ph : active_layer->phrases) {
                    for (auto& sy : ph.syllables) setter(sy);
                }
            }
        };

        const float avail_sl = std::max(108.0f, max_left_x - lx - 10.0f);
        const float sl_w = std::clamp((avail_sl - 6.0f) * 0.5f, 52.0f, (dock.w < 1380.0f) ? 106.0f : 138.0f);
        float cur_glide = read_sg_avg([](const VocalSyllable& s) { return s.glide_ms; }, 75.0f);
        RectF gl_r{lx, tby, sl_w, tbh};
        if (draw_slider("sg_glide", gl_r, "Glide", cur_glide, 0.0f, 240.0f, (sl_w < 84.0f) ? "%.0f" : "%.0f ms", COL_CYAN, can_tb)) {
            write_sg_all_or_sel([&](VocalSyllable& s) { s.glide_ms = cur_glide; });
            sg_glide_drift_dirty_ = true;
        }
        register_tooltip("sg_glide_t", gl_r, "Portamento / Pitch Glide",
                         "Speed of pitch slide between sliced/next notes (0 ms crisp step, 180 ms smooth bend).");
        lx += sl_w + 6.0f;

        float cur_drift = read_sg_avg([](const VocalSyllable& s) { return s.drift_pct; }, 100.0f);
        RectF dr_r{lx, tby, sl_w, tbh};
        if (draw_slider("sg_drift", dr_r, "Drift", cur_drift, 0.0f, 180.0f, (sl_w < 78.0f) ? "%.0f" : "%.0f%%", COL_VIOLET, can_tb)) {
            write_sg_all_or_sel([&](VocalSyllable& s) { s.drift_pct = cur_drift; });
            sg_glide_drift_dirty_ = true;
        }
        register_tooltip("sg_drift_t", dr_r, "Pitch Drift & Scoop",
                         "Scales organic laryngeal micro-wander, onset scoop, and vibrato (0% flat).");
        lx += sl_w + 8.0f;

        if (!sg_selected_notes_.empty() && lx + 42.0f <= max_left_x) {
            std::string sc_lbl = std::to_string(sg_selected_notes_.size()) + " sel";
            draw_text(sc_lbl, lx, tby + 6.5f, COL_CYAN, true, true);
        }
    }

    // 4. Right-aligned minimal cluster: Part v | BW Sync | Options v (+ pulsing Resinging badge)
    float rx_tb = dock.x + dock.w - 12.0f;

    // 4a. Options v (keeps ID "sel_sg_setup" for deadlock-free output device refresh!)
    {
        bool armed = audio_ && audio_->capture_armed();
        bool rec_now = audio_ && audio_->is_recording_take();
        CalibrationState cstate = audio_ ? audio_->calibration_state() : CalibrationState::Idle;
        std::string cal_sub = (cstate == CalibrationState::Running) ? "Running..." : "3-click test";
        if (cstate != CalibrationState::Running && audio_ && audio_->input_latency_samples() > 0) {
            char cb[24];
            std::snprintf(cb, sizeof(cb), "%.1f ms", audio_->last_calibration_ms());
            cal_sub = cb;
        }
        const bool bed_has_audio = (!session_->backing_l.empty() || !session_->backing_audio.empty());
        const bool has_sung_vocal = (active_layer && !active_layer->guide_vocal_audio.empty());
        std::string snd_lbl = (vg.guide_synth_timbre == GuideSynthTimbre::SungVocal) ? "Sung Vocal"
                            : (vg.guide_synth_timbre == GuideSynthTimbre::SoftBell ? "Soft Bell"
                            : (vg.guide_synth_timbre == GuideSynthTimbre::FormantWarm ? "Formant Warm" : "Warm Hybrid"));
        std::string duck_lbl = (vg.guide_synth_mode == GuideSynthMode::AlwaysOn) ? "Always On"
                             : (vg.guide_synth_mode == GuideSynthMode::AutoDuck ? "Auto-Duck" : "Off");
        std::string snap_lbl = snap_beats_label(vg.piano_roll_snap_beats);
        char zoom_lbl[24];
        std::snprintf(zoom_lbl, sizeof(zoom_lbl), "%.0f Bars", std::round(sg_zoom_bars_));
        float cur_spd = audio_ ? audio_->practice_speed() : session_->practice_speed;
        std::string spd_lbl = (cur_spd < 0.80f) ? "0.75x" : (cur_spd < 0.92f ? "0.85x" : "1.0x");
        bool click_on = audio_ && audio_->pre_roll_click_enabled();

        enum class OptKind { Duck, Sound, Bed, Snap, Zoom, Speed, Click, CueBall, Audits, A2mSelHum, A2mFile, A2mLyrics, A2mHum, Blank, Capture, Calib, Output };
        struct OptEntry { OptKind kind; std::string param; };
        std::vector<SelectOption> opt_items;
        std::vector<OptEntry> opt_entries;
        auto push_opt = [&](OptKind k, const std::string& l, const std::string& s, const std::string& p = "") {
            opt_items.push_back({l, s});
            opt_entries.push_back({k, p});
        };

        push_opt(OptKind::Duck, "Guide Ducking", duck_lbl);
        push_opt(OptKind::Sound, "Guide Sound", snd_lbl);
        push_opt(OptKind::Bed, "Backing Bed", bed_has_audio ? (session_->backing_muted ? "Muted" : "On") : "Load WAV...");
        push_opt(OptKind::Snap, "Grid Snap", snap_lbl);
        push_opt(OptKind::Zoom, "Phrase Zoom", zoom_lbl);
        push_opt(OptKind::Speed, "Practice Speed", spd_lbl);
        push_opt(OptKind::Click, "Pre-Roll Click", click_on ? "On" : "Off");
        push_opt(OptKind::CueBall, "Lyric Cue Ball", vg.show_lyric_bounce ? "On" : "Off");
        push_opt(OptKind::Audits, "Take Audit Hints", sg_show_audit_hints_ ? "Shown" : "Hidden");
        push_opt(OptKind::A2mSelHum, "Guide from Selected Take", "Hum melody");
        push_opt(OptKind::A2mFile, "Guide from Audio File...", "Pick WAV");
        push_opt(OptKind::A2mHum, "Pull Track -> Guide (Hum)", "Active track");
        push_opt(OptKind::A2mLyrics, "Pull Track -> Guide", "Keep lyrics");
        push_opt(OptKind::Blank, "Clear to Blank Canvas", "Empty Lead");
        push_opt(OptKind::Capture, "Rec Mode",
                 rec_now ? "Recording"
                         : (session_->capture_mode == CaptureMode::LoopComp ? "Loop Comp"
                         : (session_->capture_mode == CaptureMode::ManualArm || armed ? "Armed" : "Off")));
        push_opt(OptKind::Calib, "Mic Latency Calibration", cal_sub);

        std::string act_dev = audio_ ? audio_->active_playback_device() : "Default";
        int active_out_idx = -1;
        auto push_out = [&](const std::string& raw, const std::string& disp, const std::string& sub) {
            bool is_cur = (act_dev == raw);
            if (is_cur) active_out_idx = static_cast<int>(opt_items.size());
            push_opt(OptKind::Output, "Output: " + disp, is_cur ? "Active" : sub, raw);
        };
        push_out("Default", "Default", "System");
        for (const auto& d : cached_output_devices_) {
            if (d == "Default") continue;
            std::string sd = (d.find("UMC404HD") != std::string::npos || d.find("U192k") != std::string::npos) ? "UMC404HD"
                           : (d.size() > 20 ? d.substr(0, 19) + ".." : d);
            push_out(d, sd, "Audio");
        }

        RectF opt_r{rx_tb - est_opt_w, tby, est_opt_w, tbh};
        rx_tb = opt_r.x - 6.0f;
        draw_select("sel_sg_setup", opt_r, rec_now ? "Rec" : (ultra_compact_sg ? "Opts" : "Options"), opt_items, active_out_idx,
                    [this, opt_entries, has_sung_vocal](int idx) {
                        if (idx < 0 || idx >= static_cast<int>(opt_entries.size())) return;
                        const auto& e = opt_entries[static_cast<size_t>(idx)];
                        auto& g = session_->vocal_guide;
                        switch (e.kind) {
                            case OptKind::Duck: {
                                GuideSynthMode next = (g.guide_synth_mode == GuideSynthMode::AutoDuck) ? GuideSynthMode::AlwaysOn : GuideSynthMode::AutoDuck;
                                g.set_guide_synth_mode(next);
                                if (audio_) audio_->set_guide_synth_mode(next);
                                sg_chart_dirty_ = true;
                                break;
                            }
                            case OptKind::Sound: {
                                std::vector<GuideSynthTimbre> cyc;
                                if (has_sung_vocal) cyc.push_back(GuideSynthTimbre::SungVocal);
                                cyc.push_back(GuideSynthTimbre::WarmHybrid);
                                cyc.push_back(GuideSynthTimbre::FormantWarm);
                                cyc.push_back(GuideSynthTimbre::SoftBell);
                                size_t pos = 0;
                                for (size_t i = 0; i < cyc.size(); ++i) if (cyc[i] == g.guide_synth_timbre) pos = i;
                                g.guide_synth_timbre = cyc[(pos + 1) % cyc.size()];
                                ++session_->guide_revision;
                                if (audio_) audio_->request_guide_voice_reset();
                                sg_chart_dirty_ = true;
                                break;
                            }
                            case OptKind::Bed:
                                if (!session_->backing_l.empty() || !session_->backing_audio.empty()) {
                                    session_->backing_muted = !session_->backing_muted;
                                    sg_chart_dirty_ = true;
                                } else {
                                    pending_action_ = "open_backing_dialog";
                                }
                                break;
                            case OptKind::Snap: {
                                float cur = g.piano_roll_snap_beats;
                                float nv = (cur < -0.01f) ? 1.0f
                                         : (cur >= 0.75f ? 0.5f
                                         : (cur >= 0.35f ? 0.25f
                                         : (cur >= 0.18f ? 0.125f
                                         : (cur >= 0.09f ? 0.0625f
                                         : (cur >= 0.03f ? 0.0f : -1.0f)))));
                                g.piano_roll_snap_beats = nv;
                                sg_chart_dirty_.store(true, std::memory_order_release);
                                break;
                            }
                            case OptKind::Zoom: {
                                float nz = (sg_zoom_bars_ < 3.0f) ? 4.0f : (sg_zoom_bars_ < 5.0f ? 6.0f : (sg_zoom_bars_ < 7.0f ? 8.0f : 2.0f));
                                sg_zoom_bars_ = nz;
                                g.zoom_bars = nz;
                                if (audio_) audio_->set_sing_zoom_bars(nz, false);
                                sg_prefs_dirty_save_ = true;
                                sg_chart_dirty_ = true;
                                break;
                            }
                            case OptKind::Speed: {
                                float cs = audio_ ? audio_->practice_speed() : session_->practice_speed;
                                float ns = (cs > 0.92f) ? 0.85f : (cs > 0.80f ? 0.75f : 1.0f);
                                session_->practice_speed = ns;
                                if (audio_) audio_->set_practice_speed(ns);
                                break;
                            }
                            case OptKind::Click:
                                if (audio_) audio_->set_pre_roll_click_enabled(!audio_->pre_roll_click_enabled());
                                break;
                            case OptKind::CueBall: {
                                bool nb = !g.show_lyric_bounce;
                                g.show_lyric_bounce = nb;
                                if (audio_) audio_->set_show_lyric_bounce(nb, false);
                                sg_prefs_dirty_save_ = true;
                                sg_chart_dirty_ = true;
                                break;
                            }
                            case OptKind::Audits:
                                sg_show_audit_hints_ = !sg_show_audit_hints_;
                                break;
                            case OptKind::A2mSelHum:
                                pending_action_ = "a2m_current_take_hum";
                                break;
                            case OptKind::A2mFile:
                                pending_action_ = "open_guide_audio_dialog";
                                break;
                            case OptKind::A2mLyrics:
                                pending_action_ = "a2m_pull_keep_lyrics";
                                break;
                            case OptKind::A2mHum:
                                pending_action_ = "a2m_pull_hum";
                                break;
                            case OptKind::Blank:
                                pending_action_ = "a2m_restart_blank";
                                break;
                            case OptKind::Capture: {
                                CaptureMode next_m = (session_->capture_mode == CaptureMode::Off)
                                    ? CaptureMode::LoopComp
                                    : (session_->capture_mode == CaptureMode::LoopComp ? CaptureMode::ManualArm : CaptureMode::Off);
                                session_->capture_mode = next_m;
                                if (audio_) {
                                    audio_->set_capture_armed(next_m == CaptureMode::ManualArm);
                                    audio_->set_capture_mode(next_m);
                                }
                                set_status(std::string("Rec Mode -> ") +
                                           (next_m == CaptureMode::LoopComp ? "Loop Comp"
                                           : (next_m == CaptureMode::ManualArm ? "Armed" : "Off")));
                                break;
                            }
                            case OptKind::Calib:
                                if (audio_) audio_->start_latency_calibration();
                                break;
                            case OptKind::Output:
                                pending_output_device_ = e.param;
                                pending_action_ = "select_output_device";
                                break;
                        }
                    }, (armed || rec_now) ? COL_ROSE : COL_CYAN, 296.0f);
    }

    // 4b. DAW Sync toggle
    {
        RectF bws_r{rx_tb - est_sync_w, tby, est_sync_w, tbh};
        rx_tb = bws_r.x - 6.0f;
        if (draw_button("sg_bw_sync", bws_r, compact_sg ? "Sync" : "DAW Sync", auto_punch_bitwig_, COL_EMERALD, true, can_tb)) {
            auto_punch_bitwig_ = !auto_punch_bitwig_;
            set_status(auto_punch_bitwig_
                ? "DAW Sync ON — edited phrases punch in-place onto 'Vocal Guide (Align)' in your DAW."
                : "DAW Sync OFF — edits re-sing inside NOVA Align without touching DAW tracks.");
        }
        register_tooltip("sg_bw_sync_t", bws_r, "Live DAW Section Sync",
                         "Punches ONLY the edited phrase bar-section onto 'Vocal Guide (Align)' when stopped.");
    }

    // 4c. Compact Vocal Part / Draft switcher dropdown ("Lead v" — concise untruncated label!)
    {
        enum class PartKind { Layer, AddHarmLo, AddHarmHi, AddDouble, AddOohs, RemoveCur, Draft };
        struct PartEntry { PartKind kind; std::string id; };
        std::vector<SelectOption> p_opts;
        std::vector<PartEntry> p_entries;
        int cur_sel = 0;
        std::string cur_btn_lbl = "Lead";
        const std::string cur_lid = active_layer ? active_layer->id : "lead";
        if (const VocalVariation* v = vg.active_variation()) {
            for (const auto& ly : v->layers) {
                std::string menu_lb = clean_layer_label(ly.id, ly.name);
                std::string btn_lb = short_layer_label(ly.id, ly.name);
                bool is_cur = (ly.id == cur_lid);
                if (is_cur) { cur_sel = static_cast<int>(p_opts.size()); cur_btn_lbl = btn_lb; }
                p_opts.push_back({menu_lb, is_cur ? "Active" : "Vocal part"});
                p_entries.push_back({PartKind::Layer, ly.id});
            }
        } else {
            p_opts.push_back({"Lead", "Active"});
            p_entries.push_back({PartKind::Layer, "lead"});
        }
        p_opts.push_back({"+ Add Harmony (-3rd)", "Below Lead"});
        p_entries.push_back({PartKind::AddHarmLo, ""});
        p_opts.push_back({"+ Add Harmony (+3rd)", "Ceiling-safe"});
        p_entries.push_back({PartKind::AddHarmHi, ""});
        p_opts.push_back({"+ Add Double L/R", "Wide stereo"});
        p_entries.push_back({PartKind::AddDouble, ""});
        p_opts.push_back({"+ Add Oohs Pad", "Sustained"});
        p_entries.push_back({PartKind::AddOohs, ""});
        if (cur_lid != "lead") {
            p_opts.push_back({"Remove Current Part", cur_btn_lbl});
            p_entries.push_back({PartKind::RemoveCur, cur_lid});
        }
        if (vg.variations.size() > 1) {
            for (const auto& v : vg.variations) {
                bool is_cur = (v.id == vg.active_variation_id);
                std::string src = is_cur ? "Current" : (v.source.find("audio") != std::string::npos ? "From Audio" : "Switch");
                p_opts.push_back({"Draft: " + clean_var_label(v), src});
                p_entries.push_back({PartKind::Draft, v.id});
            }
        }
        float pw = std::clamp(measure_text_w(cur_btn_lbl, true, true) + 34.0f, 66.0f, max_part_w);
        RectF pt_r{rx_tb - pw, tby, pw, tbh};
        rx_tb = pt_r.x - 6.0f;
        draw_select("sel_sg_part", pt_r, cur_btn_lbl, p_opts, cur_sel,
                    [this, p_entries](int idx) {
                        if (idx < 0 || idx >= static_cast<int>(p_entries.size())) return;
                        const auto& e = p_entries[static_cast<size_t>(idx)];
                        switch (e.kind) {
                            case PartKind::Layer: pending_switch_layer_id_ = e.id; break;
                            case PartKind::AddHarmLo: pending_gen_layer_role_ = "harm_lo3"; pending_action_ = "gen_guide_layer"; break;
                            case PartKind::AddHarmHi: pending_gen_layer_role_ = "harm_hi3"; pending_action_ = "gen_guide_layer"; break;
                            case PartKind::AddDouble: pending_gen_layer_role_ = "double_lr"; pending_action_ = "gen_guide_layer"; break;
                            case PartKind::AddOohs: pending_gen_layer_role_ = "oohs"; pending_action_ = "gen_guide_layer"; break;
                            case PartKind::RemoveCur: pending_remove_layer_id_ = e.id; pending_action_ = "remove_guide_layer"; break;
                            case PartKind::Draft: pending_switch_var_id_ = e.id; break;
                        }
                    }, (cur_lid == "lead") ? COL_EMERALD : COL_VIOLET, 274.0f);
        std::string pt_tip = "Switch vocal part, add harmonies/doubles, or choose a Guide draft.";
        if (active_layer && !active_layer->name.empty() && active_layer->name != cur_btn_lbl) {
            pt_tip = "Active: " + active_layer->name + " — " + pt_tip;
        }
        register_tooltip("sg_part_t", pt_r, "Vocal Part (" + cur_btn_lbl + ")", pt_tip);
    }

    // 4c2. One-click Hum -> Guide transcription button
    {
        RectF hg_r{rx_tb - est_hg_w, tby, est_hg_w, tbh};
        rx_tb = hg_r.x - 6.0f;
        if (draw_button("sg_hum_to_guide", hg_r, hg_lbl, false, COL_CYAN, true, can_tb)) {
            pending_action_ = "sg_hum_to_guide";
        }
        register_tooltip("sg_hum_guide_t", hg_r, "Hum / Take -> Guide",
                         "Transcribe your latest hummed vocal take into editable melody notes.");
    }

    if (sg_resynth_busy_.load(std::memory_order_acquire)) {
        const char* rlbl = "Resinging...";
        float rw = measure_text_w(rlbl, true, true) + 22.0f;
        float rpx = rx_tb - rw;
        fill_rounded_rect(rpx, tby + 2.0f, rw, tbh - 4.0f, 5.0f, {0.06f, 0.22f, 0.26f, 0.96f});
        stroke_rounded_rect(rpx, tby + 2.0f, rw, tbh - 4.0f, 5.0f, COL_CYAN, 1.0f);
        fill_circle(rpx + 9.0f, tby + tbh * 0.5f, 3.0f, COL_CYAN, 10);
        draw_text(rlbl, rpx + 16.0f, tby + 5.5f, COL_CYAN, true, true);
        rx_tb = rpx - 8.0f;
    }

    // 4d. Clean 3-State Rec Mode selector in SingGuide dock: Rec: Off | Loop Comp | Armed
    {
        const float avail = rx_tb - lx - 10.0f;
        if (avail >= 164.0f) {
            const bool compact = (avail < 228.0f);
            const float seg_w_total = compact ? 154.0f : 196.0f;
            const float lbl_w = compact ? 0.0f : 26.0f;
            const float gx = std::max(lx + 6.0f, rx_tb - seg_w_total - lbl_w);
            if (!compact) {
                draw_text("Rec", gx, tby + 6.5f, COL_TEXT_DIM, true, true);
            }
            const float px = gx + lbl_w;
            fill_rounded_rect(px, tby + 1.0f, seg_w_total, tbh - 2.0f, 6.0f, {0.045f, 0.055f, 0.076f, 1.0f});
            stroke_rounded_rect(px, tby + 1.0f, seg_w_total, tbh - 2.0f, 6.0f, COL_BORDER, 1.0f);
            const CaptureMode cm_now = session_->capture_mode;
            struct SgRecOpt { CaptureMode mode; const char* lbl; float frac; Color4 col; const char* tip; };
            const SgRecOpt OPTS[3] = {
                {CaptureMode::Off,       "Off",                          0.26f, COL_SLATE,
                 "Off: DAW records alone without piling up Align takes."},
                {CaptureMode::LoopComp,  compact ? "Loop" : "Loop Comp", 0.42f, COL_EMERALD,
                 "Loop Comp: auto-captures each DAW loop pass as a comp take."},
                {CaptureMode::ManualArm, compact ? "Arm"  : "Armed",     0.32f, COL_ROSE,
                 "Armed: transfers live track audio whenever DAW plays or records."},
            };
            float ox = px + 2.0f;
            float inner_w = seg_w_total - 4.0f;
            for (int ri = 0; ri < 3; ++ri) {
                float rw = (ri == 2) ? (px + seg_w_total - 2.0f - ox) : std::round(inner_w * OPTS[ri].frac);
                RectF rr{ox, tby + 3.0f, rw - (ri < 2 ? 2.0f : 0.0f), tbh - 6.0f};
                if (draw_button("sg_rec_" + std::to_string(ri), rr, OPTS[ri].lbl,
                                cm_now == OPTS[ri].mode, OPTS[ri].col, true, can_tb)) {
                    CaptureMode next_m = OPTS[ri].mode;
                    session_->capture_mode = next_m;
                    if (audio_) {
                        audio_->set_capture_armed(next_m == CaptureMode::ManualArm);
                        audio_->set_capture_mode(next_m);
                    }
                    set_status(std::string("Rec Mode -> ") + OPTS[ri].lbl);
                }
                register_tooltip("sg_rec_t" + std::to_string(ri), rr,
                                 std::string("Rec: ") + OPTS[ri].lbl, OPTS[ri].tip);
                ox += rw;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 1.5 Blur-Free STATIC Choir Phrase Teleprompter + Bouncing Conductor Ball
    // -----------------------------------------------------------------------
    {
        fill_rect(prompter.x, prompter.y, prompter.w, prompter.h, COL_BG);
        RectF card{prompter.x + 10.0f, prompter.y + 5.0f, prompter.w - 20.0f, prompter.h - 10.0f};
        fill_rounded_rect_grad(card.x, card.y, card.w, card.h, 10.0f,
                               {0.078f, 0.094f, 0.132f, 1.0f}, {0.056f, 0.068f, 0.098f, 1.0f});
        stroke_rounded_rect(card.x, card.y, card.w, card.h, 10.0f, {0.20f, 0.27f, 0.37f, 0.90f}, 1.2f);
        // Left emerald/cyan glowing choir accent bar
        fill_rounded_rect(card.x + 1.0f, card.y + 10.0f, 3.5f, card.h - 20.0f, 2.0f, COL_EMERALD);

        if (cur_phrase) {
            // Section + Bar badge (top-left of teleprompter card)
            std::string sec_upper = cur_phrase->section;
            for (char& ch : sec_upper) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
            if (sec_upper.empty()) sec_upper = "PHRASE";
            char sec_b[64];
            std::snprintf(sec_b, sizeof(sec_b), "%s · BAR %d", sec_upper.c_str(), cur_phrase->bar);
            float sec_w = std::max(108.0f, measure_text_w(sec_b, true, true) + 18.0f);
            fill_rounded_rect(card.x + 14.0f, card.y + 8.0f, sec_w, 20.0f, 5.0f, {0.04f, 0.22f, 0.28f, 0.96f});
            stroke_rounded_rect(card.x + 14.0f, card.y + 8.0f, sec_w, 20.0f, 5.0f, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.55f}, 1.0f);
            draw_text(sec_b, card.x + 23.0f, card.y + 10.5f, COL_CYAN, true, true);

            const bool cue_ball_on = vg.show_lyric_bounce;

            // Immediate Breath/Ready Lead-In badge right next to Section badge during inter-phrase rests (Cue Ball ON only)
            if (cue_ball_on && phrase_sel.in_breath_leadin) {
                char br_b[64];
                std::snprintf(br_b, sizeof(br_b), "BREATHE · IN %.1f BEATS", std::max(0.1, phrase_sel.beats_until_start));
                float br_x = card.x + 14.0f + sec_w + 8.0f;
                float br_w = std::max(146.0f, measure_text_w(br_b, true, true) + 22.0f);
                bool imminent = (phrase_sel.beats_until_start <= 1.0);
                Color4 bc = imminent ? COL_EMERALD : COL_AMBER;
                fill_rounded_rect(br_x, card.y + 8.0f, br_w, 20.0f, 5.0f,
                                  {bc.r * 0.16f, bc.g * 0.16f, bc.b * 0.16f, 0.96f});
                stroke_rounded_rect(br_x, card.y + 8.0f, br_w, 20.0f, 5.0f,
                                    {bc.r, bc.g, bc.b, 0.78f}, 1.2f);
                fill_circle(br_x + 9.0f, card.y + 18.0f, 3.0f, bc, 10);
                draw_text(br_b, br_x + 16.0f, card.y + 10.5f, bc, true, true);
            }

            // Unclipped Vocal Cue / Vowel Mod Hint pill (top-right, moved OFF colliding pitch pills!)
            std::string active_cue;
            for (const auto& sy : cur_phrase->syllables) {
                if (sy.vowel_mod_hint.empty()) continue;
                double s0 = sy.p_center_beat;
                double s1 = sy.p_center_beat + std::max(0.1, sy.duration_beats);
                if (now_beat >= s0 - 1.5 && now_beat <= s1 + 0.5) {
                    active_cue = sy.vowel_mod_hint;
                    break;
                }
            }
            if (active_cue.empty()) {
                for (const auto& sy : cur_phrase->syllables) {
                    if (!sy.vowel_mod_hint.empty()) { active_cue = sy.vowel_mod_hint; break; }
                }
            }
            if (!active_cue.empty()) {
                std::string cue_txt = "VOCAL CUE · " + active_cue;
                float cw = std::min(card.w * 0.44f, measure_text_w(cue_txt, true, true) + 20.0f);
                float cx = card.x + card.w - cw - 14.0f;
                fill_rounded_rect(cx, card.y + 8.0f, cw, 20.0f, 5.0f, {0.22f, 0.14f, 0.04f, 0.94f});
                stroke_rounded_rect(cx, card.y + 8.0f, cw, 20.0f, 5.0f, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.72f}, 1.0f);
                draw_text(truncate_to_width(cue_txt, cw - 14.0f, true, true), cx + 9.0f, card.y + 10.5f, COL_AMBER, true, true);
            } else {
                const char* hint_r = (editor_tool_ == PianoRollTool::Slicer)
                    ? "SLICE [C] · Click-drag any word to chop & bend pitch"
                    : ((editor_tool_ == PianoRollTool::TimeRange)
                        ? "RANGE [T] · Drag span, press S to slice edges"
                        : "DRAG NOTES TO EDIT · PRESS [C] TO SLICE · SPACE PLAY");
                Color4 hcol = (editor_tool_ == PianoRollTool::Slicer) ? COL_AMBER
                            : ((editor_tool_ == PianoRollTool::TimeRange) ? COL_VIOLET : COL_TEXT_DIM);
                float hw = measure_text_w(hint_r, true, true);
                draw_text(hint_r, card.x + card.w - hw - 16.0f, card.y + 10.5f, hcol, true, true);
            }

            // Assemble 100% intact unbroken real English words with exact syllable sub-spans!
            auto words = assemble_choir_phrase_words(*cur_phrase);
            TTF_Font* cur_font = font_choir_cur_ ? font_choir_cur_ : font_bold_;
            const char* cur_pfx = "CC28:";
            const float avail_w = card.w - 44.0f;

            auto measure_phrase_w = [&](TTF_Font* f, const char* pfx) -> float {
                float sp_w = measure_text_w_font(f, pfx, " ");
                float tot = 0.0f;
                for (size_t wi = 0; wi < words.size(); ++wi) {
                    if (wi > 0) tot += sp_w;
                    tot += measure_text_w_font(f, pfx, words[wi].display_word);
                }
                return tot;
            };

            float total_pw = words.empty() ? measure_text_w_font(cur_font, cur_pfx, cur_phrase->lyric_display)
                                           : measure_phrase_w(cur_font, cur_pfx);
            if (total_pw > avail_w && font_choir_med_) {
                cur_font = font_choir_med_;
                cur_pfx = "CC22:";
                total_pw = words.empty() ? measure_text_w_font(cur_font, cur_pfx, cur_phrase->lyric_display)
                                         : measure_phrase_w(cur_font, cur_pfx);
            }

            float phrase_x = card.x + std::max(22.0f, (card.w - total_pw) * 0.5f);
            float phrase_y = (cur_font == font_choir_med_) ? (card.y + 38.0f) : (card.y + 34.0f);
            float phrase_h = (cur_font == font_choir_med_) ? 28.0f : 35.0f;

            struct SylAnchor {
                int syl_idx = 0;
                float cx = 0.0f;
                float x0 = 0.0f;
                float x1 = 0.0f;
                double beat = 0.0;
                double dur = 0.5;
            };
            std::vector<SylAnchor> anchors;
            anchors.reserve(cur_phrase->syllables.size());

            if (!words.empty()) {
                float sp_w = measure_text_w_font(cur_font, cur_pfx, " ");
                float wx = phrase_x;
                if (!cue_ball_on) {
                    // Cue Ball OFF: crisp, uniform, high-contrast bright white static lyrics (ZERO bounce/dimming!)
                    for (size_t wi = 0; wi < words.size(); ++wi) {
                        const auto& w = words[wi];
                        float ww = measure_text_w_font(cur_font, cur_pfx, w.display_word);
                        draw_text_font(cur_font, cur_pfx, w.display_word, wx, phrase_y, {0.97f, 0.99f, 1.00f, 1.0f});
                        wx += ww + sp_w;
                    }
                } else {
                    for (size_t wi = 0; wi < words.size(); ++wi) {
                        const auto& w = words[wi];
                        float ww = measure_text_w_font(cur_font, cur_pfx, w.display_word);
                        for (size_t si = 0; si < w.syl_indices.size(); ++si) {
                            int g_idx = w.syl_indices[si];
                            const auto& sy = cur_phrase->syllables[static_cast<size_t>(g_idx)];
                            size_t off = w.char_ranges[si].first;
                            size_t len = w.char_ranges[si].second;
                            // Kerning-accurate X inside the intact word (ZERO mid-word gap!)
                            float sx0 = wx + (off > 0 ? measure_text_w_font(cur_font, cur_pfx, w.display_word.substr(0, off)) : 0.0f);
                            float sx1 = wx + measure_text_w_font(cur_font, cur_pfx, w.display_word.substr(0, off + len));
                            std::string seg = w.display_word.substr(off, len);

                            double s0 = sy.p_center_beat;
                            double s1 = sy.p_center_beat + std::max(0.10, sy.duration_beats);
                            bool active = (now_beat >= s0 && now_beat <= s1);
                            bool sung = (now_beat > s1);
                            bool ready_first = (phrase_sel.in_breath_leadin && wi == 0 && si == 0);

                            if (active) {
                                fill_rounded_rect(sx0 - 3.0f, phrase_y - 1.0f, std::max(10.0f, sx1 - sx0 + 6.0f), phrase_h,
                                                  7.0f, {0.10f, 0.88f, 0.76f, 0.18f});
                                stroke_rounded_rect(sx0 - 3.0f, phrase_y - 1.0f, std::max(10.0f, sx1 - sx0 + 6.0f), phrase_h,
                                                    7.0f, {0.16f, 0.96f, 0.84f, 0.42f}, 1.0f);
                            } else if (ready_first) {
                                fill_rounded_rect(sx0 - 3.0f, phrase_y - 1.0f, std::max(10.0f, sx1 - sx0 + 6.0f), phrase_h,
                                                  7.0f, {0.14f, 0.89f, 0.64f, 0.10f});
                                stroke_rounded_rect(sx0 - 3.0f, phrase_y - 1.0f, std::max(10.0f, sx1 - sx0 + 6.0f), phrase_h,
                                                    7.0f, {0.14f, 0.89f, 0.64f, 0.36f}, 1.0f);
                            }
                            Color4 tc = active ? Color4{0.18f, 0.99f, 0.86f, 1.0f}
                                               : (sung ? Color4{0.46f, 0.56f, 0.68f, 0.86f}
                                                       : Color4{0.96f, 0.98f, 1.00f, 1.0f});
                            draw_text_font(cur_font, cur_pfx, seg, sx0, phrase_y, tc);

                            anchors.push_back({g_idx, (sx0 + sx1) * 0.5f, sx0, sx1, s0, std::max(0.10, sy.duration_beats)});
                        }
                        wx += ww + sp_w;
                    }
                }
            } else {
                draw_text_font(cur_font, cur_pfx, cur_phrase->lyric_display, phrase_x, phrase_y, {0.97f, 0.99f, 1.00f, 1.0f});
            }

            // Smooth 60fps Parabolic Bouncing Conductor Ball (hidden completely when Cue Ball is OFF!)
            if (cue_ball_on && !anchors.empty()) {
                if (audio_ && audio_->is_actively_playing()) {
                    any_anim_active_ = true;
                }
                const float ball_base_y = phrase_y - 6.0f;
                float bx = anchors.front().cx;
                float by = ball_base_y;
                float pulse_scale = 1.0f;

                if (now_beat < anchors.front().beat) {
                    // Smooth breath lead-in arc arriving dead-on syllable 1 the exact millisecond phrase starts!
                    double arc_win = std::clamp(phrase_sel.leadin_window_beats > 0.05 ? phrase_sel.leadin_window_beats : 2.0,
                                                0.5, 4.0);
                    double lead = anchors.front().beat - now_beat;
                    float u = static_cast<float>(std::clamp(1.0 - lead / arc_win, 0.0, 1.0));
                    bx = anchors.front().cx - (1.0f - u) * 46.0f;
                    by = ball_base_y - 4.0f * u * (1.0f - u) * 16.0f;
                    pulse_scale = 0.85f + 0.30f * u;
                } else {
                    int idx_a = 0;
                    for (int ai = 0; ai < static_cast<int>(anchors.size()); ++ai) {
                        if (now_beat >= anchors[static_cast<size_t>(ai)].beat) idx_a = ai;
                        else break;
                    }
                    const auto& a = anchors[static_cast<size_t>(idx_a)];
                    if (idx_a + 1 < static_cast<int>(anchors.size())) {
                        const auto& b = anchors[static_cast<size_t>(idx_a + 1)];
                        double dt = std::max(0.05, b.beat - a.beat);
                        float u = static_cast<float>(std::clamp((now_beat - a.beat) / dt, 0.0, 1.0));
                        bx = a.cx + (b.cx - a.cx) * u;
                        float dx = std::fabs(b.cx - a.cx);
                        float arc_h = std::clamp(dx * 0.15f, 9.0f, 15.5f);
                        // Parabolic bounce: lands at y == ball_base_y dead-on at u==0 and u==1!
                        by = ball_base_y - 4.0f * u * (1.0f - u) * arc_h;
                        // Subtle crisp beat-hit flash right as it lands on syllable onset
                        float onset_prox = std::max(0.0f, 1.0f - std::min(u, 1.0f - u) * 7.0f);
                        pulse_scale = 1.0f + 0.25f * onset_prox;
                    } else {
                        // Final syllable sustain hold
                        double tail_u = std::clamp((now_beat - a.beat) / std::max(0.15, a.dur), 0.0, 1.0);
                        bx = a.cx;
                        by = ball_base_y - static_cast<float>(std::sin(tail_u * 3.14159265)) * 5.0f;
                        pulse_scale = 1.08f;
                    }
                }

                // Multi-ring soft glowing conductor ball
                fill_circle(bx, by, 13.5f * pulse_scale, {0.12f, 0.94f, 0.80f, 0.14f}, 20);
                fill_circle(bx, by, 8.8f * pulse_scale,  {0.16f, 0.96f, 0.84f, 0.34f}, 18);
                fill_circle(bx, by, 5.2f * pulse_scale,  {0.20f, 0.99f, 0.86f, 0.98f}, 16);
                fill_circle(bx, by, 2.4f,                {0.96f, 1.00f, 0.99f, 1.00f}, 12);
            }

            // Hairline separator + NEXT Upcoming Full Phrase Preview (18px readable!)
            draw_line(card.x + 14.0f, card.y + 70.0f, card.x + card.w - 14.0f, card.y + 70.0f,
                      {0.18f, 0.23f, 0.32f, 0.65f}, 1.0f);

            if (next_phrase) {
                std::string next_str;
                auto nwords = assemble_choir_phrase_words(*next_phrase);
                if (!nwords.empty()) {
                    for (size_t wi = 0; wi < nwords.size(); ++wi) {
                        if (wi > 0) next_str.push_back(' ');
                        next_str += nwords[wi].display_word;
                    }
                } else {
                    next_str = next_phrase->lyric_display;
                }
                if (!next_str.empty()) {
                    char nb[32];
                    std::snprintf(nb, sizeof(nb), "NEXT · BAR %d", next_phrase->bar);
                    float nb_w = std::max(86.0f, measure_text_w(nb, true, true) + 14.0f);
                    TTF_Font* nf = font_choir_next_ ? font_choir_next_ : font_reg_;
                    float nw = measure_text_w_font(nf, "CN18:", next_str);
                    float max_nw = card.w - nb_w - 46.0f;
                    if (nw > max_nw) {
                        next_str = truncate_to_width_font(nf, "CN18:", next_str, max_nw);
                        nw = measure_text_w_font(nf, "CN18:", next_str);
                    }
                    float row_tot = nb_w + 12.0f + nw;
                    float nx0 = card.x + std::max(16.0f, (card.w - row_tot) * 0.5f);
                    fill_rounded_rect(nx0, card.y + 76.0f, nb_w, 20.0f, 5.0f, {0.11f, 0.14f, 0.20f, 0.95f});
                    stroke_rounded_rect(nx0, card.y + 76.0f, nb_w, 20.0f, 5.0f, {0.26f, 0.32f, 0.44f, 0.75f}, 1.0f);
                    draw_text(nb, nx0 + 7.0f, card.y + 78.5f, COL_TEXT_SUB, true, true);
                    draw_text_font(nf, "CN18:", next_str, nx0 + nb_w + 12.0f, card.y + 73.5f,
                                   {0.78f, 0.84f, 0.92f, 0.96f});
                }
            } else {
                const char* end_lbl = "END OF CHART · HOLD FINAL NOTE CLEANLY";
                float ew = measure_text_w(end_lbl, true, true);
                draw_text(end_lbl, card.x + (card.w - ew) * 0.5f, card.y + 78.0f, COL_TEXT_DIM, true, true);
            }
        } else {
            TTF_Font* nf = font_choir_next_ ? font_choir_next_ : font_reg_;
            const char* hint_long = "Hum a melody, click Guide from Audio File, or double-click the grid below to sketch notes — hit SPACE to play!";
            float hw_long = measure_text_w_font(nf, "CN18:", hint_long);
            if (hw_long <= card.w - 36.0f) {
                draw_text_font(nf, "CN18:", hint_long, card.x + (card.w - hw_long) * 0.5f, card.y + 39.0f, COL_TEXT_DIM);
            } else {
                const char* h1 = "Hum a melody, click Guide from Audio File, or double-click the grid below.";
                const char* h2 = "Hit SPACE to play and follow the guide!";
                std::string s1 = truncate_to_width_font(nf, "CN18:", h1, card.w - 36.0f);
                std::string s2 = truncate_to_width_font(nf, "CN18:", h2, card.w - 36.0f);
                draw_text_font(nf, "CN18:", s1, card.x + (card.w - measure_text_w_font(nf, "CN18:", s1)) * 0.5f, card.y + 26.0f, COL_TEXT_DIM);
                draw_text_font(nf, "CN18:", s2, card.x + (card.w - measure_text_w_font(nf, "CN18:", s2)) * 0.5f, card.y + 52.0f, COL_TEXT_DIM);
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. 120 Hz Wide-Phrase Pitch Highway + 24px Clickable Time Header Ruler + 36px Properties Strip
    // -----------------------------------------------------------------------
    const float sg_ruler_h = 24.0f;
    const float prop_strip_h = (!sg_selected_notes_.empty() && active_layer) ? 36.0f : 0.0f;
    const float axis_w = 56.0f;
    RectF sg_corner{highway.x, highway.y, axis_w, sg_ruler_h};
    RectF sg_ruler{highway.x + axis_w, highway.y, highway.w - axis_w, sg_ruler_h};
    sg_ruler_rect_ = sg_ruler;
    const float grid_h_eff = std::max(80.0f, highway.h - sg_ruler_h - prop_strip_h);
    RectF axis_r{highway.x, highway.y + sg_ruler_h, axis_w, grid_h_eff};
    RectF grid{highway.x + axis_w, highway.y + sg_ruler_h, highway.w - axis_w, grid_h_eff};
    RectF prop_strip{highway.x, highway.y + highway.h - prop_strip_h, highway.w, prop_strip_h};
    sg_highway_rect_ = grid;

    const double win_beats = static_cast<double>(std::clamp(sg_zoom_bars_, 0.5f, 12.0f)) * 4.0;
    if (sg_manual_pan_ && audio_ && audio_->is_actively_playing() && !panning_canvas_) {
        if (now_beat < sg_manual_beat_left_ || now_beat > sg_manual_beat_left_ + win_beats * 0.88) {
            sg_manual_pan_ = false;
        }
    }
    const double beat_left = sg_manual_pan_
        ? std::max(-2.0, sg_manual_beat_left_)
        : (now_beat - win_beats * 0.20); // Playhead anchored at 20% left -> 3.2+ full bars ahead!
    sg_last_computed_beat_left_ = beat_left;
    const double beat_right = beat_left + win_beats;
    auto beat_to_x = [&](double b) -> float {
        return grid.x + static_cast<float>((b - beat_left) / win_beats) * grid.w;
    };
    const float playhead_x = beat_to_x(now_beat);
    const bool playhead_visible = (playhead_x >= grid.x && playhead_x <= grid.x + grid.w);

    float target_lo = 50.0f, target_hi = 68.0f;
    if (active_layer) {
        float mn = 127.0f, mx = 0.0f;
        for (const auto& ph : active_layer->phrases) {
            for (const auto& sy : ph.syllables) {
                if (sy.midi_pitch > 24.0f && sy.p_center_beat + sy.duration_beats >= beat_left - 4.0 &&
                    sy.p_center_beat <= beat_right + 4.0) {
                    mn = std::min(mn, sy.midi_pitch);
                    mx = std::max(mx, sy.midi_pitch);
                }
            }
        }
        if (mx >= mn) {
            target_lo = std::clamp(mn - 4.0f, 36.0f, 60.0f);
            target_hi = std::clamp(std::max(mx + 3.5f, static_cast<float>(session_->vocal_profile.hard_ceiling_midi) + 1.5f),
                                   target_lo + 14.0f, 84.0f);
        }
    }
    if (sg_drag_mode_ == 0 && !panning_canvas_ && std::fabs(sg_pitch_pan_st_) < 0.01f) {
        sing_min_midi_ += (target_lo - sing_min_midi_) * 0.08f;
        sing_max_midi_ += (target_hi - sing_max_midi_) * 0.08f;
    }
    const float lo_pan_clamp = 28.0f - sing_min_midi_;
    const float hi_pan_clamp = 88.0f - sing_max_midi_;
    sg_pitch_pan_st_ = (lo_pan_clamp <= hi_pan_clamp)
        ? std::clamp(sg_pitch_pan_st_, lo_pan_clamp, hi_pan_clamp) : 0.0f;
    const float eff_min_midi = sing_min_midi_ + sg_pitch_pan_st_;
    const float eff_max_midi = sing_max_midi_ + sg_pitch_pan_st_;

    auto sg_midi_to_y = [&](float m) -> float {
        float u = (m - eff_min_midi) / std::max(1.0f, eff_max_midi - eff_min_midi);
        return grid.y + grid.h * (1.0f - u);
    };
    auto sg_y_to_midi = [&](float y) -> float {
        float u = 1.0f - (y - grid.y) / std::max(1.0f, grid.h);
        return eff_min_midi + u * (eff_max_midi - eff_min_midi);
    };
    auto x_to_beat = [&](float x) -> double {
        return beat_left + (static_cast<double>(x - grid.x) / std::max(1.0, static_cast<double>(grid.w))) * win_beats;
    };

    // Draw crisp 24 px Time Header Ruler at top of highway (click/scrub/double-click syncs Bitwig!)
    {
        fill_rect(sg_corner.x, sg_corner.y, sg_corner.w, sg_corner.h, {0.070f, 0.082f, 0.108f, 1.0f});
        draw_line(sg_corner.x, sg_corner.y + sg_corner.h - 0.5f, sg_corner.x + sg_corner.w, sg_corner.y + sg_corner.h - 0.5f, COL_BORDER);
        draw_line(sg_corner.x + sg_corner.w - 0.5f, sg_corner.y, sg_corner.x + sg_corner.w - 0.5f, sg_corner.y + sg_corner.h, COL_BORDER);
        draw_text("BAR", sg_corner.x + 15.0f, sg_corner.y + 5.5f, COL_TEXT_DIM, true, true);

        fill_rect(sg_ruler.x, sg_ruler.y, sg_ruler.w, sg_ruler.h, {0.078f, 0.092f, 0.122f, 1.0f});
        draw_line(sg_ruler.x, sg_ruler.y + sg_ruler.h - 0.5f, sg_ruler.x + sg_ruler.w, sg_ruler.y + sg_ruler.h - 0.5f, COL_BORDER);

        push_clip(sg_ruler.x, sg_ruler.y, sg_ruler.w, sg_ruler.h);
        int rf_b = static_cast<int>(std::floor(beat_left));
        int rl_b = static_cast<int>(std::ceil(beat_right));
        float px_per_b = sg_ruler.w / static_cast<float>(std::max(0.25, win_beats));
        int bar_lbl_step = (px_per_b * 4.0f < 48.0f) ? 8 : 4;
        for (int b = rf_b; b <= rl_b; ++b) {
            float bx = beat_to_x(static_cast<double>(b));
            bool is_bar = ((b % 4) == 0);
            draw_line(bx, is_bar ? sg_ruler.y + 2.0f : sg_ruler.y + 15.0f, bx, sg_ruler.y + sg_ruler.h,
                      is_bar ? Color4{0.34f, 0.41f, 0.54f, 0.95f} : Color4{0.20f, 0.24f, 0.32f, 0.75f},
                      is_bar ? 1.3f : 1.0f);
            if (is_bar && b >= 0 && (b % bar_lbl_step == 0)) {
                int bar_num = (b / 4) + 1;
                char bb[16];
                std::snprintf(bb, sizeof(bb), "Bar %d", bar_num);
                float btw = measure_text_w(bb, true, true);
                float tx = bx + 5.0f;
                if (tx < sg_ruler.x + 4.0f) tx = sg_ruler.x + 4.0f;
                if (tx + btw <= sg_ruler.x + sg_ruler.w - 4.0f) {
                    draw_text(bb, tx, sg_ruler.y + 2.0f, COL_TEXT, true, true);
                    for (const auto& cb : session_->chords_by_bar) {
                        if (cb.first == bar_num && !cb.second.empty()) {
                            float cw = measure_text_w(cb.second, true, true) + 9.0f;
                            float cx = tx + btw + 7.0f;
                            if (cx + cw < sg_ruler.x + sg_ruler.w - 6.0f) {
                                fill_rounded_rect(cx, sg_ruler.y + 2.0f, cw, 15.0f, 4.0f, {0.10f, 0.14f, 0.22f, 0.92f});
                                stroke_rounded_rect(cx, sg_ruler.y + 2.0f, cw, 15.0f, 4.0f, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.46f}, 1.0f);
                                draw_text(cb.second, cx + 4.5f, sg_ruler.y + 2.5f, COL_CYAN, true, true);
                            }
                            break;
                        }
                    }
                }
            }
        }
        if (audio_) {
            const double anchor_b = audio_->play_start_anchor_beat();
            if (anchor_b >= 0.0) {
                const float ax = beat_to_x(anchor_b);
                if (ax >= sg_ruler.x - 6.0f && ax <= sg_ruler.x + sg_ruler.w + 6.0f) {
                    if (!playhead_visible || std::fabs(ax - playhead_x) > 3.0f) {
                        draw_line(ax, sg_ruler.y + 15.0f, ax, sg_ruler.y + sg_ruler.h,
                                  {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.72f}, 1.2f);
                    }
                    glColor4f(COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.94f);
                    glBegin(GL_TRIANGLES);
                    glVertex2f(ax - 5.0f, sg_ruler.y + sg_ruler.h - 0.5f);
                    glVertex2f(ax + 5.0f, sg_ruler.y + sg_ruler.h - 0.5f);
                    glVertex2f(ax, sg_ruler.y + sg_ruler.h - 7.5f);
                    glEnd();
                }
            }
        }
        if (playhead_visible) {
            // Keep playhead cap tucked into bottom ruler strip so it never covers Bar N labels above!
            draw_line(playhead_x, sg_ruler.y + 16.0f, playhead_x, sg_ruler.y + sg_ruler.h, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.85f}, 1.6f);
            fill_rect(playhead_x - 4.0f, sg_ruler.y + sg_ruler.h - 6.0f, 8.0f, 6.0f, COL_CYAN);
        }
        pop_clip();

        if (!modal_overlay_open() && !suppress_mouse_until_release_ &&
            sg_ruler.contains(mouse_x_, mouse_y_) && (mouse_just_pressed_ || mouse_double_clicked_)) {
            sg_dragging_ruler_ = true;
            double seek_b = std::max(0.0, x_to_beat(mouse_x_));
            if (audio_) audio_->seek_song_beat(seek_b);
            pending_seek_transport_ = true;
            pending_seek_beat_ = seek_b;
            pending_seek_play_ = mouse_double_clicked_;
            last_ruler_seek_beat_ = seek_b;
        }
        if (sg_dragging_ruler_ && mouse_down_) {
            double seek_b = std::max(0.0, x_to_beat(std::clamp(mouse_x_, sg_ruler.x, sg_ruler.x + sg_ruler.w)));
            if (std::fabs(seek_b - last_ruler_seek_beat_) >= 0.02) {
                if (audio_) audio_->seek_song_beat(seek_b);
                pending_seek_transport_ = true;
                pending_seek_beat_ = seek_b;
                pending_seek_play_ = false;
                last_ruler_seek_beat_ = seek_b;
            }
        }
    }

    push_clip(highway.x, grid.y, highway.w, grid.h);

    // Shaded scale rows & left pitch labels
    int m_lo = static_cast<int>(std::floor(eff_min_midi));
    int m_hi = static_cast<int>(std::ceil(eff_max_midi));
    for (int m = m_lo; m <= m_hi; ++m) {
        float y_top = sg_midi_to_y(m + 0.5f);
        float y_bot = sg_midi_to_y(m - 0.5f);
        float rh = y_bot - y_top;
        bool in_sc = pc_in_scale_ui(m, session_->key_root_pc, session_->scale_kind);
        bool is_root = (((m - session_->key_root_pc) % 12 + 12) % 12) == 0;
        Color4 rc = is_root ? Color4{0.085f, 0.135f, 0.185f, 1.0f}
                            : (in_sc ? Color4{0.072f, 0.088f, 0.118f, 1.0f}
                                     : Color4{0.050f, 0.058f, 0.076f, 1.0f});
        fill_rect(grid.x, y_top, grid.w, rh, rc);
        draw_line(grid.x, y_bot, grid.x + grid.w, y_bot, {0.11f, 0.13f, 0.18f, 0.7f});

        fill_rect(axis_r.x, y_top + 0.5f, axis_r.w - 2.0f, std::max(1.0f, rh - 1.0f),
                  (m == session_->vocal_profile.hard_ceiling_midi) ? Color4{0.28f, 0.08f, 0.13f, 1.0f}
                  : (m == session_->vocal_profile.sweet_ceiling_midi) ? Color4{0.26f, 0.16f, 0.05f, 1.0f}
                  : (is_root ? Color4{0.05f, 0.26f, 0.34f, 1.0f} : Color4{0.085f, 0.100f, 0.132f, 1.0f}));
        int pc_m = ((m % 12) + 12) % 12;
        bool is_natural_landmark = (pc_m == 0 || pc_m == 4 || pc_m == 7); // C, E, G
        bool show_lbl = (is_root || m == session_->vocal_profile.sweet_ceiling_midi ||
                         m == session_->vocal_profile.hard_ceiling_midi ||
                         (rh >= 16.0f && is_natural_landmark));
        if (show_lbl) {
            char nb[12];
            std::snprintf(nb, sizeof(nb), "%s%d", note_name_pc(m), (m / 12) - 1);
            Color4 nc = (m == session_->vocal_profile.hard_ceiling_midi) ? COL_ROSE
                      : (m == session_->vocal_profile.sweet_ceiling_midi) ? COL_AMBER
                      : (is_root ? COL_CYAN : COL_TEXT_SUB);
            draw_text(nb, axis_r.x + 10.0f, y_top + (rh - 13.0f) * 0.5f, nc, true,
                      is_root || m == session_->vocal_profile.sweet_ceiling_midi || m == session_->vocal_profile.hard_ceiling_midi);
        }
    }

    // Vertical beat & bar gridlines (labels & chord chips live in the 24 px Time Header Ruler above!)
    int first_b = static_cast<int>(std::floor(beat_left));
    int last_b = static_cast<int>(std::ceil(beat_right));
    for (int b = first_b; b <= last_b; ++b) {
        float bx = beat_to_x(static_cast<double>(b));
        bool is_bar = ((b % 4) == 0);
        draw_line(bx, grid.y, bx, grid.y + grid.h,
                  is_bar ? Color4{0.26f, 0.32f, 0.44f, 0.85f} : Color4{0.14f, 0.17f, 0.23f, 0.48f},
                  is_bar ? 1.4f : 1.0f);
    }
    {
        const float px_per_b_grid = grid.w / static_cast<float>(std::max(0.25, win_beats));
        const double grid_sub_step = resolve_snap_beats(px_per_b_grid);
        if (grid_sub_step > 1e-6 && grid_sub_step < 1.0 && px_per_b_grid * static_cast<float>(grid_sub_step) >= 14.0f) {
            const int sub_first = static_cast<int>(std::floor(beat_left / grid_sub_step));
            const int sub_last = static_cast<int>(std::ceil(beat_right / grid_sub_step));
            for (int s = sub_first; s <= sub_last; ++s) {
                const double sb = static_cast<double>(s) * grid_sub_step;
                if (std::fabs(sb - std::round(sb)) < 1e-4) continue;
                const float sbx = beat_to_x(sb);
                draw_line(sbx, grid.y, sbx, grid.y + grid.h, {0.13f, 0.16f, 0.22f, 0.28f}, 1.0f);
            }
        }
    }

    // Calibrated reference rails (house_friendly_moderate: D4 MOD CAP / Eb4 PASSAGGIO / F4 BELT MAX)
    {
        const bool mod_mode = (session_->vocal_profile.volume_preference == "house_friendly_moderate");
        const int cap_lo_m = mod_mode ? session_->vocal_profile.moderate_ceiling_midi : session_->vocal_profile.sweet_ceiling_midi;
        const int pass_m = session_->vocal_profile.passaggio_midi;
        const int cap_hi_m = mod_mode ? session_->vocal_profile.belt_ceiling_midi : session_->vocal_profile.hard_ceiling_midi;

        float y_lo = sg_midi_to_y(static_cast<float>(cap_lo_m));
        float y_pass = sg_midi_to_y(static_cast<float>(pass_m));
        float y_hi = sg_midi_to_y(static_cast<float>(cap_hi_m));
        if (y_lo >= grid.y && y_lo <= grid.y + grid.h) {
            draw_line(grid.x, y_lo, grid.x + grid.w, y_lo, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.68f}, 1.5f);
        }
        if (mod_mode && pass_m != cap_lo_m && pass_m != cap_hi_m && y_pass >= grid.y && y_pass <= grid.y + grid.h) {
            for (float dx = grid.x; dx < grid.x + grid.w; dx += 12.0f) {
                draw_line(dx, y_pass, std::min(grid.x + grid.w, dx + 6.0f), y_pass, {COL_SLATE.r, COL_SLATE.g, COL_SLATE.b, 0.55f}, 1.0f);
            }
        }
        if (y_hi >= grid.y && y_hi <= grid.y + grid.h) {
            draw_line(grid.x, y_hi, grid.x + grid.w, y_hi, {COL_ROSE.r, COL_ROSE.g, COL_ROSE.b, 0.76f}, 1.6f);
        }
        char lo_lbl[40], hi_lbl[40];
        std::snprintf(lo_lbl, sizeof(lo_lbl), "%s%d %s", note_name_pc(cap_lo_m), (cap_lo_m / 12) - 1,
                      mod_mode ? "MOD CAP" : "SWEET CEILING");
        std::snprintf(hi_lbl, sizeof(hi_lbl), "%s%d %s", note_name_pc(cap_hi_m), (cap_hi_m / 12) - 1,
                      mod_mode ? "BELT MAX" : "HARD CAP");
        float hi_w = measure_text_w(hi_lbl, true, true) + 22.0f;
        float lo_w = measure_text_w(lo_lbl, true, true) + 22.0f;
        float ly = grid.y + 4.0f;
        float hi_x = grid.x + grid.w - hi_w - 8.0f;
        float lo_x = hi_x - lo_w - 6.0f;
        fill_rounded_rect(lo_x, ly, lo_w, 18.0f, 5.0f, {0.10f, 0.08f, 0.05f, 0.90f});
        stroke_rounded_rect(lo_x, ly, lo_w, 18.0f, 5.0f, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.60f}, 1.0f);
        fill_circle(lo_x + 8.0f, ly + 9.0f, 3.0f, COL_AMBER, 10);
        draw_text(lo_lbl, lo_x + 15.0f, ly + 2.0f, COL_AMBER, true, true);

        fill_rounded_rect(hi_x, ly, hi_w, 18.0f, 5.0f, {0.12f, 0.05f, 0.07f, 0.90f});
        stroke_rounded_rect(hi_x, ly, hi_w, 18.0f, 5.0f, {COL_ROSE.r, COL_ROSE.g, COL_ROSE.b, 0.65f}, 1.0f);
        fill_circle(hi_x + 8.0f, ly + 9.0f, 3.0f, COL_ROSE, 10);
        draw_text(hi_lbl, hi_x + 15.0f, ly + 2.0f, COL_ROSE, true, true);
    }

    // Collect active Redo/Fix Audit Overlays (hidden by default; enable in Options -> Take Audit Hints)
    std::vector<PhraseAuditOverlay> ovs;
    if (sg_show_audit_hints_) {
        ovs = vg.active_redo_overlays;
    }
    if (sg_show_audit_hints_ && ovs.empty()) {
        const std::string active_var_hash = compute_active_guide_chart_hash(vg);
        for (int ti = static_cast<int>(session_->takes.size()) - 1; ti >= 0; --ti) {
            const auto& tk = session_->takes[static_cast<size_t>(ti)];
            if (!tk.trashed &&
                tk.layer_id == vg.active_layer_id &&
                tk.variation_id == vg.active_variation_id &&
                !tk.guide_chart_hash.empty() &&
                tk.guide_chart_hash == active_var_hash &&
                !tk.phrase_audits.empty()) {
                ovs = tk.phrase_audits;
                break;
            }
        }
    }
    for (const auto& ov : ovs) {
        if (ov.end_beat < beat_left || ov.start_beat > beat_right) continue;
        float ox0 = std::max(grid.x, beat_to_x(ov.start_beat));
        float ox1 = std::min(grid.x + grid.w, beat_to_x(ov.end_beat));
        if (ox1 <= ox0 + 4.0f) continue;
        bool is_redo = (ov.verdict == "REDO_PUNCH_IN");
        bool is_fix = (ov.verdict == "FIX_IN_ALIGN");
        Color4 oc = is_redo ? COL_ROSE : (is_fix ? COL_CYAN : COL_EMERALD);
        fill_rect(ox0, grid.y, ox1 - ox0, grid.h, {oc.r, oc.g, oc.b, is_redo ? 0.10f : 0.05f});
        draw_line(ox0, grid.y, ox0, grid.y + grid.h, {oc.r, oc.g, oc.b, 0.70f}, 2.0f);
        draw_line(ox1, grid.y, ox1, grid.y + grid.h, {oc.r, oc.g, oc.b, 0.70f}, 2.0f);
        if (is_redo || is_fix) {
            std::string banner = (is_redo ? "REDO ZONE · " : "ALIGN HINT · ") + ov.short_cue;
            if (!ov.mic_flag.empty()) banner += " [" + ov.mic_flag + "]";
            float bw = std::min(ox1 - ox0 - 8.0f, measure_text_w(banner, true, true) + 14.0f);
            if (bw > 44.0f) {
                fill_rounded_rect(ox0 + 4.0f, grid.y + 22.0f, bw, 20.0f, 4.0f, {0.06f, 0.07f, 0.11f, 0.92f});
                stroke_rect(ox0 + 4.0f, grid.y + 22.0f, bw, 20.0f, oc, 1.2f);
                draw_text(truncate_to_width(banner, bw - 10.0f, true, true), ox0 + 10.0f, grid.y + 25.0f, oc, true, true);
            }
        }
    }

    // Ghost Lead visual ribbon decoupled from audio Guide Pitch ON/OFF!
    if (active_layer && active_layer->id != "lead" && vg.show_ghost_lead_visual) {
        if (const VocalLayer* lead_l = vg.find_layer(vg.active_variation_id, "lead")) {
            for (const auto& ph : lead_l->phrases) {
                for (const auto& sy : ph.syllables) {
                    if (sy.midi_pitch <= 12.0f || sy.p_center_beat + sy.duration_beats < beat_left || sy.p_center_beat > beat_right) continue;
                    float x0 = beat_to_x(sy.p_center_beat);
                    float x1 = beat_to_x(sy.p_center_beat + sy.duration_beats);
                    float cy = sg_midi_to_y(sy.midi_pitch);
                    fill_rounded_rect(x0, cy - 6.0f, std::max(6.0f, x1 - x0), 12.0f, 4.0f, {0.0f, 0.88f, 1.0f, 0.14f});
                }
            }
        }
    }

    // Active Layer Full Studio Piano-Roll Editor (Move Start+Pitch, Resize L/R Edges, Marquee, Add, Split, Context Menu, Undo!)
    float active_target_midi = 0.0f;
    bool active_target_vib = false;
    bool clicked_edit_box = false;
    sg_hover_note_ = {};
    sg_hover_edge_ = 0;
    sg_hover_beat_ = x_to_beat(mouse_x_);

    auto is_note_selected = [&](GuideNoteRef r) -> bool {
        return std::find(sg_selected_notes_.begin(), sg_selected_notes_.end(), r) != sg_selected_notes_.end();
    };
    auto format_edit_tooltip = [this](double start_b, float midi_p, double dur_b) -> std::string {
        double sb = std::max(0.0, start_b);
        int total_sixteenths = static_cast<int>(std::llround(sb * 4.0));
        int bar = (total_sixteenths / 16) + 1;
        int beat_in_bar = ((total_sixteenths % 16) / 4) + 1;
        int sub = total_sixteenths % 4;
        int mi = static_cast<int>(std::round(midi_p));
        const bool mod_mode = (session_->vocal_profile.volume_preference == "house_friendly_moderate");
        const int cap_lo = mod_mode ? session_->vocal_profile.moderate_ceiling_midi : session_->vocal_profile.sweet_ceiling_midi;
        const int cap_hi = mod_mode ? session_->vocal_profile.belt_ceiling_midi : session_->vocal_profile.hard_ceiling_midi;
        char warn[32] = "";
        if (mi >= cap_hi) std::snprintf(warn, sizeof(warn), " · %s%d %s", note_name_pc(cap_hi), (cap_hi / 12) - 1, mod_mode ? "BELT MAX" : "CAP");
        else if (mi > cap_lo) std::snprintf(warn, sizeof(warn), " · %s%d %s", note_name_pc(cap_lo), (cap_lo / 12) - 1, mod_mode ? "MOD CAP" : "CAP");
        char buf[112];
        std::snprintf(buf, sizeof(buf), "Bar %d.%d.%d · %s%d · %.2fb%s",
                      bar, beat_in_bar, sub, note_name_pc(mi), (mi / 12) - 1, dur_b, warn);
        return std::string(buf);
    };

    // Compact Bounce Layer Role Badges (`ADLIB`, `STUTTER`, `ECHO`, `FAKEOUT`, `SWELL`) above phrase spans
    if (active_layer) {
        auto badge_for_phrase = [](const VocalPhrase& ph, const VocalLayer& ly) -> std::pair<const char*, Color4> {
            const std::string& rb = ph.role_badge;
            const std::string& bk = ph.bounce_kind;
            const std::string& lr = ly.role;
            if (rb == "STUTTER" || bk == "stutter_throw" || lr == "stutter_throw") return {"STUTTER", COL_ROSE};
            if (rb == "ECHO" || bk == "formant_echo" || lr == "formant_echo") return {"ECHO", COL_VIOLET};
            if (rb == "FAKEOUT" || bk == "fakeout_hook" || lr == "fakeout_hook") return {"FAKEOUT", {0.22f, 0.95f, 1.00f, 1.0f}};
            if (rb == "ADLIB" || bk == "vocal_answer" || lr == "adlib_bounce") return {"ADLIB", COL_AMBER};
            if (rb == "SWELL" || bk == "reverse_swell" || lr == "reverse_swell") return {"SWELL", {0.32f, 0.88f, 0.72f, 1.0f}};
            if (!rb.empty()) return {rb.c_str(), COL_CYAN};
            return {"", COL_CYAN};
        };
        for (size_t bpi = 0; bpi < active_layer->phrases.size(); ++bpi) {
            const auto& ph = active_layer->phrases[bpi];
            auto [lbl, bcol] = badge_for_phrase(ph, *active_layer);
            if (!lbl || !lbl[0]) continue;
            double sb = ph.syllables.empty() ? static_cast<double>((ph.bar - 1) * 4) : ph.syllables.front().p_center_beat;
            if (sb < beat_left - 2.0 || sb > beat_right + 1.0) continue;
            float bx = std::max(grid.x + 4.0f, beat_to_x(sb));
            float bw = measure_text_w(lbl, true, true) + 10.0f;
            float by = grid.y + 24.0f;
            fill_rounded_rect(bx, by, bw, 15.0f, 4.0f, {bcol.r * 0.22f, bcol.g * 0.22f, bcol.b * 0.22f, 0.94f});
            stroke_rounded_rect(bx, by, bw, 15.0f, 4.0f, {bcol.r, bcol.g, bcol.b, 0.82f}, 1.0f);
            draw_text(lbl, bx + 5.0f, by + 1.0f, bcol, true, true);
            // Subtle fakeout vacuum countdown badge ("DROP IN 2.0b" -> "1.0b") before Drop Beat 1
            if (std::string(lbl) == "FAKEOUT") {
                double ph_end = sb + std::max(0.5, ph.bars * 4.0);
                if (!ph.syllables.empty()) {
                    const auto& ls = ph.syllables.back();
                    ph_end = std::max(ph_end, ls.p_center_beat + std::max(0.125, ls.duration_beats));
                }
                double drop_b = std::ceil((ph_end + 0.01) / 4.0) * 4.0;
                if (bpi + 1 < active_layer->phrases.size()) {
                    const auto& nph = active_layer->phrases[bpi + 1];
                    double nsb = nph.syllables.empty() ? static_cast<double>(std::max(0, nph.bar - 1) * 4) : nph.syllables.front().p_center_beat;
                    if (nsb > sb + 0.5 && nsb <= sb + 4.0) drop_b = nsb;
                }
                std::string cd = format_fakeout_countdown_badge(ph, active_layer->role, now_beat, drop_b);
                if (!cd.empty()) {
                    float cdw = measure_text_w(cd, true, true) + 10.0f;
                    float cdx = bx + bw + 5.0f;
                    if (cdx + cdw < grid.x + grid.w - 6.0f) {
                        fill_rounded_rect(cdx, by, cdw, 15.0f, 4.0f, {0.06f, 0.16f, 0.22f, 0.90f});
                        stroke_rounded_rect(cdx, by, cdw, 15.0f, 4.0f, {0.22f, 0.95f, 1.00f, 0.65f}, 1.0f);
                        draw_text(cd, cdx + 5.0f, by + 1.0f, {0.58f, 0.97f, 1.00f, 1.0f}, true, true);
                    }
                }
            }
        }
    }

    if (active_layer) {
        const bool is_whisper = (active_layer->delivery.find("whisper") != std::string::npos ||
                                 active_layer->delivery.find("spoken") != std::string::npos);
        const bool is_cloud = (active_layer->delivery.find("ooh") != std::string::npos ||
                               active_layer->delivery.find("pad") != std::string::npos);
        const bool is_sweep = (active_layer->delivery.find("sweep") != std::string::npos);
        const float px_per_st = grid.h / std::max(1.0f, eff_max_midi - eff_min_midi);
        const float px_per_beat = grid.w / static_cast<float>(std::max(0.25, win_beats));
        const float floor_m = static_cast<float>(session_->vocal_profile.floor_midi);
        const float hard_cap = static_cast<float>(session_->vocal_profile.hard_ceiling_midi);
        const double eff_snap = resolve_snap_beats(px_per_beat);
        const double min_dur_b = (eff_snap > 1e-6) ? std::clamp(eff_snap, 0.03125, 0.125) : 0.03125;
        const float cap_h = is_cloud ? 26.0f : (is_whisper ? 15.0f : 22.0f);

        // Pass 0: Apply ongoing 60fps piano-roll drag cleanly from sg_drag_base_guide_ (zero cumulative drift!)
        if (sg_drag_mode_ >= 1 && sg_drag_mode_ <= 3 && mouse_down_) {
            if (const VocalLayer* base_l = sg_drag_base_guide_.active_layer()) {
                *active_layer = *base_l;
                if (sg_drag_mode_ == 1) {
                    float dx_px = mouse_x_ - sg_drag_start_x_;
                    float dy_px = sg_drag_start_y_ - mouse_y_;
                    if (sg_slicer_pitch_drag_) {
                        dx_px = 0.0f;
                        sg_drag_axis_lock_ = 2;
                    } else if (shift_held_) {
                        if (sg_drag_axis_lock_ == 0 && (std::fabs(dx_px) >= 6.0f || std::fabs(dy_px) >= 6.0f)) {
                            sg_drag_axis_lock_ = (std::fabs(dx_px) >= std::fabs(dy_px)) ? 1 : 2;
                        }
                        if (sg_drag_axis_lock_ == 1) dy_px = 0.0f;
                        else if (sg_drag_axis_lock_ == 2) dx_px = 0.0f;
                    } else {
                        sg_drag_axis_lock_ = 0;
                    }
                    double db = static_cast<double>(dx_px) / std::max(1.0, static_cast<double>(px_per_beat));
                    float dst = std::round(dy_px / std::max(4.0f, px_per_st));
                    std::vector<GuideNoteRef> updated;
                    bool moved = guide_move_notes(*active_layer, sg_drag_base_selected_, db, dst,
                                                  eff_snap, floor_m, hard_cap, &updated);
                    if (!updated.empty()) {
                        sg_selected_notes_ = updated;
                        sg_drag_anchor_ = updated.front();
                    }
                    if (moved) sg_drag_changed_ = true;
                    // Live pitch audition during vertical drag (throttled 65ms on semitone change, deferred outside mutex!)
                    if (audio_ && sg_drag_anchor_.phrase_idx >= 0 &&
                        sg_drag_anchor_.phrase_idx < static_cast<int>(active_layer->phrases.size())) {
                        const auto& aph = active_layer->phrases[static_cast<size_t>(sg_drag_anchor_.phrase_idx)];
                        if (sg_drag_anchor_.syl_idx >= 0 && sg_drag_anchor_.syl_idx < static_cast<int>(aph.syllables.size())) {
                            float cur_midi = aph.syllables[static_cast<size_t>(sg_drag_anchor_.syl_idx)].midi_pitch;
                            int cur_st = static_cast<int>(std::round(cur_midi));
                            uint64_t now_aud_ms = SDL_GetTicks();
                            if (cur_midi > 12.0f && cur_st != sg_last_audition_st_ &&
                                (now_aud_ms - sg_last_audition_ms_) >= 65) {
                                queue_sg_preview(sg_drag_anchor_.phrase_idx, sg_drag_anchor_.syl_idx,
                                                 cur_midi, sg_drag_orig_midi_);
                                sg_last_audition_st_ = cur_st;
                                sg_last_audition_ms_ = now_aud_ms;
                            }
                        }
                    }
                    desired_cursor_kind_ = 2;
                } else if (sg_drag_mode_ == 2) {
                    double target_start = sg_drag_orig_beat_ +
                        static_cast<double>(mouse_x_ - sg_drag_start_x_) / std::max(1.0, static_cast<double>(px_per_beat));
                    GuideNoteRef updated = sg_drag_anchor_;
                    bool resized = guide_resize_note_left(*active_layer, sg_drag_anchor_, target_start, eff_snap, min_dur_b, &updated);
                    sg_drag_anchor_ = updated;
                    sg_selected_notes_ = {updated};
                    if (resized) sg_drag_changed_ = true;
                    desired_cursor_kind_ = 1;
                } else if (sg_drag_mode_ == 3) {
                    double target_end = (sg_drag_orig_beat_ + sg_drag_orig_dur_) +
                        static_cast<double>(mouse_x_ - sg_drag_start_x_) / std::max(1.0, static_cast<double>(px_per_beat));
                    if (guide_resize_note_right(*active_layer, sg_drag_anchor_, target_end, eff_snap, min_dur_b)) {
                        sg_drag_changed_ = true;
                    }
                    desired_cursor_kind_ = 1;
                }
            }
        } else if (sg_drag_mode_ == 4 && mouse_down_) {
            sg_marquee_x1_ = std::clamp(mouse_x_, grid.x, grid.x + grid.w);
            sg_marquee_y1_ = std::clamp(mouse_y_, grid.y, grid.y + grid.h);
            RectF mq{
                std::min(sg_marquee_x0_, sg_marquee_x1_),
                std::min(sg_marquee_y0_, sg_marquee_y1_),
                std::fabs(sg_marquee_x1_ - sg_marquee_x0_),
                std::fabs(sg_marquee_y1_ - sg_marquee_y0_)
            };
            sg_selected_notes_ = sg_marquee_additive_ ? sg_marquee_base_selected_ : std::vector<GuideNoteRef>{};
            for (int pi = 0; pi < static_cast<int>(active_layer->phrases.size()); ++pi) {
                const auto& ph = active_layer->phrases[static_cast<size_t>(pi)];
                for (int si = 0; si < static_cast<int>(ph.syllables.size()); ++si) {
                    const auto& sy = ph.syllables[static_cast<size_t>(si)];
                    float x0 = beat_to_x(sy.p_center_beat);
                    float x1 = beat_to_x(sy.p_center_beat + std::max(0.125, sy.duration_beats));
                    float cy = sg_midi_to_y((sy.midi_pitch > 12.0f) ? sy.midi_pitch : 57.0f);
                    RectF cr{x0, cy - cap_h * 0.5f, std::max(12.0f, x1 - x0), cap_h};
                    if (mq.intersects(cr)) {
                        GuideNoteRef ref{pi, si};
                        if (!is_note_selected(ref)) sg_selected_notes_.push_back(ref);
                    }
                }
            }
        }

        // Pass 1: Hit-test hover note & edge handles before drawing
        const bool can_interact_grid = !modal_overlay_open() && !suppress_mouse_until_release_ &&
                                       grid.contains(mouse_x_, mouse_y_);
        if (can_interact_grid && sg_drag_mode_ == 0) {
            for (int pi = static_cast<int>(active_layer->phrases.size()) - 1; pi >= 0 && sg_hover_note_.phrase_idx < 0; --pi) {
                const auto& ph = active_layer->phrases[static_cast<size_t>(pi)];
                for (int si = static_cast<int>(ph.syllables.size()) - 1; si >= 0; --si) {
                    const auto& sy = ph.syllables[static_cast<size_t>(si)];
                    double s0 = sy.p_center_beat;
                    double s1 = sy.p_center_beat + std::max(0.125, sy.duration_beats);
                    if (s1 < beat_left - 0.5 || s0 > beat_right + 0.5) continue;
                    float x0 = beat_to_x(s0);
                    float x1 = beat_to_x(s1);
                    float cap_w = std::max(12.0f, x1 - x0);
                    float cy = sg_midi_to_y((sy.midi_pitch > 12.0f) ? sy.midi_pitch : 57.0f);
                    RectF cr{x0, cy - cap_h * 0.5f, cap_w, cap_h};
                    if (cr.contains(mouse_x_, mouse_y_)) {
                        sg_hover_note_ = {pi, si};
                        if (editor_tool_ == PianoRollTool::Slicer && !ctrl_held_) {
                            sg_hover_edge_ = 1;
                            desired_cursor_kind_ = 1;
                        } else {
                            float edge_w = std::min(7.0f, cap_w * 0.28f);
                            if (mouse_x_ <= cr.x + edge_w) {
                                sg_hover_edge_ = 2; // left edge resize
                                desired_cursor_kind_ = 1;
                            } else if (mouse_x_ >= cr.x + cr.w - edge_w) {
                                sg_hover_edge_ = 3; // right edge resize
                                desired_cursor_kind_ = 1;
                            } else {
                                sg_hover_edge_ = 1; // body move
                                desired_cursor_kind_ = 2;
                            }
                        }
                        break;
                    }
                }
            }
        }

        // Handle right-click on note -> open floating Piano-Roll Context Menu
        if (can_interact_grid && mouse_right_pressed_ && sg_hover_note_.phrase_idx >= 0) {
            sg_ctx_menu_open_ = true;
            sg_ctx_x_ = mouse_x_;
            sg_ctx_y_ = mouse_y_;
            sg_ctx_note_ = sg_hover_note_;
            sg_ctx_beat_ = x_to_beat(mouse_x_);
            if (!is_note_selected(sg_hover_note_)) {
                sg_selected_notes_ = {sg_hover_note_};
            }
        }

        // Handle mouse press / double-click on note vs empty grid!
        if (can_interact_grid && sg_drag_mode_ == 0 && (mouse_just_pressed_ || mouse_double_clicked_)) {
            if (sg_hover_note_.phrase_idx >= 0) {
                auto& hph = active_layer->phrases[static_cast<size_t>(sg_hover_note_.phrase_idx)];
                auto& hsy = hph.syllables[static_cast<size_t>(sg_hover_note_.syl_idx)];
                float hx0 = beat_to_x(hsy.p_center_beat);
                float hx1 = beat_to_x(hsy.p_center_beat + std::max(0.125, hsy.duration_beats));
                float hcy = sg_midi_to_y((hsy.midi_pitch > 12.0f) ? hsy.midi_pitch : 57.0f);
                RectF hcr{hx0, hcy - cap_h * 0.5f, std::max(12.0f, hx1 - hx0), cap_h};
                if (mouse_double_clicked_) {
                    sg_edit_lyric_active_ = true;
                    sg_edit_phrase_idx_ = sg_hover_note_.phrase_idx;
                    sg_edit_syl_idx_ = sg_hover_note_.syl_idx;
                    sg_edit_buf_ = hsy.text;
                    sg_edit_rect_ = {hcr.x, hcr.y - 2.0f, std::max(hcr.w, 114.0f), hcr.h + 4.0f};
                    sg_selected_notes_ = {sg_hover_note_};
                    if (window_) SDL_StartTextInput(window_);
                    clicked_edit_box = true;
                } else if (mouse_just_pressed_ && !sg_edit_lyric_active_) {
                    sg_show_demo_tooltip_ = false;
                    if (editor_tool_ == PianoRollTool::Slicer && !ctrl_held_) {
                        // Click-Slice-Drag: chop word into melisma segment & immediately bend right half pitch!
                        VocalGuide snap_before = session_->vocal_guide;
                        double raw_b = snap_beat_value(x_to_beat(mouse_x_), eff_snap);
                        double s0 = hsy.p_center_beat;
                        double s1 = s0 + std::max(0.03125, hsy.duration_beats);
                        double cut_b = (s1 - s0 > 0.0625)
                            ? std::clamp(raw_b, s0 + 0.03125, s1 - 0.03125)
                            : 0.5 * (s0 + s1);
                        GuideNoteRef second{};
                        GuideNoteRef drag_tgt = sg_hover_note_;
                        if (guide_split_note(*active_layer, sg_hover_note_, cut_b, min_dur_b, &second)) {
                            sg_undo_stack_.push(snap_before);
                            drag_tgt = second;
                            mark_sg_phrase_dirty(sg_hover_note_.phrase_idx);
                            sg_chart_dirty_.store(true, std::memory_order_release);
                            set_status("Sliced word into melisma — drag up/down to bend pitch live (Ctrl+Z to undo).");
                        }
                        const auto& dsy = active_layer->phrases[static_cast<size_t>(drag_tgt.phrase_idx)]
                                              .syllables[static_cast<size_t>(drag_tgt.syl_idx)];
                        sg_selected_notes_ = {drag_tgt};
                        sg_drag_mode_ = 1;
                        sg_drag_axis_lock_ = 2; // Pitch-locked immediately after slicing!
                        sg_slicer_pitch_drag_ = true;
                        sg_drag_anchor_ = drag_tgt;
                        sg_drag_start_x_ = mouse_x_;
                        sg_drag_start_y_ = mouse_y_;
                        sg_drag_orig_beat_ = dsy.p_center_beat;
                        sg_drag_orig_dur_ = std::max(0.03125, dsy.duration_beats);
                        sg_drag_orig_midi_ = (dsy.midi_pitch > 12.0f) ? dsy.midi_pitch : 57.0f;
                        sg_drag_changed_ = false;
                        sg_drag_base_guide_ = session_->vocal_guide;
                        sg_drag_base_selected_ = {drag_tgt};
                        if (audio_ && sg_drag_orig_midi_ > 12.0f) {
                            queue_sg_preview(drag_tgt.phrase_idx, drag_tgt.syl_idx,
                                             sg_drag_orig_midi_, sg_drag_orig_midi_);
                            sg_last_audition_st_ = static_cast<int>(std::round(sg_drag_orig_midi_));
                            sg_last_audition_ms_ = SDL_GetTicks();
                        }
                    } else {
                        if (shift_held_ && sg_hover_edge_ == 1) {
                            auto it = std::find(sg_selected_notes_.begin(), sg_selected_notes_.end(), sg_hover_note_);
                            if (it != sg_selected_notes_.end()) sg_selected_notes_.erase(it);
                            else sg_selected_notes_.push_back(sg_hover_note_);
                        } else if (!is_note_selected(sg_hover_note_) || sg_hover_edge_ != 1) {
                            sg_selected_notes_ = {sg_hover_note_};
                        }
                        // Put clicked note first in sg_drag_base_selected_ so snap anchors to the dragged note!
                        std::vector<GuideNoteRef> ordered = {sg_hover_note_};
                        for (const auto& r : sg_selected_notes_) {
                            if (!(r == sg_hover_note_)) ordered.push_back(r);
                        }
                        sg_selected_notes_ = ordered;
                        sg_drag_mode_ = (sg_hover_edge_ == 2) ? 2 : ((sg_hover_edge_ == 3) ? 3 : 1);
                        sg_drag_anchor_ = sg_hover_note_;
                        sg_drag_start_x_ = mouse_x_;
                        sg_drag_start_y_ = mouse_y_;
                        sg_drag_orig_beat_ = hsy.p_center_beat;
                        sg_drag_orig_dur_ = std::max(0.125, hsy.duration_beats);
                        sg_drag_orig_midi_ = (hsy.midi_pitch > 12.0f) ? hsy.midi_pitch : 57.0f;
                        sg_drag_axis_lock_ = 0;
                        sg_drag_changed_ = false;
                        sg_drag_base_guide_ = session_->vocal_guide;
                        sg_drag_base_selected_ = sg_selected_notes_;
                        if (audio_ && sg_drag_orig_midi_ > 12.0f) {
                            queue_sg_preview(sg_hover_note_.phrase_idx, sg_hover_note_.syl_idx,
                                             sg_drag_orig_midi_, sg_drag_orig_midi_);
                            sg_last_audition_st_ = static_cast<int>(std::round(sg_drag_orig_midi_));
                            sg_last_audition_ms_ = SDL_GetTicks();
                        }
                    }
                }
            } else if (mouse_double_clicked_ && !sg_edit_lyric_active_) {
                // Double-click empty piano-roll grid -> insert new editable note & start inline lyric typing!
                double click_b = std::max(0.0, x_to_beat(mouse_x_));
                float click_m = std::clamp(std::round(sg_y_to_midi(mouse_y_)), floor_m, hard_cap);
                double def_dur = (vg.piano_roll_snap_beats >= 0.5f) ? static_cast<double>(vg.piano_roll_snap_beats) : 0.5;
                sg_undo_stack_.push(session_->vocal_guide);
                GuideNoteRef added = guide_add_note(*active_layer, click_b, def_dur, click_m, "la", eff_snap);
                if (added.phrase_idx >= 0) {
                    sg_selected_notes_ = {added};
                    sg_edit_lyric_active_ = true;
                    sg_edit_is_new_note_ = true;
                    sg_edit_phrase_idx_ = added.phrase_idx;
                    sg_edit_syl_idx_ = added.syl_idx;
                    sg_edit_buf_ = "la";
                    const auto& nsy = active_layer->phrases[static_cast<size_t>(added.phrase_idx)]
                                          .syllables[static_cast<size_t>(added.syl_idx)];
                    float nx0 = beat_to_x(nsy.p_center_beat);
                    float ncy = sg_midi_to_y(nsy.midi_pitch);
                    sg_edit_rect_ = {nx0, ncy - cap_h * 0.5f - 2.0f, 114.0f, cap_h + 4.0f};
                    if (window_) SDL_StartTextInput(window_);
                    if (audio_) queue_tone_preview(nsy.midi_pitch, "AH", 200);
                    mark_sg_phrase_dirty(added.phrase_idx);
                    sg_dirty_since_ms_ = 0u; // Render even "la" sung audio immediately!
                    clicked_edit_box = true;
                    sg_chart_dirty_ = true;
                    set_status("Inserted new note — type lyric & press Enter (Tab for next note, Ctrl+Z to undo).");
                }
            } else if (mouse_just_pressed_ && !sg_edit_lyric_active_) {
                sg_show_demo_tooltip_ = false;
                if (editor_tool_ == PianoRollTool::TimeRange) {
                    sg_range_dragging_ = true;
                    sg_has_range_ = false;
                    double sb = snap_beat_value(std::max(0.0, x_to_beat(mouse_x_)), eff_snap);
                    sg_range_b0_ = sb;
                    sg_range_b1_ = sb;
                    sg_selected_notes_.clear();
                } else {
                    // Begin marquee box selection on empty grid
                    sg_drag_mode_ = 4;
                    sg_marquee_x0_ = mouse_x_;
                    sg_marquee_y0_ = mouse_y_;
                    sg_marquee_x1_ = mouse_x_;
                    sg_marquee_y1_ = mouse_y_;
                    sg_marquee_additive_ = shift_held_;
                    sg_marquee_base_selected_ = sg_selected_notes_;
                    if (!shift_held_) sg_selected_notes_.clear();
                }
            }
        }

        // Handle active Time-Range dragging & draw translucent range highlight
        if (sg_range_dragging_ && mouse_down_) {
            double cur_b = snap_beat_value(std::max(0.0, x_to_beat(std::clamp(mouse_x_, grid.x, grid.x + grid.w))), eff_snap);
            double anchor_b = (sg_range_b0_ <= sg_range_b1_) ? sg_range_b0_ : sg_range_b1_;
            if (cur_b >= anchor_b) {
                sg_range_b0_ = anchor_b;
                sg_range_b1_ = cur_b;
            } else {
                sg_range_b1_ = anchor_b;
                sg_range_b0_ = cur_b;
            }
            sg_selected_notes_.clear();
            for (int pi = 0; pi < static_cast<int>(active_layer->phrases.size()); ++pi) {
                const auto& ph = active_layer->phrases[static_cast<size_t>(pi)];
                for (int si = 0; si < static_cast<int>(ph.syllables.size()); ++si) {
                    const auto& sy = ph.syllables[static_cast<size_t>(si)];
                    double s0 = sy.p_center_beat;
                    double s1 = s0 + std::max(0.0625, sy.duration_beats);
                    if (s1 > sg_range_b0_ + 1e-4 && s0 < sg_range_b1_ - 1e-4) {
                        sg_selected_notes_.push_back({pi, si});
                    }
                }
            }
        }
        if ((sg_range_dragging_ || sg_has_range_) && sg_range_b1_ > sg_range_b0_ + 0.02) {
            float rx0 = std::max(grid.x, beat_to_x(sg_range_b0_));
            float rx1 = std::min(grid.x + grid.w, beat_to_x(sg_range_b1_));
            if (rx1 > rx0 + 2.0f) {
                fill_rect(rx0, grid.y, rx1 - rx0, grid.h, {COL_VIOLET.r, COL_VIOLET.g, COL_VIOLET.b, 0.11f});
                draw_line(rx0, grid.y, rx0, grid.y + grid.h, {COL_VIOLET.r, COL_VIOLET.g, COL_VIOLET.b, 0.85f}, 1.6f);
                draw_line(rx1, grid.y, rx1, grid.y + grid.h, {COL_VIOLET.r, COL_VIOLET.g, COL_VIOLET.b, 0.85f}, 1.6f);
            }
        }

        // Draw 14-segment Cubic Hermite S-Curve Pitch Glide Ramps between connected / sliced notes!
        for (const auto& ph : active_layer->phrases) {
            for (size_t si = 1; si < ph.syllables.size(); ++si) {
                const auto& a = ph.syllables[si - 1];
                const auto& b = ph.syllables[si];
                double a_end = a.p_center_beat + std::max(0.0625, a.duration_beats);
                double gap_b = b.p_center_beat - a_end;
                if (gap_b >= 0.45 || std::fabs(b.midi_pitch - a.midi_pitch) < 0.35f) continue;
                if (b.p_center_beat < beat_left - 1.0 || a_end > beat_right + 1.0) continue;
                float y0 = sg_midi_to_y((a.midi_pitch > 12.0f) ? a.midi_pitch : 57.0f);
                float y1 = sg_midi_to_y((b.midi_pitch > 12.0f) ? b.midi_pitch : 57.0f);
                float g_beats = static_cast<float>(std::clamp(b.glide_ms * 0.001 / spb, 0.0, 0.45));
                float gx0 = beat_to_x(b.p_center_beat - g_beats * 0.35);
                float gx1 = beat_to_x(b.p_center_beat + g_beats * 0.65);
                Color4 gc = b.is_melisma ? COL_VIOLET : COL_CYAN;
                glLineWidth(b.is_melisma ? 2.6f : 1.9f);
                glColor4f(gc.r, gc.g, gc.b, b.is_melisma ? 0.90f : 0.62f);
                if (b.glide_ms <= 6.0f) {
                    float sx = beat_to_x(b.p_center_beat);
                    glBegin(GL_LINE_STRIP);
                    glVertex2f(sx, y0);
                    glVertex2f(sx, y1);
                    glEnd();
                } else {
                    glBegin(GL_LINE_STRIP);
                    for (int k = 0; k <= 14; ++k) {
                        float u = static_cast<float>(k) / 14.0f;
                        float s = u * u * (3.0f - 2.0f * u);
                        glVertex2f(gx0 + (gx1 - gx0) * u, y0 + (y1 - y0) * s);
                    }
                    glEnd();
                }
            }
        }

        std::vector<SheetLyricLabelInput> below_label_inputs;
        std::vector<Color4> below_label_accents;
        below_label_inputs.reserve(48);
        below_label_accents.reserve(48);

        struct FloatingTooltip {
            bool active = false;
            float x = 0.0f;
            float y = 0.0f;
            Color4 col = COL_CYAN;
            std::string text;
        };
        FloatingTooltip tooltip{};

        for (int pi = 0; pi < static_cast<int>(active_layer->phrases.size()); ++pi) {
            auto& ph = active_layer->phrases[static_cast<size_t>(pi)];
            for (int si = 0; si < static_cast<int>(ph.syllables.size()); ++si) {
                auto& sy = ph.syllables[static_cast<size_t>(si)];
                double s0 = sy.p_center_beat;
                double s1 = sy.p_center_beat + std::max(0.125, sy.duration_beats);
                if (s1 < beat_left - 0.5 || s0 > beat_right + 0.5) continue;

                bool is_now = (now_beat >= s0 && now_beat <= s1);
                if (is_now && sy.midi_pitch > 12.0f) {
                    active_target_midi = sy.midi_pitch;
                    active_target_vib = (sy.vibrato_depth_cents > 0.5f);
                }

                float x0 = beat_to_x(s0);
                float x1 = beat_to_x(s1);
                float cap_w = std::max(12.0f, x1 - x0);
                float midi_draw = (sy.midi_pitch > 12.0f) ? sy.midi_pitch : 57.0f;
                float cy = sg_midi_to_y(midi_draw);
                RectF cap_rect{x0, cy - cap_h * 0.5f, cap_w, cap_h};

                const GuideNoteRef this_ref{pi, si};
                const bool is_selected = is_note_selected(this_ref);
                const bool is_hovered = (sg_hover_note_ == this_ref);
                const bool is_dragging_this = (sg_drag_mode_ >= 1 && sg_drag_mode_ <= 3 &&
                                               (sg_drag_anchor_ == this_ref || (sg_drag_mode_ == 1 && is_selected)));
                const bool is_editing_this = (sg_edit_lyric_active_ && sg_edit_phrase_idx_ == pi && sg_edit_syl_idx_ == si);

                if (is_editing_this && mouse_just_pressed_ && sg_edit_rect_.contains(mouse_x_, mouse_y_)) {
                    clicked_edit_box = true;
                }

                // Clean Pre-Onset Consonant Lead-In Tick (`pre_beat_offset_ms`)
                if (sy.pre_beat_offset_ms > 5.0f) {
                    double lead_beats = (static_cast<double>(sy.pre_beat_offset_ms) * 0.001) / spb;
                    float lx0 = beat_to_x(s0 - lead_beats);
                    float lw = std::max(3.0f, x0 - lx0);
                    fill_rounded_rect(lx0, cy - 3.5f, lw, 7.0f, 2.0f, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.34f});
                    draw_line(x0, cy - cap_h * 0.50f, x0, cy + cap_h * 0.50f, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.78f}, 1.3f);
                }

                Color4 base_c = (sy.midi_pitch >= 66.5f) ? COL_ROSE
                              : (sy.midi_pitch >= 64.5f) ? COL_AMBER
                              : is_cloud ? COL_VIOLET
                              : is_whisper ? COL_SLATE : COL_CYAN;
                float alpha = (is_now || is_dragging_this || is_selected) ? 0.90f : (is_cloud ? 0.36f : 0.68f);

                if (is_sweep) {
                    glLineWidth(4.0f);
                    glColor4f(COL_VIOLET.r, COL_VIOLET.g, COL_VIOLET.b, 0.88f);
                    glBegin(GL_LINE_STRIP);
                    for (int k = 0; k <= 12; ++k) {
                        float u = static_cast<float>(k) / 12.0f;
                        glVertex2f(x0 + u * cap_w, cy + (1.0f - u * u) * 24.0f);
                    }
                    glEnd();
                } else {
                    if (is_selected || is_dragging_this) {
                        Color4 hc = (sy.midi_pitch >= 66.5f) ? COL_ROSE
                                  : (sy.midi_pitch >= 64.5f) ? COL_AMBER : COL_CYAN;
                        fill_rounded_rect(cap_rect.x - 3.0f, cap_rect.y - 3.0f, cap_rect.w + 6.0f, cap_rect.h + 6.0f,
                                          8.5f, {hc.r, hc.g, hc.b, is_dragging_this ? 0.28f : 0.18f});
                    }
                    Color4 fill_c = is_selected
                        ? Color4{base_c.r * 0.56f, base_c.g * 0.56f, base_c.b * 0.56f, alpha}
                        : Color4{base_c.r * 0.42f, base_c.g * 0.42f, base_c.b * 0.42f, alpha};
                    fill_rounded_rect(cap_rect.x, cap_rect.y, cap_rect.w, cap_rect.h, is_cloud ? 10.0f : 6.0f, fill_c);
                    stroke_rounded_rect(cap_rect.x, cap_rect.y, cap_rect.w, cap_rect.h, is_cloud ? 10.0f : 6.0f,
                                        (is_now || is_dragging_this || is_selected) ? COL_TEXT : base_c,
                                        (is_now || is_dragging_this || is_selected) ? 2.0f : 1.3f);

                    // Crisp Left & Right Resize Edge Handles (bright glow when hovered/resizing, subtle grip when selected!)
                    bool left_hot = (is_hovered && sg_hover_edge_ == 2) || (sg_drag_mode_ == 2 && sg_drag_anchor_ == this_ref);
                    bool right_hot = (is_hovered && sg_hover_edge_ == 3) || (sg_drag_mode_ == 3 && sg_drag_anchor_ == this_ref);
                    if (cap_rect.w >= 16.0f && (is_selected || is_hovered || left_hot || right_hot)) {
                        Color4 lc = left_hot ? COL_TEXT : Color4{base_c.r, base_c.g, base_c.b, is_selected ? 0.85f : 0.45f};
                        Color4 rc = right_hot ? COL_TEXT : Color4{base_c.r, base_c.g, base_c.b, is_selected ? 0.85f : 0.45f};
                        fill_rounded_rect(cap_rect.x + 2.0f, cap_rect.y + 3.5f, left_hot ? 3.5f : 2.2f, cap_rect.h - 7.0f, 1.5f, lc);
                        fill_rounded_rect(cap_rect.x + cap_rect.w - (right_hot ? 5.5f : 4.2f), cap_rect.y + 3.5f,
                                          right_hot ? 3.5f : 2.2f, cap_rect.h - 7.0f, 1.5f, rc);
                    }

                    if (sy.vibrato_depth_cents > 0.5f && cap_w > 22.0f) {
                        float depth_c = sy.vibrato_depth_cents;
                        float rate_hz = std::clamp(sy.vibrato_rate_hz, 3.5f, 8.0f);
                        float dur_sec = static_cast<float>(std::max(0.10, sy.duration_beats * spb));
                        float amp_px = std::clamp((depth_c / 50.0f) * (cap_h * 0.30f), 1.4f, cap_h * 0.34f);
                        float cycles = std::clamp(dur_sec * rate_hz, 1.5f, 9.0f);
                        glLineWidth(1.5f);
                        glColor4f(COL_TEXT.r, COL_TEXT.g, COL_TEXT.b, 0.58f);
                        glBegin(GL_LINE_STRIP);
                        int steps = std::min(56, std::max(12, static_cast<int>(cap_w / 2.8f)));
                        for (int k = 0; k <= steps; ++k) {
                            float u = static_cast<float>(k) / static_cast<float>(std::max(1, steps));
                            glVertex2f(x0 + 5.0f + u * (cap_w - 10.0f),
                                       cy + std::sin(u * cycles * 6.2831853f) * amp_px);
                        }
                        glEnd();
                    }
                }

                // Queue FULL UNTRUNCATED sheet-music lyric label BELOW the note bar (or inline edit box!)
                if (is_editing_this) {
                    sg_edit_rect_ = {cap_rect.x, cap_rect.y - 2.0f, std::max(cap_rect.w, 114.0f), cap_rect.h + 4.0f};
                    fill_rounded_rect(sg_edit_rect_.x, sg_edit_rect_.y, sg_edit_rect_.w, sg_edit_rect_.h, 5.0f, {0.05f, 0.09f, 0.14f, 0.98f});
                    stroke_rect(sg_edit_rect_.x, sg_edit_rect_.y, sg_edit_rect_.w, sg_edit_rect_.h, COL_CYAN, 2.0f);
                    bool blink = ((SDL_GetTicks() / 420u) & 1u) == 0u;
                    std::string disp = sg_edit_buf_ + (blink ? "|" : "");
                    draw_text(truncate_to_width(disp, sg_edit_rect_.w - 10.0f, true, true),
                              sg_edit_rect_.x + 6.0f, sg_edit_rect_.y + 6.0f, COL_TEXT, true, true);
                } else if ((!sy.text.empty() || !sy.display_text.empty()) && (cap_rect.x + cap_rect.w) > grid.x + 2.0f && cap_rect.x < (grid.x + grid.w - 2.0f)) {
                    std::string pill_lbl = format_pitch_pill_syllable(ph, static_cast<size_t>(si));
                    if (!pill_lbl.empty()) {
                        bool is_bold_lbl = (sy.stress == 1 || is_now || is_selected);
                        SheetLyricLabelInput li;
                        li.phrase_idx = pi;
                        li.syl_idx = si;
                        li.text = std::move(pill_lbl);
                        li.note_x0 = cap_rect.x;
                        li.note_x1 = cap_rect.x + cap_rect.w;
                        li.note_top_y = cap_rect.y;
                        li.note_bottom_y = cap_rect.y + cap_rect.h;
                        li.text_w = measure_text_w(li.text, true, is_bold_lbl);
                        li.text_h = 15.0f;
                        li.stressed = (sy.stress == 1 || is_selected);
                        li.active = is_now;
                        below_label_inputs.push_back(std::move(li));
                        below_label_accents.push_back(base_c);
                    }
                }

                // Subtle chord-interval badge ("R", "3", "5", "7", "9", "#4") on held (>=1.0b) pitch pills
                if (sy.duration_beats >= 1.0 && cap_rect.w >= 46.0f && !session_->chords_by_bar.empty()) {
                    int bar_num = (static_cast<int>(std::floor(std::max(0.0, sy.p_center_beat))) / 4) + 1;
                    std::string iv_lbl = format_chord_interval_badge(
                        sy.midi_pitch, sy.duration_beats, bar_num, session_->chords_by_bar);
                    if (!iv_lbl.empty()) {
                        float iw = measure_text_w(iv_lbl, true, true) + 7.0f;
                        float ix = cap_rect.x + cap_rect.w - iw - 5.0f;
                        float iy = cap_rect.y + (cap_rect.h - 13.0f) * 0.5f;
                        if (ix > cap_rect.x + 6.0f) {
                            fill_rounded_rect(ix, iy, iw, 13.0f, 3.5f, {0.06f, 0.10f, 0.16f, 0.82f});
                            stroke_rounded_rect(ix, iy, iw, 13.0f, 3.5f, {base_c.r, base_c.g, base_c.b, 0.50f}, 0.8f);
                            draw_text(iv_lbl, ix + 3.5f, iy + 0.5f, {0.82f, 0.94f, 1.00f, 0.95f}, true, true);
                        }
                    }
                }

                // Queue Live Floating Edit Tooltip (`Bar 9.3.0 · D3 · 1.25b`) for dragged anchor or demo selection!
                bool show_tip = (sg_drag_mode_ >= 1 && sg_drag_mode_ <= 3 && sg_drag_anchor_ == this_ref) ||
                                (sg_show_demo_tooltip_ && !sg_selected_notes_.empty() && sg_selected_notes_.front() == this_ref);
                if (show_tip) {
                    int mi = static_cast<int>(std::round(sy.midi_pitch));
                    const bool mod_m = (session_->vocal_profile.volume_preference == "house_friendly_moderate");
                    const int cap_lo_m = mod_m ? session_->vocal_profile.moderate_ceiling_midi : session_->vocal_profile.sweet_ceiling_midi;
                    const int cap_hi_m = mod_m ? session_->vocal_profile.belt_ceiling_midi : session_->vocal_profile.hard_ceiling_midi;
                    tooltip.active = true;
                    tooltip.x = cap_rect.x;
                    tooltip.y = cap_rect.y - 26.0f;
                    tooltip.col = (mi >= cap_hi_m) ? COL_ROSE : (mi > cap_lo_m ? COL_AMBER : COL_CYAN);
                    tooltip.text = format_edit_tooltip(sy.p_center_beat, sy.midi_pitch, sy.duration_beats);
                    if (sg_selected_notes_.size() > 1) {
                        tooltip.text += " · " + std::to_string(sg_selected_notes_.size()) + " sel";
                    }
                }

                if (sy.breath_after_beats >= 0.25f) {
                    float bx = x1 + 8.0f;
                    float by = cy;
                    glColor4f(COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.92f);
                    glBegin(GL_POLYGON);
                    glVertex2f(bx, by - 6.0f);
                    glVertex2f(bx + 6.0f, by);
                    glVertex2f(bx, by + 6.0f);
                    glVertex2f(bx - 6.0f, by);
                    glEnd();
                }
            }
        }

        // Draw live amber Slicer razor cut line when hovering a note pill in Slicer mode
        if (editor_tool_ == PianoRollTool::Slicer && !ctrl_held_ && sg_hover_note_.phrase_idx >= 0 && sg_drag_mode_ == 0) {
            const auto& hph = active_layer->phrases[static_cast<size_t>(sg_hover_note_.phrase_idx)];
            const auto& hsy = hph.syllables[static_cast<size_t>(sg_hover_note_.syl_idx)];
            double s0 = hsy.p_center_beat;
            double s1 = s0 + std::max(0.125, hsy.duration_beats);
            double cb = std::clamp(snap_beat_value(x_to_beat(mouse_x_), eff_snap), s0 + 0.0625, s1 - 0.0625);
            float rz_x = beat_to_x(cb);
            float rz_y = sg_midi_to_y((hsy.midi_pitch > 12.0f) ? hsy.midi_pitch : 57.0f);
            draw_line(rz_x, rz_y - cap_h * 0.85f, rz_x, rz_y + cap_h * 0.85f, COL_AMBER, 2.2f);
            fill_circle(rz_x, rz_y - cap_h * 0.85f, 3.2f, COL_AMBER, 10);
        }

        // Draw translucent cyan Marquee Selection Box if dragging on empty grid
        if (sg_drag_mode_ == 4) {
            float mx = std::min(sg_marquee_x0_, sg_marquee_x1_);
            float my = std::min(sg_marquee_y0_, sg_marquee_y1_);
            float mw = std::fabs(sg_marquee_x1_ - sg_marquee_x0_);
            float mh = std::fabs(sg_marquee_y1_ - sg_marquee_y0_);
            if (mw > 3.0f || mh > 3.0f) {
                fill_rounded_rect(mx, my, mw, mh, 4.0f, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.14f});
                stroke_rounded_rect(mx, my, mw, mh, 4.0f, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.85f}, 1.35f);
            }
        }

        // Pass 2: Render Sheet-Music Below-Note Lyric Labels (ZERO ".." truncation + Smart Anti-Overlap Stagger!)
        std::vector<SheetLyricLabelPlacement> lyric_placements;
        if (!below_label_inputs.empty()) {
            lyric_placements = layout_sheet_music_lyric_labels(
                below_label_inputs, grid.x, grid.x + grid.w, grid.y, grid.y + grid.h,
                18.0f, 4.5f, 3.0f);
            const auto& placements = lyric_placements;

            auto accent_for = [&](int pi, int si) -> Color4 {
                for (size_t k = 0; k < below_label_inputs.size(); ++k) {
                    if (below_label_inputs[k].phrase_idx == pi && below_label_inputs[k].syl_idx == si) {
                        return below_label_accents[k];
                    }
                }
                return COL_CYAN;
            };

            for (const auto& p : placements) {
                if (!p.needs_leader) continue;
                Color4 ac = p.active ? COL_EMERALD : accent_for(p.phrase_idx, p.syl_idx);
                Color4 lc = {ac.r, ac.g, ac.b, p.active ? 0.80f : 0.46f};
                if (!p.placed_above) {
                    draw_line(p.anchor_x, p.anchor_y + 1.0f, p.anchor_x, p.pill_y - 1.0f, lc, 1.0f);
                    fill_circle(p.anchor_x, p.anchor_y + 1.0f, 1.6f, lc, 8);
                } else {
                    draw_line(p.anchor_x, p.note_top_y - 1.0f, p.anchor_x, p.pill_y + p.pill_h + 1.0f, lc, 1.0f);
                    fill_circle(p.anchor_x, p.note_top_y - 1.0f, 1.6f, lc, 8);
                }
            }

            for (const auto& p : placements) {
                Color4 ac = accent_for(p.phrase_idx, p.syl_idx);
                Color4 bg = p.active ? Color4{0.05f, 0.19f, 0.21f, 0.95f}
                                     : Color4{0.045f, 0.056f, 0.082f, 0.90f};
                Color4 bd = p.active ? Color4{0.18f, 0.96f, 0.84f, 0.86f}
                                     : Color4{ac.r * 0.52f + 0.14f, ac.g * 0.52f + 0.16f, ac.b * 0.52f + 0.22f, 0.52f};
                Color4 tc = p.active ? Color4{0.20f, 0.99f, 0.88f, 1.0f}
                                     : (p.stressed ? COL_TEXT : COL_TEXT_SUB);

                fill_rounded_rect(p.pill_x, p.pill_y, p.pill_w, p.pill_h, 4.0f, bg);
                stroke_rounded_rect(p.pill_x, p.pill_y, p.pill_w, p.pill_h, 4.0f, bd, p.active ? 1.25f : 0.9f);
                draw_text(p.text, p.text_x, p.text_y, tc, true, p.stressed || p.active);

                RectF lbl_r{p.pill_x, p.pill_y, p.pill_w, p.pill_h};
                if (!is_select_open() && !sg_ctx_menu_open_ && !sg_edit_lyric_active_ &&
                    mouse_double_clicked_ && lbl_r.contains(mouse_x_, mouse_y_)) {
                    if (p.phrase_idx >= 0 && p.phrase_idx < static_cast<int>(active_layer->phrases.size())) {
                        const auto& eph = active_layer->phrases[static_cast<size_t>(p.phrase_idx)];
                        if (p.syl_idx >= 0 && p.syl_idx < static_cast<int>(eph.syllables.size())) {
                            sg_drag_mode_ = 0;
                            sg_edit_lyric_active_ = true;
                            sg_edit_phrase_idx_ = p.phrase_idx;
                            sg_edit_syl_idx_ = p.syl_idx;
                            sg_edit_buf_ = eph.syllables[static_cast<size_t>(p.syl_idx)].text;
                            sg_edit_rect_ = {p.pill_x, p.pill_y - 2.0f, std::max(p.pill_w, 114.0f), p.pill_h + 6.0f};
                            sg_selected_notes_ = {{p.phrase_idx, p.syl_idx}};
                            if (window_) SDL_StartTextInput(window_);
                            clicked_edit_box = true;
                        }
                    }
                }
            }
        }

        // Render Live Floating Edit Tooltip cleanly on top — nudge clear of placed lyric pills!
        if (tooltip.active) {
            float tw = measure_text_w(tooltip.text, true, true) + 16.0f;
            float th = 22.0f;
            float tx = std::clamp(tooltip.x, grid.x + 6.0f, std::max(grid.x + 6.0f, grid.x + grid.w - tw - 6.0f));
            float ty = std::clamp(tooltip.y, grid.y + 24.0f, grid.y + grid.h - th - 6.0f);
            auto hits_lyric = [&](float cand_y) -> bool {
                for (const auto& lp : lyric_placements) {
                    if (tx < lp.pill_x + lp.pill_w + 3.0f && tx + tw > lp.pill_x - 3.0f &&
                        cand_y < lp.pill_y + lp.pill_h + 2.0f && cand_y + th > lp.pill_y - 2.0f) {
                        return true;
                    }
                }
                return false;
            };
            if (hits_lyric(ty)) {
                const float offsets[6] = {-26.0f, -50.0f, 46.0f, 70.0f, -74.0f, 94.0f};
                for (float off : offsets) {
                    float cy = std::clamp(tooltip.y + off, grid.y + 24.0f, grid.y + grid.h - th - 6.0f);
                    if (!hits_lyric(cy)) { ty = cy; break; }
                }
            }
            draw_shadow_rect(tx, ty, tw, th, 6.0f, 6.0f, 0.40f);
            fill_rounded_rect(tx, ty, tw, th, 6.0f, {0.06f, 0.085f, 0.13f, 0.97f});
            stroke_rounded_rect(tx, ty, tw, th, 6.0f, tooltip.col, 1.35f);
            draw_text(tooltip.text, tx + 8.0f, ty + 4.0f, tooltip.col, true, true);
        }
    }

    // Vertical Glowing Playhead (drawn only when inside visible grid window!)
    if (playhead_visible) {
        draw_line(playhead_x, grid.y, playhead_x, grid.y + grid.h, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.92f}, 2.2f);
        fill_rect(playhead_x - 4.0f, grid.y, 8.0f, 6.0f, COL_CYAN);
    }

    // Real-Time MPM Pitch Ribbon + Leading Arrow + Tolerance Halo
    if (audio_) {
        PitchSample trail[RealtimePitchTracker::TRAIL_CAP];
        size_t n_tr = audio_->pitch_tracker().read_trail(trail, RealtimePitchTracker::TRAIL_CAP);
        const float tol_c = std::max(15.0f, vg.tolerance_cents);

        auto color_for_cents = [&](float abs_c, bool vib_t) -> Color4 {
            float green_tol = vib_t ? std::max(tol_c, 50.0f) : tol_c;
            if (abs_c <= green_tol) return COL_EMERALD;
            if (abs_c <= 75.0f) return COL_AMBER;
            return COL_ROSE;
        };

        glLineWidth(3.2f);
        for (size_t i = 1; i < n_tr; ++i) {
            const auto& a = trail[i - 1];
            const auto& b = trail[i];
            if (a.midi <= 24.0f || b.midi <= 24.0f || std::fabs(b.midi - a.midi) > 4.0f) continue;
            if (b.beat < beat_left || a.beat > now_beat + 0.1) continue;
            float x0 = beat_to_x(a.beat);
            float x1 = beat_to_x(b.beat);
            if (x1 < x0 || (x1 - x0) > 60.0f) continue;
            float err_c = (active_target_midi > 12.0f) ? std::fabs((b.midi - active_target_midi) * 100.0f) : 0.0f;
            Color4 c = (active_target_midi > 12.0f) ? color_for_cents(err_c, active_target_vib) : COL_CYAN;
            draw_line(x0, sg_midi_to_y(a.midi), x1, sg_midi_to_y(b.midi), c, 3.2f);
        }

        PitchSample live = audio_->pitch_tracker().latest_pitch();
        if (live.midi > 24.0f && live.confidence > 0.45f) {
            float ly = sg_midi_to_y(live.midi);
            float signed_c = (active_target_midi > 12.0f) ? ((live.midi - active_target_midi) * 100.0f) : 0.0f;
            Color4 lc = (active_target_midi > 12.0f) ? color_for_cents(std::fabs(signed_c), active_target_vib) : COL_CYAN;

            glColor4f(lc.r, lc.g, lc.b, 1.0f);
            glBegin(GL_TRIANGLES);
            glVertex2f(playhead_x + 11.0f, ly);
            glVertex2f(playhead_x - 3.0f, ly - 7.0f);
            glVertex2f(playhead_x - 3.0f, ly + 7.0f);
            glEnd();

            if (active_target_midi > 12.0f && std::fabs(signed_c) > tol_c) {
                const char* nudge = (signed_c < 0.0f) ? "^ UP" : "v DOWN";
                draw_text(nudge, playhead_x + 15.0f, ly - 7.0f, lc, true, true);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Visual Pre-Roll Count-In Banner (`4 / 3 / 2 / 1` + "BREATHE & READY")
    // -----------------------------------------------------------------------
    float hud_top_y = grid.y + 10.0f;
    const bool show_preroll_hud = audio_ && (audio_->bw_pre_roll() || audio_->is_counting_in());
    if (show_preroll_hud) {
        int countdown = 4;
        if (audio_->is_counting_in()) {
            countdown = std::clamp(4 - audio_->count_in_beat_index(), 1, 4);
        } else {
            int mod4 = ((static_cast<int>(std::floor(now_beat)) % 4) + 4) % 4;
            countdown = std::clamp(4 - mod4, 1, 4);
        }
        float bw = 356.0f, bh = 58.0f;
        RectF br{grid.x + (grid.w - bw) * 0.5f, hud_top_y, bw, bh};
        fill_rounded_rect(br.x, br.y, br.w, br.h, 8.0f, {0.05f, 0.11f, 0.16f, 0.94f});
        Color4 bc = (countdown == 1) ? COL_EMERALD : COL_CYAN;
        stroke_rect(br.x, br.y, br.w, br.h, bc, 2.2f);

        // Big beat pulse badge on left
        RectF num_box{br.x + 10.0f, br.y + 7.0f, 44.0f, 44.0f};
        fill_rounded_rect(num_box.x, num_box.y, num_box.w, num_box.h, 6.0f, {bc.r * 0.28f, bc.g * 0.28f, bc.b * 0.28f, 0.96f});
        stroke_rect(num_box.x, num_box.y, num_box.w, num_box.h, bc, 1.8f);
        std::string nstr = std::to_string(countdown);
        draw_text(nstr, num_box.x + (num_box.w - measure_text_w(nstr, false, true)) * 0.5f, num_box.y + 13.0f, COL_TEXT, false, true);

        draw_text("BREATHE & READY", br.x + 66.0f, br.y + 11.0f, bc, false, true);
        std::string csub = audio_->pre_roll_click_enabled()
            ? "Pre-Roll Count-In · Click ON (1200/880 Hz)"
            : "Pre-Roll Count-In · Visual Only (Click OFF)";
        draw_text(csub, br.x + 66.0f, br.y + 34.0f, COL_TEXT_DIM, true, false);
        hud_top_y += bh + 8.0f;
    }

    // -----------------------------------------------------------------------
    // Incoming Punch-In Lead-In Banner (`0.1..4.0` beats before redo bracket!)
    // -----------------------------------------------------------------------
    {
        const PhraseAuditOverlay* upcoming = nullptr;
        double best_dist = 999.0;
        for (const auto& ov : ovs) {
            if (ov.verdict == "KEEP") continue;
            double dist = ov.start_beat - now_beat;
            if (dist >= 0.1 && dist <= 4.0 && dist < best_dist) {
                best_dist = dist;
                upcoming = &ov;
            }
        }
        if (upcoming) {
            char pbuf[160];
            std::snprintf(pbuf, sizeof(pbuf), "PUNCH-IN IN %.1f BEATS · %s",
                          best_dist, upcoming->short_cue.c_str());
            float pw = std::min(grid.w - 40.0f, measure_text_w(pbuf, true, true) + 28.0f);
            RectF pr{grid.x + (grid.w - pw) * 0.5f, hud_top_y, pw, 28.0f};
            fill_rounded_rect(pr.x, pr.y, pr.w, pr.h, 6.0f, {0.20f, 0.13f, 0.03f, 0.94f});
            stroke_rect(pr.x, pr.y, pr.w, pr.h, COL_AMBER, 1.8f);
            draw_text(truncate_to_width(pbuf, pr.w - 16.0f, true, true), pr.x + 12.0f, pr.y + 7.0f, COL_AMBER, true, true);
        }
    }

    // Floating Post-Take Coach Toast (bottom-right of highway, auto-dismisses after 8.5s)
    {
        std::string toast_now;
        {
            std::lock_guard<std::mutex> tlk(toast_mutex_);
            if (!coach_toast_.empty() && SDL_GetTicks() < coach_toast_until_ms_) {
                toast_now = coach_toast_;
            }
        }
        if (!toast_now.empty()) {
            float tw = std::min(grid.w - 30.0f, measure_text_w(toast_now, true, true) + 24.0f);
            RectF tr{grid.x + grid.w - tw - 14.0f, grid.y + grid.h - 36.0f, tw, 26.0f};
            fill_rounded_rect(tr.x, tr.y, tr.w, tr.h, 5.0f, {0.06f, 0.14f, 0.14f, 0.96f});
            stroke_rect(tr.x, tr.y, tr.w, tr.h, COL_EMERALD, 1.4f);
            draw_text(truncate_to_width(toast_now, tr.w - 16.0f, true, true), tr.x + 10.0f, tr.y + 6.0f, COL_TEXT, true, true);
        }
    }

    pop_clip(); // End Pitch Highway clip

    // -----------------------------------------------------------------------
    // 3. Single-Click Note Properties Strip (36 px docked bottom bar when note(s) selected)
    // -----------------------------------------------------------------------
    if (prop_strip_h > 0.0f && active_layer && !sg_selected_notes_.empty()) {
        fill_rounded_rect_grad(prop_strip.x, prop_strip.y, prop_strip.w, prop_strip.h, 0.0f,
                               {0.080f, 0.094f, 0.128f, 1.0f}, {0.064f, 0.074f, 0.100f, 1.0f});
        draw_line(prop_strip.x, prop_strip.y + 0.5f, prop_strip.x + prop_strip.w, prop_strip.y + 0.5f,
                  {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.42f}, 1.0f);

        GuideNoteRef pri = sg_selected_notes_.front();
        bool pri_ok = (pri.phrase_idx >= 0 && pri.phrase_idx < static_cast<int>(active_layer->phrases.size()));
        if (pri_ok) {
            auto& pph = active_layer->phrases[static_cast<size_t>(pri.phrase_idx)];
            pri_ok = (pri.syl_idx >= 0 && pri.syl_idx < static_cast<int>(pph.syllables.size()));
        }
        if (pri_ok) {
            auto& pph = active_layer->phrases[static_cast<size_t>(pri.phrase_idx)];
            auto& psy = pph.syllables[static_cast<size_t>(pri.syl_idx)];
            const bool strip_can_hit = !modal_overlay_open() && !suppress_mouse_until_release_;
            const float sy_y = prop_strip.y + 6.0f;
            const float sh = 24.0f;
            const float floor_m = static_cast<float>(session_->vocal_profile.floor_midi);
            const float hard_cap = static_cast<float>(session_->vocal_profile.hard_ceiling_midi);
            const float prop_px_per_b = grid.w / static_cast<float>(std::max(0.25, win_beats));
            const double eff_snap = resolve_snap_beats(prop_px_per_b);
            float sx = prop_strip.x + 12.0f;

            // 1) Lyric Word Box (single-click inline edit; Enter commits incl. multi-word, Tab advances!)
            draw_text("WORD", sx, sy_y + 5.0f, COL_TEXT_DIM, true, true);
            sx += 40.0f;
            RectF word_r{sx, sy_y, 168.0f, sh};
            bool editing_pri = (sg_edit_lyric_active_ &&
                                sg_edit_phrase_idx_ == pri.phrase_idx &&
                                sg_edit_syl_idx_ == pri.syl_idx);
            bool word_hov = strip_can_hit && word_r.contains(mouse_x_, mouse_y_);
            fill_rounded_rect(word_r.x, word_r.y, word_r.w, word_r.h, 6.0f,
                              editing_pri ? Color4{0.05f, 0.10f, 0.16f, 0.98f}
                                          : (word_hov ? COL_CARD_HI : COL_CARD));
            stroke_rounded_rect(word_r.x, word_r.y, word_r.w, word_r.h, 6.0f,
                                editing_pri ? COL_CYAN : (word_hov ? COL_BORDER_HI : COL_BORDER),
                                editing_pri ? 1.6f : 1.0f);
            bool blink = ((SDL_GetTicks() / 420u) & 1u) == 0u;
            std::string w_disp = editing_pri
                ? (sg_edit_buf_ + (blink ? "|" : ""))
                : (psy.text.empty() ? "word..." : psy.text);
            draw_text(truncate_to_width(w_disp, word_r.w - 14.0f, true, editing_pri),
                      word_r.x + 8.0f, word_r.y + 5.0f,
                      editing_pri ? COL_TEXT : (psy.text.empty() ? COL_TEXT_DIM : COL_TEXT),
                      true, editing_pri);
            if (word_hov && mouse_just_pressed_) {
                if (!editing_pri) {
                    if (sg_edit_lyric_active_) commit_sg_lyric_edit_locked(false);
                    sg_edit_lyric_active_ = true;
                    sg_edit_is_new_note_ = false;
                    sg_edit_phrase_idx_ = pri.phrase_idx;
                    sg_edit_syl_idx_ = pri.syl_idx;
                    sg_edit_buf_ = psy.text;
                    sg_edit_rect_ = word_r;
                    if (window_) SDL_StartTextInput(window_);
                }
                clicked_edit_box = true;
            }
            sx += word_r.w + 6.0f;

            // 2) + Word button (inserts editable note right after selected note & focuses typing!)
            RectF add_r{sx, sy_y, 64.0f, sh};
            if (draw_button("sg_prop_add_word", add_r, "+ Word", false, COL_EMERALD, true, strip_can_hit)) {
                double insert_b = psy.p_center_beat + std::max(0.25, psy.duration_beats);
                float insert_m = (psy.midi_pitch > 12.0f) ? psy.midi_pitch : 57.0f;
                if (sg_edit_lyric_active_) commit_sg_lyric_edit_locked(false);
                sg_undo_stack_.push(session_->vocal_guide);
                GuideNoteRef added = guide_add_note(*active_layer, insert_b, 0.5, insert_m, "la", eff_snap);
                if (added.phrase_idx >= 0) {
                    sg_selected_notes_ = {added};
                    sg_edit_lyric_active_ = true;
                    sg_edit_is_new_note_ = true;
                    sg_edit_phrase_idx_ = added.phrase_idx;
                    sg_edit_syl_idx_ = added.syl_idx;
                    sg_edit_buf_ = "la";
                    sg_edit_rect_ = word_r;
                    if (window_) SDL_StartTextInput(window_);
                    if (audio_) queue_tone_preview(insert_m, "AH", 200);
                    mark_sg_phrase_dirty(added.phrase_idx);
                    sg_dirty_since_ms_ = 0u;
                    sg_chart_dirty_ = true;
                    clicked_edit_box = true;
                    set_status("Added word note — type lyric(s) & press Enter (Ctrl+Z to undo).");
                }
            }
            sx += add_r.w + 12.0f;

            // Divider
            draw_line(sx - 6.0f, sy_y + 3.0f, sx - 6.0f, sy_y + sh - 3.0f, {0.26f, 0.30f, 0.38f, 0.55f}, 1.0f);

            // Re-fetch primary note after potential + Word insertion
            if (pri.phrase_idx < static_cast<int>(active_layer->phrases.size()) &&
                pri.syl_idx < static_cast<int>(active_layer->phrases[static_cast<size_t>(pri.phrase_idx)].syllables.size())) {
                auto& csy = active_layer->phrases[static_cast<size_t>(pri.phrase_idx)]
                                .syllables[static_cast<size_t>(pri.syl_idx)];

                // 3) Pitch badge + [-] / [+] semitone nudge buttons
                auto apply_nudge = [&](float delta_st) {
                    sg_undo_stack_.push(session_->vocal_guide);
                    float orig_m = (csy.midi_pitch > 12.0f) ? csy.midi_pitch : 57.0f;
                    for (const auto& r : sg_selected_notes_) {
                        if (r.phrase_idx >= 0 && r.phrase_idx < static_cast<int>(active_layer->phrases.size())) {
                            auto& nph = active_layer->phrases[static_cast<size_t>(r.phrase_idx)];
                            if (r.syl_idx >= 0 && r.syl_idx < static_cast<int>(nph.syllables.size())) {
                                auto& nsy = nph.syllables[static_cast<size_t>(r.syl_idx)];
                                if (nsy.midi_pitch > 12.0f) {
                                    nsy.midi_pitch = std::clamp(std::round(nsy.midi_pitch + delta_st), floor_m, hard_cap);
                                }
                            }
                        }
                    }
                    float new_m = csy.midi_pitch;
                    if (audio_ && new_m > 12.0f) {
                        queue_sg_preview(pri.phrase_idx, pri.syl_idx, new_m, orig_m);
                    }
                    mark_sg_selected_phrases_dirty();
                    sg_chart_dirty_ = true;
                };
                if (draw_button("sg_prop_pm", {sx, sy_y, 26.0f, sh}, "-", false, COL_CYAN, true, strip_can_hit)) {
                    apply_nudge(-1.0f);
                }
                sx += 30.0f;
                int pm = static_cast<int>(std::round((csy.midi_pitch > 12.0f) ? csy.midi_pitch : 57.0f));
                char pbuf[16];
                std::snprintf(pbuf, sizeof(pbuf), "%s%d", note_name_pc(pm), (pm / 12) - 1);
                const bool mod_m = (session_->vocal_profile.volume_preference == "house_friendly_moderate");
                const int cap_lo = mod_m ? session_->vocal_profile.moderate_ceiling_midi : session_->vocal_profile.sweet_ceiling_midi;
                const int cap_hi = mod_m ? session_->vocal_profile.belt_ceiling_midi : session_->vocal_profile.hard_ceiling_midi;
                Color4 pcol = (pm >= cap_hi) ? COL_ROSE : (pm > cap_lo ? COL_AMBER : COL_CYAN);
                RectF pbadge{sx, sy_y, 44.0f, sh};
                fill_rounded_rect(pbadge.x, pbadge.y, pbadge.w, pbadge.h, 6.0f,
                                  {pcol.r * 0.18f, pcol.g * 0.18f, pcol.b * 0.18f, 0.96f});
                stroke_rounded_rect(pbadge.x, pbadge.y, pbadge.w, pbadge.h, 6.0f, {pcol.r, pcol.g, pcol.b, 0.72f}, 1.0f);
                float pbw = measure_text_w(pbuf, true, true);
                draw_text(pbuf, pbadge.x + (pbadge.w - pbw) * 0.5f, pbadge.y + 5.0f, pcol, true, true);
                sx += 48.0f;
                if (draw_button("sg_prop_pp", {sx, sy_y, 26.0f, sh}, "+", false, COL_CYAN, true, strip_can_hit)) {
                    apply_nudge(1.0f);
                }
                sx += 36.0f;

                draw_line(sx - 5.0f, sy_y + 3.0f, sx - 5.0f, sy_y + sh - 3.0f, {0.26f, 0.30f, 0.38f, 0.55f}, 1.0f);

                // 4) Vibrato toggle + Vib Depth slider (0..50 ct) + Vib Rate slider (4.0..7.5 Hz)
                bool vib_on = (csy.vibrato_depth_cents > 0.5f);
                if (draw_button("sg_prop_vib", {sx, sy_y, 66.0f, sh}, "Vibrato", vib_on, COL_VIOLET, true, strip_can_hit)) {
                    sg_undo_stack_.push(session_->vocal_guide);
                    bool next_v = !vib_on;
                    for (const auto& r : sg_selected_notes_) {
                        if (r.phrase_idx >= 0 && r.phrase_idx < static_cast<int>(active_layer->phrases.size())) {
                            auto& nph = active_layer->phrases[static_cast<size_t>(r.phrase_idx)];
                            if (r.syl_idx >= 0 && r.syl_idx < static_cast<int>(nph.syllables.size())) {
                                auto& nsy = nph.syllables[static_cast<size_t>(r.syl_idx)];
                                nsy.vibrato_target = next_v;
                                nsy.vibrato_depth_cents = next_v ? 14.0f : 0.0f;
                                if (next_v) nsy.vibrato_rate_hz = std::clamp(nsy.vibrato_rate_hz, 4.0f, 7.5f);
                            }
                        }
                    }
                    mark_sg_selected_phrases_dirty();
                    sg_chart_dirty_.store(true, std::memory_order_release);
                }
                sx += 74.0f;

                float d_val = (csy.vibrato_depth_cents > 0.5f)
                    ? std::clamp(csy.vibrato_depth_cents, 0.0f, 50.0f)
                    : 0.0f;
                bool d_start = false, d_rel = false;
                if (draw_strip_slider("sg_vib_depth", {sx, sy_y, 152.0f, sh}, "Depth",
                                      d_val, 0.0f, 50.0f, "%.0fct", COL_VIOLET, strip_can_hit, d_start, d_rel)) {
                    if (d_start) sg_undo_stack_.push(session_->vocal_guide);
                    for (const auto& r : sg_selected_notes_) {
                        if (r.phrase_idx >= 0 && r.phrase_idx < static_cast<int>(active_layer->phrases.size())) {
                            auto& nph = active_layer->phrases[static_cast<size_t>(r.phrase_idx)];
                            if (r.syl_idx >= 0 && r.syl_idx < static_cast<int>(nph.syllables.size())) {
                                auto& nsy = nph.syllables[static_cast<size_t>(r.syl_idx)];
                                nsy.vibrato_depth_cents = d_val;
                                nsy.vibrato_target = (d_val > 0.5f);
                            }
                        }
                    }
                    sg_vib_slider_dirty_ = true;
                    sg_chart_dirty_ = true;
                }
                sx += 162.0f;

                float r_val = std::clamp(csy.vibrato_rate_hz, 4.0f, 7.5f);
                bool r_start = false, r_rel = false;
                if (draw_strip_slider("sg_vib_rate", {sx, sy_y, 146.0f, sh}, "Rate",
                                      r_val, 4.0f, 7.5f, "%.1fHz", COL_VIOLET, strip_can_hit, r_start, r_rel)) {
                    if (r_start) sg_undo_stack_.push(session_->vocal_guide);
                    for (const auto& r : sg_selected_notes_) {
                        if (r.phrase_idx >= 0 && r.phrase_idx < static_cast<int>(active_layer->phrases.size())) {
                            auto& nph = active_layer->phrases[static_cast<size_t>(r.phrase_idx)];
                            if (r.syl_idx >= 0 && r.syl_idx < static_cast<int>(nph.syllables.size())) {
                                nph.syllables[static_cast<size_t>(r.syl_idx)].vibrato_rate_hz = r_val;
                            }
                        }
                    }
                    sg_vib_slider_dirty_ = true;
                    sg_chart_dirty_ = true;
                }
                sx += 156.0f;

                draw_line(sx - 5.0f, sy_y + 3.0f, sx - 5.0f, sy_y + sh - 3.0f, {0.26f, 0.30f, 0.38f, 0.55f}, 1.0f);

                // 5) Accent toggle pill (`sy.stress`)
                bool acc_on = (csy.stress != 0);
                if (draw_button("sg_prop_accent", {sx, sy_y, 62.0f, sh}, "Accent", acc_on, COL_AMBER, true, strip_can_hit)) {
                    sg_undo_stack_.push(session_->vocal_guide);
                    int next_st = acc_on ? 0 : 1;
                    for (const auto& r : sg_selected_notes_) {
                        if (r.phrase_idx >= 0 && r.phrase_idx < static_cast<int>(active_layer->phrases.size())) {
                            auto& nph = active_layer->phrases[static_cast<size_t>(r.phrase_idx)];
                            if (r.syl_idx >= 0 && r.syl_idx < static_cast<int>(nph.syllables.size())) {
                                nph.syllables[static_cast<size_t>(r.syl_idx)].stress = next_st;
                            }
                        }
                    }
                    mark_sg_selected_phrases_dirty();
                    sg_chart_dirty_ = true;
                }

                if (sg_selected_notes_.size() > 1) {
                    std::string cnt = std::to_string(sg_selected_notes_.size()) + " notes sel";
                    float cw = measure_text_w(cnt, true, true);
                    if (prop_strip.x + prop_strip.w - cw - 14.0f > sx + 72.0f) {
                        draw_text(cnt, prop_strip.x + prop_strip.w - cw - 14.0f, sy_y + 5.0f, COL_CYAN, true, true);
                    }
                }
            }
        }
    }

    if (sg_edit_lyric_active_ && mouse_just_pressed_ && !clicked_edit_box &&
        !modal_overlay_open() && !suppress_mouse_until_release_) {
        commit_sg_lyric_edit_locked(false);
    }

    pop_clip();
}

void WorkbenchUI::render_swipe_comp(RectF area) {
    fill_rect(area.x, area.y, area.w, area.h, COL_BG);
    push_clip(area.x, area.y, area.w, area.h);

    if (session_->takes.empty()) {
        std::string h = "LOAD MULTIPLE TAKES TO SWIPE-COMP YOUR BEST MASTER VOCAL OR GUITAR";
        draw_text(h, area.x + (area.w - measure_text_w(h, false, true)) * 0.5f, area.y + area.h * 0.45f, COL_EMERALD, false, true);
        pop_clip();
        return;
    }

    draw_loop_overlay(area);

    // 1. Pinned Top MASTER COMP Lane (94 px tall)
    RectF comp_lane{area.x + 6.0f, area.y + 6.0f, area.w - 12.0f, 94.0f};
    fill_rounded_rect(comp_lane.x, comp_lane.y, comp_lane.w, comp_lane.h, 6.0f, {0.068f, 0.118f, 0.110f, 1.0f});
    stroke_rect(comp_lane.x, comp_lane.y, comp_lane.w, comp_lane.h, COL_EMERALD, 1.8f);

    for (int si = 0; si < static_cast<int>(session_->comp_slices.size()); ++si) {
        const auto& sl = session_->comp_slices[si];
        float x0 = sample_to_x(sl.start_sample, area);
        float x1 = sample_to_x(sl.end_sample, area);
        if (x1 < comp_lane.x || x0 > comp_lane.x + comp_lane.w) continue;
        float cx0 = std::max(comp_lane.x + 2, x0);
        float cx1 = std::min(comp_lane.x + comp_lane.w - 2, x1);
        if (sl.take_idx >= 0 && sl.take_idx < static_cast<int>(session_->takes.size())) {
            const auto& wt = session_->takes[sl.take_idx];
            fill_rect(cx0, comp_lane.y + 2, std::max(1.0f, cx1 - cx0 - 1.0f), 6.0f, {wt.color_r, wt.color_g, wt.color_b, 0.9f});
            draw_line(cx0, comp_lane.y + 2, cx0, comp_lane.y + comp_lane.h - 2, {0.22f, 0.34f, 0.32f, 0.7f});
            if (cx1 - cx0 > 46.0f) {
                char lb[24];
                std::snprintf(lb, sizeof(lb), "T%d (%.0f)", sl.take_idx + 1, sl.score);
                draw_text(lb, cx0 + 5.0f, comp_lane.y + comp_lane.h - 18.0f, {wt.color_r, wt.color_g, wt.color_b, 0.95f}, true, true);
            }
        }
    }

    if (!session_->master_comp_audio.empty()) {
        const auto& wav = session_->master_comp_audio;
        float mid_y = comp_lane.y + comp_lane.h * 0.54f;
        float amp_h = comp_lane.h * 0.34f;
        int cols = std::min(static_cast<int>(comp_lane.w), 1100);
        double span = std::max(1000.0, view_end_samp_ - view_start_samp_);
        glColor4f(COL_EMERALD.r, COL_EMERALD.g, COL_EMERALD.b, 0.92f);
        glBegin(GL_LINES);
        for (int c = 0; c < cols; ++c) {
            float cx = comp_lane.x + (comp_lane.w * c) / static_cast<float>(cols);
            int64_t s0 = std::clamp<int64_t>(static_cast<int64_t>(view_start_samp_ + (span * c) / cols), 0, static_cast<int64_t>(wav.size()) - 1);
            int64_t s1 = std::clamp<int64_t>(static_cast<int64_t>(view_start_samp_ + (span * (c + 1)) / cols), s0 + 1, static_cast<int64_t>(wav.size()));
            int step_s = std::max<int>(1, static_cast<int>((s1 - s0) / 32));
            float mn = 0.0f, mx = 0.0f;
            for (int64_t s = s0; s < s1; s += step_s) {
                float v = wav[static_cast<size_t>(s)];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            glVertex2f(cx, mid_y - mx * amp_h);
            glVertex2f(cx, mid_y - mn * amp_h);
        }
        glEnd();
    }

    fill_rounded_rect(comp_lane.x + 8.0f, comp_lane.y + 10.0f, 110.0f, 24.0f, 6.0f, {0.05f, 0.24f, 0.19f, 0.95f});
    draw_text("MASTER COMP", comp_lane.x + 17.0f, comp_lane.y + 14.5f, COL_EMERALD, true, true);

    if (audio_) {
        float px = sample_to_x(audio_->playhead_sample(), area);
        if (px >= area.x && px <= area.x + area.w) {
            draw_line(px, comp_lane.y, px, comp_lane.y + comp_lane.h, COL_CYAN, 1.5f);
        }
    }
    pop_clip();

    // 2. Scrollable Source Take Lanes Below (supports 12-24 takes cleanly!)
    float takes_y0 = comp_lane.y + comp_lane.h + 8.0f;
    RectF takes_area{area.x, takes_y0, area.w, std::max(80.0f, (area.y + area.h) - takes_y0)};
    push_clip(takes_area.x, takes_area.y, takes_area.w, takes_area.h);

    const int n_takes = static_cast<int>(session_->takes.size());
    float lane_h = std::clamp((takes_area.h - 6.0f) / std::max(1, n_takes), 72.0f, 136.0f);
    float content_h = 6.0f + n_takes * (lane_h + 4.0f);
    comp_max_scroll_ = std::max(0.0f, content_h - takes_area.h);
    comp_scroll_y_ = std::clamp(comp_scroll_y_, 0.0f, comp_max_scroll_);
    bool has_sb = (comp_max_scroll_ > 1.0f);
    float lane_w = takes_area.w - 12.0f - (has_sb ? (SCROLLBAR_W + 4.0f) : 0.0f);
    bool in_takes = !is_select_open() && takes_area.contains(mouse_x_, mouse_y_);

    auto short_rack_comp = [](const std::string& r) -> std::string {
        if (r.find("punk-shout") != std::string::npos) return "Rock Wall";
        if (r.find("velvet") != std::string::npos) return "Velvet Cloud";
        if (r.find("glaive") != std::string::npos) return "Glaive Chop";
        if (r.find("demon") != std::string::npos) return "Punk Shout";
        return r.empty() ? "NOVA FX" : r;
    };

    for (int ti = 0; ti < n_takes; ++ti) {
        auto& tk = session_->takes[ti];
        float ly = takes_y0 + 2.0f + ti * (lane_h + 4.0f) - comp_scroll_y_;
        if (ly + lane_h < takes_area.y || ly > takes_area.y + takes_area.h) continue;

        RectF lane{takes_area.x + 6.0f, ly, lane_w, lane_h - 4.0f};
        fill_rounded_rect(lane.x, lane.y, lane.w, lane.h, 5.0f,
                          tk.trashed ? Color4{0.055f, 0.060f, 0.075f, 0.85f} : Color4{0.080f, 0.094f, 0.124f, 1.0f});
        stroke_rect(lane.x, lane.y, lane.w, lane.h,
                    tk.starred ? COL_AMBER : (tk.trashed ? Color4{0.22f, 0.14f, 0.18f, 0.8f} : COL_BORDER),
                    tk.starred ? 1.5f : 1.0f);

        // Header interactive buttons rect (prevent accidental swipe when toggling ★ / ✕)
        RectF header_guard{lane.x + 4.0f, lane.y + 3.0f, std::min(lane.w - 8.0f, 520.0f), 24.0f};
        bool over_header = header_guard.contains(mouse_x_, mouse_y_);

        for (int si = 0; si < static_cast<int>(session_->comp_slices.size()); ++si) {
            const auto& sl = session_->comp_slices[si];
            float x0 = std::max(lane.x, sample_to_x(sl.start_sample, area));
            float x1 = std::min(lane.x + lane.w, sample_to_x(sl.end_sample, area));
            if (x1 <= x0) continue;
            RectF cell{x0, lane.y, x1 - x0, lane.h};
            bool is_winner = (sl.take_idx == ti);
            if (is_winner) {
                fill_rect(cell.x, cell.y, cell.w, cell.h, {tk.color_r * 0.24f, tk.color_g * 0.24f, tk.color_b * 0.24f, 0.55f});
                stroke_rect(cell.x, cell.y, cell.w, cell.h, COL_EMERALD, 1.6f);
            } else {
                draw_line(cell.x, cell.y, cell.x, cell.y + cell.h, {0.16f, 0.20f, 0.26f, 0.6f});
            }
            if (in_takes && !over_header && !tk.trashed && !modal_overlay_open() && !suppress_mouse_until_release_) {
                if (mouse_just_pressed_ && cell.contains(mouse_x_, mouse_y_)) {
                    comp_swiping_ = true;
                }
                if (comp_swiping_ && mouse_down_ && cell.contains(mouse_x_, mouse_y_) && !is_winner) {
                    set_comp_slice_take(*session_, si, ti);
                    if (audio_) audio_->bump_session_audio_gen();
                    set_status("Swiped Bar Slice #" + std::to_string(si + 1) + " -> " + tk.name + " into Master Comp.");
                }
            }
        }

        const auto& wav = tk.rendered_audio.empty() ? tk.raw_audio : tk.rendered_audio;
        if (!wav.empty()) {
            float mid_y = lane.y + lane.h * 0.54f;
            float amp_h = lane.h * 0.36f;
            int cols = std::min(static_cast<int>(lane.w), 1100);
            double span = std::max(1000.0, view_end_samp_ - view_start_samp_);
            glColor4f(tk.color_r, tk.color_g, tk.color_b, tk.trashed ? 0.28f : 0.80f);
            glBegin(GL_LINES);
            for (int c = 0; c < cols; ++c) {
                float cx = lane.x + (lane.w * c) / static_cast<float>(cols);
                int64_t s0 = std::clamp<int64_t>(static_cast<int64_t>(view_start_samp_ + (span * c) / cols), 0, static_cast<int64_t>(wav.size()) - 1);
                int64_t s1 = std::clamp<int64_t>(static_cast<int64_t>(view_start_samp_ + (span * (c + 1)) / cols), s0 + 1, static_cast<int64_t>(wav.size()));
                int step_s = std::max<int>(1, static_cast<int>((s1 - s0) / 32));
                float mn = 0.0f, mx = 0.0f;
                for (int64_t s = s0; s < s1; s += step_s) {
                    float v = wav[static_cast<size_t>(s)];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                glVertex2f(cx, mid_y - mx * amp_h);
                glVertex2f(cx, mid_y - mn * amp_h);
            }
            glEnd();
        }

        std::string pfx = "T" + std::to_string(ti + 1) + " · ";
        std::string suf;
        if (tk.trashed) suf = " [TRASH]";
        else if (tk.guide_score.scored_syllables > 0) {
            char scb[32];
            std::snprintf(scb, sizeof(scb), " · %.0f%%", tk.guide_score.pitch_pct);
            suf = scb;
        }
        const float lbl_box_w = std::clamp(lane.w * 0.34f, 198.0f, 248.0f);
        float name_max_w = std::max(44.0f, lbl_box_w - 14.0f - measure_text_w(pfx, true, true) - measure_text_w(suf, true, true));
        std::string lbl = pfx + truncate_keep_suffix(tk.name, name_max_w, true, true) + suf;
        float hx = lane.x + 8.0f;
        fill_rounded_rect(hx, lane.y + 6.0f, lbl_box_w, 19.0f, 4.0f, {0.06f, 0.075f, 0.105f, 0.90f});
        draw_text(truncate_to_width(lbl, lbl_box_w - 10.0f, true, true), hx + 6.0f, lane.y + 8.0f,
                  tk.trashed ? COL_TEXT_DIM : Color4{tk.color_r, tk.color_g, tk.color_b, 1.0f}, true, true);
        hx += lbl_box_w + 4.0f;

        // Per-take Vector Star & Trash toggles right on SwipeComp take headers (zero tofu boxes!)
        if (draw_icon_button("comp_star_" + std::to_string(ti), {hx, lane.y + 5.0f, 26.0f, 21.0f}, 0,
                             tk.starred, COL_AMBER, in_takes)) {
            tk.starred = !tk.starred;
            if (tk.starred) tk.trashed = false;
            if (audio_) audio_->bump_session_audio_gen();
            sg_chart_dirty_ = true;
            set_status(tk.name + (tk.starred ? " starred (+0.08 priority in Auto-Comp)." : " unstarred."));
        }
        hx += 30.0f;
        if (draw_icon_button("comp_trash_" + std::to_string(ti), {hx, lane.y + 5.0f, 26.0f, 21.0f}, 1,
                             tk.trashed, COL_ROSE, in_takes)) {
            tk.trashed = !tk.trashed;
            if (tk.trashed) tk.starred = false;
            if (audio_) audio_->bump_session_audio_gen();
            sg_chart_dirty_ = true;
            set_status(tk.name + (tk.trashed ? " trashed (skipped by Auto-Comp)." : " restored to Auto-Comp."));
        }
        hx += 32.0f;

        // Auto-computed C++ Diction / Vowel / Best FX-Rack Fit badge on take header (zero Python required!)
        if (tk.vocal_audit.valid && hx + 140.0f < lane.x + lane.w) {
            char vab[96];
            std::snprintf(vab, sizeof(vab), "DIC %.0f · VOW %.0f · %s",
                          tk.vocal_audit.diction_score, tk.vocal_audit.vowel_score,
                          short_rack_comp(tk.vocal_audit.best_fx_rack).c_str());
            float vw = std::min(lane.x + lane.w - hx - 8.0f, measure_text_w(vab, true, true) + 14.0f);
            Color4 vac = (tk.vocal_audit.diction_score >= 75.0f && tk.vocal_audit.vowel_score >= 75.0f)
                ? COL_EMERALD : ((tk.vocal_audit.diction_score < 60.0f || tk.vocal_audit.vowel_score < 60.0f) ? COL_ROSE : COL_AMBER);
            fill_rounded_rect(hx, lane.y + 6.0f, vw, 19.0f, 4.0f, {vac.r * 0.16f, vac.g * 0.16f, vac.b * 0.16f, 0.90f});
            stroke_rect(hx, lane.y + 6.0f, vw, 19.0f, vac, 1.0f);
            draw_text(truncate_to_width(vab, vw - 10.0f, true, true), hx + 6.0f, lane.y + 8.0f, vac, true, true);
        }

        // In-Comp Phrase Audit Overlays: KEEP (emerald) | ALIGN (cyan) | REDO (coral) + FX Rack + 1-Click Punch-In Redo!
        if (!tk.phrase_audits.empty()) {
            double spb_c = 60.0 / std::max(40.0, session_->bpm);
            for (int oi = 0; oi < static_cast<int>(tk.phrase_audits.size()); ++oi) {
                const auto& ov = tk.phrase_audits[static_cast<size_t>(oi)];
                int64_t os0 = static_cast<int64_t>(std::llround((ov.start_beat - session_->timeline_start_beat) * spb_c * SAMPLE_RATE));
                int64_t os1 = static_cast<int64_t>(std::llround((ov.end_beat - session_->timeline_start_beat) * spb_c * SAMPLE_RATE));
                float ox0 = std::max(lane.x + 2.0f, sample_to_x(os0, area));
                float ox1 = std::min(lane.x + lane.w - 2.0f, sample_to_x(os1, area));
                if (ox1 <= ox0 + 8.0f) continue;

                bool is_redo = (ov.verdict == "REDO_PUNCH_IN");
                bool is_align = (ov.verdict == "FIX_IN_ALIGN");
                Color4 vc = is_redo ? COL_ROSE : (is_align ? COL_CYAN : COL_EMERALD);
                const char* vtag = is_redo ? "REDO" : (is_align ? "ALIGN" : "KEEP");

                fill_rect(ox0, lane.y + 2.0f, ox1 - ox0, 4.0f, vc);
                char btxt[96];
                std::string rk = ov.fx_rack_hint.empty() ? short_rack_comp(tk.vocal_audit.best_fx_rack) : short_rack_comp(ov.fx_rack_hint);
                std::snprintf(btxt, sizeof(btxt), "%s D:%.0f V:%.0f · %s", vtag, ov.diction_score, ov.vowel_score, rk.c_str());
                float bw = std::min(ox1 - ox0 - 4.0f, measure_text_w(btxt, true, true) + 12.0f);
                if (bw >= 36.0f) {
                    RectF badge{ox0 + 4.0f, lane.y + lane.h - 22.0f, bw, 17.0f};
                    fill_rounded_rect(badge.x, badge.y, badge.w, badge.h, 3.0f,
                                      {vc.r * 0.22f, vc.g * 0.22f, vc.b * 0.22f, 0.94f});
                    stroke_rect(badge.x, badge.y, badge.w, badge.h, vc, 1.0f);
                    draw_text(truncate_to_width(btxt, badge.w - 8.0f, true, true), badge.x + 5.0f, badge.y + 1.0f, vc, true, true);

                    if (in_takes && badge.contains(mouse_x_, mouse_y_)) {
                        std::string tip = ov.short_cue;
                        if (!ov.fx_rack_hint.empty()) tip += " · Rack: " + ov.fx_rack_hint;
                        if (!ov.mic_flag.empty()) tip += " [" + ov.mic_flag + "]";
                        set_status(tip);
                    }
                }

                // 1-Click Punch-In Redo button right on flagged REDO_PUNCH_IN phrases!
                if (is_redo && (ox1 - ox0) >= 96.0f) {
                    RectF rbtn{std::min(ox1 - 92.0f, ox0 + bw + 8.0f), lane.y + lane.h - 23.0f, 88.0f, 19.0f};
                    std::string bid = "punch_redo_" + std::to_string(ti) + "_" + std::to_string(oi);
                    if (draw_button(bid, rbtn, "PUNCH-IN REDO", true, COL_ROSE, true, in_takes)) {
                        pending_redo_overlay_ = ov;
                        pending_action_ = "punch_in_redo";
                    }
                }
            }
        }
    }

    if (has_sb) {
        draw_scrollbar("sb_comp", {takes_area.x + takes_area.w - SCROLLBAR_W - 3.0f, takes_area.y + 2.0f,
                                   SCROLLBAR_W, takes_area.h - 6.0f},
                       comp_scroll_y_, takes_area.h, content_h);
    }

    if (audio_) {
        float px = sample_to_x(audio_->playhead_sample(), area);
        if (px >= takes_area.x && px <= takes_area.x + takes_area.w) {
            draw_line(px, takes_area.y, px, takes_area.y + takes_area.h, COL_CYAN, 1.5f);
        }
    }
    pop_clip();
}

void WorkbenchUI::flush_pending_chart_sync() {
    if (sg_chart_dirty_.exchange(false, std::memory_order_acq_rel)) {
        if (audio_ && session_ && sess_mutex_) {
            audio_->sync_state_with_clap_shm(*session_, *sess_mutex_, true);
        }
    }
}

double WorkbenchUI::resolve_snap_beats(float px_per_beat) const {
    if (alt_held_) return 0.0;
    const float raw = session_ ? session_->vocal_guide.piano_roll_snap_beats : -1.0f;
    if (raw >= 0.0f) return static_cast<double>(raw);
    if (px_per_beat >= 340.0f) return 0.0625; // 1/64
    if (px_per_beat >= 170.0f) return 0.125;  // 1/32
    if (px_per_beat >= 80.0f)  return 0.25;   // 1/16
    if (px_per_beat >= 40.0f)  return 0.5;    // 1/8
    return 1.0;                               // 1/4
}

void WorkbenchUI::render_bottom_bar() {
    float by = static_cast<float>(win_h_) - BOTTOM_BAR_H;
    fill_rounded_rect_grad(0, by, static_cast<float>(win_w_), BOTTOM_BAR_H, 0.0f, COL_PANEL, {0.068f, 0.076f, 0.098f, 1.0f});
    draw_line(0, by + 0.5f, static_cast<float>(win_w_), by + 0.5f, COL_BORDER);

    float rx = static_cast<float>(win_w_) - 342.0f;

    // Compact Segmented SNAP Rail immediately left of CLAP SYNC
    struct SnapOpt { const char* label; float val; float w; };
    static constexpr SnapOpt SNAP_OPTS[7] = {
        {"Auto", -1.0f, 44.0f},
        {"1/4",   1.0f, 32.0f},
        {"1/8",   0.5f, 32.0f},
        {"1/16",  0.25f, 36.0f},
        {"1/32",  0.125f, 36.0f},
        {"1/64",  0.0625f, 36.0f},
        {"Off",   0.0f, 32.0f},
    };
    const float snap_rail_w = 266.0f; // 3 + (44+32+32+36+36+36+32) + 6*2 + 3
    const float snap_x0 = rx - 12.0f - snap_rail_w;
    const float snap_y = by + 6.0f;
    const float snap_h = 20.0f;
    const float snap_lbl_x = snap_x0 - 38.0f;
    const bool show_snap_lbl = (snap_lbl_x >= 180.0f);
    const float left_limit = (show_snap_lbl ? snap_lbl_x : snap_x0) - 12.0f;

    float cur_snap_val = session_ ? session_->vocal_guide.piano_roll_snap_beats : -1.0f;
    const float cur_win_b = std::clamp(sg_zoom_bars_, 0.5f, 12.0f) * 4.0f;
    const float est_px_b = (sg_highway_rect_.w > 1.0f ? sg_highway_rect_.w : static_cast<float>(win_w_) - 56.0f) / std::max(0.25f, cur_win_b);
    const double eff_auto_b = (cur_snap_val < -0.01f) ? resolve_snap_beats(est_px_b) : static_cast<double>(std::max(0.0f, cur_snap_val));

    if (show_snap_lbl) {
        draw_text("SNAP", snap_lbl_x, by + 8.5f, COL_TEXT_DIM, true, true);
    }
    fill_rounded_rect(snap_x0, snap_y, snap_rail_w, snap_h, 6.0f, COL_SURFACE);
    stroke_rounded_rect(snap_x0, snap_y, snap_rail_w, snap_h, 6.0f, COL_BORDER, 1.0f);
    const bool snap_allow = !modal_overlay_open() && !suppress_mouse_until_release_;
    float px_s = snap_x0 + 3.0f;
    for (int i = 0; i < 7; ++i) {
        const auto& opt = SNAP_OPTS[i];
        RectF pr{px_s, snap_y + 2.0f, opt.w, snap_h - 4.0f};
        bool is_sel = (opt.val < 0.0f) ? (cur_snap_val < -0.01f)
                                       : (cur_snap_val >= -0.01f && std::fabs(cur_snap_val - opt.val) < 0.01f);
        bool hov = snap_allow && pr.contains(mouse_x_, mouse_y_);
        if (is_sel) {
            fill_rounded_rect(pr.x, pr.y, pr.w, pr.h, 4.0f, {0.06f, 0.25f, 0.34f, 1.0f});
            stroke_rounded_rect(pr.x, pr.y, pr.w, pr.h, 4.0f, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.78f}, 1.0f);
        } else if (hov) {
            fill_rounded_rect(pr.x, pr.y, pr.w, pr.h, 4.0f, COL_CARD_HI);
        }
        float tw = measure_text_w(opt.label, true, is_sel);
        Color4 tc = is_sel ? COL_CYAN : (hov ? COL_TEXT : COL_TEXT_DIM);
        draw_text(opt.label, pr.x + (pr.w - tw) * 0.5f, pr.y + 1.0f, tc, true, is_sel);
        if (hov) {
            std::string desc = (opt.val < 0.0f)
                ? (std::string("Zoom-adaptive snap (") + snap_div_name(eff_auto_b) + " active). Hold Alt to bypass.")
                : (std::string("Grid snap: ") + opt.label + ". Hold Alt to temporarily disable.");
            register_tooltip(std::string("snap_pill_") + opt.label, pr,
                             (opt.val < 0.0f) ? (std::string("Auto · ") + snap_div_name(eff_auto_b)) : (std::string("Snap ") + opt.label),
                             desc);
            if (mouse_just_pressed_ && session_) {
                session_->vocal_guide.piano_roll_snap_beats = opt.val;
                sync_transient_snap_context(*session_);
                bool any_ts = (session_->global_transient_snap_pct > 0.1f);
                for (const auto& t : session_->takes) {
                    if (t.custom_transient_snap && t.transient_snap_pct > 0.1f) { any_ts = true; break; }
                    for (const auto& b : t.blobs) {
                        if (b.custom_transient_snap && b.transient_snap_pct > 0.1f) { any_ts = true; break; }
                    }
                    if (any_ts) break;
                }
                if (any_ts && !session_->takes.empty()) {
                    pending_action_ = "rerender_all_takes";
                }
                sg_chart_dirty_.store(true, std::memory_order_release);
                set_status(opt.val < 0.0f
                    ? (std::string("Grid Snap -> Auto (") + snap_div_name(resolve_snap_beats(est_px_b)) + " active; hold Alt for free).")
                    : (std::string("Grid Snap -> ") + opt.label + " (hold Alt for free)."));
            }
        }
        px_s += opt.w + 2.0f;
    }

    const bool job_active = async_job_.running.load(std::memory_order_acquire);
    cancel_job_btn_rect_ = {};
    if (job_active) {
        any_anim_active_ = true;
        std::string stage;
        {
            std::lock_guard<std::mutex> lk(async_job_.mutex);
            stage = async_job_.stage_label;
        }
        float prog = std::clamp(async_job_.progress.load(std::memory_order_acquire), 0.0f, 1.0f);
        float t_sec = static_cast<float>(SDL_GetTicks()) * 0.006f;
        float scx = 20.0f, scy = by + BOTTOM_BAR_H * 0.5f;
        // Crisp 60fps cyan spinner arc
        glColor4f(COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.25f);
        glLineWidth(2.0f);
        glBegin(GL_LINE_LOOP);
        for (int k = 0; k < 16; ++k) {
            float a = (2.0f * 3.14159265f * k) / 16.0f;
            glVertex2f(scx + std::cos(a) * 6.5f, scy + std::sin(a) * 6.5f);
        }
        glEnd();
        glColor4f(COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 1.0f);
        glBegin(GL_LINE_STRIP);
        for (int k = 0; k < 10; ++k) {
            float a = t_sec + static_cast<float>(k) * 0.42f;
            glVertex2f(scx + std::cos(a) * 6.5f, scy + std::sin(a) * 6.5f);
        }
        glEnd();

        RectF cancel_r{std::max(180.0f, left_limit - 64.0f), by + 5.5f, 64.0f, 21.0f};
        cancel_job_btn_rect_ = cancel_r;
        float bar_w = std::clamp(left_limit - cancel_r.w - 220.0f, 48.0f, 140.0f);
        float bar_x = cancel_r.x - bar_w - 10.0f;
        float lbl_max = std::max(40.0f, bar_x - 42.0f);
        std::string fit_stage = truncate_to_width(stage.empty() ? "Working..." : stage, lbl_max, true, true);
        draw_text(fit_stage, 34.0f, by + 8.5f, COL_CYAN, true, true);

        fill_rounded_rect(bar_x, by + 13.0f, bar_w, 6.0f, 3.0f, {0.13f, 0.16f, 0.22f, 1.0f});
        fill_rounded_rect(bar_x, by + 13.0f, std::max(6.0f, bar_w * prog), 6.0f, 3.0f, COL_CYAN);

        bool chov = cancel_r.contains(mouse_x_, mouse_y_);
        fill_rounded_rect(cancel_r.x, cancel_r.y, cancel_r.w, cancel_r.h, 5.0f,
                          chov ? Color4{0.42f, 0.12f, 0.18f, 1.0f} : Color4{0.24f, 0.09f, 0.13f, 1.0f});
        stroke_rounded_rect(cancel_r.x, cancel_r.y, cancel_r.w, cancel_r.h, 5.0f, COL_ROSE, 1.0f);
        float ctw = measure_text_w("Cancel", true, true);
        draw_text("Cancel", cancel_r.x + (cancel_r.w - ctw) * 0.5f, cancel_r.y + 3.0f, COL_TEXT, true, true);
        if (chov && mouse_just_pressed_) {
            cancel_async_job();
        }
    } else {
        std::string fit_status = truncate_to_width(get_status(), std::max(60.0f, left_limit - 14.0f), true, false);
        draw_text(fit_status, 14, by + 8.5f, COL_TEXT_SUB, true, false);
    }

    // Right side: CLAP Link badge + Stereo Phase Meter + Smooth-Decay L/R Level Bars
    bool clink = audio_ && audio_->clap_linked();
    fill_rounded_rect(rx, by + 6.0f, 108.0f, 20.0f, 6.0f, clink ? Color4{0.06f, 0.28f, 0.20f, 1.0f} : COL_SURFACE);
    stroke_rounded_rect(rx, by + 6.0f, 108.0f, 20.0f, 6.0f, clink ? COL_EMERALD : COL_BORDER, 1.0f);
    fill_circle(rx + 11.0f, by + 16.0f, 3.0f, clink ? COL_EMERALD : COL_TEXT_DIM, 10);
    draw_text(clink ? "CLAP SYNC" : "STANDALONE", rx + 19.0f, by + 8.5f, clink ? COL_EMERALD : COL_TEXT_DIM, true, true);

    float corr = audio_ ? audio_->phase_corr() : 1.0f;
    char pbuf[32];
    std::snprintf(pbuf, sizeof(pbuf), "PHASE %+.2f", corr);
    draw_text(pbuf, rx + 118.0f, by + 8.5f, corr < 0.0f ? COL_ROSE : COL_EMERALD, true, true);

    float ml = audio_ ? std::clamp(audio_->meter_l(), 0.0f, 1.0f) : 0.0f;
    float mr = audio_ ? std::clamp(audio_->meter_r(), 0.0f, 1.0f) : 0.0f;
    auto smooth_m = [&](float& sm, float raw) {
        if (snap_animations_ || raw >= sm) { sm = raw; return; }
        sm += (raw - sm) * (1.0f - std::exp(-14.0f * anim_dt_));
        if (sm < 0.002f) sm = 0.0f;
        else any_anim_active_ = true;
    };
    smooth_m(meter_l_smooth_, ml);
    smooth_m(meter_r_smooth_, mr);

    fill_rounded_rect(rx + 210.0f, by + 9.0f, 118.0f, 5.5f, 2.5f, {0.13f, 0.16f, 0.22f, 1.0f});
    if (meter_l_smooth_ > 0.01f) {
        fill_rounded_rect(rx + 210.0f, by + 9.0f, 118.0f * meter_l_smooth_, 5.5f, 2.5f, COL_EMERALD);
    }
    fill_rounded_rect(rx + 210.0f, by + 17.5f, 118.0f, 5.5f, 2.5f, {0.13f, 0.16f, 0.22f, 1.0f});
    if (meter_r_smooth_ > 0.01f) {
        fill_rounded_rect(rx + 210.0f, by + 17.5f, 118.0f * meter_r_smooth_, 5.5f, 2.5f, COL_CYAN);
    }
}

void WorkbenchUI::render_frame() {
    uint64_t t_start_ns = SDL_GetTicksNS();
    if (last_frame_ns_ != 0 && t_start_ns > last_frame_ns_) {
        anim_dt_ = std::clamp(static_cast<float>(t_start_ns - last_frame_ns_) * 1e-9f, 0.001f, 0.05f);
    } else {
        anim_dt_ = 1.0f / 60.0f;
    }
    last_frame_ns_ = t_start_ns;
    any_anim_active_ = false;
    has_pending_select_overlay_ = false;
    select_just_toggled_ = false;

    ++frame_num_;
    if (!session_ || !sess_mutex_) return;

    // Commit any completed single-flight background job cleanly on UI thread (<2ms lock!)
    drain_async_job_commit();

    // Execute deferred variation/layer switches & clear-audit requests cleanly under lock
    if (!pending_switch_var_id_.empty()) {
        std::string target_vid = std::move(pending_switch_var_id_);
        pending_switch_var_id_.clear();
        std::string label;
        {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            auto& g = session_->vocal_guide;
            for (const auto& v : g.variations) {
                if (v.id == target_vid) {
                    g.active_variation_id = v.id;
                    bool has_cur = false;
                    for (const auto& l : v.layers) {
                        if (l.id == g.active_layer_id) { has_cur = true; break; }
                    }
                    if (!has_cur && !v.layers.empty()) {
                        g.active_layer_id = v.layers[0].id;
                        active_comp_layer_ = g.active_layer_id;
                    }
                    ++session_->guide_revision;
                    if (audio_) {
                        audio_->sync_guide_state_from_session(g);
                        audio_->request_guide_voice_reset();
                    }
                    sg_selected_notes_.clear();
                    sg_ctx_menu_open_ = false;
                    sg_chart_dirty_ = true;
                    label = v.name.empty() ? v.id : v.name;
                    break;
                }
            }
        }
        if (!label.empty()) set_status("Switched Vocal Guide -> " + label);
    }
    if (!pending_switch_layer_id_.empty()) {
        std::string target_lid = std::move(pending_switch_layer_id_);
        pending_switch_layer_id_.clear();
        std::string label;
        {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            auto& g = session_->vocal_guide;
            g.active_layer_id = target_lid;
            active_comp_layer_ = target_lid;
            ++session_->guide_revision;
            if (audio_) {
                audio_->sync_guide_state_from_session(g);
                audio_->request_guide_voice_reset();
            }
            sg_selected_notes_.clear();
            sg_ctx_menu_open_ = false;
            sg_chart_dirty_ = true;
            if (const VocalLayer* l = g.active_layer()) {
                label = l->name.empty() ? l->id : l->name;
            } else {
                label = target_lid;
            }
        }
        set_status("Recording track -> " + label);
    }
    if (pending_clear_audits_) {
        pending_clear_audits_ = false;
        {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            session_->vocal_guide.active_redo_overlays.clear();
            for (auto& tk : session_->takes) tk.phrase_audits.clear();
            ++session_->guide_revision;
            sg_chart_dirty_ = true;
        }
        set_status("Cleared stale audit hints.");
    }

    // Pick up any file(s) selected asynchronously from native OS file dialogs
    {
        std::string chosen_bed;
        std::vector<std::string> chosen_takes;
        std::string chosen_guide_wav;
        {
            std::lock_guard<std::mutex> dlk(dialog_mutex_);
            if (!pending_backing_file_.empty()) {
                chosen_bed = std::move(pending_backing_file_);
                pending_backing_file_.clear();
            }
            if (!pending_import_take_files_.empty()) {
                chosen_takes = std::move(pending_import_take_files_);
                pending_import_take_files_.clear();
            }
            if (!pending_guide_audio_file_.empty()) {
                chosen_guide_wav = std::move(pending_guide_audio_file_);
                pending_guide_audio_file_.clear();
            }
        }
        if (!chosen_bed.empty()) {
            load_backing_file(chosen_bed);
        }
        if (!chosen_takes.empty()) {
            load_audio_files(chosen_takes, false);
        }
        if (!chosen_guide_wav.empty()) {
            dispatch_async_a2m(false, false, false, chosen_guide_wav);
        }
    }

    // Refresh playback device list strictly BEFORE acquiring *sess_mutex_ (zero SDL/PipeWire lock inversion!)
    if (open_select_id_ == "sel_sg_setup" && (cached_output_devices_.empty() || select_just_toggled_) && audio_) {
        cached_output_devices_ = audio_->list_playback_devices();
    }
    desired_cursor_kind_ = 0;
    has_frame_tooltip_ = false;

    // Handle 2D canvas middle-mouse pan across ALL 4 views
    if (panning_canvas_) {
        desired_cursor_kind_ = 2;
        ViewMode vm_now = ViewMode::AlignLanes;
        if (session_ && sess_mutex_) {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            vm_now = session_->view_mode;
        }
        const float dx = mouse_x_ - pan_start_x_;
        const float dy = mouse_y_ - pan_start_y_;
        if (vm_now == ViewMode::SingGuide) {
            float sg_w = std::max(1.0f, sg_highway_rect_.w > 1.0f ? sg_highway_rect_.w : static_cast<float>(win_w_) - 56.0f);
            float sg_h = std::max(1.0f, sg_highway_rect_.h > 1.0f ? sg_highway_rect_.h : 400.0f);
            double win_beats = static_cast<double>(std::clamp(sg_zoom_bars_, 0.5f, 12.0f)) * 4.0;
            sg_manual_pan_ = true;
            sg_manual_beat_left_ = std::max(-2.0, pan_orig_sg_beat_left_ - static_cast<double>(dx) / sg_w * win_beats);
            float pspan = std::max(4.0f, sing_max_midi_ - sing_min_midi_);
            float lo_c = 28.0f - sing_min_midi_;
            float hi_c = 88.0f - sing_max_midi_;
            sg_pitch_pan_st_ = (lo_c <= hi_c)
                ? std::clamp(pan_orig_sg_pitch_pan_ + (dy / sg_h) * pspan, lo_c, hi_c) : 0.0f;
        } else if (vm_now == ViewMode::PitchBlobs) {
            float grid_w = std::max(1.0f, static_cast<float>(win_w_) - SIDEBAR_W - PIANO_W);
            float grid_h = std::max(1.0f, static_cast<float>(win_h_) - TOP_BAR_H - MODE_STRIP_H - RULER_H - BOTTOM_BAR_H);
            double span = pan_orig_end_ - pan_orig_start_;
            double delta = -static_cast<double>(dx) / grid_w * span;
            double total = static_cast<double>(total_timeline_samples());
            view_start_samp_ = std::clamp(pan_orig_start_ + delta, 0.0, std::max(0.0, total - span));
            view_end_samp_ = view_start_samp_ + span;
            float pspan = std::clamp(pan_orig_pitch_max_ - pan_orig_pitch_min_, 4.0f, 72.0f);
            float new_min = std::clamp(pan_orig_pitch_min_ + (dy / grid_h) * pspan, 24.0f, 96.0f - pspan);
            pitch_min_midi_ = new_min;
            pitch_max_midi_ = new_min + pspan;
        } else {
            float canvas_w = std::max(1.0f, static_cast<float>(win_w_) - SIDEBAR_W);
            double span = pan_orig_end_ - pan_orig_start_;
            double delta = -static_cast<double>(dx) / canvas_w * span;
            double total = static_cast<double>(total_timeline_samples());
            view_start_samp_ = std::clamp(pan_orig_start_ + delta, 0.0, std::max(0.0, total - span));
            view_end_samp_ = view_start_samp_ + span;
            if (vm_now == ViewMode::AlignLanes) {
                align_scroll_y_ = std::clamp(pan_orig_scroll_y_ - dy, 0.0f, align_max_scroll_);
            } else if (vm_now == ViewMode::SwipeComp) {
                comp_scroll_y_ = std::clamp(pan_orig_scroll_y_ - dy, 0.0f, comp_max_scroll_);
            }
        }
    }

    glClearColor(COL_BG.r, COL_BG.g, COL_BG.b, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    begin_2d();

    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        render_top_bar();
        if (session_->view_mode == ViewMode::SingGuide) {
            RectF full_canvas{0.0f, TOP_BAR_H, static_cast<float>(win_w_),
                              static_cast<float>(win_h_) - TOP_BAR_H - BOTTOM_BAR_H};
            render_sing_guide(full_canvas);
        } else {
            if (sg_edit_lyric_active_) commit_sg_lyric_edit_locked(false);
            output_picker_open_ = false;
            sg_ctx_menu_open_ = false;
            sg_drag_mode_ = 0;
            render_sidebar();
            RectF mode_strip{SIDEBAR_W, TOP_BAR_H, static_cast<float>(win_w_) - SIDEBAR_W, MODE_STRIP_H};
            render_mode_strip(mode_strip);
            const float ruler_y = TOP_BAR_H + MODE_STRIP_H;
            float ruler_x = SIDEBAR_W;
            if (session_->view_mode == ViewMode::PitchBlobs) {
                fill_rect(SIDEBAR_W, ruler_y, PIANO_W, RULER_H, {0.075f, 0.088f, 0.115f, 1.0f});
                draw_line(SIDEBAR_W, ruler_y + RULER_H, SIDEBAR_W + PIANO_W, ruler_y + RULER_H, COL_BORDER);
                draw_line(SIDEBAR_W + PIANO_W - 1.0f, ruler_y, SIDEBAR_W + PIANO_W - 1.0f, ruler_y + RULER_H, COL_BORDER);
                draw_text("NOTES", SIDEBAR_W + 9.0f, ruler_y + 10.0f, COL_TEXT_DIM, true, true);
                ruler_x += PIANO_W;
            }
            RectF ruler{ruler_x, ruler_y, static_cast<float>(win_w_) - ruler_x, RULER_H};
            RectF canvas{SIDEBAR_W, ruler_y + RULER_H, static_cast<float>(win_w_) - SIDEBAR_W,
                         static_cast<float>(win_h_) - ruler_y - RULER_H - BOTTOM_BAR_H};
            render_ruler(ruler);
            if (session_->view_mode == ViewMode::AlignLanes) {
                render_align_lanes(canvas);
            } else if (session_->view_mode == ViewMode::PitchBlobs) {
                render_pitch_blobs(canvas);
            } else {
                render_swipe_comp(canvas);
            }
        }
        render_bottom_bar();

        // Top-most floating Select dropdown menu, Context Menus & Hover Tooltips (rendered outside ALL scissor clips!)
        render_active_select_overlay();
        render_sg_context_menu();
        render_pb_context_menu();
        if (take_ctx_menu_open_ && take_ctx_menu_idx_ >= 0 &&
            take_ctx_menu_idx_ < static_cast<int>(session_->takes.size())) {
            const bool can_restore = !deleted_takes_undo_.empty();
            const int n_items = can_restore ? 5 : 4;
            const char* ITEMS[5] = {
                "Delete Take",
                "Clean Short/Silent (< 2s)",
                "Set as Guide [G]",
                "Unsolo All",
                "Restore Deleted Take"
            };
            const char* SUBS[5] = {"Del", "Trim", "Ref", "Mix", "Ctrl+Z"};
            const float menu_w = 224.0f;
            const float item_h = 28.0f;
            const float pad_v = 6.0f;
            const float menu_h = static_cast<float>(n_items) * item_h + pad_v * 2.0f;
            float mx = std::clamp(take_ctx_menu_x_, 8.0f, std::max(8.0f, static_cast<float>(win_w_) - menu_w - 8.0f));
            float my = std::clamp(take_ctx_menu_y_, 8.0f, std::max(8.0f, static_cast<float>(win_h_) - menu_h - 8.0f));
            RectF mr{mx, my, menu_w, menu_h};
            draw_shadow_rect(mr.x, mr.y, mr.w, mr.h, 9.0f, 12.0f, 0.48f);
            fill_rounded_rect_grad(mr.x, mr.y, mr.w, mr.h, 9.0f, COL_POPOVER, lift_col(COL_POPOVER, -0.02f));
            stroke_rounded_rect(mr.x, mr.y, mr.w, mr.h, 9.0f, COL_BORDER_HI, 1.2f);
            int chosen = -1;
            for (int mi = 0; mi < n_items; ++mi) {
                RectF ir{mr.x + 5.0f, mr.y + pad_v + static_cast<float>(mi) * item_h, mr.w - 10.0f, item_h - 2.0f};
                bool hov = ir.contains(mouse_x_, mouse_y_);
                if (hov) {
                    Color4 hb = (mi == 0) ? Color4{0.34f, 0.10f, 0.15f, 0.92f} : Color4{0.16f, 0.22f, 0.32f, 0.92f};
                    fill_rounded_rect(ir.x, ir.y, ir.w, ir.h, 6.0f, hb);
                }
                Color4 tc = (mi == 0 && hov) ? COL_ROSE : (hov ? COL_TEXT : COL_TEXT_SUB);
                draw_text(ITEMS[mi], ir.x + 10.0f, ir.y + 6.0f, tc, true, hov);
                float sw = measure_text_w(SUBS[mi], true, false);
                draw_text(SUBS[mi], ir.x + ir.w - sw - 8.0f, ir.y + 6.0f, COL_TEXT_DIM, true, false);
                if (hov && mouse_just_pressed_) chosen = mi;
            }
            if (chosen >= 0) {
                int tidx = take_ctx_menu_idx_;
                take_ctx_menu_open_ = false;
                if (chosen == 0) {
                    pending_action_ = "delete_take";
                    pending_take_idx_ = tidx;
                } else if (chosen == 1) {
                    pending_action_ = "clean_short_takes";
                } else if (chosen == 2 && tidx >= 0 && tidx < static_cast<int>(session_->takes.size())) {
                    for (auto& ot : session_->takes) ot.is_guide = false;
                    auto& gt = session_->takes[static_cast<size_t>(tidx)];
                    gt.is_guide = true;
                    gt.sibilant_duck_db = 0.0f;
                    gt.breath_gain_db = 0.0f;
                    gt.match_guide_tail = false;
                    if (audio_) audio_->bump_session_audio_gen();
                    set_status("Set Guide reference take: " + gt.name);
                } else if (chosen == 3) {
                    pending_action_ = "clear_all_solos";
                } else if (chosen == 4) {
                    pending_action_ = "restore_deleted_take";
                }
            } else if (mouse_just_pressed_ && !mr.contains(mouse_x_, mouse_y_)) {
                take_ctx_menu_open_ = false;
            }
        }
        render_hover_tooltip();

        // Drag-and-drop highlight overlay
        if (drag_drop_hover_) {
            fill_rect(0, 0, static_cast<float>(win_w_), static_cast<float>(win_h_), {0.0f, 0.85f, 1.0f, 0.12f});
            stroke_rounded_rect(8, 8, static_cast<float>(win_w_) - 16, static_cast<float>(win_h_) - 16, 10.0f, COL_CYAN, 3.0f);
            std::string dm = alt_held_ ? "DROP AUDIO FILE AS BACKING INSTRUMENTAL BED"
                                       : "DROP VOCAL / INSTRUMENT TAKES (HOLD ALT FOR BACKING BED)";
            draw_text(dm, (win_w_ - measure_text_w(dm, false, true)) * 0.5f, win_h_ * 0.5f, COL_CYAN, false, true);
        }
    }

    last_render_cpu_ms_ = static_cast<double>(SDL_GetTicksNS() - t_start_ns) * 1e-6;
    if (panning_canvas_) desired_cursor_kind_ = 2;
    update_cursor_kind(desired_cursor_kind_);
    SDL_GL_SwapWindow(window_);

    // Execute deferred heavy/OS/locking actions strictly OUTSIDE *sess_mutex_ & GL draw!
    if (!pending_action_.empty()) {
        std::string act = pending_action_;
        pending_action_.clear();
        if (act == "delete_take" && pending_take_idx_ >= 0) {
            int tidx = pending_take_idx_;
            pending_take_idx_ = -1;
            delete_take_at(tidx);
        } else if (act == "clean_short_takes") {
            clean_short_or_silent_takes(2.0, 0.005f);
        } else if (act == "clear_all_solos") {
            clear_all_solos();
        } else if (act == "restore_deleted_take") {
            std::string rname;
            bool ok = false;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (!deleted_takes_undo_.empty()) {
                    Take restored = std::move(deleted_takes_undo_.back());
                    deleted_takes_undo_.pop_back();
                    restored.solo = false;
                    bool has_guide = false;
                    for (const auto& t : session_->takes) if (t.is_guide) { has_guide = true; break; }
                    if (has_guide) restored.is_guide = false;
                    rname = restored.name;
                    session_->takes.push_back(std::move(restored));
                    session_->selected_take_idx = static_cast<int>(session_->takes.size()) - 1;
                    if (audio_) {
                        audio_->bump_session_audio_gen();
                        audio_->publish_playback_snapshot(*session_);
                    }
                    sg_chart_dirty_ = true;
                    ok = true;
                }
            }
            if (ok) set_status("Restored deleted take: " + rname);
        } else if (act == "render_pin_span" && pending_take_idx_ >= 0) {
            int tidx = pending_take_idx_;
            pending_take_idx_ = -1;
            int64_t s0 = drag_pin_min_dst_;
            int64_t s1 = drag_pin_max_dst_;
            Take tk_copy, g_copy;
            bool has_g = false, valid_tk = false;
            int32_t rpc = 0, sk = SCALE_MINOR;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (tidx < static_cast<int>(session_->takes.size())) {
                    tk_copy = session_->takes[static_cast<size_t>(tidx)];
                    valid_tk = true;
                    for (const auto& t : session_->takes) if (t.is_guide) { g_copy = t; has_g = true; break; }
                    rpc = session_->key_root_pc;
                    sk = session_->scale_kind;
                }
            }
            if (valid_tk) {
                start_async_job("Warping phrase on " + tk_copy.name,
                                [this, tk = std::move(tk_copy), g = std::move(g_copy), has_g, rpc, sk, s0, s1](AsyncJobState&) mutable -> std::function<void()> {
                    render_take_span(tk, has_g ? &g : nullptr, rpc, sk, s0, s1);
                    return [this, tk = std::move(tk)]() mutable {
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        for (auto& dt : session_->takes) {
                            if (dt.id == tk.id) {
                                dt.rendered_audio = std::move(tk.rendered_audio);
                                dt.rendered_audio_snap = std::move(tk.rendered_audio_snap);
                                dt.waveform_peaks = std::move(tk.waveform_peaks);
                                dt.dtw_map_src = std::move(tk.dtw_map_src);
                                dt.edited_midi = std::move(tk.edited_midi);
                                dt.dirty_render = false;
                                if (audio_) {
                                    audio_->bump_session_audio_gen();
                                    audio_->publish_playback_snapshot(*session_);
                                }
                                set_status("Warped phrase on " + dt.name + " (localized span re-render).");
                                break;
                            }
                        }
                    };
                });
            }
        } else if (act == "open_backing_dialog") {
            std::string proj_dir;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                proj_dir = session_->project_dir;
            }
            const char* def_loc = proj_dir.empty() ? nullptr : proj_dir.c_str();
            SDL_ShowOpenFileDialog(on_backing_dialog_cb, this, window_, BACKING_FILE_FILTERS, 2, def_loc, false);
            set_status("Select a Backing Instrumental WAV (or Alt+drop any audio file onto the window).");
        } else if (act == "open_import_takes_dialog") {
            std::string proj_dir;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                proj_dir = session_->project_dir;
            }
            std::string start_dir = proj_dir;
            if (!proj_dir.empty() && fs::is_directory(fs::path(proj_dir) / "recordings")) {
                start_dir = (fs::path(proj_dir) / "recordings").string();
            }
            const char* def_loc = start_dir.empty() ? nullptr : start_dir.c_str();
            SDL_ShowOpenFileDialog(on_import_takes_dialog_cb, this, window_, BACKING_FILE_FILTERS, 2, def_loc, true);
            set_status("Select one or multiple WAV/FLAC vocal takes or comp files to load.");
        } else if (act == "open_guide_audio_dialog") {
            std::string proj_dir;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                proj_dir = session_->project_dir;
            }
            std::string start_dir = proj_dir;
            if (!proj_dir.empty() && fs::is_directory(fs::path(proj_dir) / "recordings")) {
                start_dir = (fs::path(proj_dir) / "recordings").string();
            }
            const char* def_loc = start_dir.empty() ? nullptr : start_dir.c_str();
            SDL_ShowOpenFileDialog(on_guide_audio_dialog_cb, this, window_, BACKING_FILE_FILTERS, 2, def_loc, false);
            set_status("Select a hummed or sung audio file to transcribe into an editable Guide.");
        } else if (act == "a2m_pull_keep_lyrics" || act == "a2m_pull_hum") {
            dispatch_async_a2m(true, (act == "a2m_pull_keep_lyrics"), false);
        } else if (act == "a2m_current_take") {
            dispatch_async_a2m(false, true, true);
        } else if (act == "a2m_current_take_hum") {
            dispatch_async_a2m(false, false, true);
        } else if (act == "sg_hum_to_guide") {
            bool has_takes = false;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                has_takes = !session_->takes.empty();
            }
            if (has_takes) {
                dispatch_async_a2m(false, true, false, "");
            } else {
                dispatch_async_a2m(true, false, false, "");
            }
        } else if (act == "sync_daw_key") {
            int32_t rpc = 0, sk = SCALE_MINOR;
            bool synced = false;
            std::string source_label;
            if (query_bitwig_key(rpc, sk, 350)) {
                synced = true;
                source_label = "DAW";
            } else {
                Session tmp_ctx;
                tmp_ctx.key_root_pc = -1;
                tmp_ctx.scale_kind = -1;
                sync_session_context_from_nova(tmp_ctx);
                if (tmp_ctx.key_root_pc >= 0 && tmp_ctx.key_root_pc <= 11 &&
                    tmp_ctx.scale_kind >= 0 && tmp_ctx.scale_kind <= 7) {
                    rpc = tmp_ctx.key_root_pc;
                    sk = tmp_ctx.scale_kind;
                    synced = true;
                    source_label = "studio context";
                } else {
                    std::vector<float> audio_probe;
                    {
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        if (!session_->backing_audio.empty()) {
                            audio_probe = session_->backing_audio;
                        } else if (session_->selected_take_idx >= 0 &&
                                   session_->selected_take_idx < static_cast<int>(session_->takes.size()) &&
                                   !session_->takes[static_cast<size_t>(session_->selected_take_idx)].raw_audio.empty()) {
                            audio_probe = session_->takes[static_cast<size_t>(session_->selected_take_idx)].raw_audio;
                        } else if (!session_->takes.empty() && !session_->takes.front().raw_audio.empty()) {
                            audio_probe = session_->takes.front().raw_audio;
                        }
                    }
                    if (!audio_probe.empty() && detect_key_from_audio(audio_probe, SAMPLE_RATE, rpc, sk)) {
                        synced = true;
                        source_label = "audio";
                    }
                }
            }
            if (synced) {
                std::string key_str;
                {
                    std::lock_guard<std::mutex> lk(*sess_mutex_);
                    if (session_->follow_daw_key) {
                        session_->key_root_pc = std::clamp(rpc, 0, 11);
                        session_->scale_kind = std::clamp(sk, 0, 7);
                        re_render_take_idx_ = session_->selected_take_idx;
                        needs_re_render_take_ = true;
                        sg_chart_dirty_ = true;
                    }
                    key_str = std::string(note_name_pc(session_->key_root_pc)) + " " + scale_name(session_->scale_kind);
                }
                set_status("Follow DAW Key ON -> " + key_str + " (synced from " + source_label + ").");
            } else {
                std::string key_str;
                {
                    std::lock_guard<std::mutex> lk(*sess_mutex_);
                    key_str = std::string(note_name_pc(session_->key_root_pc)) + " " + scale_name(session_->scale_kind);
                }
                set_status("Follow DAW Key ON -> " + key_str + " (Auto — will sync from DAW or imported audio).");
            }
        } else if (act == "a2m_restart_blank") {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            sg_undo_stack_.push(session_->vocal_guide);
            VocalVariation* var = session_->vocal_guide.active_variation();
            if (!var) {
                VocalVariation nv;
                nv.id = "var_a";
                nv.name = "Custom Lead";
                nv.source = "user:piano_roll";
                VocalLayer nl;
                nl.id = "lead"; nl.role = "lead"; nl.name = "Main Lead";
                nv.layers.push_back(std::move(nl));
                session_->vocal_guide.variations.push_back(std::move(nv));
                session_->vocal_guide.active_variation_id = "var_a";
                var = session_->vocal_guide.active_variation();
            }
            VocalLayer* lead = nullptr;
            for (auto& l : var->layers) if (l.id == "lead") { lead = &l; break; }
            if (!lead) {
                VocalLayer nl;
                nl.id = "lead"; nl.role = "lead"; nl.name = "Main Lead";
                var->layers.insert(var->layers.begin(), std::move(nl));
                lead = &var->layers.front();
            }
            lead->phrases.clear();
            session_->vocal_guide.active_layer_id = "lead";
            active_comp_layer_ = "lead";
            ++session_->guide_revision;
            sg_selected_notes_.clear();
            sg_chart_dirty_ = true;
            set_status("Cleared Lead to blank canvas — double-click grid to draw notes or hum a take (Ctrl+Z to undo).");
        } else if (act == "pull_bitwig" || act == "pull_current_track" || act == "pull_comp_takes" || act == "pull_all_vocals") {
            std::string pdir;
            double bpm_s = 128.0;
            int32_t rpc = 0, sk = SCALE_MINOR;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                pdir = session_->project_dir;
                bpm_s = session_->bpm;
                rpc = session_->key_root_pc;
                sk = session_->scale_kind;
            }
            const bool want_all = (act == "pull_all_vocals");
            const bool want_comp = (act == "pull_comp_takes");
            const std::string target_tr = want_all ? std::string("") : resolve_hosted_or_selected_track_name();
            const std::string job_lbl = want_comp ? "Pulling track comp takes from DAW"
                                      : (want_all ? "Pulling all vocal tracks from DAW" : "Pulling current track from DAW");
            start_async_job(job_lbl, [this, pdir, bpm_s, rpc, sk, target_tr, want_comp](AsyncJobState& js) -> std::function<void()> {
                auto pulled = fetch_takes_from_bitwig_detached(pdir, bpm_s, rpc, sk, true, target_tr, want_comp);
                js.progress.store(0.85f, std::memory_order_release);
                return [this, want_comp, pulled = std::move(pulled)]() mutable {
                    BitwigResult r;
                    {
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        r = merge_pulled_bitwig_takes(*session_, std::move(pulled), !want_comp);
                        if (r.ok) {
                            migrate_vault_takes_to_project(*session_);
                            if (want_comp && session_->takes.size() >= 2) {
                                session_->view_mode = ViewMode::SwipeComp;
                            }
                        }
                        sg_chart_dirty_ = true;
                        if (audio_) {
                            audio_->bump_session_audio_gen();
                            audio_->publish_playback_snapshot(*session_);
                        }
                    }
                    view_start_samp_ = 0.0;
                    view_end_samp_ = static_cast<double>(std::max<int64_t>(SAMPLE_RATE * 4, total_timeline_samples()));
                    set_status(r.message);
                };
            });
        } else if (act == "select_output_device") {
            if (audio_) {
                bool ok = audio_->select_playback_device(pending_output_device_);
                set_status(ok ? ("Headphone output -> " + audio_->active_playback_device())
                              : ("Could not open output device: " + pending_output_device_));
            }
            pending_output_device_.clear();
        } else if (act == "replay_take") {
            if (audio_ && audio_->replay_take(pending_take_idx_)) {
                set_status("Replaying take on headphones (press R or click STOP to end).");
            } else {
                set_status("No audio buffer available to replay.");
            }
        } else if (act == "stop_replay") {
            if (audio_) audio_->stop_replay();
            set_status("Stopped take replay.");
        } else if (act == "gen_guide_layer") {
            bool ok = false;
            std::vector<std::string> added_ids;
            std::string added_desc;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (pending_gen_layer_role_ == "double_lr") {
                    bool ok_l = generate_ceiling_safe_layer_in_guide(*session_, "double_l");
                    bool ok_r = generate_ceiling_safe_layer_in_guide(*session_, "double_r");
                    ok = ok_l || ok_r;
                    if (ok_l) added_ids.push_back("double_l");
                    if (ok_r) added_ids.push_back("double_r");
                    added_desc = "Double L & Double R";
                } else {
                    ok = generate_ceiling_safe_layer_in_guide(*session_, pending_gen_layer_role_);
                    if (ok) {
                        std::string actual_id = pending_gen_layer_role_;
                        // harm_hi3 auto-routes to harm_lo3 when Lead >= D4 for vocal ceiling safety
                        if (pending_gen_layer_role_ == "harm_hi3") {
                            if (const VocalVariation* v = session_->vocal_guide.active_variation()) {
                                bool has_hi3 = false;
                                for (const auto& l : v->layers) if (l.id == "harm_hi3") has_hi3 = true;
                                if (!has_hi3) actual_id = "harm_lo3";
                            }
                        }
                        added_ids.push_back(actual_id);
                        if (actual_id == "harm_lo3") added_desc = "Harmony -3rd";
                        else if (actual_id == "harm_hi3") added_desc = "Harmony +3rd";
                        else if (actual_id == "oohs") added_desc = "Oohs Pad";
                        else added_desc = actual_id;
                    }
                }
                // Deliberately keep active_layer_id untouched (never hijack the vocalist off Lead!)
            }
            if (ok) {
                sg_flash_layer_ids_ = added_ids;
                sg_flash_until_ms_ = SDL_GetTicks() + 1800u;
                sg_chart_dirty_ = true;
                set_status("Added " + added_desc + " — click its pill in the Track Strip when ready to record.");
            } else {
                set_status("Load a Lead VocalGuide chart first before adding harmony or double tracks.");
            }
            pending_gen_layer_role_.clear();
        } else if (act == "remove_guide_layer") {
            std::string removed_name;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (VocalVariation* v = session_->vocal_guide.active_variation()) {
                    if (pending_remove_layer_id_ != "lead" && v->layers.size() > 1) {
                        for (auto it = v->layers.begin(); it != v->layers.end(); ++it) {
                            if (it->id == pending_remove_layer_id_) {
                                removed_name = it->name.empty() ? it->id : it->name;
                                v->layers.erase(it);
                                break;
                            }
                        }
                        if (!removed_name.empty()) {
                            session_->vocal_guide.active_layer_id = v->layers.front().id;
                            active_comp_layer_ = v->layers.front().id;
                        }
                    }
                }
            }
            if (!removed_name.empty()) {
                sg_chart_dirty_ = true;
                set_status("Removed track '" + removed_name + "' — returned to Lead.");
            }
            pending_remove_layer_id_.clear();
        } else if (act == "rerender_all_takes") {
            Session snap;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                sync_transient_snap_context(*session_);
                snap = *session_;
            }
            start_async_job("Applying Transient Snap across takes", [this, snap = std::move(snap)](AsyncJobState& js) mutable -> std::function<void()> {
                render_all_takes_session(snap);
                js.progress.store(0.95f, std::memory_order_release);
                return [this, snap = std::move(snap)]() mutable {
                    std::lock_guard<std::mutex> lk(*sess_mutex_);
                    for (const auto& ut : snap.takes) {
                        for (auto& dt : session_->takes) {
                            if (dt.id == ut.id) {
                                dt.rendered_audio = std::move(ut.rendered_audio);
                                dt.rendered_audio_snap = std::move(ut.rendered_audio_snap);
                                dt.waveform_peaks = std::move(ut.waveform_peaks);
                                dt.edited_midi = std::move(ut.edited_midi);
                                dt.dirty_render = false;
                                break;
                            }
                        }
                    }
                    if (audio_) {
                        audio_->bump_session_audio_gen();
                        audio_->publish_playback_snapshot(*session_);
                    }
                    set_status("Applied Transient Snap across all unlocked takes.");
                };
            });
        } else if (act == "align_all") {
            Session snap;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                snap = *session_;
            }
            start_async_job("Aligning & rendering all takes", [this, snap = std::move(snap)](AsyncJobState& js) mutable -> std::function<void()> {
                align_and_render_session(snap, false);
                js.progress.store(0.95f, std::memory_order_release);
                return [this, snap = std::move(snap)]() mutable {
                    std::lock_guard<std::mutex> lk(*sess_mutex_);
                    for (const auto& ut : snap.takes) {
                        for (auto& dt : session_->takes) {
                            if (dt.id == ut.id) {
                                dt.dtw_map_src = std::move(ut.dtw_map_src);
                                dt.rendered_audio = std::move(ut.rendered_audio);
                                dt.rendered_audio_snap = std::move(ut.rendered_audio_snap);
                                dt.waveform_peaks = std::move(ut.waveform_peaks);
                                dt.edited_midi = std::move(ut.edited_midi);
                                dt.metrics = ut.metrics;
                                dt.dirty_render = false;
                                break;
                            }
                        }
                    }
                    if (audio_) {
                        audio_->bump_session_audio_gen();
                        audio_->publish_playback_snapshot(*session_);
                    }
                    set_status("Aligned & rendered all unlocked takes (consonants locked 1:1, vowels smooth).");
                };
            });
        } else if (act == "realign_one" && pending_take_idx_ >= 0) {
            int tidx = pending_take_idx_;
            Take tk_copy, g_copy;
            bool has_g = false;
            int32_t rpc = 0, sk = SCALE_MINOR;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (tidx < static_cast<int>(session_->takes.size())) {
                    tk_copy = session_->takes[static_cast<size_t>(tidx)];
                    for (const auto& t : session_->takes) if (t.is_guide) { g_copy = t; has_g = true; break; }
                    rpc = session_->key_root_pc;
                    sk = session_->scale_kind;
                }
            }
            if (has_g && tk_copy.id > 0) {
                start_async_job("Re-aligning " + tk_copy.name, [this, tk = std::move(tk_copy), g = std::move(g_copy), rpc, sk](AsyncJobState&) mutable -> std::function<void()> {
                    align_take_to_guide(tk, g);
                    render_take(tk, &g, rpc, sk);
                    return [this, tk = std::move(tk)]() mutable {
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        for (auto& dt : session_->takes) {
                            if (dt.id == tk.id) {
                                dt.dtw_map_src = std::move(tk.dtw_map_src);
                                dt.rendered_audio = std::move(tk.rendered_audio);
                                dt.rendered_audio_snap = std::move(tk.rendered_audio_snap);
                                dt.waveform_peaks = std::move(tk.waveform_peaks);
                                dt.edited_midi = std::move(tk.edited_midi);
                                dt.metrics = tk.metrics;
                                dt.dirty_render = false;
                                if (audio_) {
                                    audio_->bump_session_audio_gen();
                                    audio_->publish_playback_snapshot(*session_);
                                }
                                set_status("Updated alignment for " + dt.name);
                                break;
                            }
                        }
                    };
                });
            }
        } else if (act == "reset_align_one" && pending_take_idx_ >= 0) {
            int tidx = pending_take_idx_;
            Take tk_copy, g_copy;
            bool has_g = false, valid_tk = false;
            int32_t rpc = 0, sk = SCALE_MINOR;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (tidx < static_cast<int>(session_->takes.size())) {
                    tk_copy = session_->takes[static_cast<size_t>(tidx)];
                    valid_tk = true;
                    for (const auto& t : session_->takes) if (t.is_guide) { g_copy = t; has_g = true; break; }
                    rpc = session_->key_root_pc;
                    sk = session_->scale_kind;
                }
            }
            if (valid_tk) {
                start_async_job("Resetting alignment for " + tk_copy.name, [this, tk = std::move(tk_copy), g = std::move(g_copy), has_g, rpc, sk](AsyncJobState&) mutable -> std::function<void()> {
                    reset_take_alignment(tk, has_g ? &g : nullptr, rpc, sk);
                    return [this, tk = std::move(tk)]() mutable {
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        for (auto& dt : session_->takes) {
                            if (dt.id == tk.id) {
                                dt.warp_pins = std::move(tk.warp_pins);
                                dt.dtw_map_src = std::move(tk.dtw_map_src);
                                dt.rendered_audio = std::move(tk.rendered_audio);
                                dt.rendered_audio_snap = std::move(tk.rendered_audio_snap);
                                dt.waveform_peaks = std::move(tk.waveform_peaks);
                                dt.edited_midi = std::move(tk.edited_midi);
                                dt.metrics = tk.metrics;
                                dt.dirty_render = false;
                                if (audio_) {
                                    audio_->bump_session_audio_gen();
                                    audio_->publish_playback_snapshot(*session_);
                                }
                                set_status("Reset manual pins & re-aligned " + dt.name);
                                break;
                            }
                        }
                    };
                });
            }
        } else if (act == "dup_harmony") {
            Session snap;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                snap = *session_;
            }
            if (!snap.takes.empty()) {
                start_async_job("Creating harmony clone", [this, snap = std::move(snap)](AsyncJobState&) mutable -> std::function<void()> {
                    static int h_cycle = 0;
                    static const int32_t HSEQ[5] = {HARM_THIRD_UP, HARM_THIRD_DOWN, HARM_FIFTH_UP, HARM_OCTAVE_UP, HARM_OCTAVE_DOWN};
                    static const float PSEQ[5] = {-0.55f, 0.55f, -0.75f, 0.75f, 0.0f};
                    int32_t hm = HSEQ[h_cycle % 5];
                    float pan = PSEQ[h_cycle % 5];
                    ++h_cycle;
                    int src = std::max(0, snap.selected_take_idx);
                    int ni = duplicate_take_as_harmony(snap, src, hm, pan);
                    Take created = (ni >= 0 && ni < static_cast<int>(snap.takes.size())) ? std::move(snap.takes[static_cast<size_t>(ni)]) : Take{};
                    return [this, ni, created = std::move(created)]() mutable {
                        if (ni < 0) return;
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        created.id = session_->next_take_id++;
                        session_->takes.push_back(std::move(created));
                        session_->selected_take_idx = static_cast<int>(session_->takes.size()) - 1;
                        session_->view_mode = ViewMode::PitchBlobs;
                        if (audio_) { audio_->bump_session_audio_gen(); audio_->publish_playback_snapshot(*session_); }
                        set_status("Created Harmony Clone: " + session_->takes.back().name + " — drag blobs to audition live!");
                    };
                });
            }
        } else if (act == "reanalyze_one" && pending_take_idx_ >= 0) {
            int tidx = pending_take_idx_;
            Take tk_copy;
            bool valid_tk = false;
            int32_t rpc = 0, sk = SCALE_MINOR;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (tidx < static_cast<int>(session_->takes.size())) {
                    tk_copy = session_->takes[static_cast<size_t>(tidx)];
                    valid_tk = true;
                    rpc = session_->key_root_pc;
                    sk = session_->scale_kind;
                }
            }
            if (valid_tk) {
                start_async_job("Re-analyzing " + tk_copy.name, [this, tk = std::move(tk_copy), rpc, sk](AsyncJobState&) mutable -> std::function<void()> {
                    analyze_take(tk, rpc, sk);
                    return [this, tk = std::move(tk)]() mutable {
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        for (auto& dt : session_->takes) {
                            if (dt.id == tk.id) {
                                int kept_id = dt.id;
                                dt = std::move(tk);
                                dt.id = kept_id;
                                if (audio_) { audio_->bump_session_audio_gen(); audio_->publish_playback_snapshot(*session_); }
                                set_status("Switched " + dt.name + " -> " + track_mode_name(dt.track_mode) + " mode.");
                                break;
                            }
                        }
                    };
                });
            }
        } else if (act == "dup_safe_harmony") {
            Session snap;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                snap = *session_;
            }
            if (!snap.takes.empty()) {
                start_async_job("Creating ceiling-safe harmony", [this, snap = std::move(snap)](AsyncJobState&) mutable -> std::function<void()> {
                    static int sh_cycle = 0;
                    static const int32_t HSEQ[5] = {HARM_THIRD_UP, HARM_THIRD_DOWN, HARM_FIFTH_UP, HARM_OCTAVE_UP, HARM_OCTAVE_DOWN};
                    static const float PSEQ[5] = {-0.45f, 0.45f, -0.55f, 0.0f, 0.0f};
                    int32_t hm = HSEQ[sh_cycle % 5];
                    float pan = PSEQ[sh_cycle % 5];
                    ++sh_cycle;
                    int src = std::max(0, snap.selected_take_idx);
                    int ni = duplicate_take_as_ceiling_safe_harmony(snap, src, hm, pan);
                    Take created = (ni >= 0 && ni < static_cast<int>(snap.takes.size())) ? std::move(snap.takes[static_cast<size_t>(ni)]) : Take{};
                    return [this, ni, created = std::move(created)]() mutable {
                        if (ni < 0) return;
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        created.id = session_->next_take_id++;
                        session_->takes.push_back(std::move(created));
                        session_->selected_take_idx = static_cast<int>(session_->takes.size()) - 1;
                        session_->view_mode = ViewMode::PitchBlobs;
                        if (audio_) { audio_->bump_session_audio_gen(); audio_->publish_playback_snapshot(*session_); }
                        set_status("Created Ceiling-Safe Harmony Clone: " + session_->takes.back().name + " (<= F4/G4 safe!)");
                    };
                });
            }
        } else if (act == "repair_word") {
            Session snap;
            int ti = 0;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                snap = *session_;
                ti = snap.selected_take_idx >= 0 ? snap.selected_take_idx : 0;
            }
            if (ti >= 0 && ti < static_cast<int>(snap.takes.size()) && !snap.takes[static_cast<size_t>(ti)].is_guide) {
                Take src = snap.takes[static_cast<size_t>(ti)];
                const int target_id = src.id;
                const std::string key_str = note_name_pc(snap.key_root_pc);
                const std::string sc_str = cli_scale_name(snap.scale_kind);
                double t0 = -1.0, t1 = -1.0;
                for (const auto& b : src.blobs) {
                    if (b.selected) {
                        double bs = static_cast<double>(std::max(0, b.start_frame)) * HOP_SEC;
                        double be = static_cast<double>(std::max(b.start_frame + 1, b.end_frame)) * HOP_SEC;
                        t0 = (t0 < 0.0) ? bs : std::min(t0, bs);
                        t1 = std::max(t1, be);
                    }
                }
                const std::string cli_path = find_nova_align_cli_path();
                const int32_t rpc = snap.key_root_pc;
                const int32_t sk = snap.scale_kind;
                start_async_job("Repairing word in " + src.name, [this, src = std::move(src), target_id, ti, key_str, sc_str, t0, t1, cli_path, rpc, sk](AsyncJobState& job) mutable -> std::function<void()> {
                    static std::atomic<uint64_t> seq{0};
                    uint64_t idv = seq.fetch_add(1, std::memory_order_relaxed);
                    fs::path tmp_in = fs::temp_directory_path() / ("nova-align-rw-in-" + std::to_string(getpid()) + "-" + std::to_string(idv) + ".wav");
                    fs::path tmp_out = fs::temp_directory_path() / ("nova-align-rw-out-" + std::to_string(getpid()) + "-" + std::to_string(idv) + ".wav");
                    const auto& buf = !src.rendered_audio.empty() ? src.rendered_audio : src.raw_audio;
                    std::string err;
                    if (buf.empty() || !save_wav_24bit_48k(tmp_in.string(), buf, &err)) {
                        return [this, err]() { set_status("Repair Word failed: no audio buffer (" + err + ")"); };
                    }
                    std::vector<std::string> args = {
                        cli_path, "repair-word",
                        "--input", tmp_in.string(),
                        "--output", tmp_out.string(),
                        "--key", key_str,
                        "--scale", sc_str,
                        "--json"
                    };
                    if (t0 >= 0.0 && t1 > t0 + 0.01) {
                        args.push_back("--start");
                        args.push_back(std::to_string(t0));
                        args.push_back("--end");
                        args.push_back(std::to_string(t1));
                    }
                    std::string out_js, err_txt;
                    bool ok = run_nova_align_cli_json(args, job.active_child_pid, job.cancel_requested, out_js, err_txt);
                    std::vector<float> repaired;
                    if (ok && json_extract_bool(out_js, "ok", false)) {
                        ok = load_audio_file_mono_48k(tmp_out.string(), repaired, &err);
                    } else {
                        ok = false;
                    }
                    std::error_code ec;
                    fs::remove(tmp_in, ec);
                    fs::remove(tmp_out, ec);
                    if (!ok || repaired.empty()) {
                        std::string why = json_extract_str(out_js, "error");
                        if (why.empty()) why = !err.empty() ? err : err_txt.substr(0, 120);
                        return [this, why]() { set_status("Repair Word failed: " + (why.empty() ? "unknown error" : why)); };
                    }
                    std::string backend = json_extract_str(out_js, "backend");
                    int declicked = static_cast<int>(std::llround(json_extract_num(out_js, "declicked_samples", 0.0)));
                    double pk = json_extract_num(out_js, "peak_dbfs", 0.0);
                    Take updated = src;
                    updated.raw_audio = repaired;
                    updated.rendered_audio = repaired;
                    updated.sample_count = static_cast<int64_t>(repaired.size());
                    updated.raw_audio_snap = std::make_shared<const std::vector<float>>(updated.raw_audio);
                    updated.rendered_audio_snap = std::make_shared<const std::vector<float>>(updated.rendered_audio);
                    updated.dirty_render = false;
                    analyze_take(updated, rpc, sk);
                    update_take_waveform_peaks(updated);
                    return [this, target_id, ti, backend, declicked, pk, updated = std::move(updated)]() mutable {
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        for (auto& dt : session_->takes) {
                            if (dt.id == target_id) {
                                push_undo_snapshot(ti);
                                dt.raw_audio = std::move(updated.raw_audio);
                                dt.rendered_audio = std::move(updated.rendered_audio);
                                dt.raw_audio_snap = std::move(updated.raw_audio_snap);
                                dt.rendered_audio_snap = std::move(updated.rendered_audio_snap);
                                dt.waveform_peaks = std::move(updated.waveform_peaks);
                                dt.blobs = std::move(updated.blobs);
                                dt.edited_midi = std::move(updated.edited_midi);
                                dt.raw_midi = std::move(updated.raw_midi);
                                dt.smooth_midi = std::move(updated.smooth_midi);
                                dt.sample_count = updated.sample_count;
                                dt.dirty_render = false;
                                if (audio_) { audio_->bump_session_audio_gen(); audio_->publish_playback_snapshot(*session_); }
                                std::ostringstream ss;
                                ss << "Repaired word (" << (backend.empty() ? "dsp" : backend)
                                   << ", declicked " << declicked << ", peak " << std::fixed << std::setprecision(1)
                                   << pk << " dBFS) — Ctrl+Z to undo.";
                                set_status(ss.str());
                                break;
                            }
                        }
                    };
                });
            }
        } else if (act == "belt_harmony") {
            Session snap;
            int ti = 0;
            const std::string iv = belt_interval_;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                snap = *session_;
                ti = snap.selected_take_idx >= 0 ? snap.selected_take_idx : 0;
            }
            if (ti >= 0 && ti < static_cast<int>(snap.takes.size())) {
                Take src = snap.takes[static_cast<size_t>(ti)];
                const std::string key_str = note_name_pc(snap.key_root_pc);
                const std::string sc_str = cli_scale_name(snap.scale_kind);
                const std::string cli_path = find_nova_align_cli_path();
                const int32_t rpc = snap.key_root_pc;
                const int32_t sk = snap.scale_kind;
                const std::string proj_dir = snap.project_dir;
                start_async_job("Creating " + iv + " belt double", [this, src = std::move(src), iv, key_str, sc_str, cli_path, rpc, sk, proj_dir](AsyncJobState& job) mutable -> std::function<void()> {
                    static std::atomic<uint64_t> seq{0};
                    uint64_t idv = seq.fetch_add(1, std::memory_order_relaxed);
                    fs::path tmp_in = fs::temp_directory_path() / ("nova-align-bh-in-" + std::to_string(getpid()) + "-" + std::to_string(idv) + ".wav");
                    fs::path out_dir = !proj_dir.empty()
                        ? (fs::path(proj_dir) / "recordings" / "nova-align" / "takes")
                        : (fs::temp_directory_path() / "nova-align-belt");
                    std::error_code ec;
                    fs::create_directories(out_dir, ec);
                    fs::path out_wav = out_dir / ("belt-" + std::to_string(src.id) + "-" + std::to_string(getpid()) + "-" + std::to_string(idv) + ".wav");
                    const auto& buf = !src.rendered_audio.empty() ? src.rendered_audio : src.raw_audio;
                    std::string err;
                    if (buf.empty() || !save_wav_24bit_48k(tmp_in.string(), buf, &err)) {
                        return [this, err]() { set_status("Belt Harmony failed: no audio buffer (" + err + ")"); };
                    }
                    std::vector<std::string> args = {
                        cli_path, "belt-harmony",
                        "--input", tmp_in.string(),
                        "--output", out_wav.string(),
                        "--interval", iv,
                        "--key", key_str,
                        "--scale", sc_str,
                        "--json"
                    };
                    std::string out_js, err_txt;
                    bool ok = run_nova_align_cli_json(args, job.active_child_pid, job.cancel_requested, out_js, err_txt);
                    std::vector<float> belt_audio;
                    if (ok && json_extract_bool(out_js, "ok", false)) {
                        ok = load_audio_file_mono_48k(out_wav.string(), belt_audio, &err);
                    } else {
                        ok = false;
                    }
                    fs::remove(tmp_in, ec);
                    if (!ok || belt_audio.empty()) {
                        std::string why = json_extract_str(out_js, "error");
                        if (why.empty()) why = !err.empty() ? err : err_txt.substr(0, 120);
                        return [this, why]() { set_status("Belt Harmony failed: " + (why.empty() ? "unknown error" : why)); };
                    }
                    std::string backend = json_extract_str(out_js, "backend");
                    int st = static_cast<int>(std::llround(json_extract_num(out_js, "interval_semitones", 0.0)));
                    double pk = json_extract_num(out_js, "peak_dbfs", 0.0);
                    Take created{};
                    created.name = src.name + " Belt " + iv;
                    created.source_wav_path = out_wav.string();
                    created.parent_take_id = src.id;
                    created.is_harmony_clone = true;
                    created.is_guide = false;
                    created.track_mode = TrackMode::VocalMono;
                    created.pan = (iv == "+3rd") ? -0.35f : ((iv == "+5th") ? 0.35f : 0.0f);
                    created.gain_db = -1.5f;
                    created.color_r = 0.68f; created.color_g = 0.42f; created.color_b = 1.0f;
                    created.timeline_offset_samples = src.timeline_offset_samples;
                    created.raw_audio = belt_audio;
                    created.rendered_audio = belt_audio;
                    created.sample_count = static_cast<int64_t>(belt_audio.size());
                    created.raw_audio_snap = std::make_shared<const std::vector<float>>(created.raw_audio);
                    created.rendered_audio_snap = std::make_shared<const std::vector<float>>(created.rendered_audio);
                    created.dirty_render = false;
                    analyze_take(created, rpc, sk);
                    update_take_waveform_peaks(created);
                    return [this, iv, st, pk, backend, created = std::move(created)]() mutable {
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        created.id = session_->next_take_id++;
                        session_->takes.push_back(std::move(created));
                        session_->selected_take_idx = static_cast<int>(session_->takes.size()) - 1;
                        session_->view_mode = ViewMode::PitchBlobs;
                        if (audio_) { audio_->bump_session_audio_gen(); audio_->publish_playback_snapshot(*session_); }
                        std::ostringstream ss;
                        ss << "Added " << iv << " Belt Double (+" << st << " st, "
                           << (backend.empty() ? "dsp" : backend) << ", peak "
                           << std::fixed << std::setprecision(1) << pk << " dBFS).";
                        set_status(ss.str());
                    };
                });
            }
        } else if (act == "snap_to_guide") {
            Session snap;
            int ti = 0, sc = 0;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                snap = *session_;
                ti = snap.selected_take_idx >= 0 ? snap.selected_take_idx : 0;
                if (ti >= 0 && ti < static_cast<int>(snap.takes.size())) {
                    sc = count_selected_blobs(snap.takes[static_cast<size_t>(ti)]);
                }
            }
            if (ti >= 0 && ti < static_cast<int>(snap.takes.size())) {
                int target_id = snap.takes[static_cast<size_t>(ti)].id;
                start_async_job("Snapping take to Vocal Guide", [this, snap = std::move(snap), ti, sc, target_id](AsyncJobState&) mutable -> std::function<void()> {
                    bool ok = snap_to_vocal_guide(snap, ti, 85.0f, 60.0f, 85.0f, sc > 0);
                    Take updated = (ok && ti < static_cast<int>(snap.takes.size())) ? std::move(snap.takes[static_cast<size_t>(ti)]) : Take{};
                    return [this, ok, sc, target_id, ti, updated = std::move(updated)]() mutable {
                        if (!ok) {
                            set_status("Snap to Vocal Guide needs a VocalGuide melody chart & vocal blobs.");
                            return;
                        }
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        for (auto& dt : session_->takes) {
                            if (dt.id == target_id) {
                                push_undo_snapshot(ti);
                                dt.blobs = std::move(updated.blobs);
                                dt.edited_midi = std::move(updated.edited_midi);
                                dt.rendered_audio = std::move(updated.rendered_audio);
                                dt.rendered_audio_snap = std::move(updated.rendered_audio_snap);
                                dt.waveform_peaks = std::move(updated.waveform_peaks);
                                dt.dirty_render = false;
                                if (audio_) { audio_->bump_session_audio_gen(); audio_->publish_playback_snapshot(*session_); }
                                set_status(std::string("Snapped ") +
                                           (sc > 0 ? (std::to_string(sc) + " selected note(s)") : dt.name) +
                                           " to Vocal Guide (85% lock, 60% drift smooth, 85% natural vibrato).");
                                break;
                            }
                        }
                    };
                });
            }
        } else if (act == "auto_comp_guide") {
            Session snap;
            std::string lid = active_comp_layer_;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                snap = *session_;
            }
            start_async_job("Running guide-aware Auto-Comp", [this, snap = std::move(snap), lid](AsyncJobState&) mutable -> std::function<void()> {
                auto_comp_layer_guide_aware(snap, lid);
                return [this, lid, cbl = std::move(snap.comp_by_layer), cs = std::move(snap.comp_slices),
                        mc = std::move(snap.master_comp_audio), ce = snap.comp_enabled]() mutable {
                    std::lock_guard<std::mutex> lk(*sess_mutex_);
                    session_->comp_by_layer = std::move(cbl);
                    session_->comp_slices = std::move(cs);
                    session_->master_comp_audio = std::move(mc);
                    session_->comp_enabled = ce;
                    if (audio_) { audio_->bump_session_audio_gen(); audio_->publish_playback_snapshot(*session_); }
                    set_status("Guide-Aware Auto-Comp stitched phrase slices for layer '" + lid + "'.");
                };
            });
        } else if (act == "punch_in_redo") {
            double b0 = std::max(0.0, pending_redo_overlay_.start_beat - 2.0);
            double b1 = std::max(b0 + 2.0, pending_redo_overlay_.end_beat + 1.0);
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                session_->view_mode = ViewMode::SingGuide;
                session_->vocal_guide.active_redo_overlays = {pending_redo_overlay_};
                double spb_r = 60.0 / std::max(40.0, session_->bpm);
                int64_t s0 = static_cast<int64_t>(std::llround(std::max(0.0, b0 - session_->timeline_start_beat) * spb_r * SAMPLE_RATE));
                int64_t s1 = static_cast<int64_t>(std::llround(std::max(0.5, b1 - session_->timeline_start_beat) * spb_r * SAMPLE_RATE));
                if (audio_) {
                    session_->capture_mode = CaptureMode::ManualArm;
                    audio_->set_loop(true, s0, s1);
                    audio_->seek_sample(s0);
                    audio_->set_capture_armed(true);
                    audio_->set_capture_mode(CaptureMode::ManualArm);
                }
            }
            if (on_cue_bitwig_loop_) on_cue_bitwig_loop_(b0, b1);
            set_status("Punch-In Redo armed for beats " + std::to_string(static_cast<int>(b0)) + ".." +
                       std::to_string(static_cast<int>(b1)) + " — " + pending_redo_overlay_.short_cue);
        } else if (act == "export_layers") {
            Session snap;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                snap = *session_;
            }
            start_async_job("Exporting layers to DAW", [this, snap = std::move(snap)](AsyncJobState&) mutable -> std::function<void()> {
                auto r = export_layers_to_bitwig(snap, {}, true);
                return [this, msg = r.message]() { set_status(msg); };
            });
        } else if (act == "auto_comp") {
            Session snap;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                snap = *session_;
            }
            start_async_job("Running Auto-Comp", [this, snap = std::move(snap)](AsyncJobState&) mutable -> std::function<void()> {
                auto_pick_swipe_comp(snap, 4.0);
                size_t cnt = snap.comp_slices.size();
                return [this, cnt, cs = std::move(snap.comp_slices), mc = std::move(snap.master_comp_audio),
                        ce = snap.comp_enabled]() mutable {
                    std::lock_guard<std::mutex> lk(*sess_mutex_);
                    session_->comp_slices = std::move(cs);
                    session_->master_comp_audio = std::move(mc);
                    session_->comp_enabled = ce;
                    if (audio_) { audio_->bump_session_audio_gen(); audio_->publish_playback_snapshot(*session_); }
                    set_status("Auto-Comp stitched best takes across " + std::to_string(cnt) + " bar slices.");
                };
            });
        } else if (act == "save_session") {
            save_session();
        } else if (act == "reload_session") {
            reload_session();
        } else if (act == "export_midi") {
            Session snap;
            int idx = 0;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                snap = *session_;
                idx = std::clamp(snap.selected_take_idx, 0, std::max(0, static_cast<int>(snap.takes.size()) - 1));
            }
            if (snap.takes.empty()) {
                set_status("Load a vocal or guitar take before exporting MIDI.");
            } else {
                start_async_job("Exporting MIDI", [this, snap = std::move(snap), idx](AsyncJobState&) mutable -> std::function<void()> {
                    std::string out_path;
                    auto r = export_midi_to_bitwig(snap, idx, &out_path);
                    std::string msg = r.message.empty()
                        ? (r.ok ? ("Exported MIDI -> " + fs::path(out_path).filename().string()) : "MIDI export failed.")
                        : r.message;
                    return [this, msg]() { set_status(msg); };
                });
            }
        } else if (act == "render_back") {
            Session snap;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                snap = *session_;
            }
            start_async_job("Returning audio to DAW", [this, snap = std::move(snap)](AsyncJobState&) mutable -> std::function<void()> {
                auto r = render_back_to_bitwig(snap);
                return [this, msg = r.message]() { set_status(msg); };
            });
        }
    }

    if (pending_seek_transport_) {
        double sb = pending_seek_beat_;
        bool sp = pending_seek_play_;
        pending_seek_transport_ = false;
        pending_seek_play_ = false;
        if (on_seek_transport_) {
            on_seek_transport_(sb, sp);
        }
    }

    if (pending_blob_preview_take_ >= 0 && pending_blob_preview_idx_ >= 0) {
        int p_ti = pending_blob_preview_take_;
        int p_bi = pending_blob_preview_idx_;
        pending_blob_preview_take_ = -1;
        pending_blob_preview_idx_ = -1;
        if (audio_) {
            audio_->trigger_blob_preview(p_ti, p_bi);
        }
    }

    if (pending_sg_preview_) {
        int pi = pending_sg_preview_pi_;
        int si = pending_sg_preview_si_;
        float midi = pending_sg_preview_midi_;
        float base_midi = pending_sg_preview_base_midi_;
        pending_sg_preview_ = false;
        if (audio_) {
            audio_->trigger_guide_note_preview(pi, si, midi, base_midi);
        }
    }

    if (pending_tone_preview_) {
        float midi = pending_tone_preview_midi_;
        std::string vow = pending_tone_preview_vowel_;
        int dur_ms = pending_tone_preview_ms_;
        pending_tone_preview_ = false;
        if (audio_) {
            audio_->trigger_midi_tone_preview(midi, vow, dur_ms);
        }
    }

    if (needs_re_render_take_ && !async_job_.running.load(std::memory_order_acquire)) {
        needs_re_render_take_ = false;
        Take tk_copy, g_copy;
        bool has_g = false, valid_tk = false;
        int32_t rpc = 0, sk = SCALE_MINOR;
        {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            sync_transient_snap_context(*session_);
            if (re_render_take_idx_ >= 0 && re_render_take_idx_ < static_cast<int>(session_->takes.size())) {
                tk_copy = session_->takes[static_cast<size_t>(re_render_take_idx_)];
                valid_tk = true;
                for (const auto& t : session_->takes) if (t.is_guide) { g_copy = t; has_g = true; break; }
                rpc = session_->key_root_pc;
                sk = session_->scale_kind;
            }
        }
        if (valid_tk) {
            start_async_job("Rendering " + tk_copy.name, [this, tk = std::move(tk_copy), g = std::move(g_copy), has_g, rpc, sk](AsyncJobState&) mutable -> std::function<void()> {
                render_take(tk, has_g ? &g : nullptr, rpc, sk);
                return [this, tk = std::move(tk)]() mutable {
                    std::lock_guard<std::mutex> lk(*sess_mutex_);
                    for (auto& dt : session_->takes) {
                        if (dt.id == tk.id) {
                            dt.rendered_audio = std::move(tk.rendered_audio);
                            dt.rendered_audio_snap = std::move(tk.rendered_audio_snap);
                            dt.waveform_peaks = std::move(tk.waveform_peaks);
                            dt.edited_midi = std::move(tk.edited_midi);
                            dt.dirty_render = false;
                            if (audio_) {
                                audio_->bump_session_audio_gen();
                                audio_->publish_playback_snapshot(*session_);
                            }
                            if (auto_punch_bitwig_ && pb_edit_min_frame_ >= 0 && pb_edit_max_frame_ > pb_edit_min_frame_) {
                                trigger_pb_section_punch_async(dt, pb_edit_min_frame_, pb_edit_max_frame_);
                                pb_edit_min_frame_ = -1;
                                pb_edit_max_frame_ = -1;
                            }
                            break;
                        }
                    }
                };
            });
        }
    }

    if (sg_prefs_dirty_save_) {
        sg_prefs_dirty_save_ = false;
        if (audio_) audio_->save_audio_calibration();
    }

    flush_pending_chart_sync();

    poll_sg_background_resynth();

    mouse_just_pressed_ = false;
    mouse_double_clicked_ = false;
    mouse_just_released_ = false;
    mouse_right_pressed_ = false;
}

bool WorkbenchUI::save_screenshot_png(const std::string& path) {
    int dw = win_w_, dh = win_h_;
    SDL_GetWindowSizeInPixels(window_, &dw, &dh);
    std::vector<uint8_t> bottom_up(static_cast<size_t>(dw) * dh * 4);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, dw, dh, GL_RGBA, GL_UNSIGNED_BYTE, bottom_up.data());

    std::vector<uint8_t> top_down(static_cast<size_t>(dw) * dh * 4);
    for (int y = 0; y < dh; ++y) {
        std::memcpy(top_down.data() + static_cast<size_t>(y) * dw * 4,
                    bottom_up.data() + static_cast<size_t>(dh - 1 - y) * dw * 4,
                    static_cast<size_t>(dw) * 4);
    }
    return write_rgba_png(path, dw, dh, top_down);
}

void WorkbenchUI::select_chord_note(int chord_idx, int note_idx) {
    selected_chord_idx_ = chord_idx;
    selected_chord_note_idx_ = note_idx;
}

void WorkbenchUI::set_view_range_sec(double start_sec, double end_sec) {
    double total = static_cast<double>(std::max<int64_t>(SAMPLE_RATE * 2, total_timeline_samples()));
    double s0 = std::clamp(start_sec * SAMPLE_RATE, 0.0, std::max(0.0, total - SAMPLE_RATE));
    double s1 = std::clamp(end_sec * SAMPLE_RATE, s0 + SAMPLE_RATE, total);
    view_start_samp_ = s0;
    view_end_samp_ = s1;
}

void WorkbenchUI::set_open_select(const std::string& id) {
    open_select_id_ = id;
    select_open_anim_ = id.empty() ? 0.0f : (snap_animations_ ? 1.0f : 0.0f);
    select_scroll_y_ = 0.0f;
}

void WorkbenchUI::set_demo_sg_selection(int count) {
    sg_selected_notes_.clear();
    sg_show_demo_tooltip_ = false;
    if (!session_ || count <= 0) return;
    const VocalLayer* l = session_->vocal_guide.active_layer();
    if (!l) return;
    for (int pi = 0; pi < static_cast<int>(l->phrases.size()) && static_cast<int>(sg_selected_notes_.size()) < count; ++pi) {
        for (int si = 0; si < static_cast<int>(l->phrases[static_cast<size_t>(pi)].syllables.size()) &&
                         static_cast<int>(sg_selected_notes_.size()) < count; ++si) {
            sg_selected_notes_.push_back({pi, si});
        }
    }
    if (!sg_selected_notes_.empty()) {
        sg_show_demo_tooltip_ = true;
    }
}

void WorkbenchUI::update_cursor_kind(int kind) {
    if (kind == current_cursor_kind_) return;
    current_cursor_kind_ = kind;
    SDL_Cursor* c = (kind == 1) ? cursor_ew_resize_ : ((kind == 2) ? cursor_move_ : cursor_default_);
    if (c) SDL_SetCursor(c);
}

void WorkbenchUI::dispatch_async_a2m(bool pull_first, bool keep_lyrics, bool use_current_take,
                                     const std::string& explicit_audio_file) {
    if (!session_ || !sess_mutex_) return;
    std::string pdir;
    double bpm_s = 128.0, start_b = 0.0;
    int32_t rpc = 0, sk = SCALE_MINOR;
    bool snap_sc = sg_a2m_snap_scale_;
    // Do NOT octave-fold a singer's own real sung audio above D4 down -12st during A2M transcription!
    bool fold_rng = false;
    (void)sg_a2m_fold_range_;
    VocalProfile prof;
    VocalLayer lyrics_copy;
    bool has_lyrics = false;
    std::vector<float> audio_copy;
    std::string src_wav = explicit_audio_file;
    const std::string target_tr = pull_first ? resolve_hosted_or_selected_track_name() : std::string("");

    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        pdir = session_->project_dir;
        bpm_s = std::max(40.0, session_->bpm);
        start_b = session_->timeline_start_beat;
        rpc = session_->key_root_pc;
        sk = session_->scale_kind;
        prof = session_->vocal_profile;
        if (keep_lyrics) {
            if (const VocalLayer* el = session_->vocal_guide.find_layer(session_->vocal_guide.active_variation_id, "lead")) {
                lyrics_copy = *el;
                has_lyrics = !lyrics_copy.phrases.empty();
            }
        }
        if (explicit_audio_file.empty() && (use_current_take || !pull_first)) {
            int pick = (session_->selected_take_idx >= 0 && session_->selected_take_idx < static_cast<int>(session_->takes.size()))
                ? session_->selected_take_idx
                : pick_best_lead_take_idx(*session_);
            if (pick >= 0 && pick < static_cast<int>(session_->takes.size())) {
                const auto& tk = session_->takes[static_cast<size_t>(pick)];
                audio_copy = tk.raw_audio;
                src_wav = tk.source_wav_path;
                // tk.raw_audio already begins with tk.timeline_offset_samples of leading silence
                // relative to session_->timeline_start_beat — never double-offset by tk.bw_clip_start_beat!
                start_b = (tk.timeline_offset_samples <= 0 && session_->timeline_start_beat <= 0.0 && tk.bw_clip_start_beat > 0.0)
                    ? tk.bw_clip_start_beat
                    : session_->timeline_start_beat;
            }
        }
    }

    start_async_job(pull_first ? "Pulling current track & building Guide"
                               : (!explicit_audio_file.empty() ? "Loading audio & building Guide" : "Converting take -> New Guide"),
                    [this, pull_first, keep_lyrics, has_lyrics, pdir, bpm_s, start_b, rpc, sk,
                     snap_sc, fold_rng, prof, target_tr, explicit_audio_file,
                     lyrics_copy = std::move(lyrics_copy),
                     audio_copy = std::move(audio_copy), src_wav = std::move(src_wav)](AsyncJobState& js) mutable -> std::function<void()> {
        DetachedBitwigPull pulled;
        bool did_pull = false;
        if (!explicit_audio_file.empty()) {
            std::string err;
            if (!load_audio_file_mono_48k(explicit_audio_file, audio_copy, &err) || audio_copy.empty()) {
                std::string msg = "Failed to load audio for Guide: " + (err.empty() ? explicit_audio_file : err);
                return [this, msg]() { set_status(msg); };
            }
            src_wav = explicit_audio_file;
        } else if (pull_first) {
            {
                std::lock_guard<std::mutex> lk(js.mutex);
                js.stage_label = "Pulling current track from DAW";
            }
            pulled = fetch_takes_from_bitwig_detached(pdir, bpm_s, rpc, sk, true, target_tr, false);
            did_pull = pulled.result.ok && !pulled.takes.empty();
            if (did_pull) {
                Session tmp_s;
                tmp_s.takes = pulled.takes;
                int pick = pick_best_lead_take_idx(tmp_s);
                if (pick >= 0) {
                    audio_copy = pulled.takes[static_cast<size_t>(pick)].raw_audio;
                    src_wav = pulled.takes[static_cast<size_t>(pick)].source_wav_path;
                    bpm_s = std::max(40.0, pulled.bpm);
                    start_b = pulled.timeline_start_beat;
                    if (pulled.has_key) { rpc = pulled.key_root_pc; sk = pulled.scale_kind; }
                }
            }
            js.progress.store(0.35f, std::memory_order_release);
        }
        if (js.cancel_requested.load(std::memory_order_acquire)) return nullptr;
        if (audio_copy.empty()) {
            std::string msg = pull_first && !pulled.result.message.empty()
                ? pulled.result.message
                : "No vocal take found to convert into an editable Guide.";
            return [this, msg]() { set_status(msg); };
        }

        AudioToGuideOptions opts;
        opts.start_beat = start_b;
        opts.bpm = bpm_s;
        opts.key_root_pc = rpc;
        opts.scale_kind = sk;
        opts.snap_to_scale = snap_sc;
        opts.map_existing_lyrics = keep_lyrics && has_lyrics;
        opts.fold_to_vocal_profile = fold_rng;
        opts.profile_floor_midi = prof.floor_midi;
        opts.profile_soft_ceiling_midi = (prof.volume_preference == "house_friendly_moderate")
            ? std::min(prof.sweet_ceiling_midi, prof.moderate_ceiling_midi)
            : prof.sweet_ceiling_midi;
        opts.profile_hard_ceiling_midi = prof.belt_ceiling_midi;

        if (opts.map_existing_lyrics) {
            {
                std::lock_guard<std::mutex> lk(js.mutex);
                js.stage_label = "Aligning lyrics (CTC / DP)";
            }
            js.progress.store(0.55f, std::memory_order_release);
            std::string tmp_wav;
            std::string use_wav = src_wav;
            if (use_wav.empty() || !std::filesystem::exists(use_wav)) {
                tmp_wav = "/tmp/nova-align-ui-ctc-" + std::to_string(getpid()) + ".wav";
                if (save_wav_24bit_48k(tmp_wav, audio_copy)) use_wav = tmp_wav;
            }
            if (!use_wav.empty()) {
                double dur_b = (static_cast<double>(audio_copy.size()) / static_cast<double>(SAMPLE_RATE)) * (bpm_s / 60.0);
                std::string eng;
                run_optional_ctc_word_aligner(use_wav, lyrics_copy, opts.start_beat, opts.bpm,
                                              opts.external_word_timings, &eng, dur_b, 12000,
                                              &js.cancel_requested, &js.active_child_pid);
            }
            if (!tmp_wav.empty()) {
                std::error_code ec;
                std::filesystem::remove(tmp_wav, ec);
            }
        }
        if (js.cancel_requested.load(std::memory_order_acquire)) return nullptr;

        {
            std::lock_guard<std::mutex> lk(js.mutex);
            js.stage_label = "Transcribing vocal pitch -> Guide";
        }
        js.progress.store(0.80f, std::memory_order_release);
        AudioToGuideResult res = convert_audio_to_vocal_guide_layer(
            audio_copy, opts, opts.map_existing_lyrics ? &lyrics_copy : nullptr);

        return [this, did_pull, pulled = std::move(pulled), res = std::move(res)]() mutable {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            if (did_pull) {
                merge_pulled_bitwig_takes(*session_, std::move(pulled), true);
                migrate_vault_takes_to_project(*session_);
            }
            if (!res.ok) {
                set_status(res.message);
                return;
            }
            // Non-destructive: NEVER overwrite var_a/var_b/var_c — create/upsert "From Live Vocals"!
            sg_undo_stack_.push(session_->vocal_guide);
            VocalVariation* target = nullptr;
            for (auto& v : session_->vocal_guide.variations) {
                if (v.id == "from_live_vocals" || v.source == "user:from_audio") {
                    target = &v;
                    break;
                }
            }
            if (!target) {
                VocalVariation nv;
                nv.id = "from_live_vocals";
                nv.name = "From Live Vocals";
                nv.source = "user:from_audio";
                session_->vocal_guide.variations.push_back(std::move(nv));
                target = &session_->vocal_guide.variations.back();
            } else {
                target->name = "From Live Vocals";
                target->source = "user:from_audio";
            }
            bool replaced = false;
            for (auto& l : target->layers) {
                if (l.id == "lead") {
                    l = std::move(res.layer);
                    replaced = true;
                    break;
                }
            }
            if (!replaced) target->layers.insert(target->layers.begin(), std::move(res.layer));
            session_->vocal_guide.active_variation_id = target->id;
            session_->vocal_guide.active_layer_id = "lead";
            active_comp_layer_ = "lead";
            session_->view_mode = ViewMode::SingGuide;
            ++session_->guide_revision;
            if (audio_) {
                audio_->sync_guide_state_from_session(session_->vocal_guide);
                audio_->request_guide_voice_reset();
            }
            sg_selected_notes_.clear();
            sg_chart_dirty_ = true;
            set_status(res.message + " -> 'From Live Vocals' (Ctrl+Z to undo)");
        };
    });
}

void WorkbenchUI::apply_sg_from_take_locked(int take_idx, bool keep_lyrics) {
    if (!session_ || !sess_mutex_) return;
    std::vector<float> audio_copy;
    std::string src_wav_path;
    AudioToGuideOptions opts;
    VocalLayer existing_lead_copy;
    bool has_existing = false;
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        if (take_idx < 0 || take_idx >= static_cast<int>(session_->takes.size())) return;
        const auto& tk = session_->takes[static_cast<size_t>(take_idx)];
        if (tk.raw_audio.empty()) {
            set_status("Selected take has no audio buffer to transcribe.");
            return;
        }
        audio_copy = tk.raw_audio;
        src_wav_path = tk.source_wav_path;
        opts.start_beat = session_->timeline_start_beat;
        opts.bpm = std::max(40.0, session_->bpm);
        opts.key_root_pc = session_->key_root_pc;
        opts.scale_kind = session_->scale_kind;
        opts.snap_to_scale = sg_a2m_snap_scale_;
        opts.fold_to_vocal_profile = false;
        opts.profile_floor_midi = session_->vocal_profile.floor_midi;
        opts.profile_soft_ceiling_midi = (session_->vocal_profile.volume_preference == "house_friendly_moderate")
            ? std::min(session_->vocal_profile.sweet_ceiling_midi, session_->vocal_profile.moderate_ceiling_midi)
            : session_->vocal_profile.sweet_ceiling_midi;
        opts.profile_hard_ceiling_midi = session_->vocal_profile.belt_ceiling_midi;
        opts.map_existing_lyrics = keep_lyrics;
        if (keep_lyrics) {
            if (const VocalLayer* el = session_->vocal_guide.find_layer(session_->vocal_guide.active_variation_id, "lead")) {
                existing_lead_copy = *el;
                has_existing = !existing_lead_copy.phrases.empty();
            }
        }
    }

    if (keep_lyrics && has_existing) {
        std::string tmp_wav;
        std::string use_wav = src_wav_path;
        if (use_wav.empty() || !std::filesystem::exists(use_wav)) {
            tmp_wav = "/tmp/nova-align-ui-ctc-" + std::to_string(SDL_GetTicks()) + ".wav";
            if (save_wav_24bit_48k(tmp_wav, audio_copy)) use_wav = tmp_wav;
        }
        if (!use_wav.empty()) {
            double dur_b = (static_cast<double>(audio_copy.size()) / static_cast<double>(SAMPLE_RATE)) * (opts.bpm / 60.0);
            std::string eng;
            run_optional_ctc_word_aligner(use_wav, existing_lead_copy, opts.start_beat, opts.bpm,
                                          opts.external_word_timings, &eng, dur_b);
        }
        if (!tmp_wav.empty()) {
            std::error_code ec;
            std::filesystem::remove(tmp_wav, ec);
        }
    }

    AudioToGuideResult res = convert_audio_to_vocal_guide_layer(
        audio_copy, opts, has_existing ? &existing_lead_copy : nullptr);
    if (!res.ok) {
        set_status(res.message);
        return;
    }

    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        sg_undo_stack_.push(session_->vocal_guide);
        VocalVariation* var = nullptr;
        for (auto& v : session_->vocal_guide.variations) {
            if (v.id == "from_live_vocals" || v.source == "user:from_audio") { var = &v; break; }
        }
        if (!var) {
            VocalVariation nv;
            nv.id = "from_live_vocals";
            nv.name = "From Live Vocals";
            nv.source = "user:from_audio";
            session_->vocal_guide.variations.push_back(std::move(nv));
            var = &session_->vocal_guide.variations.back();
        }
        bool replaced = false;
        for (auto& l : var->layers) {
            if (l.id == "lead") {
                l = std::move(res.layer);
                replaced = true;
                break;
            }
        }
        if (!replaced) {
            var->layers.insert(var->layers.begin(), std::move(res.layer));
        }
        session_->vocal_guide.active_variation_id = var->id;
        session_->vocal_guide.active_layer_id = "lead";
        active_comp_layer_ = "lead";
        ++session_->guide_revision;
        if (audio_) {
            audio_->sync_guide_state_from_session(session_->vocal_guide);
            audio_->request_guide_voice_reset();
        }
        sg_selected_notes_.clear();
        sg_chart_dirty_ = true;
    }
    set_status(res.message + " -> 'From Live Vocals' (Ctrl+Z to undo)");
}

void WorkbenchUI::render_sg_context_menu() {
    if (!sg_ctx_menu_open_ || !session_) return;
    VocalLayer* layer = session_->vocal_guide.active_layer();
    if (!layer) {
        sg_ctx_menu_open_ = false;
        return;
    }

    static const char* ITEMS[4] = {"Split Here", "Delete Note", "Snap to Key", "Duplicate"};
    static const char* SUBS[4]  = {"S", "Del", "Scale", "After"};
    const float menu_w = 188.0f;
    const float item_h = 28.0f;
    const float pad_v = 6.0f;
    const float menu_h = 4.0f * item_h + pad_v * 2.0f;
    float mx = std::clamp(sg_ctx_x_, 8.0f, std::max(8.0f, static_cast<float>(win_w_) - menu_w - 8.0f));
    float my = std::clamp(sg_ctx_y_, 8.0f, std::max(8.0f, static_cast<float>(win_h_) - menu_h - 8.0f));
    RectF mr{mx, my, menu_w, menu_h};

    draw_shadow_rect(mr.x, mr.y, mr.w, mr.h, 9.0f, 12.0f, 0.48f);
    fill_rounded_rect_grad(mr.x, mr.y, mr.w, mr.h, 9.0f, COL_POPOVER, lift_col(COL_POPOVER, -0.02f));
    stroke_rounded_rect(mr.x, mr.y, mr.w, mr.h, 9.0f, {COL_CYAN.r * 0.65f + 0.16f, COL_CYAN.g * 0.65f + 0.18f, COL_CYAN.b * 0.65f + 0.22f, 0.92f}, 1.2f);

    int chosen = -1;
    for (int i = 0; i < 4; ++i) {
        RectF ir{mr.x + 5.0f, mr.y + pad_v + static_cast<float>(i) * item_h, mr.w - 10.0f, item_h - 2.0f};
        bool hov = ir.contains(mouse_x_, mouse_y_);
        if (hov) {
            Color4 hb = (i == 1) ? Color4{0.34f, 0.10f, 0.15f, 0.92f} : Color4{0.16f, 0.22f, 0.30f, 0.92f};
            fill_rounded_rect(ir.x, ir.y, ir.w, ir.h, 6.0f, hb);
        }
        Color4 tc = (i == 1 && hov) ? COL_ROSE : (hov ? COL_TEXT : COL_TEXT_SUB);
        draw_text(ITEMS[i], ir.x + 10.0f, ir.y + 6.0f, tc, true, hov);
        float sw = measure_text_w(SUBS[i], true, false);
        draw_text(SUBS[i], ir.x + ir.w - sw - 8.0f, ir.y + 6.0f, COL_TEXT_DIM, true, false);
        if (hov && mouse_just_pressed_) chosen = i;
    }

    if (chosen >= 0) {
        sg_ctx_menu_open_ = false;
        std::vector<GuideNoteRef> targets = sg_selected_notes_;
        if (targets.empty() && sg_ctx_note_.phrase_idx >= 0) targets.push_back(sg_ctx_note_);

        if (chosen == 0 && sg_ctx_note_.phrase_idx >= 0) {
            VocalGuide snap = session_->vocal_guide;
            const float ctx_win_b = std::clamp(sg_zoom_bars_, 0.5f, 12.0f) * 4.0f;
            const float ctx_px_b = (sg_highway_rect_.w > 1.0f ? sg_highway_rect_.w : static_cast<float>(win_w_) - 56.0f) / std::max(0.25f, ctx_win_b);
            const double ctx_snap = resolve_snap_beats(ctx_px_b);
            const double ctx_min_d = (ctx_snap > 1e-6) ? std::clamp(ctx_snap, 0.03125, 0.125) : 0.03125;
            GuideNoteRef second{};
            if (guide_split_note(*layer, sg_ctx_note_, sg_ctx_beat_, ctx_min_d, &second)) {
                sg_undo_stack_.push(snap);
                sg_selected_notes_ = {second};
                mark_sg_phrase_dirty(sg_ctx_note_.phrase_idx);
                sg_chart_dirty_.store(true, std::memory_order_release);
                set_status("Sliced word into melisma segments (Ctrl+Z to undo).");
            }
        } else if (chosen == 1 && !targets.empty()) {
            VocalGuide before = session_->vocal_guide;
            sg_undo_stack_.push(before);
            int n_del = guide_delete_notes(*layer, targets);
            sg_selected_notes_.clear();
            if (n_del > 0) {
                for (int pi : diff_guide_phrase_indices(before, session_->vocal_guide)) mark_sg_phrase_dirty(pi);
                sg_chart_dirty_ = true;
                set_status("Deleted " + std::to_string(n_del) + " note(s) (Ctrl+Z to undo).");
            }
        } else if (chosen == 2 && !targets.empty()) {
            VocalGuide snap = session_->vocal_guide;
            if (guide_snap_notes_to_key(*layer, targets, session_->key_root_pc, session_->scale_kind)) {
                sg_undo_stack_.push(snap);
                for (const auto& t : targets) mark_sg_phrase_dirty(t.phrase_idx);
                sg_chart_dirty_ = true;
                set_status("Snapped " + std::to_string(targets.size()) + " note(s) to project key.");
            }
        } else if (chosen == 3 && sg_ctx_note_.phrase_idx >= 0) {
            VocalGuide snap = session_->vocal_guide;
            GuideNoteRef dup = guide_duplicate_note(*layer, sg_ctx_note_);
            if (dup.phrase_idx >= 0) {
                sg_undo_stack_.push(snap);
                sg_selected_notes_ = {dup};
                if (audio_ && dup.phrase_idx < static_cast<int>(layer->phrases.size()) &&
                    dup.syl_idx >= 0 && dup.syl_idx < static_cast<int>(layer->phrases[static_cast<size_t>(dup.phrase_idx)].syllables.size())) {
                    float dm = layer->phrases[static_cast<size_t>(dup.phrase_idx)]
                                   .syllables[static_cast<size_t>(dup.syl_idx)].midi_pitch;
                    if (dm > 12.0f) queue_tone_preview(dm, "AH", 200);
                }
                mark_sg_phrase_dirty(dup.phrase_idx);
                sg_dirty_since_ms_ = 0u;
                {
                    std::lock_guard<std::mutex> alk(sg_pending_audition_mutex_);
                    sg_pending_audition_after_resynth_ = dup;
                }
                sg_chart_dirty_ = true;
                set_status("Duplicated note cleanly after original (Ctrl+Z to undo).");
            }
        }
    } else if (mouse_just_pressed_ && !mr.contains(mouse_x_, mouse_y_)) {
        sg_ctx_menu_open_ = false;
    }
}

void WorkbenchUI::render_pb_context_menu() {
    if (!pb_ctx_menu_open_ || !session_) return;
    if (session_->selected_take_idx < 0 || session_->selected_take_idx >= static_cast<int>(session_->takes.size())) {
        pb_ctx_menu_open_ = false;
        return;
    }
    auto& tk = session_->takes[static_cast<size_t>(session_->selected_take_idx)];

    static const char* ITEMS[6] = {
        "Split Note Here",
        "Snap to Guide",
        "Snap to Key",
        "Smooth Drift (80%)",
        "Merge with Next",
        "Reset Note"
    };
    static const char* SUBS[6] = {"S", "Guide", "Scale", "<2.6Hz", "M", "0"};
    const float menu_w = 204.0f;
    const float item_h = 28.0f;
    const float pad_v = 6.0f;
    const float menu_h = 6.0f * item_h + pad_v * 2.0f;
    float mx = std::clamp(pb_ctx_x_, 8.0f, std::max(8.0f, static_cast<float>(win_w_) - menu_w - 8.0f));
    float my = std::clamp(pb_ctx_y_, 8.0f, std::max(8.0f, static_cast<float>(win_h_) - menu_h - 8.0f));
    RectF mr{mx, my, menu_w, menu_h};

    draw_shadow_rect(mr.x, mr.y, mr.w, mr.h, 9.0f, 12.0f, 0.48f);
    fill_rounded_rect_grad(mr.x, mr.y, mr.w, mr.h, 9.0f, COL_POPOVER, lift_col(COL_POPOVER, -0.02f));
    stroke_rounded_rect(mr.x, mr.y, mr.w, mr.h, 9.0f, {COL_VIOLET.r * 0.65f + 0.16f, COL_VIOLET.g * 0.65f + 0.18f, COL_VIOLET.b * 0.65f + 0.22f, 0.92f}, 1.2f);

    int chosen = -1;
    for (int i = 0; i < 6; ++i) {
        RectF ir{mr.x + 5.0f, mr.y + pad_v + static_cast<float>(i) * item_h, mr.w - 10.0f, item_h - 2.0f};
        bool hov = ir.contains(mouse_x_, mouse_y_);
        if (hov) {
            Color4 hb = (i == 5) ? Color4{0.34f, 0.10f, 0.15f, 0.92f} : Color4{0.18f, 0.20f, 0.32f, 0.92f};
            fill_rounded_rect(ir.x, ir.y, ir.w, ir.h, 6.0f, hb);
        }
        Color4 tc = (i == 5 && hov) ? COL_ROSE : (hov ? COL_TEXT : COL_TEXT_SUB);
        draw_text(ITEMS[i], ir.x + 10.0f, ir.y + 6.0f, tc, true, hov);
        float sw = measure_text_w(SUBS[i], true, false);
        draw_text(SUBS[i], ir.x + ir.w - sw - 8.0f, ir.y + 6.0f, COL_TEXT_DIM, true, false);
        if (hov && mouse_just_pressed_) chosen = i;
    }

    if (chosen >= 0) {
        pb_ctx_menu_open_ = false;
        bool edited = false;
        if (chosen == 0 && pb_ctx_blob_idx_ >= 0 && pb_ctx_blob_idx_ < static_cast<int>(tk.blobs.size())) {
            push_undo_snapshot();
            int f = pb_ctx_frame_;
            const auto& cb = tk.blobs[static_cast<size_t>(pb_ctx_blob_idx_)];
            if (f <= cb.start_frame + 5 || f >= cb.end_frame - 5) f = (cb.start_frame + cb.end_frame) / 2;
            if (split_blob_at_frame(tk, f)) {
                edited = true;
                set_status("Split sung note into two independent editable segments (Ctrl+Z to undo).");
            }
        } else if (chosen == 1) {
            pending_action_ = "snap_to_guide";
        } else if (chosen == 2) {
            push_undo_snapshot();
            for (auto& b : tk.blobs) {
                if (!b.selected) continue;
                float tgt = nearest_scale_midi(b.orig_midi + b.pitch_offset_st, session_->key_root_pc, session_->scale_kind);
                b.pitch_offset_st = std::clamp(tgt - b.orig_midi, -24.0f, 24.0f);
                b.pitch_snap_pct = 100.0f;
                b.custom_pitch_params = true;
                edited = true;
            }
        } else if (chosen == 3) {
            push_undo_snapshot();
            for (auto& b : tk.blobs) {
                if (!b.selected) continue;
                b.custom_pitch_params = true;
                b.drift_smooth_pct = 80.0f;
                edited = true;
            }
        } else if (chosen == 4 && pb_ctx_blob_idx_ >= 0) {
            push_undo_snapshot();
            if (merge_blob_with_next(tk, pb_ctx_blob_idx_)) {
                edited = true;
                set_status("Merged note with next neighbor (Ctrl+Z to undo).");
            }
        } else if (chosen == 5) {
            push_undo_snapshot();
            for (auto& b : tk.blobs) {
                if (!b.selected) continue;
                b.pitch_offset_st = 0.0f;
                b.pitch_snap_pct = 0.0f;
                b.drift_smooth_pct = 0.0f;
                b.vibrato_scale_pct = 100.0f;
                b.vib_add_depth_c = 0.0f;
                b.formant_shift_st = 0.0f;
                b.gain_db = 0.0f;
                b.custom_pitch_params = false;
                edited = true;
            }
        }
        if (edited) {
            compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
            re_render_take_idx_ = session_->selected_take_idx;
            needs_re_render_take_ = true;
        }
    } else if (mouse_just_pressed_ && !mr.contains(mouse_x_, mouse_y_)) {
        pb_ctx_menu_open_ = false;
    }
}

void WorkbenchUI::register_tooltip(const std::string& id, RectF anchor, const std::string& title,
                                   const std::string& desc, const std::string& shortcut) {
    if (has_frame_tooltip_ || is_select_open() || sg_ctx_menu_open_ || pb_ctx_menu_open_ || take_ctx_menu_open_ || mouse_down_) return;
    if (!anchor.contains(mouse_x_, mouse_y_)) return;
    has_frame_tooltip_ = true;
    frame_tooltip_ = {id, anchor, title, desc, shortcut};
}

void WorkbenchUI::render_hover_tooltip() {
    if (!has_frame_tooltip_ || is_select_open() || sg_ctx_menu_open_ || pb_ctx_menu_open_ || take_ctx_menu_open_ || mouse_down_) {
        active_tooltip_id_.clear();
        return;
    }
    const uint64_t now_ms = SDL_GetTicks();
    if (frame_tooltip_.id != active_tooltip_id_) {
        active_tooltip_id_ = frame_tooltip_.id;
        tooltip_hover_start_ms_ = now_ms;
        return;
    }
    constexpr uint64_t DWELL_MS = 350u;
    if (now_ms < tooltip_hover_start_ms_ + DWELL_MS) return;

    float fade = snap_animations_
        ? 1.0f
        : std::clamp(static_cast<float>(now_ms - (tooltip_hover_start_ms_ + DWELL_MS)) / 120.0f, 0.0f, 1.0f);
    if (fade < 0.99f) any_anim_active_ = true;

    const float title_w = measure_text_w(frame_tooltip_.title, true, true);
    const float sc_w = frame_tooltip_.shortcut.empty() ? 0.0f : (measure_text_w(frame_tooltip_.shortcut, true, true) + 14.0f);
    const float pad_x = 10.0f;
    const float max_text_w = 340.0f;

    // Cleanly wrap tooltip description across up to 2 lines so descriptions never truncate awkwardly
    std::vector<std::string> desc_lines;
    if (!frame_tooltip_.desc.empty()) {
        if (measure_text_w(frame_tooltip_.desc, true, false) <= max_text_w) {
            desc_lines.push_back(frame_tooltip_.desc);
        } else {
            std::string cur;
            std::istringstream iss(frame_tooltip_.desc);
            std::string word;
            while (iss >> word) {
                std::string cand = cur.empty() ? word : (cur + " " + word);
                if (!cur.empty() && measure_text_w(cand, true, false) > max_text_w && desc_lines.empty()) {
                    desc_lines.push_back(cur);
                    cur = word;
                } else {
                    cur = cand;
                }
            }
            if (!cur.empty()) desc_lines.push_back(cur);
            if (desc_lines.size() > 2) {
                desc_lines[1] = truncate_to_width(desc_lines[1], max_text_w, true, false);
                desc_lines.resize(2);
            } else if (desc_lines.size() == 2) {
                desc_lines[1] = truncate_to_width(desc_lines[1], max_text_w, true, false);
            }
        }
    }
    float max_line_w = 0.0f;
    for (const auto& ln : desc_lines) max_line_w = std::max(max_line_w, measure_text_w(ln, true, false));
    const float card_w = std::clamp(std::max(title_w + sc_w + (sc_w > 0 ? 10.0f : 0.0f), max_line_w) + pad_x * 2.0f, 160.0f, max_text_w + pad_x * 2.0f);
    const float card_h = (desc_lines.size() > 1) ? 58.0f : 44.0f;

    float tx = std::clamp(frame_tooltip_.anchor.x, 8.0f, std::max(8.0f, static_cast<float>(win_w_) - card_w - 8.0f));
    float below_y = frame_tooltip_.anchor.y + frame_tooltip_.anchor.h + 7.0f;
    float above_y = frame_tooltip_.anchor.y - card_h - 7.0f;
    float ty = (below_y + card_h <= static_cast<float>(win_h_) - 8.0f) ? below_y : std::max(8.0f, above_y);

    draw_shadow_rect(tx, ty, card_w, card_h, 8.0f, 10.0f, 0.44f * fade);
    fill_rounded_rect_grad(tx, ty, card_w, card_h, 8.0f,
                           {0.082f, 0.098f, 0.138f, 0.97f * fade},
                           {0.062f, 0.074f, 0.106f, 0.97f * fade});
    stroke_rounded_rect(tx, ty, card_w, card_h, 8.0f, {0.28f, 0.36f, 0.50f, 0.88f * fade}, 1.1f);

    draw_text(frame_tooltip_.title, tx + pad_x, ty + 6.0f, {COL_TEXT.r, COL_TEXT.g, COL_TEXT.b, fade}, true, true);
    if (!frame_tooltip_.shortcut.empty()) {
        float kx = tx + card_w - pad_x - sc_w;
        fill_rounded_rect(kx, ty + 5.0f, sc_w, 16.0f, 4.0f, {0.14f, 0.19f, 0.28f, 0.95f * fade});
        stroke_rounded_rect(kx, ty + 5.0f, sc_w, 16.0f, 4.0f, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.55f * fade}, 1.0f);
        draw_text(frame_tooltip_.shortcut, kx + 7.0f, ty + 6.0f, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, fade}, true, true);
    }
    for (size_t li = 0; li < desc_lines.size(); ++li) {
        draw_text(desc_lines[li], tx + pad_x, ty + 24.0f + static_cast<float>(li) * 14.0f,
                  {COL_TEXT_SUB.r, COL_TEXT_SUB.g, COL_TEXT_SUB.b, fade}, true, false);
    }
}

bool WorkbenchUI::run_qa_vocal_walkthrough(const std::string& out_dir) {
    namespace fs = std::filesystem;
    if (!session_ || !sess_mutex_ || !audio_) return false;
    std::error_code ec;
    fs::create_directories(out_dir, ec);

    auto emit_key = [&](SDL_Keycode key, SDL_Keymod mod = SDL_KMOD_NONE) {
        SDL_SetModState(mod);
        SDL_Event ev{};
        ev.type = SDL_EVENT_KEY_DOWN;
        ev.key.key = key;
        ev.key.mod = mod;
        ev.key.down = true;
        process_event(ev);
        SDL_SetModState(SDL_KMOD_NONE);
    };
    auto emit_mouse_move = [&](float x, float y) {
        SDL_Event ev{};
        ev.type = SDL_EVENT_MOUSE_MOTION;
        ev.motion.x = x;
        ev.motion.y = y;
        process_event(ev);
    };
    auto emit_mouse_btn = [&](bool down, float x, float y, Uint8 btn = SDL_BUTTON_LEFT) {
        SDL_Event ev{};
        ev.type = down ? SDL_EVENT_MOUSE_BUTTON_DOWN : SDL_EVENT_MOUSE_BUTTON_UP;
        ev.button.button = btn;
        ev.button.x = x;
        ev.button.y = y;
        ev.button.clicks = 1;
        process_event(ev);
    };
    auto pump_frames = [&](int n) {
        for (int i = 0; i < n; ++i) render_frame();
    };
    auto seek_beat = [&](double b) {
        double bpm_s = std::max(40.0, session_->bpm);
        double rel_sec = std::max(0.0, (b - session_->timeline_start_beat) * (60.0 / bpm_s));
        audio_->seek_sample(static_cast<int64_t>(std::llround(rel_sec * SAMPLE_RATE)));
    };
    auto save_png = [&](const std::string& name) {
        save_screenshot_png((fs::path(out_dir) / name).string());
    };

    auto guide_total_syls = [&]() -> int {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        const VocalLayer* ly = session_->vocal_guide.active_layer();
        if (!ly) return 0;
        int c = 0;
        for (const auto& ph : ly->phrases) c += static_cast<int>(ph.syllables.size());
        return c;
    };

    bool ok_all = true;
    int lead_syls_37_40 = 0;
    int ooh_syls_37_40 = 0;
    int rev_swells = 0;
    int syls_before_slice = 0, syls_after_slice = 0;
    bool melisma_created = false;
    bool slice_pitch_moved = false;
    float pitch_before_slice = 0.0f, pitch_after_slice = 0.0f;
    std::string lyric_before_slice, lyric_after_slice;
    std::string wav_before_resynth, wav_after_resynth;
    bool resynth_completed = false;
    int range_before = 0, range_after = 0, range_undo = 0, range_redo = 0;
    int pb_blobs_before = 0, pb_blobs_after = 0;
    bool pb_slice_ok = false;
    double elapsed_resynth_ms = 0.0;

    // 1. Guide & Sing — Verse 1A (Bars 9..16)
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        session_->view_mode = ViewMode::SingGuide;
        session_->vocal_guide.active_layer_id = "lead";
        sg_zoom_bars_ = 4.0f;
        lead_syls_37_40 = 0;
        if (const VocalLayer* lead = session_->vocal_guide.find_layer(session_->vocal_guide.active_variation_id, "lead")) {
            for (const auto& ph : lead->phrases) {
                for (const auto& s : ph.syllables) {
                    if (s.p_center_beat >= 144.0 && s.p_center_beat < 160.0) ++lead_syls_37_40;
                }
            }
        }
        if (const VocalLayer* ooh = session_->vocal_guide.find_layer(session_->vocal_guide.active_variation_id, "ooh_ah_pad")) {
            for (const auto& ph : ooh->phrases) {
                for (const auto& s : ph.syllables) {
                    if (s.p_center_beat >= 144.0 && s.p_center_beat < 160.0) ++ooh_syls_37_40;
                }
            }
        }
        if (const VocalLayer* rv = session_->vocal_guide.find_layer(session_->vocal_guide.active_variation_id, "reverse_swell")) {
            rev_swells = static_cast<int>(rv->phrases.size());
        }
    }
    seek_beat(34.5);
    pump_frames(18);
    save_png("01_guide_verse_bars9_16.png");

    // 2. Guide & Sing — Chorus Hook (Bars 33..36) + Open Drop 1B (Bars 37..40) on Lead
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        sg_zoom_bars_ = 3.0f; // Wait: use 2.5 or 3.0? Keep 2.5 => 10 beats, better 2.25 -> 9b; use 6.0 bars centered at 137 -> shows bars 32..38, or 2.5 -> let's use 2.5 at beat 137? No, beat_left = now - 0.2*win_beats!
        sg_zoom_bars_ = 2.5f; // 10 beats; set 6.0 => 24b, at now=137 => beat_left=132.2 (Bar 34.05) .. 156.2 (Bar 40.05)
        sg_zoom_bars_ = 6.0f;
    }
    seek_beat(132.8); // beat_left = 128.0 (Bar 33.0) .. beat_right = 152.0 (Bar 39.0)
    // Shift slightly so bars 33..41 show cleanly
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        sg_zoom_bars_ = 2.5f;
        sg_zoom_bars_ = 3.0f;
        sg_zoom_bars_ = 8.0f; // 32b: at now=134.4 -> left=128.0 (Bar 33.0) .. right=160.0 (Bar 41.0)
    }
    seek_beat(134.4);
    pump_frames(18);
    save_png("02_guide_chorus_open_drop_lead.png");

    // 3. Guide & Sing — Soaring Oohs & Ahs layer across Drop 1B (Bars 37..40)
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        if (session_->vocal_guide.find_layer(session_->vocal_guide.active_variation_id, "ooh_ah_pad")) {
            session_->vocal_guide.active_layer_id = "ooh_ah_pad";
        }
        sg_zoom_bars_ = 6.0f;
    }
    seek_beat(144.0);
    pump_frames(18);
    save_png("03_guide_soaring_oohs_bars37_40.png");

    // 4. Slicer Click-Slice-Drag Melisma + Pitch Bend + Glide/Drift + Live Background Resynthesis
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        session_->vocal_guide.active_layer_id = "lead";
        sg_zoom_bars_ = 2.0f; // 8 beats: clear wide targets for mouse slicing!
        if (const VocalLayer* ly = session_->vocal_guide.active_layer()) {
            wav_before_resynth = ly->guide_vocal_path;
        }
    }
    seek_beat(34.0); // beat_left = 32.4 .. 40.4
    pump_frames(24);
    emit_key(SDLK_C);
    pump_frames(2);

    // Find a visible syllable >= 0.45b inside sg_highway_rect_
    int tgt_pi = -1, tgt_si = -1;
    double tgt_mid_b = 0.0;
    float tgt_sx = 0.0f, tgt_sy = 0.0f;
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        const double win_beats = static_cast<double>(std::clamp(sg_zoom_bars_, 0.5f, 12.0f)) * 4.0;
        const double now_b = audio_->interpolated_song_beat();
        const double beat_left = now_b - win_beats * 0.20;
        const double beat_right = beat_left + win_beats;
        if (const VocalLayer* ly = session_->vocal_guide.active_layer()) {
            for (int pi = 0; pi < static_cast<int>(ly->phrases.size()) && tgt_pi < 0; ++pi) {
                const auto& ph = ly->phrases[static_cast<size_t>(pi)];
                for (int si = 0; si < static_cast<int>(ph.syllables.size()); ++si) {
                    const auto& sy = ph.syllables[static_cast<size_t>(si)];
                    if (sy.duration_beats >= 0.45 && sy.p_center_beat >= beat_left + 0.3 &&
                        sy.p_center_beat + sy.duration_beats <= beat_right - 0.3 && sy.midi_pitch > 24.0f) {
                        tgt_pi = pi;
                        tgt_si = si;
                        tgt_mid_b = sy.p_center_beat + sy.duration_beats * 0.5;
                        pitch_before_slice = sy.midi_pitch;
                        lyric_before_slice = ph.lyric_display;
                        float u = (sy.midi_pitch - sing_min_midi_) / std::max(1.0f, sing_max_midi_ - sing_min_midi_);
                        tgt_sx = sg_highway_rect_.x + static_cast<float>((tgt_mid_b - beat_left) / win_beats) * sg_highway_rect_.w;
                        tgt_sy = sg_highway_rect_.y + sg_highway_rect_.h * (1.0f - u);
                        break;
                    }
                }
            }
        }
    }
    syls_before_slice = guide_total_syls();
    if (tgt_pi >= 0) {
        emit_mouse_move(tgt_sx, tgt_sy);
        pump_frames(2);
        emit_mouse_btn(true, tgt_sx, tgt_sy);
        pump_frames(2);
        emit_mouse_move(tgt_sx, std::max(sg_highway_rect_.y + 24.0f, tgt_sy - 56.0f));
        pump_frames(2);
        emit_mouse_btn(false, tgt_sx, std::max(sg_highway_rect_.y + 24.0f, tgt_sy - 56.0f));
        pump_frames(2);
    }
    syls_after_slice = guide_total_syls();
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        VocalLayer* ly = session_->vocal_guide.active_layer();
        if (ly && tgt_pi >= 0 && tgt_pi < static_cast<int>(ly->phrases.size())) {
            auto& ph = ly->phrases[static_cast<size_t>(tgt_pi)];
            lyric_after_slice = ph.lyric_display;
            if (tgt_si + 1 < static_cast<int>(ph.syllables.size())) {
                const auto& rsy = ph.syllables[static_cast<size_t>(tgt_si + 1)];
                melisma_created = (rsy.is_melisma || rsy.text == "-");
                pitch_after_slice = rsy.midi_pitch;
                slice_pitch_moved = (std::fabs(pitch_after_slice - pitch_before_slice) >= 0.5f);
            }
            // Adjust Glide & Drift on the target phrase to test cubic Hermite S-curve rendering & live resynth
            for (auto& s : ph.syllables) {
                s.glide_ms = 170.0f;
                s.drift_pct = 135.0f;
            }
            mark_sg_phrase_dirty(tgt_pi);
        }
    }
    const uint64_t t_res_start = SDL_GetTicks();
    bool saw_busy = false;
    while ((SDL_GetTicks() - t_res_start) < 9000u) {
        render_frame();
        if (sg_resynth_busy_.load(std::memory_order_acquire)) saw_busy = true;
        if (!sg_needs_phrase_resynth_ && !sg_resynth_busy_.load(std::memory_order_acquire) &&
            (saw_busy || (SDL_GetTicks() - t_res_start) >= 1200u)) {
            break;
        }
        SDL_Delay(16);
    }
    elapsed_resynth_ms = static_cast<double>(SDL_GetTicks() - t_res_start);
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        if (const VocalLayer* ly = session_->vocal_guide.active_layer()) {
            wav_after_resynth = ly->guide_vocal_path;
            resynth_completed = (!wav_after_resynth.empty() && fs::exists(wav_after_resynth) &&
                                 !ly->guide_vocal_audio.empty() &&
                                 (wav_after_resynth != wav_before_resynth || saw_busy));
        }
    }
    save_png("04_slicer_chop_bend_and_live_resynth.png");

    // 5. Time-Range Selector [T] + Boundary Slice [S] + Undo / Redo
    range_before = guide_total_syls();
    emit_key(SDLK_T);
    pump_frames(2);
    float rx0 = sg_highway_rect_.x + sg_highway_rect_.w * 0.25f;
    float rx1 = sg_highway_rect_.x + sg_highway_rect_.w * 0.65f;
    float ry = sg_highway_rect_.y + 18.0f; // Empty top strip of grid so drag initiates TimeRange!
    emit_mouse_move(rx0, ry);
    pump_frames(2);
    emit_mouse_btn(true, rx0, ry);
    pump_frames(2);
    emit_mouse_move(rx1, ry);
    pump_frames(2);
    emit_mouse_btn(false, rx1, ry);
    pump_frames(2);
    emit_key(SDLK_S);
    pump_frames(3);
    range_after = guide_total_syls();
    save_png("05_range_slice_and_undo_redo.png");
    emit_key(SDLK_Z, SDL_KMOD_CTRL);
    pump_frames(2);
    range_undo = guide_total_syls();
    emit_key(SDLK_Y, SDL_KMOD_CTRL);
    pump_frames(2);
    range_redo = guide_total_syls();

    // 6. Clean Unclipped Part v and Options v Dropdown Menus
    emit_key(SDLK_V);
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        sg_zoom_bars_ = 4.0f;
    }
    seek_beat(34.5);
    set_open_select("sel_sg_part");
    pump_frames(4);
    save_png("06a_part_menu.png");
    set_open_select("sel_sg_setup");
    pump_frames(4);
    save_png("06b_options_menu.png");
    set_open_select("");

    // 7. 2 Tune Vocal — Click-Slice-Drag PitchBlob + Clean Mode Strip + Collapsed/Expanded Sidebar
    emit_key(SDLK_2);
    int vocal_ti = -1;
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        for (int i = 0; i < static_cast<int>(session_->takes.size()); ++i) {
            if (session_->takes[static_cast<size_t>(i)].track_mode != TrackMode::GuitarPoly &&
                !session_->takes[static_cast<size_t>(i)].blobs.empty()) {
                vocal_ti = i;
                break;
            }
        }
        if (vocal_ti >= 0) {
            session_->selected_take_idx = vocal_ti;
            const auto& tk = session_->takes[static_cast<size_t>(vocal_ti)];
            pb_blobs_before = static_cast<int>(tk.blobs.size());
            // Frame the first substantial blob cleanly
            int pick_bi = 0;
            for (int bi = 0; bi < static_cast<int>(tk.blobs.size()); ++bi) {
                if (tk.blobs[static_cast<size_t>(bi)].end_frame - tk.blobs[static_cast<size_t>(bi)].start_frame >= 14) {
                    pick_bi = bi;
                    break;
                }
            }
            const auto& b = tk.blobs[static_cast<size_t>(pick_bi)];
            double s0 = static_cast<double>(b.start_frame) * HOP_SAMPLES / SAMPLE_RATE;
            view_start_samp_ = std::max(0.0, (s0 - 0.8) * SAMPLE_RATE);
            view_end_samp_ = view_start_samp_ + 4.5 * SAMPLE_RATE;
            pitch_min_midi_ = std::clamp(b.orig_midi - 8.0f, 32.0f, 62.0f);
            pitch_max_midi_ = pitch_min_midi_ + 18.0f;
        }
        inspector_show_advanced_ = false;
    }
    emit_key(SDLK_C);
    pump_frames(4);
    if (vocal_ti >= 0) {
        float bx = 0.0f, by = 0.0f;
        bool found_blob = false;
        {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            const auto& tk = session_->takes[static_cast<size_t>(vocal_ti)];
            RectF grid{SIDEBAR_W + PIANO_W, TOP_BAR_H + MODE_STRIP_H + RULER_H,
                       static_cast<float>(win_w_) - SIDEBAR_W - PIANO_W,
                       static_cast<float>(win_h_) - TOP_BAR_H - MODE_STRIP_H - RULER_H - BOTTOM_BAR_H};
            for (const auto& b : tk.blobs) {
                if (b.end_frame - b.start_frame >= 14) {
                    double sm = 0.5 * static_cast<double>(b.start_frame + b.end_frame) * HOP_SAMPLES;
                    if (sm > view_start_samp_ + 4800 && sm < view_end_samp_ - 4800) {
                        bx = grid.x + static_cast<float>((sm - view_start_samp_) / (view_end_samp_ - view_start_samp_)) * grid.w;
                        float m = b.orig_midi + b.pitch_offset_st;
                        float u = (m - pitch_min_midi_) / std::max(1.0f, pitch_max_midi_ - pitch_min_midi_);
                        by = grid.y + grid.h * (1.0f - u);
                        found_blob = true;
                        break;
                    }
                }
            }
        }
        if (found_blob) {
            emit_mouse_move(bx, by);
            pump_frames(2);
            emit_mouse_btn(true, bx, by);
            pump_frames(2);
            emit_mouse_move(bx, by - 36.0f);
            pump_frames(2);
            emit_mouse_btn(false, bx, by - 36.0f);
            pump_frames(3);
        }
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        pb_blobs_after = static_cast<int>(session_->takes[static_cast<size_t>(vocal_ti)].blobs.size());
        pb_slice_ok = (pb_blobs_after > pb_blobs_before);
    }
    save_png("07_tune_vocal_slice_and_sidebar.png");

    // 8. Expanded Advanced Options + 3 Align Layers view
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        inspector_show_advanced_ = true;
    }
    emit_key(SDLK_3);
    pump_frames(6);
    save_png("08_align_layers_advanced.png");

    // Evaluate assertions
    ok_all = (lead_syls_37_40 == 0) &&
             (ooh_syls_37_40 > 0) &&
             (rev_swells > 0) &&
             (syls_after_slice > syls_before_slice) &&
             melisma_created &&
             slice_pitch_moved &&
             resynth_completed &&
             (range_undo <= range_after);
    if (vocal_ti >= 0) ok_all = ok_all && pb_slice_ok;

    std::ofstream sf((fs::path(out_dir) / "summary.json").string());
    sf << "{\n"
       << "  \"ok\": " << (ok_all ? "true" : "false") << ",\n"
       << "  \"lead_syls_bars_37_40\": " << lead_syls_37_40 << ",\n"
       << "  \"ooh_syls_bars_37_40\": " << ooh_syls_37_40 << ",\n"
       << "  \"reverse_swells\": " << rev_swells << ",\n"
       << "  \"syls_before_slice\": " << syls_before_slice << ",\n"
       << "  \"syls_after_slice\": " << syls_after_slice << ",\n"
       << "  \"melisma_created\": " << (melisma_created ? "true" : "false") << ",\n"
       << "  \"pitch_before_slice\": " << pitch_before_slice << ",\n"
       << "  \"pitch_after_slice\": " << pitch_after_slice << ",\n"
       << "  \"slice_pitch_moved\": " << (slice_pitch_moved ? "true" : "false") << ",\n"
       << "  \"lyric_before_slice\": \"" << ui_json_esc(lyric_before_slice) << "\",\n"
       << "  \"lyric_after_slice\": \"" << ui_json_esc(lyric_after_slice) << "\",\n"
       << "  \"resynth_completed\": " << (resynth_completed ? "true" : "false") << ",\n"
       << "  \"resynth_elapsed_ms\": " << elapsed_resynth_ms << ",\n"
       << "  \"wav_changed\": " << (wav_after_resynth != wav_before_resynth ? "true" : "false") << ",\n"
       << "  \"range_before\": " << range_before << ",\n"
       << "  \"range_after\": " << range_after << ",\n"
       << "  \"range_undo\": " << range_undo << ",\n"
       << "  \"range_redo\": " << range_redo << ",\n"
       << "  \"pb_blobs_before\": " << pb_blobs_before << ",\n"
       << "  \"pb_blobs_after\": " << pb_blobs_after << ",\n"
       << "  \"pb_slice_ok\": " << (pb_slice_ok ? "true" : "false") << "\n"
       << "}\n";
    return ok_all;
}

} // namespace nova_align
