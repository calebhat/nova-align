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
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <thread>
#include <zlib.h>

namespace nova_align {

namespace fs = std::filesystem;

namespace {

static constexpr float TOP_BAR_H = 56.0f;
static constexpr float BOTTOM_BAR_H = 32.0f;
static constexpr float SIDEBAR_W = 326.0f;
static constexpr float RULER_H = 34.0f;
static constexpr float PIANO_W = 56.0f;
static constexpr float SCROLLBAR_W = 7.0f;
static constexpr float BACKING_STRIP_H = 58.0f;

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
    // Non-blocking swap prevents Wayland/Hyprland wl_surface_frame __futex_wait freezes when occluded!
    SDL_GL_SetSwapInterval(0);

    cursor_default_ = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_DEFAULT);
    cursor_ew_resize_ = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_EW_RESIZE);
    cursor_move_ = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_MOVE);

    std::string fp_reg = find_font_path(false);
    std::string fp_bold = find_font_path(true);
    if (!fp_reg.empty()) {
        font_reg_ = TTF_OpenFont(fp_reg.c_str(), 13.5f);
        font_small_ = TTF_OpenFont(fp_reg.c_str(), 12.0f);
        font_choir_next_ = TTF_OpenFont(fp_reg.c_str(), 18.0f);
    }
    if (!fp_bold.empty()) {
        font_bold_ = TTF_OpenFont(fp_bold.c_str(), 13.5f);
        font_small_bold_ = TTF_OpenFont(fp_bold.c_str(), 12.0f);
        font_choir_cur_ = TTF_OpenFont(fp_bold.c_str(), 28.0f);
        font_choir_med_ = TTF_OpenFont(fp_bold.c_str(), 22.0f);
    }
    if (!font_bold_) font_bold_ = font_reg_;
    if (!font_small_bold_) font_small_bold_ = font_small_;
    if (!font_choir_cur_) font_choir_cur_ = font_bold_;
    if (!font_choir_med_) font_choir_med_ = font_choir_cur_;
    if (!font_choir_next_) font_choir_next_ = font_reg_;
    return true;
}

void WorkbenchUI::shutdown() {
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
        sg_zoom_bars_ = std::clamp(audio_->sing_zoom_bars(), 1.5f, 12.0f);
    } else if (session_) {
        sg_zoom_bars_ = std::clamp(session_->vocal_guide.zoom_bars, 1.5f, 12.0f);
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

void WorkbenchUI::sync_shm_session_path(const std::string& path) {
    if (audio_ && audio_->shared_sync()) {
        AlignSharedSync* shm = audio_->shared_sync();
        std::snprintf(shm->session_path, sizeof(shm->session_path), "%s", path.c_str());
    }
}

bool WorkbenchUI::load_backing_file(const std::string& path) {
    if (!session_ || !sess_mutex_ || path.empty()) return false;
    std::string err;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        ok = load_backing_track(*session_, path, &err);
    }
    if (ok) {
        double total = static_cast<double>(std::max<int64_t>(SAMPLE_RATE * 4, total_timeline_samples()));
        if (view_end_samp_ < total) view_end_samp_ = total;
        set_status("Loaded Backing Reference Bed: " + fs::path(path).filename().string() + " (muted from export).");
    } else {
        set_status("Failed to load Backing Bed: " + (err.empty() ? path : err));
    }
    return ok;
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
            sg_zoom_bars_ = std::clamp(session_->vocal_guide.zoom_bars, 1.5f, 12.0f);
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

void WorkbenchUI::load_audio_files(const std::vector<std::string>& paths) {
    if (!session_ || !sess_mutex_ || paths.empty()) return;

    static const float PALETTE[6][3] = {
        {0.00f, 0.88f, 1.00f},
        {0.20f, 0.94f, 0.68f},
        {1.00f, 0.68f, 0.18f},
        {0.72f, 0.50f, 1.00f},
        {1.00f, 0.42f, 0.62f},
        {0.35f, 0.78f, 1.00f},
    };

    std::vector<Take> newly_loaded;
    for (const auto& p : paths) {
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
            newly_loaded.push_back(std::move(tk));
        }
    }
    if (newly_loaded.empty()) return;

    // Parallel analyze all dropped files!
    int32_t rpc = session_->key_root_pc;
    int32_t sk = session_->scale_kind;
    std::vector<std::thread> workers;
    for (size_t i = 0; i < newly_loaded.size(); ++i) {
        workers.emplace_back([&, i, rpc, sk]() { analyze_take(newly_loaded[i], rpc, sk); });
    }
    for (auto& w : workers) w.join();

    {
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        bool had_guide = false;
        for (const auto& t : session_->takes) if (t.is_guide) had_guide = true;

        for (auto& tk : newly_loaded) {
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
    }

    view_start_samp_ = 0.0;
    view_end_samp_ = static_cast<double>(std::max<int64_t>(SAMPLE_RATE * 4, total_timeline_samples()));
    set_status("Loaded " + std::to_string(newly_loaded.size()) + " take(s). Click ALIGN ALL or double-click a lane to add warp pins.");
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
    compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
    re_render_take_idx_ = e.take_idx;
    needs_re_render_take_ = true;
}

void WorkbenchUI::push_undo_snapshot(int take_idx) {
    if (!session_) return;
    int ti = (take_idx >= 0) ? take_idx : session_->selected_take_idx;
    if (ti < 0 || ti >= static_cast<int>(session_->takes.size())) return;
    undo_stack_.push_back(capture_undo_entry(ti));
    if (undo_stack_.size() > 48) undo_stack_.erase(undo_stack_.begin());
    redo_stack_.clear();
}

void WorkbenchUI::undo() {
    if (!session_) return;
    if (session_->view_mode == ViewMode::SingGuide) {
        if (!sg_undo_stack_.undo(session_->vocal_guide)) {
            set_status("Nothing to undo in Piano Roll.");
            return;
        }
        sg_selected_notes_.clear();
        sg_ctx_menu_open_ = false;
        if (audio_) audio_->sync_guide_state_from_session(session_->vocal_guide);
        sg_chart_dirty_ = true;
        set_status("Undid Piano Roll edit (" + std::to_string(sg_undo_stack_.undo_states.size()) + " undo left).");
        return;
    }
    if (undo_stack_.empty()) {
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

void WorkbenchUI::redo() {
    if (!session_) return;
    if (session_->view_mode == ViewMode::SingGuide) {
        if (!sg_undo_stack_.redo(session_->vocal_guide)) {
            set_status("Nothing to redo in Piano Roll.");
            return;
        }
        sg_selected_notes_.clear();
        sg_ctx_menu_open_ = false;
        if (audio_) audio_->sync_guide_state_from_session(session_->vocal_guide);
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

int WorkbenchUI::count_selected_blobs(const Take& tk) {
    int c = 0;
    for (const auto& b : tk.blobs) if (b.selected) ++c;
    return c;
}

void WorkbenchUI::clear_blob_selection(Take& tk) {
    for (auto& b : tk.blobs) b.selected = false;
}

int64_t WorkbenchUI::total_timeline_samples() const {
    if (!session_) return SAMPLE_RATE * 16;
    int64_t mx = static_cast<int64_t>(session_->backing_audio.size());
    for (const auto& t : session_->takes) {
        mx = std::max<int64_t>(mx, static_cast<int64_t>(t.raw_audio.size()));
    }
    return mx > 0 ? mx : SAMPLE_RATE * 16;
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
    int dw = win_w_, dh = win_h_;
    SDL_GetWindowSizeInPixels(window_, &dw, &dh);
    float sx = static_cast<float>(dw) / std::max(1, win_w_);
    float sy = static_cast<float>(dh) / std::max(1, win_h_);
    glEnable(GL_SCISSOR_TEST);
    glScissor(static_cast<GLint>(std::round(x * sx)),
              static_cast<GLint>(std::round(dh - (y + h) * sy)),
              static_cast<GLsizei>(std::max(0.0f, std::round(w * sx))),
              static_cast<GLsizei>(std::max(0.0f, std::round(h * sy))));
}

void WorkbenchUI::pop_clip() {
    glDisable(GL_SCISSOR_TEST);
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
    float fw = static_cast<float>(w);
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

std::string WorkbenchUI::truncate_to_width(const std::string& text, float max_w, bool small, bool bold) {
    if (text.empty() || max_w <= 10.0f) return "";
    if (measure_text_w(text, small, bold) <= max_w) return text;
    std::string out = text;
    while (out.size() > 2 && measure_text_w(out + "…", small, bold) > max_w) {
        while (!out.empty() && (static_cast<unsigned char>(out.back()) & 0xC0u) == 0x80u) {
            out.pop_back();
        }
        if (!out.empty()) out.pop_back();
    }
    return out + "..";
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
    float rx = std::round(x);
    float ry = std::round(y);
    float rw = static_cast<float>(it->second.w);
    float rh = static_cast<float>(it->second.h);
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
        } else {
            open_select_id_ = id;
            select_open_anim_ = snap_animations_ ? 1.0f : 0.0f;
            select_scroll_y_ = 0.0f;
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
    float max_opt_w = std::max(ov.trigger_rect.w, ov.menu_min_w);
    for (const auto& opt : ov.options) {
        float w = 28.0f + measure_text_w(opt.label, true, true) + 16.0f;
        if (!opt.sublabel.empty()) w += measure_text_w(opt.sublabel, true, false) + 14.0f;
        max_opt_w = std::max(max_opt_w, w);
    }
    float menu_w = std::clamp(max_opt_w, 128.0f, 340.0f);
    float full_h = static_cast<float>(ov.options.size()) * item_h + pad_v * 2.0f;
    float max_menu_h = std::min(340.0f, static_cast<float>(win_h_) - 40.0f);
    float target_h = std::min(full_h, max_menu_h);
    float draw_h = std::max(24.0f, target_h * (0.25f + 0.75f * ease));

    float space_below = static_cast<float>(win_h_) - (ov.trigger_rect.y + ov.trigger_rect.h + 10.0f);
    bool open_up = (space_below < target_h && ov.trigger_rect.y > target_h + 12.0f);

    float menu_x = std::clamp(ov.trigger_rect.x, 8.0f, std::max(8.0f, static_cast<float>(win_w_) - menu_w - 8.0f));
    float menu_y = open_up
        ? (ov.trigger_rect.y - 5.0f - draw_h)
        : (ov.trigger_rect.y + ov.trigger_rect.h + 5.0f);

    RectF menu_r{menu_x, menu_y, menu_w, draw_h};

    draw_shadow_rect(menu_r.x, menu_r.y, menu_r.w, menu_r.h, 9.0f, 14.0f, 0.48f * ease);
    fill_rounded_rect_grad(menu_r.x, menu_r.y, menu_r.w, menu_r.h, 9.0f,
                           {COL_POPOVER.r, COL_POPOVER.g, COL_POPOVER.b, 0.98f * ease},
                           {COL_POPOVER.r * 0.88f, COL_POPOVER.g * 0.88f, COL_POPOVER.b * 0.90f, 0.98f * ease});
    stroke_rounded_rect(menu_r.x, menu_r.y, menu_r.w, menu_r.h, 9.0f,
                        {ov.accent.r * 0.55f + 0.16f, ov.accent.g * 0.55f + 0.18f, ov.accent.b * 0.55f + 0.22f, 0.90f * ease}, 1.2f);

    float max_sc = std::max(0.0f, full_h - target_h);
    select_scroll_y_ = std::clamp(select_scroll_y_, 0.0f, max_sc);

    push_clip(menu_r.x + 2.0f, menu_r.y + 2.0f, menu_r.w - 4.0f, menu_r.h - 4.0f);
    int chosen = -1;
    for (int i = 0; i < static_cast<int>(ov.options.size()); ++i) {
        float iy = menu_r.y + pad_v + static_cast<float>(i) * item_h - select_scroll_y_;
        RectF ir{menu_r.x + 5.0f, iy, menu_r.w - 10.0f, item_h - 2.0f};
        bool is_cur = (i == ov.current_index);
        bool hov = menu_r.contains(mouse_x_, mouse_y_) && ir.contains(mouse_x_, mouse_y_);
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

        float sub_w = ov.options[i].sublabel.empty() ? 0.0f : (measure_text_w(ov.options[i].sublabel, true, false) + 12.0f);
        float lbl_max_w = std::max(30.0f, ir.w - 28.0f - sub_w);
        std::string fit_lbl = truncate_to_width(ov.options[i].label, lbl_max_w, true, is_cur);
        Color4 tc = is_cur ? Color4{COL_TEXT.r, COL_TEXT.g, COL_TEXT.b, ease}
                           : Color4{COL_TEXT_SUB.r + (COL_TEXT.r - COL_TEXT_SUB.r) * rht,
                                    COL_TEXT_SUB.g + (COL_TEXT.g - COL_TEXT_SUB.g) * rht,
                                    COL_TEXT_SUB.b + (COL_TEXT.b - COL_TEXT_SUB.b) * rht, ease};
        draw_text(fit_lbl, ir.x + 24.0f, ir.y + (ir.h - 14.0f) * 0.5f - 0.5f, tc, true, is_cur);

        if (!ov.options[i].sublabel.empty()) {
            float sw = measure_text_w(ov.options[i].sublabel, true, false);
            draw_text(ov.options[i].sublabel, ir.x + ir.w - sw - 8.0f, ir.y + (ir.h - 14.0f) * 0.5f - 0.5f,
                      {COL_TEXT_DIM.r, COL_TEXT_DIM.g, COL_TEXT_DIM.b, ease}, true, false);
        }

        if (hov && mouse_just_pressed_ && !select_just_toggled_) {
            chosen = i;
        }
    }
    pop_clip();

    if (chosen >= 0) {
        auto cb = ov.on_select;
        open_select_id_.clear();
        select_open_anim_ = 0.0f;
        if (cb) cb(chosen);
    } else if (mouse_just_pressed_ && !select_just_toggled_ &&
               !menu_r.contains(mouse_x_, mouse_y_) && !ov.trigger_rect.contains(mouse_x_, mouse_y_)) {
        open_select_id_.clear();
        select_open_anim_ = 0.0f;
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

    bool hov = thumb.contains(mouse_x_, mouse_y_) || active_scrollbar_id_ == id;
    if (thumb.contains(mouse_x_, mouse_y_) && mouse_just_pressed_) {
        active_scrollbar_id_ = id;
        scrollbar_drag_offset_y_ = mouse_y_ - thumb_y;
    } else if (track.contains(mouse_x_, mouse_y_) && mouse_just_pressed_) {
        float target_u = std::clamp((mouse_y_ - track.y - thumb_h * 0.5f) / travel, 0.0f, 1.0f);
        scroll_y = target_u * max_scroll;
        active_scrollbar_id_ = id;
        scrollbar_drag_offset_y_ = thumb_h * 0.5f;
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
    sg_edit_lyric_active_ = false;
    if (window_) SDL_StopTextInput(window_);
    if (!session_) return;

    std::string trimmed = sg_edit_buf_;
    while (!trimmed.empty() && trimmed.front() == ' ') trimmed.erase(trimmed.begin());
    while (!trimmed.empty() && trimmed.back() == ' ') trimmed.pop_back();
    VocalLayer* layer = session_->vocal_guide.active_layer();
    if (!trimmed.empty() && layer) {
        if (cur_pi >= 0 && cur_pi < static_cast<int>(layer->phrases.size())) {
            auto& ph = layer->phrases[static_cast<size_t>(cur_pi)];
            if (cur_si >= 0 && cur_si < static_cast<int>(ph.syllables.size())) {
                auto& sy = ph.syllables[static_cast<size_t>(cur_si)];
                if (sy.text != trimmed) {
                    sg_undo_stack_.push(session_->vocal_guide);
                    sy.text = trimmed;
                    sy.pre_beat_offset_ms = compute_pre_beat_offset_ms_for_text(sy.text, &sy.onset_c);
                    rebuild_phrase_metadata(ph);
                    sg_chart_dirty_ = true;
                    char mb[96];
                    std::snprintf(mb, sizeof(mb), "Updated syllable -> \"%s\" (onset=%s, pre-beat=%.0f ms).",
                                  sy.text.c_str(), sy.onset_c.empty() ? "vowel" : sy.onset_c.c_str(), sy.pre_beat_offset_ms);
                    set_status(mb);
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
        int next_si = cur_si + 1;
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
                panning_canvas_ = true;
                pan_start_x_ = mouse_x_;
                pan_orig_start_ = view_start_samp_;
                pan_orig_end_ = view_end_samp_;
            }
            break;

        case SDL_EVENT_MOUSE_BUTTON_UP:
            if (ev.button.button == SDL_BUTTON_LEFT) {
                mouse_down_ = false;
                mouse_just_released_ = true;
                if (active_slider_id_ == "sg_guide_vol" && sg_guide_vol_dirty_save_ && audio_) {
                    audio_->save_audio_calibration();
                    sg_guide_vol_dirty_save_ = false;
                }
                active_slider_id_.clear();
                active_scrollbar_id_.clear();
                dragging_ruler_ = false;
                dragging_loop_ = false;
                if (marquee_active_) {
                    marquee_active_ = false;
                    if (session_ && session_->selected_take_idx >= 0 &&
                        session_->selected_take_idx < static_cast<int>(session_->takes.size())) {
                        auto& tk = session_->takes[session_->selected_take_idx];
                        selected_blob_idx_ = -1;
                        for (int bi = 0; bi < static_cast<int>(tk.blobs.size()); ++bi) {
                            if (tk.blobs[bi].selected) { selected_blob_idx_ = bi; break; }
                        }
                    }
                }
                if (drag_pin_take_ >= 0) {
                    re_render_take_idx_ = drag_pin_take_;
                    needs_re_render_take_ = true;
                    drag_pin_take_ = -1;
                    drag_pin_idx_ = -1;
                }
                if (drag_blob_idx_ >= 0) {
                    re_render_take_idx_ = session_ ? session_->selected_take_idx : -1;
                    needs_re_render_take_ = true;
                    drag_blob_idx_ = -1;
                    drag_chord_note_idx_ = -1;
                    drag_blob_mode_ = 0;
                    drag_multi_orig_vals_.clear();
                }
                if (sg_drag_mode_ != 0) {
                    if (sg_drag_mode_ >= 1 && sg_drag_mode_ <= 3 && sg_drag_changed_) {
                        sg_undo_stack_.push(sg_drag_base_guide_);
                        sg_chart_dirty_ = true;
                    }
                    sg_drag_mode_ = 0;
                    sg_drag_axis_lock_ = 0;
                    sg_drag_changed_ = false;
                    sg_drag_anchor_ = {};
                    sg_drag_base_selected_.clear();
                    sg_marquee_base_selected_.clear();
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
                select_scroll_y_ = std::max(0.0f, select_scroll_y_ - ev.wheel.y * 32.0f);
                break;
            }

            if (session_ && session_->view_mode == ViewMode::SingGuide) {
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
                if (sg_highway_rect_.contains(mouse_x_, mouse_y_)) {
                    if ((shift_held_ || std::fabs(ev.wheel.x) > 0.01f) && audio_ && !audio_->is_actively_playing() && session_) {
                        double spb = 60.0 / std::max(40.0, session_->bpm);
                        double dir = (std::fabs(ev.wheel.x) > 0.01f) ? ev.wheel.x : -ev.wheel.y;
                        int64_t delta_samps = static_cast<int64_t>(std::llround(dir * 2.0 * spb * SAMPLE_RATE));
                        audio_->seek_sample(std::max<int64_t>(0, audio_->playhead_sample() + delta_samps));
                        break;
                    }
                    float factor = (ev.wheel.y > 0.0f) ? 0.85f : 1.18f;
                    sg_zoom_bars_ = std::clamp(sg_zoom_bars_ * factor, 1.5f, 12.0f);
                    if (session_ && sess_mutex_) {
                        std::lock_guard<std::mutex> lk(*sess_mutex_);
                        session_->vocal_guide.zoom_bars = sg_zoom_bars_;
                    }
                    if (audio_) audio_->set_sing_zoom_bars(sg_zoom_bars_, false);
                    sg_prefs_dirty_save_ = true;
                    sg_chart_dirty_ = true;
                    break;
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

            RectF canvas{SIDEBAR_W, TOP_BAR_H + RULER_H,
                         static_cast<float>(win_w_) - SIDEBAR_W,
                         static_cast<float>(win_h_) - TOP_BAR_H - RULER_H - BOTTOM_BAR_H};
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
            } else if (sym == SDLK_ESCAPE && sg_ctx_menu_open_) {
                sg_ctx_menu_open_ = false;
            } else if (sym == SDLK_ESCAPE && is_select_open()) {
                open_select_id_.clear();
                select_open_anim_ = 0.0f;
            } else if (sym == SDLK_ESCAPE && output_picker_open_) {
                output_picker_open_ = false;
            } else if (sym == SDLK_ESCAPE && session_ && session_->view_mode == ViewMode::SingGuide) {
                sg_selected_notes_.clear();
                sg_show_demo_tooltip_ = false;
            } else if ((sym == SDLK_DELETE || sym == SDLK_BACKSPACE) && !ctrl_held_ && !alt_held_ &&
                       session_ && sess_mutex_ && session_->view_mode == ViewMode::SingGuide && !sg_selected_notes_.empty()) {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (VocalLayer* l = session_->vocal_guide.active_layer()) {
                    sg_undo_stack_.push(session_->vocal_guide);
                    int n_del = guide_delete_notes(*l, sg_selected_notes_);
                    sg_selected_notes_.clear();
                    sg_show_demo_tooltip_ = false;
                    if (n_del > 0) {
                        sg_chart_dirty_ = true;
                        set_status("Deleted " + std::to_string(n_del) + " note(s) from Piano Roll (Ctrl+Z to undo).");
                    }
                }
            } else if (sym == SDLK_S && !ctrl_held_ && !alt_held_ &&
                       session_ && sess_mutex_ && session_->view_mode == ViewMode::SingGuide) {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (VocalLayer* l = session_->vocal_guide.active_layer()) {
                    GuideNoteRef target = (sg_hover_note_.phrase_idx >= 0) ? sg_hover_note_
                                        : (!sg_selected_notes_.empty() ? sg_selected_notes_.front() : GuideNoteRef{});
                    double s_beat = (sg_hover_note_.phrase_idx >= 0) ? sg_hover_beat_ : -1.0;
                    if (target.phrase_idx >= 0) {
                        VocalGuide snap_before = session_->vocal_guide;
                        GuideNoteRef second{};
                        if (guide_split_note(*l, target, s_beat, 0.125, &second)) {
                            sg_undo_stack_.push(snap_before);
                            sg_selected_notes_ = {target, second};
                            sg_chart_dirty_ = true;
                            set_status("Split note into two syllables (Ctrl+Z to undo).");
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
            } else if (sym == SDLK_1 && session_) {
                session_->view_mode = ViewMode::SingGuide;
            } else if (sym == SDLK_2 && session_) {
                session_->view_mode = ViewMode::SwipeComp;
                if (session_->comp_slices.empty() && !session_->takes.empty()) {
                    pending_action_ = "auto_comp";
                }
            } else if (sym == SDLK_3 && session_) {
                session_->view_mode = ViewMode::AlignLanes;
            } else if (sym == SDLK_4 && session_) {
                session_->view_mode = ViewMode::PitchBlobs;
            } else if (sym == SDLK_B && session_) {
                session_->bypass_processed = !session_->bypass_processed;
                set_status(session_->bypass_processed ? "BYPASS ON — Listening to RAW original takes."
                                                      : "PROCESSED ON — Listening to aligned & tuned takes.");
            } else if (sym == SDLK_G && session_) {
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
            } else if (sym == SDLK_A && ctrl_held_ && session_ && session_->view_mode == ViewMode::PitchBlobs) {
                if (session_->selected_take_idx >= 0 &&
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
    // Zone 1 (Left): Brand Badge + Key/Scale + Play/Stop
    // -----------------------------------------------------------------------
    fill_rounded_rect_grad(12, by, 102, bh, 7.0f, {0.02f, 0.24f, 0.32f, 1.0f}, {0.01f, 0.16f, 0.22f, 1.0f});
    stroke_rounded_rect(12, by, 102, bh, 7.0f, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.85f}, 1.2f);
    fill_circle(24.0f, by + bh * 0.5f, 3.5f, COL_CYAN, 12);
    draw_text("NOVA ALIGN", 32.0f, by + 7.5f, COL_TEXT, true, true);

    float x = 122.0f;

    static const std::vector<SelectOption> KEY_OPTS = {
        {"C", ""}, {"C#", "Db"}, {"D", ""}, {"D#", "Eb"}, {"E", ""}, {"F", ""},
        {"F#", "Gb"}, {"G", ""}, {"G#", "Ab"}, {"A", ""}, {"A#", "Bb"}, {"B", ""}
    };
    draw_select("sel_key_root", {x, by, 50.0f, bh}, note_name_pc(session_->key_root_pc),
                KEY_OPTS, std::clamp(session_->key_root_pc, 0, 11),
                [this](int idx) {
                    session_->key_root_pc = std::clamp(idx, 0, 11);
                    re_render_take_idx_ = session_->selected_take_idx;
                    needs_re_render_take_ = true;
                    set_status(std::string("Project key -> ") + note_name_pc(session_->key_root_pc) + " " + scale_name(session_->scale_kind));
                }, COL_CYAN, 110.0f);
    x += 54.0f;

    static const std::vector<SelectOption> SCALE_OPTS = {
        {"Chromatic", "12-tone"}, {"Major", "Ionian"}, {"Minor", "Aeolian"},
        {"Harm Minor", "Raised 7"}, {"Dorian", "Minor 6"}, {"Mixolydian", "Flat 7"},
        {"Maj Pent", "5-note"}, {"Min Pent", "5-note"}
    };
    draw_select("sel_scale", {x, by, 96.0f, bh}, scale_name(session_->scale_kind),
                SCALE_OPTS, std::clamp(static_cast<int>(session_->scale_kind), 0, 7),
                [this](int idx) {
                    session_->scale_kind = std::clamp(idx, 0, 7);
                    re_render_take_idx_ = session_->selected_take_idx;
                    needs_re_render_take_ = true;
                    set_status(std::string("Project scale -> ") + note_name_pc(session_->key_root_pc) + " " + scale_name(session_->scale_kind));
                }, COL_CYAN, 176.0f);
    x += 102.0f;

    draw_vdiv(x);
    x += 8.0f;

    bool playing = audio_ && audio_->is_actively_playing();
    {
        RectF pr{x, by, 68.0f, bh};
        bool can_hit = !is_select_open();
        bool hov = can_hit && pr.contains(mouse_x_, mouse_y_);
        float ht = animate_scalar("h:play", hov ? 1.0f : 0.0f, 20.0f);
        float at = animate_scalar("a:play", playing ? 1.0f : 0.0f, 18.0f);
        Color4 bg_top = lerp_col(lerp_col(COL_CARD, COL_CARD_HI, ht), {0.06f, 0.30f, 0.22f, 1.0f}, at);
        Color4 bg_bot = lift_col(bg_top, -0.02f);
        Color4 bd = lerp_col(lerp_col(COL_BORDER, COL_BORDER_HI, ht), COL_EMERALD, at);
        fill_rounded_rect_grad(pr.x, pr.y, pr.w, pr.h, 7.0f, bg_top, bg_bot);
        stroke_rounded_rect(pr.x, pr.y, pr.w, pr.h, 7.0f, bd, playing ? 1.35f : 1.0f);
        draw_play_icon(pr.x + 15.0f, pr.y + pr.h * 0.5f, 11.0f, playing, playing ? COL_EMERALD : COL_TEXT);
        draw_text(playing ? "Stop" : "Play", pr.x + 27.0f, pr.y + 7.5f,
                  playing ? COL_TEXT : lerp_col(COL_TEXT_SUB, COL_TEXT, ht), true, true);
        if (hov && mouse_just_pressed_) {
            if (on_toggle_transport_) on_toggle_transport_();
            else if (audio_) audio_->toggle_play();
        }
    }
    const float left_end = x + 68.0f;

    // -----------------------------------------------------------------------
    // Zone 3 (Right, Contextual per Tab): Compute right-aligned block first so
    // Center Segmented Switcher can sit cleanly centered with zero collision!
    // -----------------------------------------------------------------------
    const ViewMode vm = session_->view_mode;
    const bool show_align_btn = (vm == ViewMode::SwipeComp || vm == ViewMode::AlignLanes);
    const bool show_proc_btn  = (vm == ViewMode::AlignLanes || vm == ViewMode::PitchBlobs);
    const bool show_render_btn = (vm != ViewMode::SingGuide);

    float right_w = 56.0f + 6.0f + 92.0f; // Save + Session v (always present)
    if (show_render_btn) right_w += 98.0f + 14.0f; // Render Back + hairline divider
    if (show_proc_btn)   right_w += 54.0f + 6.0f;  // PROC/RAW
    if (show_align_btn)  right_w += 58.0f + 6.0f;  // Align

    const float right_start = static_cast<float>(win_w_) - 12.0f - right_w;

    // -----------------------------------------------------------------------
    // Zone 2 (Center): Apple-Grade Segmented View Switcher (1 Sing | 2 Comp | 3 Align | 4 Pitch)
    // -----------------------------------------------------------------------
    {
        struct ViewTab { ViewMode mode; const char* label; Color4 accent; };
        static const ViewTab TABS[4] = {
            {ViewMode::SingGuide,  "1 Sing",  COL_EMERALD},
            {ViewMode::SwipeComp,  "2 Comp",  COL_CYAN},
            {ViewMode::AlignLanes, "3 Align", COL_CYAN},
            {ViewMode::PitchBlobs, "4 Pitch", COL_VIOLET},
        };
        const float seg_w = 78.0f;
        const float pad = 3.0f;
        const float track_w = seg_w * 4.0f + pad * 2.0f;
        const float ideal_cx = (static_cast<float>(win_w_) - track_w) * 0.5f;
        const float track_x = std::clamp(ideal_cx, left_end + 14.0f,
                                         std::max(left_end + 14.0f, right_start - track_w - 14.0f));

        RectF track{track_x, by, track_w, bh};
        fill_rounded_rect(track.x, track.y, track.w, track.h, 8.0f, {0.055f, 0.064f, 0.084f, 1.0f});
        stroke_rounded_rect(track.x, track.y, track.w, track.h, 8.0f, {0.18f, 0.21f, 0.28f, 0.9f}, 1.0f);

        int active_ti = 2;
        for (int i = 0; i < 4; ++i) {
            if (session_->view_mode == TABS[i].mode) { active_ti = i; break; }
        }
        float target_x = track.x + pad + active_ti * seg_w;
        if (!seg_pill_init_ || snap_animations_) {
            seg_pill_x_ = target_x;
            seg_pill_w_ = seg_w;
            seg_pill_init_ = true;
        } else {
            float dx = target_x - seg_pill_x_;
            if (std::fabs(dx) > 0.25f) {
                seg_pill_x_ += dx * (1.0f - std::exp(-22.0f * anim_dt_));
                any_anim_active_ = true;
            } else {
                seg_pill_x_ = target_x;
            }
            seg_pill_w_ = seg_w;
        }

        Color4 acc = TABS[active_ti].accent;
        fill_rounded_rect_grad(seg_pill_x_, track.y + pad, seg_pill_w_, track.h - pad * 2.0f, 6.0f,
                               {acc.r * 0.28f + 0.04f, acc.g * 0.28f + 0.05f, acc.b * 0.28f + 0.07f, 1.0f},
                               {acc.r * 0.18f + 0.03f, acc.g * 0.18f + 0.03f, acc.b * 0.18f + 0.05f, 1.0f});
        stroke_rounded_rect(seg_pill_x_, track.y + pad, seg_pill_w_, track.h - pad * 2.0f, 6.0f,
                            {acc.r, acc.g, acc.b, 0.85f}, 1.15f);

        for (int i = 0; i < 4; ++i) {
            RectF sr{track.x + pad + i * seg_w, track.y + pad, seg_w, track.h - pad * 2.0f};
            bool is_act = (i == active_ti);
            bool hov = !is_select_open() && sr.contains(mouse_x_, mouse_y_);
            float ht = animate_scalar("seg:" + std::to_string(i), hov ? 1.0f : 0.0f, 20.0f);
            if (!is_act && ht > 0.02f) {
                fill_rounded_rect(sr.x + 1.0f, sr.y + 1.0f, sr.w - 2.0f, sr.h - 2.0f, 5.0f,
                                  {1.0f, 1.0f, 1.0f, 0.05f * ht});
            }
            float tw = measure_text_w(TABS[i].label, true, is_act);
            draw_text(TABS[i].label, sr.x + (sr.w - tw) * 0.5f, sr.y + (sr.h - 14.0f) * 0.5f - 0.5f,
                      is_act ? COL_TEXT : lerp_col(COL_TEXT_DIM, COL_TEXT_SUB, ht), true, is_act);
            if (hov && mouse_just_pressed_) {
                session_->view_mode = TABS[i].mode;
                if (TABS[i].mode == ViewMode::SwipeComp && session_->comp_slices.empty() && !session_->takes.empty()) {
                    pending_action_ = "auto_comp";
                }
            }
            static const char* TAB_TIPS[4] = {
                "Lyrics teleprompter, Piano-Roll editor & Audio-to-MIDI guide.",
                "Best-of phrase comping across recorded vocal takes.",
                "Consonant-protected multi-take time alignment to Guide.",
                "Melodyne-grade note pitch, drift, vibrato, split & harmony."
            };
            static const char* TAB_KEYS[4] = {"1", "2", "3", "4"};
            register_tooltip("tab_" + std::to_string(i), sr, TABS[i].label, TAB_TIPS[i], TAB_KEYS[i]);
        }
    }

    // -----------------------------------------------------------------------
    // Zone 3 (Right): Contextual Post-Record Actions + Save + Session Dropdown
    // -----------------------------------------------------------------------
    float rx = right_start;
    if (show_align_btn) {
        RectF ar{rx, by, 58.0f, bh};
        if (draw_button("align_all", ar, "Align", false, COL_EMERALD, true)) {
            pending_action_ = "align_all";
        }
        register_tooltip("btn_align", ar, "Align Takes", "Time-aligns all unlocked takes to Guide while protecting consonants.");
        rx += 64.0f;
    }
    if (show_proc_btn) {
        RectF pr_btn{rx, by, 54.0f, bh};
        if (draw_button("bypass", pr_btn, session_->bypass_processed ? "RAW" : "PROC",
                        session_->bypass_processed, COL_AMBER, true)) {
            session_->bypass_processed = !session_->bypass_processed;
        }
        register_tooltip("btn_bypass", pr_btn, "Bypass Processed", "Instant A/B between edited audio (PROC) and raw takes (RAW).", "B");
        rx += 60.0f;
    }
    if (show_render_btn) {
        RectF rr{rx, by, 98.0f, bh};
        if (draw_button("render_back", rr, "Render Back", true, COL_EMERALD, true)) {
            pending_action_ = "render_back";
        }
        register_tooltip("btn_render", rr, "Render Back to Bitwig", "Commits aligned & tuned 24-bit audio cleanly onto Bitwig tracks.");
        rx += 105.0f;
        draw_vdiv(rx);
        rx += 7.0f;
    }

    {
        RectF sr_btn{rx, by, 56.0f, bh};
        if (draw_button("save_btn", sr_btn, "Save", false, COL_CYAN, true)) {
            pending_action_ = "save_session";
        }
        register_tooltip("btn_save", sr_btn, "Save Session", "Saves edits to .novaalign sidecar & exports phrasing reference.", "Ctrl+S");
    }
    rx += 62.0f;

    const bool has_bed = !session_->backing_audio.empty();
    const bool dup_mode = (session_->return_mode == ReturnMode::DuplicateTracksWithFX);
    std::vector<SelectOption> sess_opts = {
        {"Pull from Bitwig",         "DAW takes"},
        {"Import Backing Bed",       has_bed ? "Loaded" : "WAV / FLAC"},
        {"Export MIDI",              "Pitch -> SMF"},
        {"Export Layers",            "SingGuide -> BW"},
        {"Render Back to Bitwig",    "Commit audio"},
        {"Return: Replace In-Place", dup_mode ? "Mute raw" : "Active"},
        {"Return: Duplicate Tracks", dup_mode ? "Active" : "Keep FX"}
    };
    if (has_bed) {
        sess_opts.push_back({"Clear Backing Bed", "Remove"});
    }
    draw_select("sel_session_menu", {rx, by, 92.0f, bh}, "Session",
                sess_opts, dup_mode ? 6 : 5,
                [this](int idx) {
                    if (idx == 0) {
                        pending_action_ = "pull_bitwig";
                    } else if (idx == 1) {
                        pending_action_ = "open_backing_dialog";
                    } else if (idx == 2) {
                        pending_action_ = "export_midi";
                    } else if (idx == 3) {
                        pending_action_ = "export_layers";
                    } else if (idx == 4) {
                        pending_action_ = "render_back";
                    } else if (idx == 5) {
                        session_->return_mode = ReturnMode::ReplaceInPlace;
                        set_status("Return Mode -> Replace In-Place (raw clips muted non-destructively).");
                    } else if (idx == 6) {
                        session_->return_mode = ReturnMode::DuplicateTracksWithFX;
                        set_status("Return Mode -> Duplicate Tracks (preserves original vocal FX chains).");
                    } else if (idx == 7) {
                        session_->backing_audio.clear();
                        session_->backing_l.clear();
                        session_->backing_r.clear();
                        session_->backing_path.clear();
                        set_status("Cleared Backing Reference Bed.");
                    }
                }, COL_CYAN, 260.0f);
}

void WorkbenchUI::render_sidebar() {
    float sb_h = static_cast<float>(win_h_) - TOP_BAR_H - BOTTOM_BAR_H;
    fill_rect(0, TOP_BAR_H, SIDEBAR_W, sb_h, COL_PANEL);
    draw_line(SIDEBAR_W - 0.5f, TOP_BAR_H, SIDEBAR_W - 0.5f, TOP_BAR_H + sb_h, COL_BORDER);

    // 1. Fixed Takes List Header
    float hdr_y = TOP_BAR_H + 10.0f;
    draw_text("TAKES & HARMONY", 14, hdr_y, COL_TEXT_DIM, true, true);
    char cnt_buf[32];
    std::snprintf(cnt_buf, sizeof(cnt_buf), "%zu loaded", session_->takes.size());
    float cnt_w = measure_text_w(cnt_buf, true, true);
    fill_rounded_rect(SIDEBAR_W - cnt_w - 24.0f, hdr_y - 2.0f, cnt_w + 12.0f, 18.0f, 9.0f, {0.06f, 0.20f, 0.26f, 0.85f});
    draw_text(cnt_buf, SIDEBAR_W - cnt_w - 18.0f, hdr_y, COL_CYAN, true, true);

    // 2. Scrollable Takes List Viewport
    float takes_top = TOP_BAR_H + 34.0f;
    float takes_view_h = std::clamp(sb_h * 0.34f, 172.0f, 320.0f);
    takes_list_rect_ = {0.0f, takes_top, SIDEBAR_W, takes_view_h};

    const float card_h = 44.0f;
    const float card_gap = 6.0f;
    float takes_content_h = static_cast<float>(session_->takes.size()) * (card_h + card_gap) + 6.0f;
    takes_max_scroll_ = std::max(0.0f, takes_content_h - takes_view_h);
    takes_scroll_y_ = std::clamp(takes_scroll_y_, 0.0f, takes_max_scroll_);

    bool has_takes_sb = (takes_max_scroll_ > 1.0f);
    float card_w = SIDEBAR_W - 22.0f - (has_takes_sb ? (SCROLLBAR_W + 4.0f) : 0.0f);
    bool in_takes_view = !is_select_open() && takes_list_rect_.contains(mouse_x_, mouse_y_);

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

        float bx = card.x + card.w - 103.0f;
        float max_name_w = std::max(40.0f, bx - (card.x + 14.0f) - 6.0f);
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

        // Micro mixer badges: [G] Guide, [S] Solo, [M] Mute, [L] Lock
        if (draw_button("g_" + std::to_string(i), {bx, card.y + 11.0f, 22, 22}, "G", tk.is_guide, COL_CYAN, true, in_takes_view)) {
            for (auto& ot : session_->takes) ot.is_guide = false;
            tk.is_guide = true;
            tk.sibilant_duck_db = 0.0f;
            tk.breath_gain_db = 0.0f;
            tk.match_guide_tail = false;
            set_status("Set Guide reference take: " + tk.name);
        }
        if (draw_button("s_" + std::to_string(i), {bx + 25, card.y + 11.0f, 22, 22}, "S", tk.solo, COL_AMBER, true, in_takes_view)) {
            tk.solo = !tk.solo;
        }
        if (draw_button("m_" + std::to_string(i), {bx + 50, card.y + 11.0f, 22, 22}, "M", tk.muted, COL_ROSE, true, in_takes_view)) {
            tk.muted = !tk.muted;
        }
        if (draw_button("l_" + std::to_string(i), {bx + 75, card.y + 11.0f, 22, 22}, "L", tk.locked, COL_VIOLET, true, in_takes_view)) {
            tk.locked = !tk.locked;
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
    bool in_insp = !is_select_open() && inspector_rect_.contains(mouse_x_, mouse_y_);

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

    // Inspector Title Row + Reset Align button
    float hdr_max_w = tk.is_guide ? outer_w : (outer_w - 88.0f);
    draw_text(truncate_to_width("INSPECTOR · " + tk.name, hdr_max_w, true, true), 12.0f, y + 4.0f, COL_CYAN, true, true);
    if (!tk.is_guide) {
        if (draw_button("reset_align", {11.0f + outer_w - 82.0f, y, 82.0f, 22.0f}, "Reset Align",
                        false, COL_ROSE, true, in_insp)) {
            push_undo_snapshot();
            pending_action_ = "reset_align_one";
            pending_take_idx_ = session_->selected_take_idx;
        }
    }
    y += 29.0f;

    // --- Section Card 1: TRACK MODE & ENGINE (Styled Select Dropdowns!) ---
    float sec1_h = (!tk.is_guide && tk.track_mode != TrackMode::VocalMono) ? 94.0f : 66.0f;
    fill_rounded_rect(11.0f, y, outer_w, sec1_h, 8.0f, COL_SURFACE);
    stroke_rounded_rect(11.0f, y, outer_w, sec1_h, 8.0f, {COL_BORDER.r, COL_BORDER.g, COL_BORDER.b, 0.55f}, 1.0f);

    float half_w = (sw - 8.0f) * 0.5f;
    draw_text("TRACK MODE", ix, y + 8.0f, COL_TEXT_DIM, true, true);
    draw_text("PITCH ENGINE", ix + half_w + 8.0f, y + 8.0f, COL_TEXT_DIM, true, true);

    static const std::vector<SelectOption> TRACK_MODE_OPTS = {
        {"Vocal Mono",  "Formant PSOLA"},
        {"Guitar Poly", "Poly Chords"},
        {"Bass Mono",   "38Hz Sub-Lock"}
    };
    int tm_idx = (tk.track_mode == TrackMode::GuitarPoly) ? 1 : (tk.track_mode == TrackMode::BassMono ? 2 : 0);
    int cur_take_idx = session_->selected_take_idx;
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

    if (!tk.is_guide && tk.track_mode != TrackMode::VocalMono) {
        char plbuf[48];
        if (tk.phase_lock_enabled) {
            std::snprintf(plbuf, sizeof(plbuf), "Phase Lock (%+.2fms%s)", tk.phase_shift_ms, tk.polarity_inverted ? " INV" : "");
        } else {
            std::snprintf(plbuf, sizeof(plbuf), "Sub-Sample Phase Lock");
        }
        if (draw_toggle_switch("ph_lock", {ix, y + 62.0f, sw, 24.0f}, plbuf, tk.phase_lock_enabled, COL_EMERALD, in_insp)) {
            tk.phase_lock_enabled = !tk.phase_lock_enabled;
            trigger_instant_render = true;
        }
    }
    y += sec1_h + 8.0f;

    // --- Section Card 2: ALIGNMENT & DYNAMICS ---
    if (!tk.is_guide || !is_poly_gtr) {
        float sec2_h = tk.is_guide ? 64.0f : (is_poly_gtr ? 98.0f : 194.0f);
        fill_rounded_rect(11.0f, y, outer_w, sec2_h, 8.0f, COL_SURFACE);
        stroke_rounded_rect(11.0f, y, outer_w, sec2_h, 8.0f, {COL_BORDER.r, COL_BORDER.g, COL_BORDER.b, 0.55f}, 1.0f);
        draw_text(tk.is_guide ? "BREATH DYNAMICS" : "ALIGNMENT & DYNAMICS", ix, y + 8.0f, COL_TEXT_DIM, true, true);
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
                if (draw_slider("sib_duck", {ix, sy, sw, 28}, "Double Sibilant Duck", tk.sibilant_duck_db, -15.0f, 0.0f, "%.1f dB", COL_AMBER, in_insp)) {
                    slider_dirty_pitch_ = true;
                }
                sy += 34.0f;

                if (draw_slider("breath_tame", {ix, sy, sw, 28}, "Breath Tamer", tk.breath_gain_db, -24.0f, 0.0f, "%.1f dB", COL_SLATE, in_insp)) {
                    slider_dirty_pitch_ = true;
                }
                sy += 34.0f;

                if (draw_toggle_switch("tail_gate", {ix, sy, sw, 24.0f}, "Match Guide Tail", tk.match_guide_tail, COL_EMERALD, in_insp)) {
                    push_undo_snapshot();
                    tk.match_guide_tail = !tk.match_guide_tail;
                    trigger_instant_render = true;
                }
            }
        } else {
            if (draw_slider("breath_tame", {ix, sy, sw, 28}, "Breath Tamer", tk.breath_gain_db, -24.0f, 0.0f, "%.1f dB", COL_SLATE, in_insp)) {
                slider_dirty_pitch_ = true;
            }
        }
        y += sec2_h + 8.0f;
    }

    // --- Section Card 3: POLYPHONIC CHORDS OR PITCH & HARMONY ---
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
        draw_text("(Shift = cents), or drag amber frame to", ix, y + 68.0f, COL_TEXT_DIM, true, false);
        draw_text("transpose chord & re-voice via dropdown.", ix, y + 84.0f, COL_TEXT_DIM, true, false);
        y += sec3_h + 8.0f;
    } else {
        float sec3_h = 298.0f;
        fill_rounded_rect(11.0f, y, outer_w, sec3_h, 8.0f, COL_SURFACE);
        stroke_rounded_rect(11.0f, y, outer_w, sec3_h, 8.0f, {COL_BORDER.r, COL_BORDER.g, COL_BORDER.b, 0.55f}, 1.0f);
        draw_text("PITCH & HARMONY", ix, y + 8.0f, COL_TEXT_DIM, true, true);

        // Selection-aware Scope Badge (Scope: N Sel vs Scope: Full Track)
        const int pb_sel_cnt = (session_->view_mode == ViewMode::PitchBlobs) ? count_selected_blobs(tk) : 0;
        {
            std::string sc_lbl = (pb_sel_cnt > 0)
                ? ("Scope: " + std::to_string(pb_sel_cnt) + " Sel")
                : "Scope: Full Track";
            float sc_w = measure_text_w(sc_lbl, true, true) + 12.0f;
            RectF sc_r{ix + sw - sc_w, y + 5.0f, sc_w, 18.0f};
            Color4 sc_c = (pb_sel_cnt > 0) ? COL_CYAN : COL_SLATE;
            fill_rounded_rect(sc_r.x, sc_r.y, sc_r.w, sc_r.h, 5.0f, {sc_c.r * 0.18f, sc_c.g * 0.18f, sc_c.b * 0.18f, 0.95f});
            stroke_rounded_rect(sc_r.x, sc_r.y, sc_r.w, sc_r.h, 5.0f, {sc_c.r, sc_c.g, sc_c.b, 0.72f}, 1.0f);
            draw_text(sc_lbl, sc_r.x + 6.0f, sc_r.y + 2.0f, sc_c, true, true);
            register_tooltip("pb_scope", sc_r, "Correction Scope",
                             pb_sel_cnt > 0 ? "Sliders below edit ONLY the selected notes bidirectionally."
                                            : "Sliders below edit the full take. Select notes to sculpt individually.");
        }
        float sy = y + 26.0f;

        static const std::vector<SelectOption> HARM_OPTS = {
            {"Unison",     "0 st"},
            {"+3rd (Up)",  "Diatonic"},
            {"-3rd (Down)","Diatonic"},
            {"+5th (Up)",  "Diatonic"},
            {"-5th (Down)","Diatonic"},
            {"+6th (Up)",  "Diatonic"},
            {"-6th (Down)","Diatonic"},
            {"+Octave",    "+12 st"},
            {"-Octave",    "-12 st"}
        };
        int h_idx = std::clamp(static_cast<int>(tk.harmony_mode), 0, 8);
        draw_select("sel_harmony", {ix, sy, sw, 28.0f},
                    std::string("Harmony: ") + HARM_OPTS[h_idx].label, HARM_OPTS, h_idx,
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
        sy += 30.0f;

        // Compute live selection average when pb_sel_cnt > 0 so sliders display & edit selected notes cleanly!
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

        float val_snap = read_sel_avg([&](const PitchBlob& b) { return b.custom_pitch_params ? b.pitch_snap_pct : std::max(b.pitch_snap_pct, tk.pitch_correct_pct); }, tk.pitch_correct_pct);
        RectF r_snap{ix, sy, sw, 28};
        if (draw_slider("p_snap", r_snap, "Pitch Lock (Scale)", val_snap, 0.0f, 100.0f, "%.0f%%", COL_VIOLET, in_insp)) {
            if (pb_sel_cnt > 0) {
                for (auto& b : tk.blobs) if (b.selected) { init_custom_if_needed(b); b.pitch_snap_pct = val_snap; }
            } else {
                tk.pitch_correct_pct = val_snap;
            }
            compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
            slider_dirty_pitch_ = true;
        }
        register_tooltip("sl_snap", r_snap, "Pitch Lock", "Pulls note centers toward the active key & scale without flattening vibrato.");
        sy += 34.0f;

        float val_drift = read_sel_avg([&](const PitchBlob& b) { return b.custom_pitch_params ? b.drift_smooth_pct : std::max(b.drift_smooth_pct, tk.pitch_drift_pct); }, tk.pitch_drift_pct);
        RectF r_drift{ix, sy, sw, 28};
        if (draw_slider("p_drift", r_drift, "Variance / Drift", val_drift, 0.0f, 100.0f, "%.0f%%", COL_VIOLET, in_insp)) {
            if (pb_sel_cnt > 0) {
                for (auto& b : tk.blobs) if (b.selected) { init_custom_if_needed(b); b.drift_smooth_pct = val_drift; }
            } else {
                tk.pitch_drift_pct = val_drift;
            }
            compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
            slider_dirty_pitch_ = true;
        }
        register_tooltip("sl_drift", r_drift, "Variance / Drift", "Smooths slow flat/sharp pitch wander (<2.6 Hz) while keeping natural 5-7 Hz vibrato.");
        sy += 34.0f;

        float val_glide = read_sel_avg([&](const PitchBlob& b) { return b.custom_pitch_params ? b.transition_pct : tk.pitch_transition_pct; }, tk.pitch_transition_pct);
        RectF r_glide{ix, sy, sw, 28};
        if (draw_slider("p_glide", r_glide, "Pitch Glide", val_glide, 0.0f, 100.0f, "%.0f%%", COL_CYAN, in_insp)) {
            if (pb_sel_cnt > 0) {
                for (auto& b : tk.blobs) if (b.selected) { init_custom_if_needed(b); b.transition_pct = val_glide; }
            } else {
                tk.pitch_transition_pct = val_glide;
            }
            compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
            slider_dirty_pitch_ = true;
        }
        register_tooltip("sl_glide", r_glide, "Pitch Glide", "Sets transition scoop speed between adjacent notes (0% hard step, 100% smooth slide).");
        sy += 34.0f;

        float val_vib = read_sel_avg([&](const PitchBlob& b) { return b.custom_pitch_params ? b.vibrato_scale_pct : (b.vibrato_scale_pct * tk.vibrato_scale_pct * 0.01f); }, tk.vibrato_scale_pct);
        RectF r_vib{ix, sy, sw, 28};
        if (draw_slider("v_scale", r_vib, "Vibrato Depth", val_vib, 0.0f, 200.0f, "%.0f%%", COL_CYAN, in_insp)) {
            if (pb_sel_cnt > 0) {
                for (auto& b : tk.blobs) if (b.selected) { init_custom_if_needed(b); b.vibrato_scale_pct = val_vib; }
            } else {
                tk.vibrato_scale_pct = val_vib;
            }
            compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
            slider_dirty_pitch_ = true;
        }
        register_tooltip("sl_vib", r_vib, "Vibrato Depth", "Scales natural vocal vibrato depth (0% flat, 100% original, 200% deeper).");
        sy += 34.0f;

        float val_vadd = read_sel_avg([&](const PitchBlob& b) { return b.custom_pitch_params ? b.vib_add_depth_c : std::max(b.vib_add_depth_c, tk.vib_add_depth_c); }, tk.vib_add_depth_c);
        RectF r_vadd{ix, sy, sw, 28};
        if (draw_slider("v_add", r_vadd, "Add Organic Vibrato", val_vadd, 0.0f, 60.0f, "%.0f ct", COL_EMERALD, in_insp)) {
            if (pb_sel_cnt > 0) {
                for (auto& b : tk.blobs) if (b.selected) { init_custom_if_needed(b); b.vib_add_depth_c = val_vadd; }
            } else {
                tk.vib_add_depth_c = val_vadd;
            }
            compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
            slider_dirty_pitch_ = true;
        }
        register_tooltip("sl_vadd", r_vadd, "Add Organic Vibrato", "Blooms natural delayed 5.4 Hz vibrato into sustained notes.");
        sy += 34.0f;

        float val_form = read_sel_avg([&](const PitchBlob& b) { return b.custom_pitch_params ? b.formant_shift_st : (b.formant_shift_st + tk.formant_shift_st); }, tk.formant_shift_st);
        RectF r_form{ix, sy, sw, 28};
        if (draw_slider("formant", r_form, "Formant Shift", val_form, -6.0f, 6.0f, "%+.1f st", COL_VIOLET, in_insp)) {
            if (pb_sel_cnt > 0) {
                for (auto& b : tk.blobs) if (b.selected) { init_custom_if_needed(b); b.formant_shift_st = val_form; }
            } else {
                tk.formant_shift_st = val_form;
            }
            slider_dirty_pitch_ = true;
        }
        register_tooltip("sl_formant", r_form, "Formant Shift", "Shifts vocal timbre brighter (+) or deeper (-) without changing musical pitch.");
        y += sec3_h + 8.0f;
    }

    // --- Section Card 4: MIXER ---
    fill_rounded_rect(11.0f, y, outer_w, 64.0f, 8.0f, COL_SURFACE);
    stroke_rounded_rect(11.0f, y, outer_w, 64.0f, 8.0f, {COL_BORDER.r, COL_BORDER.g, COL_BORDER.b, 0.55f}, 1.0f);
    draw_text("MIXER", ix, y + 8.0f, COL_TEXT_DIM, true, true);
    draw_slider("t_gain", {ix, y + 26.0f, sw * 0.47f, 28}, "Gain", tk.gain_db, -18.0f, 12.0f, "%+.1fdB", COL_EMERALD, in_insp);
    draw_slider("t_pan", {ix + sw * 0.53f, y + 26.0f, sw * 0.47f, 28}, "Pan", tk.pan, -1.0f, 1.0f, "%+.2f", COL_CYAN, in_insp);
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
        if (slider_dirty_align_) {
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

    // Playhead indicator
    if (audio_) {
        float px = sample_to_x(audio_->playhead_sample(), area);
        fill_rect(px - 4.0f, area.y + area.h - 9.0f, 8.0f, 9.0f, COL_CYAN);
    }
    pop_clip();

    // Right-click ruler clears loop
    if (area.contains(mouse_x_, mouse_y_) && mouse_right_pressed_ && audio_) {
        audio_->set_loop(false, 0, 0);
        session_->sel_start_sample = 0;
        session_->sel_end_sample = 0;
        set_status("Loop region cleared.");
    }

    // Shift-drag or upper loop-lane drag draws Loop Region bracket; lower lane seeks playhead
    if (area.contains(mouse_x_, mouse_y_) && mouse_just_pressed_) {
        if (shift_held_ || mouse_y_ < area.y + loop_lane_h) {
            dragging_loop_ = true;
            loop_drag_anchor_ = std::clamp<int64_t>(x_to_sample(mouse_x_, area), 0, total_timeline_samples());
        } else {
            dragging_ruler_ = true;
        }
    }
    if (dragging_loop_ && mouse_down_ && audio_) {
        int64_t cur = std::clamp<int64_t>(x_to_sample(mouse_x_, area), 0, total_timeline_samples());
        int64_t s0 = std::min(loop_drag_anchor_, cur);
        int64_t s1 = std::max(loop_drag_anchor_, cur);
        if (s1 - s0 > SAMPLE_RATE / 20) {
            audio_->set_loop(true, s0, s1);
            session_->sel_start_sample = s0;
            session_->sel_end_sample = s1;
        }
    } else if (dragging_ruler_ && mouse_down_ && audio_) {
        audio_->seek_sample(x_to_sample(mouse_x_, area));
    }
}

void WorkbenchUI::render_align_lanes(RectF area) {
    fill_rect(area.x, area.y, area.w, area.h, COL_BG);

    bool has_bed = !session_->backing_audio.empty();
    float bed_h = has_bed ? BACKING_STRIP_H : 0.0f;
    RectF lanes_area{area.x, area.y, area.w, std::max(80.0f, area.h - bed_h)};

    push_clip(lanes_area.x, lanes_area.y, lanes_area.w, lanes_area.h);

    if (session_->takes.empty()) {
        std::string h1 = "DRAG & DROP VOCAL TAKES HERE  —  OR CLICK PULL BITWIG";
        std::string h2 = "Consonant-protected 3-zone time sync (T/S/K/P never smeared) · Alt+drop for Backing Bed";
        draw_text(h1, lanes_area.x + (lanes_area.w - measure_text_w(h1, false, true)) * 0.5f,
                  lanes_area.y + lanes_area.h * 0.44f, COL_CYAN, false, true);
        draw_text(h2, lanes_area.x + (lanes_area.w - measure_text_w(h2, true, false)) * 0.5f,
                  lanes_area.y + lanes_area.h * 0.44f + 26.0f, COL_TEXT_DIM, true, false);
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
        bool in_lanes = !is_select_open() && lanes_area.contains(mouse_x_, mouse_y_);

        // Hover tooltip state (drawn on top after all lanes)
        bool show_pin_tooltip = false;
        float tip_x = 0.0f, tip_y = 0.0f;
        std::string tip_text;

        for (int ti = 0; ti < n_takes; ++ti) {
            auto& tk = session_->takes[ti];
            float ly = lanes_area.y + 6.0f + ti * (lane_h + 4.0f) - align_scroll_y_;
            if (ly + lane_h < lanes_area.y || ly > lanes_area.y + lanes_area.h) continue;

            RectF lane{lanes_area.x + 6.0f, ly, lane_w, lane_h - 4.0f};
            bool sel = (ti == session_->selected_take_idx);

            fill_rounded_rect(lane.x, lane.y, lane.w, lane.h, 6.0f,
                              sel ? Color4{0.105f, 0.125f, 0.165f, 1.0f} : Color4{0.082f, 0.096f, 0.128f, 1.0f});
            stroke_rect(lane.x, lane.y, lane.w, lane.h,
                        sel ? Color4{tk.color_r, tk.color_g, tk.color_b, 0.85f} : COL_BORDER, sel ? 1.5f : 1.0f);

            // 3-zone syllable strip across top of lane (Cyan = Vowel, Amber = Unvoiced T/S Consonant, Slate = Breath)
            int f_start = std::clamp(static_cast<int>(view_start_samp_ / HOP_SAMPLES), 0, std::max(0, tk.num_frames - 1));
            int f_end = std::clamp(static_cast<int>(view_end_samp_ / HOP_SAMPLES) + 1, f_start, tk.num_frames);
            for (int f = f_start; f < f_end;) {
                uint8_t z = tk.zones[f];
                int f2 = f + 1;
                while (f2 < f_end && tk.zones[f2] == z) ++f2;
                if (z == ZONE_VOWEL || z == ZONE_CONSONANT || z == ZONE_BREATH) {
                    float x0 = sample_to_x(static_cast<int64_t>(f) * HOP_SAMPLES, lanes_area);
                    float x1 = sample_to_x(static_cast<int64_t>(f2) * HOP_SAMPLES, lanes_area);
                    Color4 zc = (z == ZONE_CONSONANT) ? Color4{1.0f, 0.68f, 0.16f, 0.85f}
                              : (z == ZONE_BREATH)    ? Color4{0.54f, 0.60f, 0.88f, 0.55f}
                                                      : Color4{0.0f, 0.85f, 1.0f, 0.45f};
                    float sx0 = std::max(lane.x + 2, x0);
                    float sx1 = std::min(lane.x + lane.w - 2, x1);
                    if (sx1 > sx0) fill_rect(sx0, lane.y + 2, std::max(1.5f, sx1 - sx0), 4.0f, zc);
                }
                f = f2;
            }

            // Peak-preserving waveform
            const auto& wav = (session_->bypass_processed || tk.rendered_audio.empty()) ? tk.raw_audio : tk.rendered_audio;
            if (!wav.empty()) {
                float mid_y = lane.y + lane.h * 0.55f;
                float amp_h = lane.h * 0.39f;
                draw_line(lane.x + 2, mid_y, lane.x + lane.w - 2, mid_y, {0.22f, 0.26f, 0.34f, 0.5f});

                int cols = std::min(static_cast<int>(lane.w), 1200);
                double span = std::max(1000.0, view_end_samp_ - view_start_samp_);
                glColor4f(tk.color_r, tk.color_g, tk.color_b, tk.muted ? 0.22f : 0.82f);
                glBegin(GL_LINES);
                for (int c = 0; c < cols; ++c) {
                    float cx = lane.x + (lane.w * c) / static_cast<float>(cols);
                    int64_t s0 = static_cast<int64_t>(view_start_samp_ + (span * c) / cols);
                    int64_t s1 = static_cast<int64_t>(view_start_samp_ + (span * (c + 1)) / cols);
                    s0 = std::clamp<int64_t>(s0, 0, static_cast<int64_t>(wav.size()) - 1);
                    s1 = std::clamp<int64_t>(std::max(s0 + 1, s1), 1, static_cast<int64_t>(wav.size()));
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

            // Inline FIX_IN_ALIGN / REDO_PUNCH_IN phrase diagnostic badges from take.phrase_audits
            if (!tk.phrase_audits.empty()) {
                double spb_a = 60.0 / std::max(40.0, session_->bpm);
                for (const auto& ov : tk.phrase_audits) {
                    if (ov.verdict == "KEEP") continue;
                    int64_t s0 = static_cast<int64_t>(std::llround((ov.start_beat - session_->timeline_start_beat) * spb_a * SAMPLE_RATE));
                    int64_t s1 = static_cast<int64_t>(std::llround((ov.end_beat - session_->timeline_start_beat) * spb_a * SAMPLE_RATE));
                    float ax0 = std::max(lane.x + 2.0f, sample_to_x(s0, lanes_area));
                    float ax1 = std::min(lane.x + lane.w - 2.0f, sample_to_x(s1, lanes_area));
                    if (ax1 <= ax0 + 6.0f) continue;
                    bool is_redo = (ov.verdict == "REDO_PUNCH_IN");
                    Color4 ac = is_redo ? COL_ROSE : COL_CYAN;
                    fill_rect(ax0, lane.y + 7.0f, ax1 - ax0, lane.h - 10.0f, {ac.r, ac.g, ac.b, 0.08f});
                    float pw = std::min(ax1 - ax0, 74.0f);
                    RectF pill{ax0 + 2.0f, lane.y + 8.0f, pw, 16.0f};
                    fill_rounded_rect(pill.x, pill.y, pill.w, pill.h, 3.0f, {ac.r * 0.25f, ac.g * 0.25f, ac.b * 0.25f, 0.92f});
                    stroke_rect(pill.x, pill.y, pill.w, pill.h, ac, 1.0f);
                    draw_text(is_redo ? "REDO" : "FIX ALIGN", pill.x + 5.0f, pill.y + 1.0f, ac, true, true);
                    if (in_lanes && pill.contains(mouse_x_, mouse_y_)) {
                        show_pin_tooltip = true;
                        tip_x = pill.x + pill.w + 6.0f;
                        tip_y = pill.y;
                        tip_text = ov.short_cue.empty() ? ov.verdict : ov.short_cue;
                    }
                }
            }

            // Interactive Warp Anchor Pins (drag, hover tooltip, right-click delete, double-click create!)
            bool hit_existing_pin = false;
            int pin_to_delete = -1;
            if (!tk.is_guide) {
                float last_drawn_x = -1e9f;
                for (int pi = 0; pi < static_cast<int>(tk.warp_pins.size()); ++pi) {
                    auto& pin = tk.warp_pins[pi];
                    float px = sample_to_x(pin.dst_sample, lanes_area);
                    if (px < lane.x + 4 || px > lane.x + lane.w - 4) continue;
                    bool hov = in_lanes && (std::abs(mouse_x_ - px) < 8.0f && mouse_y_ >= lane.y && mouse_y_ <= lane.y + lane.h);
                    if (!hov && !pin.user_manual && (px - last_drawn_x) < 14.0f) continue;
                    last_drawn_x = px;

                    Color4 pc = pin.user_manual ? COL_EMERALD : (pin.zone_kind == ZONE_CONSONANT ? COL_AMBER : COL_CYAN);
                    if (hov) pc = COL_TEXT;
                    draw_line(px, lane.y + 8, px, lane.y + lane.h - 4, {pc.r, pc.g, pc.b, hov ? 0.95f : 0.36f}, hov ? 2.0f : 1.0f);
                    fill_rounded_rect(px - 3.5f, lane.y + 7.0f, 7.0f, 7.0f, 2.0f, pc);

                    if (hov) {
                        hit_existing_pin = true;
                        float offset_ms = static_cast<float>(pin.src_sample - pin.dst_sample) * 1000.0f / static_cast<float>(SAMPLE_RATE);
                        char tbuf[96];
                        const char* kind_lbl = pin.user_manual ? "MANUAL" : (pin.zone_kind == ZONE_CONSONANT ? "CONS" : "VOWEL");
                        std::snprintf(tbuf, sizeof(tbuf), "%+.0fms -> 0ms · %s (R-Click: Del)", offset_ms, kind_lbl);
                        show_pin_tooltip = true;
                        tip_x = px + 10.0f;
                        tip_y = lane.y + 10.0f;
                        tip_text = tbuf;

                        if (mouse_right_pressed_) {
                            pin_to_delete = pi;
                        } else if (mouse_just_pressed_) {
                            push_undo_snapshot(ti);
                            session_->selected_take_idx = ti;
                            drag_pin_take_ = ti;
                            drag_pin_idx_ = pi;
                        }
                    }
                }
            }

            if (pin_to_delete >= 0 && pin_to_delete < static_cast<int>(tk.warp_pins.size())) {
                push_undo_snapshot(ti);
                tk.warp_pins.erase(tk.warp_pins.begin() + pin_to_delete);
                re_render_take_idx_ = ti;
                needs_re_render_take_ = true;
                set_status("Deleted warp pin on " + tk.name + " and re-rendered.");
            }

            // Double-click anywhere on a non-guide lane to drop a custom manual warp pin!
            if (!tk.is_guide && in_lanes && lane.contains(mouse_x_, mouse_y_) &&
                mouse_double_clicked_ && !hit_existing_pin) {
                push_undo_snapshot(ti);
                int64_t dst_samp = std::clamp<int64_t>(x_to_sample(mouse_x_, lanes_area), 0, total_timeline_samples());
                int64_t src_samp = dst_samp;
                if (!tk.dtw_map_src.empty()) {
                    double df = static_cast<double>(dst_samp) / HOP_SAMPLES;
                    int f0 = std::clamp(static_cast<int>(std::floor(df)), 0, static_cast<int>(tk.dtw_map_src.size()) - 1);
                    int f1 = std::min(f0 + 1, static_cast<int>(tk.dtw_map_src.size()) - 1);
                    double frac = std::clamp(df - f0, 0.0, 1.0);
                    double sf = tk.dtw_map_src[f0] * (1.0 - frac) + tk.dtw_map_src[f1] * frac;
                    src_samp = static_cast<int64_t>(std::round(sf * HOP_SAMPLES));
                }
                WarpPin np;
                np.src_sample = src_samp;
                np.dst_sample = dst_samp;
                np.zone_kind = ZONE_CONSONANT;
                np.user_manual = true;
                auto it = std::lower_bound(tk.warp_pins.begin(), tk.warp_pins.end(), np.dst_sample,
                                           [](const WarpPin& a, int64_t b) { return a.dst_sample < b; });
                tk.warp_pins.insert(it, np);
                session_->selected_take_idx = ti;
                set_status("Dropped manual warp pin on " + tk.name + " — drag horizontally or R-click to delete.");
            }

            // Active warp pin drag
            if (drag_pin_take_ == ti && drag_pin_idx_ >= 0 && drag_pin_idx_ < static_cast<int>(tk.warp_pins.size()) && mouse_down_) {
                int64_t new_dst = std::clamp<int64_t>(x_to_sample(mouse_x_, lanes_area), 0, total_timeline_samples());
                tk.warp_pins[drag_pin_idx_].dst_sample = new_dst;
                tk.warp_pins[drag_pin_idx_].user_manual = true;
            }

            // Lane title pill + badges
            std::string lane_title = truncate_to_width(tk.name, 166.0f, true, true);
            fill_rounded_rect(lane.x + 8, lane.y + 9, 178, 20, 4, {0.06f, 0.075f, 0.105f, 0.88f});
            draw_text(lane_title, lane.x + 14, lane.y + 11, {tk.color_r, tk.color_g, tk.color_b, 1.0f}, true, true);
            if (tk.is_guide) {
                fill_rounded_rect(lane.x + 190, lane.y + 9, 54, 20, 4, {0.00f, 0.30f, 0.38f, 0.9f});
                draw_text("GUIDE", lane.x + 198, lane.y + 11, COL_CYAN, true, true);
            } else if (tk.is_harmony_clone) {
                fill_rounded_rect(lane.x + 190, lane.y + 9, 82, 20, 4, {0.28f, 0.16f, 0.42f, 0.9f});
                draw_text(std::string("HARM ") + harmony_name(tk.harmony_mode), lane.x + 196, lane.y + 11, COL_VIOLET, true, true);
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
            stroke_rect(tx, ty, tw, 22.0f, COL_AMBER, 1.2f);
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
        if (draw_button("bed_mute", {cx, bed_box.y + 13.0f, 26.0f, 24.0f}, "M", session_->backing_muted, COL_ROSE, true)) {
            session_->backing_muted = !session_->backing_muted;
        }
        draw_slider("bed_gain", {cx + 32.0f, bed_box.y + 9.0f, 148.0f, 28.0f}, "Bed Vol",
                    session_->backing_gain_db, -24.0f, 6.0f, "%+.1fdB", COL_SLATE);
        if (draw_button("bed_clear", {cx + 186.0f, bed_box.y + 13.0f, 24.0f, 24.0f}, "X", false, COL_ROSE, true)) {
            session_->backing_audio.clear();
            session_->backing_l.clear();
            session_->backing_r.clear();
            session_->backing_path.clear();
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
            draw_line(grid.x, y_lo, grid.x + grid.w, y_lo, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.45f}, 1.2f);
            draw_text(lbl_lo, grid.x + grid.w - 64.0f, y_lo - 13.0f, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.85f}, true, true);
        }
        if (y_hi >= grid.y && y_hi <= grid.y + grid.h) {
            draw_line(grid.x, y_hi, grid.x + grid.w, y_hi, {COL_ROSE.r, COL_ROSE.g, COL_ROSE.b, 0.50f}, 1.2f);
            draw_text(lbl_hi, grid.x + grid.w - 64.0f, y_hi - 13.0f, {COL_ROSE.r, COL_ROSE.g, COL_ROSE.b, 0.90f}, true, true);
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

        // Precompute overlay bar rects so clicks on buttons/dropdowns never trigger marquee/blob drag!
        RectF zoom_vm_btn_r{grid.x + grid.w - 434.0f, grid.y + 8.0f, 30.0f, 28.0f};
        RectF zoom_vp_btn_r{grid.x + grid.w - 402.0f, grid.y + 8.0f, 30.0f, 28.0f};
        RectF snap_guide_btn_r{grid.x + grid.w - 366.0f, grid.y + 8.0f, 108.0f, 28.0f};
        RectF safe_harm_btn_r{grid.x + grid.w - 252.0f, grid.y + 8.0f, 100.0f, 28.0f};
        RectF ghosts_btn_r{grid.x + grid.w - 146.0f, grid.y + 8.0f, 136.0f, 28.0f};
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
        RectF micro_bar_r{grid.x + 10.0f, grid.y + 8.0f, std::min(mb_w, grid.w - 452.0f), 32.0f};
        bool click_on_overlay = (is_select_open() || pb_ctx_menu_open_ ||
                                 zoom_vm_btn_r.contains(mouse_x_, mouse_y_) ||
                                 zoom_vp_btn_r.contains(mouse_x_, mouse_y_) ||
                                 ghosts_btn_r.contains(mouse_x_, mouse_y_) ||
                                 snap_guide_btn_r.contains(mouse_x_, mouse_y_) ||
                                 safe_harm_btn_r.contains(mouse_x_, mouse_y_) ||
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
                if (bbr.w >= 32.0f) {
                    char blbl[24];
                    std::snprintf(blbl, sizeof(blbl), "BR %+.0f", bb.gain_db);
                    draw_text(blbl, bbr.x + 5.0f, bbr.y + (bbr.h - 13.0f) * 0.5f,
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

            for (int bi = 0; bi < static_cast<int>(tk.blobs.size()); ++bi) {
                auto& b = tk.blobs[bi];
                int d_sf = static_cast<int>(std::lround(b.time_start_offset_ms / (HOP_SEC * 1000.0f)));
                int d_ef = static_cast<int>(std::lround(b.time_end_offset_ms / (HOP_SEC * 1000.0f)));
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

                bool sel_b = b.selected || (bi == selected_blob_idx_);
                bool hov_b = !click_on_overlay && br.contains(mouse_x_, mouse_y_);
                if (hov_b) {
                    pb_hover_blob_idx_ = bi;
                    pb_hover_frame_ = static_cast<int>(x_to_sample(mouse_x_, grid) / HOP_SAMPLES);
                    if (br.w >= 20.0f && (mouse_x_ <= br.x + 6.0f || mouse_x_ >= br.x + br.w - 6.0f)) {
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
                                last_audition_st_ = static_cast<int>(std::round(b.orig_midi + b.pitch_offset_st));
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

            // Start Marquee Box Multi-Select when dragging on empty piano-roll grid space!
            if (!clicked_any_blob && !click_on_overlay && grid.contains(mouse_x_, mouse_y_) && mouse_just_pressed_) {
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

                    // Live pitch audition whenever semitone changes (throttled cleanly)!
                    const auto& anchor = tk.blobs[drag_blob_idx_];
                    int cur_st = static_cast<int>(std::round(anchor.orig_midi + anchor.pitch_offset_st));
                    uint64_t now_ms = SDL_GetTicks();
                    if (audio_ && cur_st != last_audition_st_ && (now_ms - last_audition_ms_) >= 85) {
                        pending_blob_preview_take_ = session_->selected_take_idx;
                        pending_blob_preview_idx_ = drag_blob_idx_;
                        last_audition_st_ = cur_st;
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
                    float delta_ms = static_cast<float>((dx / std::max(1.0f, grid.w)) * view_sec * 1000.0);
                    for (const auto& kv : drag_multi_orig_vals_) {
                        if (kv.first >= 0 && kv.first < static_cast<int>(tk.blobs.size())) {
                            if (drag_blob_mode_ == 6) {
                                tk.blobs[kv.first].time_start_offset_ms = std::clamp(kv.second + delta_ms, -250.0f, 250.0f);
                            } else {
                                tk.blobs[kv.first].time_end_offset_ms = std::clamp(kv.second + delta_ms, -250.0f, 250.0f);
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
                tk.chords[drag_blob_idx_].pitch_shift_st = std::clamp(drag_blob_orig_val_ + delta_st, -12.0f, 12.0f);
                refresh_chord_label_from_notes(tk.chords[drag_blob_idx_], session_->key_root_pc, session_->scale_kind);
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
                RectF mb{grid.x + 10.0f, grid.y + 8.0f, std::min(610.0f, grid.w - 388.0f), 32.0f};
                draw_shadow_rect(mb.x, mb.y, mb.w, mb.h, 8.0f, 8.0f, 0.36f);
                fill_rounded_rect_grad(mb.x, mb.y, mb.w, mb.h, 8.0f, COL_POPOVER, lift_col(COL_POPOVER, -0.02f));
                stroke_rounded_rect(mb.x, mb.y, mb.w, mb.h, 8.0f, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.85f}, 1.2f);
                float live_m = cn.orig_midi + cn.pitch_offset_st + cb.pitch_shift_st;
                int nm = static_cast<int>(std::round(live_m));
                int cents = static_cast<int>(std::round((live_m - static_cast<float>(nm)) * 100.0f));
                char info[128];
                std::snprintf(info, sizeof(info), "NOTE %s%d (%+dc)  %+.2fst  %+.1fdB",
                              note_name_pc(nm), (nm / 12) - 1, cents, cn.pitch_offset_st, cn.gain_db);
                draw_text(truncate_to_width(info, 286.0f, true, true), mb.x + 10.0f, mb.y + 8.5f, COL_TEXT, true, true);
                float bx = mb.x + mb.w - 300.0f;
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
                if (draw_button("cn_rst", {bx + 236.0f, mb.y + 5.0f, 56.0f, 22.0f}, "Reset", false, COL_AMBER, true)) {
                    push_undo_snapshot();
                    cn.pitch_offset_st = 0.0f; cn.gain_db = 0.0f; cn.muted = false;
                    refresh_chord_label_from_notes(cb, session_->key_root_pc, session_->scale_kind);
                    re_render_take_idx_ = cur_ti; needs_re_render_take_ = true;
                }
            } else {
                RectF mb{grid.x + 10.0f, grid.y + 8.0f, std::min(656.0f, grid.w - 388.0f), 32.0f};
                draw_shadow_rect(mb.x, mb.y, mb.w, mb.h, 8.0f, 8.0f, 0.36f);
                fill_rounded_rect_grad(mb.x, mb.y, mb.w, mb.h, 8.0f, COL_POPOVER, lift_col(COL_POPOVER, -0.02f));
                stroke_rounded_rect(mb.x, mb.y, mb.w, mb.h, 8.0f, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.85f}, 1.2f);
                int live_r = ((cb.root_pc + static_cast<int>(std::round(cb.pitch_shift_st))) % 12 + 12) % 12;
                std::string csym = !cb.display_symbol.empty() ? cb.display_symbol
                                 : format_chord_symbol_aware(live_r, cb.bass_pc, cb.quality, session_->key_root_pc, session_->scale_kind);
                char info[128];
                std::snprintf(info, sizeof(info), "CHORD %s (%zu)  %+.0fst  %+.1fdB",
                              csym.c_str(), cb.notes.size(), cb.pitch_shift_st, cb.gain_db);
                draw_text(truncate_to_width(info, 224.0f, true, true), mb.x + 10.0f, mb.y + 8.5f, COL_TEXT, true, true);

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
                float bx = mb.x + mb.w - 416.0f;
                draw_select("sel_chord_quality", {bx, mb.y + 4.0f, 118.0f, 24.0f},
                            "Voice: " + QUAL_OPTS[cur_q].label, QUAL_OPTS, cur_q,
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
                            }, COL_VIOLET, 178.0f);

                if (draw_button("cg_tune", {bx + 124.0f, mb.y + 4.0f, 54.0f, 24.0f}, "Tune", false, COL_EMERALD, true)) {
                    push_undo_snapshot();
                    for (auto& cn : cb.notes) {
                        cn.pitch_offset_st = std::round(cn.orig_midi) - cn.orig_midi;
                    }
                    refresh_chord_label_from_notes(cb, session_->key_root_pc, session_->scale_kind);
                    re_render_take_idx_ = cur_ti; needs_re_render_take_ = true;
                }
                if (draw_button("cg_assign", {bx + 182.0f, mb.y + 4.0f, 68.0f, 24.0f}, "Assign", poly_assign_mode_, COL_AMBER, true)) {
                    poly_assign_mode_ = !poly_assign_mode_;
                }
                if (draw_button("cg_m", {bx + 254.0f, mb.y + 4.0f, 46.0f, 24.0f}, "-2dB", false, COL_CYAN, true)) {
                    push_undo_snapshot();
                    cb.gain_db = std::clamp(cb.gain_db - 2.0f, -18.0f, 12.0f);
                    re_render_take_idx_ = cur_ti; needs_re_render_take_ = true;
                }
                if (draw_button("cg_p", {bx + 304.0f, mb.y + 4.0f, 46.0f, 24.0f}, "+2dB", false, COL_EMERALD, true)) {
                    push_undo_snapshot();
                    cb.gain_db = std::clamp(cb.gain_db + 2.0f, -18.0f, 12.0f);
                    re_render_take_idx_ = cur_ti; needs_re_render_take_ = true;
                }
                if (draw_button("cg_r", {bx + 354.0f, mb.y + 4.0f, 54.0f, 24.0f}, "Reset", false, COL_ROSE, true)) {
                    push_undo_snapshot();
                    cb.pitch_shift_st = 0.0f; cb.gain_db = 0.0f;
                    for (auto& cn : cb.notes) { cn.pitch_offset_st = 0.0f; cn.gain_db = 0.0f; cn.muted = false; }
                    refresh_chord_label_from_notes(cb, session_->key_root_pc, session_->scale_kind);
                    re_render_take_idx_ = cur_ti; needs_re_render_take_ = true;
                }
            }
        } else if (tk.track_mode != TrackMode::GuitarPoly && sel_count > 0) {
            RectF mb{grid.x + 10.0f, grid.y + 8.0f, std::min(636.0f, grid.w - 452.0f), 32.0f};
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

        // Smart vertical zoom anchor: keep selected blobs (or visible/track median blobs) dead-center when clicking V+/V-!
        auto compute_zoom_anchor_midi = [&]() -> float {
            std::vector<float> sel_m, vis_m, all_m;
            for (const auto& b : tk.blobs) {
                float bm = b.orig_midi + b.pitch_offset_st;
                if (bm < 24.0f || bm > 96.0f) continue;
                all_m.push_back(bm);
                if (b.selected) sel_m.push_back(bm);
                int64_t s0 = static_cast<int64_t>(b.start_frame) * HOP_SAMPLES;
                int64_t s1 = static_cast<int64_t>(b.end_frame) * HOP_SAMPLES;
                if (s1 >= view_start_samp_ && s0 <= view_end_samp_) vis_m.push_back(bm);
            }
            auto median_of = [](std::vector<float>& v) -> float {
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            if (!sel_m.empty()) return median_of(sel_m);
            if (!vis_m.empty()) return median_of(vis_m);
            if (!all_m.empty()) return median_of(all_m);
            return 0.5f * (pitch_min_midi_ + pitch_max_midi_);
        };

        // Top-right Pitch View quick overlay controls: Vertical Zoom V-/V+ + Snap to Guide + Ceiling-Safe Harmony + Display Select
        if (draw_button("pb_zv_out", zoom_vm_btn_r, "V-", false, COL_CYAN, true)) {
            float mid = compute_zoom_anchor_midi();
            float ns = std::clamp((pitch_max_midi_ - pitch_min_midi_) * 1.25f, 8.0f, 42.0f);
            pitch_min_midi_ = std::clamp(mid - ns * 0.5f, 24.0f, 96.0f - ns);
            pitch_max_midi_ = pitch_min_midi_ + ns;
        }
        register_tooltip("pb_zv_out_t", zoom_vm_btn_r, "Vertical Zoom Out", "Show more octaves on the pitch grid.", "Ctrl+Scroll");

        if (draw_button("pb_zv_in", zoom_vp_btn_r, "V+", false, COL_CYAN, true)) {
            float mid = compute_zoom_anchor_midi();
            float ns = std::clamp((pitch_max_midi_ - pitch_min_midi_) * 0.78f, 8.0f, 42.0f);
            pitch_min_midi_ = std::clamp(mid - ns * 0.5f, 24.0f, 96.0f - ns);
            pitch_max_midi_ = pitch_min_midi_ + ns;
        }
        register_tooltip("pb_zv_in_t", zoom_vp_btn_r, "Vertical Zoom In", "Make pitch rows taller to inspect fine drift & vibrato curves.", "Ctrl+Scroll");

        if (draw_button("snap_guide_btn", snap_guide_btn_r, "Snap to Guide", false, COL_EMERALD, true)) {
            pending_action_ = "snap_to_guide";
        }
        register_tooltip("pb_snap_g", snap_guide_btn_r, "Snap to Guide",
                         sel_count > 0 ? "Locks selected sung notes to your Vocal Guide melody with natural drift & vibrato."
                                       : "Locks sung notes to your Vocal Guide melody with natural drift & vibrato.");

        if (draw_button("safe_harm_btn", safe_harm_btn_r, "+ Safe Harm", false, COL_CYAN, true)) {
            pending_action_ = "dup_safe_harmony";
        }
        register_tooltip("pb_safe_h", safe_harm_btn_r, "Add Ceiling-Safe Harmony", "Clones take into a natural vocal harmony avoiding harsh notes above F4/G4.");

        static const std::vector<SelectOption> OVERLAY_OPTS = {
            {"Ghosts + Rails", "All guides"},
            {"Guide Rails",    "No ghosts"},
            {"Clean Grid",     "Solo view"}
        };
        int ov_idx = session_->show_ghost_takes ? 0 : (pitch_overlay_mode_ == 2 ? 2 : 1);
        draw_select("sel_pitch_overlay", ghosts_btn_r, OVERLAY_OPTS[ov_idx].label, OVERLAY_OPTS, ov_idx,
                    [this](int idx) {
                        pitch_overlay_mode_ = std::clamp(idx, 0, 2);
                        session_->show_ghost_takes = (pitch_overlay_mode_ == 0);
                    }, COL_VIOLET, 178.0f);
        register_tooltip("pb_overlay", ghosts_btn_r, "Pitch Grid Overlays", "Toggle Vocal Guide target rails and ghost curves from other takes.", "G");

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

    if (audio_) {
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

    auto short_rack_label = [](const std::string& r) -> std::string {
        if (r.find("punk-shout") != std::string::npos) return "Rock Wall";
        if (r.find("velvet") != std::string::npos) return "Velvet Cloud";
        if (r.find("glaive") != std::string::npos) return "Glaive Chop";
        if (r.find("demon") != std::string::npos) return "Punk Shout";
        return r.empty() ? "NOVA FX" : r;
    };

    const float dock_h = 82.0f;
    const float prompter_h = 126.0f;
    const float coach_w = std::clamp(area.w * 0.255f, 340.0f, 384.0f);

    RectF dock{area.x, area.y, area.w, dock_h};
    RectF prompter{area.x, area.y + dock_h, area.w, prompter_h};
    RectF highway{area.x, area.y + dock_h + prompter_h, area.w, std::max(160.0f, area.h - dock_h - prompter_h)};

    auto& vg = session_->vocal_guide;
    const double now_beat = audio_ ? audio_->interpolated_song_beat() : 0.0;
    const double bpm = std::max(40.0, session_->bpm);
    const double spb = 60.0 / bpm;

    // Locate latest / active take for the active layer (for Setup take actions & compact Audit Fit pill)
    int latest_take_idx = -1;
    if (session_->selected_take_idx >= 0 && session_->selected_take_idx < static_cast<int>(session_->takes.size()) &&
        (vg.active_layer_id.empty() || session_->takes[static_cast<size_t>(session_->selected_take_idx)].layer_id == vg.active_layer_id)) {
        latest_take_idx = session_->selected_take_idx;
    }
    if (latest_take_idx < 0) {
        for (int ti = static_cast<int>(session_->takes.size()) - 1; ti >= 0; --ti) {
            if (vg.active_layer_id.empty() || session_->takes[static_cast<size_t>(ti)].layer_id == vg.active_layer_id) {
                latest_take_idx = ti;
                break;
            }
        }
    }
    if (latest_take_idx < 0 && !session_->takes.empty()) {
        latest_take_idx = static_cast<int>(session_->takes.size()) - 1;
    }

    // -----------------------------------------------------------------------
    // 1. Clean 2-Row SingGuide Dock + Compact AKG P120 Studio Coach Card
    // -----------------------------------------------------------------------
    fill_rounded_rect_grad(dock.x, dock.y, dock.w, dock.h, 0.0f, {0.086f, 0.098f, 0.126f, 1.0f}, COL_PANEL);
    draw_line(dock.x, dock.y + dock.h - 0.5f, dock.x + dock.w, dock.y + dock.h - 0.5f, COL_BORDER);

    const float max_left_x = dock.x + dock.w - coach_w - 18.0f;
    const float row_h = 28.0f;
    const float r1y = dock.y + 9.0f;
    const float r2y = dock.y + 45.0f;

    // -----------------------------------------------------------------------
    // Row 1: Song/Variation Select | Full Unclipped Vocal Track Pills | + Add Track v
    // -----------------------------------------------------------------------
    float rx = dock.x + 12.0f;

    if (vg.variations.empty()) {
        fill_rounded_rect(rx, r1y, 174.0f, row_h, 7.0f, COL_SURFACE);
        stroke_rounded_rect(rx, r1y, 174.0f, row_h, 7.0f, COL_BORDER, 1.0f);
        draw_text("No Chart — Push via NOVA", rx + 10.0f, r1y + 7.0f, COL_TEXT_DIM, true, true);
        rx += 180.0f;
    } else {
        std::vector<SelectOption> var_opts;
        int var_cur = 0;
        for (size_t vi = 0; vi < vg.variations.size(); ++vi) {
            const auto& v = vg.variations[vi];
            std::string nm = v.name.empty() ? v.id : v.name;
            var_opts.push_back({nm, v.source});
            if (v.id == vg.active_variation_id) var_cur = static_cast<int>(vi);
        }
        std::string var_lbl = var_opts[var_cur].label;
        float var_w = std::clamp(measure_text_w(var_lbl, true, true) + 36.0f, 112.0f, 178.0f);
        draw_select("sel_sg_var", {rx, r1y, var_w, row_h}, var_lbl, var_opts, var_cur,
                    [this](int idx) {
                        auto& g = session_->vocal_guide;
                        if (idx >= 0 && idx < static_cast<int>(g.variations.size())) {
                            g.active_variation_id = g.variations[idx].id;
                            // Keep active_layer_id valid in the newly chosen variation
                            bool has_cur = false;
                            for (const auto& l : g.variations[idx].layers) {
                                if (l.id == g.active_layer_id) { has_cur = true; break; }
                            }
                            if (!has_cur && !g.variations[idx].layers.empty()) {
                                g.active_layer_id = g.variations[idx].layers[0].id;
                                active_comp_layer_ = g.active_layer_id;
                            }
                            sg_chart_dirty_ = true;
                            set_status("Switched Vocal Guide -> " +
                                       (g.variations[idx].name.empty() ? g.variations[idx].id : g.variations[idx].name));
                        }
                    }, COL_CYAN, 224.0f);
        rx += var_w + 8.0f;
    }

    draw_line(rx, r1y + 4.0f, rx, r1y + row_h - 4.0f, {0.26f, 0.30f, 0.38f, 0.55f}, 1.0f);
    rx += 9.0f;

    // Build visible Vocal Track Pills (FULL unclipped labels + active glowing dot + take count!)
    struct LayerTab { std::string id; std::string label; std::string role; int takes; float best_pct; };
    std::vector<LayerTab> ltabs;
    auto clean_layer_label = [](const std::string& id, const std::string& name) -> std::string {
        if (name == "Main Lead" || (name.empty() && id == "lead")) return "Lead";
        if (name == "Harmony -3rd (Safe)") return "Harmony -3rd";
        if (!name.empty()) return name;
        if (id == "double_l") return "Double L";
        if (id == "double_r") return "Double R";
        if (id == "harm_lo3") return "Harmony -3rd";
        if (id == "harm_hi3") return "Harmony +3rd";
        if (id == "harm_oct") return "Harmony +12st";
        if (id == "ooh_ah_pad" || id == "oohs") return "Oohs";
        if (id == "adlib_bounce") return "Ad-Lib Bounce";
        if (id == "stutter_throw") return "Stutter Throw";
        if (id == "formant_echo") return "Formant Echo";
        if (id == "fakeout_hook") return "Fakeout Hook";
        if (id == "reverse_swell") return "Reverse Swell";
        return id;
    };
    auto layer_accent = [](const std::string& id, const std::string& role) -> Color4 {
        if (id == "lead" || role == "lead") return COL_EMERALD;
        if (id.find("stutter") != std::string::npos || role.find("stutter") != std::string::npos) return COL_ROSE;
        if (id.find("fakeout") != std::string::npos || role.find("fakeout") != std::string::npos) return {0.22f, 0.95f, 1.00f, 1.0f};
        if (id.find("adlib") != std::string::npos || role.find("adlib") != std::string::npos || role == "vocal_answer") return COL_AMBER;
        if (id.find("formant") != std::string::npos || role.find("formant") != std::string::npos || id.find("echo") != std::string::npos) return COL_VIOLET;
        if (id.find("swell") != std::string::npos || role.find("swell") != std::string::npos) return {0.32f, 0.88f, 0.72f, 1.0f};
        if (id.find("double") != std::string::npos || role.find("double") != std::string::npos) return COL_CYAN;
        if (id.find("harm") != std::string::npos || role.find("harm") != std::string::npos) return COL_VIOLET;
        if (id.find("ooh") != std::string::npos || role.find("ooh") != std::string::npos) return COL_AMBER;
        return COL_CYAN;
    };

    if (const VocalVariation* v = vg.active_variation(); v && !v->layers.empty()) {
        for (const auto& l : v->layers) {
            int t_cnt = 0;
            float best_pct = -1.0f;
            for (const auto& tk : session_->takes) {
                if (tk.layer_id == l.id && !tk.trashed) {
                    ++t_cnt;
                    if (tk.guide_score.scored_syllables > 0) best_pct = std::max(best_pct, tk.guide_score.pitch_pct);
                }
            }
            ltabs.push_back({l.id, clean_layer_label(l.id, l.name), l.role, t_cnt, best_pct});
        }
    } else {
        ltabs.push_back({"lead", "Lead", "lead", 0, -1.0f});
    }

    int active_tab_idx = 0;
    for (size_t li = 0; li < ltabs.size(); ++li) {
        if (ltabs[li].id == vg.active_layer_id) { active_tab_idx = static_cast<int>(li); break; }
    }

    // Check accent flash for newly added tracks (visual feedback without hijacking the vocalist off Lead!)
    const uint64_t now_ticks = SDL_GetTicks();
    float flash_alpha = 0.0f;
    if (!sg_flash_layer_ids_.empty()) {
        if (snap_animations_ || now_ticks >= sg_flash_until_ms_) {
            sg_flash_layer_ids_.clear();
        } else {
            float rem = static_cast<float>(sg_flash_until_ms_ - now_ticks) / 1800.0f;
            flash_alpha = std::clamp(rem, 0.0f, 1.0f) * (0.55f + 0.45f * std::sin(static_cast<float>(now_ticks) * 0.014f));
            any_anim_active_ = true;
        }
    }
    auto is_flashing = [&](const std::string& id) -> bool {
        if (flash_alpha <= 0.01f) return false;
        for (const auto& fid : sg_flash_layer_ids_) if (fid == id) return true;
        return false;
    };

    const float add_btn_w = 100.0f;
    const float from_audio_w = 104.0f;
    const float more_btn_w = 68.0f;
    const float pills_limit_x = max_left_x - add_btn_w - from_audio_w - 12.0f;

    auto measure_pill_w = [&](const LayerTab& lt, bool is_act) -> float {
        float w = 12.0f + (is_act ? 14.0f : 0.0f) + measure_text_w(lt.label, true, true) + 12.0f;
        if (lt.takes > 0) {
            w += measure_text_w(std::to_string(lt.takes), true, true) + 14.0f;
        }
        return std::ceil(w);
    };

    // Fit as many full-label pills as comfortably possible (max 5 visible inline, rest in More v)
    std::vector<size_t> visible_indices;
    std::vector<size_t> overflow_indices;
    float sim_x = rx;
    for (size_t li = 0; li < ltabs.size(); ++li) {
        bool is_act = (static_cast<int>(li) == active_tab_idx);
        float pw = measure_pill_w(ltabs[li], is_act);
        bool remaining_after = (li + 1 < ltabs.size());
        float cap_x = (remaining_after || !overflow_indices.empty())
            ? (pills_limit_x - more_btn_w - 6.0f)
            : pills_limit_x;
        if (visible_indices.size() < 5 && (visible_indices.empty() || sim_x + pw <= cap_x)) {
            visible_indices.push_back(li);
            sim_x += pw + 6.0f;
        } else {
            overflow_indices.push_back(li);
        }
    }
    // Always keep the currently active layer visible directly in the strip!
    if (!overflow_indices.empty()) {
        auto it_act = std::find(overflow_indices.begin(), overflow_indices.end(), static_cast<size_t>(active_tab_idx));
        if (it_act != overflow_indices.end() && !visible_indices.empty()) {
            size_t swapped = visible_indices.back();
            visible_indices.back() = *it_act;
            *it_act = swapped;
        }
    }

    for (size_t li : visible_indices) {
        const auto& lt = ltabs[li];
        const bool is_act = (static_cast<int>(li) == active_tab_idx);
        const bool fl = is_flashing(lt.id);
        const float pw = measure_pill_w(lt, is_act);
        const Color4 acc = layer_accent(lt.id, lt.role);
        RectF pr{rx, r1y, pw, row_h};

        bool can_hit = !is_select_open();
        bool hov = can_hit && pr.contains(mouse_x_, mouse_y_);
        float ht = animate_scalar("sg_trk_h:" + lt.id, hov ? 1.0f : 0.0f, 20.0f);
        float at = animate_scalar("sg_trk_a:" + lt.id, is_act ? 1.0f : 0.0f, 18.0f);

        Color4 base_top = lerp_col(COL_CARD, COL_CARD_HI, ht);
        Color4 act_top  = {acc.r * 0.28f + 0.04f, acc.g * 0.28f + 0.05f, acc.b * 0.28f + 0.07f, 1.0f};
        Color4 bg_top   = lerp_col(base_top, act_top, at);
        if (fl) bg_top  = lerp_col(bg_top, act_top, flash_alpha * 0.85f);
        Color4 bg_bot   = lift_col(bg_top, -0.02f);
        Color4 bd       = lerp_col(lerp_col(COL_BORDER, COL_BORDER_HI, ht), acc, std::max(at, fl ? flash_alpha : 0.0f));

        if (is_act || fl) {
            float glow_a = is_act ? 0.16f : (0.24f * flash_alpha);
            fill_rounded_rect(pr.x - 1.0f, pr.y - 1.0f, pr.w + 2.0f, pr.h + 2.0f, 8.0f,
                              {acc.r, acc.g, acc.b, glow_a});
        }
        fill_rounded_rect_grad(pr.x, pr.y, pr.w, pr.h, 7.0f, bg_top, bg_bot);
        draw_line(pr.x + 7.0f, pr.y + 1.0f, pr.x + pr.w - 7.0f, pr.y + 1.0f,
                  {1.0f, 1.0f, 1.0f, is_act ? 0.14f : (0.04f + 0.04f * ht)}, 1.0f);
        stroke_rounded_rect(pr.x, pr.y, pr.w, pr.h, 7.0f, bd, (is_act || fl) ? 1.45f : 1.0f);

        float tx = pr.x + 11.0f;
        if (is_act) {
            fill_circle(tx + 3.5f, pr.y + pr.h * 0.5f, 3.6f, acc, 12);
            tx += 13.0f;
        }
        Color4 tc = is_act ? COL_TEXT : lerp_col(COL_TEXT_SUB, COL_TEXT, std::max(ht, fl ? flash_alpha : 0.0f));
        draw_text(lt.label, tx, pr.y + (pr.h - 14.0f) * 0.5f - 0.5f, tc, true, true);

        if (lt.takes > 0) {
            std::string tb = std::to_string(lt.takes);
            float bw = measure_text_w(tb, true, true) + 9.0f;
            float bx = pr.x + pr.w - bw - 6.0f;
            fill_rounded_rect(bx, pr.y + 6.0f, bw, pr.h - 12.0f, 5.0f,
                              is_act ? Color4{acc.r, acc.g, acc.b, 0.28f} : Color4{0.18f, 0.22f, 0.30f, 0.90f});
            draw_text(tb, bx + 4.5f, pr.y + 6.5f, is_act ? acc : COL_TEXT_DIM, true, true);
        }

        if (hov && mouse_just_pressed_) {
            vg.active_layer_id = lt.id;
            active_comp_layer_ = lt.id;
            sg_chart_dirty_ = true;
            set_status("Recording track -> " + lt.label);
        }
        rx += pw + 6.0f;
    }

    if (!overflow_indices.empty()) {
        std::vector<SelectOption> more_opts;
        std::vector<std::string> more_ids;
        std::vector<std::string> more_labels;
        for (size_t oi : overflow_indices) {
            const auto& lt = ltabs[oi];
            std::string sub;
            if (lt.takes > 0) {
                char sb[32];
                if (lt.best_pct >= 0.0f) std::snprintf(sb, sizeof(sb), "%d takes · %.0f%%", lt.takes, lt.best_pct);
                else std::snprintf(sb, sizeof(sb), "%d takes", lt.takes);
                sub = sb;
            }
            more_opts.push_back({lt.label, sub});
            more_ids.push_back(lt.id);
            more_labels.push_back(lt.label);
        }
        draw_select("sel_sg_more_layers", {rx, r1y, more_btn_w, row_h},
                    "More", more_opts, -1,
                    [this, more_ids, more_labels](int idx) {
                        if (idx >= 0 && idx < static_cast<int>(more_ids.size())) {
                            session_->vocal_guide.active_layer_id = more_ids[idx];
                            active_comp_layer_ = more_ids[idx];
                            sg_chart_dirty_ = true;
                            set_status("Recording track -> " + more_labels[idx]);
                        }
                    }, COL_VIOLET, 196.0f);
        rx += more_btn_w + 6.0f;
    }

    // Single clean "+ Add Track v" Apple Select Dropdown (appends track WITHOUT hijacking active track!)
    {
        const std::string cur_id = ltabs[static_cast<size_t>(active_tab_idx)].id;
        const std::string cur_lbl = ltabs[static_cast<size_t>(active_tab_idx)].label;
        const bool can_remove = (cur_id != "lead" && ltabs.size() > 1);
        std::vector<SelectOption> add_opts = {
            {"Add Harmony (-3rd)",    "Below Lead"},
            {"Add Harmony (+3rd)",    "Ceiling-safe"},
            {"Add Double L/R",        "Wide stereo"},
            {"Add Oohs / Choir Pad",  "Sustained"}
        };
        if (can_remove) {
            add_opts.push_back({"Remove Current Track", cur_lbl});
        }
        draw_select("sel_sg_add_track", {rx, r1y, add_btn_w, row_h}, "+ Add Track",
                    add_opts, -1,
                    [this, cur_id](int idx) {
                        if (idx == 0) {
                            pending_gen_layer_role_ = "harm_lo3";
                            pending_action_ = "gen_guide_layer";
                        } else if (idx == 1) {
                            pending_gen_layer_role_ = "harm_hi3";
                            pending_action_ = "gen_guide_layer";
                        } else if (idx == 2) {
                            pending_gen_layer_role_ = "double_lr";
                            pending_action_ = "gen_guide_layer";
                        } else if (idx == 3) {
                            pending_gen_layer_role_ = "oohs";
                            pending_action_ = "gen_guide_layer";
                        } else if (idx == 4) {
                            pending_remove_layer_id_ = cur_id;
                            pending_action_ = "remove_guide_layer";
                        }
                    }, COL_VIOLET, 240.0f);
        rx += add_btn_w + 6.0f;
    }

    // Audio-to-MIDI & Restart Dropdown ("From Audio v") right beside + Add Track v
    {
        std::vector<SelectOption> a2m_opts = {
            {"Pull Live Take -> Guide (Keep Lyrics)", "Sung rhythm"},
            {"Pull Live Take -> Guide (Hum / Blank)", "Hum melody"},
            {"Current Take -> Editable Guide",        "Use loaded take"},
            {"Restart Blank Lead",                    "Empty canvas"},
            {"Scale Snap on Convert",                 sg_a2m_snap_scale_ ? "On (Key)" : "Off (Chromatic)"}
        };
        RectF fa_r{rx, r1y, from_audio_w, row_h};
        draw_select("sel_sg_from_audio", fa_r, "From Audio",
                    a2m_opts, sg_a2m_snap_scale_ ? 4 : -1,
                    [this](int idx) {
                        if (idx == 0) {
                            pending_action_ = "a2m_pull_keep_lyrics";
                        } else if (idx == 1) {
                            pending_action_ = "a2m_pull_hum";
                        } else if (idx == 2) {
                            pending_action_ = "a2m_current_take";
                        } else if (idx == 3) {
                            pending_action_ = "a2m_restart_blank";
                        } else if (idx == 4) {
                            sg_a2m_snap_scale_ = !sg_a2m_snap_scale_;
                            set_status(sg_a2m_snap_scale_
                                ? "Audio -> Guide Scale Snap ON (snaps converted notes to project key)."
                                : "Audio -> Guide Scale Snap OFF (preserves chromatic notes & bends).");
                        }
                    }, COL_CYAN, 310.0f);
        register_tooltip("sg_from_audio", fa_r, "From Audio (Audio-to-MIDI)",
                         "Converts a sung/hummed take into editable Guide MIDI and aligns your lyrics to how you sang.");
    }

    // -----------------------------------------------------------------------
    // Row 2: Pitch Guide Cluster (Guide Pitch ON/OFF + Guide Vol + Mode + Timbre)
    //      | View, Teleprompter & Piano-Roll Cluster (Zoom + Speed + Click + Cue Ball + Snap + Setup v)
    // -----------------------------------------------------------------------
    float r2x = dock.x + 12.0f;

    // 2a. Crisp 1-Click "Guide Pitch" ON/OFF Pill (silences BOTH guide_voice_ & lead_ref_voice_, 1:1 synced!)
    const bool guide_pitch_on = vg.is_hear_lead_enabled();
    {
        RectF gp_r{r2x, r2y, 92.0f, row_h};
        bool can_hit = !is_select_open() && !sg_ctx_menu_open_;
        bool hov = can_hit && gp_r.contains(mouse_x_, mouse_y_);
        float ht = animate_scalar("h:sg_gp", hov ? 1.0f : 0.0f, 20.0f);
        float at = animate_scalar("a:sg_gp", guide_pitch_on ? 1.0f : 0.0f, 18.0f);
        Color4 bg_top = lerp_col(lerp_col(COL_CARD, COL_CARD_HI, ht),
                                 {0.05f, 0.28f, 0.24f, 1.0f}, at);
        Color4 bg_bot = lift_col(bg_top, -0.02f);
        Color4 bd = lerp_col(lerp_col(COL_BORDER, COL_BORDER_HI, ht), COL_EMERALD, at);
        if (at > 0.1f) {
            fill_rounded_rect(gp_r.x - 1.0f, gp_r.y - 1.0f, gp_r.w + 2.0f, gp_r.h + 2.0f, 8.0f,
                              {COL_EMERALD.r, COL_EMERALD.g, COL_EMERALD.b, 0.14f * at});
        }
        fill_rounded_rect_grad(gp_r.x, gp_r.y, gp_r.w, gp_r.h, 7.0f, bg_top, bg_bot);
        stroke_rounded_rect(gp_r.x, gp_r.y, gp_r.w, gp_r.h, 7.0f, bd, guide_pitch_on ? 1.35f : 1.0f);
        fill_circle(gp_r.x + 11.0f, gp_r.y + gp_r.h * 0.5f, 3.4f,
                    guide_pitch_on ? COL_EMERALD : Color4{0.34f, 0.38f, 0.46f, 1.0f}, 12);
        draw_text("Guide", gp_r.x + 19.0f, gp_r.y + (gp_r.h - 14.0f) * 0.5f - 0.5f,
                  guide_pitch_on ? COL_TEXT : lerp_col(COL_TEXT_DIM, COL_TEXT_SUB, ht), true, true);
        if (hov && mouse_just_pressed_) {
            const bool next_on = !guide_pitch_on;
            vg.set_hear_lead_enabled(next_on);
            if (audio_) audio_->set_hear_lead_enabled(next_on);
            sg_chart_dirty_ = true;
            set_status(next_on
                ? (std::string("Guide Pitch ON (") +
                   (vg.guide_synth_mode == GuideSynthMode::AlwaysOn ? "Always On)" : "Auto-Duck)"))
                : "Guide Pitch OFF — follow-along pitch guide silenced.");
        }
        r2x += gp_r.w + 4.0f;
    }

    // 2b. Tactile Guide Synth Volume Slider (-24..+12 dB) right beside Guide Pitch!
    {
        float g_db = audio_ ? audio_->guide_gain_db() : vg.guide_gain_db;
        RectF vol_r{r2x, r2y, 118.0f, row_h};
        sg_guide_vol_rect_ = vol_r;
        bool vol_hov = !is_select_open() && !sg_ctx_menu_open_ && vol_r.contains(mouse_x_, mouse_y_);
        bool vol_act = (active_slider_id_ == "sg_guide_vol");
        fill_rounded_rect_grad(vol_r.x, vol_r.y, vol_r.w, vol_r.h, 7.0f,
                               (vol_hov || vol_act) ? COL_CARD_HI : COL_CARD, lift_col(COL_CARD, -0.02f));
        stroke_rounded_rect(vol_r.x, vol_r.y, vol_r.w, vol_r.h, 7.0f,
                            vol_act ? COL_EMERALD : (vol_hov ? COL_BORDER_HI : COL_BORDER), vol_act ? 1.35f : 1.0f);
        if (vol_hov && mouse_just_pressed_) {
            active_slider_id_ = "sg_guide_vol";
            vol_act = true;
        }
        const float tr_x = vol_r.x + 9.0f;
        const float tr_w = vol_r.w - 18.0f;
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
        float zero_u = 24.0f / 36.0f;
        fill_rounded_rect(tr_x, tr_y, tr_w, 4.5f, 2.25f, {0.13f, 0.16f, 0.22f, 1.0f});
        draw_line(tr_x + tr_w * zero_u, tr_y - 1.5f, tr_x + tr_w * zero_u, tr_y + 6.0f, {0.48f, 0.56f, 0.68f, 0.70f}, 1.0f);
        Color4 bar_c = !guide_pitch_on ? COL_SLATE : ((g_db > 6.0f) ? COL_AMBER : COL_EMERALD);
        fill_rounded_rect(tr_x, tr_y, std::max(2.0f, tr_w * norm), 4.5f, 2.25f, bar_c);
        float thumb_x = tr_x + tr_w * norm;
        fill_circle(thumb_x, tr_y + 2.25f, vol_act ? 5.6f : 4.6f, guide_pitch_on ? COL_TEXT : COL_TEXT_SUB, 14);
        fill_circle(thumb_x, tr_y + 2.25f, vol_act ? 2.8f : 2.2f, bar_c, 12);

        draw_text("Guide Vol", vol_r.x + 9.0f, vol_r.y + 2.5f, guide_pitch_on ? COL_TEXT_SUB : COL_TEXT_DIM, true, true);
        char vb[24];
        std::snprintf(vb, sizeof(vb), "%+.0f dB", std::fabs(g_db) < 0.05f ? 0.0f : g_db);
        float vw = measure_text_w(vb, true, true);
        draw_text(vb, vol_r.x + vol_r.w - vw - 8.0f, vol_r.y + 2.5f, bar_c, true, true);
        r2x += vol_r.w + 5.0f;
    }

    // 2c. Compact Guide Mode Select (1:1 synced with Guide Pitch pill!)
    static const std::vector<SelectOption> GSM_OPTS = {
        {"Off",       "Silent"},
        {"Auto-Duck", "Ducks on mic"},
        {"Always On", "Continuous"}
    };
    int gsm_idx = std::clamp(static_cast<int>(vg.guide_synth_mode), 0, 2);
    draw_select("sel_sg_mode", {r2x, r2y, 94.0f, row_h},
                GSM_OPTS[gsm_idx].label, GSM_OPTS, gsm_idx,
                [this](int idx) {
                    int clamped = std::clamp(idx, 0, 2);
                    GuideSynthMode next_mode = static_cast<GuideSynthMode>(clamped);
                    session_->vocal_guide.set_guide_synth_mode(next_mode);
                    if (audio_) audio_->set_guide_synth_mode(next_mode);
                    sg_chart_dirty_ = true;
                    set_status("Guide Pitch -> " + GSM_OPTS[clamped].label);
                }, COL_EMERALD, 196.0f);
    r2x += 99.0f;

    // 2d. Compact Guide Timbre Select (WarmHybrid default!)
    static const std::vector<SelectOption> GST_OPTS = {
        {"Warm Hybrid",    "f0 + vowel + bell"},
        {"Formant Warm",   "Natural vowel"},
        {"Formant Bright", "Cut-through"},
        {"Soft Bell",      "Pitch cue"}
    };
    static const GuideSynthTimbre GST_ENUMS[4] = {
        GuideSynthTimbre::WarmHybrid,
        GuideSynthTimbre::FormantWarm,
        GuideSynthTimbre::FormantBright,
        GuideSynthTimbre::SoftBell
    };
    static const char* GST_SHORT[4] = {"Hybrid", "Warm", "Bright", "Bell"};
    int gst_idx = 0;
    for (int gi = 0; gi < 4; ++gi) {
        if (vg.guide_synth_timbre == GST_ENUMS[gi]) { gst_idx = gi; break; }
    }
    draw_select("sel_sg_timbre", {r2x, r2y, 70.0f, row_h},
                GST_SHORT[gst_idx], GST_OPTS, gst_idx,
                [this](int idx) {
                    session_->vocal_guide.guide_synth_timbre = GST_ENUMS[std::clamp(idx, 0, 3)];
                    sg_chart_dirty_ = true;
                }, COL_VIOLET, 214.0f);
    r2x += 75.0f;

    // 2d2. Compact Stereo Track-Bed Toggle + Mini Gain Slider (-18..0 dB)
    {
        const bool bed_has_audio = (!session_->backing_l.empty() || !session_->backing_audio.empty());
        const bool bed_on = bed_has_audio && !session_->backing_muted;
        RectF bed_r{r2x, r2y, 52.0f, row_h};
        bool bed_hov = !is_select_open() && !sg_ctx_menu_open_ && bed_r.contains(mouse_x_, mouse_y_);
        Color4 bcol = bed_on ? COL_CYAN : COL_SLATE;
        fill_rounded_rect_grad(bed_r.x, bed_r.y, bed_r.w, bed_r.h, 7.0f,
                               bed_on ? Color4{0.04f, 0.22f, 0.28f, 1.0f} : (bed_hov ? COL_CARD_HI : COL_CARD),
                               lift_col(COL_CARD, -0.02f));
        stroke_rounded_rect(bed_r.x, bed_r.y, bed_r.w, bed_r.h, 7.0f, bed_on ? COL_CYAN : COL_BORDER, bed_on ? 1.25f : 1.0f);
        draw_text(bed_on ? "Bed" : "Bed Off", bed_r.x + (bed_on ? 13.0f : 6.0f), bed_r.y + 7.0f,
                  bed_has_audio ? (bed_on ? COL_TEXT : COL_TEXT_SUB) : COL_TEXT_DIM, true, true);
        if (bed_hov && mouse_just_pressed_) {
            if (bed_has_audio) {
                session_->backing_muted = !session_->backing_muted;
                sg_chart_dirty_ = true;
                set_status(session_->backing_muted ? "Standalone Track Bed MUTED." : "Standalone Track Bed ON (auto-muted during Bitwig playback).");
            } else {
                pending_action_ = "open_backing_dialog";
            }
        }
        register_tooltip("sg_bed_toggle", bed_r, "Track-Bed Preview",
                         bed_has_audio ? "Toggle local stereo backing bed (automatically muted while Bitwig plays)." : "Click to load a bounced stereo instrumental bed WAV.");
        r2x += bed_r.w + 3.0f;

        RectF bv_r{r2x, r2y, 74.0f, row_h};
        sg_bed_vol_rect_ = bv_r;
        bool bv_hov = !is_select_open() && !sg_ctx_menu_open_ && bv_r.contains(mouse_x_, mouse_y_);
        bool bv_act = (active_slider_id_ == "sg_bed_vol");
        fill_rounded_rect_grad(bv_r.x, bv_r.y, bv_r.w, bv_r.h, 7.0f,
                               (bv_hov || bv_act) ? COL_CARD_HI : COL_CARD, lift_col(COL_CARD, -0.02f));
        stroke_rounded_rect(bv_r.x, bv_r.y, bv_r.w, bv_r.h, 7.0f,
                            bv_act ? COL_CYAN : (bv_hov ? COL_BORDER_HI : COL_BORDER), bv_act ? 1.25f : 1.0f);
        if (bv_hov && mouse_just_pressed_) { active_slider_id_ = "sg_bed_vol"; bv_act = true; }
        const float btx = bv_r.x + 7.0f;
        const float btw = bv_r.w - 14.0f;
        const float bty = bv_r.y + 19.5f;
        float bg_db = std::clamp(session_->backing_gain_db, -18.0f, 0.0f);
        if (bv_act && mouse_down_) {
            float u = std::clamp((mouse_x_ - btx) / std::max(1.0f, btw), 0.0f, 1.0f);
            bg_db = std::round((-18.0f + u * 18.0f) * 2.0f) * 0.5f;
            session_->backing_gain_db = bg_db;
            sg_chart_dirty_ = true;
        }
        float bnorm = std::clamp((bg_db + 18.0f) / 18.0f, 0.0f, 1.0f);
        fill_rounded_rect(btx, bty, btw, 4.0f, 2.0f, {0.13f, 0.16f, 0.22f, 1.0f});
        fill_rounded_rect(btx, bty, std::max(2.0f, btw * bnorm), 4.0f, 2.0f, bcol);
        char bvb[16];
        std::snprintf(bvb, sizeof(bvb), "%+.0fdB", std::fabs(bg_db) < 0.05f ? 0.0f : bg_db);
        draw_text(bvb, bv_r.x + 8.0f, bv_r.y + 2.5f, bed_on ? COL_TEXT_SUB : COL_TEXT_DIM, true, true);
        r2x += bv_r.w + 5.0f;
    }

    // Hairline divider separating Pitch Guide cluster from View & Editor cluster
    draw_line(r2x, r2y + 4.0f, r2x, r2y + row_h - 4.0f, {0.26f, 0.30f, 0.38f, 0.55f}, 1.0f);
    r2x += 7.0f;

    // 2e. Phrase Zoom Select (persisted in audio.json & session JSON)
    {
        static const float ZOOM_BARS[4] = {2.0f, 4.0f, 6.0f, 8.0f};
        static const std::vector<SelectOption> ZOOM_OPTS = {
            {"2 Bars", "Tight"},
            {"4 Bars", "Phrase"},
            {"6 Bars", "Wide"},
            {"8 Bars", "Section"}
        };
        int z_cur = 1;
        float best_d = 999.0f;
        for (int zi = 0; zi < 4; ++zi) {
            float d = std::fabs(sg_zoom_bars_ - ZOOM_BARS[zi]);
            if (d < best_d) { best_d = d; z_cur = zi; }
        }
        char zb[32];
        if (std::fabs(sg_zoom_bars_ - std::round(sg_zoom_bars_)) < 0.08f) {
            std::snprintf(zb, sizeof(zb), "Zoom: %.0fB", std::round(sg_zoom_bars_));
        } else {
            std::snprintf(zb, sizeof(zb), "Zoom: %.1fB", sg_zoom_bars_);
        }
        draw_select("sel_sg_zoom", {r2x, r2y, 78.0f, row_h}, zb, ZOOM_OPTS, z_cur,
                    [this](int idx) {
                        int zi = std::clamp(idx, 0, 3);
                        sg_zoom_bars_ = ZOOM_BARS[zi];
                        if (session_) session_->vocal_guide.zoom_bars = sg_zoom_bars_;
                        if (audio_) audio_->set_sing_zoom_bars(sg_zoom_bars_, false);
                        sg_prefs_dirty_save_ = true;
                        sg_chart_dirty_ = true;
                        set_status("SingGuide phrase zoom -> " + ZOOM_OPTS[zi].label + " (" + ZOOM_OPTS[zi].sublabel + ", saved)");
                    }, COL_CYAN, 178.0f);
        r2x += 83.0f;
    }

    // 2f. Practice Speed Select
    float cur_spd = audio_ ? audio_->practice_speed() : session_->practice_speed;
    static const float SPDS[3] = {1.0f, 0.85f, 0.75f};
    static const std::vector<SelectOption> SPD_OPTS = {
        {"1.0x",  "Full tempo"},
        {"0.85x", "Practice"},
        {"0.75x", "Slow drill"}
    };
    int spd_idx = (cur_spd < 0.80f) ? 2 : (cur_spd < 0.92f ? 1 : 0);
    draw_select("sel_sg_speed", {r2x, r2y, 62.0f, row_h},
                SPD_OPTS[spd_idx].label, SPD_OPTS, spd_idx,
                [this](int idx) {
                    int si = std::clamp(idx, 0, 2);
                    session_->practice_speed = SPDS[si];
                    if (audio_) audio_->set_practice_speed(SPDS[si]);
                    set_status("Practice speed -> " + SPD_OPTS[si].label + " (standalone Guide Pitch tempo)");
                }, COL_AMBER, 160.0f);
    r2x += 67.0f;

    // 2g. Click Toggle Pill
    bool click_on = audio_ && audio_->pre_roll_click_enabled();
    if (draw_button("sg_click", {r2x, r2y, 54.0f, row_h}, "Click", click_on, COL_EMERALD, true, !is_select_open() && !sg_ctx_menu_open_)) {
        if (audio_) audio_->set_pre_roll_click_enabled(!click_on);
        set_status(click_on ? "Pre-roll click OFF." : "Pre-roll click ON.");
    }
    r2x += 59.0f;

    // 2g2. Crisp 1-Click "Cue Ball" Toggle Pill (hides bouncing conductor ball + per-word highlight on teleprompter!)
    {
        const bool cue_on = vg.show_lyric_bounce;
        RectF cb_r{r2x, r2y, 82.0f, row_h};
        bool can_hit = !is_select_open() && !sg_ctx_menu_open_;
        bool hov = can_hit && cb_r.contains(mouse_x_, mouse_y_);
        float ht = animate_scalar("h:sg_cueball", hov ? 1.0f : 0.0f, 20.0f);
        float at = animate_scalar("a:sg_cueball", cue_on ? 1.0f : 0.0f, 18.0f);
        Color4 bg_top = lerp_col(lerp_col(COL_CARD, COL_CARD_HI, ht),
                                 {0.04f, 0.22f, 0.29f, 1.0f}, at);
        Color4 bg_bot = lift_col(bg_top, -0.02f);
        Color4 bd = lerp_col(lerp_col(COL_BORDER, COL_BORDER_HI, ht), COL_CYAN, at);
        fill_rounded_rect_grad(cb_r.x, cb_r.y, cb_r.w, cb_r.h, 7.0f, bg_top, bg_bot);
        stroke_rounded_rect(cb_r.x, cb_r.y, cb_r.w, cb_r.h, 7.0f, bd, cue_on ? 1.35f : 1.0f);
        fill_circle(cb_r.x + 11.5f, cb_r.y + cb_r.h * 0.5f, 3.4f,
                    cue_on ? COL_CYAN : Color4{0.34f, 0.38f, 0.46f, 1.0f}, 12);
        draw_text("Cue Ball", cb_r.x + 20.0f, cb_r.y + (cb_r.h - 14.0f) * 0.5f - 0.5f,
                  cue_on ? COL_TEXT : lerp_col(COL_TEXT_DIM, COL_TEXT_SUB, ht), true, true);
        if (hov && mouse_just_pressed_) {
            const bool next_cb = !cue_on;
            vg.show_lyric_bounce = next_cb;
            if (audio_) audio_->set_show_lyric_bounce(next_cb, false);
            sg_prefs_dirty_save_ = true;
            sg_chart_dirty_ = true;
            set_status(next_cb
                ? "Cue Ball ON — bouncing conductor ball & syllable highlight active."
                : "Cue Ball OFF — clean static lyrics for distraction-free reading.");
        }
        register_tooltip("sg_cueball", cb_r, "Cue Ball Toggle",
                         "Turns the bouncing lyric timing ball & word highlight ON/OFF for distraction-free reading.");
        r2x += cb_r.w + 5.0f;
    }

    // 2g3. Piano-Roll Grid Snap Select (Off | 1/4 | 1/8 | 1/16) — zero arrow cyclers!
    {
        static const float SNAP_VALS[4] = {0.0f, 1.0f, 0.5f, 0.25f};
        static const char* SNAP_SHORT[4] = {"Snap: Off", "Snap: 1/4", "Snap: 1/8", "Snap: 1/16"};
        static const std::vector<SelectOption> SNAP_OPTS = {
            {"Off",  "Free micro-timing"},
            {"1/4",  "Quarter beat"},
            {"1/8",  "Eighth note"},
            {"1/16", "Sixteenth note"}
        };
        int sn_cur = 2;
        if (vg.piano_roll_snap_beats <= 0.01f) sn_cur = 0;
        else if (vg.piano_roll_snap_beats >= 0.75f) sn_cur = 1;
        else if (vg.piano_roll_snap_beats >= 0.35f) sn_cur = 2;
        else sn_cur = 3;
        RectF sn_r{r2x, r2y, 74.0f, row_h};
        draw_select("sel_sg_snap", sn_r,
                    SNAP_SHORT[sn_cur], SNAP_OPTS, sn_cur,
                    [this](int idx) {
                        int si = std::clamp(idx, 0, 3);
                        session_->vocal_guide.piano_roll_snap_beats = SNAP_VALS[si];
                        sg_chart_dirty_ = true;
                        set_status(std::string("Piano-Roll grid snap -> ") + SNAP_OPTS[si].label +
                                   " (hold Alt while dragging for free micro-timing).");
                    }, COL_CYAN, 200.0f);
        register_tooltip("sg_snap", sn_r, "Piano-Roll Grid Snap",
                         "Sets note start & edge resize grid snap. Hold Alt while dragging for free micro-timing.", "Alt+Drag");
        r2x += 79.0f;
    }

    // 2h. Clean "Setup v" Apple Select Dropdown (Audio Output, Capture Arm, Count-In, Latency Calib + Take Actions!)
    {
        bool armed = audio_ && audio_->capture_armed();
        bool rec_now = audio_ && audio_->is_recording_take();
        bool ci_now = audio_ && audio_->is_counting_in();
        CalibrationState cstate = audio_ ? audio_->calibration_state() : CalibrationState::Idle;
        std::string cal_sub = "3-click test";
        if (cstate == CalibrationState::Running) {
            cal_sub = "Running...";
        } else if (audio_ && audio_->input_latency_samples() > 0) {
            char cb[24];
            std::snprintf(cb, sizeof(cb), "%.1f ms", audio_->last_calibration_ms());
            cal_sub = cb;
        }
        std::string act_dev = audio_ ? audio_->active_playback_device() : "Default";
        // Note: cached_output_devices_ is refreshed BEFORE acquiring *sess_mutex_ in render_frame() (deadlock-free!)

        enum class SetupKind { Capture, CountIn, Calib, Replay, Star, Trash, Output };
        struct SetupEntry { SetupKind kind; std::string param; };
        std::vector<SelectOption> setup_opts;
        std::vector<SetupEntry> setup_entries;

        setup_opts.push_back({rec_now ? "Capture: Recording Live" : (armed ? "Capture: Armed" : "Capture: Off"),
                              armed ? "Click to disarm" : "Arm mic"});
        setup_entries.push_back({SetupKind::Capture, ""});

        setup_opts.push_back({ci_now ? "Count-In: Counting..." : "Count-In (4 Beats)", "Standalone"});
        setup_entries.push_back({SetupKind::CountIn, ""});

        setup_opts.push_back({"Mic Latency Calibration", cal_sub});
        setup_entries.push_back({SetupKind::Calib, ""});

        const bool has_take = (latest_take_idx >= 0 && latest_take_idx < static_cast<int>(session_->takes.size()));
        if (has_take) {
            const auto& ltk = session_->takes[static_cast<size_t>(latest_take_idx)];
            bool replaying = audio_ && audio_->is_replaying_take();
            setup_opts.push_back({replaying ? "Stop Take Replay" : "Replay Latest Take", "[R]"});
            setup_entries.push_back({SetupKind::Replay, ""});

            setup_opts.push_back({ltk.starred ? "Unstar Latest Take" : "Star Latest Take",
                                  ltk.starred ? "Starred" : "+0.08 comp"});
            setup_entries.push_back({SetupKind::Star, ""});

            setup_opts.push_back({ltk.trashed ? "Restore Latest Take" : "Trash Latest Take",
                                  ltk.trashed ? "Excluded" : "Exclude"});
            setup_entries.push_back({SetupKind::Trash, ""});
        }

        int active_out_idx = -1;
        auto push_output_entry = [&](const std::string& raw_name, const std::string& display_name, const std::string& fallback_sub) {
            bool is_cur = (act_dev == raw_name) || (raw_name == "Default" && act_dev == "Default");
            if (is_cur) active_out_idx = static_cast<int>(setup_opts.size());
            setup_opts.push_back({"Output: " + display_name, is_cur ? "Active" : fallback_sub});
            setup_entries.push_back({SetupKind::Output, raw_name});
        };
        push_output_entry("Default", "Default", "System");
        for (const auto& d : cached_output_devices_) {
            if (d == "Default") continue;
            std::string short_d = d;
            if (short_d.find("UMC404HD") != std::string::npos || short_d.find("U192k") != std::string::npos) {
                short_d = "UMC404HD";
            } else if (short_d.size() > 20) {
                short_d = short_d.substr(0, 19) + "..";
            }
            push_output_entry(d, short_d, "Audio");
        }

        RectF setup_r{r2x, r2y, 74.0f, row_h};
        draw_select("sel_sg_setup", setup_r, rec_now ? "Rec" : "Setup",
                    setup_opts, active_out_idx,
                    [this, setup_entries, latest_take_idx](int idx) {
                        if (idx < 0 || idx >= static_cast<int>(setup_entries.size())) return;
                        const auto& e = setup_entries[static_cast<size_t>(idx)];
                        switch (e.kind) {
                            case SetupKind::Capture:
                                if (audio_) {
                                    bool next_a = !audio_->capture_armed();
                                    audio_->set_capture_armed(next_a);
                                    set_status(next_a ? "Take Capture armed." : "Take Capture disarmed.");
                                }
                                break;
                            case SetupKind::CountIn:
                                if (audio_) {
                                    audio_->trigger_standalone_count_in(4);
                                    set_status("4-beat count-in started — breathe and come in on beat 1!");
                                }
                                break;
                            case SetupKind::Calib:
                                if (audio_) {
                                    audio_->start_latency_calibration();
                                    set_status("Running 3-click hardware ADC loopback latency calibration...");
                                }
                                break;
                            case SetupKind::Replay:
                                if (latest_take_idx >= 0) {
                                    bool rep = audio_ && audio_->is_replaying_take();
                                    pending_take_idx_ = latest_take_idx;
                                    pending_action_ = rep ? "stop_replay" : "replay_take";
                                }
                                break;
                            case SetupKind::Star:
                                if (latest_take_idx >= 0 && latest_take_idx < static_cast<int>(session_->takes.size())) {
                                    auto& tk = session_->takes[static_cast<size_t>(latest_take_idx)];
                                    tk.starred = !tk.starred;
                                    if (tk.starred) tk.trashed = false;
                                    sg_chart_dirty_ = true;
                                    set_status(tk.name + (tk.starred ? " starred (+0.08 Auto-Comp boost)." : " unstarred."));
                                }
                                break;
                            case SetupKind::Trash:
                                if (latest_take_idx >= 0 && latest_take_idx < static_cast<int>(session_->takes.size())) {
                                    auto& tk = session_->takes[static_cast<size_t>(latest_take_idx)];
                                    tk.trashed = !tk.trashed;
                                    if (tk.trashed) tk.starred = false;
                                    sg_chart_dirty_ = true;
                                    set_status(tk.name + (tk.trashed ? " trashed (excluded from Auto-Comp)." : " restored."));
                                }
                                break;
                            case SetupKind::Output:
                                pending_output_device_ = e.param;
                                pending_action_ = "select_output_device";
                                break;
                        }
                    }, (armed || rec_now) ? COL_ROSE : COL_CYAN, 290.0f);
        if (armed || rec_now) {
            float pulse = snap_animations_ ? 1.0f : (0.55f + 0.45f * std::sin(static_cast<float>(SDL_GetTicks()) * 0.008f));
            fill_circle(setup_r.x + setup_r.w - 23.0f, setup_r.y + setup_r.h * 0.5f, 3.2f,
                        {COL_ROSE.r, COL_ROSE.g, COL_ROSE.b, pulse}, 10);
        }
        r2x += setup_r.w + 8.0f;
    }

    // 2i. Optional compact Live Audit Fit pill (only if latest take has a valid audit and room permits)
    if (latest_take_idx >= 0 && latest_take_idx < static_cast<int>(session_->takes.size())) {
        const auto& ltk = session_->takes[static_cast<size_t>(latest_take_idx)];
        if (ltk.vocal_audit.valid && r2x + 110.0f <= max_left_x) {
            float avail_w = max_left_x - r2x;
            char abuf_full[96];
            std::snprintf(abuf_full, sizeof(abuf_full), "DIC %.0f · VOW %.0f · %s",
                          ltk.vocal_audit.diction_score, ltk.vocal_audit.vowel_score,
                          short_rack_label(ltk.vocal_audit.best_fx_rack).c_str());
            std::string pill_txt = abuf_full;
            if (measure_text_w(pill_txt, true, true) + 18.0f > avail_w) {
                char abuf_short[48];
                std::snprintf(abuf_short, sizeof(abuf_short), "DIC %.0f · VOW %.0f",
                              ltk.vocal_audit.diction_score, ltk.vocal_audit.vowel_score);
                pill_txt = abuf_short;
            }
            float pill_w = std::min(avail_w, std::ceil(measure_text_w(pill_txt, true, true) + 18.0f));
            Color4 pc = (ltk.vocal_audit.diction_score >= 75.0f && ltk.vocal_audit.vowel_score >= 75.0f)
                ? COL_EMERALD : ((ltk.vocal_audit.diction_score < 60.0f || ltk.vocal_audit.vowel_score < 60.0f) ? COL_ROSE : COL_AMBER);
            fill_rounded_rect(r2x, r2y, pill_w, row_h, 7.0f, {pc.r * 0.14f, pc.g * 0.14f, pc.b * 0.14f, 0.92f});
            stroke_rounded_rect(r2x, r2y, pill_w, row_h, 7.0f, {pc.r, pc.g, pc.b, 0.72f}, 1.0f);
            draw_text(pill_txt, r2x + 9.0f, r2y + 7.0f, pc, true, true);
        }
    }

    // Top-Right Compact AKG P120 Studio Coach Card (clean 2-line word-wrapped cue, ZERO truncation!)
    // Immediate Early Phrase Promotion: promotes Phrase i+1 into main line the instant Phrase i ends!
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

    const MicCoaching& mc = (cur_phrase && !cur_phrase->mic_coaching.distance_in.empty())
        ? cur_phrase->mic_coaching
        : vg.default_mic_coaching;
    HeadroomSnapshot hr = audio_ ? audio_->pitch_tracker().headroom() : HeadroomSnapshot{};
    float hold_db = audio_ ? audio_->peak_hold_dbfs() : hr.hold_peak_dbfs;
    Color4 hr_col = (hr.state == HeadroomState::Clip) ? COL_ROSE
                  : (hr.state == HeadroomState::Hot)  ? COL_AMBER
                  : (hr.state == HeadroomState::Optimal) ? COL_EMERALD : COL_TEXT_DIM;

    RectF coach_box{dock.x + dock.w - coach_w - 10.0f, dock.y + 6.0f, coach_w, dock.h - 12.0f};
    fill_rounded_rect_grad(coach_box.x, coach_box.y, coach_box.w, coach_box.h, 8.0f, COL_SURFACE, lift_col(COL_SURFACE, -0.015f));
    stroke_rounded_rect(coach_box.x, coach_box.y, coach_box.w, coach_box.h, 8.0f,
                        hr.state == HeadroomState::Clip ? COL_ROSE : COL_BORDER, hr.state == HeadroomState::Clip ? 1.8f : 1.0f);

    // Compact angle string so AKG P120 header never clips awkwardly
    std::string angle_short = mc.angle_deg;
    if (auto p = angle_short.find(" deg off-axis"); p != std::string::npos) {
        angle_short.replace(p, 13, "° off");
    } else if (auto p2 = angle_short.find(" off-axis"); p2 != std::string::npos) {
        angle_short.replace(p2, 9, " off");
    }
    std::string mc_hdr = "AKG P120 · " + mc.distance_in + (angle_short.empty() ? "" : (" · " + angle_short));
    float hdr_max_w = coach_box.w - 106.0f;
    if (measure_text_w(mc_hdr, true, true) > hdr_max_w) {
        mc_hdr = "AKG P120 · " + mc.distance_in;
    }
    draw_text(truncate_to_width(mc_hdr, hdr_max_w, true, true), coach_box.x + 10.0f, coach_box.y + 5.0f, COL_TEXT, true, true);

    // P120 switch badges (HPF, -20dB)
    float sw_x = coach_box.x + coach_box.w - 98.0f;
    fill_rounded_rect(sw_x, coach_box.y + 4.0f, 40.0f, 16.0f, 4.5f,
                      mc.hpf_300hz_on ? Color4{0.04f, 0.30f, 0.38f, 1.0f} : Color4{0.11f, 0.13f, 0.18f, 1.0f});
    stroke_rounded_rect(sw_x, coach_box.y + 4.0f, 40.0f, 16.0f, 4.5f,
                        mc.hpf_300hz_on ? COL_CYAN : COL_BORDER, 1.0f);
    draw_text("HPF", sw_x + 8.0f, coach_box.y + 5.0f, mc.hpf_300hz_on ? COL_CYAN : COL_TEXT_DIM, true, true);
    fill_rounded_rect(sw_x + 44.0f, coach_box.y + 4.0f, 46.0f, 16.0f, 4.5f,
                      mc.pad_20db_on ? Color4{0.38f, 0.14f, 0.20f, 1.0f} : Color4{0.11f, 0.13f, 0.18f, 1.0f});
    stroke_rounded_rect(sw_x + 44.0f, coach_box.y + 4.0f, 46.0f, 16.0f, 4.5f,
                        mc.pad_20db_on ? COL_ROSE : COL_BORDER, 1.0f);
    draw_text("-20dB", sw_x + 49.0f, coach_box.y + 5.0f, mc.pad_20db_on ? COL_ROSE : COL_TEXT_DIM, true, true);

    // Smooth-Decay Click-to-Reset Peak-Hold Traffic-Light Bar (-48 .. 0 dBFS)
    float bar_x = coach_box.x + 10.0f;
    float bar_y = coach_box.y + 24.0f;
    float bar_w = coach_box.w - 94.0f;
    RectF peak_hit{bar_x - 2.0f, bar_y - 2.0f, coach_box.w - 14.0f, 15.0f};
    bool peak_hov = !is_select_open() && peak_hit.contains(mouse_x_, mouse_y_);
    if (peak_hov && mouse_just_pressed_ && audio_) {
        audio_->reset_peak_hold();
        hold_db = audio_->peak_hold_dbfs();
        headroom_smooth_frac_ = 0.0f;
        set_status("Reset AKG P120 peak-hold & clip meter.");
    }
    fill_rounded_rect(bar_x, bar_y, bar_w, 9.0f, 4.5f, {0.06f, 0.07f, 0.10f, 1.0f});
    if (peak_hov) stroke_rounded_rect(bar_x, bar_y, bar_w, 9.0f, 4.5f, COL_CYAN, 1.0f);
    float opt_x0 = bar_x + bar_w * ((48.0f - 18.0f) / 48.0f);
    float opt_x1 = bar_x + bar_w * ((48.0f - 6.0f) / 48.0f);
    fill_rect(opt_x0, bar_y + 1.0f, opt_x1 - opt_x0, 7.0f, {0.14f, 0.89f, 0.64f, 0.18f});
    float fill_frac = std::clamp((hold_db + 48.0f) / 48.0f, 0.0f, 1.0f);
    if (snap_animations_ || fill_frac >= headroom_smooth_frac_) {
        headroom_smooth_frac_ = fill_frac;
    } else {
        headroom_smooth_frac_ += (fill_frac - headroom_smooth_frac_) * (1.0f - std::exp(-12.0f * anim_dt_));
        if (std::fabs(headroom_smooth_frac_ - fill_frac) > 0.002f) any_anim_active_ = true;
    }
    if (bar_w * headroom_smooth_frac_ > 2.0f) {
        fill_rounded_rect(bar_x, bar_y + 1.0f, bar_w * headroom_smooth_frac_, 7.0f, 3.5f, hr_col);
    }

    char db_buf[32];
    if (hr.state == HeadroomState::Clip) std::snprintf(db_buf, sizeof(db_buf), "CLIP %.1f", hold_db);
    else if (hold_db <= -90.0f) std::snprintf(db_buf, sizeof(db_buf), "-- dBFS");
    else std::snprintf(db_buf, sizeof(db_buf), "%.1f dB", hold_db);
    draw_text(db_buf, bar_x + bar_w + 8.0f, bar_y - 3.0f, hr_col, true, true);

    // Clean 2-Line Word-Wrapped Studio Coaching Cue (ZERO mid-word truncation!)
    {
        const float cue_max_w = coach_box.w - 20.0f;
        const std::string& cue_src = peak_hov ? std::string("Click headroom meter to reset clip & peak hold.") : mc.technique_cue;
        std::string line1, line2;
        std::istringstream iss(cue_src);
        std::string word;
        bool on_line2 = false;
        while (iss >> word) {
            if (!on_line2) {
                std::string cand = line1.empty() ? word : (line1 + " " + word);
                if (line1.empty() || measure_text_w(cand, true, false) <= cue_max_w) {
                    line1 = std::move(cand);
                } else {
                    on_line2 = true;
                    line2 = word;
                }
            } else {
                std::string cand = line2.empty() ? word : (line2 + " " + word);
                if (measure_text_w(cand, true, false) <= cue_max_w) {
                    line2 = std::move(cand);
                } else {
                    break; // Keep clean whole words on line 2 with zero broken fragments!
                }
            }
        }
        Color4 cue_col = peak_hov ? COL_CYAN : COL_TEXT_SUB;
        draw_text(line1, coach_box.x + 10.0f, coach_box.y + 37.0f, cue_col, true, false);
        if (!line2.empty()) {
            draw_text(line2, coach_box.x + 10.0f, coach_box.y + 52.0f, cue_col, true, false);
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
                const char* hint_r = "SPACE · BITWIG PLAY/PAUSE";
                float hw = measure_text_w(hint_r, true, true);
                draw_text(hint_r, card.x + card.w - hw - 16.0f, card.y + 10.5f, COL_SLATE, true, true);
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
            draw_line(card.x + 14.0f, card.y + 77.0f, card.x + card.w - 14.0f, card.y + 77.0f,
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
                        next_str = truncate_to_width(next_str, max_nw, false, false);
                        nw = measure_text_w_font(nf, "CN18:", next_str);
                    }
                    float row_tot = nb_w + 12.0f + nw;
                    float nx0 = card.x + std::max(16.0f, (card.w - row_tot) * 0.5f);
                    fill_rounded_rect(nx0, card.y + 86.0f, nb_w, 20.0f, 5.0f, {0.11f, 0.14f, 0.20f, 0.95f});
                    stroke_rounded_rect(nx0, card.y + 86.0f, nb_w, 20.0f, 5.0f, {0.26f, 0.32f, 0.44f, 0.75f}, 1.0f);
                    draw_text(nb, nx0 + 7.0f, card.y + 88.5f, COL_TEXT_SUB, true, true);
                    draw_text_font(nf, "CN18:", next_str, nx0 + nb_w + 12.0f, card.y + 83.5f,
                                   {0.78f, 0.84f, 0.92f, 0.96f});
                }
            } else {
                const char* end_lbl = "END OF CHART · HOLD FINAL NOTE CLEANLY";
                float ew = measure_text_w(end_lbl, true, true);
                draw_text(end_lbl, card.x + (card.w - ew) * 0.5f, card.y + 88.0f, COL_TEXT_DIM, true, true);
            }
        } else {
            const char* hint = "Push a Vocal Guide chart via NOVA — then hit SPACE to play Bitwig & sing!";
            TTF_Font* nf = font_choir_next_ ? font_choir_next_ : font_reg_;
            float hw = measure_text_w_font(nf, "CN18:", hint);
            draw_text_font(nf, "CN18:", hint, card.x + (card.w - hw) * 0.5f, card.y + 44.0f, COL_TEXT_DIM);
        }
    }

    // -----------------------------------------------------------------------
    // 2. 120 Hz Wide-Phrase Pitch Highway (4-Bar Default, Playhead @ 20% Left)
    // -----------------------------------------------------------------------
    const float axis_w = 56.0f;
    RectF axis_r{highway.x, highway.y, axis_w, highway.h};
    RectF grid{highway.x + axis_w, highway.y, highway.w - axis_w, highway.h};
    sg_highway_rect_ = grid;

    const double win_beats = static_cast<double>(std::clamp(sg_zoom_bars_, 1.5f, 12.0f)) * 4.0;
    const double beat_left = now_beat - win_beats * 0.20; // Playhead anchored at 20% left -> 3.2+ full bars ahead!
    const double beat_right = beat_left + win_beats;
    auto beat_to_x = [&](double b) -> float {
        return grid.x + static_cast<float>((b - beat_left) / win_beats) * grid.w;
    };
    const float playhead_x = beat_to_x(now_beat);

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
    if (sg_drag_mode_ == 0) {
        sing_min_midi_ += (target_lo - sing_min_midi_) * 0.08f;
        sing_max_midi_ += (target_hi - sing_max_midi_) * 0.08f;
    }
    auto sg_midi_to_y = [&](float m) -> float {
        float u = (m - sing_min_midi_) / std::max(1.0f, sing_max_midi_ - sing_min_midi_);
        return grid.y + grid.h * (1.0f - u);
    };
    auto sg_y_to_midi = [&](float y) -> float {
        float u = 1.0f - (y - grid.y) / std::max(1.0f, grid.h);
        return sing_min_midi_ + u * (sing_max_midi_ - sing_min_midi_);
    };
    auto x_to_beat = [&](float x) -> double {
        return beat_left + (static_cast<double>(x - grid.x) / std::max(1.0, static_cast<double>(grid.w))) * win_beats;
    };

    push_clip(highway.x, highway.y, highway.w, highway.h);

    // Shaded scale rows & left pitch labels
    int m_lo = static_cast<int>(std::floor(sing_min_midi_));
    int m_hi = static_cast<int>(std::ceil(sing_max_midi_));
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

    // Vertical beat & bar gridlines
    int first_b = static_cast<int>(std::floor(beat_left));
    int last_b = static_cast<int>(std::ceil(beat_right));
    for (int b = first_b; b <= last_b; ++b) {
        float bx = beat_to_x(static_cast<double>(b));
        bool is_bar = ((b % 4) == 0);
        draw_line(bx, grid.y, bx, grid.y + grid.h,
                  is_bar ? Color4{0.26f, 0.32f, 0.44f, 0.85f} : Color4{0.14f, 0.17f, 0.23f, 0.48f},
                  is_bar ? 1.4f : 1.0f);
        if (is_bar && b >= 0) {
            int bar_num = (b / 4) + 1;
            char bb[16];
            std::snprintf(bb, sizeof(bb), "Bar %d", bar_num);
            draw_text(bb, bx + 5.0f, grid.y + 4.0f, COL_TEXT_SUB, true, true);
            // Compact chord strip chip right next to Bar label when chords_by_bar present
            for (const auto& cb : session_->chords_by_bar) {
                if (cb.first == bar_num && !cb.second.empty()) {
                    float cw = measure_text_w(cb.second, true, true) + 10.0f;
                    float cx = bx + 48.0f;
                    if (cx + cw < grid.x + grid.w - 210.0f) {
                        fill_rounded_rect(cx, grid.y + 3.0f, cw, 16.0f, 4.0f, {0.10f, 0.14f, 0.22f, 0.88f});
                        stroke_rounded_rect(cx, grid.y + 3.0f, cw, 16.0f, 4.0f, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.42f}, 1.0f);
                        draw_text(cb.second, cx + 5.0f, grid.y + 4.0f, COL_CYAN, true, true);
                    }
                    break;
                }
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

    // Collect active Redo/Fix Audit Overlays
    std::vector<PhraseAuditOverlay> ovs = vg.active_redo_overlays;
    if (ovs.empty()) {
        for (int ti = static_cast<int>(session_->takes.size()) - 1; ti >= 0; --ti) {
            const auto& tk = session_->takes[static_cast<size_t>(ti)];
            if (tk.layer_id == vg.active_layer_id && !tk.phrase_audits.empty()) {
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
        const float px_per_st = grid.h / std::max(1.0f, sing_max_midi_ - sing_min_midi_);
        const float px_per_beat = grid.w / static_cast<float>(std::max(0.25, win_beats));
        const float floor_m = static_cast<float>(session_->vocal_profile.floor_midi);
        const float hard_cap = static_cast<float>(session_->vocal_profile.hard_ceiling_midi);
        const double eff_snap = alt_held_ ? 0.0 : static_cast<double>(vg.piano_roll_snap_beats);
        const float cap_h = is_cloud ? 26.0f : (is_whisper ? 15.0f : 22.0f);

        // Pass 0: Apply ongoing 60fps piano-roll drag cleanly from sg_drag_base_guide_ (zero cumulative drift!)
        if (sg_drag_mode_ >= 1 && sg_drag_mode_ <= 3 && mouse_down_) {
            if (const VocalLayer* base_l = sg_drag_base_guide_.active_layer()) {
                *active_layer = *base_l;
                if (sg_drag_mode_ == 1) {
                    float dx_px = mouse_x_ - sg_drag_start_x_;
                    float dy_px = sg_drag_start_y_ - mouse_y_;
                    if (shift_held_) {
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
                    desired_cursor_kind_ = 2;
                } else if (sg_drag_mode_ == 2) {
                    double target_start = sg_drag_orig_beat_ +
                        static_cast<double>(mouse_x_ - sg_drag_start_x_) / std::max(1.0, static_cast<double>(px_per_beat));
                    GuideNoteRef updated = sg_drag_anchor_;
                    bool resized = guide_resize_note_left(*active_layer, sg_drag_anchor_, target_start, eff_snap, 0.125, &updated);
                    sg_drag_anchor_ = updated;
                    sg_selected_notes_ = {updated};
                    if (resized) sg_drag_changed_ = true;
                    desired_cursor_kind_ = 1;
                } else if (sg_drag_mode_ == 3) {
                    double target_end = (sg_drag_orig_beat_ + sg_drag_orig_dur_) +
                        static_cast<double>(mouse_x_ - sg_drag_start_x_) / std::max(1.0, static_cast<double>(px_per_beat));
                    if (guide_resize_note_right(*active_layer, sg_drag_anchor_, target_end, eff_snap, 0.125)) {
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
        const bool can_interact_grid = !is_select_open() && !sg_ctx_menu_open_ && grid.contains(mouse_x_, mouse_y_);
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
                    sg_edit_phrase_idx_ = added.phrase_idx;
                    sg_edit_syl_idx_ = added.syl_idx;
                    sg_edit_buf_ = "la";
                    const auto& nsy = active_layer->phrases[static_cast<size_t>(added.phrase_idx)]
                                          .syllables[static_cast<size_t>(added.syl_idx)];
                    float nx0 = beat_to_x(nsy.p_center_beat);
                    float ncy = sg_midi_to_y(nsy.midi_pitch);
                    sg_edit_rect_ = {nx0, ncy - cap_h * 0.5f - 2.0f, 114.0f, cap_h + 4.0f};
                    if (window_) SDL_StartTextInput(window_);
                    clicked_edit_box = true;
                    sg_chart_dirty_ = true;
                    set_status("Inserted new note — type lyric & press Enter (Tab for next note, Ctrl+Z to undo).");
                }
            } else if (mouse_just_pressed_ && !sg_edit_lyric_active_) {
                // Begin marquee box selection on empty grid
                sg_show_demo_tooltip_ = false;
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
                    active_target_vib = sy.vibrato_target;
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

                    if (sy.vibrato_target && cap_w > 22.0f) {
                        glLineWidth(1.5f);
                        glColor4f(COL_TEXT.r, COL_TEXT.g, COL_TEXT.b, 0.55f);
                        glBegin(GL_LINE_STRIP);
                        int steps = std::min(40, static_cast<int>(cap_w / 3.5f));
                        for (int k = 0; k <= steps; ++k) {
                            float u = static_cast<float>(k) / static_cast<float>(std::max(1, steps));
                            glVertex2f(x0 + 5.0f + u * (cap_w - 10.0f), cy + std::sin(u * 18.0f) * 3.5f);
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
        if (!below_label_inputs.empty()) {
            auto placements = layout_sheet_music_lyric_labels(
                below_label_inputs, grid.x, grid.x + grid.w, grid.y, grid.y + grid.h,
                18.0f, 4.5f, 3.0f);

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

        // Render Live Floating Edit Tooltip cleanly on top of notes & lyric pills
        if (tooltip.active) {
            float tw = measure_text_w(tooltip.text, true, true) + 16.0f;
            float tx = std::clamp(tooltip.x, grid.x + 6.0f, std::max(grid.x + 6.0f, grid.x + grid.w - tw - 6.0f));
            float ty = std::clamp(tooltip.y, grid.y + 24.0f, grid.y + grid.h - 28.0f);
            draw_shadow_rect(tx, ty, tw, 22.0f, 6.0f, 6.0f, 0.40f);
            fill_rounded_rect(tx, ty, tw, 22.0f, 6.0f, {0.06f, 0.085f, 0.13f, 0.97f});
            stroke_rounded_rect(tx, ty, tw, 22.0f, 6.0f, tooltip.col, 1.35f);
            draw_text(tooltip.text, tx + 8.0f, ty + 4.0f, tooltip.col, true, true);
        }
    }
    if (sg_edit_lyric_active_ && mouse_just_pressed_ && !clicked_edit_box) {
        commit_sg_lyric_edit_locked(false);
    }

    // Vertical Glowing Playhead at 25% X
    draw_line(playhead_x, grid.y, playhead_x, grid.y + grid.h, {COL_CYAN.r, COL_CYAN.g, COL_CYAN.b, 0.92f}, 2.2f);
    fill_rect(playhead_x - 4.0f, grid.y, 8.0f, 6.0f, COL_CYAN);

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

    pop_clip(); // End Pitch Highway clip (redundant bottom karaoke strip removed!)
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
    if (draw_button("auto_comp_guide_btn", {comp_lane.x + 124.0f, comp_lane.y + 10.0f, 142.0f, 24.0f}, "Auto-Comp (Guide)", true, COL_EMERALD, true)) {
        pending_action_ = "auto_comp_guide";
    }
    if (draw_button("auto_comp_btn", {comp_lane.x + 272.0f, comp_lane.y + 10.0f, 96.0f, 24.0f}, "Auto by Bar", false, COL_CYAN, true)) {
        pending_action_ = "auto_comp";
    }
    if (draw_button("solo_comp_btn", {comp_lane.x + 374.0f, comp_lane.y + 10.0f, 94.0f, 24.0f},
                    session_->comp_solo ? "Comp: Solo" : "Comp: Mix", session_->comp_solo, COL_AMBER, true)) {
        session_->comp_solo = !session_->comp_solo;
    }

    // Styled Comp Layer Select Dropdown (replaces cramped layer pills!)
    {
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
        draw_select("sel_comp_layer", {comp_lane.x + 476.0f, comp_lane.y + 10.0f, 148.0f, 24.0f},
                    "Layer: " + layers[cl_cur], cl_opts, cl_cur,
                    [this, layers](int idx) {
                        if (idx >= 0 && idx < static_cast<int>(layers.size())) {
                            active_comp_layer_ = layers[idx];
                            for (const auto& lc : session_->comp_by_layer) {
                                if (lc.layer_id == active_comp_layer_ && !lc.slices.empty()) {
                                    session_->comp_slices = lc.slices;
                                    session_->master_comp_audio = lc.rendered_audio;
                                    session_->comp_enabled = lc.comp_enabled;
                                    break;
                                }
                            }
                            set_status("Comping layer: " + active_comp_layer_);
                        }
                    }, COL_VIOLET, 186.0f);
    }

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
            if (in_takes && !over_header && !tk.trashed && cell.contains(mouse_x_, mouse_y_) && mouse_down_ && !is_winner) {
                set_comp_slice_take(*session_, si, ti);
                set_status("Swiped Bar Slice #" + std::to_string(si + 1) + " -> " + tk.name + " into Master Comp.");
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

        std::string lbl = "T" + std::to_string(ti + 1) + " · " + truncate_to_width(tk.name, 130.0f, true, true);
        if (tk.trashed) lbl += " [TRASH]";
        else if (tk.guide_score.scored_syllables > 0) {
            char scb[32];
            std::snprintf(scb, sizeof(scb), " · %.0f%%", tk.guide_score.pitch_pct);
            lbl += scb;
        }
        float hx = lane.x + 8.0f;
        fill_rounded_rect(hx, lane.y + 6.0f, 198.0f, 19.0f, 4.0f, {0.06f, 0.075f, 0.105f, 0.90f});
        draw_text(truncate_to_width(lbl, 186.0f, true, true), hx + 6.0f, lane.y + 8.0f,
                  tk.trashed ? COL_TEXT_DIM : Color4{tk.color_r, tk.color_g, tk.color_b, 1.0f}, true, true);
        hx += 202.0f;

        // Per-take Vector Star & Trash toggles right on SwipeComp take headers (zero tofu boxes!)
        if (draw_icon_button("comp_star_" + std::to_string(ti), {hx, lane.y + 5.0f, 26.0f, 21.0f}, 0,
                             tk.starred, COL_AMBER, in_takes)) {
            tk.starred = !tk.starred;
            if (tk.starred) tk.trashed = false;
            sg_chart_dirty_ = true;
            set_status(tk.name + (tk.starred ? " starred (+0.08 priority in Auto-Comp)." : " unstarred."));
        }
        hx += 30.0f;
        if (draw_icon_button("comp_trash_" + std::to_string(ti), {hx, lane.y + 5.0f, 26.0f, 21.0f}, 1,
                             tk.trashed, COL_ROSE, in_takes)) {
            tk.trashed = !tk.trashed;
            if (tk.trashed) tk.starred = false;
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

void WorkbenchUI::render_bottom_bar() {
    float by = static_cast<float>(win_h_) - BOTTOM_BAR_H;
    fill_rounded_rect_grad(0, by, static_cast<float>(win_w_), BOTTOM_BAR_H, 0.0f, COL_PANEL, {0.068f, 0.076f, 0.098f, 1.0f});
    draw_line(0, by + 0.5f, static_cast<float>(win_w_), by + 0.5f, COL_BORDER);

    float rx = static_cast<float>(win_w_) - 342.0f;
    std::string fit_status = truncate_to_width(get_status(), std::max(80.0f, rx - 24.0f), true, false);
    draw_text(fit_status, 14, by + 8.5f, COL_TEXT_SUB, true, false);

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

    // Pick up any file selected asynchronously from the native + BED file dialog
    {
        std::string chosen_bed;
        {
            std::lock_guard<std::mutex> dlk(dialog_mutex_);
            if (!pending_backing_file_.empty()) {
                chosen_bed = std::move(pending_backing_file_);
                pending_backing_file_.clear();
            }
        }
        if (!chosen_bed.empty()) {
            load_backing_file(chosen_bed);
        }
    }

    // Handle canvas middle-mouse pan
    if (panning_canvas_) {
        float canvas_w = std::max(1.0f, static_cast<float>(win_w_) - SIDEBAR_W);
        double span = pan_orig_end_ - pan_orig_start_;
        double delta = -static_cast<double>(mouse_x_ - pan_start_x_) / canvas_w * span;
        double total = static_cast<double>(total_timeline_samples());
        view_start_samp_ = std::clamp(pan_orig_start_ + delta, 0.0, std::max(0.0, total - span));
        view_end_samp_ = view_start_samp_ + span;
    }

    // Refresh playback device list strictly BEFORE acquiring *sess_mutex_ (zero SDL/PipeWire lock inversion!)
    if (open_select_id_ == "sel_sg_setup" && (cached_output_devices_.empty() || select_just_toggled_) && audio_) {
        cached_output_devices_ = audio_->list_playback_devices();
    }
    desired_cursor_kind_ = 0;
    has_frame_tooltip_ = false;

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
            float ruler_x = SIDEBAR_W;
            if (session_->view_mode == ViewMode::PitchBlobs) {
                // Corner cap above Piano Keyboard so Ruler aligns pixel-perfectly with the Pitch Grid!
                fill_rect(SIDEBAR_W, TOP_BAR_H, PIANO_W, RULER_H, {0.075f, 0.088f, 0.115f, 1.0f});
                draw_line(SIDEBAR_W, TOP_BAR_H + RULER_H, SIDEBAR_W + PIANO_W, TOP_BAR_H + RULER_H, COL_BORDER);
                draw_line(SIDEBAR_W + PIANO_W - 1.0f, TOP_BAR_H, SIDEBAR_W + PIANO_W - 1.0f, TOP_BAR_H + RULER_H, COL_BORDER);
                draw_text("PITCH", SIDEBAR_W + 9.0f, TOP_BAR_H + 10.0f, COL_TEXT_DIM, true, true);
                ruler_x += PIANO_W;
            }
            RectF ruler{ruler_x, TOP_BAR_H, static_cast<float>(win_w_) - ruler_x, RULER_H};
            RectF canvas{SIDEBAR_W, TOP_BAR_H + RULER_H, static_cast<float>(win_w_) - SIDEBAR_W,
                         static_cast<float>(win_h_) - TOP_BAR_H - RULER_H - BOTTOM_BAR_H};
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
    update_cursor_kind(desired_cursor_kind_);
    SDL_GL_SwapWindow(window_);

    // Execute deferred heavy/OS/locking actions strictly OUTSIDE *sess_mutex_ & GL draw!
    if (!pending_action_.empty()) {
        std::string act = pending_action_;
        pending_action_.clear();
        if (act == "open_backing_dialog") {
            std::string proj_dir;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                proj_dir = session_->project_dir;
            }
            const char* def_loc = proj_dir.empty() ? nullptr : proj_dir.c_str();
            SDL_ShowOpenFileDialog(on_backing_dialog_cb, this, window_, BACKING_FILE_FILTERS, 2, def_loc, false);
            set_status("Select a Backing Instrumental WAV (or Alt+drop any audio file onto the window).");
        } else if (act == "a2m_pull_keep_lyrics" || act == "a2m_pull_hum") {
            const bool keep_lyrics = (act == "a2m_pull_keep_lyrics");
            int pick = -1;
            std::string pr_msg;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                auto pr = pull_takes_from_bitwig(*session_, true);
                if (pr.ok) migrate_vault_takes_to_project(*session_);
                pr_msg = pr.message;
                for (int ti = static_cast<int>(session_->takes.size()) - 1; ti >= 0; --ti) {
                    if (!session_->takes[static_cast<size_t>(ti)].raw_audio.empty() &&
                        !session_->takes[static_cast<size_t>(ti)].trashed) {
                        pick = ti;
                        break;
                    }
                }
            }
            if (pick >= 0) {
                apply_sg_from_take_locked(pick, keep_lyrics);
            } else {
                set_status(pr_msg.empty() ? "No vocal take found in Bitwig or session to convert." : pr_msg);
            }
        } else if (act == "a2m_current_take") {
            int pick = -1;
            bool has_lyrics = false;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                pick = session_->selected_take_idx;
                if (pick < 0 || pick >= static_cast<int>(session_->takes.size()) ||
                    session_->takes[static_cast<size_t>(pick)].raw_audio.empty()) {
                    pick = -1;
                    for (int ti = static_cast<int>(session_->takes.size()) - 1; ti >= 0; --ti) {
                        if (!session_->takes[static_cast<size_t>(ti)].raw_audio.empty() &&
                            !session_->takes[static_cast<size_t>(ti)].trashed) {
                            pick = ti;
                            break;
                        }
                    }
                }
                if (pick >= 0) {
                    const VocalLayer* lead = session_->vocal_guide.find_layer(session_->vocal_guide.active_variation_id, "lead");
                    has_lyrics = (lead && !lead->phrases.empty());
                }
            }
            if (pick >= 0) {
                apply_sg_from_take_locked(pick, has_lyrics);
            } else {
                set_status("Record or pull a vocal take first to convert it into an editable Guide.");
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
            sg_selected_notes_.clear();
            sg_chart_dirty_ = true;
            set_status("Cleared Lead to blank canvas — double-click grid to draw notes or hum a take (Ctrl+Z to undo).");
        } else if (act == "pull_bitwig") {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            auto r = pull_takes_from_bitwig(*session_, true);
            if (r.ok) migrate_vault_takes_to_project(*session_);
            set_status(r.message);
            view_start_samp_ = 0.0;
            view_end_samp_ = static_cast<double>(std::max<int64_t>(SAMPLE_RATE * 4, total_timeline_samples()));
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
        } else if (act == "align_all") {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            align_and_render_session(*session_, false);
            set_status("Aligned & rendered all unlocked takes (consonants locked 1:1, vowels smooth).");
        } else if (act == "realign_one" && pending_take_idx_ >= 0) {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            const Take* g = nullptr;
            for (const auto& t : session_->takes) if (t.is_guide) { g = &t; break; }
            if (g && pending_take_idx_ < static_cast<int>(session_->takes.size())) {
                align_take_to_guide(session_->takes[pending_take_idx_], *g);
                render_take(session_->takes[pending_take_idx_], g, session_->key_root_pc, session_->scale_kind);
                set_status("Updated alignment for " + session_->takes[pending_take_idx_].name);
            }
        } else if (act == "reset_align_one" && pending_take_idx_ >= 0) {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            const Take* g = nullptr;
            for (const auto& t : session_->takes) if (t.is_guide) { g = &t; break; }
            if (pending_take_idx_ < static_cast<int>(session_->takes.size())) {
                reset_take_alignment(session_->takes[pending_take_idx_], g, session_->key_root_pc, session_->scale_kind);
                set_status("Reset manual pins & re-aligned " + session_->takes[pending_take_idx_].name);
            }
        } else if (act == "dup_harmony") {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            int src = std::max(0, session_->selected_take_idx);
            if (!session_->takes.empty()) {
                static int h_cycle = 0;
                static const int32_t HSEQ[5] = {HARM_THIRD_UP, HARM_THIRD_DOWN, HARM_FIFTH_UP, HARM_OCTAVE_UP, HARM_OCTAVE_DOWN};
                static const float PSEQ[5] = {-0.55f, 0.55f, -0.75f, 0.75f, 0.0f};
                int32_t hm = HSEQ[h_cycle % 5];
                float pan = PSEQ[h_cycle % 5];
                ++h_cycle;
                int ni = duplicate_take_as_harmony(*session_, src, hm, pan);
                if (ni >= 0) {
                    session_->view_mode = ViewMode::PitchBlobs;
                    set_status("Created Harmony Clone: " + session_->takes[ni].name + " — drag blobs to audition live!");
                }
            }
        } else if (act == "reanalyze_one" && pending_take_idx_ >= 0) {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            if (pending_take_idx_ < static_cast<int>(session_->takes.size())) {
                auto& tk = session_->takes[pending_take_idx_];
                analyze_take(tk, session_->key_root_pc, session_->scale_kind);
                set_status("Switched " + tk.name + " -> " + track_mode_name(tk.track_mode) + " mode.");
            }
        } else if (act == "dup_safe_harmony") {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            int src = std::max(0, session_->selected_take_idx);
            if (!session_->takes.empty()) {
                static int sh_cycle = 0;
                static const int32_t HSEQ[5] = {HARM_THIRD_UP, HARM_THIRD_DOWN, HARM_FIFTH_UP, HARM_OCTAVE_UP, HARM_OCTAVE_DOWN};
                static const float PSEQ[5] = {-0.45f, 0.45f, -0.55f, 0.0f, 0.0f};
                int32_t hm = HSEQ[sh_cycle % 5];
                float pan = PSEQ[sh_cycle % 5];
                ++sh_cycle;
                int ni = duplicate_take_as_ceiling_safe_harmony(*session_, src, hm, pan);
                if (ni >= 0) {
                    session_->view_mode = ViewMode::PitchBlobs;
                    set_status("Created Ceiling-Safe Harmony Clone: " + session_->takes[ni].name + " (<= F4/G4 safe!)");
                }
            }
        } else if (act == "snap_to_guide") {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            int ti = session_->selected_take_idx >= 0 ? session_->selected_take_idx : 0;
            if (ti >= 0 && ti < static_cast<int>(session_->takes.size())) {
                int sc = count_selected_blobs(session_->takes[static_cast<size_t>(ti)]);
                push_undo_snapshot(ti);
                if (snap_to_vocal_guide(*session_, ti, 85.0f, 60.0f, 85.0f, sc > 0)) {
                    set_status(std::string("Snapped ") +
                               (sc > 0 ? (std::to_string(sc) + " selected note(s)") : session_->takes[static_cast<size_t>(ti)].name) +
                               " to Vocal Guide (85% lock, 60% drift smooth, 85% natural vibrato).");
                } else {
                    set_status("Snap to Vocal Guide needs a VocalGuide melody chart & vocal blobs.");
                }
            }
        } else if (act == "auto_comp_guide") {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            auto_comp_layer_guide_aware(*session_, active_comp_layer_);
            set_status("Guide-Aware Auto-Comp stitched phrase slices for layer '" + active_comp_layer_ + "'.");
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
                    audio_->set_loop(true, s0, s1);
                    audio_->seek_sample(s0);
                    audio_->set_capture_armed(true);
                }
            }
            if (on_cue_bitwig_loop_) on_cue_bitwig_loop_(b0, b1);
            set_status("Punch-In Redo armed for beats " + std::to_string(static_cast<int>(b0)) + ".." +
                       std::to_string(static_cast<int>(b1)) + " — " + pending_redo_overlay_.short_cue);
        } else if (act == "export_layers") {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            auto r = export_layers_to_bitwig(*session_, {}, true);
            set_status(r.message);
        } else if (act == "auto_comp") {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            auto_pick_swipe_comp(*session_, 4.0);
            set_status("Auto-Comp stitched best takes across " + std::to_string(session_->comp_slices.size()) + " bar slices.");
        } else if (act == "save_session") {
            save_session();
        } else if (act == "reload_session") {
            reload_session();
        } else if (act == "export_midi") {
            export_selected_midi();
        } else if (act == "render_back") {
            std::lock_guard<std::mutex> lk(*sess_mutex_);
            auto r = render_back_to_bitwig(*session_);
            set_status(r.message);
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

    if (needs_re_render_take_) {
        needs_re_render_take_ = false;
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        const Take* g = nullptr;
        for (const auto& t : session_->takes) if (t.is_guide) { g = &t; break; }
        if (re_render_take_idx_ >= 0 && re_render_take_idx_ < static_cast<int>(session_->takes.size())) {
            render_take(session_->takes[re_render_take_idx_], g, session_->key_root_pc, session_->scale_kind);
        }
    }

    if (sg_prefs_dirty_save_) {
        sg_prefs_dirty_save_ = false;
        if (audio_) audio_->save_audio_calibration();
    }

    if (sg_chart_dirty_) {
        sg_chart_dirty_ = false;
        if (audio_) {
            audio_->sync_state_with_clap_shm(*session_, *sess_mutex_, true);
        }
    }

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
        opts.map_existing_lyrics = keep_lyrics;
        if (keep_lyrics) {
            if (const VocalLayer* el = session_->vocal_guide.find_layer(session_->vocal_guide.active_variation_id, "lead")) {
                existing_lead_copy = *el;
                has_existing = !existing_lead_copy.phrases.empty();
            }
        }
    }

    // Run optional local CTC forced alignment + DSP transcription strictly OUTSIDE *sess_mutex_!
    if (keep_lyrics && has_existing) {
        std::string tmp_wav;
        std::string use_wav = src_wav_path;
        if (use_wav.empty() || !std::filesystem::exists(use_wav)) {
            tmp_wav = "/tmp/nova-align-ui-ctc-" + std::to_string(SDL_GetTicks()) + ".wav";
            if (save_wav_24bit_48k(tmp_wav, audio_copy)) use_wav = tmp_wav;
        }
        if (!use_wav.empty()) {
            std::string eng;
            run_optional_ctc_word_aligner(use_wav, existing_lead_copy, opts.start_beat, opts.bpm,
                                          opts.external_word_timings, &eng);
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
        VocalVariation* var = session_->vocal_guide.active_variation();
        if (!var) {
            VocalVariation nv;
            nv.id = "var_a";
            nv.name = "From Take";
            nv.source = "audio:a2m";
            session_->vocal_guide.variations.push_back(std::move(nv));
            session_->vocal_guide.active_variation_id = "var_a";
            var = session_->vocal_guide.active_variation();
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
        session_->vocal_guide.active_layer_id = "lead";
        active_comp_layer_ = "lead";
        sg_selected_notes_.clear();
        sg_chart_dirty_ = true;
    }
    set_status(res.message + " (Ctrl+Z to undo)");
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
            GuideNoteRef second{};
            if (guide_split_note(*layer, sg_ctx_note_, sg_ctx_beat_, 0.125, &second)) {
                sg_undo_stack_.push(snap);
                sg_selected_notes_ = {sg_ctx_note_, second};
                sg_chart_dirty_ = true;
                set_status("Split note into two syllables (Ctrl+Z to undo).");
            }
        } else if (chosen == 1 && !targets.empty()) {
            sg_undo_stack_.push(session_->vocal_guide);
            int n_del = guide_delete_notes(*layer, targets);
            sg_selected_notes_.clear();
            if (n_del > 0) {
                sg_chart_dirty_ = true;
                set_status("Deleted " + std::to_string(n_del) + " note(s) (Ctrl+Z to undo).");
            }
        } else if (chosen == 2 && !targets.empty()) {
            VocalGuide snap = session_->vocal_guide;
            if (guide_snap_notes_to_key(*layer, targets, session_->key_root_pc, session_->scale_kind)) {
                sg_undo_stack_.push(snap);
                sg_chart_dirty_ = true;
                set_status("Snapped " + std::to_string(targets.size()) + " note(s) to project key.");
            }
        } else if (chosen == 3 && sg_ctx_note_.phrase_idx >= 0) {
            VocalGuide snap = session_->vocal_guide;
            GuideNoteRef dup = guide_duplicate_note(*layer, sg_ctx_note_);
            if (dup.phrase_idx >= 0) {
                sg_undo_stack_.push(snap);
                sg_selected_notes_ = {dup};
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
    if (has_frame_tooltip_ || is_select_open() || sg_ctx_menu_open_ || pb_ctx_menu_open_ || mouse_down_) return;
    if (!anchor.contains(mouse_x_, mouse_y_)) return;
    has_frame_tooltip_ = true;
    frame_tooltip_ = {id, anchor, title, desc, shortcut};
}

void WorkbenchUI::render_hover_tooltip() {
    if (!has_frame_tooltip_ || is_select_open() || sg_ctx_menu_open_ || pb_ctx_menu_open_ || mouse_down_) {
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

} // namespace nova_align
