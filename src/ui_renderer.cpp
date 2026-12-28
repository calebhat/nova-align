#include "ui_renderer.h"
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

static constexpr float TOP_BAR_H = 54.0f;
static constexpr float BOTTOM_BAR_H = 30.0f;
static constexpr float SIDEBAR_W = 320.0f;
static constexpr float RULER_H = 34.0f;
static constexpr float PIANO_W = 54.0f;
static constexpr float SCROLLBAR_W = 8.0f;
static constexpr float BACKING_STRIP_H = 58.0f;

static constexpr Color4 COL_BG        = {0.058f, 0.068f, 0.090f, 1.0f};
static constexpr Color4 COL_PANEL     = {0.088f, 0.102f, 0.133f, 1.0f};
static constexpr Color4 COL_CARD      = {0.118f, 0.138f, 0.180f, 1.0f};
static constexpr Color4 COL_CARD_HI   = {0.155f, 0.184f, 0.240f, 1.0f};
static constexpr Color4 COL_BORDER    = {0.200f, 0.238f, 0.305f, 1.0f};
static constexpr Color4 COL_TEXT      = {0.935f, 0.955f, 0.985f, 1.0f};
static constexpr Color4 COL_TEXT_DIM  = {0.580f, 0.640f, 0.740f, 1.0f};
static constexpr Color4 COL_CYAN      = {0.000f, 0.880f, 1.000f, 1.0f};
static constexpr Color4 COL_EMERALD   = {0.080f, 0.930f, 0.680f, 1.0f};
static constexpr Color4 COL_AMBER     = {1.000f, 0.680f, 0.160f, 1.0f};
static constexpr Color4 COL_VIOLET    = {0.720f, 0.480f, 1.000f, 1.0f};
static constexpr Color4 COL_ROSE      = {1.000f, 0.360f, 0.540f, 1.0f};
static constexpr Color4 COL_SLATE     = {0.540f, 0.600f, 0.880f, 1.0f};

static const SDL_DialogFileFilter BACKING_FILE_FILTERS[] = {
    {"Audio Files", "wav;flac;aif;aiff;ogg"},
    {"All Files", "*"}
};

std::string find_font_path(bool bold) {
    if (const char* env_f = std::getenv(bold ? "NOVA_ALIGN_FONT_BOLD" : "NOVA_ALIGN_FONT_REG")) {
        if (fs::exists(env_f)) return env_f;
    }
    const char* candidates_bold[] = {
        "/usr/share/fonts/TTF/CaskaydiaMonoNerdFont-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    };
    const char* candidates_reg[] = {
        "/usr/share/fonts/TTF/CaskaydiaMonoNerdFont-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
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
    SDL_GL_SetSwapInterval(1);

    std::string fp_reg = find_font_path(false);
    std::string fp_bold = find_font_path(true);
    if (!fp_reg.empty()) {
        font_reg_ = TTF_OpenFont(fp_reg.c_str(), 14.0f);
        font_small_ = TTF_OpenFont(fp_reg.c_str(), 12.0f);
    }
    if (!fp_bold.empty()) {
        font_bold_ = TTF_OpenFont(fp_bold.c_str(), 14.0f);
    }
    if (!font_bold_) font_bold_ = font_reg_;
    return true;
}

void WorkbenchUI::shutdown() {
    for (auto& kv : text_cache_) {
        if (kv.second.tex_id) glDeleteTextures(1, &kv.second.tex_id);
    }
    text_cache_.clear();
    if (font_small_) { TTF_CloseFont(font_small_); font_small_ = nullptr; }
    if (font_bold_ && font_bold_ != font_reg_) { TTF_CloseFont(font_bold_); }
    font_bold_ = nullptr;
    if (font_reg_) { TTF_CloseFont(font_reg_); font_reg_ = nullptr; }
    if (gl_ctx_) { SDL_GL_DestroyContext(gl_ctx_); gl_ctx_ = nullptr; }
    if (window_) { SDL_DestroyWindow(window_); window_ = nullptr; }
    TTF_Quit();
}

void WorkbenchUI::attach(Session* session, std::mutex* sess_mutex, AudioPreviewEngine* audio) {
    session_ = session;
    sess_mutex_ = sess_mutex;
    audio_ = audio;
    int64_t total = total_timeline_samples();
    if (total > 0) {
        view_start_samp_ = 0.0;
        view_end_samp_ = static_cast<double>(total);
    }
}

void WorkbenchUI::set_status(const std::string& msg) {
    status_msg_ = msg;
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
        view_start_samp_ = 0.0;
        view_end_samp_ = static_cast<double>(std::max<int64_t>(SAMPLE_RATE * 4, total_timeline_samples()));
        selected_blob_idx_ = -1;
        selected_chord_idx_ = -1;
        selected_chord_note_idx_ = -1;
        undo_stack_.clear();
        redo_stack_.clear();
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
    if (!session_ || undo_stack_.empty()) {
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
    if (!session_ || redo_stack_.empty()) {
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
    if (w <= 0.0f || h <= 0.0f) return;
    glLineWidth(lw);
    glColor4f(c.r, c.g, c.b, c.a);
    glBegin(GL_LINE_LOOP);
    glVertex2f(x + 0.5f, y + 0.5f);
    glVertex2f(x + w - 0.5f, y + 0.5f);
    glVertex2f(x + w - 0.5f, y + h - 0.5f);
    glVertex2f(x + 0.5f, y + h - 0.5f);
    glEnd();
}

void WorkbenchUI::fill_rounded_rect(float x, float y, float w, float h, float r, Color4 c) {
    if (w <= 0.0f || h <= 0.0f) return;
    r = std::min(r, std::min(w * 0.5f, h * 0.5f));
    glColor4f(c.r, c.g, c.b, c.a);
    glBegin(GL_POLYGON);
    const int segs = 6;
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

void WorkbenchUI::draw_line(float x0, float y0, float x1, float y1, Color4 c, float lw) {
    glLineWidth(lw);
    glColor4f(c.r, c.g, c.b, c.a);
    glBegin(GL_LINES);
    glVertex2f(x0, y0);
    glVertex2f(x1, y1);
    glEnd();
}

float WorkbenchUI::measure_text_w(const std::string& text, bool small, bool bold) {
    TTF_Font* font = small ? font_small_ : (bold ? font_bold_ : font_reg_);
    if (!font || text.empty()) return text.size() * 7.5f;
    int w = 0, h = 0;
    TTF_GetStringSize(font, text.c_str(), text.size(), &w, &h);
    return static_cast<float>(w);
}

std::string WorkbenchUI::truncate_to_width(const std::string& text, float max_w, bool small, bool bold) {
    if (text.empty() || max_w <= 12.0f) return "";
    if (measure_text_w(text, small, bold) <= max_w) return text;
    std::string out = text;
    while (out.size() > 2 && measure_text_w(out + "..", small, bold) > max_w) {
        out.pop_back();
    }
    return out + "..";
}

void WorkbenchUI::draw_text(const std::string& text, float x, float y, Color4 c, bool small, bool bold) {
    TTF_Font* font = small ? font_small_ : (bold ? font_bold_ : font_reg_);
    if (!font || text.empty()) return;

    std::string key = (small ? "S:" : (bold ? "B:" : "R:")) + text;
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

        if (text_cache_.size() > 1400) {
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

bool WorkbenchUI::draw_button(const std::string& /*id*/, RectF r, const std::string& label,
                              bool active, Color4 accent, bool small, bool allow_input) {
    bool hov = allow_input && r.contains(mouse_x_, mouse_y_);
    Color4 bg = active ? Color4{accent.r * 0.28f, accent.g * 0.28f, accent.b * 0.28f, 1.0f}
                       : (hov ? COL_CARD_HI : COL_CARD);
    Color4 bd = active ? accent : (hov ? Color4{0.34f, 0.40f, 0.50f, 1.0f} : COL_BORDER);
    fill_rounded_rect(r.x, r.y, r.w, r.h, 5.0f, bg);
    stroke_rect(r.x, r.y, r.w, r.h, bd, active ? 1.5f : 1.0f);
    std::string fit = truncate_to_width(label, std::max(8.0f, r.w - 8.0f), small, active);
    float tw = measure_text_w(fit, small, active);
    float ty = r.y + (r.h - (small ? 14.0f : 16.0f)) * 0.5f;
    draw_text(fit, r.x + (r.w - tw) * 0.5f, ty, active ? COL_TEXT : (hov ? COL_TEXT : COL_TEXT_DIM), small, active);
    return hov && mouse_just_pressed_;
}

bool WorkbenchUI::draw_slider(const std::string& id, RectF r, const std::string& label,
                              float& val, float vmin, float vmax, const std::string& unit_fmt,
                              Color4 accent, bool allow_input) {
    bool changed = false;
    char vbuf[48];
    std::snprintf(vbuf, sizeof(vbuf), unit_fmt.c_str(), val);
    float vw = measure_text_w(vbuf, true, false);
    std::string fit_lbl = truncate_to_width(label, std::max(24.0f, r.w - vw - 8.0f), true, false);
    draw_text(fit_lbl, r.x, r.y, COL_TEXT_DIM, true, false);
    draw_text(vbuf, r.x + r.w - vw, r.y, COL_TEXT, true, false);

    RectF track{r.x, r.y + 17.0f, r.w, 8.0f};
    RectF hit{r.x - 4.0f, r.y + 12.0f, r.w + 8.0f, 18.0f};

    if (allow_input && hit.contains(mouse_x_, mouse_y_) && mouse_just_pressed_) {
        active_slider_id_ = id;
        push_undo_snapshot();
    }
    if (active_slider_id_ == id && mouse_down_) {
        float u = std::clamp((mouse_x_ - track.x) / std::max(1.0f, track.w), 0.0f, 1.0f);
        float nv = vmin + u * (vmax - vmin);
        if (std::abs(nv - val) > 1e-4f) {
            val = nv;
            changed = true;
        }
    }

    float norm = std::clamp((val - vmin) / std::max(1e-5f, vmax - vmin), 0.0f, 1.0f);
    fill_rounded_rect(track.x, track.y, track.w, track.h, 4.0f, {0.14f, 0.17f, 0.22f, 1.0f});
    fill_rounded_rect(track.x, track.y, track.w * norm, track.h, 4.0f, accent);
    float kx = track.x + track.w * norm;
    fill_rounded_rect(kx - 5.0f, track.y - 3.0f, 10.0f, 14.0f, 3.0f, COL_TEXT);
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

void WorkbenchUI::commit_sg_lyric_edit_locked() {
    if (!sg_edit_lyric_active_) return;
    sg_edit_lyric_active_ = false;
    if (window_) SDL_StopTextInput(window_);
    if (!session_) return;

    std::string trimmed = sg_edit_buf_;
    while (!trimmed.empty() && trimmed.front() == ' ') trimmed.erase(trimmed.begin());
    while (!trimmed.empty() && trimmed.back() == ' ') trimmed.pop_back();
    if (!trimmed.empty()) {
        if (VocalLayer* layer = session_->vocal_guide.active_layer()) {
            if (sg_edit_phrase_idx_ >= 0 && sg_edit_phrase_idx_ < static_cast<int>(layer->phrases.size())) {
                auto& ph = layer->phrases[static_cast<size_t>(sg_edit_phrase_idx_)];
                if (sg_edit_syl_idx_ >= 0 && sg_edit_syl_idx_ < static_cast<int>(ph.syllables.size())) {
                    auto& sy = ph.syllables[static_cast<size_t>(sg_edit_syl_idx_)];
                    sy.text = trimmed;
                    sy.pre_beat_offset_ms = compute_pre_beat_offset_ms_for_text(sy.text, &sy.onset_c);
                    std::string disp;
                    for (size_t i = 0; i < ph.syllables.size(); ++i) {
                        if (i > 0) disp.push_back(' ');
                        disp += ph.syllables[i].text;
                    }
                    ph.lyric_display = std::move(disp);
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
}

void WorkbenchUI::commit_sg_lyric_edit() {
    if (!sg_edit_lyric_active_) return;
    if (!session_ || !sess_mutex_) {
        cancel_sg_lyric_edit();
        return;
    }
    std::lock_guard<std::mutex> lk(*sess_mutex_);
    commit_sg_lyric_edit_locked();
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
                if (sg_drag_phrase_idx_ >= 0) {
                    sg_drag_phrase_idx_ = -1;
                    sg_drag_syl_idx_ = -1;
                    sg_chart_dirty_ = true;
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
                    commit_sg_lyric_edit();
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

            if (sym == SDLK_SPACE && audio_) {
                audio_->toggle_play();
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
            } else if (sym == SDLK_ESCAPE && output_picker_open_) {
                output_picker_open_ = false;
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
            } else if (sym == SDLK_X && session_ && session_->view_mode == ViewMode::PitchBlobs && audio_) {
                if (session_->selected_take_idx >= 0 && session_->selected_take_idx < static_cast<int>(session_->takes.size())) {
                    push_undo_snapshot();
                    int f = static_cast<int>(audio_->playhead_sample() / HOP_SAMPLES);
                    if (split_blob_at_frame(session_->takes[session_->selected_take_idx], f)) {
                        re_render_take_idx_ = session_->selected_take_idx;
                        needs_re_render_take_ = true;
                        set_status("Split pitch blob at playhead.");
                    }
                }
            } else if (sym == SDLK_J && session_ && session_->view_mode == ViewMode::PitchBlobs && selected_blob_idx_ >= 0) {
                if (session_->selected_take_idx >= 0 && session_->selected_take_idx < static_cast<int>(session_->takes.size())) {
                    push_undo_snapshot();
                    if (merge_blob_with_next(session_->takes[session_->selected_take_idx], selected_blob_idx_)) {
                        re_render_take_idx_ = session_->selected_take_idx;
                        needs_re_render_take_ = true;
                        set_status("Merged pitch blob with next neighbor.");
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
    fill_rect(0, 0, static_cast<float>(win_w_), TOP_BAR_H, COL_PANEL);
    draw_line(0, TOP_BAR_H, static_cast<float>(win_w_), TOP_BAR_H, COL_BORDER);

    // Brand badge
    fill_rounded_rect(8, 11, 90, 32, 6, {0.00f, 0.22f, 0.28f, 1.0f});
    stroke_rect(8, 11, 90, 32, COL_CYAN, 1.2f);
    float btw = measure_text_w("NOVA ALIGN", true, true);
    draw_text("NOVA ALIGN", 8.0f + (90.0f - btw) * 0.5f, 19.0f, COL_CYAN, true, true);

    float x = 104.0f;
    // Key/Scale selector pill
    std::string key_lbl = std::string(note_name_pc(session_->key_root_pc)) + " " + scale_name(session_->scale_kind);
    RectF key_r{x, 12, 76, 30};
    if (draw_button("key_pill", key_r, key_lbl, false, COL_CYAN, true)) {
        session_->key_root_pc = (session_->key_root_pc + 1) % 12;
        re_render_take_idx_ = session_->selected_take_idx;
        needs_re_render_take_ = true;
    }
    if (key_r.contains(mouse_x_, mouse_y_) && mouse_right_pressed_) {
        session_->scale_kind = (session_->scale_kind + 1) % 8;
        re_render_take_idx_ = session_->selected_take_idx;
        needs_re_render_take_ = true;
    }
    x += 80.0f;

    // Transport Play / Stop + A/B Bypass
    bool playing = audio_ && audio_->is_playing();
    if (draw_button("play", {x, 12, 46, 30}, playing ? "STOP" : "PLAY", playing, COL_EMERALD, true)) {
        if (audio_) audio_->toggle_play();
    }
    x += 50.0f;

    if (draw_button("bypass", {x, 12, 62, 30}, session_->bypass_processed ? "RAW" : "PROC",
                    session_->bypass_processed, COL_AMBER, true)) {
        session_->bypass_processed = !session_->bypass_processed;
    }
    x += 68.0f;

    // 4-Mode Vocal Workbench Switcher: 1 SING | 2 COMP | 3 ALIGN | 4 PITCH
    if (draw_button("v_sing", {x, 12, 62, 30}, "1 SING",
                    session_->view_mode == ViewMode::SingGuide, COL_EMERALD, true)) {
        session_->view_mode = ViewMode::SingGuide;
    }
    x += 66.0f;
    if (draw_button("v3", {x, 12, 64, 30}, "2 COMP",
                    session_->view_mode == ViewMode::SwipeComp, COL_CYAN, true)) {
        session_->view_mode = ViewMode::SwipeComp;
        if (session_->comp_slices.empty() && !session_->takes.empty()) {
            pending_action_ = "auto_comp";
        }
    }
    x += 68.0f;
    if (draw_button("v1", {x, 12, 68, 30}, "3 ALIGN",
                    session_->view_mode == ViewMode::AlignLanes, COL_CYAN, true)) {
        session_->view_mode = ViewMode::AlignLanes;
    }
    x += 72.0f;
    if (draw_button("v2", {x, 12, 68, 30}, "4 PITCH",
                    session_->view_mode == ViewMode::PitchBlobs, COL_VIOLET, true)) {
        session_->view_mode = ViewMode::PitchBlobs;
    }
    x += 76.0f;

    // Primary Studio Workflow Actions
    if (draw_button("pull_bw", {x, 12, 74, 30}, "PULL BW", false, COL_CYAN, true)) {
        pending_action_ = "pull_bitwig";
    }
    x += 78.0f;

    if (draw_button("align_all", {x, 12, 72, 30}, "ALIGN ALL", false, COL_EMERALD, true)) {
        pending_action_ = "align_all";
    }
    x += 76.0f;

    if (draw_button("add_harm", {x, 12, 68, 30}, "+ HARM", false, COL_VIOLET, true)) {
        pending_action_ = "dup_safe_harmony";
    }
    x += 72.0f;

    bool has_bed = !session_->backing_audio.empty();
    RectF bed_btn{x, 12, 54, 30};
    if (draw_button("add_bed", bed_btn, has_bed ? "BED" : "+ BED", has_bed, COL_SLATE, true)) {
        if (has_bed && shift_held_) {
            session_->backing_audio.clear();
            session_->backing_path.clear();
            set_status("Cleared Backing Reference Bed.");
        } else {
            const char* def_loc = session_->project_dir.empty() ? nullptr : session_->project_dir.c_str();
            SDL_ShowOpenFileDialog(on_backing_dialog_cb, this, window_, BACKING_FILE_FILTERS, 2, def_loc, false);
            set_status("Select a Backing Instrumental WAV (or Alt+drop any audio file onto the window).");
        }
    }
    if (bed_btn.contains(mouse_x_, mouse_y_) && mouse_right_pressed_ && has_bed) {
        session_->backing_audio.clear();
        session_->backing_path.clear();
        set_status("Cleared Backing Reference Bed.");
    }
    x += 58.0f;

    if (draw_button("export_midi", {x, 12, 48, 30}, "MIDI", false, COL_VIOLET, true)) {
        pending_action_ = "export_midi";
    }
    x += 52.0f;

    if (draw_button("save_btn", {x, 12, 48, 30}, "SAVE", false, COL_CYAN, true)) {
        pending_action_ = "save_session";
    }

    // Right-aligned Return Mode + 1-Click Export Layers + Render Back
    float right_x = std::max(x + 54.0f, static_cast<float>(win_w_) - 328.0f);
    bool dup_mode = (session_->return_mode == ReturnMode::DuplicateTracksWithFX);
    std::string ret_lbl = dup_mode ? "DUP+FX" : "REPLACE";
    if (draw_button("ret_mode", {right_x, 12, 74, 30}, ret_lbl, dup_mode, COL_AMBER, true)) {
        session_->return_mode = dup_mode ? ReturnMode::ReplaceInPlace : ReturnMode::DuplicateTracksWithFX;
        set_status(session_->return_mode == ReturnMode::ReplaceInPlace
                   ? "Return Path: Replace in-place on original Bitwig tracks (raw clips muted non-destructively)."
                   : "Return Path: Duplicate original Bitwig tracks preserving all vocal FX layers.");
    }
    if (draw_button("export_layers", {right_x + 78.0f, 12, 114, 30}, "EXPORT LAYERS", true, COL_CYAN, true)) {
        pending_action_ = "export_layers";
    }
    if (draw_button("render_back", {right_x + 196.0f, 12, 122, 30}, "RENDER BACK", true, COL_EMERALD, true)) {
        pending_action_ = "render_back";
    }
}

void WorkbenchUI::render_sidebar() {
    float sb_h = static_cast<float>(win_h_) - TOP_BAR_H - BOTTOM_BAR_H;
    fill_rect(0, TOP_BAR_H, SIDEBAR_W, sb_h, COL_PANEL);
    draw_line(SIDEBAR_W, TOP_BAR_H, SIDEBAR_W, TOP_BAR_H + sb_h, COL_BORDER);

    // 1. Fixed Takes List Header
    float hdr_y = TOP_BAR_H + 9.0f;
    draw_text("TAKES & HARMONY LANES", 14, hdr_y, COL_TEXT_DIM, true, true);
    char cnt_buf[32];
    std::snprintf(cnt_buf, sizeof(cnt_buf), "%zu loaded", session_->takes.size());
    draw_text(cnt_buf, SIDEBAR_W - measure_text_w(cnt_buf, true, false) - 14.0f, hdr_y, COL_CYAN, true, false);

    // 2. Scrollable Takes List Viewport (handles 12-24+ takes effortlessly with zero clipping!)
    float takes_top = TOP_BAR_H + 30.0f;
    float takes_view_h = std::clamp(sb_h * 0.36f, 175.0f, 340.0f);
    takes_list_rect_ = {0.0f, takes_top, SIDEBAR_W, takes_view_h};

    const float card_h = 40.0f;
    const float card_gap = 5.0f;
    float takes_content_h = static_cast<float>(session_->takes.size()) * (card_h + card_gap) + 6.0f;
    takes_max_scroll_ = std::max(0.0f, takes_content_h - takes_view_h);
    takes_scroll_y_ = std::clamp(takes_scroll_y_, 0.0f, takes_max_scroll_);

    bool has_takes_sb = (takes_max_scroll_ > 1.0f);
    float card_w = SIDEBAR_W - 20.0f - (has_takes_sb ? (SCROLLBAR_W + 4.0f) : 0.0f);
    bool in_takes_view = takes_list_rect_.contains(mouse_x_, mouse_y_);

    push_clip(takes_list_rect_.x, takes_list_rect_.y, takes_list_rect_.w, takes_list_rect_.h);
    for (int i = 0; i < static_cast<int>(session_->takes.size()); ++i) {
        float cy = takes_top + 2.0f + i * (card_h + card_gap) - takes_scroll_y_;
        if (cy + card_h < takes_top || cy > takes_top + takes_view_h) continue;

        auto& tk = session_->takes[i];
        bool sel = (i == session_->selected_take_idx);
        RectF card{10.0f, cy, card_w, card_h};
        fill_rounded_rect(card.x, card.y, card.w, card.h, 5, sel ? COL_CARD_HI : COL_CARD);
        stroke_rect(card.x, card.y, card.w, card.h,
                    sel ? Color4{tk.color_r, tk.color_g, tk.color_b, 1.0f} : COL_BORDER, sel ? 1.5f : 1.0f);
        fill_rect(card.x + 2, card.y + 4, 4, card.h - 8, {tk.color_r, tk.color_g, tk.color_b, 1.0f});

        float bx = card.x + card.w - 102.0f;
        float max_name_w = std::max(40.0f, bx - (card.x + 12.0f) - 6.0f);
        std::string disp = truncate_to_width(tk.name, max_name_w, true, sel);
        draw_text(disp, card.x + 12, card.y + 5, COL_TEXT, true, sel);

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
                  card.x + 12, card.y + 21, tk.is_guide ? COL_CYAN : COL_TEXT_DIM, true, false);

        // Micro buttons: [G] Guide, [S] Solo, [M] Mute, [L] Lock
        if (draw_button("g_" + std::to_string(i), {bx, card.y + 9, 22, 22}, "G", tk.is_guide, COL_CYAN, true, in_takes_view)) {
            for (auto& ot : session_->takes) ot.is_guide = false;
            tk.is_guide = true;
            tk.sibilant_duck_db = 0.0f;
            tk.breath_gain_db = 0.0f;
            tk.match_guide_tail = false;
            set_status("Set Guide reference take: " + tk.name);
        }
        if (draw_button("s_" + std::to_string(i), {bx + 25, card.y + 9, 22, 22}, "S", tk.solo, COL_AMBER, true, in_takes_view)) {
            tk.solo = !tk.solo;
        }
        if (draw_button("m_" + std::to_string(i), {bx + 50, card.y + 9, 22, 22}, "M", tk.muted, COL_ROSE, true, in_takes_view)) {
            tk.muted = !tk.muted;
        }
        if (draw_button("l_" + std::to_string(i), {bx + 75, card.y + 9, 22, 22}, "L", tk.locked, COL_VIOLET, true, in_takes_view)) {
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

    // 3. Divider + Scrollable Mode-Aware Inspector Panel
    float div_y = takes_top + takes_view_h + 4.0f;
    draw_line(10, div_y, SIDEBAR_W - 10, div_y, COL_BORDER);

    float insp_top = div_y + 6.0f;
    float insp_h = std::max(80.0f, (TOP_BAR_H + sb_h) - insp_top);
    inspector_rect_ = {0.0f, insp_top, SIDEBAR_W, insp_h};

    bool has_insp_sb = (inspector_max_scroll_ > 1.0f);
    float sw = SIDEBAR_W - 28.0f - (has_insp_sb ? (SCROLLBAR_W + 4.0f) : 0.0f);
    bool in_insp = inspector_rect_.contains(mouse_x_, mouse_y_);

    push_clip(inspector_rect_.x, inspector_rect_.y, inspector_rect_.w, inspector_rect_.h);

    if (session_->selected_take_idx < 0 || session_->selected_take_idx >= static_cast<int>(session_->takes.size())) {
        draw_text("Select a take to shape timing & pitch.", 14, insp_top + 8.0f, COL_TEXT_DIM, true, false);
        inspector_max_scroll_ = 0.0f;
        inspector_scroll_y_ = 0.0f;
        pop_clip();
        return;
    }

    Take& tk = session_->takes[session_->selected_take_idx];
    float y0 = insp_top + 4.0f - inspector_scroll_y_;
    float y = y0;

    // Inspector header + compact RESET ALIGN button for non-guide takes
    float hdr_max_w = tk.is_guide ? sw : (sw - 90.0f);
    std::string insp_hdr = truncate_to_width("INSPECTOR: " + tk.name, hdr_max_w, true, true);
    draw_text(insp_hdr, 14, y + 3.0f, COL_CYAN, true, true);
    if (!tk.is_guide) {
        if (draw_button("reset_align", {14.0f + sw - 86.0f, y, 86.0f, 20.0f}, "RESET ALIGN",
                        false, COL_ROSE, true, in_insp)) {
            push_undo_snapshot();
            pending_action_ = "reset_align_one";
            pending_take_idx_ = session_->selected_take_idx;
        }
    }
    y += 26.0f;

    // Mode Switcher (Vocal Mono | Guitar Poly | Bass Mono)
    float mw = (sw - 8.0f) / 3.0f;
    if (draw_button("tm_vox", {14, y, mw, 22}, "VOCAL", tk.track_mode == TrackMode::VocalMono, COL_CYAN, true, in_insp)) {
        tk.track_mode = TrackMode::VocalMono;
        pending_action_ = "reanalyze_one";
        pending_take_idx_ = session_->selected_take_idx;
    }
    if (draw_button("tm_gtr", {14 + mw + 4.0f, y, mw, 22}, "GTR POLY", tk.track_mode == TrackMode::GuitarPoly, COL_AMBER, true, in_insp)) {
        tk.track_mode = TrackMode::GuitarPoly;
        pending_action_ = "reanalyze_one";
        pending_take_idx_ = session_->selected_take_idx;
    }
    if (draw_button("tm_bass", {14 + 2.0f * (mw + 4.0f), y, mw, 22}, "BASS", tk.track_mode == TrackMode::BassMono, COL_EMERALD, true, in_insp)) {
        tk.track_mode = TrackMode::BassMono;
        pending_action_ = "reanalyze_one";
        pending_take_idx_ = session_->selected_take_idx;
    }
    y += 28.0f;

    bool trigger_instant_render = false;
    const bool is_poly_gtr = (tk.track_mode == TrackMode::GuitarPoly);

    if (!tk.is_guide && tk.track_mode != TrackMode::VocalMono) {
        char plbuf[56];
        if (tk.phase_lock_enabled) {
            std::snprintf(plbuf, sizeof(plbuf), "PHASE LOCK: %+.2fms%s", tk.phase_shift_ms, tk.polarity_inverted ? " INV" : "");
        } else {
            std::snprintf(plbuf, sizeof(plbuf), "SUB-SAMPLE PHASE LOCK: OFF");
        }
        if (draw_button("ph_lock", {14, y, sw, 22}, plbuf, tk.phase_lock_enabled, COL_EMERALD, true, in_insp)) {
            tk.phase_lock_enabled = !tk.phase_lock_enabled;
            trigger_instant_render = true;
        }
        y += 28.0f;
    }

    if (!tk.is_guide) {
        float c_pct = tk.consonant_tightness * 100.0f;
        const char* c_lbl = is_poly_gtr ? "Pick Attack Lock" : "Consonant Lock (T/S/K)";
        if (draw_slider("c_tight", {14, y, sw, 28}, c_lbl, c_pct, 0.0f, 100.0f, "%.0f%%", COL_AMBER, in_insp)) {
            tk.consonant_tightness = c_pct * 0.01f;
            slider_dirty_align_ = true;
        }
        y += 33.0f;

        float v_pct = tk.vowel_tightness * 100.0f;
        const char* v_lbl = is_poly_gtr ? "Chord Sustain Tightness" : "Vowel Pocket Tightness";
        if (draw_slider("v_tight", {14, y, sw, 28}, v_lbl, v_pct, 0.0f, 100.0f, "%.0f%%", COL_CYAN, in_insp)) {
            tk.vowel_tightness = v_pct * 0.01f;
            slider_dirty_align_ = true;
        }
        y += 33.0f;

        if (!is_poly_gtr) {
            if (draw_slider("sib_duck", {14, y, sw, 28}, "Double Sibilant Duck", tk.sibilant_duck_db, -15.0f, 0.0f, "%.1f dB", COL_AMBER, in_insp)) {
                slider_dirty_pitch_ = true;
            }
            y += 33.0f;

            if (draw_slider("breath_tame", {14, y, sw, 28}, "Breath Tamer", tk.breath_gain_db, -24.0f, 0.0f, "%.1f dB", COL_SLATE, in_insp)) {
                slider_dirty_pitch_ = true;
            }
            y += 33.0f;

            std::string tail_lbl = tk.match_guide_tail ? "Match Guide Tail: ON" : "Match Guide Tail: OFF";
            if (draw_button("tail_gate", {14, y, sw, 22}, tail_lbl, tk.match_guide_tail, COL_EMERALD, true, in_insp)) {
                push_undo_snapshot();
                tk.match_guide_tail = !tk.match_guide_tail;
                trigger_instant_render = true;
            }
            y += 28.0f;
        }
    } else if (!is_poly_gtr) {
        if (draw_slider("breath_tame", {14, y, sw, 28}, "Breath Tamer", tk.breath_gain_db, -24.0f, 0.0f, "%.1f dB", COL_SLATE, in_insp)) {
            slider_dirty_pitch_ = true;
        }
        y += 33.0f;
    }

    if (is_poly_gtr) {
        draw_text("DETECTED CHORDS (" + std::to_string(tk.chords.size()) + ")", 14, y, COL_AMBER, true, true);
        y += 18.0f;
        std::string chord_line;
        for (size_t ci = 0; ci < std::min<size_t>(tk.chords.size(), 10); ++ci) {
            if (!chord_line.empty()) chord_line += " · ";
            int tr = ((tk.chords[ci].root_pc + static_cast<int>(std::round(tk.chords[ci].pitch_shift_st))) % 12 + 12) % 12;
            chord_line += chord_symbol(tr, tk.chords[ci].quality);
        }
        if (chord_line.empty()) chord_line = "No chords detected yet";
        draw_text(truncate_to_width(chord_line, sw, true, false), 14, y, COL_TEXT, true, false);
        y += 22.0f;
        draw_text("Tip: Drag green note pills inside any", 14, y, COL_TEXT_DIM, true, false);
        y += 15.0f;
        draw_text("chord to edit single notes (Shift=cents),", 14, y, COL_TEXT_DIM, true, false);
        y += 15.0f;
        draw_text("or drag amber frame to transpose chord.", 14, y, COL_TEXT_DIM, true, false);
        y += 24.0f;
    } else {
        draw_text("HARMONY INTERVAL", 14, y, COL_TEXT_DIM, true, true);
        y += 17.0f;
        static const int32_t HMODES[6] = {HARM_UNISON, HARM_THIRD_UP, HARM_THIRD_DOWN, HARM_FIFTH_UP, HARM_OCTAVE_UP, HARM_OCTAVE_DOWN};
        static const char* HLABELS[6] = {"Uni", "+3rd", "-3rd", "+5th", "+Oct", "-Oct"};
        float pw = (sw - 10.0f) / 3.0f;
        for (int h = 0; h < 6; ++h) {
            int col = h % 3, row = h / 3;
            RectF hr{14 + col * (pw + 5.0f), y + row * 24.0f, pw, 21.0f};
            if (draw_button("hm_" + std::to_string(h), hr, HLABELS[h], tk.harmony_mode == HMODES[h], COL_VIOLET, true, in_insp)) {
                push_undo_snapshot();
                tk.harmony_mode = HMODES[h];
                trigger_instant_render = true;
            }
        }
        y += 52.0f;

        std::string af_lbl = tk.auto_formant_harmony ? "Auto Formant: ON" : "Auto Formant: OFF";
        if (draw_button("auto_formant", {14, y, sw, 22}, af_lbl, tk.auto_formant_harmony, COL_VIOLET, true, in_insp)) {
            push_undo_snapshot();
            tk.auto_formant_harmony = !tk.auto_formant_harmony;
            trigger_instant_render = true;
        }
        y += 28.0f;

        if (draw_slider("p_snap", {14, y, sw, 28}, "Pitch Scale Snap", tk.pitch_correct_pct, 0.0f, 100.0f, "%.0f%%", COL_VIOLET, in_insp)) {
            slider_dirty_pitch_ = true;
        }
        y += 32.0f;

        if (draw_slider("p_drift", {14, y, sw, 28}, "Pitch Drift Smooth", tk.pitch_drift_pct, 0.0f, 100.0f, "%.0f%%", COL_VIOLET, in_insp)) {
            slider_dirty_pitch_ = true;
        }
        y += 32.0f;

        if (draw_slider("p_glide", {14, y, sw, 28}, "Pitch Glide", tk.pitch_transition_pct, 0.0f, 100.0f, "%.0f%%", COL_CYAN, in_insp)) {
            slider_dirty_pitch_ = true;
        }
        y += 32.0f;

        if (draw_slider("v_scale", {14, y, sw, 28}, "Vibrato Scale (0=Flat)", tk.vibrato_scale_pct, 0.0f, 200.0f, "%.0f%%", COL_CYAN, in_insp)) {
            slider_dirty_pitch_ = true;
        }
        y += 32.0f;

        if (draw_slider("v_add", {14, y, sw, 28}, "Add Organic Vibrato", tk.vib_add_depth_c, 0.0f, 60.0f, "%.0f ct", COL_EMERALD, in_insp)) {
            slider_dirty_pitch_ = true;
        }
        y += 32.0f;

        if (draw_slider("formant", {14, y, sw, 28}, "Formant Shift", tk.formant_shift_st, -6.0f, 6.0f, "%+.1f st", COL_VIOLET, in_insp)) {
            slider_dirty_pitch_ = true;
        }
        y += 33.0f;
    }

    draw_slider("t_gain", {14, y, sw * 0.47f, 28}, "Gain", tk.gain_db, -18.0f, 12.0f, "%+.1fdB", COL_EMERALD, in_insp);
    draw_slider("t_pan", {14 + sw * 0.53f, y, sw * 0.47f, 28}, "Pan", tk.pan, -1.0f, 1.0f, "%+.2f", COL_CYAN, in_insp);
    y += 36.0f;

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
        bool in_lanes = lanes_area.contains(mouse_x_, mouse_y_);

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

    // 1B. F4 (MIDI 65) Sweet Ceiling & G4 (MIDI 67) Hard Ceiling reference rails
    {
        float y_f4 = midi_to_y(static_cast<float>(session_->vocal_profile.sweet_ceiling_midi), grid);
        float y_g4 = midi_to_y(static_cast<float>(session_->vocal_profile.hard_ceiling_midi), grid);
        if (y_f4 >= grid.y && y_f4 <= grid.y + grid.h) {
            draw_line(grid.x, y_f4, grid.x + grid.w, y_f4, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.45f}, 1.2f);
            draw_text("F4 SWEET", grid.x + grid.w - 64.0f, y_f4 - 13.0f, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.85f}, true, true);
        }
        if (y_g4 >= grid.y && y_g4 <= grid.y + grid.h) {
            draw_line(grid.x, y_g4, grid.x + grid.w, y_g4, {COL_ROSE.r, COL_ROSE.g, COL_ROSE.b, 0.50f}, 1.2f);
            draw_text("G4 CAP", grid.x + grid.w - 52.0f, y_g4 - 13.0f, {COL_ROSE.r, COL_ROSE.g, COL_ROSE.b, 0.90f}, true, true);
        }
    }

    // 1C. Translucent Target VocalGuide Pitch Rails behind PitchBlobs!
    {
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
                    stroke_rect(std::max(grid.x, gx0), gy - gh * 0.5f,
                                std::max(4.0f, std::min(grid.x + grid.w, gx1) - std::max(grid.x, gx0)), gh,
                                {0.08f, 0.93f, 0.68f, 0.48f}, 1.0f);
                }
            }
        }
    }

    // 2. Ghost overlay of other takes' pitch curves
    if (session_->show_ghost_takes) {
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

        // Precompute overlay bar rects so clicks on buttons never trigger marquee/blob drag!
        RectF snap_guide_btn_r{grid.x + grid.w - 356, grid.y + 8, 114, 24};
        RectF safe_harm_btn_r{grid.x + grid.w - 238, grid.y + 8, 100, 24};
        RectF ghosts_btn_r{grid.x + grid.w - 134, grid.y + 8, 124, 24};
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
        RectF micro_bar_r{grid.x + 10, grid.y + 8,
                          chord_note_bar_visible ? 598.0f : (chord_bar_visible ? 660.0f : 536.0f), 28};
        bool click_on_overlay = (ghosts_btn_r.contains(mouse_x_, mouse_y_) ||
                                 snap_guide_btn_r.contains(mouse_x_, mouse_y_) ||
                                 safe_harm_btn_r.contains(mouse_x_, mouse_y_) ||
                                 ((sel_count > 0 || chord_bar_visible) && micro_bar_r.contains(mouse_x_, mouse_y_)));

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
                float bh = std::max(14.0f, (midi_to_y(bb.anchor_midi - 0.35f, grid) - midi_to_y(bb.anchor_midi + 0.35f, grid)));
                RectF bbr{bx0, by - bh * 0.5f, std::max(8.0f, bx1 - bx0), bh};
                bool sel_br = (bri == selected_breath_idx_);
                bool hov_br = !click_on_overlay && bbr.contains(mouse_x_, mouse_y_);
                float gain_norm = std::clamp((bb.gain_db + 24.0f) / 30.0f, 0.15f, 1.0f);
                fill_rounded_rect(bbr.x, bbr.y, bbr.w, bbr.h, 5.0f,
                                  {0.22f, 0.42f, 0.48f, 0.18f + 0.34f * gain_norm});
                stroke_rect(bbr.x, bbr.y, bbr.w, bbr.h,
                            hov_br ? COL_TEXT : (sel_br ? COL_CYAN : Color4{0.35f, 0.65f, 0.72f, 0.65f}),
                            sel_br ? 1.8f : 1.0f);
                if (bbr.w >= 28.0f) {
                    char blbl[24];
                    std::snprintf(blbl, sizeof(blbl), "BR%+.0f", bb.gain_db);
                    draw_text(blbl, bbr.x + 4.0f, bbr.y + (bbr.h - 12.0f) * 0.5f, COL_TEXT_DIM, true, sel_br);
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
                float bh = std::max(18.0f, (midi_to_y(disp_midi - 0.55f, grid) - midi_to_y(disp_midi + 0.55f, grid)));
                RectF br{bx0, cy - bh * 0.5f, std::max(8.0f, bx1 - bx0), bh};
                blob_rects[bi] = br;

                bool sel_b = b.selected || (bi == selected_blob_idx_);
                bool hov_b = !click_on_overlay && br.contains(mouse_x_, mouse_y_);
                Color4 bc = sel_b ? COL_CYAN : Color4{tk.color_r, tk.color_g, tk.color_b, 1.0f};
                fill_rounded_rect(br.x, br.y, br.w, br.h, 7.0f,
                                  {bc.r * (sel_b ? 0.44f : 0.32f), bc.g * (sel_b ? 0.44f : 0.32f), bc.b * (sel_b ? 0.44f : 0.32f), 0.90f});
                stroke_rect(br.x, br.y, br.w, br.h, hov_b ? COL_TEXT : bc, sel_b ? 2.2f : 1.2f);

                if (br.w > 34.0f) {
                    int nm = static_cast<int>(std::round(disp_midi));
                    char nb[12];
                    std::snprintf(nb, sizeof(nb), "%s%d", note_name_pc(nm), (nm / 12) - 1);
                    draw_text(nb, br.x + 5.0f, br.y + (br.h - 13.0f) * 0.5f, COL_TEXT, true, sel_b);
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
                            // Live single-blob pitch audition on press!
                            if (audio_) {
                                audio_->trigger_blob_preview(session_->selected_take_idx, bi);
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
                        audio_->trigger_blob_preview(session_->selected_take_idx, drag_blob_idx_);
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
            if (selected_chord_note_idx_ >= 0 && selected_chord_note_idx_ < static_cast<int>(cb.notes.size())) {
                auto& cn = cb.notes[selected_chord_note_idx_];
                RectF mb{grid.x + 10, grid.y + 8, 598, 28};
                fill_rounded_rect(mb.x, mb.y, mb.w, mb.h, 5, {0.07f, 0.09f, 0.13f, 0.96f});
                stroke_rect(mb.x, mb.y, mb.w, mb.h, COL_CYAN, 1.2f);
                float live_m = cn.orig_midi + cn.pitch_offset_st + cb.pitch_shift_st;
                int nm = static_cast<int>(std::round(live_m));
                int cents = static_cast<int>(std::round((live_m - static_cast<float>(nm)) * 100.0f));
                char info[128];
                std::snprintf(info, sizeof(info), "NOTE %s%d (%+dc)  Shift %+.2fst  Gain %+.1fdB",
                              note_name_pc(nm), (nm / 12) - 1, cents, cn.pitch_offset_st, cn.gain_db);
                draw_text(truncate_to_width(info, 318.0f, true, true), mb.x + 8, mb.y + 7, COL_TEXT, true, true);
                if (draw_button("cn_snap", {mb.x + 331, mb.y + 4, 62, 20}, "SNAP 0c", false, COL_EMERALD, true)) {
                    push_undo_snapshot();
                    cn.pitch_offset_st = std::round(cn.orig_midi + cn.pitch_offset_st) - cn.orig_midi;
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
                if (draw_button("cn_gm", {mb.x + 397, mb.y + 4, 42, 20}, "-2dB", false, COL_CYAN, true)) {
                    push_undo_snapshot();
                    cn.gain_db = std::clamp(cn.gain_db - 2.0f, -18.0f, 12.0f);
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
                if (draw_button("cn_gp", {mb.x + 443, mb.y + 4, 42, 20}, "+2dB", false, COL_EMERALD, true)) {
                    push_undo_snapshot();
                    cn.gain_db = std::clamp(cn.gain_db + 2.0f, -18.0f, 12.0f);
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
                if (draw_button("cn_mute", {mb.x + 489, mb.y + 4, 52, 20}, cn.muted ? "UNMUTE" : "MUTE", cn.muted, COL_ROSE, true)) {
                    push_undo_snapshot();
                    cn.muted = !cn.muted;
                    refresh_chord_label_from_notes(cb, session_->key_root_pc, session_->scale_kind);
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
                if (draw_button("cn_rst", {mb.x + 545, mb.y + 4, 46, 20}, "RESET", false, COL_AMBER, true)) {
                    push_undo_snapshot();
                    cn.pitch_offset_st = 0.0f; cn.gain_db = 0.0f; cn.muted = false;
                    refresh_chord_label_from_notes(cb, session_->key_root_pc, session_->scale_kind);
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
            } else {
                RectF mb{grid.x + 10, grid.y + 8, 660, 28};
                fill_rounded_rect(mb.x, mb.y, mb.w, mb.h, 5, {0.07f, 0.09f, 0.13f, 0.95f});
                stroke_rect(mb.x, mb.y, mb.w, mb.h, COL_AMBER, 1.1f);
                int live_r = ((cb.root_pc + static_cast<int>(std::round(cb.pitch_shift_st))) % 12 + 12) % 12;
                std::string csym = !cb.display_symbol.empty() ? cb.display_symbol
                                 : format_chord_symbol_aware(live_r, cb.bass_pc, cb.quality, session_->key_root_pc, session_->scale_kind);
                char info[128];
                std::snprintf(info, sizeof(info), "CHORD %s (%zu)  %+.0fst  %+.1fdB",
                              csym.c_str(), cb.notes.size(), cb.pitch_shift_st, cb.gain_db);
                draw_text(truncate_to_width(info, 205.0f, true, true), mb.x + 8, mb.y + 7, COL_TEXT, true, true);
                if (draw_button("cg_tune", {mb.x + 216, mb.y + 4, 54, 20}, "TUNE", false, COL_EMERALD, true)) {
                    push_undo_snapshot();
                    for (auto& cn : cb.notes) {
                        cn.pitch_offset_st = std::round(cn.orig_midi) - cn.orig_midi;
                    }
                    refresh_chord_label_from_notes(cb, session_->key_root_pc, session_->scale_kind);
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
                if (draw_button("cg_maj", {mb.x + 274, mb.y + 4, 38, 20}, "MAJ", cb.quality == 0, COL_CYAN, true)) {
                    push_undo_snapshot();
                    revoice_chord_to_symbol(cb, std::string(note_name_pc(live_r)), session_->key_root_pc, session_->scale_kind);
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
                if (draw_button("cg_min", {mb.x + 316, mb.y + 4, 38, 20}, "MIN", cb.quality == 1, COL_CYAN, true)) {
                    push_undo_snapshot();
                    revoice_chord_to_symbol(cb, std::string(note_name_pc(live_r)) + "m", session_->key_root_pc, session_->scale_kind);
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
                if (draw_button("cg_7", {mb.x + 358, mb.y + 4, 32, 20}, "7", cb.quality == 5, COL_VIOLET, true)) {
                    push_undo_snapshot();
                    revoice_chord_to_symbol(cb, std::string(note_name_pc(live_r)) + "7", session_->key_root_pc, session_->scale_kind);
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
                if (draw_button("cg_sus4", {mb.x + 394, mb.y + 4, 46, 20}, "SUS4", cb.quality == 7, COL_VIOLET, true)) {
                    push_undo_snapshot();
                    revoice_chord_to_symbol(cb, std::string(note_name_pc(live_r)) + "sus4", session_->key_root_pc, session_->scale_kind);
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
                if (draw_button("cg_assign", {mb.x + 444, mb.y + 4, 58, 20}, "ASSIGN", poly_assign_mode_, COL_AMBER, true)) {
                    poly_assign_mode_ = !poly_assign_mode_;
                }
                if (draw_button("cg_m", {mb.x + 506, mb.y + 4, 42, 20}, "-2dB", false, COL_CYAN, true)) {
                    push_undo_snapshot();
                    cb.gain_db = std::clamp(cb.gain_db - 2.0f, -18.0f, 12.0f);
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
                if (draw_button("cg_p", {mb.x + 552, mb.y + 4, 42, 20}, "+2dB", false, COL_EMERALD, true)) {
                    push_undo_snapshot();
                    cb.gain_db = std::clamp(cb.gain_db + 2.0f, -18.0f, 12.0f);
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
                if (draw_button("cg_r", {mb.x + 598, mb.y + 4, 54, 20}, "RESET", false, COL_ROSE, true)) {
                    push_undo_snapshot();
                    cb.pitch_shift_st = 0.0f; cb.gain_db = 0.0f;
                    for (auto& cn : cb.notes) { cn.pitch_offset_st = 0.0f; cn.gain_db = 0.0f; cn.muted = false; }
                    refresh_chord_label_from_notes(cb, session_->key_root_pc, session_->scale_kind);
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
            }
        } else if (tk.track_mode != TrackMode::GuitarPoly && sel_count > 0) {
            RectF mb = micro_bar_r;
            fill_rounded_rect(mb.x, mb.y, mb.w, mb.h, 5, {0.07f, 0.09f, 0.13f, 0.96f});
            stroke_rect(mb.x, mb.y, mb.w, mb.h, COL_CYAN, 1.1f);

            std::string info_str;
            if (sel_count == 1) {
                int idx = selected_blob_idx_;
                if (idx < 0 || idx >= static_cast<int>(tk.blobs.size()) || !tk.blobs[idx].selected) {
                    for (int k = 0; k < static_cast<int>(tk.blobs.size()); ++k) {
                        if (tk.blobs[k].selected) { idx = k; break; }
                    }
                }
                if (idx >= 0 && idx < static_cast<int>(tk.blobs.size())) {
                    const auto& b = tk.blobs[idx];
                    int nm = static_cast<int>(std::round(b.orig_midi + b.pitch_offset_st));
                    char info[96];
                    std::snprintf(info, sizeof(info), "BLOB %s%d  %+.1fst  Vib %.0f%%  %+.1fdB",
                                  note_name_pc(nm), (nm / 12) - 1, b.pitch_offset_st, b.vibrato_scale_pct, b.gain_db);
                    info_str = info;
                }
            } else {
                info_str = std::to_string(sel_count) + " BLOBS SELECTED (Batch Edit)";
            }
            draw_text(truncate_to_width(info_str, 260.0f, true, true), mb.x + 8, mb.y + 7, COL_TEXT, true, true);

            bool did_batch_edit = false;
            float bx = mb.x + 274.0f;
            if (draw_button("bg_snap", {bx, mb.y + 4, 46, 20}, "SNAP", false, COL_VIOLET, true)) {
                push_undo_snapshot();
                for (auto& b : tk.blobs) {
                    if (!b.selected) continue;
                    float tgt = nearest_scale_midi(b.orig_midi + b.pitch_offset_st, session_->key_root_pc, session_->scale_kind);
                    b.pitch_offset_st = std::clamp(tgt - b.orig_midi, -24.0f, 24.0f);
                    b.pitch_snap_pct = 100.0f;
                }
                did_batch_edit = true;
            }
            if (draw_button("bg_flat", {bx + 50, mb.y + 4, 62, 20}, "FLAT VIB", false, COL_CYAN, true)) {
                push_undo_snapshot();
                for (auto& b : tk.blobs) if (b.selected) b.vibrato_scale_pct = 0.0f;
                did_batch_edit = true;
            }
            if (draw_button("bg_m", {bx + 116, mb.y + 4, 42, 20}, "-2dB", false, COL_CYAN, true)) {
                push_undo_snapshot();
                for (auto& b : tk.blobs) if (b.selected) b.gain_db = std::clamp(b.gain_db - 2.0f, -24.0f, 12.0f);
                did_batch_edit = true;
            }
            if (draw_button("bg_p", {bx + 162, mb.y + 4, 42, 20}, "+2dB", false, COL_EMERALD, true)) {
                push_undo_snapshot();
                for (auto& b : tk.blobs) if (b.selected) b.gain_db = std::clamp(b.gain_db + 2.0f, -24.0f, 12.0f);
                did_batch_edit = true;
            }
            if (draw_button("bg_r", {bx + 208, mb.y + 4, 48, 20}, "RESET", false, COL_ROSE, true)) {
                push_undo_snapshot();
                for (auto& b : tk.blobs) {
                    if (!b.selected) continue;
                    b.pitch_offset_st = 0.0f;
                    b.pitch_snap_pct = 0.0f;
                    b.vibrato_scale_pct = 100.0f;
                    b.gain_db = 0.0f;
                }
                did_batch_edit = true;
            }
            if (did_batch_edit) {
                compute_edited_pitch_contour(tk, nullptr, session_->key_root_pc, session_->scale_kind);
                re_render_take_idx_ = session_->selected_take_idx;
                needs_re_render_take_ = true;
            }
        }

        // Top-right Pitch View quick overlay buttons: Snap to Guide + Ceiling-Safe Harmony + Ghosts
        if (draw_button("snap_guide_btn", snap_guide_btn_r, "SNAP TO GUIDE", false, COL_EMERALD, true)) {
            pending_action_ = "snap_to_guide";
        }
        if (draw_button("safe_harm_btn", safe_harm_btn_r, "+ SAFE HARM", false, COL_CYAN, true)) {
            pending_action_ = "dup_safe_harmony";
        }
        if (draw_button("ghost_btn", ghosts_btn_r,
                        session_->show_ghost_takes ? "GHOSTS: ON" : "GHOSTS: OFF",
                        session_->show_ghost_takes, COL_VIOLET, true)) {
            session_->show_ghost_takes = !session_->show_ghost_takes;
        }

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

    const float dock_h = 104.0f;
    const float karaoke_h = 70.0f;
    const float coach_w = std::clamp(area.w * 0.27f, 320.0f, 410.0f);

    RectF dock{area.x, area.y, area.w, dock_h};
    RectF highway{area.x, area.y + dock_h, area.w, std::max(160.0f, area.h - dock_h - karaoke_h)};
    RectF karaoke{area.x, area.y + area.h - karaoke_h, area.w, karaoke_h};

    auto& vg = session_->vocal_guide;
    const double now_beat = audio_ ? audio_->interpolated_song_beat() : 0.0;
    const double bpm = std::max(40.0, session_->bpm);
    const double spb = 60.0 / bpm;

    // Locate latest / active take for the active layer (for compact Take Strip & live audit pill)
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
    // 1. Top 3-Row Variation, Layer, Output, Speed & Take Strip Dock + AKG P120 Coach Pill
    // -----------------------------------------------------------------------
    fill_rect(dock.x, dock.y, dock.w, dock.h, COL_PANEL);
    draw_line(dock.x, dock.y + dock.h, dock.x + dock.w, dock.y + dock.h, COL_BORDER);

    float rx = dock.x + 10.0f;
    float r1y = dock.y + 6.0f;
    float max_left_x = dock.x + dock.w - coach_w - 14.0f;

    // Row 1: Variation Tabs + Guide Synth + Timbre + Hear Lead + Capture Arm + Calibrate + Count-In + Click
    if (vg.variations.empty()) {
        fill_rounded_rect(rx, r1y, 162.0f, 26.0f, 4.0f, COL_CARD);
        draw_text("NO CHART — PUSH VIA NOVA", rx + 7.0f, r1y + 6.0f, COL_TEXT_DIM, true, true);
        rx += 166.0f;
    } else {
        for (size_t vi = 0; vi < vg.variations.size(); ++vi) {
            const auto& v = vg.variations[vi];
            std::string lbl = truncate_to_width(v.name.empty() ? v.id : v.name, 108.0f, true, true);
            float bw = std::clamp(measure_text_w(lbl, true, true) + 16.0f, 56.0f, 120.0f);
            if (rx + bw > max_left_x - 490.0f) break;
            bool act = (v.id == vg.active_variation_id) || (vg.active_variation_id.empty() && vi == 0);
            if (draw_button("var_" + v.id, {rx, r1y, bw, 26.0f}, lbl, act, COL_CYAN, true, !output_picker_open_)) {
                vg.active_variation_id = v.id;
                set_status("Switched Vocal Guide variation -> " + (v.name.empty() ? v.id : v.name));
            }
            rx += bw + 4.0f;
        }
    }

    std::string gsm_lbl = (vg.guide_synth_mode == GuideSynthMode::AutoDuck) ? "GUIDE: AUTO-DUCK"
                        : (vg.guide_synth_mode == GuideSynthMode::AlwaysOn) ? "GUIDE: ON"
                                                                            : "GUIDE: OFF";
    if (draw_button("sg_synth_mode", {rx, r1y, 114.0f, 26.0f}, gsm_lbl,
                    vg.guide_synth_mode != GuideSynthMode::Off, COL_EMERALD, true, !output_picker_open_)) {
        int next = (static_cast<int>(vg.guide_synth_mode) + 1) % 3;
        vg.guide_synth_mode = static_cast<GuideSynthMode>(next);
    }
    rx += 118.0f;

    std::string gst_lbl = (vg.guide_synth_timbre == GuideSynthTimbre::FormantWarm) ? "WARM"
                        : (vg.guide_synth_timbre == GuideSynthTimbre::FormantBright) ? "BRIGHT" : "BELL";
    if (draw_button("sg_timbre", {rx, r1y, 54.0f, 26.0f}, gst_lbl, false, COL_VIOLET, true, !output_picker_open_)) {
        vg.guide_synth_timbre = static_cast<GuideSynthTimbre>((static_cast<int>(vg.guide_synth_timbre) + 1) % 3);
    }
    rx += 58.0f;

    if (draw_button("sg_hear_lead", {rx, r1y, 76.0f, 26.0f}, "HEAR LEAD",
                    vg.hear_lead_on_harmony, COL_CYAN, true, !output_picker_open_)) {
        vg.hear_lead_on_harmony = !vg.hear_lead_on_harmony;
    }
    rx += 80.0f;

    bool armed = audio_ && audio_->capture_armed();
    bool rec_now = audio_ && audio_->is_recording_take();
    if (draw_button("sg_arm", {rx, r1y, 78.0f, 26.0f}, rec_now ? "REC LIVE" : (armed ? "ARMED" : "CAPTURE"),
                    armed || rec_now, COL_ROSE, true, !output_picker_open_)) {
        if (audio_) audio_->set_capture_armed(!armed);
    }
    rx += 82.0f;

    CalibrationState cstate = audio_ ? audio_->calibration_state() : CalibrationState::Idle;
    std::string cal_lbl = "CALIB";
    if (cstate == CalibrationState::Running) {
        cal_lbl = "CALIB...";
    } else if (audio_ && audio_->input_latency_samples() > 0) {
        char cb[24];
        std::snprintf(cb, sizeof(cb), "LAT %.1fms", audio_->last_calibration_ms());
        cal_lbl = cb;
    }
    if (rx + 74.0f <= max_left_x) {
        if (draw_button("sg_calib", {rx, r1y, 74.0f, 26.0f}, cal_lbl,
                        cstate == CalibrationState::Running, COL_AMBER, true, !output_picker_open_)) {
            if (audio_) {
                audio_->start_latency_calibration();
                set_status("Running 3-click hardware ADC loopback latency calibration...");
            }
        }
        rx += 78.0f;
    }

    // Standalone 4-Beat Count-In trigger + Pre-Roll Click ON/OFF toggle
    bool ci_now = audio_ && audio_->is_counting_in();
    if (rx + 70.0f <= max_left_x) {
        if (draw_button("sg_countin", {rx, r1y, 70.0f, 26.0f}, ci_now ? "COUNTING" : "COUNT-IN",
                        ci_now, COL_CYAN, true, !output_picker_open_)) {
            if (audio_) {
                audio_->trigger_standalone_count_in(4);
                set_status("4-beat count-in started — breathe and come in on beat 1!");
            }
        }
        rx += 74.0f;
    }
    bool click_on = audio_ && audio_->pre_roll_click_enabled();
    if (rx + 72.0f <= max_left_x) {
        if (draw_button("sg_click", {rx, r1y, 72.0f, 26.0f}, click_on ? "CLICK ON" : "CLICK OFF",
                        click_on, COL_EMERALD, true, !output_picker_open_)) {
            if (audio_) audio_->set_pre_roll_click_enabled(!click_on);
        }
    }

    // Row 2 (y + 37): Layer Pills + 1-Click Ceiling-Safe `+ HARM -3rd` / `+ DBL L/R` / `+ OOHS`
    float l2x = dock.x + 10.0f;
    float r2y = dock.y + 37.0f;
    struct LayerTab { std::string id; std::string label; };
    std::vector<LayerTab> ltabs;
    if (const VocalVariation* v = vg.active_variation(); v && !v->layers.empty()) {
        for (const auto& l : v->layers) {
            ltabs.push_back({l.id, l.name.empty() ? l.id : l.name});
        }
    } else {
        ltabs = {
            {"lead", "Lead"}, {"double_l", "Double L"}, {"double_r", "Double R"},
            {"harm_lo3", "Harm -3rd"}, {"oohs", "Oohs/Ahs"}
        };
    }
    const float gen_btns_w = 236.0f;
    for (const auto& lt : ltabs) {
        int t_cnt = 0;
        float best_pct = -1.0f;
        for (const auto& tk : session_->takes) {
            if (tk.layer_id == lt.id && !tk.trashed) {
                ++t_cnt;
                if (tk.guide_score.scored_syllables > 0) {
                    best_pct = std::max(best_pct, tk.guide_score.pitch_pct);
                }
            }
        }
        std::string txt = lt.label;
        if (t_cnt > 0) {
            char sb[32];
            if (best_pct >= 0.0f) std::snprintf(sb, sizeof(sb), " (%d·%.0f%%)", t_cnt, best_pct);
            else std::snprintf(sb, sizeof(sb), " (%d)", t_cnt);
            txt += sb;
        }
        float lw = std::clamp(measure_text_w(txt, true, true) + 16.0f, 60.0f, 134.0f);
        if (l2x + lw > max_left_x - gen_btns_w) break;
        bool l_act = (vg.active_layer_id == lt.id);
        Color4 lc = (lt.id == "lead") ? COL_CYAN : (lt.id.find("harm") != std::string::npos ? COL_VIOLET : COL_EMERALD);
        if (draw_button("slayer_" + lt.id, {l2x, r2y, lw, 26.0f}, txt, l_act, lc, true, !output_picker_open_)) {
            vg.active_layer_id = lt.id;
            active_comp_layer_ = lt.id;
            set_status("Active SingGuide layer -> " + lt.label);
        }
        l2x += lw + 4.0f;
    }

    // 1-Click Ceiling-Safe Layer Generators (`+ HARM -3rd`, `+ DBL L/R`, `+ OOHS`)
    float gx = std::max(l2x + 4.0f, max_left_x - gen_btns_w);
    if (gx + 86.0f <= max_left_x) {
        if (draw_button("sg_gen_harm", {gx, r2y, 86.0f, 26.0f}, "+ HARM -3rd", false, COL_VIOLET, true, !output_picker_open_)) {
            pending_gen_layer_role_ = "harm_lo3";
            pending_action_ = "gen_guide_layer";
        }
        gx += 90.0f;
    }
    if (gx + 76.0f <= max_left_x) {
        if (draw_button("sg_gen_dbl", {gx, r2y, 76.0f, 26.0f}, "+ DBL L/R", false, COL_EMERALD, true, !output_picker_open_)) {
            pending_gen_layer_role_ = "double_lr";
            pending_action_ = "gen_guide_layer";
        }
        gx += 80.0f;
    }
    if (gx + 60.0f <= max_left_x) {
        if (draw_button("sg_gen_oohs", {gx, r2y, 60.0f, 26.0f}, "+ OOHS", false, COL_CYAN, true, !output_picker_open_)) {
            pending_gen_layer_role_ = "oohs";
            pending_action_ = "gen_guide_layer";
        }
    }

    // Row 3 (y + 68): Output Device Picker + Guide Volume + Practice Speed (1.0x/0.85x/0.75x) + Compact Take Strip!
    float r3x = dock.x + 10.0f;
    float r3y = dock.y + 68.0f;

    // 3a. Headphone Output Device Picker pill
    std::string act_dev = audio_ ? audio_->active_playback_device() : "Default";
    std::string dev_short = act_dev;
    if (dev_short.find("UMC404HD") != std::string::npos || dev_short.find("U192k") != std::string::npos) {
        dev_short = "UMC404HD";
    } else if (dev_short.size() > 16) {
        dev_short = dev_short.substr(0, 15) + "..";
    }
    std::string out_lbl = "OUT: " + dev_short + (output_picker_open_ ? " ^" : " v");
    output_picker_btn_rect_ = {r3x, r3y, 152.0f, 26.0f};
    if (draw_button("sg_out_dev", output_picker_btn_rect_, out_lbl, output_picker_open_, COL_CYAN, true, true)) {
        output_picker_open_ = !output_picker_open_;
        if (output_picker_open_ && audio_) {
            cached_output_devices_ = audio_->list_playback_devices();
        }
    }
    r3x += 156.0f;

    // 3b. Compact Inline Guide Volume Drag Control (-24..+6 dB)
    {
        float g_db = audio_ ? audio_->guide_gain_db() : vg.guide_gain_db;
        RectF vol_r{r3x, r3y, 126.0f, 26.0f};
        fill_rounded_rect(vol_r.x, vol_r.y, vol_r.w, vol_r.h, 4.0f, COL_CARD);
        stroke_rect(vol_r.x, vol_r.y, vol_r.w, vol_r.h, active_slider_id_ == "sg_guide_vol" ? COL_EMERALD : COL_BORDER, 1.0f);
        if (!output_picker_open_ && vol_r.contains(mouse_x_, mouse_y_) && mouse_just_pressed_) {
            active_slider_id_ = "sg_guide_vol";
        }
        if (active_slider_id_ == "sg_guide_vol" && mouse_down_) {
            float u = std::clamp((mouse_x_ - (vol_r.x + 6.0f)) / std::max(1.0f, vol_r.w - 12.0f), 0.0f, 1.0f);
            g_db = std::round((-24.0f + u * 30.0f) * 2.0f) * 0.5f;
            vg.guide_gain_db = g_db;
            if (audio_) audio_->set_guide_gain_db(g_db);
        }
        float norm = std::clamp((g_db + 24.0f) / 30.0f, 0.0f, 1.0f);
        fill_rounded_rect(vol_r.x + 4.0f, vol_r.y + 17.0f, (vol_r.w - 8.0f), 5.0f, 2.0f, {0.12f, 0.15f, 0.20f, 1.0f});
        fill_rounded_rect(vol_r.x + 4.0f, vol_r.y + 17.0f, (vol_r.w - 8.0f) * norm, 5.0f, 2.0f, COL_EMERALD);
        char vb[32];
        std::snprintf(vb, sizeof(vb), "GUIDE %+.0fdB", g_db);
        draw_text(vb, vol_r.x + 8.0f, vol_r.y + 2.0f, COL_TEXT, true, true);
        r3x += vol_r.w + 4.0f;
    }

    // 3c. Riff-Repeater Practice Speed Pills (1.0x | 0.85x | 0.75x)
    {
        float cur_spd = audio_ ? audio_->practice_speed() : session_->practice_speed;
        static const float SPDS[3] = {1.0f, 0.85f, 0.75f};
        static const char* SLBLS[3] = {"1.0x", "0.85x", "0.75x"};
        for (int si = 0; si < 3; ++si) {
            bool act = (std::fabs(cur_spd - SPDS[si]) < 0.03f);
            float bw = (si == 0) ? 40.0f : 44.0f;
            if (r3x + bw > max_left_x) break;
            if (draw_button("sg_spd_" + std::to_string(si), {r3x, r3y, bw, 26.0f}, SLBLS[si],
                            act, COL_AMBER, true, !output_picker_open_)) {
                session_->practice_speed = SPDS[si];
                if (audio_) audio_->set_practice_speed(SPDS[si]);
                set_status(std::string("Practice speed -> ") + SLBLS[si] + " (standalone Guide Synth tempo)");
            }
            r3x += bw + 3.0f;
        }
        r3x += 4.0f;
    }

    // 3d. Compact Take Strip: Instant Replay (R), ★ Star, ✕ Trash & Live C++ Diction / Vowel / FX-Rack Fit Pill
    if (latest_take_idx >= 0 && latest_take_idx < static_cast<int>(session_->takes.size())) {
        auto& ltk = session_->takes[static_cast<size_t>(latest_take_idx)];
        bool replaying = audio_ && audio_->is_replaying_take();
        if (r3x + 78.0f <= max_left_x) {
            if (draw_button("sg_replay", {r3x, r3y, 78.0f, 26.0f}, replaying ? "STOP [R]" : "REPLAY [R]",
                            replaying, COL_CYAN, true, !output_picker_open_)) {
                pending_take_idx_ = latest_take_idx;
                pending_action_ = replaying ? "stop_replay" : "replay_take";
            }
            r3x += 82.0f;
        }
        if (r3x + 44.0f <= max_left_x) {
            if (draw_button("sg_star", {r3x, r3y, 44.0f, 26.0f}, ltk.starred ? "★ ON" : "★",
                            ltk.starred, COL_AMBER, true, !output_picker_open_)) {
                ltk.starred = !ltk.starred;
                if (ltk.starred) ltk.trashed = false;
                sg_chart_dirty_ = true;
                set_status(ltk.name + (ltk.starred ? " starred ★ (+0.08 Auto-Comp boost)." : " unstarred."));
            }
            r3x += 48.0f;
        }
        if (r3x + 44.0f <= max_left_x) {
            if (draw_button("sg_trash", {r3x, r3y, 44.0f, 26.0f}, ltk.trashed ? "✕ OFF" : "✕",
                            ltk.trashed, COL_ROSE, true, !output_picker_open_)) {
                ltk.trashed = !ltk.trashed;
                if (ltk.trashed) ltk.starred = false;
                sg_chart_dirty_ = true;
                set_status(ltk.name + (ltk.trashed ? " trashed ✕ (excluded from Auto-Comp)." : " restored."));
            }
            r3x += 48.0f;
        }
        if (ltk.vocal_audit.valid && r3x + 96.0f <= max_left_x) {
            float pill_w = max_left_x - r3x;
            char abuf[96];
            std::snprintf(abuf, sizeof(abuf), "DIC %.0f | VOW %.0f | FIT: %s",
                          ltk.vocal_audit.diction_score, ltk.vocal_audit.vowel_score,
                          short_rack_label(ltk.vocal_audit.best_fx_rack).c_str());
            Color4 pc = (ltk.vocal_audit.diction_score >= 75.0f && ltk.vocal_audit.vowel_score >= 75.0f)
                ? COL_EMERALD : ((ltk.vocal_audit.diction_score < 60.0f || ltk.vocal_audit.vowel_score < 60.0f) ? COL_ROSE : COL_AMBER);
            fill_rounded_rect(r3x, r3y, pill_w, 26.0f, 4.0f, {pc.r * 0.16f, pc.g * 0.16f, pc.b * 0.16f, 0.92f});
            stroke_rect(r3x, r3y, pill_w, 26.0f, pc, 1.1f);
            draw_text(truncate_to_width(abuf, pill_w - 12.0f, true, true), r3x + 6.0f, r3y + 6.0f, pc, true, true);
        }
    }

    // Top-Right AKG P120 Mic Coach Pill + Click-to-Reset Traffic-Light Headroom Bar
    VocalLayer* active_layer = vg.active_layer();
    const VocalPhrase* cur_phrase = nullptr;
    const VocalPhrase* next_phrase = nullptr;
    if (active_layer) {
        for (size_t pi = 0; pi < active_layer->phrases.size(); ++pi) {
            const auto& ph = active_layer->phrases[pi];
            double b0 = static_cast<double>((ph.bar - 1) * 4);
            double b1 = b0 + static_cast<double>(std::max(1, ph.bars) * 4);
            if (!ph.syllables.empty()) {
                b0 = std::min(b0, ph.syllables.front().p_center_beat - 0.5);
                b1 = std::max(b1, ph.syllables.back().p_center_beat + ph.syllables.back().duration_beats + 0.5);
            }
            if (now_beat >= b0 && now_beat <= b1) {
                cur_phrase = &ph;
                if (pi + 1 < active_layer->phrases.size()) next_phrase = &active_layer->phrases[pi + 1];
                break;
            }
            if (!cur_phrase && b0 > now_beat) {
                next_phrase = &ph;
                break;
            }
        }
        if (!cur_phrase && !active_layer->phrases.empty()) {
            cur_phrase = &active_layer->phrases[0];
            if (active_layer->phrases.size() > 1) next_phrase = &active_layer->phrases[1];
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

    RectF coach_box{dock.x + dock.w - coach_w - 8.0f, dock.y + 6.0f, coach_w, dock.h - 12.0f};
    fill_rounded_rect(coach_box.x, coach_box.y, coach_box.w, coach_box.h, 6.0f, COL_CARD);
    stroke_rect(coach_box.x, coach_box.y, coach_box.w, coach_box.h,
                hr.state == HeadroomState::Clip ? COL_ROSE : COL_BORDER, hr.state == HeadroomState::Clip ? 1.8f : 1.0f);

    std::string mc_hdr = "AKG P120 · " + mc.distance_in + " · " + mc.angle_deg;
    draw_text(truncate_to_width(mc_hdr, coach_box.w - 110.0f, true, true), coach_box.x + 8.0f, coach_box.y + 5.0f, COL_TEXT, true, true);

    // P120 switch badges (HPF 300Hz, -20dB PAD)
    float sw_x = coach_box.x + coach_box.w - 102.0f;
    fill_rounded_rect(sw_x, coach_box.y + 4.0f, 46.0f, 16.0f, 3.0f,
                      mc.hpf_300hz_on ? Color4{0.0f, 0.35f, 0.42f, 1.0f} : Color4{0.10f, 0.12f, 0.16f, 1.0f});
    draw_text("HPF", sw_x + 11.0f, coach_box.y + 5.0f, mc.hpf_300hz_on ? COL_CYAN : COL_TEXT_DIM, true, true);
    fill_rounded_rect(sw_x + 50.0f, coach_box.y + 4.0f, 46.0f, 16.0f, 3.0f,
                      mc.pad_20db_on ? Color4{0.42f, 0.16f, 0.22f, 1.0f} : Color4{0.10f, 0.12f, 0.16f, 1.0f});
    draw_text("-20dB", sw_x + 55.0f, coach_box.y + 5.0f, mc.pad_20db_on ? COL_ROSE : COL_TEXT_DIM, true, true);

    // Click-to-Reset Peak-Hold Traffic-Light Bar (-48 .. 0 dBFS)
    float bar_x = coach_box.x + 8.0f;
    float bar_y = coach_box.y + 26.0f;
    float bar_w = coach_box.w - 94.0f;
    RectF peak_hit{bar_x - 2.0f, bar_y - 3.0f, coach_box.w - 12.0f, 18.0f};
    bool peak_hov = peak_hit.contains(mouse_x_, mouse_y_);
    if (!output_picker_open_ && peak_hov && mouse_just_pressed_ && audio_) {
        audio_->reset_peak_hold();
        hold_db = audio_->peak_hold_dbfs();
        set_status("Reset AKG P120 peak-hold & clip meter.");
    }
    fill_rounded_rect(bar_x, bar_y, bar_w, 12.0f, 3.0f, {0.06f, 0.07f, 0.10f, 1.0f});
    if (peak_hov) stroke_rect(bar_x, bar_y, bar_w, 12.0f, COL_CYAN, 1.0f);
    float opt_x0 = bar_x + bar_w * ((48.0f - 18.0f) / 48.0f);
    float opt_x1 = bar_x + bar_w * ((48.0f - 6.0f) / 48.0f);
    fill_rect(opt_x0, bar_y + 1.0f, opt_x1 - opt_x0, 10.0f, {0.08f, 0.93f, 0.68f, 0.16f});
    float fill_frac = std::clamp((hold_db + 48.0f) / 48.0f, 0.0f, 1.0f);
    fill_rounded_rect(bar_x, bar_y + 1.0f, bar_w * fill_frac, 10.0f, 2.0f, hr_col);

    char db_buf[32];
    if (hr.state == HeadroomState::Clip) std::snprintf(db_buf, sizeof(db_buf), "CLIP %.1f", hold_db);
    else if (hold_db <= -90.0f) std::snprintf(db_buf, sizeof(db_buf), "-- dBFS");
    else std::snprintf(db_buf, sizeof(db_buf), "%.1f dB", hold_db);
    draw_text(db_buf, bar_x + bar_w + 6.0f, bar_y - 1.0f, hr_col, true, true);

    draw_text(truncate_to_width(mc.technique_cue, coach_box.w - 16.0f, true, false),
              coach_box.x + 8.0f, coach_box.y + 44.0f, COL_TEXT_DIM, true, false);
    std::string sub_hint = peak_hov ? "Click meter bar to reset clip/peak hold"
                                    : "Drag capsules vertically for pitch · Double-click word to edit";
    draw_text(truncate_to_width(sub_hint, coach_box.w - 16.0f, true, false),
              coach_box.x + 8.0f, coach_box.y + 64.0f, peak_hov ? COL_CYAN : COL_SLATE, true, false);

    // -----------------------------------------------------------------------
    // 2. 120 Hz Guitar Hero / Rock Band / SynthV Pitch Highway
    // -----------------------------------------------------------------------
    const float axis_w = 50.0f;
    RectF axis_r{highway.x, highway.y, axis_w, highway.h};
    RectF grid{highway.x + axis_w, highway.y, highway.w - axis_w, highway.h};

    const double win_beats = 8.0;
    const double beat_left = now_beat - 1.5;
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
            target_lo = std::clamp(mn - 3.5f, 36.0f, 60.0f);
            target_hi = std::clamp(std::max(mx + 3.5f, static_cast<float>(session_->vocal_profile.hard_ceiling_midi) + 1.5f),
                                   target_lo + 14.0f, 84.0f);
        }
    }
    if (sg_drag_phrase_idx_ < 0) {
        sing_min_midi_ += (target_lo - sing_min_midi_) * 0.08f;
        sing_max_midi_ += (target_hi - sing_max_midi_) * 0.08f;
    }
    auto sg_midi_to_y = [&](float m) -> float {
        float u = (m - sing_min_midi_) / std::max(1.0f, sing_max_midi_ - sing_min_midi_);
        return grid.y + grid.h * (1.0f - u);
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
                  is_root ? Color4{0.06f, 0.32f, 0.40f, 1.0f} : Color4{0.095f, 0.110f, 0.145f, 1.0f});
        if (m % 12 == 0 || is_root || m == session_->vocal_profile.sweet_ceiling_midi || m == session_->vocal_profile.hard_ceiling_midi) {
            char nb[12];
            std::snprintf(nb, sizeof(nb), "%s%d", note_name_pc(m), (m / 12) - 1);
            Color4 nc = (m == session_->vocal_profile.hard_ceiling_midi) ? COL_ROSE
                      : (m == session_->vocal_profile.sweet_ceiling_midi) ? COL_AMBER
                      : (is_root ? COL_CYAN : COL_TEXT_DIM);
            draw_text(nb, axis_r.x + 8.0f, y_top + (rh - 13.0f) * 0.5f, nc, true, is_root || m >= 65);
        }
    }

    // Vertical beat & bar gridlines
    int first_b = static_cast<int>(std::floor(beat_left));
    int last_b = static_cast<int>(std::ceil(beat_right));
    for (int b = first_b; b <= last_b; ++b) {
        float bx = beat_to_x(static_cast<double>(b));
        bool is_bar = ((b % 4) == 0);
        draw_line(bx, grid.y, bx, grid.y + grid.h,
                  is_bar ? Color4{0.26f, 0.32f, 0.44f, 0.85f} : Color4{0.14f, 0.17f, 0.23f, 0.55f},
                  is_bar ? 1.4f : 1.0f);
        if (is_bar && b >= 0) {
            char bb[16];
            std::snprintf(bb, sizeof(bb), "Bar %d", (b / 4) + 1);
            draw_text(bb, bx + 4.0f, grid.y + 4.0f, COL_TEXT_DIM, true, true);
        }
    }

    // Amber F4 (sweet ceiling) & Coral G4 (hard ceiling) reference rails
    {
        float yf4 = sg_midi_to_y(static_cast<float>(session_->vocal_profile.sweet_ceiling_midi));
        float yg4 = sg_midi_to_y(static_cast<float>(session_->vocal_profile.hard_ceiling_midi));
        if (yf4 >= grid.y && yf4 <= grid.y + grid.h) {
            draw_line(grid.x, yf4, grid.x + grid.w, yf4, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.72f}, 1.6f);
            draw_text("F4 SWEET CEILING", grid.x + grid.w - 118.0f, yf4 - 15.0f, COL_AMBER, true, true);
        }
        if (yg4 >= grid.y && yg4 <= grid.y + grid.h) {
            draw_line(grid.x, yg4, grid.x + grid.w, yg4, {COL_ROSE.r, COL_ROSE.g, COL_ROSE.b, 0.80f}, 1.8f);
            draw_text("G4 HARD CAP", grid.x + grid.w - 92.0f, yg4 - 15.0f, COL_ROSE, true, true);
        }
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

    // Optional Ghost Lead layer dimly behind harmony layers
    if (active_layer && active_layer->id != "lead" && vg.hear_lead_on_harmony) {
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

    // Active Layer P-Center Target Pitch Capsules (with Click-Drag Pitch & Double-Click Inline Lyric Edit!)
    float active_target_midi = 0.0f;
    bool active_target_vib = false;
    bool clicked_edit_box = false;
    if (active_layer) {
        const bool is_whisper = (active_layer->delivery.find("whisper") != std::string::npos ||
                                 active_layer->delivery.find("spoken") != std::string::npos);
        const bool is_cloud = (active_layer->delivery.find("ooh") != std::string::npos ||
                               active_layer->delivery.find("pad") != std::string::npos);
        const bool is_sweep = (active_layer->delivery.find("sweep") != std::string::npos);
        const float px_per_st = grid.h / std::max(1.0f, sing_max_midi_ - sing_min_midi_);
        const float floor_m = static_cast<float>(session_->vocal_profile.floor_midi);
        const float hard_cap = static_cast<float>(session_->vocal_profile.hard_ceiling_midi);

        for (int pi = 0; pi < static_cast<int>(active_layer->phrases.size()); ++pi) {
            auto& ph = active_layer->phrases[static_cast<size_t>(pi)];
            for (int si = 0; si < static_cast<int>(ph.syllables.size()); ++si) {
                auto& sy = ph.syllables[static_cast<size_t>(si)];
                double s0 = sy.p_center_beat;
                double s1 = sy.p_center_beat + std::max(0.08, sy.duration_beats);
                if (s1 < beat_left - 0.5 || s0 > beat_right + 0.5) continue;

                bool is_now = (now_beat >= s0 && now_beat <= s1);
                if (is_now && sy.midi_pitch > 12.0f) {
                    active_target_midi = sy.midi_pitch;
                    active_target_vib = sy.vibrato_target;
                }

                float x0 = beat_to_x(s0);
                float x1 = beat_to_x(s1);
                float cap_w = std::max(14.0f, x1 - x0);
                float midi_draw = (sy.midi_pitch > 12.0f) ? sy.midi_pitch : 57.0f;
                float cy = sg_midi_to_y(midi_draw);
                float cap_h = is_cloud ? 28.0f : (is_whisper ? 16.0f : 22.0f);
                RectF cap_rect{x0, cy - cap_h * 0.5f, cap_w, cap_h};

                bool is_dragging_this = (sg_drag_phrase_idx_ == pi && sg_drag_syl_idx_ == si);
                bool is_editing_this = (sg_edit_lyric_active_ && sg_edit_phrase_idx_ == pi && sg_edit_syl_idx_ == si);

                // Interaction: Double-Click -> Inline Lyric Edit; Click-Drag -> Vertical Semitone Shift
                if (!output_picker_open_ && grid.contains(mouse_x_, mouse_y_)) {
                    if (cap_rect.contains(mouse_x_, mouse_y_) && mouse_double_clicked_) {
                        sg_drag_phrase_idx_ = -1;
                        sg_drag_syl_idx_ = -1;
                        sg_edit_lyric_active_ = true;
                        sg_edit_phrase_idx_ = pi;
                        sg_edit_syl_idx_ = si;
                        sg_edit_buf_ = sy.text;
                        sg_edit_rect_ = {cap_rect.x, cap_rect.y - 2.0f, std::max(cap_rect.w, 108.0f), cap_rect.h + 4.0f};
                        if (window_) SDL_StartTextInput(window_);
                        is_editing_this = true;
                        clicked_edit_box = true;
                    } else if (cap_rect.contains(mouse_x_, mouse_y_) && mouse_just_pressed_ && !sg_edit_lyric_active_) {
                        sg_drag_phrase_idx_ = pi;
                        sg_drag_syl_idx_ = si;
                        sg_drag_start_y_ = mouse_y_;
                        sg_drag_orig_midi_ = midi_draw;
                        is_dragging_this = true;
                    }
                }
                if (is_dragging_this && mouse_down_) {
                    float d_st = std::round((sg_drag_start_y_ - mouse_y_) / std::max(4.0f, px_per_st));
                    float nm = std::clamp(sg_drag_orig_midi_ + d_st, floor_m, hard_cap);
                    if (std::fabs(nm - sy.midi_pitch) > 0.01f) {
                        sy.midi_pitch = nm;
                        midi_draw = nm;
                        cy = sg_midi_to_y(midi_draw);
                        cap_rect.y = cy - cap_h * 0.5f;
                    }
                }
                if (is_editing_this && mouse_just_pressed_ && sg_edit_rect_.contains(mouse_x_, mouse_y_)) {
                    clicked_edit_box = true;
                }

                // Dimmed Pre-Onset Consonant Lead-In Tick (`pre_beat_offset_ms`)
                if (sy.pre_beat_offset_ms > 5.0f) {
                    double lead_beats = (static_cast<double>(sy.pre_beat_offset_ms) * 0.001) / spb;
                    float lx0 = beat_to_x(s0 - lead_beats);
                    float lw = std::max(3.0f, x0 - lx0);
                    fill_rounded_rect(lx0, cy - 4.0f, lw, 8.0f, 2.0f, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.36f});
                    draw_line(x0, cy - cap_h * 0.55f, x0, cy + cap_h * 0.55f, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.85f}, 1.4f);
                    if (!sy.onset_c.empty() && lw > 12.0f) {
                        draw_text(sy.onset_c + "-", lx0, cy - cap_h * 0.5f - 14.0f, {COL_AMBER.r, COL_AMBER.g, COL_AMBER.b, 0.82f}, true, false);
                    }
                }

                Color4 base_c = (sy.midi_pitch >= 66.5f) ? COL_ROSE
                              : (sy.midi_pitch >= 64.5f) ? COL_AMBER
                              : is_cloud ? COL_VIOLET
                              : is_whisper ? COL_SLATE : COL_CYAN;
                float alpha = (is_now || is_dragging_this) ? 0.90f : (is_cloud ? 0.36f : 0.62f);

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
                    if (is_dragging_this && sy.midi_pitch >= 64.5f) {
                        // Flash amber/coral ceiling halo while dragging near F4/G4
                        Color4 hc = (sy.midi_pitch >= 66.5f) ? COL_ROSE : COL_AMBER;
                        fill_rounded_rect(cap_rect.x - 4.0f, cap_rect.y - 4.0f, cap_rect.w + 8.0f, cap_rect.h + 8.0f,
                                          9.0f, {hc.r, hc.g, hc.b, 0.28f});
                    }
                    fill_rounded_rect(cap_rect.x, cap_rect.y, cap_rect.w, cap_rect.h, is_cloud ? 11.0f : 7.0f,
                                      {base_c.r * 0.40f, base_c.g * 0.40f, base_c.b * 0.40f, alpha});
                    stroke_rect(cap_rect.x, cap_rect.y, cap_rect.w, cap_rect.h,
                                (is_now || is_dragging_this) ? COL_TEXT : base_c,
                                (is_now || is_dragging_this) ? 2.2f : 1.3f);

                    if (sy.vibrato_target && cap_w > 24.0f) {
                        glLineWidth(1.5f);
                        glColor4f(COL_TEXT.r, COL_TEXT.g, COL_TEXT.b, 0.45f);
                        glBegin(GL_LINE_STRIP);
                        int steps = std::min(40, static_cast<int>(cap_w / 4.0f));
                        for (int k = 0; k <= steps; ++k) {
                            float u = static_cast<float>(k) / static_cast<float>(std::max(1, steps));
                            glVertex2f(x0 + 4.0f + u * (cap_w - 8.0f), cy + std::sin(u * 18.0f) * 3.5f);
                        }
                        glEnd();
                    }
                }

                if (is_editing_this) {
                    sg_edit_rect_ = {cap_rect.x, cap_rect.y - 2.0f, std::max(cap_rect.w, 114.0f), cap_rect.h + 4.0f};
                    fill_rounded_rect(sg_edit_rect_.x, sg_edit_rect_.y, sg_edit_rect_.w, sg_edit_rect_.h, 5.0f, {0.05f, 0.09f, 0.14f, 0.98f});
                    stroke_rect(sg_edit_rect_.x, sg_edit_rect_.y, sg_edit_rect_.w, sg_edit_rect_.h, COL_CYAN, 2.0f);
                    bool blink = ((SDL_GetTicks() / 420u) & 1u) == 0u;
                    std::string disp = sg_edit_buf_ + (blink ? "|" : "");
                    draw_text(truncate_to_width(disp, sg_edit_rect_.w - 10.0f, true, true),
                              sg_edit_rect_.x + 6.0f, sg_edit_rect_.y + 6.0f, COL_TEXT, true, true);
                } else if (!sy.text.empty()) {
                    draw_text(sy.text, x0 + 6.0f, cy - 7.0f, COL_TEXT, true, sy.stress == 1 || is_now);
                }

                if (is_dragging_this) {
                    int mi = static_cast<int>(std::round(sy.midi_pitch));
                    char db[40];
                    const char* warn = (mi >= 67) ? " G4 CAP" : (mi >= 65 ? " F4 CAP" : "");
                    std::snprintf(db, sizeof(db), "%s%d%s", note_name_pc(mi), (mi / 12) - 1, warn);
                    float dw = measure_text_w(db, true, true) + 12.0f;
                    Color4 dc = (mi >= 67) ? COL_ROSE : (mi >= 65 ? COL_AMBER : COL_CYAN);
                    fill_rounded_rect(x0, cap_rect.y - 22.0f, dw, 18.0f, 4.0f, {0.06f, 0.08f, 0.12f, 0.95f});
                    stroke_rect(x0, cap_rect.y - 22.0f, dw, 18.0f, dc, 1.2f);
                    draw_text(db, x0 + 6.0f, cap_rect.y - 20.0f, dc, true, true);
                } else if (!sy.vowel_mod_hint.empty() && sy.midi_pitch >= 63.5f) {
                    std::string vh = truncate_to_width(sy.vowel_mod_hint, 160.0f, true, false);
                    float vw = measure_text_w(vh, true, false) + 10.0f;
                    fill_rounded_rect(x0, cy - cap_h * 0.5f - 19.0f, vw, 16.0f, 3.0f, {0.22f, 0.14f, 0.04f, 0.92f});
                    stroke_rect(x0, cy - cap_h * 0.5f - 19.0f, vw, 16.0f, COL_AMBER, 1.0f);
                    draw_text(vh, x0 + 5.0f, cy - cap_h * 0.5f - 18.0f, COL_AMBER, true, false);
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
    }
    if (sg_edit_lyric_active_ && mouse_just_pressed_ && !clicked_edit_box) {
        commit_sg_lyric_edit_locked();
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

    pop_clip();

    // -----------------------------------------------------------------------
    // 3. Bottom Karaoke Teleprompter Strip (Current Swept + Next Queued)
    // -----------------------------------------------------------------------
    fill_rect(karaoke.x, karaoke.y, karaoke.w, karaoke.h, {0.072f, 0.084f, 0.114f, 1.0f});
    draw_line(karaoke.x, karaoke.y, karaoke.x + karaoke.w, karaoke.y, COL_BORDER);

    if (cur_phrase) {
        char sec_b[48];
        std::snprintf(sec_b, sizeof(sec_b), "%s · BAR %d", cur_phrase->section.c_str(), cur_phrase->bar);
        fill_rounded_rect(karaoke.x + 12.0f, karaoke.y + 10.0f, 118.0f, 20.0f, 4.0f, {0.06f, 0.22f, 0.28f, 1.0f});
        draw_text(truncate_to_width(sec_b, 108.0f, true, true), karaoke.x + 18.0f, karaoke.y + 12.0f, COL_CYAN, true, true);

        float tx = karaoke.x + 144.0f;
        float ty = karaoke.y + 10.0f;
        if (!cur_phrase->syllables.empty()) {
            for (const auto& sy : cur_phrase->syllables) {
                bool sung = (now_beat >= sy.p_center_beat);
                bool active = (now_beat >= sy.p_center_beat && now_beat <= sy.p_center_beat + sy.duration_beats);
                std::string tok = sy.text + " ";
                Color4 tc = active ? COL_EMERALD : (sung ? COL_CYAN : COL_TEXT);
                float tw = measure_text_w(tok, false, true);
                if (tx + tw < karaoke.x + karaoke.w - 16.0f) {
                    draw_text(tok, tx, ty, tc, false, true);
                    tx += tw;
                }
            }
        } else {
            draw_text(cur_phrase->lyric_display, tx, ty, COL_TEXT, false, true);
        }

        if (next_phrase && !next_phrase->lyric_display.empty()) {
            std::string nl = "NEXT: " + next_phrase->lyric_display;
            draw_text(truncate_to_width(nl, karaoke.w - 160.0f, true, false),
                      karaoke.x + 144.0f, karaoke.y + 40.0f, COL_TEXT_DIM, true, false);
        }
    } else {
        std::string hint = "Load a vocal chart via bin/nova-vocal push or nova-align guide set — then hit PLAY in Bitwig to sing!";
        draw_text(hint, karaoke.x + (karaoke.w - measure_text_w(hint, false, false)) * 0.5f,
                  karaoke.y + 24.0f, COL_TEXT_DIM, false, false);
    }

    // -----------------------------------------------------------------------
    // 4. Floating Headphone Output Device Popover (drawn on top of highway)
    // -----------------------------------------------------------------------
    if (output_picker_open_) {
        std::vector<std::string> opts;
        opts.push_back("Default");
        for (const auto& d : cached_output_devices_) opts.push_back(d);
        const float item_h = 24.0f;
        float pop_w = 320.0f;
        float pop_h = static_cast<float>(opts.size()) * item_h + 10.0f;
        RectF pop{output_picker_btn_rect_.x, output_picker_btn_rect_.y + output_picker_btn_rect_.h + 4.0f, pop_w, pop_h};
        fill_rounded_rect(pop.x, pop.y, pop.w, pop.h, 6.0f, {0.06f, 0.08f, 0.12f, 0.98f});
        stroke_rect(pop.x, pop.y, pop.w, pop.h, COL_CYAN, 1.5f);

        bool clicked_inside_pop = pop.contains(mouse_x_, mouse_y_) || output_picker_btn_rect_.contains(mouse_x_, mouse_y_);
        for (size_t oi = 0; oi < opts.size(); ++oi) {
            RectF ir{pop.x + 5.0f, pop.y + 5.0f + static_cast<float>(oi) * item_h, pop.w - 10.0f, item_h - 2.0f};
            bool is_cur = (opts[oi] == act_dev);
            bool hov = ir.contains(mouse_x_, mouse_y_);
            if (is_cur || hov) {
                fill_rounded_rect(ir.x, ir.y, ir.w, ir.h, 3.0f,
                                  is_cur ? Color4{0.05f, 0.28f, 0.34f, 0.95f} : Color4{0.14f, 0.18f, 0.25f, 0.95f});
            }
            draw_text(truncate_to_width((is_cur ? "* " : "  ") + opts[oi], ir.w - 10.0f, true, is_cur),
                      ir.x + 6.0f, ir.y + 4.0f, is_cur ? COL_CYAN : COL_TEXT, true, is_cur);
            if (hov && mouse_just_pressed_) {
                pending_output_device_ = opts[oi];
                pending_action_ = "select_output_device";
                output_picker_open_ = false;
            }
        }
        if (mouse_just_pressed_ && !clicked_inside_pop) {
            output_picker_open_ = false;
        }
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

    fill_rounded_rect(comp_lane.x + 8, comp_lane.y + 11, 118, 20, 4, {0.05f, 0.24f, 0.19f, 0.95f});
    draw_text("MASTER COMP", comp_lane.x + 16, comp_lane.y + 13, COL_EMERALD, true, true);
    if (draw_button("auto_comp_guide_btn", {comp_lane.x + 132, comp_lane.y + 10, 126, 22}, "AUTO-COMP (GUIDE)", true, COL_EMERALD, true)) {
        pending_action_ = "auto_comp_guide";
    }
    if (draw_button("auto_comp_btn", {comp_lane.x + 264, comp_lane.y + 10, 96, 22}, "AUTO BY BAR", false, COL_CYAN, true)) {
        pending_action_ = "auto_comp";
    }
    if (draw_button("solo_comp_btn", {comp_lane.x + 366, comp_lane.y + 10, 88, 22},
                    session_->comp_solo ? "COMP: SOLO" : "COMP: MIX", session_->comp_solo, COL_AMBER, true)) {
        session_->comp_solo = !session_->comp_solo;
    }

    // Per-Layer Comp Selector Pills (comp_by_layer)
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
        float lx = comp_lane.x + 464.0f;
        for (const auto& lid : layers) {
            float lw = std::clamp(measure_text_w(lid, true, true) + 18.0f, 48.0f, 92.0f);
            if (lx + lw > comp_lane.x + comp_lane.w - 10.0f) break;
            bool is_cur = (active_comp_layer_ == lid);
            if (draw_button("clayer_" + lid, {lx, comp_lane.y + 10.0f, lw, 22.0f}, lid, is_cur, COL_VIOLET, true)) {
                active_comp_layer_ = lid;
                for (const auto& lc : session_->comp_by_layer) {
                    if (lc.layer_id == lid && !lc.slices.empty()) {
                        session_->comp_slices = lc.slices;
                        session_->master_comp_audio = lc.rendered_audio;
                        session_->comp_enabled = lc.comp_enabled;
                        break;
                    }
                }
                set_status("Comping layer: " + lid);
            }
            lx += lw + 4.0f;
        }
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
    bool in_takes = takes_area.contains(mouse_x_, mouse_y_);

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

        // Per-take ★ Star & ✕ Trash toggles right on SwipeComp take headers!
        if (draw_button("comp_star_" + std::to_string(ti), {hx, lane.y + 6.0f, 28.0f, 19.0f}, "★",
                        tk.starred, COL_AMBER, true, in_takes)) {
            tk.starred = !tk.starred;
            if (tk.starred) tk.trashed = false;
            sg_chart_dirty_ = true;
            set_status(tk.name + (tk.starred ? " starred ★ (+0.08 priority in Auto-Comp)." : " unstarred."));
        }
        hx += 32.0f;
        if (draw_button("comp_trash_" + std::to_string(ti), {hx, lane.y + 6.0f, 28.0f, 19.0f}, "✕",
                        tk.trashed, COL_ROSE, true, in_takes)) {
            tk.trashed = !tk.trashed;
            if (tk.trashed) tk.starred = false;
            sg_chart_dirty_ = true;
            set_status(tk.name + (tk.trashed ? " trashed ✕ (skipped by Auto-Comp)." : " restored to Auto-Comp."));
        }
        hx += 34.0f;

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
    fill_rect(0, by, static_cast<float>(win_w_), BOTTOM_BAR_H, COL_PANEL);
    draw_line(0, by, static_cast<float>(win_w_), by, COL_BORDER);

    float rx = static_cast<float>(win_w_) - 318.0f;
    std::string fit_status = truncate_to_width(status_msg_, std::max(80.0f, rx - 24.0f), true, false);
    draw_text(fit_status, 14, by + 8, COL_TEXT, true, false);

    // Right side: CLAP Link badge + Stereo Phase Meter + L/R Level Bars
    bool clink = audio_ && audio_->clap_linked();
    fill_rounded_rect(rx, by + 6, 88, 18, 4, clink ? Color4{0.06f, 0.30f, 0.22f, 1.0f} : COL_CARD);
    draw_text(clink ? "CLAP SYNC" : "STANDALONE", rx + 8, by + 8, clink ? COL_EMERALD : COL_TEXT_DIM, true, true);

    float corr = audio_ ? audio_->phase_corr() : 1.0f;
    char pbuf[32];
    std::snprintf(pbuf, sizeof(pbuf), "PHASE %+.2f", corr);
    draw_text(pbuf, rx + 98, by + 8, corr < 0.0f ? COL_ROSE : COL_EMERALD, true, false);

    float ml = audio_ ? std::clamp(audio_->meter_l(), 0.0f, 1.0f) : 0.0f;
    float mr = audio_ ? std::clamp(audio_->meter_r(), 0.0f, 1.0f) : 0.0f;
    fill_rect(rx + 190, by + 9, 112, 5, {0.14f, 0.17f, 0.22f, 1.0f});
    fill_rect(rx + 190, by + 9, 112 * ml, 5, COL_EMERALD);
    fill_rect(rx + 190, by + 16, 112, 5, {0.14f, 0.17f, 0.22f, 1.0f});
    fill_rect(rx + 190, by + 16, 112 * mr, 5, COL_CYAN);
}

void WorkbenchUI::render_frame() {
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
            if (sg_edit_lyric_active_) commit_sg_lyric_edit_locked();
            output_picker_open_ = false;
            sg_drag_phrase_idx_ = -1;
            sg_drag_syl_idx_ = -1;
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

        // Drag-and-drop highlight overlay
        if (drag_drop_hover_) {
            fill_rect(0, 0, static_cast<float>(win_w_), static_cast<float>(win_h_), {0.0f, 0.85f, 1.0f, 0.12f});
            stroke_rect(8, 8, static_cast<float>(win_w_) - 16, static_cast<float>(win_h_) - 16, COL_CYAN, 3.0f);
            std::string dm = alt_held_ ? "DROP AUDIO FILE AS BACKING INSTRUMENTAL BED"
                                       : "DROP VOCAL / INSTRUMENT TAKES (HOLD ALT FOR BACKING BED)";
            draw_text(dm, (win_w_ - measure_text_w(dm, false, true)) * 0.5f, win_h_ * 0.5f, COL_CYAN, false, true);
        }
    }

    SDL_GL_SwapWindow(window_);

    // Execute deferred heavy actions cleanly outside GL draw
    if (!pending_action_.empty()) {
        std::string act = pending_action_;
        pending_action_.clear();
        if (act == "pull_bitwig") {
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
            std::string new_active;
            {
                std::lock_guard<std::mutex> lk(*sess_mutex_);
                if (pending_gen_layer_role_ == "double_lr") {
                    bool ok_l = generate_ceiling_safe_layer_in_guide(*session_, "double_l");
                    bool ok_r = generate_ceiling_safe_layer_in_guide(*session_, "double_r");
                    ok = ok_l || ok_r;
                    new_active = "double_l";
                } else {
                    ok = generate_ceiling_safe_layer_in_guide(*session_, pending_gen_layer_role_);
                    new_active = pending_gen_layer_role_;
                }
                if (ok && !new_active.empty()) {
                    session_->vocal_guide.active_layer_id = new_active;
                    active_comp_layer_ = new_active;
                }
            }
            if (ok) {
                sg_chart_dirty_ = true;
                set_status("Generated ceiling-safe SingGuide layer (" + pending_gen_layer_role_ + ", <= F4/G4 safe!).");
            } else {
                set_status("Load a Lead VocalGuide chart first before generating harmony/double layers.");
            }
            pending_gen_layer_role_.clear();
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
            if (snap_to_vocal_guide(*session_, ti, 80.0f, 50.0f, 85.0f)) {
                set_status("Snapped " + session_->takes[ti].name + " to Vocal Guide (80% pitch, 85% natural vibrato).");
            } else {
                set_status("Snap to Vocal Guide needs a VocalGuide melody chart & vocal blobs.");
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

    if (needs_re_render_take_) {
        needs_re_render_take_ = false;
        std::lock_guard<std::mutex> lk(*sess_mutex_);
        const Take* g = nullptr;
        for (const auto& t : session_->takes) if (t.is_guide) { g = &t; break; }
        if (re_render_take_idx_ >= 0 && re_render_take_idx_ < static_cast<int>(session_->takes.size())) {
            render_take(session_->takes[re_render_take_idx_], g, session_->key_root_pc, session_->scale_kind);
        }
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

} // namespace nova_align
