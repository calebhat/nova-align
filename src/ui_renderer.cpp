#include "ui_renderer.h"
#include "bitwig_client.h"
#include "dsp_engine.h"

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
        tk.track_mode = infer_track_mode(tk.name);
        std::string err;
        if (load_audio_file_mono_48k(p, tk.raw_audio, &err)) {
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

bool WorkbenchUI::process_event(const SDL_Event& ev) {
    switch (ev.type) {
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

            if (sym == SDLK_SPACE && audio_) {
                audio_->toggle_play();
            } else if (sym == SDLK_1 && session_) {
                session_->view_mode = ViewMode::AlignLanes;
            } else if (sym == SDLK_2 && session_) {
                session_->view_mode = ViewMode::PitchBlobs;
            } else if (sym == SDLK_3 && session_) {
                session_->view_mode = ViewMode::SwipeComp;
                if (session_->comp_slices.empty() && !session_->takes.empty()) {
                    pending_action_ = "auto_comp";
                }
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
    fill_rounded_rect(10, 11, 98, 32, 6, {0.00f, 0.22f, 0.28f, 1.0f});
    stroke_rect(10, 11, 98, 32, COL_CYAN, 1.2f);
    float btw = measure_text_w("NOVA ALIGN", false, true);
    draw_text("NOVA ALIGN", 10.0f + (98.0f - btw) * 0.5f, 18.0f, COL_CYAN, false, true);

    float x = 114.0f;
    // Key/Scale selector pill
    std::string key_lbl = std::string(note_name_pc(session_->key_root_pc)) + " " + scale_name(session_->scale_kind);
    RectF key_r{x, 12, 86, 30};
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
    x += 92.0f;

    // Transport Play / Stop + A/B Bypass
    bool playing = audio_ && audio_->is_playing();
    if (draw_button("play", {x, 12, 50, 30}, playing ? "STOP" : "PLAY", playing, COL_EMERALD, true)) {
        if (audio_) audio_->toggle_play();
    }
    x += 55.0f;

    if (draw_button("bypass", {x, 12, 70, 30}, session_->bypass_processed ? "A/B RAW" : "A/B PROC",
                    session_->bypass_processed, COL_AMBER, true)) {
        session_->bypass_processed = !session_->bypass_processed;
    }
    x += 78.0f;

    // View Switcher (1: Align | 2: Pitch/Chords | 3: Swipe Comp)
    if (draw_button("v1", {x, 12, 72, 30}, "1 ALIGN",
                    session_->view_mode == ViewMode::AlignLanes, COL_CYAN, true)) {
        session_->view_mode = ViewMode::AlignLanes;
    }
    x += 76.0f;
    if (draw_button("v2", {x, 12, 108, 30}, "2 PITCH/CHORD",
                    session_->view_mode == ViewMode::PitchBlobs, COL_VIOLET, true)) {
        session_->view_mode = ViewMode::PitchBlobs;
    }
    x += 112.0f;
    if (draw_button("v3", {x, 12, 100, 30}, "3 SWIPE COMP",
                    session_->view_mode == ViewMode::SwipeComp, COL_EMERALD, true)) {
        session_->view_mode = ViewMode::SwipeComp;
        if (session_->comp_slices.empty() && !session_->takes.empty()) {
            pending_action_ = "auto_comp";
        }
    }
    x += 108.0f;

    // Primary Studio Workflow Actions
    if (draw_button("pull_bw", {x, 12, 92, 30}, "PULL BITWIG", false, COL_CYAN, true)) {
        pending_action_ = "pull_bitwig";
    }
    x += 96.0f;

    if (draw_button("align_all", {x, 12, 78, 30}, "ALIGN ALL", false, COL_EMERALD, true)) {
        pending_action_ = "align_all";
    }
    x += 82.0f;

    if (draw_button("add_harm", {x, 12, 88, 30}, "+ HARMONY", false, COL_VIOLET, true)) {
        pending_action_ = "dup_harmony";
    }
    x += 92.0f;

    bool has_bed = !session_->backing_audio.empty();
    RectF bed_btn{x, 12, 58, 30};
    if (draw_button("add_bed", bed_btn, has_bed ? "BED ON" : "+ BED", has_bed, COL_SLATE, true)) {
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
    x += 62.0f;

    if (draw_button("export_midi", {x, 12, 90, 30}, "EXPORT MIDI", false, COL_VIOLET, true)) {
        pending_action_ = "export_midi";
    }
    x += 94.0f;

    if (draw_button("save_btn", {x, 12, 52, 30}, "SAVE", false, COL_CYAN, true)) {
        pending_action_ = "save_session";
    }

    // Right-aligned Return Path Toggle + Render Back (always pinned cleanly on right!)
    float right_x = std::max(x + 60.0f, static_cast<float>(win_w_) - 225.0f);
    bool dup_mode = (session_->return_mode == ReturnMode::DuplicateTracksWithFX);
    std::string ret_lbl = dup_mode ? "OUT: DUP+FX" : "OUT: REPLACE";
    if (draw_button("ret_mode", {right_x, 12, 104, 30}, ret_lbl, dup_mode, COL_AMBER, true)) {
        session_->return_mode = dup_mode ? ReturnMode::ReplaceInPlace : ReturnMode::DuplicateTracksWithFX;
        set_status(session_->return_mode == ReturnMode::ReplaceInPlace
                   ? "Return Path: Replace in-place on original Bitwig tracks (raw clips muted non-destructively)."
                   : "Return Path: Duplicate original Bitwig tracks preserving all vocal FX layers.");
    }
    if (draw_button("render_back", {right_x + 109.0f, 12, 106, 30}, "RENDER BACK", true, COL_EMERALD, true)) {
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
                          chord_note_bar_visible ? 598.0f : (chord_bar_visible ? 495.0f : 536.0f), 28};
        bool click_on_overlay = (ghosts_btn_r.contains(mouse_x_, mouse_y_) ||
                                 ((sel_count > 0 || chord_bar_visible) && micro_bar_r.contains(mouse_x_, mouse_y_)));

        if (tk.track_mode != TrackMode::GuitarPoly) {
            bool clicked_any_blob = false;
            std::vector<RectF> blob_rects(tk.blobs.size());

            for (int bi = 0; bi < static_cast<int>(tk.blobs.size()); ++bi) {
                auto& b = tk.blobs[bi];
                float bx0 = sample_to_x(static_cast<int64_t>(b.start_frame) * HOP_SAMPLES, grid);
                float bx1 = sample_to_x(static_cast<int64_t>(b.end_frame) * HOP_SAMPLES, grid);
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
                        drag_blob_start_y_ = mouse_y_;
                        if (mouse_y_ < br.y + br.h * 0.25f || mouse_y_ > br.y + br.h * 0.75f) {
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
                                drag_multi_orig_vals_.emplace_back(
                                    k, drag_blob_mode_ == 1 ? tk.blobs[k].pitch_offset_st : tk.blobs[k].vibrato_scale_pct);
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

            // Active pitch / vibrato drag across ALL selected blobs + live semitone pitch audition!
            if (drag_blob_idx_ >= 0 && drag_blob_idx_ < static_cast<int>(tk.blobs.size()) && mouse_down_) {
                float dy = drag_blob_start_y_ - mouse_y_;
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
                std::string sym = chord_symbol(trans_root, cb.quality);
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
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
                if (draw_button("cn_rst", {mb.x + 545, mb.y + 4, 46, 20}, "RESET", false, COL_AMBER, true)) {
                    push_undo_snapshot();
                    cn.pitch_offset_st = 0.0f; cn.gain_db = 0.0f; cn.muted = false;
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
            } else {
                RectF mb{grid.x + 10, grid.y + 8, 495, 28};
                fill_rounded_rect(mb.x, mb.y, mb.w, mb.h, 5, {0.07f, 0.09f, 0.13f, 0.95f});
                stroke_rect(mb.x, mb.y, mb.w, mb.h, COL_AMBER, 1.1f);
                char info[128];
                std::snprintf(info, sizeof(info), "CHORD %s (%zu notes)  Shift %+.0fst  Gain %+.1fdB",
                              chord_symbol(cb.root_pc, cb.quality).c_str(), cb.notes.size(), cb.pitch_shift_st, cb.gain_db);
                draw_text(truncate_to_width(info, 265.0f, true, true), mb.x + 8, mb.y + 7, COL_TEXT, true, true);
                if (draw_button("cg_tune", {mb.x + 276, mb.y + 4, 68, 20}, "TUNE ALL", false, COL_EMERALD, true)) {
                    push_undo_snapshot();
                    for (auto& cn : cb.notes) {
                        cn.pitch_offset_st = std::round(cn.orig_midi) - cn.orig_midi;
                    }
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
                if (draw_button("cg_m", {mb.x + 348, mb.y + 4, 42, 20}, "-2dB", false, COL_CYAN, true)) {
                    push_undo_snapshot();
                    cb.gain_db = std::clamp(cb.gain_db - 2.0f, -18.0f, 12.0f);
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
                if (draw_button("cg_p", {mb.x + 394, mb.y + 4, 42, 20}, "+2dB", false, COL_EMERALD, true)) {
                    push_undo_snapshot();
                    cb.gain_db = std::clamp(cb.gain_db + 2.0f, -18.0f, 12.0f);
                    re_render_take_idx_ = session_->selected_take_idx; needs_re_render_take_ = true;
                }
                if (draw_button("cg_r", {mb.x + 440, mb.y + 4, 48, 20}, "RESET", false, COL_ROSE, true)) {
                    push_undo_snapshot();
                    cb.pitch_shift_st = 0.0f; cb.gain_db = 0.0f;
                    for (auto& cn : cb.notes) { cn.pitch_offset_st = 0.0f; cn.gain_db = 0.0f; cn.muted = false; }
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

        // Top-right Pitch View quick overlay toggle
        if (draw_button("ghost_btn", ghosts_btn_r,
                        session_->show_ghost_takes ? "GHOSTS: ON" : "GHOSTS: OFF",
                        session_->show_ghost_takes, COL_VIOLET, true)) {
            session_->show_ghost_takes = !session_->show_ghost_takes;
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

    fill_rounded_rect(comp_lane.x + 8, comp_lane.y + 11, 134, 20, 4, {0.05f, 0.24f, 0.19f, 0.95f});
    draw_text("MASTER COMP", comp_lane.x + 16, comp_lane.y + 13, COL_EMERALD, true, true);
    if (draw_button("auto_comp_btn", {comp_lane.x + 148, comp_lane.y + 10, 108, 22}, "AUTO PICK BEST", false, COL_EMERALD, true)) {
        pending_action_ = "auto_comp";
    }
    if (draw_button("solo_comp_btn", {comp_lane.x + 262, comp_lane.y + 10, 92, 22},
                    session_->comp_solo ? "COMP: SOLO" : "COMP: MIX", session_->comp_solo, COL_CYAN, true)) {
        session_->comp_solo = !session_->comp_solo;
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

    for (int ti = 0; ti < n_takes; ++ti) {
        const auto& tk = session_->takes[ti];
        float ly = takes_y0 + 2.0f + ti * (lane_h + 4.0f) - comp_scroll_y_;
        if (ly + lane_h < takes_area.y || ly > takes_area.y + takes_area.h) continue;

        RectF lane{takes_area.x + 6.0f, ly, lane_w, lane_h - 4.0f};
        fill_rounded_rect(lane.x, lane.y, lane.w, lane.h, 5.0f, {0.080f, 0.094f, 0.124f, 1.0f});
        stroke_rect(lane.x, lane.y, lane.w, lane.h, COL_BORDER, 1.0f);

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
            if (in_takes && cell.contains(mouse_x_, mouse_y_) && mouse_down_ && !is_winner) {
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
            glColor4f(tk.color_r, tk.color_g, tk.color_b, 0.80f);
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

        std::string lbl = "T" + std::to_string(ti + 1) + " · " + truncate_to_width(tk.name, 145.0f, true, true);
        fill_rounded_rect(lane.x + 8, lane.y + 6, 184, 18, 4, {0.06f, 0.075f, 0.105f, 0.88f});
        draw_text(lbl, lane.x + 14, lane.y + 8, {tk.color_r, tk.color_g, tk.color_b, 1.0f}, true, true);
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
            set_status(r.message);
            view_start_samp_ = 0.0;
            view_end_samp_ = static_cast<double>(std::max<int64_t>(SAMPLE_RATE * 4, total_timeline_samples()));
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
