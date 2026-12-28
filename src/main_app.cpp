#include "audio_preview.h"
#include "bitwig_client.h"
#include "dsp_engine.h"
#include "shared_sync.h"
#include "ui_renderer.h"

#include <SDL3/SDL.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace nova_align;

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out.push_back(c);
    }
    return out;
}

std::string extract_json_string(const std::string& json, const std::string& key) {
    std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return "";
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return "";
    pos = json.find('"', pos + 1);
    if (pos == std::string::npos) return "";
    size_t end = pos + 1;
    std::string out;
    while (end < json.size()) {
        if (json[end] == '\\' && end + 1 < json.size()) {
            out.push_back(json[end + 1]);
            end += 2;
        } else if (json[end] == '"') {
            break;
        } else {
            out.push_back(json[end]);
            ++end;
        }
    }
    return out;
}

int extract_json_int(const std::string& json, const std::string& key, int fallback) {
    std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return fallback;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return fallback;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) ++pos;
    try {
        return std::stoi(json.substr(pos));
    } catch (...) {
        return fallback;
    }
}

// Non-blocking AF_UNIX IPC server (/tmp/nova-align.sock) so NOVA CLI or voice commands
// can pull Bitwig takes, align, comp, save, export MIDI, or render back cleanly!
class AlignIpcServer {
public:
    AlignIpcServer(Session& sess, std::mutex& mtx, WorkbenchUI* ui, AudioPreviewEngine* audio)
        : sess_(sess), mtx_(mtx), ui_(ui), audio_(audio) {}

    ~AlignIpcServer() { stop(); }

    void start() {
        unlink(ALIGN_IPC_SOCK);
        fd_ = socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd_ < 0) return;
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", ALIGN_IPC_SOCK);
        if (bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(fd_, 8) != 0) {
            close(fd_);
            fd_ = -1;
            return;
        }
        fcntl(fd_, F_SETFL, O_NONBLOCK);
        running_.store(true);
        th_ = std::thread([this]() { loop(); });
    }

    void stop() {
        running_.store(false);
        if (th_.joinable()) th_.join();
        if (fd_ >= 0) { close(fd_); fd_ = -1; }
        unlink(ALIGN_IPC_SOCK);
    }

private:
    void loop() {
        while (running_.load()) {
            int cfd = accept(fd_, nullptr, nullptr);
            if (cfd < 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
                continue;
            }
            char buf[8192];
            ssize_t n = read(cfd, buf, sizeof(buf) - 1);
            if (n > 0) {
                buf[n] = '\0';
                std::string cmd(buf);
                std::string reply = handle(cmd);
                ssize_t w = write(cfd, reply.data(), reply.size());
                (void)w;
            }
            close(cfd);
        }
    }

    std::string handle(const std::string& cmd) {
        if (cmd.find("\"ping\"") != std::string::npos || cmd.find("ping") == 0) {
            return "{\"ok\":true,\"app\":\"nova-align\"}\n";
        }
        if (cmd.find("\"status\"") != std::string::npos || cmd.find("status") == 0) {
            std::lock_guard<std::mutex> lk(mtx_);
            std::ostringstream oss;
            oss << "{\"ok\":true,\"takes\":" << sess_.takes.size()
                << ",\"bpm\":" << sess_.bpm
                << ",\"key\":\"" << note_name_pc(sess_.key_root_pc) << " " << scale_name(sess_.scale_kind)
                << "\",\"backing_loaded\":" << (!sess_.backing_audio.empty() ? "true" : "false")
                << ",\"comp_slices\":" << sess_.comp_slices.size()
                << ",\"session_file\":\"" << json_escape(sess_.session_file) << "\""
                << ",\"return_mode\":\""
                << (sess_.return_mode == ReturnMode::ReplaceInPlace ? "replace" : "duplicate_with_fx")
                << "\"}\n";
            return oss.str();
        }
        if (cmd.find("\"pull_bitwig\"") != std::string::npos) {
            std::lock_guard<std::mutex> lk(mtx_);
            auto r = pull_takes_from_bitwig(sess_, true);
            if (ui_) ui_->set_status(r.message);
            return std::string("{\"ok\":") + (r.ok ? "true" : "false") +
                   ",\"tracks\":" + std::to_string(r.tracks_processed) + "}\n";
        }
        if (cmd.find("\"align\"") != std::string::npos) {
            std::lock_guard<std::mutex> lk(mtx_);
            align_and_render_session(sess_, false);
            if (ui_) ui_->set_status("NOVA aligned all takes via IPC.");
            return "{\"ok\":true,\"aligned\":true}\n";
        }
        if (cmd.find("\"comp\"") != std::string::npos) {
            std::lock_guard<std::mutex> lk(mtx_);
            auto_pick_swipe_comp(sess_, 4.0);
            if (ui_) ui_->set_status("Auto-Comp stitched best takes via IPC.");
            return "{\"ok\":true,\"slices\":" + std::to_string(sess_.comp_slices.size()) + "}\n";
        }
        if (cmd.find("\"export_midi\"") != std::string::npos) {
            std::lock_guard<std::mutex> lk(mtx_);
            int ti = extract_json_int(cmd, "take", sess_.selected_take_idx >= 0 ? sess_.selected_take_idx : 0);
            std::string out_path;
            auto r = export_midi_to_bitwig(sess_, ti, &out_path);
            if (ui_) ui_->set_status(r.message);
            return std::string("{\"ok\":") + (r.ok ? "true" : "false") +
                   ",\"path\":\"" + json_escape(out_path) +
                   "\",\"message\":\"" + json_escape(r.message) + "\"}\n";
        }
        if (cmd.find("\"save\"") != std::string::npos) {
            std::lock_guard<std::mutex> lk(mtx_);
            std::string path = extract_json_string(cmd, "path");
            if (path.empty()) path = sess_.session_file;
            if (path.empty()) {
                path = !sess_.project_dir.empty()
                    ? (std::filesystem::path(sess_.project_dir) / "recordings" / "nova-align" / "session.novaalign").string()
                    : "/tmp/nova-align-session.novaalign";
            }
            std::error_code ec;
            if (std::filesystem::path(path).has_parent_path()) {
                std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
            }
            std::string err;
            bool ok = save_session_json(sess_, path, &err);
            if (ok) {
                sess_.session_file = path;
                if (audio_ && audio_->shared_sync()) {
                    std::snprintf(audio_->shared_sync()->session_path,
                                  sizeof(audio_->shared_sync()->session_path), "%s", path.c_str());
                }
                if (ui_) ui_->set_status("Saved session via IPC -> " + std::filesystem::path(path).filename().string());
            }
            return std::string("{\"ok\":") + (ok ? "true" : "false") +
                   ",\"path\":\"" + json_escape(path) + "\"}\n";
        }
        if (cmd.find("\"render_back\"") != std::string::npos) {
            std::lock_guard<std::mutex> lk(mtx_);
            auto r = render_back_to_bitwig(sess_);
            if (ui_) ui_->set_status(r.message);
            return std::string("{\"ok\":") + (r.ok ? "true" : "false") +
                   ",\"tracks\":" + std::to_string(r.tracks_processed) + "}\n";
        }
        return "{\"ok\":false,\"error\":\"unknown command\"}\n";
    }

    Session& sess_;
    std::mutex& mtx_;
    WorkbenchUI* ui_ = nullptr;
    AudioPreviewEngine* audio_ = nullptr;
    int fd_ = -1;
    std::atomic<bool> running_{false};
    std::thread th_;
};

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> initial_wavs;
    std::string session_file;
    std::string backing_file;
    std::string screenshot_align;
    std::string screenshot_pitch;
    std::string screenshot_comp;
    std::string screenshot_guitar;
    bool auto_pull = false;
    bool auto_align = false;
    bool auto_harmony = false;
    bool auto_comp = false;
    bool auto_export_midi = false;
    bool headless_only = false;
    std::string key_override;
    double bpm_override = 0.0;
    int win_w = 1440;
    int win_h = 860;
    double loop_start_sec = -1.0;
    double loop_end_sec = -1.0;
    int select_blobs_n = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--pull-bitwig") auto_pull = true;
        else if (arg == "--align") auto_align = true;
        else if (arg == "--add-harmony") auto_harmony = true;
        else if (arg == "--auto-comp") auto_comp = true;
        else if (arg == "--export-midi") auto_export_midi = true;
        else if (arg == "--headless") headless_only = true;
        else if (arg == "--session" && i + 1 < argc) session_file = argv[++i];
        else if (arg == "--backing" && i + 1 < argc) backing_file = argv[++i];
        else if (arg == "--key" && i + 1 < argc) key_override = argv[++i];
        else if (arg == "--bpm" && i + 1 < argc) {
            try { bpm_override = std::stod(argv[++i]); } catch (...) {}
        } else if (arg == "--width" && i + 1 < argc) {
            try { win_w = std::clamp(std::stoi(argv[++i]), 960, 3840); } catch (...) {}
        } else if (arg == "--height" && i + 1 < argc) {
            try { win_h = std::clamp(std::stoi(argv[++i]), 640, 2160); } catch (...) {}
        } else if (arg == "--loop" && i + 1 < argc) {
            std::string lv = argv[++i];
            size_t col = lv.find(':');
            if (col != std::string::npos) {
                try {
                    loop_start_sec = std::stod(lv.substr(0, col));
                    loop_end_sec = std::stod(lv.substr(col + 1));
                } catch (...) {
                    loop_start_sec = -1.0;
                    loop_end_sec = -1.0;
                }
            }
        } else if (arg == "--select-blobs") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                try { select_blobs_n = std::max(0, std::stoi(argv[++i])); } catch (...) { select_blobs_n = 6; }
            } else {
                select_blobs_n = 6;
            }
        } else if (arg == "--screenshot-align" && i + 1 < argc) screenshot_align = argv[++i];
        else if (arg == "--screenshot-pitch" && i + 1 < argc) screenshot_pitch = argv[++i];
        else if (arg == "--screenshot-comp" && i + 1 < argc) screenshot_comp = argv[++i];
        else if (arg == "--screenshot-guitar" && i + 1 < argc) screenshot_guitar = argv[++i];
        else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: nova-align-app [wav1.wav wav2.wav ...] [--backing bed.wav] [--pull-bitwig] "
                         "[--align] [--add-harmony] [--auto-comp] [--export-midi] [--key F#m] [--bpm 134] "
                         "[--session file.novaalign] [--width 1440] [--height 860] [--loop s0:s1]\n";
            return 0;
        } else {
            initial_wavs.push_back(arg);
        }
    }

    Session session;
    std::mutex sess_mutex;
    sync_session_context_from_nova(session);
    if (!key_override.empty()) parse_key_string(key_override, session.key_root_pc, session.scale_kind);
    if (bpm_override > 30.0) session.bpm = bpm_override;

    if (!session_file.empty()) {
        load_session_json(session, session_file);
        session.session_file = session_file;
    }

    // Headless batch CLI mode (zero GUI, zero SDL window)
    if (headless_only) {
        if (auto_pull) {
            auto r = pull_takes_from_bitwig(session, true);
            std::cout << r.message << "\n";
        }
        for (size_t i = 0; i < initial_wavs.size(); ++i) {
            Take tk;
            tk.id = session.next_take_id++;
            tk.name = std::filesystem::path(initial_wavs[i]).stem().string();
            tk.source_wav_path = initial_wavs[i];
            tk.track_mode = infer_track_mode(tk.name);
            tk.is_guide = (session.takes.empty());
            if (tk.is_guide) {
                tk.sibilant_duck_db = 0.0f;
                tk.breath_gain_db = 0.0f;
                tk.match_guide_tail = false;
            }
            if (load_audio_file_mono_48k(initial_wavs[i], tk.raw_audio)) {
                analyze_take(tk, session.key_root_pc, session.scale_kind);
                session.takes.push_back(std::move(tk));
            }
        }
        if (!backing_file.empty()) {
            load_backing_track(session, backing_file);
        }
        if (auto_harmony && !session.takes.empty()) {
            duplicate_take_as_harmony(session, 0, HARM_THIRD_UP, 0.5f);
        }
        if (auto_align && !session.takes.empty()) {
            align_and_render_session(session, false);
        }
        if (auto_comp && !session.takes.empty()) {
            auto_pick_swipe_comp(session, 4.0);
        }
        if (auto_export_midi && !session.takes.empty()) {
            std::string out_mid;
            auto mr = export_midi_to_bitwig(session, 0, &out_mid);
            std::cout << mr.message << "\n";
            return mr.ok ? 0 : 1;
        }
        auto r = render_back_to_bitwig(session);
        std::cout << r.message << "\n";
        return r.ok ? 0 : 1;
    }

    bool screenshot_mode = (!screenshot_align.empty() || !screenshot_pitch.empty() ||
                            !screenshot_comp.empty() || !screenshot_guitar.empty());
    if (!SDL_Init(SDL_INIT_VIDEO | (screenshot_mode ? 0 : SDL_INIT_AUDIO))) {
        std::cerr << "SDL_Init failed: " << SDL_GetError() << "\n";
        return 1;
    }

    WorkbenchUI ui;
    if (!ui.init(win_w, win_h, screenshot_mode)) {
        std::cerr << "WorkbenchUI init failed: " << SDL_GetError() << "\n";
        SDL_Quit();
        return 1;
    }

    AudioPreviewEngine audio;
    audio.init(!screenshot_mode);
    audio.attach_session(&session, &sess_mutex);
    ui.attach(&session, &sess_mutex, &audio);

    if (!session.session_file.empty() && audio.shared_sync()) {
        std::snprintf(audio.shared_sync()->session_path,
                      sizeof(audio.shared_sync()->session_path), "%s", session.session_file.c_str());
    }

    if (auto_pull) {
        auto r = pull_takes_from_bitwig(session, true);
        ui.set_status(r.message);
    }
    if (!initial_wavs.empty()) {
        ui.load_audio_files(initial_wavs);
    }
    if (!backing_file.empty()) {
        ui.load_backing_file(backing_file);
    }
    if (auto_harmony && !session.takes.empty()) {
        duplicate_take_as_harmony(session, 0, HARM_THIRD_UP, 0.55f);
    }
    if (auto_align && !session.takes.empty()) {
        align_and_render_session(session, false);
        ui.set_status("Aligned & rendered all takes — consonants rigid 1:1, vowels smooth.");
    }
    if (auto_comp && !session.takes.empty()) {
        auto_pick_swipe_comp(session, 4.0);
    }
    if (auto_export_midi && !session.takes.empty()) {
        ui.export_selected_midi();
    }
    if (loop_end_sec > loop_start_sec && loop_start_sec >= 0.0) {
        int64_t s0 = static_cast<int64_t>(std::round(loop_start_sec * SAMPLE_RATE));
        int64_t s1 = static_cast<int64_t>(std::round(loop_end_sec * SAMPLE_RATE));
        audio.set_loop(true, s0, s1);
        session.sel_start_sample = s0;
        session.sel_end_sample = s1;
    }

    // Automated Visual QA screenshot capture mode
    if (screenshot_mode) {
        if (!screenshot_align.empty()) {
            session.view_mode = ViewMode::AlignLanes;
            if (session.takes.size() > 1) session.selected_take_idx = 1;
            ui.render_frame();
            ui.render_frame();
            ui.save_screenshot_png(screenshot_align);
        }
        if (!screenshot_pitch.empty()) {
            session.view_mode = ViewMode::PitchBlobs;
            // Prefer a harmony or vocal take for pitch blob view
            int pick = session.takes.empty() ? -1 : 0;
            for (int i = static_cast<int>(session.takes.size()) - 1; i >= 0; --i) {
                if (session.takes[i].track_mode != TrackMode::GuitarPoly) { pick = i; break; }
            }
            session.selected_take_idx = pick;
            if (pick >= 0 && select_blobs_n > 0) {
                auto& tk = session.takes[pick];
                for (int bi = 0; bi < static_cast<int>(tk.blobs.size()) && bi < select_blobs_n; ++bi) {
                    tk.blobs[bi].selected = true;
                }
            }
            ui.render_frame();
            ui.render_frame();
            ui.save_screenshot_png(screenshot_pitch);
        }
        if (!screenshot_guitar.empty()) {
            session.view_mode = ViewMode::PitchBlobs;
            int pick = -1;
            for (int i = 0; i < static_cast<int>(session.takes.size()); ++i) {
                if (session.takes[i].track_mode == TrackMode::GuitarPoly) { pick = i; break; }
            }
            if (pick >= 0) {
                session.selected_take_idx = pick;
                const auto& gtk = session.takes[pick];
                // Select a rich multi-note chord and zoom to a crisp 12-second window around it
                int best_ci = -1;
                for (int ci = 0; ci < static_cast<int>(gtk.chords.size()); ++ci) {
                    if (gtk.chords[ci].notes.size() >= 3) { best_ci = ci; break; }
                }
                if (best_ci < 0 && !gtk.chords.empty()) best_ci = 0;
                if (best_ci >= 0) {
                    const auto& cb = gtk.chords[best_ci];
                    int ni = cb.notes.size() > 1 ? 1 : (cb.notes.empty() ? -1 : 0);
                    ui.select_chord_note(best_ci, ni);
                    double c_sec = static_cast<double>(cb.start_frame) * HOP_SAMPLES / SAMPLE_RATE;
                    double t0 = std::max(0.0, c_sec - 1.5);
                    ui.set_view_range_sec(t0, t0 + 12.0);
                }
            }
            ui.render_frame();
            ui.render_frame();
            ui.save_screenshot_png(screenshot_guitar);
        }
        if (!screenshot_comp.empty()) {
            if (session.comp_slices.empty() && !session.takes.empty()) {
                auto_pick_swipe_comp(session, 4.0);
            }
            session.view_mode = ViewMode::SwipeComp;
            ui.render_frame();
            ui.render_frame();
            ui.save_screenshot_png(screenshot_comp);
        }
        audio.shutdown();
        ui.shutdown();
        SDL_Quit();
        return 0;
    }

    AlignIpcServer ipc(session, sess_mutex, &ui, &audio);
    ipc.start();

    while (!ui.should_quit()) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            ui.process_event(ev);
        }
        if (auto* shm = audio.shared_sync()) {
            if (shm->open_window_request.exchange(0u) != 0u) {
                SDL_RaiseWindow(ui.window());
            }
        }
        ui.render_frame();
    }

    ipc.stop();
    audio.shutdown();
    ui.shutdown();
    SDL_Quit();
    return 0;
}
