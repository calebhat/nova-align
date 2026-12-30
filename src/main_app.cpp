#include "audio_preview.h"
#include "bitwig_client.h"
#include "dsp_engine.h"
#include "shared_sync.h"
#include "ui_renderer.h"

#include <SDL3/SDL.h>
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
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
        else if (c == '\t') out += "\\t";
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

double extract_json_double(const std::string& json, const std::string& key, double fallback) {
    std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return fallback;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return fallback;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) ++pos;
    try {
        return std::stod(json.substr(pos));
    } catch (...) {
        return fallback;
    }
}

int extract_json_int(const std::string& json, const std::string& key, int fallback) {
    return static_cast<int>(std::llround(extract_json_double(json, key, static_cast<double>(fallback))));
}

bool extract_json_bool(const std::string& json, const std::string& key, bool fallback) {
    std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return fallback;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return fallback;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) ++pos;
    if (json.compare(pos, 4, "true") == 0) return true;
    if (json.compare(pos, 5, "false") == 0) return false;
    return fallback;
}

// Extract balanced JSON object/array substring for `"key": {...}` or `[...]`
std::string extract_json_sub(const std::string& json, const std::string& key) {
    std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return "";
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return "";
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
    if (pos >= json.size() || (json[pos] != '{' && json[pos] != '[')) return "";
    char open_c = json[pos];
    char close_c = (open_c == '{') ? '}' : ']';
    int depth = 0;
    bool in_str = false;
    for (size_t i = pos; i < json.size(); ++i) {
        char c = json[i];
        if (in_str) {
            if (c == '\\') { ++i; continue; }
            if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') { in_str = true; continue; }
        if (c == open_c) ++depth;
        else if (c == close_c) {
            --depth;
            if (depth == 0) return json.substr(pos, i - pos + 1);
        }
    }
    return "";
}

std::vector<std::string> extract_json_str_array(const std::string& json, const std::string& key) {
    std::vector<std::string> out;
    std::string sub = extract_json_sub(json, key);
    if (sub.size() < 2 || sub.front() != '[') return out;
    size_t p = 1;
    while (p < sub.size()) {
        size_t q0 = sub.find('"', p);
        if (q0 == std::string::npos) break;
        size_t q1 = q0 + 1;
        std::string val;
        while (q1 < sub.size() && sub[q1] != '"') {
            if (sub[q1] == '\\' && q1 + 1 < sub.size()) ++q1;
            val.push_back(sub[q1++]);
        }
        out.push_back(val);
        p = q1 + 1;
    }
    return out;
}

int resolve_main_app_bitwig_port() {
    if (const char* env_port = std::getenv("BITWIG_AGENT_PORT"); env_port && env_port[0] != '\0') {
        char* endp = nullptr;
        long v = std::strtol(env_port, &endp, 10);
        if (endp != env_port && *endp == '\0' && v >= 1 && v <= 65535) {
            return static_cast<int>(v);
        }
    }
    return 61172;
}

// Cue Bitwig transport loop over $BITWIG_AGENT_PORT (default 61172) protocol 0.5 NDJSON
void cue_bitwig_transport_loop(double start_beat, double end_beat) {
    if (end_beat <= start_beat) return;
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return;
    struct timeval tv{};
    tv.tv_sec = 2;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(resolve_main_app_bitwig_port()));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close(fd);
        return;
    }
    std::ostringstream req;
    req << std::fixed << std::setprecision(4)
        << "{\"protocol\":\"0.5\",\"id\":\"9101\",\"method\":\"transport.set\",\"params\":{"
        << "\"loopEnabled\":true,\"loop\":{\"start\":" << start_beat
        << ",\"length\":" << (end_beat - start_beat)
        << "},\"position\":" << start_beat << "},\"timeoutMs\":2000}\n";
    std::string payload = req.str();
    ssize_t w = send(fd, payload.data(), payload.size(), MSG_NOSIGNAL);
    (void)w;
    char buf[1024];
    ssize_t r = recv(fd, buf, sizeof(buf), 0);
    (void)r;
    close(fd);
}

void flush_atomic_autosave(Session& sess, std::mutex& mtx) {
    namespace fs = std::filesystem;
    std::string body;
    std::vector<fs::path> targets;
    {
        std::lock_guard<std::mutex> lk(mtx);
        if (sess.takes.empty() && sess.vocal_guide.variations.empty() && sess.backing_path.empty()) return;
        body = serialize_session_v3_json(sess, false);
        const char* home = std::getenv("HOME");
        if (home && home[0] != '\0') {
            targets.push_back(fs::path(home) / ".local" / "state" / "nova-align" / "last-session.novaalign");
        } else {
            targets.push_back(fs::path("/tmp/nova-align-last-session.novaalign"));
        }
        if (!sess.project_dir.empty() && fs::is_directory(sess.project_dir)) {
            targets.push_back(fs::path(sess.project_dir) / "recordings" / "nova-align" / "autosave.novaalign");
        }
        if (!sess.session_file.empty()) {
            fs::path sf = fs::path(sess.session_file).lexically_normal();
            bool dup = false;
            for (const auto& t : targets) {
                if (t.lexically_normal() == sf) { dup = true; break; }
            }
            if (!dup) targets.push_back(sf);
        }
    }
    for (const auto& dest : targets) {
        std::error_code ec;
        fs::create_directories(dest.parent_path(), ec);
        fs::path tmp = dest;
        tmp += ".tmp";
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) continue;
        ofs.write(body.data(), static_cast<std::streamsize>(body.size()));
        ofs.close();
        if (ofs) {
            fs::rename(tmp, dest, ec);
        } else {
            fs::remove(tmp, ec);
        }
    }
}

// Non-blocking AF_UNIX IPC server (/tmp/nova-align.sock) supporting ALL legacy & SingGuide v3 commands!
class AlignIpcServer {
public:
    AlignIpcServer(Session& sess, std::mutex& mtx, WorkbenchUI* ui, AudioPreviewEngine* audio)
        : sess_(sess), mtx_(mtx), ui_(ui), audio_(audio) {}

    ~AlignIpcServer() { stop(); }

    void start() {
        unlink(ALIGN_IPC_SOCK);
        fd_ = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
        if (fd_ < 0) return;
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", ALIGN_IPC_SOCK);
        if (bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(fd_, 8) != 0) {
            close(fd_);
            fd_ = -1;
            return;
        }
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
            int cfd = accept4(fd_, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
            if (cfd < 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                continue;
            }
            struct timeval tv{};
            tv.tv_sec = 2;
            tv.tv_usec = 0;
            setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

            std::string cmd;
            char chunk[8192];
            const auto deadline_r = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
            while (cmd.size() < 1024u * 1024u) {
                ssize_t n = recv(cfd, chunk, sizeof(chunk), 0);
                if (n > 0) {
                    cmd.append(chunk, static_cast<size_t>(n));
                    if (cmd.find('\n') != std::string::npos) break;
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
            if (!cmd.empty()) {
                size_t nl = cmd.find('\n');
                if (nl != std::string::npos) cmd.resize(nl);
                std::string reply = handle(cmd);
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

    void push_shm_after_edit() {
        if (audio_) audio_->sync_state_with_clap_shm(sess_, mtx_, true);
    }

    std::string handle(const std::string& raw) {
        std::string cmd = extract_json_string(raw, "cmd");
        if (cmd.empty()) cmd = extract_json_string(raw, "method");
        if (cmd.empty()) {
            if (raw.find("ping") == 0) cmd = "ping";
            else if (raw.find("status") == 0) cmd = "status";
        }

        if (cmd == "ping") {
            return "{\"ok\":true,\"app\":\"nova-align\"}\n";
        }
        if (cmd == "status") {
            std::lock_guard<std::mutex> lk(mtx_);
            std::ostringstream oss;
            const bool bg_loaded = (!sess_.backing_l.empty() || !sess_.backing_audio.empty());
            const VocalLayer* al = sess_.vocal_guide.active_layer();
            const bool gv_loaded = (al && !al->guide_vocal_audio.empty());
            const std::string gv_path = al ? al->guide_vocal_path : "";
            const std::string gv_src = al ? al->guide_vocal_source : "";
            oss << "{\"ok\":true,\"takes\":" << sess_.takes.size()
                << ",\"bpm\":" << sess_.bpm
                << ",\"key\":\"" << note_name_pc(sess_.key_root_pc) << " " << scale_name(sess_.scale_kind)
                << "\",\"follow_daw_key\":" << (sess_.follow_daw_key ? "true" : "false")
                << ",\"view_mode\":\"" << view_mode_name(sess_.view_mode)
                << "\",\"active_variation_id\":\"" << json_escape(sess_.vocal_guide.active_variation_id)
                << "\",\"active_layer_id\":\"" << json_escape(sess_.vocal_guide.active_layer_id)
                << "\",\"guide_synth_mode\":\"" << guide_synth_mode_name(sess_.vocal_guide.guide_synth_mode)
                << "\",\"guide_synth_timbre\":\"" << guide_synth_timbre_name(sess_.vocal_guide.guide_synth_timbre)
                << "\",\"guide_gain_db\":" << sess_.vocal_guide.guide_gain_db
                << ",\"guide_vocal_loaded\":" << (gv_loaded ? "true" : "false")
                << ",\"guide_vocal_path\":\"" << json_escape(gv_path)
                << "\",\"guide_vocal_source\":\"" << json_escape(gv_src)
                << "\",\"harmony_preview_mode\":\"" << harmony_preview_mode_name(sess_.vocal_guide.harmony_preview_mode)
                << "\",\"cue_tone_enabled\":" << (sess_.vocal_guide.cue_tone_enabled ? "true" : "false")
                << ",\"variations\":" << sess_.vocal_guide.variations.size()
                << ",\"redo_overlays\":" << sess_.vocal_guide.active_redo_overlays.size()
                << ",\"capture_armed\":" << ((audio_ && audio_->capture_armed()) ? "true" : "false")
                << ",\"capture_mode\":\"" << capture_mode_name(sess_.capture_mode) << "\""
                << ",\"any_solo\":" << ([&]() {
                    bool s = sess_.comp_solo;
                    for (const auto& tk : sess_.takes) if (tk.solo) { s = true; break; }
                    return s ? "true" : "false";
                }())
                << ",\"backing_loaded\":" << (bg_loaded ? "true" : "false")
                << ",\"backing_path\":\"" << json_escape(sess_.backing_path)
                << "\",\"backing_start_beat\":" << sess_.backing_start_beat
                << ",\"backing_gain_db\":" << sess_.backing_gain_db
                << ",\"backing_muted\":" << (sess_.backing_muted ? "true" : "false")
                << ",\"comp_slices\":" << sess_.comp_slices.size()
                << ",\"session_file\":\"" << json_escape(sess_.session_file) << "\""
                << ",\"return_mode\":\""
                << (sess_.return_mode == ReturnMode::ReplaceInPlace ? "replace" : "duplicate_with_fx")
                << "\"}\n";
            return oss.str();
        }
        if (cmd == "guide.get") {
            std::lock_guard<std::mutex> lk(mtx_);
            return "{\"ok\":true,\"vocal_guide\":" + serialize_vocal_guide_json(sess_.vocal_guide) + "}\n";
        }
        if (cmd == "guide.set") {
            bool ok = false;
            bool loaded_full_session = false;
            bool want_live_key_resync = false;
            std::string err;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                const std::string prev_hash = compute_active_guide_chart_hash(sess_.vocal_guide);
                // P0-1: support flat vocal_guide, nested guide.vocal_guide, and full nova.align.session.v3 wrappers!
                std::string g_sub = extract_json_sub(raw, "guide");
                std::string vg_sub = extract_json_sub(raw, "vocal_guide");
                if (vg_sub.empty() && !g_sub.empty()) {
                    std::string inner_vg = extract_json_sub(g_sub, "vocal_guide");
                    vg_sub = inner_vg.empty() ? g_sub : inner_vg;
                }
                if (vg_sub.empty()) vg_sub = raw;
                const bool payload_has_overlays = (vg_sub.find("\"active_redo_overlays\"") != std::string::npos);
                // If full session object was sent, parse session metadata safely (preserving loaded stereo backing!)
                if (!g_sub.empty() && g_sub.find("\"vocal_guide\"") != std::string::npos) {
                    ok = deserialize_session_json_str(sess_, g_sub, true, &err);
                    loaded_full_session = ok;
                } else if (raw.find("\"chords_by_bar\"") != std::string::npos || raw.find("\"vocal_profile\"") != std::string::npos) {
                    ok = deserialize_session_json_str(sess_, raw, true, &err);
                    loaded_full_session = ok;
                } else {
                    ok = deserialize_vocal_guide_json_str(sess_.vocal_guide, vg_sub, &err);
                }
                if (ok && !payload_has_overlays) {
                    sess_.vocal_guide.active_redo_overlays.clear();
                }
                const std::string new_hash = compute_active_guide_chart_hash(sess_.vocal_guide);
                if (ok && new_hash != prev_hash) {
                    sess_.vocal_guide.active_redo_overlays.clear();
                    for (auto& tk : sess_.takes) {
                        if (tk.guide_chart_hash.empty() || tk.guide_chart_hash != new_hash) {
                            tk.phrase_audits.clear();
                        }
                    }
                    ++sess_.guide_revision;
                }
                double b = extract_json_double(raw, "bpm", 0.0);
                if (b > 20.0 && b <= 300.0) sess_.bpm = b;
                if (raw.find("\"key_root_pc\"") != std::string::npos) {
                    sess_.key_root_pc = extract_json_int(raw, "key_root_pc", sess_.key_root_pc);
                }
                if (raw.find("\"scale_kind\"") != std::string::npos) {
                    sess_.scale_kind = extract_json_int(raw, "scale_kind", sess_.scale_kind);
                }
                if (raw.find("\"show_lyric_bounce\"") != std::string::npos) {
                    sess_.vocal_guide.show_lyric_bounce = extract_json_bool(raw, "show_lyric_bounce", sess_.vocal_guide.show_lyric_bounce);
                }
                want_live_key_resync = loaded_full_session && sess_.follow_daw_key;
                if (ok && audio_) {
                    audio_->sync_guide_state_from_session(sess_.vocal_guide);
                    audio_->request_guide_voice_reset();
                }
                if (ok && ui_) ui_->set_status("Loaded Vocal Guide via IPC (" + std::to_string(sess_.vocal_guide.variations.size()) + " variation(s)).");
            }
            if (want_live_key_resync) {
                int32_t live_r = 0, live_s = SCALE_MAJOR;
                if (query_bitwig_key(live_r, live_s, 200) ||
                    query_session_context_file_key(live_r, live_s, nullptr)) {
                    std::lock_guard<std::mutex> lk(mtx_);
                    if (sess_.follow_daw_key) {
                        sess_.key_root_pc = live_r;
                        sess_.scale_kind = live_s;
                    }
                }
            }
            if (ok) push_shm_after_edit();
            return std::string("{\"ok\":") + (ok ? "true" : "false") +
                   (err.empty() ? "" : (",\"error\":\"" + json_escape(err) + "\"")) + "}\n";
        }
        if (cmd == "guide.load_audio") {
            std::string path = extract_json_string(raw, "path");
            if (path.empty()) path = extract_json_string(raw, "wav_path");
            std::string lid = extract_json_string(raw, "layer_id");
            if (lid.empty()) lid = extract_json_string(raw, "layer");
            if (lid.empty()) lid = "lead";
            std::string vid = extract_json_string(raw, "variation_id");
            double start_b = extract_json_double(raw, "start_beat", 0.0);
            double wav_bpm = extract_json_double(raw, "bpm", 0.0);
            std::string src = extract_json_string(raw, "source");
            if (src.empty()) src = "user_ref";
            if (path.empty()) return "{\"ok\":false,\"error\":\"missing_path\"}\n";

            // Decode WAV strictly outside mtx_!
            VocalLayer decoded;
            std::string err;
            if (!load_layer_guide_vocal(decoded, path, start_b, wav_bpm, src, &err)) {
                return "{\"ok\":false,\"error\":\"" + json_escape(err.empty() ? "load_failed" : err) + "\"}\n";
            }
            size_t frames = decoded.guide_vocal_audio.size();
            {
                std::lock_guard<std::mutex> lk(mtx_);
                VocalVariation* var = nullptr;
                if (!vid.empty()) {
                    for (auto& v : sess_.vocal_guide.variations) {
                        if (v.id == vid) { var = &v; break; }
                    }
                }
                if (!var) var = sess_.vocal_guide.active_variation();
                if (!var) {
                    VocalVariation nv;
                    nv.id = vid.empty() ? "var_a" : vid;
                    nv.name = "Guide Vocal";
                    nv.source = "user:guide_audio";
                    sess_.vocal_guide.variations.push_back(std::move(nv));
                    var = &sess_.vocal_guide.variations.back();
                    sess_.vocal_guide.active_variation_id = var->id;
                }
                VocalLayer* target = nullptr;
                for (auto& l : var->layers) {
                    if (l.id == lid) { target = &l; break; }
                }
                if (!target) {
                    VocalLayer nl;
                    nl.id = lid;
                    nl.role = lid;
                    nl.name = (lid == "lead") ? "Main Lead" : lid;
                    var->layers.push_back(std::move(nl));
                    target = &var->layers.back();
                }
                target->guide_vocal_path = decoded.guide_vocal_path;
                target->guide_vocal_source = decoded.guide_vocal_source;
                target->guide_vocal_start_beat = decoded.guide_vocal_start_beat;
                target->guide_vocal_bpm = decoded.guide_vocal_bpm;
                target->guide_vocal_audio = std::move(decoded.guide_vocal_audio);
                target->guide_vocal_speed_cached = 1.0f;
                target->guide_vocal_stretched.clear();
                sess_.vocal_guide.guide_synth_timbre = GuideSynthTimbre::SungVocal;
                ++sess_.guide_revision;
                if (audio_) {
                    audio_->sync_guide_state_from_session(sess_.vocal_guide);
                    audio_->request_guide_voice_reset();
                }
                if (ui_) ui_->set_status("Loaded Sung Vocal guide (" + src + ") -> " + std::filesystem::path(path).filename().string());
            }
            push_shm_after_edit();
            std::ostringstream os;
            os << "{\"ok\":true,\"layer_id\":\"" << json_escape(lid)
               << "\",\"source\":\"" << json_escape(src)
               << "\",\"frames\":" << frames
               << ",\"guide_synth_timbre\":\"sung_vocal\"}\n";
            return os.str();
        }
        if (cmd == "backing.load") {
            std::string bpath = extract_json_string(raw, "path");
            if (bpath.empty()) bpath = extract_json_string(raw, "backing_path");
            double start_b = extract_json_double(raw, "start_beat", 0.0);
            float gdb = static_cast<float>(extract_json_double(raw, "gain_db", -6.0));
            if (bpath.empty()) return "{\"ok\":false,\"error\":\"missing_path\"}\n";
            std::string err;
            bool ok = false;
            bool want_auto_key = false;
            std::vector<float> bg_mono_copy;
            size_t frames = 0;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                ok = load_backing_track_stereo(sess_, bpath, start_b, gdb, true, &err);
                frames = sess_.backing_l.size();
                want_auto_key = ok && sess_.follow_daw_key && !sess_.backing_audio.empty();
                if (want_auto_key) bg_mono_copy = sess_.backing_audio;
                if (ok && ui_) ui_->set_status("Loaded stereo track bed -> " + std::filesystem::path(bpath).filename().string());
            }
            if (want_auto_key) {
                int32_t k_root = 0, k_scale = SCALE_MAJOR;
                if (query_bitwig_key(k_root, k_scale, 150) ||
                    query_session_context_file_key(k_root, k_scale, nullptr) ||
                    detect_key_from_audio(bg_mono_copy, SAMPLE_RATE, k_root, k_scale)) {
                    std::lock_guard<std::mutex> lk(mtx_);
                    if (sess_.follow_daw_key) {
                        sess_.key_root_pc = k_root;
                        sess_.scale_kind = k_scale;
                    }
                }
            }
            if (ok) push_shm_after_edit();
            if (!ok) return "{\"ok\":false,\"error\":\"" + json_escape(err.empty() ? "load_failed" : err) + "\"}\n";
            std::ostringstream os;
            os << "{\"ok\":true,\"path\":\"" << json_escape(bpath)
               << "\",\"frames\":" << frames
               << ",\"channels\":2"
               << ",\"start_beat\":" << start_b
               << ",\"gain_db\":" << gdb << "}\n";
            return os.str();
        }
        if (cmd == "backing.set_mix") {
            bool has_en = (raw.find("\"enabled\"") != std::string::npos);
            bool has_mu = (raw.find("\"muted\"") != std::string::npos);
            bool has_gdb = (raw.find("\"gain_db\"") != std::string::npos);
            bool has_sb = (raw.find("\"start_beat\"") != std::string::npos);
            bool muted_out = false;
            float gdb_out = -6.0f;
            double sb_out = 0.0;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (has_en) sess_.backing_muted = !extract_json_bool(raw, "enabled", true);
                else if (has_mu) sess_.backing_muted = extract_json_bool(raw, "muted", false);
                if (has_gdb) sess_.backing_gain_db = std::clamp(static_cast<float>(extract_json_double(raw, "gain_db", sess_.backing_gain_db)), -36.0f, 12.0f);
                if (has_sb) sess_.backing_start_beat = extract_json_double(raw, "start_beat", sess_.backing_start_beat);
                muted_out = sess_.backing_muted;
                gdb_out = sess_.backing_gain_db;
                sb_out = sess_.backing_start_beat;
            }
            push_shm_after_edit();
            std::ostringstream os;
            os << "{\"ok\":true,\"enabled\":" << (!muted_out ? "true" : "false")
               << ",\"muted\":" << (muted_out ? "true" : "false")
               << ",\"gain_db\":" << gdb_out
               << ",\"start_beat\":" << sb_out << "}\n";
            return os.str();
        }
        if (cmd == "guide.from_audio") {
            std::string wav_path = extract_json_string(raw, "wav_path");
            if (wav_path.empty()) wav_path = extract_json_string(raw, "path");
            double start_beat = extract_json_double(raw, "start_beat", -1.0);
            double bpm_override = extract_json_double(raw, "bpm", -1.0);
            bool keep_lyrics = extract_json_bool(raw, "keep_lyrics", true);
            bool snap_scale = extract_json_bool(raw, "snap_to_scale", true);
            bool overwrite_in_place = extract_json_bool(raw, "overwrite_in_place", false);
            std::string align_mode = extract_json_string(raw, "align_lyrics");
            if (align_mode.empty()) align_mode = "auto";
            std::string target_vid = extract_json_string(raw, "target_variation_id");
            if (target_vid.empty()) target_vid = extract_json_string(raw, "variation_id");
            int take_idx = extract_json_int(raw, "take", -1);

            std::vector<float> audio_buf;
            std::string err;
            if (!wav_path.empty()) {
                if (!load_audio_file_mono_48k(wav_path, audio_buf, &err)) {
                    return "{\"ok\":false,\"error\":\"" + json_escape(err.empty() ? "wav_load_failed" : err) + "\"}\n";
                }
            }

            // Snapshot audio/lyrics & session parameters under a brief lock, then run any optional external CTC aligner OUTSIDE mtx_!
            VocalLayer existing_lead_copy;
            bool has_existing_lead = false;
            double eff_start_beat = start_beat;
            double eff_bpm = 128.0;
            int32_t eff_key = 0;
            int32_t eff_scale = SCALE_MINOR;
            VocalProfile prof_copy;
            std::string ctc_wav_path = wav_path;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                prof_copy = sess_.vocal_profile;
                if (audio_buf.empty()) {
                    int pick = take_idx;
                    if (pick < 0 || pick >= static_cast<int>(sess_.takes.size())) {
                        pick = sess_.selected_take_idx;
                    }
                    if (pick < 0 || pick >= static_cast<int>(sess_.takes.size())) {
                        for (int ti = static_cast<int>(sess_.takes.size()) - 1; ti >= 0; --ti) {
                            if (!sess_.takes[static_cast<size_t>(ti)].raw_audio.empty() &&
                                !sess_.takes[static_cast<size_t>(ti)].trashed) {
                                pick = ti;
                                break;
                            }
                        }
                    }
                    if (pick >= 0 && pick < static_cast<int>(sess_.takes.size())) {
                        audio_buf = sess_.takes[static_cast<size_t>(pick)].raw_audio;
                        if (ctc_wav_path.empty()) ctc_wav_path = sess_.takes[static_cast<size_t>(pick)].source_wav_path;
                        if (eff_start_beat < 0.0) eff_start_beat = sess_.timeline_start_beat;
                    }
                }
                if (eff_start_beat < 0.0) eff_start_beat = sess_.timeline_start_beat;
                eff_bpm = (bpm_override > 20.0) ? bpm_override : std::max(40.0, sess_.bpm);
                eff_key = sess_.key_root_pc;
                eff_scale = sess_.scale_kind;
                if (keep_lyrics) {
                    std::string lookup_vid = target_vid.empty() ? sess_.vocal_guide.active_variation_id : target_vid;
                    if (const VocalLayer* el = sess_.vocal_guide.find_layer(lookup_vid, "lead")) {
                        existing_lead_copy = *el;
                        has_existing_lead = !existing_lead_copy.phrases.empty();
                    }
                }
            }
            if (audio_buf.empty()) {
                return "{\"ok\":false,\"error\":\"no_audio_source\"}\n";
            }

            AudioToGuideOptions opts;
            opts.start_beat = eff_start_beat;
            opts.bpm = eff_bpm;
            opts.key_root_pc = eff_key;
            opts.scale_kind = eff_scale;
            opts.snap_to_scale = snap_scale;
            opts.map_existing_lyrics = keep_lyrics;
            opts.fold_to_vocal_profile = true;
            opts.profile_floor_midi = prof_copy.floor_midi;
            opts.profile_soft_ceiling_midi = (prof_copy.volume_preference == "house_friendly_moderate")
                ? std::min(prof_copy.sweet_ceiling_midi, prof_copy.moderate_ceiling_midi)
                : prof_copy.sweet_ceiling_midi;
            opts.profile_hard_ceiling_midi = prof_copy.belt_ceiling_midi;

            // Parse optional caller-supplied word_timings array [{"word":"...","start_beat":...,"end_beat":...}]
            {
                std::string wt_sub = extract_json_sub(raw, "word_timings");
                if (!wt_sub.empty() && wt_sub.front() == '[') {
                    size_t pos = 0;
                    while ((pos = wt_sub.find('{', pos)) != std::string::npos) {
                        size_t end_o = wt_sub.find('}', pos);
                        if (end_o == std::string::npos) break;
                        std::string item = wt_sub.substr(pos, end_o - pos + 1);
                        ExternalWordTiming et;
                        et.word = extract_json_string(item, "word");
                        et.start_beat = extract_json_double(item, "start_beat", eff_start_beat);
                        et.end_beat = extract_json_double(item, "end_beat", et.start_beat + 0.25);
                        et.section = extract_json_string(item, "section");
                        et.phrase_idx = extract_json_int(item, "phrase_idx", -1);
                        if (!et.word.empty()) opts.external_word_timings.push_back(std::move(et));
                        pos = end_o + 1;
                    }
                }
            }

            // Optional local CTC forced alignment (MMS_FA) runs outside mtx_, falling back cleanly to C++ DP!
            if (keep_lyrics && has_existing_lead && opts.external_word_timings.empty() && align_mode != "dp") {
                std::string tmp_wav;
                std::string use_wav = ctc_wav_path;
                if (use_wav.empty() || !std::filesystem::exists(use_wav)) {
                    tmp_wav = "/tmp/nova-align-ctc-audio-" + std::to_string(getpid()) + ".wav";
                    if (save_wav_24bit_48k(tmp_wav, audio_buf)) use_wav = tmp_wav;
                }
                if (!use_wav.empty()) {
                    double dur_b = (static_cast<double>(audio_buf.size()) / static_cast<double>(SAMPLE_RATE)) * (eff_bpm / 60.0);
                    std::string eng;
                    run_optional_ctc_word_aligner(use_wav, existing_lead_copy, eff_start_beat, eff_bpm,
                                                  opts.external_word_timings, &eng, dur_b);
                }
                if (!tmp_wav.empty()) {
                    std::error_code ec;
                    std::filesystem::remove(tmp_wav, ec);
                }
            }

            // Run DSP transcription outside mtx_ (zero UI/audio lock contention!)
            AudioToGuideResult res = convert_audio_to_vocal_guide_layer(
                audio_buf, opts, has_existing_lead ? &existing_lead_copy : nullptr);
            std::string resolved_vid;
            if (res.ok) {
                std::lock_guard<std::mutex> lk(mtx_);
                VocalVariation* var = nullptr;
                if (overwrite_in_place && !target_vid.empty()) {
                    for (auto& v : sess_.vocal_guide.variations) {
                        if (v.id == target_vid) { var = &v; break; }
                    }
                } else if (overwrite_in_place) {
                    var = sess_.vocal_guide.active_variation();
                } else {
                    for (auto& v : sess_.vocal_guide.variations) {
                        if (v.id == "from_live_vocals" || v.source == "user:from_audio") {
                            var = &v;
                            break;
                        }
                    }
                }
                if (!var) {
                    VocalVariation nv;
                    nv.id = (overwrite_in_place && !target_vid.empty()) ? target_vid : "from_live_vocals";
                    nv.name = "From Live Vocals";
                    nv.source = "user:from_audio";
                    sess_.vocal_guide.variations.push_back(std::move(nv));
                    var = &sess_.vocal_guide.variations.back();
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
                sess_.vocal_guide.active_variation_id = var->id;
                sess_.vocal_guide.active_layer_id = "lead";
                ++sess_.guide_revision;
                if (audio_) {
                    audio_->sync_guide_state_from_session(sess_.vocal_guide);
                    audio_->request_guide_voice_reset();
                }
                resolved_vid = var->id;
                if (ui_) ui_->set_status(res.message);
            }
            if (res.ok) push_shm_after_edit();
            std::ostringstream os;
            os << "{\"ok\":" << (res.ok ? "true" : "false")
               << ",\"notes\":" << res.notes_detected
               << ",\"phrases\":" << res.phrases_created
               << ",\"lyrics_mapped\":" << res.lyrics_mapped
               << ",\"align_engine\":\"" << json_escape(res.align_engine)
               << "\",\"variation_id\":\"" << json_escape(resolved_vid)
               << "\",\"message\":\"" << json_escape(res.message) << "\"}\n";
            return os.str();
        }
        if (cmd == "guide.upsert_variation") {
            std::string sub = extract_json_sub(raw, "variation");
            if (sub.empty()) sub = raw;
            VocalGuide tmp;
            std::string wrapped = "{\"variations\":[" + sub + "]}";
            if (!deserialize_vocal_guide_json_str(tmp, wrapped) || tmp.variations.empty()) {
                return "{\"ok\":false,\"error\":\"invalid_variation\"}\n";
            }
            VocalVariation v_in = std::move(tmp.variations[0]);
            std::string vid = v_in.id;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                bool found = false;
                for (auto& existing : sess_.vocal_guide.variations) {
                    if (existing.id == vid) { existing = std::move(v_in); found = true; break; }
                }
                if (!found) sess_.vocal_guide.variations.push_back(std::move(v_in));
                if (sess_.vocal_guide.active_variation_id.empty()) sess_.vocal_guide.active_variation_id = vid;
                if (ui_) ui_->set_status("Upserted vocal variation '" + vid + "'.");
            }
            push_shm_after_edit();
            return "{\"ok\":true,\"variation_id\":\"" + json_escape(vid) + "\"}\n";
        }
        if (cmd == "guide.upsert_layer") {
            std::string sub = extract_json_sub(raw, "layer");
            if (sub.empty()) sub = raw;
            std::string vid = extract_json_string(raw, "variation_id");
            VocalGuide tmp;
            std::string wrapped = "{\"variations\":[{\"id\":\"tmp\",\"layers\":[" + sub + "]}]}";
            if (!deserialize_vocal_guide_json_str(tmp, wrapped) || tmp.variations.empty() || tmp.variations[0].layers.empty()) {
                return "{\"ok\":false,\"error\":\"invalid_layer\"}\n";
            }
            VocalLayer l_in = std::move(tmp.variations[0].layers[0]);
            std::string lid = l_in.id;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                VocalVariation* target = nullptr;
                for (auto& v : sess_.vocal_guide.variations) {
                    if (!vid.empty() && v.id == vid) { target = &v; break; }
                }
                if (!target) target = sess_.vocal_guide.active_variation();
                if (!target) {
                    sess_.vocal_guide.variations.push_back(VocalVariation{vid.empty() ? "var_a" : vid, "Variation A", "ai:nova", {}, {}, {}});
                    target = &sess_.vocal_guide.variations.back();
                }
                bool found = false;
                for (auto& l : target->layers) {
                    if (l.id == lid) { l = std::move(l_in); found = true; break; }
                }
                if (!found) target->layers.push_back(std::move(l_in));
                if (ui_) ui_->set_status("Upserted vocal layer '" + lid + "'.");
            }
            push_shm_after_edit();
            return "{\"ok\":true,\"layer_id\":\"" + json_escape(lid) + "\"}\n";
        }
        if (cmd == "guide.patch_phrase") {
            std::string pid = extract_json_string(raw, "phrase_id");
            if (pid.empty()) pid = extract_json_string(raw, "id");
            std::string new_lyric = extract_json_string(raw, "lyric_display");
            std::string sub_ph = extract_json_sub(raw, "phrase");
            bool patched = false;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                VocalPhrase replacement;
                bool has_full_ph = false;
                if (!sub_ph.empty()) {
                    VocalGuide tmp;
                    std::string wrapped = "{\"variations\":[{\"id\":\"t\",\"layers\":[{\"id\":\"t\",\"phrases\":[" + sub_ph + "]}]}]}";
                    if (deserialize_vocal_guide_json_str(tmp, wrapped) && !tmp.variations.empty() &&
                        !tmp.variations[0].layers.empty() && !tmp.variations[0].layers[0].phrases.empty()) {
                        replacement = std::move(tmp.variations[0].layers[0].phrases[0]);
                        has_full_ph = true;
                        if (pid.empty()) pid = replacement.id;
                    }
                }
                for (auto& v : sess_.vocal_guide.variations) {
                    for (auto& l : v.layers) {
                        for (auto& ph : l.phrases) {
                            if (ph.id == pid) {
                                if (has_full_ph) {
                                    if (!replacement.lyric_display.empty()) ph.lyric_display = replacement.lyric_display;
                                    if (!replacement.syllables.empty()) ph.syllables = replacement.syllables;
                                    if (!replacement.section.empty()) ph.section = replacement.section;
                                    if (!replacement.contour.empty()) ph.contour = replacement.contour;
                                }
                                if (!new_lyric.empty()) ph.lyric_display = new_lyric;
                                patched = true;
                                break;
                            }
                        }
                        if (patched) break;
                    }
                    if (patched) break;
                }
                if (patched && ui_) ui_->set_status("Patched phrase '" + pid + "' live via IPC.");
            }
            if (patched) push_shm_after_edit();
            return std::string("{\"ok\":") + (patched ? "true" : "false") +
                   ",\"phrase_id\":\"" + json_escape(pid) + "\"}\n";
        }
        if (cmd == "guide.select") {
            std::string vid = extract_json_string(raw, "variation_id");
            std::string lid = extract_json_string(raw, "layer_id");
            std::string vm = extract_json_string(raw, "view_mode");
            if (vm.empty()) vm = extract_json_string(raw, "active_view");
            std::string gsm = extract_json_string(raw, "guide_synth_mode");
            std::string gst = extract_json_string(raw, "guide_synth_timbre");
            std::string hpm = extract_json_string(raw, "harmony_preview_mode");
            std::string ctm = extract_json_string(raw, "cue_tone_mode");
            bool has_cte = (raw.find("\"cue_tone_enabled\"") != std::string::npos);
            bool cte_val = extract_json_bool(raw, "cue_tone_enabled", true);
            bool has_lrg = (raw.find("\"lead_ref_gain_db\"") != std::string::npos);
            float lrg_val = static_cast<float>(extract_json_double(raw, "lead_ref_gain_db", -6.0));
            bool has_glv = (raw.find("\"show_ghost_lead_visual\"") != std::string::npos);
            bool glv_val = extract_json_bool(raw, "show_ghost_lead_visual", true);
            bool has_hl = (raw.find("\"hear_lead\"") != std::string::npos);
            bool hl_val = extract_json_bool(raw, "hear_lead", true);
            bool has_cb = (raw.find("\"show_lyric_bounce\"") != std::string::npos);
            bool cb_val = extract_json_bool(raw, "show_lyric_bounce", true);
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (!vid.empty()) sess_.vocal_guide.active_variation_id = vid;
                if (!lid.empty()) sess_.vocal_guide.active_layer_id = lid;
                if (vm == "sing_guide") sess_.view_mode = ViewMode::SingGuide;
                else if (vm == "swipe_comp") sess_.view_mode = ViewMode::SwipeComp;
                else if (vm == "align_lanes") sess_.view_mode = ViewMode::AlignLanes;
                else if (vm == "pitch_blobs") sess_.view_mode = ViewMode::PitchBlobs;
                if (gsm == "off") sess_.vocal_guide.set_guide_synth_mode(GuideSynthMode::Off);
                else if (gsm == "always_on") sess_.vocal_guide.set_guide_synth_mode(GuideSynthMode::AlwaysOn);
                else if (gsm == "auto_duck") sess_.vocal_guide.set_guide_synth_mode(GuideSynthMode::AutoDuck);
                if (gst == "warm_hybrid") sess_.vocal_guide.guide_synth_timbre = GuideSynthTimbre::WarmHybrid;
                else if (gst == "formant_warm") sess_.vocal_guide.guide_synth_timbre = GuideSynthTimbre::FormantWarm;
                else if (gst == "formant_bright") sess_.vocal_guide.guide_synth_timbre = GuideSynthTimbre::FormantBright;
                else if (gst == "soft_bell") sess_.vocal_guide.guide_synth_timbre = GuideSynthTimbre::SoftBell;
                else if (gst == "sung_vocal") sess_.vocal_guide.guide_synth_timbre = GuideSynthTimbre::SungVocal;
                if (hpm == "target_only") sess_.vocal_guide.harmony_preview_mode = HarmonyPreviewMode::TargetOnly;
                else if (hpm == "target_plus_ghost_lead") sess_.vocal_guide.harmony_preview_mode = HarmonyPreviewMode::TargetPlusGhostLead;
                else if (hpm == "lead_only") sess_.vocal_guide.harmony_preview_mode = HarmonyPreviewMode::LeadOnly;
                else if (hpm == "interval_cue") sess_.vocal_guide.harmony_preview_mode = HarmonyPreviewMode::IntervalCue;
                if (ctm == "start_note" || ctm == "root_plus_start" || ctm == "off") {
                    sess_.vocal_guide.cue_tone_mode = ctm;
                    sess_.vocal_guide.cue_tone_enabled = (ctm != "off");
                }
                if (has_cte) sess_.vocal_guide.cue_tone_enabled = cte_val;
                if (has_lrg) sess_.vocal_guide.lead_ref_gain_db = std::clamp(lrg_val, -30.0f, 6.0f);
                if (has_glv) sess_.vocal_guide.show_ghost_lead_visual = glv_val;
                if (has_hl) sess_.vocal_guide.set_hear_lead_enabled(hl_val);
                if (has_cb) sess_.vocal_guide.show_lyric_bounce = cb_val;
                ++sess_.guide_revision;
                if (audio_) {
                    audio_->sync_guide_state_from_session(sess_.vocal_guide);
                    audio_->request_guide_voice_reset();
                }
            }
            push_shm_after_edit();
            return "{\"ok\":true}\n";
        }
        if (cmd == "audit.get") {
            std::lock_guard<std::mutex> lk(mtx_);
            std::ostringstream os;
            os << "{\"ok\":true,\"overlays\":[";
            for (size_t i = 0; i < sess_.vocal_guide.active_redo_overlays.size(); ++i) {
                const auto& ov = sess_.vocal_guide.active_redo_overlays[i];
                if (i > 0) os << ",";
                os << "{\"start_beat\":" << ov.start_beat
                   << ",\"end_beat\":" << ov.end_beat
                   << ",\"verdict\":\"" << json_escape(ov.verdict)
                   << "\",\"diction_score\":" << ov.diction_score
                   << ",\"vowel_score\":" << ov.vowel_score
                   << ",\"short_cue\":\"" << json_escape(ov.short_cue)
                   << "\",\"fx_rack_hint\":\"" << json_escape(ov.fx_rack_hint)
                   << "\",\"mic_flag\":\"" << json_escape(ov.mic_flag) << "\"}";
            }
            os << "]}\n";
            return os.str();
        }
        if (cmd == "audit.set") {
            int tid = extract_json_int(raw, "take_id", -1);
            bool ok = false;
            std::string err;
            size_t cnt = 0;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                ok = apply_audit_overlays_json(sess_, raw, tid, &err);
                cnt = sess_.vocal_guide.active_redo_overlays.size();
                if (ok && ui_) {
                    ui_->set_status("Loaded " + std::to_string(cnt) + " vocal audit coaching overlay(s) onto timeline.");
                }
            }
            if (ok) push_shm_after_edit();
            return std::string("{\"ok\":") + (ok ? "true" : "false") +
                   ",\"overlays_count\":" + std::to_string(cnt) +
                   (err.empty() ? "" : (",\"error\":\"" + json_escape(err) + "\"")) + "}\n";
        }
        if (cmd == "takes.list") {
            std::lock_guard<std::mutex> lk(mtx_);
            std::ostringstream os;
            os << std::fixed << std::setprecision(2) << "{\"ok\":true,\"takes\":[";
            for (size_t i = 0; i < sess_.takes.size(); ++i) {
                const auto& tk = sess_.takes[i];
                if (i > 0) os << ",";
                os << "{\"id\":" << tk.id
                   << ",\"name\":\"" << json_escape(tk.name)
                   << "\",\"variation_id\":\"" << json_escape(tk.variation_id)
                   << "\",\"layer_id\":\"" << json_escape(tk.layer_id)
                   << "\",\"guide_score\":{\"pitch_pct\":" << tk.guide_score.pitch_pct
                   << ",\"pocket_ms\":" << tk.guide_score.pocket_ms
                   << ",\"composite\":" << tk.guide_score.composite
                   << "},\"mic_diag\":{\"peak_dbfs\":" << tk.mic_diag.peak_dbfs
                   << ",\"clip_samples\":" << tk.mic_diag.clip_samples
                   << ",\"warnings_count\":" << tk.mic_diag.warnings.size()
                   << "},\"starred\":" << (tk.starred ? "true" : "false")
                   << ",\"trashed\":" << (tk.trashed ? "true" : "false")
                   << ",\"vocal_audit\":{\"valid\":" << (tk.vocal_audit.valid ? "true" : "false")
                   << ",\"diction_score\":" << tk.vocal_audit.diction_score
                   << ",\"vowel_score\":" << tk.vocal_audit.vowel_score
                   << ",\"best_fx_rack\":\"" << json_escape(tk.vocal_audit.best_fx_rack) << "\""
                   << "},\"phrase_audits_count\":" << tk.phrase_audits.size() << "}";
            }
            os << "]}\n";
            return os.str();
        }
        if (cmd == "takes.record") {
            std::string mode_str = extract_json_string(raw, "mode");
            CaptureMode mode = CaptureMode::Off;
            bool arm = false;
            if (!mode_str.empty()) {
                if (mode_str == "loop_comp" || mode_str == "loop") {
                    mode = CaptureMode::LoopComp;
                    arm = false;
                } else if (mode_str == "manual_arm" || mode_str == "armed" || mode_str == "arm") {
                    mode = CaptureMode::ManualArm;
                    arm = true;
                } else {
                    mode = CaptureMode::Off;
                    arm = false;
                }
            } else {
                arm = extract_json_bool(raw, "arm", true);
                mode = arm ? CaptureMode::ManualArm : CaptureMode::Off;
            }
            {
                std::lock_guard<std::mutex> lk(mtx_);
                sess_.capture_mode = mode;
            }
            if (audio_) {
                audio_->set_capture_armed(arm);
                audio_->set_capture_mode(mode);
            }
            double lb0 = extract_json_double(raw, "loop_start_beat", -1.0);
            double lb1 = extract_json_double(raw, "loop_end_beat", -1.0);
            if (lb0 >= 0.0 && lb1 > lb0) {
                cue_bitwig_transport_loop(lb0, lb1);
            }
            if (ui_) {
                ui_->set_status(mode == CaptureMode::LoopComp ? "Rec Mode -> Loop Comp via IPC."
                              : (mode == CaptureMode::ManualArm ? "Capture Armed via IPC." : "Rec Mode -> Off via IPC."));
            }
            return std::string("{\"ok\":true,\"capture_mode\":\"") + capture_mode_name(mode) +
                   "\",\"capture_armed\":" + (arm ? "true" : "false") + "}\n";
        }
        if (cmd == "takes.delete") {
            bool clean_short = extract_json_bool(raw, "clean_short", false);
            int deleted_count = 0;
            bool ok = false;
            if (clean_short) {
                double min_sec = extract_json_double(raw, "min_sec", 2.0);
                float min_peak = static_cast<float>(extract_json_double(raw, "min_peak", 0.005));
                if (ui_) {
                    deleted_count = ui_->clean_short_or_silent_takes(min_sec, min_peak);
                    ok = true;
                } else {
                    std::lock_guard<std::mutex> lk(mtx_);
                    const int64_t min_samps = static_cast<int64_t>(std::max(0.0, min_sec) * SAMPLE_RATE);
                    bool del_g = false;
                    for (int i = static_cast<int>(sess_.takes.size()) - 1; i >= 0; --i) {
                        const auto& tk = sess_.takes[static_cast<size_t>(i)];
                        int64_t c0 = tk.clip_start_sample;
                        int64_t c1 = (tk.clip_end_sample > tk.clip_start_sample)
                            ? tk.clip_end_sample
                            : static_cast<int64_t>(tk.raw_audio.size());
                        float pk = 0.0f;
                        for (float v : tk.raw_audio) pk = std::max(pk, std::fabs(v));
                        if (std::max<int64_t>(0, c1 - c0) < min_samps || pk < min_peak) {
                            if (tk.is_guide) del_g = true;
                            sess_.takes.erase(sess_.takes.begin() + i);
                            ++deleted_count;
                        }
                    }
                    if (del_g && !sess_.takes.empty()) auto_promote_best_guide_take(sess_);
                    if (sess_.takes.empty()) sess_.selected_take_idx = -1;
                    else if (sess_.selected_take_idx >= static_cast<int>(sess_.takes.size())) {
                        sess_.selected_take_idx = static_cast<int>(sess_.takes.size()) - 1;
                    }
                    if (audio_) { audio_->bump_session_audio_gen(); audio_->publish_playback_snapshot(sess_); }
                    ok = true;
                }
            } else {
                int tid = extract_json_int(raw, "take_id", -1);
                int tidx = extract_json_int(raw, "take", -1);
                int found = -1;
                {
                    std::lock_guard<std::mutex> lk(mtx_);
                    if (tid >= 0) {
                        for (int i = 0; i < static_cast<int>(sess_.takes.size()); ++i) {
                            if (sess_.takes[static_cast<size_t>(i)].id == tid) { found = i; break; }
                        }
                    } else if (tidx >= 0 && tidx < static_cast<int>(sess_.takes.size())) {
                        found = tidx;
                    }
                }
                if (found >= 0) {
                    if (ui_) {
                        ok = ui_->delete_take_at(found);
                    } else {
                        std::lock_guard<std::mutex> lk(mtx_);
                        bool del_g = sess_.takes[static_cast<size_t>(found)].is_guide;
                        sess_.takes.erase(sess_.takes.begin() + found);
                        if (del_g && !sess_.takes.empty()) auto_promote_best_guide_take(sess_);
                        if (sess_.takes.empty()) sess_.selected_take_idx = -1;
                        else if (sess_.selected_take_idx >= static_cast<int>(sess_.takes.size())) {
                            sess_.selected_take_idx = static_cast<int>(sess_.takes.size()) - 1;
                        }
                        if (audio_) { audio_->bump_session_audio_gen(); audio_->publish_playback_snapshot(sess_); }
                        ok = true;
                    }
                    if (ok) deleted_count = 1;
                }
            }
            size_t rem = 0;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                rem = sess_.takes.size();
            }
            if (ok) push_shm_after_edit();
            return std::string("{\"ok\":") + (ok ? "true" : "false") +
                   ",\"deleted\":" + std::to_string(deleted_count) +
                   ",\"takes\":" + std::to_string(rem) + "}\n";
        }
        if (cmd == "takes.clear_solo") {
            if (ui_) {
                ui_->clear_all_solos();
            } else {
                std::lock_guard<std::mutex> lk(mtx_);
                for (auto& tk : sess_.takes) tk.solo = false;
                sess_.comp_solo = false;
                if (audio_) { audio_->bump_session_audio_gen(); audio_->publish_playback_snapshot(sess_); }
            }
            return "{\"ok\":true,\"any_solo\":false}\n";
        }
        if (cmd == "comp.auto") {
            std::string lid = extract_json_string(raw, "layer_id");
            size_t sl_cnt = 0;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                auto_comp_layer_guide_aware(sess_, lid);
                sl_cnt = sess_.comp_slices.size();
                if (ui_) ui_->set_status("Guide-Aware Auto-Comp completed via IPC (" + std::to_string(sl_cnt) + " phrases).");
            }
            push_shm_after_edit();
            return "{\"ok\":true,\"slices\":" + std::to_string(sl_cnt) + "}\n";
        }
        if (cmd == "pitch.snap_to_guide") {
            std::string lid = extract_json_string(raw, "layer_id");
            int take_i = extract_json_int(raw, "take", -1);
            float amt = static_cast<float>(extract_json_double(raw, "amount_pct", 80.0));
            float drf = static_cast<float>(extract_json_double(raw, "drift_pct", 50.0));
            float vib = static_cast<float>(extract_json_double(raw, "preserve_vibrato_pct", 85.0));
            int snapped = 0;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (take_i >= 0) {
                    snapped = snap_to_vocal_guide(sess_, take_i, amt, drf, vib) ? 1 : 0;
                } else {
                    snapped = snap_layer_to_vocal_guide(sess_, lid, amt, drf, vib);
                }
                if (ui_) ui_->set_status("Snapped " + std::to_string(snapped) + " take(s) to Vocal Guide via IPC.");
            }
            push_shm_after_edit();
            return "{\"ok\":" + std::string(snapped > 0 ? "true" : "false") +
                   ",\"snapped_takes\":" + std::to_string(snapped) + "}\n";
        }
        if (cmd == "export.to_bitwig") {
            auto layers = extract_json_str_array(raw, "layers");
            bool apply_mm = extract_json_bool(raw, "apply_mix_map", true);
            bool reuse_fresh = extract_json_bool(raw, "reuse_fresh_lanes", false);
            std::lock_guard<std::mutex> lk(mtx_);
            auto r = export_layers_to_bitwig(sess_, layers, apply_mm, reuse_fresh);
            if (ui_) ui_->set_status(r.message);
            return std::string("{\"ok\":") + (r.ok ? "true" : "false") +
                   ",\"tracks\":" + std::to_string(r.tracks_processed) +
                   ",\"created\":" + std::to_string(r.tracks_created) +
                   ",\"message\":\"" + json_escape(r.message) + "\"}\n";
        }
        if (cmd == "pull_bitwig") {
            std::lock_guard<std::mutex> lk(mtx_);
            auto r = pull_takes_from_bitwig(sess_, true);
            if (r.ok) migrate_vault_takes_to_project(sess_);
            if (ui_) ui_->set_status(r.message);
            return std::string("{\"ok\":") + (r.ok ? "true" : "false") +
                   ",\"tracks\":" + std::to_string(r.tracks_processed) + "}\n";
        }
        if (cmd == "align") {
            std::lock_guard<std::mutex> lk(mtx_);
            align_and_render_session(sess_, false);
            if (ui_) ui_->set_status("NOVA aligned all takes via IPC.");
            return "{\"ok\":true,\"aligned\":true}\n";
        }
        if (cmd == "comp") {
            std::lock_guard<std::mutex> lk(mtx_);
            auto_pick_swipe_comp(sess_, 4.0);
            if (ui_) ui_->set_status("Auto-Comp stitched best takes via IPC.");
            return "{\"ok\":true,\"slices\":" + std::to_string(sess_.comp_slices.size()) + "}\n";
        }
        if (cmd == "export_midi") {
            std::lock_guard<std::mutex> lk(mtx_);
            int ti = extract_json_int(raw, "take", sess_.selected_take_idx >= 0 ? sess_.selected_take_idx : 0);
            std::string out_path;
            auto r = export_midi_to_bitwig(sess_, ti, &out_path);
            if (ui_) ui_->set_status(r.message);
            return std::string("{\"ok\":") + (r.ok ? "true" : "false") +
                   ",\"path\":\"" + json_escape(out_path) +
                   "\",\"message\":\"" + json_escape(r.message) + "\"}\n";
        }
        if (cmd == "save") {
            std::lock_guard<std::mutex> lk(mtx_);
            std::string path = extract_json_string(raw, "path");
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
        if (cmd == "render_back") {
            std::lock_guard<std::mutex> lk(mtx_);
            auto r = render_back_to_bitwig(sess_);
            if (ui_) ui_->set_status(r.message);
            return std::string("{\"ok\":") + (r.ok ? "true" : "false") +
                   ",\"tracks\":" + std::to_string(r.tracks_processed) + "}\n";
        }
        if (cmd == "device.list") {
            std::vector<std::string> devs = audio_ ? audio_->list_playback_devices() : std::vector<std::string>{};
            std::string act = audio_ ? audio_->active_playback_device() : "Default";
            std::string pref = audio_ ? audio_->preferred_playback_device() : "";
            std::ostringstream os;
            os << "{\"ok\":true,\"active\":\"" << json_escape(act)
               << "\",\"preferred\":\"" << json_escape(pref) << "\",\"devices\":[";
            for (size_t i = 0; i < devs.size(); ++i) {
                if (i > 0) os << ",";
                os << "\"" << json_escape(devs[i]) << "\"";
            }
            os << "]}\n";
            return os.str();
        }
        if (cmd == "device.select") {
            std::string name = extract_json_string(raw, "name");
            if (name.empty()) name = extract_json_string(raw, "device");
            bool ok = audio_ ? audio_->select_playback_device(name) : false;
            std::string act = audio_ ? audio_->active_playback_device() : "Default";
            if (ok && ui_) ui_->set_status("Switched headphone output -> " + act);
            return std::string("{\"ok\":") + (ok ? "true" : "false") +
                   ",\"active\":\"" + json_escape(act) + "\"}\n";
        }
        if (cmd == "guide.generate_layer") {
            std::string role = extract_json_string(raw, "role");
            if (role.empty()) role = extract_json_string(raw, "layer_id");
            if (role.empty()) role = "harm_lo3";
            bool ok = false;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                ok = generate_ceiling_safe_layer_in_guide(sess_, role);
                if (ok && ui_) ui_->set_status("Generated ceiling-safe SingGuide layer '" + role + "' (<= F4/G4).");
            }
            if (ok) push_shm_after_edit();
            return std::string("{\"ok\":") + (ok ? "true" : "false") +
                   ",\"role\":\"" + json_escape(role) + "\"}\n";
        }
        if (cmd == "take.star" || cmd == "take.trash") {
            bool is_star = (cmd == "take.star");
            int tid = extract_json_int(raw, "take_id", -1);
            int tidx = extract_json_int(raw, "take", -1);
            bool has_val = (raw.find(is_star ? "\"starred\"" : "\"trashed\"") != std::string::npos);
            bool set_val = extract_json_bool(raw, is_star ? "starred" : "trashed", true);
            bool ok = false;
            bool final_val = false;
            int out_tid = -1;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                int found = -1;
                if (tid >= 0) {
                    for (int i = 0; i < static_cast<int>(sess_.takes.size()); ++i) {
                        if (sess_.takes[static_cast<size_t>(i)].id == tid) { found = i; break; }
                    }
                } else if (tidx >= 0 && tidx < static_cast<int>(sess_.takes.size())) {
                    found = tidx;
                } else if (sess_.selected_take_idx >= 0 && sess_.selected_take_idx < static_cast<int>(sess_.takes.size())) {
                    found = sess_.selected_take_idx;
                } else if (!sess_.takes.empty()) {
                    found = static_cast<int>(sess_.takes.size()) - 1;
                }
                if (found >= 0) {
                    auto& tk = sess_.takes[static_cast<size_t>(found)];
                    if (is_star) {
                        tk.starred = has_val ? set_val : !tk.starred;
                        if (tk.starred) tk.trashed = false;
                        final_val = tk.starred;
                    } else {
                        tk.trashed = has_val ? set_val : !tk.trashed;
                        if (tk.trashed) tk.starred = false;
                        final_val = tk.trashed;
                    }
                    out_tid = tk.id;
                    ok = true;
                    if (ui_) {
                        ui_->set_status(tk.name + (is_star ? (final_val ? " starred ★" : " unstarred")
                                                           : (final_val ? " trashed ✕ (excluded from Auto-Comp)" : " restored")));
                    }
                }
            }
            if (ok) push_shm_after_edit();
            return std::string("{\"ok\":") + (ok ? "true" : "false") +
                   ",\"take_id\":" + std::to_string(out_tid) +
                   (is_star ? ",\"starred\":" : ",\"trashed\":") + (final_val ? "true" : "false") + "}\n";
        }
        if (cmd == "take.replay") {
            bool stop_req = extract_json_bool(raw, "stop", false);
            int tid = extract_json_int(raw, "take_id", -1);
            int tidx = extract_json_int(raw, "take", -1);
            if (stop_req) {
                if (audio_) audio_->stop_replay();
                return "{\"ok\":true,\"replaying\":false}\n";
            }
            int resolved = tidx;
            if (tid >= 0) {
                std::lock_guard<std::mutex> lk(mtx_);
                for (int i = 0; i < static_cast<int>(sess_.takes.size()); ++i) {
                    if (sess_.takes[static_cast<size_t>(i)].id == tid) { resolved = i; break; }
                }
            }
            bool ok = audio_ ? audio_->replay_take(resolved) : false;
            return std::string("{\"ok\":") + (ok ? "true" : "false") +
                   ",\"replaying\":" + (ok ? "true" : "false") +
                   ",\"take_idx\":" + std::to_string(audio_ ? audio_->replaying_take_idx() : -1) + "}\n";
        }
        if (cmd == "project.migrate_vault") {
            std::string pdir = extract_json_string(raw, "project_dir");
            int migrated = 0;
            std::string resolved_dir;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                migrated = migrate_vault_takes_to_project(sess_, pdir);
                resolved_dir = sess_.project_dir;
                if (ui_ && migrated > 0) {
                    ui_->set_status("Migrated " + std::to_string(migrated) + " vault take(s) into project recordings.");
                }
            }
            if (migrated > 0) push_shm_after_edit();
            return "{\"ok\":true,\"migrated\":" + std::to_string(migrated) +
                   ",\"project_dir\":\"" + json_escape(resolved_dir) + "\"}\n";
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
    std::string shm_name;
    std::string guide_file;
    std::string backing_file;
    std::string screenshot_align;
    std::string screenshot_pitch;
    std::string screenshot_comp;
    std::string screenshot_guitar;
    std::string screenshot_sing;
    std::string screenshot_dropdown;
    std::string screenshot_chord;
    std::string qa_walkthrough_dir;
    std::string open_select_id;
    bool poly_assign_flag = false;
    int bench_frames = 0;
    bool auto_pull = false;
    bool auto_align = false;
    bool auto_harmony = false;
    bool auto_comp = false;
    bool auto_comp_guide = false;
    bool auto_snap_guide = false;
    bool auto_export_layers = false;
    bool auto_export_midi = false;
    bool open_sing_guide = false;
    bool headless_only = false;
    bool no_sync = false;
    float snap_guide_pct = 80.0f;
    std::string comp_layer_id = "lead";
    std::string key_override;
    double bpm_override = 0.0;
    int win_w = 1440;
    int win_h = 860;
    double loop_start_sec = -1.0;
    double loop_end_sec = -1.0;
    double seek_beat_override = -1.0;
    float sing_zoom_override = -1.0f;
    int select_blobs_n = 0;
    bool no_cue_ball_flag = false;
    int select_sg_notes_n = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--pull-bitwig") auto_pull = true;
        else if (arg == "--align") auto_align = true;
        else if (arg == "--add-harmony") auto_harmony = true;
        else if (arg == "--auto-comp") auto_comp = true;
        else if (arg == "--comp-auto") {
            auto_comp_guide = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') comp_layer_id = argv[++i];
        } else if (arg == "--snap-guide") {
            auto_snap_guide = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                try { snap_guide_pct = std::clamp(std::stof(argv[++i]), 0.0f, 100.0f); } catch (...) {}
            }
        } else if (arg == "--export-layers") auto_export_layers = true;
        else if (arg == "--export-midi") auto_export_midi = true;
        else if (arg == "--sing-guide") open_sing_guide = true;
        else if (arg == "--headless") headless_only = true;
        else if (arg == "--no-sync") no_sync = true;
        else if (arg == "--shm" && i + 1 < argc) shm_name = argv[++i];
        else if (arg == "--session" && i + 1 < argc) session_file = argv[++i];
        else if (arg == "--guide" && i + 1 < argc) guide_file = argv[++i];
        else if (arg == "--backing" && i + 1 < argc) backing_file = argv[++i];
        else if (arg == "--key" && i + 1 < argc) key_override = argv[++i];
        else if (arg == "--bpm" && i + 1 < argc) {
            try { bpm_override = std::stod(argv[++i]); } catch (...) {}
        } else if (arg == "--seek-beat" && i + 1 < argc) {
            try { seek_beat_override = std::stod(argv[++i]); } catch (...) {}
        } else if (arg == "--sing-zoom-bars" && i + 1 < argc) {
            try { sing_zoom_override = std::clamp(std::stof(argv[++i]), 1.5f, 12.0f); } catch (...) {}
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
        else if (arg == "--screenshot-sing" && i + 1 < argc) screenshot_sing = argv[++i];
        else if (arg == "--screenshot-dropdown" && i + 1 < argc) screenshot_dropdown = argv[++i];
        else if (arg == "--screenshot-chord" && i + 1 < argc) screenshot_chord = argv[++i];
        else if (arg == "--qa-vocal-walkthrough" && i + 1 < argc) qa_walkthrough_dir = argv[++i];
        else if (arg == "--open-select" && i + 1 < argc) open_select_id = argv[++i];
        else if (arg == "--no-cue-ball") no_cue_ball_flag = true;
        else if (arg == "--select-sg-notes" && i + 1 < argc) {
            try { select_sg_notes_n = std::max(0, std::stoi(argv[++i])); } catch (...) {}
        }
        else if (arg == "--poly-assign") poly_assign_flag = true;
        else if (arg == "--bench-frames" && i + 1 < argc) {
            try { bench_frames = std::clamp(std::stoi(argv[++i]), 1, 500); } catch (...) {}
        }
        else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: nova-align-app [wav1.wav wav2.wav ...] [--backing bed.wav] [--guide chart.json] "
                         "[--sing-guide] [--pull-bitwig] [--align] [--add-harmony] [--auto-comp] [--comp-auto layer] "
                         "[--snap-guide pct] [--export-layers] [--export-midi] [--key F#m] [--bpm 134] [--no-sync] "
                         "[--shm /nova-align-sync-pid-idx] [--session file.novaalign] [--headless] "
                         "[--width 1440] [--height 860] [--loop s0:s1]\n";
            return 0;
        } else {
            initial_wavs.push_back(arg);
        }
    }

    Session session;
    session.session_uuid = generate_session_uuid();
    std::mutex sess_mutex;
    if (!no_sync) sync_session_context_from_nova(session);
    if (!key_override.empty()) {
        parse_key_string(key_override, session.key_root_pc, session.scale_kind);
        session.follow_daw_key = false;
    }
    if (bpm_override > 30.0) session.bpm = bpm_override;

    if (!session_file.empty()) {
        load_session_json(session, session_file);
        session.session_file = session_file;
        if (!key_override.empty()) {
            parse_key_string(key_override, session.key_root_pc, session.scale_kind);
            session.follow_daw_key = false;
        } else if (!no_sync && session.follow_daw_key) {
            sync_session_context_from_nova(session);
        }
        if (bpm_override > 30.0) session.bpm = bpm_override;
    }
    if (!guide_file.empty() && std::filesystem::exists(guide_file)) {
        std::ifstream ifs(guide_file);
        std::stringstream ss;
        ss << ifs.rdbuf();
        deserialize_vocal_guide_json_str(session.vocal_guide, ss.str());
    }
    if (open_sing_guide) session.view_mode = ViewMode::SingGuide;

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
                tk.layer_id = "lead";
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
        if (!no_sync && session.follow_daw_key && key_override.empty()) {
            auto_resolve_session_key(session);
        }
        if (auto_harmony && !session.takes.empty()) {
            duplicate_take_as_ceiling_safe_harmony(session, 0, HARM_THIRD_UP, -0.45f);
        }
        if (auto_comp_guide && !session.takes.empty()) {
            auto_comp_layer_guide_aware(session, comp_layer_id);
        } else if (auto_comp && !session.takes.empty()) {
            auto_pick_swipe_comp(session, 4.0);
        }
        if (auto_align && !session.takes.empty()) {
            align_and_render_session(session, false);
        }
        if (auto_snap_guide && !session.takes.empty()) {
            snap_layer_to_vocal_guide(session, "all", snap_guide_pct, 50.0f, 85.0f);
        }
        if (auto_export_midi && !session.takes.empty()) {
            std::string out_mid;
            auto mr = export_midi_to_bitwig(session, 0, &out_mid);
            std::cout << mr.message << "\n";
            return mr.ok ? 0 : 1;
        }
        if (auto_export_layers) {
            auto er = export_layers_to_bitwig(session, {}, true);
            std::cout << er.message << "\n";
            return er.ok ? 0 : 1;
        }
        if (session.takes.empty()) {
            std::cout << "NOVA Align headless ready (0 takes loaded).\n";
            return 0;
        }
        auto r = render_back_to_bitwig(session);
        std::cout << r.message << "\n";
        return r.ok ? 0 : 1;
    }

    bool screenshot_mode = (!screenshot_align.empty() || !screenshot_pitch.empty() ||
                            !screenshot_comp.empty() || !screenshot_guitar.empty() ||
                            !screenshot_sing.empty() || !screenshot_dropdown.empty() ||
                            !screenshot_chord.empty() || !qa_walkthrough_dir.empty() || bench_frames > 0);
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
    audio.init(!screenshot_mode, shm_name);
    audio.attach_session(&session, &sess_mutex);
    ui.attach(&session, &sess_mutex, &audio);
    if (sing_zoom_override > 0.0f) {
        ui.set_sing_zoom_bars(sing_zoom_override);
    }
    std::mutex bg_threads_mutex;
    std::vector<std::thread> bg_threads;
    auto spawn_managed = [&](std::function<void()> fn) {
        std::lock_guard<std::mutex> lk(bg_threads_mutex);
        bg_threads.emplace_back(std::move(fn));
    };

    ui.set_on_cue_bitwig_loop([&spawn_managed](double b0, double b1) {
        spawn_managed([b0, b1]() { cue_bitwig_transport_loop(b0, b1); });
    });

    // Coalesced lock-free background Bitwig transport seeker thread (zero RPC storm during ruler scrubs!)
    struct TransportSeeker {
        std::mutex mtx;
        std::condition_variable cv;
        bool stop = false;
        bool has_pending = false;
        double beat = 0.0;
        bool start_play = false;
        std::thread worker;

        void start() {
            worker = std::thread([this]() {
                for (;;) {
                    double target_beat = 0.0;
                    bool play_now = false;
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv.wait(lk, [this]() { return stop || has_pending; });
                        if (stop && !has_pending) break;
                        target_beat = beat;
                        play_now = start_play;
                        has_pending = false;
                    }
                    set_bitwig_transport_position(target_beat, play_now ? 1 : -1, 350);
                }
            });
        }
        void request(double target_beat, bool play_now) {
            {
                std::lock_guard<std::mutex> lk(mtx);
                beat = std::max(0.0, target_beat);
                start_play = play_now;
                has_pending = true;
            }
            cv.notify_one();
        }
        void shutdown() {
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop = true;
            }
            cv.notify_all();
            if (worker.joinable()) worker.join();
        }
        ~TransportSeeker() { shutdown(); }
    };
    TransportSeeker bw_seeker;
    if (!screenshot_mode) {
        bw_seeker.start();
        ui.set_on_seek_transport([&bw_seeker](double beat, bool start_play) {
            bw_seeker.request(beat, start_play);
        });
    }

    // Lightweight background DAW key-sync watcher (~2.0s poll; exits immediately on shutdown!)
    struct KeySyncWatcher {
        std::atomic<bool> stop{false};
        std::mutex cv_mtx;
        std::condition_variable cv;
        bool wake_now = false;
        std::thread worker;

        void start(Session& sess, std::mutex& smtx) {
            stop.store(false, std::memory_order_release);
            worker = std::thread([this, &sess, &smtx]() {
                int64_t last_ctx_mtime_ns = 0;
                int32_t cached_ctx_r = -1;
                int32_t cached_ctx_s = SCALE_MAJOR;
                while (!stop.load(std::memory_order_acquire)) {
                    bool forced = false;
                    {
                        std::unique_lock<std::mutex> lk(cv_mtx);
                        cv.wait_for(lk, std::chrono::milliseconds(2000), [this]() {
                            return stop.load(std::memory_order_acquire) || wake_now;
                        });
                        if (stop.load(std::memory_order_acquire)) break;
                        forced = wake_now;
                        wake_now = false;
                    }
                    bool follow = false;
                    {
                        std::lock_guard<std::mutex> lk(smtx);
                        follow = sess.follow_daw_key;
                    }
                    if (!follow) continue;

                    int32_t live_r = 0, live_s = SCALE_MAJOR;
                    bool got = query_bitwig_key(live_r, live_s, 200);
                    if (!got) {
                        if (query_session_context_file_key(live_r, live_s, forced ? nullptr : &last_ctx_mtime_ns)) {
                            cached_ctx_r = live_r;
                            cached_ctx_s = live_s;
                            got = true;
                        } else if (cached_ctx_r >= 0) {
                            live_r = cached_ctx_r;
                            live_s = cached_ctx_s;
                            got = true;
                        }
                    }
                    if (got) {
                        std::lock_guard<std::mutex> lk(smtx);
                        if (sess.follow_daw_key &&
                            (sess.key_root_pc != live_r || sess.scale_kind != live_s)) {
                            sess.key_root_pc = live_r;
                            sess.scale_kind = live_s;
                        }
                    }
                }
            });
        }
        void trigger_now() {
            {
                std::lock_guard<std::mutex> lk(cv_mtx);
                wake_now = true;
            }
            cv.notify_one();
        }
        void shutdown() {
            stop.store(true, std::memory_order_release);
            cv.notify_all();
            if (worker.joinable()) worker.join();
        }
        ~KeySyncWatcher() { shutdown(); }
    };
    KeySyncWatcher key_watcher;
    if (!screenshot_mode && !no_sync) {
        key_watcher.start(session, sess_mutex);
    }

    auto transport_rpc_inflight = std::make_shared<std::atomic<bool>>(false);
    ui.set_on_toggle_transport([&audio, &ui, &spawn_managed, transport_rpc_inflight]() {
        if (transport_rpc_inflight->exchange(true, std::memory_order_acq_rel)) return;
        const bool linked = audio.clap_linked();
        const bool bw_is_playing = linked && audio.bw_playing();
        const bool local_is_playing = audio.is_playing();
        const int hint = linked ? (bw_is_playing ? 1 : 0) : -1;
        double anchor_b = audio.play_start_anchor_beat();
        if (anchor_b < 0.0) anchor_b = audio.current_song_beat();

        const bool stopping = (hint == 1) || (!linked && local_is_playing);
        if (stopping) {
            audio.stop_replay();
            audio.request_host_stop();
            audio.snap_playhead_to_anchor();
            if (!linked) {
                ui.set_status("Standalone preview -> Stopped (re-cued).");
                transport_rpc_inflight->store(false, std::memory_order_release);
                return;
            }
        } else {
            audio.pause();
            if (anchor_b >= 0.0) audio.seek_song_beat(anchor_b);
        }
        spawn_managed([&audio, &ui, transport_rpc_inflight, hint, anchor_b, stopping]() {
            if (stopping && hint == 1) {
                bool ok = (anchor_b >= 0.0)
                    ? set_bitwig_transport_position(anchor_b, 0, 450)
                    : set_bitwig_transport_playing(false, 450);
                if (ok) {
                    audio.request_host_stop();
                    audio.snap_playhead_to_anchor();
                    ui.set_status("DAW transport -> Stopped (re-cued).");
                } else {
                    audio.pause();
                    audio.snap_playhead_to_anchor();
                    ui.set_status("Standalone preview -> Stopped (re-cued).");
                }
            } else {
                bool new_playing = false;
                bool ok = toggle_bitwig_transport(hint == 0 ? 0 : -1, &new_playing, 450, anchor_b);
                if (ok) {
                    if (!new_playing) {
                        if (anchor_b >= 0.0) set_bitwig_transport_position(anchor_b, 0, 350);
                        audio.request_host_stop();
                        audio.snap_playhead_to_anchor();
                    } else {
                        audio.pause();
                    }
                    ui.set_status(new_playing ? "DAW transport -> Playing (CLAP synced)."
                                              : "DAW transport -> Stopped (re-cued).");
                } else {
                    if (stopping) {
                        audio.pause();
                        audio.snap_playhead_to_anchor();
                    } else {
                        if (anchor_b >= 0.0) audio.seek_song_beat(anchor_b);
                        audio.play();
                    }
                    ui.set_status(audio.is_playing() ? "Standalone preview -> Playing."
                                                     : "Standalone preview -> Stopped (re-cued).");
                }
            }
            transport_rpc_inflight->store(false, std::memory_order_release);
        });
    });

    if (!session.session_file.empty() && audio.shared_sync()) {
        std::snprintf(audio.shared_sync()->session_path,
                      sizeof(audio.shared_sync()->session_path), "%s", session.session_file.c_str());
    }

    // Pull any existing VocalGuide pushed into CLAP SHM before GUI opened (unless --no-sync or explicit fixtures in screenshot mode)
    if (!no_sync && (!screenshot_mode || (guide_file.empty() && key_override.empty()))) {
        audio.sync_state_with_clap_shm(session, sess_mutex, false);
        bool need_live_key_sync = false;
        {
            std::lock_guard<std::mutex> lk(sess_mutex);
            need_live_key_sync = session.follow_daw_key && key_override.empty();
        }
        if (need_live_key_sync) {
            int32_t live_r = 0, live_s = SCALE_MAJOR;
            if (query_bitwig_key(live_r, live_s, 300) ||
                query_session_context_file_key(live_r, live_s, nullptr)) {
                std::lock_guard<std::mutex> lk(sess_mutex);
                if (session.follow_daw_key) {
                    session.key_root_pc = live_r;
                    session.scale_kind = live_s;
                }
            }
        }
    }
    if (!session.bw_project_dir.empty() || !session.project_dir.empty()) {
        std::lock_guard<std::mutex> lk(sess_mutex);
        migrate_vault_takes_to_project(session);
    }

    if (auto_pull) {
        auto r = pull_takes_from_bitwig(session, true);
        if (r.ok) {
            std::lock_guard<std::mutex> lk(sess_mutex);
            migrate_vault_takes_to_project(session);
        }
        ui.set_status(r.message);
    }
    if (!initial_wavs.empty()) {
        ui.load_audio_files(initial_wavs, true);
    }
    if (!backing_file.empty()) {
        ui.load_backing_file(backing_file, true);
    }
    if (!no_sync && !screenshot_mode && key_override.empty() &&
        (!initial_wavs.empty() || !backing_file.empty())) {
        std::lock_guard<std::mutex> lk(sess_mutex);
        if (session.follow_daw_key) {
            auto_resolve_session_key(session);
        }
    }
    if (auto_harmony && !session.takes.empty()) {
        duplicate_take_as_ceiling_safe_harmony(session, 0, HARM_THIRD_UP, -0.45f);
    }
    if (auto_align && !session.takes.empty()) {
        align_and_render_session(session, false);
        ui.set_status("Aligned & rendered all takes — consonants rigid 1:1, vowels smooth.");
    }
    if (auto_comp_guide && !session.takes.empty()) {
        auto_comp_layer_guide_aware(session, comp_layer_id);
    } else if (auto_comp && !session.takes.empty()) {
        auto_pick_swipe_comp(session, 4.0);
    }
    if (auto_snap_guide && !session.takes.empty()) {
        snap_layer_to_vocal_guide(session, "all", snap_guide_pct, 50.0f, 85.0f);
    }
    if (auto_export_midi && !session.takes.empty()) {
        ui.export_selected_midi();
    }
    if (seek_beat_override >= 0.0) {
        double bpm_s = std::max(40.0, session.bpm);
        double rel_sec = std::max(0.0, (seek_beat_override - session.timeline_start_beat) * (60.0 / bpm_s));
        audio.seek_sample(static_cast<int64_t>(std::llround(rel_sec * SAMPLE_RATE)));
    }
    if (loop_end_sec > loop_start_sec && loop_start_sec >= 0.0) {
        int64_t s0 = static_cast<int64_t>(std::round(loop_start_sec * SAMPLE_RATE));
        int64_t s1 = static_cast<int64_t>(std::round(loop_end_sec * SAMPLE_RATE));
        audio.set_loop(true, s0, s1);
        session.sel_start_sample = s0;
        session.sel_end_sample = s1;
    }
    {
        std::lock_guard<std::mutex> lk(sess_mutex);
        audio.set_capture_mode(session.capture_mode);
        audio.publish_playback_snapshot(session);
    }

    // Automated Visual QA screenshot capture & UI frame-time benchmark mode
    if (screenshot_mode) {
        if (!qa_walkthrough_dir.empty()) {
            bool qok = ui.run_qa_vocal_walkthrough(qa_walkthrough_dir);
            audio.shutdown();
            ui.shutdown();
            SDL_Quit();
            return qok ? 0 : 1;
        }
        if (poly_assign_flag) ui.set_poly_assign_mode(true);
        if (!screenshot_sing.empty()) {
            session.view_mode = ViewMode::SingGuide;
            if (no_cue_ball_flag) {
                session.vocal_guide.show_lyric_bounce = false;
                audio.set_show_lyric_bounce(false, false);
            }
            if (select_sg_notes_n > 0) {
                ui.set_demo_sg_selection(select_sg_notes_n);
            }
            ui.set_open_select(open_select_id);
            ui.render_frame();
            ui.render_frame();
            ui.save_screenshot_png(screenshot_sing);
            ui.set_open_select("");
        }
        if (!screenshot_align.empty()) {
            session.view_mode = ViewMode::AlignLanes;
            if (session.takes.size() > 1) session.selected_take_idx = 1;
            ui.set_open_select("");
            ui.render_frame();
            ui.render_frame();
            ui.save_screenshot_png(screenshot_align);
        }
        if (!screenshot_dropdown.empty()) {
            session.view_mode = ViewMode::AlignLanes;
            if (session.takes.size() > 1) session.selected_take_idx = 1;
            ui.set_open_select(open_select_id.empty() ? "sel_scale" : open_select_id);
            ui.render_frame();
            ui.render_frame();
            ui.save_screenshot_png(screenshot_dropdown);
            ui.set_open_select("");
        }
        if (!screenshot_pitch.empty()) {
            session.view_mode = ViewMode::PitchBlobs;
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
            ui.set_open_select("");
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
            ui.set_open_select("");
            ui.render_frame();
            ui.render_frame();
            ui.save_screenshot_png(screenshot_guitar);
        }
        if (!screenshot_chord.empty()) {
            session.view_mode = ViewMode::PitchBlobs;
            int pick = -1;
            for (int i = 0; i < static_cast<int>(session.takes.size()); ++i) {
                if (session.takes[i].track_mode == TrackMode::GuitarPoly) { pick = i; break; }
            }
            if (pick >= 0) {
                session.selected_take_idx = pick;
                const auto& gtk = session.takes[pick];
                int best_ci = 0;
                for (int ci = 0; ci < static_cast<int>(gtk.chords.size()); ++ci) {
                    if (gtk.chords[ci].notes.size() >= 3) { best_ci = ci; break; }
                }
                if (!gtk.chords.empty()) {
                    const auto& cb = gtk.chords[best_ci];
                    ui.select_chord_note(best_ci, -1); // Whole-chord bar with Chord Voicing Select!
                    double c_sec = static_cast<double>(cb.start_frame) * HOP_SAMPLES / SAMPLE_RATE;
                    double t0 = std::max(0.0, c_sec - 1.5);
                    ui.set_view_range_sec(t0, t0 + 12.0);
                }
            }
            ui.set_poly_assign_mode(true);
            ui.set_open_select("sel_chord_quality");
            ui.render_frame();
            ui.render_frame();
            ui.save_screenshot_png(screenshot_chord);
            ui.set_open_select("");
        }
        if (!screenshot_comp.empty()) {
            if (session.comp_slices.empty() && !session.takes.empty()) {
                auto_pick_swipe_comp(session, 4.0);
            }
            session.view_mode = ViewMode::SwipeComp;
            ui.set_open_select("");
            ui.render_frame();
            ui.render_frame();
            ui.save_screenshot_png(screenshot_comp);
        }
        if (bench_frames > 0) {
            session.view_mode = ViewMode::PitchBlobs;
            std::vector<double> times;
            times.reserve(static_cast<size_t>(bench_frames));
            for (int fi = 0; fi < bench_frames; ++fi) {
                ui.render_frame();
                times.push_back(ui.last_render_cpu_ms());
            }
            std::sort(times.begin(), times.end());
            double sum = 0.0;
            for (double v : times) sum += v;
            double mean = sum / static_cast<double>(times.size());
            double p95 = times[std::min(times.size() - 1, static_cast<size_t>(times.size() * 95 / 100))];
            std::cout << std::fixed << std::setprecision(3)
                      << "UI_FRAME_BENCH frames=" << bench_frames
                      << " mean_cpu_ms=" << mean
                      << " p95_cpu_ms=" << p95
                      << " min_cpu_ms=" << times.front() << "\n";
        }
        audio.shutdown();
        ui.shutdown();
        SDL_Quit();
        return 0;
    }

    AlignIpcServer ipc(session, sess_mutex, &ui, &audio);
    ipc.start();

    uint64_t loop_tick = 0;
    uint32_t last_seen_shm_gen = audio.shared_sync()
        ? audio.shared_sync()->state_generation.load(std::memory_order_acquire)
        : 0u;
    while (!ui.should_quit()) {
        const uint64_t frame_start_ns = SDL_GetTicksNS();
        // Smart idle throttling: full 60fps when animating, playing, or recording;
        // low-CPU wait (33ms with instant event wake) when idle — never stalls Wayland swap!
        bool high_fps = ui.has_active_animations() || audio.is_actively_playing() ||
                        audio.capture_armed() || audio.is_recording_take() ||
                        audio.is_counting_in() || audio.is_replaying_take();
        SDL_Event ev;
        if (!high_fps) {
            if (SDL_WaitEventTimeout(&ev, 33)) {
                if (ev.type == SDL_EVENT_TEXT_INPUT) ui.handle_text_input(ev.text.text);
                else ui.process_event(ev);
            }
        }
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_EVENT_TEXT_INPUT) {
                ui.handle_text_input(ev.text.text);
            } else {
                ui.process_event(ev);
            }
        }
        if (ui.should_quit()) break;

        // Touch heartbeat every main-loop iteration so CLAP never sees a stale workbench!
        audio.touch_app_heartbeat();

        // Poll CLAP->App pre-FX input ring & sync SingGuide active flag every frame
        audio.poll_clap_input_ring();
        if (auto* shm = audio.shared_sync()) {
            uint32_t win_req = shm->open_window_request.exchange(0u);
            if (win_req == 1u) {
                SDL_RaiseWindow(ui.window());
            } else if (win_req == 2u) {
                SDL_Event quit_ev{};
                quit_ev.type = SDL_EVENT_QUIT;
                SDL_PushEvent(&quit_ev);
            }
            bool sg_now = false;
            {
                std::lock_guard<std::mutex> lk(sess_mutex);
                sg_now = (session.view_mode == ViewMode::SingGuide);
            }
            shm->sing_guide_active.store(sg_now ? 1u : 0u, std::memory_order_release);
        }

        // Sync bidirectional CLAP inline state every ~4 frames (~33ms @ 120 Hz)
        if ((++loop_tick & 3u) == 0u) {
            ui.flush_pending_chart_sync();
            bool clap_pushed_state = false;
            if (auto* shm = audio.shared_sync()) {
                uint32_t cur_gen = shm->state_generation.load(std::memory_order_acquire);
                clap_pushed_state = (shm->clap_state_dirty.load(std::memory_order_acquire) != 0u) ||
                                    (cur_gen != 0u && cur_gen != last_seen_shm_gen);
            }
            audio.sync_state_with_clap_shm(session, sess_mutex, false);
            if (auto* shm = audio.shared_sync()) {
                last_seen_shm_gen = shm->state_generation.load(std::memory_order_acquire);
            }
            if (clap_pushed_state && !no_sync && key_override.empty()) {
                bool follow = false;
                {
                    std::lock_guard<std::mutex> lk(sess_mutex);
                    follow = session.follow_daw_key;
                }
                if (follow) key_watcher.trigger_now();
            }
        }

        // Offload newly completed loop-wrap takes to a managed background worker
        CompletedTakeCapture cap;
        while (audio.pop_completed_capture(cap)) {
            spawn_managed([&audio, &session, &sess_mutex, &ui, c = std::move(cap)]() mutable {
                int new_idx = -1;
                std::string toast;
                {
                    std::lock_guard<std::mutex> lk(sess_mutex);
                    new_idx = audio.finalize_captured_take(session, std::move(c));
                    if (new_idx >= 0 && new_idx < static_cast<int>(session.takes.size())) {
                        auto& tk = session.takes[static_cast<size_t>(new_idx)];
                        tk.guide_chart_hash = compute_active_guide_chart_hash(session.vocal_guide);
                        if (!tk.vocal_audit.valid && !tk.raw_audio.empty()) {
                            tk.vocal_audit = analyze_vocal_diction_and_vowels(
                                tk.raw_audio, SAMPLE_RATE, static_cast<float>(std::max(40.0, session.bpm)),
                                session.timeline_start_beat, &tk.mic_diag, &tk);
                        }
                        if (!session.bw_project_dir.empty() || !session.project_dir.empty()) {
                            migrate_vault_takes_to_project(session);
                        }
                        auto short_rack_label = [](const std::string& r) -> std::string {
                            if (r.find("punk-shout") != std::string::npos) return "Rock Wall";
                            if (r.find("velvet") != std::string::npos) return "Velvet Cloud";
                            if (r.find("glaive") != std::string::npos) return "Glaive Chop";
                            if (r.find("demon") != std::string::npos) return "Punk Shout";
                            return r.empty() ? "NOVA FX" : r;
                        };
                        std::ostringstream ts;
                        ts << std::fixed << std::setprecision(0)
                           << tk.name << ": Pitch " << tk.guide_score.pitch_pct << "%, Pocket "
                           << tk.guide_score.pocket_ms << "ms";
                        if (tk.vocal_audit.valid) {
                            ts << " | DIC " << tk.vocal_audit.diction_score
                               << " VOW " << tk.vocal_audit.vowel_score
                               << " | Fit: " << short_rack_label(tk.vocal_audit.best_fx_rack);
                        }
                        if (!tk.mic_diag.warnings.empty()) {
                            ts << " — " << tk.mic_diag.warnings[0];
                        } else {
                            ts << " — Clean AKG P120 headroom!";
                        }
                        toast = ts.str();
                    }
                }
                if (new_idx >= 0) {
                    ui.notify_take_captured(toast);
                    ui.set_status(toast);
                    audio.sync_state_with_clap_shm(session, sess_mutex, true);
                }
            });
        }

        ui.render_frame();

        // Explicit 60fps frame pacing (since SwapInterval(0) avoids Wayland wl_surface_frame stalls!)
        if (high_fps) {
            const uint64_t elapsed_ns = SDL_GetTicksNS() - frame_start_ns;
            constexpr uint64_t TARGET_FRAME_NS = 16'000'000ULL;
            if (elapsed_ns < TARGET_FRAME_NS) {
                std::this_thread::sleep_for(std::chrono::nanoseconds(TARGET_FRAME_NS - elapsed_ns));
            }
        }
    }

    ipc.stop();
    key_watcher.shutdown();
    bw_seeker.shutdown();
    {
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lk(bg_threads_mutex);
            to_join.swap(bg_threads);
        }
        for (auto& t : to_join) {
            if (t.joinable()) t.join();
        }
    }
    flush_atomic_autosave(session, sess_mutex);
    audio.sync_state_with_clap_shm(session, sess_mutex, true);
    audio.shutdown();
    ui.shutdown();
    SDL_Quit();
    return 0;
}
