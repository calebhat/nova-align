#include "bitwig_client.h"
#include "dsp_engine.h"

#include <sndfile.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace nova_align {

namespace fs = std::filesystem;

namespace {

std::string json_esc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

std::string to_lower_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

int resolve_bitwig_agent_port() {
    if (const char* env_port = std::getenv("BITWIG_AGENT_PORT"); env_port && env_port[0] != '\0') {
        char* endp = nullptr;
        long v = std::strtol(env_port, &endp, 10);
        if (endp != env_port && *endp == '\0' && v >= 1 && v <= 65535) {
            return static_cast<int>(v);
        }
    }
    return 61172;
}

// Minimal NDJSON-over-TCP RPC call to bitwig-agent on 127.0.0.1:$BITWIG_AGENT_PORT (default 61172)
bool bitwig_rpc(const std::string& method, const std::string& params_json,
                std::string& out_response, int timeout_ms = 8000) {
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return false;

    struct timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(resolve_bitwig_agent_port()));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

    if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close(fd);
        return false;
    }

    static int req_seq = 1;
    std::ostringstream req;
    req << "{\"protocol\":\"0.5\",\"id\":\"" << (req_seq++)
        << "\",\"method\":\"" << json_esc(method)
        << "\",\"params\":" << (params_json.empty() ? "{}" : params_json)
        << ",\"timeoutMs\":" << timeout_ms << "}\n";
    std::string payload = req.str();

    size_t sent = 0;
    while (sent < payload.size()) {
        ssize_t n = send(fd, payload.data() + sent, payload.size() - sent, 0);
        if (n <= 0) {
            close(fd);
            return false;
        }
        sent += static_cast<size_t>(n);
    }

    out_response.clear();
    char buf[4096];
    while (true) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        out_response.append(buf, static_cast<size_t>(n));
        if (out_response.find('\n') != std::string::npos) break;
    }
    close(fd);
    return !out_response.empty();
}

std::string read_udp_bridge_token() {
    if (const char* env_tok = std::getenv("AGENT_BRIDGE_FOR_BITWIG_TOKEN"); env_tok && env_tok[0] != '\0') {
        return std::string(env_tok);
    }
    const char* home = std::getenv("HOME");
    std::vector<fs::path> cands;
    if (const char* env_file = std::getenv("AGENT_BRIDGE_FOR_BITWIG_TOKEN_FILE"); env_file && env_file[0] != '\0') {
        cands.push_back(fs::path(env_file));
    }
    if (home) {
        cands.push_back(fs::path(home) / ".config" / "agent-bridge-for-bitwig" / "bridge-token");
        cands.push_back(fs::path(home) / ".local" / "share" / "agent-bridge-for-bitwig" / "bridge-token");
    }
    if (const char* env_root = std::getenv("NOVA_REPO_ROOT"); env_root && env_root[0] != '\0') {
        cands.push_back(fs::path(env_root) / "node_modules" / "agent-bridge-for-bitwig" / "data" / "bridge-token");
    }
    for (const auto& p : cands) {
        std::ifstream ifs(p);
        if (!ifs) continue;
        std::string tok;
        std::getline(ifs, tok);
        while (!tok.empty() && (tok.back() == '\r' || tok.back() == '\n' || tok.back() == ' ')) tok.pop_back();
        if (!tok.empty()) return tok;
    }
    return "";
}

// Lightweight Agent Bridge for Bitwig UDP 127.0.0.1:50701 RPC (used for Slot-0 delete_device & track arm cleanup!)
// Guarded so isolated sandbox ports (BITWIG_AGENT_PORT != 61172) NEVER send UDP mutations to live Bitwig :50701!
bool bitwig_udp_rpc(const std::string& method, const std::string& params_json,
                    std::string& out_response, int timeout_ms = 4000) {
    if (resolve_bitwig_agent_port() != 61172) return false;
    std::string token = read_udp_bridge_token();
    if (token.empty()) return false;

    int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return false;

    sockaddr_in local{};
    local.sin_family = AF_INET;
    local.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    local.sin_port = 0;
    if (bind(fd, reinterpret_cast<sockaddr*>(&local), sizeof(local)) != 0) {
        close(fd);
        return false;
    }
    socklen_t llen = sizeof(local);
    if (getsockname(fd, reinterpret_cast<sockaddr*>(&local), &llen) != 0) {
        close(fd);
        return false;
    }
    uint16_t reply_port = ntohs(local.sin_port);

    struct timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    static uint64_t udp_seq = 1;
    std::string req_id = "nova-align-" + std::to_string(getpid()) + "-" + std::to_string(udp_seq++);

    std::ostringstream pkt;
    pkt << "{\"protocol\":\"agent-bridge-for-bitwig/1\""
        << ",\"token\":\"" << json_esc(token) << "\""
        << ",\"id\":\"" << req_id << "\""
        << ",\"method\":\"" << json_esc(method) << "\""
        << ",\"params\":" << (params_json.empty() ? "{}" : params_json)
        << ",\"replyPort\":" << reply_port
        << ",\"timeoutMs\":" << timeout_ms << "}";
    std::string payload = pkt.str();

    sockaddr_in dst{};
    dst.sin_family = AF_INET;
    dst.sin_port = htons(50701);
    inet_pton(AF_INET, "127.0.0.1", &dst.sin_addr);

    if (sendto(fd, payload.data(), payload.size(), 0,
               reinterpret_cast<sockaddr*>(&dst), sizeof(dst)) < 0) {
        close(fd);
        return false;
    }

    char buf[65536];
    ssize_t n = recvfrom(fd, buf, sizeof(buf) - 1, 0, nullptr, nullptr);
    close(fd);
    if (n <= 0) return false;
    buf[n] = '\0';
    out_response.assign(buf, static_cast<size_t>(n));
    return out_response.find("\"ok\":true") != std::string::npos ||
           out_response.find("\"ok\": true") != std::string::npos;
}

// Convert relative dB (-24..+6) to Bitwig normalized volume fader (0 dB ~= 0.7937 in Bitwig's cubic/log scale)
double db_to_bitwig_volume(float gain_db) {
    double lin = std::pow(10.0, std::clamp(static_cast<double>(gain_db), -48.0, 6.0) / 20.0);
    // Bitwig 0 dB unity sits at ~0.7937 (lin_max = 2.0 at +6 dB => cbrt(lin / 2.0))
    return std::clamp(std::cbrt(lin / 2.0), 0.0, 1.0);
}

// Stop Bitwig transport via :61172 (mandatory precondition before clips.import!)
void stop_bitwig_transport() {
    std::string resp;
    bitwig_rpc("transport.set", "{\"playing\":false}", resp, 3000);
}

// Forward declarations for JSON helpers used below
std::string j_get_str(const std::string& json, const std::string& key, size_t start);
size_t j_find_matching(const std::string& s, size_t open_pos);

// Inspect Slot 0 of a newly duplicated track via :61172 devices.list; if it is NOVA Align,
// strip Slot 0 via UDP :50701 delete_device (preserving 100% of downstream NOVASynthFX!) and disarm the track!
void strip_cloned_nova_align_and_disarm(const std::string& new_tid, const std::string& new_tname) {
    if (new_tid.empty()) return;
    std::ostringstream p_devs;
    p_devs << "{\"track\":{\"kind\":\"track\",\"id\":\"" << json_esc(new_tid)
           << "\",\"name\":\"" << json_esc(new_tname) << "\"}}";
    std::string dev_resp;
    if (bitwig_rpc("devices.list", p_devs.str(), dev_resp, 5000)) {
        // Locate first device object in `"devices":[{...}]`
        size_t dp = dev_resp.find("\"devices\"");
        if (dp != std::string::npos) {
            size_t arr_s = dev_resp.find('[', dp);
            size_t obj_s = (arr_s != std::string::npos) ? dev_resp.find('{', arr_s) : std::string::npos;
            size_t obj_e = (obj_s != std::string::npos) ? j_find_matching(dev_resp, obj_s) : std::string::npos;
            if (obj_s != std::string::npos && obj_e != std::string::npos) {
                std::string first_dev = dev_resp.substr(obj_s, obj_e - obj_s + 1);
                std::string dname = j_get_str(first_dev, "name", 0);
                std::string low_d = to_lower_str(dname);
                if (low_d.find("nova align") != std::string::npos || low_d.find("novaalign") != std::string::npos) {
                    std::ostringstream p_del;
                    p_del << "{\"what\":\"device\",\"trackId\":\"" << json_esc(new_tid)
                          << "\",\"deviceIndex\":0,\"deviceName\":\"" << json_esc(dname) << "\"}";
                    std::string del_resp;
                    bitwig_udp_rpc("delete", p_del.str(), del_resp, 5000);
                }
            }
        }
    }
    // Always disarm duplicated layer tracks so only Live Vocals stays record-armed!
    std::ostringstream p_arm;
    p_arm << "{\"trackId\":\"" << json_esc(new_tid) << "\",\"arm\":false,\"solo\":false}";
    std::string arm_resp;
    bitwig_udp_rpc("set_track", p_arm.str(), arm_resp, 4000);
}

void restore_live_vocals_arm(const std::string& live_tid) {
    if (live_tid.empty()) return;
    std::ostringstream p_arm;
    p_arm << "{\"trackId\":\"" << json_esc(live_tid)
          << "\",\"arm\":true,\"select\":true,\"mute\":false,\"solo\":false}";
    std::string arm_resp;
    bitwig_udp_rpc("set_track", p_arm.str(), arm_resp, 4000);
}

// Decode a JSON string literal starting at `quote_pos` (pointing to opening '"').
// Translates Unicode musical sharp (\u266f) -> '#' and flat (\u266d) -> 'b'.
bool j_read_quoted_str(const std::string& json, size_t quote_pos, std::string& out, size_t* out_next_pos = nullptr) {
    out.clear();
    if (quote_pos >= json.size() || json[quote_pos] != '"') return false;
    size_t p = quote_pos + 1;
    while (p < json.size() && json[p] != '"') {
        if (json[p] == '\\' && p + 1 < json.size()) {
            ++p;
            char esc = json[p];
            if (esc == 'u' && p + 4 < json.size()) {
                unsigned int cp = 0;
                bool ok = true;
                for (int k = 1; k <= 4; ++k) {
                    char h = json[p + k];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= static_cast<unsigned int>(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned int>(10 + (h - 'a'));
                    else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned int>(10 + (h - 'A'));
                    else { ok = false; break; }
                }
                if (ok) {
                    if (cp == 0x266Fu) {
                        out.push_back('#');
                    } else if (cp == 0x266Du) {
                        out.push_back('b');
                    } else if (cp > 0 && cp < 128) {
                        out.push_back(static_cast<char>(cp));
                    }
                    p += 5;
                    continue;
                }
            } else if (esc == 'n') { out.push_back('\n'); ++p; continue; }
            else if (esc == 'r') { out.push_back('\r'); ++p; continue; }
            else if (esc == 't') { out.push_back('\t'); ++p; continue; }
        }
        out.push_back(json[p++]);
    }
    if (p >= json.size() || json[p] != '"') return false;
    if (out_next_pos) *out_next_pos = p + 1;
    return true;
}

// Find the value start offset for a TOP-LEVEL `"key"` inside a JSON object `{...}`.
// Skips nested `{}` and `[]` so inner keys (e.g. `"options"`, `"track"`, `"ref"`) never collide.
size_t j_find_top_level_val(const std::string& obj, const std::string& key) {
    size_t i = 0;
    while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
    if (i >= obj.size() || obj[i] != '{') return std::string::npos;

    int depth = 0;
    bool in_str = false;
    while (i < obj.size()) {
        char c = obj[i];
        if (in_str) {
            if (c == '\\') { i += 2; continue; }
            if (c == '"') in_str = false;
            ++i;
            continue;
        }
        if (c == '"') {
            if (depth == 1) {
                std::string k;
                size_t next_pos = i;
                if (!j_read_quoted_str(obj, i, k, &next_pos)) return std::string::npos;
                size_t j = next_pos;
                while (j < obj.size() && std::isspace(static_cast<unsigned char>(obj[j]))) ++j;
                if (j < obj.size() && obj[j] == ':') {
                    ++j;
                    while (j < obj.size() && std::isspace(static_cast<unsigned char>(obj[j]))) ++j;
                    if (k == key) return j;
                    i = j;
                    continue;
                }
                i = next_pos;
                continue;
            }
            in_str = true;
            ++i;
            continue;
        }
        if (c == '{' || c == '[') {
            ++depth;
        } else if (c == '}' || c == ']') {
            --depth;
            if (depth <= 0) break;
        }
        ++i;
    }
    return std::string::npos;
}

std::string j_get_top_str(const std::string& obj, const std::string& key, bool* out_found = nullptr) {
    if (out_found) *out_found = false;
    size_t v = j_find_top_level_val(obj, key);
    if (v == std::string::npos || v >= obj.size() || obj[v] != '"') return "";
    std::string val;
    if (!j_read_quoted_str(obj, v, val)) return "";
    if (out_found) *out_found = true;
    return val;
}

double j_get_top_num(const std::string& obj, const std::string& key, double def, bool* out_found = nullptr) {
    if (out_found) *out_found = false;
    size_t v = j_find_top_level_val(obj, key);
    if (v == std::string::npos || v >= obj.size()) return def;
    char c = obj[v];
    if (!(c == '-' || c == '+' || std::isdigit(static_cast<unsigned char>(c)))) return def;
    try {
        size_t consumed = 0;
        double d = std::stod(obj.substr(v), &consumed);
        if (consumed > 0 && std::isfinite(d)) {
            if (out_found) *out_found = true;
            return d;
        }
    } catch (...) {}
    return def;
}

bool j_get_top_bool(const std::string& obj, const std::string& key, bool def = false, bool* out_found = nullptr) {
    if (out_found) *out_found = false;
    size_t v = j_find_top_level_val(obj, key);
    if (v == std::string::npos || v >= obj.size()) return def;
    if (obj.compare(v, 4, "true") == 0) {
        if (out_found) *out_found = true;
        return true;
    }
    if (obj.compare(v, 5, "false") == 0) {
        if (out_found) *out_found = true;
        return false;
    }
    return def;
}

std::string j_get_top_obj(const std::string& obj, const std::string& key) {
    size_t v = j_find_top_level_val(obj, key);
    if (v == std::string::npos || v >= obj.size() || obj[v] != '{') return "";
    size_t end = j_find_matching(obj, v);
    if (end == std::string::npos) return "";
    return obj.substr(v, end - v + 1);
}

bool parse_strict_root_pc(const std::string& raw, int32_t& out_pc, std::string* out_tail = nullptr) {
    size_t pos = raw.find_first_not_of(" \t\r\n");
    if (pos == std::string::npos) return false;
    std::string s = raw.substr(pos);

    char letter = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
    int pc = -1;
    switch (letter) {
        case 'C': pc = 0; break;
        case 'D': pc = 2; break;
        case 'E': pc = 4; break;
        case 'F': pc = 5; break;
        case 'G': pc = 7; break;
        case 'A': pc = 9; break;
        case 'B': pc = 11; break;
        default: return false;
    }
    size_t idx = 1;
    if (idx < s.size() && (s[idx] == '#' || s[idx] == 'b')) {
        pc = (pc + (s[idx] == '#' ? 1 : 11)) % 12;
        ++idx;
    } else if (idx + 2 < s.size() &&
               static_cast<unsigned char>(s[idx]) == 0xE2u &&
               static_cast<unsigned char>(s[idx + 1]) == 0x99u &&
               (static_cast<unsigned char>(s[idx + 2]) == 0xAFu || static_cast<unsigned char>(s[idx + 2]) == 0xADu)) {
        pc = (pc + (static_cast<unsigned char>(s[idx + 2]) == 0xAFu ? 1 : 11)) % 12;
        idx += 3;
    }

    // Reject non-note words like "bad", "flat", "auto" where an unexpected alpha follows the note letter.
    if (idx < s.size()) {
        char nxt = s[idx];
        bool ok_boundary = std::isspace(static_cast<unsigned char>(nxt)) ||
                           nxt == '/' || nxt == '-' || nxt == '_' ||
                           nxt == 'm' || nxt == 'M';
        if (!ok_boundary) return false;
        // If 'm'/'M' directly follows the note, only accept "m", "min*", "maj*"
        if (nxt == 'm' || nxt == 'M') {
            std::string rem = to_lower_str(s.substr(idx));
            if (rem != "m" && rem.rfind("min", 0) != 0 && rem.rfind("maj", 0) != 0) {
                return false;
            }
        }
    }

    out_pc = pc;
    if (out_tail) *out_tail = s.substr(idx);
    return true;
}

bool parse_strict_scale_kind(const std::string& raw, int32_t& out_scale) {
    size_t p0 = raw.find_first_not_of(" \t\r\n");
    if (p0 == std::string::npos) return false;
    size_t p1 = raw.find_last_not_of(" \t\r\n");
    std::string low = to_lower_str(raw.substr(p0, p1 - p0 + 1));
    if (low.empty()) return false;

    if (low.find("chrom") != std::string::npos) {
        out_scale = SCALE_CHROMATIC;
        return true;
    }
    if (low.find("pent") != std::string::npos) {
        out_scale = (low.find("min") != std::string::npos) ? SCALE_PENTATONIC_MINOR : SCALE_PENTATONIC_MAJOR;
        return true;
    }
    if (low.find("harm") != std::string::npos && low.find("min") != std::string::npos) {
        out_scale = SCALE_HARMONIC_MINOR;
        return true;
    }
    if (low.find("dorian") != std::string::npos) {
        out_scale = SCALE_DORIAN;
        return true;
    }
    if (low.find("mixo") != std::string::npos) {
        out_scale = SCALE_MIXOLYDIAN;
        return true;
    }
    if (low.find("min") != std::string::npos || low == "m" ||
        low.find("aeolian") != std::string::npos || low.find("phryg") != std::string::npos ||
        low.find("locrian") != std::string::npos) {
        out_scale = SCALE_MINOR;
        return true;
    }
    if (low.find("maj") != std::string::npos || low.find("ionian") != std::string::npos ||
        low.find("lydian") != std::string::npos) {
        out_scale = SCALE_MAJOR;
        return true;
    }
    return false;
}

bool scale_kind_from_bitmask(int mask, int32_t& out_scale) {
    switch (mask) {
        case 2741: out_scale = SCALE_MAJOR; return true;
        case 1453: out_scale = SCALE_MINOR; return true;
        case 2477: out_scale = SCALE_HARMONIC_MINOR; return true;
        case 1709: out_scale = SCALE_DORIAN; return true;
        case 1717: out_scale = SCALE_MIXOLYDIAN; return true;
        case 661:  out_scale = SCALE_PENTATONIC_MAJOR; return true;
        case 1193: out_scale = SCALE_PENTATONIC_MINOR; return true;
        case 4095: out_scale = SCALE_CHROMATIC; return true;
        default: return false;
    }
}

double audio_file_duration_sec(const fs::path& path) {
    SF_INFO info{};
    SNDFILE* sf = sf_open(path.c_str(), SFM_READ, &info);
    if (!sf) return -1.0;
    double dur = (info.samplerate > 0 && info.frames > 0)
        ? (static_cast<double>(info.frames) / static_cast<double>(info.samplerate))
        : -1.0;
    sf_close(sf);
    return dur;
}

bool is_audio_extension(const std::string& ext_low) {
    return ext_low == ".wav" || ext_low == ".flac" || ext_low == ".aif" || ext_low == ".aiff";
}

bool is_strict_track_recording_stem(const std::string& stem_low, const std::string& track_low) {
    if (track_low.empty()) return false;
    if (stem_low == track_low) return true;
    if (stem_low.size() <= track_low.size() + 1) return false;
    if (stem_low.rfind(track_low, 0) != 0) return false;
    char sep = stem_low[track_low.size()];
    if (sep == '-' || sep == '_') return true;
    if (sep == ' ') {
        // Accept `<TrackName> <digits>` (e.g. "Live Vocals 25") while rejecting
        // sibling track recordings like "Live Vocals 2-1" or "Live Vocals white noise-1".
        bool all_digits = true;
        for (size_t i = track_low.size() + 1; i < stem_low.size(); ++i) {
            if (!std::isdigit(static_cast<unsigned char>(stem_low[i]))) {
                all_digits = false;
                break;
            }
        }
        return all_digits;
    }
    return false;
}

// Extract string value for `"key":"val"` from JSON slice
std::string j_get_str(const std::string& json, const std::string& key, size_t start = 0) {
    std::string pat = "\"" + key + "\"";
    size_t p = json.find(pat, start);
    if (p == std::string::npos) return "";
    p = json.find(':', p + pat.size());
    if (p == std::string::npos) return "";
    p = json.find('"', p + 1);
    if (p == std::string::npos) return "";
    ++p;
    std::string out;
    while (p < json.size() && json[p] != '"') {
        if (json[p] == '\\' && p + 1 < json.size()) {
            ++p;
            if (json[p] == 'u' && p + 4 < json.size()) {
                unsigned int cp = 0;
                bool ok = true;
                for (int k = 1; k <= 4; ++k) {
                    char h = json[p + k];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= static_cast<unsigned int>(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned int>(10 + (h - 'a'));
                    else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned int>(10 + (h - 'A'));
                    else { ok = false; break; }
                }
                if (ok && cp > 0 && cp < 128) {
                    out.push_back(static_cast<char>(cp));
                    p += 5;
                    continue;
                }
            }
        }
        out.push_back(json[p++]);
    }
    return out;
}

double j_get_num(const std::string& json, const std::string& key, double def, size_t start = 0) {
    std::string pat = "\"" + key + "\"";
    size_t p = json.find(pat, start);
    if (p == std::string::npos) return def;
    p = json.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    ++p;
    while (p < json.size() && (json[p] == ' ' || json[p] == '\t')) ++p;
    try { return std::stod(json.substr(p)); } catch (...) { return def; }
}

bool j_get_bool(const std::string& json, const std::string& key, bool def = false, size_t start = 0) {
    std::string pat = "\"" + key + "\"";
    size_t p = json.find(pat, start);
    if (p == std::string::npos) return def;
    p = json.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    ++p;
    while (p < json.size() && (json[p] == ' ' || json[p] == '\t')) ++p;
    if (json.compare(p, 4, "true") == 0) return true;
    if (json.compare(p, 5, "false") == 0) return false;
    return def;
}

bool j_any_str_eq(const std::string& json, const std::string& key, const std::string& want) {
    std::string pat = "\"" + key + "\"";
    size_t pos = 0;
    while ((pos = json.find(pat, pos)) != std::string::npos) {
        if (j_get_str(json, key, pos) == want) return true;
        pos += pat.size();
    }
    return false;
}

// Find matching closing brace/bracket in JSON string
size_t j_find_matching(const std::string& s, size_t open_pos) {
    if (open_pos >= s.size()) return std::string::npos;
    char open_c = s[open_pos];
    char close_c = (open_c == '{') ? '}' : ']';
    int depth = 0;
    bool in_str = false;
    for (size_t i = open_pos; i < s.size(); ++i) {
        char c = s[i];
        if (in_str) {
            if (c == '\\') { ++i; continue; }
            if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') { in_str = true; continue; }
        if (c == open_c) ++depth;
        else if (c == close_c) {
            --depth;
            if (depth == 0) return i;
        }
    }
    return std::string::npos;
}

bool looks_like_vocal_track(const std::string& name) {
    std::string low = to_lower_str(name);
    return low.find("vox") != std::string::npos
        || low.find("voc") != std::string::npos
        || low.find("lead") != std::string::npos
        || low.find("double") != std::string::npos
        || low.find("falsetto") != std::string::npos
        || low.find("harm") != std::string::npos
        || low.find("sing") != std::string::npos
        || low.find("choir") != std::string::npos
        || low.find("adlib") != std::string::npos
        || low.find("whisper") != std::string::npos;
}

// Import a rendered WAV onto a Bitwig arranger track at `start_beat` with stretch="raw".
// Tries direct arranger import first, falling back to empty launcher slot -> clips.copy -> delete slot.
bool import_wav_to_bitwig_arranger(const std::string& track_id, const std::string& track_name,
                                   double start_beat, const std::string& wav_path, std::string& err_msg) {
    std::ostringstream track_ref;
    track_ref << "{\"kind\":\"track\",\"id\":\"" << json_esc(track_id)
              << "\",\"name\":\"" << json_esc(track_name) << "\"}";

    std::ostringstream p_direct;
    p_direct << "{\"to\":{\"track\":" << track_ref.str()
             << ",\"start\":" << std::fixed << std::setprecision(6) << start_beat
             << "},\"path\":\"" << json_esc(wav_path)
             << "\",\"stretch\":\"raw\"}";

    std::string resp;
    if (bitwig_rpc("clips.import", p_direct.str(), resp, 15000)) {
        if (resp.find("\"error\"") == std::string::npos && resp.find("\"failed\"") == std::string::npos) {
            return true;
        }
    }

    // Protocol 0.5 launcher-slot flow: query launcher.list for first empty slot (keeps scene.name!)
    std::string ll_resp;
    if (bitwig_rpc("launcher.list", "{\"target\":" + track_ref.str() + "}", ll_resp, 10000)) {
        size_t sp = ll_resp.find("\"slots\"");
        size_t arr_s = (sp != std::string::npos) ? ll_resp.find('[', sp) : std::string::npos;
        size_t arr_e = (arr_s != std::string::npos) ? j_find_matching(ll_resp, arr_s) : std::string::npos;
        if (arr_s != std::string::npos && arr_e != std::string::npos) {
            size_t pos = arr_s + 1;
            while (pos < arr_e) {
                size_t os = ll_resp.find('{', pos);
                if (os == std::string::npos || os >= arr_e) break;
                size_t oe = j_find_matching(ll_resp, os);
                if (oe == std::string::npos || oe > arr_e) break;
                std::string sobj = ll_resp.substr(os, oe - os + 1);
                if (!j_get_bool(sobj, "hasContent", true, 0)) {
                    size_t rp = sobj.find("\"ref\"");
                    size_t r_os = (rp != std::string::npos) ? sobj.find('{', rp) : std::string::npos;
                    size_t r_oe = (r_os != std::string::npos) ? j_find_matching(sobj, r_os) : std::string::npos;
                    if (r_os != std::string::npos && r_oe != std::string::npos) {
                        std::string slot_ref = sobj.substr(r_os, r_oe - r_os + 1);
                        std::ostringstream p_slot;
                        p_slot << "{\"to\":" << slot_ref
                               << ",\"path\":\"" << json_esc(wav_path)
                               << "\",\"stretch\":\"raw\"}";
                        if (bitwig_rpc("clips.import", p_slot.str(), resp, 15000) &&
                            resp.find("\"error\"") == std::string::npos) {
                            std::string clip_ref;
                            // Protocol 0.5 returns `result.ref` (preferred) or `result.clip`; fallback to re-reading launcher.list `slot.clip`!
                            for (const char* rkey : {"\"clip\"", "\"ref\""}) {
                                size_t cp = resp.find(rkey);
                                size_t c_os = (cp != std::string::npos) ? resp.find('{', cp) : std::string::npos;
                                size_t c_oe = (c_os != std::string::npos) ? j_find_matching(resp, c_os) : std::string::npos;
                                if (c_os != std::string::npos && c_oe != std::string::npos) {
                                    std::string cand = resp.substr(c_os, c_oe - c_os + 1);
                                    if (j_get_str(cand, "kind", 0) == "clip" && !j_get_str(cand, "name", 0).empty()) {
                                        clip_ref = cand;
                                        break;
                                    }
                                }
                            }
                            if (clip_ref.empty()) {
                                std::string sc_name = j_get_str(slot_ref, "name", slot_ref.find("\"scene\"") != std::string::npos ? slot_ref.find("\"scene\"") : 0);
                                int sc_idx = static_cast<int>(j_get_num(slot_ref, "index", 0.0, slot_ref.find("\"scene\"") != std::string::npos ? slot_ref.find("\"scene\"") : 0));
                                std::string ll2;
                                if (bitwig_rpc("launcher.list", "{\"target\":" + track_ref.str() + "}", ll2, 10000)) {
                                    size_t sp2 = ll2.find("\"slots\"");
                                    size_t a2s = (sp2 != std::string::npos) ? ll2.find('[', sp2) : std::string::npos;
                                    size_t a2e = (a2s != std::string::npos) ? j_find_matching(ll2, a2s) : std::string::npos;
                                    size_t p2 = (a2s != std::string::npos) ? (a2s + 1) : ll2.size();
                                    while (p2 < (a2e != std::string::npos ? a2e : 0)) {
                                        size_t o2s = ll2.find('{', p2);
                                        if (o2s == std::string::npos || o2s >= a2e) break;
                                        size_t o2e = j_find_matching(ll2, o2s);
                                        if (o2e == std::string::npos || o2e > a2e) break;
                                        std::string s2 = ll2.substr(o2s, o2e - o2s + 1);
                                        size_t scp = s2.find("\"scene\"");
                                        if (scp != std::string::npos &&
                                            static_cast<int>(j_get_num(s2, "index", -1.0, scp)) == sc_idx) {
                                            size_t clp = s2.find("\"clip\"");
                                            size_t cls = (clp != std::string::npos) ? s2.find('{', clp) : std::string::npos;
                                            size_t cle = (cls != std::string::npos) ? j_find_matching(s2, cls) : std::string::npos;
                                            if (cls != std::string::npos && cle != std::string::npos) {
                                                clip_ref = s2.substr(cls, cle - cls + 1);
                                            }
                                            break;
                                        }
                                        p2 = o2e + 1;
                                    }
                                }
                                (void)sc_name;
                            }
                            if (clip_ref.empty()) {
                                err_msg = "clips.import succeeded but failed to resolve clip ref for " + track_name;
                                return false;
                            }
                            std::ostringstream p_copy;
                            p_copy << "{\"from\":" << clip_ref
                                   << ",\"to\":{\"track\":" << track_ref.str()
                                   << ",\"start\":" << std::fixed << std::setprecision(6) << start_beat << "}}";
                            std::string copy_resp;
                            bool copied = bitwig_rpc("clips.copy", p_copy.str(), copy_resp, 10000) &&
                                          copy_resp.find("\"error\"") == std::string::npos;
                            std::string del_resp;
                            bitwig_rpc("clips.delete", "{\"target\":" + clip_ref + "}", del_resp, 5000);
                            if (copied) return true;
                            err_msg = "clips.copy failed for " + track_name + ": " + copy_resp;
                            return false;
                        }
                        break;
                    }
                }
                pos = oe + 1;
            }
        }
    }

    err_msg = "clips.import failed for " + track_name;
    return false;
}

std::string sanitize_filename(const std::string& name) {
    std::string safe = name;
    for (char& c : safe) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '-' && c != '_' && c != ' ') c = '_';
    }
    while (!safe.empty() && safe.back() == ' ') safe.pop_back();
    while (!safe.empty() && safe.front() == ' ') safe.erase(safe.begin());
    return safe.empty() ? "Take" : safe;
}

fs::path resolve_export_dir(const Session& session) {
    fs::path out_dir;
    if (!session.project_dir.empty() && fs::exists(session.project_dir)) {
        out_dir = fs::path(session.project_dir) / "recordings" / "nova-align";
    } else if (!session.takes.empty() && !session.takes[0].source_wav_path.empty()) {
        out_dir = fs::path(session.takes[0].source_wav_path).parent_path() / "nova-align";
    } else {
        out_dir = "/tmp/nova-align-export";
    }
    std::error_code ec;
    fs::create_directories(out_dir, ec);
    return out_dir;
}

bool mute_clip_on_track(const std::string& track_id, const std::string& track_name,
                        const std::string& clip_name, double start_beat) {
    if (track_id.empty() || clip_name.empty()) return false;
    std::ostringstream p_mute;
    p_mute << "{\"target\":{\"kind\":\"clip\",\"track\":{\"kind\":\"track\",\"id\":\""
           << json_esc(track_id) << "\",\"name\":\"" << json_esc(track_name)
           << "\"},\"lane\":\"main\",\"start\":" << std::fixed << std::setprecision(6) << start_beat
           << ",\"name\":\"" << json_esc(clip_name)
           << "\"},\"muted\":true}";
    std::string m_resp;
    return bitwig_rpc("clips.set", p_mute.str(), m_resp, 5000) &&
           m_resp.find("\"error\"") == std::string::npos;
}

int mute_all_track_clips(const std::string& track_id, const std::string& track_name,
                         const std::vector<ClipOrigin>& clips,
                         const std::string& fallback_clip_name, double fallback_start_beat) {
    int muted_count = 0;
    if (!clips.empty()) {
        for (const auto& co : clips) {
            if (mute_clip_on_track(track_id, track_name, co.clip_name, co.start_beat)) {
                ++muted_count;
            }
        }
    } else if (!fallback_clip_name.empty()) {
        if (mute_clip_on_track(track_id, track_name, fallback_clip_name, fallback_start_beat)) {
            ++muted_count;
        }
    }
    return muted_count;
}

struct SmfNoteEvent {
    double beat = 0.0;
    double duration = 0.25;
    int pitch = 60;
    int velocity = 100;
};

bool read_vlq(const std::vector<uint8_t>& data, size_t& pos, uint32_t& out_val) {
    out_val = 0;
    for (int i = 0; i < 4; ++i) {
        if (pos >= data.size()) return false;
        uint8_t b = data[pos++];
        out_val = (out_val << 7) | (b & 0x7Fu);
        if ((b & 0x80u) == 0) return true;
    }
    return false;
}

// Parse Standard MIDI File (Type-0/Type-1) note events into beat-space for Bitwig clips.insert
bool parse_smf_notes_for_bitwig(const std::string& mid_path, std::vector<SmfNoteEvent>& out_notes,
                                double& out_length_beats) {
    out_notes.clear();
    out_length_beats = 4.0;

    std::ifstream ifs(mid_path, std::ios::binary);
    if (!ifs) return false;
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (data.size() < 14 || std::memcmp(data.data(), "MThd", 4) != 0) return false;

    auto be16 = [&](size_t off) -> uint16_t {
        return static_cast<uint16_t>((data[off] << 8) | data[off + 1]);
    };
    auto be32 = [&](size_t off) -> uint32_t {
        return (static_cast<uint32_t>(data[off]) << 24) |
               (static_cast<uint32_t>(data[off + 1]) << 16) |
               (static_cast<uint32_t>(data[off + 2]) << 8) |
               static_cast<uint32_t>(data[off + 3]);
    };

    uint32_t hdr_len = be32(4);
    uint16_t division = be16(12);
    double tpq = (division > 0 && (division & 0x8000u) == 0) ? static_cast<double>(division) : 480.0;

    size_t pos = 8 + hdr_len;
    double max_end_beat = 0.0;

    while (pos + 8 <= data.size()) {
        bool is_trk = (std::memcmp(data.data() + pos, "MTrk", 4) == 0);
        uint32_t chunk_len = be32(pos + 4);
        pos += 8;
        size_t chunk_end = std::min(data.size(), pos + static_cast<size_t>(chunk_len));

        if (is_trk) {
            uint64_t tick = 0;
            uint8_t running_status = 0;
            struct ActiveNote {
                double start_beat = 0.0;
                int velocity = 100;
                bool active = false;
            };
            ActiveNote active[128]{};

            size_t p = pos;
            while (p < chunk_end) {
                uint32_t delta = 0;
                if (!read_vlq(data, p, delta)) break;
                tick += delta;
                if (p >= chunk_end) break;

                uint8_t status = data[p];
                if (status & 0x80u) {
                    ++p;
                    if (status < 0xF0u) running_status = status;
                } else {
                    status = running_status;
                }

                uint8_t hi = status & 0xF0u;
                if (hi == 0x90u || hi == 0x80u) {
                    if (p + 2 > chunk_end) break;
                    int note = data[p++] & 0x7Fu;
                    int vel = data[p++] & 0x7Fu;
                    double beat = static_cast<double>(tick) / tpq;
                    if (hi == 0x90u && vel > 0) {
                        if (active[note].active) {
                            double dur = std::max(0.0625, beat - active[note].start_beat);
                            out_notes.push_back({active[note].start_beat, dur, note, active[note].velocity});
                            max_end_beat = std::max(max_end_beat, active[note].start_beat + dur);
                        }
                        active[note] = {beat, vel, true};
                    } else if (active[note].active) {
                        double dur = std::max(0.0625, beat - active[note].start_beat);
                        out_notes.push_back({active[note].start_beat, dur, note, active[note].velocity});
                        max_end_beat = std::max(max_end_beat, active[note].start_beat + dur);
                        active[note].active = false;
                    }
                } else if (hi == 0xA0u || hi == 0xB0u || hi == 0xE0u) {
                    p += 2;
                } else if (hi == 0xC0u || hi == 0xD0u) {
                    p += 1;
                } else if (status == 0xFFu) {
                    if (p >= chunk_end) break;
                    ++p; // meta type
                    uint32_t mlen = 0;
                    if (!read_vlq(data, p, mlen)) break;
                    p += mlen;
                } else if (status == 0xF0u || status == 0xF7u) {
                    uint32_t slen = 0;
                    if (!read_vlq(data, p, slen)) break;
                    p += slen;
                } else {
                    break;
                }
            }
        }
        pos = chunk_end;
    }

    if (max_end_beat > 0.0) {
        out_length_beats = std::max(4.0, std::ceil(max_end_beat / 4.0) * 4.0);
    }
    return !out_notes.empty();
}

bool insert_midi_clip_to_bitwig(const std::string& track_id, const std::string& track_name,
                                double start_beat, double length_beats,
                                const std::string& clip_name,
                                const std::vector<SmfNoteEvent>& notes) {
    std::ostringstream track_ref;
    track_ref << "{\"kind\":\"track\",\"id\":\"" << json_esc(track_id)
              << "\",\"name\":\"" << json_esc(track_name) << "\"}";

    std::ostringstream notes_json;
    notes_json << "[";
    for (size_t i = 0; i < notes.size(); ++i) {
        if (i > 0) notes_json << ",";
        notes_json << "{\"beat\":" << std::fixed << std::setprecision(4) << notes[i].beat
                   << ",\"pitch\":" << notes[i].pitch
                   << ",\"velocity\":" << notes[i].velocity
                   << ",\"duration\":" << std::fixed << std::setprecision(4) << notes[i].duration << "}";
    }
    notes_json << "]";

    // Try direct arranger MIDI clip insertion first
    std::ostringstream p_direct;
    p_direct << "{\"to\":{\"track\":" << track_ref.str()
             << ",\"start\":" << std::fixed << std::setprecision(6) << start_beat
             << "},\"name\":\"" << json_esc(clip_name)
             << "\",\"length\":" << std::fixed << std::setprecision(4) << length_beats
             << ",\"notes\":" << notes_json.str() << "}";
    std::string resp;
    if (bitwig_rpc("clips.insert", p_direct.str(), resp, 12000) &&
        resp.find("\"error\"") == std::string::npos && resp.find("\"failed\"") == std::string::npos) {
        return true;
    }

    // Fallback: insert into launcher slot 0 -> clips.copy to arranger -> delete slot
    std::ostringstream slot_ref;
    slot_ref << "{\"kind\":\"slot\",\"track\":" << track_ref.str()
             << ",\"scene\":{\"kind\":\"scene\",\"index\":0}}";
    std::ostringstream p_slot;
    p_slot << "{\"to\":" << slot_ref.str()
           << ",\"name\":\"" << json_esc(clip_name)
           << "\",\"loop\":{\"length\":" << std::fixed << std::setprecision(4) << length_beats
           << "},\"notes\":" << notes_json.str() << "}";
    if (!bitwig_rpc("clips.insert", p_slot.str(), resp, 12000) ||
        resp.find("\"error\"") != std::string::npos) {
        return false;
    }

    std::ostringstream p_copy;
    p_copy << "{\"from\":" << slot_ref.str()
           << ",\"to\":{\"track\":" << track_ref.str()
           << ",\"lane\":\"main\",\"start\":" << std::fixed << std::setprecision(6) << start_beat << "}}";
    std::string copy_resp;
    bool copied = bitwig_rpc("clips.copy", p_copy.str(), copy_resp, 10000) &&
                  copy_resp.find("\"error\"") == std::string::npos;
    std::string del_resp;
    bitwig_rpc("clips.delete", "{\"target\":" + slot_ref.str() + "}", del_resp, 5000);
    return copied;
}

} // namespace

bool parse_daw_key_json(const std::string& json, int32_t& out_root_pc, int32_t& out_scale_kind) {
    if (json.empty()) return false;
    // Reject explicit RPC error payloads
    size_t err_v = j_find_top_level_val(json, "error");
    if (err_v != std::string::npos && err_v < json.size() && json.compare(err_v, 4, "null") != 0) {
        return false;
    }

    std::string scope = j_get_top_obj(json, "result");
    if (scope.empty()) scope = json;

    int32_t parsed_root = 0;
    int32_t parsed_scale = SCALE_MAJOR;
    bool has_root = false;
    bool has_scale = false;
    std::string embedded_tail;

    // 1. Parse root from nested `root` object (`{"value":5,"options":[...],"label":"F"}`),
    //    flat `root` string/number, `session-context.json` (`key_root`/`key_name`), or legacy `key`.
    std::string root_obj = j_get_top_obj(scope, "root");
    if (!root_obj.empty()) {
        bool has_val = false;
        double rv = j_get_top_num(root_obj, "value", -1.0, &has_val);
        int rvi = static_cast<int>(std::llround(rv));
        if (has_val && std::fabs(rv - rvi) < 1e-6 && rvi >= 0 && rvi <= 11) {
            parsed_root = rvi;
            has_root = true;
        }
        if (!has_root) {
            bool has_lbl = false;
            std::string rlbl = j_get_top_str(root_obj, "label", &has_lbl);
            if (has_lbl && parse_strict_root_pc(rlbl, parsed_root)) {
                has_root = true;
            }
        }
    } else {
        bool has_rstr = false;
        std::string rstr = j_get_top_str(scope, "root", &has_rstr);
        if (has_rstr && !rstr.empty()) {
            if (parse_strict_root_pc(rstr, parsed_root, &embedded_tail)) {
                has_root = true;
            }
        } else {
            bool has_rnum = false;
            double rv = j_get_top_num(scope, "root", -1.0, &has_rnum);
            int rvi = static_cast<int>(std::llround(rv));
            if (has_rnum && std::fabs(rv - rvi) < 1e-6 && rvi >= 0 && rvi <= 11) {
                parsed_root = rvi;
                has_root = true;
            }
        }
    }

    if (!has_root) {
        bool has_kr = false;
        double krv = j_get_top_num(scope, "key_root", -1.0, &has_kr);
        int kr = static_cast<int>(std::llround(krv));
        if (has_kr && std::fabs(krv - kr) < 1e-6 && kr >= 0 && kr <= 11) {
            parsed_root = kr;
            has_root = true;
        }
    }
    if (!has_root) {
        bool has_kn = false;
        std::string kn = j_get_top_str(scope, "key_name", &has_kn);
        if (has_kn && parse_strict_root_pc(kn, parsed_root, &embedded_tail)) {
            has_root = true;
        }
    }
    if (!has_root) {
        bool has_k = false;
        std::string k = j_get_top_str(scope, "key", &has_k);
        if (has_k && parse_strict_root_pc(k, parsed_root, &embedded_tail)) {
            has_root = true;
        }
    }

    if (!has_root) return false;

    // 2. Parse scale from nested `scale` object (`{"value":2741,"options":[...],"label":"Major"}`),
    //    `scaleName`, flat `scale`/`mode` string, `scale_id`, or embedded key suffix.
    std::string scale_obj = j_get_top_obj(scope, "scale");
    if (!scale_obj.empty()) {
        bool has_slbl = false;
        std::string slbl = j_get_top_str(scale_obj, "label", &has_slbl);
        if (has_slbl && parse_strict_scale_kind(slbl, parsed_scale)) {
            has_scale = true;
        }
        if (!has_scale) {
            bool has_sval = false;
            double sv = j_get_top_num(scale_obj, "value", -1.0, &has_sval);
            int svi = static_cast<int>(std::llround(sv));
            if (has_sval && std::fabs(sv - svi) < 1e-6 && scale_kind_from_bitmask(svi, parsed_scale)) {
                has_scale = true;
            }
        }
    }
    if (!has_scale) {
        bool has_sn = false;
        std::string sn = j_get_top_str(scope, "scaleName", &has_sn);
        if (has_sn && parse_strict_scale_kind(sn, parsed_scale)) {
            has_scale = true;
        }
    }
    if (!has_scale) {
        bool has_ss = false;
        std::string ss = j_get_top_str(scope, "scale", &has_ss);
        if (has_ss && parse_strict_scale_kind(ss, parsed_scale)) {
            has_scale = true;
        }
    }
    if (!has_scale) {
        bool has_md = false;
        std::string md = j_get_top_str(scope, "mode", &has_md);
        if (has_md && parse_strict_scale_kind(md, parsed_scale)) {
            has_scale = true;
        }
    }
    if (!has_scale) {
        bool has_sid = false;
        double sidv = j_get_top_num(scope, "scale_id", -1.0, &has_sid);
        int sid = static_cast<int>(std::llround(sidv));
        if (has_sid && std::fabs(sidv - sid) < 1e-6 && sid >= SCALE_CHROMATIC && sid <= SCALE_PENTATONIC_MINOR) {
            parsed_scale = sid;
            has_scale = true;
        }
    }
    if (!has_scale && !embedded_tail.empty()) {
        if (parse_strict_scale_kind(embedded_tail, parsed_scale)) {
            has_scale = true;
        }
    }

    // If an explicit `scale` or `mode` key was supplied with an invalid/unparseable value and nothing else parsed,
    // keep the caller's scale untouched only if no scale field existed; reject garbage root+scale payloads.
    if (!has_scale) {
        bool had_explicit_scale_field =
            (j_find_top_level_val(scope, "scale") != std::string::npos) ||
            (j_find_top_level_val(scope, "scaleName") != std::string::npos) ||
            (j_find_top_level_val(scope, "mode") != std::string::npos);
        if (had_explicit_scale_field) return false;
        parsed_scale = SCALE_MAJOR;
    }

    out_root_pc = parsed_root;
    out_scale_kind = parsed_scale;
    return true;
}

std::string resolve_clip_wav_path(const std::string& clip_name,
                                  const std::string& track_name,
                                  const std::string& preferred_project_dir,
                                  double expected_duration_sec,
                                  const std::vector<std::string>* used_paths,
                                  bool allow_fallback) {
    struct SearchEntry {
        fs::path dir;
        bool recursive = true;
    };
    std::vector<SearchEntry> search_dirs;
    std::unordered_set<std::string> seen_dirs;
    auto push_dir = [&](const fs::path& d, bool recursive) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) return;
        fs::path canon = fs::weakly_canonical(d, ec);
        std::string key = (ec ? d.string() : canon.string()) + (recursive ? ":R" : ":F");
        if (seen_dirs.insert(key).second) {
            search_dirs.push_back({d, recursive});
        }
    };

    if (!preferred_project_dir.empty()) {
        fs::path p(preferred_project_dir);
        push_dir(p / "recordings", true);
        push_dir(p, false);
    }
    const char* home = std::getenv("HOME");
    if (home) {
        fs::path proj_root = fs::path(home) / "Bitwig Studio" / "Projects";
        std::error_code ec;
        if (fs::is_directory(proj_root, ec)) {
            std::vector<std::pair<fs::file_time_type, fs::path>> projs;
            for (const auto& entry : fs::directory_iterator(proj_root, fs::directory_options::skip_permission_denied, ec)) {
                std::error_code e2;
                if (entry.is_directory(e2) && fs::is_directory(entry.path() / "recordings", e2)) {
                    auto mt = fs::last_write_time(entry.path() / "recordings", e2);
                    projs.push_back({mt, entry.path() / "recordings"});
                }
            }
            std::sort(projs.begin(), projs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (const auto& kv : projs) push_dir(kv.second, true);
        }
    }

    std::string want_clip = to_lower_str(clip_name);
    for (const char* ext : {".wav", ".flac", ".aiff", ".aif"}) {
        size_t elen = std::strlen(ext);
        if (want_clip.size() > elen && want_clip.compare(want_clip.size() - elen, elen, ext) == 0) {
            want_clip.resize(want_clip.size() - elen);
            break;
        }
    }
    std::string want_track = to_lower_str(track_name);
    const bool is_generic_unnamed = want_clip.empty() || (!want_track.empty() && want_clip == want_track);

    std::unordered_set<std::string> used_set;
    if (used_paths) {
        for (const auto& u : *used_paths) used_set.insert(u);
    }

    struct AudioCand {
        fs::path path;
        std::string path_str;
        std::string stem_low;
        fs::file_time_type mtime{};
        bool is_export_sub = false;
        bool is_used = false;
        double dur_sec = -1.0;
    };

    auto collect_dir = [&](const SearchEntry& se, std::vector<AudioCand>& out_files) {
        out_files.clear();
        std::error_code ec;
        auto add_entry = [&](const fs::directory_entry& de) {
            std::error_code e2;
            if (!de.is_regular_file(e2)) return;
            std::string ext = to_lower_str(de.path().extension().string());
            if (!is_audio_extension(ext)) return;
            AudioCand c;
            c.path = de.path();
            c.path_str = de.path().string();
            c.stem_low = to_lower_str(de.path().stem().string());
            c.mtime = de.last_write_time(e2);
            std::string low_p = to_lower_str(c.path_str);
            c.is_export_sub = (low_p.find("/nova-align/") != std::string::npos);
            c.is_used = (used_set.find(c.path_str) != used_set.end());
            out_files.push_back(std::move(c));
        };
        if (se.recursive) {
            for (auto it = fs::recursive_directory_iterator(se.dir, fs::directory_options::skip_permission_denied, ec);
                 !ec && it != fs::recursive_directory_iterator();
                 it.increment(ec)) {
                std::string fn = it->path().filename().string();
                if (!fn.empty() && fn[0] == '.') {
                    it.disable_recursion_pending();
                    continue;
                }
                add_entry(*it);
            }
        } else {
            for (const auto& de : fs::directory_iterator(se.dir, fs::directory_options::skip_permission_denied, ec)) {
                add_entry(de);
            }
        }
    };

    auto pick_by_duration = [&](std::vector<AudioCand*>& pool, bool tight_only) -> std::string {
        if (pool.empty()) return "";
        if (expected_duration_sec > 0.0) {
            for (AudioCand* c : pool) {
                if (c->dur_sec < 0.0) c->dur_sec = audio_file_duration_sec(c->path);
            }
            const double tight_tol = std::max(0.25, 0.025 * expected_duration_sec);

            // 1. Tight duration match (multiple clips sliced from the same take WAV share this!)
            AudioCand* best_tight = nullptr;
            double best_tight_err = std::numeric_limits<double>::max();
            for (AudioCand* c : pool) {
                if (c->dur_sec <= 0.0) continue;
                double err = std::fabs(c->dur_sec - expected_duration_sec);
                if (err > tight_tol) continue;
                bool better = false;
                if (!best_tight) {
                    better = true;
                } else if (err + 0.0005 < best_tight_err) {
                    better = true;
                } else if (std::fabs(err - best_tight_err) <= 0.0005) {
                    if (c->is_export_sub != best_tight->is_export_sub) better = !c->is_export_sub;
                    else if (c->is_used != best_tight->is_used) better = !c->is_used;
                    else better = (c->mtime > best_tight->mtime);
                }
                if (better) {
                    best_tight = c;
                    best_tight_err = err;
                }
            }
            if (best_tight) return best_tight->path_str;
            if (tight_only) return "";

            // 2. Fallback: prefer unused raw recordings with dur >= expected - 0.15s (trimmed from longer WAV),
            //    then unused closest duration, then any closest duration, then newest mtime.
            auto pick_closest = [&](bool require_unused, bool require_non_export, bool require_ge) -> AudioCand* {
                AudioCand* best = nullptr;
                double best_err = std::numeric_limits<double>::max();
                for (AudioCand* c : pool) {
                    if (c->dur_sec <= 0.0) continue;
                    if (require_unused && c->is_used) continue;
                    if (require_non_export && c->is_export_sub) continue;
                    if (require_ge && c->dur_sec < expected_duration_sec - 0.15) continue;
                    double err = std::fabs(c->dur_sec - expected_duration_sec);
                    if (!best || err + 0.0005 < best_err ||
                        (std::fabs(err - best_err) <= 0.0005 && c->mtime > best->mtime)) {
                        best = c;
                        best_err = err;
                    }
                }
                return best;
            };
            if (AudioCand* c = pick_closest(true, true, true)) return c->path_str;
            if (AudioCand* c = pick_closest(true, false, true)) return c->path_str;
            if (AudioCand* c = pick_closest(true, true, false)) return c->path_str;
            if (AudioCand* c = pick_closest(true, false, false)) return c->path_str;
            if (AudioCand* c = pick_closest(false, true, true)) return c->path_str;
            if (AudioCand* c = pick_closest(false, false, false)) return c->path_str;
        } else if (tight_only) {
            return "";
        }

        // Final fallback when duration is unknown/unreadable: newest unused non-export, then newest overall
        AudioCand* best = nullptr;
        for (AudioCand* c : pool) {
            if (!best) {
                best = c;
            } else if (c->is_export_sub != best->is_export_sub) {
                if (!c->is_export_sub) best = c;
            } else if (c->is_used != best->is_used) {
                if (!c->is_used) best = c;
            } else if (c->mtime > best->mtime) {
                best = c;
            }
        }
        return best ? best->path_str : "";
    };

    for (const auto& se : search_dirs) {
        std::vector<AudioCand> files;
        collect_dir(se, files);
        if (files.empty()) continue;

        // A. Named clip: exact stem match recursively (e.g. recordings/vox-aligned/P01_Verse_CenterLead.wav)
        if (!is_generic_unnamed) {
            std::vector<AudioCand*> exact_matches;
            std::vector<AudioCand*> substr_matches;
            for (auto& f : files) {
                if (f.stem_low == want_clip) {
                    exact_matches.push_back(&f);
                } else if (f.stem_low.find(want_clip) != std::string::npos) {
                    substr_matches.push_back(&f);
                }
            }
            if (exact_matches.size() == 1) {
                return exact_matches[0]->path_str;
            }
            if (exact_matches.size() > 1) {
                std::string chosen = pick_by_duration(exact_matches, false);
                if (!chosen.empty()) return chosen;
            }
            if (!substr_matches.empty()) {
                std::string chosen = pick_by_duration(substr_matches, !allow_fallback);
                if (!chosen.empty()) return chosen;
            }
        }

        // B. Unnamed/generic clip (or named clip fallback): match <TrackName>-*.wav / _*.wav /  *.wav by duration
        if (!want_track.empty()) {
            std::vector<AudioCand*> tier1;
            std::vector<AudioCand*> tier2;
            for (auto& f : files) {
                if (is_strict_track_recording_stem(f.stem_low, want_track)) {
                    tier1.push_back(&f);
                } else if (f.stem_low.rfind(want_track, 0) == 0) {
                    tier2.push_back(&f);
                }
            }
            if (!tier1.empty()) {
                std::string chosen = pick_by_duration(tier1, !allow_fallback);
                if (!chosen.empty()) return chosen;
            }
            if (!tier2.empty() && (tier1.empty() || allow_fallback)) {
                std::string chosen = pick_by_duration(tier2, !allow_fallback);
                if (!chosen.empty()) return chosen;
            }
        }
    }
    return "";
}

bool query_bitwig_tempo(double& out_bpm, int timeout_ms) {
    std::string resp;
    if (bitwig_rpc("transport.get", "{}", resp, timeout_ms)) {
        double t = j_get_num(resp, "tempo", 0.0);
        if (t >= 40.0 && t <= 300.0) { out_bpm = t; return true; }
    }
    return false;
}

bool query_bitwig_key(int32_t& out_root_pc, int32_t& out_scale_kind, int timeout_ms) {
    std::string resp;
    if (bitwig_rpc("project.key.get", "{}", resp, timeout_ms)) {
        return parse_daw_key_json(resp, out_root_pc, out_scale_kind);
    }
    return false;
}

bool query_session_context_file_key(int32_t& out_root_pc, int32_t& out_scale_kind, int64_t* inout_mtime_ns) {
    const char* home = std::getenv("HOME");
    if (!home) return false;
    fs::path ctx = fs::path(home) / ".local" / "state" / "nova" / "session-context.json";
    std::error_code ec;
    if (!fs::exists(ctx, ec) || ec) return false;
    int64_t mtime_ns = 0;
    if (inout_mtime_ns != nullptr) {
        auto ft = fs::last_write_time(ctx, ec);
        if (ec) return false;
        mtime_ns = static_cast<int64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(ft.time_since_epoch()).count());
        if (mtime_ns == *inout_mtime_ns) return false;
    }
    std::ifstream ifs(ctx);
    if (!ifs) return false;
    std::stringstream ss;
    ss << ifs.rdbuf();
    if (!parse_daw_key_json(ss.str(), out_root_pc, out_scale_kind)) return false;
    if (inout_mtime_ns != nullptr) {
        *inout_mtime_ns = mtime_ns;
    }
    return true;
}

void sync_session_context_from_nova(Session& session) {
    const char* home = std::getenv("HOME");
    if (home) {
        fs::path ctx = fs::path(home) / ".local" / "state" / "nova" / "session-context.json";
        std::ifstream ifs(ctx);
        if (ifs) {
            std::stringstream ss;
            ss << ifs.rdbuf();
            std::string body = ss.str();

            parse_daw_key_json(body, session.key_root_pc, session.scale_kind);
            double bpm = j_get_top_num(body, "bpm", 0.0);
            if (bpm <= 0.0) bpm = j_get_num(body, "bpm", 0.0);
            if (bpm >= 40.0 && bpm <= 300.0) session.bpm = bpm;
        }
    }
    // Always prefer live DAW bridge tempo & key over stale session-context.json!
    double live_bpm = 0.0;
    if (query_bitwig_tempo(live_bpm, 350)) {
        session.bpm = live_bpm;
    }
    int32_t live_root = session.key_root_pc;
    int32_t live_scale = session.scale_kind;
    if (query_bitwig_key(live_root, live_scale, 350)) {
        session.key_root_pc = live_root;
        session.scale_kind = live_scale;
    }
}

bool auto_resolve_session_key(Session& session, const std::vector<float>* audio_hint) {
    if (!session.follow_daw_key) return false;
    int32_t r = session.key_root_pc;
    int32_t s = session.scale_kind;
    if (query_bitwig_key(r, s, 250)) {
        session.key_root_pc = r;
        session.scale_kind = s;
        return true;
    }
    // Prefer NOVA's authoritative session-context.json before noisy audio key estimation!
    if (query_session_context_file_key(r, s, nullptr)) {
        session.key_root_pc = r;
        session.scale_kind = s;
        return true;
    }
    // Standalone / non-bridge fallback: estimate key directly from backing bed or vocal take audio
    const std::vector<float>* src = nullptr;
    if (audio_hint && !audio_hint->empty()) {
        src = audio_hint;
    } else if (!session.backing_audio.empty()) {
        src = &session.backing_audio;
    } else {
        for (const auto& tk : session.takes) {
            if (!tk.raw_audio.empty()) {
                src = &tk.raw_audio;
                break;
            }
        }
    }
    if (src && detect_key_from_audio(*src, SAMPLE_RATE, r, s)) {
        session.key_root_pc = r;
        session.scale_kind = s;
        return true;
    }
    return false;
}

bool is_bitwig_agent_reachable() {
    std::string resp;
    return bitwig_rpc("tracks.list", "{}", resp, 1200) && !resp.empty() &&
           resp.find("\"error\"") == std::string::npos;
}

SpacebarAction resolve_spacebar_action(bool text_edit_active, bool bitwig_connected) {
    if (text_edit_active) return SpacebarAction::Ignore;
    return bitwig_connected ? SpacebarAction::ToggleBitwig : SpacebarAction::ToggleLocal;
}

bool query_bitwig_transport_playing(bool& out_playing, int timeout_ms) {
    auto parse_playing_field = [&](const std::string& body) -> bool {
        for (const char* key : {"\"playing\"", "\"isPlaying\""}) {
            size_t p = body.find(key);
            if (p == std::string::npos) continue;
            p = body.find(':', p + std::strlen(key));
            if (p == std::string::npos) continue;
            ++p;
            while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
            if (body.compare(p, 4, "true") == 0) {
                out_playing = true;
                return true;
            }
            if (body.compare(p, 5, "false") == 0) {
                out_playing = false;
                return true;
            }
        }
        return false;
    };

    std::string resp;
    if (bitwig_rpc("transport.get", "{}", resp, timeout_ms) && !resp.empty() &&
        resp.find("\"error\"") == std::string::npos && parse_playing_field(resp)) {
        return true;
    }

    // Fallback to Agent Bridge for Bitwig UDP :50701 `status` query when :61172 TCP is unreachable
    std::string udp_resp;
    if (bitwig_udp_rpc("status", "{}", udp_resp, timeout_ms) && !udp_resp.empty() &&
        parse_playing_field(udp_resp)) {
        return true;
    }
    return false;
}

bool set_bitwig_transport_position(double position_beats, int set_playing, int timeout_ms) {
    if (!std::isfinite(position_beats)) return false;
    const double pos = std::max(0.0, position_beats);
    std::ostringstream oss;
    oss << "{\"position\":" << std::fixed << std::setprecision(4) << pos;
    if (set_playing == 1) oss << ",\"playing\":true";
    else if (set_playing == 0) oss << ",\"playing\":false";
    oss << "}";
    std::string resp;
    if (bitwig_rpc("transport.set", oss.str(), resp, timeout_ms) && !resp.empty() &&
        resp.find("\"error\"") == std::string::npos) {
        return true;
    }
    if (resolve_bitwig_agent_port() == 61172) {
        std::ostringstream uoss;
        uoss << "{\"positionBeats\":" << std::fixed << std::setprecision(4) << pos << "}";
        std::string udp_resp;
        return bitwig_udp_rpc("transport", uoss.str(), udp_resp, timeout_ms);
    }
    return false;
}

bool set_bitwig_transport_playing(bool playing, int timeout_ms, double position_beats) {
    if (playing && std::isfinite(position_beats) && position_beats >= 0.0) {
        const double pos = std::max(0.0, position_beats);
        std::ostringstream oss;
        oss << "{\"position\":" << std::fixed << std::setprecision(4) << pos
            << ",\"playing\":true}";
        std::string resp;
        if (bitwig_rpc("transport.set", oss.str(), resp, timeout_ms) && !resp.empty() &&
            resp.find("\"error\"") == std::string::npos) {
            return true;
        }
        if (resolve_bitwig_agent_port() == 61172) {
            std::ostringstream uoss;
            uoss << "{\"positionBeats\":" << std::fixed << std::setprecision(4) << pos << "}";
            std::string udp_resp;
            bitwig_udp_rpc("transport", uoss.str(), udp_resp, timeout_ms);
            return bitwig_udp_rpc("transport", "{\"playback\":\"play\"}", udp_resp, timeout_ms);
        }
        return false;
    }
    std::string resp;
    const std::string params = playing ? "{\"playing\":true}" : "{\"playing\":false}";
    if (bitwig_rpc("transport.set", params, resp, timeout_ms) && !resp.empty() &&
        resp.find("\"error\"") == std::string::npos) {
        return true;
    }
    std::string udp_resp;
    const std::string udp_params = playing ? "{\"playback\":\"play\"}" : "{\"playback\":\"stop\"}";
    return bitwig_udp_rpc("transport", udp_params, udp_resp, timeout_ms);
}

bool toggle_bitwig_transport(int known_playing_hint, bool* out_new_playing, int timeout_ms, double position_beats) {
    bool cur_playing = false;
    if (known_playing_hint == 0 || known_playing_hint == 1) {
        cur_playing = (known_playing_hint == 1);
    } else if (!query_bitwig_transport_playing(cur_playing, timeout_ms)) {
        return false;
    }
    const bool next_playing = !cur_playing;
    if (!set_bitwig_transport_playing(next_playing, timeout_ms, next_playing ? position_beats : -1.0)) {
        return false;
    }
    if (out_new_playing) *out_new_playing = next_playing;
    return true;
}

std::string query_bitwig_project_dir() {
    std::string resp;
    // Try direct project metadata methods first
    for (const char* method : {"project.info", "project.get"}) {
        if (bitwig_rpc(method, "{}", resp, 1200) && resp.find("\"error\"") == std::string::npos) {
            for (const char* k : {"projectDir", "project_dir", "directory", "dir", "path", "file"}) {
                std::string val = j_get_str(resp, k);
                if (val.empty()) continue;
                fs::path p(val);
                if (p.extension() == ".bwproject") p = p.parent_path();
                std::error_code ec;
                if (!p.empty() && fs::is_directory(p, ec)) {
                    return p.string();
                }
            }
        }
    }
    return "";
}

int migrate_vault_takes_to_project(Session& sess, const std::string& project_dir) {
    auto valid_dir = [](const std::string& p) -> bool {
        if (p.empty()) return false;
        std::error_code ec;
        return fs::is_directory(fs::path(p), ec);
    };

    std::string target_dir;
    if (valid_dir(project_dir)) {
        target_dir = project_dir;
    } else if (valid_dir(sess.bw_project_dir)) {
        target_dir = sess.bw_project_dir;
    } else if (valid_dir(sess.project_dir)) {
        target_dir = sess.project_dir;
    } else {
        std::string queried = query_bitwig_project_dir();
        if (valid_dir(queried)) target_dir = queried;
    }

    if (target_dir.empty()) return 0;
    sess.project_dir = target_dir;
    sess.bw_project_dir = target_dir;

    fs::path takes_dir = fs::path(target_dir) / "recordings" / "nova-align" / "takes";
    std::error_code ec;
    fs::create_directories(takes_dir, ec);
    if (ec) return 0;

    int migrated = 0;
    for (auto& tk : sess.takes) {
        if (!tk.source_rel_path.empty()) {
            fs::path existing = fs::path(target_dir) / tk.source_rel_path;
            if (fs::exists(existing, ec)) continue;
        }
        if (tk.source_abs_fallback.empty()) continue;
        fs::path src(tk.source_abs_fallback);
        if (!fs::is_regular_file(src, ec)) continue;

        std::string fname = src.filename().string();
        if (fname.empty()) {
            std::string short_u = sess.session_uuid.empty()
                ? "sess"
                : sess.session_uuid.substr(0, std::min<size_t>(8, sess.session_uuid.size()));
            fname = short_u + "_take_" + std::to_string(tk.id) + ".wav";
        }
        fs::path rel = fs::path("recordings") / "nova-align" / "takes" / fname;
        fs::path dst = fs::path(target_dir) / rel;

        // Avoid copying onto itself
        if (fs::equivalent(src, dst, ec)) {
            tk.source_rel_path = rel.string();
            tk.source_wav_path = dst.string();
            continue;
        }
        ec.clear();
        fs::remove(dst, ec);
        ec.clear();
        fs::create_hard_link(src, dst, ec);
        if (ec) {
            ec.clear();
            fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
        }
        if (!ec && fs::exists(dst, ec)) {
            tk.source_rel_path = rel.string();
            tk.source_wav_path = dst.string();
            ++migrated;
        }
    }
    return migrated;
}

std::string query_daw_selected_track_name(int timeout_ms) {
    std::string resp;
    if (!bitwig_rpc("context.get", "{}", resp, timeout_ms)) return "";
    size_t sp = resp.find("\"selectedTrack\"");
    if (sp == std::string::npos) return "";
    size_t os = resp.find('{', sp);
    if (os == std::string::npos) return "";
    size_t oe = j_find_matching(resp, os);
    if (oe == std::string::npos) return "";
    return j_get_str(resp.substr(os, oe - os + 1), "name", 0);
}

std::vector<std::string> discover_track_comp_take_wavs(const std::string& project_dir,
                                                       const std::string& track_name,
                                                       int max_takes) {
    std::vector<std::string> out;
    if (project_dir.empty() || track_name.empty() || max_takes <= 0) return out;
    std::string want_low = to_lower_str(track_name);
    // Match `<TrackName>-<digits>.wav` or `<TrackName>_<digits>.wav` inside `<project_dir>/recordings/`
    struct Cand {
        int take_num = 0;
        fs::file_time_type mtime{};
        std::string path;
    };
    std::vector<Cand> cands;
    std::error_code ec;
    fs::path rec_dir = fs::path(project_dir) / "recordings";
    if (!fs::is_directory(rec_dir, ec)) return out;
    for (const auto& entry : fs::directory_iterator(rec_dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        std::string ext = to_lower_str(entry.path().extension().string());
        if (ext != ".wav" && ext != ".flac" && ext != ".aif" && ext != ".aiff") continue;
        auto sz = entry.file_size(ec);
        if (ec || sz < 150000u) continue; // skip sub-second test blips (< ~0.5s)
        std::string stem = entry.path().stem().string();
        std::string low = to_lower_str(stem);
        if (low.size() <= want_low.size() + 1) continue;
        if (low.rfind(want_low, 0) != 0) continue;
        char sep = low[want_low.size()];
        if (sep != '-' && sep != '_' && sep != ' ') continue;
        std::string tail = low.substr(want_low.size() + 1);
        if (tail.empty()) continue;
        bool all_digits = true;
        for (char c : tail) {
            if (!std::isdigit(static_cast<unsigned char>(c))) { all_digits = false; break; }
        }
        if (!all_digits) continue;
        int tnum = 0;
        try { tnum = std::stoi(tail); } catch (...) { continue; }
        Cand cd;
        cd.take_num = tnum;
        cd.mtime = entry.last_write_time(ec);
        cd.path = entry.path().string();
        cands.push_back(std::move(cd));
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.take_num != b.take_num) return a.take_num < b.take_num;
        return a.mtime < b.mtime;
    });
    // Keep the most recent `max_takes` comp takes
    size_t start_idx = (cands.size() > static_cast<size_t>(max_takes))
        ? (cands.size() - static_cast<size_t>(max_takes))
        : 0;
    for (size_t i = start_idx; i < cands.size(); ++i) {
        out.push_back(cands[i].path);
    }
    return out;
}

DetachedBitwigPull fetch_takes_from_bitwig_detached(const std::string& initial_project_dir,
                                                     double initial_bpm,
                                                     int32_t initial_key_root,
                                                     int32_t initial_scale_kind,
                                                     bool vocal_tracks_only,
                                                     const std::string& target_track_name,
                                                     bool include_comp_takes) {
    DetachedBitwigPull out;
    out.bpm = (initial_bpm > 20.0) ? initial_bpm : 128.0;
    out.key_root_pc = initial_key_root;
    out.scale_kind = initial_scale_kind;
    out.project_dir = initial_project_dir;

    Session ctx_tmp;
    ctx_tmp.bpm = out.bpm;
    ctx_tmp.key_root_pc = out.key_root_pc;
    ctx_tmp.scale_kind = out.scale_kind;
    ctx_tmp.project_dir = out.project_dir;
    const int32_t init_root_sentinel = out.key_root_pc;
    const int32_t init_scale_sentinel = out.scale_kind;
    sync_session_context_from_nova(ctx_tmp);
    out.bpm = ctx_tmp.bpm;
    out.key_root_pc = ctx_tmp.key_root_pc;
    out.scale_kind = ctx_tmp.scale_kind;
    if (out.key_root_pc != init_root_sentinel || out.scale_kind != init_scale_sentinel) {
        out.has_key = true;
    }
    if (!ctx_tmp.project_dir.empty()) out.project_dir = ctx_tmp.project_dir;

    // Resolve target track scope: explicit hosted track name OR active selected track in DAW!
    std::string resolved_target_track = target_track_name;
    if (resolved_target_track == "__selected__") {
        resolved_target_track = query_daw_selected_track_name(800);
    }
    const bool single_track_scope = !resolved_target_track.empty();
    const std::string want_track_low = to_lower_str(resolved_target_track);

    // 1. Fetch active key from DAW bridge if available (strict parser; only set has_key when valid!)
    int32_t live_root = out.key_root_pc;
    int32_t live_scale = out.scale_kind;
    if (query_bitwig_key(live_root, live_scale, 3000)) {
        out.key_root_pc = live_root;
        out.scale_kind = live_scale;
        out.has_key = true;
    }

    if (out.project_dir.empty()) {
        std::string qdir = query_bitwig_project_dir();
        if (!qdir.empty()) out.project_dir = qdir;
    }

    // 2. Fetch arranger clips from DAW bridge
    std::string arr_resp;
    if (!bitwig_rpc("arranger.list", "{}", arr_resp, 6000)) {
        out.result.ok = false;
        out.result.message = "DAW bridge offline — use Import Audio or arm Track Capture instead.";
        return out;
    }

    double tempo = j_get_num(arr_resp, "tempo", 0.0);
    if (tempo >= 40.0 && tempo <= 300.0) out.bpm = tempo;

    size_t clips_pos = arr_resp.find("\"clips\"");
    if (clips_pos == std::string::npos) {
        out.result.ok = false;
        out.result.message = "No arranger clips found in active DAW project.";
        return out;
    }
    size_t arr_start = arr_resp.find('[', clips_pos);
    size_t arr_end = j_find_matching(arr_resp, arr_start);
    if (arr_start == std::string::npos || arr_end == std::string::npos) {
        out.result.ok = false;
        out.result.message = "Malformed arranger.list response.";
        return out;
    }

    struct RawClipInfo {
        std::string track_id;
        std::string track_name;
        std::string clip_name;
        double start_beat = 0.0;
        double length_beats = 0.0;
        double loop_start_beats = 0.0;
        double loop_length_beats = 0.0;
        double play_start_beats = 0.0;
        double play_stop_beats = 0.0;
        bool muted = false;
        std::string wav_path;
    };

    std::vector<RawClipInfo> candidate_clips;
    double target_track_earliest_beat = 1e9;
    std::string target_track_id;
    size_t pos = arr_start + 1;
    while (pos < arr_end) {
        size_t obj_s = arr_resp.find('{', pos);
        if (obj_s == std::string::npos || obj_s >= arr_end) break;
        size_t obj_e = j_find_matching(arr_resp, obj_s);
        if (obj_e == std::string::npos || obj_e > arr_end) break;

        std::string obj = arr_resp.substr(obj_s, obj_e - obj_s + 1);
        std::string top_kind = j_get_top_str(obj, "kind");
        bool is_audio = (top_kind == "audio") || (top_kind.empty() && j_any_str_eq(obj, "kind", "audio"));
        bool is_muted = j_get_top_bool(obj, "muted", false);
        if (is_audio) {
            RawClipInfo ci;
            std::string ref_obj = j_get_top_obj(obj, "ref");
            std::string tr_obj = !ref_obj.empty() ? j_get_top_obj(ref_obj, "track") : "";
            if (tr_obj.empty()) tr_obj = j_get_top_obj(obj, "track");
            if (!tr_obj.empty()) {
                ci.track_id = j_get_top_str(tr_obj, "id");
                ci.track_name = j_get_top_str(tr_obj, "name");
            } else {
                size_t tr_pos = obj.find("\"track\"");
                if (tr_pos != std::string::npos) {
                    ci.track_id = j_get_str(obj, "id", tr_pos);
                    ci.track_name = j_get_str(obj, "name", tr_pos);
                }
            }

            // Read top-level clip `name` cleanly (NEVER accidentally read `ref.track.name`!)
            bool has_top_name = false;
            ci.clip_name = j_get_top_str(obj, "name", &has_top_name);
            if (!has_top_name && !ref_obj.empty()) {
                ci.clip_name = j_get_top_str(ref_obj, "name");
            }

            ci.start_beat = j_get_top_num(obj, "start", 0.0);
            ci.length_beats = j_get_top_num(obj, "length", 0.0);
            ci.play_start_beats = j_get_top_num(obj, "playStart", 0.0);
            ci.play_stop_beats = j_get_top_num(obj, "playStop", 0.0);
            std::string loop_obj = j_get_top_obj(obj, "loop");
            if (!loop_obj.empty()) {
                ci.loop_start_beats = j_get_top_num(loop_obj, "start", 0.0);
                ci.loop_length_beats = j_get_top_num(loop_obj, "length", 0.0);
            }
            ci.muted = is_muted;

            const bool matches_target = single_track_scope && (to_lower_str(ci.track_name) == want_track_low);
            if (matches_target) {
                target_track_earliest_beat = std::min(target_track_earliest_beat, ci.start_beat);
                if (target_track_id.empty()) target_track_id = ci.track_id;
            }

            bool keep_clip = false;
            if (single_track_scope) {
                // In single-track mode, pull ONLY clips on the hosted/selected track!
                // Allow muted clips ONLY when pulling comp takes or when no unmuted clips exist on that track.
                keep_clip = matches_target && (!is_muted || include_comp_takes);
            } else if (!is_muted) {
                keep_clip = (!vocal_tracks_only || looks_like_vocal_track(ci.track_name));
            }
            if (keep_clip) {
                candidate_clips.push_back(std::move(ci));
            }
        }
        pos = obj_e + 1;
    }

    // Two-pass clip -> WAV resolution so exact named clips & tight duration matches claim their WAVs
    // before trimmed/sliced fallback clips pick from remaining unused recordings!
    const double sec_per_beat_res = 60.0 / std::max(40.0, out.bpm);
    std::unordered_map<std::string, std::vector<std::string>> used_wavs_by_track;
    auto expected_dur_for_clip = [&](const RawClipInfo& c) -> double {
        double ref_beats = (c.loop_length_beats > 1e-6) ? c.loop_length_beats : c.length_beats;
        if (c.play_stop_beats > ref_beats) ref_beats = c.play_stop_beats;
        return (ref_beats > 1e-6) ? (ref_beats * sec_per_beat_res) : -1.0;
    };

    for (auto& ci : candidate_clips) {
        std::string tkey = !ci.track_id.empty() ? ci.track_id : ci.track_name;
        auto& used = used_wavs_by_track[tkey];
        double exp_sec = expected_dur_for_clip(ci);
        ci.wav_path = resolve_clip_wav_path(ci.clip_name, ci.track_name, out.project_dir, exp_sec, &used, false);
        if (!ci.wav_path.empty()) {
            used.push_back(ci.wav_path);
        }
    }

    std::vector<RawClipInfo> audio_clips;
    audio_clips.reserve(candidate_clips.size());
    for (auto& ci : candidate_clips) {
        if (ci.wav_path.empty()) {
            std::string tkey = !ci.track_id.empty() ? ci.track_id : ci.track_name;
            auto& used = used_wavs_by_track[tkey];
            double exp_sec = expected_dur_for_clip(ci);
            ci.wav_path = resolve_clip_wav_path(ci.clip_name, ci.track_name, out.project_dir, exp_sec, &used, true);
            if (!ci.wav_path.empty()) {
                used.push_back(ci.wav_path);
            }
        }
        if (!ci.wav_path.empty()) {
            audio_clips.push_back(std::move(ci));
        }
    }

    // Comp-Takes Pull Mode: load all recorded `<TrackName>-<N>.wav` takes from `<project_dir>/recordings/`
    // as separate Take Lanes inside NOVA Align so they can be comped & aligned directly!
    if (include_comp_takes && single_track_scope) {
        std::string pdir_eff = out.project_dir;
        if (pdir_eff.empty()) pdir_eff = query_bitwig_project_dir();
        auto comp_wavs = discover_track_comp_take_wavs(pdir_eff, resolved_target_track, 12);
        if (!comp_wavs.empty()) {
            static const float CPAL[6][3] = {
                {0.00f, 0.88f, 1.00f}, {0.20f, 0.94f, 0.68f}, {1.00f, 0.68f, 0.18f},
                {0.72f, 0.50f, 1.00f}, {1.00f, 0.42f, 0.62f}, {0.35f, 0.78f, 1.00f},
            };
            out.timeline_start_beat = (target_track_earliest_beat < 1e8) ? target_track_earliest_beat : 0.0;
            if (!pdir_eff.empty()) {
                out.project_dir = pdir_eff;
                out.title = fs::path(pdir_eff).filename().string() + " — NOVA Align";
            }
            int next_id = 1;
            for (size_t ci = 0; ci < comp_wavs.size(); ++ci) {
                std::vector<float> mono;
                if (!load_audio_file_mono_48k(comp_wavs[ci], mono) || mono.size() < SAMPLE_RATE / 4) continue;
                Take tk;
                tk.id = next_id++;
                tk.name = fs::path(comp_wavs[ci]).stem().string();
                tk.track_mode = infer_track_mode(resolved_target_track);
                tk.source_wav_path = comp_wavs[ci];
                tk.bw_track_id = target_track_id;
                tk.bw_track_name = resolved_target_track;
                tk.bw_clip_name = tk.name;
                tk.bw_clip_start_beat = out.timeline_start_beat;
                tk.bw_clip_length_beats = (static_cast<double>(mono.size()) / SAMPLE_RATE) * (out.bpm / 60.0);
                tk.color_r = CPAL[ci % 6][0];
                tk.color_g = CPAL[ci % 6][1];
                tk.color_b = CPAL[ci % 6][2];
                tk.sample_count = static_cast<int64_t>(mono.size());
                tk.raw_audio = std::move(mono);
                tk.audio_loaded = true;
                out.takes.push_back(std::move(tk));
                out.total_clips_composited++;
            }
            if (!out.takes.empty()) {
                std::vector<std::thread> workers;
                for (size_t i = 0; i < out.takes.size(); ++i) {
                    workers.emplace_back([&, i]() { analyze_take(out.takes[i], out.key_root_pc, out.scale_kind); });
                }
                for (auto& w : workers) w.join();
                out.result.ok = true;
                out.result.tracks_processed = static_cast<int>(out.takes.size());
                out.result.message = "Pulled " + std::to_string(out.takes.size()) + " comp take(s) for '"
                                   + resolved_target_track + "' at "
                                   + std::to_string(static_cast<int>(std::round(out.bpm))) + " BPM.";
                return out;
            }
        }
    }

    if (audio_clips.empty() && !single_track_scope && vocal_tracks_only) {
        return fetch_takes_from_bitwig_detached(initial_project_dir, initial_bpm, initial_key_root, initial_scale_kind, false, "", false);
    }
    if (audio_clips.empty()) {
        out.result.ok = false;
        out.result.message = single_track_scope
            ? ("No audio clips found on track '" + resolved_target_track + "' — use Import Audio or Arm Capture.")
            : "Connected to DAW, but no matching audio recording WAVs were found on arranger tracks.";
        return out;
    }

    double min_beat = 1e9;
    for (const auto& c : audio_clips) min_beat = std::min(min_beat, c.start_beat);
    out.timeline_start_beat = (min_beat < 1e8) ? min_beat : 0.0;
    {
        fs::path p = fs::path(audio_clips[0].wav_path).parent_path();
        for (int up = 0; up < 4 && !p.empty(); ++up) {
            if (p.filename() == "recordings" && p.has_parent_path()) {
                out.project_dir = p.parent_path().string();
                out.title = p.parent_path().filename().string() + " — NOVA Align";
                break;
            }
            if (p == p.parent_path()) break;
            p = p.parent_path();
        }
    }

    static const float PALETTE[6][3] = {
        {0.00f, 0.88f, 1.00f},
        {0.20f, 0.94f, 0.68f},
        {1.00f, 0.68f, 0.18f},
        {0.72f, 0.50f, 1.00f},
        {1.00f, 0.42f, 0.62f},
        {0.35f, 0.78f, 1.00f},
    };

    std::vector<std::string> track_order;
    std::unordered_map<std::string, std::vector<RawClipInfo>> clips_by_track;
    for (const auto& c : audio_clips) {
        std::string key = !c.track_id.empty() ? c.track_id : c.track_name;
        if (clips_by_track.find(key) == clips_by_track.end()) track_order.push_back(key);
        clips_by_track[key].push_back(c);
    }

    const double sec_per_beat = 60.0 / std::max(40.0, out.bpm);
    int next_id = 1;
    for (const auto& tkey : track_order) {
        auto& group = clips_by_track[tkey];
        std::sort(group.begin(), group.end(), [](const RawClipInfo& a, const RawClipInfo& b) {
            return a.start_beat < b.start_beat;
        });

        const RawClipInfo& first = group.front();
        Take tk;
        tk.id = next_id++;
        tk.name = first.track_name.empty() ? first.clip_name : first.track_name;
        tk.track_mode = infer_track_mode(tk.name);
        tk.source_wav_path = first.wav_path;
        tk.bw_track_id = first.track_id;
        tk.bw_track_name = first.track_name;
        tk.bw_clip_name = first.clip_name;
        tk.bw_clip_start_beat = first.start_beat;

        int ci = static_cast<int>(out.takes.size()) % 6;
        tk.color_r = PALETTE[ci][0];
        tk.color_g = PALETTE[ci][1];
        tk.color_b = PALETTE[ci][2];

        std::string low = to_lower_str(tk.name);
        if (low.find("center") != std::string::npos || low.find("lead") != std::string::npos) {
            for (auto& existing : out.takes) {
                if (existing.is_guide) {
                    existing.is_guide = false;
                    existing.sibilant_duck_db = -6.0f;
                    existing.breath_gain_db = -6.0f;
                    existing.match_guide_tail = true;
                }
            }
            tk.is_guide = true;
            tk.sibilant_duck_db = 0.0f;
            tk.breath_gain_db = 0.0f;
            tk.match_guide_tail = false;
        } else {
            tk.sibilant_duck_db = -6.0f;
            tk.breath_gain_db = -6.0f;
            tk.match_guide_tail = true;
        }
        if (low.find(" l") != std::string::npos || low.find("left") != std::string::npos) tk.pan = -0.65f;
        if (low.find(" r") != std::string::npos || low.find("right") != std::string::npos) tk.pan = 0.65f;

        double earliest_beat = 1e9;
        double latest_end_beat = 0.0;
        int loaded_in_track = 0;

        for (const auto& c : group) {
            std::vector<float> clip_audio;
            std::string err;
            if (!load_audio_file_mono_48k(c.wav_path, clip_audio, &err) || clip_audio.empty()) continue;

            // Respect clip playStart / left-trim offset when slicing the source WAV
            double trim_start_beats = (c.play_start_beats > 1e-6)
                ? c.play_start_beats
                : ((c.loop_start_beats > 1e-6) ? c.loop_start_beats : 0.0);
            if (trim_start_beats > 1e-6) {
                size_t start_samps = static_cast<size_t>(std::llround(trim_start_beats * sec_per_beat * SAMPLE_RATE));
                if (start_samps > 0 && start_samps < clip_audio.size()) {
                    clip_audio.erase(clip_audio.begin(), clip_audio.begin() + static_cast<ptrdiff_t>(start_samps));
                    size_t fade_in = std::min<size_t>(144, clip_audio.size() / 4);
                    for (size_t k = 0; k < fade_in; ++k) {
                        float w = 0.5f * (1.0f - std::cos(3.14159265f * static_cast<float>(k) / static_cast<float>(fade_in)));
                        clip_audio[k] *= w;
                    }
                }
            }

            if (c.length_beats > 0.0) {
                size_t max_samps = static_cast<size_t>(std::llround(c.length_beats * sec_per_beat * SAMPLE_RATE));
                if (max_samps > 0 && max_samps < clip_audio.size()) {
                    clip_audio.resize(max_samps);
                    size_t fade_out = std::min<size_t>(240, clip_audio.size() / 4);
                    for (size_t k = 0; k < fade_out; ++k) {
                        float w = 0.5f * (1.0f + std::cos(3.14159265f * static_cast<float>(k) / static_cast<float>(fade_out)));
                        clip_audio[clip_audio.size() - fade_out + k] *= w;
                    }
                }
            }

            double offset_sec = (c.start_beat - out.timeline_start_beat) * sec_per_beat;
            int64_t clip_start_samps = std::max<int64_t>(0, std::llround(offset_sec * SAMPLE_RATE));
            size_t end_samps = static_cast<size_t>(clip_start_samps) + clip_audio.size();
            if (end_samps > tk.raw_audio.size()) tk.raw_audio.resize(end_samps, 0.0f);

            size_t xfade = std::min<size_t>(144, clip_audio.size() / 4);
            for (size_t k = 0; k < clip_audio.size(); ++k) {
                size_t dst_i = static_cast<size_t>(clip_start_samps) + k;
                float g = 1.0f;
                if (k < xfade && clip_start_samps > 0) g = static_cast<float>(k) / static_cast<float>(xfade);
                else if (xfade > 0 && k + xfade >= clip_audio.size()) g = static_cast<float>(clip_audio.size() - 1 - k) / static_cast<float>(xfade);
                float prev = tk.raw_audio[dst_i];
                tk.raw_audio[dst_i] = (std::fabs(prev) > 1e-7f) ? (prev * (1.0f - g) + clip_audio[k] * g) : (clip_audio[k] * g);
            }

            ClipOrigin co;
            co.clip_name = c.clip_name;
            co.start_beat = c.start_beat;
            co.length_beats = (c.length_beats > 0.0)
                ? c.length_beats
                : (static_cast<double>(clip_audio.size()) / (SAMPLE_RATE * sec_per_beat));
            earliest_beat = std::min(earliest_beat, co.start_beat);
            latest_end_beat = std::max(latest_end_beat, co.start_beat + co.length_beats);
            tk.bw_clips.push_back(std::move(co));
            ++loaded_in_track;
            ++out.total_clips_composited;
        }

        if (loaded_in_track > 0) {
            tk.bw_clip_start_beat = (earliest_beat < 1e8) ? earliest_beat : first.start_beat;
            tk.bw_clip_length_beats = std::max(0.0, latest_end_beat - tk.bw_clip_start_beat);
            double tk_off_sec = (tk.bw_clip_start_beat - out.timeline_start_beat) * sec_per_beat;
            tk.timeline_offset_samples = std::max<int64_t>(0, std::llround(tk_off_sec * SAMPLE_RATE));
            tk.audio_loaded = true;
            out.takes.push_back(std::move(tk));
        }
    }

    if (out.takes.empty()) {
        out.result.ok = false;
        out.result.message = "Failed to decode any WAV files from DAW tracks.";
        return out;
    }

    std::vector<std::thread> workers;
    for (size_t i = 0; i < out.takes.size(); ++i) {
        workers.emplace_back([&, i]() { analyze_take(out.takes[i], out.key_root_pc, out.scale_kind); });
    }
    for (auto& w : workers) w.join();

    out.result.ok = true;
    out.result.tracks_processed = static_cast<int>(out.takes.size());
    out.result.message = "Pulled " + std::to_string(out.result.tracks_processed) + " take(s) ("
                       + std::to_string(out.total_clips_composited) + " clips) from DAW at "
                       + std::to_string(static_cast<int>(std::round(out.bpm))) + " BPM ("
                       + note_name_pc(out.key_root_pc) + " " + scale_name(out.scale_kind) + ").";
    return out;
}

BitwigResult merge_pulled_bitwig_takes(Session& session, DetachedBitwigPull&& pulled,
                                       bool preserve_captured_takes) {
    if (!pulled.result.ok || pulled.takes.empty()) {
        return pulled.result;
    }
    if (pulled.bpm >= 40.0 && pulled.bpm <= 300.0) session.bpm = pulled.bpm;
    if (session.follow_daw_key) {
        if (pulled.has_key) {
            session.key_root_pc = pulled.key_root_pc;
            session.scale_kind = pulled.scale_kind;
        } else if (!pulled.takes.empty() && !pulled.takes[0].raw_audio.empty()) {
            int32_t est_r = session.key_root_pc;
            int32_t est_s = session.scale_kind;
            if (detect_key_from_audio(pulled.takes[0].raw_audio, SAMPLE_RATE, est_r, est_s)) {
                session.key_root_pc = est_r;
                session.scale_kind = est_s;
            }
        }
    }
    if (!pulled.project_dir.empty()) {
        session.project_dir = pulled.project_dir;
        session.bw_project_dir = pulled.project_dir;
    }
    if (!pulled.title.empty()) session.title = pulled.title;

    int preserved_cnt = 0;
    if (!preserve_captured_takes || session.takes.empty()) {
        session.timeline_start_beat = pulled.timeline_start_beat;
        session.takes = std::move(pulled.takes);
        session.next_take_id = 1;
        for (auto& tk : session.takes) tk.id = session.next_take_id++;
    } else {
        // Non-destructive upsert by bw_track_id / bw_track_name — never wipes captured SingGuide takes!
        for (auto& inc : pulled.takes) {
            int match_idx = -1;
            for (int ei = 0; ei < static_cast<int>(session.takes.size()); ++ei) {
                const auto& ex = session.takes[static_cast<size_t>(ei)];
                if (!inc.bw_track_id.empty() && ex.bw_track_id == inc.bw_track_id) { match_idx = ei; break; }
                if (!inc.bw_track_name.empty() && ex.bw_track_name == inc.bw_track_name) { match_idx = ei; break; }
            }
            if (match_idx >= 0) {
                auto& ex = session.takes[static_cast<size_t>(match_idx)];
                inc.id = ex.id;
                inc.starred = ex.starred;
                inc.trashed = ex.trashed;
                inc.variation_id = ex.variation_id;
                inc.layer_id = ex.layer_id;
                inc.guide_score = ex.guide_score;
                inc.mic_diag = ex.mic_diag;
                inc.vocal_audit = ex.vocal_audit;
                inc.phrase_audits = ex.phrase_audits;
                inc.guide_chart_hash = ex.guide_chart_hash;
                inc.is_guide = ex.is_guide;
                ex = std::move(inc);
            } else {
                inc.id = session.next_take_id++;
                inc.is_guide = false;
                session.takes.push_back(std::move(inc));
            }
        }
        for (const auto& t : session.takes) {
            if (t.bw_track_id.empty()) ++preserved_cnt;
        }
        if (preserved_cnt == 0) {
            session.timeline_start_beat = pulled.timeline_start_beat;
        }
    }

    bool has_guide = false;
    for (const auto& t : session.takes) if (t.is_guide) has_guide = true;
    if (!has_guide && !session.takes.empty()) {
        session.takes[0].is_guide = true;
        session.takes[0].sibilant_duck_db = 0.0f;
        session.takes[0].breath_gain_db = 0.0f;
        session.takes[0].match_guide_tail = false;
    }
    if (session.selected_take_idx < 0 || session.selected_take_idx >= static_cast<int>(session.takes.size())) {
        session.selected_take_idx = session.takes.empty() ? -1 : 0;
    }

    BitwigResult res = pulled.result;
    if (preserve_captured_takes && preserved_cnt > 0) {
        res.message += " (" + std::to_string(preserved_cnt) + " captured take(s) preserved.)";
    }
    return res;
}

BitwigResult pull_takes_from_bitwig(Session& session, bool vocal_tracks_only) {
    DetachedBitwigPull pulled = fetch_takes_from_bitwig_detached(
        session.project_dir, session.bpm, session.key_root_pc, session.scale_kind, vocal_tracks_only);
    return merge_pulled_bitwig_takes(session, std::move(pulled), false);
}

LayerMixDefaults default_mix_map_for_layer(const std::string& layer_id_or_name) {
    std::string low = to_lower_str(layer_id_or_name);
    if (low == "lead" || low == "lead_call" || low.find("center") != std::string::npos || low.find("main lead") != std::string::npos) {
        return {0.0f, 0.0f};
    }
    if (low == "double_l" || (low.find("double") != std::string::npos && (low.find("_l") != std::string::npos || low.find(" l") != std::string::npos || low.find("left") != std::string::npos))) {
        return {-0.85f, -8.0f};
    }
    if (low == "double_r" || (low.find("double") != std::string::npos && (low.find("_r") != std::string::npos || low.find(" r") != std::string::npos || low.find("right") != std::string::npos))) {
        return {0.85f, -8.0f};
    }
    if (low.find("double") != std::string::npos) {
        return {-0.85f, -8.0f};
    }
    if (low == "harm_oct" || low.find("+12") != std::string::npos || low.find("oct_harm") != std::string::npos ||
        low.find("octave") != std::string::npos || low.find("sheen") != std::string::npos) {
        return {0.0f, -10.0f};
    }
    if (low == "harm_hi3" || low.find("hi3") != std::string::npos || low.find("+3") != std::string::npos ||
        low.find("high harm") != std::string::npos) {
        return {0.50f, -5.5f};
    }
    if (low == "harm_lo3" || low.find("harm") != std::string::npos) {
        bool right = (low.find("_r") != std::string::npos || low.find("right") != std::string::npos);
        return {right ? 0.50f : -0.50f, right ? -5.5f : -6.5f};
    }
    if (low == "ooh_ah_pad" || low.find("ooh") != std::string::npos || low.find("velvet_bloom") != std::string::npos ||
        low.find("soaring") != std::string::npos || low.find("pad") != std::string::npos) {
        bool left = (low.find("_l") != std::string::npos || low.find("left") != std::string::npos);
        return {left ? -0.65f : 0.65f, -9.5f};
    }
    if (low == "adlib_bounce" || low.find("adlib") != std::string::npos || low.find("vocal_answer") != std::string::npos || low.find("answer") != std::string::npos) {
        return {0.45f, -6.5f};
    }
    if (low == "stutter_throw" || low.find("stutter") != std::string::npos || low.find("chop_throw") != std::string::npos) {
        return {0.0f, -3.0f};
    }
    if (low == "formant_echo" || low.find("formant") != std::string::npos || low.find("echo") != std::string::npos) {
        return {-0.70f, -8.5f};
    }
    if (low == "fakeout_hook" || low.find("fakeout") != std::string::npos) {
        return {0.0f, -2.0f};
    }
    if (low == "reverse_swell" || low.find("swell") != std::string::npos || low.find("reverse") != std::string::npos) {
        return {0.0f, -10.0f};
    }
    if (low.find("gang") != std::string::npos || low.find("shout") != std::string::npos) {
        bool right = (low.find("_r") != std::string::npos || low.find("right") != std::string::npos);
        return {right ? 0.95f : -0.95f, -7.5f};
    }
    if (low.find("counter") != std::string::npos || low.find("sweep") != std::string::npos) {
        return {0.35f, -9.0f};
    }
    return {0.0f, 0.0f};
}

BitwigResult render_back_to_bitwig(Session& session) {
    BitwigResult res;
    if (session.takes.empty()) {
        res.ok = false;
        res.message = "No takes loaded to render.";
        return res;
    }

    // Ensure any vault takes are auto-migrated into <project_dir>/recordings/nova-align/takes/
    migrate_vault_takes_to_project(session);

    // Ensure all dirty takes are freshly rendered in parallel before exporting!
    align_and_render_session(session, false);

    fs::path out_dir = resolve_export_dir(session);
    auto stamp = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();

    // 1. Export all rendered WAVs to disk
    for (auto& tk : session.takes) {
        if (tk.locked) continue;
        std::string safe_name = sanitize_filename(tk.name);
        fs::path wav_out = out_dir / (safe_name + "_NOVA_" + std::to_string(stamp) + ".wav");
        const auto& src_buf = tk.rendered_audio.empty() ? tk.raw_audio : tk.rendered_audio;
        std::vector<float> export_buf;
        if (tk.timeline_offset_samples > 0 && tk.timeline_offset_samples < static_cast<int64_t>(src_buf.size())) {
            export_buf.assign(src_buf.begin() + tk.timeline_offset_samples, src_buf.end());
        } else {
            export_buf = src_buf;
        }
        std::string werr;
        if (save_wav_24bit_48k(wav_out.string(), export_buf, &werr)) {
            tk.rendered_wav_path = wav_out.string();
            ++res.tracks_processed;
        }
    }

    // Also export Master Swipe-Comp WAV if comping is active!
    if (session.comp_enabled && !session.master_comp_audio.empty()) {
        fs::path comp_out = out_dir / ("Master_Comp_NOVA_" + std::to_string(stamp) + ".wav");
        std::string cerr;
        if (save_wav_24bit_48k(comp_out.string(), session.master_comp_audio, &cerr)) {
            session.master_comp_wav_path = comp_out.string();
            ++res.tracks_processed;
        }
    }

    // 2. If Bitwig native agent is connected, stop transport & push back cleanly!
    if (!is_bitwig_agent_reachable()) {
        res.ok = (res.tracks_processed > 0);
        res.message = "Exported " + std::to_string(res.tracks_processed)
                    + " aligned 24-bit WAVs to " + out_dir.string()
                    + " (DAW bridge offline — import folder into your DAW).";
        return res;
    }

    // Mandatory precondition for clips.import(stretch="raw")
    stop_bitwig_transport();

    std::string live_vocals_tid;
    auto duplicate_and_import = [&](const std::string& home_tid, const std::string& home_tname,
                                    const std::string& pretty_name, float pan_val, float gain_db,
                                    bool set_volume,
                                    const std::vector<ClipOrigin>& origin_clips,
                                    const std::string& fallback_clip_name,
                                    double import_start_beat, const std::string& wav_path,
                                    int& duped, int& pushed) {
        std::string src_tid = session.export_template_track_id.empty() ? home_tid : session.export_template_track_id;
        std::string src_tname = session.export_template_track_id.empty() ? home_tname : "Vox - Mix Template";
        if (live_vocals_tid.empty() && !home_tid.empty()) live_vocals_tid = home_tid;

        std::ostringstream p_dup;
        p_dup << "{\"target\":{\"kind\":\"track\",\"id\":\"" << json_esc(src_tid)
              << "\",\"name\":\"" << json_esc(src_tname) << "\"}}";
        std::string dup_resp;
        if (!bitwig_rpc("tracks.duplicate", p_dup.str(), dup_resp, 10000) ||
            dup_resp.find("\"error\"") != std::string::npos) {
            return;
        }
        size_t ref_pos = dup_resp.find("\"ref\"");
        std::string new_tid = j_get_str(dup_resp, "id", ref_pos != std::string::npos ? ref_pos : 0);
        std::string new_tname = j_get_str(dup_resp, "name", ref_pos != std::string::npos ? ref_pos : 0);
        if (new_tid.empty()) return;

        ++duped;

        // Strip cloned Slot 0 NOVAAlign.clap (preserving downstream NOVASynthFX!) & disarm duplicate
        strip_cloned_nova_align_and_disarm(new_tid, new_tname);

        double bw_pan = std::clamp(0.5 + 0.5 * static_cast<double>(pan_val), 0.0, 1.0);
        std::ostringstream p_set;
        p_set << "{\"target\":{\"kind\":\"track\",\"id\":\"" << json_esc(new_tid)
              << "\",\"name\":\"" << json_esc(new_tname)
              << "\"},\"name\":\"" << json_esc(pretty_name)
              << "\",\"pan\":" << std::fixed << std::setprecision(3) << bw_pan;
        if (set_volume) {
            p_set << ",\"volume\":" << std::fixed << std::setprecision(4) << db_to_bitwig_volume(gain_db);
        }
        p_set << "}";
        std::string set_resp;
        bitwig_rpc("tracks.set", p_set.str(), set_resp, 5000);

        // Mute ALL duplicated raw clips on the new track before importing aligned WAV
        mute_all_track_clips(new_tid, pretty_name, origin_clips, fallback_clip_name, import_start_beat);

        std::string ierr;
        if (import_wav_to_bitwig_arranger(new_tid, pretty_name, import_start_beat, wav_path, ierr)) {
            ++pushed;
        }
    };

    int pushed = 0;
    int duped = 0;
    for (auto& tk : session.takes) {
        if (tk.locked || tk.rendered_wav_path.empty()) continue;

        std::string home_tid = tk.bw_track_id;
        std::string home_tname = tk.bw_track_name;
        double start_beat = tk.bw_clip_start_beat;
        std::string fallback_clip = tk.bw_clip_name;
        const std::vector<ClipOrigin>* origin_clips = &tk.bw_clips;
        if (home_tid.empty() && tk.parent_take_id >= 0) {
            for (const auto& pt : session.takes) {
                if (pt.id == tk.parent_take_id) {
                    home_tid = pt.bw_track_id;
                    home_tname = pt.bw_track_name;
                    start_beat = pt.bw_clip_start_beat;
                    fallback_clip = pt.bw_clip_name;
                    if (!pt.bw_clips.empty()) origin_clips = &pt.bw_clips;
                    break;
                }
            }
        }
        if (home_tid.empty()) continue;

        double earliest_beat = start_beat;
        if (!origin_clips->empty()) {
            earliest_beat = (*origin_clips)[0].start_beat;
            for (const auto& co : *origin_clips) {
                earliest_beat = std::min(earliest_beat, co.start_beat);
            }
        }

        bool use_duplicate = (session.return_mode == ReturnMode::DuplicateTracksWithFX) || tk.is_harmony_clone;

        if (use_duplicate) {
            std::string pretty_name = tk.is_harmony_clone
                ? tk.name
                : (home_tname + " [Aligned]");
            float use_pan = tk.pan;
            float use_gain = tk.gain_db;
            bool apply_vol = false;
            if (!tk.layer_id.empty()) {
                auto mm = default_mix_map_for_layer(tk.layer_id);
                if (std::fabs(use_pan) < 1e-3f) use_pan = mm.pan;
                if (std::fabs(use_gain) < 1e-3f) use_gain = mm.gain_db;
                apply_vol = true;
            }
            duplicate_and_import(home_tid, home_tname, pretty_name, use_pan, use_gain, apply_vol,
                                 *origin_clips, fallback_clip, earliest_beat,
                                 tk.rendered_wav_path, duped, pushed);
        } else {
            mute_all_track_clips(home_tid, home_tname, *origin_clips, fallback_clip, earliest_beat);
            std::string ierr;
            if (import_wav_to_bitwig_arranger(home_tid, home_tname, earliest_beat, tk.rendered_wav_path, ierr)) {
                ++pushed;
            }
        }
    }

    // Master Comp ALWAYS duplicates its Guide/parent track so it preserves 100% of the vocal FX chain!
    if (session.comp_enabled && !session.master_comp_wav_path.empty()) {
        const Take* parent = nullptr;
        for (const auto& tk : session.takes) {
            if (tk.is_guide && !tk.bw_track_id.empty()) { parent = &tk; break; }
        }
        if (!parent) {
            for (const auto& tk : session.takes) {
                if (!tk.bw_track_id.empty()) { parent = &tk; break; }
            }
        }
        if (parent) {
            std::string comp_name = parent->bw_track_name + " [Master Comp]";
            duplicate_and_import(parent->bw_track_id, parent->bw_track_name, comp_name, 0.0f, 0.0f, true,
                                 parent->bw_clips, parent->bw_clip_name, session.timeline_start_beat,
                                 session.master_comp_wav_path, duped, pushed);
        }
    }

    if (duped > 0 && !live_vocals_tid.empty()) {
        restore_live_vocals_arm(live_vocals_tid);
    }

    res.ok = true;
    res.tracks_created = duped;
    res.message = "Rendered " + std::to_string(res.tracks_processed) + " WAVs; imported "
                + std::to_string(pushed) + " back into DAW"
                + (duped > 0 ? (" (" + std::to_string(duped) + " duplicated tracks with FX preserved & Slot-0 cleaned).")
                             : " (replaced in-place, all raw clips muted).");
    return res;
}

BitwigResult export_layers_to_bitwig(Session& session, const std::vector<std::string>& layer_ids, bool apply_mix_map, bool reuse_fresh_lanes) {
    BitwigResult res;
    migrate_vault_takes_to_project(session);
    fs::path out_dir = resolve_export_dir(session) / "exports";
    std::error_code ec;
    fs::create_directories(out_dir, ec);
    auto stamp = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();

    // Collect distinct layers to export
    std::vector<std::string> layers = layer_ids;
    if (layers.empty()) {
        for (const auto& lc : session.comp_by_layer) {
            if (lc.comp_enabled && !lc.slices.empty()) layers.push_back(lc.layer_id);
        }
        for (const auto& tk : session.takes) {
            if (tk.muted || tk.trashed) continue;
            std::string lid = tk.layer_id.empty() ? (tk.is_guide ? "lead" : tk.name) : tk.layer_id;
            if (std::find(layers.begin(), layers.end(), lid) == layers.end()) {
                layers.push_back(lid);
            }
        }
    }
    if (layers.empty()) {
        res.ok = false;
        res.message = "No vocal layers available to export.";
        return res;
    }

    struct LayerExportItem {
        std::string layer_id;
        std::string pretty_name;
        std::string wav_path;
        float pan = 0.0f;
        float gain_db = 0.0f;
        double start_beat = 0.0;
    };
    std::vector<LayerExportItem> items;

    for (const auto& lid : layers) {
        // Prefer comp_by_layer rendered audio; otherwise use best/aligned take for this layer
        const std::vector<float>* audio_ptr = nullptr;
        double start_b = session.timeline_start_beat;
        for (auto& lc : session.comp_by_layer) {
            if (lc.layer_id == lid && lc.comp_enabled) {
                if (lc.rendered_audio.empty() && !lc.slices.empty()) render_layer_comp(session, lid);
                if (!lc.rendered_audio.empty()) { audio_ptr = &lc.rendered_audio; break; }
            }
        }
        if (!audio_ptr) {
            const Take* best_tk = nullptr;
            for (const auto& tk : session.takes) {
                std::string tl = tk.layer_id.empty() ? (tk.is_guide ? "lead" : tk.name) : tk.layer_id;
                if (tl == lid && !tk.muted && !tk.trashed) {
                    if (!best_tk || tk.guide_score.composite > best_tk->guide_score.composite) best_tk = &tk;
                }
            }
            if (best_tk) {
                audio_ptr = best_tk->rendered_audio.empty() ? &best_tk->raw_audio : &best_tk->rendered_audio;
                if (best_tk->bw_clip_start_beat > 0.0) start_b = best_tk->bw_clip_start_beat;
            }
        }
        if (!audio_ptr || audio_ptr->empty()) continue;

        LayerMixDefaults mm = default_mix_map_for_layer(lid);
        std::string pretty = "Vox - " + lid;
        if (const VocalLayer* vl = session.vocal_guide.find_layer(session.vocal_guide.active_variation_id, lid)) {
            if (!vl->name.empty()) pretty = "Vox - " + vl->name;
            if (!apply_mix_map) {
                mm.pan = vl->default_pan;
                mm.gain_db = vl->default_gain_db;
            }
        }

        fs::path wav_out = out_dir / (sanitize_filename(pretty) + "_" + std::to_string(stamp) + ".wav");
        std::string werr;
        if (save_wav_24bit_48k(wav_out.string(), *audio_ptr, &werr)) {
            items.push_back({lid, pretty, wav_out.string(), mm.pan, mm.gain_db, start_b});
            ++res.tracks_processed;
        }
    }

    if (items.empty()) {
        res.ok = false;
        res.message = "Failed to render any vocal layer WAVs.";
        return res;
    }
    res.exported_path = out_dir.string();

    if (!is_bitwig_agent_reachable()) {
        res.ok = true;
        res.message = "Exported " + std::to_string(items.size()) + " vocal layers to " + out_dir.string() +
                      " (DAW bridge offline).";
        return res;
    }

    stop_bitwig_transport();

    // Fetch tracks once for Live Vocals & optional Vox Fresh - * lane reuse (P1-7)
    std::string live_tid, live_tname;
    struct FreshLane { std::string id; std::string name; std::string low; };
    std::vector<FreshLane> fresh_lanes;
    for (const auto& tk : session.takes) {
        if (!tk.bw_track_id.empty()) { live_tid = tk.bw_track_id; live_tname = tk.bw_track_name; break; }
    }
    {
        std::string tr_resp;
        if (bitwig_rpc("tracks.list", "{}", tr_resp, 4000)) {
            size_t tp = tr_resp.find("\"tracks\"");
            size_t arr_s = (tp != std::string::npos) ? tr_resp.find('[', tp) : std::string::npos;
            size_t arr_e = (arr_s != std::string::npos) ? j_find_matching(tr_resp, arr_s) : std::string::npos;
            size_t pos = (arr_s != std::string::npos) ? (arr_s + 1) : 0;
            size_t lim = (arr_e != std::string::npos) ? arr_e : tr_resp.size();
            while (pos < lim) {
                size_t os = tr_resp.find('{', pos);
                if (os == std::string::npos || os >= lim) break;
                size_t end = j_find_matching(tr_resp, os);
                if (end == std::string::npos || end > lim) break;
                std::string obj = tr_resp.substr(os, end - os + 1);
                size_t ref_p = obj.find("\"ref\"");
                std::string ref_slice = obj;
                if (ref_p != std::string::npos) {
                    size_t r_os = obj.find('{', ref_p);
                    size_t r_oe = (r_os != std::string::npos) ? j_find_matching(obj, r_os) : std::string::npos;
                    if (r_os != std::string::npos && r_oe != std::string::npos) {
                        ref_slice = obj.substr(r_os, r_oe - r_os + 1);
                    }
                }
                std::string tid = j_get_str(ref_slice, "id", 0);
                std::string tn = j_get_str(ref_slice, "name", 0);
                if (tn.empty()) tn = j_get_str(obj, "name", 0);
                std::string low = to_lower_str(tn);
                if (live_tid.empty() && (low.find("live vocal") != std::string::npos || low == "vocals")) {
                    live_tid = tid;
                    live_tname = tn;
                }
                if (reuse_fresh_lanes && !tid.empty() && low.find("vox fresh") != std::string::npos) {
                    fresh_lanes.push_back({tid, tn, low});
                }
                pos = end + 1;
            }
        }
    }

    auto find_fresh_lane = [&](const std::string& lid) -> const FreshLane* {
        if (!reuse_fresh_lanes || fresh_lanes.empty()) return nullptr;
        std::string l = to_lower_str(lid);
        for (const auto& fl : fresh_lanes) {
            if (l == "lead" && fl.low.find("lead") != std::string::npos) return &fl;
            if (l == "double_l" && fl.low.find("double l") != std::string::npos) return &fl;
            if (l == "double_r" && fl.low.find("double r") != std::string::npos) return &fl;
            if (l.find("harm") != std::string::npos && fl.low.find("harm") != std::string::npos) return &fl;
            if ((l.find("adlib") != std::string::npos || l.find("stutter") != std::string::npos ||
                 l.find("formant") != std::string::npos || l.find("fakeout") != std::string::npos ||
                 l.find("swell") != std::string::npos) &&
                (fl.low.find("ad-lib") != std::string::npos || fl.low.find("throw") != std::string::npos ||
                 fl.low.find("adlib") != std::string::npos)) return &fl;
            if (l.find("ooh") != std::string::npos && fl.low.find("ooh") != std::string::npos) return &fl;
        }
        return nullptr;
    };

    std::string dup_src_tid = session.export_template_track_id.empty() ? live_tid : session.export_template_track_id;
    std::string dup_src_tname = session.export_template_track_id.empty() ? live_tname : "Vox - Mix Template";
    if (dup_src_tid.empty() && fresh_lanes.empty()) {
        res.ok = true;
        res.message = "Exported " + std::to_string(items.size()) + " layer WAVs to " + out_dir.string() +
                      " (no Live Vocals or Vox Fresh track found).";
        return res;
    }

    int duped = 0, pushed = 0;
    for (const auto& it : items) {
        if (const FreshLane* fl = find_fresh_lane(it.layer_id)) {
            double bw_pan = std::clamp(0.5 + 0.5 * static_cast<double>(it.pan), 0.0, 1.0);
            std::ostringstream p_set;
            p_set << "{\"target\":{\"kind\":\"track\",\"id\":\"" << json_esc(fl->id)
                  << "\",\"name\":\"" << json_esc(fl->name)
                  << "\"},\"pan\":" << std::fixed << std::setprecision(3) << bw_pan
                  << ",\"volume\":" << std::fixed << std::setprecision(4) << db_to_bitwig_volume(it.gain_db) << "}";
            std::string set_resp;
            bitwig_rpc("tracks.set", p_set.str(), set_resp, 5000);
            std::string ierr;
            if (import_wav_to_bitwig_arranger(fl->id, fl->name, it.start_beat, it.wav_path, ierr)) {
                ++pushed;
            }
            continue;
        }
        if (dup_src_tid.empty()) continue;
        std::ostringstream p_dup;
        p_dup << "{\"target\":{\"kind\":\"track\",\"id\":\"" << json_esc(dup_src_tid)
              << "\",\"name\":\"" << json_esc(dup_src_tname) << "\"}}";
        std::string dup_resp;
        if (!bitwig_rpc("tracks.duplicate", p_dup.str(), dup_resp, 10000) ||
            dup_resp.find("\"error\"") != std::string::npos) {
            continue;
        }
        size_t ref_pos = dup_resp.find("\"ref\"");
        std::string new_tid = j_get_str(dup_resp, "id", ref_pos != std::string::npos ? ref_pos : 0);
        std::string new_tname = j_get_str(dup_resp, "name", ref_pos != std::string::npos ? ref_pos : 0);
        if (new_tid.empty()) continue;

        ++duped;
        strip_cloned_nova_align_and_disarm(new_tid, new_tname);

        double bw_pan = std::clamp(0.5 + 0.5 * static_cast<double>(it.pan), 0.0, 1.0);
        std::ostringstream p_set;
        p_set << "{\"target\":{\"kind\":\"track\",\"id\":\"" << json_esc(new_tid)
              << "\",\"name\":\"" << json_esc(new_tname)
              << "\"},\"name\":\"" << json_esc(it.pretty_name)
              << "\",\"pan\":" << std::fixed << std::setprecision(3) << bw_pan
              << ",\"volume\":" << std::fixed << std::setprecision(4) << db_to_bitwig_volume(it.gain_db) << "}";
        std::string set_resp;
        bitwig_rpc("tracks.set", p_set.str(), set_resp, 5000);

        std::string ierr;
        if (import_wav_to_bitwig_arranger(new_tid, it.pretty_name, it.start_beat, it.wav_path, ierr)) {
            ++pushed;
        }
    }

    if (!live_tid.empty()) restore_live_vocals_arm(live_tid);

    res.ok = (pushed > 0);
    res.tracks_created = duped;
    res.message = "Exported " + std::to_string(items.size()) + " vocal layers (" + std::to_string(pushed) +
                  " pushed to DAW with Chorus Mix Map, Slot-0 cleaned & input arm preserved).";
    return res;
}

BitwigResult export_midi_to_bitwig(Session& session, int take_idx, std::string* out_mid_path) {
    BitwigResult res;
    if (session.takes.empty()) {
        res.ok = false;
        res.message = "No takes loaded to export MIDI.";
        return res;
    }
    if (take_idx < 0 || take_idx >= static_cast<int>(session.takes.size())) {
        take_idx = (session.selected_take_idx >= 0 && session.selected_take_idx < static_cast<int>(session.takes.size()))
            ? session.selected_take_idx
            : 0;
    }

    const Take& tk = session.takes[take_idx];
    fs::path out_dir = resolve_export_dir(session);
    auto stamp = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    std::string safe_name = sanitize_filename(tk.name);
    fs::path mid_out = out_dir / (safe_name + "_MIDI_" + std::to_string(stamp) + ".mid");

    std::string err;
    if (!export_take_to_midi(session, take_idx, mid_out.string(), &err)) {
        res.ok = false;
        res.message = err.empty() ? ("Failed to export MIDI for " + tk.name) : err;
        return res;
    }

    res.ok = true;
    res.tracks_processed = 1;
    res.exported_path = mid_out.string();
    if (out_mid_path) *out_mid_path = mid_out.string();

    if (!is_bitwig_agent_reachable()) {
        res.message = "Exported MIDI to " + mid_out.string() + " (DAW bridge offline).";
        return res;
    }

    std::vector<SmfNoteEvent> notes;
    double length_beats = 4.0;
    if (!parse_smf_notes_for_bitwig(mid_out.string(), notes, length_beats)) {
        res.message = "Exported MIDI to " + mid_out.string() + " (no note events to import into DAW).";
        return res;
    }

    std::string track_name = tk.name + " [MIDI]";
    std::ostringstream p_ins;
    p_ins << "{\"type\":\"instrument\",\"name\":\"" << json_esc(track_name) << "\",\"position\":\"end\"}";
    std::string ins_resp;
    if (!bitwig_rpc("tracks.insert", p_ins.str(), ins_resp, 10000) ||
        ins_resp.find("\"error\"") != std::string::npos) {
        res.message = "Exported MIDI to " + mid_out.string() + " (could not create DAW instrument track).";
        return res;
    }

    size_t ref_pos = ins_resp.find("\"ref\"");
    std::string new_tid = j_get_str(ins_resp, "id", ref_pos != std::string::npos ? ref_pos : 0);
    std::string new_tname = j_get_str(ins_resp, "name", ref_pos != std::string::npos ? ref_pos : 0);
    if (new_tname.empty()) new_tname = track_name;

    double start_beat = (!tk.bw_track_id.empty()) ? tk.bw_clip_start_beat : session.timeline_start_beat;
    if (!new_tid.empty() && insert_midi_clip_to_bitwig(new_tid, new_tname, start_beat, length_beats, safe_name + " MIDI", notes)) {
        res.tracks_created = 1;
        res.message = "Exported " + std::to_string(notes.size()) + " MIDI notes to " + mid_out.string()
                    + " & imported onto DAW instrument track '" + new_tname + "'.";
    } else {
        res.message = "Exported MIDI to " + mid_out.string()
                    + " (created track '" + new_tname + "', drag .mid onto arranger).";
    }
    return res;
}

BitwigResult punch_section_wav_in_place_to_bitwig(const std::string& target_track_name,
                                                  bool ensure_guide_track,
                                                  const std::string& wav_path,
                                                  double start_beat,
                                                  double len_beats) {
    BitwigResult res;
    if (wav_path.empty() || !fs::exists(wav_path)) {
        res.message = "Section WAV not found: " + wav_path;
        return res;
    }
    if (!is_bitwig_agent_reachable()) {
        res.message = "DAW bridge offline.";
        return res;
    }
    bool playing = false;
    if (query_bitwig_transport_playing(playing, 300) && playing) {
        res.message = "DEFERRED_WHILE_PLAYING";
        return res;
    }

    std::string want_name = target_track_name.empty() ? "Vocal Guide (Align)" : target_track_name;
    std::string tr_id, tr_name;

    auto find_track = [&](const std::string& name) -> bool {
        std::string tr_resp;
        if (!bitwig_rpc("tracks.list", "{}", tr_resp, 4000)) return false;
        size_t tp = tr_resp.find("\"tracks\"");
        size_t arr_s = (tp != std::string::npos) ? tr_resp.find('[', tp) : std::string::npos;
        size_t arr_e = (arr_s != std::string::npos) ? j_find_matching(tr_resp, arr_s) : std::string::npos;
        size_t pos = (arr_s != std::string::npos) ? (arr_s + 1) : 0;
        size_t lim = (arr_e != std::string::npos) ? arr_e : tr_resp.size();
        while (pos < lim) {
            size_t os = tr_resp.find('{', pos);
            if (os == std::string::npos || os >= lim) break;
            size_t oe = j_find_matching(tr_resp, os);
            if (oe == std::string::npos || oe > lim) break;
            std::string obj = tr_resp.substr(os, oe - os + 1);
            size_t rp = obj.find("\"ref\"");
            std::string id = j_get_str(obj, "id", rp != std::string::npos ? rp : 0);
            std::string nm = j_get_str(obj, "name", rp != std::string::npos ? rp : 0);
            if (!id.empty() && to_lower_str(nm) == to_lower_str(name)) {
                tr_id = id;
                tr_name = nm;
                return true;
            }
            pos = oe + 1;
        }
        return false;
    };

    if (!find_track(want_name)) {
        if (!ensure_guide_track) {
            res.message = "Target DAW track not found: " + want_name;
            return res;
        }
        std::ostringstream p_ins;
        p_ins << "{\"type\":\"audio\",\"name\":\"" << json_esc(want_name) << "\",\"position\":\"end\"}";
        std::string ins_resp;
        if (!bitwig_rpc("tracks.insert", p_ins.str(), ins_resp, 10000) ||
            ins_resp.find("\"error\"") != std::string::npos) {
            res.message = "Failed to create DAW track '" + want_name + "'.";
            return res;
        }
        size_t ref_pos = ins_resp.find("\"ref\"");
        tr_id = j_get_str(ins_resp, "id", ref_pos != std::string::npos ? ref_pos : 0);
        tr_name = j_get_str(ins_resp, "name", ref_pos != std::string::npos ? ref_pos : 0);
        if (tr_name.empty()) tr_name = want_name;
        res.tracks_created = 1;
    }

    if (tr_id.empty()) {
        res.message = "Resolved empty track ID for '" + want_name + "'.";
        return res;
    }

    // Delete ONLY existing clip(s) on this track overlapping this exact section start (±0.25b) & length
    std::string arr_resp;
    if (bitwig_rpc("arranger.list", "{}", arr_resp, 6000)) {
        size_t cp = arr_resp.find("\"clips\"");
        size_t arr_s = (cp != std::string::npos) ? arr_resp.find('[', cp) : std::string::npos;
        size_t arr_e = (arr_s != std::string::npos) ? j_find_matching(arr_resp, arr_s) : std::string::npos;
        if (arr_s != std::string::npos && arr_e != std::string::npos) {
            size_t pos = arr_s + 1;
            std::vector<std::string> del_refs;
            while (pos < arr_e) {
                size_t os = arr_resp.find('{', pos);
                if (os == std::string::npos || os >= arr_e) break;
                size_t oe = j_find_matching(arr_resp, os);
                if (oe == std::string::npos || oe > arr_e) break;
                std::string obj = arr_resp.substr(os, oe - os + 1);
                size_t tp = obj.find("\"track\"");
                std::string ctid = (tp != std::string::npos) ? j_get_str(obj, "id", tp) : "";
                double c_start = j_get_num(obj, "start", -999.0);
                double c_len = j_get_num(obj, "length", 0.0);
                if (ctid == tr_id && std::fabs(c_start - start_beat) <= 0.25 && c_len <= std::max(1.0, len_beats) + 1.0) {
                    size_t rp = obj.find("\"ref\"");
                    size_t ros = (rp != std::string::npos) ? obj.find('{', rp) : std::string::npos;
                    size_t roe = (ros != std::string::npos) ? j_find_matching(obj, ros) : std::string::npos;
                    if (ros != std::string::npos && roe != std::string::npos) {
                        del_refs.push_back(obj.substr(ros, roe - ros + 1));
                    }
                }
                pos = oe + 1;
            }
            for (const auto& dref : del_refs) {
                std::string d_resp;
                bitwig_rpc("clips.delete", "{\"target\":" + dref + "}", d_resp, 4000);
            }
        }
    }

    std::string imp_err;
    if (!import_wav_to_bitwig_arranger(tr_id, tr_name, start_beat, wav_path, imp_err)) {
        res.message = "Section punch failed: " + imp_err;
        return res;
    }

    res.ok = true;
    res.tracks_processed = 1;
    res.exported_path = wav_path;
    int b0 = static_cast<int>(std::floor(std::max(0.0, start_beat) / 4.0)) + 1;
    int b1 = b0 + std::max(1, static_cast<int>(std::round(len_beats / 4.0))) - 1;
    res.message = "DAW Sync: Punched bars " + std::to_string(b0) + "-" + std::to_string(b1) + " -> '" + tr_name + "'.";
    return res;
}

} // namespace nova_align
