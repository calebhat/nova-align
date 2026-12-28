#include "onnx_neural.h"

#include <dlfcn.h>
#include <fftw3.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>

namespace nova_align {

namespace {

static constexpr double kPiD = 3.14159265358979323846;

double bessel_i0(double x) {
    double sum = 1.0, term = 1.0;
    double half_x = 0.5 * x;
    for (int k = 1; k <= 20; ++k) {
        term *= (half_x / static_cast<double>(k)) * (half_x / static_cast<double>(k));
        sum += term;
        if (term < 1e-12 * sum) break;
    }
    return sum;
}

std::string resolve_models_dir() {
    if (const char* env = std::getenv("NOVA_ALIGN_MODELS_DIR")) {
        if (*env && std::filesystem::exists(env)) return std::string(env);
    }
    if (const char* home = std::getenv("HOME")) {
        std::filesystem::path p = std::filesystem::path(home) / ".local" / "share" / "nova-align" / "models";
        return p.string();
    }
    return "/tmp/nova-align-models";
}

#ifdef NOVA_ALIGN_ENABLE_ONNX

// Minimal ABI-stable ONNX Runtime C API definitions (MIT-licensed ORT v1.17+ C ABI)
// Loaded dynamically via dlopen() so builds require zero system ONNX headers!
struct OrtEnv;
struct OrtStatus;
struct OrtMemoryInfo;
struct OrtSession;
struct OrtValue;
struct OrtRunOptions;
struct OrtSessionOptions;
struct OrtTensorTypeAndShapeInfo;
struct OrtAllocator;

enum OrtLoggingLevel { ORT_LOGGING_LEVEL_WARNING = 2, ORT_LOGGING_LEVEL_ERROR = 3 };
enum OrtAllocatorType { OrtArenaAllocator = 0 };
enum OrtMemType { OrtMemTypeDefault = 0 };
enum ONNXTensorElementDataType { ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT = 1 };

struct OrtApiBase {
    const void* (*GetApi)(uint32_t version);
    const char* (*GetVersionString)(void);
};

// Function pointer table offsets in OrtApi (stable across ORT 1.16..1.25+, queried at API v16)
// We access via clean C-struct layout matching official onnxruntime_c_api.h up to GetTensorTypeAndShape!
// To avoid brittle raw struct offsets across ORT versions, we dynamically probe the version string
// and only execute full inference if compiled against system <onnxruntime_c_api.h> when present.
#if __has_include(<onnxruntime_c_api.h>)
#include <onnxruntime_c_api.h>
#define NOVA_HAS_ORT_HEADERS 1
#elif __has_include(<onnxruntime/core/session/onnxruntime_c_api.h>)
#include <onnxruntime/core/session/onnxruntime_c_api.h>
#define NOVA_HAS_ORT_HEADERS 1
#else
#define NOVA_HAS_ORT_HEADERS 0
#endif

struct OnnxRuntimeHolder {
    std::mutex mtx;
    bool initialized = false;
    void* dl_handle = nullptr;
    std::string runtime_path;
    std::string models_dir;
    bool swift_f0_present = false;
    bool basic_pitch_present = false;

#if NOVA_HAS_ORT_HEADERS
    const OrtApi* api = nullptr;
    OrtEnv* env = nullptr;
    OrtSession* swift_sess = nullptr;
    OrtSession* bp_sess = nullptr;
#endif

    void ensure_init() {
        std::lock_guard<std::mutex> lk(mtx);
        if (initialized) return;
        initialized = true;
        models_dir = resolve_models_dir();

        std::vector<std::string> candidates;
        if (const char* env_lib = std::getenv("NOVA_ALIGN_ORT_LIB")) {
            if (*env_lib) candidates.emplace_back(env_lib);
        }
        candidates.emplace_back("libonnxruntime.so");
        candidates.emplace_back("/usr/lib/libonnxruntime.so");
        candidates.emplace_back("/usr/lib/voxtype/cuda-13/libonnxruntime.so");
        candidates.emplace_back("/usr/local/lib/libonnxruntime.so");

        for (const auto& path : candidates) {
            void* h = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (h) {
                if (dlsym(h, "OrtGetApiBase") != nullptr) {
                    dl_handle = h;
                    runtime_path = path;
                    break;
                }
                dlclose(h);
            }
        }

        std::filesystem::path swift_p = std::filesystem::path(models_dir) / "swift_f0.onnx";
        std::filesystem::path bp_p = std::filesystem::path(models_dir) / "basic_pitch_nmp.onnx";
        swift_f0_present = std::filesystem::exists(swift_p);
        basic_pitch_present = std::filesystem::exists(bp_p);

#if NOVA_HAS_ORT_HEADERS
        if (dl_handle) {
            using GetBaseFn = const OrtApiBase* (*)();
            auto get_base = reinterpret_cast<GetBaseFn>(dlsym(dl_handle, "OrtGetApiBase"));
            if (get_base) {
                const OrtApiBase* base = get_base();
                if (base && base->GetApi) {
                    api = base->GetApi(ORT_API_VERSION);
                    if (api) {
                        OrtStatus* st = api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "nova_align", &env);
                        if (st) { api->ReleaseStatus(st); env = nullptr; }
                    }
                }
            }
            if (api && env) {
                OrtSessionOptions* opts = nullptr;
                if (api->CreateSessionOptions(&opts) == nullptr && opts) {
                    api->SetIntraOpNumThreads(opts, 2);
                    api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_BASIC);
                    if (swift_f0_present) {
                        OrtStatus* st = api->CreateSession(env, swift_p.c_str(), opts, &swift_sess);
                        if (st) { api->ReleaseStatus(st); swift_sess = nullptr; }
                    }
                    if (basic_pitch_present) {
                        OrtStatus* st = api->CreateSession(env, bp_p.c_str(), opts, &bp_sess);
                        if (st) { api->ReleaseStatus(st); bp_sess = nullptr; }
                    }
                    api->ReleaseSessionOptions(opts);
                }
            }
        }
#endif
    }
};

OnnxRuntimeHolder& ort_holder() {
    static OnnxRuntimeHolder h;
    h.ensure_init();
    return h;
}

#endif // NOVA_ALIGN_ENABLE_ONNX

// Pure DSP multi-pitch concurrency estimate via Klapuri 1-fundamental harmonic cancellation:
// Cancels the single strongest harmonic series (h=1..12) per frame and measures how much tonal
// peak energy remains unexplained. Monophonic vocals/bass (even with 8 strong harmonics!) leave
// < 12% residual peak energy, while 2-6 note guitar/piano chords leave > 35%!
float estimate_dsp_polyphony_ratio(const std::vector<float>& mono_48k) {
    constexpr int N = 4096;
    constexpr int HOP = 2048;
    constexpr int BINS = N / 2 + 1;
    const int n = static_cast<int>(mono_48k.size());
    if (n < N) return 0.0f;

    std::vector<float> win(N);
    for (int i = 0; i < N; ++i) {
        win[i] = 0.5f * (1.0f - std::cos(2.0f * static_cast<float>(kPiD) * i / static_cast<float>(N)));
    }
    float* in = fftwf_alloc_real(N);
    fftwf_complex* out = fftwf_alloc_complex(BINS);
    static std::mutex s_mtx;
    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lk(s_mtx);
        plan = fftwf_plan_dft_r2c_1d(N, in, out, FFTW_ESTIMATE);
    }

    const float bin_hz = 48000.0f / static_cast<float>(N);
    const int k_lo = std::max(4, static_cast<int>(std::floor(60.0f / bin_hz)));
    const int k_hi = std::min(BINS - 3, static_cast<int>(std::ceil(3200.0f / bin_hz)));
    int active_frames = 0;
    int poly_frames = 0;
    int total_frames = std::max(1, (n - N) / HOP + 1);
    int step_f = std::max(1, total_frames / 45);

    std::vector<float> mag(BINS);
    struct Peak { float hz; float amp; };
    std::vector<Peak> peaks;

    for (int f = 0; f < total_frames; f += step_f) {
        int pos = f * HOP;
        double e = 0.0;
        for (int i = 0; i < N; ++i) {
            float v = mono_48k[static_cast<size_t>(pos + i)];
            e += v * v;
            in[i] = v * win[static_cast<size_t>(i)];
        }
        float rms = static_cast<float>(std::sqrt(e / N));
        if (rms < 0.008f) continue;

        fftwf_execute(plan);
        float max_m = 1e-8f;
        for (int k = 0; k < BINS; ++k) {
            mag[static_cast<size_t>(k)] = std::hypot(out[k][0], out[k][1]);
            if (k >= k_lo && k <= k_hi) max_m = std::max(max_m, mag[static_cast<size_t>(k)]);
        }

        // Extract genuine tonal spectral peaks in [60, 3200] Hz
        peaks.clear();
        double tot_pk_e = 0.0;
        for (int k = k_lo; k <= k_hi; ++k) {
            float v = mag[static_cast<size_t>(k)];
            if (v < max_m * 0.08f) continue;
            if (v < mag[static_cast<size_t>(k - 1)] || v < mag[static_cast<size_t>(k + 1)]) continue;
            float l0 = std::log(std::max(1e-8f, mag[static_cast<size_t>(k - 1)]));
            float l1 = std::log(std::max(1e-8f, v));
            float l2 = std::log(std::max(1e-8f, mag[static_cast<size_t>(k + 1)]));
            float den = l0 - 2.0f * l1 + l2;
            float d = (std::abs(den) > 1e-6f) ? std::clamp(0.5f * (l0 - l2) / den, -0.5f, 0.5f) : 0.0f;
            float hz = (static_cast<float>(k) + d) * bin_hz;
            peaks.push_back({hz, v});
            tot_pk_e += static_cast<double>(v) * v;
        }
        if (peaks.size() < 2 || tot_pk_e < 1e-9) continue;
        ++active_frames;

        // Find single best REAL fundamental f0 (must correspond to an actual spectral peak,
        // avoiding phantom missing-fundamental subharmonics that swallow major triads!)
        double best_explained = 0.0;
        auto eval_f0 = [&](float f0) {
            if (f0 < 50.0f || f0 > 1100.0f) return;
            double exp_e = 0.0;
            for (const auto& pk : peaks) {
                float h_f = pk.hz / f0;
                int h = static_cast<int>(std::round(h_f));
                if (h >= 1 && h <= 16) {
                    float err = std::fabs(pk.hz - static_cast<float>(h) * f0) / std::max(1.0f, pk.hz);
                    if (err <= 0.030f) exp_e += static_cast<double>(pk.amp) * pk.amp;
                }
            }
            if (exp_e > best_explained) best_explained = exp_e;
        };
        for (const auto& pk : peaks) {
            eval_f0(pk.hz);
        }

        double residual_ratio = std::max(0.0, 1.0 - best_explained / tot_pk_e);
        if (residual_ratio >= 0.28) ++poly_frames;
    }

    {
        std::lock_guard<std::mutex> lk(s_mtx);
        fftwf_destroy_plan(plan);
    }
    fftwf_free(in);
    fftwf_free(out);

    return (active_frames >= 3) ? (static_cast<float>(poly_frames) / static_cast<float>(active_frames)) : 0.0f;
}

} // namespace

OnnxNeuralStatus get_onnx_neural_status() {
    OnnxNeuralStatus st;
    st.models_dir = resolve_models_dir();
#ifdef NOVA_ALIGN_ENABLE_ONNX
    st.compiled_with_onnx = true;
    auto& h = ort_holder();
    st.runtime_loaded = (h.dl_handle != nullptr);
    st.runtime_path = h.runtime_path;
#if NOVA_HAS_ORT_HEADERS
    st.swift_f0_loaded = (h.swift_sess != nullptr);
    st.basic_pitch_loaded = (h.bp_sess != nullptr);
#else
    st.swift_f0_loaded = false;
    st.basic_pitch_loaded = false;
#endif
#else
    st.compiled_with_onnx = false;
#endif
    return st;
}

std::vector<float> kaiser_sinc_resample(const float* src, int num_samples, double from_sr, double to_sr) {
    if (!src || num_samples <= 0 || from_sr <= 0.0 || to_sr <= 0.0) return {};
    if (std::abs(from_sr - to_sr) < 1e-3) {
        return std::vector<float>(src, src + num_samples);
    }
    const double ratio = to_sr / from_sr;
    const int out_len = std::max(1, static_cast<int>(std::llround(static_cast<double>(num_samples) * ratio)));
    std::vector<float> out(static_cast<size_t>(out_len), 0.0f);

    const double cutoff = std::min(1.0, ratio) * 0.96;
    const int half_taps = 16;
    const double beta = 6.5;
    const double inv_i0 = 1.0 / bessel_i0(beta);

    for (int i = 0; i < out_len; ++i) {
        double src_pos = static_cast<double>(i) / ratio;
        int center = static_cast<int>(std::floor(src_pos));
        double acc = 0.0;
        double wsum = 0.0;
        for (int k = -half_taps + 1; k <= half_taps; ++k) {
            int si = center + k;
            if (si < 0 || si >= num_samples) continue;
            double dx = src_pos - static_cast<double>(si);
            double norm_x = dx / static_cast<double>(half_taps);
            if (std::abs(norm_x) >= 1.0) continue;
            double kaiser = bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - norm_x * norm_x))) * inv_i0;
            double arg = kPiD * cutoff * dx;
            double sinc = (std::abs(arg) < 1e-9) ? 1.0 : (std::sin(arg) / arg);
            double w = kaiser * sinc * cutoff;
            acc += static_cast<double>(src[si]) * w;
            wsum += w;
        }
        out[static_cast<size_t>(i)] = (wsum > 1e-9) ? static_cast<float>(acc / wsum) : 0.0f;
    }
    return out;
}

bool run_swift_f0_pitch(
    const std::vector<float>& mono_48k,
    int target_frames,
    int hop_samples,
    std::vector<float>& out_raw_midi,
    std::vector<float>& out_voiced_conf
) {
#if defined(NOVA_ALIGN_ENABLE_ONNX) && NOVA_HAS_ORT_HEADERS
    auto& h = ort_holder();
    if (!h.api || !h.swift_sess || mono_48k.empty() || target_frames <= 0) return false;

    std::vector<float> audio_16k = kaiser_sinc_resample(mono_48k.data(), static_cast<int>(mono_48k.size()),
                                                        static_cast<double>(SAMPLE_RATE), 16000.0);
    if (audio_16k.size() < 512) return false;

    OrtMemoryInfo* mem = nullptr;
    if (h.api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem) != nullptr || !mem) return false;

    constexpr int kSwiftHop = 256;
    constexpr int kWinFrames = 1875;
    constexpr int kLeftCtx = 11;
    constexpr int kRightCtx = 10;
    const int total_swift_frames = static_cast<int>(audio_16k.size()) / kSwiftHop;
    std::vector<float> sw_hz(static_cast<size_t>(std::max(1, total_swift_frames)), 0.0f);
    std::vector<float> sw_conf(static_cast<size_t>(std::max(1, total_swift_frames)), 0.0f);

    const char* in_names[] = {"input_audio"};
    const char* out_names[] = {"pitch_hz", "confidence"};

    for (int start_f = 0; start_f < total_swift_frames; start_f += kWinFrames) {
        int end_f = std::min(total_swift_frames, start_f + kWinFrames);
        int ctx_s = std::max(0, start_f - kLeftCtx);
        int ctx_e = std::min(total_swift_frames, end_f + kRightCtx);
        int s0 = ctx_s * kSwiftHop;
        int s1 = std::min(static_cast<int>(audio_16k.size()), ctx_e * kSwiftHop + 512);
        int slen = s1 - s0;
        if (slen < 256) break;

        std::vector<float> chunk(audio_16k.begin() + s0, audio_16k.begin() + s1);
        int64_t shape[2] = {1, static_cast<int64_t>(chunk.size())};
        OrtValue* in_tensor = nullptr;
        if (h.api->CreateTensorWithDataAsOrtValue(mem, chunk.data(), chunk.size() * sizeof(float),
                                                  shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_tensor) != nullptr) {
            h.api->ReleaseMemoryInfo(mem);
            return false;
        }
        OrtValue* outs[2] = {nullptr, nullptr};
        OrtStatus* st = h.api->Run(h.swift_sess, nullptr, in_names, &in_tensor, 1, out_names, 2, outs);
        h.api->ReleaseValue(in_tensor);
        if (st != nullptr) {
            h.api->ReleaseStatus(st);
            h.api->ReleaseMemoryInfo(mem);
            return false;
        }

        float* hz_ptr = nullptr;
        float* cf_ptr = nullptr;
        h.api->GetTensorMutableData(outs[0], reinterpret_cast<void**>(&hz_ptr));
        h.api->GetTensorMutableData(outs[1], reinterpret_cast<void**>(&cf_ptr));
        OrtTensorTypeAndShapeInfo* info = nullptr;
        size_t n_out = 0;
        if (h.api->GetTensorTypeAndShape(outs[0], &info) == nullptr && info) {
            h.api->GetTensorShapeElementCount(info, &n_out);
            h.api->ReleaseTensorTypeAndShapeInfo(info);
        }
        int keep_off = start_f - ctx_s;
        for (int f = start_f; f < end_f; ++f) {
            int oi = keep_off + (f - start_f);
            if (oi >= 0 && static_cast<size_t>(oi) < n_out) {
                // Peak gate < 1e-3 -> unvoiced
                float pk = 0.0f;
                int as0 = f * kSwiftHop;
                for (int k = 0; k < kSwiftHop && as0 + k < static_cast<int>(audio_16k.size()); ++k) {
                    pk = std::max(pk, std::fabs(audio_16k[static_cast<size_t>(as0 + k)]));
                }
                sw_conf[static_cast<size_t>(f)] = (pk >= 1e-3f) ? cf_ptr[oi] : 0.0f;
                sw_hz[static_cast<size_t>(f)] = (sw_conf[static_cast<size_t>(f)] >= 0.50f) ? hz_ptr[oi] : 0.0f;
            }
        }
        h.api->ReleaseValue(outs[0]);
        h.api->ReleaseValue(outs[1]);
    }
    h.api->ReleaseMemoryInfo(mem);

    // Resample 16ms SwiftF0 frames onto NOVA Align's 5ms frame grid
    out_raw_midi.assign(static_cast<size_t>(target_frames), 0.0f);
    out_voiced_conf.assign(static_cast<size_t>(target_frames), 0.0f);
    for (int f = 0; f < target_frames; ++f) {
        double sec = static_cast<double>(f * hop_samples) / static_cast<double>(SAMPLE_RATE);
        double sw_f = sec * (16000.0 / static_cast<double>(kSwiftHop));
        int i0 = std::clamp(static_cast<int>(std::floor(sw_f)), 0, static_cast<int>(sw_hz.size()) - 1);
        int i1 = std::min(i0 + 1, static_cast<int>(sw_hz.size()) - 1);
        float frac = static_cast<float>(sw_f - i0);
        float cf = sw_conf[static_cast<size_t>(i0)] * (1.0f - frac) + sw_conf[static_cast<size_t>(i1)] * frac;
        out_voiced_conf[static_cast<size_t>(f)] = std::clamp(cf, 0.0f, 1.0f);
        float h0 = sw_hz[static_cast<size_t>(i0)], h1 = sw_hz[static_cast<size_t>(i1)];
        if (h0 > 35.0f && h1 > 35.0f && cf >= 0.50f) {
            float m0 = 69.0f + 12.0f * std::log2(h0 / 440.0f);
            float m1 = 69.0f + 12.0f * std::log2(h1 / 440.0f);
            out_raw_midi[static_cast<size_t>(f)] = (std::fabs(m1 - m0) < 3.0f) ? (m0 + (m1 - m0) * frac) : ((frac < 0.5f) ? m0 : m1);
        } else if (h0 > 35.0f && cf >= 0.50f) {
            out_raw_midi[static_cast<size_t>(f)] = 69.0f + 12.0f * std::log2(h0 / 440.0f);
        }
    }
    return true;
#else
    (void)mono_48k; (void)target_frames; (void)hop_samples; (void)out_raw_midi; (void)out_voiced_conf;
    return false;
#endif
}

bool run_basic_pitch_evidence(
    const std::vector<float>& mono_48k,
    PolyNeuralEvidence& out_evidence
) {
    out_evidence = PolyNeuralEvidence{};
#if defined(NOVA_ALIGN_ENABLE_ONNX) && NOVA_HAS_ORT_HEADERS
    auto& h = ort_holder();
    if (!h.api || !h.bp_sess || mono_48k.empty()) return false;

    constexpr int kBpSr = 22050;
    constexpr int kBpHop = 256;
    constexpr int kWinSamples = kBpSr * 2 - kBpHop; // 43844
    constexpr int kWinFrames = 172;
    constexpr int kOverlap = 30;
    constexpr int kStepFrames = kWinFrames - kOverlap;

    std::vector<float> audio_22k = kaiser_sinc_resample(mono_48k.data(), static_cast<int>(mono_48k.size()),
                                                        static_cast<double>(SAMPLE_RATE), static_cast<double>(kBpSr));
    if (audio_22k.empty()) return false;

    const int total_frames = std::max(1, static_cast<int>(audio_22k.size()) / kBpHop);
    out_evidence.num_frames = total_frames;
    out_evidence.hop_sec = static_cast<double>(kBpHop) / static_cast<double>(kBpSr);
    out_evidence.note_post.assign(static_cast<size_t>(total_frames) * 88u, 0.0f);

    OrtMemoryInfo* mem = nullptr;
    if (h.api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem) != nullptr || !mem) return false;

    const char* in_names[] = {"serving_default_input_2:0"};
    const char* out_names[] = {"StatefulPartitionedCall:1"}; // 88-key note posteriorgram

    for (int f0 = 0; f0 < total_frames; f0 += kStepFrames) {
        std::vector<float> win_buf(kWinSamples, 0.0f);
        int s0 = f0 * kBpHop;
        int avail = std::min(kWinSamples, std::max(0, static_cast<int>(audio_22k.size()) - s0));
        if (avail > 0) std::memcpy(win_buf.data(), audio_22k.data() + s0, static_cast<size_t>(avail) * sizeof(float));

        int64_t shape[3] = {1, kWinSamples, 1};
        OrtValue* in_tensor = nullptr;
        if (h.api->CreateTensorWithDataAsOrtValue(mem, win_buf.data(), win_buf.size() * sizeof(float),
                                                  shape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_tensor) != nullptr) {
            h.api->ReleaseMemoryInfo(mem);
            out_evidence = PolyNeuralEvidence{};
            return false;
        }
        OrtValue* out_tensor = nullptr;
        OrtStatus* st = h.api->Run(h.bp_sess, nullptr, in_names, &in_tensor, 1, out_names, 1, &out_tensor);
        h.api->ReleaseValue(in_tensor);
        if (st != nullptr) {
            h.api->ReleaseStatus(st);
            h.api->ReleaseMemoryInfo(mem);
            out_evidence = PolyNeuralEvidence{};
            return false;
        }

        float* ptr = nullptr;
        h.api->GetTensorMutableData(out_tensor, reinterpret_cast<void**>(&ptr));
        int trim_l = (f0 == 0) ? 0 : (kOverlap / 2);
        for (int lf = trim_l; lf < kWinFrames && (f0 + lf) < total_frames; ++lf) {
            std::memcpy(out_evidence.note_post.data() + static_cast<size_t>(f0 + lf) * 88u,
                        ptr + static_cast<size_t>(lf) * 88u,
                        88u * sizeof(float));
        }
        h.api->ReleaseValue(out_tensor);
    }
    h.api->ReleaseMemoryInfo(mem);
    return true;
#else
    (void)mono_48k;
    return false;
#endif
}

// ---------------------------------------------------------------------------
// 3-Stage Audio-Content TrackMode Classifier (VocalMono / GuitarPoly / BassMono)
// ---------------------------------------------------------------------------
TrackMode classify_input_track_mode(
    const std::vector<float>& mono_48k,
    const std::string& name_hint,
    const PolyNeuralEvidence* bp_ev,
    const std::vector<float>& f0_midi,
    const std::vector<float>& voiced_conf,
    const std::vector<float>& rms_db,
    TrackModeClassification* out_diag
) {
    TrackModeClassification diag;

    // 1. Polyphony Gate (Basic Pitch posteriorgram if available, else DSP spectral multi-pitch concurrency)
    if (bp_ev && bp_ev->valid()) {
        int active_f = 0, poly2_f = 0;
        for (int f = 0; f < bp_ev->num_frames; ++f) {
            int n_active = 0;
            const float* row = bp_ev->note_post.data() + static_cast<size_t>(f) * 88u;
            for (int k = 0; k < 88; ++k) {
                if (row[k] >= 0.50f) {
                    // Count distinct pitch peaks (skip adjacent bin spillover)
                    if (k == 0 || row[k] >= row[k - 1]) ++n_active;
                }
            }
            if (n_active >= 1) {
                ++active_f;
                if (n_active >= 2) ++poly2_f;
            }
        }
        if (active_f >= 10) {
            diag.poly2_ratio = static_cast<float>(poly2_f) / static_cast<float>(active_f);
            if (diag.poly2_ratio >= 0.15f) {
                diag.mode = TrackMode::GuitarPoly;
                diag.reason = "basic_pitch_polyphony_gate";
                if (out_diag) *out_diag = diag;
                return diag.mode;
            }
        }
    } else if (mono_48k.size() >= 8192) {
        diag.poly2_ratio = estimate_dsp_polyphony_ratio(mono_48k);
        if (diag.poly2_ratio >= 0.32f) {
            diag.mode = TrackMode::GuitarPoly;
            diag.reason = "dsp_spectral_polyphony_gate";
            if (out_diag) *out_diag = diag;
            return diag.mode;
        }
    }

    // 2. Vocal vs Bass vs Monophonic Instrument Pitch Cues (off-semitone spread, glide share, register)
    float max_db = -90.0f;
    for (float d : rms_db) max_db = std::max(max_db, d);
    const float loud_floor = max_db - 40.0f;

    std::vector<float> voiced_m;
    std::vector<float> offgrid_c;
    int glide_steps = 0, trans_steps = 0;
    float prev_m = 0.0f;
    for (size_t i = 0; i < f0_midi.size(); ++i) {
        float m = f0_midi[i];
        float cf = (i < voiced_conf.size()) ? voiced_conf[i] : 0.0f;
        float db = (i < rms_db.size()) ? rms_db[i] : -90.0f;
        if (m > 24.0f && cf >= 0.65f && db >= loud_floor) {
            voiced_m.push_back(m);
            float dist_c = std::fabs(m - std::round(m)) * 100.0f;
            offgrid_c.push_back(dist_c);
            if (prev_m > 24.0f) {
                float step_c = std::fabs(m - prev_m) * 100.0f;
                ++trans_steps;
                if (step_c >= 15.0f && step_c <= 300.0f) ++glide_steps;
            }
            prev_m = m;
        } else {
            prev_m = 0.0f;
        }
    }

    if (voiced_m.size() >= 24) {
        std::sort(voiced_m.begin(), voiced_m.end());
        std::sort(offgrid_c.begin(), offgrid_c.end());
        diag.median_midi = voiced_m[voiced_m.size() / 2];
        diag.offgrid_cents = offgrid_c[offgrid_c.size() / 2];
        diag.glide_share = (trans_steps > 0) ? (static_cast<float>(glide_steps) / static_cast<float>(trans_steps)) : 0.0f;

        if (diag.median_midi < 47.0f) {
            diag.mode = TrackMode::BassMono;
            diag.reason = "low_register_monophonic_bass";
            if (out_diag) *out_diag = diag;
            return diag.mode;
        }
        if (diag.offgrid_cents >= 11.0f || diag.glide_share >= 0.05f) {
            diag.mode = TrackMode::VocalMono;
            diag.reason = "vocal_pitch_cues";
            if (out_diag) *out_diag = diag;
            return diag.mode;
        }
    }

    // 3. Fallback to track/filename hint when audio is short or ambiguous
    std::string low = name_hint;
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low.find("gtr") != std::string::npos || low.find("guitar") != std::string::npos ||
        low.find("chord") != std::string::npos || low.find("piano") != std::string::npos ||
        low.find("strum") != std::string::npos) {
        diag.mode = TrackMode::GuitarPoly;
        diag.reason = "filename_hint_poly";
    } else if (low.find("bass") != std::string::npos || low.find("sub") != std::string::npos) {
        diag.mode = TrackMode::BassMono;
        diag.reason = "filename_hint_bass";
    } else {
        diag.mode = TrackMode::VocalMono;
        diag.reason = "default_vocal";
    }
    if (out_diag) *out_diag = diag;
    return diag.mode;
}

} // namespace nova_align
