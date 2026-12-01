#include <cstring>
#include "tts_transformer.h"
#include "ggml-cpu.h"
#include "transformer/transformer_state_internal.h"
#include "transformer/transformer_internal.h"
#include "transformer/transformer_sampling.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>
#include <cstdint>
#include <vector>

#include <cstdlib>
#include <unistd.h>
namespace {
// Per-thread immutable position table, rebuilt only when model RoPE parameters change.
struct PredictorRopeTable {
    int half = 0;
    double theta = 0;
    std::vector<float> c, sn;
    void ensure(int h, double t) {
        if (half == h && theta == t && !c.empty()) return;
        half = h; theta = t;
        c.resize(16 * h); sn.resize(16 * h);
        for (int n = 0; n < 16; ++n) for (int d = 0; d < h; ++d) {
            const double angle = n * std::pow(t, -(double)d / h);
            c[n * h + d] = std::cos(angle);
            sn[n * h + d] = std::sin(angle);
        }
    }
};
thread_local PredictorRopeTable predictor_rope_table;
// Scratch storage is private to the inference thread; every upload is fully overwritten.
struct PredictorScratch {
    std::vector<float> logits, mask;
    std::vector<float> prefill_mask32, step_masks32;
    int mask_ctx = 0;
    void ensure_masks(int n_ctx, const std::vector<ggml_fp16_t> & prefill,
                      const std::vector<ggml_fp16_t> & steps) {
        if (mask_ctx == n_ctx && prefill_mask32.size() == prefill.size() &&
            step_masks32.size() == steps.size()) return;
        prefill_mask32.resize(prefill.size());
        step_masks32.resize(steps.size());
        for (size_t i=0;i<prefill.size();++i) prefill_mask32[i]=ggml_fp16_to_fp32(prefill[i]);
        for (size_t i=0;i<steps.size();++i) step_masks32[i]=ggml_fp16_to_fp32(steps[i]);
        mask_ctx=n_ctx;
    }
    std::vector<uint8_t> zero_bytes;
};
thread_local PredictorScratch predictor_scratch;
// Aggregate only; no per-codebook file writes for performance metrics.
struct PredictorPerf {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start{};
    double ms[4]{};
    unsigned count[4]{};
    int active = -1;
    void begin(int i) { active = i; start = Clock::now(); }
    void end(int i) {
        if (active != i) return;
        ms[i] += std::chrono::duration<double, std::milli>(Clock::now()-start).count();
        ++count[i]; active = -1;
    }
};
thread_local PredictorPerf predictor_perf;
thread_local unsigned fusion_counts[3][2]{};
// Exact bitwise fingerprint of raw logits, before sampling modifies them.
// Optional to avoid measurement overhead during production.
struct PredictorNumericAudit {
    uint64_t logits_hash = UINT64_C(14695981039346656037);
    uint64_t token_hash = UINT64_C(14695981039346656037);
    uint64_t groups = 0, values = 0, tokens = 0;
    bool enabled = false;
    static void mix(uint64_t & hash, uint32_t word) {
        for (unsigned i = 0; i < 4; ++i) {
            hash ^= (word >> (8 * i)) & 255u;
            hash *= UINT64_C(1099511628211);
        }
    }
    void record(const std::vector<float> & data) {
        if (!enabled) return;
        ++groups;
        values += data.size();
        for (float x : data) {
            uint32_t bits;
            static_assert(sizeof(bits) == sizeof(x), "FP32 required");
            std::memcpy(&bits, &x, sizeof(bits));
            mix(logits_hash, bits);
        }
    }
    void token(int32_t x) {
        if (!enabled) return;
        mix(token_hash, static_cast<uint32_t>(x));
        ++tokens;
    }
};
thread_local PredictorNumericAudit predictor_numeric_audit;
void vs_gpu_stage(const char * stage) {
    if (std::strncmp(stage, "code_pred", 9) == 0) {
        const char * p = std::strchr(stage, ' ');
        if (p) {
            ++p;
            if (!std::strcmp(p, "BUILD_BEGIN")) predictor_perf.begin(0);
            else if (!std::strcmp(p, "BUILD_END")) predictor_perf.end(0);
            else if (!std::strcmp(p, "ALLOC_BEGIN")) predictor_perf.begin(1);
            else if (!std::strcmp(p, "ALLOC_END_UPLOAD_BEGIN")) { predictor_perf.end(1); predictor_perf.begin(2); }
            else if (!std::strcmp(p, "UPLOAD_END")) predictor_perf.end(2);
            else if (!std::strcmp(p, "COMPUTE_BEGIN")) predictor_perf.begin(3);
            else if (!std::strcmp(p, "COMPUTE_SYNC_END_READ_BEGIN")) predictor_perf.end(3);
        }
    }
    // High-frequency tracing is opt-in after first-frame diagnosis.
    if (!std::getenv("VOICESTUDIO_VERBOSE_TRANSFORMER_TRACE") &&
        (std::strncmp(stage, "step ", 5) == 0 || std::strncmp(stage, "code_pred", 9) == 0)) return;
    const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE");
    if (!path) return;
    FILE * f = std::fopen(path, "a");
    if (!f) return;
    std::fprintf(f, "%s\n", stage);
    std::fflush(f);
    fsync(fileno(f));
    std::fclose(f);
}
}

namespace qwen3_tts {
void a220_fusion_graph_count(int kind, bool fused) { ++fusion_counts[kind][fused ? 1 : 0]; }
void a219_predictor_perf_reset() {
    predictor_perf = {};
    for (auto & c : fusion_counts) { c[0] = c[1] = 0; }
    predictor_numeric_audit = {};
    const char * enabled = std::getenv("VOICESTUDIO_PREDICTOR_NUMERIC_AUDIT");
    predictor_numeric_audit.enabled = enabled && std::strcmp(enabled, "1") == 0;
}
void a219_predictor_perf_flush() {
    const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE");
    if (!path) return;
    if (FILE * f = std::fopen(path, "a")) {
        std::fprintf(f, "A219_PREDICTOR_PERF build_ms=%.3f alloc_ms=%.3f upload_ms=%.3f compute_sync_ms=%.3f build_count=%u alloc_count=%u upload_count=%u compute_count=%u incomplete_stage=%d\n",
            predictor_perf.ms[0], predictor_perf.ms[1], predictor_perf.ms[2], predictor_perf.ms[3],
            predictor_perf.count[0], predictor_perf.count[1], predictor_perf.count[2], predictor_perf.count[3], predictor_perf.active);
        std::fprintf(f, "A220_FUSION_GRAPH qkv_fused=%u qkv_original=%u ffn_fused=%u ffn_original=%u softmax_fused=%u softmax_original=%u\n",
            fusion_counts[0][1], fusion_counts[0][0], fusion_counts[1][1], fusion_counts[1][0], fusion_counts[2][1], fusion_counts[2][0]);
        const auto & n = predictor_numeric_audit;
        if (n.enabled) {
            std::fprintf(f, "A2304_PREDICTOR_NUMERIC groups=%llu values=%llu tokens=%llu logits_hash=%016llx token_hash=%016llx\n",
                (unsigned long long)n.groups, (unsigned long long)n.values,
                (unsigned long long)n.tokens, (unsigned long long)n.logits_hash,
                (unsigned long long)n.token_hash);
        }
        std::fclose(f);
    }
}

namespace {

bool ensure_code_pred_static_masks(tts_transformer_state & state) {
    const int32_t n_ctx = state.code_pred_cache.n_ctx;
    if (n_ctx <= 0) {
        return false;
    }

    const size_t prefill_size = (size_t) n_ctx * 2;
    const size_t step_size = (size_t) n_ctx * 15;
    if (state.code_pred_static_mask_n_ctx == n_ctx &&
        state.code_pred_prefill_mask.size() == prefill_size &&
        state.code_pred_step_masks.size() == step_size) {
        return true;
    }

    const ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-INFINITY);
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);

    state.code_pred_prefill_mask.assign(prefill_size, neg_inf);
    state.code_pred_prefill_mask[0] = zero;
    state.code_pred_prefill_mask[(size_t) n_ctx] = zero;
    state.code_pred_prefill_mask[(size_t) n_ctx + 1] = zero;

    state.code_pred_step_masks.assign(step_size, neg_inf);
    for (int step = 1; step < 15; ++step) {
        ggml_fp16_t * row = state.code_pred_step_masks.data() + (size_t) step * n_ctx;
        const int32_t max_unmasked = std::min<int32_t>(n_ctx - 1, step + 1);
        for (int32_t i = 0; i <= max_unmasked; ++i) {
            row[i] = zero;
        }
    }

    state.code_pred_static_mask_n_ctx = n_ctx;
    return true;
}

} // namespace

bool TTSTransformer::get_hidden_states(std::vector<float> & hidden) const {
    if (last_hidden_.empty()) {
        return false;
    }
    hidden = last_hidden_;
    return true;
}

bool TTSTransformer::predict_codes(const float * hidden, const int32_t * prev_codes,
                                   std::vector<float> & output) {
    if (!impl_->model.ctx) {
        error_msg_ = "Model not loaded";
        return false;
    }

    const auto & cfg = impl_->model.config;
    int n_prev = (prev_codes != nullptr) ? cfg.n_codebooks - 1 : 0;

    vs_gpu_stage("code_pred BUILD_BEGIN");
    struct ggml_cgraph * gf = transformer_internal::ops::build_code_pred_graph(*this, n_prev);
    vs_gpu_stage("code_pred BUILD_END");

    vs_gpu_stage("code_pred ALLOC_BEGIN");
    if (!ggml_backend_sched_alloc_graph(impl_->state.sched, gf)) {
        error_msg_ = "Failed to allocate code predictor graph";
        return false;
    }
    vs_gpu_stage("code_pred ALLOC_END_UPLOAD_BEGIN");

    struct ggml_tensor * inp_hidden = ggml_graph_get_tensor(gf, "inp_hidden");
    if (inp_hidden) {
        ggml_backend_tensor_set(inp_hidden, hidden, 0, cfg.hidden_size * sizeof(float));
    }

    if (n_prev > 0) {
        struct ggml_tensor * inp_prev = ggml_graph_get_tensor(gf, "inp_prev_codes");
        if (inp_prev) {
            ggml_backend_tensor_set(inp_prev, prev_codes, 0, n_prev * sizeof(int32_t));
        }
    }

    vs_gpu_stage("code_pred UPLOAD_END");
    vs_gpu_stage("code_pred COMPUTE_BEGIN");
    if (ggml_backend_sched_graph_compute(impl_->state.sched, gf) != GGML_STATUS_SUCCESS) {
        error_msg_ = "Failed to compute code predictor graph";
        ggml_backend_sched_reset(impl_->state.sched);
        return false;
    }
    // graph_compute already synchronizes every scheduler backend (pinned GGML).
    vs_gpu_stage("code_pred COMPUTE_SYNC_END_READ_BEGIN");

    output.resize((cfg.n_codebooks - 1) * cfg.code_pred_vocab_size);

    for (int cb = 0; cb < cfg.n_codebooks - 1; ++cb) {
        char name[32];
        snprintf(name, sizeof(name), "logits_cb%d", cb + 1);
        struct ggml_tensor * cb_logits = ggml_graph_get_tensor(gf, name);
        if (cb_logits) {
            ggml_backend_tensor_get(cb_logits, output.data() + cb * cfg.code_pred_vocab_size,
                                    0, cfg.code_pred_vocab_size * sizeof(float));
        }
    }

    ggml_backend_sched_reset(impl_->state.sched);

    return true;
}

bool transformer_internal::ops::predict_codes_autoregressive_coreml(TTSTransformer & self,
                                                                    const float * hidden,
                                                                    int32_t codebook_0_token,
                                                                    std::vector<int32_t> & output,
                                                                    float temperature,
                                                                    int32_t top_k,
                                                                    float top_p,
                                                                    int64_t seed,
                                                                    int64_t * sampling_subseq,
                                                                    int32_t trace_frame) {
    auto & impl = self.impl_;
    auto & error_msg = self.error_msg_;
    if (!impl->use_coreml_code_predictor || !impl->coreml_code_predictor.is_loaded()) {
        error_msg = "CoreML code predictor is not loaded";
        return false;
    }

    const auto & cfg = impl->model.config;
    const int32_t n_steps = cfg.n_codebooks - 1;
    const auto & trace_cfg = transformer_internal::get_debug_trace_config();
    const bool trace_frame_enabled = transformer_internal::debug_trace_should_dump_frame(trace_cfg, trace_frame);

    output.resize(n_steps);
    std::vector<float> logits_data(cfg.code_pred_vocab_size);
    std::vector<float> seq_embd((size_t) 16 * cfg.hidden_size, 0.0f);
    int64_t local_subseq = sampling_subseq ? *sampling_subseq : 0;
    transformer_sampling_state sampling{resolve_sampling_seed(seed), local_subseq};

#ifdef QWEN3_TTS_TIMING
    using clk = std::chrono::high_resolution_clock;
    auto t0 = clk::now(), t1 = t0;
#endif

    auto sample_or_argmax = [&](float * logits_ptr, int32_t vocab_size) -> int32_t {
#ifdef QWEN3_TTS_TIMING
        auto t_sample_start = clk::now();
#endif
        const int32_t token = transformer_sample_top_k_p(logits_ptr, vocab_size,
                                                         temperature, top_k, top_p,
                                                         1.0f, nullptr, 0, sampling);
#ifdef QWEN3_TTS_TIMING
        auto t_sample_end = clk::now();
        if (impl->timing) {
            impl->timing->t_code_pred_sampling_ms +=
                std::chrono::duration<double, std::milli>(t_sample_end - t_sample_start).count();
        }
#endif
        return token;
    };

    memcpy(seq_embd.data(), hidden, (size_t) cfg.hidden_size * sizeof(float));
    if (!lookup_single_embedding_row(self, impl->model.codec_embd, codebook_0_token,
                                     seq_embd.data() + cfg.hidden_size)) {
        return false;
    }

    if (trace_frame_enabled) {
        char name[128];
        snprintf(name, sizeof(name), "frame%03d_codepred_input_hidden.f32.bin", trace_frame);
        transformer_internal::debug_trace_write_bin(trace_cfg, name, hidden, (size_t) cfg.hidden_size,
                                                    "f32", {(int64_t) cfg.hidden_size});
    }

#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (impl->timing) impl->timing->t_code_pred_init_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

    for (int32_t step = 0; step < n_steps; ++step) {
        if (step > 0) {
            float * dst = seq_embd.data() + (size_t) (step + 1) * cfg.hidden_size;
            if (!lookup_single_embedding_row(self, impl->model.code_pred_embd[step - 1], output[step - 1], dst)) {
                return false;
            }
        }

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        if (!impl->coreml_code_predictor.predict_step(step, seq_embd.data(), step + 2, cfg.hidden_size, logits_data)) {
            error_msg = "CoreML predictor step failed: " + impl->coreml_code_predictor.get_error();
            return false;
        }
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (impl->timing) impl->timing->t_code_pred_compute_ms += dt_ms;
        if (impl->timing) impl->timing->t_code_pred_coreml_ms += dt_ms;
#endif

        if ((int32_t) logits_data.size() != cfg.code_pred_vocab_size) {
            error_msg = "CoreML predictor returned unexpected logits size";
            return false;
        }

        if (trace_frame_enabled && step < trace_cfg.max_code_steps) {
            char logits_name[128];
            snprintf(logits_name, sizeof(logits_name),
                     "frame%03d_codepred_logits_step%02d.f32.bin", trace_frame, step);
            transformer_internal::debug_trace_write_bin(trace_cfg, logits_name, logits_data.data(),
                                                        (size_t) cfg.code_pred_vocab_size,
                                                        "f32", {(int64_t) cfg.code_pred_vocab_size});
        }

        output[step] = sample_or_argmax(logits_data.data(), cfg.code_pred_vocab_size);

#ifdef QWEN3_TTS_TIMING
        if (impl->timing) {
            if (step == 0) {
                impl->timing->t_code_pred_prefill_ms += dt_ms;
            } else {
                impl->timing->t_code_pred_steps_ms += dt_ms;
            }
        }
#endif
    }

    if (trace_frame_enabled) {
        char tokens_name[128];
        snprintf(tokens_name, sizeof(tokens_name),
                 "frame%03d_codepred_tokens_cb1_15.i32.bin", trace_frame);
        transformer_internal::debug_trace_write_bin(trace_cfg, tokens_name, output.data(), output.size(),
                                                    "i32", {(int64_t) output.size()});
    }

    if (sampling_subseq) {
        *sampling_subseq = sampling.subseq;
    }
    return true;
}

bool TTSTransformer::predict_codes_autoregressive(const float * hidden, int32_t codebook_0_token,
                                                  std::vector<int32_t> & output,
                                                  float temperature, int32_t top_k,
                                                  float top_p,
                                                  int64_t seed,
                                                  int64_t * sampling_subseq,
                                                  int32_t trace_frame) {
    if (!impl_->model.ctx) {
        error_msg_ = "Model not loaded";
        return false;
    }

    const auto & cfg = impl_->model.config;
    const auto & trace_cfg = transformer_internal::get_debug_trace_config();
    const bool trace_frame_enabled = transformer_internal::debug_trace_should_dump_frame(trace_cfg, trace_frame);

#ifdef QWEN3_TTS_TIMING
    using clk = std::chrono::high_resolution_clock;
    auto t0 = clk::now(), t1 = t0;
#endif

    if (hidden && impl_->use_coreml_code_predictor && impl_->coreml_code_predictor.is_loaded()) {
        if (transformer_internal::ops::predict_codes_autoregressive_coreml(*this, hidden, codebook_0_token, output, temperature, top_k, top_p, seed, sampling_subseq, trace_frame)) {
            return true;
        }
        if (impl_->skip_ggml_code_pred_layers) {
            return false;
        }
        fprintf(stderr, "  CoreML code predictor failed, falling back to GGML: %s\n", error_msg_.c_str());
        impl_->use_coreml_code_predictor = false;
    }

    if (impl_->state.code_pred_cache.n_ctx < 16) {
        if (!init_code_pred_kv_cache(16)) {
            return false;
        }
    }
    clear_code_pred_kv_cache();
    // CPU cache tensors share one dedicated buffer. Clear all slots, including masked ones.
    auto & pred_cache = impl_->state.code_pred_cache;
    if (ggml_backend_is_cpu(impl_->state.backend) && pred_cache.buffer &&
        ggml_backend_buffer_is_host(pred_cache.buffer)) {
        ggml_backend_buffer_clear(pred_cache.buffer, 0);
    } else {
        // Masked cache slots must also contain finite values: NaN * 0 is NaN.
        for (auto * cache : impl_->state.code_pred_cache.k_cache) {
            const size_t bytes = ggml_nbytes(cache);
            auto & zeros = predictor_scratch.zero_bytes;
            if (zeros.size() < bytes) zeros.resize(bytes, uint8_t{0});
            ggml_backend_tensor_set(cache, zeros.data(), 0, bytes);
        }
        for (auto * cache : impl_->state.code_pred_cache.v_cache) {
            const size_t bytes = ggml_nbytes(cache);
            auto & zeros = predictor_scratch.zero_bytes;
            if (zeros.size() < bytes) zeros.resize(bytes, uint8_t{0});
            ggml_backend_tensor_set(cache, zeros.data(), 0, bytes);
        }
    }
    if (hidden) {
        for (int i = 0; i < cfg.hidden_size; ++i) {
            if (!std::isfinite(hidden[i])) {
                error_msg_ = "A2.9.5: nonfinite code predictor input hidden at " + std::to_string(i);
                return false;
            }
        }
    }

    bool use_hidden_bridge = hidden == nullptr && impl_->state.hidden_bridge != nullptr;
    if (!use_hidden_bridge && hidden == nullptr) {
        error_msg_ = "Code predictor requires hidden input or a device hidden bridge";
        return false;
    }

    const bool predictor_probe = std::getenv("VOICESTUDIO_TALKER_LAYER_PROBE") && trace_frame >= 0 && trace_frame < 3;
    auto probe_values = [&](const char * label, int cb, const float * data, size_t count, int selected) {
        if (!predictor_probe || !data || !count) return;
        const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE");
        if (!path) return;
        if (FILE * f = std::fopen(path, "a")) {
            double sum = 0, sq = 0;
            float peak = 0;
            size_t bad = 0;
            for (size_t i = 0; i < count; ++i) {
                float x = data[i];
                if (!std::isfinite(x)) { ++bad; continue; }
                sum += x; sq += double(x)*x; peak = std::max(peak, std::abs(x));
            }
            auto best = std::max_element(data, data+count);
            std::fprintf(f, "PREDICTOR_PROBE %s frame=%d cb=%d cb0=%d count=%zu bad=%zu mean=%.9g rms=%.9g peak=%.9g argmax=%zu selected=%d\n",
                label, trace_frame, cb, codebook_0_token, count, bad, sum/count, std::sqrt(sq/count), peak, size_t(best-data), selected);
            std::fclose(f);
        }
    };
    // A deterministic synthetic input isolates predictor math from Talker differences.
    // Only the first frame of the explicit diagnostic is modified.
    std::vector<float> fixed_hidden;
    if (predictor_probe && trace_frame == 0) {
        fixed_hidden.resize(cfg.hidden_size);
        for (int i = 0; i < cfg.hidden_size; ++i)
            fixed_hidden[i] = float((i % 127) - 63) / 64.0f;
        hidden = fixed_hidden.data();
        use_hidden_bridge = false;
        codebook_0_token = 729;
        vs_gpu_stage("PREDICTOR_FIXED_INPUT frame=0 cb0=729");
    }
    probe_values("hidden", 0, hidden, cfg.hidden_size, codebook_0_token);
    output.resize(15);
    auto & logits_data = predictor_scratch.logits;
    logits_data.resize(cfg.code_pred_vocab_size);
    int64_t local_subseq = sampling_subseq ? *sampling_subseq : 0;
    transformer_sampling_state sampling{resolve_sampling_seed(seed), local_subseq};

    auto sample_or_argmax = [&](float * logits_ptr, int32_t vocab_size) -> int32_t {
#ifdef QWEN3_TTS_TIMING
        auto t_sample_start = clk::now();
#endif
        const int32_t token = transformer_sample_top_k_p(logits_ptr, vocab_size,
                                                         temperature, top_k, top_p,
                                                         1.0f, nullptr, 0, sampling);
#ifdef QWEN3_TTS_TIMING
        auto t_sample_end = clk::now();
        if (impl_->timing) {
            impl_->timing->t_code_pred_sampling_ms +=
                std::chrono::duration<double, std::milli>(t_sample_end - t_sample_start).count();
        }
#endif
        return token;
    };

    if (trace_frame_enabled && hidden) {
        char hidden_name[128];
        snprintf(hidden_name, sizeof(hidden_name),
                 "frame%03d_codepred_input_hidden.f32.bin", trace_frame);
        transformer_internal::debug_trace_write_bin(trace_cfg, hidden_name, hidden,
                                                    (size_t) cfg.hidden_size, "f32",
                                                    {(int64_t) cfg.hidden_size});

        std::vector<float> cb0_embd(cfg.hidden_size);
        if (!transformer_internal::ops::lookup_single_embedding_row(*this, impl_->model.codec_embd,
                                                                    codebook_0_token, cb0_embd.data())) {
            return false;
        }
        char embd_name[128];
        snprintf(embd_name, sizeof(embd_name),
                 "frame%03d_codepred_input_cb0_embd.f32.bin", trace_frame);
        transformer_internal::debug_trace_write_bin(trace_cfg, embd_name, cb0_embd.data(),
                                                    (size_t) cfg.hidden_size, "f32",
                                                    {(int64_t) cfg.hidden_size});
    }
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (impl_->timing) impl_->timing->t_code_pred_init_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

    {
#ifdef QWEN3_TTS_TIMING
        auto t_pf_start = clk::now();
#endif

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
    vs_gpu_stage("code_pred_prefill BUILD_BEGIN");
        struct ggml_cgraph * gf = transformer_internal::ops::build_code_pred_prefill_graph(*this, use_hidden_bridge);
    vs_gpu_stage("code_pred_prefill BUILD_END");
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (impl_->timing) impl_->timing->t_code_pred_graph_build_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
    vs_gpu_stage("code_pred_prefill ALLOC_BEGIN");
        if (impl_->state.backend_cpu) {
            auto * staging = ggml_graph_get_tensor(gf, "logits");
            if (!staging || staging->op != GGML_OP_DUP) {
                error_msg_ = "A2.13 predictor staging node missing";
                ggml_backend_sched_reset(impl_->state.sched);
                return false;
            }
            ggml_backend_sched_set_tensor_backend(impl_->state.sched, staging, impl_->state.backend_cpu);
        }
        if (!ggml_backend_sched_alloc_graph(impl_->state.sched, gf)) {
            error_msg_ = "Failed to allocate code predictor prefill graph";
            ggml_backend_sched_reset(impl_->state.sched);
            return false;
        }
        if (predictor_probe) {
            if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                if (FILE * f = std::fopen(path, "a")) {
                    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                        auto * node = ggml_graph_node(gf, i);
                        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_SOFT_MAX &&
                            node->op != GGML_OP_ADD && node->op != GGML_OP_SCALE) continue;
                        auto backend = ggml_backend_sched_get_tensor_backend(impl_->state.sched, node);
                        std::fprintf(f, "PREDICTOR_SCHEDULE frame=%d op=%s backend=%s shape=%lld,%lld,%lld,%lld\n",
                            trace_frame, ggml_op_name(node->op), backend ? ggml_backend_name(backend) : "unknown",
                            (long long)node->ne[0], (long long)node->ne[1], (long long)node->ne[2], (long long)node->ne[3]);
                    }
                    std::fclose(f);
                }
            }
        }
    vs_gpu_stage("code_pred_prefill ALLOC_END_UPLOAD_BEGIN");
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (impl_->timing) impl_->timing->t_code_pred_graph_alloc_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        struct ggml_tensor * inp_hidden = ggml_graph_get_tensor(gf, "inp_hidden");
        if (inp_hidden && hidden) {
            ggml_backend_tensor_set(inp_hidden, hidden, 0, cfg.hidden_size * sizeof(float));
        }

        struct ggml_tensor * inp_cb0_code = ggml_graph_get_tensor(gf, "inp_cb0_code");
        if (inp_cb0_code) {
            ggml_backend_tensor_set(inp_cb0_code, &codebook_0_token, 0, sizeof(int32_t));
        }

        struct ggml_tensor * inp_pos = ggml_graph_get_tensor(gf, "inp_pos");
        if (inp_pos) {
            int32_t positions[2] = {0, 1};
            ggml_backend_tensor_set(inp_pos, positions, 0, 2 * sizeof(int32_t));
            auto * rc = ggml_graph_get_tensor(gf, "pred_rope_cos");
            auto * rs = ggml_graph_get_tensor(gf, "pred_rope_sin");
            if (rc && rs) {
                const int half = rc->ne[0];
                predictor_rope_table.ensure(half, (double)cfg.code_pred_rope_theta);
                ggml_backend_tensor_set(rc, predictor_rope_table.c.data() + (0) * half, 0, 2 * half * sizeof(float));
                ggml_backend_tensor_set(rs, predictor_rope_table.sn.data() + (0) * half, 0, 2 * half * sizeof(float));
            }
        }

        struct ggml_tensor * inp_mrope_pos = ggml_graph_get_tensor(gf, "inp_mrope_pos");
        if (inp_mrope_pos && impl_->model.config.use_mrope) {
            int32_t positions[8] = {0, 1, 0, 1, 0, 1, 0, 0};
            ggml_backend_tensor_set(inp_mrope_pos, positions, 0, 8 * sizeof(int32_t));
        }

        struct ggml_tensor * inp_mask = ggml_graph_get_tensor(gf, "inp_mask");
        if (inp_mask) {
            if (!ensure_code_pred_static_masks(impl_->state)) {
                error_msg_ = "Failed to initialize code predictor masks";
                ggml_backend_sched_reset(impl_->state.sched);
                return false;
            }
            predictor_scratch.ensure_masks(impl_->state.code_pred_cache.n_ctx,
                impl_->state.code_pred_prefill_mask,impl_->state.code_pred_step_masks);
            const auto & mask32 = predictor_scratch.prefill_mask32;
            ggml_backend_tensor_set(inp_mask, mask32.data(), 0, mask32.size() * sizeof(float));
        }
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (impl_->timing) {
            const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            impl_->timing->t_code_pred_data_ms += dt_ms;
            impl_->timing->t_code_pred_input_upload_ms += dt_ms;
        }
#endif

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
    vs_gpu_stage("code_pred_prefill UPLOAD_END");
    vs_gpu_stage("code_pred_prefill COMPUTE_BEGIN");
        if (ggml_backend_sched_graph_compute(impl_->state.sched, gf) != GGML_STATUS_SUCCESS) {
            error_msg_ = "Failed to compute code predictor prefill graph";
            ggml_backend_sched_reset(impl_->state.sched);
            return false;
        }
        // graph_compute already synchronizes every scheduler backend (pinned GGML).
    vs_gpu_stage("code_pred_prefill COMPUTE_SYNC_END_READ_BEGIN");
        if (predictor_probe) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                auto * node = ggml_graph_node(gf, i);
                const char * name = ggml_get_name(node);
                if (!name || std::strncmp(name, "pred_", 5) != 0 ||
                    node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)) continue;
                std::vector<float> values(ggml_nelements(node));
                ggml_backend_tensor_get(node, values.data(), 0, values.size() * sizeof(float));
                probe_values(name, 1, values.data(), values.size(), -1);
            }
        }

#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (impl_->timing) impl_->timing->t_code_pred_compute_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

        struct ggml_tensor * logits = ggml_graph_get_tensor(gf, "logits");
        if (!logits) {
            error_msg_ = "Failed to find logits tensor in prefill";
            ggml_backend_sched_reset(impl_->state.sched);
            return false;
        }

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        if (impl_->state.backend_cpu && (!logits->buffer || !ggml_backend_buffer_is_host(logits->buffer))) {
            error_msg_ = "A2.13 predictor logits staging is not host accessible";
            ggml_backend_sched_reset(impl_->state.sched);
            return false;
        }
        if (logits->type != GGML_TYPE_F32 || ggml_nbytes(logits) < logits_data.size() * sizeof(float)) {
            error_msg_ = "A2.9.5: unexpected code predictor logits tensor type or size";
            ggml_backend_sched_reset(impl_->state.sched);
            return false;
        }
        ggml_backend_tensor_get(logits, logits_data.data(), 0,
                                cfg.code_pred_vocab_size * sizeof(float));
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (impl_->timing) {
            const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            impl_->timing->t_code_pred_data_ms += dt_ms;
            impl_->timing->t_code_pred_logits_read_ms += dt_ms;
        }
#endif

        if (trace_frame_enabled && 0 < trace_cfg.max_code_steps) {
            char logits_name[128];
            snprintf(logits_name, sizeof(logits_name),
                     "frame%03d_codepred_logits_step00.f32.bin", trace_frame);
            transformer_internal::debug_trace_write_bin(trace_cfg, logits_name, logits_data.data(),
                                                        (size_t) cfg.code_pred_vocab_size, "f32",
                                                        {(int64_t) cfg.code_pred_vocab_size});
        }

        for (float value : logits_data) {
            if (!std::isfinite(value)) {
                error_msg_ = "A2.9.4: nonfinite code predictor logits at codebook " + std::to_string(0+1);
                ggml_backend_sched_reset(impl_->state.sched);
                return false;
            }
        }
        predictor_numeric_audit.record(logits_data);
        probe_values("raw_logits", 0+1, logits_data.data(), logits_data.size(), -1);
        output[0] = sample_or_argmax(logits_data.data(), cfg.code_pred_vocab_size);
        predictor_numeric_audit.token(output[0]);
        if (predictor_probe) {
            if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                if (FILE * f = std::fopen(path, "a")) {
                    std::fprintf(f, "PREDICTOR_TOKEN frame=%d cb=%d token=%d\n", trace_frame, 0+1, output[0]);
                    std::fclose(f);
                }
            }
        }

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        ggml_backend_sched_reset(impl_->state.sched);
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (impl_->timing) {
            const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            impl_->timing->t_code_pred_data_ms += dt_ms;
            impl_->timing->t_code_pred_sched_reset_ms += dt_ms;
        }
        if (impl_->timing) impl_->timing->t_code_pred_prefill_ms += std::chrono::duration<double, std::milli>(t1 - t_pf_start).count();
#endif
    }

#ifdef QWEN3_TTS_TIMING
    auto t_steps_start = clk::now();
#endif
    if (!ensure_code_pred_static_masks(impl_->state)) {
        error_msg_ = "Failed to initialize code predictor masks";
        return false;
    }

    for (int step = 1; step < 15; ++step) {
        int32_t n_past = step + 1;

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
    vs_gpu_stage("code_pred_step BUILD_BEGIN");
        struct ggml_cgraph * gf = transformer_internal::ops::build_code_pred_step_graph(*this, n_past, step);
    vs_gpu_stage("code_pred_step BUILD_END");
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (impl_->timing) impl_->timing->t_code_pred_graph_build_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
    vs_gpu_stage("code_pred_step ALLOC_BEGIN");
        if (impl_->state.backend_cpu) {
            auto * staging = ggml_graph_get_tensor(gf, "logits");
            if (!staging || staging->op != GGML_OP_DUP) {
                error_msg_ = "A2.13 predictor staging node missing";
                ggml_backend_sched_reset(impl_->state.sched);
                return false;
            }
            ggml_backend_sched_set_tensor_backend(impl_->state.sched, staging, impl_->state.backend_cpu);
        }
        if (!ggml_backend_sched_alloc_graph(impl_->state.sched, gf)) {
            error_msg_ = "Failed to allocate code predictor step graph";
            ggml_backend_sched_reset(impl_->state.sched);
            return false;
        }
    vs_gpu_stage("code_pred_step ALLOC_END_UPLOAD_BEGIN");
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (impl_->timing) impl_->timing->t_code_pred_graph_alloc_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        struct ggml_tensor * inp_hidden = ggml_graph_get_tensor(gf, "inp_hidden");
        if (inp_hidden && hidden) {
            ggml_backend_tensor_set(inp_hidden, hidden, 0, cfg.hidden_size * sizeof(float));
        }

        struct ggml_tensor * inp_code = ggml_graph_get_tensor(gf, "inp_code");
        if (inp_code) {
            int32_t prev_code = output[step - 1];
            ggml_backend_tensor_set(inp_code, &prev_code, 0, sizeof(int32_t));
        }

        struct ggml_tensor * inp_pos = ggml_graph_get_tensor(gf, "inp_pos");
        if (inp_pos) {
            int32_t pos = n_past;
            ggml_backend_tensor_set(inp_pos, &pos, 0, sizeof(int32_t));
            auto * rc = ggml_graph_get_tensor(gf, "pred_rope_cos");
            auto * rs = ggml_graph_get_tensor(gf, "pred_rope_sin");
            if (rc && rs) {
                const int half = rc->ne[0];
                predictor_rope_table.ensure(half, (double)cfg.code_pred_rope_theta);
                ggml_backend_tensor_set(rc, predictor_rope_table.c.data() + (n_past) * half, 0, 1 * half * sizeof(float));
                ggml_backend_tensor_set(rs, predictor_rope_table.sn.data() + (n_past) * half, 0, 1 * half * sizeof(float));
            }
        }

        struct ggml_tensor * inp_mrope_pos = ggml_graph_get_tensor(gf, "inp_mrope_pos");
        if (inp_mrope_pos && impl_->model.config.use_mrope) {
            int32_t positions[4] = {n_past, n_past, n_past, 0};
            ggml_backend_tensor_set(inp_mrope_pos, positions, 0, 4 * sizeof(int32_t));
        }

        struct ggml_tensor * inp_mask = ggml_graph_get_tensor(gf, "inp_mask");
        if (inp_mask) {
            const size_t n_ctx = (size_t) impl_->state.code_pred_cache.n_ctx;
            predictor_scratch.ensure_masks(impl_->state.code_pred_cache.n_ctx,
                impl_->state.code_pred_prefill_mask,impl_->state.code_pred_step_masks);
            ggml_backend_tensor_set(inp_mask, predictor_scratch.step_masks32.data() + (size_t)step*n_ctx,
                0, n_ctx*sizeof(float));
        }
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (impl_->timing) {
            const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            impl_->timing->t_code_pred_data_ms += dt_ms;
            impl_->timing->t_code_pred_input_upload_ms += dt_ms;
        }
#endif

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
    vs_gpu_stage("code_pred_step UPLOAD_END");
    vs_gpu_stage("code_pred_step COMPUTE_BEGIN");
        if (ggml_backend_sched_graph_compute(impl_->state.sched, gf) != GGML_STATUS_SUCCESS) {
            error_msg_ = "Failed to compute code predictor step graph";
            ggml_backend_sched_reset(impl_->state.sched);
            return false;
        }
        // graph_compute already synchronizes every scheduler backend (pinned GGML).
    vs_gpu_stage("code_pred_step COMPUTE_SYNC_END_READ_BEGIN");
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (impl_->timing) impl_->timing->t_code_pred_compute_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

        struct ggml_tensor * logits = ggml_graph_get_tensor(gf, "logits");
        if (!logits) {
            error_msg_ = "Failed to find logits tensor";
            ggml_backend_sched_reset(impl_->state.sched);
            return false;
        }

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        if (impl_->state.backend_cpu && (!logits->buffer || !ggml_backend_buffer_is_host(logits->buffer))) {
            error_msg_ = "A2.13 predictor logits staging is not host accessible";
            ggml_backend_sched_reset(impl_->state.sched);
            return false;
        }
        if (logits->type != GGML_TYPE_F32 || ggml_nbytes(logits) < logits_data.size() * sizeof(float)) {
            error_msg_ = "A2.9.5: unexpected code predictor logits tensor type or size";
            ggml_backend_sched_reset(impl_->state.sched);
            return false;
        }
        ggml_backend_tensor_get(logits, logits_data.data(), 0,
                                cfg.code_pred_vocab_size * sizeof(float));
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (impl_->timing) {
            const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            impl_->timing->t_code_pred_data_ms += dt_ms;
            impl_->timing->t_code_pred_logits_read_ms += dt_ms;
        }
#endif

        if (trace_frame_enabled && step < trace_cfg.max_code_steps) {
            char logits_name[128];
            snprintf(logits_name, sizeof(logits_name),
                     "frame%03d_codepred_logits_step%02d.f32.bin", trace_frame, step);
            transformer_internal::debug_trace_write_bin(trace_cfg, logits_name, logits_data.data(),
                                                        (size_t) cfg.code_pred_vocab_size, "f32",
                                                        {(int64_t) cfg.code_pred_vocab_size});
        }

        for (float value : logits_data) {
            if (!std::isfinite(value)) {
                error_msg_ = "A2.9.4: nonfinite code predictor logits at codebook " + std::to_string(step+1);
                ggml_backend_sched_reset(impl_->state.sched);
                return false;
            }
        }
        predictor_numeric_audit.record(logits_data);
        probe_values("raw_logits", step+1, logits_data.data(), logits_data.size(), -1);
        output[step] = sample_or_argmax(logits_data.data(), cfg.code_pred_vocab_size);
        predictor_numeric_audit.token(output[step]);
        if (predictor_probe) {
            if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                if (FILE * f = std::fopen(path, "a")) {
                    std::fprintf(f, "PREDICTOR_TOKEN frame=%d cb=%d token=%d\n", trace_frame, step+1, output[step]);
                    std::fclose(f);
                }
            }
        }

#ifdef QWEN3_TTS_TIMING
        t0 = clk::now();
#endif
        ggml_backend_sched_reset(impl_->state.sched);
#ifdef QWEN3_TTS_TIMING
        t1 = clk::now();
        if (impl_->timing) {
            const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            impl_->timing->t_code_pred_data_ms += dt_ms;
            impl_->timing->t_code_pred_sched_reset_ms += dt_ms;
        }
#endif
    }
#ifdef QWEN3_TTS_TIMING
    if (impl_->timing) impl_->timing->t_code_pred_steps_ms += std::chrono::duration<double, std::milli>(clk::now() - t_steps_start).count();
#endif

    if (trace_frame_enabled) {
        char tokens_name[128];
        snprintf(tokens_name, sizeof(tokens_name),
                 "frame%03d_codepred_tokens_cb1_15.i32.bin", trace_frame);
        transformer_internal::debug_trace_write_bin(trace_cfg, tokens_name, output.data(), output.size(),
                                                    "i32", {(int64_t) output.size()});
    }

    if (sampling_subseq) {
        *sampling_subseq = sampling.subseq;
    }
    return true;
}

} // namespace qwen3_tts
