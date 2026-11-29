#include <cstring>
#include "tts_transformer.h"
#include "transformer/transformer_state_internal.h"
#include "transformer/transformer_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include <cstdlib>
#include <unistd.h>
namespace {
void vs_gpu_stage(const char * stage) {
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

namespace {
void vs_talker_schedule(ggml_cgraph * graph, ggml_backend_sched_t sched, ggml_backend_t primary) {
    const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE");
    if (!path) return;
    FILE * f = std::fopen(path, "a");
    if (!f) return;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * t = ggml_graph_node(graph, i);
        auto assigned = ggml_backend_sched_get_tensor_backend(sched, t);
        std::fprintf(f, "TALKER_NODE %d %s op=%s backend=%s primary_support=%d shape=%lld,%lld,%lld,%lld\n",
            i, t->name, ggml_op_name(t->op), assigned ? ggml_backend_name(assigned) : "UNASSIGNED",
            (int)ggml_backend_supports_op(primary,t),
            (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
    }
    std::fflush(f); fsync(fileno(f)); std::fclose(f);
}
}
namespace qwen3_tts {

bool TTSTransformer::forward_prefill(const float * prefill_embd, int32_t n_tokens,
                                     int32_t n_past, std::vector<float> & output,
                                     std::vector<float> * logits_out) {
    if (!impl_->model.ctx) {
        error_msg_ = "Model not loaded";
        return false;
    }
    if (!prefill_embd) {
        error_msg_ = "prefill_embd is null";
        return false;
    }
    if (n_tokens <= 0) {
        error_msg_ = "n_tokens must be > 0";
        return false;
    }

    if (impl_->state.cache.n_ctx == 0) {
        const int32_t min_ctx = std::max<int32_t>(256, n_past + n_tokens + 16);
        if (!init_kv_cache(min_ctx)) {
            return false;
        }
    }

    if (n_past + n_tokens > impl_->state.cache.n_ctx) {
        error_msg_ = "Context length exceeded";
        return false;
    }

#ifdef QWEN3_TTS_TIMING
    using clk = std::chrono::high_resolution_clock;
    auto t0 = clk::now(), t1 = t0;
#endif

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    // Bound the Vulkan prefill query batch while preserving absolute positions and KV history.
    const bool device_prefill = impl_->state.backend &&
        ggml_backend_get_device(impl_->state.backend) &&
        ggml_backend_dev_type(ggml_backend_get_device(impl_->state.backend)) != GGML_BACKEND_DEVICE_TYPE_CPU;
    constexpr int32_t prefill_batch = 16;
    if ((device_prefill || std::getenv("VOICESTUDIO_TALKER_LAYER_PROBE")) && n_tokens > prefill_batch) {
        vs_gpu_stage("prefill_forward CHUNKED_BEGIN");
        const int32_t width = impl_->model.config.hidden_size;
        std::vector<float> combined;
        combined.reserve((size_t)n_tokens * width);
        for (int32_t offset = 0; offset < n_tokens; offset += prefill_batch) {
            const int32_t count = std::min(prefill_batch, n_tokens - offset);
            std::vector<float> chunk;
            vs_gpu_stage("prefill_forward CHUNK_BEGIN");
            if (!forward_prefill(prefill_embd + (size_t)offset * width, count,
                                 n_past + offset, chunk,
                                 offset + count == n_tokens ? logits_out : nullptr)) {
                return false;
            }
            combined.insert(combined.end(), chunk.begin(), chunk.end());
            vs_gpu_stage("prefill_forward CHUNK_END");
        }
        output.swap(combined);
        vs_gpu_stage("prefill_forward CHUNKED_END");
        return true;
    }
    vs_gpu_stage("prefill_forward BUILD_BEGIN");
    struct ggml_cgraph * gf = transformer_internal::ops::build_prefill_forward_graph(*this, n_tokens, n_past);
    vs_gpu_stage("prefill_forward BUILD_END");
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (impl_->timing) impl_->timing->t_prefill_graph_build_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    if (impl_->state.backend_cpu) {
        for (const char * name : {"hidden_states", "logits"}) {
            auto * tensor = ggml_graph_get_tensor(gf, name);
            if (!tensor || tensor->op != GGML_OP_DUP) {
                error_msg_ = "Missing Talker host staging node";
                return false;
            }
            ggml_backend_sched_set_tensor_backend(impl_->state.sched, tensor, impl_->state.backend_cpu);
        }
        vs_gpu_stage("prefill_forward HOST_OUTPUT_ASSIGNED");
    }
    if (impl_->state.backend_cpu && std::getenv("VOICESTUDIO_TALKER_LAYER_PROBE")) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            auto * t = ggml_graph_node(gf, i);
            if (std::strncmp(t->name, "probe_layer_", 12) == 0)
                ggml_backend_sched_set_tensor_backend(impl_->state.sched, t, impl_->state.backend_cpu);
        }
    }
    vs_gpu_stage("prefill_forward ALLOC_BEGIN");
    if (!ggml_backend_sched_alloc_graph(impl_->state.sched, gf)) {
        error_msg_ = "Failed to allocate graph";
        return false;
    }
    if (impl_->state.backend_cpu) {
        for (const char * name : {"hidden_states", "logits"}) {
            auto * tensor = ggml_graph_get_tensor(gf, name);
            if (!tensor || !tensor->buffer || !ggml_backend_buffer_is_host(tensor->buffer)) {
                error_msg_ = "Talker output is not host resident";
                ggml_backend_sched_reset(impl_->state.sched);
                return false;
            }
        }
        vs_gpu_stage("prefill_forward HOST_OUTPUT_VALID");
    }
    if (impl_->state.backend_cpu) vs_talker_schedule(gf, impl_->state.sched, impl_->state.backend);
    vs_gpu_stage("prefill_forward ALLOC_END_UPLOAD_BEGIN");
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (impl_->timing) impl_->timing->t_prefill_graph_alloc_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    struct ggml_tensor * inp_prefill = ggml_graph_get_tensor(gf, "inp_prefill_embd");
    if (inp_prefill) {
        ggml_backend_tensor_set(inp_prefill, prefill_embd, 0,
                                (size_t) n_tokens * impl_->model.config.hidden_size * sizeof(float));
    }

    struct ggml_tensor * inp_pos = ggml_graph_get_tensor(gf, "inp_pos");
    if (inp_pos) {
        std::vector<int32_t> positions(n_tokens);
        for (int i = 0; i < n_tokens; ++i) {
            positions[i] = n_past + i;
        }
        size_t write_size = positions.size() * sizeof(int32_t);
        if (write_size > ggml_nbytes(inp_pos)) {
            fprintf(stderr, "  ERROR: inp_pos write out of bounds! nbytes=%zu, write=%zu\n", ggml_nbytes(inp_pos), write_size);
        }
        ggml_backend_tensor_set(inp_pos, positions.data(), 0, write_size);
    }

    struct ggml_tensor * inp_mrope_pos = ggml_graph_get_tensor(gf, "inp_mrope_pos");
    if (inp_mrope_pos && impl_->model.config.use_mrope) {
        std::vector<int32_t> positions(n_tokens * 4);
        for (int i = 0; i < n_tokens; ++i) {
            int32_t p = n_past + i;
            positions[i + n_tokens * 0] = p;
            positions[i + n_tokens * 1] = p;
            positions[i + n_tokens * 2] = p;
            positions[i + n_tokens * 3] = 0;
        }
        size_t write_size = positions.size() * sizeof(int32_t);
        if (write_size > ggml_nbytes(inp_mrope_pos)) {
            fprintf(stderr, "  ERROR: inp_mrope_pos write out of bounds! nbytes=%zu, write=%zu\n", ggml_nbytes(inp_mrope_pos), write_size);
        }
        ggml_backend_tensor_set(inp_mrope_pos, positions.data(), 0, write_size);
        if (std::getenv("VOICESTUDIO_TALKER_LAYER_PROBE")) {
            ggml_backend_synchronize(impl_->state.backend);
            std::vector<int32_t> actual(positions.size());
            ggml_backend_tensor_get(inp_mrope_pos, actual.data(), 0, write_size);
            if (actual != positions) {
                error_msg_ = "MROPE position upload mismatch";
                ggml_backend_sched_reset(impl_->state.sched);
                return false;
            }
            if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                if (FILE * f = std::fopen(path, "a")) {
                    std::fprintf(f, "MROPE_INPUT_VERIFIED pos=%d tokens=%d axes=4\n", n_past, n_tokens);
                    std::fclose(f);
                }
            }
        }
    }

    struct ggml_tensor * inp_mask = ggml_graph_get_tensor(gf, "inp_mask");
    if (inp_mask) {
        const int32_t n_kv_pad = (int32_t) inp_mask->ne[0];
        const size_t mask_size = (size_t) n_tokens * (size_t) n_kv_pad;
        auto & mask = impl_->state.talker_mask;
        if (mask.size() != mask_size) {
            mask.resize(mask_size);
        }
        const ggml_fp16_t zero_fp16 = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t neg_inf_fp16 = ggml_fp32_to_fp16(-INFINITY);
        for (size_t i = 0; i < mask.size(); ++i) {
            mask[i] = neg_inf_fp16;
        }
        for (int32_t q = 0; q < n_tokens; ++q) {
            const int32_t q_pos = n_past + q;
            const int32_t last_k = std::min<int32_t>(q_pos, n_kv_pad - 1);
            ggml_fp16_t * row = mask.data() + (size_t) q * (size_t) n_kv_pad;
            for (int32_t k = 0; k <= last_k; ++k) {
                row[k] = zero_fp16;
            }
        }
        ggml_backend_tensor_set(inp_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
        if (std::getenv("VOICESTUDIO_TALKER_LAYER_PROBE")) {
            ggml_backend_synchronize(impl_->state.backend);
            std::vector<ggml_fp16_t> actual(mask.size());
            ggml_backend_tensor_get(inp_mask, actual.data(), 0, actual.size()*sizeof(ggml_fp16_t));
            size_t mismatch = 0;
            for (size_t i = 0; i < mask.size(); ++i) if (actual[i] != mask[i]) ++mismatch;
            if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                if (FILE * f = std::fopen(path, "a")) {
                    std::fprintf(f, "ATTENTION_MASK_COMPARE pos=%d tokens=%d keys=%d count=%zu mismatch=%zu\n",
                        n_past, n_tokens, n_kv_pad, mask.size(), mismatch);
                    std::fclose(f);
                }
            }
            if (mismatch) {
                error_msg_ = "Attention mask upload mismatch";
                ggml_backend_sched_reset(impl_->state.sched);
                return false;
            }
        }
    }
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (impl_->timing) impl_->timing->t_prefill_data_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    vs_gpu_stage("prefill_forward UPLOAD_END");
    vs_gpu_stage("prefill_forward COMPUTE_BEGIN");
    if (ggml_backend_sched_graph_compute(impl_->state.sched, gf) != GGML_STATUS_SUCCESS) {
        error_msg_ = "Failed to compute graph";
        ggml_backend_sched_reset(impl_->state.sched);
        return false;
    }
    ggml_backend_sched_synchronize(impl_->state.sched);
    vs_gpu_stage("prefill_forward COMPUTE_SYNC_END_READ_BEGIN");
    if (std::getenv("VOICESTUDIO_TALKER_LAYER_PROBE")) {
        if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
            if (FILE * f = std::fopen(path, "a")) {
                for (size_t il = 0; il < impl_->state.cache.k_cache.size(); ++il) {
                    for (int kind = 0; kind < 2; ++kind) {
                        auto * t = kind ? impl_->state.cache.v_cache[il] : impl_->state.cache.k_cache[il];
                        if (!t || !t->buffer || !ggml_is_contiguous(t) ||
                            (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16)) continue;
                        const size_t row = t->nb[2];
                        const size_t offset = size_t(n_past)*row;
                        const size_t bytes = size_t(n_tokens)*row;
                        if (offset > ggml_nbytes(t) || bytes > ggml_nbytes(t)-offset) continue;
                        std::vector<unsigned char> raw(bytes);
                        ggml_backend_tensor_get(t, raw.data(), offset, bytes);
                        char name[64];
                        std::snprintf(name, sizeof(name), "probe_layer_%03zu_%s", il, kind ? "v_write" : "k_post_rope");
                        auto * src = ggml_graph_get_tensor(gf, name);
                        const size_t count = bytes / ggml_type_size(t->type);
                        if (!src || !src->buffer || src->type != GGML_TYPE_F32 ||
                            !ggml_is_contiguous(src) || size_t(ggml_nelements(src)) != count) continue;
                        std::vector<float> expected(count);
                        ggml_backend_tensor_get(src, expected.data(), 0, count*sizeof(float));
                        double sq = 0, peak = 0;
                        size_t bad = 0;
                        for (size_t i = 0; i < count; ++i) {
                            float x;
                            if (t->type == GGML_TYPE_F32) std::memcpy(&x, raw.data()+i*4, 4);
                            else { ggml_fp16_t h; std::memcpy(&h, raw.data()+i*2, 2); x = ggml_fp16_to_fp32(h); }
                            float y = expected[i];
                            if (t->type == GGML_TYPE_F16) y = ggml_fp16_to_fp32(ggml_fp32_to_fp16(y));
                            if (!std::isfinite(x) || !std::isfinite(y)) { ++bad; continue; }
                            double d = double(x)-y;
                            sq += d*d; peak = std::max(peak, std::abs(d));
                        }
                        std::fprintf(f, "KV_WRITE_COMPARE layer=%zu kind=%c pos=%d tokens=%d count=%zu bad=%zu rmse=%.9g max_abs=%.9g\n",
                            il, kind ? 'V' : 'K', n_past, n_tokens, count, bad, std::sqrt(sq/count), peak);
                    }
                }
                std::fclose(f);
            }
        }
    }
    if (std::getenv("VOICESTUDIO_TALKER_LAYER_PROBE")) {
        if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
            if (FILE * f = std::fopen(path, "a")) {
                for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                    auto * t = ggml_graph_node(gf, i);
                    if (std::strncmp(t->name, "probe_layer_", 12) != 0) continue;
                    if (!t->buffer || !ggml_backend_buffer_is_host(t->buffer) ||
                        t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
                        std::fprintf(f, "LAYER_PROBE_UNAVAILABLE %s pos=%d\n", t->name, n_past);
                        continue;
                    }
                    std::vector<float> v(ggml_nelements(t));
                    ggml_backend_tensor_get(t, v.data(), 0, v.size()*sizeof(float));
                    double sum = 0, sq = 0;
                    float peak = 0;
                    size_t bad = 0;
                    for (float x : v) {
                        if (!std::isfinite(x)) { ++bad; continue; }
                        sum += x; sq += double(x)*x; peak = std::max(peak, std::abs(x));
                    }
                    std::fprintf(f, "LAYER_PROBE %s pos=%d tokens=%d count=%zu bad=%zu mean=%.9g rms=%.9g peak=%.9g\n",
                        t->name, n_past, n_tokens, v.size(), bad, sum/v.size(), std::sqrt(sq/v.size()), peak);
                }
                std::fclose(f);
            }
        }
    }
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (impl_->timing) impl_->timing->t_prefill_compute_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

    struct ggml_tensor * hidden = ggml_graph_get_tensor(gf, "hidden_states");
    if (!hidden) {
        error_msg_ = "Failed to find hidden_states tensor";
        ggml_backend_sched_reset(impl_->state.sched);
        return false;
    }

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    output.resize(n_tokens * impl_->model.config.hidden_size);
    vs_gpu_stage("prefill_forward HIDDEN_READ_BEGIN");
    ggml_backend_tensor_get(hidden, output.data(), 0, output.size() * sizeof(float));
    vs_gpu_stage("prefill_forward HIDDEN_READ_END");

    last_hidden_.resize(impl_->model.config.hidden_size);
    std::copy(output.end() - impl_->model.config.hidden_size, output.end(), last_hidden_.begin());

    if (logits_out) {
        struct ggml_tensor * logits = ggml_graph_get_tensor(gf, "logits");
        if (!logits) {
            error_msg_ = "Failed to find logits tensor";
            ggml_backend_sched_reset(impl_->state.sched);
            return false;
        }

        logits_out->resize(impl_->model.config.codec_vocab_size);
        ggml_backend_tensor_get(logits, logits_out->data(),
                                (n_tokens - 1) * impl_->model.config.codec_vocab_size * sizeof(float),
                                impl_->model.config.codec_vocab_size * sizeof(float));
    }

    auto finite = [](const std::vector<float> & v) {
        return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
    };
    if (!finite(output) || (logits_out && !finite(*logits_out))) {
        error_msg_ = "Talker prefill nonfinite output at position " + std::to_string(n_past);
        ggml_backend_sched_reset(impl_->state.sched);
        return false;
    }
    // Record bounded numerical fingerprints of each prefill chunk.
    if (device_prefill) {
        const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE");
        if (path) {
            FILE * f = std::fopen(path, "a");
            if (f) {
                auto stats = [&](const char * name, const std::vector<float> & v) {
                    if (v.empty()) return;
                    double sum = 0, sq = 0;
                    float peak = 0;
                    for (float x : v) { sum += x; sq += double(x)*x; peak = std::max(peak, std::abs(x)); }
                    auto top = std::max_element(v.begin(), v.end());
                    std::fprintf(f, "PREFILL_NUMERIC %s pos=%d tokens=%d count=%zu mean=%.9g rms=%.9g peak=%.9g argmax=%zu max=%.9g\n",
                        name, n_past, n_tokens, v.size(), sum/v.size(), std::sqrt(sq/v.size()), peak,
                        size_t(top-v.begin()), *top);
                };
                stats("hidden", last_hidden_);
                if (logits_out) stats("logits", *logits_out);
                std::fflush(f); fsync(fileno(f)); std::fclose(f);
            }
        }
    }
    impl_->state.cache.n_used = n_past + n_tokens;

    ggml_backend_sched_reset(impl_->state.sched);
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (impl_->timing) impl_->timing->t_prefill_data_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

    return true;
}

bool TTSTransformer::forward_text(const int32_t * text_tokens, int32_t n_tokens,
                                  const float * speaker_embd, int32_t n_past,
                                  std::vector<float> & output) {
    if (!text_tokens) {
        error_msg_ = "text_tokens is null";
        return false;
    }
    if (n_tokens <= 0) {
        error_msg_ = "n_tokens must be > 0";
        return false;
    }

    std::vector<float> projected;
    if (!transformer_internal::ops::project_text_tokens(*this, text_tokens, n_tokens, projected)) {
        return false;
    }

    if (speaker_embd) {
        const int32_t hidden_size = impl_->model.config.hidden_size;
        for (int32_t t = 0; t < n_tokens; ++t) {
            float * row = projected.data() + (size_t) t * hidden_size;
            for (int32_t h = 0; h < hidden_size; ++h) {
                row[h] += speaker_embd[h];
            }
        }
    }

    return forward_prefill(projected.data(), n_tokens, n_past, output, nullptr);
}

bool TTSTransformer::forward_step_internal(const float * step_embd,
                                           const int32_t * frame_codes,
                                           const float * overlay_embd,
                                           int32_t n_past,
                                           std::vector<float> & output,
                                           std::vector<float> * hidden_out,
                                           bool read_hidden) {
    if (!impl_->model.ctx) {
        error_msg_ = "Model not loaded";
        return false;
    }
    const bool use_frame_codes = frame_codes != nullptr && overlay_embd != nullptr;
    if (!step_embd && !use_frame_codes) {
        error_msg_ = "step_embd is null";
        return false;
    }

    if (impl_->state.cache.n_ctx == 0) {
        const int32_t min_ctx = std::max<int32_t>(256, n_past + 1 + 16);
        if (!init_kv_cache(min_ctx)) {
            return false;
        }
    }

    if (n_past + 1 > impl_->state.cache.n_ctx) {
        error_msg_ = "Context length exceeded";
        return false;
    }

#ifdef QWEN3_TTS_TIMING
    using clk = std::chrono::high_resolution_clock;
    auto t0 = clk::now(), t1 = t0;
#endif

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    vs_gpu_stage("step BUILD_BEGIN");
    struct ggml_cgraph * gf = transformer_internal::ops::build_step_graph(*this, n_past, use_frame_codes);
    vs_gpu_stage("step BUILD_END");
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (impl_->timing) impl_->timing->t_talker_graph_build_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    if (impl_->state.backend_cpu) {
        for (const char * name : {"hidden_states", "logits"}) {
            auto * tensor = ggml_graph_get_tensor(gf, name);
            if (!tensor || tensor->op != GGML_OP_DUP) {
                error_msg_ = "Missing Talker host staging node";
                return false;
            }
            ggml_backend_sched_set_tensor_backend(impl_->state.sched, tensor, impl_->state.backend_cpu);
        }
        vs_gpu_stage("step HOST_OUTPUT_ASSIGNED");
    }
    vs_gpu_stage("step ALLOC_BEGIN");
    if (!ggml_backend_sched_alloc_graph(impl_->state.sched, gf)) {
        error_msg_ = "Failed to allocate graph";
        return false;
    }
    if (impl_->state.backend_cpu) {
        for (const char * name : {"hidden_states", "logits"}) {
            auto * tensor = ggml_graph_get_tensor(gf, name);
            if (!tensor || !tensor->buffer || !ggml_backend_buffer_is_host(tensor->buffer)) {
                error_msg_ = "Talker output is not host resident";
                ggml_backend_sched_reset(impl_->state.sched);
                return false;
            }
        }
        vs_gpu_stage("step HOST_OUTPUT_VALID");
    }
    vs_gpu_stage("step ALLOC_END_UPLOAD_BEGIN");
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (impl_->timing) impl_->timing->t_talker_graph_alloc_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    if (use_frame_codes) {
        struct ggml_tensor * inp_frame_codes = ggml_graph_get_tensor(gf, "inp_frame_codes");
        if (inp_frame_codes) {
            ggml_backend_tensor_set(inp_frame_codes, frame_codes, 0,
                                    impl_->model.config.n_codebooks * sizeof(int32_t));
        }
        struct ggml_tensor * inp_overlay = ggml_graph_get_tensor(gf, "inp_overlay_embd");
        if (inp_overlay) {
            ggml_backend_tensor_set(inp_overlay, overlay_embd, 0,
                                    impl_->model.config.hidden_size * sizeof(float));
        }
    } else {
        struct ggml_tensor * inp_step = ggml_graph_get_tensor(gf, "inp_step_embd");
        if (!inp_step) {
            error_msg_ = "Failed to find inp_step_embd tensor";
            return false;
        }
        ggml_backend_tensor_set(inp_step, step_embd, 0,
                                impl_->model.config.hidden_size * sizeof(float));
    }

    struct ggml_tensor * inp_pos = ggml_graph_get_tensor(gf, "inp_pos");
    if (inp_pos) {
        int32_t pos = n_past;
        ggml_backend_tensor_set(inp_pos, &pos, 0, sizeof(int32_t));
    }

    struct ggml_tensor * inp_mrope_pos = ggml_graph_get_tensor(gf, "inp_mrope_pos");
    if (inp_mrope_pos && impl_->model.config.use_mrope) {
        int32_t positions[4] = {n_past, n_past, n_past, 0};
        ggml_backend_tensor_set(inp_mrope_pos, positions, 0, 4 * sizeof(int32_t));
    }

    struct ggml_tensor * inp_mask = ggml_graph_get_tensor(gf, "inp_mask");
    if (inp_mask) {
        const int32_t n_kv_pad = std::min<int32_t>(impl_->state.cache.n_ctx, GGML_PAD(n_past + 1, 256));
        auto & mask = impl_->state.talker_mask;
        if (mask.size() != (size_t) n_kv_pad) {
            mask.resize((size_t) n_kv_pad);
        }
        const ggml_fp16_t zero_fp16 = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t neg_inf_fp16 = ggml_fp32_to_fp16(-INFINITY);
        for (int i = 0; i < n_kv_pad; ++i) {
            mask[(size_t) i] = (i <= n_past) ? zero_fp16 : neg_inf_fp16;
        }
        ggml_backend_tensor_set(inp_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
    }
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (impl_->timing) impl_->timing->t_talker_data_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    vs_gpu_stage("step UPLOAD_END");
    vs_gpu_stage("step COMPUTE_BEGIN");
    if (ggml_backend_sched_graph_compute(impl_->state.sched, gf) != GGML_STATUS_SUCCESS) {
        error_msg_ = "Failed to compute graph";
        ggml_backend_sched_reset(impl_->state.sched);
        return false;
    }
    ggml_backend_sched_synchronize(impl_->state.sched);
    vs_gpu_stage("step COMPUTE_SYNC_END_READ_BEGIN");
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (impl_->timing) impl_->timing->t_talker_compute_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

    struct ggml_tensor * hidden = ggml_graph_get_tensor(gf, "hidden_states");
    if (!hidden) {
        error_msg_ = "Failed to find hidden_states tensor";
        ggml_backend_sched_reset(impl_->state.sched);
        return false;
    }

#ifdef QWEN3_TTS_TIMING
    t0 = clk::now();
#endif
    if (read_hidden || hidden_out) {
        last_hidden_.resize(impl_->model.config.hidden_size);
    }
    if (hidden_out) {
        hidden_out->resize(impl_->model.config.hidden_size);
        ggml_backend_tensor_get(hidden, hidden_out->data(), 0,
                                impl_->model.config.hidden_size * sizeof(float));
        last_hidden_ = *hidden_out;
    } else if (read_hidden) {
        ggml_backend_tensor_get(hidden, last_hidden_.data(), 0,
                                impl_->model.config.hidden_size * sizeof(float));
    }

    struct ggml_tensor * logits = ggml_graph_get_tensor(gf, "logits");
    if (!logits) {
        error_msg_ = "Failed to find logits tensor";
        ggml_backend_sched_reset(impl_->state.sched);
        return false;
    }

    output.resize(impl_->model.config.codec_vocab_size);
    ggml_backend_tensor_get(logits, output.data(), 0, output.size() * sizeof(float));

    auto finite = [](const std::vector<float> & v) {
        return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
    };
    if (!finite(output) || ((read_hidden || hidden_out) && !finite(last_hidden_))) {
        error_msg_ = "Talker step nonfinite output at position " + std::to_string(n_past);
        ggml_backend_sched_reset(impl_->state.sched);
        return false;
    }
    impl_->state.cache.n_used = n_past + 1;

    ggml_backend_sched_reset(impl_->state.sched);
#ifdef QWEN3_TTS_TIMING
    t1 = clk::now();
    if (impl_->timing) impl_->timing->t_talker_data_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
#endif

    return true;
}

bool TTSTransformer::forward_step(const float * step_embd, int32_t n_past,
                                  std::vector<float> & output,
                                  std::vector<float> * hidden_out) {
    return forward_step_internal(step_embd, nullptr, nullptr, n_past, output, hidden_out, true);
}

bool TTSTransformer::forward_codec(int32_t codec_token, int32_t n_past,
                                   std::vector<float> & output) {
    std::vector<float> codec_row;
    if (!transformer_internal::ops::lookup_embedding_rows(*this, impl_->model.codec_embd, &codec_token, 1,
                               "inp_legacy_codec_token", "legacy_codec_row",
                               codec_row)) {
        return false;
    }

    return forward_step(codec_row.data(), n_past, output, nullptr);
}

} // namespace qwen3_tts
