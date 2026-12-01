#include "tts_transformer.h"
#include "ggml-cpu.h"
#include "transformer/transformer_state_internal.h"
#include "transformer/transformer_internal.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <array>
#include <memory>
#include <utility>
#include <initializer_list>
#include <new>
#include <cstdint>

namespace qwen3_tts {
void a220_fusion_graph_count(int kind, bool fused);

// A2.30.4: CPU fusion is experimental and explicitly opt-in. The loader
// must also have created compatible packed weights; existing layout guards
// remain mandatory. Keep the validated CPU path as the default.
static bool predictor_cpu_fusion_enabled(const char * specific) {
    // A specific setting overrides the legacy combined CPU experiment.
    const char * value = std::getenv(specific);
    if (!value) value = std::getenv("VOICESTUDIO_PREDICTOR_CPU_FUSION");
    return value && std::strcmp(value, "1") == 0;
}

static bool predictor_cpu_qkv_enabled() {
    return predictor_cpu_fusion_enabled("VOICESTUDIO_PREDICTOR_CPU_QKV");
}
static bool predictor_cpu_ffn_enabled() {
    return predictor_cpu_fusion_enabled("VOICESTUDIO_PREDICTOR_CPU_FFN");
}

// CPU packing must consist of full contiguous F32 rows with exact strides.
// Leave the previously validated non-CPU branch unchanged.
static bool predictor_cpu_packed_layout(const ggml_tensor * packed,
    const ggml_tensor * a, const ggml_tensor * b, const ggml_tensor * c = nullptr) {
    if (!packed || packed->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(packed) || packed->ne[2] != 1 || packed->ne[3] != 1 ||
        packed->nb[0] != sizeof(float) ||
        packed->nb[1] != size_t(packed->ne[0]) * sizeof(float)) return false;
    size_t offset = 0;
    for (const auto * w : {a, b, c}) {
        if (!w) continue;
        if (w->type != GGML_TYPE_F32 || w->view_src != packed ||
            w->view_offs != offset || w->ne[0] != packed->ne[0] ||
            w->ne[1] <= 0 || w->ne[2] != 1 || w->ne[3] != 1 ||
            w->nb[0] != packed->nb[0] || w->nb[1] != packed->nb[1] ||
            !ggml_is_contiguous(w) || offset > ggml_nbytes(packed) ||
            ggml_nbytes(w) > ggml_nbytes(packed) - offset) return false;
        offset += ggml_nbytes(w);
    }
    return offset == ggml_nbytes(packed);
}

// A2.30.4: reuse only pristine graph metadata, never scheduler allocations.
// Graph and tensor pointers inside the snapshot are valid only at the original
// arena address, within one generate() call. CPU-only and explicit opt-in.
namespace {
struct PredictorGraphSnapshot {
    std::unique_ptr<uint8_t[]> bytes;
    size_t used = 0;
    size_t capacity = 0;
    void * arena = nullptr;
    ggml_cgraph * graph = nullptr;
    std::array<const void *, 7> identity{};
    int n_ctx = 0;
    int n_past = 0;
    bool bridge = false;
    bool qkv_fusion = false;
    bool ffn_fusion = false;
    bool softmax = false;
    bool view_elision = false;
};
struct PredictorGraphScope {
    const TTSTransformer * owner = nullptr;
    std::array<PredictorGraphSnapshot, 15> slots{};
    unsigned hits = 0;
    unsigned captures = 0;
    unsigned rejected = 0;
    size_t retained_bytes = 0;
};
thread_local PredictorGraphScope predictor_graph_scope;
constexpr size_t predictor_snapshot_limit = 2u * 1024u * 1024u;

bool predictor_env_one(const char * name) {
    const char * value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

bool predictor_snapshot_allowed(const TTSTransformer & self, ggml_backend_t backend) {
    return predictor_graph_scope.owner == &self && backend &&
        ggml_backend_is_cpu(backend) &&
        predictor_env_one("VOICESTUDIO_PREDICTOR_GRAPH_REUSE") &&
        !std::getenv("VOICESTUDIO_TALKER_LAYER_PROBE");
}

ggml_cgraph * restore_predictor_snapshot(int slot, void * arena, size_t capacity,
    const std::array<const void *, 7> & identity, int n_ctx, int n_past, bool bridge) {
    if (slot < 0 || slot >= 15 || !arena) return nullptr;
    auto & s = predictor_graph_scope.slots[slot];
    if (!s.bytes || s.arena != arena || s.capacity != capacity || s.identity != identity ||
        s.n_ctx != n_ctx || s.n_past != n_past || s.bridge != bridge ||
        s.qkv_fusion != predictor_cpu_qkv_enabled() ||
        s.ffn_fusion != predictor_cpu_ffn_enabled() ||
        s.softmax != predictor_env_one("VOICESTUDIO_PREDICTOR_FUSED_SOFTMAX") ||
        s.view_elision != predictor_env_one("VOICESTUDIO_PREDICTOR_CPU_VIEW_ELISION")) {
        predictor_graph_scope.retained_bytes -= s.used;
        s = {};
        return nullptr;
    }
    // The previous graph execution has already completed and the scheduler was
    // reset by the runtime. Restore all graph bookkeeping and tensor metadata,
    // including the original null allocation pointers and source edges.
    std::memcpy(arena, s.bytes.get(), s.used);
    ++predictor_graph_scope.hits;
    return s.graph;
}

void capture_predictor_snapshot(int slot, ggml_context * ctx, ggml_cgraph * graph,
    void * arena, size_t capacity, const std::array<const void *, 7> & identity,
    int n_ctx, int n_past, bool bridge) {
    if (slot < 0 || slot >= 15 || !ctx || !graph || !arena) return;
    const size_t used = ggml_used_mem(ctx);
    auto & scope = predictor_graph_scope;
    auto & s = scope.slots[slot];
    const auto begin = reinterpret_cast<uintptr_t>(arena);
    const auto address = reinterpret_cast<uintptr_t>(graph);
    constexpr size_t budget = 15 * predictor_snapshot_limit;
    if (!used || used > capacity || used > predictor_snapshot_limit ||
        address < begin || address - begin >= used ||
        used > budget - (scope.retained_bytes - s.used)) {
        ++scope.rejected;
        return;
    }
    auto bytes = std::unique_ptr<uint8_t[]>(new (std::nothrow) uint8_t[used]);
    if (!bytes) { ++scope.rejected; return; }
    std::memcpy(bytes.get(), arena, used);
    scope.retained_bytes = scope.retained_bytes - s.used + used;
    s.bytes = std::move(bytes);
    s.used = used;
    s.capacity = capacity;
    s.arena = arena;
    s.graph = graph;
    s.identity = identity;
    s.n_ctx = n_ctx;
    s.n_past = n_past;
    s.bridge = bridge;
    s.qkv_fusion = predictor_cpu_qkv_enabled();
    s.ffn_fusion = predictor_cpu_ffn_enabled();
    s.softmax = predictor_env_one("VOICESTUDIO_PREDICTOR_FUSED_SOFTMAX");
    s.view_elision = predictor_env_one("VOICESTUDIO_PREDICTOR_CPU_VIEW_ELISION");
    ++predictor_graph_scope.captures;
}
} // namespace

void a2304_predictor_graph_scope_begin(const TTSTransformer * owner) {
    predictor_graph_scope = {};
    predictor_graph_scope.owner = owner;
}

void a2304_predictor_graph_scope_end() {
    const auto & s = predictor_graph_scope;
    if (s.captures || s.hits || s.rejected) {
        if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
            if (FILE * f = std::fopen(path, "a")) {
                std::fprintf(f, "A2304_PREDICTOR_GRAPH_REUSE captures=%u hits=%u rejected=%u retained_bytes=%zu\n", s.captures, s.hits, s.rejected, s.retained_bytes);
                std::fclose(f);
            }
        }
    }
    predictor_graph_scope = {};
}

// Only elide copies of contiguous CPU projection views. Keep strided
// prefill views and the validated Vulkan path unchanged.
static ggml_tensor * predictor_projection_cont(ggml_context * ctx, ggml_tensor * view,
    ggml_backend_t backend) {
    if (ggml_backend_is_cpu(backend) &&
        predictor_env_one("VOICESTUDIO_PREDICTOR_CPU_VIEW_ELISION") &&
        !std::getenv("VOICESTUDIO_TALKER_LAYER_PROBE") &&
        ggml_is_contiguous(view)) return view;
    return ggml_cont(ctx, view);
}

// Normalize each head independently; flatten rows to avoid 3D kernel/broadcast ambiguity.
static ggml_tensor * predictor_head_norm(ggml_context * ctx, ggml_tensor * x, float eps, bool cpu) {
    if (cpu) return ggml_rms_norm(ctx, x, eps);
    auto * rows = ggml_reshape_2d(ctx, ggml_cont(ctx, x), x->ne[0], x->ne[1] * x->ne[2]);
    auto * ms = ggml_mean(ctx, ggml_sqr(ctx, rows));
    auto * denom = ggml_sqrt(ctx, ggml_scale_bias(ctx, ms, 1.0f, eps));
    auto * normalized = ggml_div(ctx, rows, ggml_repeat(ctx, denom, rows));
    return ggml_reshape_3d(ctx, normalized, x->ne[0], x->ne[1], x->ne[2]);
}

static ggml_tensor * predictor_neox(ggml_context * ctx, ggml_tensor * x,
    ggml_tensor * c, ggml_tensor * sn) {
    const int64_t half = x->ne[0] / 2;
    auto * lo = ggml_cont(ctx, ggml_view_3d(ctx, x, half, x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0));
    auto * hi = ggml_cont(ctx, ggml_view_3d(ctx, x, half, x->ne[1], x->ne[2], x->nb[1], x->nb[2], half * sizeof(float)));
    auto * a = ggml_sub(ctx, ggml_mul(ctx, lo, c), ggml_mul(ctx, hi, sn));
    auto * b = ggml_add(ctx, ggml_mul(ctx, hi, c), ggml_mul(ctx, lo, sn));
    return ggml_concat(ctx, a, b, 0);
}

// Standard attention with F32 arithmetic and the same additive mask.
// Q/K/V layout: [head_dim, sequence, heads].
static ggml_tensor * predictor_standard_attention(ggml_context * ctx,
    ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
    ggml_tensor * mask, float scale, ggml_cgraph * graph = nullptr) {
    auto inspect = [&](const char * name, ggml_tensor * t) {
        if (!graph || !std::getenv("VOICESTUDIO_TALKER_LAYER_PROBE")) return;
        auto * copy = ggml_dup(ctx, ggml_cont(ctx, t));
        ggml_set_name(copy, name);
        ggml_set_output(copy);
        ggml_build_forward_expand(graph, copy);
    };
    k = ggml_cont(ctx, k->type == GGML_TYPE_F32 ? k : ggml_cast(ctx, k, GGML_TYPE_F32));
    v = ggml_cont(ctx, v->type == GGML_TYPE_F32 ? v : ggml_cast(ctx, v, GGML_TYPE_F32));
    q = ggml_cont(ctx, q);
    inspect("pred_q", q);
    inspect("pred_k", k);
    inspect("pred_v", v);
    auto * scores = ggml_mul_mat(ctx, k, q);
    inspect("pred_qk", scores);
    const char * fused_softmax = std::getenv("VOICESTUDIO_PREDICTOR_FUSED_SOFTMAX");
    const bool use_fused = fused_softmax && fused_softmax[0] == '1' &&
        fused_softmax[1] == '\0' && !std::getenv("VOICESTUDIO_TALKER_LAYER_PROBE");
    if (mask) {
        mask = ggml_cont(ctx, mask->type == GGML_TYPE_F32 ? mask : ggml_cast(ctx, mask, GGML_TYPE_F32));
        inspect("pred_mask", mask);
    }
    ggml_tensor * weights = nullptr;
    a220_fusion_graph_count(2, use_fused);
    if (use_fused) {
        weights = ggml_soft_max_ext(ctx, scores, mask, scale, 0.0f);
    } else {
        scores = ggml_scale(ctx, scores, scale);
        if (mask) scores = ggml_add(ctx, scores, mask);
        inspect("pred_masked_scores", scores);
        weights = ggml_soft_max(ctx, scores);
    }
    inspect("pred_softmax", weights);
    auto * vt = ggml_cont(ctx, ggml_transpose(ctx, v));
    auto * result = ggml_mul_mat(ctx, vt, weights);
    return ggml_cont(ctx, ggml_permute(ctx, result, 0, 2, 1, 3));
}


struct ggml_cgraph * transformer_internal::ops::build_code_pred_graph(TTSTransformer & self, int32_t n_prev_codes) {
    auto & impl = self.impl_;
    const auto & cfg = impl->model.config;
    const int n_head = cfg.code_pred_n_attention_heads;
    const int n_kv_head = cfg.code_pred_n_key_value_heads;
    const int head_dim = cfg.code_pred_head_dim;
    const int hidden_size = cfg.code_pred_hidden_size;
    const int in_hidden_size = cfg.hidden_size;
    const float eps = cfg.code_pred_rms_norm_eps;
    const int n_layer = cfg.code_pred_layers;
    const int n_codebooks = cfg.n_codebooks;

    struct ggml_init_params params = {
        /*.mem_size   =*/ impl->state.compute_meta.size(),
        /*.mem_buffer =*/ impl->state.compute_meta.data(),
        /*.no_alloc   =*/ true,
    };

    struct ggml_context * ctx0 = ggml_init(params);
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx0, QWEN3_TTS_MAX_NODES, false);

    struct ggml_tensor * inp_hidden = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, in_hidden_size);
    ggml_set_name(inp_hidden, "inp_hidden");
    ggml_set_input(inp_hidden);

    struct ggml_tensor * inp_prev_codes = nullptr;
    if (n_prev_codes > 0) {
        inp_prev_codes = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_prev_codes);
        ggml_set_name(inp_prev_codes, "inp_prev_codes");
        ggml_set_input(inp_prev_codes);
    }

    struct ggml_tensor * cur = ggml_reshape_2d(ctx0, inp_hidden, in_hidden_size, 1);

    if (n_prev_codes > 0 && inp_prev_codes) {
        for (int cb = 0; cb < n_prev_codes && cb < n_codebooks - 1; ++cb) {
            struct ggml_tensor * code_idx = ggml_view_1d(ctx0, inp_prev_codes, 1, cb * sizeof(int32_t));
            struct ggml_tensor * code_embd = ggml_get_rows(ctx0, impl->model.code_pred_embd[cb], code_idx);
            cur = ggml_add(ctx0, cur, code_embd);
        }
    }

    if (impl->model.code_pred_small_to_mtp_weight) {
        cur = ggml_mul_mat(ctx0, impl->model.code_pred_small_to_mtp_weight, cur);
        if (impl->model.code_pred_small_to_mtp_bias) {
            struct ggml_tensor * bias = ggml_repeat(
                ctx0, ggml_reshape_2d(ctx0, impl->model.code_pred_small_to_mtp_bias, hidden_size, 1), cur);
            cur = ggml_add(ctx0, cur, bias);
        }
    }

    struct ggml_tensor * inpL = cur;
    const float KQscale = 1.0f / sqrtf((float) head_dim);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = impl->model.code_pred_layers[il];

        cur = ggml_rms_norm(ctx0, inpL, eps);
        cur = ggml_mul(ctx0, cur, layer.attn_norm);

        struct ggml_tensor * Qcur = nullptr;
        struct ggml_tensor * Kcur = nullptr;
        struct ggml_tensor * Vcur = nullptr;
        auto * packed = layer.attn_q->view_src;
        if ((!ggml_backend_is_cpu(impl->state.backend) || (predictor_cpu_qkv_enabled() &&
            predictor_cpu_packed_layout(packed, layer.attn_q, layer.attn_k, layer.attn_v))) && packed &&
            layer.attn_k->view_src == packed && layer.attn_v->view_src == packed &&
            layer.attn_q->view_offs == 0 &&
            layer.attn_k->view_offs == ggml_nbytes(layer.attn_q) &&
            layer.attn_v->view_offs == ggml_nbytes(layer.attn_q) + ggml_nbytes(layer.attn_k) &&
            packed->ne[1] == layer.attn_q->ne[1] + layer.attn_k->ne[1] + layer.attn_v->ne[1]) {
            a220_fusion_graph_count(0, true);
            auto * projected = ggml_mul_mat(ctx0, packed, cur);
            auto slice = [&](ggml_tensor * weight) {
                const size_t row = weight->view_offs / packed->nb[1];
                return predictor_projection_cont(ctx0, ggml_view_2d(ctx0, projected, weight->ne[1],
                    projected->ne[1], projected->nb[1], row * projected->nb[0]), impl->state.backend);
            };
            Qcur = slice(layer.attn_q);
            Kcur = slice(layer.attn_k);
            Vcur = slice(layer.attn_v);
        } else {
            a220_fusion_graph_count(0, false);
            Qcur = ggml_mul_mat(ctx0, layer.attn_q, cur);
            Kcur = ggml_mul_mat(ctx0, layer.attn_k, cur);
            Vcur = ggml_mul_mat(ctx0, layer.attn_v, cur);
        }

        Qcur = ggml_reshape_3d(ctx0, Qcur, head_dim, n_head, 1);
        Kcur = ggml_reshape_3d(ctx0, Kcur, head_dim, n_kv_head, 1);
        Vcur = ggml_reshape_3d(ctx0, Vcur, head_dim, n_kv_head, 1);

        if (layer.attn_q_norm) {
            Qcur = predictor_head_norm(ctx0, Qcur, eps, ggml_backend_is_cpu(impl->state.backend));
            Qcur = ggml_mul(ctx0, Qcur, ggml_repeat(ctx0, layer.attn_q_norm, Qcur));
        }

        if (layer.attn_k_norm) {
            Kcur = predictor_head_norm(ctx0, Kcur, eps, ggml_backend_is_cpu(impl->state.backend));
            Kcur = ggml_mul(ctx0, Kcur, ggml_repeat(ctx0, layer.attn_k_norm, Kcur));
        }

        struct ggml_tensor * Q = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);
        struct ggml_tensor * K = ggml_permute(ctx0, Kcur, 0, 2, 1, 3);
        struct ggml_tensor * V = ggml_permute(ctx0, Vcur, 0, 2, 1, 3);

        struct ggml_tensor * KQV_fa = predictor_standard_attention(ctx0, Q, K, V, nullptr, KQscale);
        cur = ggml_cont_2d(ctx0, KQV_fa, n_head * head_dim, 1);
        cur = ggml_mul_mat(ctx0, layer.attn_output, cur);
        cur = ggml_add(ctx0, cur, inpL);
        cur = ggml_clamp(ctx0, cur, -65504.0f, 65504.0f);
        struct ggml_tensor * inpFF = cur;

        cur = ggml_rms_norm(ctx0, inpFF, eps);
        cur = ggml_mul(ctx0, cur, layer.ffn_norm);

        struct ggml_tensor * gate = nullptr;
        struct ggml_tensor * up = nullptr;
        auto * packed_ffn = layer.ffn_gate->view_src;
        if ((!ggml_backend_is_cpu(impl->state.backend) || (predictor_cpu_ffn_enabled() &&
            predictor_cpu_packed_layout(packed_ffn, layer.ffn_gate, layer.ffn_up))) && packed_ffn &&
            layer.ffn_up->view_src == packed_ffn &&
            layer.ffn_gate->view_offs == 0 &&
            layer.ffn_up->view_offs == ggml_nbytes(layer.ffn_gate) &&
            packed_ffn->ne[1] == layer.ffn_gate->ne[1] + layer.ffn_up->ne[1]) {
            a220_fusion_graph_count(1, true);
            auto * projected_ffn = ggml_mul_mat(ctx0, packed_ffn, cur);
            gate = predictor_projection_cont(ctx0, ggml_view_2d(ctx0, projected_ffn,
                layer.ffn_gate->ne[1], projected_ffn->ne[1], projected_ffn->nb[1], 0), impl->state.backend);
            up = predictor_projection_cont(ctx0, ggml_view_2d(ctx0, projected_ffn,
                layer.ffn_up->ne[1], projected_ffn->ne[1], projected_ffn->nb[1],
                layer.ffn_gate->ne[1] * projected_ffn->nb[0]), impl->state.backend);
        } else {
            a220_fusion_graph_count(1, false);
            gate = ggml_mul_mat(ctx0, layer.ffn_gate, cur);
            up = ggml_mul_mat(ctx0, layer.ffn_up, cur);
        }

        gate = ggml_silu(ctx0, gate);
        cur = ggml_mul(ctx0, gate, up);

        cur = ggml_mul_mat(ctx0, layer.ffn_down, cur);

        inpL = ggml_add(ctx0, cur, inpFF);
        inpL = ggml_clamp(ctx0, inpL, -65504.0f, 65504.0f);
    }

    cur = inpL;
    cur = ggml_rms_norm(ctx0, cur, eps);
    cur = ggml_mul(ctx0, cur, impl->model.code_pred_output_norm);

    std::vector<struct ggml_tensor *> all_logits;
    for (int cb = 0; cb < n_codebooks - 1; ++cb) {
        struct ggml_tensor * cb_logits = ggml_mul_mat(ctx0, impl->model.code_pred_head[cb], cur);
        ggml_format_name(cb_logits, "logits_cb%d", cb + 1);
        ggml_set_output(cb_logits);
        all_logits.push_back(cb_logits);
    }

    for (auto * logits : all_logits) {
        ggml_build_forward_expand(gf, logits);
    }

    ggml_free(ctx0);
    return gf;
}

struct ggml_cgraph * transformer_internal::ops::build_code_pred_prefill_graph(TTSTransformer & self,
                                                                              bool use_hidden_bridge) {
    auto & impl = self.impl_;
    const auto & cfg = impl->model.config;
    const int n_head = cfg.code_pred_n_attention_heads;
    const int n_kv_head = cfg.code_pred_n_key_value_heads;
    const int head_dim = cfg.code_pred_head_dim;
    const int hidden_size = cfg.code_pred_hidden_size;
    const int in_hidden_size = cfg.hidden_size;
    const float eps = cfg.code_pred_rms_norm_eps;
    const float rope_theta = cfg.code_pred_rope_theta;
    const int n_layer = cfg.code_pred_layers;
    const int n_tokens = 2;
    const int n_kv_ctx = impl->state.code_pred_cache.n_ctx;
    const bool use_code_pred_mrope = false;
    const bool reuse_graph = predictor_snapshot_allowed(self, impl->state.backend);
    auto & meta = impl->state.code_pred_compute_meta[0];
    const std::array<const void *, 7> identity{{
        impl->model.ctx, impl->state.code_pred_cache.ctx, impl->state.code_pred_cache.buffer,
        impl->state.hidden_bridge, impl->state.backend, impl->state.backend_cpu, impl->state.sched
    }};
    if (reuse_graph) {
        if (auto * cached = restore_predictor_snapshot(0, meta.data(), meta.size(),
                identity, n_kv_ctx, 0, use_hidden_bridge)) return cached;
    }

    struct ggml_init_params params = {
        /*.mem_size   =*/ impl->state.code_pred_compute_meta[0].size(),
        /*.mem_buffer =*/ impl->state.code_pred_compute_meta[0].data(),
        /*.no_alloc   =*/ true,
    };

    struct ggml_context * ctx0 = ggml_init(params);
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx0, QWEN3_TTS_MAX_NODES, false);

    const bool bridge_available = use_hidden_bridge && impl->state.hidden_bridge;
    struct ggml_tensor * inp_hidden = nullptr;
    if (!bridge_available) {
        inp_hidden = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, in_hidden_size);
        ggml_set_name(inp_hidden, "inp_hidden");
        ggml_set_input(inp_hidden);
    }

    struct ggml_tensor * inp_cb0_code = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    ggml_set_name(inp_cb0_code, "inp_cb0_code");
    ggml_set_input(inp_cb0_code);

    struct ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp_pos, "inp_pos");
    ggml_set_input(inp_pos);
    auto * rope_cos = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, head_dim / 2, 1, n_tokens);
    auto * rope_sin = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, head_dim / 2, 1, n_tokens);
    ggml_set_name(rope_cos, "pred_rope_cos");
    ggml_set_name(rope_sin, "pred_rope_sin");
    ggml_set_input(rope_cos);
    ggml_set_input(rope_sin);

    struct ggml_tensor * inp_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_kv_ctx, n_tokens);
    ggml_set_name(inp_mask, "inp_mask");
    ggml_set_input(inp_mask);

    struct ggml_tensor * inp_mrope_pos = nullptr;
    if (use_code_pred_mrope) {
        inp_mrope_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4 * n_tokens);
        ggml_set_name(inp_mrope_pos, "inp_mrope_pos");
        ggml_set_input(inp_mrope_pos);
    }

    struct ggml_tensor * hidden_src = bridge_available ? impl->state.hidden_bridge : inp_hidden;
    struct ggml_tensor * hidden_2d = ggml_reshape_2d(ctx0, hidden_src, in_hidden_size, 1);
    struct ggml_tensor * cb0_2d = ggml_get_rows(ctx0, impl->model.codec_embd, inp_cb0_code);
    cb0_2d = ggml_reshape_2d(ctx0, cb0_2d, in_hidden_size, 1);
    struct ggml_tensor * cur = ggml_concat(ctx0, hidden_2d, cb0_2d, 1);

    if (impl->model.code_pred_small_to_mtp_weight) {
        cur = ggml_mul_mat(ctx0, impl->model.code_pred_small_to_mtp_weight, cur);
        if (impl->model.code_pred_small_to_mtp_bias) {
            struct ggml_tensor * bias = ggml_repeat(
                ctx0, ggml_reshape_2d(ctx0, impl->model.code_pred_small_to_mtp_bias, hidden_size, 1), cur);
            cur = ggml_add(ctx0, cur, bias);
        }
    }

    auto probe = [&](const char * name, ggml_tensor * value) {
        if (!std::getenv("VOICESTUDIO_TALKER_LAYER_PROBE")) return;
        auto * copy = ggml_dup(ctx0, value);
        ggml_set_name(copy, name);
        ggml_set_output(copy);
        ggml_build_forward_expand(gf, copy);
    };
    probe("pred_input_projection", cur);
    struct ggml_tensor * inpL = cur;
    const float KQscale = 1.0f / sqrtf((float) head_dim);
    int mrope_sections[GGML_MROPE_SECTIONS] = { cfg.mrope_section[0], cfg.mrope_section[1], cfg.mrope_section[2], 0 };

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = impl->model.code_pred_layers[il];

        cur = ggml_rms_norm(ctx0, inpL, eps);
        cur = ggml_mul(ctx0, cur, layer.attn_norm);

        struct ggml_tensor * Qcur = nullptr;
        struct ggml_tensor * Kcur = nullptr;
        struct ggml_tensor * Vcur = nullptr;
        auto * packed = layer.attn_q->view_src;
        if ((!ggml_backend_is_cpu(impl->state.backend) || (predictor_cpu_qkv_enabled() &&
            predictor_cpu_packed_layout(packed, layer.attn_q, layer.attn_k, layer.attn_v))) && packed &&
            layer.attn_k->view_src == packed && layer.attn_v->view_src == packed &&
            layer.attn_q->view_offs == 0 &&
            layer.attn_k->view_offs == ggml_nbytes(layer.attn_q) &&
            layer.attn_v->view_offs == ggml_nbytes(layer.attn_q) + ggml_nbytes(layer.attn_k) &&
            packed->ne[1] == layer.attn_q->ne[1] + layer.attn_k->ne[1] + layer.attn_v->ne[1]) {
            a220_fusion_graph_count(0, true);
            auto * projected = ggml_mul_mat(ctx0, packed, cur);
            auto slice = [&](ggml_tensor * weight) {
                const size_t row = weight->view_offs / packed->nb[1];
                return predictor_projection_cont(ctx0, ggml_view_2d(ctx0, projected, weight->ne[1],
                    projected->ne[1], projected->nb[1], row * projected->nb[0]), impl->state.backend);
            };
            Qcur = slice(layer.attn_q);
            Kcur = slice(layer.attn_k);
            Vcur = slice(layer.attn_v);
        } else {
            a220_fusion_graph_count(0, false);
            Qcur = ggml_mul_mat(ctx0, layer.attn_q, cur);
            Kcur = ggml_mul_mat(ctx0, layer.attn_k, cur);
            Vcur = ggml_mul_mat(ctx0, layer.attn_v, cur);
        }

        Qcur = ggml_reshape_3d(ctx0, Qcur, head_dim, n_head, n_tokens);
        Kcur = ggml_reshape_3d(ctx0, Kcur, head_dim, n_kv_head, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, head_dim, n_kv_head, n_tokens);

        if (il == 0) { probe("pred_q_raw", Qcur); probe("pred_k_raw", Kcur); }
        if (layer.attn_q_norm) {
            Qcur = predictor_head_norm(ctx0, Qcur, eps, ggml_backend_is_cpu(impl->state.backend));
            if (il == 0) { probe("pred_q_unit", Qcur); probe("pred_q_weight", layer.attn_q_norm); }
            Qcur = ggml_mul(ctx0, Qcur, ggml_repeat(ctx0, layer.attn_q_norm, Qcur));
        }

        if (layer.attn_k_norm) {
            Kcur = predictor_head_norm(ctx0, Kcur, eps, ggml_backend_is_cpu(impl->state.backend));
            if (il == 0) { probe("pred_k_unit", Kcur); probe("pred_k_weight", layer.attn_k_norm); }
            Kcur = ggml_mul(ctx0, Kcur, ggml_repeat(ctx0, layer.attn_k_norm, Kcur));
        }

        if (il == 0) { probe("pred_q_norm", Qcur); probe("pred_k_norm", Kcur); }
        if (use_code_pred_mrope) {
            Qcur = ggml_rope_multi(ctx0, Qcur, inp_mrope_pos, nullptr,
                                   head_dim, mrope_sections, GGML_ROPE_TYPE_MROPE, 0,
                                   rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            Kcur = ggml_rope_multi(ctx0, Kcur, inp_mrope_pos, nullptr,
                                   head_dim, mrope_sections, GGML_ROPE_TYPE_MROPE, 0,
                                   rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        } else {
            if (ggml_backend_is_cpu(impl->state.backend)) {
                Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0,
                    rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0,
                    rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            } else {
                Qcur = predictor_neox(ctx0, Qcur, rope_cos, rope_sin);
                Kcur = predictor_neox(ctx0, Kcur, rope_cos, rope_sin);
            }
        }

        struct ggml_tensor * k_cache = impl->state.code_pred_cache.k_cache[il];
        struct ggml_tensor * v_cache = impl->state.code_pred_cache.v_cache[il];

        struct ggml_tensor * Kcache = ggml_cont(ctx0, ggml_permute(ctx0, Kcur, 0, 2, 1, 3));
        struct ggml_tensor * Vcache = ggml_cont(ctx0, ggml_permute(ctx0, Vcur, 0, 2, 1, 3));

        // Consume the updated cache views, not the original independent leaves.
        struct ggml_tensor * k_updated = ggml_set_rows(ctx0, k_cache, Kcache, inp_pos);
        struct ggml_tensor * v_updated = ggml_set_rows(ctx0, v_cache, Vcache, inp_pos);
        ggml_build_forward_expand(gf, k_updated);
        ggml_build_forward_expand(gf, v_updated);

        struct ggml_tensor * Kfull = ggml_view_3d(ctx0, k_updated,
            head_dim, n_kv_ctx, n_kv_head,
            k_cache->nb[1], k_cache->nb[2], 0);

        struct ggml_tensor * Vfull = ggml_view_3d(ctx0, v_updated,
            head_dim, n_kv_ctx, n_kv_head,
            v_cache->nb[1], v_cache->nb[2], 0);

        struct ggml_tensor * Q = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);

        struct ggml_tensor * KQV_fa = predictor_standard_attention(ctx0, Q, Kcache, Vcache, ggml_view_2d(ctx0, inp_mask, n_tokens, n_tokens, inp_mask->nb[1], 0), KQscale, il == 0 ? gf : nullptr);
        char probe_name[64];
        std::snprintf(probe_name, sizeof(probe_name), "pred_attention_%02d", il);
        probe(probe_name, KQV_fa);
        cur = ggml_reshape_2d(ctx0, KQV_fa, n_head * head_dim, n_tokens);
        cur = ggml_mul_mat(ctx0, layer.attn_output, cur);
        cur = ggml_add(ctx0, cur, inpL);
        struct ggml_tensor * inpFF = cur;

        cur = ggml_rms_norm(ctx0, inpFF, eps);
        cur = ggml_mul(ctx0, cur, layer.ffn_norm);

        struct ggml_tensor * gate = nullptr;
        struct ggml_tensor * up = nullptr;
        auto * packed_ffn = layer.ffn_gate->view_src;
        if ((!ggml_backend_is_cpu(impl->state.backend) || (predictor_cpu_ffn_enabled() &&
            predictor_cpu_packed_layout(packed_ffn, layer.ffn_gate, layer.ffn_up))) && packed_ffn &&
            layer.ffn_up->view_src == packed_ffn &&
            layer.ffn_gate->view_offs == 0 &&
            layer.ffn_up->view_offs == ggml_nbytes(layer.ffn_gate) &&
            packed_ffn->ne[1] == layer.ffn_gate->ne[1] + layer.ffn_up->ne[1]) {
            a220_fusion_graph_count(1, true);
            auto * projected_ffn = ggml_mul_mat(ctx0, packed_ffn, cur);
            gate = predictor_projection_cont(ctx0, ggml_view_2d(ctx0, projected_ffn,
                layer.ffn_gate->ne[1], projected_ffn->ne[1], projected_ffn->nb[1], 0), impl->state.backend);
            up = predictor_projection_cont(ctx0, ggml_view_2d(ctx0, projected_ffn,
                layer.ffn_up->ne[1], projected_ffn->ne[1], projected_ffn->nb[1],
                layer.ffn_gate->ne[1] * projected_ffn->nb[0]), impl->state.backend);
        } else {
            a220_fusion_graph_count(1, false);
            gate = ggml_mul_mat(ctx0, layer.ffn_gate, cur);
            up = ggml_mul_mat(ctx0, layer.ffn_up, cur);
        }

        gate = ggml_silu(ctx0, gate);
        cur = ggml_mul(ctx0, gate, up);

        cur = ggml_mul_mat(ctx0, layer.ffn_down, cur);

        inpL = ggml_add(ctx0, cur, inpFF);
        std::snprintf(probe_name, sizeof(probe_name), "pred_layer_%02d", il);
        probe(probe_name, inpL);
    }

    cur = inpL;
    cur = ggml_rms_norm(ctx0, cur, eps);
    cur = ggml_mul(ctx0, cur, impl->model.code_pred_output_norm);

    struct ggml_tensor * last_hidden = ggml_view_2d(ctx0, cur, hidden_size, 1,
                                                    cur->nb[1], hidden_size * sizeof(float));
    struct ggml_tensor * logits = ggml_mul_mat(ctx0, impl->model.code_pred_head[0], last_hidden);
    if (impl->state.backend_cpu) {
        logits = ggml_dup(ctx0, logits);
    }
    ggml_set_name(logits, "logits");
    ggml_set_output(logits);

    ggml_build_forward_expand(gf, logits);

    if (reuse_graph) {
        capture_predictor_snapshot(0, ctx0, gf, meta.data(), meta.size(),
            identity, n_kv_ctx, 0, use_hidden_bridge);
    }
    ggml_free(ctx0);
    return gf;
}

struct ggml_cgraph * transformer_internal::ops::build_code_pred_step_graph(TTSTransformer & self, int32_t n_past, int32_t generation_step) {
    auto & impl = self.impl_;
    const auto & cfg = impl->model.config;
    const int n_head = cfg.code_pred_n_attention_heads;
    const int n_kv_head = cfg.code_pred_n_key_value_heads;
    const int head_dim = cfg.code_pred_head_dim;
    const int hidden_size = cfg.code_pred_hidden_size;
    const int in_hidden_size = cfg.hidden_size;
    const float eps = cfg.code_pred_rms_norm_eps;
    const float rope_theta = cfg.code_pred_rope_theta;
    const int n_layer = cfg.code_pred_layers;
    const int n_tokens = 1;
    const int n_kv_ctx = impl->state.code_pred_cache.n_ctx;
    const bool use_code_pred_mrope = false;
    const bool reuse_graph = generation_step > 0 && generation_step < 15 &&
        predictor_snapshot_allowed(self, impl->state.backend);
    auto & meta = impl->state.code_pred_compute_meta[generation_step];
    const std::array<const void *, 7> identity{{
        impl->model.ctx, impl->state.code_pred_cache.ctx, impl->state.code_pred_cache.buffer,
        impl->state.hidden_bridge, impl->state.backend, impl->state.backend_cpu, impl->state.sched
    }};
    if (reuse_graph) {
        if (auto * cached = restore_predictor_snapshot(generation_step, meta.data(), meta.size(),
                identity, n_kv_ctx, n_past, false)) return cached;
    }

    struct ggml_init_params params = {
        /*.mem_size   =*/ impl->state.code_pred_compute_meta[generation_step].size(),
        /*.mem_buffer =*/ impl->state.code_pred_compute_meta[generation_step].data(),
        /*.no_alloc   =*/ true,
    };

    struct ggml_context * ctx0 = ggml_init(params);
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx0, QWEN3_TTS_MAX_NODES, false);

    struct ggml_tensor * inp_hidden = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, in_hidden_size);
    ggml_set_name(inp_hidden, "inp_hidden");
    ggml_set_input(inp_hidden);

    struct ggml_tensor * inp_code = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    ggml_set_name(inp_code, "inp_code");
    ggml_set_input(inp_code);

    struct ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    ggml_set_name(inp_pos, "inp_pos");
    ggml_set_input(inp_pos);
    auto * rope_cos = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, head_dim / 2, 1, n_tokens);
    auto * rope_sin = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, head_dim / 2, 1, n_tokens);
    ggml_set_name(rope_cos, "pred_rope_cos");
    ggml_set_name(rope_sin, "pred_rope_sin");
    ggml_set_input(rope_cos);
    ggml_set_input(rope_sin);

    struct ggml_tensor * inp_mrope_pos = nullptr;
    if (use_code_pred_mrope) {
        inp_mrope_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4);
        ggml_set_name(inp_mrope_pos, "inp_mrope_pos");
        ggml_set_input(inp_mrope_pos);
    }

    struct ggml_tensor * inp_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_kv_ctx, n_tokens);
    ggml_set_name(inp_mask, "inp_mask");
    ggml_set_input(inp_mask);

    struct ggml_tensor * cur;
    if (generation_step == 0) {
        cur = ggml_reshape_2d(ctx0, inp_hidden, in_hidden_size, 1);
    } else {
        cur = ggml_get_rows(ctx0, impl->model.code_pred_embd[generation_step - 1], inp_code);
        cur = ggml_reshape_2d(ctx0, cur, in_hidden_size, 1);
    }

    if (impl->model.code_pred_small_to_mtp_weight) {
        cur = ggml_mul_mat(ctx0, impl->model.code_pred_small_to_mtp_weight, cur);
        if (impl->model.code_pred_small_to_mtp_bias) {
            struct ggml_tensor * bias = ggml_repeat(
                ctx0, ggml_reshape_2d(ctx0, impl->model.code_pred_small_to_mtp_bias, hidden_size, 1), cur);
            cur = ggml_add(ctx0, cur, bias);
        }
    }

    struct ggml_tensor * inpL = cur;
    const float KQscale = 1.0f / sqrtf((float) head_dim);
    int mrope_sections[GGML_MROPE_SECTIONS] = { cfg.mrope_section[0], cfg.mrope_section[1], cfg.mrope_section[2], 0 };

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = impl->model.code_pred_layers[il];

        cur = ggml_rms_norm(ctx0, inpL, eps);
        cur = ggml_mul(ctx0, cur, layer.attn_norm);

        struct ggml_tensor * Qcur = nullptr;
        struct ggml_tensor * Kcur = nullptr;
        struct ggml_tensor * Vcur = nullptr;
        auto * packed = layer.attn_q->view_src;
        if ((!ggml_backend_is_cpu(impl->state.backend) || (predictor_cpu_qkv_enabled() &&
            predictor_cpu_packed_layout(packed, layer.attn_q, layer.attn_k, layer.attn_v))) && packed &&
            layer.attn_k->view_src == packed && layer.attn_v->view_src == packed &&
            layer.attn_q->view_offs == 0 &&
            layer.attn_k->view_offs == ggml_nbytes(layer.attn_q) &&
            layer.attn_v->view_offs == ggml_nbytes(layer.attn_q) + ggml_nbytes(layer.attn_k) &&
            packed->ne[1] == layer.attn_q->ne[1] + layer.attn_k->ne[1] + layer.attn_v->ne[1]) {
            a220_fusion_graph_count(0, true);
            auto * projected = ggml_mul_mat(ctx0, packed, cur);
            auto slice = [&](ggml_tensor * weight) {
                const size_t row = weight->view_offs / packed->nb[1];
                return predictor_projection_cont(ctx0, ggml_view_2d(ctx0, projected, weight->ne[1],
                    projected->ne[1], projected->nb[1], row * projected->nb[0]), impl->state.backend);
            };
            Qcur = slice(layer.attn_q);
            Kcur = slice(layer.attn_k);
            Vcur = slice(layer.attn_v);
        } else {
            a220_fusion_graph_count(0, false);
            Qcur = ggml_mul_mat(ctx0, layer.attn_q, cur);
            Kcur = ggml_mul_mat(ctx0, layer.attn_k, cur);
            Vcur = ggml_mul_mat(ctx0, layer.attn_v, cur);
        }

        Qcur = ggml_reshape_3d(ctx0, Qcur, head_dim, n_head, n_tokens);
        Kcur = ggml_reshape_3d(ctx0, Kcur, head_dim, n_kv_head, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, head_dim, n_kv_head, n_tokens);

        if (layer.attn_q_norm) {
            Qcur = predictor_head_norm(ctx0, Qcur, eps, ggml_backend_is_cpu(impl->state.backend));
            Qcur = ggml_mul(ctx0, Qcur, ggml_repeat(ctx0, layer.attn_q_norm, Qcur));
        }

        if (layer.attn_k_norm) {
            Kcur = predictor_head_norm(ctx0, Kcur, eps, ggml_backend_is_cpu(impl->state.backend));
            Kcur = ggml_mul(ctx0, Kcur, ggml_repeat(ctx0, layer.attn_k_norm, Kcur));
        }

        if (use_code_pred_mrope) {
            Qcur = ggml_rope_multi(ctx0, Qcur, inp_mrope_pos, nullptr,
                                   head_dim, mrope_sections, GGML_ROPE_TYPE_MROPE, 0,
                                   rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            Kcur = ggml_rope_multi(ctx0, Kcur, inp_mrope_pos, nullptr,
                                   head_dim, mrope_sections, GGML_ROPE_TYPE_MROPE, 0,
                                   rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        } else {
            if (ggml_backend_is_cpu(impl->state.backend)) {
                Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0,
                    rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr, head_dim, GGML_ROPE_TYPE_NEOX, 0,
                    rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            } else {
                Qcur = predictor_neox(ctx0, Qcur, rope_cos, rope_sin);
                Kcur = predictor_neox(ctx0, Kcur, rope_cos, rope_sin);
            }
        }

        struct ggml_tensor * k_cache = impl->state.code_pred_cache.k_cache[il];
        struct ggml_tensor * v_cache = impl->state.code_pred_cache.v_cache[il];

        struct ggml_tensor * Kcache = ggml_cont(ctx0, ggml_permute(ctx0, Kcur, 0, 2, 1, 3));
        struct ggml_tensor * Vcache = ggml_cont(ctx0, ggml_permute(ctx0, Vcur, 0, 2, 1, 3));

        // Consume the updated cache views, not the original independent leaves.
        struct ggml_tensor * k_updated = ggml_set_rows(ctx0, k_cache, Kcache, inp_pos);
        struct ggml_tensor * v_updated = ggml_set_rows(ctx0, v_cache, Vcache, inp_pos);
        ggml_build_forward_expand(gf, k_updated);
        ggml_build_forward_expand(gf, v_updated);

        struct ggml_tensor * K = ggml_view_3d(ctx0, k_updated,
            head_dim, n_kv_ctx, n_kv_head,
            k_cache->nb[1], k_cache->nb[2], 0);

        struct ggml_tensor * V = ggml_view_3d(ctx0, v_updated,
            head_dim, n_kv_ctx, n_kv_head,
            v_cache->nb[1], v_cache->nb[2], 0);

        struct ggml_tensor * Q = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);

        if (n_tokens == 1) {
            struct ggml_tensor * KQ_mask = ggml_get_tensor(ctx0, "inp_mask");
            struct ggml_tensor * KQV_fa = predictor_standard_attention(ctx0, Q, K, V, KQ_mask, KQscale);
            cur = ggml_reshape_2d(ctx0, KQV_fa, n_head * head_dim, n_tokens);
        } else {
            struct ggml_tensor * KQ = ggml_mul_mat(ctx0, K, Q);
            KQ = ggml_scale(ctx0, KQ, KQscale);
            KQ = ggml_diag_mask_inf(ctx0, KQ, n_past);
            KQ = ggml_soft_max(ctx0, KQ);

            V = ggml_cont(ctx0, ggml_transpose(ctx0, V));

            struct ggml_tensor * KQV = ggml_mul_mat(ctx0, V, KQ);
            KQV = ggml_permute(ctx0, KQV, 0, 2, 1, 3);
            cur = ggml_cont_2d(ctx0, KQV, n_head * head_dim, n_tokens);
        }

        cur = ggml_mul_mat(ctx0, layer.attn_output, cur);
        cur = ggml_add(ctx0, cur, inpL);
        struct ggml_tensor * inpFF = cur;

        cur = ggml_rms_norm(ctx0, inpFF, eps);
        cur = ggml_mul(ctx0, cur, layer.ffn_norm);

        struct ggml_tensor * gate = nullptr;
        struct ggml_tensor * up = nullptr;
        auto * packed_ffn = layer.ffn_gate->view_src;
        if ((!ggml_backend_is_cpu(impl->state.backend) || (predictor_cpu_ffn_enabled() &&
            predictor_cpu_packed_layout(packed_ffn, layer.ffn_gate, layer.ffn_up))) && packed_ffn &&
            layer.ffn_up->view_src == packed_ffn &&
            layer.ffn_gate->view_offs == 0 &&
            layer.ffn_up->view_offs == ggml_nbytes(layer.ffn_gate) &&
            packed_ffn->ne[1] == layer.ffn_gate->ne[1] + layer.ffn_up->ne[1]) {
            a220_fusion_graph_count(1, true);
            auto * projected_ffn = ggml_mul_mat(ctx0, packed_ffn, cur);
            gate = predictor_projection_cont(ctx0, ggml_view_2d(ctx0, projected_ffn,
                layer.ffn_gate->ne[1], projected_ffn->ne[1], projected_ffn->nb[1], 0), impl->state.backend);
            up = predictor_projection_cont(ctx0, ggml_view_2d(ctx0, projected_ffn,
                layer.ffn_up->ne[1], projected_ffn->ne[1], projected_ffn->nb[1],
                layer.ffn_gate->ne[1] * projected_ffn->nb[0]), impl->state.backend);
        } else {
            a220_fusion_graph_count(1, false);
            gate = ggml_mul_mat(ctx0, layer.ffn_gate, cur);
            up = ggml_mul_mat(ctx0, layer.ffn_up, cur);
        }

        gate = ggml_silu(ctx0, gate);
        cur = ggml_mul(ctx0, gate, up);

        cur = ggml_mul_mat(ctx0, layer.ffn_down, cur);

        inpL = ggml_add(ctx0, cur, inpFF);
    }

    cur = inpL;
    cur = ggml_rms_norm(ctx0, cur, eps);
    cur = ggml_mul(ctx0, cur, impl->model.code_pred_output_norm);

    struct ggml_tensor * logits = ggml_mul_mat(ctx0, impl->model.code_pred_head[generation_step], cur);
    if (impl->state.backend_cpu) {
        logits = ggml_dup(ctx0, logits);
    }
    ggml_set_name(logits, "logits");
    ggml_set_output(logits);

    ggml_build_forward_expand(gf, logits);

    if (reuse_graph) {
        capture_predictor_snapshot(generation_step, ctx0, gf, meta.data(), meta.size(),
            identity, n_kv_ctx, n_past, false);
    }
    ggml_free(ctx0);
    return gf;
}

} // namespace qwen3_tts
