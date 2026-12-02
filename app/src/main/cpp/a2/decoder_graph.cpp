#include <algorithm>
#include "audio_tokenizer_decoder.h"
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "decoder/decoder_state_internal.h"

#include <cstdio>

namespace qwen3_tts {

namespace {

struct ggml_tensor * as_f16_conv_weight(struct ggml_context * ctx, struct ggml_tensor * w) {
    if (w) {
        const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE");
        if (path && *path) {
            if (FILE * f = std::fopen(path, "a")) {
                std::fprintf(f, "A221_CONV_WEIGHT name=%s type=%s bytes=%zu graph_cast=%d\n",
                    w->name, ggml_type_name(w->type), ggml_nbytes(w),
                    (int)(w->type != GGML_TYPE_F16));
                std::fclose(f);
            }
        }
    }
    if (!w || w->type == GGML_TYPE_F16) {
        return w;
    }
    return ggml_cont(ctx, ggml_cast(ctx, w, GGML_TYPE_F16));
}

} // namespace

struct ggml_cgraph * decoder_internal::ops::build_graph(AudioTokenizerDecoder & self, int32_t n_frames) {
    return build_graph_impl(self, n_frames, nullptr);
}

struct ggml_cgraph * decoder_internal::ops::build_graph_impl(AudioTokenizerDecoder & self,
                                                             int32_t n_frames,
                                                             struct ggml_context ** graph_ctx_out) {
    auto & model = self.impl_->model;
    auto & state = self.impl_->state;
    const auto & cfg = model.config;

    // A2.28.14: isolated decoder stages own their metadata for their full lifetime.
    const char * isolated_stage = std::getenv("VOICESTUDIO_DECODER_DEC0_ONLY");
    const char * dec1_stage = std::getenv("VOICESTUDIO_DECODER_DEC1_ONLY");
    const bool dec1_only = dec1_stage && std::strcmp(dec1_stage, "1") == 0;
    const char * dec2_stage = std::getenv("VOICESTUDIO_DECODER_DEC2_ONLY");
    const bool dec2_only = dec2_stage && std::strcmp(dec2_stage, "1") == 0;
    const char * dec3_stage = std::getenv("VOICESTUDIO_DECODER_DEC3_ONLY");
    const bool dec3_only = dec3_stage && std::strcmp(dec3_stage, "1") == 0;
    const char * dec4_stage = std::getenv("VOICESTUDIO_DECODER_DEC4_ONLY");
    const bool dec4_only = dec4_stage && std::strcmp(dec4_stage, "1") == 0;
    const char * final_stage = std::getenv("VOICESTUDIO_DECODER_FINAL_ONLY");
    const bool final_only = final_stage && std::strcmp(final_stage, "1") == 0;
    const bool owned_meta = final_only || dec4_only || dec3_only || dec2_only || dec1_only || (isolated_stage && std::strcmp(isolated_stage, "1") == 0);
    struct ggml_init_params params = {
        /*.mem_size   =*/ state.compute_meta.size(),
        /*.mem_buffer =*/ owned_meta ? nullptr : state.compute_meta.data(),
        /*.no_alloc   =*/ true,
    };

    struct ggml_context * ctx0 = ggml_init(params);
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx0, QWEN3_TTS_DEC_MAX_NODES, false);

    // A2.28.18: final waveform head, using the live DEC4 feature.
    if (final_only) {
        if (n_frames <= 0 || n_frames > 1024) {
            ggml_free(ctx0);
            if (graph_ctx_out) *graph_ctx_out = nullptr;
            return nullptr;
        }
        int64_t final_samples = (int64_t)n_frames * 1920;
        // A2.30.1: optional bounded final-head tile, including its causal halo.
        if (const char * tile = std::getenv("VOICESTUDIO_DECODER_FINAL_TILE_SAMPLES")) {
            char * end = nullptr;
            const long requested = std::strtol(tile, &end, 10);
            if (end == tile || *end != '\0' || requested <= 0 || requested > final_samples) {
                ggml_free(ctx0);
                if (graph_ctx_out) *graph_ctx_out = nullptr;
                return nullptr;
            }
            final_samples = requested;
        }
        auto * input = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32,
            final_samples, model.dec_blocks[3].conv_t_w->ne[1], 1, 1);
        ggml_set_name(input, "a2818_final_input");
        ggml_set_input(input);
        auto * cur = input;
        if (model.dec5_snake_alpha)
            cur = apply_snake(ctx0, cur, model.dec5_snake_alpha, model.dec5_snake_beta,
                              model.dec5_snake_alpha_exp, model.dec5_snake_inv_beta_exp);
        cur = ggml_pad_ext(ctx0, cur, 6, 0, 0, 0, 0, 0, 0, 0);
        cur = ggml_conv_1d(ctx0, as_f16_conv_weight(ctx0, model.dec6_conv_w), cur, 1, 0, 1);
        if (model.dec6_conv_b)
            cur = ggml_add(ctx0, cur, ggml_reshape_3d(ctx0, model.dec6_conv_b, 1, 1, 1));
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_dup(ctx0, ggml_reshape_1d(ctx0, cur, cur->ne[0]));
        ggml_set_name(cur, "a2818_final_audio");
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);
        if (graph_ctx_out) *graph_ctx_out = ctx0;
        else ggml_free(ctx0);
        return gf;
    }

    // A2.28.14: isolated DEC1 graph, input is the live DEC0 feature tensor.
    if (dec1_only || dec2_only || dec3_only || dec4_only) {
        const int stride = dec4_only ? 3 : (dec3_only ? 4 : (dec2_only ? 5 : 8));
        if (n_frames <= 0 || n_frames > 1024) {
            ggml_free(ctx0);
            if (graph_ctx_out) *graph_ctx_out = nullptr;
            return nullptr;
        }
        // F subgraph selector: -1 legacy, 0 upsample, 1..3 residual blocks.
        int f_substage = -1;
        if (dec4_only) {
            if (const char * value = std::getenv("VOICESTUDIO_DECODER_F_SUBSTAGE")) {
                char * end = nullptr;
                const long n = std::strtol(value, &end, 10);
                if (end != value && *end == '\0' && n >= 0 && n <= 3) f_substage = (int)n;
            }
        }
        const bool f_residual_only = f_substage > 0;
        auto * input = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32,
            (int64_t)n_frames * (f_residual_only ? 1920 : (dec4_only ? 640 : (dec3_only ? 160 : (dec2_only ? 32 : 4)))),
            f_residual_only ? model.dec_blocks[3].conv_t_w->ne[1] : (dec4_only ? model.dec_blocks[2].conv_t_w->ne[1] : (dec3_only ? model.dec_blocks[1].conv_t_w->ne[1] : (dec2_only ? model.dec_blocks[0].conv_t_w->ne[1] : cfg.decoder_dim))), 1, 1);
        ggml_set_name(input, dec4_only ? "a2817_dec4_input" : dec3_only ? "a2816_dec3_input" : dec2_only ? "a2815_dec2_input" : "a2814_dec1_input");
        ggml_set_input(input);
        const auto & block = model.dec_blocks[dec4_only ? 3 : (dec3_only ? 2 : (dec2_only ? 1 : 0))];
        auto * cur = input;
        if (!f_residual_only) {
        if (block.snake_alpha && block.snake_beta)
            cur = apply_snake(ctx0, cur, block.snake_alpha, block.snake_beta,
                              block.snake_alpha_exp, block.snake_inv_beta_exp);
        auto * x2 = ggml_reshape_2d(ctx0, cur, cur->ne[0], cur->ne[1]);
        const int64_t channels = block.conv_t_w->ne[1];
        const int kernel = block.conv_t_w->ne[0];
        if (block.conv_t_w_perm) {
            auto * xt = ggml_cont(ctx0, ggml_transpose(ctx0, x2));
            auto * col = ggml_mul_mat(ctx0, block.conv_t_w_perm, xt);
            x2 = ggml_col2im_1d(ctx0, col, stride, channels, 0);
            if (kernel > stride) x2 = ggml_view_2d(ctx0, x2, x2->ne[0] - (kernel - stride), channels, x2->nb[1], 0);
            if (block.conv_t_b) x2 = ggml_add(ctx0, x2, ggml_reshape_2d(ctx0, block.conv_t_b, 1, channels));
            cur = ggml_reshape_3d(ctx0, x2, x2->ne[0], channels, 1);
        } else {
            x2 = ggml_conv_transpose_1d(ctx0, block.conv_t_w, x2, stride, 0, 1);
            cur = ggml_reshape_3d(ctx0, x2, x2->ne[0], channels, 1);
            const int pad = kernel - stride;
            cur = ggml_cont(ctx0, ggml_view_3d(ctx0, cur, cur->ne[0] - 2 * pad, channels, 1, cur->nb[1], cur->nb[2], pad * cur->nb[0]));
            if (block.conv_t_b) cur = ggml_add(ctx0, cur, ggml_reshape_3d(ctx0, block.conv_t_b, 1, channels, 1));
        }
        }
        auto channel_tiled_conv = [&](ggml_tensor * x, ggml_tensor * weight, int dilation) {
            auto * w = as_f16_conv_weight(ctx0, weight);
            auto * col = ggml_im2col(ctx0, w, x, 1, 0, 0, 0, dilation, 0, false, GGML_TYPE_F16);
            auto * a = ggml_reshape_2d(ctx0, col, col->ne[0], col->ne[1] * col->ne[2]);
            auto * b = ggml_reshape_2d(ctx0, w, w->ne[0] * w->ne[1], w->ne[2]);
            ggml_tensor * joined = nullptr;
            for (int64_t j = 0; j < b->ne[1]; j += 32) {
                auto * part = ggml_view_2d(ctx0, b, b->ne[0], std::min<int64_t>(32, b->ne[1]-j), b->nb[1], j*b->nb[1]);
                auto * mm = ggml_mul_mat(ctx0, a, part);
                ggml_format_name(mm, "a2814_res_mm_%lld", (long long)j);
                joined = joined ? ggml_concat(ctx0, joined, mm, 1) : mm;
            }
            return ggml_reshape_3d(ctx0, joined, col->ne[1], w->ne[2], col->ne[2]);
        };
        // A2.30.2: opt-in time tiling for DEC4 residual convolutions.
        // The input already includes causal left padding.
        const char * f_tile = std::getenv("VOICESTUDIO_DECODER_F_TIME_TILED");
        const bool f_time_tiled = (dec4_only && f_tile && std::strcmp(f_tile, "1") == 0) ||
            (state.backend_cpu && n_frames > 256 && (dec1_only || dec2_only));
        auto tiled_conv = [&](ggml_tensor * x, ggml_tensor * weight, int dilation) -> ggml_tensor * {
            if (!f_time_tiled)
                return channel_tiled_conv(x, weight, dilation);
            const int64_t halo = (weight->ne[0] - 1) * dilation;
            const int64_t total = x->ne[0] - halo;
            // Bound both im2col and the 32-channel projection output.
            // Include the causal halo in the im2col input, not in its output.
            constexpr int64_t max_col_elements = 16 * 1024 * 1024;
            constexpr int64_t max_output_elements = 4 * 1024 * 1024;
            const int64_t reduction = weight->ne[0] * weight->ne[1];
            const int64_t tile = std::max<int64_t>(1, std::min<int64_t>(
                32768, std::min(max_col_elements / std::max<int64_t>(1, reduction),
                                max_output_elements / 32)));
            if (total <= tile) return channel_tiled_conv(x, weight, dilation);
            if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE"))
                if (FILE * f = std::fopen(path, "a")) {
                    std::fprintf(f, "A2306_RES_TILED frames=%d total=%lld tile=%lld halo=%lld reduction=%lld\n",
                        n_frames, (long long)total, (long long)tile, (long long)halo, (long long)reduction);
                    std::fclose(f);
                }
            std::vector<ggml_tensor *> parts;
            for (int64_t pos = 0; pos < total; pos += tile) {
                const int64_t len = std::min(tile, total-pos);
                auto * v = ggml_view_3d(ctx0, x, len+halo, x->ne[1], x->ne[2],
                    x->nb[1], x->nb[2], pos*x->nb[0]);
                auto * part = channel_tiled_conv(ggml_cont(ctx0,v), weight, dilation);
                ggml_format_name(part, "a2302_f_time_tile_%lld", (long long)pos);
                parts.push_back(part);
            }
            // Balanced concatenation avoids quadratic cumulative prefix copies.
            while (parts.size() > 1) {
                std::vector<ggml_tensor *> next;
                next.reserve((parts.size()+1)/2);
                for (size_t i=0; i<parts.size(); i+=2) {
                    next.push_back(i+1<parts.size()
                        ? ggml_concat(ctx0, parts[i], parts[i+1], 0)
                        : parts[i]);
                }
                parts.swap(next);
            }
            return parts.empty() ? nullptr : parts.front();
        };
        for (int i = 0; i < 3; ++i) {
            if (f_substage == 0 || (f_substage > 0 && i != f_substage-1)) continue;
            const auto & res = block.res[i];
            auto * residual = cur;
            if (res.act1_alpha) cur = apply_snake(ctx0, cur, res.act1_alpha, res.act1_beta, res.act1_alpha_exp, res.act1_inv_beta_exp);
            cur = ggml_pad_ext(ctx0, cur, 6 * res.dilation, 0, 0, 0, 0, 0, 0, 0);
            cur = tiled_conv(cur, res.conv1_w, res.dilation);
            if (res.conv1_b) cur = ggml_add(ctx0, cur, ggml_reshape_3d(ctx0, res.conv1_b, 1, res.conv1_w->ne[2], 1));
            if (res.act2_alpha) cur = apply_snake(ctx0, cur, res.act2_alpha, res.act2_beta, res.act2_alpha_exp, res.act2_inv_beta_exp);
            cur = tiled_conv(cur, res.conv2_w, 1);
            if (res.conv2_b) cur = ggml_add(ctx0, cur, ggml_reshape_3d(ctx0, res.conv2_b, 1, res.conv2_w->ne[2], 1));
            cur = ggml_add(ctx0, residual, cur);
        }
        auto * output = ggml_dup(ctx0, cur);
        ggml_set_name(output, dec4_only ? "a2817_dec4_output" : dec3_only ? "a2816_dec3_output" : dec2_only ? "a2815_dec2_output" : "a2814_dec1_output");
        ggml_set_output(output);
        ggml_build_forward_expand(gf, output);
        if (graph_ctx_out) *graph_ctx_out = ctx0;
        else ggml_free(ctx0);
        return gf;
    }

    // A2.27.4: isolated graph B constructor. The input is a latent tensor,
    // never a PCM waveform. Runtime handoff is not enabled yet.
    if (const char * stage = std::getenv("VOICESTUDIO_DECODER_DEC0_ONLY");
        stage && std::strcmp(stage, "1") == 0) {
        if (n_frames <= 0 || n_frames > 1024) {
            if (graph_ctx_out) *graph_ctx_out = ctx0;
            else ggml_free(ctx0);
            return nullptr;
        }
        auto * latent = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32,
            (int64_t)n_frames * 4, cfg.latent_dim, 1, 1);
        ggml_set_name(latent, "a274_latent_input");
        ggml_set_input(latent);
        auto * padded = ggml_pad_ext(ctx0, latent, 6, 0, 0, 0, 0, 0, 0, 0);
        ggml_set_name(padded, "a274_dec0_pad");
        auto * weight = as_f16_conv_weight(ctx0, model.dec0_conv_w);
        // A2.28.12: preserve ggml_conv_1d operand order and split output channels.
        auto * col = ggml_im2col(ctx0, weight, padded, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F16);
        ggml_set_name(col, "a2812_im2col");
        auto * x = ggml_reshape_2d(ctx0, col, col->ne[0], col->ne[1] * col->ne[2]);
        auto * w = ggml_reshape_2d(ctx0, weight, weight->ne[0] * weight->ne[1], weight->ne[2]);
        ggml_tensor * joined = nullptr;
        std::vector<ggml_tensor *> parts;
        // A2.30.6: DEC0 reduction is 7168 wide; bound work per GPU
        // submission as the latent time axis grows. Preserve the original
        // operand order and full reduction dimension.
        const int64_t chunk = n_frames > 384 ? 32 : (w->ne[1] + 3) / 4;
        for (int64_t start = 0; start < w->ne[1]; start += chunk) {
            const int64_t len = std::min(chunk, w->ne[1] - start);
            auto * part = ggml_view_2d(ctx0, w, w->ne[0], len, w->nb[1], start * w->nb[1]);
            auto * mm = ggml_mul_mat(ctx0, x, part);
            ggml_format_name(mm, "a2812_dec0_mm_%d", (int)(start / chunk));
            parts.push_back(mm);
        }
        while (parts.size() > 1) {
            std::vector<ggml_tensor *> next;
            next.reserve((parts.size()+1)/2);
            for (size_t j=0; j<parts.size(); j+=2)
                next.push_back(j+1<parts.size() ? ggml_concat(ctx0, parts[j], parts[j+1], 1) : parts[j]);
            parts.swap(next);
        }
        joined = parts.front();
        if (const char * trace = std::getenv("VOICESTUDIO_DECODER_TRACE"))
            if (FILE * f = std::fopen(trace,"a")) {
                std::fprintf(f,"A2306_DEC0_CHANNEL_TILE frames=%d columns=%lld chunk=%lld reduction=%lld\n",
                    n_frames,(long long)x->ne[1],(long long)chunk,(long long)w->ne[0]);
                std::fclose(f);
            }
        auto * dec0 = ggml_reshape_3d(ctx0, joined, col->ne[1], weight->ne[2], col->ne[2]);
        if (model.dec0_conv_b)
            dec0 = ggml_add(ctx0, dec0,
                ggml_reshape_3d(ctx0, model.dec0_conv_b, 1, cfg.decoder_dim, 1));
        ggml_set_name(dec0, "a274_dec0_output");
        auto * output = ggml_dup(ctx0, dec0);
        ggml_set_name(output, "audio");
        ggml_set_output(output);
        ggml_build_forward_expand(gf, output);
        if (graph_ctx_out) *graph_ctx_out = ctx0;
        else ggml_free(ctx0);
        return gf;
    }

    static const char * cb_names[16] = {
        "codes_cb0", "codes_cb1", "codes_cb2", "codes_cb3",
        "codes_cb4", "codes_cb5", "codes_cb6", "codes_cb7",
        "codes_cb8", "codes_cb9", "codes_cb10", "codes_cb11",
        "codes_cb12", "codes_cb13", "codes_cb14", "codes_cb15"
    };

    struct ggml_tensor * cb_codes_tensors[16];
    for (int cb = 0; cb < 16; ++cb) {
        cb_codes_tensors[cb] = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_frames);
        ggml_set_name(cb_codes_tensors[cb], cb_names[cb]);
        ggml_set_input(cb_codes_tensors[cb]);
        ggml_set_output(cb_codes_tensors[cb]);
    }

    struct ggml_tensor * first_codes = cb_codes_tensors[0];

    struct ggml_tensor * first_emb = ggml_get_rows(ctx0, model.vq_first_codebook, first_codes);
    ggml_set_name(first_emb, "first_emb_raw");
    ggml_set_output(first_emb);

    struct ggml_tensor * rest_emb[15];
    for (int cb = 0; cb < 15; ++cb) {
        struct ggml_tensor * cb_codes = cb_codes_tensors[cb + 1];
        rest_emb[cb] = ggml_get_rows(ctx0, model.vq_rest_codebook[cb], cb_codes);

        ggml_format_name(rest_emb[cb], "vq_rest_%02d_lookup", cb);
        ggml_set_output(rest_emb[cb]);
    }

    struct ggml_tensor * first_emb_2d = ggml_reshape_2d(ctx0, first_emb, cfg.codebook_dim, n_frames);
    ggml_set_name(first_emb_2d, "first_emb_2d");

    struct ggml_tensor * first_proj_weight_2d = ggml_reshape_2d(ctx0, model.vq_first_output_proj,
                                                                cfg.codebook_dim, cfg.hidden_dim);
    struct ggml_tensor * first_proj_2d = ggml_mul_mat(ctx0, first_proj_weight_2d, first_emb_2d);
    ggml_set_name(first_proj_2d, "first_proj_2d");
    ggml_set_output(first_proj_2d);

    struct ggml_tensor * rest_proj_weight_2d = ggml_reshape_2d(ctx0, model.vq_rest_output_proj,
                                                               cfg.codebook_dim, cfg.hidden_dim);

#ifdef VOICESTUDIO_A27_MERGED_VQ_PROJECTION
    // Shared linear projection: sum embeddings before applying the weight.
    // Floating-point rounding may differ from the original path.
    struct ggml_tensor * rest_sum = nullptr;
    for (int cb = 0; cb < 15; ++cb) {
        struct ggml_tensor * emb = ggml_reshape_2d(ctx0, rest_emb[cb], cfg.codebook_dim, n_frames);
        rest_sum = rest_sum ? ggml_add(ctx0, rest_sum, emb) : emb;
    }
    struct ggml_tensor * rest_proj_2d = ggml_mul_mat(ctx0, rest_proj_weight_2d, rest_sum);
#else
    struct ggml_tensor * rest_proj_2d = nullptr;
    for (int cb = 0; cb < 15; ++cb) {
        struct ggml_tensor * cb_emb_2d = ggml_reshape_2d(ctx0, rest_emb[cb], cfg.codebook_dim, n_frames);

        if (cb == 0) {
            ggml_set_name(cb_emb_2d, "rest_cb0_emb_2d");
        }

        struct ggml_tensor * cb_proj_2d = ggml_mul_mat(ctx0, rest_proj_weight_2d, cb_emb_2d);
        ggml_format_name(cb_proj_2d, "vq_rest_%02d_matmul", cb);
        ggml_set_output(cb_proj_2d);

        if (rest_proj_2d == nullptr) {
            rest_proj_2d = cb_proj_2d;
        } else {
            rest_proj_2d = ggml_add(ctx0, rest_proj_2d, cb_proj_2d);
            ggml_format_name(rest_proj_2d, "vq_rest_%02d_sum", cb);
            ggml_set_output(rest_proj_2d);
        }
    }
#endif
    ggml_set_name(rest_proj_2d, "rest_proj_2d");
    ggml_set_output(rest_proj_2d);

    struct ggml_tensor * latent_2d = ggml_add(ctx0, first_proj_2d, rest_proj_2d);
    ggml_set_name(latent_2d, "latent_2d");
    ggml_set_output(latent_2d);

    struct ggml_tensor * latent_t = ggml_transpose(ctx0, latent_2d);
    ggml_set_name(latent_t, "latent_t");

    struct ggml_tensor * latent_cont = ggml_cont(ctx0, latent_t);
    ggml_set_name(latent_cont, "latent_cont");

    struct ggml_tensor * latent = ggml_reshape_3d(ctx0, latent_cont, n_frames, cfg.hidden_dim, 1);
    ggml_set_name(latent, "vq_output");

    // A2.21: optional removal of the copy after a contiguous reshape.
    // Keep the original materialization for numerical probes and default runs.
    const char * skip_copy = std::getenv("VOICESTUDIO_DECODER_SKIP_LATENT_COPY");
    const bool reuse_latent = skip_copy && skip_copy[0] == '1' && skip_copy[1] == '\0' &&
        !std::getenv("VOICESTUDIO_DECODER_NUMERIC_PROBE") && ggml_is_contiguous(latent);
    struct ggml_tensor * latent_for_conv = reuse_latent ? latent : ggml_cont(ctx0, latent);
    if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
        if (*path) {
            if (FILE * f = std::fopen(path, "a")) {
                std::fprintf(f, "A221_LATENT_COPY skipped=%d bytes=%zu\n",
                    (int)reuse_latent, ggml_nbytes(latent));
                std::fclose(f);
            }
        }
    }
    struct ggml_tensor * latent_padded = ggml_pad_ext(ctx0, latent_for_conv, 2, 0, 0, 0, 0, 0, 0, 0);
    struct ggml_tensor * cur = ggml_conv_1d(ctx0, as_f16_conv_weight(ctx0, model.pre_conv_w), latent_padded, 1, 0, 1);
    if (model.pre_conv_b) {
        cur = ggml_add(ctx0, cur, ggml_reshape_3d(ctx0, model.pre_conv_b, 1, cfg.latent_dim, 1));
    }

    ggml_set_name(cur, "pre_conv_output");
    if (std::getenv("VOICESTUDIO_DECODER_NUMERIC_PROBE")) ggml_set_output(cur);

    struct ggml_tensor * cur_2d = ggml_reshape_2d(ctx0, cur, n_frames, cfg.latent_dim);
    struct ggml_tensor * cur_t = ggml_transpose(ctx0, cur_2d);
    cur = ggml_cont(ctx0, cur_t);

    ggml_set_name(cur, "pre_conv_reshaped");

    cur = ggml_mul_mat(ctx0, model.pre_tfm_input_proj_w, cur);
    if (model.pre_tfm_input_proj_b) {
        cur = ggml_add(ctx0, cur, model.pre_tfm_input_proj_b);
    }

    ggml_set_name(cur, "pre_tfm_input");
    if (std::getenv("VOICESTUDIO_DECODER_NUMERIC_PROBE")) ggml_set_output(cur);

    struct ggml_tensor * positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_frames);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    for (int i = 0; i < cfg.n_pre_tfm_layers; ++i) {
        cur = apply_pre_tfm_layer(ctx0, self, cur, model.pre_tfm_layers[i], n_frames, positions);
        ggml_format_name(cur, "a2820_tfm_layer_%02d", i);
    }

    if (model.pre_tfm_norm_w) {
        cur = apply_rms_norm(ctx0, cur, model.pre_tfm_norm_w, cfg.rms_norm_eps);
    }

    cur = ggml_mul_mat(ctx0, model.pre_tfm_output_proj_w, cur);
    if (model.pre_tfm_output_proj_b) {
        cur = ggml_add(ctx0, cur, model.pre_tfm_output_proj_b);
    }

    ggml_set_name(cur, "pre_tfm_output");
    if (std::getenv("VOICESTUDIO_DECODER_NUMERIC_PROBE")) ggml_set_output(cur);

    cur = ggml_permute(ctx0, cur, 1, 0, 2, 3);
    cur = ggml_cont(ctx0, cur);
    cur = ggml_reshape_3d(ctx0, cur, n_frames, cfg.latent_dim, 1);

    ggml_set_name(cur, "pre_tfm_reshaped");

    // A2.30.6: pointwise projections are independent across time columns.
    // Bound the GPU submission size without changing convolution context or
    // the reduction dimension. Keep the short-input and CPU paths unchanged.
    auto bounded_pw = [&](ggml_tensor * w, ggml_tensor * x) -> ggml_tensor * {
        constexpr int64_t tile = 256;
        if (!w || !x || x->ne[1] <= 512 || x->ne[2] != 1 || x->ne[3] != 1 ||
            w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(x))
            return ggml_mul_mat(ctx0, w, x);
        std::vector<ggml_tensor *> parts;
        for (int64_t pos = 0; pos < x->ne[1]; pos += tile) {
            auto * slice = ggml_view_2d(ctx0, x, x->ne[0],
                std::min<int64_t>(tile, x->ne[1] - pos), x->nb[1], pos * x->nb[1]);
            auto * mm = ggml_mul_mat(ctx0, w, slice);
            ggml_format_name(mm, "a2306_pw_tile_%lld", (long long)pos);
            parts.push_back(mm);
        }
        while (parts.size() > 1) {
            std::vector<ggml_tensor *> next;
            for (size_t j = 0; j < parts.size(); j += 2)
                next.push_back(j + 1 < parts.size() ? ggml_concat(ctx0, parts[j], parts[j+1], 1) : parts[j]);
            parts.swap(next);
        }
        if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE"))
            if (FILE * f = std::fopen(path, "a")) {
                std::fprintf(f, "A2306_PW_TILED frames=%lld columns=%lld tile=256 output_width=%lld\n",
                    (long long)n_frames, (long long)x->ne[1], (long long)w->ne[1]);
                std::fclose(f);
            }
        return parts.front();
    };
    auto bounded_upsample = [&](ggml_tensor * x, const auto & block) -> ggml_tensor * {
        const int64_t channels = x->ne[1];
        auto * x2 = ggml_reshape_2d(ctx0, x, x->ne[0], channels);
        // Same causal transposed convolution as the upstream helper.
        auto * xt = ggml_cont(ctx0, ggml_transpose(ctx0, x2));
        auto * col = ggml_mul_mat(ctx0, block.conv_w_perm, xt);
        x2 = ggml_col2im_1d(ctx0, col, 2, channels, 0);
        if (block.conv_b) x2 = ggml_add(ctx0, x2, ggml_reshape_2d(ctx0, block.conv_b, 1, channels));
        const int64_t length = x2->ne[0];
        x = ggml_reshape_3d(ctx0, x2, length, channels, 1);
        auto * residual = x;
        if (block.dwconv_w) {
            x = ggml_pad_ext(ctx0, x, 6, 0, 0, 0, 0, 0, 0, 0);
            x = ggml_conv_1d_dw(ctx0, as_f16_conv_weight(ctx0, block.dwconv_w), x, 1, 0, 1);
            if (block.dwconv_b) x = ggml_add(ctx0, x, ggml_reshape_3d(ctx0, block.dwconv_b, 1, channels, 1));
        }
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3));
        if (block.norm_w && block.norm_b) {
            x = ggml_norm(ctx0, x, 1e-6f);
            x = ggml_mul(ctx0, x, block.norm_w);
            x = ggml_add(ctx0, x, block.norm_b);
        }
        x = bounded_pw(block.pwconv1_w, x);
        if (block.pwconv1_b) x = ggml_add(ctx0, x, block.pwconv1_b);
        x = ggml_gelu(ctx0, x);
        x = bounded_pw(block.pwconv2_w, x);
        if (block.pwconv2_b) x = ggml_add(ctx0, x, block.pwconv2_b);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 1, 0, 2, 3));
        if (block.gamma) {
            auto * gamma = ggml_reshape_3d(ctx0, block.gamma, 1, channels, 1);
            x = ggml_mul(ctx0, x, ggml_repeat(ctx0, gamma,
                ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, length, channels, 1)));
        }
        return ggml_add(ctx0, residual, x);
    };
    const char * staged = std::getenv("VOICESTUDIO_DECODER_UPSAMPLE_ONLY");
    for (int i = 0; i < 2; ++i) {
        const auto & block = model.upsample[i];
        cur = staged && std::strcmp(staged, "1") == 0 && state.backend_cpu &&
            n_frames > 256 && block.conv_w_perm
            ? bounded_upsample(cur, block)
            : apply_upsample_block(ctx0, cur, block, i);
        if (i == 0 && std::getenv("VOICESTUDIO_DECODER_UPSAMPLE_ONLY")) ggml_set_name(cur, "a289_upsample_0");
    }

    ggml_set_name(cur, "upsample_output");
    if (std::getenv("VOICESTUDIO_DECODER_NUMERIC_PROBE")) ggml_set_output(cur);

    // A2.28.3: expose materialized Upsample directly, retaining cache output name.
    if (const char * stage = std::getenv("VOICESTUDIO_DECODER_UPSAMPLE_ONLY");
        stage && std::strcmp(stage, "1") == 0) {
        ggml_set_name(cur, "audio");
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);
        if (graph_ctx_out) *graph_ctx_out = ctx0;
        else ggml_free(ctx0);
        return gf;
    }

    const char * concat_pad = std::getenv("VOICESTUDIO_DEC0_CONCAT_PAD");
    if (concat_pad && std::string(concat_pad) == "1") {
        // Runtime must explicitly upload zeros after graph allocation.
        auto * zeros = ggml_new_tensor_4d(ctx0, cur->type, 6, cur->ne[1], cur->ne[2], cur->ne[3]);
        ggml_set_name(zeros, "dec0_zero_prefix");
        ggml_set_input(zeros);
        cur = ggml_concat(ctx0, zeros, cur, 0);
        ggml_set_name(cur, "dec0_isolate_concat");
    } else {
        cur = ggml_pad_ext(ctx0, cur, 6, 0, 0, 0, 0, 0, 0, 0);
        ggml_set_name(cur, "dec0_isolate_pad");
    }
    auto * dec0_weight = as_f16_conv_weight(ctx0, model.dec0_conv_w);
    const char * dec0_chunk = std::getenv("VOICESTUDIO_DEC0_CHUNK");
    const int64_t kernel = dec0_weight->ne[0];
    const int64_t out_frames = cur->ne[0] - kernel + 1;
    // Opt-in, bounded graph growth; preserve the original padded input.
    if (dec0_chunk && std::string(dec0_chunk) == "128" &&
        kernel > 0 && cur->ne[3] == 1 && ggml_is_contiguous(cur) &&
        out_frames > 128 && out_frames <= 4096) {
        auto * input = cur;
        std::vector<ggml_tensor *> blocks;
        for (int64_t start = 0; start < out_frames; start += 128) {
            const int64_t count = out_frames - start < 128 ? out_frames - start : 128;
            auto * view = ggml_view_3d(ctx0, input, count + kernel - 1,
                input->ne[1], input->ne[2], input->nb[1], input->nb[2],
                start * input->nb[0]);
            auto * contiguous = ggml_cont(ctx0, view);
            ggml_format_name(contiguous, "dec0_isolate_cont_%lld", (long long)start);
            auto * block = ggml_conv_1d(ctx0, dec0_weight, contiguous, 1, 0, 1);
            // ggml_conv_1d returns a reshape view. Name the actual matmul
            // so the scheduler callback observes a computational node.
            if (block->op == GGML_OP_RESHAPE && block->src[0] &&
                block->src[0]->op == GGML_OP_MUL_MAT) {
                ggml_format_name(block->src[0], "dec0_chunk_matmul_%lld", (long long)start);
                auto * col = block->src[0]->src[1];
                while (col && (col->op == GGML_OP_RESHAPE || col->op == GGML_OP_VIEW)) col = col->src[0];
                if (col && col->op == GGML_OP_IM2COL)
                    ggml_format_name(col, "dec0_isolate_im2col_%lld", (long long)start);
            }
            ggml_format_name(block, "dec0_chunk_%lld", (long long)start);
            blocks.push_back(block);
        }
        const size_t block_count = blocks.size();
        while (blocks.size() > 1) {
            size_t write = 0;
            for (size_t read = 0; read < blocks.size(); read += 2) {
                blocks[write++] = read + 1 < blocks.size()
                    ? ggml_concat(ctx0, blocks[read], blocks[read + 1], 0)
                    : blocks[read];
            }
            blocks.resize(write);
        }
        cur = blocks.front();
        if (const char * trace = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
            if (FILE * f = std::fopen(trace, "a")) {
                std::fprintf(f, "A224_DEC0_CHUNK applied=1 frames=%lld blocks=%zu chunk=128 join=balanced\n",
                    (long long)out_frames, block_count);
                std::fclose(f);
            }
        }
    } else {
        cur = ggml_conv_1d(ctx0, dec0_weight, cur, 1, 0, 1);
    }
    if (model.dec0_conv_b) {
        cur = ggml_add(ctx0, cur, ggml_reshape_3d(ctx0, model.dec0_conv_b, 1, cfg.decoder_dim, 1));
    }

    ggml_set_name(cur, "dec0_output");
    if (std::getenv("VOICESTUDIO_DECODER_NUMERIC_PROBE")) ggml_set_output(cur);

    // Diagnostic prefix graph only. Never expose its latent output as audio.
    if (const char * prefix = std::getenv("VOICESTUDIO_DECODER_PREFIX_ONLY");
        prefix && std::strcmp(prefix, "1") == 0) {
        cur = ggml_dup(ctx0, cur);
        ggml_set_name(cur, "audio");
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);
        if (graph_ctx_out) *graph_ctx_out = ctx0;
        else ggml_free(ctx0);
        return gf;
    }

    int upsample_rates[4] = {8, 5, 4, 3};
    for (int i = 0; i < 4; ++i) {
        cur = apply_decoder_block(ctx0, self, cur, model.dec_blocks[i], upsample_rates[i], i);
        char name[32];
        snprintf(name, sizeof(name), "dec%d_output", i + 1);
        ggml_set_name(cur, name);
        if (std::getenv("VOICESTUDIO_DECODER_NUMERIC_PROBE")) ggml_set_output(cur);
    }

    if (model.dec5_snake_alpha) {
        cur = apply_snake(ctx0, cur, model.dec5_snake_alpha, model.dec5_snake_beta,
                          model.dec5_snake_alpha_exp, model.dec5_snake_inv_beta_exp);
    }

    ggml_set_name(cur, "dec5_output");
    if (std::getenv("VOICESTUDIO_DECODER_NUMERIC_PROBE")) ggml_set_output(cur);

    cur = ggml_pad_ext(ctx0, cur, 6, 0, 0, 0, 0, 0, 0, 0);
    cur = ggml_conv_1d(ctx0, as_f16_conv_weight(ctx0, model.dec6_conv_w), cur, 1, 0, 1);
    if (model.dec6_conv_b) {
        cur = ggml_add(ctx0, cur, ggml_reshape_3d(ctx0, model.dec6_conv_b, 1, 1, 1));
    }

    ggml_set_name(cur, "dec6_output");
    if (std::getenv("VOICESTUDIO_DECODER_NUMERIC_PROBE")) ggml_set_output(cur);

    cur = ggml_tanh(ctx0, cur);
    cur = ggml_reshape_1d(ctx0, cur, cur->ne[0]);

    // Materialize the final view in a distinct tensor for scheduler-managed readback.
    if (state.backend_cpu) {
        ggml_set_name(cur, "audio_device_view");
        cur = ggml_dup(ctx0, cur);
    }
    ggml_set_name(cur, "audio");
    ggml_set_output(cur);

    ggml_build_forward_expand(gf, cur);

    if (graph_ctx_out) {
        *graph_ctx_out = ctx0;
    } else {
        ggml_free(ctx0);
    }

    return gf;
}

} // namespace qwen3_tts
