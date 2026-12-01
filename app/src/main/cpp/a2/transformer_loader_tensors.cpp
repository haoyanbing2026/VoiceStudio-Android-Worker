#include "tts_transformer.h"
#include "transformer/transformer_state_internal.h"
#include "gguf_loader.h"
#include "transformer/transformer_internal.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include <algorithm>

namespace qwen3_tts {

bool transformer_internal::ops::create_tensors(TTSTransformer & self, struct gguf_context * ctx) {
    auto & impl = self.impl_;
    auto & error_msg = self.error_msg_;
    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    const auto & cfg = impl->model.config;

    const size_t ctx_size = (n_tensors + 2 * cfg.code_pred_layers) * ggml_tensor_overhead();
    struct ggml_init_params params = {
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    impl->model.ctx = ggml_init(params);
    if (!impl->model.ctx) {
        error_msg = "Failed to create GGML context";
        return false;
    }

    impl->model.layers.resize(cfg.n_layers);
    impl->model.code_pred_layers.resize(cfg.code_pred_layers);
    impl->model.code_pred_embd.resize(cfg.n_codebooks - 1);
    impl->model.code_pred_head.resize(cfg.n_codebooks - 1);

    // Optional shared QKV storage. Default off until Vulkan validation.
    const char * fuse_env = std::getenv("VOICESTUDIO_PREDICTOR_FUSED_QKV");
    const bool cpu_predictor = get_preferred_backend_type() == GGML_BACKEND_DEVICE_TYPE_CPU;
    const auto cpu_fusion_enabled = [&](const char * specific) {
        const char * value = std::getenv(specific);
        if (!value) value = std::getenv("VOICESTUDIO_PREDICTOR_CPU_FUSION");
        return cpu_predictor && value && std::strcmp(value, "1") == 0;
    };
    const bool fuse_qkv = ((fuse_env && std::strcmp(fuse_env, "1") == 0) ||
        cpu_fusion_enabled("VOICESTUDIO_PREDICTOR_CPU_QKV")) && !impl->skip_ggml_code_pred_layers;
    std::vector<ggml_tensor *> packed_qkv(cfg.code_pred_layers, nullptr);
    const int64_t q_rows = cfg.code_pred_n_attention_heads * cfg.code_pred_head_dim;
    const int64_t kv_rows = cfg.code_pred_n_key_value_heads * cfg.code_pred_head_dim;
    if (fuse_qkv) {
        for (int il = 0; il < cfg.code_pred_layers; ++il) {
            bool compatible = true;
            for (const char * suffix : {"attn_q.weight", "attn_k.weight", "attn_v.weight"}) {
                char key[128];
                std::snprintf(key, sizeof(key), "code_pred.blk.%d.%s", il, suffix);
                const int64_t idx = gguf_find_tensor(ctx, key);
                if (idx < 0) { compatible = false; break; }
                const auto t = gguf_get_tensor_type(ctx, idx);
                if (t != GGML_TYPE_F16 && t != GGML_TYPE_F32) { compatible = false; break; }
            }
            if (compatible) {
                packed_qkv[il] = ggml_new_tensor_2d(impl->model.ctx, GGML_TYPE_F32,
                    cfg.code_pred_hidden_size, q_rows + 2 * kv_rows);
                ggml_set_name(packed_qkv[il], "predictor_packed_qkv");
            }
        }
    }

    const char * ffn_env = std::getenv("VOICESTUDIO_PREDICTOR_FUSED_FFN");
    const bool fuse_ffn = ((ffn_env && std::strcmp(ffn_env, "1") == 0) ||
        cpu_fusion_enabled("VOICESTUDIO_PREDICTOR_CPU_FFN")) && !impl->skip_ggml_code_pred_layers;
    std::vector<ggml_tensor *> packed_ffn(cfg.code_pred_layers, nullptr);
    const int64_t ffn_rows = cfg.code_pred_intermediate_size;
    if (fuse_ffn) {
        for (int il = 0; il < cfg.code_pred_layers; ++il) {
            bool compatible = true;
            for (const char * suffix : {"ffn_gate.weight", "ffn_up.weight"}) {
                char key[128];
                std::snprintf(key, sizeof(key), "code_pred.blk.%d.%s", il, suffix);
                const int64_t idx = gguf_find_tensor(ctx, key);
                if (idx < 0) { compatible = false; break; }
                const auto t = gguf_get_tensor_type(ctx, idx);
                if (t != GGML_TYPE_F16 && t != GGML_TYPE_F32) { compatible = false; break; }
            }
            if (compatible) {
                packed_ffn[il] = ggml_new_tensor_2d(impl->model.ctx, GGML_TYPE_F32,
                    cfg.code_pred_hidden_size, 2 * ffn_rows);
                ggml_set_name(packed_ffn[il], "predictor_packed_ffn");
            }
        }
    }

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        enum ggml_type type = gguf_get_tensor_type(ctx, i);
        int64_t ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
        int n_dims = 0;

        if (strstr(name, "spk_enc.") || strstr(name, "tok_")) {
            continue;
        }

        if (strstr(name, "talker.text_embd.weight")) {
            ne[0] = cfg.text_embd_dim;
            ne[1] = cfg.text_vocab_size;
            n_dims = 2;
        } else if (strstr(name, "talker.text_proj.fc1.weight")) {
            ne[0] = cfg.text_embd_dim;
            ne[1] = cfg.text_embd_dim;
            n_dims = 2;
        } else if (strstr(name, "talker.text_proj.fc1.bias")) {
            ne[0] = cfg.text_embd_dim;
            n_dims = 1;
        } else if (strstr(name, "talker.text_proj.fc2.weight")) {
            ne[0] = cfg.text_embd_dim;
            ne[1] = cfg.hidden_size;
            n_dims = 2;
        } else if (strstr(name, "talker.text_proj.fc2.bias")) {
            ne[0] = cfg.hidden_size;
            n_dims = 1;
        } else if (strstr(name, "talker.codec_embd.weight")) {
            ne[0] = cfg.hidden_size;
            ne[1] = cfg.codec_vocab_size;
            n_dims = 2;
        } else if (strstr(name, "talker.codec_head.weight")) {
            ne[0] = cfg.hidden_size;
            ne[1] = cfg.codec_vocab_size;
            n_dims = 2;
        } else if (strstr(name, "talker.output_norm.weight")) {
            ne[0] = cfg.hidden_size;
            n_dims = 1;
        } else if (strstr(name, "talker.blk.")) {
            int layer_idx = -1;
            if (sscanf(name, "talker.blk.%d.", &layer_idx) == 1 &&
                layer_idx >= 0 && layer_idx < cfg.n_layers) {
                if (strstr(name, "attn_norm.weight")) {
                    ne[0] = cfg.hidden_size;
                    n_dims = 1;
                } else if (strstr(name, "attn_q_norm.weight")) {
                    ne[0] = cfg.head_dim;
                    n_dims = 1;
                } else if (strstr(name, "attn_k_norm.weight")) {
                    ne[0] = cfg.head_dim;
                    n_dims = 1;
                } else if (strstr(name, "attn_q.weight")) {
                    ne[0] = cfg.hidden_size;
                    ne[1] = cfg.n_attention_heads * cfg.head_dim;
                    n_dims = 2;
                } else if (strstr(name, "attn_k.weight")) {
                    ne[0] = cfg.hidden_size;
                    ne[1] = cfg.n_key_value_heads * cfg.head_dim;
                    n_dims = 2;
                } else if (strstr(name, "attn_v.weight")) {
                    ne[0] = cfg.hidden_size;
                    ne[1] = cfg.n_key_value_heads * cfg.head_dim;
                    n_dims = 2;
                } else if (strstr(name, "attn_output.weight")) {
                    ne[0] = cfg.n_attention_heads * cfg.head_dim;
                    ne[1] = cfg.hidden_size;
                    n_dims = 2;
                } else if (strstr(name, "ffn_norm.weight")) {
                    ne[0] = cfg.hidden_size;
                    n_dims = 1;
                } else if (strstr(name, "ffn_gate.weight")) {
                    ne[0] = cfg.hidden_size;
                    ne[1] = cfg.intermediate_size;
                    n_dims = 2;
                } else if (strstr(name, "ffn_up.weight")) {
                    ne[0] = cfg.hidden_size;
                    ne[1] = cfg.intermediate_size;
                    n_dims = 2;
                } else if (strstr(name, "ffn_down.weight")) {
                    ne[0] = cfg.intermediate_size;
                    ne[1] = cfg.hidden_size;
                    n_dims = 2;
                } else {
                    continue;
                }
            } else {
                continue;
            }
        } else if (strstr(name, "code_pred.small_to_mtp.weight") || strstr(name, "code_pred.mtp_proj.weight")) {
            ne[0] = cfg.hidden_size;
            ne[1] = cfg.code_pred_hidden_size;
            n_dims = 2;
        } else if (strstr(name, "code_pred.small_to_mtp.bias") || strstr(name, "code_pred.mtp_proj.bias")) {
            ne[0] = cfg.code_pred_hidden_size;
            n_dims = 1;
        } else if (strstr(name, "code_pred.blk.")) {
            if (impl->skip_ggml_code_pred_layers) {
                continue;
            }
            int layer_idx = -1;
            if (sscanf(name, "code_pred.blk.%d.", &layer_idx) == 1 &&
                layer_idx >= 0 && layer_idx < cfg.code_pred_layers) {
                if (strstr(name, "attn_norm.weight")) {
                    ne[0] = cfg.code_pred_hidden_size;
                    n_dims = 1;
                } else if (strstr(name, "attn_q_norm.weight")) {
                    ne[0] = cfg.code_pred_head_dim;
                    n_dims = 1;
                } else if (strstr(name, "attn_k_norm.weight")) {
                    ne[0] = cfg.code_pred_head_dim;
                    n_dims = 1;
                } else if (strstr(name, "attn_q.weight")) {
                    ne[0] = cfg.code_pred_hidden_size;
                    ne[1] = cfg.code_pred_n_attention_heads * cfg.code_pred_head_dim;
                    n_dims = 2;
                } else if (strstr(name, "attn_k.weight")) {
                    ne[0] = cfg.code_pred_hidden_size;
                    ne[1] = cfg.code_pred_n_key_value_heads * cfg.code_pred_head_dim;
                    n_dims = 2;
                } else if (strstr(name, "attn_v.weight")) {
                    ne[0] = cfg.code_pred_hidden_size;
                    ne[1] = cfg.code_pred_n_key_value_heads * cfg.code_pred_head_dim;
                    n_dims = 2;
                } else if (strstr(name, "attn_output.weight")) {
                    ne[0] = cfg.code_pred_n_attention_heads * cfg.code_pred_head_dim;
                    ne[1] = cfg.code_pred_hidden_size;
                    n_dims = 2;
                } else if (strstr(name, "ffn_norm.weight")) {
                    ne[0] = cfg.code_pred_hidden_size;
                    n_dims = 1;
                } else if (strstr(name, "ffn_gate.weight")) {
                    ne[0] = cfg.code_pred_hidden_size;
                    ne[1] = cfg.code_pred_intermediate_size;
                    n_dims = 2;
                } else if (strstr(name, "ffn_up.weight")) {
                    ne[0] = cfg.code_pred_hidden_size;
                    ne[1] = cfg.code_pred_intermediate_size;
                    n_dims = 2;
                } else if (strstr(name, "ffn_down.weight")) {
                    ne[0] = cfg.code_pred_intermediate_size;
                    ne[1] = cfg.code_pred_hidden_size;
                    n_dims = 2;
                } else {
                    continue;
                }
            } else {
                continue;
            }
        } else if (strstr(name, "code_pred.codec_embd.")) {
            int cb_idx = -1;
            if (sscanf(name, "code_pred.codec_embd.%d.weight", &cb_idx) == 1 &&
                cb_idx >= 0 && cb_idx < cfg.n_codebooks - 1) {
                ne[0] = cfg.hidden_size;
                ne[1] = cfg.code_pred_vocab_size;
                n_dims = 2;
            } else {
                continue;
            }
        } else if (strstr(name, "code_pred.lm_head.")) {
            if (impl->skip_ggml_code_pred_layers) {
                continue;
            }
            int cb_idx = -1;
            if (sscanf(name, "code_pred.lm_head.%d.weight", &cb_idx) == 1 &&
                cb_idx >= 0 && cb_idx < cfg.n_codebooks - 1) {
                ne[0] = cfg.code_pred_hidden_size;
                ne[1] = cfg.code_pred_vocab_size;
                n_dims = 2;
            } else {
                continue;
            }
        } else if (strstr(name, "code_pred.output_norm.weight")) {
            if (impl->skip_ggml_code_pred_layers) {
                continue;
            }
            ne[0] = cfg.code_pred_hidden_size;
            n_dims = 1;
        } else {
            continue;
        }

        // Preserve the on-disk FP16 values exactly while avoiding FP16 predictor matmul kernels.
        if (type == GGML_TYPE_F16 && strncmp(name, "code_pred.", 10) == 0) {
            type = GGML_TYPE_F32;
        }
        struct ggml_tensor * tensor = nullptr;
        int packed_layer = -1;
        if (fuse_qkv && type == GGML_TYPE_F32 &&
            sscanf(name, "code_pred.blk.%d.", &packed_layer) == 1 &&
            packed_layer >= 0 && packed_layer < cfg.code_pred_layers &&
            packed_qkv[packed_layer]) {
            auto * packed = packed_qkv[packed_layer];
            int64_t row_offset = -1;
            if (strstr(name, "attn_q.weight")) row_offset = 0;
            else if (strstr(name, "attn_k.weight")) row_offset = q_rows;
            else if (strstr(name, "attn_v.weight")) row_offset = q_rows + kv_rows;
            if (row_offset >= 0) {
                tensor = ggml_view_2d(impl->model.ctx, packed, ne[0], ne[1],
                    packed->nb[1], row_offset * packed->nb[1]);
            }
        }
        if (!tensor && fuse_ffn && type == GGML_TYPE_F32 &&
            sscanf(name, "code_pred.blk.%d.", &packed_layer) == 1 &&
            packed_layer >= 0 && packed_layer < cfg.code_pred_layers &&
            packed_ffn[packed_layer]) {
            auto * packed = packed_ffn[packed_layer];
            int64_t row_offset = -1;
            if (strstr(name, "ffn_gate.weight")) row_offset = 0;
            else if (strstr(name, "ffn_up.weight")) row_offset = ffn_rows;
            if (row_offset >= 0) {
                tensor = ggml_view_2d(impl->model.ctx, packed, ne[0], ne[1],
                    packed->nb[1], row_offset * packed->nb[1]);
            }
        }
        if (!tensor) tensor = ggml_new_tensor(impl->model.ctx, type, n_dims, ne);
        if (!tensor) {
            error_msg = "Failed to create tensor: " + std::string(name);
            return false;
        }
        ggml_set_name(tensor, name);
        if (strstr(name, "talker.codec_embd.weight") || strstr(name, "talker.codec_head.weight")) {
            fprintf(stderr, "[A2-TENSOR] name=%s type=%s shape=%lldx%lld bytes=%zu\n",
                    name, ggml_type_name(tensor->type),
                    (long long) tensor->ne[0], (long long) tensor->ne[1],
                    ggml_nbytes(tensor));
        }
        impl->model.tensors[name] = tensor;

        if (strstr(name, "talker.text_embd.weight")) {
            impl->model.text_embd = tensor;
        } else if (strstr(name, "talker.text_proj.fc1.weight")) {
            impl->model.text_proj_fc1 = tensor;
        } else if (strstr(name, "talker.text_proj.fc1.bias")) {
            impl->model.text_proj_fc1_bias = tensor;
        } else if (strstr(name, "talker.text_proj.fc2.weight")) {
            impl->model.text_proj_fc2 = tensor;
        } else if (strstr(name, "talker.text_proj.fc2.bias")) {
            impl->model.text_proj_fc2_bias = tensor;
        } else if (strstr(name, "talker.codec_embd.weight")) {
            impl->model.codec_embd = tensor;
        } else if (strstr(name, "talker.codec_head.weight")) {
            impl->model.codec_head = tensor;
        } else if (strstr(name, "talker.output_norm.weight")) {
            impl->model.output_norm = tensor;
        } else if (strstr(name, "talker.blk.")) {
            int layer_idx = -1;
            sscanf(name, "talker.blk.%d.", &layer_idx);
            if (layer_idx >= 0 && layer_idx < cfg.n_layers) {
                auto & layer = impl->model.layers[layer_idx];
                if (strstr(name, "attn_norm.weight")) layer.attn_norm = tensor;
                else if (strstr(name, "attn_q_norm.weight")) layer.attn_q_norm = tensor;
                else if (strstr(name, "attn_k_norm.weight")) layer.attn_k_norm = tensor;
                else if (strstr(name, "attn_q.weight")) layer.attn_q = tensor;
                else if (strstr(name, "attn_k.weight")) layer.attn_k = tensor;
                else if (strstr(name, "attn_v.weight")) layer.attn_v = tensor;
                else if (strstr(name, "attn_output.weight")) layer.attn_output = tensor;
                else if (strstr(name, "ffn_norm.weight")) layer.ffn_norm = tensor;
                else if (strstr(name, "ffn_gate.weight")) layer.ffn_gate = tensor;
                else if (strstr(name, "ffn_up.weight")) layer.ffn_up = tensor;
                else if (strstr(name, "ffn_down.weight")) layer.ffn_down = tensor;
            }
        } else if (strstr(name, "code_pred.small_to_mtp.weight") || strstr(name, "code_pred.mtp_proj.weight")) {
            impl->model.code_pred_small_to_mtp_weight = tensor;
        } else if (strstr(name, "code_pred.small_to_mtp.bias") || strstr(name, "code_pred.mtp_proj.bias")) {
            impl->model.code_pred_small_to_mtp_bias = tensor;
        } else if (strstr(name, "code_pred.blk.")) {
            int layer_idx = -1;
            sscanf(name, "code_pred.blk.%d.", &layer_idx);
            if (layer_idx >= 0 && layer_idx < cfg.code_pred_layers) {
                auto & layer = impl->model.code_pred_layers[layer_idx];
                if (strstr(name, "attn_norm.weight")) layer.attn_norm = tensor;
                else if (strstr(name, "attn_q_norm.weight")) layer.attn_q_norm = tensor;
                else if (strstr(name, "attn_k_norm.weight")) layer.attn_k_norm = tensor;
                else if (strstr(name, "attn_q.weight")) layer.attn_q = tensor;
                else if (strstr(name, "attn_k.weight")) layer.attn_k = tensor;
                else if (strstr(name, "attn_v.weight")) layer.attn_v = tensor;
                else if (strstr(name, "attn_output.weight")) layer.attn_output = tensor;
                else if (strstr(name, "ffn_norm.weight")) layer.ffn_norm = tensor;
                else if (strstr(name, "ffn_gate.weight")) layer.ffn_gate = tensor;
                else if (strstr(name, "ffn_up.weight")) layer.ffn_up = tensor;
                else if (strstr(name, "ffn_down.weight")) layer.ffn_down = tensor;
            }
        } else if (strstr(name, "code_pred.codec_embd.")) {
            int cb_idx = -1;
            sscanf(name, "code_pred.codec_embd.%d.weight", &cb_idx);
            if (cb_idx >= 0 && cb_idx < cfg.n_codebooks - 1) {
                impl->model.code_pred_embd[cb_idx] = tensor;
            }
        } else if (strstr(name, "code_pred.lm_head.")) {
            int cb_idx = -1;
            sscanf(name, "code_pred.lm_head.%d.weight", &cb_idx);
            if (cb_idx >= 0 && cb_idx < cfg.n_codebooks - 1) {
                impl->model.code_pred_head[cb_idx] = tensor;
            }
        } else if (strstr(name, "code_pred.output_norm.weight")) {
            impl->model.code_pred_output_norm = tensor;
        }
    }

    return true;
}

bool transformer_internal::ops::load_tensor_data(TTSTransformer & self, const std::string & path, struct gguf_context * ctx) {
    auto & impl = self.impl_;
    auto & error_msg = self.error_msg_;
    ggml_backend_t backend = init_preferred_backend("TTSTransformer", &error_msg);
    if (!backend) {
        return false;
    }

    impl->model.buffer = ggml_backend_alloc_ctx_tensors(impl->model.ctx, backend);
    if (!impl->model.buffer) {
        error_msg = "Failed to allocate tensor buffer";
        release_preferred_backend(backend);
        return false;
    }

    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        error_msg = "Failed to open file for reading: " + path;
        release_preferred_backend(backend);
        return false;
    }

    const size_t data_offset = gguf_get_data_offset(ctx);
    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    std::vector<uint8_t> read_buf;
    const bool device_buffer = !ggml_backend_buffer_is_host(impl->model.buffer);
    auto upload = [&](ggml_tensor * tensor, const void * src, size_t bytes) -> bool {
        // Upload through the owning tensor to avoid backend-specific view offset handling.
        ggml_tensor * target = tensor->view_src ? tensor->view_src : tensor;
        const size_t base = tensor->view_src ? tensor->view_offs : 0;
        if (base > ggml_nbytes(target) || bytes > ggml_nbytes(target) - base ||
            bytes != ggml_nbytes(tensor)) {
            error_msg = "Invalid transformer weight upload range: " + std::string(ggml_get_name(tensor));
            return false;
        }
        if (!device_buffer) {
            ggml_backend_tensor_set(target, src, base, bytes);
            return true;
        }
        constexpr size_t block = 64 * 1024;
        const auto * data = static_cast<const uint8_t *>(src);
        std::vector<uint8_t> check(block);
        for (size_t pos = 0; pos < bytes; pos += block) {
            const size_t len = std::min(block, bytes - pos);
            ggml_backend_tensor_set(target, data + pos, base + pos, len);
            ggml_backend_synchronize(backend);
            ggml_backend_tensor_get(target, check.data(), base + pos, len);
            if (memcmp(data + pos, check.data(), len) != 0) {
                error_msg = "Transformer device weight verification failed: " +
                    std::string(ggml_get_name(tensor)) + " offset=" + std::to_string(pos);
                return false;
            }
        }
        return true;
    };

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        size_t offset = gguf_get_tensor_offset(ctx, i);

        auto it = impl->model.tensors.find(name);
        if (it == impl->model.tensors.end()) {
            continue;
        }

        struct ggml_tensor * tensor = it->second;
        const size_t dst_bytes = ggml_nbytes(tensor);
        const bool promote = gguf_get_tensor_type(ctx, i) == GGML_TYPE_F16 && tensor->type == GGML_TYPE_F32;
        const size_t nbytes = promote ? dst_bytes / 2 : dst_bytes;

        if (gguf_get_tensor_size(ctx, i) != nbytes) {
            error_msg = "GGUF tensor byte size mismatch: " + std::string(name);
            fclose(f);
            release_preferred_backend(backend);
            return false;
        }
        read_buf.resize(nbytes);

#ifdef _WIN32
        if (_fseeki64(f, (int64_t) data_offset + (int64_t) offset, SEEK_SET) != 0) {
#else
        if (fseek(f, data_offset + offset, SEEK_SET) != 0) {
#endif
            error_msg = "Failed to seek to tensor data: " + std::string(name);
            fclose(f);
            release_preferred_backend(backend);
            return false;
        }

        if (fread(read_buf.data(), 1, nbytes, f) != nbytes) {
            error_msg = "Failed to read tensor data: " + std::string(name);
            fclose(f);
            release_preferred_backend(backend);
            return false;
        }

        if (promote) {
            std::vector<float> converted(nbytes / sizeof(ggml_fp16_t));
            for (size_t j = 0; j < converted.size(); ++j) {
                ggml_fp16_t half;
                memcpy(&half, read_buf.data() + j * sizeof(half), sizeof(half));
                converted[j] = ggml_fp16_to_fp32(half);
                if (!std::isfinite(converted[j])) {
                    error_msg = "A2.9.6: nonfinite FP16 source weight: " + std::string(name) + " index " + std::to_string(j);
                    fclose(f);
                    release_preferred_backend(backend);
                    return false;
                }
            }
            if (!upload(tensor, converted.data(), dst_bytes)) {
                fclose(f);
                release_preferred_backend(backend);
                return false;
            }
        } else {
            if (!upload(tensor, read_buf.data(), nbytes)) {
                fclose(f);
                release_preferred_backend(backend);
                return false;
            }
        }
    }

    fclose(f);
    if (device_buffer) ggml_backend_synchronize(backend);
    release_preferred_backend(backend);

    return true;
}

} // namespace qwen3_tts
