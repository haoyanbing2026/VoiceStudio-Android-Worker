#include "gguf_loader.h"
#include "audio_tokenizer_decoder.h"
#include "decoder/decoder_state_internal.h"
#include "ggml-impl.h" // pinned GGML internal graph view API
#include "ggml-alloc.h"  // ggml_backend_alloc_ctx_tensors_from_buft

#include <chrono>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <unistd.h>

namespace qwen3_tts {

namespace {

int64_t now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        clock::now().time_since_epoch()).count();
}

void decoder_stage(const char * stage, int frames) {
    const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE");
    if (!path || !*path) return;
    FILE * f = std::fopen(path, "a");
    if (f) {
        std::fprintf(f, "%lld %s %d\n", (long long)now_ms(), stage, frames);
        std::fflush(f); fsync(fileno(f)); std::fclose(f);
    }
}

bool backend_requires_decode_graph_rebuild(ggml_backend_t backend) {
    ggml_backend_dev_t device = backend ? ggml_backend_get_device(backend) : nullptr;
    return device && ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU;
}

} // namespace

bool AudioTokenizerDecoder::decode(const int32_t * codes, int32_t n_frames,
                                    std::vector<float> & samples) {
    auto & model = impl_->model;
    auto & state = impl_->state;
    auto & error_msg = impl_->error_msg;
    auto & codebook_input_bufs = impl_->codebook_input_bufs;
    auto & positions_buf = impl_->positions_buf;
    auto & timing = impl_->last_timing;

    timing = {};
    timing.n_frames = n_frames;
    const int64_t t_total_start = now_ms();

    if (!model.ctx) {
        error_msg = "Model not loaded";
        return false;
    }

    // Restore the configured baseline on every exit, including early errors.
    struct A221ThreadRestore {
        ggml_backend_t backend = nullptr;
        ggml_backend_set_n_threads_t setter = nullptr;
        int baseline = 0;
        ~A221ThreadRestore() {
            if (backend && setter) setter(backend, baseline);
        }
    } thread_restore;

    // A2.21: opt-in decoder-local CPU thread override, including Vulkan fallback.
    // Default leaves the existing backend configuration untouched.
    if (const char * value = std::getenv("VOICESTUDIO_DECODER_THREADS")) {
        char * end = nullptr;
        const long threads = std::strtol(value, &end, 10);
        if (end != value && *end == '\0' && threads >= 1 && threads <= 64) {
            ggml_backend_t cpu = state.backend_cpu ? state.backend_cpu : state.backend;
            auto dev = cpu ? ggml_backend_get_device(cpu) : nullptr;
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                auto reg = ggml_backend_dev_backend_reg(dev);
                auto setter = reg ? (ggml_backend_set_n_threads_t)
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads") : nullptr;
                if (setter) {
                    thread_restore.backend = cpu;
                    thread_restore.setter = setter;
                    thread_restore.baseline = get_cpu_thread_count();
                    setter(cpu, (int)threads);
                    decoder_stage("A221_DECODER_THREADS_SET", (int)threads);
                } else {
                    decoder_stage("A221_DECODER_THREADS_UNSUPPORTED", (int)threads);
                }
            }
        }
    }

    const auto & cfg = model.config;

    if (std::getenv("VOICESTUDIO_DECODER_NUMERIC_PROBE")) {
        auto inspect_weight = [&](const char * name, ggml_tensor * t) -> bool {
            if (!t || !t->buffer || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
                decoder_stage("VQ_WEIGHT_LAYOUT_INVALID", 0);
                return false;
            }
            const size_t count=(size_t)ggml_nelements(t);
            if (!count || count>67108864 || ggml_nbytes(t)!=count*sizeof(float)) return false;
            const char * path=std::getenv("VOICESTUDIO_DECODER_TRACE");
            auto log=[&](const char * phase, size_t bad, double peak, double rms, uint64_t hash) {
                if (!path || !*path) return;
                FILE * f=std::fopen(path,"a");
                if (!f) return;
                std::fprintf(f,"%lld VQ_WEIGHT_%s %s count=%zu bad=%zu peak=%.9g rms=%.9g hash=%016llx host=%d\n",
                    (long long)now_ms(),phase,name,count,bad,peak,rms,(unsigned long long)hash,
                    (int)ggml_backend_buffer_is_host(t->buffer));
                std::fflush(f); fsync(fileno(f)); std::fclose(f);
            };
            log("BEGIN",0,0,0,0);
            std::vector<float> values(16384);
            size_t bad=0; double peak=0,sumsq=0;
            uint64_t hash=14695981039346656037ULL;
            for(size_t off=0;off<count;off+=values.size()) {
                size_t n=std::min(values.size(),count-off);
                ggml_backend_tensor_get(t,values.data(),off*sizeof(float),n*sizeof(float));
                const auto * raw=reinterpret_cast<const unsigned char *>(values.data());
                for(size_t j=0;j<n*sizeof(float);++j) {hash^=raw[j];hash*=1099511628211ULL;}
                for(size_t j=0;j<n;++j) {
                    double v=values[j];
                    if(!std::isfinite(v)) ++bad;
                    else {peak=std::max(peak,std::abs(v));sumsq+=v*v;}
                }
            }
            log("END",bad,peak,count>bad?std::sqrt(sumsq/(count-bad)):0,hash);
            return bad==0;
        };
        bool valid=inspect_weight("vq_first_codebook",model.vq_first_codebook);
        valid=inspect_weight("vq_first_output_proj",model.vq_first_output_proj)&&valid;
        valid=inspect_weight("vq_rest_output_proj",model.vq_rest_output_proj)&&valid;
        for(int cb=0;cb<15;++cb) {
            char name[64]; std::snprintf(name,sizeof(name),"vq_rest_codebook_%02d",cb);
            valid=inspect_weight(name,model.vq_rest_codebook[cb])&&valid;
        }
        if(!valid) {error_msg="VQ loaded weight validation failed";return false;}
    }
    // Graph B consumes an explicit GPU snapshot, never an uninitialized latent.
    // Reject direct entry until the two-stage handoff is wired.
    if (const char * stage = std::getenv("VOICESTUDIO_DECODER_DEC0_ONLY");
        stage && std::strcmp(stage, "1") == 0) {
        samples.clear();
        error_msg = "Standalone DEC0 requires a verified Graph A GPU snapshot";
        decoder_stage("A274_DEC0_HANDOFF_REQUIRED", n_frames);
        return false;
    }
    // A2.27.9: the two-stage handoff is valid only when graph A stops at
    // Upsample. Never silently run the normal audio graph under this flag.
    if (const char * handoff_mode = std::getenv("VOICESTUDIO_DECODER_GRAPH_B_HANDOFF");
        handoff_mode && std::strcmp(handoff_mode, "1") == 0) {
        const char * graph_a_mode = std::getenv("VOICESTUDIO_DECODER_UPSAMPLE_ONLY");
        if (!graph_a_mode || std::strcmp(graph_a_mode, "1") != 0) {
            samples.clear();
            error_msg = "Graph B handoff requires Upsample-only Graph A";
            decoder_stage("A279_HANDOFF_CONFIGURATION_INVALID", n_frames);
            return false;
        }
    }
    decoder_stage("GRAPH_BUILD_BEGIN", n_frames);
    if (!decoder_internal::ops::ensure_cached_decode_graph(*this, n_frames)) {
        return false;
    }

    decoder_stage("GRAPH_BUILD_END", n_frames);
    struct ggml_cgraph * gf = state.decode_graph;

    const char * graph_a_stage = std::getenv("VOICESTUDIO_DECODER_UPSAMPLE_ONLY");
    const bool graph_a_gpu_output = graph_a_stage && std::strcmp(graph_a_stage, "1") == 0 && state.backend_cpu;
    if (state.backend_cpu) {
        auto * output = state.decode_audio_tensor;
        if (!output || (graph_a_gpu_output ?
            (output->op != GGML_OP_ADD || output->view_src) :
            output->op != GGML_OP_DUP)) {
            error_msg = "Missing independent decoder readback node";
            return false;
        }
        // Experimental single-op-family CPU placement. Default is automatic.
        // Only materialized compute nodes are eligible; preserve view ownership.
        const char * family = std::getenv("VOICESTUDIO_DECODER_CPU_OP");
        int selected = 0;
        if (family && *family &&
            (std::strcmp(family, "MUL_MAT") == 0 ||
             std::strcmp(family, "IM2COL") == 0 ||
             std::strcmp(family, "CONV_TRANSPOSE_1D") == 0)) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                auto * node = ggml_graph_node(gf, i);
                if (node == output || node->view_src || node->buffer ||
                    std::strcmp(ggml_op_name(node->op), family) != 0) continue;
                if (!ggml_backend_supports_op(state.backend_cpu, node)) continue;
                ggml_backend_sched_set_tensor_backend(state.sched, node, state.backend_cpu);
                ++selected;
            }
            decoder_stage("A221_CPU_OP_PINNED", selected);
        }
        ggml_backend_sched_set_tensor_backend(state.sched, output,
            graph_a_gpu_output ? state.backend : state.backend_cpu);
        decoder_stage(graph_a_gpu_output ? "A282_OUTPUT_GPU_ASSIGNED" : "OUTPUT_HOST_ASSIGNED", n_frames);
    }
    const int64_t t_alloc_start = now_ms();
    decoder_stage("GRAPH_ALLOC_BEGIN", n_frames);
    if (!ggml_backend_sched_alloc_graph(state.sched, gf)) {
        error_msg = "Failed to allocate graph";
        return false;
    }
    decoder_stage("GRAPH_ALLOC_END", n_frames);
    if (std::getenv("VOICESTUDIO_DECODER_NUMERIC_PROBE")) {
        const char * path=std::getenv("VOICESTUDIO_DECODER_TRACE");
        FILE * f=path && *path ? std::fopen(path,"a") : nullptr;
        if(f) {
            for(int i=0;i<ggml_graph_n_nodes(gf);++i) {
                auto * t=ggml_graph_node(gf,i);
                if(!(t->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
                auto assigned=ggml_backend_sched_get_tensor_backend(state.sched,t);
                std::fprintf(f,"SCHED_NODE %s op=%s assigned=%s primary_support=%d cpu_support=%d\n",
                    t->name,ggml_op_name(t->op),assigned?ggml_backend_name(assigned):"UNASSIGNED",
                    (int)ggml_backend_supports_op(state.backend,t),
                    state.backend_cpu?(int)ggml_backend_supports_op(state.backend_cpu,t):-1);
            }
            std::fflush(f); fsync(fileno(f)); std::fclose(f);
        }
    }
    if (state.backend_cpu) {
        int gpu_nodes = 0, cpu_nodes = 0, other_nodes = 0;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            auto * node = ggml_graph_node(gf, i);
            auto backend = ggml_backend_sched_get_tensor_backend(state.sched, node);
            if (backend == state.backend) ++gpu_nodes;
            else if (backend == state.backend_cpu) ++cpu_nodes;
            else ++other_nodes;
        }
        decoder_stage("GRAPH_GPU_NODES", gpu_nodes);
        decoder_stage("GRAPH_CPU_NODES", cpu_nodes);
        decoder_stage("GRAPH_OTHER_NODES", other_nodes);
        if (!state.decode_audio_tensor->buffer ||
            (graph_a_gpu_output ?
                ggml_backend_sched_get_tensor_backend(state.sched, state.decode_audio_tensor) != state.backend :
                !ggml_backend_buffer_is_host(state.decode_audio_tensor->buffer))) {
            error_msg = "Decoder readback output is not host accessible";
            decoder_stage("OUTPUT_HOST_BUFFER_INVALID", n_frames);
            ggml_backend_sched_reset(state.sched);
            return false;
        }
        decoder_stage(graph_a_gpu_output ? "A282_OUTPUT_GPU_VALID" : "OUTPUT_HOST_BUFFER_VALID", n_frames);
    }
    timing.graph_alloc_ms = now_ms() - t_alloc_start;

    // A2.21.2: metadata-only operator placement and cross-backend dependencies.
    // No tensor readback, graph mutation or additional GPU synchronization.
    if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
        if (*path) {
            unsigned counts[GGML_OP_COUNT][3] = {};
            unsigned cpu_supported_primary[GGML_OP_COUNT] = {};
            unsigned cpu_unsupported_primary[GGML_OP_COUNT] = {};
            unsigned long long bytes[GGML_OP_COUNT][3] = {};
            unsigned long long cross_edges = 0, cross_bytes = 0;
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                auto * t = ggml_graph_node(gf, i);
                auto backend = ggml_backend_sched_get_tensor_backend(state.sched, t);
                auto dev = backend ? ggml_backend_get_device(backend) : nullptr;
                int kind = !dev ? 2 : ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU ? 0 : 1;
                int op = (int)t->op;
                if (op >= 0 && op < GGML_OP_COUNT) {
                    ++counts[op][kind];
                    bytes[op][kind] += ggml_nbytes(t);
                    if (kind == 0 && state.backend_cpu && backend == state.backend_cpu) {
                        if (ggml_backend_supports_op(state.backend, t)) ++cpu_supported_primary[op];
                        else ++cpu_unsupported_primary[op];
                    }
                }
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    auto * src = t->src[j];
                    if (!src) continue;
                    auto source = ggml_backend_sched_get_tensor_backend(state.sched, src);
                    if (source && backend && source != backend) {
                        ++cross_edges;
                        cross_bytes += ggml_nbytes(src);
                    }
                }
            }
            if (FILE * f = std::fopen(path, "a")) {
                auto primary_dev = ggml_backend_get_device(state.backend);
                if (primary_dev) {
                    size_t free_bytes = 0, total_bytes = 0;
                    ggml_backend_dev_memory(primary_dev, &free_bytes, &total_bytes);
                    auto buft = ggml_backend_get_default_buffer_type(state.backend);
                    std::fprintf(f, "A223_DEVICE name=%s description=%s free_bytes=%zu total_bytes=%zu allocator_block_limit=%zu\n",
                        ggml_backend_name(state.backend), ggml_backend_dev_description(primary_dev),
                        free_bytes, total_bytes, ggml_backend_buft_get_max_size(buft));
                    unsigned unsupported = 0;
                    size_t largest = 0;
                    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                        auto * t = ggml_graph_node(gf, i);
                        if (ggml_backend_sched_get_tensor_backend(state.sched, t) != state.backend) continue;
                        largest = std::max(largest, ggml_nbytes(t));
                        for (int j = 0; j < GGML_MAX_SRC; ++j)
                            if (t->src[j]) largest = std::max(largest, ggml_nbytes(t->src[j]));
                        if (!ggml_backend_supports_op(state.backend, t)) {
                            ++unsupported;
                            std::fprintf(f, "A223_UNSUPPORTED_ASSIGNED index=%d op=%s name=%s bytes=%zu\n",
                                i, ggml_op_name(t->op), t->name, ggml_nbytes(t));
                        }
                    }
                    // Rank unique tensor objects by logical byte span, not allocation cost.
                    struct LargeTensor { const ggml_tensor * t; int node; int source; };
                    std::vector<LargeTensor> large;
                    auto collect = [&](const ggml_tensor * t, int node, int source) {
                        if (!t || ggml_nbytes(t) < 16u * 1024u * 1024u) return;
                        for (const auto & e : large) if (e.t == t) return;
                        large.push_back({t, node, source});
                    };
                    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                        auto * t = ggml_graph_node(gf, i);
                        if (ggml_backend_sched_get_tensor_backend(state.sched, t) != state.backend) continue;
                        collect(t, i, -1);
                        for (int j = 0; j < GGML_MAX_SRC; ++j) collect(t->src[j], i, j);
                    }
                    std::sort(large.begin(), large.end(), [](const LargeTensor & a, const LargeTensor & b) {
                        return ggml_nbytes(a.t) > ggml_nbytes(b.t);
                    });
                    std::fprintf(f, "A223_LARGE_TENSORS count=%zu threshold_bytes=16777216\n", large.size());
                    for (size_t k = 0; k < std::min<size_t>(large.size(), 24); ++k) {
                        const auto & e = large[k];
                        const auto * t = e.t;
                        std::fprintf(f, "A223_LARGE_TENSOR rank=%zu node=%d source=%d consumer=%s op=%s name=%s type=%s bytes=%zu shape=%lld,%lld,%lld,%lld view=%d contiguous=%d\n",
                            k+1, e.node, e.source, ggml_op_name(ggml_graph_node(gf,e.node)->op),
                            ggml_op_name(t->op), t->name, ggml_type_name(t->type), ggml_nbytes(t),
                            (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
                            int(t->view_src != nullptr), int(ggml_is_contiguous(t)));
                    }
                    std::fprintf(f, "A223_DEVICE_GRAPH largest_tensor_bytes=%zu unsupported_assigned=%u\n", largest, unsupported);
                    std::fflush(f); fsync(fileno(f));
                }
                std::fprintf(f, "A221_DECODER_SCHED splits=%d copy_slots=%d backends=%d\n",
                    ggml_backend_sched_get_n_splits(state.sched),
                    ggml_backend_sched_get_n_copies(state.sched),
                    ggml_backend_sched_get_n_backends(state.sched));
                for (int b = 0; b < ggml_backend_sched_get_n_backends(state.sched); ++b) {
                    auto backend = ggml_backend_sched_get_backend(state.sched, b);
                    std::fprintf(f, "A221_DECODER_BUFFER backend=%s reserved_bytes=%zu\n",
                        ggml_backend_name(backend),
                        ggml_backend_sched_get_buffer_size(state.sched, backend));
                }
                std::fprintf(f, "A221_DECODER_GRAPH frames=%d nodes=%d cross_edges=%llu logical_cross_bytes=%llu\n",
                    n_frames, ggml_graph_n_nodes(gf), cross_edges, cross_bytes);
                for (int op = 0; op < GGML_OP_COUNT; ++op) {
                    if (!(counts[op][0] || counts[op][1] || counts[op][2])) continue;
                    std::fprintf(f, "A221_DECODER_OP %s cpu=%u noncpu=%u unknown=%u cpu_output_bytes=%llu noncpu_output_bytes=%llu unknown_output_bytes=%llu\n",
                        ggml_op_name((ggml_op)op), counts[op][0], counts[op][1], counts[op][2],
                        bytes[op][0], bytes[op][1], bytes[op][2]);
                    if (cpu_supported_primary[op] || cpu_unsupported_primary[op])
                        std::fprintf(f, "A221_DECODER_FALLBACK %s primary_supported=%u primary_unsupported=%u\n",
                            ggml_op_name((ggml_op)op), cpu_supported_primary[op], cpu_unsupported_primary[op]);
                }
                std::fclose(f);
            }
        }
    }


    decoder_stage("INPUT_UPLOAD_BEGIN", n_frames);
    const int64_t t_upload_start = now_ms();
    if ((int32_t) codebook_input_bufs.size() != cfg.n_codebooks) {
        codebook_input_bufs.assign(cfg.n_codebooks, {});
    }
    for (int cb = 0; cb < cfg.n_codebooks; ++cb) {
        codebook_input_bufs[cb].resize(n_frames);
    }

    for (int f = 0; f < n_frames; ++f) {
        const int32_t * frame_codes = codes + (size_t) f * cfg.n_codebooks;
        for (int cb = 0; cb < cfg.n_codebooks; ++cb) {
            codebook_input_bufs[cb][f] = frame_codes[cb];
        }
    }

    for (int cb = 0; cb < cfg.n_codebooks; ++cb) {
        ggml_backend_tensor_set(state.decode_code_tensors[cb], codebook_input_bufs[cb].data(), 0,
                                (size_t) n_frames * sizeof(int32_t));
    }

    if ((int32_t) positions_buf.size() != n_frames) {
        positions_buf.resize(n_frames);
        for (int i = 0; i < n_frames; ++i) {
            positions_buf[i] = i;
        }
    }
    if (state.decode_positions_tensor) {
        ggml_backend_tensor_set(state.decode_positions_tensor, positions_buf.data(), 0,
                                (size_t) n_frames * sizeof(int32_t));
    }
    if (std::getenv("VOICESTUDIO_DECODER_NUMERIC_PROBE")) {
        ggml_backend_sched_synchronize(state.sched);
        std::vector<int32_t> actual(n_frames);
        for (int cb=0; cb<cfg.n_codebooks; ++cb) {
            decoder_stage("CODEBOOK_READ_BEGIN", cb);
            ggml_backend_tensor_get(state.decode_code_tensors[cb], actual.data(), 0,
                                    actual.size()*sizeof(int32_t));
            int mismatch=0;
            for(int j=0;j<n_frames;++j)
                if(actual[j]!=codebook_input_bufs[cb][j]) ++mismatch;
            decoder_stage("CODEBOOK_READ_END", cb);
            decoder_stage("CODEBOOK_MISMATCH", mismatch);
            if(mismatch) {
                error_msg="Codec input upload mismatch";
                ggml_backend_sched_reset(state.sched);
                return false;
            }
        }
    }
    if (const char * mode = std::getenv("VOICESTUDIO_DEC0_CONCAT_PAD");
        mode && std::strcmp(mode, "1") == 0) {
        auto * zero = ggml_graph_get_tensor(gf, "dec0_zero_prefix");
        auto * concat = ggml_graph_get_tensor(gf, "dec0_isolate_concat");
        if (!zero || !concat || !zero->buffer || !concat->buffer ||
            zero->type != GGML_TYPE_F32 || zero->ne[0] != 6 ||
            !ggml_is_contiguous(zero) || concat->op != GGML_OP_CONCAT ||
            ggml_backend_sched_get_tensor_backend(state.sched, concat) != state.backend ||
            !state.backend_cpu) {
            error_msg = "DEC0 concat diagnostic graph or GPU placement invalid";
            decoder_stage("A263_CONCAT_INVALID", n_frames);
            ggml_backend_sched_reset(state.sched);
            return false;
        }
        std::vector<unsigned char> zeros(ggml_nbytes(zero), 0);
        ggml_backend_tensor_set(zero, zeros.data(), 0, zeros.size());
        ggml_backend_sched_synchronize(state.sched);
        std::vector<unsigned char> actual(zeros.size(), 255);
        ggml_backend_tensor_get(zero, actual.data(), 0, actual.size());
        if (actual != zeros) {
            error_msg = "DEC0 zero prefix readback mismatch";
            decoder_stage("A263_ZERO_MISMATCH", n_frames);
            ggml_backend_sched_reset(state.sched);
            return false;
        }
        decoder_stage("A263_ZERO_VERIFIED_BYTES", static_cast<int>(zeros.size()));
        decoder_stage("A263_CONCAT_PRIMARY_ASSIGNED", n_frames);
    }
    decoder_stage("INPUT_UPLOAD_END", n_frames);
    timing.input_upload_ms = now_ms() - t_upload_start;

    const int64_t t_compute_start = now_ms();
    decoder_stage("GRAPH_COMPUTE_BEGIN", n_frames);
    // Optional boundary profiling. Scheduler callbacks synchronize split graphs;
    // these intervals are diagnostic wall times, not isolated kernel timings.
    struct A221Profile {
        int64_t start;
        int64_t previous;
        const char * path;
        bool concat_verified = false;
        std::vector<float> upsample_reference;
    } profile{now_ms(), now_ms(), std::getenv("VOICESTUDIO_DECODER_TRACE")};
    const char * profile_flag = std::getenv("VOICESTUDIO_DECODER_PROFILE");
    const bool profiling = profile_flag && profile_flag[0] == '1' &&
        profile_flag[1] == '\0' && profile.path && *profile.path;
    if (profiling) {
        ggml_backend_sched_set_eval_callback(state.sched,
            [](ggml_tensor * t, bool ask, void * data) -> bool {
                const char * boundaries[] = {"vq_output", "pre_conv_output",
                    "pre_tfm_output", "upsample_output", "dec0_output",
                    "dec1_output", "dec2_output", "dec3_output", "dec4_output",
                    "dec5_output", "dec6_output", "audio"};
                constexpr char chunk_prefix[] = "dec0_chunk_matmul_";
                bool match = t->op == GGML_OP_MUL_MAT &&
                    std::strncmp(t->name, chunk_prefix, sizeof(chunk_prefix)-1) == 0;
                constexpr char isolate_prefix[] = "dec0_isolate_";
                if (std::strncmp(t->name, isolate_prefix, sizeof(isolate_prefix)-1) == 0 &&
                    (t->op == GGML_OP_PAD || t->op == GGML_OP_CONT || t->op == GGML_OP_IM2COL || t->op == GGML_OP_CONCAT))
                    match = true;
                for (const char * name : boundaries)
                    if (std::strcmp(t->name, name) == 0) { match = true; break; }
                auto & p = *static_cast<A221Profile *>(data);
                if (ask) {
                    if (match) {
                        if (FILE * f = std::fopen(p.path, "a")) {
                            std::fprintf(f, "A223_BOUNDARY_BEGIN name=%s op=%s bytes=%zu elapsed_ms=%lld\n",
                                t->name, ggml_op_name(t->op), ggml_nbytes(t), (long long)(now_ms()-p.start));
                            std::fflush(f); fsync(fileno(f)); std::fclose(f);
                        }
                    }
                    return match;
                }
                const int64_t now = now_ms();
                if (FILE * f = std::fopen(p.path, "a")) {
                    std::fprintf(f, "A221_DECODER_BOUNDARY %s interval_ms=%lld cumulative_ms=%lld\n",
                        t->name, (long long)(now - p.previous), (long long)(now - p.start));
                    std::fprintf(f, "A223_BOUNDARY_END name=%s\n", t->name);
                    std::fflush(f); fsync(fileno(f)); std::fclose(f);
                }
                const char * mode = std::getenv("VOICESTUDIO_DEC0_CONCAT_PAD");
                if (mode && std::strcmp(mode, "1") == 0) {
                    if (std::strcmp(t->name, "upsample_output") == 0) {
                        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
                        p.upsample_reference.resize(ggml_nelements(t));
                        ggml_backend_tensor_get(t, p.upsample_reference.data(), 0, ggml_nbytes(t));
                    }
                    if (std::strcmp(t->name, "dec0_isolate_concat") == 0) {
                        auto * src = t->src[1];
                        bool valid = src && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                            t->ne[0] == src->ne[0] + 6 && t->ne[1] == src->ne[1] &&
                            t->ne[2] == src->ne[2] && t->ne[3] == src->ne[3] &&
                            p.upsample_reference.size() == static_cast<size_t>(ggml_nelements(src));
                        size_t mismatches = 0;
                        if (valid) {
                            std::vector<float> out(ggml_nelements(t));
                            ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
                            const size_t width = static_cast<size_t>(src->ne[0]);
                            const size_t rows = p.upsample_reference.size() / width;
                            for (size_t row = 0; row < rows; ++row) {
                                const size_t base = row * (width + 6);
                                for (size_t j = 0; j < 6; ++j)
                                    if (out[base+j] != 0.0f) ++mismatches;
                                for (size_t j = 0; j < width; ++j) {
                                    const float ref = p.upsample_reference[row*width+j];
                                    if (!std::isfinite(ref) || out[base+6+j] != ref) ++mismatches;
                                }
                            }
                        }
                        p.concat_verified = valid && mismatches == 0;
                        if (FILE * f = std::fopen(p.path, "a")) {
                            std::fprintf(f, "A264_CONCAT_GATE status=%s shape_valid=%d mismatches=%zu\n",
                                p.concat_verified ? "PASS" : "FAIL", (int)valid, mismatches);
                            std::fflush(f); fsync(fileno(f)); std::fclose(f);
                        }
                        if (!p.concat_verified) return false;
                    }
                }
                p.previous = now_ms();
                return true;
            }, &profile);
    }
    // A2.28.9: independent probe outside scheduler callbacks.
    // A2.28.19: sample actual matmul operands before allocator reuse.
    const char * deep_env = std::getenv("VOICESTUDIO_DECODER_DEEP_AUDIT");
    const bool deep_audit = deep_env && std::strcmp(deep_env,"1")==0;
    decoder_stage(deep_audit?"A291_DEEP_AUDIT":"A291_FAST_AUDIT", n_frames);
    auto matmul_oracle = [&](ggml_tensor * node, const char * stage, int index) {
        if (!deep_audit) return;
        if (!node || node->op != GGML_OP_MUL_MAT) return;
        auto * a=node->src[0]; auto * b=node->src[1];
        if (!a || !b || (a->type!=GGML_TYPE_F16 && a->type!=GGML_TYPE_F32) || (b->type!=GGML_TYPE_F16 && b->type!=GGML_TYPE_F32) ||
            node->type!=GGML_TYPE_F32 || !ggml_is_contiguous(a) ||
            !ggml_is_contiguous(b) || !ggml_is_contiguous(node) ||
            a->ne[0]!=b->ne[0] || a->ne[2]!=1 || b->ne[2]!=1 ||
            a->ne[3]!=1 || b->ne[3]!=1 || node->ne[0]!=a->ne[1] ||
            node->ne[1]!=b->ne[1] || a->ne[0]<=0 || a->ne[0]>65536 ||
            a->ne[1]<=0 || b->ne[1]<=0) return;
        const size_t k=a->ne[0], m=a->ne[1], n=b->ne[1];
        std::vector<float> x(k), y(k);
        std::vector<ggml_fp16_t> half(k);
        auto read_row = [&](ggml_tensor * t, size_t row, std::vector<float> & dst) {
            if(t->type==GGML_TYPE_F32) ggml_backend_tensor_get(t,dst.data(),row*t->nb[1],k*sizeof(float));
            else {
                ggml_backend_tensor_get(t,half.data(),row*t->nb[1],k*sizeof(ggml_fp16_t));
                for(size_t z=0;z<k;++z) dst[z]=ggml_fp16_to_fp32(half[z]);
            }
        };
        double err=0, refenergy=0, maxerr=0;
        size_t tested=0;
        for(size_t j=0;j<n;j+=std::max<size_t>(1,n/3)) {
            read_row(b,j,y);
            for(size_t i=0;i<m;i+=std::max<size_t>(1,m/3)) {
                read_row(a,i,x);
                double ref=0;
                for(size_t z=0;z<k;++z) ref+=(double)x[z]*y[z];
                float actual=0;
                ggml_backend_tensor_get(node,&actual,j*node->nb[1]+i*sizeof(float),sizeof(float));
                double d=actual-ref;
                err+=d*d; refenergy+=ref*ref; maxerr=std::max(maxerr,std::abs(d)); ++tested;
            }
        }
        double rel=std::sqrt(err/std::max(refenergy,1e-20));
        if(const char * path=std::getenv("VOICESTUDIO_DECODER_TRACE")) {
            if(FILE * f=std::fopen(path,"a")) {
                std::fprintf(f,"A2819_MATMUL_ORACLE stage=%s index=%d name=%s status=%s tested=%zu relative_rmse=%.9g max_abs=%.9g\n",stage,index,node->name,std::isfinite(rel)&&rel<=0.02?"PASS":"FAIL",tested,rel,maxerr);
                std::fclose(f);
            }
        }
    };
    auto im2col_oracle = [&](ggml_tensor * t,const char * stage,int index) {
        if (!deep_audit) return;
        if(!t || t->op!=GGML_OP_IM2COL) return;
        auto * w=t->src[0]; auto * x=t->src[1];
        int32_t p[7]; std::memcpy(p,t->op_params,sizeof(p));
        size_t tested=0,bad=0;
        if(w && x && !p[6] && p[0]>0 && p[4]>0 && w->ne[0]>0 &&
            t->type==GGML_TYPE_F16 && (x->type==GGML_TYPE_F32 || x->type==GGML_TYPE_F16) &&
            ggml_is_contiguous(t) && x->ne[3]==1 && t->ne[3]==1 &&
            t->ne[0]==w->ne[0]*x->ne[1] && t->ne[2]==x->ne[2]) {
            const int64_t k=w->ne[0], ow=t->ne[1];
            for(int64_t n=0;n<t->ne[2];++n) for(int64_t j=0;j<ow;j+=std::max<int64_t>(1,ow/8))
                for(int64_t c=0;c<x->ne[1];c+=std::max<int64_t>(1,x->ne[1]/8)) for(int64_t z=0;z<k;++z) {
                    int64_t pos=j*p[0]+z*p[4]-p[2];
                    ggml_fp16_t expected=0,actual=0;
                    if(pos>=0 && pos<x->ne[0]) {
                        size_t off=n*x->nb[2]+c*x->nb[1]+pos*x->nb[0];
                        if(x->type==GGML_TYPE_F16) ggml_backend_tensor_get(x,&expected,off,sizeof(expected));
                        else {float v=0;ggml_backend_tensor_get(x,&v,off,sizeof(v));expected=ggml_fp32_to_fp16(v);}
                    }
                    ggml_backend_tensor_get(t,&actual,n*t->nb[2]+j*t->nb[1]+(c*k+z)*sizeof(actual),sizeof(actual));
                    if(ggml_fp16_to_fp32(expected)!=ggml_fp16_to_fp32(actual) || !std::isfinite(ggml_fp16_to_fp32(actual))) ++bad;
                    ++tested;
                }
        }
        if(const char * path=std::getenv("VOICESTUDIO_DECODER_TRACE")) if(FILE * f=std::fopen(path,"a")) {
            std::fprintf(f,"A2820_IM2COL_ORACLE stage=%s index=%d status=%s tested=%zu mismatches=%zu\n",stage,index,!tested?"UNAVAILABLE":bad?"FAIL":"PASS",tested,bad);
            std::fclose(f);
        }
    };
    auto f_conv_gate = [&](ggml_tensor * t, int index) -> bool {
        if (!t || t->op!=GGML_OP_MUL_MAT || std::strncmp(t->name,"a2814_res_mm_",12)!=0) return true;
        auto * a=t->src[0]; auto * b=t->src[1];
        if (!a || !b || a->type!=GGML_TYPE_F16 || b->type!=GGML_TYPE_F16 ||
            t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
            !ggml_is_contiguous(t) || a->ne[0]!=b->ne[0] || a->ne[0]<=0 ||
            a->ne[0]>65536 || a->ne[1]<=0 || b->ne[1]<=0 ||
            t->ne[0]!=a->ne[1] || t->ne[1]!=b->ne[1]) return false;
        const size_t k=a->ne[0];
        std::vector<ggml_fp16_t> x(k),y(k);
        double e2=0,r2=0,maxerr=0;
        size_t tested=0;
        for (int64_t c : {int64_t(0),b->ne[1]-1}) {
            ggml_backend_tensor_get(b,y.data(),c*b->nb[1],k*sizeof(ggml_fp16_t));
            for (int64_t p : {int64_t(0),a->ne[1]-1}) {
                ggml_backend_tensor_get(a,x.data(),p*a->nb[1],k*sizeof(ggml_fp16_t));
                double ref=0;
                for(size_t z=0;z<k;++z) ref+=(double)ggml_fp16_to_fp32(x[z])*ggml_fp16_to_fp32(y[z]);
                float actual=0;
                ggml_backend_tensor_get(t,&actual,c*t->nb[1]+p*sizeof(float),sizeof(float));
                if(!std::isfinite(ref)||!std::isfinite(actual)) return false;
                const double d=actual-ref;
                e2+=d*d;r2+=ref*ref;maxerr=std::max(maxerr,std::abs(d));++tested;
            }
        }
        const double rel=std::sqrt(e2/std::max(r2,1e-20));
        const bool ok=tested && (rel<=0.02 || maxerr<=0.001);
        if(const char * path=std::getenv("VOICESTUDIO_DECODER_TRACE")) if(FILE * f=std::fopen(path,"a")) {
            std::fprintf(f,"A2302_F_CONV_GATE index=%d status=%s tested=%zu relative_rmse=%.9g max_abs=%.9g\n",index,ok?"PASS":"FAIL",tested,rel,maxerr);
            std::fclose(f);
        }
        return ok;
    };
    // Mandatory exact seam check for temporal concatenations in split F.
    auto f_seam_gate = [&](ggml_tensor * t, int index) -> bool {
        if (!t || t->op != GGML_OP_CONCAT) return true;
        int32_t axis=-1; std::memcpy(&axis,t->op_params,sizeof(axis));
        if (axis!=0) return true;
        auto * a=t->src[0]; auto * b=t->src[1];
        if (!a || !b || t->type!=GGML_TYPE_F32 || a->type!=t->type || b->type!=t->type ||
            !ggml_is_contiguous(t) || !ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
            t->ne[0]!=a->ne[0]+b->ne[0] || a->ne[0]<=0 || b->ne[0]<=0 ||
            t->ne[1]!=a->ne[1] || t->ne[1]!=b->ne[1] ||
            t->ne[2]!=1 || t->ne[3]!=1 || a->ne[2]!=1 || a->ne[3]!=1 ||
            b->ne[2]!=1 || b->ne[3]!=1) return false;
        size_t tested=0,bad=0;
        for(int64_t c=0;c<t->ne[1];c+=std::max<int64_t>(1,t->ne[1]/4)) {
            for(int64_t p=std::max<int64_t>(0,a->ne[0]-2);p<std::min<int64_t>(t->ne[0],a->ne[0]+2);++p) {
                auto * src=p<a->ne[0]?a:b;
                const int64_t q=p<a->ne[0]?p:p-a->ne[0];
                float expected=0,actual=0;
                ggml_backend_tensor_get(src,&expected,c*src->nb[1]+q*sizeof(float),sizeof(float));
                ggml_backend_tensor_get(t,&actual,c*t->nb[1]+p*sizeof(float),sizeof(float));
                ++tested;
                if(!std::isfinite(expected)||!std::isfinite(actual)||expected!=actual) ++bad;
            }
        }
        if(const char * path=std::getenv("VOICESTUDIO_DECODER_TRACE")) if(FILE * f=std::fopen(path,"a")) {
            std::fprintf(f,"A2302_F_SEAM_GATE index=%d status=%s tested=%zu mismatches=%zu\n",index,tested&&!bad?"PASS":"FAIL",tested,bad);
            std::fclose(f);
        }
        return tested && !bad;
    };
    auto concat_oracle = [&](ggml_tensor * t,const char * stage,int index) {
        if (!deep_audit) return;
        if(!t || t->op!=GGML_OP_CONCAT) return;
        auto * a=t->src[0]; auto * b=t->src[1];
        int32_t axis=-1; std::memcpy(&axis,t->op_params,sizeof(axis));
        size_t tested=0,bad=0;
        if(a && b && axis>=0 && axis<4 && t->type==GGML_TYPE_F32 &&
            a->type==t->type && b->type==t->type && ggml_is_contiguous(t) &&
            ggml_is_contiguous(a) && ggml_is_contiguous(b)) {
            bool shape=true;
            for(int d=0;d<4;++d) if(d==axis ? t->ne[d]!=a->ne[d]+b->ne[d] :
                (t->ne[d]!=a->ne[d] || t->ne[d]!=b->ne[d])) shape=false;
            if(shape) {
                size_t n=ggml_nelements(t);
                for(size_t p=0;p<n;p+=std::max<size_t>(1,n/64)) {
                    size_t q=p, coord[4];
                    for(int d=0;d<4;++d) {coord[d]=q%t->ne[d];q/=t->ne[d];}
                    auto * src=a;
                    if(coord[axis]>=(size_t)a->ne[axis]) {coord[axis]-=a->ne[axis];src=b;}
                    size_t off=0;for(int d=0;d<4;++d) off+=coord[d]*src->nb[d];
                    float expected=0,actual=0;
                    ggml_backend_tensor_get(src,&expected,off,sizeof(float));
                    ggml_backend_tensor_get(t,&actual,p*sizeof(float),sizeof(float));
                    if(!std::isfinite(expected)||!std::isfinite(actual)||expected!=actual) ++bad;
                    ++tested;
                }
            }
        }
        if(const char * path=std::getenv("VOICESTUDIO_DECODER_TRACE")) if(FILE * f=std::fopen(path,"a")) {
            std::fprintf(f,"A2820_CONCAT_ORACLE stage=%s index=%d axis=%d status=%s tested=%zu mismatches=%zu\n",stage,index,axis,!tested?"UNAVAILABLE":bad?"FAIL":"PASS",tested,bad);
            std::fclose(f);
        }
    };
    auto col2im_oracle = [&](ggml_tensor * t,const char * stage,int index) {
        if (!deep_audit) return;
        if(!t || t->op!=GGML_OP_COL2IM_1D) return;
        auto * src=t->src[0];
        int32_t params[3]; std::memcpy(params,t->op_params,sizeof(params));
        const int64_t stride=params[0], oc=params[1], pad=params[2];
        size_t tested=0; double e2=0,r2=0,maxerr=0;
        if(src && src->type==GGML_TYPE_F32 && t->type==GGML_TYPE_F32 &&
            ggml_is_contiguous(src) && ggml_is_contiguous(t) &&
            stride>0 && oc>0 && pad>=0 && src->ne[0]%oc==0 &&
            t->ne[1]==oc && src->ne[1]>0 && src->ne[0]>0 &&
            src->ne[2]==1 && src->ne[3]==1 && t->ne[2]==1 && t->ne[3]==1) {
            const int64_t k=src->ne[0]/oc, nt=src->ne[1], out=t->ne[0];
            if(out==(nt-1)*stride+k-2*pad) {
                for(int64_t c=0;c<oc;c+=std::max<int64_t>(1,oc/8)) {
                    for(int64_t p=0;p<out;p+=std::max<int64_t>(1,out/16)) {
                        double ref=0;
                        const int64_t absolute=p+pad;
                        for(int64_t j=std::max<int64_t>(0,(absolute-k+stride)/stride);j<=std::min<int64_t>(nt-1,absolute/stride);++j) {
                            const int64_t tap=absolute-j*stride;
                            if(tap<0 || tap>=k) continue;
                            float v=0;
                            ggml_backend_tensor_get(src,&v,j*src->nb[1]+(c*k+tap)*sizeof(float),sizeof(float));
                            ref+=v;
                        }
                        float actual=0;
                        ggml_backend_tensor_get(t,&actual,c*t->nb[1]+p*sizeof(float),sizeof(float));
                        double d=actual-ref;e2+=d*d;r2+=ref*ref;maxerr=std::max(maxerr,std::abs(d));++tested;
                    }
                }
            }
        }
        double rel=std::sqrt(e2/std::max(r2,1e-20));
        if(const char * path=std::getenv("VOICESTUDIO_DECODER_TRACE")) if(FILE * f=std::fopen(path,"a")) {
            std::fprintf(f,"A2820_COL2IM_ORACLE stage=%s index=%d status=%s tested=%zu relative_rmse=%.9g max_abs=%.9g\n",stage,index,!tested?"UNAVAILABLE":std::isfinite(rel)&&rel<=0.001?"PASS":"FAIL",tested,rel,maxerr);
            std::fclose(f);
        }
    };
    // Wall-clock measurements, not Vulkan hardware timestamps.
    struct TimingSummary {
        long long us[7][4] = {};
        unsigned calls[7][4] = {};
        ~TimingSummary() {
            if (const char * path=std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                if (FILE * f=std::fopen(path,"a")) {
                    for(int i=0;i<7;++i) {
                        if(!calls[i][0] && !calls[i][1] && !calls[i][2] && !calls[i][3]) continue;
                        std::fprintf(f,"A292_SUMMARY stage=%c compute_us=%lld sync_us=%lld health_us=%lld transfer_us=%lld compute_calls=%u sync_calls=%u health_calls=%u transfer_calls=%u\n",
                            'A'+i,us[i][0],us[i][1],us[i][2],us[i][3],calls[i][0],calls[i][1],calls[i][2],calls[i][3]);
                    }
                    std::fclose(f);
                }
            }
        }
    } timing_summary;
    char timing_stage = 'A';
    auto timing_log = [&](const char * kind, int index, std::chrono::steady_clock::time_point start) {
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now()-start).count();
        const int stage_index=timing_stage-'A';
        const int kind_index=!std::strcmp(kind,"compute_call")?0:!std::strcmp(kind,"sync")?1:!std::strcmp(kind,"health")?2:3;
        if(stage_index>=0 && stage_index<7) {
            timing_summary.us[stage_index][kind_index]+=us;
            ++timing_summary.calls[stage_index][kind_index];
        }
        if(!deep_audit) return;
        if (const char * path=std::getenv("VOICESTUDIO_DECODER_TRACE")) {
            if (FILE * f=std::fopen(path,"a")) {
                std::fprintf(f,"A292_TIMING stage=%c kind=%s index=%d us=%lld\n",timing_stage,kind,index,(long long)us);
                std::fclose(f);
            }
        }
    };
    auto timed_compute = [&](ggml_cgraph * graph, char stage, int index) {
        timing_stage=stage;
        const auto start=std::chrono::steady_clock::now();
        auto status=ggml_backend_graph_compute(state.backend,graph);
        timing_log("compute_call",index,start);
        return status;
    };
    auto timed_sync = [&](int index) {
        const auto start=std::chrono::steady_clock::now();
        ggml_backend_synchronize(state.backend);
        timing_log("sync",index,start);
    };
    auto timed_get = [&](const ggml_tensor * tensor, void * data, size_t offset, size_t bytes) {
        const auto start=std::chrono::steady_clock::now();
        ggml_backend_tensor_get(tensor,data,offset,bytes);
        timing_log("transfer",-1,start);
    };
    auto timed_set = [&](ggml_tensor * tensor, const void * data, size_t offset, size_t bytes) {
        const auto start=std::chrono::steady_clock::now();
        ggml_backend_tensor_set(tensor,data,offset,bytes);
        timing_log("transfer",-1,start);
    };
    struct HealthProbeResources {
        ggml_context * hc = nullptr;
        ggml_tensor * hx = nullptr;
        ggml_tensor * hy = nullptr;
        ggml_cgraph * hg = nullptr;
        ggml_backend_buffer_t hb = nullptr;
        unsigned sequence = 0;
        ~HealthProbeResources() { reset(); }
        void reset() {
            if (hb) ggml_backend_buffer_free(hb);
            if (hc) ggml_free(hc);
            hb=nullptr; hc=nullptr; hx=nullptr; hy=nullptr; hg=nullptr;
        }
    } probe;
    auto health_probe_impl = [&]() -> bool {
        if (deep_audit) probe.reset();
        if (!probe.hb) {
            decoder_stage("A288_HEALTH_ALLOC_BEGIN", n_frames);
            ggml_init_params hp = {ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(16, false), nullptr, true};
            probe.hc = ggml_init(hp);
            if (!probe.hc) { error_msg = "GPU health context allocation failed"; return false; }
            probe.hx = ggml_new_tensor_1d(probe.hc, GGML_TYPE_F32, 64);
            probe.hy = ggml_add(probe.hc, probe.hx, probe.hx);
            probe.hg = ggml_new_graph_custom(probe.hc, 16, false);
            ggml_build_forward_expand(probe.hg, probe.hy);
            probe.hb = ggml_backend_alloc_ctx_tensors_from_buft(probe.hc, ggml_backend_get_default_buffer_type(state.backend));
            if (!probe.hb) { probe.reset(); error_msg = "GPU health buffer allocation failed"; return false; }
            decoder_stage("A292_HEALTH_RESOURCE_CREATED", n_frames);
        }
        auto * hx=probe.hx; auto * hy=probe.hy; auto * hg=probe.hg;
            bool healthy = false;
            try {
                float input[64], output[64];
                const float value = (++probe.sequence % 2) ? 1.25f : 2.0f;
                std::fill_n(input, 64, value);
                decoder_stage("A288_HEALTH_UPLOAD_BEGIN", n_frames);
                ggml_backend_tensor_set(hx, input, 0, sizeof(input));
                decoder_stage("A288_HEALTH_COMPUTE_BEGIN", n_frames);
                auto hs = ggml_backend_graph_compute(state.backend, hg);
                decoder_stage("A288_HEALTH_COMPUTE_END", static_cast<int>(hs));
                if (hs == GGML_STATUS_SUCCESS) {
                    decoder_stage("A288_HEALTH_READ_BEGIN", n_frames);
                    ggml_backend_tensor_get(hy, output, 0, sizeof(output));
                    healthy = std::all_of(output, output + 64, [value](float v){ return std::isfinite(v) && std::abs(v - 2.0f*value) < 0.0001f; });
                    decoder_stage(healthy ? "A288_HEALTH_NUMERIC_OK" : "A288_HEALTH_NUMERIC_FAIL", n_frames);
                }
            } catch (...) {
                decoder_stage("A288_HEALTH_EXCEPTION", n_frames);
                probe.reset();
                throw;
            }
            if (deep_audit || !healthy) probe.reset();
            return healthy;
    };
    auto health_probe = [&]() -> bool {
        const auto start=std::chrono::steady_clock::now();
        const bool ok=health_probe_impl();
        timing_log("health",-1,start);
        return ok;
    };
    ggml_status compute_status;
    try {
        if (graph_a_gpu_output) {
            if (profiling) ggml_backend_sched_set_eval_callback(state.sched, nullptr, nullptr);
            const int count = ggml_graph_n_nodes(gf);
            for (int i = 0; i < count; ++i) {
                if (ggml_backend_sched_get_tensor_backend(state.sched, ggml_graph_node(gf, i)) != state.backend) {
                    error_msg = "A289 requires single GPU placement";
                    return false;
                }
            }
            ggml_backend_sched_synchronize(state.sched);
            decoder_stage("A289_BASELINE", n_frames);
            if (!health_probe()) { error_msg = "A289 baseline failed"; return false; }
            std::vector<float> vq_reference_input;
            int begin = 0;
            bool fine = false;
            compute_status = GGML_STATUS_SUCCESS;
            for (int i = 0; i < count; ++i) {
                auto * t = ggml_graph_node(gf, i);
                const bool boundary = !std::strcmp(t->name, "vq_output") ||
                    !std::strcmp(t->name, "pre_conv_output") ||
                    !std::strcmp(t->name, "pre_tfm_input") ||
                    !std::strncmp(t->name, "a2820_tfm_layer_", 15) ||
                    !std::strcmp(t->name, "pre_tfm_output") ||
                    !std::strcmp(t->name, "a289_upsample_0") || i == count - 1;
                if (fine && profile.path) {
                    if (FILE * f = std::fopen(profile.path, "a")) {
                        std::fprintf(f, "A2810_NODE index=%d name=%s op=%s type=%d ne=%lld,%lld,%lld,%lld bytes=%zu view_offs=%zu\n",
                            i, t->name, ggml_op_name(t->op), (int)t->type,
                            (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
                            ggml_nbytes(t), t->view_offs);
                        for (int j = 0; j < GGML_MAX_SRC; ++j) {
                            auto * src = t->src[j];
                            if (src) std::fprintf(f, "A2810_SRC index=%d slot=%d name=%s bytes=%zu view_offs=%zu\n",
                                i, j, src->name, ggml_nbytes(src), src->view_offs);
                        }
                        std::fflush(f); fsync(fileno(f)); std::fclose(f);
                    }
                }
                const bool vq_lookup_probe = t->op==GGML_OP_GET_ROWS &&
                    (!std::strcmp(t->name,"first_emb_raw") || std::strstr(t->name,"_lookup"));
                const bool vq_add_probe = t->op==GGML_OP_ADD &&
                    (!std::strcmp(t->name,"latent_2d") || !std::strcmp(t->name,"rest_proj_2d") ||
                     (std::strstr(t->name,"vq_rest_") && std::strstr(t->name,"_sum")));
                const bool projection_probe = t->op == GGML_OP_MUL_MAT &&
                    t->src[0] && t->src[1] && t->src[0]->ne[2]==1 && t->src[1]->ne[2]==1 &&
                    t->src[0]->ne[3]==1 && t->src[1]->ne[3]==1;
                const bool attention_probe = t->op == GGML_OP_SOFT_MAX || t->op == GGML_OP_ROPE;
                const bool layout_probe = t->op==GGML_OP_CONT && t->src[0] &&
                    t->type==GGML_TYPE_F32 && t->src[0]->type==GGML_TYPE_F32;
                const bool before_vq_lookup = i+1<count &&
                    ggml_graph_node(gf,i+1)->op==GGML_OP_GET_ROWS &&
                    (!std::strcmp(ggml_graph_node(gf,i+1)->name,"first_emb_raw") ||
                     std::strstr(ggml_graph_node(gf,i+1)->name,"_lookup"));
                if (!before_vq_lookup && !boundary && !fine && !vq_lookup_probe && !vq_add_probe && !(i+1<count && ggml_graph_node(gf,i+1)->op==GGML_OP_ADD && (std::strstr(ggml_graph_node(gf,i+1)->name,"vq_rest_") || !std::strcmp(ggml_graph_node(gf,i+1)->name,"rest_proj_2d") || !std::strcmp(ggml_graph_node(gf,i+1)->name,"latent_2d"))) && !projection_probe && !attention_probe && !layout_probe && t->op!=GGML_OP_COL2IM_1D && t->op!=GGML_OP_CONCAT && t->op!=GGML_OP_IM2COL) continue;
                if (profile.path) {
                    if (FILE * f = std::fopen(profile.path, "a")) {
                        std::fprintf(f, "A289_SLICE_BEGIN name=%s first=%d last=%d\n", t->name, begin, i);
                        std::fclose(f);
                    }
                }
                if(vq_lookup_probe) {
                    int cb=-1, rest=-1;
                    if(!std::strcmp(t->name,"first_emb_raw")) cb=0;
                    else if(std::sscanf(t->name,"vq_rest_%d_lookup",&rest)==1) cb=rest+1;
                    auto * ids=t->src[1];
                    if(cb>=0 && cb<16 && ids && ids->type==GGML_TYPE_I32 &&
                       ggml_nelements(ids)==n_frames && ggml_is_contiguous(ids)) {
                        std::vector<int32_t> actual(n_frames);
                        timed_get(ids,actual.data(),0,actual.size()*sizeof(int32_t));
                        size_t bad=0;
                        for(int j=0;j<n_frames;++j) if(actual[j]!=codebook_input_bufs[cb][j]) ++bad;
                        if(profile.path) if(FILE * f=std::fopen(profile.path,"a")) {
                            std::fprintf(f,"A2822_VQ_IDS cb=%d index=%d status=%s tested=%d mismatches=%zu first_actual=%d first_expected=%d\n",cb,i,bad?"FAIL":"PASS",n_frames,bad,actual[0],codebook_input_bufs[cb][0]);
                            std::fclose(f);
                        }
                    }
                }
                if(vq_lookup_probe) {
                    int cb=-1, rest=-1;
                    if(!std::strcmp(t->name,"first_emb_raw")) cb=0;
                    else if(std::sscanf(t->name,"vq_rest_%d_lookup",&rest)==1) cb=rest+1;
                    auto * ids=t->src[1];
                    if(begin!=i) {error_msg="A2824 VQ lookup slice not isolated";return false;}
                    if(cb<0 || cb>=16 || !t->src[0] || !ids || ids->type!=GGML_TYPE_I32 ||
                       ggml_nelements(ids)!=n_frames || !ggml_is_contiguous(ids) || !ids->buffer) {
                        error_msg="A2824 invalid VQ input binding"; return false;
                    }
                    const auto & expected=codebook_input_bufs[cb];
                    for(auto id:expected) if(id<0 || id>=t->src[0]->ne[1]) {
                        error_msg="A2824 invalid codec index"; return false;
                    }
                    timed_set(ids,expected.data(),0,expected.size()*sizeof(int32_t));
                    ggml_backend_synchronize(state.backend);
                    std::vector<int32_t> actual(n_frames);
                    timed_get(ids,actual.data(),0,actual.size()*sizeof(int32_t));
                    size_t bad=0;
                    for(int j=0;j<n_frames;++j) if(actual[j]!=expected[j]) ++bad;
                    if(profile.path) if(FILE * f=std::fopen(profile.path,"a")) {
                        std::fprintf(f,"A2824_VQ_REBIND cb=%d same_tensor=%d status=%s mismatches=%zu first_actual=%d first_expected=%d\n",cb,ids==state.decode_code_tensors[cb],bad?"FAIL":"PASS",bad,actual[0],expected[0]);
                        std::fclose(f);
                    }
                    if(bad) {error_msg="A2824 VQ input upload verification failed";return false;}
                }
                if(vq_lookup_probe) decoder_stage("A2823_NATIVE_COMMIT_" VS_BUILD_COMMIT, i);
                if(vq_lookup_probe) decoder_stage("A2823_NATIVE_VQ_IDS_PATH", i);
                if(deep_audit && vq_add_probe) decoder_stage("A2823_NATIVE_VQ_ADD_SNAPSHOT_PATH", i);
                std::vector<float> vq_add_expected;
                if(deep_audit && vq_add_probe && begin==i) {
                    auto * x=t->src[0]; auto * y=t->src[1];
                    if(x && y && x->type==GGML_TYPE_F32 && y->type==GGML_TYPE_F32 &&
                       t->type==GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_is_contiguous(y) &&
                       ggml_is_contiguous(t) && ggml_nelements(x)==ggml_nelements(t) &&
                       ggml_nelements(y)==ggml_nelements(t)) {
                        size_t n=ggml_nelements(t);
                        std::vector<float> lhs(n),rhs(n);
                        ggml_backend_tensor_get(x,lhs.data(),0,n*sizeof(float));
                        ggml_backend_tensor_get(y,rhs.data(),0,n*sizeof(float));
                        vq_add_expected.resize(n);
                        for(size_t j=0;j<n;++j) vq_add_expected[j]=lhs[j]+rhs[j];
                    }
                }
                auto view = ggml_graph_view(gf, begin, i + 1);
                compute_status = timed_compute(&view, 'A', i);
                if (compute_status != GGML_STATUS_SUCCESS) break;
                timed_sync(i);
                decoder_stage("A289_SLICE_COMPUTE_END", i);
                if (!health_probe()) { error_msg = "A289 stage health failed"; return false; }
                decoder_stage("A289_SLICE_HEALTH_OK", i);
                // A2.28.20: independent VQ reference using uploaded code indices.
                if (!std::strcmp(t->name,"latent_2d") || !std::strcmp(t->name,"vq_output")) {
                    if(t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
                        error_msg="A2824 unsupported VQ output layout"; return false;
                    }
                    const bool channel_first=!std::strcmp(t->name,"latent_2d");
                    const size_t dim=model.vq_first_codebook->ne[0], hidden=channel_first?t->ne[0]:t->ne[1];
                    std::vector<float> first(dim), rest(dim), row(dim), w0(dim), w1(dim);
                    double e2=0,r2=0; size_t tested=0; bool valid=true;
                    for(int frame=0;valid && frame<n_frames;frame+=std::max(1,n_frames/8)) {
                        std::fill(rest.begin(),rest.end(),0);
                        for(int cb=0;cb<16;++cb) {
                            auto * book=cb==0?model.vq_first_codebook:model.vq_rest_codebook[cb-1];
                            int32_t id=-1;
                            if(!book || book->type!=GGML_TYPE_F32 || book->ne[0]!=(int64_t)dim) {valid=false;break;}
                            id=codebook_input_bufs[cb][frame];
                            if(id<0 || id>=book->ne[1]) {valid=false;break;}
                            ggml_backend_tensor_get(book,row.data(),id*book->nb[1],dim*sizeof(float));
                            if(cb==0) first=row; else for(size_t k=0;k<dim;++k) rest[k]+=row[k];
                        }
                        if(!valid) break;
                        auto * p0=model.vq_first_output_proj; auto * p1=model.vq_rest_output_proj;
                        if(!p0 || !p1 || p0->type!=GGML_TYPE_F32 || p1->type!=GGML_TYPE_F32 || !ggml_is_contiguous(p0) || !ggml_is_contiguous(p1) || ggml_nelements(p0)!=(int64_t)(dim*hidden) || ggml_nelements(p1)!=(int64_t)(dim*hidden)) {valid=false;break;}
                        for(size_t h=0;h<hidden;h+=std::max<size_t>(1,hidden/16)) {
                            ggml_backend_tensor_get(p0,w0.data(),h*dim*sizeof(float),dim*sizeof(float));
                            ggml_backend_tensor_get(p1,w1.data(),h*dim*sizeof(float),dim*sizeof(float));
                            double ref=0; for(size_t k=0;k<dim;++k) ref+=(double)first[k]*w0[k]+(double)rest[k]*w1[k];
                            float actual=0; ggml_backend_tensor_get(t,&actual,channel_first?frame*t->nb[1]+h*sizeof(float):h*t->nb[1]+frame*sizeof(float),sizeof(float));
                            double d=actual-ref; e2+=d*d;r2+=ref*ref;++tested;
                        }
                    }
                    double rel=std::sqrt(e2/std::max(r2,1e-20));
                    if(profile.path) if(FILE * f=std::fopen(profile.path,"a")) {
                        std::fprintf(f,"A2821_VQ_ORACLE name=%s status=%s tested=%zu relative_rmse=%.9g\n",t->name,!valid||!tested?"UNAVAILABLE":std::isfinite(rel)&&rel<=0.02?"PASS":"FAIL",tested,rel);
                        std::fclose(f);
                    }
                    if(!valid || !tested || !std::isfinite(rel) || rel>0.02) {
                        decoder_stage("A2824_VQ_NUMERIC_GATE_FAIL", i);
                        error_msg="A2824 VQ numerical reference mismatch or unavailable";
                        return false;
                    }
                    decoder_stage("A2824_VQ_NUMERIC_GATE_PASS", i);
                }
                // Capture VQ before the scheduler can reuse its storage.
                if (deep_audit && !std::strcmp(t->name,"vq_output") && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t)) {
                    vq_reference_input.resize((size_t)ggml_nelements(t));
                    ggml_backend_tensor_get(t,vq_reference_input.data(),0,vq_reference_input.size()*sizeof(float));
                }
                if (deep_audit && !std::strcmp(t->name,"pre_conv_output")) {
                    auto * w=model.pre_conv_w; auto * bias=model.pre_conv_b;
                    const size_t nt=n_frames, co=t->ne[1];
                    bool valid=w && nt && co && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                        t->ne[0]==(int64_t)nt && ggml_is_contiguous(w) && w->ne[0]==3 &&
                        w->ne[1]>0 && w->ne[2]==(int64_t)co &&
                        vq_reference_input.size()==nt*(size_t)w->ne[1] &&
                        (w->type==GGML_TYPE_F16 || w->type==GGML_TYPE_F32) &&
                        (!bias || (bias->type==GGML_TYPE_F32 && ggml_is_contiguous(bias) && ggml_nelements(bias)==(int64_t)co));
                    double e2=0,r2=0; size_t tested=0;
                    if(valid) {
                        const size_t ci=w->ne[1], nk=3*ci;
                        std::vector<float> weights(nk), biases(co,0);
                        std::vector<ggml_fp16_t> half(nk);
                        if(bias) ggml_backend_tensor_get(bias,biases.data(),0,co*sizeof(float));
                        for(size_t oc=0;oc<co;oc+=std::max<size_t>(1,co/16)) {
                            if(w->type==GGML_TYPE_F16) {
                                ggml_backend_tensor_get(w,half.data(),oc*w->nb[2],nk*sizeof(ggml_fp16_t));
                                for(size_t k=0;k<nk;++k) weights[k]=ggml_fp16_to_fp32(half[k]);
                            } else {
                                ggml_backend_tensor_get(w,weights.data(),oc*w->nb[2],nk*sizeof(float));
                                for(float &v:weights) v=ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
                            }
                            for(size_t p=0;p<nt;p+=std::max<size_t>(1,nt/16)) {
                                double ref=biases[oc];
                                for(size_t ic=0;ic<ci;++ic) for(size_t k=0;k<3;++k) {
                                    if(p+k<2) continue;
                                    float x=vq_reference_input[ic*nt+p+k-2];
                                    ref+=(double)ggml_fp16_to_fp32(ggml_fp32_to_fp16(x))*weights[ic*3+k];
                                }
                                float actual=0;
                                ggml_backend_tensor_get(t,&actual,oc*t->nb[1]+p*sizeof(float),sizeof(float));
                                double d=actual-ref;e2+=d*d;r2+=ref*ref;++tested;
                            }
                        }
                    }
                    double rel=std::sqrt(e2/std::max(r2,1e-20));
                    if(profile.path) if(FILE * f=std::fopen(profile.path,"a")) {
                        std::fprintf(f,"A2820_PRECONV_ORACLE status=%s tested=%zu relative_rmse=%.9g\n",!valid||!tested?"UNAVAILABLE":std::isfinite(rel)&&rel<=0.02?"PASS":"FAIL",tested,rel);
                        std::fclose(f);
                    }
                    vq_reference_input.clear();
                }
                if (!std::strcmp(t->name,"pre_tfm_input")) {
                    auto * pos=ggml_graph_get_tensor(gf,"positions");
                    size_t bad=0;
                    if(pos && pos->type==GGML_TYPE_I32 && ggml_nelements(pos)==n_frames) {
                        std::vector<int32_t> ids(n_frames);
                        ggml_backend_tensor_get(pos,ids.data(),0,ids.size()*sizeof(int32_t));
                        for(int j=0;j<n_frames;++j) if(ids[j]!=j) ++bad;
                        if(profile.path) if(FILE * f=std::fopen(profile.path,"a")) {
                            std::fprintf(f,"A2820_POSITION_CHECK status=%s frames=%d mismatches=%zu\n",bad?"FAIL":"PASS",n_frames,bad);
                            std::fclose(f);
                        }
                    } else decoder_stage("A2820_POSITION_CHECK_UNAVAILABLE",n_frames);
                }
                // A2.28.19: inspect live boundary values before the next slice.
                if (deep_audit && boundary && t->buffer && ggml_is_contiguous(t) && t->type == GGML_TYPE_F32) {
                    const size_t n = (size_t)ggml_nelements(t);
                    std::vector<float> block(16384);
                    double energy=0, sum=0, peak=0;
                    size_t bad=0;
                    for(size_t off=0;off<n;off+=block.size()) {
                        size_t len=std::min(block.size(),n-off);
                        ggml_backend_tensor_get(t,block.data(),off*sizeof(float),len*sizeof(float));
                        for(size_t j=0;j<len;++j) {
                            double v=block[j];
                            if(!std::isfinite(v)) {++bad; continue;}
                            energy+=v*v; sum+=v; peak=std::max(peak,std::abs(v));
                        }
                    }
                    if(profile.path) if(FILE * f=std::fopen(profile.path,"a")) {
                        std::fprintf(f,"A2819_A_BOUNDARY name=%s index=%d count=%zu bad=%zu mean=%.9g rms=%.9g peak=%.9g\n",t->name,i,n,bad,sum/std::max<size_t>(1,n-bad),std::sqrt(energy/std::max<size_t>(1,n-bad)),peak);
                        std::fclose(f);
                    }
                }
                if(vq_lookup_probe) {
                    int cb=-1, rest=-1;
                    if(!std::strcmp(t->name,"first_emb_raw")) cb=0;
                    else if(std::sscanf(t->name,"vq_rest_%d_lookup",&rest)==1) cb=rest+1;
                    size_t tested=0,bad=0;
                    auto * book=t->src[0];
                    if(cb>=0 && cb<16 && book && book->type==GGML_TYPE_F32 &&
                        t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                        book->ne[0]==t->ne[0] && t->ne[1]==n_frames) {
                        size_t dim=book->ne[0];
                        std::vector<float> expected(dim),actual(dim);
                        for(int frame=0;frame<n_frames;frame+=std::max(1,n_frames/8)) {
                            int32_t id=codebook_input_bufs[cb][frame];
                            if(id<0 || id>=book->ne[1]) {++bad;continue;}
                            ggml_backend_tensor_get(book,expected.data(),id*book->nb[1],dim*sizeof(float));
                            ggml_backend_tensor_get(t,actual.data(),frame*t->nb[1],dim*sizeof(float));
                            for(size_t k=0;k<dim;++k) {
                                if(!std::isfinite(actual[k]) || actual[k]!=expected[k]) ++bad;
                                ++tested;
                            }
                        }
                    }
                    if(profile.path) if(FILE * f=std::fopen(profile.path,"a")) {
                        std::fprintf(f,"A2821_VQ_LOOKUP cb=%d index=%d status=%s tested=%zu mismatches=%zu\n",cb,i,bad?"FAIL":!tested?"UNAVAILABLE":"PASS",tested,bad);
                        std::fclose(f);
                    }
                    if(bad || !tested) {
                        decoder_stage("A2824_VQ_LOOKUP_GATE_FAIL", i);
                        error_msg="A2824 VQ lookup numerical mismatch"; return false;
                    }
                    decoder_stage("A2824_VQ_LOOKUP_GATE_PASS", i);
                }
                if(deep_audit && vq_add_probe && profile.path) {
                    size_t bad=0; double e2=0,r2=0;
                    if(!vq_add_expected.empty()) {
                        std::vector<float> actual(vq_add_expected.size());
                        ggml_backend_tensor_get(t,actual.data(),0,actual.size()*sizeof(float));
                        for(size_t j=0;j<actual.size();++j) {
                            double ref=vq_add_expected[j], d=actual[j]-ref;
                            if(!std::isfinite(actual[j]) || !std::isfinite(ref)) ++bad;
                            e2+=d*d; r2+=ref*ref;
                        }
                    }
                    double rel=std::sqrt(e2/std::max(r2,1e-20));
                    if(FILE * f=std::fopen(profile.path,"a")) {
                        std::fprintf(f,"A2822_VQ_ADD_SNAPSHOT index=%d name=%s status=%s tested=%zu relative_rmse=%.9g\n",i,t->name,vq_add_expected.empty()?"UNAVAILABLE":bad||!std::isfinite(rel)||rel>0.00001?"FAIL":"PASS",vq_add_expected.size(),rel);
                        std::fclose(f);
                    }
                }
                if(deep_audit && vq_add_probe) {
                    auto * a=t->src[0]; auto * b=t->src[1];
                    size_t tested=0,bad=0; double e2=0,r2=0;
                    if(a && b && a->type==GGML_TYPE_F32 && b->type==GGML_TYPE_F32 &&
                        t->type==GGML_TYPE_F32 && ggml_is_contiguous(a) &&
                        ggml_is_contiguous(b) && ggml_is_contiguous(t) &&
                        ggml_nelements(a)==ggml_nelements(t) && ggml_nelements(b)==ggml_nelements(t)) {
                        size_t n=ggml_nelements(t);
                        for(size_t j=0;j<n;j+=std::max<size_t>(1,n/64)) {
                            float x=0,y=0,z=0;
                            ggml_backend_tensor_get(a,&x,j*sizeof(float),sizeof(float));
                            ggml_backend_tensor_get(b,&y,j*sizeof(float),sizeof(float));
                            ggml_backend_tensor_get(t,&z,j*sizeof(float),sizeof(float));
                            float ref=x+y; double d=(double)z-ref;
                            if(!std::isfinite(z) || !std::isfinite(ref)) ++bad;
                            e2+=d*d;r2+=(double)ref*ref;++tested;
                        }
                    }
                    double rel=std::sqrt(e2/std::max(r2,1e-20));
                    if(profile.path) if(FILE * f=std::fopen(profile.path,"a")) {
                        std::fprintf(f,"A2821_VQ_ADD index=%d name=%s status=%s tested=%zu relative_rmse=%.9g\n",i,t->name,!tested?"UNAVAILABLE":bad||!std::isfinite(rel)||rel>0.00001?"FAIL":"PASS",tested,rel);
                        std::fclose(f);
                    }
                }
                // A2.30.6: validate tiled pointwise projections and their
                // time-column concatenation before allocator reuse.
                if (t->op == GGML_OP_MUL_MAT && std::strncmp(t->name,"a2306_pw_tile_",14)==0) {
                    auto * w=t->src[0]; auto * x=t->src[1];
                    bool valid=w && x && ggml_is_contiguous(w) && ggml_is_contiguous(x) &&
                        ggml_is_contiguous(t) && t->type==GGML_TYPE_F32 &&
                        (w->type==GGML_TYPE_F16 || w->type==GGML_TYPE_F32) &&
                        (x->type==GGML_TYPE_F16 || x->type==GGML_TYPE_F32) &&
                        w->ne[0]==x->ne[0] && w->ne[0]>0 && w->ne[0]<=65536 &&
                        w->ne[1]>0 && x->ne[1]>0 && x->ne[1]<=256 &&
                        t->ne[0]==w->ne[1] && t->ne[1]==x->ne[1];
                    double e2=0,r2=0,peak=0;
                    if(valid) {
                        const size_t k=w->ne[0];
                        std::vector<float> a(k),b(k);
                        std::vector<ggml_fp16_t> h(k);
                        auto read_row=[&](ggml_tensor * v,int64_t row,std::vector<float> & dst) {
                            if(v->type==GGML_TYPE_F32) ggml_backend_tensor_get(v,dst.data(),row*v->nb[1],k*sizeof(float));
                            else {
                                ggml_backend_tensor_get(v,h.data(),row*v->nb[1],k*sizeof(ggml_fp16_t));
                                for(size_t j=0;j<k;++j) dst[j]=ggml_fp16_to_fp32(h[j]);
                            }
                        };
                        for(int64_t col : {int64_t(0),x->ne[1]-1}) {
                            read_row(x,col,b);
                            for(int64_t row : {int64_t(0),w->ne[1]-1}) {
                                read_row(w,row,a);
                                double ref=0;
                                for(size_t j=0;j<k;++j) ref+=(double)a[j]*b[j];
                                float actual=0;
                                ggml_backend_tensor_get(t,&actual,col*t->nb[1]+row*sizeof(float),sizeof(float));
                                if(!std::isfinite(ref)||!std::isfinite(actual)) valid=false;
                                const double d=actual-ref;
                                e2+=d*d;r2+=ref*ref;peak=std::max(peak,std::abs(d));
                            }
                        }
                    }
                    const double rel=std::sqrt(e2/std::max(r2,1e-20));
                    valid=valid && std::isfinite(rel) && (rel<=0.02 || peak<=0.001);
                    if(profile.path) if(FILE * f=std::fopen(profile.path,"a")) {
                        std::fprintf(f,"A2306_PW_GATE index=%d status=%s relative_rmse=%.9g max_abs=%.9g\n",i,valid?"PASS":"FAIL",rel,peak);
                        std::fclose(f);
                    }
                    if(!valid) {error_msg="A2306 tiled pointwise numerical gate failed";return false;}
                }
                if (projection_probe) matmul_oracle(t,"A",i);
                col2im_oracle(t,"A",i);
                concat_oracle(t,"A",i);
                im2col_oracle(t,"A",i);
                if(layout_probe && deep_audit && profile.path) {
                    auto * src=t->src[0];
                    size_t tested=0,bad=0;
                    if(ggml_is_contiguous(t) && ggml_nelements(t)==ggml_nelements(src) && src->buffer && t->buffer) {
                        const size_t total=ggml_nelements(t);
                        for(size_t p=0;p<total;p+=std::max<size_t>(1,total/32)) {
                            size_t q=p, off=0;
                            for(int d=0;d<4;++d) {
                                off+=(q%src->ne[d])*src->nb[d]; q/=src->ne[d];
                            }
                            float expected=0,actual=0;
                            ggml_backend_tensor_get(src,&expected,off,sizeof(float));
                            ggml_backend_tensor_get(t,&actual,p*sizeof(float),sizeof(float));
                            if(!std::isfinite(expected)||!std::isfinite(actual)||expected!=actual) ++bad;
                            ++tested;
                        }
                    }
                    if(FILE * f=std::fopen(profile.path,"a")) {
                        std::fprintf(f,"A2820_LAYOUT_CHECK index=%d name=%s status=%s tested=%zu mismatches=%zu\n",i,t->name,!tested?"UNAVAILABLE":bad?"FAIL":"PASS",tested,bad);
                        std::fclose(f);
                    }
                }

                if (attention_probe && deep_audit && profile.path) {
                    size_t tested=0,bad=0; double maxerr=0;
                    const bool soft=t->op==GGML_OP_SOFT_MAX;
                    if(t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0]>0 && t->ne[0]<=65536) {
                        size_t width=t->ne[0], rows=ggml_nelements(t)/width;
                        std::vector<float> values(width);
                        for(size_t row=0;row<rows;row+=std::max<size_t>(1,rows/16)) {
                            ggml_backend_tensor_get(t,values.data(),row*width*sizeof(float),width*sizeof(float));
                            double sum=0;
                            for(float v:values) {
                                if(!std::isfinite(v) || (soft && (v<0 || v>1.00001f))) ++bad;
                                sum+=v;
                            }
                            if(soft) maxerr=std::max(maxerr,std::abs(sum-1.0));
                            ++tested;
                        }
                    }
                    if(FILE * f=std::fopen(profile.path,"a")) {
                        std::fprintf(f,"A2820_ATTENTION_CHECK index=%d op=%s status=%s rows=%zu bad=%zu max_row_sum_error=%.9g\n",i,ggml_op_name(t->op),!tested?"UNAVAILABLE":bad||(soft&&maxerr>0.001)?"FAIL":"PASS",tested,bad,maxerr);
                        std::fclose(f);
                    }
                }


                if (!std::strcmp(t->name, "a289_upsample_0")) {
                    fine = true;
                    decoder_stage("A2810_FINE_BEGIN", i + 1);
                }
                begin = i + 1;
            }
        } else {
            compute_status = ggml_backend_sched_graph_compute(state.sched, gf);
        }
    } catch (const std::exception & e) {
        if (profiling) ggml_backend_sched_set_eval_callback(state.sched, nullptr, nullptr);
        error_msg = std::string("Decoder graph exception: ") + e.what();
        if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
            if (FILE * f = std::fopen(path, "a")) {
                std::fprintf(f, "A223_GRAPH_EXCEPTION %s\n", e.what());
                std::fflush(f); fsync(fileno(f)); std::fclose(f);
            }
        }
        // Do not reset or retry a potentially failed Vulkan queue here.
        throw;
    }
    if (profiling) ggml_backend_sched_set_eval_callback(state.sched, nullptr, nullptr);
    if (compute_status != GGML_STATUS_SUCCESS) {
        decoder_stage("GRAPH_COMPUTE_FAILED", static_cast<int>(compute_status));
        error_msg = "Failed to compute graph (GGML status=" + std::to_string(static_cast<int>(compute_status)) + ")";
        ggml_backend_sched_reset(state.sched);
        return false;
    }
    if (const char * mode = std::getenv("VOICESTUDIO_DEC0_CONCAT_PAD");
        mode && std::strcmp(mode, "1") == 0 && !profile.concat_verified) {
        error_msg = "DEC0 concat numerical gate not passed";
        decoder_stage("A264_CONCAT_GATE_NOT_PASSED", n_frames);
        ggml_backend_sched_reset(state.sched);
        return false;
    }
    decoder_stage("GRAPH_COMPUTE_END", n_frames);
    timing.graph_compute_ms = now_ms() - t_compute_start;

    if (std::getenv("VOICESTUDIO_DECODER_NUMERIC_PROBE") && std::getenv("VOICESTUDIO_DECODER_TRACE")) {
        ggml_backend_sched_synchronize(state.sched);
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            auto * t = ggml_graph_node(gf, i);
            if (!(t->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
            const char * name = t->name;
            const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE");
            FILE * f = std::fopen(path, "a");
            if (!f) continue;
            std::fprintf(f, "%lld TENSOR_BEGIN %s type=%d bytes=%zu backend=%s\n",
                (long long)now_ms(), name, (int)t->type, ggml_nbytes(t),
                ggml_backend_sched_get_tensor_backend(state.sched,t)==state.backend && state.backend_cpu ? "GPU" : "CPU_OR_OTHER");
            for (int j=0;j<GGML_MAX_SRC;++j) {
                auto * src=t->src[j];
                if (!src) continue;
                auto backend=ggml_backend_sched_get_tensor_backend(state.sched,src);
                std::fprintf(f,"TENSOR_SOURCE %s slot=%d name=%s type=%d backend=%s\n",
                    name,j,src->name,(int)src->type,
                    backend==state.backend && state.backend_cpu ? "GPU" :
                    backend ? "CPU_OR_OTHER" : "UNASSIGNED");
            }
            std::fflush(f); fsync(fileno(f)); std::fclose(f);
            if (!t->buffer || !ggml_is_contiguous(t) ||
                (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16)) {
                decoder_stage("TENSOR_LAYOUT_SKIPPED", i);
                continue;
            }
            const size_t count = (size_t)ggml_nelements(t);
            const size_t unit = t->type == GGML_TYPE_F32 ? sizeof(float) : sizeof(ggml_fp16_t);
            if (!count || count > 67108864 || ggml_nbytes(t) != count * unit) {
                decoder_stage("TENSOR_SIZE_SKIPPED", i);
                continue;
            }
            std::vector<float> fp32(16384);
            std::vector<ggml_fp16_t> fp16(16384);
            size_t nan_count=0, inf_count=0, finite_count=0;
            double sumsq=0, peak=0;
            for (size_t off=0; off<count; off+=16384) {
                size_t n=std::min((size_t)16384,count-off);
                if (t->type==GGML_TYPE_F32)
                    ggml_backend_tensor_get(t,fp32.data(),off*unit,n*unit);
                else {
                    ggml_backend_tensor_get(t,fp16.data(),off*unit,n*unit);
                    for(size_t j=0;j<n;++j) fp32[j]=ggml_fp16_to_fp32(fp16[j]);
                }
                for(size_t j=0;j<n;++j) {
                    double v=fp32[j];
                    if(std::isnan(v)) ++nan_count;
                    else if(!std::isfinite(v)) ++inf_count;
                    else { ++finite_count; sumsq+=v*v; peak=std::max(peak,std::abs(v)); }
                }
            }
            f=std::fopen(path,"a");
            if(f) {
                std::fprintf(f,"%lld TENSOR_END %s count=%zu nan=%zu inf=%zu peak=%.9g rms=%.9g\n",
                    (long long)now_ms(),name,count,nan_count,inf_count,peak,
                    finite_count ? std::sqrt(sumsq/finite_count) : 0.0);
                std::fflush(f); fsync(fileno(f)); std::fclose(f);
            }
        }
    }

    struct ggml_tensor * audio_tensor = state.decode_audio_tensor;
    if (!audio_tensor) {
        error_msg = "Failed to find audio tensor";
        ggml_backend_sched_reset(state.sched);
        return false;
    }

    if (const char * stage = std::getenv("VOICESTUDIO_DECODER_UPSAMPLE_ONLY");
        stage && std::strcmp(stage, "1") == 0) {
        samples.clear();
        const bool valid = audio_tensor->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(audio_tensor) && audio_tensor->buffer &&
            audio_tensor->ne[0] == (int64_t)n_frames * 4 &&
            audio_tensor->ne[1] == cfg.latent_dim &&
            audio_tensor->ne[2] == 1 && audio_tensor->ne[3] == 1;
        // A2.28.7: borrow Graph A's live output, keeping its scheduler alive.
        bool snapshot_ok = valid && state.backend &&
            ggml_backend_sched_get_tensor_backend(state.sched, audio_tensor) == state.backend &&
            state.backend_cpu;
        ggml_tensor * snapshot = audio_tensor;
        decoder_stage("A287_GRAPH_A_LIVE_OUTPUT", snapshot_ok ? static_cast<int>(ggml_nbytes(snapshot)) : 0);
        ggml_backend_sched_synchronize(state.sched);
        // A2.27.4c: optional second graph, fed only from the independently
        // allocated GPU snapshot. No CPU latent staging and no PCM output.
        bool graph_b_ok = false;
        const char * handoff = std::getenv("VOICESTUDIO_DECODER_GRAPH_B_HANDOFF");
        if (snapshot_ok && handoff && std::strcmp(handoff, "1") == 0) {
            ggml_backend_t backends[] = {state.backend, state.backend_cpu};
            auto * graph_b_sched = ggml_backend_sched_new(backends, nullptr, 2, 4096, false, true);
            if (!graph_b_sched) { error_msg = "Graph B scheduler allocation failed"; return false; }
            decoder_stage("A287_INDEPENDENT_SCHEDULER", n_frames);
            // Graph construction reads this switch; restore it on every exit.
            struct ScopedGraphMode {
                std::string old;
                bool had_old = false;
                ScopedGraphMode() {
                    const char * p = std::getenv("VOICESTUDIO_DECODER_DEC0_ONLY");
                    if (p) { old = p; had_old = true; }
                    setenv("VOICESTUDIO_DECODER_DEC0_ONLY", "1", 1);
                }
                ~ScopedGraphMode() {
                    if (had_old) setenv("VOICESTUDIO_DECODER_DEC0_ONLY", old.c_str(), 1);
                    else unsetenv("VOICESTUDIO_DECODER_DEC0_ONLY");
                }
            } graph_mode;
            decoder_stage("A274_GRAPH_B_BUILD_BEGIN", n_frames);
            // The generic cache helper requires 16 codebook inputs; graph B
            // intentionally has none. Build it directly with an owned context.
            ggml_context * graph_b_ctx = nullptr;
            auto * graph_b = decoder_internal::ops::build_graph_impl(
                *this, n_frames, &graph_b_ctx);
            if (graph_b && graph_b_ctx) {
                auto * latent = ggml_graph_get_tensor(graph_b, "a274_latent_input");
                auto * output_b = ggml_graph_get_tensor(graph_b, "audio");
                if (latent && output_b && latent->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(latent) &&
                    latent->ne[0] == snapshot->ne[0] &&
                    latent->ne[1] == snapshot->ne[1] &&
                    latent->ne[2] == snapshot->ne[2] &&
                    latent->ne[3] == snapshot->ne[3] &&
                    output_b->op == GGML_OP_DUP) {
                    // Borrow the existing allocation; Graph A remains live.
                    latent->buffer = snapshot->buffer;
                    latent->data = snapshot->data;
                    ggml_backend_sched_set_tensor_backend(graph_b_sched, latent, state.backend);
                    // A2.28.6: isolate GPU execution from cross-backend readback.
                    ggml_backend_sched_set_tensor_backend(graph_b_sched, output_b, state.backend);
                    decoder_stage("A274_GRAPH_B_ALLOC_BEGIN", n_frames);
                    if (ggml_backend_sched_alloc_graph(graph_b_sched, graph_b) &&
                        latent->buffer &&
                        ggml_backend_sched_get_tensor_backend(graph_b_sched, latent) == state.backend &&
                        ggml_nbytes(latent) == ggml_nbytes(snapshot)) {
                        // Verify all materialized DEC0 operators are placed on
                        // the primary GPU; the final readback DUP may be CPU.
                        int gpu_compute = 0;
                        int cpu_compute = 0;
                        int other_compute = 0;
                        for (int i = 0; i < ggml_graph_n_nodes(graph_b); ++i) {
                            auto * node = ggml_graph_node(graph_b, i);
                            if (node == output_b || node->op == GGML_OP_NONE ||
                                node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW ||
                                node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE)
                                continue;
                            auto * assigned = ggml_backend_sched_get_tensor_backend(graph_b_sched, node);
                            if (assigned == state.backend) ++gpu_compute;
                            else if (assigned == state.backend_cpu) ++cpu_compute;
                            else ++other_compute;
                        }
                        if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                            if (FILE * f = std::fopen(path, "a")) {
                                std::fprintf(f,
                                    "A275_GRAPH_B_PLACEMENT gpu_compute=%d cpu_compute=%d other_compute=%d\n",
                                    gpu_compute, cpu_compute, other_compute);
                                std::fflush(f); fsync(fileno(f)); std::fclose(f);
                            }
                        }
                        if (gpu_compute == 0 || cpu_compute != 0 || other_compute != 0) {
                            decoder_stage("A275_GRAPH_B_GPU_PLACEMENT_FAILED", n_frames);
                        } else {
                            decoder_stage("A274_GRAPH_B_GPU_INPUT", static_cast<int>(ggml_nbytes(latent)));
                            if (latent->buffer != snapshot->buffer || latent->data != snapshot->data) {
                                error_msg = "Graph B borrowed input was rebound";
                                ggml_backend_sched_free(graph_b_sched);
                                ggml_free(graph_b_ctx);
                                return false;
                            }
                            decoder_stage("A287_DIRECT_GPU_BINDING", n_frames);
                            // Verify the complete GPU-to-GPU handoff before
                            // submitting any DEC0 convolution commands.
                            decoder_stage("A285_HANDOFF_COPY_COMPLETE_UNVERIFIED", n_frames);
                            {
                        decoder_stage("A274_GRAPH_B_COMPUTE_BEGIN", n_frames);
                        ggml_status status = GGML_STATUS_SUCCESS;
                        const int nb = ggml_graph_n_nodes(graph_b);
                        for (int i = 0; i < nb; ++i) {
                            auto * node = ggml_graph_node(graph_b, i);
                            if (ggml_backend_sched_get_tensor_backend(graph_b_sched, node) != state.backend) {
                                status = GGML_STATUS_FAILED;
                                decoder_stage("A2811_NON_GPU_NODE", i);
                                break;
                            }
                            if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                                if (FILE * f = std::fopen(path, "a")) {
                                    std::fprintf(f, "A2811_B_NODE_BEGIN index=%d name=%s op=%s bytes=%zu\n", i, node->name, ggml_op_name(node->op), ggml_nbytes(node));
                                    std::fflush(f); if (deep_audit) fsync(fileno(f)); std::fclose(f);
                                }
                            }
                            auto view = ggml_graph_view(graph_b, i, i + 1);
                            status = timed_compute(&view, 'B', i);
                            if (status != GGML_STATUS_SUCCESS) break;
                            timed_sync(i);
                            decoder_stage("A2811_B_NODE_COMPUTE_END", i);
                            if (!health_probe()) {
                                status = GGML_STATUS_FAILED;
                                decoder_stage("A2811_B_HEALTH_FAILED", i);
                                break;
                            }
                            decoder_stage("A2811_B_NODE_HEALTH_OK", i);
                            im2col_oracle(node,"B",i);
                            concat_oracle(node,"B",i);
                        }
                        if (status == GGML_STATUS_SUCCESS) {
                            ggml_backend_sched_synchronize(graph_b_sched);
                            decoder_stage("A274_GRAPH_B_COMPUTE_COMPLETE", n_frames);
                            // The graph's 'audio' name is only a diagnostic
                            // readback node; these values are DEC0 features.
                            const bool shape_ok = output_b->type == GGML_TYPE_F32 &&
                                ggml_is_contiguous(output_b) && output_b->buffer &&
                                output_b->ne[0] == (int64_t)n_frames * 4 &&
                                output_b->ne[1] == cfg.decoder_dim &&
                                output_b->ne[2] == 1 && output_b->ne[3] == 1;
                            if (shape_ok) {
                                const size_t count = (size_t)ggml_nelements(output_b);
                                std::vector<float> features(count);
                                decoder_stage("A286_GRAPH_B_READBACK_BEGIN", n_frames);
                                timed_get(output_b, features.data(), 0,
                                    count * sizeof(float));
                                // A2.28.19: independent scalar DEC0 oracle on the same live input.
                                // Diagnostic only; never substitute CPU output for GPU audio.
                                {
                                    auto * w = model.dec0_conv_w;
                                    const size_t t = (size_t)latent->ne[0], ci = (size_t)latent->ne[1];
                                    const size_t co = (size_t)output_b->ne[1];
                                    if (w && w->type == GGML_TYPE_F16 && ggml_is_contiguous(w) &&
                                        w->ne[0] == 7 && w->ne[1] == (int64_t)ci && w->ne[2] == (int64_t)co &&
                                        t && co && (!model.dec0_conv_b || (model.dec0_conv_b->type == GGML_TYPE_F32 &&
                                        ggml_is_contiguous(model.dec0_conv_b)))) {
                                        std::vector<float> input(t*ci), bias(co,0);
                                        std::vector<ggml_fp16_t> weights(7*ci);
                                        ggml_backend_tensor_get(latent,input.data(),0,input.size()*sizeof(float));
                                        if (model.dec0_conv_b) ggml_backend_tensor_get(model.dec0_conv_b,bias.data(),0,co*sizeof(float));
                                        double err2=0, ref2=0, maxerr=0;
                                        size_t tested=0;
                                        for (size_t oc=0; oc<co; oc+=std::max<size_t>(1,co/16)) {
                                            ggml_backend_tensor_get(w,weights.data(),oc*weights.size()*sizeof(ggml_fp16_t),weights.size()*sizeof(ggml_fp16_t));
                                            for (size_t pos=0;pos<t;pos+=std::max<size_t>(1,t/16)) {
                                                double ref=bias[oc];
                                                for(size_t ic=0;ic<ci;++ic) for(size_t k=0;k<7;++k) {
                                                    if(pos+k<6) continue;
                                                    float x=input[ic*t+pos+k-6];
                                                    ref+=(double)ggml_fp16_to_fp32(ggml_fp32_to_fp16(x))*ggml_fp16_to_fp32(weights[ic*7+k]);
                                                }
                                                double delta=features[oc*t+pos]-ref;
                                                err2+=delta*delta; ref2+=ref*ref; maxerr=std::max(maxerr,std::abs(delta)); ++tested;
                                            }
                                        }
                                        double rel=std::sqrt(err2/std::max(ref2,1e-20));
                                        if(const char * path=std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                                            if(FILE * f=std::fopen(path,"a")) {
                                                std::fprintf(f,"A2819_B_SCALAR_ORACLE status=%s tested=%zu relative_rmse=%.9g max_abs=%.9g\n",std::isfinite(rel)&&rel<=0.02?"PASS":"FAIL",tested,rel,maxerr);
                                                std::fflush(f); fsync(fileno(f)); std::fclose(f);
                                            }
                                        }
                                    } else decoder_stage("A2819_B_SCALAR_ORACLE_UNAVAILABLE",n_frames);
                                }
                                size_t nonfinite = 0;
                                double energy = 0.0;
                                float peak = 0.0f;
                                for (float v : features) {
                                    if (!std::isfinite(v)) { ++nonfinite; continue; }
                                    energy += (double)v * (double)v;
                                    peak = std::max(peak, std::abs(v));
                                }
                                graph_b_ok = nonfinite == 0 && energy > 0.0 &&
                                    std::isfinite(energy);
                                if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                                    if (FILE * f = std::fopen(path, "a")) {
                                        std::fprintf(f,
                                            "A275_GRAPH_B_FEATURE_GATE status=%s elements=%zu nonfinite=%zu peak=%.9g energy=%.9g\n",
                                            graph_b_ok ? "PASS" : "FAIL", count,
                                            nonfinite, peak, energy);
                                        std::fflush(f); fsync(fileno(f)); std::fclose(f);
                                    }
                                }
                            } else {
                                decoder_stage("A275_GRAPH_B_FEATURE_LAYOUT_INVALID", n_frames);
                            }
                        } else {
                            decoder_stage("A274_GRAPH_B_COMPUTE_FAILED", static_cast<int>(status));
                        }
                            }
                        }
                    } else {
                        decoder_stage("A274_GRAPH_B_ALLOC_OR_PLACEMENT_FAILED", n_frames);
                    }
                } else {
                    decoder_stage("A274_GRAPH_B_INPUT_INVALID", n_frames);
                }
                auto memory_checkpoint = [&](const char * stage) {
                                    if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                                        if (FILE * log = std::fopen(path, "a")) {
                                            std::fprintf(log, "A294_MEMORY stage=%s frames=%d\n", stage, n_frames);
                                            for (const char * file : {"/proc/self/status", "/proc/meminfo"}) {
                                                if (FILE * mem = std::fopen(file, "r")) {
                                                    char line[256];
                                                    while (std::fgets(line, sizeof(line), mem)) {
                                                        if (std::strncmp(line,"VmRSS:",6)==0 || std::strncmp(line,"VmHWM:",6)==0 ||
                                                            std::strncmp(line,"MemAvailable:",13)==0 || std::strncmp(line,"SwapFree:",9)==0)
                                                            std::fprintf(log,"A294_MEMORY %s",line);
                                                    }
                                                    std::fclose(mem);
                                                }
                                            }
                                            std::fflush(log); fsync(fileno(log)); std::fclose(log);
                                        }
                                    }
                };
                memory_checkpoint("after_B");
                if (graph_b_ok && output_b && snapshot && output_b->buffer && snapshot->buffer &&
                    output_b->buffer != snapshot->buffer && !output_b->view_src) {
                    ggml_backend_synchronize(state.backend);
                    ggml_backend_sched_reset(state.sched);
                    decoder_internal::ops::release_cached_decode_graph(*this);
                    ggml_backend_sched_free(state.sched);
                    state.sched = nullptr;
                    decoder_stage("A294_RELEASE_PREVIOUS_AFTER_B", n_frames);
                                memory_checkpoint("after_release_B");
                    graph_b_ok = health_probe();
                }
                // A2.28.14: construct C while B's output allocation remains live.
                if (graph_b_ok) {
                    struct Dec1Mode {
                        std::string old;
                        bool had = false;
                        Dec1Mode() {
                            if (const char * p = std::getenv("VOICESTUDIO_DECODER_DEC1_ONLY")) { old = p; had = true; }
                            setenv("VOICESTUDIO_DECODER_DEC1_ONLY", "1", 1);
                        }
                        ~Dec1Mode() {
                            if (had) setenv("VOICESTUDIO_DECODER_DEC1_ONLY", old.c_str(), 1);
                            else unsetenv("VOICESTUDIO_DECODER_DEC1_ONLY");
                        }
                    } mode;
                    ggml_context * cc = nullptr;
                    auto * gc = decoder_internal::ops::build_graph_impl(*this, n_frames, &cc);
                    auto * sc = ggml_backend_sched_new(backends, nullptr, 2, 4096, false, true);
                    struct CResources {
                        ggml_backend_sched_t sched;
                        ggml_context * ctx;
                        void release() {
                            if (sched) { ggml_backend_sched_free(sched); sched = nullptr; }
                            if (ctx) { ggml_free(ctx); ctx = nullptr; }
                        }
                        ~CResources() { release(); }
                    } resources{sc, cc};
                    bool bound = false;
                    if (gc && cc && sc && output_b) {
                        auto * in = ggml_graph_get_tensor(gc, "a2814_dec1_input");
                        auto * out = ggml_graph_get_tensor(gc, "a2814_dec1_output");
                        if (in && out && in->type == output_b->type &&
                            ggml_are_same_shape(in, output_b) && ggml_is_contiguous(output_b)) {
                            in->buffer = output_b->buffer;
                            in->data = output_b->data;
                            ggml_backend_sched_set_tensor_backend(sc, in, state.backend);
                            ggml_backend_sched_set_tensor_backend(sc, out, state.backend);
                            bound = ggml_backend_sched_alloc_graph(sc, gc) &&
                                in->buffer == output_b->buffer && in->data == output_b->data;
                            if (bound) {
                                for (int i = 0; i < ggml_graph_n_nodes(gc); ++i) {
                                    if (ggml_backend_sched_get_tensor_backend(sc, ggml_graph_node(gc, i)) != state.backend) {
                                        bound = false; break;
                                    }
                                }
                            }
                        }
                    }
                    decoder_stage(bound ? "A2814_C_GPU_BINDING_OK" : "A2814_C_GPU_BINDING_FAILED", n_frames);
                    bool c_ok = false;
                    if (bound) {
                        auto * out = ggml_graph_get_tensor(gc, "a2814_dec1_output");
                        for (int i = 0; i < ggml_graph_n_nodes(gc); ++i) {
                            auto * node = ggml_graph_node(gc, i);
                            if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                                if (FILE * f = std::fopen(path, "a")) {
                                    std::fprintf(f, "A2814_C_NODE_BEGIN index=%d name=%s op=%s bytes=%zu\n", i, node->name, ggml_op_name(node->op), ggml_nbytes(node));
                                    std::fflush(f); if (deep_audit) fsync(fileno(f)); std::fclose(f);
                                }
                            }
                            auto view = ggml_graph_view(gc, i, i + 1);
                            if (timed_compute(&view, 'C', i) != GGML_STATUS_SUCCESS) {
                                bound = false; break;
                            }
                            timed_sync(i);
                            if (!health_probe()) {
                                bound = false; break;
                            }
if (bound && std::strcmp(node->name,"a2814_res_mm_0")==0) matmul_oracle(node,"C",i);
                            if (bound && n_frames > 256 && (!f_conv_gate(node,i) || !f_seam_gate(node,i))) { bound=false; break; }
                             if (bound) col2im_oracle(node,"C",i);
                if (bound) concat_oracle(node,"C",i);
                if (bound) im2col_oracle(node,"C",i);
                                                        decoder_stage("A2814_C_NODE_HEALTH_OK", i);
                        }
                        if (bound && out && out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                            out->ne[0] == (int64_t)n_frames * 32 && out->ne[1] == model.dec_blocks[0].conv_t_w->ne[1] &&
                            out->ne[2] == 1 && out->ne[3] == 1) {
                            std::vector<float> values((size_t)ggml_nelements(out));
                            timed_get(out, values.data(), 0, values.size() * sizeof(float));
                            double energy = 0;
                            c_ok = true;
                            for (float v : values) {
                                if (!std::isfinite(v)) { c_ok = false; break; }
                                energy += (double)v * v;
                            }
                            c_ok = c_ok && std::isfinite(energy) && energy > 0;
                        }
                    }
                    decoder_stage(c_ok ? "A2814_C_FEATURE_GATE_PASS" : "A2814_C_FEATURE_GATE_FAIL", n_frames);
                    if (c_ok) {
                        auto * retained = ggml_graph_get_tensor(gc, "a2814_dec1_output");
                        if (retained && output_b && retained->buffer && output_b->buffer &&
                            retained->buffer != output_b->buffer && !retained->view_src) {
                            ggml_backend_synchronize(state.backend);
                            ggml_backend_sched_free(graph_b_sched);
                            graph_b_sched = nullptr;
                            ggml_free(graph_b_ctx);
                            graph_b_ctx = nullptr;
                            decoder_stage("A294_RELEASE_PREVIOUS_AFTER_C", n_frames);
                                memory_checkpoint("after_release_C");
                            c_ok = health_probe();
                        } else {
                            decoder_stage("A294_RELEASE_DEFERRED_AFTER_C", n_frames);
                        }
                    }
                    if (c_ok) {
                        struct Dec2Mode {
                            std::string old;
                            bool had = false;
                            Dec2Mode() {
                                if (const char * p = std::getenv("VOICESTUDIO_DECODER_DEC2_ONLY")) { old = p; had = true; }
                                setenv("VOICESTUDIO_DECODER_DEC2_ONLY", "1", 1);
                            }
                            ~Dec2Mode() {
                                if (had) setenv("VOICESTUDIO_DECODER_DEC2_ONLY", old.c_str(), 1);
                                else unsetenv("VOICESTUDIO_DECODER_DEC2_ONLY");
                            }
                        } dmode;
                        CResources dr{nullptr, nullptr};
                        auto * gd = decoder_internal::ops::build_graph_impl(*this, n_frames, &dr.ctx);
                        dr.sched = ggml_backend_sched_new(backends, nullptr, 2, 4096, false, true);
                        auto * source = ggml_graph_get_tensor(gc, "a2814_dec1_output");
                        bool d_ok = false;
                        if (gd && dr.ctx && dr.sched && source) {
                            auto * in = ggml_graph_get_tensor(gd, "a2815_dec2_input");
                            auto * out = ggml_graph_get_tensor(gd, "a2815_dec2_output");
                            if (in && out && in->type == source->type && ggml_are_same_shape(in, source) && ggml_is_contiguous(source)) {
                                in->buffer = source->buffer;
                                in->data = source->data;
                                ggml_backend_sched_set_tensor_backend(dr.sched, in, state.backend);
                                ggml_backend_sched_set_tensor_backend(dr.sched, out, state.backend);
                                d_ok = ggml_backend_sched_alloc_graph(dr.sched, gd) &&
                                    in->buffer == source->buffer && in->data == source->data;
                                for (int i = 0; d_ok && i < ggml_graph_n_nodes(gd); ++i)
                                    d_ok = ggml_backend_sched_get_tensor_backend(dr.sched, ggml_graph_node(gd, i)) == state.backend;
                                decoder_stage(d_ok ? "A2815_D_GPU_BINDING_OK" : "A2815_D_GPU_BINDING_FAILED", n_frames);
                                for (int i = 0; d_ok && i < ggml_graph_n_nodes(gd); ++i) {
                                    auto * node = ggml_graph_node(gd, i);
                                    if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                                        if (FILE * f = std::fopen(path, "a")) {
                                            std::fprintf(f, "A2815_D_NODE_BEGIN index=%d name=%s op=%s bytes=%zu\n", i, node->name, ggml_op_name(node->op), ggml_nbytes(node));
                                            std::fflush(f); if (deep_audit) fsync(fileno(f)); std::fclose(f);
                                        }
                                    }
                                    auto view = ggml_graph_view(gd, i, i+1);
                                    d_ok = timed_compute(&view, 'D', i) == GGML_STATUS_SUCCESS;
                                    if (d_ok) { timed_sync(i); d_ok = health_probe(); }
                                    if (d_ok && std::strcmp(node->name,"a2814_res_mm_0")==0) matmul_oracle(node,"D",i);
                            if (d_ok && n_frames > 256) d_ok = f_conv_gate(node,i) && f_seam_gate(node,i);
                             if (d_ok) col2im_oracle(node,"D",i);
                if (d_ok) concat_oracle(node,"D",i);
                if (d_ok) im2col_oracle(node,"D",i);
                            if (d_ok) decoder_stage("A2815_D_NODE_HEALTH_OK", i);
                                }
                                d_ok = d_ok && out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                                    out->ne[0] == (int64_t)n_frames * 160 && out->ne[1] == model.dec_blocks[1].conv_t_w->ne[1] &&
                                    out->ne[2] == 1 && out->ne[3] == 1;
                                if (d_ok) {
                                    std::vector<float> values(65536);
                                    double energy = 0;
                                    const size_t count = ggml_nelements(out);
                                    for (size_t off = 0; d_ok && off < count; off += values.size()) {
                                        const size_t len = std::min(values.size(), count-off);
                                        timed_get(out, values.data(), off*sizeof(float), len*sizeof(float));
                                        for (size_t j=0; j<len; ++j) {
                                            if (!std::isfinite(values[j])) { d_ok=false; break; }
                                            energy += (double)values[j]*values[j];
                                        }
                                    }
                                    d_ok = d_ok && std::isfinite(energy) && energy > 0;
                                }
                            }
                        }
                        decoder_stage(d_ok ? "A2815_D_FEATURE_GATE_PASS" : "A2815_D_FEATURE_GATE_FAIL", n_frames);
                        if (d_ok) {
                            auto * retained = ggml_graph_get_tensor(gd, "a2815_dec2_output");
                            auto * retired = ggml_graph_get_tensor(gc, "a2814_dec1_output");
                            if (retained && retired && retained->buffer && retired->buffer &&
                                retained->buffer != retired->buffer && !retained->view_src) {
                                ggml_backend_synchronize(state.backend);
                                resources.release();
                                decoder_stage("A294_RELEASE_PREVIOUS_AFTER_D", n_frames);
                                memory_checkpoint("after_release_D");
                                d_ok = health_probe();
                            } else {
                                decoder_stage("A294_RELEASE_DEFERRED_AFTER_D", n_frames);
                            }
                        }
                        if (d_ok) {
                            struct Dec3Mode {
                                std::string old;
                                bool had = false;
                                Dec3Mode() {
                                    if (const char * p = std::getenv("VOICESTUDIO_DECODER_DEC3_ONLY")) { old = p; had = true; }
                                    setenv("VOICESTUDIO_DECODER_DEC3_ONLY", "1", 1);
                                }
                                ~Dec3Mode() {
                                    if (had) setenv("VOICESTUDIO_DECODER_DEC3_ONLY", old.c_str(), 1);
                                    else unsetenv("VOICESTUDIO_DECODER_DEC3_ONLY");
                                }
                            } emode;
                            CResources er{nullptr, nullptr};
                            auto * ge = decoder_internal::ops::build_graph_impl(*this, n_frames, &er.ctx);
                            er.sched = ggml_backend_sched_new(backends, nullptr, 2, 4096, false, true);
                            auto * source = ggml_graph_get_tensor(gd, "a2815_dec2_output");
                            bool e_ok = false;
                            if (ge && er.ctx && er.sched && source) {
                                auto * in = ggml_graph_get_tensor(ge, "a2816_dec3_input");
                                auto * out = ggml_graph_get_tensor(ge, "a2816_dec3_output");
                                if (in && out && in->type == source->type && ggml_are_same_shape(in, source) && ggml_is_contiguous(source)) {
                                    in->buffer = source->buffer;
                                    in->data = source->data;
                                    ggml_backend_sched_set_tensor_backend(er.sched, in, state.backend);
                                    ggml_backend_sched_set_tensor_backend(er.sched, out, state.backend);
                                    e_ok = ggml_backend_sched_alloc_graph(er.sched, ge) &&
                                        in->buffer == source->buffer && in->data == source->data;
                                    for (int i = 0; e_ok && i < ggml_graph_n_nodes(ge); ++i)
                                        e_ok = ggml_backend_sched_get_tensor_backend(er.sched, ggml_graph_node(ge, i)) == state.backend;
                                    decoder_stage(e_ok ? "A2816_E_GPU_BINDING_OK" : "A2816_E_GPU_BINDING_FAILED", n_frames);
                                    for (int i = 0; e_ok && i < ggml_graph_n_nodes(ge); ++i) {
                                        auto * node = ggml_graph_node(ge, i);
                                        if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                                            if (FILE * f = std::fopen(path, "a")) {
                                                std::fprintf(f, "A2816_E_NODE_BEGIN index=%d name=%s op=%s bytes=%zu\n", i, node->name, ggml_op_name(node->op), ggml_nbytes(node));
                                                std::fflush(f); if (deep_audit) fsync(fileno(f)); std::fclose(f);
                                            }
                                        }
                                        auto view = ggml_graph_view(ge, i, i+1);
                                        e_ok = timed_compute(&view, 'E', i) == GGML_STATUS_SUCCESS;
                                        if (e_ok) { timed_sync(i); e_ok = health_probe(); }
                                        if (e_ok && std::strcmp(node->name,"a2814_res_mm_0")==0) matmul_oracle(node,"E",i);
                            if (e_ok && n_frames > 256) e_ok = f_conv_gate(node,i) && f_seam_gate(node,i);
                             if (e_ok) col2im_oracle(node,"E",i);
                if (e_ok) concat_oracle(node,"E",i);
                if (e_ok) im2col_oracle(node,"E",i);
                            if (e_ok) decoder_stage("A2816_E_NODE_HEALTH_OK", i);
                                    }
                                    e_ok = e_ok && out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                                        out->ne[0] == (int64_t)n_frames * 640 && out->ne[1] == model.dec_blocks[2].conv_t_w->ne[1] &&
                                        out->ne[2] == 1 && out->ne[3] == 1;
                                    if (e_ok) {
                                        std::vector<float> values(65536);
                                        double energy = 0;
                                        const size_t count = ggml_nelements(out);
                                        for (size_t off = 0; e_ok && off < count; off += values.size()) {
                                            const size_t len = std::min(values.size(), count-off);
                                            timed_get(out, values.data(), off*sizeof(float), len*sizeof(float));
                                            for (size_t j=0; j<len; ++j) {
                                                if (!std::isfinite(values[j])) { e_ok=false; break; }
                                                energy += (double)values[j]*values[j];
                                            }
                                        }
                                        e_ok = e_ok && std::isfinite(energy) && energy > 0;
                                    }
                                }
                            }
                            decoder_stage(e_ok ? "A2816_E_FEATURE_GATE_PASS" : "A2816_E_FEATURE_GATE_FAIL", n_frames);
                        if (e_ok) {
                            auto * retained = ggml_graph_get_tensor(ge, "a2816_dec3_output");
                            auto * retired = ggml_graph_get_tensor(gd, "a2815_dec2_output");
                            if (retained && retired && retained->buffer && retired->buffer &&
                                retained->buffer != retired->buffer && !retained->view_src) {
                                ggml_backend_synchronize(state.backend);
                                dr.release();
                                decoder_stage("A294_RELEASE_PREVIOUS_AFTER_E", n_frames);
                                memory_checkpoint("after_release_E");
                                e_ok = health_probe();
                            } else {
                                decoder_stage("A294_RELEASE_DEFERRED_AFTER_E", n_frames);
                            }
                        }
                            if (e_ok) {
                                struct Dec4Mode {
                                    std::string old;
                                    bool had = false;
                                    Dec4Mode() {
                                        if (const char * p = std::getenv("VOICESTUDIO_DECODER_DEC4_ONLY")) { old = p; had = true; }
                                        setenv("VOICESTUDIO_DECODER_DEC4_ONLY", "1", 1);
                                    }
                                    ~Dec4Mode() {
                                        if (had) setenv("VOICESTUDIO_DECODER_DEC4_ONLY", old.c_str(), 1);
                                        else unsetenv("VOICESTUDIO_DECODER_DEC4_ONLY");
                                    }
                                } fmode;
                                CResources fr{nullptr, nullptr};
                                CResources alternate{nullptr, nullptr};
                                ggml_cgraph * gf4 = nullptr;
                                auto * source = ggml_graph_get_tensor(ge, "a2816_dec3_output");
                                bool f_ok = true;
                                const char * split_f = std::getenv("VOICESTUDIO_DECODER_F_SPLIT");
                                const bool split = n_frames > 256 || (split_f && std::strcmp(split_f,"1")==0);
                                 if (n_frames > 256) decoder_stage("A2306_LONG_F_SPLIT", n_frames);
                                struct FSubstageEnv {
                                    std::string old;
                                    bool had = false;
                                    FSubstageEnv() {
                                        if (const char * p=std::getenv("VOICESTUDIO_DECODER_F_SUBSTAGE")) { old=p; had=true; }
                                    }
                                    ~FSubstageEnv() {
                                        if(had) setenv("VOICESTUDIO_DECODER_F_SUBSTAGE",old.c_str(),1);
                                        else unsetenv("VOICESTUDIO_DECODER_F_SUBSTAGE");
                                    }
                                } substage_env;
                                CResources * previous = nullptr;
                                for (int sub=0; f_ok && sub<(split?4:1); ++sub) {
                                    // Last subgraph always resides in fr for the existing G handoff.
                                    auto & slot = split && sub%2==0 ? alternate : fr;
                                    if (split) {
                                        const auto value=std::to_string(sub);
                                        if(setenv("VOICESTUDIO_DECODER_F_SUBSTAGE",value.c_str(),1)!=0) { f_ok=false; break; }
                                    } else unsetenv("VOICESTUDIO_DECODER_F_SUBSTAGE");
                                    gf4=decoder_internal::ops::build_graph_impl(*this,n_frames,&slot.ctx);
                                    slot.sched=ggml_backend_sched_new(backends,nullptr,2,4096,false,true);
                                    f_ok=false;
                                if (gf4 && slot.ctx && slot.sched && source) {
                                    auto * in = ggml_graph_get_tensor(gf4, "a2817_dec4_input");
                                    auto * out = ggml_graph_get_tensor(gf4, "a2817_dec4_output");
                                    if (in && out && in->type == source->type && ggml_are_same_shape(in, source) && ggml_is_contiguous(source)) {
                                        in->buffer = source->buffer;
                                        in->data = source->data;
                                        ggml_backend_sched_set_tensor_backend(slot.sched, in, state.backend);
                                        ggml_backend_sched_set_tensor_backend(slot.sched, out, state.backend);
                                        f_ok = ggml_backend_sched_alloc_graph(slot.sched, gf4) &&
                                            in->buffer == source->buffer && in->data == source->data;
                                        for (int i = 0; f_ok && i < ggml_graph_n_nodes(gf4); ++i)
                                            f_ok = ggml_backend_sched_get_tensor_backend(slot.sched, ggml_graph_node(gf4, i)) == state.backend;
                                        decoder_stage(f_ok ? "A2817_F_GPU_BINDING_OK" : "A2817_F_GPU_BINDING_FAILED", n_frames);
                                        if (f_ok) {
                                            memory_checkpoint("F_after_alloc");
                                            if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                                                if (FILE * f = std::fopen(path, "a")) {
                                                    for (int i=0; i<ggml_graph_n_nodes(gf4); ++i) {
                                                        auto * t=ggml_graph_node(gf4,i);
                                                        if (ggml_nbytes(t) >= 16ULL*1024*1024)
                                                            std::fprintf(f,"A2302_F_LARGE_TENSOR index=%d op=%s name=%s bytes=%zu view=%d\n",i,ggml_op_name(t->op),t->name,ggml_nbytes(t),t->view_src!=nullptr);
                                                    }
                                                    std::fclose(f);
                                                }
                                            }
                                        }
                                        for (int i = 0; f_ok && i < ggml_graph_n_nodes(gf4); ++i) {
                                            auto * node = ggml_graph_node(gf4, i);
                                            if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                                                if (FILE * f = std::fopen(path, "a")) {
                                                    std::fprintf(f, "A2817_F_NODE_BEGIN index=%d name=%s op=%s bytes=%zu\n", i, node->name, ggml_op_name(node->op), ggml_nbytes(node));
                                                    std::fflush(f); if (deep_audit) fsync(fileno(f)); std::fclose(f);
                                                }
                                            }
                                            auto view = ggml_graph_view(gf4, i, i+1);
                                            f_ok = timed_compute(&view, 'F', i) == GGML_STATUS_SUCCESS;
                                            if (f_ok) { timed_sync(i); f_ok = health_probe(); }
                                            if (f_ok && std::strcmp(node->name,"a2814_res_mm_0")==0) matmul_oracle(node,"F",i);
                            if (f_ok) col2im_oracle(node,"F",i);
                if (f_ok) concat_oracle(node,"F",i);
                if (f_ok) im2col_oracle(node,"F",i);
                            if (f_ok && split) f_ok = f_conv_gate(node,i) && f_seam_gate(node,i);
                            if (f_ok) decoder_stage("A2817_F_NODE_HEALTH_OK", i);
                            if (f_ok && (i % 16 == 15 || i+1 == ggml_graph_n_nodes(gf4))) memory_checkpoint("F_compute");
                                        }
                                        f_ok = f_ok && out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                                            out->ne[0] == (int64_t)n_frames * 1920 && out->ne[1] == model.dec_blocks[3].conv_t_w->ne[1] &&
                                            out->ne[2] == 1 && out->ne[3] == 1;
                                        if (f_ok) {
                                            std::vector<float> values(65536);
                                            double energy = 0;
                                            const size_t count = ggml_nelements(out);
                                            for (size_t off = 0; f_ok && off < count; off += values.size()) {
                                                const size_t len = std::min(values.size(), count-off);
                                                timed_get(out, values.data(), off*sizeof(float), len*sizeof(float));
                                                for (size_t j=0; j<len; ++j) {
                                                    if (!std::isfinite(values[j])) { f_ok=false; break; }
                                                    energy += (double)values[j]*values[j];
                                                }
                                            }
                                            f_ok = f_ok && std::isfinite(energy) && energy > 0;
                                        }
                                    }
                                }
                                    if (f_ok && split) {
                                        auto * next=ggml_graph_get_tensor(gf4,"a2817_dec4_output");
                                        if (!next || !next->buffer || !source || !source->buffer ||
                                            next->buffer==source->buffer || next->view_src) { f_ok=false; break; }
                                        ggml_backend_synchronize(state.backend);
                                        if(previous) previous->release();
                                        else {
                                            er.release();
                                            decoder_stage("A2302_F_RELEASE_E",sub);
                                        }
                                        source=next;
                                        previous=&slot;
                                        decoder_stage("A2302_F_SUBSTAGE_PASS",sub);
                                        memory_checkpoint("F_substage_release");
                                        f_ok=health_probe();
                                    }
                                }
                                decoder_stage(f_ok ? "A2817_F_FEATURE_GATE_PASS" : "A2817_F_FEATURE_GATE_FAIL", n_frames);
                        if (f_ok) {
                            auto * retained = ggml_graph_get_tensor(gf4, "a2817_dec4_output");
                            auto * retired = split ? nullptr : ggml_graph_get_tensor(ge, "a2816_dec3_output");
                            if (split) {
                                memory_checkpoint("after_release_F");
                            } else if (retained && retired && retained->buffer && retired->buffer &&
                                retained->buffer != retired->buffer && !retained->view_src) {
                                ggml_backend_synchronize(state.backend);
                                er.release();
                                decoder_stage("A294_RELEASE_PREVIOUS_AFTER_F", n_frames);
                                memory_checkpoint("after_release_F");
                                f_ok = health_probe();
                            } else {
                                decoder_stage("A294_RELEASE_DEFERRED_AFTER_F", n_frames);
                            }
                        }
                                if (f_ok) {
                                    memory_checkpoint("before_G");
                                    struct FinalMode {
                                        std::string old;
                                        bool had = false;
                                        FinalMode() {
                                            if (const char * p = std::getenv("VOICESTUDIO_DECODER_FINAL_ONLY")) { old = p; had = true; }
                                            setenv("VOICESTUDIO_DECODER_FINAL_ONLY", "1", 1);
                                        }
                                        ~FinalMode() {
                                            if (had) setenv("VOICESTUDIO_DECODER_FINAL_ONLY", old.c_str(), 1);
                                            else unsetenv("VOICESTUDIO_DECODER_FINAL_ONLY");
                                        }
                                    } mode;
                                    CResources gr{nullptr, nullptr};
                                    auto * graph = decoder_internal::ops::build_graph_impl(*this, n_frames, &gr.ctx);
                                    gr.sched = ggml_backend_sched_new(backends, nullptr, 2, 4096, false, true);
                                    auto * source = ggml_graph_get_tensor(gf4, "a2817_dec4_output");
                                    // A2.30.1: pack a time slice without changing channel order.
                                    // The bounded host staging row is a transport buffer, not CPU inference.
                                    auto upload_final_tile = [&](ggml_tensor * dst, size_t begin, size_t count) -> bool {
                                        if (!source || !dst || source->type != GGML_TYPE_F32 ||
                                            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(source) ||
                                            !ggml_is_contiguous(dst) || !source->buffer || !dst->buffer ||
                                            source->ne[2] != 1 || source->ne[3] != 1 ||
                                            dst->ne[2] != 1 || dst->ne[3] != 1 ||
                                            source->ne[1] != dst->ne[1] || dst->ne[0] != (int64_t)count ||
                                            begin > (size_t)source->ne[0] || count == 0 ||
                                            count > (size_t)source->ne[0] - begin) return false;
                                        std::vector<float> row(count);
                                        for (int64_t c = 0; c < source->ne[1]; ++c) {
                                            ggml_backend_tensor_get(source, row.data(),
                                                (size_t)c * source->nb[1] + begin * sizeof(float), count * sizeof(float));
                                            ggml_backend_tensor_set(dst, row.data(),
                                                (size_t)c * dst->nb[1], count * sizeof(float));
                                        }
                                        return health_probe();
                                    };
                                    auto final_scalar_gate = [&]() -> bool {
                                                // A2.28.19: capture sparse source samples before evaluating
                                                // the independent final head reference. No CPU audio fallback.
                                                auto * w = model.dec6_conv_w;
                                                auto * alpha = model.dec5_snake_alpha;
                                                auto * beta = model.dec5_snake_beta;
                                                const size_t t = (size_t)source->ne[0], ch = (size_t)source->ne[1];
                                                if (w && alpha && beta && w->type == GGML_TYPE_F16 &&
                                                    alpha->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32 &&
                                                    ggml_is_contiguous(w) && ggml_is_contiguous(alpha) && ggml_is_contiguous(beta) &&
                                                    w->ne[0]==7 && w->ne[1]==(int64_t)ch && ggml_nelements(w)==(int64_t)(7*ch) &&
                                                    ggml_nelements(alpha)==(int64_t)ch && ggml_nelements(beta)==(int64_t)ch &&
                                                    t==samples.size() && (!model.dec6_conv_b || model.dec6_conv_b->type==GGML_TYPE_F32)) {
                                                    std::vector<ggml_fp16_t> weights(7*ch);
                                                    std::vector<float> a(ch), b(ch), row(t);
                                                    ggml_backend_tensor_get(w,weights.data(),0,weights.size()*sizeof(ggml_fp16_t));
                                                    ggml_backend_tensor_get(alpha,a.data(),0,ch*sizeof(float));
                                                    ggml_backend_tensor_get(beta,b.data(),0,ch*sizeof(float));
                                                    float bias=0;
                                                    if(model.dec6_conv_b) ggml_backend_tensor_get(model.dec6_conv_b,&bias,0,sizeof(float));
                                                    std::vector<size_t> positions;
                                                    for(size_t p=0;p<t;p+=std::max<size_t>(1,t/64)) positions.push_back(p);
                                                    for(size_t p=32768;p<t;p+=32768) for(size_t j=p-6;j<std::min(t,p+7);++j) positions.push_back(j);
                                                    std::vector<double> refs(positions.size(),bias);
                                                    for(size_t c=0;c<ch;++c) {
                                                        ggml_backend_tensor_get(source,row.data(),c*t*sizeof(float),t*sizeof(float));
                                                        for(size_t j=0;j<positions.size();++j) for(size_t k=0;k<7;++k) {
                                                            if(positions[j]+k<6) continue;
                                                            const float x=row[positions[j]+k-6];
                                                            const float z=std::sin(std::exp(a[c])*x);
                                                            const float y=x+z*z/(std::exp(b[c])+1e-9f);
                                                            refs[j]+=(double)ggml_fp16_to_fp32(ggml_fp32_to_fp16(y))*ggml_fp16_to_fp32(weights[c*7+k]);
                                                        }
                                                    }
                                                    double e2=0,r2=0,peak=0;
                                                    for(size_t j=0;j<positions.size();++j) {
                                                        double ref=std::tanh(refs[j]), delta=samples[positions[j]]-ref;
                                                        e2+=delta*delta; r2+=ref*ref; peak=std::max(peak,std::abs(delta));
                                                    }
                                                    double rel=std::sqrt(e2/std::max(r2,1e-20));
                                                    if(const char * path=std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                                                        if(FILE * f=std::fopen(path,"a")) {
                                                            std::fprintf(f,"A2819_G_SCALAR_ORACLE status=%s tested=%zu relative_rmse=%.9g max_abs=%.9g\n",std::isfinite(rel)&&rel<=0.02&&peak<=0.002?"PASS":"FAIL",positions.size(),rel,peak);
                                                            std::fflush(f); fsync(fileno(f)); std::fclose(f);
                                                        }
                                                    }
                                                    return std::isfinite(rel)&&rel<=0.02&&peak<=0.002;
                                                }
                                                decoder_stage("A2819_G_SCALAR_ORACLE_UNAVAILABLE",n_frames);
                                                return false;
                                    };
                                    bool ok = false;
                                    // Opt-in until tiled output has passed independent numerical validation.
                                    const char * tiled = std::getenv("VOICESTUDIO_DECODER_FINAL_TILED");
                                    if ((n_frames > 256 || (tiled && std::strcmp(tiled, "1") == 0)) && source &&
                                        source->type == GGML_TYPE_F32 && ggml_is_contiguous(source) &&
                                        source->ne[0] == (int64_t)n_frames * 1920) {
                                        gr.release();
                                        const size_t total = (size_t)source->ne[0];
                                        constexpr size_t block = 32768;
                                        samples.resize(total);
                                        ok = true;
                                        struct TileEnv {
                                            std::string old;
                                            bool had = false;
                                            TileEnv() { if (const char * p = std::getenv("VOICESTUDIO_DECODER_FINAL_TILE_SAMPLES")) { old=p; had=true; } }
                                            ~TileEnv() { if(had) setenv("VOICESTUDIO_DECODER_FINAL_TILE_SAMPLES",old.c_str(),1); else unsetenv("VOICESTUDIO_DECODER_FINAL_TILE_SAMPLES"); }
                                        } tile_env;
                                        CResources tr{nullptr,nullptr};
                                        ggml_cgraph * tg=nullptr;
                                        ggml_tensor * ti=nullptr, * to=nullptr;
                                        size_t allocated_count=0;
                                        for (size_t pos=0; ok && pos<total; pos+=block) {
                                            const size_t len=std::min(block,total-pos);
                                            const size_t halo=std::min<size_t>(6,pos);
                                            const size_t count=len+halo;
                                            if (allocated_count != count) {
                                                tr.release();
                                                tg=nullptr; ti=nullptr; to=nullptr;
                                                const std::string size=std::to_string(count);
                                                if(setenv("VOICESTUDIO_DECODER_FINAL_TILE_SAMPLES",size.c_str(),1)!=0){ok=false;break;}
                                                tg=decoder_internal::ops::build_graph_impl(*this,n_frames,&tr.ctx);
                                                tr.sched=ggml_backend_sched_new(backends,nullptr,2,4096,false,true);
                                                if(!tg||!tr.ctx||!tr.sched){ok=false;break;}
                                                ti=ggml_graph_get_tensor(tg,"a2818_final_input");
                                                to=ggml_graph_get_tensor(tg,"a2818_final_audio");
                                                if(!ti||!to){ok=false;break;}
                                                ggml_backend_sched_set_tensor_backend(tr.sched,ti,state.backend);
                                                ggml_backend_sched_set_tensor_backend(tr.sched,to,state.backend);
                                                ok=ggml_backend_sched_alloc_graph(tr.sched,tg);
                                                for(int i=0;ok&&i<ggml_graph_n_nodes(tg);++i)
                                                    ok=ggml_backend_sched_get_tensor_backend(tr.sched,ggml_graph_node(tg,i))==state.backend;
                                                if(ok){allocated_count=count;decoder_stage("A2301_G_TILE_ALLOC",(int)count);}
                                            } else {
                                                decoder_stage("A2301_G_TILE_REUSE",(int)count);
                                            }
                                            if(ok) ok=upload_final_tile(ti,pos-halo,count);
                                            for(int i=0;ok&&i<ggml_graph_n_nodes(tg);++i){
                                                auto view=ggml_graph_view(tg,i,i+1);
                                                ok=timed_compute(&view,'G',i)==GGML_STATUS_SUCCESS;
                                                if(ok){timed_sync(i);ok=health_probe();}
                                            }
                                            ok=ok&&to->type==GGML_TYPE_F32&&ggml_is_contiguous(to)&&ggml_nelements(to)==(int64_t)count;
                                            if(ok){
                                                timed_get(to,samples.data()+pos,halo*sizeof(float),len*sizeof(float));
                                                decoder_stage("A2301_G_TILE_COMPLETE",(int)pos);
                                            }
                                        }
                                        double energy=0;
                                        if(ok) for(float v:samples){if(!std::isfinite(v)||std::abs(v)>1.00001f){ok=false;break;}energy+=(double)v*v;}
                                        ok=ok&&std::isfinite(energy)&&energy>0;
                                        if(ok) ok=final_scalar_gate();
                                        decoder_stage(ok?"A2301_G_TILE_NUMERIC_GATE_PASS":"A2301_G_TILE_FAILED",n_frames);
                                    } else if (graph && gr.ctx && gr.sched && source) {
                                        auto * in = ggml_graph_get_tensor(graph, "a2818_final_input");
                                        auto * out = ggml_graph_get_tensor(graph, "a2818_final_audio");
                                        if (in && out && in->type == source->type && ggml_are_same_shape(in, source) && ggml_is_contiguous(source)) {
                                            in->buffer = source->buffer;
                                            in->data = source->data;
                                            ggml_backend_sched_set_tensor_backend(gr.sched, in, state.backend);
                                            ggml_backend_sched_set_tensor_backend(gr.sched, out, state.backend);
                                            ok = ggml_backend_sched_alloc_graph(gr.sched, graph) &&
                                                in->buffer == source->buffer && in->data == source->data;
                                            for (int i = 0; ok && i < ggml_graph_n_nodes(graph); ++i)
                                                ok = ggml_backend_sched_get_tensor_backend(gr.sched, ggml_graph_node(graph, i)) == state.backend;
                                            decoder_stage(ok ? "A2818_G_GPU_BINDING_OK" : "A2818_G_GPU_BINDING_FAILED", n_frames);
                                            for (int i = 0; ok && i < ggml_graph_n_nodes(graph); ++i) {
                                                auto * node = ggml_graph_node(graph, i);
                                                if (const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE")) {
                                                    if (FILE * f = std::fopen(path, "a")) {
                                                        std::fprintf(f, "A2818_G_NODE_BEGIN index=%d name=%s op=%s bytes=%zu\n", i, node->name, ggml_op_name(node->op), ggml_nbytes(node));
                                                        std::fflush(f); if (deep_audit) fsync(fileno(f)); std::fclose(f);
                                                    }
                                                }
                                                auto view = ggml_graph_view(graph, i, i+1);
                                                ok = timed_compute(&view, 'G', i) == GGML_STATUS_SUCCESS;
                                                if (ok) { timed_sync(i); ok = health_probe(); }
                                                if (ok) decoder_stage("A2818_G_NODE_HEALTH_OK", i);
                                            }
                                            ok = ok && out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                                                ggml_nelements(out) == (int64_t)n_frames * 1920;
                                            if (ok) {
                                                samples.resize((size_t)ggml_nelements(out));
                                                double energy = 0;
                                                for (size_t off = 0; off < samples.size(); off += 65536) {
                                                    const size_t len = std::min<size_t>(65536, samples.size()-off);
                                                    timed_get(out, samples.data()+off, off*sizeof(float), len*sizeof(float));
                                                }
                                                if (!final_scalar_gate()) ok=false;
                                                for (float v : samples) {
                                                    if (!std::isfinite(v) || std::abs(v)>1.00001f) { ok=false; break; }
                                                    energy += (double)v*v;
                                                }
                                                ok = ok && std::isfinite(energy) && energy > 0;
                                            }
                                        }
                                    }
                                    decoder_stage(ok ? "A2818_G_AUDIO_GATE_PASS" : "A2818_G_AUDIO_GATE_FAIL", n_frames);
                                    if (!ok) samples.clear();
                                }

                            }

                        }

                    }
                    // CResources releases C before B is released.
                }
                if (graph_b_sched) {
                    ggml_backend_sched_reset(graph_b_sched);
                    ggml_backend_sched_free(graph_b_sched);
                }
                if (graph_b_ctx) ggml_free(graph_b_ctx);
            } else {
                ggml_backend_sched_free(graph_b_sched);
                if (graph_b_ctx) ggml_free(graph_b_ctx);
                decoder_stage("A274_GRAPH_B_BUILD_FAILED", n_frames);
            }
            decoder_stage(graph_b_ok ? "A274_GRAPH_B_HANDOFF_COMPLETE" :
                "A274_GRAPH_B_HANDOFF_FAILED", n_frames);
        }
        if (state.sched) ggml_backend_sched_reset(state.sched);
        decoder_internal::ops::release_cached_decode_graph(*this);
        if (!state.sched) {
            ggml_backend_t restored[] = {state.backend, state.backend_cpu};
            state.sched = ggml_backend_sched_new(restored, nullptr, 2, QWEN3_TTS_DEC_MAX_NODES, false, true);
            if (!state.sched) { samples.clear(); error_msg = "Failed to restore decoder scheduler"; return false; }
        }
        const bool handoff_requested = handoff && std::strcmp(handoff, "1") == 0;
        if (handoff_requested && valid && snapshot_ok && graph_b_ok &&
            samples.size() == (size_t)n_frames * 1920) {
            decoder_stage("A2818_GPU_AUDIO_COMPLETE", n_frames);
            error_msg.clear();
            return true;
        }
        samples.clear();
        if (!valid) {
            decoder_stage("A276_GRAPH_A_LAYOUT_FAILED", n_frames);
            error_msg = "Graph A output shape, type or buffer invalid";
        } else if (!snapshot_ok) {
            decoder_stage("A276_GPU_SNAPSHOT_FAILED", n_frames);
            error_msg = "Graph A GPU snapshot allocation, transfer or lifetime check failed";
        } else if (handoff_requested && !graph_b_ok) {
            decoder_stage("A276_GRAPH_B_FAILED", n_frames);
            error_msg = "Graph B GPU handoff, placement, execution or feature gate failed";
        } else {
            decoder_stage(handoff_requested ? "A276_GRAPH_B_DIAGNOSTIC_COMPLETE" :
                "A273_GRAPH_A_COMPLETE", n_frames);
            error_msg = handoff_requested ?
                "Graph A to Graph B diagnostic completed; no audio generated" :
                "Graph A GPU snapshot diagnostic completed; no audio generated";
        }
        return false;
    }

    if (const char * prefix = std::getenv("VOICESTUDIO_DECODER_PREFIX_ONLY");
        prefix && std::strcmp(prefix, "1") == 0) {
        decoder_stage("A254_PREFIX_COMPUTE_COMPLETE", n_frames);
        samples.clear();
        ggml_backend_sched_reset(state.sched);
        decoder_internal::ops::release_cached_decode_graph(*this);
        error_msg = "DEC0 prefix diagnostic complete; no audio generated";
        return false;
    }

    int64_t n_samples = audio_tensor->ne[0];
    samples.resize(n_samples);
    const int64_t t_read_start = now_ms();
    decoder_stage("OUTPUT_READ_BEGIN", n_frames);
    if (backend_requires_decode_graph_rebuild(state.backend)) {
        const size_t bytes = (size_t)n_samples * sizeof(float);
        if (n_samples <= 0 || audio_tensor->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(audio_tensor) || ggml_nbytes(audio_tensor) != bytes ||
            !audio_tensor->buffer) {
            decoder_stage("OUTPUT_LAYOUT_INVALID", n_frames);
            error_msg = "Unexpected Vulkan audio tensor layout";
            ggml_backend_sched_reset(state.sched);
            return false;
        }
        decoder_stage("OUTPUT_SYNC_BEGIN", n_frames);
        ggml_backend_sched_synchronize(state.sched);
        decoder_stage("OUTPUT_SYNC_END", n_frames);
        constexpr size_t block = 64 * 1024;
        for (size_t offset = 0; offset < bytes; offset += block) {
            decoder_stage("OUTPUT_BLOCK_BEGIN", (int)(offset / block));
            ggml_backend_tensor_get(audio_tensor,
                reinterpret_cast<char *>(samples.data()) + offset,
                offset, std::min(block, bytes - offset));
            decoder_stage("OUTPUT_BLOCK_END", (int)(offset / block));
        }
        for (float value : samples) {
            if (!std::isfinite(value)) {
                error_msg = "Nonfinite Vulkan audio output";
                decoder_stage("OUTPUT_NONFINITE", n_frames);
                ggml_backend_sched_reset(state.sched);
                return false;
            }
        }
    } else {
        ggml_backend_tensor_get(audio_tensor, samples.data(), 0, n_samples * sizeof(float));
    }
    decoder_stage("OUTPUT_READ_END", n_frames);
    timing.output_read_ms = now_ms() - t_read_start;
    timing.n_samples = n_samples;

    ggml_backend_sched_reset(state.sched);
    timing.total_ms = now_ms() - t_total_start;

    if (backend_requires_decode_graph_rebuild(state.backend)) {
        decoder_internal::ops::release_cached_decode_graph(*this);
    }

    return true;
}

void AudioTokenizerDecoder::clear_decode_cache() {
    decoder_internal::ops::release_cached_decode_graph(*this);
}

} // namespace qwen3_tts
