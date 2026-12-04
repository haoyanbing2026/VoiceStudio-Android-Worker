#include <jni.h>
#include <exception>
#include "ggml.h"
#include "ggml-backend.h"
#include <cmath>
#ifdef QWEN3_TTS_VULKAN_ENABLED
#include "ggml-vulkan.h"
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
static void vs_ggml_log(enum ggml_log_level level, const char * message, void *) {
    if (!message) return;
    std::fputs(message, stderr);
    // Preserve the upstream device capability banner even at DEBUG level.
    const bool vk_capability = std::strstr(message, "ggml_vulkan:") &&
        std::strstr(message, "matrix cores:");
    if (!vk_capability && level != GGML_LOG_LEVEL_ERROR && level != GGML_LOG_LEVEL_WARN) return;
    const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE");
    if (!path) return;
    FILE * f = std::fopen(path, "a");
    if (!f) return;
    std::fprintf(f, "%s %s\n", vk_capability ? "A253_VULKAN_CAPABILITY" : "GGML_LOG", message);
    std::fflush(f);
    fsync(fileno(f));
    std::fclose(f);
}

// Independent, small Vulkan smoke test. Never falls back to CPU.
extern "C" JNIEXPORT jstring JNICALL
Java_com_qwen_tts_studio_engine_QwenEngine_nativeProbeVulkan(JNIEnv* env, jobject) {
#ifdef QWEN3_TTS_VULKAN_ENABLED
    ggml_backend_t backend = nullptr;
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    const char* status = "GPU_PREFLIGHT_FAILED";
    try {
        if (ggml_backend_vk_get_device_count() > 0)
            backend = ggml_backend_vk_init(0);
        if (backend) {
            ggml_init_params params = {ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(16, false), nullptr, true};
            ctx = ggml_init(params);
            if (ctx) {
                auto* x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
                auto* y = ggml_add(ctx, x, x);
                auto* graph = ggml_new_graph_custom(ctx, 16, false);
                ggml_build_forward_expand(graph, y);
                buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(backend));
                if (buffer) {
                    float input[64], output[64];
                    for (int i = 0; i < 64; ++i) input[i] = float(i) * 0.125f;
                    ggml_backend_tensor_set(x, input, 0, sizeof(input));
                    if (ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS) {
                        ggml_backend_synchronize(backend);
                        ggml_backend_tensor_get(y, output, 0, sizeof(output));
                        bool ok = true;
                        for (int i = 0; i < 64; ++i)
                            if (!std::isfinite(output[i]) || std::abs(output[i] - 2.0f * input[i]) > 0.0001f) ok = false;
                        if (ok) status = "GPU_PREFLIGHT_OK";
                    }
                }
            }
        }
        if (buffer) { ggml_backend_buffer_free(buffer); buffer = nullptr; }
        if (ctx) { ggml_free(ctx); ctx = nullptr; }
        if (backend) { ggml_backend_free(backend); backend = nullptr; }
    } catch (const std::exception& e) {
        // Do not perform additional driver calls on a potentially lost device.
        vs_ggml_log(GGML_LOG_LEVEL_ERROR, e.what(), nullptr);
        return env->NewStringUTF("GPU_PREFLIGHT_QUARANTINE");
    } catch (...) {
        return env->NewStringUTF("GPU_PREFLIGHT_QUARANTINE");
    }
    return env->NewStringUTF(status);
#else
    return env->NewStringUTF("GPU_PREFLIGHT_UNAVAILABLE");
#endif
}

namespace qwen3_tts { extern thread_local int a2_termination; extern thread_local double a26_stage_ms[4]; }
extern "C" JNIEXPORT jdoubleArray JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeGetTransformerStageMs(JNIEnv* env, jobject) {
    auto result = env->NewDoubleArray(4);
    if (result) env->SetDoubleArrayRegion(result, 0, 4, qwen3_tts::a26_stage_ms);
    return result;
}
#include "qwen3_tts_c.h"
#include <string>
namespace qwen3_tts { extern thread_local std::string a294_eos_trace; extern thread_local std::string p3_sampling_evidence; }
extern "C" JNIEXPORT jstring JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeGetP3SamplingEvidence(JNIEnv* env, jobject) {
    return env->NewStringUTF(qwen3_tts::p3_sampling_evidence.c_str());
}
extern "C" JNIEXPORT jstring JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeGetEosTrace(JNIEnv* env, jobject) {
    return env->NewStringUTF(qwen3_tts::a294_eos_trace.c_str());
}
#include <vector>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace qwen3_tts {
bool recover_codec_cpu(const std::string &, const std::string &, std::vector<float> &);
}
extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_qwen_tts_studio_engine_QwenEngine_nativeRecoverCodec(JNIEnv * env, jobject, jstring checkpoint, jstring tokenizer) {
    if (!checkpoint || !tokenizer) return nullptr;
    const char * c = env->GetStringUTFChars(checkpoint, nullptr);
    if (!c) return nullptr;
    const char * t = env->GetStringUTFChars(tokenizer, nullptr);
    if (!t) { env->ReleaseStringUTFChars(checkpoint, c); return nullptr; }
    std::vector<float> audio;
    bool ok = false;
    auto trace_recovery = [](const char * stage, const char * detail) {
        const char * path = std::getenv("VOICESTUDIO_DECODER_TRACE");
        if (!path || !*path) return;
        if (FILE * f = std::fopen(path, "a")) {
            std::fprintf(f, "A223_JNI_RECOVERY %s %s\n", stage, detail ? detail : "");
            std::fflush(f); fsync(fileno(f)); std::fclose(f);
        }
    };
    try {
        ok = qwen3_tts::recover_codec_cpu(c, t, audio);
    } catch (const std::exception & e) {
        trace_recovery("EXCEPTION", e.what());
    } catch (...) {
        trace_recovery("UNKNOWN_EXCEPTION", "");
    }
    if (!ok) trace_recovery("FAILED", "native recovery returned no successful result");
    env->ReleaseStringUTFChars(checkpoint, c);
    env->ReleaseStringUTFChars(tokenizer, t);
    if (!ok) return nullptr;
    if (audio.empty() || audio.size() > 2147483647u) {
        trace_recovery("INVALID_AUDIO_SIZE", "");
        return nullptr;
    }
    auto result = env->NewFloatArray((jsize)audio.size());
    if (!result) {
        trace_recovery("JNI_ARRAY_ALLOCATION_FAILED", "");
        return nullptr;
    }
    env->SetFloatArrayRegion(result, 0, (jsize)audio.size(), audio.data());
    if (env->ExceptionCheck()) {
        trace_recovery("JNI_ARRAY_COPY_FAILED", "");
        return nullptr;
    }
    trace_recovery("AUDIO_RETURNED", "");
    return result;
}

#define LOGE(...) fprintf(stderr, "[QwenEngine_JNI] " __VA_ARGS__); fprintf(stderr, "\n")

static jclass g_result_class = nullptr;
static jmethodID g_result_constructor = nullptr;
static jclass g_caps_class = nullptr;
static jmethodID g_caps_constructor = nullptr;

static jclass g_params_class = nullptr;
static jfieldID g_lang_id_field = nullptr;
static jfieldID g_instruction_field = nullptr;
static jfieldID g_speaker_field = nullptr;
static jfieldID g_max_audio_tokens_field = nullptr;
static jfieldID g_temperature_field, g_top_p_field, g_top_k_field, g_repeat_field, g_seed_field;
static void fill_sampling(JNIEnv* env, jobject params, qwen3_tts_params_t* p) {
    if (!params) return;
    p->temperature = env->GetFloatField(params, g_temperature_field);
    p->top_p = env->GetFloatField(params, g_top_p_field);
    p->top_k = env->GetIntField(params, g_top_k_field);
    p->repetition_penalty = env->GetFloatField(params, g_repeat_field);
    p->seed = env->GetLongField(params, g_seed_field);
}

struct ProgressCallbackState {
    JavaVM* vm = nullptr;
    jobject callback = nullptr;
    jmethodID on_progress = nullptr;
};

static std::mutex g_progress_mutex;
static std::unordered_map<jlong, ProgressCallbackState*> g_progress_callbacks;

static void clear_progress_callback(JNIEnv* env, jlong ctx_ptr) {
    std::lock_guard<std::mutex> lock(g_progress_mutex);
    auto it = g_progress_callbacks.find(ctx_ptr);
    if (it == g_progress_callbacks.end()) {
        return;
    }
    qwen3_tts_set_progress_callback(reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr), nullptr, nullptr);
    if (it->second != nullptr) {
        if (it->second->callback != nullptr) {
            env->DeleteGlobalRef(it->second->callback);
        }
        delete it->second;
    }
    g_progress_callbacks.erase(it);
}

static jobject make_native_result(JNIEnv* env, qwen3_tts_result_t c_result) {
    if (g_result_class == nullptr || g_result_constructor == nullptr) {
        return nullptr;
    }

    jfloatArray audio_array = nullptr;
    if (c_result.audio_len > 0 && c_result.audio != nullptr) {
        audio_array = env->NewFloatArray(c_result.audio_len);
        if (audio_array != nullptr) {
            env->SetFloatArrayRegion(audio_array, 0, c_result.audio_len, c_result.audio);
        } else {
            env->ExceptionClear();
        }
    }

    jstring error_msg = nullptr;
    if (c_result.error_msg) {
        error_msg = env->NewStringUTF(c_result.error_msg);
        if (error_msg == nullptr) {
            env->ExceptionClear();
        }
    }

    return env->NewObject(g_result_class, g_result_constructor,
                          audio_array,
                          (jint)c_result.sample_rate,
                          (jboolean)(c_result.success != 0),
                          error_msg,
                          (jlong)c_result.t_total_ms,
                          (jlong)c_result.decode_ms,
                          (jint)c_result.decode_frames,
                          (jlong)c_result.decode_samples,
                          (jlong)c_result.decode_graph_compute_ms,
                          (jlong)c_result.tokenize_ms,
                          (jlong)c_result.encode_ms,
                          (jlong)c_result.generate_ms);
}

static void fill_params_from_java(JNIEnv* env, jobject params, qwen3_tts_params_t* c_params,
                                  jstring* j_instruction, const char** c_instruction,
                                  jstring* j_speaker, const char** c_speaker) {
    if (params != nullptr && g_lang_id_field != nullptr) {
        c_params->language_id = env->GetIntField(params, g_lang_id_field);
    }
    if (params != nullptr && g_max_audio_tokens_field != nullptr) {
        c_params->max_audio_tokens = env->GetIntField(params, g_max_audio_tokens_field);
    }
    if (params != nullptr && g_instruction_field != nullptr) {
        *j_instruction = (jstring)env->GetObjectField(params, g_instruction_field);
        if (*j_instruction != nullptr) {
            *c_instruction = env->GetStringUTFChars(*j_instruction, nullptr);
            c_params->instruction = *c_instruction;
        }
    }
    if (params != nullptr && g_speaker_field != nullptr) {
        *j_speaker = (jstring)env->GetObjectField(params, g_speaker_field);
        if (*j_speaker != nullptr) {
            *c_speaker = env->GetStringUTFChars(*j_speaker, nullptr);
            c_params->speaker = *c_speaker;
        }
    }
}

extern "C" {

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void* reserved) {
    ggml_log_set(vs_ggml_log, nullptr);
    JNIEnv* env = nullptr;
    if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK) {
        return JNI_ERR;
    }

    jclass local_result_class = env->FindClass("com/qwen/tts/studio/engine/QwenEngine$NativeResult");
    if (local_result_class == nullptr) {
        LOGE("Could not find NativeResult class");
        return JNI_ERR;
    }
    g_result_class = reinterpret_cast<jclass>(env->NewGlobalRef(local_result_class));
    env->DeleteLocalRef(local_result_class);

    g_result_constructor = env->GetMethodID(g_result_class, "<init>", "([FIZLjava/lang/String;JJIJJJJJ)V");
    if (g_result_constructor == nullptr) {
        LOGE("Could not find NativeResult constructor");
        return JNI_ERR;
    }

    jclass local_caps_class = env->FindClass("com/qwen/tts/studio/engine/QwenEngine$NativeCapabilities");
    if (local_caps_class == nullptr) {
        LOGE("Could not find NativeCapabilities class");
        return JNI_ERR;
    }
    g_caps_class = reinterpret_cast<jclass>(env->NewGlobalRef(local_caps_class));
    env->DeleteLocalRef(local_caps_class);

    g_caps_constructor = env->GetMethodID(g_caps_class, "<init>", "(ZZZZIII)V");
    if (g_caps_constructor == nullptr) {
        LOGE("Could not find NativeCapabilities constructor");
        return JNI_ERR;
    }

    jclass local_params_class = env->FindClass("com/qwen/tts/studio/engine/QwenEngine$NativeParams");
    if (local_params_class == nullptr) {
        LOGE("Could not find NativeParams class");
        return JNI_ERR;
    }
    g_params_class = reinterpret_cast<jclass>(env->NewGlobalRef(local_params_class));
    env->DeleteLocalRef(local_params_class);

    g_lang_id_field = env->GetFieldID(g_params_class, "languageId", "I");
    if (g_lang_id_field == nullptr) {
        LOGE("Could not find languageId field in NativeParams");
        return JNI_ERR;
    }

    g_instruction_field = env->GetFieldID(g_params_class, "instruction", "Ljava/lang/String;");
    if (g_instruction_field == nullptr) {
        LOGE("Could not find instruction field in NativeParams");
        return JNI_ERR;
    }

    g_speaker_field = env->GetFieldID(g_params_class, "speaker", "Ljava/lang/String;");
    if (g_speaker_field == nullptr) {
        LOGE("Could not find speaker field in NativeParams");
        return JNI_ERR;
    }

    g_max_audio_tokens_field = env->GetFieldID(g_params_class, "maxAudioTokens", "I");
    if (g_max_audio_tokens_field == nullptr) {
        LOGE("Could not find maxAudioTokens field in NativeParams");
        return JNI_ERR;
    }

    g_temperature_field = env->GetFieldID(g_params_class, "temperature", "F");
    g_top_p_field = env->GetFieldID(g_params_class, "topP", "F");
    g_top_k_field = env->GetFieldID(g_params_class, "topK", "I");
    g_repeat_field = env->GetFieldID(g_params_class, "repetitionPenalty", "F");
    g_seed_field = env->GetFieldID(g_params_class, "seed", "J");
    if (!g_temperature_field || !g_top_p_field || !g_top_k_field || !g_repeat_field || !g_seed_field) return JNI_ERR;
    return JNI_VERSION_1_6;
}

JNIEXPORT void JNICALL JNI_OnUnload(JavaVM* vm, void* reserved) {
    JNIEnv* env = nullptr;
    if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) == JNI_OK) {
        if (g_result_class != nullptr) env->DeleteGlobalRef(g_result_class);
        if (g_caps_class != nullptr) env->DeleteGlobalRef(g_caps_class);
        if (g_params_class != nullptr) env->DeleteGlobalRef(g_params_class);
    }
}

JNIEXPORT jlong JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeInit(JNIEnv* env, jobject thiz) {
    return reinterpret_cast<jlong>(qwen3_tts_init());
}

JNIEXPORT void JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeFree(JNIEnv* env, jobject thiz, jlong ctx_ptr) {
    if (ctx_ptr == 0) return;
    clear_progress_callback(env, ctx_ptr);
    qwen3_tts_free(reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr));
}

JNIEXPORT jboolean JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeSetBackendPreference(
    JNIEnv* env, jobject thiz, jint preference
) {
    return qwen3_tts_set_backend_preference(static_cast<int32_t>(preference)) != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeSetCpuThreads(
    JNIEnv* env, jobject thiz, jint n_threads
) {
    return qwen3_tts_set_cpu_threads(static_cast<int32_t>(n_threads)) != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeGetCpuThreads(
    JNIEnv* env, jobject thiz
) {
    return static_cast<jint>(qwen3_tts_get_cpu_threads());
}

JNIEXPORT jboolean JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeSetProgressCallback(
    JNIEnv* env, jobject thiz, jlong ctx_ptr, jobject callback
) {
    if (ctx_ptr == 0) return JNI_FALSE;

    clear_progress_callback(env, ctx_ptr);
    if (callback == nullptr) {
        return JNI_TRUE;
    }

    jclass callback_class = env->GetObjectClass(callback);
    if (callback_class == nullptr) {
        return JNI_FALSE;
    }
    jmethodID on_progress = env->GetMethodID(callback_class, "onProgress", "(II)V");
    env->DeleteLocalRef(callback_class);
    if (on_progress == nullptr) {
        env->ExceptionClear();
        return JNI_FALSE;
    }

    auto* state = new ProgressCallbackState();
    env->GetJavaVM(&state->vm);
    state->callback = env->NewGlobalRef(callback);
    state->on_progress = on_progress;
    if (state->callback == nullptr) {
        delete state;
        return JNI_FALSE;
    }

    {
        std::lock_guard<std::mutex> lock(g_progress_mutex);
        g_progress_callbacks[ctx_ptr] = state;
    }

    qwen3_tts_set_progress_callback(
        reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr),
        [](int tokens_generated, int max_tokens, void* user_data) {
            auto* state = static_cast<ProgressCallbackState*>(user_data);
            if (state == nullptr || state->vm == nullptr || state->callback == nullptr) {
                return;
            }

            JNIEnv* env = nullptr;
            bool did_attach = false;
            jint get_env = state->vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6);
            if (get_env == JNI_EDETACHED) {
                if (state->vm->AttachCurrentThread(&env, nullptr) != JNI_OK) {
                    return;
                }
                did_attach = true;
            } else if (get_env != JNI_OK || env == nullptr) {
                return;
            }

            env->CallVoidMethod(
                state->callback,
                state->on_progress,
                static_cast<jint>(tokens_generated),
                static_cast<jint>(max_tokens)
            );
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
            }
            if (did_attach) {
                state->vm->DetachCurrentThread();
            }
        },
        state
    );

    return JNI_TRUE;
}

JNIEXPORT jint JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeGetCompiledBackendMask(
    JNIEnv* env, jobject thiz
) {
    return static_cast<jint>(qwen3_tts_get_compiled_backend_mask());
}

JNIEXPORT jstring JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeGetActiveBackendName(
    JNIEnv* env, jobject thiz
) {
    char* name = qwen3_tts_get_active_backend_name();
    if (!name) return nullptr;
    jstring result = env->NewStringUTF(name);
    qwen3_tts_free_string(name);
    return result;
}

JNIEXPORT jboolean JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeLoadModels(
    JNIEnv* env, jobject thiz, jlong ctx_ptr, jstring model_dir, jstring model_name
) {
    if (ctx_ptr == 0 || model_dir == nullptr) return JNI_FALSE;
    const char* c_model_dir = env->GetStringUTFChars(model_dir, nullptr);
    if (c_model_dir == nullptr) return JNI_FALSE; // Check for OOM

    const char* c_model_name = nullptr;
    if (model_name != nullptr) {
        c_model_name = env->GetStringUTFChars(model_name, nullptr);
        if (c_model_name == nullptr) {
            env->ReleaseStringUTFChars(model_dir, c_model_dir);
            return JNI_FALSE;
        }
    }

    int32_t result = qwen3_tts_load_models_with_name(
        reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr), c_model_dir, c_model_name);

    if (c_model_name) env->ReleaseStringUTFChars(model_name, c_model_name);
    env->ReleaseStringUTFChars(model_dir, c_model_dir);
    return result != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeLoadIclPromptEncoder(
    JNIEnv* env, jobject thiz, jlong ctx_ptr, jstring model_dir, jstring model_name
) {
    if (ctx_ptr == 0 || model_dir == nullptr) return JNI_FALSE;
    const char* c_model_dir = env->GetStringUTFChars(model_dir, nullptr);
    if (c_model_dir == nullptr) return JNI_FALSE;

    const char* c_model_name = nullptr;
    if (model_name != nullptr) {
        c_model_name = env->GetStringUTFChars(model_name, nullptr);
        if (c_model_name == nullptr) {
            env->ReleaseStringUTFChars(model_dir, c_model_dir);
            return JNI_FALSE;
        }
    }

    int32_t result = qwen3_tts_load_icl_prompt_encoder_with_name(
        reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr), c_model_dir, c_model_name);

    if (c_model_name) env->ReleaseStringUTFChars(model_name, c_model_name);
    env->ReleaseStringUTFChars(model_dir, c_model_dir);
    return result != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jobject JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeSynthesize(
    JNIEnv* env, jobject thiz, jlong ctx_ptr, jstring text, jstring reference_wav, jstring speaker_embedding_path, jobject params
) {
    if (ctx_ptr == 0 || text == nullptr) return nullptr;

    const char* c_text = env->GetStringUTFChars(text, nullptr);
    if (c_text == nullptr) return nullptr;

    const char* c_ref_wav = nullptr;
    const char* c_speaker_embedding = nullptr;
    if (reference_wav != nullptr) {
        c_ref_wav = env->GetStringUTFChars(reference_wav, nullptr);
        if (c_ref_wav == nullptr) {
            env->ReleaseStringUTFChars(text, c_text);
            return nullptr;
        }
    }
    if (speaker_embedding_path != nullptr) {
        c_speaker_embedding = env->GetStringUTFChars(speaker_embedding_path, nullptr);
        if (c_speaker_embedding == nullptr) {
            if (c_ref_wav) env->ReleaseStringUTFChars(reference_wav, c_ref_wav);
            env->ReleaseStringUTFChars(text, c_text);
            return nullptr;
        }
    }

    qwen3_tts_params_t c_params = {4096, 0.9f, 1.0f, 50, 4, 0, 1, 1.05f, -1, nullptr, nullptr, 2.0f, -1};
    fill_sampling(env, params, &c_params);
    
    jstring j_instruction = nullptr;
    const char* c_instruction = nullptr;
    jstring j_speaker = nullptr;
    const char* c_speaker = nullptr;

    if (params != nullptr && g_lang_id_field != nullptr) {
        c_params.language_id = env->GetIntField(params, g_lang_id_field);
    }
    if (params != nullptr && g_max_audio_tokens_field != nullptr) {
        c_params.max_audio_tokens = env->GetIntField(params, g_max_audio_tokens_field);
    }
    if (params != nullptr && g_instruction_field != nullptr) {
        j_instruction = (jstring)env->GetObjectField(params, g_instruction_field);
        if (j_instruction != nullptr) {
            c_instruction = env->GetStringUTFChars(j_instruction, nullptr);
            c_params.instruction = c_instruction;
        }
    }
    if (params != nullptr && g_speaker_field != nullptr) {
        j_speaker = (jstring)env->GetObjectField(params, g_speaker_field);
        if (j_speaker != nullptr) {
            c_speaker = env->GetStringUTFChars(j_speaker, nullptr);
            c_params.speaker = c_speaker;
        }
    }

    qwen3_tts_result_t c_result;
    if (c_speaker_embedding && strlen(c_speaker_embedding) > 0) {
        c_result = qwen3_tts_synthesize_with_speaker_embedding(
            reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr), c_text, c_speaker_embedding, c_params);
    } else if (c_ref_wav && strlen(c_ref_wav) > 0) {
        c_result = qwen3_tts_synthesize_with_voice(reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr), c_text, c_ref_wav, c_params);
    } else {
        c_result = qwen3_tts_synthesize(reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr), c_text, c_params);
    }

    env->ReleaseStringUTFChars(text, c_text);
    if (c_ref_wav) env->ReleaseStringUTFChars(reference_wav, c_ref_wav);
    if (c_speaker_embedding) env->ReleaseStringUTFChars(speaker_embedding_path, c_speaker_embedding);
    if (c_instruction) env->ReleaseStringUTFChars(j_instruction, c_instruction);
    if (c_speaker) env->ReleaseStringUTFChars(j_speaker, c_speaker);

    jobject result_obj = make_native_result(env, c_result);
    qwen3_tts_free_result(c_result);
    return result_obj;
}

JNIEXPORT jint JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeGetIclTermination(JNIEnv*, jobject) {
    return qwen3_tts::a2_termination;
}

JNIEXPORT jobject JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeSynthesizeWithIclPrompt(
    JNIEnv* env, jobject thiz, jlong ctx_ptr, jstring text, jstring icl_prompt_path, jobject params
) {
    if (ctx_ptr == 0 || text == nullptr || icl_prompt_path == nullptr) return nullptr;

    const char* c_text = env->GetStringUTFChars(text, nullptr);
    if (c_text == nullptr) return nullptr;
    const char* c_icl_prompt = env->GetStringUTFChars(icl_prompt_path, nullptr);
    if (c_icl_prompt == nullptr) {
        env->ReleaseStringUTFChars(text, c_text);
        return nullptr;
    }

    qwen3_tts_params_t c_params = {4096, 0.9f, 1.0f, 50, 4, 0, 1, 1.05f, -1, nullptr, nullptr, 2.0f, -1};
    fill_sampling(env, params, &c_params);

    jstring j_instruction = nullptr;
    const char* c_instruction = nullptr;
    jstring j_speaker = nullptr;
    const char* c_speaker = nullptr;
    fill_params_from_java(env, params, &c_params, &j_instruction, &c_instruction, &j_speaker, &c_speaker);

    qwen3_tts::a2_termination = 0;
    qwen3_tts::p3_sampling_evidence.clear();
    qwen3_tts_result_t c_result{};
    std::string native_error;
    try {
        c_result = qwen3_tts_synthesize_with_icl_prompt(
            reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr), c_text, c_icl_prompt, c_params);
    } catch (const std::exception & e) {
        native_error = e.what();
        vs_ggml_log(GGML_LOG_LEVEL_ERROR, e.what(), nullptr);
    } catch (...) {
        native_error = "Unknown native inference exception";
        vs_ggml_log(GGML_LOG_LEVEL_ERROR, native_error.c_str(), nullptr);
    }

    env->ReleaseStringUTFChars(text, c_text);
    env->ReleaseStringUTFChars(icl_prompt_path, c_icl_prompt);
    if (c_instruction) env->ReleaseStringUTFChars(j_instruction, c_instruction);
    if (c_speaker) env->ReleaseStringUTFChars(j_speaker, c_speaker);

    if (!native_error.empty()) {
        jclass cls = env->FindClass("java/lang/IllegalStateException");
        if (cls) env->ThrowNew(cls, native_error.c_str());
        return nullptr;
    }
    jobject result_obj = make_native_result(env, c_result);
    qwen3_tts_free_result(c_result);
    return result_obj;
}

JNIEXPORT jobject JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeSynthesizeStreaming(
    JNIEnv* env,
    jobject thiz,
    jlong ctx_ptr,
    jstring text,
    jstring reference_wav,
    jstring speaker_embedding_path,
    jobject params,
    jfloat chunk_seconds,
    jfloat left_context_seconds,
    jboolean collect_audio,
    jobject callback
) {
    if (ctx_ptr == 0 || text == nullptr || callback == nullptr) return nullptr;

    const char* c_text = env->GetStringUTFChars(text, nullptr);
    if (c_text == nullptr) return nullptr;

    const char* c_ref_wav = nullptr;
    const char* c_speaker_embedding = nullptr;
    if (reference_wav != nullptr) {
        c_ref_wav = env->GetStringUTFChars(reference_wav, nullptr);
        if (c_ref_wav == nullptr) {
            env->ReleaseStringUTFChars(text, c_text);
            return nullptr;
        }
    }
    if (speaker_embedding_path != nullptr) {
        c_speaker_embedding = env->GetStringUTFChars(speaker_embedding_path, nullptr);
        if (c_speaker_embedding == nullptr) {
            if (c_ref_wav) env->ReleaseStringUTFChars(reference_wav, c_ref_wav);
            env->ReleaseStringUTFChars(text, c_text);
            return nullptr;
        }
    }

    jclass callback_class = env->GetObjectClass(callback);
    jmethodID on_audio_chunk = env->GetMethodID(
        callback_class,
        "onAudioChunk",
        "([FIJJIIIIIF)Z"
    );
    env->DeleteLocalRef(callback_class);
    if (on_audio_chunk == nullptr) {
        if (c_ref_wav) env->ReleaseStringUTFChars(reference_wav, c_ref_wav);
        if (c_speaker_embedding) env->ReleaseStringUTFChars(speaker_embedding_path, c_speaker_embedding);
        env->ReleaseStringUTFChars(text, c_text);
        return nullptr;
    }

    qwen3_tts_params_t c_params = {4096, 0.9f, 1.0f, 50, 4, 0, 1, 1.05f, -1, nullptr, nullptr, 2.0f, -1};
    fill_sampling(env, params, &c_params);

    jstring j_instruction = nullptr;
    const char* c_instruction = nullptr;
    jstring j_speaker = nullptr;
    const char* c_speaker = nullptr;
    fill_params_from_java(env, params, &c_params, &j_instruction, &c_instruction, &j_speaker, &c_speaker);

    qwen3_tts_streaming_params_t c_stream_params = {
        c_params,
        chunk_seconds,
        left_context_seconds,
        collect_audio ? 1 : 0
    };

    jobject callback_ref = env->NewGlobalRef(callback);
    struct CallbackState {
        JNIEnv* env;
        jobject callback;
        jmethodID method;
    } state = {env, callback_ref, on_audio_chunk};

    qwen3_tts_audio_chunk_callback c_callback =
        [](const qwen3_tts_audio_chunk_t* chunk, void* user_data) -> int32_t {
        CallbackState* state = static_cast<CallbackState*>(user_data);
        if (chunk == nullptr || state == nullptr || state->env == nullptr || state->callback == nullptr) {
            return 0;
        }

        JNIEnv* env = state->env;
        jfloatArray audio = env->NewFloatArray(chunk->n_samples);
        if (audio == nullptr) {
            env->ExceptionClear();
            return 0;
        }
        if (chunk->n_samples > 0 && chunk->samples != nullptr) {
            env->SetFloatArrayRegion(audio, 0, chunk->n_samples, chunk->samples);
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
                env->DeleteLocalRef(audio);
                return 0;
            }
        }

        jboolean keep_going = env->CallBooleanMethod(
            state->callback,
            state->method,
            audio,
            (jint)chunk->sample_rate,
            (jlong)chunk->start_sample,
            (jlong)chunk->end_sample,
            (jint)chunk->start_frame,
            (jint)chunk->end_frame,
            (jint)chunk->start_text_byte,
            (jint)chunk->end_text_byte,
            (jint)chunk->text_alignment_kind,
            (jfloat)chunk->confidence
        );
        env->DeleteLocalRef(audio);

        if (env->ExceptionCheck()) {
            env->ExceptionDescribe();
            env->ExceptionClear();
            return 0;
        }

        return keep_going == JNI_TRUE ? 1 : 0;
    };

    qwen3_tts_result_t c_result;
    if (c_speaker_embedding && strlen(c_speaker_embedding) > 0) {
        c_result = qwen3_tts_synthesize_with_speaker_embedding_streaming(
            reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr),
            c_text,
            c_speaker_embedding,
            c_stream_params,
            c_callback,
            &state
        );
    } else if (c_ref_wav && strlen(c_ref_wav) > 0) {
        c_result = qwen3_tts_synthesize_with_voice_streaming(
            reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr),
            c_text,
            c_ref_wav,
            c_stream_params,
            c_callback,
            &state
        );
    } else {
        c_result = qwen3_tts_synthesize_streaming(
            reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr),
            c_text,
            c_stream_params,
            c_callback,
            &state
        );
    }

    env->DeleteGlobalRef(callback_ref);
    if (c_ref_wav) env->ReleaseStringUTFChars(reference_wav, c_ref_wav);
    if (c_speaker_embedding) env->ReleaseStringUTFChars(speaker_embedding_path, c_speaker_embedding);
    if (c_instruction) env->ReleaseStringUTFChars(j_instruction, c_instruction);
    if (c_speaker) env->ReleaseStringUTFChars(j_speaker, c_speaker);
    env->ReleaseStringUTFChars(text, c_text);

    jobject result_obj = make_native_result(env, c_result);
    qwen3_tts_free_result(c_result);
    return result_obj;
}

JNIEXPORT jboolean JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeExtractSpeakerEmbedding(
    JNIEnv* env, jobject thiz, jlong ctx_ptr, jstring reference_wav, jstring output_path
) {
    if (ctx_ptr == 0 || reference_wav == nullptr || output_path == nullptr) return JNI_FALSE;

    const char* c_ref_wav = env->GetStringUTFChars(reference_wav, nullptr);
    if (c_ref_wav == nullptr) return JNI_FALSE;
    const char* c_output_path = env->GetStringUTFChars(output_path, nullptr);
    if (c_output_path == nullptr) {
        env->ReleaseStringUTFChars(reference_wav, c_ref_wav);
        return JNI_FALSE;
    }

    const int32_t ok = qwen3_tts_extract_speaker_embedding(
        reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr), c_ref_wav, c_output_path);

    env->ReleaseStringUTFChars(reference_wav, c_ref_wav);
    env->ReleaseStringUTFChars(output_path, c_output_path);
    return ok != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeExtractIclPrompt(
    JNIEnv* env, jobject thiz, jlong ctx_ptr, jstring reference_wav, jstring reference_text, jstring output_path
) {
    if (ctx_ptr == 0 || reference_wav == nullptr || reference_text == nullptr || output_path == nullptr) {
        return JNI_FALSE;
    }

    const char* c_ref_wav = env->GetStringUTFChars(reference_wav, nullptr);
    if (c_ref_wav == nullptr) return JNI_FALSE;
    const char* c_reference_text = env->GetStringUTFChars(reference_text, nullptr);
    if (c_reference_text == nullptr) {
        env->ReleaseStringUTFChars(reference_wav, c_ref_wav);
        return JNI_FALSE;
    }
    const char* c_output_path = env->GetStringUTFChars(output_path, nullptr);
    if (c_output_path == nullptr) {
        env->ReleaseStringUTFChars(reference_wav, c_ref_wav);
        env->ReleaseStringUTFChars(reference_text, c_reference_text);
        return JNI_FALSE;
    }

    const int32_t ok = qwen3_tts_extract_icl_prompt(
        reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr),
        c_ref_wav,
        c_reference_text,
        c_output_path);

    env->ReleaseStringUTFChars(reference_wav, c_ref_wav);
    env->ReleaseStringUTFChars(reference_text, c_reference_text);
    env->ReleaseStringUTFChars(output_path, c_output_path);
    return ok != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeGetAvailableSpeakers(
    JNIEnv* env, jobject thiz, jlong ctx_ptr
) {
    if (ctx_ptr == 0) return nullptr;

    char* speakers = qwen3_tts_get_available_speakers(reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr));
    if (!speakers) return nullptr;

    jstring result = env->NewStringUTF(speakers);
    qwen3_tts_free_string(speakers);
    return result;
}

JNIEXPORT jstring JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeGetLastError(
    JNIEnv* env, jobject thiz, jlong ctx_ptr
) {
    if (ctx_ptr == 0) return nullptr;

    char* error = qwen3_tts_get_last_error(reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr));
    if (!error) return nullptr;

    jstring result = env->NewStringUTF(error);
    qwen3_tts_free_string(error);
    return result;
}

JNIEXPORT jobject JNICALL Java_com_qwen_tts_studio_engine_QwenEngine_nativeGetModelCapabilities(
    JNIEnv* env, jobject thiz, jlong ctx_ptr
) {
    if (ctx_ptr == 0 || g_caps_class == nullptr || g_caps_constructor == nullptr) {
        return nullptr;
    }

    const qwen3_tts_model_capabilities_t caps =
        qwen3_tts_get_model_capabilities(reinterpret_cast<qwen3_tts_context_t*>(ctx_ptr));

    return env->NewObject(
        g_caps_class,
        g_caps_constructor,
        (jboolean)(caps.loaded != 0),
        (jboolean)(caps.supports_voice_clone != 0),
        (jboolean)(caps.supports_named_speakers != 0),
        (jboolean)(caps.supports_instruction != 0),
        (jint)caps.speaker_embedding_dim,
        (jint)caps.model_kind,
        (jint)caps.speaker_count
    );
}

}
