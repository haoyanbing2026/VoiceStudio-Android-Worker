cmake_minimum_required(VERSION 3.22)

project(qwen3_tts_android LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(QWEN3_TTS_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../external/qwen3-tts.cpp")
set(GGML_DIR "${QWEN3_TTS_ROOT}/ggml")

set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
if (NOT DEFINED QWEN3_ANDROID_OPENMP)
    set(QWEN3_ANDROID_OPENMP OFF)
endif()
if (NOT DEFINED QWEN3_ANDROID_VULKAN)
    set(QWEN3_ANDROID_VULKAN OFF)
endif()
if (NOT DEFINED QWEN3_ANDROID_OPENCL)
    set(QWEN3_ANDROID_OPENCL OFF)
endif()
set(GGML_OPENMP ${QWEN3_ANDROID_OPENMP} CACHE BOOL "" FORCE)
set(GGML_VULKAN ${QWEN3_ANDROID_VULKAN} CACHE BOOL "" FORCE)
set(GGML_OPENCL ${QWEN3_ANDROID_OPENCL} CACHE BOOL "" FORCE)
if (QWEN3_ANDROID_VULKAN AND CMAKE_HOST_WIN32 AND NOT DEFINED GGML_VULKAN_HOST_C_COMPILER)
    file(GLOB _qwen3_msvc_cl
        "C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/*/bin/Hostx64/x64/cl.exe"
        "C:/Program Files/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/*/bin/Hostx64/x64/cl.exe"
    )
    list(SORT _qwen3_msvc_cl)
    list(REVERSE _qwen3_msvc_cl)
    if (_qwen3_msvc_cl)
        list(GET _qwen3_msvc_cl 0 _qwen3_host_cl)
        get_filename_component(_qwen3_host_cl_dir "${_qwen3_host_cl}" DIRECTORY)
        set(GGML_VULKAN_HOST_C_COMPILER "${_qwen3_host_cl}" CACHE FILEPATH "" FORCE)
        set(GGML_VULKAN_HOST_CXX_COMPILER "${_qwen3_host_cl}" CACHE FILEPATH "" FORCE)
        set(GGML_VULKAN_HOST_LINKER "${_qwen3_host_cl_dir}/link.exe" CACHE FILEPATH "" FORCE)
    endif()
endif()
if (QWEN3_ANDROID_VULKAN AND CMAKE_HOST_WIN32)
    set(_qwen3_glslc "${CMAKE_ANDROID_NDK}/shader-tools/windows-x86_64/glslc.exe")
    if (EXISTS "${_qwen3_glslc}")
        set(Vulkan_GLSLC_EXECUTABLE "${_qwen3_glslc}" CACHE FILEPATH "" FORCE)
    endif()
endif()
if (QWEN3_ANDROID_VULKAN AND CMAKE_HOST_UNIX AND NOT CMAKE_HOST_APPLE)
    if (EXISTS "/usr/share/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake")
        set(SPIRV-Headers_DIR "/usr/share/cmake/SPIRV-Headers" CACHE PATH "" FORCE)
    endif()
    if (EXISTS "/usr/bin/glslc")
        set(Vulkan_GLSLC_EXECUTABLE "/usr/bin/glslc" CACHE FILEPATH "" FORCE)
    endif()
    if (EXISTS "/usr/bin/gcc" AND EXISTS "/usr/bin/g++")
        set(GGML_VULKAN_HOST_C_COMPILER "/usr/bin/gcc" CACHE FILEPATH "" FORCE)
        set(GGML_VULKAN_HOST_CXX_COMPILER "/usr/bin/g++" CACHE FILEPATH "" FORCE)
    endif()
endif()
add_subdirectory("${GGML_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/ggml")
if (ANDROID AND QWEN3_ANDROID_VULKAN AND CMAKE_HOST_UNIX AND NOT CMAKE_HOST_APPLE)
    # Copy only architecture-independent Vulkan headers, never host libc or libraries.
    set(_vk_headers "${CMAKE_CURRENT_BINARY_DIR}/vulkan-host-headers")
    if (EXISTS "/usr/include/vulkan/vulkan.hpp")
        file(MAKE_DIRECTORY "${_vk_headers}")
        file(COPY "/usr/include/vulkan" DESTINATION "${_vk_headers}")
        if (EXISTS "/usr/include/vk_video")
            file(COPY "/usr/include/vk_video" DESTINATION "${_vk_headers}")
        endif()
        if (NOT EXISTS "/usr/include/spirv/unified1/spirv.hpp")
            message(FATAL_ERROR "SPIR-V C++ headers missing: install spirv-headers")
        endif()
        file(COPY "/usr/include/spirv" DESTINATION "${_vk_headers}")
        target_include_directories(ggml-vulkan BEFORE PRIVATE "${_vk_headers}")
    else()
        message(FATAL_ERROR "Vulkan-Hpp headers missing: install libvulkan-dev")
    endif()
endif()

find_package(Threads REQUIRED)

function(qwen3_link_ggml target_name)
    target_link_libraries(${target_name} PUBLIC ggml ggml-base ggml-cpu)
    if (QWEN3_ANDROID_VULKAN)
        target_link_libraries(${target_name} PUBLIC ggml-vulkan)
        target_compile_definitions(${target_name} PUBLIC QWEN3_TTS_VULKAN_ENABLED)
    endif()
    if (QWEN3_ANDROID_OPENCL)
        target_link_libraries(${target_name} PUBLIC ggml-opencl)
        target_compile_definitions(${target_name} PUBLIC QWEN3_TTS_OPENCL_ENABLED)
    endif()
endfunction()

add_library(text_tokenizer STATIC
    "${QWEN3_TTS_ROOT}/src/text_tokenizer.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/gguf_loader.cpp"
    "${QWEN3_TTS_ROOT}/src/tokenizer_unicode.cpp"
    "${QWEN3_TTS_ROOT}/src/tokenizer_unicode_data.cpp"
)
target_include_directories(text_tokenizer PUBLIC "${QWEN3_TTS_ROOT}/src" "${GGML_DIR}/include")
qwen3_link_ggml(text_tokenizer)
target_link_libraries(text_tokenizer PUBLIC Threads::Threads)

add_library(tts_transformer STATIC
    "${CMAKE_CURRENT_LIST_DIR}/a2/gguf_loader.cpp"
    "${QWEN3_TTS_ROOT}/src/tts_transformer.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/transformer_cache.cpp"
    "${QWEN3_TTS_ROOT}/src/transformer/transformer_debug.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/transformer_embeddings.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/transformer_graph_code_pred.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/transformer_graph_talker.cpp"
    "${QWEN3_TTS_ROOT}/src/transformer/transformer_loader.cpp"
    "${QWEN3_TTS_ROOT}/src/transformer/transformer_loader_metadata.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/transformer_loader_tensors.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/transformer_runtime.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/transformer_runtime_code_pred.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/transformer_generate.cpp"
    "${QWEN3_TTS_ROOT}/src/coreml_code_predictor_stub.cpp"
)
target_include_directories(tts_transformer PUBLIC "${QWEN3_TTS_ROOT}/src" "${GGML_DIR}/include")
option(VOICESTUDIO_A2_NON_STREAMING_ICL "Use upstream non-streaming Full ICL prefill" ON)
if (VOICESTUDIO_A2_NON_STREAMING_ICL)
    target_compile_definitions(tts_transformer PRIVATE VOICESTUDIO_A2_NON_STREAMING_ICL)
endif()
qwen3_link_ggml(tts_transformer)
target_link_libraries(tts_transformer PUBLIC Threads::Threads)

add_library(audio_tokenizer_encoder STATIC
    "${QWEN3_TTS_ROOT}/src/audio_tokenizer_encoder.cpp"
    "${QWEN3_TTS_ROOT}/src/encoder/encoder_frontend.cpp"
    "${QWEN3_TTS_ROOT}/src/encoder/encoder_graph.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/encoder_loader.cpp"
    "${QWEN3_TTS_ROOT}/src/encoder/encoder_runtime.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/gguf_loader.cpp"
)
target_include_directories(audio_tokenizer_encoder PUBLIC "${QWEN3_TTS_ROOT}/src" "${GGML_DIR}/include")
qwen3_link_ggml(audio_tokenizer_encoder)
target_link_libraries(audio_tokenizer_encoder PUBLIC Threads::Threads)

add_library(speech_tokenizer_encoder STATIC
    "${QWEN3_TTS_ROOT}/src/speech_tokenizer_encoder.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/gguf_loader.cpp"
)
target_include_directories(speech_tokenizer_encoder PUBLIC "${QWEN3_TTS_ROOT}/src" "${GGML_DIR}/include")
qwen3_link_ggml(speech_tokenizer_encoder)
target_link_libraries(speech_tokenizer_encoder PUBLIC Threads::Threads)

add_library(audio_tokenizer_decoder STATIC
    "${QWEN3_TTS_ROOT}/src/decoder/decoder_cache.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/decoder_graph.cpp"
    "${QWEN3_TTS_ROOT}/src/decoder/decoder_layers.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/decoder_loader.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/decoder_runtime.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/gguf_loader.cpp"
)
target_include_directories(audio_tokenizer_decoder PUBLIC "${QWEN3_TTS_ROOT}/src" "${GGML_DIR}/include" PRIVATE "${GGML_DIR}/src")
if(NOT DEFINED VS_BUILD_COMMIT)
    set(VS_BUILD_COMMIT "unknown")
endif()
target_compile_definitions(audio_tokenizer_decoder PRIVATE VS_BUILD_COMMIT="${VS_BUILD_COMMIT}")
option(VOICESTUDIO_A27_MERGED_VQ_PROJECTION "Merge shared residual VQ projections" OFF)
if (VOICESTUDIO_A27_MERGED_VQ_PROJECTION)
    target_compile_definitions(audio_tokenizer_decoder PRIVATE VOICESTUDIO_A27_MERGED_VQ_PROJECTION)
endif()
qwen3_link_ggml(audio_tokenizer_decoder)
target_link_libraries(audio_tokenizer_decoder PUBLIC Threads::Threads)

add_library(qwen3_tts STATIC
    "${QWEN3_TTS_ROOT}/src/common/audio_io.cpp"
    "${QWEN3_TTS_ROOT}/src/common/icl_prompt_io.cpp"
    "${QWEN3_TTS_ROOT}/src/common/speaker_embedding_io.cpp"
    "${QWEN3_TTS_ROOT}/src/pipeline/pipeline_models.cpp"
    "${QWEN3_TTS_ROOT}/src/pipeline/pipeline_runtime.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/a2/pipeline_synthesize.cpp"
    "${QWEN3_TTS_ROOT}/src/qwen3_tts.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/qwen3_tts_c.cpp"
)
option(VOICESTUDIO_A2_FULL_REFERENCE_DECODE "Use complete reference codec in buffered ICL" ON)
if (VOICESTUDIO_A2_FULL_REFERENCE_DECODE)
    target_compile_definitions(qwen3_tts PRIVATE VOICESTUDIO_A2_FULL_REFERENCE_DECODE)
endif()
target_include_directories(qwen3_tts PUBLIC "${QWEN3_TTS_ROOT}/src" "${GGML_DIR}/include")
target_link_libraries(qwen3_tts PUBLIC
    text_tokenizer
    tts_transformer
    audio_tokenizer_encoder
    speech_tokenizer_encoder
    audio_tokenizer_decoder
    Threads::Threads
)
target_compile_definitions(qwen3_tts PRIVATE QWEN3_TTS_EXPORT)

add_library(qwen3_tts_jni SHARED
    "${CMAKE_CURRENT_LIST_DIR}/qwen3_tts_jni.cpp"
)
target_include_directories(qwen3_tts_jni PRIVATE "${QWEN3_TTS_ROOT}/src")
target_compile_definitions(qwen3_tts_jni PRIVATE QWEN3_TTS_STATIC)
target_link_libraries(qwen3_tts_jni PRIVATE qwen3_tts log)
