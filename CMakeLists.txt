cmake_minimum_required(VERSION 3.18)
project(exposure_fusion LANGUAGES C CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(FUSION_ENABLE_CUDA "Build the CUDA backend" OFF)

find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)

if(FUSION_ENABLE_CUDA)
    enable_language(CUDA)
endif()

add_library(fusion_core
    src/cpu_backend.cpp
    src/image_io.cpp
    src/jpeg_io.c
    src/png_io.c
)
target_include_directories(fusion_core PUBLIC include)
target_compile_features(fusion_core PUBLIC cxx_std_17)
set_target_properties(fusion_core PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES)
target_link_libraries(fusion_core PRIVATE PNG::PNG JPEG::JPEG)

if(FUSION_ENABLE_CUDA)
    target_sources(fusion_core PRIVATE src/cuda_backend.cu)
    target_compile_options(fusion_core PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
        $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>
    )
    set_target_properties(fusion_core PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED YES
    )
else()
    target_sources(fusion_core PRIVATE src/cuda_unavailable.cpp)
endif()

add_executable(exposure_fusion src/main.cpp)
target_link_libraries(exposure_fusion PRIVATE fusion_core)

add_executable(cpu_benchmark benchmarks/cpu_benchmark.cpp)
target_include_directories(cpu_benchmark PRIVATE src)
target_link_libraries(cpu_benchmark PRIVATE fusion_core)

if(FUSION_ENABLE_CUDA)
    add_executable(cuda_benchmark benchmarks/cuda_benchmark.cpp)
    target_include_directories(cuda_benchmark PRIVATE src)
    target_link_libraries(cuda_benchmark PRIVATE fusion_core)
endif()

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME experiment_driver
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/experiment_driver_tests.py")
    endif()
    add_executable(skeleton_tests tests/skeleton_tests.cpp)
    target_link_libraries(skeleton_tests PRIVATE fusion_core)
    if(FUSION_ENABLE_CUDA)
        target_compile_definitions(skeleton_tests PRIVATE FUSION_ENABLE_CUDA)
    endif()
    add_test(NAME skeleton_placeholders COMMAND skeleton_tests)
    add_test(NAME cli_help COMMAND exposure_fusion --help)
    if(UNIX)
        add_test(NAME cuda_runner_script
            COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_runner_test.sh"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_cuda_sample.sh" cuda)
        add_test(NAME cpu_runner_script
            COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_runner_test.sh"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_cpu_sample.sh" cpu)
        add_test(NAME cuda_test_benchmark_runner_script
            COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_test_benchmark_runner_test.sh"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_cuda_benchmark.sh" cuda)
        add_test(NAME cpu_test_benchmark_runner_script
            COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_test_benchmark_runner_test.sh"
                    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_cpu_benchmark.sh" cpu)
    endif()
    add_test(NAME cli_integration
        COMMAND ${CMAKE_COMMAND} "-DEXE=$<TARGET_FILE:exposure_fusion>"
                "-DCUDA_ENABLED=${FUSION_ENABLE_CUDA}"
                "-DBRACKET_DIR=${CMAKE_CURRENT_SOURCE_DIR}/data/basic-test-3"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_test.cmake")

    add_executable(cpu_weights_tests tests/cpu_weights_tests.cpp)
    target_link_libraries(cpu_weights_tests PRIVATE fusion_core)
    add_test(NAME cpu_weights COMMAND cpu_weights_tests)

    add_executable(cpu_normalization_tests tests/cpu_normalization_tests.cpp)
    target_link_libraries(cpu_normalization_tests PRIVATE fusion_core)
    add_test(NAME cpu_normalization COMMAND cpu_normalization_tests)

    add_test(NAME cpu_benchmark_inputs
        COMMAND ${CMAKE_COMMAND} "-DEXE=$<TARGET_FILE:cpu_benchmark>"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_benchmark_test.cmake")

    if(FUSION_ENABLE_CUDA)
        add_test(NAME cuda_benchmark_inputs
            COMMAND ${CMAKE_COMMAND} "-DEXE=$<TARGET_FILE:cuda_benchmark>"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_benchmark_test.cmake")
        add_executable(cuda_weights_tests tests/cuda_weights_tests.cpp)
        target_link_libraries(cuda_weights_tests PRIVATE fusion_core)
        add_test(NAME cuda_weights COMMAND cuda_weights_tests)
        add_executable(cuda_pyramid_tests tests/cuda_pyramid_tests.cpp)
        target_link_libraries(cuda_pyramid_tests PRIVATE fusion_core)
        add_test(NAME cuda_pyramids COMMAND cuda_pyramid_tests)
        add_executable(cuda_blend_reconstruction_tests tests/cuda_blend_reconstruction_tests.cpp)
        target_link_libraries(cuda_blend_reconstruction_tests PRIVATE fusion_core)
        add_test(NAME cuda_blend_reconstruction COMMAND cuda_blend_reconstruction_tests)
        add_executable(cuda_fusion_tests tests/cuda_fusion_tests.cpp)
        target_include_directories(cuda_fusion_tests PRIVATE src)
        target_link_libraries(cuda_fusion_tests PRIVATE fusion_core)
        add_test(NAME cuda_fusion COMMAND cuda_fusion_tests)
        add_executable(cuda_fusion_validation_tests tests/cuda_fusion_validation_tests.cpp)
        target_link_libraries(cuda_fusion_validation_tests PRIVATE fusion_core)
        add_executable(cuda_sync_tests tests/cuda_sync_tests.cu)
        target_include_directories(cuda_sync_tests PRIVATE src)
        set_target_properties(cuda_sync_tests PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
        foreach(sync kernel stage)
            foreach(error launch execution)
                add_test(NAME cuda_sync_${sync}_${error} COMMAND cuda_sync_tests ${error})
                set_tests_properties(cuda_sync_${sync}_${error} PROPERTIES
                    ENVIRONMENT "FUSION_CUDA_SYNC=${sync}")
            endforeach()
            foreach(mode resident incremental batched)
                foreach(neighborhood baseline fused)
                    add_test(NAME cuda_sync_validation_${sync}_${mode}_${neighborhood}
                        COMMAND cuda_fusion_validation_tests)
                    set(env "FUSION_CUDA_SYNC=${sync};FUSION_CUDA_EXECUTION=${mode};FUSION_CUDA_NEIGHBORHOOD=${neighborhood}")
                    if(mode STREQUAL "batched")
                        list(APPEND env "FUSION_CUDA_BATCH_SIZE=2")
                    endif()
                    set_tests_properties(cuda_sync_validation_${sync}_${mode}_${neighborhood}
                        PROPERTIES ENVIRONMENT "${env}")
                endforeach()
            endforeach()
        endforeach()
        add_test(NAME cuda_sync_invalid_mode COMMAND cuda_sync_tests invalid-mode)
        set_tests_properties(cuda_sync_invalid_mode PROPERTIES ENVIRONMENT "FUSION_CUDA_SYNC=invalid")
        add_test(NAME cuda_sync_scope_restore COMMAND cuda_sync_tests restore)
        set_tests_properties(cuda_sync_scope_restore PROPERTIES ENVIRONMENT "FUSION_CUDA_SYNC=stage")
        add_test(NAME cuda_sync_default_unset
            COMMAND ${CMAKE_COMMAND} -E env --unset=FUSION_CUDA_SYNC $<TARGET_FILE:cuda_sync_tests> restore)
        add_test(NAME cuda_sync_default_empty COMMAND cuda_sync_tests restore)
        set_tests_properties(cuda_sync_default_empty PROPERTIES ENVIRONMENT "FUSION_CUDA_SYNC=")
        foreach(mode incremental batched)
            foreach(neighborhood baseline fused)
                add_test(NAME cuda_cached_inputs_${mode}_${neighborhood} COMMAND cuda_fusion_validation_tests)
                set(cache_env "FUSION_CUDA_CACHE_INPUTS=on;FUSION_CUDA_EXECUTION=${mode};FUSION_CUDA_NEIGHBORHOOD=${neighborhood};FUSION_CUDA_SYNC=stage")
                if(mode STREQUAL "batched")
                    list(APPEND cache_env "FUSION_CUDA_BATCH_SIZE=2")
                endif()
                set_tests_properties(cuda_cached_inputs_${mode}_${neighborhood} PROPERTIES ENVIRONMENT "${cache_env}")
            endforeach()
        endforeach()
        add_test(NAME cuda_cached_inputs_kernel_sync COMMAND cuda_fusion_validation_tests)
        set_tests_properties(cuda_cached_inputs_kernel_sync PROPERTIES ENVIRONMENT
            "FUSION_CUDA_CACHE_INPUTS=on;FUSION_CUDA_EXECUTION=batched;FUSION_CUDA_BATCH_SIZE=2;FUSION_CUDA_NEIGHBORHOOD=fused;FUSION_CUDA_SYNC=kernel")
        add_executable(cuda_cache_budget_tests tests/cuda_cache_budget_tests.cpp)
        target_include_directories(cuda_cache_budget_tests PRIVATE src)
        target_link_libraries(cuda_cache_budget_tests PRIVATE fusion_core)
        if(UNIX)
            foreach(mode resident incremental auto)
                foreach(setting unset empty)
                    set(default_env "FUSION_CUDA_EXECUTION=${mode}" "FUSION_CUDA_CACHE_INPUTS=off")
                    set(default_unset --unset=FUSION_CUDA_BATCH_SIZE)
                    if(mode STREQUAL "auto")
                        set(default_test_case default-fused-auto)
                        list(APPEND default_env "FUSION_CUDA_MEMORY_BUDGET_MIB=2")
                    else()
                        set(default_test_case default-fused)
                        list(APPEND default_unset --unset=FUSION_CUDA_MEMORY_BUDGET_MIB)
                    endif()
                    if(setting STREQUAL "unset")
                        list(APPEND default_unset --unset=FUSION_CUDA_FUSE_ACCUMULATION)
                    else()
                        list(APPEND default_env "FUSION_CUDA_FUSE_ACCUMULATION=")
                    endif()
                    add_test(NAME cuda_fused_default_${mode}_${setting} COMMAND ${CMAKE_COMMAND} -E env
                        ${default_unset} $<TARGET_FILE:cuda_cache_budget_tests> ${default_test_case})
                    set_tests_properties(cuda_fused_default_${mode}_${setting} PROPERTIES ENVIRONMENT "${default_env}")
                endforeach()
            endforeach()
            add_test(NAME cuda_fused_accumulation_memory COMMAND cuda_cache_budget_tests fused)
            set_tests_properties(cuda_fused_accumulation_memory PROPERTIES ENVIRONMENT
                "FUSION_CUDA_EXECUTION=incremental;FUSION_CUDA_FUSE_ACCUMULATION=off;FUSION_CUDA_CACHE_INPUTS=off")
            add_test(NAME cuda_fused_accumulation_planner COMMAND cuda_cache_budget_tests fused-planner)
            set_tests_properties(cuda_fused_accumulation_planner PROPERTIES ENVIRONMENT
                "FUSION_CUDA_EXECUTION=auto;FUSION_CUDA_MEMORY_BUDGET_MIB=1;FUSION_CUDA_FUSE_ACCUMULATION=off;FUSION_CUDA_CACHE_INPUTS=off")
            add_test(NAME cuda_fused_resident_memory COMMAND cuda_cache_budget_tests resident-fused)
            set_tests_properties(cuda_fused_resident_memory PROPERTIES ENVIRONMENT
                "FUSION_CUDA_EXECUTION=resident;FUSION_CUDA_FUSE_ACCUMULATION=off")
            add_test(NAME cuda_fused_resident_default COMMAND ${CMAKE_COMMAND} -E env
                --unset=FUSION_CUDA_MEMORY_BUDGET_MIB --unset=FUSION_CUDA_BATCH_SIZE
                $<TARGET_FILE:cuda_cache_budget_tests> resident-fused)
            set_tests_properties(cuda_fused_resident_default PROPERTIES ENVIRONMENT
                "FUSION_CUDA_EXECUTION=;FUSION_CUDA_FUSE_ACCUMULATION=off")
            add_test(NAME cuda_fused_resident_planner COMMAND cuda_cache_budget_tests resident-fused-planner)
            set_tests_properties(cuda_fused_resident_planner PROPERTIES ENVIRONMENT
                "FUSION_CUDA_EXECUTION=auto;FUSION_CUDA_MEMORY_BUDGET_MIB=2;FUSION_CUDA_FUSE_ACCUMULATION=off")
            add_test(NAME cuda_fused_resident_budget COMMAND cuda_cache_budget_tests resident-fused-budget)
            set_tests_properties(cuda_fused_resident_budget PROPERTIES ENVIRONMENT
                "FUSION_CUDA_EXECUTION=resident;FUSION_CUDA_MEMORY_BUDGET_MIB=2;FUSION_CUDA_FUSE_ACCUMULATION=off")
        endif()
        foreach(mode incremental batched auto)
            add_test(NAME cuda_fused_accumulation_${mode} COMMAND cuda_fusion_validation_tests)
            set(fused_env "FUSION_CUDA_EXECUTION=${mode};FUSION_CUDA_FUSE_ACCUMULATION=on;FUSION_CUDA_SYNC=stage")
            if(mode STREQUAL "batched")
                list(APPEND fused_env "FUSION_CUDA_BATCH_SIZE=2" "FUSION_CUDA_CACHE_INPUTS=on"
                     "FUSION_CUDA_NEIGHBORHOOD=tiled-fused")
            endif()
            set_tests_properties(cuda_fused_accumulation_${mode} PROPERTIES ENVIRONMENT "${fused_env}")
        endforeach()
        add_test(NAME cuda_fused_accumulation_kernel_sync COMMAND cuda_fusion_validation_tests)
        set_tests_properties(cuda_fused_accumulation_kernel_sync PROPERTIES ENVIRONMENT
            "FUSION_CUDA_EXECUTION=incremental;FUSION_CUDA_FUSE_ACCUMULATION=on;FUSION_CUDA_SYNC=kernel")
        add_test(NAME cuda_fused_accumulation_invalid COMMAND cuda_cache_budget_tests invalid-fused)
        set_tests_properties(cuda_fused_accumulation_invalid PROPERTIES ENVIRONMENT
            "FUSION_CUDA_EXECUTION=incremental;FUSION_CUDA_FUSE_ACCUMULATION=invalid")
        add_test(NAME cuda_fused_accumulation_resident COMMAND cuda_fusion_validation_tests)
        set_tests_properties(cuda_fused_accumulation_resident PROPERTIES ENVIRONMENT
            "FUSION_CUDA_EXECUTION=resident;FUSION_CUDA_FUSE_ACCUMULATION=on")
        add_test(NAME cuda_fused_resident_tiled_kernel_sync COMMAND cuda_fusion_validation_tests)
        set_tests_properties(cuda_fused_resident_tiled_kernel_sync PROPERTIES ENVIRONMENT
            "FUSION_CUDA_EXECUTION=resident;FUSION_CUDA_FUSE_ACCUMULATION=on;FUSION_CUDA_NEIGHBORHOOD=tiled-fused;FUSION_CUDA_SYNC=kernel")
        add_test(NAME cuda_cache_budget_uncached COMMAND cuda_cache_budget_tests uncached)
        set_tests_properties(cuda_cache_budget_uncached PROPERTIES ENVIRONMENT
            "FUSION_CUDA_EXECUTION=incremental;FUSION_CUDA_CACHE_INPUTS=off;FUSION_CUDA_MEMORY_BUDGET_MIB=1;FUSION_CUDA_FUSE_ACCUMULATION=off")
        add_test(NAME cuda_cache_budget_rejected COMMAND cuda_cache_budget_tests reject)
        set_tests_properties(cuda_cache_budget_rejected PROPERTIES ENVIRONMENT
            "FUSION_CUDA_EXECUTION=incremental;FUSION_CUDA_CACHE_INPUTS=on;FUSION_CUDA_MEMORY_BUDGET_MIB=1;FUSION_CUDA_FUSE_ACCUMULATION=off")
        add_test(NAME cuda_cache_budget_auto_rejected COMMAND cuda_cache_budget_tests reject)
        set_tests_properties(cuda_cache_budget_auto_rejected PROPERTIES ENVIRONMENT
            "FUSION_CUDA_EXECUTION=auto;FUSION_CUDA_CACHE_INPUTS=on;FUSION_CUDA_MEMORY_BUDGET_MIB=1;FUSION_CUDA_FUSE_ACCUMULATION=off")
        add_test(NAME cuda_cache_budget_auto COMMAND cuda_cache_budget_tests cached)
        set_tests_properties(cuda_cache_budget_auto PROPERTIES ENVIRONMENT
            "FUSION_CUDA_EXECUTION=auto;FUSION_CUDA_CACHE_INPUTS=on;FUSION_CUDA_MEMORY_BUDGET_MIB=2;FUSION_CUDA_FUSE_ACCUMULATION=off")
        add_test(NAME cuda_cache_invalid_setting COMMAND cuda_cache_budget_tests invalid)
        set_tests_properties(cuda_cache_invalid_setting PROPERTIES ENVIRONMENT
            "FUSION_CUDA_EXECUTION=incremental;FUSION_CUDA_CACHE_INPUTS=invalid")
        add_test(NAME cuda_fusion_validation_synthetic COMMAND cuda_fusion_validation_tests)
        add_test(NAME cuda_fusion_validation_incremental COMMAND cuda_fusion_validation_tests)
        set_tests_properties(cuda_fusion_validation_incremental PROPERTIES
            ENVIRONMENT "FUSION_CUDA_EXECUTION=incremental")
        add_test(NAME cuda_fusion_validation_batched COMMAND cuda_fusion_validation_tests)
        set_tests_properties(cuda_fusion_validation_batched PROPERTIES
            ENVIRONMENT "FUSION_CUDA_EXECUTION=batched;FUSION_CUDA_BATCH_SIZE=2")
        set(validation_images
            "${CMAKE_CURRENT_SOURCE_DIR}/data/basic-test-3/memorial00.png"
            "${CMAKE_CURRENT_SOURCE_DIR}/data/basic-test-3/memorial03.png"
            "${CMAKE_CURRENT_SOURCE_DIR}/data/basic-test-3/memorial06.png")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/basic-test-3/memorial00.png" AND
           EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/basic-test-3/memorial03.png" AND
           EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/basic-test-3/memorial06.png")
            add_test(NAME cuda_fusion_validation_real
                COMMAND cuda_fusion_validation_tests --real ${validation_images})
        else()
            message(STATUS "CUDA real-image validation not registered: memorial bracket is incomplete")
        endif()
    endif()

    add_executable(cpu_weight_pyramid_tests tests/cpu_weight_pyramid_tests.cpp)
    target_link_libraries(cpu_weight_pyramid_tests PRIVATE fusion_core)
    add_test(NAME cpu_weight_pyramid COMMAND cpu_weight_pyramid_tests)

    add_executable(cpu_laplacian_pyramid_tests tests/cpu_laplacian_pyramid_tests.cpp)
    target_link_libraries(cpu_laplacian_pyramid_tests PRIVATE fusion_core)
    add_test(NAME cpu_laplacian_pyramid COMMAND cpu_laplacian_pyramid_tests)

    add_executable(cpu_blend_tests tests/cpu_blend_tests.cpp)
    target_link_libraries(cpu_blend_tests PRIVATE fusion_core)
    add_test(NAME cpu_blend COMMAND cpu_blend_tests)

    add_executable(cpu_reconstruction_tests tests/cpu_reconstruction_tests.cpp)
    target_link_libraries(cpu_reconstruction_tests PRIVATE fusion_core)
    add_test(NAME cpu_reconstruction COMMAND cpu_reconstruction_tests)

    add_executable(cpu_fusion_tests tests/cpu_fusion_tests.cpp)
    target_link_libraries(cpu_fusion_tests PRIVATE fusion_core)
    add_test(NAME cpu_fusion COMMAND cpu_fusion_tests)

    add_executable(image_io_tests tests/image_io_tests.cpp)
    target_link_libraries(image_io_tests PRIVATE fusion_core JPEG::JPEG)
    add_test(NAME image_io COMMAND image_io_tests)
    file(GLOB basic_test_images CONFIGURE_DEPENDS
         "${CMAKE_CURRENT_SOURCE_DIR}/data/basic-test-3/*.png")
    list(LENGTH basic_test_images basic_test_image_count)
    if(basic_test_image_count EQUAL 3)
        add_test(NAME image_io_real_inputs COMMAND image_io_tests ${basic_test_images})
    endif()
endif()
