# mw12 - ReXGlue Recompiled Project
#
# SDK boilerplate lives in generated/rexglue.cmake.

cmake_minimum_required(VERSION 3.25)
project(mw12 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# A Switch build cannot run codegen (rexglue is a host tool; the generated sources come from the PC build),
# but the generated dll_targets.cmake still makes the module depend on mw12_codegen: give it an empty target.
if(REXGLUE_PLATFORM_SWITCH AND NOT TARGET mw12_codegen)
    add_custom_target(mw12_codegen)
endif()

include(generated/rexglue.cmake)

# Sources
set(MW12_SOURCES
    src/main.cpp
    src/image_dump.cpp
    src/crash_trace.cpp
    src/cache_device.cpp
    src/kthread_clock.cpp
    # The game-specific renderer (--mw12_renderer, docs/mw12-renderer.md).
    src/render/bench.cpp
    src/render/capture.cpp
    src/render/command_stream.cpp
    src/render/gpu_profile.cpp
    src/render/gpu/gpu_vulkan.cpp
    src/render/gpu/gpu_deko3d.cpp
    src/render/dk_context.cpp
    src/render/draw_inputs.cpp
    src/render/gpu_results.cpp
    src/render/edram_targets.cpp
    src/render/gpu_system.cpp
    src/render/guest_gpu_probe.cpp
    src/render/guest_writeback.cpp
    src/render/memexport.cpp
    src/render/pipelines.cpp
    src/render/renderer.cpp
    src/render/shader_library.cpp
    src/render/shader_stats.cpp
    src/render/targets.cpp
    src/render/deko_test.cpp
    src/render/texture_cache.cpp
    src/render/texture_load.cpp
    src/render/texture_bindings.cpp
    src/render/vk_context.cpp
)

if(WIN32)
    add_executable(mw12 WIN32 ${MW12_SOURCES})
else()
    add_executable(mw12 ${MW12_SOURCES})
endif()

rexglue_setup_target(mw12 GPU_PLUGINS xenos)
# The renderer includes the SDK's Vulkan headers, which include renderdoc_app.h (not installed with
# the SDK).
target_include_directories(mw12 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../sdk/thirdparty/renderdoc)

# Profiling aid: debug info for the executable's own sources only (mw12.pdb), so the stack sampler
# (MW12_SAMPLE_STACKS, MW12_SAMPLE_ALL=1) names the renderer's functions in an optimized build.
option(MW12_HOST_SYMBOLS "Debug info for the executable's own (non-generated) sources" OFF)
if(MW12_HOST_SYMBOLS)
    set_source_files_properties(${MW12_SOURCES} PROPERTIES COMPILE_OPTIONS "-g")
    target_link_options(mw12 PRIVATE -g)
endif()

# Mid-asm hooks are called by bare name from generated code; declare them everywhere.
if(TARGET mw12_hawaii_xex)
    target_compile_options(mw12_hawaii_xex PRIVATE
        -include ${CMAKE_CURRENT_SOURCE_DIR}/src/hawaii_hooks.h)
    # PGO (tools/switch/build_nro.ps1 -Pgo): only the game's code is instrumented / optimised with the profile. The
    # runtime is not: an instrumented exception handler faulted inside itself at startup (its indirect-call counter
    # is a TLS write), and the profile is wanted for the generated code anyway.
    set(MW12_PROFILE_FLAGS "" CACHE STRING "Profile flags for the generated game code only")
    if(MW12_PROFILE_FLAGS)
        separate_arguments(_mw12_profile_flags NATIVE_COMMAND "${MW12_PROFILE_FLAGS}")
        target_compile_options(mw12_hawaii_xex PRIVATE ${_mw12_profile_flags})
        if(TARGET mw12_recomp)  # the entry point's generated code
            target_compile_options(mw12_recomp PRIVATE ${_mw12_profile_flags})
        endif()
    endif()
    # Overrides of recompiled guest functions (strong symbols beat the generated weak ones).
    target_sources(mw12_hawaii_xex PRIVATE src/hawaii_overrides.cpp src/state_hooks.cpp)
    # FPS counter ("[fps]" in the log) and optional telemetry (env MW12_TELEMETRY=<file.csv>).
    target_sources(mw12_hawaii_xex PRIVATE src/telemetry.cpp)
    # The game's busy-wait loops (frame limiter, GPU fence wait) sleep instead of spinning.
    target_sources(mw12_hawaii_xex PRIVATE src/spin_waits.cpp)
    # Frame timeline spans on the main thread's frame stages (rex/system/frame_trace.h).
    target_sources(mw12_hawaii_xex PRIVATE src/frame_trace_hooks.cpp)
    # Hot DSP functions of the game's audio mixer, native (audio_dsp.cpp).
    target_sources(mw12_hawaii_xex PRIVATE src/audio_dsp.cpp)
    # Native rewrites of the hottest guest functions (app/src/hot/, docs/hot-rewrites.md). OFF builds none of them;
    # at run time cvars mw12_hot / mw12_hot_off switch them live.
    option(MW12_HOT_REWRITES "Native rewrites of hot guest functions (app/src/hot)" ON)
    if(MW12_HOT_REWRITES)
        file(GLOB MW12_HOT_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/hot/*.cpp)
        target_sources(mw12_hawaii_xex PRIVATE ${MW12_HOT_SOURCES})
        target_compile_definitions(mw12_hawaii_xex PRIVATE MW12_HOT_REWRITES=1)
    endif()
    # Diagnostics of the GPU-waits-for-CPU slots (env MW12_GPU_WAIT_DIAG=1).
    target_sources(mw12_hawaii_xex PRIVATE src/gpu_wait_diag.cpp)

    # Diagnostic hooks in hawaii_overrides.cpp (tracing of loading, job system, audio chain...).
    # Some sit on very hot functions; keep them out of performance builds.
    option(MW12_DIAGNOSTICS "Build the diagnostic tracing hooks" OFF)
    if(MW12_DIAGNOSTICS)
        target_compile_definitions(mw12_hawaii_xex PRIVATE MW12_DIAGNOSTICS=1)
    endif()

    # Debug aid: log every kernel import call (cmake -DMW12_TRACE_IMPORTS=ON, then run with
    # MW12_TRACE_IMPORTS=<file>[;Prefix,...]). Regenerate with tools/gen_import_trace.py.
    # Debug aid: per-guest-function call counters (env MW12_FN_COUNTS=<file>,a1,a2,b1,b2).
    # Frame timeline spans on the game's Direct3D functions (the cost of encoding the GPU commands).
    target_sources(mw12_hawaii_xex PRIVATE src/frame_trace_d3d.cpp)
    option(MW12_FN_COUNTING "Count calls of every recompiled guest function" OFF)
    if(MW12_FN_COUNTING)
        target_compile_definitions(mw12_hawaii_xex PRIVATE MW12_FN_COUNTING=1)
    endif()

    option(MW12_TRACE_IMPORTS "Build the kernel import tracer into hawaii.xex.dll" OFF)
    if(MW12_TRACE_IMPORTS)
        target_sources(mw12_hawaii_xex PRIVATE src/import_trace.cpp src/import_trace_gen.cpp)
    endif()
endif()

# Nintendo Switch (toolchain tools/switch/cmake/switch-devkitA64.cmake): one static NRO. Horizon cannot load
# shared libraries, so the hawaii.xex module (a static library there) is linked in; its exports and module
# globals get module-specific names so they do not clash with the main module's, and
# src/switch_modules.cpp registers them under the stem the runtime loads ("mw12_hawaii_xex").
if(REXGLUE_PLATFORM_SWITCH)
    if(TARGET mw12_hawaii_xex)
        target_compile_definitions(mw12_hawaii_xex PRIVATE
            ReXModule_Register=ReXModule_Register_hawaii
            ReXModule_GetImageInfo=ReXModule_GetImageInfo_hawaii
            PPCImageConfig=PPCImageConfig_hawaii
            PPCFuncMappings=PPCFuncMappings_hawaii)
        # The function registration table (one function with ~56,000 SetFunction calls, run once at startup)
        # took GCC about 30 minutes optimized, on every codegen change.
        set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/generated/hawaii_xex/mw12_register.cpp
            TARGET_DIRECTORY mw12_hawaii_xex PROPERTIES COMPILE_OPTIONS "-O0")
        # Named guest functions that both modules define (the entry point xstart and the register
        # save/restore helpers) renamed at compile time: src/hawaii_switch_names.h (the archive used to be
        # rewritten with objcopy --redefine-syms, impossible on link-time-optimised objects).
        target_compile_options(mw12_hawaii_xex PRIVATE
            "SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/src/hawaii_switch_names.h")  # SHELL: CMake drops a repeated -include
        target_sources(mw12 PRIVATE src/switch_modules.cpp)
        # Whole archive: the overrides (hawaii_overrides.cpp, spin_waits.cpp...) only define symbols the
        # generated code already defines weakly, so a normal archive link never pulls their objects in
        # and every hawaii override silently stayed out of the NRO.
        # The devkitA64 toolchain (CMAKE_SYSTEM_NAME Generic) does not define the feature itself.
        set(CMAKE_CXX_LINK_LIBRARY_USING_WHOLE_ARCHIVE
            "LINKER:--whole-archive" "<LINK_ITEM>" "LINKER:--no-whole-archive")
        set(CMAKE_CXX_LINK_LIBRARY_USING_WHOLE_ARCHIVE_SUPPORTED TRUE)
        target_link_libraries(mw12 PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,mw12_hawaii_xex>")
    endif()
    # The Xenos microcode -> NIR translator (docs/nir-retranslator.md): built against the Mesa that NVK in the
    # NRO comes from (its sources and generated headers), with Mesa's own defines on these files only.
    set(MW12_MESA_SOURCE "E:/Tools/mesa-switch" CACHE PATH "mesa-switch source tree (NIR headers)")
    set(MW12_MESA_BUILD "${MW12_MESA_SOURCE}/builddir-unified" CACHE PATH "mesa-switch build tree (generated headers)")
    set(MW12_NIR_SOURCES src/render/nir/xenos_nir.cpp src/render/nir/deko_shader.cpp)
    target_sources(mw12 PRIVATE ${MW12_NIR_SOURCES})
    set_source_files_properties(${MW12_NIR_SOURCES} PROPERTIES
        INCLUDE_DIRECTORIES "${MW12_MESA_BUILD}/src/compiler/nir;${MW12_MESA_SOURCE}/src/compiler/nir;${MW12_MESA_BUILD}/include;${MW12_MESA_SOURCE}/include;${MW12_MESA_BUILD}/src;${MW12_MESA_SOURCE}/src;${MW12_MESA_BUILD}/src/compiler;${MW12_MESA_SOURCE}/src/compiler;${MW12_MESA_BUILD}/src/util"
        COMPILE_DEFINITIONS "HAVE_PTHREAD;HAVE_STRUCT_TIMESPEC;USE_GCC_ATOMIC_BUILTINS;HAVE_UINT128;HAVE___BUILTIN_CLZ;HAVE___BUILTIN_CLZLL;HAVE___BUILTIN_CTZ;HAVE___BUILTIN_FFS;HAVE___BUILTIN_FFSLL;HAVE___BUILTIN_POPCOUNT;HAVE___BUILTIN_POPCOUNTLL;HAVE___BUILTIN_UNREACHABLE;HAVE___BUILTIN_EXPECT;HAVE_FUNC_ATTRIBUTE_CONST;HAVE_FUNC_ATTRIBUTE_PURE;HAVE_FUNC_ATTRIBUTE_UNUSED;HAVE_FUNC_ATTRIBUTE_WARN_UNUSED_RESULT;HAVE_FUNC_ATTRIBUTE_FORMAT;HAVE_FUNC_ATTRIBUTE_PACKED;HAVE_FUNC_ATTRIBUTE_RETURNS_NONNULL;HAVE_FUNC_ATTRIBUTE_NORETURN;HAVE_FUNC_ATTRIBUTE_MALLOC")
    target_link_libraries(mw12 PRIVATE deko3d)  # the deko3d backend (docs/deko3d-plan.md)
    # The renderer on deko3d instead of NVK (docs/d2-deko3d-backend.md): no VulkanProvider or presenter is created,
    # the renderer presents through a dkSwapchain. tools/switch/build_nro.ps1 -Deko3d (set on every build).
    option(MW12_DEKO3D "MW12 renderer on deko3d (console)" OFF)
    if(MW12_DEKO3D)
        target_compile_definitions(mw12 PRIVATE MW12_DEKO3D=1)
        option(MW12_SHIPPING "Specialize Switch draw paths for the shipped configuration" OFF)
        if(MW12_SHIPPING)
            target_compile_definitions(mw12 PRIVATE MW12_SHIPPING=1)
        endif()
    endif()
    rexglue_switch_add_nro(mw12 NAME "NFS Most Wanted 2012" AUTHOR "mw12-nx" VERSION "0.1.0")
endif()

# Compile flags for the ReXGlue SDK's own targets only (cpu-path-plan stage 4b/4c: LTO of the SDK without the renderer;
# "" = off, the default). Set by tools/switch/build_nro.ps1 -LtoSdkNoRenderer. The renderer (mw12 target) keeps its
# flags: its LTO made the record thread 3-4 ms slower (stage 4b).
set(MW12_SDK_COMPILE_FLAGS "" CACHE STRING "Compile flags for the ReXGlue SDK's targets only (not the renderer)")
if(MW12_SDK_COMPILE_FLAGS AND REXSDK_DIR)
  function(_mw12_sdk_targets dir out)
    get_property(_mw12_t DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
    get_property(_mw12_subs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
    foreach(_mw12_s IN LISTS _mw12_subs)
      _mw12_sdk_targets("${_mw12_s}" _mw12_nested)
      list(APPEND _mw12_t ${_mw12_nested})
    endforeach()
    set(${out} "${_mw12_t}" PARENT_SCOPE)
  endfunction()
  get_filename_component(_mw12_sdk_abs "${REXSDK_DIR}" ABSOLUTE)
  _mw12_sdk_targets("${_mw12_sdk_abs}" _mw12_sdk_all)
  separate_arguments(_mw12_sdk_flags NATIVE_COMMAND "${MW12_SDK_COMPILE_FLAGS}")
  foreach(_mw12_t IN LISTS _mw12_sdk_all)
    get_target_property(_mw12_type ${_mw12_t} TYPE)
    if(_mw12_type MATCHES "^(STATIC|OBJECT|SHARED|MODULE)_LIBRARY$")
      target_compile_options(${_mw12_t} PRIVATE ${_mw12_sdk_flags})
    endif()
  endforeach()
endif()
