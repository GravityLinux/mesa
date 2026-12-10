# Copyright © 2022 Collabora Ltd. and Red Hat Inc.
# SPDX-License-Identifier: MIT
gravity_vk_files = files(
  'agx_timeline.c',
  'hk_gpu_busy.c',
  'hk_gpu_busy.h',
  'hk_gpu_busy_intervals.h',
  'hk_acceleration_structure.c',
  'hk_buffer.c',
  'hk_buffer.h',
  'hk_buffer_view.c',
  'hk_buffer_view.h',
  'hk_cmd_buffer.c',
  'hk_cmd_buffer.h',
  'hk_cmd_opt.c',
  'hk_cmd_clear.c',
  'hk_cmd_dispatch.c',
  'hk_cmd_draw.c',
  'hk_cmd_draw_priv.h',
  'hk_cmd_passthrough_gs.c',
  'hk_cmd_render.c',
  'hk_apple9_polygon_points.c',
  'hk_cmd_apple9.c',
  'hk_apple9_mesh.c',
  'hk_cmd_meta.c',
  'hk_cmd_pool.c',
  'hk_cmd_pool.h',
  'hk_descriptor_set.h',
  'hk_descriptor_memory.c',
  'hk_usc_heap.c',
  'hk_descriptor_set.c',
  'hk_descriptor_set_layout.c',
  'hk_descriptor_set_layout.h',
  'hk_device.c',
  'hk_cpu_timing.c',
  'hk_device.h',
  'hk_device_memory.c',
  'hk_device_memory.h',
  'hk_event.c',
  'hk_event.h',
  'hk_format.c',
  'hk_feedback.c',
  'hk_feedback.h',
  'hk_image.c',
  'hk_image.h',
  'hk_image_hazard.h',
  'hk_image_view.c',
  'hk_image_view.h',
  'hk_instance.c',
  'hk_instance.h',
  'hk_nir_lower_cooperative_matrix.c',
  'hk_nir_lower_descriptors.c',
  'hk_nir_lower_mesh.c',
  'hk_nir_lower_ray_queries.c',
  'hk_rt_hw.c',
  'hk_rt_hw.h',
  'hk_rt_pipeline.c',
  'hk_rt_pipeline.h',
  'hk_nir_fused_vs.c',
  'hk_nir_gs_mesh.c',
  'hk_nir_tess_fused.c',
  'hk_physical_device.c',
  'hk_physical_device.h',
  'hk_private.h',
  'hk_query_pool.c',
  'hk_query_pool.h',
  'hk_queue.c',
  'hk_queue.h',
  'hk_queue_completion.c',
  'hk_queue_completion.h',
  'hk_sampler.c',
  'hk_sampler.h',
  'hk_shader.c',
  'hk_shader.h',
  'hk_shader_compile.c',
  'hk_shader_nir.c',
  'hk_shader_priv.h',
  'hk_sync.c',
  'hk_sync.h',
  'hk_wsi.c',
  'hk_wsi.h'
)

gravity_drirc = custom_target(
  'gravity_drirc',
  input  : [files('hk_drirc_gen.py'), drirc_gen, '00-gravity-defaults.conf'],
  output : ['hk_drirc.c', 'hk_drirc.h'],
  command : [
    prog_python, '@INPUT0@',
    '--import-path', join_paths(dir_source_root, 'src/util'),
    '--drirc-src', '@OUTPUT0@',
    '--drirc-hdr', '@OUTPUT1@',
    '--validate', '@INPUT2@',
  ],
)

gravity_entrypoints = custom_target(
  'gravity_entrypoints',
  input : [vk_entrypoints_gen, vk_api_xml],
  output : ['hk_entrypoints.h', 'hk_entrypoints.c'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@', '--proto', '--weak',
    '--out-h', '@OUTPUT0@', '--out-c', '@OUTPUT1@', '--prefix', 'hk',
    '--beta', with_vulkan_beta.to_string(),
  ],
  depend_files : vk_entrypoints_gen_depend_files,
)

gravity_vk_deps = [
  dep_libdrm,
  idep_nir,
  idep_vulkan_runtime,
  idep_vulkan_util,
  idep_vulkan_wsi,
  idep_vulkan_wsi_headers,
  idep_gravity_cl,
  idep_gravity_cl_shaders_h,
]

gravity_diagnostic_c_args = []
if get_option('hk-cpu-sub-timing')
  gravity_diagnostic_c_args += '-DHK_CPU_SUB_TIMING=1'
endif
if get_option('hk-gpu-busy-counters')
  if host_machine.system() != 'linux'
    error('HK GPU busy diagnostics currently require Linux')
  endif
  gravity_diagnostic_c_args += '-DHK_GPU_BUSY_COUNTERS=1'
endif

libgravity_vk = static_library(
  'gravity_vk',
  [
    gravity_entrypoints,
    gravity_drirc,
    gravity_vk_files,
    sha1_h,
  ],
  include_directories : [
    inc_include,
    inc_src,
    inc_gravity,
  ],
  link_with : [libgravity_lib, libgravity_layout, libgravity_compiler],
  c_args : ['-Wno-c2x-extensions'] + gravity_diagnostic_c_args,
  dependencies : [gravity_vk_deps],
  gnu_symbol_visibility : 'hidden',
)

libvulkan_gravity = shared_library(
  'vulkan_gravity',
  link_whole : [libgravity_vk],
  link_args: [ld_args_build_id],
  gnu_symbol_visibility : 'hidden',
  install : true,
)

if with_tests
  foreach t : ['hk-index-aperture', 'hk-index-memory', 'hk-texture-upload-failure',
               'hk-compressed-meta-init', 'hk-intra-perf']
    gravity_shader_test = executable('gravity-' + t, 'tests/' + t + '.c',
      include_directories : [inc_include,
                             inc_src, inc_gravity],
      dependencies : [gravity_vk_deps], link_with : [libgravity_vk],
      link_args : {'hk-index-aperture': ['-Wl,--wrap=hk_dispatch_precomp'],
                   'hk-compressed-meta-init': ['-Wl,--wrap=hk_dispatch_precomp',
                                               '-Wl,--wrap=hk_apple9_build_bg_eot',
                                               '-Wl,--wrap=hk_CmdClearAttachments'],
                   'hk-intra-perf': ['-Wl,--wrap=hk_dispatch_precomp',
                                     '-Wl,--wrap=hk_apple9_build_bg_eot',
                                     '-Wl,--wrap=hk_CmdClearAttachments'],
                   'hk-index-memory': ['-Wl,--wrap=agx_va_alloc', '-Wl,--wrap=agx_bo_bind', '-Wl,--wrap=agx_va_free'],
                   'hk-texture-upload-failure': ['-Wl,--wrap=hk_pool_upload']}[t])
    test('gravity-' + t, gravity_shader_test, suite : ['gravity'])
  endforeach
  test(
    'gravity-hk-heap-oom',
    executable(
      'gravity-hk-heap-oom', 'tests/hk-heap-oom.c',
      include_directories : [inc_include,
                             inc_src, inc_gravity],
      dependencies : [gravity_vk_deps],
      link_with : [libgravity_vk],
      link_args : ['-Wl,--wrap=agx_bo_create', '-Wl,--wrap=agx_va_alloc',
                   '-Wl,--wrap=agx_va_free', '-Wl,--wrap=__vk_errorf'],
    ),
    suite : ['gravity'],
  )
  test('gravity-hk-heap-grow', executable('gravity-hk-heap-grow', 'tests/hk-heap-grow.c',
    include_directories : [inc_include,
                           inc_src, inc_gravity],
    dependencies : [gravity_vk_deps], link_with : [libgravity_vk],
    link_args : ['-Wl,--wrap=agx_bo_create', '-Wl,--wrap=agx_bo_unreference',
                 '-Wl,--wrap=agx_bo_bind']),
    suite : ['gravity'])
  test(
    'gravity-hk-apple9-descriptors',
    executable(
      'gravity-hk-apple9-descriptors', 'tests/hk-apple9-descriptors.c',
      include_directories : [inc_include,
                             inc_src, inc_gravity],
      dependencies : [gravity_vk_deps],
      link_with : [libgravity_vk],
    ),
    suite : ['gravity'],
  )
  test('gravity-hk-native-batch-admits',
       executable('gravity-hk-native-batch-admits', 'tests/hk-native-batch-admits.c',
                  include_directories : [inc_src]),
       suite : ['gravity'])
  test('gravity-hk-memory', executable('gravity-hk-memory', 'tests/hk-memory.c',
    include_directories : [inc_include,
                           inc_src, inc_gravity],
    dependencies : [gravity_vk_deps], link_with : [libgravity_vk],
    link_args : ['-Wl,--wrap=agx_bo_create', '-Wl,--wrap=agx_bo_unreference',
                 '-Wl,--wrap=agx_bo_cache_evict_all']), suite : ['gravity'])
  test('gravity-hk-memory-budget',
    executable('gravity-hk-memory-budget', 'tests/hk-memory-budget.c',
      include_directories : [inc_include, inc_src, inc_gravity],
      dependencies : [gravity_vk_deps], link_with : [libgravity_vk],
      link_args : ['-Wl,--wrap=drmIoctl']),
    suite : ['gravity'])
  test('gravity-hk-queue-merge', executable('gravity-hk-queue-merge', 'tests/hk-queue-merge.c',
    include_directories : [inc_include,
                           inc_src, inc_gravity],
    c_args : gravity_diagnostic_c_args,
    dependencies : [gravity_vk_deps], link_with : [libgravity_vk],
    link_args : ['-Wl,--wrap=agx_bo_create', '-Wl,--wrap=agx_bo_unreference',
                 '-Wl,--wrap=drmSyncobjQuery', '-Wl,--wrap=hk_apple9_build_bg_eot']),
    suite : ['gravity'])
  test('gravity-hk-device-memory-map', executable('gravity-hk-device-memory-map',
    'tests/hk-device-memory-map.c',
    include_directories : [inc_include,
                           inc_src, inc_gravity],
    dependencies : [gravity_vk_deps], link_with : [libgravity_vk]),
    suite : ['gravity'])
  test('gravity-hk-l1i-unroll-scratch', executable('gravity-hk-l1i-unroll-scratch',
    'tests/hk-l1i-unroll-scratch.c',
    include_directories : [inc_include,
                           inc_src, inc_gravity],
    dependencies : [gravity_vk_deps], link_with : [libgravity_vk]),
    suite : ['gravity'])
  test('gravity-hk-coopmat', executable('gravity-hk-coopmat',
    'tests/hk-coopmat.c',
    include_directories : [inc_include,
                           inc_src, inc_gravity],
    dependencies : [gravity_vk_deps], link_with : [libgravity_vk]),
    suite : ['gravity'])
  test(
    'gravity_sync_tests',
    executable(
      'gravity_sync_tests',
      ['hk_sync.c', 'tests/hk_sync.cpp'],
      include_directories : [inc_include],
      dependencies : [idep_gtest],
    ),
    suite : ['gravity'],
    protocol : 'gtest',
  )
endif

gravity_icd_file_name = libname_prefix + 'vulkan_gravity.' + libname_suffix

gravity_icd = custom_target(
  'gravity_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : 'gravity_icd.' + vulkan_manifest_suffix,
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.4', '--xml', '@INPUT1@',
    '--sizeof-pointer', sizeof_pointer,
    '--icd-lib-path', vulkan_icd_lib_path,
    '--icd-filename', gravity_icd_file_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
  install_dir : with_vulkan_icd_dir,
  install_tag : 'runtime',
  install : true,
)

gravity_dev_icdname = 'gravity_devenv_icd.@0@.json'.format(host_machine.cpu())
gravity_dev_icd = custom_target(
  'gravity_dev_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : gravity_dev_icdname,
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.4', '--xml', '@INPUT1@',
    '--sizeof-pointer', sizeof_pointer,
    '--icd-lib-path', meson.current_build_dir(),
    '--icd-filename', gravity_icd_file_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
)

devenv.append('VK_DRIVER_FILES', gravity_dev_icd.full_path())

if with_tests
  test(
    'gravity_drirc',
    executable(
      'gravity_drirc_test',
      [gravity_drirc, 'tests/hk-drirc.cpp'],
      include_directories : [inc_src, include_directories('.')],
      dependencies : [idep_gtest, idep_mesautil, idep_xmlconfig],
    ),
    env : [
      'DRIRC_CONFIGDIR=' + meson.current_source_dir(),
      'HOME=' + meson.current_build_dir() / 'drirc-empty-home',
    ],
    suite : ['gravity'],
    protocol : 'gtest',
  )

  test(
    'gravity_descriptor_memory',
    executable(
      'gravity_descriptor_memory_test',
      ['hk_descriptor_memory.c', 'hk_usc_heap.c', 'tests/hk-descriptor-memory.cpp'],
      include_directories : [inc_src, inc_include, inc_gravity],
      dependencies : [idep_gtest, idep_mesautil],
    ),
    suite : ['gravity'],
    protocol : 'gtest',
  )
  test(
    'gravity_upload',
    executable(
      'gravity_upload_test',
      'tests/hk-upload.cpp',
      include_directories : [inc_src, include_directories('.')],
      dependencies : [idep_gtest, idep_mesautil],
    ),
    suite : ['gravity'],
    protocol : 'gtest',
  )
  test(
    'gravity_gpu_busy',
    executable(
      'gravity_gpu_busy_test', 'tests/hk-gpu-busy.cpp',
      include_directories : include_directories('.'),
      dependencies : idep_gtest,
    ),
    suite : ['gravity'],
    protocol : 'gtest',
  )
  test('gravity_gpu_busy_decode', prog_python,
       args : files('tests/hk-gpu-busy-decode.py'),
       suite : ['gravity'])
endif
