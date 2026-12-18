# Copyright 2018 Rob Clark
# Copyright 2019 Collabora, Ltd.
# SPDX-License-Identifier: MIT

libgravity_compiler_files = files(
  'agx_compile.c',
  'agx_apple9_ir.c',
  'agx_apple9_pack.c',
  'agx_apple10_pack.c',
  'agx_apple9_opt.c',
  'apple9_ra_scoreboard.c',
  'apple9_ra_liveness.c',
  'apple9_ra_sched.c',
  'apple9_ra_pcopy.c',
  'apple9_ra_assign.c',
  'apple9_ra_lower.c',
  'apple9_ra_spill.c',
  'apple9_ra_repair_ssa.c',
  'apple9_ra_spill_coalesce.c',
  'agx_compile_apple9.c',
  'agx_compile_apple9_nir.c',
  'agx_compile_apple9_isel.c',
  'agx_compile_apple9_cf.c',
  'agx_apple9_preamble.c',
  'agx_nir_lower_apple9_graphics.c',
  'agx_apple9_graphics_parts.c',
  'agx_nir_apple9_mesh.c',
  'agx_nir_lower_apple9_texture.c',
  'agx_nir_lower_apple9_math.c',
  'agx_nir_lower_apple9_preserve.c',
  'agx_nir_lower_cooperative_matrix.c',
  'agx_nir_lower_cull_distance.c',
  'agx_nir_lower_frag_sidefx.c',
  'agx_nir_lower_sample_mask.c',
  '../lib/agx_nir_lower_msaa.c',
  '../lib/agx_nir_lower_sample_intrinsics.c',
  'agx_nir_lower_discard_zs_emit.c',
  'agx_nir_lower_texture.c',
)

agx_apple9_isa_tables = custom_target(
  'agx_apple9_isa_tables',
  input : ['agx_apple9_isa.py', 'agx_apple9_ir.h'],
  output : [
    'agx_apple9_vir_table.h',
    'agx_apple9_vir_table.c',
    'agx_apple9_pack.h',
  ],
  command : [
    prog_python, '@INPUT0@',
    '--check-ir', '@INPUT1@',
    '--out-vir-h', '@OUTPUT0@',
    '--out-vir-c', '@OUTPUT1@',
    '--out-pack-h', '@OUTPUT2@',
  ],
)

agx_apple10_isa_tables = custom_target(
  'agx_apple10_isa_tables',
  input : ['agx_apple10_isa.py', 'agx_apple10_isa_apple9.py'],
  output : ['agx_apple10_isa.h', 'agx_apple10_isa.c'],
  command : [
    prog_python, '@INPUT0@',
    '--out-h', '@OUTPUT0@',
    '--out-c', '@OUTPUT1@',
  ],
)

with_apple9_ra_validate = with_tests or not with_mesa_ndebug
gravity_compiler_c_args = [no_override_init_args, '-Wno-c2x-extensions']
if with_apple9_ra_validate
  libgravity_compiler_files += files('apple9_ra_validate.c')
  gravity_compiler_c_args += ['-DAPPLE9_RA_VALIDATE=1']
endif

libgravity_compiler = static_library(
  'gravity_compiler',
  [libgravity_compiler_files, agx_apple9_isa_tables, agx_apple10_isa_tables],
  dependencies: [idep_gravity_debug, idep_nir, idep_mesautil, idep_gravity_cl, idep_libpoly],
  c_args : gravity_compiler_c_args,
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
)

if with_tests or with_tools.contains('drm-shim')
  executable(
    'gravity_apple9_fragment_replay',
    files('test/apple9-fragment-replay.c'),
    c_args : [no_override_init_args],
    gnu_symbol_visibility : 'hidden',
    dependencies : [idep_nir, idep_mesautil],
    link_with : [libgravity_compiler],
  )
endif

if with_tests
  test(
    'gravity_compiler_tests',
    executable(
      'gravity_compiler_tests',
      files(
        'test/test-apple9-isa.cpp',
        'test/test-apple9-opt.cpp',
        'test/test-apple9-ra-pcopy.cpp',
        'test/test-apple9-ra.cpp',
        'test/test-apple10.cpp',
      ) + [agx_apple10_isa_tables[0]],
      c_args : [c_msvc_compat_args, no_override_init_args, '-DAPPLE9_RA_VALIDATE=1'],
      cpp_args : ['-DAPPLE9_RA_VALIDATE=1'],
      gnu_symbol_visibility : 'hidden',
      dependencies: [idep_gtest, idep_nir, idep_mesautil],
      link_with : [libgravity_compiler],
    ),
    suite : ['gravity'],
    env : ['AGX_APPLE10_VALIDATE_ENCODING=1'],
    protocol : 'gtest',
  )
endif
