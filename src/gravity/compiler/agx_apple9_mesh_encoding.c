/* Copyright 2026 Asahi Linux Contributors
 * SPDX-License-Identifier: MIT
 */
#include "agx_apple9_mesh_encoding.h"
#include "agx_apple9_machine.h"

bool
agx_apple9_encode_mesh(uint8_t out[6],
                       const struct agx_apple9_mesh_instruction *ins)
{
   if (!out || !ins || ins->input_wait_mask > 0x3f)
      return false;

   uint64_t word;
   switch (ins->kind) {
   case AGX_APPLE9_MESH_CONTROL:
      if (ins->count_gpr >= AGX_APPLE9_GPR_COUNT ||
          ins->auxiliary_gpr >= AGX_APPLE9_GPR_COUNT)
         return false;
      word = UINT64_C(0x300000540357) |
             ((uint64_t)(2 * ins->count_gpr + ins->count_high) << 24) |
             ((uint64_t)(2 * ins->auxiliary_gpr + ins->auxiliary_high) << 33) |
             ((uint64_t)ins->control42 << 42);
      break;
   case AGX_APPLE9_MESH_SUBMIT:
      if ((unsigned)ins->mode > AGX_APPLE9_MESH_SUBMIT_CHANNEL ||
          (ins->mode == AGX_APPLE9_MESH_SUBMIT_CULL && ins->input_wait_mask) ||
          ins->source_gpr >= AGX_APPLE9_GPR_COUNT ||
          (ins->mode != AGX_APPLE9_MESH_SUBMIT_CULL &&
           ins->source_gpr + 1 >= AGX_APPLE9_GPR_COUNT))
         return false;
      word = UINT64_C(0x0006005406d7) | ((uint64_t)ins->source_gpr << 24) |
             ((uint64_t)ins->release << 31) | ((uint64_t)ins->mode << 35);
      break;
   default:
      return false;
   }

   word |= (uint64_t)ins->input_wait_mask << 12;
   for (unsigned i = 0; i < 6; ++i)
      out[i] = word >> (8 * i);
   return true;
}
