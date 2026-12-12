/* SPDX-License-Identifier: MIT */
#pragma once

/* Recovery decisions must be independent of the diagnostic text. */
enum agx_compile_error {
   AGX_COMPILE_OK,
   AGX_COMPILE_UNSUPPORTED,
   AGX_COMPILE_REGISTER_PRESSURE,
   AGX_COMPILE_OOM,
};
