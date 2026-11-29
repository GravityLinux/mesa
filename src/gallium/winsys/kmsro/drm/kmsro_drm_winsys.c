/*
 * Copyright (C) 2016 Christian Gmeiner <christian.gmeiner@gmail.com>
 * Copyright (C) 2017 Broadcom
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <fcntl.h>
#include <unistd.h>

#include "kmsro_drm_public.h"
#include "v3d/drm/v3d_drm_public.h"
#include "vc4/drm/vc4_drm_public.h"
#include "etnaviv/drm/etnaviv_drm_public.h"
#include "freedreno/drm/freedreno_drm_public.h"
#include "panfrost/drm/panfrost_drm_public.h"
#include "lima/drm/lima_drm_public.h"
#include "asahi/drm/asahi_drm_public.h"
#include "zink/drm/zink_drm_public.h"
#include "xf86drm.h"

#include "pipe/p_screen.h"
#include "pipe-loader/pipe_loader.h"
#include "renderonly/renderonly.h"
#include "util/os_file.h"
#include "util/u_memory.h"

#include "loader.h"

static void kmsro_ro_destroy(struct renderonly *ro)
{
   if (ro->gpu_fd >= 0)
      close(ro->gpu_fd);

   util_sparse_array_finish(&ro->bo_map);

   FREE(ro);
}

struct pipe_screen *kmsro_drm_screen_create(int kms_fd,
                                            const struct pipe_screen_config *config)
{
   struct pipe_screen *screen = NULL;
   char *render_dev_name = NULL;
   int *gpu_fds = NULL;
   unsigned int n_devices = 0;

   gpu_fds = pipe_loader_get_compatible_render_capable_device_fds(kms_fd, &n_devices);
   if (n_devices == 0) {
      goto out;
   }

   for (unsigned int i = 0; i < n_devices; i++) {
      struct renderonly *ro = CALLOC_STRUCT(renderonly);

      if (!ro)
         goto out;

      ro->kms_fd = kms_fd;
      ro->gpu_fd = os_dupfd_cloexec(gpu_fds[i]);
      if (ro->gpu_fd < 0) {
         FREE(ro);
         goto out;
      }

      render_dev_name = loader_get_kernel_driver_name(ro->gpu_fd);
      if (!render_dev_name) {
         close(ro->gpu_fd);
         FREE(ro);
         goto out;
      }

      ro->destroy = kmsro_ro_destroy;
      util_sparse_array_init(&ro->bo_map, sizeof(struct renderonly_scanout), 64);
      simple_mtx_init(&ro->bo_map_lock, mtx_plain);

      if (strcmp(render_dev_name, "asahi") == 0) {
#if defined(GALLIUM_ASAHI)
         bool use_zink = false;
#if defined(GALLIUM_ZINK)
         char *driver_name = loader_get_driver_for_fd(ro->gpu_fd);
         use_zink = driver_name && strcmp(driver_name, "zink") == 0;
         free(driver_name);
#endif
         if (!use_zink) {
            ro->create_for_resource = renderonly_create_gpu_import_for_resource;
            screen = asahi_drm_screen_create_renderonly(ro->gpu_fd, ro, config);
         }
#endif
      } else if (strcmp(render_dev_name, "gravity") == 0) {
         /* Gravity (Apple9 / G16+) has no native Gallium driver and pairs
          * with Apple DCP via the Zink renderonly path below.
          */
#if !defined(GALLIUM_ZINK)
         ro->destroy(ro);
#endif
      }
      else if (strcmp(render_dev_name, "etnaviv") == 0) {
#if defined(GALLIUM_ETNAVIV)
         ro->create_for_resource = renderonly_create_kms_dumb_buffer_for_resource;
         screen = etna_drm_screen_create_renderonly(ro->gpu_fd, ro, config);
#endif
      } else if (strcmp(render_dev_name, "msm") == 0) {
#if defined(GALLIUM_FREEDRENO)
         ro->create_for_resource = renderonly_create_kms_dumb_buffer_for_resource;
         screen = fd_drm_screen_create_renderonly(ro->gpu_fd, ro, config);
#endif
      } else if (strcmp(render_dev_name, "lima") == 0) {
#if defined(GALLIUM_LIMA)
         ro->create_for_resource = renderonly_create_kms_dumb_buffer_for_resource;
         screen = lima_drm_screen_create_renderonly(ro->gpu_fd, ro, config);
#endif
      } else if (strcmp(render_dev_name, "panfrost") == 0 ||
               strcmp(render_dev_name, "panthor") == 0) {
#if defined(GALLIUM_PANFROST)
         ro->create_for_resource = panfrost_create_kms_dumb_buffer_for_resource;
         screen = panfrost_drm_screen_create_renderonly(ro->gpu_fd, ro, config);
#endif
      } else if (strcmp(render_dev_name, "v3d") == 0) {
#if defined(GALLIUM_V3D)
         ro->create_for_resource = renderonly_create_kms_dumb_buffer_for_resource;
         screen = v3d_drm_screen_create_renderonly(ro->gpu_fd, ro, config);
#endif
      } else if (strcmp(render_dev_name, "vc4") == 0) {
#if defined(GALLIUM_VC4)
         /* Passes the vc4-allocated BO through to the KMS-only DRM device using
         * PRIME buffer sharing.  The VC4 BO must be linear, which the SCANOUT
         * flag on allocation will have ensured.
         */
         ro->create_for_resource = renderonly_create_gpu_import_for_resource;
         screen = vc4_drm_screen_create_renderonly(ro->gpu_fd, ro, config);
#endif
      }

      free(render_dev_name);

#if defined(GALLIUM_ZINK)
      if (!screen) {
         /* Zink allocates renderonly scanout resources from the KMS device
          * before creating the VkImage and imports the exported dma-buf FD
          * with DRM_FORMAT_MOD_LINEAR. On Apple DCP, dumb buffers satisfy
          * DCP's 64-byte pitch, 16 KiB size, and scanout memory requirements.
          */
         ro->create_for_resource = renderonly_create_kms_dumb_buffer_for_resource;
         screen = zink_drm_create_screen_renderonly(ro->gpu_fd, ro, config);
         if (!screen)
            ro->destroy(ro);
      }
#endif

      /* test if the screen is actually graphics render capable */
      if (screen) {
         if (screen->caps.graphics)
            goto out;
         else {
            screen->destroy(screen);
            screen = NULL;
         }
      }
   }

out:
   for (unsigned int i = 0; i < n_devices; i++)
      close(gpu_fds[i]);
   free(gpu_fds);
   return screen;
}
