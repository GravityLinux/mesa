/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "gravity/lib/agx_primitive_count.h"
#include "gravity/lib/agx_apple9.h"

#include "util/macros.h"

#include "util/list.h"
#include "agx_abi.h"
#include "agx_bo.h"
#include "agx_helpers.h"
#include "agx_linker.h"
#include "agx_hw.h"
#include "agx_tilebuffer.h"
#include "libagx_dgc.h"
#include "shader_enums.h"

#include "hk_private.h"
#include "hk_apple9_native_batch.h"
#include "hk_shader.h"
#include "hk_sync.h"

#include "hk_cmd_pool.h"
#include "hk_upload.h"
#include "hk_descriptor_set.h"
#include "hk_image.h"

#include "gravity/lib/agx_nir_lower_vbo.h"
#include "util/u_dynarray.h"
#include "vulkan/vulkan_core.h"

#include "vk_command_buffer.h"

#include <stdio.h>

/* Max distinct attachment images tracked inline per render/CS (8 MSAA color +
 * 8 1x resolve targets + depth + stencil) and max distinct pre-raster read
 * images tracked inline per CS before wildcard fallback. */
#define HK_CS_MAX_WRITTEN_IMAGES    (2 * HK_MAX_RTS + 2)
#define HK_CS_MAX_PRE_RASTER_IMAGES 64

static inline void
hk_add_image_sync_token(uint64_t *ids, uint8_t *count, uint8_t cap,
                        bool *has_alias, bool *wildcard, uint64_t token)
{
   if (token == 0 || *wildcard)
      return;
   if (token == HK_IMAGE_SYNC_WILDCARD) {
      *wildcard = true;
      return;
   }
   if (token & HK_IMAGE_SYNC_ALIAS_FLAG)
      *has_alias = true;
   uint64_t id = token & HK_IMAGE_SYNC_ID_MASK;
   for (unsigned i = 0; i < *count; ++i) {
      if (ids[i] == id)
         return;
   }
   if (*count < cap)
      ids[(*count)++] = id;
   else
      *wildcard = true;
}

/* Occlusion queries active at once, and segment slots per control stream. */
#define HK_MAX_ACTIVE_OCCLUSION_QUERIES 64
#define HK_OCCLUSION_SEGMENTS           512

struct hk_buffer;
struct hk_cmd_bo;
struct hk_cmd_pool;
struct agx_apple9_compute_profile;
struct hk_image_view;
struct hk_push_descriptor_set;
struct hk_shader;
struct hk_linked_shader;
struct agx_usc_builder;
struct vk_shader;

/** Root descriptor table. */
struct hk_root_descriptor_table {
   /* Address of this descriptor itself. Must be first for reflection. */
   uint64_t root_desc_addr;

   /* Descriptor set base addresses. Must follow root_desc_addr to match our
    * push layout.
    */
   uint64_t sets[HK_MAX_SETS];

   union {
      struct {
         uint32_t view_index;
         uint32_t ppp_multisamplectl;
         uint32_t draw_id;
         /* Dynamic clip-space depth mapping coefficient: 0.5 for [-w,w], 0.0 for [0,w]. */
         float clip_z_coeff;

         /* Vertex input state */
         uint32_t attrib_strides[AGX_MAX_VBUFS];

         /* Mask of outputs flowing VS->TCS, VS->GS, or TES->GS . */
         uint64_t vertex_outputs;

         /* Address of vertex param buffer if geom/tess is used, else 0 */
         uint64_t vertex_params;

         /* Address of tessellation param buffer if tessellation used, else 0 */
         uint64_t tess_params;

         /* Address of geometry param buffer if GS is used, else 0 */
         uint64_t geometry_params;

         /* struct libagx_mesh_params of a mesh shader draw */
         uint64_t mesh_params;

         /* Native Apple9 mesh query pointers (struct agx_apple9_mesh_query_params),
          * or 0 when no mesh/task/clipping queries are active. */
         uint64_t native_mesh_queries;

         /* Native Apple9 conditional rendering predicate VA (0 when unpredicated)
          * and inverted flag (0 or 1). */
         uint64_t cond_render_predicate;
         uint32_t cond_render_inverted;

         /* Pipeline statistics queries. This is a base address with flags. */
         uint64_t pipeline_stats;
         VkQueryPipelineStatisticFlags pipeline_stats_flags;

         float blend_constant[4];
         uint16_t no_epilog_discard;
         /* Nonzero if the bound pre-rast producer writes VARYING_SLOT_VIEWPORT. */
         uint16_t producer_writes_viewport;
         uint16_t api_sample_mask;
         /* Nonzero if software polygon-mode POINT supplies facing via FOGC. */
         uint16_t polygon_point_facing;
         uint16_t force_never_in_shader;
         /* Nonzero if depth clamping is enabled (guards early-depth clamp). */
         uint16_t depth_clamp_enable;
         uint16_t provoking;
         /* Rasterized primitive class for per-vertex fragment inputs:
          * 0 triangles, 1 lines, 2 points; bit 2 if the rasterizer's vertex
          * order is the API order rotated (first-provoking fans). */
         uint16_t rasterized_prim;

         /* True if there is an API geometry shader. If false, there may still
          * be a geometry shader in use (notably for transform feedback) but it
          * should not contribute to pipeline statistics.
          */
         uint16_t api_gs;
         /* log2(rasterization_samples) for dynamic MSAA sysvals. */
         uint16_t samples_log2;

         uint16_t rasterization_stream;
         uint16_t _pad6;

         /* Fragment depth exports clamp to this range: viewport 0's depth
          * range, or the user range, with depth clamping; [0, 1] without.
          */
         float depth_clamp[2];

         /* Mapping from varying slots written by the last vertex stage to UVS
          * indices. This mapping must be compatible with the fragment shader.
          */
         uint8_t uvs_index[VARYING_SLOT_MAX];
      } draw;
      struct {
         uint64_t group_count_addr;
         uint32_t base_group[3];
      } cs;
   };

   /* Client push constants */
   uint8_t push[HK_MAX_PUSH_SIZE];

   /* Start index in dynamic_buffers where each set starts */
   uint8_t set_dynamic_buffer_start[HK_MAX_SETS];

   /* Dynamic buffer bindings. Table-free roots stop after the slots in use. */
   struct hk_buffer_address dynamic_buffers[HK_MAX_DYNAMIC_BUFFERS];

   /* Optional tail: read-only shader data, indexed by API stage (including
    * emulated stages). Keeping it last preserves the existing layout and
    * upload size of every program without constant tables, including those
    * using dynamic descriptors.
    */
   uint64_t constant_data[MESA_SHADER_MESH_STAGES];
};

/* Bumped whenever hk_root_descriptor_table offsets change: compiled shaders
 * bake them, so pipeline and disk cache keys include it. */
#define HK_ROOT_LAYOUT_VERSION 8

/* helper macro for computing root descriptor byte offsets */
#define hk_root_descriptor_offset(member)                                      \
   offsetof(struct hk_root_descriptor_table, member)

struct hk_descriptor_state {
   bool root_dirty;
   struct hk_root_descriptor_table root;

   /* VK_EXT_descriptor_buffer: bound buffer addresses, indexed by
    * vkCmdSetDescriptorBufferOffsets bufferIndices. */
   uint64_t descriptor_buffers[HK_MAX_SETS];
   /* Sets bound from descriptor memory rather than a set object or push
    * descriptors. */
   uint32_t descriptor_buffer_sets;

   /* Last uploaded root (self-address normalized to 0) and its GPU address.
    * An identical root reuses the upload instead of hashing into the
    * per-command-buffer upload cache. Zeroed with the rest of the state on
    * reset, i.e. whenever the upload pool is. */
   /* Dynamic buffer slots bound since the last reset: roots are uploaded up
    * to the end of these. */
   uint32_t root_dynamic_count;
   /* Nonzero constant-data pointers, maintained on shader binds. */
   uint32_t root_constant_stages;

   bool root_last_valid;
   uint32_t root_last_size;
   uint64_t root_last_gpu;
   uint64_t root_last_push_mask;
   struct hk_root_descriptor_table root_last;

   /* Last direct-dispatch group count upload, reused for identical counts so
    * the root (which holds its address) stays comparable across dispatches. */
   bool group_count_last_valid;
   uint32_t group_count_last[3];
   uint64_t group_count_last_addr;

   uint32_t set_sizes[HK_MAX_SETS];
   struct hk_descriptor_set *sets[HK_MAX_SETS];

   struct hk_push_descriptor_set *push[HK_MAX_SETS];
   uint32_t push_dirty;
   /* Sets currently bound via vkCmdPushDescriptorSet* (as opposed to a set
    * object or descriptor memory). */
   uint32_t push_bound_sets;
};

static inline size_t
hk_descriptor_root_size(const struct hk_descriptor_state *desc)
{
   assert(!(desc->root_constant_stages &
            ~BITFIELD_MASK(ARRAY_SIZE(desc->root.constant_data))));
   if (desc->root_constant_stages)
      return hk_root_descriptor_offset(constant_data) +
             util_last_bit(desc->root_constant_stages) * sizeof(uint64_t);

   return hk_root_descriptor_offset(dynamic_buffers) +
          desc->root_dynamic_count * sizeof(struct hk_buffer_address);
}


struct hk_attachment {
   VkFormat vk_format;
   struct hk_image_view *iview;

   VkImageLayout image_layout;
   VkAttachmentLoadOp load_op;
   VkAttachmentStoreOp store_op;
   bool feedback_loop_enable;

   VkResolveModeFlagBits resolve_mode;
   struct hk_image_view *resolve_iview;
   VkRenderingAttachmentFlagsKHR flags;

   bool clear;
   uint32_t clear_colour[4];
};

struct hk_bg_eot {
   uint64_t usc;
};

struct hk_render_registers {
   uint32_t width, height, layers;
   uint32_t zls_width, zls_height;
   uint32_t isp_bgobjdepth;
   uint32_t isp_bgobjvals;
   struct agx_zls_control_packed zls_control, zls_control_partial;
   bool process_empty_tiles;
   enum u_tristate dbias_is_int;

   struct {
      uint32_t dimensions;
      uint64_t buffer, meta;
      uint32_t stride, meta_stride;
   } depth;

   struct {
      uint64_t buffer, meta;
      uint32_t stride, meta_stride;
   } stencil;

   struct {
      struct hk_bg_eot main;
      struct hk_bg_eot partial;
   } bg;

   struct {
      struct hk_bg_eot main;
      struct hk_bg_eot partial;
   } eot;
};

/* Per-attachment component bitmask for inter-CB VDM WAR/RAW hazard tracking:
 *  - bits [4*i .. 4*i+3]: RGBA components of color attachment i (0..HK_MAX_RTS-1)
 *  - bit 32: depth attachment
 *  - bit 33: stencil attachment
 */
static_assert(HK_MAX_RTS <= 8, "color attachment component masks fit in 32 bits");
#define HK_ATT_COLOR_MASK(i, comps) (((uint64_t)((comps) & 0xfu)) << ((i) * 4u))
#define HK_ATT_COLOR_ALL_BITS       0xffffffffull
#define HK_ATT_DEPTH_BIT            BITFIELD64_BIT(32)
#define HK_ATT_STENCIL_BIT          BITFIELD64_BIT(33)

struct hk_inter_att_classify {
   /* Non-read-only shader-readable attachments whose layout unconditionally
    * permits sampling/local-read (non-GENERAL sampleable layouts such as
    * RENDERING_LOCAL_READ / ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT /
    * SHARED_PRESENT_KHR, or GENERAL with feedbackLoopEnable / LOAD_OP_NONE). */
   uint64_t always_sample_mask;
   /* Non-read-only shader-readable attachments in VK_IMAGE_LAYOUT_GENERAL
    * (without feedbackLoopEnable / LOAD_OP_NONE). */
   uint64_t general_sample_mask;
   /* Subset of general_sample_mask with VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT. */
   uint64_t general_input_mask;
   /* Attachments written by loadOp (CLEAR/DONT_CARE) or storeOp (DONT_CARE). */
   uint64_t initial_written_any;
   /* Attachments unconditionally cleared across renderArea before draws
    * (non-resuming LOAD_OP_CLEAR). */
   uint64_t initial_written_full;
   /* Any non-read-only attachment has a sampleable layout and shader-readable
    * image usage (requires identical renderArea across inter-CB merges). */
   bool has_sampleable_layout;
   /* Any non-read-only attachment may alias another VkImage/VkBuffer. */
   bool att_aliased;
};

struct hk_rendering_state {
   /* Stages that may depend on the open render this pass continued. */
   VkPipelineStageFlags2 merge_reach;
   /* Colour attachments this render pass stores (bit per attachment). */
   uint32_t store_mask;
   /* Depth/stencil aspects whose stores must survive a merged pass. */
   uint8_t ds_store_mask;
   uint8_t ds_read_only;
   /* An attachment is in a layout that also allows shader access (GENERAL
    * or a feedback loop): passes may read it as a texture. */
   bool feedback;
   /* Aspects for which an earlier draw in the current render ran with dynamic
    * or pipeline feedback loops enabled; prevents a later write after feedback
    * is disabled from installing compressed stores in the same render. */
   VkImageAspectFlags feedback_read_aspects;

   /* Depth and stencil loads of a merged or suspend/resume chain in one
    * hardware render: those of its first render pass. */
   bool chain_load[2];
   /* This render pass resumed a suspended one in its render. */
   bool resumed;
   /* A stored colour attachment is linear, so buffers aliasing its memory
    * can observe the render's writes (hk_queue's tiling-wait elision). */
   bool linear_store;
   /* A stored colour or depth/stencil attachment may be read as an image
    * (sampled, storage, input attachment, aliased, sparse, external, or
    * linear) by a later render's pre-rasterization shaders. */
   bool image_store;
   uint64_t written_image_ids[HK_CS_MAX_WRITTEN_IMAGES];
   uint8_t written_image_count;
   bool written_image_alias;
   bool written_image_wildcard;
   /* Feedback stores stay raw until the end of this render instance. */
   uint8_t raw_color_mask;
   /* Depth (bit 0) / stencil (bit 1) planes kept raw in ZLS. */
   uint8_t raw_ds_mask;
   /* Attachments that currently emit neither main nor partial stores (read-only
    * layout without clear, or unwritten deferred STORE_OP_NONE / sampleable
    * compressed feedback candidates). store_none_* tracks the subset that must
    * be promoted if a draw or CmdClearAttachments writes them.
    */
   uint8_t no_store_color_mask;
   uint8_t store_none_color_mask;
   uint8_t no_store_ds_mask;
   uint8_t store_none_ds_mask;

   VkRenderingFlagBits flags;

   VkRect2D area;
   uint32_t layer_count;
   uint32_t view_mask;

   uint32_t color_att_count;
   struct hk_attachment color_att[HK_MAX_RTS];
   struct hk_attachment depth_att;
   struct hk_attachment stencil_att;

   /* Immutable inputs shared by this render's background/store helpers. */
   uint64_t apple9_arguments, apple9_sysvals;

   struct agx_tilebuffer_layout tilebuffer;
   struct hk_render_registers cr;

   /* Control streams other than the last store depth/stencil for the next
    * one to load. The last control stream honours the store operations:
    * zls_last if it is also the first (cs->is_first_cs), zls_partial_last
    * otherwise. */
   struct agx_zls_control_packed zls_last, zls_partial_last;

   /* Partial renderArea was 32x32 tile-aligned, so BG/ZLS elided RAM loads. */
   bool elided_partial_load;

   /* Per-component inter-CB VDM merge WAR/RAW classification for this pass. */
   uint64_t always_sample_mask;
   uint64_t general_sample_mask;
   uint64_t general_input_mask;
   uint64_t att_written_init;
   uint64_t clear_written_full_mask;
   bool has_sampleable_layout;
   bool unaligned_sampleable;
   bool att_aliased;

   /* Color attachments resolved directly in EOT via 1x BLOCK_IMAGE_STORE. */
   uint8_t hw_resolve_mask;
   uint8_t hw_resolve_sample0_mask;

   /* Attachments (0..HK_MAX_RTS-1 color, HK_MAX_RTS depth, HK_MAX_RTS+1
    * stencil) whose pending compressed UNDEFINED metadata init was satisfied
    * by this pass's full-screen LOAD_OP_CLEAR + STORE_OP_STORE; preserved if
    * a drawless pass is re-deferred into pending_clears. */
   uint16_t meta_init_cancelled_mask;
};

struct hk_index_buffer_state {
   struct hk_addr_range buffer;
   enum agx_index_size size;
   uint32_t restart;
};

/* Dirty tracking bits for state not tracked by vk_dynamic_graphics_state or
 * shaders_dirty.
 */
enum hk_dirty {
   HK_DIRTY_VB = BITFIELD_BIT(0),
   HK_DIRTY_OCCLUSION = BITFIELD_BIT(1),
   HK_DIRTY_PROVOKING = BITFIELD_BIT(2),
   HK_DIRTY_VARYINGS = BITFIELD_BIT(3),
};

struct hk_graphics_state {
   struct hk_rendering_state render;
   struct hk_descriptor_state descriptors;

   enum hk_dirty dirty;

   uint64_t root;
   uint64_t draw_params;

   uint32_t shaders_dirty;
   struct hk_api_shader *shaders[MESA_SHADER_MESH + 1];

   uint32_t render_gen;

   /* The current draw is a last-provoking fan unrolled to triangles. */
   bool apple9_fan_unrolled;
   /* The bound vertex shader writes barycentric weights for this draw, a
    * non-indexed triangle list, without the passthrough geometry shader. */
   bool apple9_weights_by_vs;
   /* The bound passthrough geometry shader continues line stipple, see
    * hk_apple9_line_stipple_gs. */
   bool apple9_stipple_gs;
   /* The bound passthrough geometry shader draws polygon points. */
   bool apple9_polygon_points;

   /* Vertex buffers */
   struct hk_addr_range vb[AGX_MAX_VBUFS];

   /* Transform feedback buffers */
   struct hk_addr_range xfb[4];

   /* Is transform feedback enabled? */
   bool xfb_enabled;

   /* Internal transform feedback offset vec4.
    *
    * TODO: Strictly could be global.
    */
   uint64_t xfb_offsets;

   /* Pointer to the GPU memory backing active transform feedback queries,
    * per-stream. Zero if no query is bound.
    */
   uint64_t xfb_query[4];

   /* GPU counters of active primitives generated queries, per stream. They
    * count the primitives of the passthrough or API geometry stage. */
   uint64_t pg_query[4];

   /* Mesh primitives generated query */
   uint64_t mesh_pg_query;

   /* Input assembly statistics of direct draws not yet added to the
    * counters at addr: vertices (IA vertices and VS invocations), primitives
    * (IA primitives) and clipper primitives (clipping invocations and
    * primitives, which geometry and tessellation count themselves). See
    * hk_flush_ia_stats. */
   struct hk_ia_stats {
      uint64_t addr[5];
      uint32_t vertices, prims, clipped;
   } ia_stats;

   /* Apple9 packed sample positions of the current draw. */
   uint32_t apple9_sample_positions;
   /* The runtime sysval block of the last draw and the per-draw inputs it
    * was built from, see hk_apple9_upload_textures. */
   uint64_t apple9_sysvals;
   float apple9_sysvals_blend_constants[4];
   uint32_t apple9_sysvals_color_write_enables;
   uint32_t apple9_sysvals_positions;
   bool apple9_sysvals_first_fan;
   uint32_t apple9_sysvals_line_stipple;
   uint32_t apple9_sysvals_samples_log2;
   uint32_t apple9_sysvals_api_sample_mask;
   uint32_t apple9_sysvals_depth_clamp_enable;
   float apple9_sysvals_depth_clamp_range[2];
   uint32_t apple9_sysvals_force_never;
   struct agx_apple9_polygon_point_params apple9_sysvals_polygon_points;
   float apple9_sysvals_viewports[HK_MAX_VIEWPORTS][4];

   /* Attachment metadata is immutable command-pool data. Keep its compact
    * input key outside render state so identical later renders can share it. */
   uint64_t apple9_render_sysvals;
   uint32_t apple9_render_dimensions[HK_MAX_RTS][5];

   struct hk_index_buffer_state index;
   enum agx_primitive topology;
   enum agx_object_type object_type;

   /* Provoking vertex 0, 1, or 2. Usually 0 or 2 for FIRST/LAST. 1 can only be
    * set for tri fans.
    */
   uint8_t provoking;

   struct {
      /* Mode and hardware index the next draws use. */
      enum agx_visibility_mode mode;
      uint16_t index;

      /* Several occlusion queries may be active at once (vkd3d-proton's
       * virtual queries rely on it), but a draw counts into one visibility
       * slot. Draws therefore count into a per-render segment slot, and each
       * segment is added into every query active while it counted (see
       * hk_occlusion_prepare_draw). A new segment starts whenever the active
       * set changes or a new control stream begins.
       */
      bool segment_dirty;
      bool paused;
      enum agx_visibility_mode segment_mode;
      unsigned active_count;
      struct {
         uint64_t report;
         bool precise;
      } active[HK_MAX_ACTIVE_OCCLUSION_QUERIES];
   } occlusion;

   /* Fast linked shader data structures */
   uint64_t varyings;

   /* Tessellation state */
   struct {
      uint64_t out_draws;
      uint64_t grids;
      struct hk_tess_info info;
      enum mesa_prim prim;
   } tess;

   /* Needed by vk_command_buffer::dynamic_graphics_state */
   struct vk_vertex_input_state _dynamic_vi;
   struct vk_sample_locations_state _dynamic_sl;
};

struct hk_compute_state {
   struct hk_descriptor_state descriptors;
   struct hk_api_shader *shader;
};

/*
 * Represents a firmware timestamp request.  Handle is a kernel timestamp object
 * handle, not a GEM handle.
 *
 * The kernel/firmware uses the handle/offset_B to write. We use the address to
 * read the results back. We could deduplicate this, but this is convenient.
 */
struct agx_timestamp_req {
   uint64_t addr;
   uint32_t handle;
   uint32_t offset_B;
};

/*
 * hk_cs represents a single control stream, to be enqueued either to the
 * CDM or VDM for compute/3D respectively.
 */
enum hk_cs_type {
   HK_CS_CDM,
   HK_CS_VDM,
};

/* Why a control stream ended (HK_TIMELINE_FILE per-command records). */
enum hk_cs_end {
   HK_CS_END_UNKNOWN = 0,
   HK_CS_END_CMDBUF = 1,      /* vkEndCommandBuffer */
   HK_CS_END_RENDER_PASS = 2, /* vkCmdEndRendering */
   HK_CS_END_BARRIER = 3,     /* pipeline barrier that split the stream */
   HK_CS_END_EVENT = 4,       /* set/reset/wait event */
   HK_CS_END_QUERY = 5,       /* timestamp or occlusion segment */
   HK_CS_END_RENDER_SPLIT = 6,/* scissor/bias/state overflow, render split */
   HK_CS_END_BEGIN_RENDER = 7,/* compute ended by vkCmdBeginRendering */
   HK_CS_END_PASS_SPLIT = 8,  /* HK_GPU_PASS_SPLIT */
};

/* Identity of a render pass's attachments, for render-pass merging. */
struct hk_render_merge_key {
   const struct vk_image *image[HK_MAX_RTS + 2];
   uint32_t level[HK_MAX_RTS + 2];
   uint32_t layer[HK_MAX_RTS + 2];
   VkFormat format[HK_MAX_RTS + 2];
   /* Conservatively require identical depth/stencil render areas. */
   VkRect2D ds_area;
   uint8_t ds_read_only;
   uint32_t color_count, layer_count, view_mask;
};

struct hk_ppp_index_patch {
   uint32_t *word;
   uint32_t orig_val;
};

struct hk_cs {
   struct list_head node;

   /* GPU pass attribution (diagnostic): first shader, its grid, and count. */
   uint64_t pass_code;
   uint32_t pass_grid[3];
   uint32_t pass_count;

   /* Explicit cmd->sync_scope active when this stream was created (0 for normal
    * graphics/compute streams), so hk_optimize_empty_vdm() preserves meta
    * scopes while lowering ordinary drawless renders in HK_SYNC_FRAGMENT.
    */
   unsigned render_sync_scope;
   /* Render merging: a draw of this stream writes application memory, and an
    * image barrier was hoisted ahead of this stream (hk_cmd_sync_barrier). */
   bool merge_writes, merge_hoisted;
   /* An attachment barrier was moved ahead of this render to keep it open.
    * Its fragment dependency must also follow the render when it closes.
    */
   bool merge_attachment_barrier;
   /* One of those moved attachment barriers targeted FRAGMENT_SHADER (not
    * strictly attachment stages), so the trailing barrier must not be marked
    * att_only.
    */
   bool merge_attachment_non_att;
   /* Destination sync domains of any hoisted image barrier whose source scope
    * intersects this render; preserved after the render when it closes.
    */
   unsigned merge_hoisted_dst;

   /* enum hk_pre_raster_reads of the stream's draws: what their
    * pre-rasterization stages read (hk_queue's tiling-wait elision). */
   uint8_t pre_raster_reads;
   /* A draw's pre-rasterization stage writes application memory (stores,
    * atomics, XFB): a fragment-read -> pre-raster-write WAR barrier must wait
    * before tiling. */
   bool pre_raster_writes;
   /* A draw of this stream updates internal driver query-pool counters via
    * atomics (fragment or pre-raster). Query-pool BOs are private and never
    * read by application graphics shaders, so these do not participate in
    * application write tracking (merge_writes/pre_raster_writes/tiling-wait
    * elision); CDM copy/reset/availability dispatches synchronize via
    * HK_SYNC_GRAPHICS -> CDM. */
   bool writes_query_stats;
   bool pre_raster_writes_query_stats;
   /* The stream's render stores a linear colour attachment. */
   bool linear_store;
   /* The stream's render stores an attachment that may be read as an image. */
   bool image_store;
   uint64_t written_image_ids[HK_CS_MAX_WRITTEN_IMAGES];
   uint8_t written_image_count;
   bool written_image_alias;
   bool written_image_wildcard;
   /* Exact pre-raster image sync IDs bound to draws of this stream when
    * pre_raster_images_tracked is true and pre_raster_image_wildcard is false. */
   uint64_t pre_raster_image_ids[HK_CS_MAX_PRE_RASTER_IMAGES];
   uint8_t pre_raster_image_count;
   bool pre_raster_images_tracked;
   bool pre_raster_reads_alias_image;
   bool pre_raster_image_wildcard;

   /* The stream contains at least one native object/mesh dispatch and is
    * submitted with DRM_ASAHI_RENDER_NATIVE_MESH (opaque VDM stream; ordinary
    * and native draws may appear in any order subject to hardware invariants
    * in hk_apple9_native_stream_admits). */
   bool apple9_native_mesh;
   /* Native dispatches (blocks) in the stream. */
   unsigned apple9_native_dispatches;
   /* Estimated binned primitives of the stream's native render (blocks
    * and the ordinary draws between them), and whether any native block in
    * this render is subject to the conservative TVB primitive cap. */
   uint64_t apple9_native_primitives;
   bool apple9_native_bounded_prims;
   /* Cumulative 16-byte rows of the 64 KiB mesh output ring used by native
    * blocks in this render, running GCD of wrap-safe strides (0: none yet or
    * incompatible), worst-case single-WG live rows, whether every native block
    * shares one constant stride, and whether any block is ring-limited. */
   uint64_t apple9_native_ring_rows;
   uint32_t apple9_native_ring_stride_gcd;
   uint32_t apple9_native_ring_max_live_rows;
   bool apple9_native_ring_stride_constant;
   bool apple9_native_ring_limited;
   /* PPP state of the stream's last native block, for blocks that update
    * only what changed (enabled by default in native streams; any non-native
    * draw clears it). */
   bool apple9_ppp_valid;
   uint16_t apple9_ppp_size;
   /* Its viewport block's offset and words: records of the same size can
    * place it differently. */
   uint16_t apple9_ppp_viewport_offset, apple9_ppp_viewport_words;
   uint8_t apple9_ppp_last[AGX_APPLE9_PPP_RECORD_MAX];

   /* enum hk_cs_end, and whether an hk meta operation created the stream. */
   uint8_t end_reason;
   bool meta;
   bool feedback_decompression, feedback_color;

   /* Parent command buffer. Convenience. */
   struct hk_cmd_buffer *cmd;

   /* Data master */
   enum hk_cs_type type;

   uint32_t sync_id;
   unsigned sync_stages;
   /* The whole pre-graphics stream is ordered at its render's first event. */
   bool sync_before_gfx;
   /* The post-graphics stream is ordered when its render closes, avoiding
    * interleaved sync events with subsequent draws in the same render. */
   bool sync_after_gfx;
   bool cdm_dirty;

   /* The last dispatch ended with the compute-only barrier: later compute
    * dispatches are ordered after it, but anything else (indirect grid
    * fetches, the stream end, non-Apple9 launches) needs a full flush first.
    * cdm_dirty stays set so those paths flush.
    */
   bool cdm_compute_barrier;

   /* The stream's final full flush, emitted when it ended. Merging the next
    * CDM stream of the command buffer into this one turns it into a junction
    * between dispatches of one firmware command.
    */
   uint32_t *end_flush;

   /* An indirect grid was fetched before the stream's first full flush, so
    * the junction in front of it must remain a full flush.
    */
   bool head_flushed, head_indirect;

   /* Address of the root control stream for the job */
   uint64_t addr;

   /* Fat pointer to the start of the current chunk of the control stream */
   struct agx_ptr chunk;

   /* Start pointer of the root control stream */
   void *start;

   /* Size of the root allocation, retained when continuation blocks are added. */
   size_t root_size;

   /* Occlusion segment slots for this graphics control stream, allocated on
    * the first counting draw, and the number used so far. */
   uint64_t occlusion_base;
   uint32_t occlusion_segments;

   /* Current pointer within the control stream */
   void *current;

   /* End pointer of the current chunk of the control stream */
   void *end;

   /* Whether there is more than just the root chunk */
   bool stream_linked;

   /* Immediate writes, type libagx_imm_write. These all happen in parallel at
    * the end of the control stream. This accelerates queries. Implies CDM.
    */
   struct util_dynarray imm_writes;

   /* Statistics */
   struct {
      uint32_t calls, cmds, flushes, merged;
   } stats;

   /* Timestamp writes. Currently just compute end / fragment end. We could
    * flesh this out later if we want finer info. (We will, but it's not
    * required for conformance.)
    */
   struct {
      struct agx_timestamp_req end;
   } timestamp;

   /* Remaining state is for graphics only, ignored for compute */
   /* First graphics control stream of its render pass (or merged/resumed
    * chain); retains initial clears/loads instead of partial reload. */
   bool is_first_cs;
   uint8_t primitive_count; /* Saturated at AGX_PRIMITIVE_COUNT_UNKNOWN. */
   struct agx_tilebuffer_layout tib;

   struct util_dynarray scissor, depth_bias;
   /* Patchable Apple9 PPP scissor/depth-bias index words (record + 0xf4)
    * recorded in host RAM for submit-time cross-CB table relocation and
    * resubmit restoration without reading back GPU BOs. */
   struct util_dynarray ppp_index_patches;
   bool ppp_patches_oom;
   bool inter_patched_ppp;
   uint64_t uploaded_scissor, uploaded_zbias;

   /* We can only set ppp_multisamplectl once per batch. has_sample_locations
    * tracks if we've committed to a set of sample locations yet. vk_meta
    * operations do not set has_sample_locations since they don't care and it
    * would interfere with the app-provided samples.
    *
    */
   bool has_sample_locations;
   uint32_t ppp_multisamplectl;

   struct hk_render_registers cr;

   bool inter_patched_jump;
   bool inter_merge_no_clear;
   bool inter_merge_end_ok;
   bool inter_elided_partial_load;
   /* Per-attachment component bitmasks (HK_ATT_*) of attachment components
    * that draws in this stream may legally sample from DRAM in fragment
    * shaders (inter_att_may_sample) and attachment components written by
    * clears/draws/ops in this stream (inter_att_written), plus whether any
    * non-read-only attachment uses a sampleable layout (requiring identical
    * renderArea across inter-CB merges), whether intra-CB merges mixed
    * distinct renderAreas, or whether any attachment may alias memory. */
   uint64_t inter_att_may_sample;
   uint64_t inter_att_written;
   bool inter_att_sampleable_layout;
   bool inter_area_mixed;
   bool inter_att_aliased;
   uint32_t inter_store_mask;
   uint8_t inter_ds_store_mask;
   uint8_t inter_raw_color_mask;
   uint8_t inter_raw_ds_mask;
   uint8_t inter_no_store_color_mask;
   uint8_t inter_no_store_ds_mask;
   VkRect2D inter_area;
   struct hk_render_merge_key inter_key;

   /* Active restart index if one is set. Zero if there is no restart index set
    * yet, since Vulkan does not allow zero restart indices (unlike OpenGL).
    * This is used in place of dirty tracking, because dirty tracking
    * restart indices is complicated and just checking the saved value is cheap.
    */
   uint32_t restart_index;

   /* HK_TIMELINE_FILE (TL_RENDER_INFO): what this render stream targets. */
   struct {
      uint64_t color0, depth;          /* image identity */
      uint32_t area;                   /* width | height << 16 */
      uint32_t view;                   /* base mip | base layer << 8 | layers << 20 */
      uint32_t color0_format, depth_format;
      uint8_t color_count, samples;
      /* bit 0 colour-0 cleared, 1 depth cleared, 2 colour-0 compressed,
       * 3 colour-0 storage usage, 4 depth compressed */
      uint8_t clears;
   } diag;
};

void hk_cmd_record_narrow_cdm_barrier(struct hk_cmd_buffer *cmd,
                                      uint32_t *word);
void hk_cmd_upgrade_narrow_cdm_barriers(struct hk_cmd_buffer *cmd,
                                        const struct hk_device *dev);

/*
 * Helper to merge two compute control streams, concatenating the second control
 * stream to the first one. Must sync with hk_cs.
 */
static inline bool
hk_apple9_va_alias_uses_0x170(const struct hk_device *dev)
{
   /* Silicon-proven on T8132/G16G (T10e/T10f): 0x60000170 (0x60000160 | BIT(4))
    * drains virtually-tagged compute caches across fixed-mapping VA aliases.
    * Keep the full flush for sparse residency / RO-shadow / sparse-rebind
    * aliases (where freshly rebound sparse pages need additional invalidate
    * bits beyond BIT(4)) and on chips where cross-VA ordering is not probed. */
   return dev->dev.chip == AGX_CHIP_G16G &&
          !hk_device_needs_sparse_cdm_full_flush(dev);
}

static inline uint32_t
hk_apple9_va_alias_barrier_word(const struct hk_device *dev)
{
   if (hk_apple9_va_alias_uses_0x170(dev))
      return 0x60000170u;
   uint32_t full;
   agx_cdm_barrier(&full, dev->dev.chip);
   return full;
}

static inline void
hk_cs_merge_cdm(struct hk_cs *a, const struct hk_cs *b,
                const struct hk_device *dev)
{
   assert(a->type == HK_CS_CDM && b->type == HK_CS_CDM);
   assert(a->cmd == b->cmd);
   assert(!a->timestamp.end.handle);

   /* On G16 the compute-only barrier orders every same-VA shader-to-shader
    * dependency and makes its writes visible, so a junction followed by
    * compute in the same firmware command needs no drain. Consumers outside
    * it run in later commands, behind the merged stream's own final flush, so
    * b must end in one: a stream with nothing to flush (e.g. holding only a
    * compute timestamp) would leave the narrowed junction as the last flush,
    * and without the drain the end timestamp never lands. The CDM fetches
    * indirect grids itself, and cross-VA aliases of the same physical memory
    * need the bit-4 cache drain on G16G fixed-mapping aliases (or full flush
    * for sparse page rebinds / RO shadow / other chips) because Apple9's
    * shader cache is virtually tagged.
    */
   if (a->end_flush && b->end_flush &&
       (uint8_t *)a->end_flush + AGX_CDM_BARRIER_LENGTH == a->current &&
       !b->head_indirect && dev->dev.chip == AGX_CHIP_G16G) {
      if (hk_device_has_va_alias(dev)) {
         const uint32_t word = hk_apple9_va_alias_barrier_word(dev);
         *a->end_flush = word;
         if (word == 0x60000170u)
            hk_cmd_record_narrow_cdm_barrier(a->cmd, a->end_flush);
      } else {
         *a->end_flush = 0x60000160;
         hk_cmd_record_narrow_cdm_barrier(a->cmd, a->end_flush);
      }
   }

   agx_cdm_jump(a->current, b->addr);
   a->chunk = b->chunk;
   a->current = b->current;
   a->end = b->end;
   a->stream_linked = true;
   a->end_flush = b->end_flush;

   a->timestamp = b->timestamp;

   a->stats.calls += b->stats.calls;
   a->stats.cmds += b->stats.cmds;
   a->stats.flushes += b->stats.flushes;
   a->stats.merged++;
}

struct hk_uploader {
   /** List of hk_cmd_bo */
   struct list_head bos;

   struct hk_upload_chunk chunks[HK_UPLOAD_CHUNKS];
};

#define HK_TESS_BATCH_LANES 5

/* Most batched tessellated draws folded into one flush */
#define HK_TESS_FOLD_MAX_DRAWS 256

/* A batched tessellated draw whose libagx passes are folded with those of
 * the other draws in its batch (see tess_batch in struct hk_cmd_buffer).
 */
struct hk_tess_fold {
   uint64_t params;
   uint32_t nr_patches;
   enum tess_primitive_mode prim;
};

enum hk_upload_last {
   HK_UPLOAD_LAST_DRAW_PARAMS,
   HK_UPLOAD_LAST_VERTEX_BUFFERS,
   HK_UPLOAD_LAST_VERTEX_TABLE,
   HK_UPLOAD_LAST_FRAGMENT_TABLE,
   HK_UPLOAD_LAST_RENDER_PARAMS,
   HK_UPLOAD_LAST_COUNT,
};

/* Barriers postponed while an empty render may supply a later load clear. */
struct hk_empty_barrier {
   VkPipelineStageFlags2 src, dst;
   VkAccessFlags2 src_access, dst_access;
   uint32_t group;
};

/* RT -> SRV image barriers deferred on an open merge_cs in case an immediate
 * SRV -> RT transition cancels the round-trip with zero intervening GPU work.
 * Any uncancelled entry flushes merge_cs and replays before the next GPU
 * command or non-matching barrier. */
struct hk_deferred_rt_barrier {
   struct hk_image *image;
   VkImageAspectFlags aspects;
   uint32_t base_level;
   uint32_t level_count;
   uint32_t base_layer;
   uint32_t layer_count;
   VkImageLayout old_layout;
   VkImageLayout new_layout;
   VkPipelineStageFlags2 src, dst;
   VkAccessFlags2 src_access, dst_access;
   uint32_t group;
};

struct hk_cmd_buffer {
   struct vk_command_buffer vk;

   struct {
      struct hk_graphics_state gfx;
      struct hk_compute_state cs;

      /* VK_EXT_conditional_rendering: draws, dispatches and attachment
       * clears run only when the 32-bit predicate is non-zero (zero if
       * inverted). Meta operations other than clears are unpredicated.
       */
      struct {
         uint64_t predicate;
         bool active, inverted, meta;
      } cond_render;
   } state;

   struct hk_uploader uploader[HK_CMD_POOL_COUNT];

   /* Per-draw tables whose contents usually change from one draw to the next
    * (they carry the root address): the last upload of each kind, reused only
    * when the next is identical, see hk_pool_upload_last. */
   struct hk_upload_last_entry {
      uint64_t gpu;
      uint32_t size;
      /* The largest table: vertex buffers or a stage's resource table. */
      uint8_t data[MAX2(AGX_MAX_VBUFS * 32,
                        AGX_APPLE9_MAX_GRAPHICS_BUFFERS * sizeof(uint64_t))];
   } upload_last[HK_UPLOAD_LAST_COUNT];

   /* The current and previous Apple9 draw records, alternating: a draw
    * compares against the previous draw in the same graphics control stream,
    * so an unchanged launch, coefficient table or PPP record is reused
    * without hashing. Records are allocated per control stream (batch). */
   struct agx_apple9_uniform_draw apple9_draw[2];
   unsigned apple9_draw_current;
   /* Estimated binned primitives of the draw being recorded, for the native
    * render bound (hk_apple9_native_stream_admits); UINT64_MAX: unknown. */
   uint64_t apple9_draw_primitives;
   /* Hardware 64 KiB mesh output ring rows of the native draw being recorded,
    * the GCD of its wrap-safe strides (0 when bounded/unknown), its worst-case
    * single-WG live rows, whether every WG uses one constant stride, whether it
    * is ring-limited, and whether it is exempt from the conservative 1M TVB cap. */
   uint64_t apple9_draw_ring_rows;
   uint32_t apple9_draw_ring_stride_gcd;
   uint32_t apple9_draw_ring_live_rows;
   bool apple9_draw_ring_stride_constant;
   bool apple9_draw_ring_limited;
   bool apple9_draw_unbounded_prims;
   struct hk_cs *apple9_prev_cs;

   /* Prepared ordinary draw state. Dynamic/shader/vertex state dirties this
    * cache; root descriptor changes only need new resource tables/launches.
    * The command buffer owns the referenced immutable uploads. */
   struct {
      bool valid;
      uint32_t render_gen;
      uint32_t first_vertex, base_instance;
      struct agx_apple9_render_pipeline pipeline;
      struct hk_shader *fragment;
      uint64_t buffers[2][AGX_APPLE9_MAX_GRAPHICS_BUFFERS];
   } apple9_draw_state;

   /* The last linked Apple9 (vertex, fragment) pair, by program id: shader
    * objects pair stages only at draw time, so link once per change. */
   struct agx_apple9_render_pipeline apple9_linked;
   /* Stage-derived PPP bytes of apple9_linked (agx_apple9_build_ppp_static). */
   uint8_t apple9_ppp_static[AGX_APPLE9_PPP_STATIC_SIZE];
   uint64_t apple9_linked_id[2];

   /* Derived vertex/fragment stages when linked with a prolog/epilog. */
   struct agx_apple9_render_stage apple9_linked_vs;
   struct agx_apple9_render_stage apple9_linked_fs;

   /* The null fragment stage carrying the vertex stage's varying layout,
    * for the vertex program apple9_null_fs_vertex_id. */
   struct agx_apple9_render_stage apple9_null_fs;
   uint64_t apple9_null_fs_vertex_id;
   bool apple9_null_fs_trivial;

   /* List of all recorded control streams */
   struct list_head control_streams;

   /* Immutable after recording; resolved afresh for every queue submission. */
   struct util_dynarray sync_events;
   struct util_dynarray sync_remap;
   /* First event for each stable stream ID, or HK_SYNC_NONE until work is
    * recorded. Reordering updates only the affected event range. */
   struct util_dynarray sync_first_event;
   uint32_t sync_next_group;
   unsigned sync_scope;
   unsigned sync_render_stages;
   bool sync_render_continuation;
   /* A graphics/transfer write -> HOST_READ dependency needs device-to-host flush. */
   bool render_host_flush_required;
   bool simultaneous_use;
   uint32_t submit_count;
   bool sync_fallback;
   bool api_dispatch;
   bool rendering;
   struct util_dynarray feedback_raw;
   struct hk_feedback_stats feedback_stats;

   /* Render-pass merging: the control stream of a render pass that has
    * ended but is kept open, so the next render pass on the same attachments
    * can continue it. Ending graphics, or any command other than a
    * render-pass-internal barrier, closes it (hk_cmd_render_merge_flush).
    */
   struct hk_cs *merge_cs;
   struct hk_render_merge_key merge_key;
   /* sync_events index of merge_cs's first event, where barriers recorded
    * between the merged passes go. */
   unsigned merge_event;
   /* Colour attachments the open render's passes stored: a continuing pass
    * must store them too, or the merged render would drop those stores. */
   uint32_t merge_store_mask;
   uint8_t merge_ds_store_mask;
   uint8_t merge_raw_color_mask;
   uint8_t merge_raw_ds_mask;
   uint8_t merge_no_store_color_mask;
   uint8_t merge_store_none_color_mask;
   uint8_t merge_no_store_ds_mask;
   uint8_t merge_store_none_ds_mask;
   bool merge_feedback;
   VkImageAspectFlags merge_feedback_read_aspects;
   bool merge_elided_partial_load;
   VkRect2D merge_area;
   /* The open render is a suspended render pass, which only its resuming
    * render pass may continue. */
   bool merge_suspended;
   bool merge_chain_load[2];
   /* Compute or transfer work recorded while a render is kept open, which
    * nothing makes depend on the render, runs in this stream placed before
    * it. merge_reach: the stages that may depend on the open render (its
    * graphics stages and the destinations of barriers from them);
    * merge_move_stage: the stage of the command being recorded, if it may
    * move ahead of the render. */
   struct hk_cs *merge_pre_cs;
   VkPipelineStageFlags2 merge_reach, merge_move_stage;
   /* The kept-open render has no draws yet: its render state, which the
    * empty-render optimization needs if it ends without being continued. */
   struct hk_rendering_state *merge_empty_render;
   bool merge_empty;
   struct util_dynarray empty_barriers;
   struct util_dynarray deferred_rt_barriers;
   /* Deferred compression metadata initializations for compressed images
    * transitioned from VK_IMAGE_LAYOUT_UNDEFINED. Cancelled when a full-image
    * clear overwrites every tile; flushed with libagx_fast_clear(0) before
    * any partial render, transfer, read, or command-buffer end. */
   struct util_dynarray pending_meta_inits;
   /* Deferred intra-command-buffer image/empty-render clears folded into a
    * subsequent full-screen LOAD_OP_LOAD render pass's tile LOAD_OP_CLEAR,
    * cancelled when overwritten/discarded, or flushed via CDM before any
    * conflicting read, write, partial render, event, timestamp, or CB end. */
   struct util_dynarray pending_clears;
   /* The image barrier being recorded by vkCmdPipelineBarrier2, if any, and
    * whether it transfers queue-family ownership. */
   struct hk_image *barrier_image;
   bool barrier_qfot;

   /* Current recorded control stream */
   struct {
      /* VDM stream for 3D */
      struct hk_cs *gfx;

      /* CDM stream for compute */
      struct hk_cs *cs;

      /* CDM stream that executes immediately before the current graphics
       * control stream. Used for geometry shading, tessellation, etc.
       */
      struct hk_cs *pre_gfx;

      /* CDM stream that will execute after the current graphics control stream
       * finishes. Used for queries.
       */
      struct hk_cs *post_gfx;
   } current_cs;

   /* Pre-rasterization dispatch records of batched tessellated draws, one
    * lane per stage (VS, TCS, count, prefix sum, emit). The draws are
    * independent, so each lane's records run without barriers between them
    * and the lanes are emitted in order into the pre-gfx stream with one
    * compute barrier after each (hk_tess_batch_flush). capture, if set,
    * redirects hk_apple9_dispatch into a lane.
    *
    * With folding (hk_tess_fold_enabled, the default), batched draws leave the count,
    * prefix sum and emit lanes empty and append a struct hk_tess_fold to
    * fold instead; the flush turns them into one dispatch per stage and
    * primitive.
    */
   struct {
      struct util_dynarray lane[HK_TESS_BATCH_LANES];
      struct util_dynarray *capture;
      unsigned draws;
      struct util_dynarray fold;
   } tess_batch;

   /* Are we currently inside a vk_meta operation? This alters sample location
    * behaviour.
    */
   bool in_meta;

   /* enum hk_cs_end for the next stream end (timeline diagnostics). */
   uint8_t end_hint;

   /* XXX: move me?
    *
    * Indirect draw generated by the indirect GS translator.
    */
   uint64_t geom_index_buffer;
   uint32_t geom_index_count;
   uint32_t geom_instance_count;

   /* Does the command buffer use the geometry heap? */
   bool uses_heap;
   /* Diagnostic count of heap-using renders in this command buffer. */
   uint32_t heap_renders;
   /* Geometry heap bytes the recorded work needs backed, see hk_heap. */
   uint64_t heap_min_B;
   bool uses_mesh_heap;

   /* Query counter increments and availability writes (struct
    * libagx_imm_write) that are due once earlier rendering completes. They
    * are applied together before the queries can next be observed, rather
    * than splitting rendering with a compute dispatch after every render
    * pass. See hk_flush_query_writes. */
   struct util_dynarray query_adds, query_writes;

   /* Occlusion segment accumulations (struct libagx_occlusion_accum), applied
    * with the query writes. */
   struct util_dynarray occlusion_accum;

   /* Owned large BOs */
   struct util_dynarray large_bos;

   /* Patch pointers (uint32_t *) for every emitted 0x60000160 CDM barrier
    * word, upgraded in-place to a full flush at queue submit if VA aliasing
    * became active after command buffer recording.
    */
   struct util_dynarray cdm_narrow_barriers;
   uint32_t cdm_narrow_upgraded;

   /* Apple9 shader bodies whose arena entries this recording may encode, each
    * referenced and pinned once until reset, and the last two pinned. */
   struct set *apple9_pinned;
   struct agx_shader_body *apple9_last_pin[2];
};

VK_DEFINE_HANDLE_CASTS(hk_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

extern const struct vk_command_buffer_ops hk_cmd_buffer_ops;

static inline struct hk_cmd_pool *
hk_cmd_buffer_pool(struct hk_cmd_buffer *cmd)
{
   return (struct hk_cmd_pool *)cmd->vk.pool;
}

static inline struct hk_api_shader *
hk_apple9_select_gs(const struct hk_cmd_buffer *cmd,
                    struct hk_api_shader *gs)
{
   if (gs && gs->apple9_gs_polygon_points &&
       cmd->vk.dynamic_graphics_state.rs.polygon_mode == VK_POLYGON_MODE_POINT &&
       !cmd->vk.dynamic_graphics_state.rs.rasterizer_discard_enable &&
       gs->apple9_gs_polygon_points->variants[HK_GS_VARIANT_MAIN].info.gs.max_indices > 0 &&
       !gs->variants[HK_GS_VARIANT_MAIN].info.gs.xfb)
      return gs->apple9_gs_polygon_points;
   return gs;
}

/*
 * The hardware vertex shader is supplied by the last geometry stage. The
 * geometry pipeline is vertex->tess->geometry so we search backwards.
 */
static inline struct hk_shader *
hk_bound_hw_vs(struct hk_graphics_state *gfx)
{
   struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_api_shader *tes = gfx->shaders[MESA_SHADER_TESS_EVAL];
   struct hk_api_shader *gs = gfx->shaders[MESA_SHADER_GEOMETRY];

   struct hk_api_shader *mesh = gfx->shaders[MESA_SHADER_MESH];

   if (mesh)
      return &mesh->variants[HK_MESH_VARIANT_RAST];
   else if (gs)
      return &gs->variants[HK_GS_VARIANT_RAST];
   else if (tes)
      return &tes->variants[HK_VS_VARIANT_HW];
   else
      return &vs->variants[HK_VS_VARIANT_HW];
}

static inline struct hk_shader *
hk_bound_sw_vs(struct hk_graphics_state *gfx)
{
   struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);

   if (hw_vs == &vs->variants[HK_VS_VARIANT_HW])
      return hw_vs;
   else
      return &vs->variants[HK_VS_VARIANT_SW];
}

static inline struct hk_shader *
hk_bound_sw_vs_before_gs(struct hk_graphics_state *gfx)
{
   struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   struct hk_api_shader *tes = gfx->shaders[MESA_SHADER_TESS_EVAL];
   struct hk_api_shader *api = tes ?: vs;

   return &api->variants[HK_VS_VARIANT_SW];
}

struct agx_ptr hk_pool_alloc_tail(struct hk_cmd_buffer *cmd, uint32_t size,
                                  uint32_t alignment,
                                  enum hk_cmd_pool_kind kind, uint32_t tail);

struct agx_ptr hk_pool_alloc_internal(struct hk_cmd_buffer *cmd, uint32_t size,
                                      uint32_t alignment,
                                      enum hk_cmd_pool_kind kind);

uint64_t hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data,
                        uint32_t size, uint32_t alignment);

uint64_t hk_pool_upload_last(struct hk_cmd_buffer *cmd,
                             enum hk_upload_last slot, const void *data,
                             uint32_t size, uint32_t alignment);
static inline struct agx_ptr
hk_pool_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   return hk_pool_alloc_internal(cmd, size, alignment, HK_CMD_POOL_MAIN);
}

static inline struct agx_ptr
hk_pool_usc_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   return hk_pool_alloc_internal(cmd, size, alignment, HK_CMD_POOL_USC);
}

static inline struct agx_ptr
hk_pool_context_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   return hk_pool_alloc_internal(cmd, size, alignment, HK_CMD_POOL_CONTEXT);
}

static inline struct agx_ptr
hk_pool_cs_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment,
                 bool compute)
{
   return hk_pool_alloc_tail(cmd, size, alignment,
                             compute ? HK_CMD_POOL_MAIN : HK_CMD_POOL_CONTEXT,
                             HK_CS_PREFETCH_TAIL);
}

static inline void
hk_cs_merge_written_images(struct hk_cs *cs,
                           const struct hk_rendering_state *render)
{
   cs->image_store |= render->image_store;
   cs->written_image_alias |= render->written_image_alias;
   if (render->written_image_wildcard) {
      cs->written_image_wildcard = true;
      return;
   }
   for (unsigned i = 0; i < render->written_image_count; ++i) {
      hk_add_image_sync_token(cs->written_image_ids, &cs->written_image_count,
                              HK_CS_MAX_WRITTEN_IMAGES,
                              &cs->written_image_alias,
                              &cs->written_image_wildcard,
                              render->written_image_ids[i]);
   }
}

void hk_cs_init_graphics(struct hk_cmd_buffer *cmd, struct hk_cs *cs);

static inline bool
hk_cmd_sync_append_event(struct hk_cmd_buffer *cmd, struct hk_sync_event event)
{
   struct hk_sync_event *slot =
      util_dynarray_grow(&cmd->sync_events, struct hk_sync_event, 1);
   if (!slot) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return false;
   }
   *slot = event;
   return true;
}

void hk_cmd_sync_work(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                      unsigned stages);
bool hk_cmd_sync_before_gfx(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_cmd_sync_barrier_group(struct hk_cmd_buffer *cmd,
                               VkPipelineStageFlags2 src,
                               VkPipelineStageFlags2 dst,
                               VkAccessFlags2 src_access,
                               VkAccessFlags2 dst_access, uint32_t group);
void hk_cmd_sync_barrier(struct hk_cmd_buffer *cmd,
                         VkPipelineStageFlags2 src, VkPipelineStageFlags2 dst,
                         VkAccessFlags2 src_access, VkAccessFlags2 dst_access);
void hk_cmd_sync_internal_barrier(struct hk_cmd_buffer *cmd,
                                  unsigned src_stages, unsigned dst_stages);
void hk_cdm_cache_flush(struct hk_device *dev, struct hk_cs *cs);
void hk_cdm_compute_barrier(struct hk_device *dev, struct hk_cs *cs);

static inline void
hk_cs_note_indirect(struct hk_cs *cs)
{
   if (!cs->head_flushed)
      cs->head_indirect = true;
}

uint32_t hk_default_sample_positions(unsigned nr_samples);
struct vk_sample_locations_state;
uint32_t hk_pack_ppp_multisamplectrl(const struct vk_sample_locations_state *sl);

/* The pipeline stages a render pass instance runs in. */
static inline VkPipelineStageFlags2
hk_merge_graphics_stages(void)
{
   return VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
          VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
          VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
          VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
          VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
          VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
          VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
          VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
          VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
          VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
          VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
          VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT |
          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
          VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
          VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
          VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
          VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
          VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
}

bool hk_render_merge_key_init(struct hk_render_merge_key *key,
                              VkRenderingFlags flags, uint32_t layer_count,
                              uint32_t view_mask, uint32_t color_count,
                              struct hk_image_view *const *views,
                              struct hk_image_view *depth,
                              struct hk_image_view *stencil, uint8_t ds_read_only,
                              VkRect2D area);
bool hk_render_area_unaligned(const struct hk_rendering_state *render);
void hk_render_classify_inter_merge_attachments(
   const VkRenderingInfo *pRenderingInfo, struct hk_inter_att_classify *out);
void hk_render_track_draw_inter_merge(struct hk_cmd_buffer *cmd,
                                      struct hk_cs *cs);

static inline VkImageAspectFlags
hk_cmd_feedback_loops(const struct hk_cmd_buffer *cmd)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;
   const struct hk_api_shader *fs =
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT];
   return dyn->feedback_loops | dyn->pipeline_feedback_loops |
          (fs && fs->color_self_dep ? VK_IMAGE_ASPECT_COLOR_BIT : 0) |
          (fs && fs->zs_self_dep
              ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
              : 0);
}
void hk_cmd_empty_barriers_flush(struct hk_cmd_buffer *cmd, bool merge);
void hk_cmd_deferred_rt_barriers_flush(struct hk_cmd_buffer *cmd);
void hk_cmd_render_merge_flush_why(struct hk_cmd_buffer *cmd, const char *why);
struct hk_cs *hk_render_merge_pre_cs(struct hk_cmd_buffer *cmd, unsigned stages);
void hk_render_merge_trace(const char *why, uint64_t a, uint64_t b);
#define hk_cmd_render_merge_flush(cmd) hk_cmd_render_merge_flush_why(cmd, __func__)

/* Do this before an outside-render operation uploads data or changes the meta
 * state/scope: a pending clear or deferred RT -> SRV barrier must precede that
 * operation in its original scope, with the original allocation order on the
 * fallback path. */
static inline void
hk_cmd_flush_empty_clears(struct hk_cmd_buffer *cmd)
{
   if (cmd->empty_barriers.size || cmd->deferred_rt_barriers.size)
      hk_cmd_render_merge_flush(cmd);
}


/* Geometry heap sizes: the fixed VA range, at most, and the backing of
 * geometry and tessellation, and of the other users, at least. */
#define HK_HEAP_VA_MAX_B       (1024ull * 1024 * 1024)
#define HK_HEAP_GEOMETRY_MIN_B (128ull * 1024 * 1024)
#define HK_HEAP_MIN_B          (8ull * 1024 * 1024)
/* Period over which a grown geometry heap may shrink back, see hk_heap_decay. */
#define HK_HEAP_DECAY_NS       (10ull * 1000 * 1000 * 1000)

uint64_t hk_heap(struct hk_cmd_buffer *cmd);
VkResult hk_heap_prepare_submit(struct hk_device *dev, uint64_t min_B);

static inline bool
hk_cs_is_behind_other(const struct hk_cmd_buffer *cmd, const struct hk_cs *cs)
{
   return cs && cs->node.next && cs->node.next != &cmd->control_streams;
}

static inline void hk_cs_end_hint(struct hk_cmd_buffer *cmd,
                                  enum hk_cs_end reason);
static void hk_cmd_buffer_end_compute(struct hk_cmd_buffer *cmd);

static inline struct hk_cs *
hk_cmd_buffer_get_cs_general(struct hk_cmd_buffer *cmd, struct hk_cs **ptr,
                             bool compute, unsigned stages)
{
   /* Never leave current_cs.cs open when creating another CDM stream
    * (merge_pre_cs, pre_gfx, post_gfx), otherwise later dispatches into
    * current_cs.cs would execute ahead of that newer CDM stream in list order.
    * Also close an open compute stream sitting behind a render before
    * accepting HK_SYNC_ALL or graphics-scoped CDM work (e.g. empty-render
    * clears).
    */
   if (cmd->current_cs.cs &&
       ((compute && ptr != &cmd->current_cs.cs) ||
        (hk_cs_is_behind_other(cmd, cmd->current_cs.cs) &&
         (stages == HK_SYNC_ALL ||
          (compute && (stages & ~(HK_SYNC_COMPUTE |
                                  HK_SYNC_DISPATCH_INDIRECT |
                                  HK_SYNC_TRANSFER))))))) {
      hk_cs_end_hint(cmd, HK_CS_END_BARRIER);
      hk_cmd_buffer_end_compute(cmd);
   }

   /* Work recorded outside a render pass ends a render kept open for
    * merging. A merged render pass takes the stream before drawing. */
   if (unlikely(cmd->merge_cs) && ptr != &cmd->merge_pre_cs) {
      if (compute && ptr == &cmd->current_cs.cs && cmd->merge_move_stage &&
          !cmd->merge_suspended && !cmd->empty_barriers.size &&
          !cmd->deferred_rt_barriers.size &&
          !(cmd->merge_move_stage & cmd->merge_reach))
         return hk_render_merge_pre_cs(cmd, stages);
      hk_cmd_render_merge_flush(cmd);
   }

   if ((*ptr) == NULL) {
      /* Most control streams are short. Reserve only a small root block;
       * hk_ensure_cs_has_space() chains larger blocks for long streams.
       */
      size_t initial_size = 4096;
      struct agx_ptr root = hk_pool_cs_alloc(cmd, initial_size, 1024, compute);
      if (!root.cpu)
         return NULL;

      /* Allocate hk_cs for the new stream */
      struct hk_cs *cs = malloc(sizeof(*cs));
      if (!cs) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }
      *cs = (struct hk_cs){
         .cmd = cmd,
         .type = compute ? HK_CS_CDM : HK_CS_VDM,
         .addr = root.gpu,
         .start = root.cpu,
         .root_size = initial_size,
         .chunk = root,
         .current = root.cpu,
         .end = root.cpu + initial_size,
         .sync_id = util_dynarray_num_elements(&cmd->sync_remap, uint32_t),
         .render_sync_scope = cmd->sync_scope,
         .meta = cmd->in_meta,
         .feedback_decompression = false,
      };

      uint32_t *remap_slot = util_dynarray_grow(&cmd->sync_remap, uint32_t, 1);
      uint32_t *first_slot =
         remap_slot ? util_dynarray_grow(&cmd->sync_first_event, uint32_t, 1)
                    : NULL;
      if (!first_slot) {
         if (remap_slot)
            (void)util_dynarray_pop(&cmd->sync_remap, uint32_t);
         free(cs);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }
      *remap_slot = cs->sync_id;
      *first_slot = (uint32_t)HK_SYNC_NONE;

      list_inithead(&cs->node);

      bool before_gfx = (ptr == &cmd->current_cs.pre_gfx);
      bool after_gfx = (ptr == &cmd->current_cs.post_gfx);
      if (after_gfx) {
         /* Track post-graphics streams at their render-close boundary instead
          * of permanently setting sync_fallback when paired with a render.
          */
         if (cmd->current_cs.gfx)
            cs->sync_after_gfx = true;
         else
            cmd->sync_fallback = true;
      }

      /* Insert into the command buffer. We usually append to the end of the
       * command buffer, except for pre-graphics streams which go right before
       * the graphics workload. (This implies a level of out-of-order processing
       * that's allowed by Vulkan and required for efficient
       * geometry/tessellation shaders.)
       */
      if ((before_gfx || ptr == &cmd->merge_pre_cs) && cmd->current_cs.gfx) {
         list_addtail(&cs->node, &cmd->current_cs.gfx->node);
      } else {
         list_addtail(&cs->node, &cmd->control_streams);
      }

      *ptr = cs;

      if (!compute) {
         hk_cs_init_graphics(cmd, cs);
      } else if (hk_cmd_buffer_device(cmd)->dev.chip == AGX_CHIP_G17P) {
         /* Firmware dependencies order the producer, but do not invalidate
          * the consumer's caches. In particular, compressed image readback
          * after rendering needs visibility before its first texture fetch.
          * A flush at the end of the preceding CDM stream happens too early.
          *
          * This was only observed on G17P. G16 is not known to need it, and
          * the full barrier includes the costly drain, so G16 streams start
          * without one.
          */
         hk_cdm_cache_flush(hk_cmd_buffer_device(cmd), cs);
      }

      if (before_gfx && !hk_cmd_sync_before_gfx(cmd, cs))
         cmd->sync_fallback = true;
   }

   assert(*ptr != NULL);
   if ((*ptr)->sync_after_gfx)
      (*ptr)->sync_stages |= stages;
   else if (!(*ptr)->sync_before_gfx)
      hk_cmd_sync_work(cmd, *ptr, stages);
   return *ptr;
}

static inline struct hk_cs *
hk_cmd_buffer_get_cs(struct hk_cmd_buffer *cmd, bool compute)
{
   struct hk_cs **ptr = compute ? &cmd->current_cs.cs : &cmd->current_cs.gfx;
   unsigned stages = cmd->sync_scope ? cmd->sync_scope :
      compute ? HK_SYNC_COMPUTE | HK_SYNC_DISPATCH_INDIRECT :
                HK_SYNC_GRAPHICS | HK_SYNC_DRAW_INDIRECT;
   return hk_cmd_buffer_get_cs_general(cmd, ptr, compute, stages);
}

/* Tail bytes reserved at the end of every control stream chunk so stream
 * links, terminators, and CDM end-of-stream cache flushes always fit in-place.
 */
#define HK_VDM_TAIL_RESERVE \
   MAX2(AGX_VDM_STREAM_LINK_LENGTH, AGX_VDM_STREAM_TERMINATE_LENGTH)
#define HK_CDM_TAIL_RESERVE \
   (AGX_CDM_BARRIER_LENGTH + \
    MAX2(AGX_CDM_STREAM_LINK_LENGTH, AGX_CDM_STREAM_TERMINATE_LENGTH))

bool hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            size_t space);

static void
hk_cmd_buffer_dirty_all(struct hk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   vk_dynamic_graphics_state_dirty_all(dyn);
   gfx->dirty = ~0;
   gfx->shaders_dirty = ~0;
   gfx->descriptors.root_dirty = true;
}

static inline void
hk_cs_destroy(struct hk_cs *cs)
{
   if (cs->type == HK_CS_VDM) {
      util_dynarray_fini(&cs->scissor);
      util_dynarray_fini(&cs->depth_bias);
      util_dynarray_fini(&cs->ppp_index_patches);
   } else {
      util_dynarray_fini(&cs->imm_writes);
   }

   free(cs);
}

void hk_dispatch_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
void hk_tess_batch_flush(struct hk_cmd_buffer *cmd);
bool hk_tess_fold_enabled(void);

/* Record why the next stream end happens, unless a caller already did. */
static inline void
hk_cs_end_hint(struct hk_cmd_buffer *cmd, enum hk_cs_end reason)
{
   if (!cmd->end_hint)
      cmd->end_hint = reason;
}

static void
hk_cmd_buffer_end_compute_internal(struct hk_cmd_buffer *cmd,
                                   struct hk_cs **ptr)
{
   if (*ptr) {
      struct hk_cs *cs = *ptr;
      if (!cs->end_reason)
         cs->end_reason = cmd->end_hint;

      if (cs->sync_after_gfx) {
         /* Place post_gfx at the tail (after its render and any empty-render
          * replacement streams), order it after its parent render even when
          * stages is narrowed, and emit its sync event at that boundary.
          */
         list_del(&cs->node);
         list_addtail(&cs->node, &cmd->control_streams);
         cs->sync_after_gfx = false;
         unsigned stages = cs->sync_stages ?: HK_SYNC_ALL;
         if (stages != HK_SYNC_ALL) {
            struct hk_sync_event dep = {
               .stream = HK_SYNC_NONE,
               .src = HK_SYNC_GRAPHICS,
               .dst = stages,
            };
            (void)hk_cmd_sync_append_event(cmd, dep);
         }
         hk_cmd_sync_work(cmd, cs, stages);
      }

      /* This control stream may write immediates as it ends. Queue the writes
       * now that we're done emitting everything else.
       */
      if (cs->imm_writes.size) {
         hk_dispatch_imm_writes(cmd, cs);
      }

      /* Availability at the stream boundary, including the last dispatch. A
       * stream that only carries an end timestamp needs the full flush too:
       * without the drain at its end, the timestamp never lands.
       */
      if (cs->cdm_dirty || cs->timestamp.end.handle) {
         cs->end_flush = (uint32_t *)cs->current;
         hk_cdm_cache_flush(hk_cmd_buffer_device(cmd), cs);
      }
   }

   *ptr = NULL;
}

static void
hk_cmd_buffer_end_compute(struct hk_cmd_buffer *cmd)
{
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.cs);
   cmd->end_hint = HK_CS_END_UNKNOWN;
}

void hk_optimize_empty_vdm(struct hk_cmd_buffer *cmd);

struct hk_pending_meta_init {
   struct hk_image *image;
   VkImageAspectFlags aspects;
   uint32_t base_level;
   uint32_t level_count;
   uint32_t base_layer;
   uint32_t layer_count;
   unsigned src_stages;
   unsigned dst_stages;
   bool allow_read;
};

void hk_cmd_record_undefined_meta_init(struct hk_cmd_buffer *cmd,
                                       const VkImageMemoryBarrier2 *b);
void hk_cmd_propagate_meta_init_barrier(struct hk_cmd_buffer *cmd,
                                        unsigned src_stages,
                                        unsigned dst_stages);
void hk_cmd_flush_meta_inits_for_image(struct hk_cmd_buffer *cmd,
                                       const struct hk_image *image,
                                       unsigned extra_dst_stages);
void hk_cmd_flush_meta_inits_for_image_aliases(struct hk_cmd_buffer *cmd,
                                               const struct hk_image *image,
                                               unsigned extra_dst_stages);
void hk_cmd_flush_meta_inits_aliasable(struct hk_cmd_buffer *cmd,
                                       unsigned extra_dst_stages);
void hk_cmd_flush_meta_inits_for_buffer(struct hk_cmd_buffer *cmd,
                                        const struct hk_buffer *buffer,
                                        unsigned extra_dst_stages);
void hk_cmd_flush_meta_inits_readable(struct hk_cmd_buffer *cmd,
                                      unsigned extra_dst_stages);
void hk_cmd_flush_all_meta_inits(struct hk_cmd_buffer *cmd,
                                 unsigned extra_dst_stages);
void hk_cmd_prepare_rendering_meta_inits(struct hk_cmd_buffer *cmd,
                                         const VkRenderingInfo *info);
void hk_cmd_prepare_rendering_meta_inits_ex(struct hk_cmd_buffer *cmd,
                                            const VkRenderingInfo *info,
                                            uint16_t *cancelled_mask_out);
void hk_cmd_cancel_meta_init_range(struct hk_cmd_buffer *cmd,
                                   const struct hk_image *image,
                                   const VkImageSubresourceRange *range);

struct hk_pending_clear {
   struct hk_image *image;
   VkImageAspectFlagBits aspect;
   VkFormat format;
   uint32_t level;
   uint32_t base_layer;
   uint32_t layer_count;
   VkClearValue clear_value;
   unsigned clear_scope;
   unsigned dep_stages;
   unsigned post_dst;
   unsigned meta_init_src;
   bool from_empty_vdm;
   bool allow_read;
   bool needs_meta_init;
   bool made_available;
};

bool hk_cmd_can_defer_empty_render(const struct hk_cmd_buffer *cmd,
                                   const struct hk_cs *cs,
                                   const struct hk_rendering_state *render);
bool hk_cmd_try_defer_empty_vdm(struct hk_cmd_buffer *cmd,
                                const struct hk_cs *cs,
                                const struct hk_rendering_state *render);
void hk_cmd_propagate_pending_clear_barrier(struct hk_cmd_buffer *cmd,
                                            unsigned src_stages,
                                            unsigned dst_stages);
void hk_cmd_handle_pending_clear_dependency(struct hk_cmd_buffer *cmd,
                                            const VkDependencyInfo *info);
void hk_cmd_flush_pending_clears_for_image(struct hk_cmd_buffer *cmd,
                                           const struct hk_image *image,
                                           unsigned extra_dst_stages);
void hk_cmd_flush_pending_clears_for_buffer(struct hk_cmd_buffer *cmd,
                                            const struct hk_buffer *buffer,
                                            unsigned extra_dst_stages);
void hk_cmd_flush_pending_clears_readable(struct hk_cmd_buffer *cmd,
                                          unsigned extra_dst_stages);
bool hk_cmd_has_pending_clears_for_stages(const struct hk_cmd_buffer *cmd,
                                          unsigned stage_mask);
void hk_cmd_flush_pending_clears_for_stages(struct hk_cmd_buffer *cmd,
                                            unsigned stage_mask,
                                            unsigned extra_dst_stages);
void hk_cmd_flush_all_pending_clears(struct hk_cmd_buffer *cmd,
                                     unsigned extra_dst_stages);
const VkRenderingInfo *hk_cmd_prepare_rendering_pending_clears(
   struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
   VkRenderingInfo *folded_info,
   VkRenderingAttachmentInfo folded_color[HK_MAX_RTS],
   VkRenderingAttachmentInfo *folded_depth,
   VkRenderingAttachmentInfo *folded_stencil,
   uint16_t *meta_init_cancelled_mask_out);

bool hk_cond_render_applies(struct hk_cmd_buffer *cmd);
uint64_t hk_predicate_indirect(struct hk_cmd_buffer *cmd, uint64_t in,
                               unsigned words, bool graphics);

static inline bool
hk_render_has_clear(const struct hk_rendering_state *render)
{
   for (unsigned i = 0; i < render->color_att_count; ++i) {
      if (render->color_att[i].clear)
         return true;
   }
   return render->depth_att.clear || render->stencil_att.clear;
}

static inline bool
hk_render_has_raw_clear(const struct hk_rendering_state *render)
{
   u_foreach_bit(i, render->raw_color_mask) {
      if (render->color_att[i].clear)
         return true;
   }
   return ((render->raw_ds_mask & BITFIELD_BIT(0)) && render->depth_att.clear) ||
          ((render->raw_ds_mask & BITFIELD_BIT(1)) && render->stencil_att.clear);
}

static void
hk_cmd_buffer_end_graphics(struct hk_cmd_buffer *cmd)
{
   /* Empty-render conversion emits meta work. Keep its own barriers separate
    * from the API barriers that must execute after the converted clears. */
   struct util_dynarray pending = cmd->empty_barriers;
   cmd->empty_barriers = UTIL_DYNARRAY_INIT;
   struct util_dynarray deferred_rt = cmd->deferred_rt_barriers;
   cmd->deferred_rt_barriers = UTIL_DYNARRAY_INIT;
   struct hk_cs *cs = cmd->current_cs.gfx;
   /* An empty render kept open for merging ends after its render pass: the
    * empty-render optimization needs that pass's render state back. */
   const bool restore = cs && cs == cmd->merge_cs && cmd->merge_empty;
   const bool attachment_barrier = cs && cs->merge_attachment_barrier;
   const bool attachment_non_att = cs && cs->merge_attachment_non_att;
   const unsigned hoisted_dst = cs ? cs->merge_hoisted_dst : 0;
   cmd->merge_cs = NULL;
   cmd->merge_empty = false;
   cmd->merge_suspended = false;
   cmd->merge_reach = 0;
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->merge_pre_cs);
   if (cs && !cs->end_reason)
      cs->end_reason = cmd->end_hint;
   if (cs) {
      cmd->sync_render_stages = cs->sync_stages;
      cmd->sync_render_continuation = true;
   }

   const struct hk_rendering_state *empty_render =
      restore ? cmd->merge_empty_render : &cmd->state.gfx.render;
   /* A mid-pass split (e.g. feedback promotion, native-mesh routing split, or
    * an in-render barrier) must materialize pending LOAD_OP_CLEAR attachments
    * before the continuation stream loads them from memory, even when their
    * final storeOp is DONT_CARE:
    * - If the stream has already emitted draws, force process_empty_tiles so
    *   untouched tiles still receive their fast clear and writeback.
    * - If the stream is still drawless and clears a raw attachment, force
    *   process_empty_tiles so it stays on VDM in raw representation instead
    *   of lowering to a compressed CDM fast clear.
    */
   const bool mid_pass_split =
      cs && cmd->rendering && !restore &&
      cs->end_reason != HK_CS_END_RENDER_PASS &&
      cs->end_reason != HK_CS_END_CMDBUF;
   const bool empty_stream = cs && cs->stats.cmds == 0;
   if (mid_pass_split &&
       (empty_stream ? hk_render_has_raw_clear(empty_render)
                     : hk_render_has_clear(empty_render)))
      cs->cr.process_empty_tiles = true;

   /* Keep drawless full-tile clears on VDM only when VDM semantics are
    * required (raw storage for feedback loops or hardware EOT MSAA resolves).
    * Otherwise lower them to CDM via hk_optimize_empty_vdm() so consecutive
    * clears merge into a single lightweight CDM stream instead of emitting
    * standalone VDM render passes.
    */
   const bool keep_vdm_clear =
      cs && cs->cr.process_empty_tiles &&
      (empty_render->raw_color_mask || empty_render->raw_ds_mask ||
       empty_render->hw_resolve_mask);
   if (empty_stream && !keep_vdm_clear) {
      if (restore) {
         struct hk_rendering_state *render = &cmd->state.gfx.render;
         memcpy(render, cmd->merge_empty_render, sizeof(*render));
         hk_optimize_empty_vdm(cmd);
         memset(render, 0, sizeof(*render));
      } else {
         hk_optimize_empty_vdm(cmd);
      }
   } else if (cs) {
      /* Scissor and depth bias arrays are staged to dynamic arrays on the
       * CPU. When we end the control stream, they're done growing and are
       * ready for upload. The kernel always requires a mapped 8-byte scissor
       * table, including for drawless keep_vdm_clear passes.
       */
      if (cs->scissor.size) {
         cs->uploaded_scissor =
            hk_pool_upload(cmd, cs->scissor.data, cs->scissor.size, 64);
      } else {
         static const struct agx_scissor_packed zero_scissor = {0};
         cs->uploaded_scissor =
            hk_pool_upload(cmd, &zero_scissor, sizeof(zero_scissor), 64);
      }

      cs->uploaded_zbias =
         cs->depth_bias.size
            ? hk_pool_upload(cmd, cs->depth_bias.data, cs->depth_bias.size, 64)
            : 0;

      /* TODO: maybe free scissor/depth_bias now? */
      cs->current = agx_vdm_terminate(cs->current);
   }

   /* Within one hardware render, tile order satisfies attachment barriers, and
    * hoisted image barriers may order this render's earlier shader reads before
    * later stages. Once the render ends, later work still needs those
    * dependencies, even if a later pass could not merge. The copy ahead of the
    * render only orders work that preceded it; it cannot order this render.
    */
   const unsigned trailing_dst =
      (attachment_barrier ? HK_SYNC_FRAGMENT : 0) | hoisted_dst;
   if (trailing_dst) {
      struct hk_sync_event event = {
         .stream = HK_SYNC_NONE,
         .src = hk_sync_stage_mask(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                                   true),
         .dst = trailing_dst,
         .att_only = (hoisted_dst == 0 && !attachment_non_att),
      };
      (void)hk_cmd_sync_append_event(cmd, event);
   }

   if (mid_pass_split) {
      struct hk_rendering_state *render = &cmd->state.gfx.render;
      for (unsigned i = 0; i < render->color_att_count; ++i)
         render->color_att[i].clear = false;
      render->depth_att.clear = false;
      render->stencil_att.clear = false;
   }

   cmd->current_cs.gfx = NULL;

   hk_tess_batch_flush(cmd);
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.pre_gfx);
   hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);

   assert(cmd->current_cs.pre_gfx == NULL);
   assert(cmd->current_cs.post_gfx == NULL);
   cmd->end_hint = HK_CS_END_UNKNOWN;

   /* The next render must acquire and reset the geometry and mesh heaps again. */
   cmd->uses_heap = false;
   cmd->uses_mesh_heap = false;
   assert(!cmd->empty_barriers.size);
   cmd->empty_barriers = pending;
   hk_cmd_empty_barriers_flush(cmd, false);
   assert(!cmd->deferred_rt_barriers.size);
   cmd->deferred_rt_barriers = deferred_rt;
   hk_cmd_deferred_rt_barriers_flush(cmd);
}

static inline uint64_t
hk_pipeline_stat_addr(struct hk_cmd_buffer *cmd,
                      VkQueryPipelineStatisticFlagBits stat)
{
   struct hk_root_descriptor_table *root = &cmd->state.gfx.descriptors.root;
   VkQueryPipelineStatisticFlags flags = root->draw.pipeline_stats_flags;

   if (flags & stat) {
      assert(!cmd->in_meta && "queries paused for meta");
      assert(util_bitcount(stat) == 1 && "by construction");

      /* Prefix sum to determine the compacted index in the query pool */
      uint32_t index = util_bitcount(flags & (stat - 1));

      return root->draw.pipeline_stats + (sizeof(uint64_t) * index);
   } else {
      /* Query disabled */
      return AGX_SCRATCH_PAGE_ADDRESS;
   }
}

static inline bool
hk_stat_enabled(uint64_t addr)
{
   return addr != AGX_SCRATCH_PAGE_ADDRESS;
}

void hk_cmd_buffer_begin_graphics(struct hk_cmd_buffer *cmd,
                                  const VkCommandBufferBeginInfo *pBeginInfo);

void hk_cmd_bind_shaders(struct vk_command_buffer *vk_cmd, uint32_t stage_count,
                         const mesa_shader_stage *stages,
                         struct vk_shader **const shaders);

void hk_cmd_bind_graphics_shader(struct hk_cmd_buffer *cmd,
                                 const mesa_shader_stage stage,
                                 struct hk_api_shader *shader);

void hk_cmd_bind_compute_shader(struct hk_cmd_buffer *cmd,
                                struct hk_api_shader *shader);

void hk_cmd_bind_vertex_buffer(struct hk_cmd_buffer *cmd, uint32_t vb_idx,
                               struct hk_addr_range addr_range);

static inline struct hk_descriptor_state *
hk_get_descriptors_state(struct hk_cmd_buffer *cmd,
                         VkPipelineBindPoint bind_point)
{
   switch (bind_point) {
   case VK_PIPELINE_BIND_POINT_GRAPHICS:
      return &cmd->state.gfx.descriptors;
   case VK_PIPELINE_BIND_POINT_COMPUTE:
      return &cmd->state.cs.descriptors;
   default:
      UNREACHABLE("Unhandled bind point");
   }
};

void hk_flush_ia_stats(struct hk_cmd_buffer *cmd);
void hk_flush_query_writes(struct hk_cmd_buffer *cmd);
void hk_emit_timestamp_nop(struct hk_cmd_buffer *cmd, unsigned scope);
struct hk_cs *hk_occlusion_prepare_draw(struct hk_cmd_buffer *cmd, struct hk_cs *cs);

void hk_cmd_buffer_flush_push_descriptors(struct hk_cmd_buffer *cmd,
                                          struct hk_descriptor_state *desc);

void hk_meta_resolve_rendering(struct hk_cmd_buffer *cmd,
                               const VkRenderingInfo *pRenderingInfo);

uint64_t hk_cmd_buffer_upload_root(struct hk_cmd_buffer *cmd,
                                   VkPipelineBindPoint bind_point);

/* Buffers bound for software pre-rasterization kernels, which read the
 * graphics descriptors and the draw's vertex input tables.
 */
struct hk_apple9_prerast_bindings {
   uint64_t draw_params;
   uint64_t vertex_buffers;
};

/* Native grid counts are threads; indirect grids point to group counts. */
void hk_apple9_dispatch(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       struct agx_shader_body *body,
                       const struct agx_apple9_compute_profile *profile,
                       struct agx_grid grid, uint64_t root,
                       const struct hk_shader *shader,
                       const struct hk_apple9_prerast_bindings *prerast);

void hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                         enum agx_barrier barrier, enum libagx_program idx,
                         void *data, size_t data_size);

#define MESA_DISPATCH_PRECOMP hk_dispatch_precomp

void hk_queue_write(struct hk_cmd_buffer *cmd, uint64_t address, uint32_t value,
                    bool after_gfx, bool flush);

void hk_apple9_tile_helpers_finish(struct hk_device *dev);
void hk_apple9_prepare_hw_resolve(struct hk_cmd_buffer *cmd,
                                  const VkRenderingInfo *info,
                                  bool incomplete_render_area);
void hk_apple9_shader_caches_init(struct hk_device *dev);
void hk_apple9_shader_caches_finish(struct hk_device *dev);
void hk_apple9_shader_caches_destroy_locks(struct hk_device *dev);
struct agx_shader_body *hk_apple9_body_upload(struct hk_device *dev,
                                              const struct hk_shader *shader);
struct agx_shader_body *hk_apple9_body_alloc_raw(struct hk_device *dev,
                                                 size_t size, void **map_out);
void hk_apple9_dispatch_sw_vs_prolog(
   struct hk_cmd_buffer *cmd, struct hk_cs *cs, struct hk_shader *s,
   struct agx_grid grid, const struct hk_apple9_prerast_bindings *bindings);
struct hk_shader *hk_apple9_select_mesh_rast(struct hk_cmd_buffer *cmd,
                                             struct hk_api_shader *mesh);
bool hk_apple9_draw_late_zs(const struct vk_dynamic_graphics_state *dyn,
                            const struct hk_rendering_state *render,
                            const struct hk_api_shader *fs);
struct hk_bg_eot hk_apple9_build_bg_eot(
   struct hk_cmd_buffer *cmd, const VkRenderingInfo *info,
   bool store, bool partial, bool incomplete);

bool hk_apple9_pin_entry(void *allocator, struct agx_shader_body *body);
void hk_apple9_unpin_entries(struct hk_cmd_buffer *cmd);
/* reads_buffers: the draw's tiling reads buffer memory itself (indices or
 * indirect arguments). */
struct hk_apple9_native_profile hk_apple9_native_profile(const struct hk_device *dev);
bool hk_apple9_native_blocks_enabled(const struct hk_device *dev);
uint64_t hk_apple9_native_render_primitives(void);
void hk_apple9_end_native_batch(struct hk_cmd_buffer *cmd);

bool hk_apple9_prepare_draw(struct hk_cmd_buffer *cmd, bool reads_buffers,
                            bool native_mesh);
uint64_t hk_apple9_ordinary_draw_primitives(const struct hk_cmd_buffer *cmd,
                                            struct agx_draw draw);
bool hk_apple9_use_native_gs(struct hk_cmd_buffer *cmd, struct agx_draw draw);
bool hk_apple9_use_native_tess(struct hk_cmd_buffer *cmd, struct agx_draw draw);
struct hk_apple9_fused_tess_chunk_plan {
   uint32_t inst_chunk_cap;
   uint32_t patch_chunk_cap;
};
bool hk_apple9_native_tess_fused_chunk_plan_ex(
   uint32_t patches_per_inst, uint32_t instances, uint32_t patches_per_group,
   uint32_t max_groups, uint32_t max_child_wgs_per_patch,
   uint32_t max_prims_per_patch, uint64_t ring_max, uint64_t render_prim_cap,
   struct hk_apple9_fused_tess_chunk_plan *out);
bool hk_apple9_use_native_mesh(struct hk_cmd_buffer *cmd, const uint32_t *direct,
                               uint64_t count_addr);
void hk_apple9_draw_native_mesh(struct hk_cmd_buffer *cmd, uint32_t draw_id,
                                uint64_t grid);
void hk_apple9_draw_native_mesh_draw(struct hk_cmd_buffer *cmd,
                                     uint32_t draw_id, struct agx_draw draw,
                                     uint64_t grid);
void hk_apple9_draw_native_object(struct hk_cmd_buffer *cmd, uint32_t draw_id,
                                  const uint32_t object_groups[3],
                                  uint64_t grid, uint64_t payload);
void hk_apple9_draw_native_object_indirect(struct hk_cmd_buffer *cmd,
                                           uint32_t draw_id,
                                           uint64_t indirect_addr,
                                           uint64_t payload);
void hk_apple9_draw_native_tess_object(struct hk_cmd_buffer *cmd,
                                       uint32_t draw_id, struct agx_draw draw,
                                       const uint32_t object_groups[3],
                                       uint64_t grid);
/* Software-stage outputs, queries and multiview have additional per-draw
 * state. Keep their existing preparation path. A null/out-of-range index
 * binding allocates a fresh zero range, so it must also use that path. */
static inline bool
hk_apple9_draw_cache_supported(const struct hk_cmd_buffer *cmd,
                               struct agx_draw draw, uint64_t native_grid)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   return !native_grid && !agx_is_indirect(draw.b) && !cmd->in_meta &&
          !gfx->render.view_mask && !gfx->xfb_enabled &&
          !gfx->shaders[MESA_SHADER_GEOMETRY] &&
          !gfx->shaders[MESA_SHADER_TESS_EVAL] &&
          !gfx->shaders[MESA_SHADER_MESH] &&
          !gfx->apple9_fan_unrolled && !gfx->occlusion.active_count &&
          !gfx->occlusion.segment_dirty &&
          gfx->occlusion.mode == AGX_VISIBILITY_MODE_NONE &&
          !gfx->descriptors.root.draw.pipeline_stats_flags &&
          (cmd->vk.dynamic_graphics_state.ia.primitive_topology <=
              VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN) &&
          (!draw.indexed || (uint64_t)draw.start *
               agx_index_size_to_B(draw.index_size) < draw.index_buffer_range_B);
}

static inline bool
hk_apple9_draw_state_reusable(const struct hk_cmd_buffer *cmd,
                              struct agx_draw draw, uint64_t native_grid)
{
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   return cmd->apple9_draw_state.valid &&
          cmd->current_cs.gfx && cmd->current_cs.gfx == cmd->apple9_prev_cs &&
          !cmd->merge_cs && cmd->apple9_draw_state.render_gen == gfx->render_gen &&
          !gfx->dirty && !gfx->shaders_dirty &&
          !vk_dynamic_graphics_state_any_dirty(&cmd->vk.dynamic_graphics_state) &&
          hk_apple9_draw_cache_supported(cmd, draw, native_grid) &&
          /* Prepared bindings read only first vertex/base vertex and base
           * instance. Counts and index fetch state belong to the VDM draw. */
          (draw.indexed ? draw.index_bias : draw.start) ==
             cmd->apple9_draw_state.first_vertex &&
          draw.start_instance == cmd->apple9_draw_state.base_instance;
}

bool hk_apple9_reads_draw_id(const struct hk_graphics_state *gfx);
void hk_apple9_draw(struct hk_cmd_buffer *cmd, uint32_t draw_id,
                    struct agx_draw draw);
struct hk_apple9_prerast_bindings
hk_apple9_draw_bindings(struct hk_cmd_buffer *cmd, struct agx_draw draw);
void hk_apple9_compute_sysvals(struct hk_device *dev, void *out);
bool hk_apple9_upload_textures(struct hk_cmd_buffer *cmd,
   const struct hk_shader *shader, bool graphics, bool first_fan, bool lines,
   uint64_t *textures, uint64_t *samplers, uint64_t *sysvals);

/* Cached mesh-rasterization vertex shader variants for per_vertex,
 * line_stipple, and polygon_points without cross-stage recompilation. */
struct hk_api_shader *
hk_apple9_mesh_rast_meta(struct hk_device *dev,
                         const struct hk_shader *mesh_main,
                         const struct hk_shader *fs,
                         bool line_stipple, bool polygon_points);
VkResult hk_apple9_compile_internal_mesh_rast(
   struct hk_device *dev, nir_shader *nir, const struct hk_mesh_info *info,
   const uint64_t fs_interp[2], bool polygon_points,
   struct hk_api_shader **out);

/* Discard retained CPU storage of an initial command buffer. */
void hk_trim_cmd_buffer(struct hk_cmd_buffer *cmd);
