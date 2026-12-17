// SPDX-License-Identifier: MIT
// Host contract test for patch 0057 (turnip: prefer sysmem for linear colour attachments).
// Extracts the production helper and the production get_optimal_mode() body from the
// patched Mesa source, then checks the linear rule, its attachment walk, and the order
// of every autotuner decision that must keep precedence over it.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

static constexpr uint32_t VK_ATTACHMENT_UNUSED = ~0u;
static constexpr uint32_t VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT = 0x1u;
static constexpr uint32_t VK_IMAGE_CREATE_SPARSE_BINDING_BIT = 0x1u;
static constexpr uint32_t TILE6_LINEAR = 0;
static constexpr uint32_t TILE6_TILED = 2;

#ifndef PRIu32
#define PRIu32 "u"
#endif

struct fdl_layout {
   uint32_t tile_mode = TILE6_LINEAR;
   uint32_t width0 = 4096;
   uint32_t linear_fallback_threshold_texels = 2048;
   bool tile_all = false;
};

/* Mirrors fdl_level_linear()/fdl_tile_mode() in src/freedreno/fdl/freedreno_layout.h. */
static bool test_fdl_level_linear(const fdl_layout *layout, int level)
{
   if (layout->tile_all)
      return false;
   unsigned w = layout->width0 >> level;
   if (w == 0)
      w = 1;
   return w < layout->linear_fallback_threshold_texels;
}

static uint32_t fdl_tile_mode(const fdl_layout *layout, int level)
{
   if (layout->tile_mode && test_fdl_level_linear(layout, level))
      return TILE6_LINEAR;
   return layout->tile_mode;
}

struct tu_device_memory {
   bool lazy = false;
   void *bo = nullptr;
};

struct vk_image {
   uint32_t create_flags = 0;
};

struct tu_image {
   fdl_layout layout[1];
   vk_image vk;
   tu_device_memory *mem = nullptr;
};

struct vk_image_view {
   uint32_t base_mip_level = 0;
};

struct tu_image_view {
   tu_image *image = nullptr;
   vk_image_view vk;
};

struct tu_subpass_attachment {
   uint32_t attachment = VK_ATTACHMENT_UNUSED;
};

struct tu_subpass {
   uint32_t color_count = 0;
   const tu_subpass_attachment *color_attachments = nullptr;
   tu_subpass_attachment depth_stencil_attachment;
};

struct tu_render_pass_attachment {
   uint32_t samples = 1;
   bool load = false;
   bool load_stencil = false;
   bool store = false;
   bool store_stencil = false;
};

struct tu_render_pass {
   bool has_fdm = false;
   bool has_msrtss = false;
   uint32_t subpass_count = 1;
   tu_subpass *subpasses = nullptr;
   uint32_t attachment_count = 0;
   tu_render_pass_attachment *attachments = nullptr;
   uint32_t sysmem_bandwidth_per_pixel = 0;
   uint32_t gmem_bandwidth_per_pixel = 0;
};

struct tu_framebuffer {
   uint32_t attachment_count = 0;
};

struct tu_device {
   int unused = 0;
};

struct tu_render_pass_state {
   const char *force_render_mode_reason = nullptr;
   bool sysmem_single_prim_mode = false;
   uint32_t drawcall_count = 5;
   uint64_t drawcall_bandwidth_per_sample_sum = 0;
};

struct tu_lrz_state {
   const tu_image_view *image_view = nullptr;
};

struct tu_cmd_state {
   const tu_render_pass *pass = nullptr;
   const tu_framebuffer *framebuffer = nullptr;
   tu_render_pass_state rp;
   const tu_image_view **attachments = nullptr;
   tu_lrz_state lrz;
};

enum class render_mode : uint8_t {
   SYSMEM,
   GMEM,
};

enum class algorithm : uint8_t {
   BANDWIDTH = 0,
   PROFILED = 1,
   PROFILED_IMM = 2,
   PREFER_GMEM = 3,
   PREFER_SYSMEM = 4,
};

enum class mod_flag : uint8_t {
   PREEMPT_OPTIMIZE = 0,
   TUNE_SMALL = 1,
   BIG_GMEM = 2,
};

struct config_t {
   uint32_t flags = 0;
   uint32_t algos = 0;

   bool test(mod_flag flag) const { return flags & (1u << static_cast<unsigned>(flag)); }
   bool is_enabled(algorithm algo) const { return algos & (1u << static_cast<unsigned>(algo)); }
   void disable(mod_flag flag) { flags &= ~(1u << static_cast<unsigned>(flag)); }
   void enable_flag(mod_flag flag) { flags |= 1u << static_cast<unsigned>(flag); }
   void enable_algorithm(algorithm algo) { algos |= 1u << static_cast<unsigned>(algo); }
};

struct tu_cmd_buffer;

struct rp_latency_info {
   bool seen_latency_spike = false;
   bool mark_rp_as_sensitive = false;
};

struct rp_key {
   uint64_t hash = 0;
   explicit rp_key(uint64_t hash) : hash(hash) {}
   rp_key(const tu_render_pass *, const tu_framebuffer *, const tu_cmd_buffer *);
};

using rp_key_opt = std::optional<rp_key>;

struct rp_history {
   struct preempt_optimize_t {
      bool sensitive = false;
      void mark_as_latency_sensitive() { sensitive = true; }
      bool is_latency_sensitive() const { return sensitive; }
   } preempt_optimize;

   struct profiled_algo_t {
      render_mode get_optimal_mode(rp_history &history);
   } profiled;

   struct bandwidth_algo_t {
      render_mode get_optimal_mode(rp_history &history,
                                   const tu_cmd_state *cmd_state,
                                   const tu_render_pass *pass,
                                   const tu_framebuffer *framebuffer,
                                   const tu_render_pass_state *rp_state);
   } bandwidth;
};

struct rp_history_handle {
   rp_history *history = nullptr;
   rp_history &operator*() const { return *history; }
};

struct rp_entry {
   int unused = 0;
};
using rp_ctx_t = rp_entry *;

struct cmd_buf_ctx {
   rp_key generate_rp_key(const tu_render_pass *pass,
                          const tu_framebuffer *framebuffer,
                          const tu_cmd_buffer *cmd);
   rp_entry *attach_rp_entry(tu_device *device, rp_history_handle &&history, config_t config,
                             uint32_t draw_count);
};

struct tu_cmd_buffer {
   tu_cmd_state state;
   cmd_buf_ctx autotune_ctx;
   uint32_t usage_flags = 0;
};

static bool enabled = true;

struct Harness {
   config_t config;
   rp_history history;
   rp_latency_info latency_info;
   rp_entry entry;
   tu_device device;
   render_mode profiled_mode = render_mode::GMEM;
   render_mode bandwidth_mode = render_mode::SYSMEM;
   unsigned profiled_calls = 0;
   unsigned bandwidth_calls = 0;

   void reset()
   {
      config = {};
      history = {};
      latency_info = {};
      profiled_mode = render_mode::GMEM;
      bandwidth_mode = render_mode::SYSMEM;
      profiled_calls = 0;
      bandwidth_calls = 0;
      enabled = true;
   }
};

static Harness *g_state = nullptr;

struct active_config_t {
   config_t load() const { return g_state->config; }
} active_config;

static void at_log_base_h(const char *, ...) {}
static const char *render_mode_str(render_mode mode)
{
   return mode == render_mode::SYSMEM ? "SYSMEM" : "GMEM";
}

static rp_latency_info get_rp_latency_info(uint64_t, bool)
{
   return g_state->latency_info;
}

static rp_history_handle find_or_create_rp_history(const rp_key &)
{
   return rp_history_handle{&g_state->history};
}

rp_key::rp_key(const tu_render_pass *, const tu_framebuffer *, const tu_cmd_buffer *)
   : hash(0x5a17u)
{
}

rp_key cmd_buf_ctx::generate_rp_key(const tu_render_pass *, const tu_framebuffer *,
                                    const tu_cmd_buffer *)
{
   return rp_key(0x1234u);
}

rp_entry *cmd_buf_ctx::attach_rp_entry(tu_device *, rp_history_handle &&, config_t, uint32_t)
{
   return &g_state->entry;
}

render_mode rp_history::profiled_algo_t::get_optimal_mode(rp_history &)
{
   g_state->profiled_calls++;
   return g_state->profiled_mode;
}

render_mode rp_history::bandwidth_algo_t::get_optimal_mode(rp_history &, const tu_cmd_state *,
                                                           const tu_render_pass *,
                                                           const tu_framebuffer *,
                                                           const tu_render_pass_state *)
{
   g_state->bandwidth_calls++;
   return g_state->bandwidth_mode;
}

#include "linear_colour_helper.inc"

static render_mode production_get_optimal_mode(tu_cmd_buffer *cmd_buffer, rp_ctx_t *rp_ctx,
                                               rp_key_opt key_opt)
{
   tu_device *device = &g_state->device;
   (void)device;
#include "get_optimal_mode_body.inc"
}

struct Fixture {
   tu_image images[8];
   tu_device_memory mems[8];
   tu_image_view views[8];
   const tu_image_view *attachment_ptrs[8] = {};
   tu_subpass_attachment color_slots[3][4] = {};
   tu_subpass subpasses[3] = {};
   tu_render_pass_attachment pass_atts[8] = {};
   tu_render_pass pass;
   tu_framebuffer framebuffer;
   tu_cmd_buffer cmd;

   Fixture()
   {
      for (unsigned s = 0; s < 3; s++) {
         subpasses[s].color_attachments = color_slots[s];
         subpasses[s].color_count = 0;
      }
      pass.subpasses = subpasses;
      pass.subpass_count = 1;
      pass.attachments = pass_atts;
      pass.attachment_count = 0;
      cmd.state.pass = &pass;
      cmd.state.framebuffer = &framebuffer;
      cmd.state.attachments = attachment_ptrs;
   }

   void bind_image(unsigned idx, uint32_t tile_mode, uint32_t base_mip_level = 0,
                   uint32_t width0 = 4096, uint32_t threshold = 2048, bool tile_all = false)
   {
      images[idx].layout[0].tile_mode = tile_mode;
      images[idx].layout[0].width0 = width0;
      images[idx].layout[0].linear_fallback_threshold_texels = threshold;
      images[idx].layout[0].tile_all = tile_all;
      views[idx].image = &images[idx];
      views[idx].vk.base_mip_level = base_mip_level;
      attachment_ptrs[idx] = &views[idx];
      if (idx + 1 > framebuffer.attachment_count)
         framebuffer.attachment_count = idx + 1;
   }

   void make_lazy(unsigned idx, bool backed = false)
   {
      mems[idx].lazy = true;
      mems[idx].bo = backed ? &mems[idx] : nullptr;
      images[idx].mem = &mems[idx];
   }

   void bind_color(unsigned subpass_idx, unsigned color_idx, int attachment_idx)
   {
      color_slots[subpass_idx][color_idx].attachment =
         attachment_idx < 0 ? VK_ATTACHMENT_UNUSED : static_cast<uint32_t>(attachment_idx);
      if (color_idx + 1 > subpasses[subpass_idx].color_count)
         subpasses[subpass_idx].color_count = color_idx + 1;
   }
};

struct Decision {
   render_mode mode;
   const char *reason;
   unsigned profiled_calls;
   unsigned bandwidth_calls;
};

static Decision decide(Fixture &f, rp_key_opt key_opt = std::nullopt)
{
   f.cmd.state.rp.force_render_mode_reason = nullptr;
   g_state->profiled_calls = 0;
   g_state->bandwidth_calls = 0;
   rp_ctx_t ctx = nullptr;
   render_mode mode = production_get_optimal_mode(&f.cmd, &ctx, std::move(key_opt));
   return Decision{mode, f.cmd.state.rp.force_render_mode_reason, g_state->profiled_calls,
                   g_state->bandwidth_calls};
}

static void expect(bool condition, const char *what)
{
   if (!condition) {
      std::fprintf(stderr, "FAIL: %s\n", what);
      std::abort();
   }
}

static void check_linear_and_tiled()
{
   Fixture f;
   f.bind_image(0, TILE6_LINEAR);
   f.bind_color(0, 0, 0);
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   Decision d = decide(f);
   expect(d.mode == render_mode::SYSMEM, "linear colour attachment selects SYSMEM");
   expect(d.reason && std::strcmp(d.reason, "Linear colour attachment") == 0,
          "linear colour attachment records its forced reason");
   expect(d.bandwidth_calls == 0 && d.profiled_calls == 0,
          "linear colour attachment bypasses bandwidth and profiled algorithms");

   Fixture t;
   t.bind_image(0, TILE6_TILED);
   t.bind_color(0, 0, 0);
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   Decision dt = decide(t);
   expect(dt.mode == render_mode::GMEM, "tiled colour attachment defers to bandwidth (GMEM)");
   expect(dt.reason == nullptr, "tiled colour attachment records no forced reason");
   expect(dt.bandwidth_calls == 1, "tiled colour attachment reaches bandwidth_algo");

   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::SYSMEM;
   dt = decide(t);
   expect(dt.mode == render_mode::SYSMEM, "tiled colour attachment defers to bandwidth (SYSMEM)");
   expect(dt.reason == nullptr && dt.bandwidth_calls == 1,
          "tiled colour attachment keeps bandwidth decision, not a forced SYSMEM");

   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::SYSMEM;
   d = decide(f);
   expect(d.mode == render_mode::SYSMEM && d.bandwidth_calls == 0 &&
             std::strcmp(d.reason, "Linear colour attachment") == 0,
          "linear rule works when bandwidth would also select SYSMEM");
}

static void check_attachment_walk()
{
   /* Mixed colour attachments in one subpass, and across subpasses. */
   Fixture f;
   f.bind_image(0, TILE6_TILED);
   f.bind_image(1, TILE6_LINEAR);
   f.bind_color(0, 0, 0);
   f.bind_color(0, 1, 1);
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   Decision d = decide(f);
   expect(d.mode == render_mode::SYSMEM &&
             d.reason && std::strcmp(d.reason, "Linear colour attachment") == 0,
          "mixed tiled/linear attachments in one subpass select SYSMEM");

   Fixture m;
   m.bind_image(0, TILE6_TILED);
   m.bind_image(1, TILE6_LINEAR);
   m.bind_color(0, 0, 0);
   m.pass.subpass_count = 2;
   m.bind_color(1, 0, 1);
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   d = decide(m);
   expect(d.mode == render_mode::SYSMEM &&
             d.reason && std::strcmp(d.reason, "Linear colour attachment") == 0,
          "linear colour attachment in a later subpass selects SYSMEM for the pass");

   Fixture all_tiled;
   all_tiled.bind_image(0, TILE6_TILED);
   all_tiled.bind_image(1, TILE6_TILED);
   all_tiled.bind_color(0, 0, 0);
   all_tiled.pass.subpass_count = 2;
   all_tiled.bind_color(1, 0, 1);
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   d = decide(all_tiled);
   expect(d.mode == render_mode::GMEM && d.reason == nullptr && d.bandwidth_calls == 1,
          "all-tiled multi-subpass pass defers to bandwidth");

   /* VK_ATTACHMENT_UNUSED must not index cmd_state->attachments. */
   Fixture unused;
   unused.bind_image(0, TILE6_TILED);
   unused.bind_color(0, 0, -1);
   unused.bind_color(0, 1, 0);
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   d = decide(unused);
   expect(d.mode == render_mode::GMEM && d.reason == nullptr && d.bandwidth_calls == 1,
          "VK_ATTACHMENT_UNUSED colour slot is ignored");

   /* A null view at a used colour slot must not dereference. */
   Fixture null_view;
   null_view.bind_image(0, TILE6_LINEAR);
   null_view.bind_color(0, 0, 0);
   null_view.attachment_ptrs[0] = nullptr;
   null_view.bind_image(1, TILE6_TILED);
   null_view.bind_color(0, 1, 1);
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   d = decide(null_view);
   expect(d.mode == render_mode::GMEM && d.reason == nullptr && d.bandwidth_calls == 1,
          "null colour attachment view is ignored");

   /* Only colour attachments are inspected; a linear depth view does not trigger the colour rule. */
   Fixture depth;
   depth.bind_image(0, TILE6_TILED);
   depth.bind_image(1, TILE6_LINEAR);
   depth.bind_color(0, 0, 0);
   depth.subpasses[0].depth_stencil_attachment.attachment = 1;
   depth.pass.attachment_count = 2;
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   d = decide(depth);
   expect(d.mode == render_mode::GMEM && d.reason == nullptr && d.bandwidth_calls == 1,
          "linear depth attachment alone is outside the colour-attachment rule");
}

static void check_view_mip_distinction()
{
   /* Mesa's hardware view tile mode is fdl_tile_mode(layout, iview->vk.base_mip_level)
    * (fd6_view.cc), while patch 0057 deliberately checks the base layout:
    * image->layout[0].tile_mode.  A linearly tiled base image whose small mip falls
    * back linear must therefore be documented, not silently treated as view-linear. */
   Fixture f;
   f.bind_image(0, TILE6_TILED, 2, 4096, 2048, false);
   f.bind_color(0, 0, 0);
   expect(fdl_tile_mode(&f.images[0].layout[0], 2) == TILE6_LINEAR,
          "fixture: view level 2 is hardware-linear while the base layout is tiled");
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   Decision d = decide(f);
   expect(d.mode == render_mode::GMEM && d.reason == nullptr && d.bandwidth_calls == 1,
          "linear-fallback mip of a tiled image keeps the conservative base-layout rule");

   /* The base image itself linear is covered regardless of view mip. */
   f.bind_image(0, TILE6_LINEAR, 2, 4096, 2048, false);
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   d = decide(f);
   expect(d.mode == render_mode::SYSMEM && d.reason &&
             std::strcmp(d.reason, "Linear colour attachment") == 0,
          "linear base layout is detected even for a nonzero view base mip");

   /* A view of a tiled image at mip 0 remains tiled in both checks. */
   f.bind_image(0, TILE6_TILED, 0, 4096, 2048, false);
   expect(fdl_tile_mode(&f.images[0].layout[0], 0) == TILE6_TILED,
          "fixture: mip 0 stays tiled");
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   d = decide(f);
   expect(d.mode == render_mode::GMEM && d.reason == nullptr && d.bandwidth_calls == 1,
          "tiled base image view defers to bandwidth");
}

static void check_precedence()
{
   Fixture f;
   f.bind_image(0, TILE6_LINEAR);
   f.bind_color(0, 0, 0);

   /* Profiled algorithms are chosen before the bandwidth branch. */
   for (algorithm prof : {algorithm::PROFILED, algorithm::PROFILED_IMM}) {
      g_state->reset();
      g_state->config.enable_algorithm(algorithm::BANDWIDTH);
      g_state->config.enable_algorithm(prof);
      g_state->profiled_mode = render_mode::GMEM;
      Decision d = decide(f);
      expect(d.mode == render_mode::GMEM && d.reason == nullptr &&
                d.profiled_calls == 1 && d.bandwidth_calls == 0,
             "profiled algorithm keeps precedence over the linear colour rule");
      expect(!(f.cmd.state.rp.force_render_mode_reason),
             "profiled result is not labelled as the linear forced rule");
   }

   /* Forced-GMEM early checks. */
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   f.cmd.state.rp.sysmem_single_prim_mode = true;
   Decision d = decide(f);
   expect(d.mode == render_mode::GMEM && d.reason &&
             std::strcmp(d.reason, "Uses SINGLE_PRIM_MODE, which is expensive in sysmem") == 0 &&
             d.bandwidth_calls == 0,
          "SINGLE_PRIM_MODE forced GMEM keeps precedence");
   f.cmd.state.rp.sysmem_single_prim_mode = false;

   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   f.pass.has_fdm = true;
   d = decide(f);
   expect(d.mode == render_mode::GMEM && d.reason &&
             std::strcmp(d.reason, "Uses a fragment density map") == 0 && d.bandwidth_calls == 0,
          "fragment density map forced GMEM keeps precedence");
   f.pass.has_fdm = false;

   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   f.pass.has_msrtss = true;
   d = decide(f);
   expect(d.mode == render_mode::GMEM && d.reason && std::strcmp(d.reason, "Uses MSRTSS") == 0 &&
             d.bandwidth_calls == 0,
          "MSRTSS forced GMEM keeps precedence");
   f.pass.has_msrtss = false;

   Fixture ms;
   ms.bind_image(0, TILE6_LINEAR);
   ms.bind_color(0, 0, 0);
   ms.pass.attachment_count = 1;
   ms.pass.attachments[0].samples = 4;
   ms.pass.attachments[0].store = false;
   ms.pass.attachments[0].store_stencil = false;
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   d = decide(ms);
   expect(d.mode == render_mode::GMEM && d.bandwidth_calls == 0,
          "unstored multisampled attachment forced GMEM keeps precedence");

   /* Early-return rules (prefer_gmem, prefer_sysmem, big_gmem). */
   Fixture early;
   early.bind_image(0, TILE6_LINEAR);
   early.bind_color(0, 0, 0);
   early.cmd.state.rp.drawcall_count = 5;
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->config.enable_algorithm(algorithm::PREFER_GMEM);
   d = decide(early);
   expect(d.mode == render_mode::GMEM && d.reason &&
             std::strcmp(d.reason, "TU_AUTOTUNE_ALGO=prefer_gmem") == 0 &&
             d.bandwidth_calls == 0,
          "prefer_gmem early return keeps precedence");

   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->config.enable_algorithm(algorithm::PREFER_SYSMEM);
   d = decide(early);
   expect(d.mode == render_mode::SYSMEM && d.reason &&
             std::strcmp(d.reason, "TU_AUTOTUNE_ALGO=prefer_sysmem") == 0 &&
             d.bandwidth_calls == 0,
          "prefer_sysmem early return keeps its own reason");

   early.cmd.state.rp.drawcall_count = 10;
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->config.enable_flag(mod_flag::BIG_GMEM);
   d = decide(early);
   expect(d.mode == render_mode::GMEM && d.reason &&
             std::strcmp(d.reason, "TU_AUTOTUNE_FLAGS=big_gmem") == 0 &&
             d.bandwidth_calls == 0,
          "big_gmem early return keeps precedence");

   /* Preemption latency risk is checked after history lookup, before profiled/bandwidth. */
   early.cmd.state.rp.drawcall_count = 5;
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->config.enable_flag(mod_flag::PREEMPT_OPTIMIZE);
   g_state->latency_info.seen_latency_spike = true;
   g_state->history.preempt_optimize.sensitive = true;
   d = decide(early);
   expect(d.mode == render_mode::GMEM && d.reason &&
             std::strcmp(d.reason, "High preemption latency risk") == 0 &&
             d.bandwidth_calls == 0,
          "high preemption latency risk keeps precedence");

   /* Disabled and simultaneous-use early returns also precede the bandwidth branch. */
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   enabled = false;
   d = decide(f);
   expect(d.mode == render_mode::SYSMEM && d.reason &&
             std::strcmp(d.reason, "Autotuner is disabled") == 0 && d.bandwidth_calls == 0,
          "disabled autotuner keeps precedence");
   enabled = true;

   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   f.cmd.usage_flags |= VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   d = decide(f);
   expect(d.mode == render_mode::SYSMEM && d.reason &&
             std::strcmp(d.reason, "VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT") == 0 &&
             d.bandwidth_calls == 0,
          "simultaneous use keeps precedence");
   f.cmd.usage_flags = 0;

   /* Small-pass handling from patch 0047 runs before the bandwidth branch. */
   Fixture small;
   small.bind_image(0, TILE6_LINEAR);
   small.bind_color(0, 0, 0);
   small.cmd.state.rp.drawcall_count = 1;
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   d = decide(small);
   expect(d.mode == render_mode::SYSMEM && d.reason &&
             std::strcmp(d.reason, "Too few draws to tune") == 0 && d.bandwidth_calls == 0,
          "ignore_small_rp keeps precedence over the linear rule");

   /* When 0047's small-pass test sends the pass to bandwidth, 0057 still overrides the
    * bandwidth result for a linear attachment.  This is the interaction to watch. */
   small.pass.sysmem_bandwidth_per_pixel = 12;
   small.pass.gmem_bandwidth_per_pixel = 4;
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   d = decide(small);
   expect(d.mode == render_mode::SYSMEM && d.reason &&
             std::strcmp(d.reason, "Linear colour attachment") == 0 && d.bandwidth_calls == 0,
          "linear rule overrides 0047 small-pass bandwidth when the pass is linear");

   Fixture small_tiled;
   small_tiled.bind_image(0, TILE6_TILED);
   small_tiled.bind_color(0, 0, 0);
   small_tiled.cmd.state.rp.drawcall_count = 1;
   small_tiled.pass.sysmem_bandwidth_per_pixel = 12;
   small_tiled.pass.gmem_bandwidth_per_pixel = 4;
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   d = decide(small_tiled);
   expect(d.mode == render_mode::GMEM && d.reason == nullptr && d.bandwidth_calls == 1,
          "tiled small pass reaches bandwidth and can select GMEM");
}

static void check_gmem_avoidable_lazy_guard()
{
   /* Linear colour pass with an unbacked, non-loaded/non-stored lazy attachment
    * (e.g. active memoryless MSAA / depth-stencil) must NOT force SYSMEM. */
   Fixture f;
   f.bind_image(0, TILE6_LINEAR);
   f.bind_image(1, TILE6_TILED);
   f.make_lazy(1, false);
   f.bind_color(0, 0, 0);
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   Decision d = decide(f);
   expect(d.mode == render_mode::GMEM && d.reason == nullptr && d.bandwidth_calls == 1,
          "unbacked GMEM-avoidable lazy attachment defers linear pass to bandwidth");

   /* Once the lazy attachment is already backed, SYSMEM incurs no new allocation. */
   f.make_lazy(1, true);
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   d = decide(f);
   expect(d.mode == render_mode::SYSMEM && d.reason &&
             std::strcmp(d.reason, "Linear colour attachment") == 0 && d.bandwidth_calls == 0,
          "already-backed lazy attachment still allows linear SYSMEM");

   /* Unbacked lazy attachment that is loaded or stored would also allocate in GMEM. */
   f.make_lazy(1, false);
   f.pass_atts[1].store = true;
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   d = decide(f);
   expect(d.mode == render_mode::SYSMEM && d.reason &&
             std::strcmp(d.reason, "Linear colour attachment") == 0 && d.bandwidth_calls == 0,
          "stored lazy attachment still allows linear SYSMEM");
   f.pass_atts[1].store = false;

   f.pass_atts[1].load = true;
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   d = decide(f);
   expect(d.mode == render_mode::SYSMEM && d.reason &&
             std::strcmp(d.reason, "Linear colour attachment") == 0 && d.bandwidth_calls == 0,
          "loaded lazy attachment still allows linear SYSMEM");
   f.pass_atts[1].load = false;

   /* Sparse-bound or LRZ image view is not treated as a GMEM-avoidable lazy attachment. */
   f.images[1].vk.create_flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   d = decide(f);
   expect(d.mode == render_mode::SYSMEM && d.bandwidth_calls == 0,
          "sparse-bound lazy attachment still allows linear SYSMEM");
   f.images[1].vk.create_flags = 0;

   f.cmd.state.lrz.image_view = &f.views[1];
   g_state->reset();
   g_state->config.enable_algorithm(algorithm::BANDWIDTH);
   g_state->bandwidth_mode = render_mode::GMEM;
   d = decide(f);
   expect(d.mode == render_mode::SYSMEM && d.bandwidth_calls == 0,
          "LRZ image view still allows linear SYSMEM");
   f.cmd.state.lrz.image_view = nullptr;
}

int main()
{
   Harness state;
   g_state = &state;
   check_linear_and_tiled();
   check_attachment_walk();
   check_view_mip_distinction();
   check_precedence();
   check_gmem_avoidable_lazy_guard();
   std::puts("linear colour sysmem: attachment walk, view-mip distinction, forced rules, profiled precedence and lazy guard passed");
   return 0;
}
