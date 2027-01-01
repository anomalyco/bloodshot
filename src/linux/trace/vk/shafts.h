// Air3D single scattering after all path batches and optional spatial filter.
// Included by dispatch.c. The path set remains immutable while in flight.
#pragma once

static unsigned shaft_lamps(const World *w) {
  if (!w->c[BS_CAM_AIR_SIGMA_S]) return 0;
  unsigned count=0;
  for (unsigned j=0;j<w->light_count;j++) {
    const Material *m=&w->objects[w->lights[j]].m;
    if (m->lamp.x>0.f && m->finish.w!=BS_DRAW_STAR) count++;
  }
  return count;
}

static const char *shaft_prepare(Vulkan *v,const Exposure *e,unsigned bits,const Buffer *target) {
  if (e->cropped) return "cropped exposure";
  if (!target) {
    // Host-coherent write-only output for pt_shafts after raw AOVs / pt_filter.
    size_t bytes=(size_t)e->width*e->height*sizeof(V4);
    BS_CHECK(bs_vk_buffer(v,&v->shaftRead,bytes,BS_STORAGE,true));
    target=&v->shaftRead;
  }
  return bs_vk_shafts(v,bits,target);
}

static const char *shaft_dispatch(Vulkan *v,const Exposure *e,unsigned lamps,bool in_place,
                                  unsigned *submitted) {
  const float *c=e->world->c;
  uint64_t cost=(uint64_t)lamps*(unsigned)c[BS_CAM_AIR_STEPS]*(c[BS_CAM_AIR_VARIATION] ? 4u : 1u);
  for (unsigned pass=0;pass<2;pass++) {
    unsigned width=pass ? e->width : (e->width+1)/2;
    unsigned height=pass ? e->height : (e->height+1)/2;
    // Cap submissions separately from workgroup counts. Bilateral misses can
    // run a full march too; keep those strips bounded even at high step counts.
    unsigned rows=65535u*8u;
    if (!v->software) {
      uint64_t weight=pass && !c[BS_CAM_AIR_BILATERAL] ? 1u : cost;
      rows=4194304u/((uint64_t)width*(weight ? weight : 1u));
      if (rows>65535u*8u) rows=65535u*8u;
      if (rows>=8) rows&=~7u;
      if (!rows) rows=1;
    }
    for (unsigned y=0;y<height;y+=rows) {
      BS_CHECK(bs_vk_begin(v));
      if (!y) {
        // Reuse the 96 B/pixel path buffer for half-res fog only after
        // denoise and any raw transfer have consumed it. Then publish all
        // fog strips to the bilateral pass and the denoised plate to +=.
        bs_vk_barrier(v,BS_COMPUTE|BS_TRANSFER,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_READ_BIT,
                      BS_COMPUTE,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
      }
      unsigned h=rows<height-y ? rows : height-y;
      Tile t={y,h,pass,in_place};
      v->fn.CmdBindPipeline(v->cmd,VK_PIPELINE_BIND_POINT_COMPUTE,v->shafts.handle);
      v->fn.CmdBindDescriptorSets(v->cmd,VK_PIPELINE_BIND_POINT_COMPUTE,v->layout,0,1,&v->shaftSet,0,NULL);
      v->fn.CmdPushConstants(v->cmd,v->layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof t,&t);
      v->fn.CmdDispatch(v->cmd,(width+7)/8,(h+7)/8,1);
      if (pass && y+h==height) {
        bs_vk_barrier(v,BS_COMPUTE,VK_ACCESS_SHADER_WRITE_BIT,
                      BS_TRANSFER|VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_HOST_READ_BIT);
        // Leave the command buffer open for the final denoised copy.
        return NULL;
      }
      BS_CHECK(bs_vk_submit(v));
      (*submitted)++;
    }
  }
  return "empty Vulkan shaft exposure";
}
