// Assemble the static and motion-capable traversal variants once. The motion
// tag is part of Metal's acceleration structure and intersector types.
#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

// Embed the same unescaped Metal literal that Flow interpolates. The film
// executable carries the shader even when rendered away from the checkout.
static NSString *dielectric_msl(void) {
    static const unsigned char bytes[] = {
#embed "../shading/materials/dielectric.blood"
    };
    NSString *file = [[NSString alloc] initWithBytes:bytes length:sizeof(bytes) encoding:NSUTF8StringEncoding];
    NSArray<NSString *> *parts = [file componentsSeparatedByString:@"\""];
    NSCAssert(parts.count == 3, @"Expected one Metal literal in dielectric.blood");
    return parts[1];
}

NSString *bs_trace_finite_msl(void) {
    static const char finite_bytes[] = {
#embed "shaders/pathtrace_finite.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(finite_bytes, sizeof(finite_bytes));
    return s;
}

static NSString *common_msl(void) {
    static const char common_bytes[] = {
#embed "shaders/pathtrace_msl_common.metal.inc"
    };
    static NSString *s;
    if (!s) s = [@[bs_embed_msl(common_bytes, sizeof(common_bytes)), bs_trace_finite_msl()] componentsJoinedByString:@"\n"];
    return s;
}

// Keep the tree, intersector and intersection-function tags identical in
// every library. Only instance motion needs a motion descriptor on the host.
NSString *bs_trace_traversal_msl(unsigned motion) {
    return [NSString stringWithFormat:@"#define MOVING %d\n#define DEFORMING %d\n"
                                      "#define WORLD_TAGS instancing%@%@",
                                      motion != BsStatic, (motion & BsDeform) != 0,
                                      (motion & BsRigid) ? @",instance_motion" : @"",
                                      (motion & BsDeform) ? @",primitive_motion" : @""];
}

NSString *bs_trace_ids_msl(unsigned motion) {
    static NSString *library[BsTraversalCount];
    if (library[motion]) return library[motion];
    static const char body_bytes[] = {
#embed "shaders/pathtrace_viewer_ids.metal.inc"
    };
    static NSString *body;
    if (!body) body = bs_embed_msl(body_bytes, sizeof(body_bytes));
    NSString *mode = bs_trace_traversal_msl(motion);
    library[motion] = [@[mode,bs_trace_constants(),common_msl(),bs_trace_maps(),bs_trace_ser(),body] componentsJoinedByString:@"\n"];
    return library[motion];
}

NSString *bs_trace_pick_msl(unsigned motion) {
    static NSString *library[BsTraversalCount];
    if (library[motion]) return library[motion];
    static const char body_bytes[] = {
#embed "shaders/pathtrace_pick.metal.inc"
    };
    static NSString *body;
    if (!body) body = bs_embed_msl(body_bytes, sizeof(body_bytes));
    NSString *mode = [bs_trace_traversal_msl(motion) stringByAppendingString:@"\n#define BS_SURFACE_ONLY 1"];
    library[motion] = [@[mode,bs_trace_constants(),common_msl(),bs_trace_sampling(),bs_trace_maps(),bs_trace_spheres_msl(),bs_trace_ser(),
                         bs_trace_ggx(),dielectric_msl(),bs_trace_openpbr(),bs_trace_fiber(),
                         bs_trace_surface(),bs_trace_spheres_surface_msl(),bs_trace_subsurface(),bs_trace_medium(),
                         bs_trace_corona(),bs_trace_light(),bs_trace_environment(),
                         bs_trace_restir(),body] componentsJoinedByString:@"\n"];
    return library[motion];
}

NSString *bs_trace_ggx_msl(void) {
    static NSString *library;
    if (library) return library;
    // directional_albedo() in pathtrace_ggx.metal.inc references MapBank.
    library = [@[bs_trace_traversal_msl(BsStatic),bs_trace_constants(),common_msl(),bs_trace_maps(),bs_trace_ggx()] componentsJoinedByString:@"\n"];
    return library;
}

// Slice a single top-level helper from an embedded MSL chunk so slim libraries
// share its exact definition without pulling in the rest of the chunk.
static NSString *extract_msl_fn(NSString *src, NSString *sig) {
    NSRange start = [src rangeOfString:sig];
    NSCAssert(start.location != NSNotFound, @"Missing MSL helper %@", sig);
    if (start.location == NSNotFound) return @"";
    const NSUInteger len = src.length;
    NSUInteger depth = 0;
    bool opened = false;
    for (NSUInteger i = start.location + start.length; i < len; ++i) {
        unichar ch = [src characterAtIndex:i];
        if (ch == '{') { ++depth; opened = true; }
        else if (ch == '}' && opened && --depth == 0)
            return [src substringWithRange:NSMakeRange(start.location, i + 1 - start.location)];
    }
    NSCAssert(false, @"Unterminated MSL helper %@", sig);
    return @"";
}

NSString *bs_trace_svgf_msl(void) {
    static NSString *library;
    if (library) return library;
    // pathtrace_svgf.metal.inc traces no rays; it reuses trace_finite() from
    // pathtrace_finite.metal.inc and the two 3x3 A-SVGF stratum helpers from restir.
    NSString *restir = bs_trace_restir();
    NSString *gradOff = extract_msl_fn(restir, @"uint2 gradient_offset(");
    NSString *gradPix = extract_msl_fn(restir, @"uint2 gradient_pixel(");
    library = [@[bs_trace_traversal_msl(BsStatic),bs_trace_constants(),common_msl(),bs_trace_environment(),
                 gradOff,gradPix,bs_trace_svgf()] componentsJoinedByString:@"\n"];
    return library;
}

static NSString *transport_msl(void) {
    static const char volume_bytes[] = {
#embed "shaders/pathtrace_msl_transport_volume.metal.inc"
    };
    static const char transport_bytes[] = {
#embed "shaders/pathtrace_msl_transport.metal.inc"
    };
    static const char surface_bytes[] = {
#embed "shaders/pathtrace_msl_transport_surface.metal.inc"
    };
    static const char glass_bytes[] = {
#embed "shaders/pathtrace_msl_transport_glass.metal.inc"
    };
    static const char scatter_bytes[] = {
#embed "shaders/pathtrace_msl_transport_scatter.metal.inc"
    };
    static NSString *s;
    if (!s) {
        s = [@[
            bs_embed_msl(volume_bytes, sizeof(volume_bytes)),
            bs_embed_msl(transport_bytes, sizeof(transport_bytes)),
            bs_embed_msl(surface_bytes, sizeof(surface_bytes)),
            bs_embed_msl(glass_bytes, sizeof(glass_bytes)),
            bs_embed_msl(scatter_bytes, sizeof(scatter_bytes)),
        ] componentsJoinedByString:@""];
    }
    return s;
}

// Lean surface tier for exposures without thermal/aether plumes or cryo fields.
// Shares the exact transport and kernel sources with bs_trace_ray_msl, omitting
// the pyro/cryo/aether/air/photon chunks and allowing path() to inline.
NSString *bs_trace_surface_msl(unsigned motion) {
    static NSString *library[BsTraversalCount];
    if (library[motion]) return library[motion];
    NSString *mode = [bs_trace_traversal_msl(motion) stringByAppendingString:@"\n#define BS_SURFACE_ONLY 1"];
    library[motion] = [@[mode,bs_trace_constants(),common_msl(),bs_trace_sampling(),bs_trace_maps(),bs_trace_spheres_msl(),bs_trace_ser(),
                         bs_trace_ggx(),dielectric_msl(),bs_trace_openpbr(),bs_trace_fiber(),
                         bs_trace_surface(),bs_trace_spheres_surface_msl(),bs_trace_subsurface(),bs_trace_medium(),
                         bs_trace_corona(),bs_trace_light(),bs_trace_environment(),
                         bs_trace_restir(),bs_trace_probes(),bs_trace_panel_msl(),
                         transport_msl(),bs_trace_kernel()] componentsJoinedByString:@"\n"];
    return library[motion];
}

NSString *bs_trace_ray_msl(unsigned motion) {
    static NSString *library[BsTraversalCount];
    if (library[motion]) return library[motion];
    NSString *mode = [bs_trace_traversal_msl(motion) stringByAppendingString:@"\n#define BS_SURFACE_ONLY 0"];
    library[motion] = [@[mode,bs_trace_constants(),common_msl(),bs_trace_sampling(),bs_trace_maps(),bs_trace_spheres_msl(),bs_trace_ser(),
                         bs_trace_ggx(),dielectric_msl(),bs_trace_openpbr(),bs_trace_fiber(),
                         bs_trace_surface(),bs_trace_spheres_surface_msl(),bs_trace_subsurface(),bs_trace_medium(),
                         bs_trace_pyro(),bs_trace_cryo(),bs_trace_aether(),
                         bs_trace_corona(),bs_trace_light(),bs_trace_environment(),
                         bs_trace_restir(),bs_trace_probes(),bs_trace_panel_msl(),transport_msl(),
                         bs_trace_kernel(),bs_trace_air(),bs_trace_photon()] componentsJoinedByString:@"\n"];
    return library[motion];
}

// Retained for pathtrace_chart_mac.m, whose diagnostic shader calls catmull_rom() from SVGF.
NSString *bs_trace_msl(unsigned motion) {
    static NSString *library[BsTraversalCount];
    if (library[motion]) return library[motion];
    library[motion] = [@[bs_trace_ray_msl(motion),bs_trace_svgf()] componentsJoinedByString:@"\n"];
    return library[motion];
}

#pragma GCC visibility pop
