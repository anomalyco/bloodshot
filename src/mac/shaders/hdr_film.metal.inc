// AgX base view (Troy Sobotka): Rec.709 inset, 16.5-stop log allocation,
// polynomial fit to the sigmoid, inverse inset and display-linear EOTF.
// Constants mirror src/gpu/color_transfer_abi.h (checked by tools/layouts/constants.blood).
inline float3 agx(float3 x,float slope) {
    const float3x3 inset = float3x3(float3(.84247906,.04232824,.04237565),
                                    float3(.07843360,.87846864,.07843360),
                                    float3(.07922375,.07916613,.87914297));
    const float3x3 outset = float3x3(float3(1.196879,-.05289685,-.05297164),
                                     float3(-.09802088,1.151903,-.09804345),
                                     float3(-.09902974,-.09896118,1.151074));
    x = saturate((log2(max(inset*x, 1e-7f)) + 12.47393f) / 16.5f);
    // log2(0.18) sits ten stops into the 16.5-stop allocation.
    if (slope!=1) x=saturate((x-10.f/16.5f)*slope+10.f/16.5f);
    float3 x2 = x*x, x4 = x2*x2;
    x = 15.5f*x4*x2 - 40.14f*x4*x + 31.96f*x4 - 6.868f*x2*x + .4298f*x2 + .1191f*x - .00232f;
    return pow(saturate(outset*x), float3(2.2f));
}

// Uniform gain, then a common soft full well on the three photosites. The
// response has unit slope at black and approaches 4 (two stops over white).
// AgX still performs the view transform. No image statistics or scene IDs.
inline float3 sensor_exposure(float3 x, float ev, float shoulder) {
    x *= exp2(ev);
    if (shoulder > 0) {
        float3 wells = max(x, 0.f) * .25f;
        x = mix(x, x * rsqrt(1.f + wells*wells), shoulder);
    }
    return x;
}

inline float agx_ocio_hue(float3 c) {
    float mx = max(c.r, max(c.g, c.b));
    float mn = min(c.r, min(c.g, c.b));
    float d = mx - mn;
    if (d <= 0.0f) return 0.0f;
    float h = (mx == c.r) ? (c.g - c.b) / d : (mx == c.g) ? (c.b - c.r) / d + 2.0f : (c.r - c.g) / d + 4.0f;
    h *= 1.0f / 6.0f;
    return h < 0.0f ? h + 1.0f : h;
}

// Blender 5.2 piecewise power-sigmoid (pivot x=10/16.5, y=0.18^(1/2.4), slope=2.4, powers=1.5).
inline float agx_ocio_curve(float x) {
    const float xp = 0.606060606f, yp = 0.489437090f;
    float s = x < xp ? -0.565675607f : 0.715198286f;
    float t = max(2.4f * (x - xp) / s, 0.0f);
    return s * (t / pow(1.0f + t * sqrt(t), 2.0f / 3.0f)) + yp;
}

// Opt-in exact Blender 5.2.2 LTS OCIO `AgX Base Rec.1886` -> display-linear Rec.709 transform
// (matches `AgX_Base_sRGB.cube` lattice nodes to <= 0.001/255, closing the legacy 2.2-gamma
// polynomial offset of +5.8..+13.8/255 in `agx()`). Selected via `p.look.y` (slot 21).
inline float3 agx_ocio(float3 x, float slope) {
    // Combined Linear Rec.709 -> Rec.2020 -> AgX Log rotated inset (column-major).
    const float3x3 inset = float3x3(
        float3(0.544812996f, 0.140415538f, 0.088811903f),
        float3(0.373796137f, 0.754143246f, 0.178885106f),
        float3(0.081390866f, 0.105441215f, 0.732302991f));
    // Combined unrotated Rec.2020 outset -> Linear Rec.709 (column-major).
    const float3x3 outset = float3x3(
        float3( 1.964894029f, -0.299309079f, -0.164356444f),
        float3(-0.856007909f,  1.326391892f, -0.238207402f),
        float3(-0.108886120f, -0.027082813f,  1.402563846f));
    float3 c = inset * max(x, float3(0.0f));
    float pre_h = agx_ocio_hue(c);
    float3 l = (log2(max(c, float3(1e-10f))) + 12.47393119f) * (1.0f / 16.5f);
    if (slope != 1.0f) l = (l - (10.0f / 16.5f)) * slope + (10.0f / 16.5f);
    l = clamp(l, float3(-10.0f), float3(10.0f));
    float3 sg = max(float3(agx_ocio_curve(l.r), agx_ocio_curve(l.g), agx_ocio_curve(l.b)), float3(0.0f));
    float3 y = pow(sg, float3(2.4f));
    // Retain 40% of the per-channel HSV hue shift after formation (60% restored to pre-inset hue).
    float mx = max(y.r, max(y.g, y.b));
    float mn = min(y.r, min(y.g, y.b));
    float d = mx - mn;
    if (d > 1e-12f && mx > 0.0f) {
        float post_h = agx_ocio_hue(y);
        float dh = post_h - pre_h;
        if (dh > 0.5f) post_h -= 1.0f;
        else if (dh < -0.5f) post_h += 1.0f;
        float h = fract(pre_h + 0.4f * (post_h - pre_h)) * 6.0f;
        float3 rgb = saturate(abs(fmod(h + float3(0.0f, 4.0f, 2.0f), 6.0f) - 3.0f) - 1.0f);
        y = float3(mn) + rgb * d;
    }
    y = outset * y;
    // Lower sRGB guard rail (offset negative channels and restore CIE 2015 D65 luminance).
    float y_mn = min(y.r, min(y.g, y.b));
    if (y_mn < 0.0f) {
        const float3 lum_w = float3(0.21035114f, 0.64979777f, 0.13985109f);
        float Y = dot(y, lum_w);
        Y = mix(2.0f * Y - y_mn, Y, Y > 0.0f ? saturate(pow(Y, 0.08f)) : 0.0f);
        float3 yo = y - y_mn;
        float Yn = dot(yo, lum_w);
        Yn = mix(2.0f * Yn, Yn, Yn > 0.0f ? saturate(pow(Yn, 0.08f)) : 0.0f);
        y = yo * (Yn > Y ? Y / max(Yn, 1e-12f) : 1.0f);
    }
    return saturate(y);
}

// A short isotropic spread in the negative, before dye transfer. Four
// bilinear taps give a separable 3x3 kernel. Leave lettering off the negative.
inline float3 negative_spread(texture2d<float> src, float2 uv, float2 size, float3 centre, float amount) {
    float2 a = min(.76f, .51f*size.y/1080.f) / size;
    float2 b = float2(a.x,-a.y);
    float3 halo = src.sample(lin_clamp,uv+a).rgb+src.sample(lin_clamp,uv-a).rgb
                + src.sample(lin_clamp,uv+b).rgb+src.sample(lin_clamp,uv-b).rgb;
    return mix(centre,halo*.25f,amount);
}

inline float3 cn_sample_lin(texture2d<float, access::sample> src, float2 uv) {
    float3 v = src.sample(lin_clamp, uv, level(0.0f)).rgb;
    bool3 bad = (as_type<uint3>(v) & 0x7fffffffu) >= 0x7f800000u;
    return clamp(select(v, float3(0.0f), bad), -65504.0f, 65504.0f);
}

// Isotropic radial lens MTF micro-softness in linear light (9 taps; smoothly
// ramps in 4 outer axial taps across sigma in (1.8, 2.6) px).
inline float3 cn_mtf_soften(texture2d<float, access::sample> src, float2 uv, float2 size,
                            float3 centre, float sigma) {
    float step = max(1.0f, sigma * 0.85f);
    float w1 = exp(-0.5f * (step * step) / (sigma * sigma));
    if (w1 < 1.0e-5f) return centre;
    float w2 = w1 * w1;
    float2 dx = float2(step / size.x, 0.0f);
    float2 dy = float2(0.0f, step / size.y);
    float3 acc = centre + (cn_sample_lin(src, uv + dx) + cn_sample_lin(src, uv - dx)
                         + cn_sample_lin(src, uv + dy) + cn_sample_lin(src, uv - dy)) * w1;
    float wsum = 1.0f + 4.0f * w1;
    if (w2 >= 1.0e-5f) {
        acc += (cn_sample_lin(src, uv + dx + dy) + cn_sample_lin(src, uv + dx - dy)
              + cn_sample_lin(src, uv - dx + dy) + cn_sample_lin(src, uv - dx - dy)) * w2;
        wsum += 4.0f * w2;
    }
    if (sigma > 1.8f) {
        float w3 = (w2 * w2) * smoothstep(1.8f, 2.6f, sigma);
        acc += (cn_sample_lin(src, uv + 2.0f * dx) + cn_sample_lin(src, uv - 2.0f * dx)
              + cn_sample_lin(src, uv + 2.0f * dy) + cn_sample_lin(src, uv - 2.0f * dy)) * w3;
        wsum += 4.0f * w3;
    }
    return acc / wsum;
}

// Subtractive CMY dye absorption in linear scene light before AgX: deepens luminance on
// saturated hues while keeping near-neutrals and extreme speculars intact.
inline float3 cn_subtractive_dye(float3 exposed, float amount) {
    float3 ep = max(exposed, float3(0.0f));
    float mx = max(ep.r, max(ep.g, ep.b));
    float mn = min(ep.r, min(ep.g, ep.b));
    float chroma = (mx > 1.0e-5f) ? (mx - mn) / mx : 0.0f;
    float hi_keep = 1.0f / (1.0f + max(mx - 1.5f, 0.0f) * 0.25f);
    float density = max(1.0f - amount * chroma * chroma * hi_keep * 0.72f, 0.35f);
    return exposed * density;
}

// Display-linear split-tone print chemistry (after AgX, before title composite):
// mid-to-highlight printer-light warmth and perceptual-sRGB lifted, tinted shadow toe.
inline float3 cn_print_chemistry(float3 neg, float print_warmth, float toe_lift, float toe_warmth) {
    float3 c = neg;
    if (print_warmth != 0.0f) {
        float y = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
        float hw = smoothstep(0.02f, 0.38f, y) * (1.0f - 0.25f * smoothstep(0.82f, 1.0f, y));
        float3 gain = print_warmth > 0.0f
            ? float3(1.0f + 0.14f * print_warmth, 1.0f + 0.03f * print_warmth, 1.0f - 0.17f * print_warmth)
            : float3(1.0f + 0.14f * print_warmth, 1.0f - 0.025f * print_warmth, 1.0f - 0.13f * print_warmth);
        c = saturate(c * mix(float3(1.0f), gain, hw));
    }
    if (toe_lift > 0.0f) {
        float y = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
        float lift_lin = toe_lift <= 0.04045f ? toe_lift * (1.0f / 12.92f)
                                              : pow((toe_lift + 0.055f) / 1.055f, 2.4f);
        float toe = exp(-y * 16.0f);
        float3 tint = toe_warmth >= 0.0f
            ? float3(1.0f + 0.28f * toe_warmth, 1.0f + 0.14f * toe_warmth, max(1.0f - 0.42f * toe_warmth, 0.25f))
            : float3(max(1.0f + 0.36f * toe_warmth, 0.25f), 1.0f - 0.10f * toe_warmth, 1.0f - 0.34f * toe_warmth);
        c = saturate(c * mix(float3(1.0f), tint, toe * 0.45f) + tint * (lift_lin * toe));
    }
    return c;
}

// Approximate the field-dependent pupil cut of the second reflecting
// surface. A broad source defocuses both the rim and the transmitted core.
inline float pupil_reflection(float2 p, float2 axis, float radius, float softness) {
    float2 q=p/radius;
    float h=length(q+axis*(.09f*dot(q,axis)));
    float rim=(h-.92f)/softness;
    float cover=1-smoothstep(.64f,1.f+softness,h);
    float cut=1-smoothstep(.73f,1.1f+softness,length(q-.21f*axis));
    return cut*(cover*(.44f+.18f*h)+.36f*exp(-rim*rim));
}

// Everything on the optical axis comes from the HDR reduction, including
// extended-source flare. The first moment walks opposite the camera pan;
// the second opens the circles of confusion. No light means no reflection.
inline float3 coated_lens(float4 m, float2 uv, float2 size, float veil, float coating) {
    if (m.w<=0) return 0;
    float pitch=1080.f/size.y;
    float2 p=(uv-.5f)*size*pitch;
    float2 c=m.xy*(pitch/m.w);
    float rms=sqrt(max(0.f,m.z*(pitch*pitch/m.w)-dot(c,c)));
    float flux=m.w*pitch*pitch;
    float energy=flux/(flux+1.3f);
    float compact=1/(1+.014f*rms);
    float2 axis=c/max(1.f,length(c));
    float2 d=p-c;
    float r=length(d);
    float wash=.88f*exp(-r/(158.f+.51f*rms))+.20f*exp(-r/586.f);
    float3 light=veil*wash*(.53f+.47f*smoothstep(50.f,15000.f,flux))*float3(1,.49f,.19f);
    // Field doublet, relay group, stop and rear element. Greener toward
    // the edges of the blue AR reflection; the longer path is amber.
    float a=.16f*rms, blur=.09f+.23f*(1-compact);
    float3 ghosts=float3(.043f,.51f,.69f)*pupil_reflection(p+.78f*c,axis,34+a,blur);
    ghosts+=float3(.081f,.14f,.53f)*pupil_reflection(p+.86f*c,axis,51+a,blur+.12f);
    ghosts+=float3(.45f,.15f,.036f)*pupil_reflection(p+1.51f*c,axis,92+a,blur+.39f);
    ghosts+=float3(.61f,.071f,.025f)*pupil_reflection(p+.27f*c,axis,16+.52f*a,blur+.17f);
    ghosts+=float3(.94f,.52f,.16f)*pupil_reflection(p-.39f*c,axis,7+.26f*a,blur+.16f);
    ghosts+=float3(.09f,.35f,.21f)*pupil_reflection(p+2.01f*c,axis,28+a,blur+.16f);
    light+=coating*(.52f+.92f*compact)*ghosts;
    return energy*light;
}

// 65 mm negative on a high-contrast release print. A little inter-layer
// crosstalk deepens the red record. Lift only the toe with cool printer
// lights. The shoulder warms a neutral white without staining the corona.
inline float3 release_print(float3 view) {
    float y=dot(view,float3(.2126f,.7152f,.0722f));
    float3 x=y+(view-y)*(1.04f+.10f*(1-y));
    x*=.86f+.18f*smoothstep(.024f,.405f,y);
    float red=saturate(2.7f*(x.r-max(x.b,x.g)));
    x*=mix(float3(1),float3(1.05f,.78f,.86f),red);
    float toe=exp(-y*13.f);
    x*=mix(float3(1),float3(.83f,.965f,1.12f),toe);
    x+=float3(.00118f,.00171f,.00370f)*toe;
    float3 paper=float3(1,.976f,.903f);
    return mix(saturate(x),paper*saturate(x),smoothstep(.47f,.995f,y));
}

inline float3 aperture(texture2d<float> spikes, texture2d<float> moments, float2 uv, float stretch, float2 size,
    float stock, bool stellar) {
    float4 d = spikes.sample(lin_clamp, uv);
    float3 radiance = dot(d.rgb, float3(.11f)) * float3(1,.64,.33);
    radiance += d.a * (.083f*stretch) * float3(1,.44,.19);

    // The line convolution above covers extended sources. As the light contracts
    // to an unresolved point, use the analytic core of the six-blade PSF. Never
    // place a flare at the midpoint of two separated lamps.
    float4 m=moments.read(uint2(0));
    if(m.w<=0.f) return radiance;
    float scale=1080.f/size.y;
    float2 centroid=m.xy/m.w;
    float variance=max(0.f,m.z/m.w-dot(centroid,centroid));
    // Measure stellar flux and source size at the reference gate.
    float pitch2=stellar ? scale*scale : 1;
    float flux=m.w*pitch2;
    float concentration=exp(-variance*pitch2/83.f)*flux/(flux+mix(27.f,2.6f,stock));
    // The extended PSF is already a convolution of *each* exposed bead.
    // Recover the spectral component when several share the frame.
    float bundle=stock*(1-concentration)*exp(-m.w*scale*scale/31000.f);
    radiance+=bundle*(dot(d.rgb,float3(1.09f))*float3(1,.77f,.53f)+d.a*float3(.37f,.64f,.96f));
    if(concentration<.0001f) return radiance;
    float2 p=(uv-.5f)*size;
    float2 delta=(p-centroid)*scale;
    float r=length(delta);
    float3 hot=float3(1,.67,.34);
    float3 rays=float3(1,.71,.48);
    // Bright Airy core and scattering skirt, then the six rays normal to the blades.
    float core=132.f/(1.f+.044f*r*r)*exp(-r*.017f);
    float skirt=.48f*exp(-r*.013f);
    float3 point=hot*core+float3(1,.41,.16)*skirt;
    const float2 normals[]={float2(.956305,.292372),float2(.224951,.974370),float2(-.731354,.681998)};
    // A rounded stop has a range of edge normals. Add the projected
    // angular spread in quadrature; inverse width keeps the line integral.
    float w=1.26f+.003f*r;
    float blade=stellar ? w/length(float2(w,.016f*r)) : 1;
    float3 line=0;
    for (int i=0;i<3;i++) {
        float across=dot(delta,float2(-normals[i].y,normals[i].x));
        float ray=across*blade/w;
        float3 spectrum=ray*float3(.90f,1,1.1225f);
        line+=1.f/(1.f+spectrum*spectrum);
        // Polychromatic first sidelobes: red diffracts farthest.
        float3 offset=(abs(across)-r*float3(.0159f,.0137f,.0118f))*blade/(.83f+.0014f*r);
        line+=stock*.27f*exp(-offset*offset);
    }
    point+=rays*line*blade*4.4f*exp(-r*(.015f-stock*.003f));
    // The cylindrical element opens more rapidly than a blade.
    float width=1.f+.0019f*r;
    float cylinder=stellar ? width/length(float2(width,.055f*delta.x)) : 1;
    stretch*=cylinder;
    if (stock>0) {
        float3 u=(delta.y+float3(-.0026f,0,.0026f)*delta.x)*cylinder/width;
        point+=stock*float3(.43f,.67f,.95f)*stretch*exp(-abs(delta.x)*.0038f)/(1+u*u);
        point+=stock*float3(1,.40f,.09f)*exp(-r*.0087f)*.21f;
    }
    float f=delta.y*cylinder/(1.3f+.002f*r);
    point+=float3(1,.51,.25)*stretch*.56f*exp(-abs(delta.x)*.0056f)/(1+f*f);
    // Secondary reflections travel down the opposing axis; the projected
    // pupil grows with defocus and changes colour at each coated surface.
    float a=length(p+.72f*centroid)*scale/30.f;
    float b=length(p+1.36f*centroid)*scale/58.f;
    float c=length(p-.38f*centroid)*scale/8.f;
    point+=(1-stock)*(float3(.028,.058,.052)*exp(-a*a)+float3(.014,.004,.002)*exp(-b*b)
          +float3(.028,.008,.004)*exp(-c*c));
    return radiance + point*concentration;
}
