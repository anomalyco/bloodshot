// Shared sRGB output for the Linux and Windows shutter. The same lattice,
// luminance response and code-value dither run in optics.h and on Metal.
// Mirrors BS_SRGB_* in src/gpu/color_transfer_abi.h (checked by tools/layouts/constants.blood).
fn srgb(x:vec3f)->vec3f {
    return select(12.92*x,1.055*pow(max(x,vec3f(0)),vec3f(1./2.4))-.055,x>vec3f(.0031308));
}

fn scramble(a:u32)->u32 {
    var x=(a^(a>>16u))*0x7feb352du;
    x=(x^(x>>15u))*0x846ca68bu;
    return x^(x>>16u);
}
fn rnd(q:vec2u, key:u32)->f32 {
    return f32(scramble(q.x+scramble(q.y+key))>>8u)/16777216.;
}
fn grain(q:vec2u)->f32 {
    let a=scramble(p.seed);
    let b=a^0x85ebca6bu;
    let fine=rnd(q,a)+rnd(q,a^0x9e3779b9u)-1.;
    let clump=rnd(q,b)+rnd(q+vec2u(1,0),b)+rnd(q+vec2u(0,1),b)+rnd(q+1u,b);
    return fine*.75+(clump*.5-1.)*1.05;
}

fn finish_display(q:vec2u, size:vec2u, color:vec4f)->u32 {
    let uv=(vec2f(q)+.5)/vec2f(size);
    let offset=uv-.5;
    let aspect=vec2f(f32(size.x)/f32(size.y),1.);
    let light=(uv-vec2f(p.c.w,p.d.x))*aspect/max(.02,p.d.y);
    let ambient=vec3f(p.b.w,p.c.xy)*p.c.z*exp(-dot(light,light));
    let fall=1.+(inverseSqrt(max(.1,1.-p.b.y))-1.)*4.*dot(offset*aspect,offset*aspect)/dot(aspect,aspect);
    var rgb=srgb(saturate((color.rgb+ambient*(1.-saturate(color.rgb)))/(fall*fall)));
    if (p.b.z>0.) {
        let l=dot(rgb,vec3f(.2126,.7152,.0722));
        rgb+=grain(q)*p.b.z*(1.-l*l)*(.4+.6*smoothstep(0.,.2,l));
    }
    // Only the in-shader grade owns dither. A later CPU pass or a
    // straight copy needs the undithered sRGB transfer here.
    if (p.b.y>0. || p.b.z>0. || p.c.z>0.) {
        let delta=rnd(q,0x51ed270bu)-rnd(q,0xb5297a4du);
        rgb+=delta*saturate(min(rgb,1.-rgb)*255.)/255.;
    }
    return pack4x8unorm(vec4f(rgb.bgr,color.a));
}

// See ly_sample_cr. The four taps on either axis are separable. Work on
// the premultiplied result before applying opacity, masks or blend curves.
fn cubic_weights(t:f32)->vec4f {
    return vec4f(t*(-.5+t*(1.-.5*t)), 1.+t*t*(-2.5+1.5*t),
                 t*(.5+t*(2.-1.5*t)), t*t*(-.5+.5*t));
}
fn cubic_row(x:vec4i,y:i32,w:vec4f)->vec4f {
    return pixel(vec2i(x.x,y))*w.x+pixel(vec2i(x.y,y))*w.y+
           pixel(vec2i(x.z,y))*w.z+pixel(vec2i(x.w,y))*w.w;
}
fn layer_sample(xy:vec2f)->vec4f {
    if(p.pose.w==0.){return vec4f(0);}
    let a=p.pose.yz;
    let offset=xy-a-p.translate.xy;
    let q=vec2f(dot(p.effect.zw,offset),dot(p.basis.xy,offset))+a-.5;
    let sz=vec2i(textureDimensions(src));
    let sp=q+.5;
    if(!all(sp>=vec2f(0)) || !all(sp<vec2f(sz))) {return vec4f(0);}
    let i=vec2i(floor(q));
    let f=fract(q);
    let inside=min(sp,vec2f(sz)-sp);
    let fade=saturate(min(inside.x,inside.y)*p.basis.z+.5);
    if(all(f==vec2f(0))) {return pixel(i)*fade;}
    let d=vec4i(-1,0,1,2);
    let x=clamp(vec4i(i.x)+d,vec4i(0),vec4i(sz.x-1));
    let y=clamp(vec4i(i.y)+d,vec4i(0),vec4i(sz.y-1));
    if((p.flags&8192u)!=0u) { // a preblurred layer uses linear interpolation
        let top=mix(pixel(vec2i(x.y,y.y)),pixel(vec2i(x.z,y.y)),f.x);
        let bottom=mix(pixel(vec2i(x.y,y.z)),pixel(vec2i(x.z,y.z)),f.x);
        return mix(top,bottom,f.y)*fade;
    }
    let wx=cubic_weights(f.x);
    let wy=cubic_weights(f.y);
    return (cubic_row(x,y.x,wx)*wy.x+cubic_row(x,y.y,wx)*wy.y+
            cubic_row(x,y.z,wx)*wy.z+cubic_row(x,y.w,wx)*wy.w)*fade;
}

// Normal has always clipped before the fade. The other modes preserve
// positive HDR through opacity and apply bounded blend curves only where
// source and destination actually overlap.
fn layer_ink(ink:vec4f, amount:f32)->vec4f {
    if(p.effect.y==0.) { return saturate(ink)*amount; }
    // Add (4) accepts pure-emissive premultiplied light (alpha 0, RGB > 0) such as
    // additive shader stamps; other modes may divide by fg.a and require ink.a > 0.
    if(ink.a<=0. && (p.effect.y!=4. || !any(ink.rgb>vec3f(0.)))) { return vec4f(0); }
    return vec4f(max(vec3f(0),ink.rgb),saturate(ink.a))*amount;
}
fn over(bg:vec4f, fg:vec4f)->vec4f {
    let a=fg.a+bg.a*(1.-fg.a);
    let normal=fg.rgb+bg.rgb*(1.-fg.a);
    if (p.effect.y==0. || bg.a*fg.a==0.) {return vec4f(normal,a);}
    let b=saturate(bg.rgb/bg.a);
    let f=saturate(fg.rgb/fg.a);
    let x=fg.rgb*bg.a;
    let y=bg.rgb*fg.a;
    var rgb=x;
    switch u32(p.effect.y) {
        case 1u: {rgb=bg.rgb*fg.rgb;}
        case 2u: {rgb=(b+f-b*f)*(bg.a*fg.a);}
        case 3u: {rgb=select(2.*b*f,1.-2.*(1.-b)*(1.-f),b>vec3f(.5))*(bg.a*fg.a);}
        case 4u: {rgb=x+y;}
        case 5u: {rgb=abs(x-y);}
        case 6u: {
            let d=select(((16.*b-12.)*b+4.)*b,sqrt(b),b>vec3f(.25));
            rgb=select(b-(1.-2.*f)*b*(1.-b),b+(2.*f-1.)*(d-b),f>vec3f(.5))*(bg.a*fg.a);
        }
        case 7u: {rgb=min(x,y);}
        case 8u: {rgb=max(x,y);}
        default: {}
    }
    return vec4f(normal+(rgb-x),a);
}
