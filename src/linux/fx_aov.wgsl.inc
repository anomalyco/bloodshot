// WGSL 2.5D AOV kernels for fx_gpu.c (tags 20..23). Maps are
// host-endian u16 padded to 4 bytes and read through array<u32>; depth is
// 1.0 at the nearest surface, 0.0 at the far plane. aov0/aov1 are read-only.
struct Uni {
  u0:vec4u,u1:vec4u,u2:vec4u,u3:vec4u,
  f0:vec4f,f1:vec4f,f2:vec4f,f3:vec4f,
  f4:vec4f,f5:vec4f,f6:vec4f,f7:vec4f,
  g0:vec4f,g1:vec4f,g2:vec4f,g3:vec4f,
}
@group(0) @binding(0) var<uniform> uni:Uni;
@group(0) @binding(1) var<storage,read_write> buf_a:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> buf_b:array<vec4f>;
@group(0) @binding(6) var<storage,read> aov0:array<u32>;
@group(0) @binding(7) var<storage,read> aov1:array<u32>;
fn unit(x:f32)->f32 { return clamp(x,0.,1.); }
fn dz_a(a:f32,dz:f32)->f32 {
  if (a<=dz) { return 0.; }
  if (dz<=0.) { return clamp(a,0.,1.); }
  return clamp((a-dz)/(1.-dz),0.,1.);
}
fn dz_px(c:vec4f,dz:f32)->vec4f {
  if (c.a<=0.) { return vec4f(0.); }
  if (dz<=0.) { return c; }
  let an=dz_a(c.a,dz);
  if (an<=0.) { return vec4f(0.); }
  return vec4f(c.rgb*(an/c.a),an);
}
fn raw16(s:u32,idx:u32)->u32 {
  let wi=idx>>1u;
  var w=0u;
  if (s==0u) { w=aov0[wi]; } else { w=aov1[wi]; }
  return select(w&0xffffu,w>>16u,(idx&1u)!=0u);
}
fn u16f(s:u32,idx:u32)->f32 {
  return f32(raw16(s,idx))/65535.;
}
fn clampi(v:i32,hi:u32)->i32 { return clamp(v,0,i32(hi)-1); }
fn tap3(s:u32,ib:u32)->vec3f {
  return vec3f(u16f(s,ib),u16f(s,ib+1u),u16f(s,ib+2u));
}
// Normal map sample (mch == 4): bilinear u16/65535 on R,G,B, then *2-1.
fn sample_normal(s:u32,mw:u32,mh:u32,u:f32,v:f32,
                 flip:bool)->vec3f {
  let mx=u*f32(mw)-.5; let my=v*f32(mh)-.5;
  let x0=floor(mx); let y0=floor(my);
  let fx=mx-x0; let fy=my-y0;
  let ix0=clampi(i32(x0),mw); let ix1=clampi(i32(x0)+1,mw);
  let iy0=clampi(i32(y0),mh); let iy1=clampi(i32(y0)+1,mh);
  let a=tap3(s,(u32(iy0)*mw+u32(ix0))*4u);
  let b=tap3(s,(u32(iy0)*mw+u32(ix1))*4u);
  let c=tap3(s,(u32(iy1)*mw+u32(ix0))*4u);
  let d=tap3(s,(u32(iy1)*mw+u32(ix1))*4u);
  let rgb=(a*(1.-fx)+b*fx)*(1.-fy)+(c*(1.-fx)+d*fx)*fy;
  var n=rgb*2.-vec3f(1.);
  if (flip) { n.y=-n.y; }
  let len=length(n);
  if (len>1e-4) { n=n/len; } else { n=vec3f(0.,0.,1.); }
  return n;
}
// Depth sample: returns (d, ok). Invalid corners (raw 0 unless keep) are
// skipped; valid raw 1..65535 maps through (raw-1)/65534.
fn sample_depth(s:u32,mw:u32,mh:u32,mch:u32,
                keep:bool,inv:bool,u:f32,v:f32)->vec2f {
  let mx=u*f32(mw)-.5; let my=v*f32(mh)-.5;
  let x0=floor(mx); let y0=floor(my);
  let fx=mx-x0; let fy=my-y0;
  let ix0=clampi(i32(x0),mw); let ix1=clampi(i32(x0)+1,mw);
  let iy0=clampi(i32(y0),mh); let iy1=clampi(i32(y0)+1,mh);
  let wt=vec4f((1.-fx)*(1.-fy),fx*(1.-fy),(1.-fx)*fy,fx*fy);
  let tx=vec4u(u32(ix0),u32(ix1),u32(ix0),u32(ix1));
  let ty=vec4u(u32(iy0),u32(iy0),u32(iy1),u32(iy1));
  var acc=0.; var wsum=0.;
  for (var k=0u;k<4u;k=k+1u) {
    let raw=raw16(s,(ty[k]*mw+tx[k])*mch);
    if (keep || raw!=0u) {
      let val=select((f32(raw)-1.)/65534.,f32(raw)/65535.,keep);
      acc+=wt[k]*val; wsum+=wt[k];
    }
  }
  if (wsum<=1e-6) { return vec2f(0.,0.); }
  var d=clamp(acc/wsum,0.,1.);
  if (inv) { d=1.-d; }
  return vec2f(d,1.);
}
// Alpha/mask map sample (mch 1 reads ch 0; mch 4 reads ch 3) with deadzone.
fn sample_alpha_map(s:u32,mw:u32,mh:u32,mch:u32,
                    dz:f32,u:f32,v:f32)->f32 {
  let mx=u*f32(mw)-.5; let my=v*f32(mh)-.5;
  let x0=floor(mx); let y0=floor(my);
  let fx=mx-x0; let fy=my-y0;
  let ix0=clampi(i32(x0),mw); let ix1=clampi(i32(x0)+1,mw);
  let iy0=clampi(i32(y0),mh); let iy1=clampi(i32(y0)+1,mh);
  let ch=select(0u,3u,mch==4u);
  let a00=u16f(s,(u32(iy0)*mw+u32(ix0))*mch+ch);
  let a10=u16f(s,(u32(iy0)*mw+u32(ix1))*mch+ch);
  let a01=u16f(s,(u32(iy1)*mw+u32(ix0))*mch+ch);
  let a11=u16f(s,(u32(iy1)*mw+u32(ix1))*mch+ch);
  let a=(a00*(1.-fx)+a10*fx)*(1.-fy)+(a01*(1.-fx)+a11*fx)*fy;
  return dz_a(a,dz);
}
// Layer plane bilinear sample with clamped or transparent edges.
fn texel(x:i32,y:i32)->vec4f { return buf_a[u32(y)*uni.u0.x+u32(x)]; }
fn layer_sample(px:f32,py:f32,clampedge:bool)->vec4f {
  let w=f32(uni.u0.x); let h=f32(uni.u0.y);
  if (clampedge) {
    let qx=clamp(px,0.,w-1.); let qy=clamp(py,0.,h-1.);
    let i=floor(qx); let j=floor(qy); let a=qx-i; let b=qy-j;
    let x0=clampi(i32(i),uni.u0.x); let x1=clampi(i32(i)+1,uni.u0.x);
    let y0=clampi(i32(j),uni.u0.y); let y1=clampi(i32(j)+1,uni.u0.y);
    return (texel(x0,y0)*(1.-a)+texel(x1,y0)*a)*(1.-b)+
           (texel(x0,y1)*(1.-a)+texel(x1,y1)*a)*b;
  }
  if (!(px>-1. && px<w && py>-1. && py<h)) { return vec4f(0.); }
  let i=i32(floor(px)); let j=i32(floor(py));
  let a=px-f32(i); let b=py-f32(j);
  var s00=vec4f(0.); var s10=vec4f(0.); var s01=vec4f(0.); var s11=vec4f(0.);
  if (i>=0 && j>=0 && i<i32(uni.u0.x) && j<i32(uni.u0.y)) { s00=texel(i,j); }
  if (i+1>=0 && j>=0 && i+1<i32(uni.u0.x) && j<i32(uni.u0.y)) { s10=texel(i+1,j); }
  if (i>=0 && j+1>=0 && i<i32(uni.u0.x) && j+1<i32(uni.u0.y)) { s01=texel(i,j+1); }
  if (i+1>=0 && j+1>=0 && i+1<i32(uni.u0.x) && j+1<i32(uni.u0.y)) { s11=texel(i+1,j+1); }
  return (s00*(1.-a)+s10*a)*(1.-b)+(s01*(1.-a)+s11*a)*b;
}

// aov_relight: u0=(w,h,flags,..) u1=(normal mw,mh,..) u2=(depth mw,mh,mch)
// flags: bit0 flip_y, bit1 point, bit2 invert_depth, bit3 keep_zero, bit4
// has_depth. f0=(light xyz,dz) f1=(color rgb,intensity)
// f2=(ambient,roughness,specular,rim). In-place on buf_a.
@compute @workgroup_size(8,8,1)
fn aov_relight(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let i=g.y*uni.u0.x+g.x;
  let flags=uni.u0.z;
  let c=dz_px(buf_a[i],uni.f0.w);
  if (c.a<=0.) { buf_a[i]=vec4f(0.); return; }
  let albedo=clamp(c.rgb/vec3f(c.a),vec3f(0.),vec3f(65504.));
  let u=(f32(g.x)+.5)/f32(uni.u0.x); let v=(f32(g.y)+.5)/f32(uni.u0.y);
  let n=sample_normal(0u,uni.u1.x,uni.u1.y,u,v,(flags&1u)!=0u);
  var L=vec3f(0.,0.,1.); var atten=1.;
  if ((flags&2u)!=0u) {
    let aspect=f32(uni.u0.x)/f32(uni.u0.y);
    var pz=0.;
    if ((flags&16u)!=0u) {
      let dv=sample_depth(1u,uni.u2.x,uni.u2.y,uni.u2.z,(flags&8u)!=0u,
                          (flags&4u)!=0u,u,v);
      if (dv.y>0.) { pz=.35*dv.x; }
    }
    let ld=vec3f((uni.f0.x-u)*aspect,v-uni.f0.y,uni.f0.z-pz);
    let d2=dot(ld,ld);
    L=ld/sqrt(max(d2,1e-6));
    atten=1./(1.+d2);
  } else {
    let ld=uni.f0.xyz; let ll=sqrt(dot(ld,ld));
    L=select(vec3f(0.,0.,1.),ld/max(ll,1e-5),ll>1e-5);
  }
  let ndotl=max(dot(n,L),0.); let ndotv=max(n.z,1e-4);
  let hv=vec3f(L.x,L.y,L.z+1.); let hl=sqrt(dot(hv,hv));
  let H=select(vec3f(0.,0.,1.),hv/max(hl,1e-5),hl>1e-5);
  let ndoth=max(dot(n,H),0.); let vdoth=clamp(H.z,0.,1.);
  let r=clamp(uni.f2.y,.04,1.); let a=r*r; let a2=max(a*a,1e-5);
  let dn=ndoth*ndoth*(a2-1.)+1.; let D=a2/(3.14159265*dn*dn);
  let k=(r+1.)*(r+1.)*.125;
  let gv=ndotv*(1.-k)+k; let gl=ndotl*(1.-k)+k;
  let omv=1.-vdoth; let om2=omv*omv;
  let F=.04+.96*om2*om2*omv;
  var sparkle=0.;
  if (ndotl>0.) { sparkle=min(8.,(D*F*ndotl)/max(4.*gv*gl,1e-4)); }
  let fr=clamp(1.-ndotv,0.,1.);
  let rimt=uni.f2.w*(fr*fr*fr)*(.2+.8*ndotl);
  let lrad=uni.f1.xyz*(uni.f1.w*atten);
  let lit=clamp(albedo*(vec3f(uni.f2.x)+lrad*ndotl)+lrad*(uni.f2.z*sparkle+rimt),
                vec3f(0.),vec3f(65504.));
  buf_a[i]=vec4f(lit*c.a,c.a);
}

// aov_dof: u0=(w,h,flags,samples) u1=(map mw,mh,mch); flags bit0 invert,
// bit1 keep_zero, bit2 transparent_edge. f0=(focus,range,max_radius,near)
// f1=(far,bleed_guard,dz,highlight_boost). Reads buf_a, writes buf_b.
fn coc_px(d:f32)->f32 {
  let delta=d-uni.f0.x;
  let dist=max(0.,abs(delta)-uni.f0.y);
  let span=max(1e-4,1.-uni.f0.y);
  let sc=select(uni.f1.x,uni.f0.w,delta>0.);
  return clamp(dist/span*sc,0.,1.)*uni.f0.z;
}
fn luma_wt(c:vec4f)->f32 {
  return 1.+uni.f1.w*clamp(dot(max(c.rgb,vec3f(0.)),vec3f(.2126,.7152,.0722)),0.,8.);
}
@compute @workgroup_size(8,8,1)
fn aov_dof(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let i=g.y*uni.u0.x+g.x;
  let flags=uni.u0.z; let samp=uni.u0.w;
  let c0=dz_px(buf_a[i],uni.f1.z);
  if (uni.f0.z<=.05) { buf_b[i]=c0; return; }
  let u=(f32(g.x)+.5)/f32(uni.u0.x); let v=(f32(g.y)+.5)/f32(uni.u0.y);
  let dv=sample_depth(0u,uni.u1.x,uni.u1.y,uni.u1.z,(flags&2u)!=0u,
                      (flags&1u)!=0u,u,v);
  let d0=select(uni.f0.x,dv.x,dv.y>0.);
  let coc0=select(0.,coc_px(d0),dv.y>0.);
  let w0=luma_wt(c0);
  if (coc0<=.25) { buf_b[i]=c0; return; }
  var acc=c0*w0; var wsum=w0;
  var dir=vec2f(1.,0.);
  for (var j=0u;j<samp;j=j+1u) {
    let rad=coc0*sqrt((f32(j)+.5)/f32(samp));
    let sx=f32(g.x)+dir.x*rad; let sy=f32(g.y)+dir.y*rad;
    dir=vec2f(-.73736888*dir.x-.67549029*dir.y,.67549029*dir.x-.73736888*dir.y);
    let su=(sx+.5)/f32(uni.u0.x); let sv=(sy+.5)/f32(uni.u0.y);
    let ds=sample_depth(0u,uni.u1.x,uni.u1.y,uni.u1.z,(flags&2u)!=0u,
                       (flags&1u)!=0u,su,sv);
    if (ds.y<=0.) { continue; }
    let cocs=coc_px(ds.x);
    var wt=1.;
    if (ds.x>d0+.005) {
      let allow=clamp((cocs-rad+1.)/max(cocs,1.),0.,1.);
      wt=(1.-uni.f1.y)+uni.f1.y*select(0.,allow,cocs>=.5);
    } else {
      let allow=clamp((cocs+1.)/max(coc0,1.),0.,1.);
      wt=(1.-uni.f1.y*.5)+uni.f1.y*.5*allow;
    }
    let cs=dz_px(layer_sample(sx,sy,(flags&4u)==0u),uni.f1.z);
    wt*=luma_wt(cs);
    acc+=cs*wt; wsum+=wt;
  }
  buf_b[i]=acc/max(wsum,1e-6);
}

// aov_displace: u0=(w,h,flags,steps) u1=(depth mw,mh,mch)
// u2=(mask mw,mh,mch,has_mask) f0=(shift_x,shift_y,zoom,pivot)
// f1=(max_shift,disocclusion_fade,dz). Reads buf_a, writes buf_b.
fn disp_at(x:i32,y:i32,d:f32)->vec2f {
  let rel=d-uni.f0.w;
  let cx=f32(x)+.5-.5*f32(uni.u0.x); let cy=f32(y)+.5-.5*f32(uni.u0.y);
  var ox=rel*(uni.f0.x+uni.f0.z*cx); var oy=rel*(uni.f0.y+uni.f0.z*cy);
  let len=sqrt(ox*ox+oy*oy);
  if (len>uni.f1.x && len>1e-6) { let s=uni.f1.x/len; ox*=s; oy*=s; }
  return vec2f(ox,oy);
}
@compute @workgroup_size(8,8,1)
fn aov_displace(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let i=g.y*uni.u0.x+g.x;
  let flags=uni.u0.z; let steps=uni.u0.w;
  if (uni.f1.x<=0. || (uni.f0.x==0. && uni.f0.y==0. && uni.f0.z==0.)) {
    buf_b[i]=dz_px(buf_a[i],uni.f1.z); return;
  }
  let u=(f32(g.x)+.5)/f32(uni.u0.x); let v=(f32(g.y)+.5)/f32(uni.u0.y);
  var maskw=1.;
  if ((uni.u2.w&1u)!=0u) {
    maskw=sample_alpha_map(1u,uni.u2.x,uni.u2.y,uni.u2.z,uni.f1.z,u,v);
  }
  var d_est=0.; var gap=0.;
  if (steps==1u) {
    let dv=sample_depth(0u,uni.u1.x,uni.u1.y,uni.u1.z,(flags&2u)!=0u,
                       (flags&1u)!=0u,u,v);
    d_est=select(uni.f0.w,dv.x,dv.y>0.);
  } else {
    var prev_h=1.; var prev_diff=1.;
    for (var k=0u;k<=steps;k=k+1u) {
      let hr=1.-f32(k)/f32(steps);
      let o=disp_at(i32(g.x),i32(g.y),hr)*maskw;
      let su=(f32(g.x)-o.x+.5)/f32(uni.u0.x); let sv=(f32(g.y)-o.y+.5)/f32(uni.u0.y);
      let dv=sample_depth(0u,uni.u1.x,uni.u1.y,uni.u1.z,(flags&2u)!=0u,
                         (flags&1u)!=0u,su,sv);
      let dval=select(0.,dv.x,dv.y>0.);
      let diff=hr-dval;
      if (diff<=0.) {
        var lo=hr; var hi=prev_h;
        if (k>0u) {
          for (var b=0u;b<3u;b=b+1u) {
            let mid=.5*(lo+hi);
            let mo=disp_at(i32(g.x),i32(g.y),mid)*maskw;
            let mu=(f32(g.x)-mo.x+.5)/f32(uni.u0.x);
            let mv=(f32(g.y)-mo.y+.5)/f32(uni.u0.y);
            let dm=sample_depth(0u,uni.u1.x,uni.u1.y,uni.u1.z,(flags&2u)!=0u,
                                (flags&1u)!=0u,mu,mv);
            if (mid-select(0.,dm.x,dm.y>0.)<=0.) { lo=mid; } else { hi=mid; }
          }
          d_est=.5*(lo+hi);
          gap=clamp(abs(diff)+prev_diff-1./f32(steps),0.,1.);
        } else { d_est=1.; gap=0.; }
        break;
      }
      prev_h=hr; prev_diff=diff;
    }
  }
  let fo=disp_at(i32(g.x),i32(g.y),d_est)*maskw;
  var outc=dz_px(layer_sample(f32(g.x)-fo.x,f32(g.y)-fo.y,(flags&4u)==0u),uni.f1.z);
  if (uni.f1.y>0. && gap>.08) {
    let t=clamp((gap-.08)/.25,0.,1.);
    outc*=1.-uni.f1.y*(t*t*(3.-2.*t));
  }
  buf_b[i]=outc;
}

// aov_shadow: u0=(w,h,flags,steps) u1=(depth mw,mh,mch) u2=(alpha mw,mh,mch)
// f0=(radius,strength,softness,thickness) f1=(bias,dz)
// f2=(dx,dy,xy_scale,z_slope). flags: bit0 invert, bit1 keep, bit2 has_depth,
// bit3 has_alpha, bit4 grounded mode. Reads buf_a, writes buf_b.
fn occ_alpha(sx:f32,sy:f32)->f32 {
  if ((uni.u0.z&8u)!=0u) {
    if (sx<0. || sx>=f32(uni.u0.x) || sy<0. || sy>=f32(uni.u0.y)) { return 0.; }
    return sample_alpha_map(1u,uni.u2.x,uni.u2.y,uni.u2.z,uni.f1.y,
                            (sx+.5)/f32(uni.u0.x),(sy+.5)/f32(uni.u0.y));
  }
  return dz_a(layer_sample(sx,sy,false).a,uni.f1.y);
}
@compute @workgroup_size(8,8,1)
fn aov_shadow(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let i=g.y*uni.u0.x+g.x;
  let flags=uni.u0.z; let steps=uni.u0.w;
  let c0=dz_px(buf_a[i],uni.f1.y);
  if (uni.f0.x<=.1 || uni.f0.y<=0.) { buf_b[i]=c0; return; }
  let dx=uni.f2.x; let dy=uni.f2.y;
  if ((flags&16u)==0u) {
    if (c0.a<=0.) { buf_b[i]=vec4f(0.); return; }
    let u=(f32(g.x)+.5)/f32(uni.u0.x); let v=(f32(g.y)+.5)/f32(uni.u0.y);
    let dv=sample_depth(0u,uni.u1.x,uni.u1.y,uni.u1.z,(flags&2u)!=0u,
                       (flags&1u)!=0u,u,v);
    if (dv.y<=0.) { buf_b[i]=c0; return; }
    let d0=dv.x;
    var occ=0.;
    for (var k=1u;k<=steps;k=k+1u) {
      let t=f32(k)/f32(steps);
      let sx=f32(g.x)+dx*uni.f0.x*t; let sy=f32(g.y)+dy*uni.f0.x*t;
      if (sx<0. || sx>=f32(uni.u0.x) || sy<0. || sy>=f32(uni.u0.y)) { break; }
      let ds=sample_depth(0u,uni.u1.x,uni.u1.y,uni.u1.z,(flags&2u)!=0u,
                          (flags&1u)!=0u,(sx+.5)/f32(uni.u0.x),(sy+.5)/f32(uni.u0.y));
      if (ds.y<=0.) { continue; }
      let diff=ds.x-(d0+uni.f2.w*t)-uni.f1.x;
      if (diff>0. && diff<uni.f0.w) {
        let slab=1.-diff/uni.f0.w;
        let fall=select(0.,pow(max(1.-t,1e-30),.5+1.5*uni.f0.z),1.-t>0.);
        occ=max(occ,slab*fall);
      }
    }
    let shade=1.-uni.f0.y*clamp(occ,0.,1.);
    buf_b[i]=vec4f(c0.rgb*shade,c0.a);
    return;
  }
  if ((flags&8u)==0u && c0.a>=1.) { buf_b[i]=c0; return; }
  let px=-dy; let py=dx; let reach=uni.f0.x*uni.f2.z;
  var d0=0.; var ok0=false;
  if ((flags&4u)!=0u) {
    let dv=sample_depth(0u,uni.u1.x,uni.u1.y,uni.u1.z,(flags&2u)!=0u,
                        (flags&1u)!=0u,(f32(g.x)+.5)/f32(uni.u0.x),(f32(g.y)+.5)/f32(uni.u0.y));
    d0=dv.x; ok0=dv.y>0.;
  }
  var sh=0.; var wsum=0.;
  for (var k=1u;k<=steps;k=k+1u) {
    let t=f32(k)/f32(steps);
    let bx=f32(g.x)+dx*reach*t; let by=f32(g.y)+dy*reach*t;
    var a_s=occ_alpha(bx,by);
    if (uni.f0.z>.01) {
      let pr=reach*t*.35*uni.f0.z;
      a_s=.5*a_s+.25*(occ_alpha(bx+px*pr,by+py*pr)+occ_alpha(bx-px*pr,by-py*pr));
    }
    let wt=(1.-t)*(1.-t)+.05;
    var atten=1.;
    if ((flags&4u)!=0u) {
      let ds=sample_depth(0u,uni.u1.x,uni.u1.y,uni.u1.z,(flags&2u)!=0u,
                          (flags&1u)!=0u,(bx+.5)/f32(uni.u0.x),(by+.5)/f32(uni.u0.y));
      if (ok0 && ds.y>0.) {
        let dg=abs(ds.x-d0);
        atten=clamp(1.-max(0.,dg-uni.f1.x)/max(uni.f0.w,1e-3),0.,1.);
      }
    }
    sh+=a_s*wt*atten; wsum+=wt;
  }
  let shadow_a=uni.f0.y*clamp(sh/max(wsum,1e-6),0.,1.);
  if ((flags&8u)!=0u) { buf_b[i]=vec4f(c0.rgb*(1.-shadow_a),c0.a); }
  else { buf_b[i]=vec4f(c0.rgb,c0.a+shadow_a*(1.-c0.a)); }
}
