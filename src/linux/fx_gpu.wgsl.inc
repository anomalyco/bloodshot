// WGSL layer-effect kernels for fx_gpu.c: classic tags 1,2,5,9,10,11,16,17.
// Every entry point reads one 256-byte uniform slot (u0..u3 vec4u, f0..f7
// vec4f); buffers ping-pong on the C side. Unsigned guards mirror the CPU
// exactly: bitcast<u32>(i) for negative integer clamps, never u32(i).
struct Uni {
  u0:vec4u,u1:vec4u,u2:vec4u,u3:vec4u,
  f0:vec4f,f1:vec4f,f2:vec4f,f3:vec4f,
  f4:vec4f,f5:vec4f,f6:vec4f,f7:vec4f,
  g0:vec4f,g1:vec4f,g2:vec4f,g3:vec4f,
}
@group(0) @binding(0) var<uniform> uni:Uni;
@group(0) @binding(1) var<storage,read_write> buf_a:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> buf_b:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> buf_f:array<f32>;
@group(0) @binding(4) var<storage,read> back:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> mass:array<vec2f>;
@group(0) @binding(8) var ink_tex:texture_2d<f32>;
var<private> BINOM:array<f32,7>=array<f32,7>(1.,6.,15.,20.,15.,6.,1.);
var<private> PARITY:array<vec4f,2>=array<vec4f,2>(vec4f(6.,20.,6.,0.),vec4f(1.,15.,15.,1.));
var<private> WTab:array<vec2f,65>;
fn unit(x:f32)->f32 { return clamp(x,0.,1.); }
fn fade(d:f32,width:f32)->f32 {
  if (width==0.) { return select(0.,1.,d>0.); }
  let x=unit(d/width); return x*x*(3.-2.*x);
}
fn cbrt(x:f32)->f32 { let a=abs(x); return select(0.,sign(x)*pow(max(a,1e-30),1./3.),a>0.); }

// load_ink: u0=(w,h,..). The srgb texture view decodes BGRA8 to linear f32.
@compute @workgroup_size(8,8,1)
fn load_ink(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  buf_a[g.y*uni.u0.x+g.x]=textureLoad(ink_tex,vec2i(g.xy),0);
}

// invert: u0=(w,h,..). c.rgb=max(0, c.a-c.rgb); alpha unchanged.
@compute @workgroup_size(8,8,1)
fn invert(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let i=g.y*uni.u0.x+g.x;
  let c=buf_a[i];
  buf_a[i]=vec4f(max(vec3f(0.),vec3f(c.a)-c.rgb),c.a);
}

// grade: f0/f1/f2/f3.xyz=white/low/gamma/high, f4=(contrast,pivot,sat,mix).
fn cross3(a:vec3f,b:vec3f)->vec3f {
  return vec3f(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
fn balance(c:vec3f,w:vec3f)->vec3f {
  if (w.r==w.g && w.g==w.b) { return w*c; }
  let a=vec3f(.448977469,.521954013,.029068517);
  let b=vec3f(.053526386,.92418549,.022288124);
  let d=vec3f(.019618184,.080424489,.899957327);
  return (cross3(b,d)*dot(c,a)*dot(w,a)+cross3(d,a)*dot(c,b)*dot(w,b)+
          cross3(a,b)*dot(c,d)*dot(w,d))/dot(a,cross3(b,d));
}
fn sat_ok(c:vec3f,sat:f32)->vec3f {
  if (sat==1.) { return c; }
  var v=vec3f(cbrt(dot(c,vec3f(.41222147,.53633254,.05144599))),
              cbrt(dot(c,vec3f(.2119035,.68069955,.10739696))),
              cbrt(dot(c,vec3f(.08830246,.28171884,.6299787))));
  let l=dot(v,vec3f(.21045426,.79361779,-.00407205));
  v=vec3f(l)+(v-vec3f(l))*sat; v=v*v*v;
  return vec3f(dot(v,vec3f(4.07674166,-3.30771159,.23096993)),
               dot(v,vec3f(-1.268438,2.6097574,-.3413194)),
               dot(v,vec3f(-.00419609,-.70341861,1.7076147)));
}
@compute @workgroup_size(8,8,1)
fn grade(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let i=g.y*uni.u0.x+g.x;
  let dry=buf_a[i];
  var wet=vec4f(0.);
  if (dry.a!=0.) {
    let x=clamp(dry.rgb/vec3f(dry.a),vec3f(-65504.),vec3f(65504.));
    var v=balance(x,uni.f0.xyz);
    var t=v.x*(uni.f3.x-uni.f1.x)+uni.f1.x; v.x=select(0.,sign(t)*pow(max(abs(t),1e-30),1./uni.f2.x),abs(t)>0.);
    t=v.y*(uni.f3.y-uni.f1.y)+uni.f1.y;     v.y=select(0.,sign(t)*pow(max(abs(t),1e-30),1./uni.f2.y),abs(t)>0.);
    t=v.z*(uni.f3.z-uni.f1.z)+uni.f1.z;     v.z=select(0.,sign(t)*pow(max(abs(t),1e-30),1./uni.f2.z),abs(t)>0.);
    v=sat_ok(v*uni.f4.x+vec3f(uni.f4.y)*(1.-uni.f4.x),uni.f4.z);
    wet=vec4f(clamp(v,vec3f(-65504.),vec3f(65504.))*dry.a,dry.a);
  }
  buf_a[i]=dry*(1.-uni.f4.w)+wet*uni.f4.w;
}

// shape_mask: f0=(x,y,w,h) f1=(r,inner,outer,expand) f2=(cs,sn,opacity,..)
// f3.w=reach; u1=(invert,box,..). Angle trigonometry comes from the CPU.
fn box_sdf(x:f32,y:f32,w:f32,h:f32,r:f32)->f32 {
  let ax=abs(x)-w+r; let ay=abs(y)-h+r;
  return length(vec2f(max(0.,ax),max(0.,ay)))+min(0.,max(ax,ay))-r;
}
fn ellipse_sdf(x:f32,y:f32,a:f32,b:f32,reach:f32)->f32 {
  if (a==b) { return length(vec2f(x,y))-a; }
  var ax=a; var ay=b; var sx=x; var sy=y;
  if (ax<ay) { let t=ax; ax=ay; ay=t; let u=sx; sx=sy; sy=u; }
  let bd=length(vec2f(sx*(ay/ax),sy))-ay;
  if (abs(bd)>=reach) { return bd; }
  let k=(ax-ay)*(ax+ay); let l=ax*sx-k; let u2=ax*sx+k; let vv=ay*sy;
  var lo=0.; var hi=1.;
  for (var i=0;i<23;i=i+1) {
    let t=(lo+hi)*.5;
    if (2.*t*(l+t*t*u2)<vv*(1.-t*t*t*t)) { lo=t; } else { hi=t; }
  }
  let t=(lo+hi)*.5;
  let dd=length(vec2f(sx-ax*(1.-t*t)/(1.+t*t),sy-2.*ay*t/(1.+t*t)));
  return select(dd,-dd,bd<0.);
}
@compute @workgroup_size(8,8,1)
fn shape_mask(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let i=g.y*uni.u0.x+g.x;
  var v=buf_a[i];
  var c=0.;
  if (uni.f0.z>0. && uni.f0.w>0.) {
    let px=f32(g.x)+.5-uni.f0.x; let py=f32(g.y)+.5-uni.f0.y;
    let s=abs(px*uni.f2.x+py*uni.f2.y); let t=abs(py*uni.f2.x-px*uni.f2.y);
    var d=ellipse_sdf(s,t,uni.f0.z,uni.f0.w,uni.f3.w)-uni.f1.w;
    if (uni.u1.y!=0u) { d=box_sdf(s,t,uni.f0.z,uni.f0.w,uni.f1.x)-uni.f1.w; }
    let inr=select(uni.f1.z,uni.f1.y,d<0.);
    c=fade(inr-d,2.*inr);
  }
  v*=uni.f2.z*select(c,1.-c,uni.u1.x!=0u);
  if (v.a<=0.) { v=vec4f(0.); }
  buf_a[i]=v;
}

// film_grain: f0=(p2,p3,p1,p8) f1=(p6,p7,size,fine) f2.x=coarse, u1.x=seed.
fn pcg(inp:u32)->u32 {
  let v=inp*747796405u+2891336453u;
  let u=(v^(v>>((v>>28u)+4u)))*277803737u;
  return (u>>22u)^u;
}
const HX:u32=0x9e3779b1u; const HY:u32=0x85ebca77u;
fn grains(seed:u32,i:u32)->vec3f {
  let a=pcg(seed^i); let b=pcg(seed^0x6c8e9cf5u^i);
  return vec3f(f32(a&1023u)-f32(b&1023u),
               f32((a>>10u)&1023u)-f32((b>>10u)&1023u),
               f32((a>>20u)&1023u)-f32((b>>20u)&1023u))*.00239208097;
}
fn emulsion(px:f32,py:f32,seed:u32)->vec3f {
  let i=i32(floor(px)); let j=i32(floor(py));
  let h=bitcast<u32>(i)*HX+bitcast<u32>(j)*HY;
  let x=px-f32(i); let y=py-f32(j);
  let a=(1.-x)*grains(seed,h)+x*grains(seed,h+HX);
  let b=(1.-x)*grains(seed,h+HY)+x*grains(seed,h+HY+HX);
  return ((1.-y)*a+y*b)/sqrt((1.-2.*x*(1.-x))*(1.-2.*y*(1.-y)));
}
@compute @workgroup_size(8,8,1)
fn film_grain(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let i=g.y*uni.u0.x+g.x;
  var c=buf_a[i];
  if (c.a<=0.) { buf_a[i]=vec4f(0.); return; }
  let rgb=c.rgb/vec3f(c.a);
  let lo=min(min(rgb.r,rgb.g),rgb.b);
  let hi=max(max(rgb.r,rgb.g),rgb.b);
  let room=min(lo,1.-hi);
  if (room<=0.) { return; }
  let u=(f32(g.x)+.5)*uni.f1.z; let v=(f32(g.y)+.5)*uni.f1.z;
  let x=.92387953*u-.38268343*v; let z=.92387953*v+.38268343*u;
  var n=vec3f(uni.f1.w)*emulsion(x,z,uni.u1.x);
  if (uni.f2.x>0.) {
    let x2=(.79335334*u+.60876143*v)/2.4;
    let z2=(.79335334*v-.60876143*u)/2.4;
    n+=vec3f(uni.f2.x)*emulsion(x2,z2,uni.u1.x^0xb5297a4du);
  }
  let y=dot(rgb,vec3f(.2126,.7152,.0722)); let t=y/(y+.18);
  var wgt=sqrt(max(y,0.)/.18)*(1.-uni.f0.w+uni.f0.w*4.*t*(1.-t));
  wgt*=(1.-uni.f1.x*(1.-fade(y,.18)))*(1.-uni.f1.y*fade(y-.18,.82));
  let dye=vec3f(n.y,-(.2126*n.y+.0722*n.z)/.7152,n.z);
  let delta=(vec3f(uni.f0.x*n.x)+uni.f0.y*dye)*vec3f(uni.f0.z*wgt);
  let peak=max(max(abs(delta.x),abs(delta.y)),abs(delta.z));
  buf_a[i]=vec4f(c.rgb+delta*(c.a*min(1.,room/max(peak,1e-20))),c.a);
}

// blur_h / blur_v: u0=(w,h,radius,clamp) f0=(inv_2s2,inv_mass). Read b1, write b2.
@compute @workgroup_size(8,8,1)
fn blur_h(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let w=uni.u0.x; let i=g.y*w+g.x;
  let rad=i32(uni.u0.z); let cl=(uni.u0.w&1u)!=0u;
  var acc=buf_a[i]*uni.f0.y;
  for (var j=1;j<=rad;j=j+1) {
    let wj=exp(f32(j*j)*uni.f0.x)*uni.f0.y;
    let xl=i32(g.x)-j; let xr=i32(g.x)+j;
    var ta=vec4f(0.); var tb=vec4f(0.);
    if (cl) {
      ta=buf_a[g.y*w+u32(clamp(xl,0,i32(w)-1))];
      tb=buf_a[g.y*w+u32(clamp(xr,0,i32(w)-1))];
    } else {
      if (xl>=0) { ta=buf_a[g.y*w+u32(xl)]; }
      if (xr<i32(w)) { tb=buf_a[g.y*w+u32(xr)]; }
    }
    acc+=(ta+tb)*wj;
  }
  buf_b[i]=acc;
}
@compute @workgroup_size(8,8,1)
fn blur_v(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let w=uni.u0.x; let i=g.y*w+g.x;
  let rad=i32(uni.u0.z); let cl=(uni.u0.w&1u)!=0u;
  var acc=buf_a[i]*uni.f0.y;
  for (var j=1;j<=rad;j=j+1) {
    let wj=exp(f32(j*j)*uni.f0.x)*uni.f0.y;
    let yl=i32(g.y)-j; let yr=i32(g.y)+j;
    var ta=vec4f(0.); var tb=vec4f(0.);
    if (cl) {
      ta=buf_a[u32(clamp(yl,0,i32(uni.u0.y)-1))*w+g.x];
      tb=buf_a[u32(clamp(yr,0,i32(uni.u0.y)-1))*w+g.x];
    } else {
      if (yl>=0) { ta=buf_a[u32(yl)*w+g.x]; }
      if (yr<i32(uni.u0.y)) { tb=buf_a[u32(yr)*w+g.x]; }
    }
    acc+=(ta+tb)*wj;
  }
  buf_b[i]=acc;
}

// matte_choke: u0=(w,h,rad,dilate) f0=(base2,frac,inv_frac).
fn cover(c:vec4f,alpha:f32,donor:vec4f)->vec4f {
  if (c.a==alpha) { return c; }
  if (alpha<=0.) { return vec4f(0.); }
  var rgb=c.rgb;
  if (alpha<c.a) { rgb=rgb*(alpha/c.a); }
  else { rgb=rgb+donor.rgb*((alpha-c.a)/max(donor.a,1e-20)); }
  return vec4f(rgb,alpha);
}
@compute @workgroup_size(8,8,1)
fn matte_choke(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let w=uni.u0.x; let i=g.y*w+g.x;
  let rad=i32(uni.u0.z); let dil=(uni.u0.w&1u)!=0u;
  let b2=i32(uni.f0.x);
  let c=buf_a[i]; var aa=c; var bb=c;
  for (var j=-rad;j<=rad;j=j+1) {
    let row=u32(clamp(i32(g.y)+j,0,i32(uni.u0.y)-1))*w;
    let rem=rad*rad-j*j;
    for (var k=-rad;k<=rad;k=k+1) {
      if ((j==0 && k==0) || k*k>rem) { continue; }
      let v=buf_a[row+u32(clamp(i32(g.x)+k,0,i32(w)-1))];
      if (j*j+k*k<=b2) {
        if (dil) { if (v.a>aa.a) { aa=v; } } else { if (v.a<aa.a) { aa=v; } }
      }
      if (dil) { if (v.a>bb.a) { bb=v; } } else { if (v.a<bb.a) { bb=v; } }
    }
  }
  buf_b[i]=cover(c,aa.a,aa)*uni.f0.z+cover(c,bb.a,bb)*uni.f0.y;
}

// matte_feather: u0=(w,h,rad,..) f0=(inv_s2,e45,inv_e,protect) f1.x=f_unit.
@compute @workgroup_size(8,8,1)
fn matte_feather(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let w=uni.u0.x; let i=g.y*w+g.x;
  let rad=i32(uni.u0.z);
  let c=buf_a[i]; var donor=vec4f(0.); var delta=0.; var m=1.;
    for (var j=-rad;j<=rad;j=j+1) {
    let row=u32(clamp(i32(g.y)+j,0,i32(uni.u0.y)-1))*w;
    let span=i32(floor(sqrt(f32(rad*rad-j*j))));
    for (var k=-span;k<=span;k=k+1) {
      let d=j*j+k*k;
      if (d==0) { continue; }
      let xi=u32(clamp(i32(g.x)+k,0,i32(w)-1));
      let v=buf_a[row+xi];
      let gap=v.a-c.a; let range=1.-uni.f0.w*gap*gap;
      let wt=max(0.,exp(f32(d)*uni.f0.x)-uni.f0.y)*uni.f0.z*range*range;
      m+=wt; delta+=gap*wt;
      if (gap>0.) { donor+=v*wt; }
    }
  }
  buf_b[i]=cover(c,unit(c.a+uni.f1.x*delta/m),donor);
}

// Glow pyramid. buf_f holds grid[0] at 0..w*h, rows at w*h, atlas at 2*w*h.
// glow_extract: u0=(w,h,..) f0=(threshold,knee). Reads buf_a into buf_f.
@compute @workgroup_size(8,8,1)
fn glow_extract(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let c=buf_a[g.y*uni.u0.x+g.x];
  let d=min(c.a,max(c.r,max(c.g,c.b)))-c.a*uni.f0.x;
  let k=c.a*uni.f0.y;
  let t=clamp(d+k,0.,2.*k);
  buf_f[g.y*uni.u0.x+g.x]=max(d,t*t/max(4.*k,1e-20));
}
// glow_across: u0=(fine_w,fine_h,fine_off,rows_off) u1=(cols,pad_x,..).
@compute @workgroup_size(8,8,1)
fn glow_across(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u1.x || g.y>=uni.u0.y) { return; }
  var h=0.;
  for (var k=0;k<7;k=k+1) {
    let j=2*i32(g.x)-i32(uni.u1.y)+k-3;
    if (bitcast<u32>(j)<uni.u0.x) { h+=BINOM[k]*buf_f[uni.u0.z+g.y*uni.u0.x+u32(j)]; }
  }
  buf_f[uni.u0.w+g.y*uni.u1.x+g.x]=h;
}
// glow_reduce: u0=(cols,lines,rows_off,coarse_off) u1=(rows_h,pad_y,..).
@compute @workgroup_size(8,8,1)
fn glow_reduce(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  var o=0.;
  for (var k=0;k<7;k=k+1) {
    let j=2*i32(g.y)-i32(uni.u1.y)+k-3;
    if (bitcast<u32>(j)<uni.u1.x) { o+=BINOM[k]*(1./4096.)*buf_f[uni.u0.z+u32(j)*uni.u0.x+g.x]; }
  }
  buf_f[uni.u0.w+g.y*uni.u0.x+g.x]=o;
}
fn glow_expand(off:u32,sw:u32,sh:u32,x:i32,y:i32)->f32 {
  var total=0.;
  for (var j=0;j<4;j=j+1) {
    let r=y/2-1+j;
    if (bitcast<u32>(r)<sh) {
      var v=0.;
      for (var i=0;i<4;i=i+1) {
        let t=x/2-1+i;
        if (bitcast<u32>(t)<sw) { v+=buf_f[off+u32(r)*sw+u32(t)]*PARITY[x&1][i]; }
      }
      total+=PARITY[y&1][j]*v;
    }
  }
  return total*(1./1024.);
}
// glow_merge_mid: u0=(fine_w,fine_h,fine_off,..) u1=(..,coarse_off,cols,lines)
// u3=(pad_x,pad_y,..) f0.x=weight. In-place on buf_f.
@compute @workgroup_size(8,8,1)
fn glow_merge_mid(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let light=glow_expand(uni.u1.y,uni.u1.z,uni.u1.w,i32(g.x)+i32(uni.u2.x),i32(g.y)+i32(uni.u2.y));
  let i=uni.u0.z+g.y*uni.u0.x+g.x;
  buf_f[i]=buf_f[i]*(1.-uni.f0.x)+uni.f0.x*light;
}
// glow_merge_final: u0=(w,h,..) u1=(..,coarse_off,cols,lines) u2=(pad_x,pad_y,..)
// f0=tint rgba, f1=(intensity,falloff,mix,..). Updates buf_a in place.
@compute @workgroup_size(8,8,1)
fn glow_merge_final(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let light=glow_expand(uni.u1.y,uni.u1.z,uni.u1.w,i32(g.x)+i32(uni.u2.x),i32(g.y)+i32(uni.u2.y))*uni.f1.x;
  let i=g.y*uni.u0.x+g.x;
  let dry=buf_a[i];
  let c=vec4f(clamp(dry.rgb,vec3f(0.),vec3f(dry.a)),dry.a);
  let m=light/(1.+light);
  let s=select(0.,pow(max(m,1e-30),uni.f1.y),m>0.);
  let wet=c+(vec4f(1.)-c)*uni.f0*vec4f(s);
  buf_a[i]=dry*(1.-uni.f1.z)+wet*uni.f1.z;
}

// light_wrap. wrap_h: u0=(w,h,reach,backdrop_zero) f0=(ax,ay,bx,by)
// f1=(xx,xy,yx,yy) f2=(radius,edge,..) writes light (b2) and mass (b5).
fn wrap_cover(xc:i32,y:i32)->vec2f {
  let a=unit(buf_a[u32(y)*uni.u0.x+u32(xc)].a);
  return vec2f(1.-a,a);
}
fn back_tap(x:i32,y:i32)->vec4f {
  if (x<0 || y<0 || x>=i32(uni.u0.x) || y>=i32(uni.u0.y)) { return vec4f(0.); }
  return back[u32(y)*uni.u0.x+u32(x)];
}
fn back_bilinear(px:f32,py:f32)->vec4f {
  if (!(px>-1. && px<f32(uni.u0.x) && py>-1. && py<f32(uni.u0.y))) { return vec4f(0.); }
  let i=i32(floor(px)); let j=i32(floor(py));
  let a=px-f32(i); let b=py-f32(j);
  return (back_tap(i,j)*(1.-a)+back_tap(i+1,j)*a)*(1.-b)+
         (back_tap(i,j+1)*(1.-a)+back_tap(i+1,j+1)*a)*b;
}
fn wrap_donor(xc:i32,y:i32)->vec4f {
  let a=unit(buf_a[u32(y)*uni.u0.x+u32(xc)].a);
  if (a>=1. || (uni.u0.w&1u)!=0u) { return vec4f(0.); }
  let s=f32(xc)+.5-uni.f0.x; let t=f32(y)+.5-uni.f0.y;
  let d=back_bilinear(uni.f0.z+uni.f1.x*s+uni.f1.y*t-.5,uni.f0.w+uni.f1.z*s+uni.f1.w*t-.5);
  return select(vec4f(0.),(1.-a)*d,d.a>0.);
}
fn wrap_build(reach:i32) {
  var sum=vec2f(0.);
  let den=vec2f(1.+uni.f2.x,1.+uni.f2.y);
  for (var i=0;i<=reach;i=i+1) {
    let tt=vec2f(f32(i))/den;
    let v=max(vec2f(0.),vec2f(1.)-tt*tt);
    WTab[i]=v*v;
    sum+=select(vec2f(1.),vec2f(2.),i>0)*v*v;
  }
  for (var i=0;i<=reach;i=i+1) { WTab[i]=WTab[i]/sum; }
}
@compute @workgroup_size(8,8,1)
fn wrap_h(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let reach=i32(uni.u0.z);
  wrap_build(reach);
  let x=i32(g.x); let y=i32(g.y);
  var m=wrap_cover(x,y)*WTab[0];
  var v=wrap_donor(x,y)*WTab[0].x;
  for (var k=1;k<=reach;k=k+1) {
    let xl=clamp(x-k,0,i32(uni.u0.x)-1);
    let xr=clamp(x+k,0,i32(uni.u0.x)-1);
    m+=(wrap_cover(xl,y)+wrap_cover(xr,y))*WTab[k];
    v+=(wrap_donor(xl,y)+wrap_donor(xr,y))*WTab[k].x;
  }
  mass[g.y*uni.u0.x+g.x]=m;
  buf_b[g.y*uni.u0.x+g.x]=v;
}
// wrap_v: u1=(lighten,matte,..) f2=(radius,edge,strength,slope). In-place b1.
@compute @workgroup_size(8,8,1)
fn wrap_v(@builtin(global_invocation_id) g:vec3u) {
  if (g.x>=uni.u0.x || g.y>=uni.u0.y) { return; }
  let i=g.y*uni.u0.x+g.x;
  var c=buf_a[i];
  if (c.a<=0.) { return; }
  let reach=i32(uni.u0.z);
  wrap_build(reach);
  var m=mass[i]*WTab[0];
  var v=buf_b[i]*WTab[0].x;
  for (var k=1;k<=reach;k=k+1) {
    let yl=u32(clamp(i32(g.y)-k,0,i32(uni.u0.y)-1))*uni.u0.x+g.x;
    let yr=u32(clamp(i32(g.y)+k,0,i32(uni.u0.y)-1))*uni.u0.x+g.x;
    m+=(mass[yl]+mass[yr])*WTab[k];
    v+=(buf_b[yl]+buf_b[yr])*WTab[k].x;
  }
  var edge=unit(2.*(c.a-m.y));
  if (edge<4e-6) { edge=0.; }
  let amount=uni.f2.z*edge/(edge+(1.-edge)*uni.f2.w);
  let gain=amount/max(1./32.,max(m.x,v.a));
  var delta=c.a*v.rgb-c.rgb*v.a;
  if ((uni.u1.x&1u)!=0u) { delta=max(delta,vec3f(0.)); }
  let nrgb=select(c.rgb+gain*delta,vec3f(c.a*gain*v.a),(uni.u1.y&1u)!=0u);
  buf_a[i]=vec4f(nrgb,c.a);
}
