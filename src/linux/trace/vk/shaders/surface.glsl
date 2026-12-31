mat3 tangent(vec3 n,vec3 t,vec3 b) {
    vec3 v=t-n*dot(t,n);
    vec3 x=dot(v,v)<1.e-16 ? basis(n)[0] : unit(v);
    vec3 y=cross(n,x);
    return mat3(x,dot(y,b)<0. ? -y : y,n);
}
mat3 validReflection(vec3 g,vec3 v,mat3 f) {
    vec3 r=reflect(-v,f[2]);
    float cosR=dot(r,g),minimum=min(.08,max(0.,dot(v,g)));
    if (cosR>=minimum) return f;
    vec3 proj=r-g*cosR;
    vec3 rn=length(proj)>1.e-6 ? unit(proj)*sqrt(1.-minimum*minimum)+g*minimum : g;
    vec3 h=v+rn;
    return tangent(dot(h,h)>1.e-8 ? unit(h) : g,f[0],f[1]);
}
// Filtered normal-map variance-to-roughness (mirrors src/linux/trace/surface.c).
float widenRough(float rough,float widen) { return sqrt(sqrt(min(1.,sq(rough*rough)+widen))); }
vec2 normalVar(float nlen,float strength,float aa,float kept) {
    if (hasSpecAa && aa>0.) {
        float nl=nlen/kept;
        return vec2(2.*aa*sq(strength)*max(0.,(1.-nl)/max(nl,.05)-3.e-5),1.);
    }
    return nlen>.05 && nlen<.999 ? vec2((1.-nlen)/nlen*sq(min(strength,1.5)),1.) : vec2(0);
}
void applyStrand(inout Surface s,Vertex a,Vertex b,Vertex c,mat3 tr,vec3 ab,vec3 ac,
                 vec2 u,vec2 v,vec3 gRaw,vec3 nRaw,vec2 bary,vec3 view) {
    Vertex x=a,y=b;
    if (b.b.w==c.b.w) x=c;
    else if (a.b.w==c.b.w) y=c;
    vec3 edge=tr*(x.a.xyz-y.a.xyz);
    float turn=length(normalOf(x)-normalOf(y));
    float radius=length(edge)/max(.125,turn),h=0.;
    bool entry=dot(gRaw,view)>=0.;
    vec3 axis=s.axes[1];
    if (a.b.w==b.b.w && b.b.w==c.b.w) {
        axis=s.geometric*(entry==(a.b.w>.5) ? 1. : -1.);
    } else if (turn>0. && x.b.w==y.b.w && (a.b.z==b.b.z || b.b.z==c.b.z || a.b.z==c.b.z)) {
        vec3 na=normalOf(a),nb=normalOf(b),nc=normalOf(c);
        vec3 rn=(na==nb && na==nc) ? na : na*(1.-bary.x-bary.y)+nb*bary.x+nc*bary.y;
        float rlen=length(rn);
        vec3 radial=nRaw*(entry ? rlen : -rlen);
        h=fiberImpact(axis,view,radial,edge,turn);
    } else {
        radius=ribbonRadius;
        vec3 vv=ac*u.x-ab*v.x;
        vv-=s.axes[2]*dot(vv,s.axes[2]);
        if (dot(vv,vv)>1.e-24) {
            axis=unit(vv)*copySign1(dot(axis,vv));
            vec3 t=cross(axis,s.axes[2]);
            s.axes[0]=t*copySign1(dot(t,s.axes[0]));
        }
    }
    s.front=entry; s.axes[1]=axis;
    s.strand=vec2(clamp(h,-1.,1.),entry ? radius : -radius);
    s.base=saturate(s.base);
    s.rough=saturate(s.rough);
    s.metal=0.;
}
// Mirrors surface.c:pt_fiber_exit; skips only the current cylinder's exit wall.
float fiberExit(Surface s,uint id,Ray r,float end,uint mask) {
    float radius=s.strand.y;
    if (radius==0. || abs(radius)==ribbonRadius || dot(r.d,s.geometric)>=0.) return 0.;
    float reach=3.*abs(radius)/max(.01,length(cross(r.d,s.axes[1])));
    Hit h=traceRay(r,mask,0.,min(reach,end),0u,false);
    if (h.id!=id) return 0.;
    uvec3 ix=corners(h.id,h.tri);
    Object m=objects[h.id];
    mat3 tr=mat3(m.x.xyz,m.y.xyz,m.z.xyz);
    vec3 tg=unit(cross(tr*(vertices[ix.y].a.xyz-vertices[ix.x].a.xyz),
                       tr*(vertices[ix.z].a.xyz-vertices[ix.x].a.xyz)));
    if ((dot(tg,r.d)<0.)==(radius>0.)) return 0.;
    return min(end,h.t+max(1./524288.,h.t/262144.));
}
Surface surfaceAt(Hit h,Ray r,float width,mat3 frame,bool raster,bool allowPom) {
    Object m=objects[h.id];
    uvec3 ix=corners(h.id,h.tri);
    Vertex a=vertices[ix.x],b=vertices[ix.y],c=vertices[ix.z];
    mat3 tr=mat3(m.x.xyz,m.y.xyz,m.z.xyz);
    vec3 ab=tr*(b.a.xyz-a.a.xyz),ac=tr*(c.a.xyz-a.a.xyz);
    vec3 g=unit(cross(ab,ac)),gRaw=g;
    vec3 n=normalAt(m,a,b,c,h.uv,g),nRaw=n;
    bool front=dot(n,r.d)<=0.;
    if (!front) n=-n;
    if (dot(g,r.d)>0.) g=-g;
    vec2 st=a.b.zw,u=b.b.zw-st,v=c.b.zw-st;
    float det=u.x*v.y-u.y*v.x;
    mat3 f=tangent(n,(ab*v.y-ac*u.y)*(det<0. ? -1. : 1.),(ac*u.x-ab*v.x)*det);
    vec3 lp=(1.-h.uv.x-h.uv.y)*a.a.xyz+h.uv.x*b.a.xyz+h.uv.y*c.a.xyz;
    vec3 span=max(abs(a.a.xyz),max(abs(b.a.xyz),abs(c.a.xyz)));
    vec3 werr=abs(tr[0])*span.x+abs(tr[1])*span.y+abs(tr[2])*span.z;
    float err=dot(abs(g),werr)/524288.;
    vec2 stHit=st+h.uv.x*u+h.uv.y*v;
    Surface s=Surface(f,f,m.offset.xyz+tr*lp,g,m.base.xyz,m.emit.xyz,m.base.w,m.optic.y,0.,m.emit.w,0.,1.,width,err,front,n,vec2(1,0),vec2(0));
    vec2 paint=vec2(0);
    bool painted=hasPaint && (m.mask&0x40000000u)!=0u;
    Domain dom=Domain(vec3(0),vec3(0),vec3(0),vec3(0),vec3(0));
    if (painted) {
        uvec3 p=ix+(m.mask&0x1fffffffu);
        Vertex x=vertices[p.x],y=vertices[p.y],z=vertices[p.z];
        s.base*=x.a.xyz+(y.a.xyz-x.a.xyz)*h.uv.x+(z.a.xyz-x.a.xyz)*h.uv.y;
        if (hasDetail) {
            vec3 d0=normalOf(x);
            dom.ab=normalOf(y)-d0; dom.ac=normalOf(z)-d0;
            dom.p=d0+h.uv.x*dom.ab+h.uv.y*dom.ac;
        }
        // Paint3D word 7 holds metallic_delta in [-1, 1], or 2 + alpha in [2, 3]
        // for per-vertex coverage alpha (metallic_delta == 0; bs_paint_metallic_delta).
        vec2 dx=vec2(x.b.z,x.b.w>=2. ? 0. : x.b.w);
        vec2 dy=vec2(y.b.z,y.b.w>=2. ? 0. : y.b.w);
        vec2 dz=vec2(z.b.z,z.b.w>=2. ? 0. : z.b.w);
        paint=dx+(dy-dx)*h.uv.x+(dz-dx)*h.uv.y;
    }
    if (hasRock && m.finish.w==-1. && m.maps.x==0.) s.base*=stHit.x;
    float variance=0.,coatVar=0.,aa=0.,wetTex=0.;
    bool hasVar=false,hasCoatVar=false;
    vec3 bump=vec3(0);
    if (hasMaps) {
        vec2 flip=vec2(1,-1)*m.maps.w;
        vec2 uv=stHit*flip+vec2(0,1);
        float pitch=width*(raster ? min(1.,cam.mapPitch*max(0.,dot(r.d,frame[2]))) : 1.);
        vec3 x=cross(ac,r.d),y=cross(r.d,ab);
        float d=dot(x,ab);
        vec2 scale=flip*(abs(d)>1.e-24 ? pitch/d : 0.);
        vec2 dx=scale*(u*dot(x,frame[0])+v*dot(y,frame[0]));
        vec2 dy=scale*(u*dot(x,frame[1])+v*dot(y,frame[1]));
        bool inst=m.finish.w==0.;
        float triScale=0.;
        if ((hasTriplanar || hasSpecAa) && inst && cam.extBase!=0u) {
            uint slot=cam.extBase+3u*h.id;
            if (hasTriplanar) triScale=uintBitsToFloat(cam.tree[slot]);
            if (hasSpecAa) aa=uintBitsToFloat(cam.tree[slot+1u]);
        }
        bool useTri=hasTriplanar && triScale>0.;
        vec2 coatUv=uv;
        if (hasPom && allowPom && !useTri && inst && m.aux_maps.z>0. && m.aux_maps.w>0. && (!hasFiber || m.cone.w!=6.) &&
            (m.maps.x!=0. || m.maps.y!=0. || m.maps.z!=0. || m.pbr.x!=0. || m.pbr.y!=0. ||
             m.pbr.z!=0. || m.y.w!=0. || m.scatter.w!=0. || m.aux_maps.x!=0. || m.aux_maps.y!=0.)) {
            uv=pomUv(m.aux_maps.z,m.aux_maps.w,uv,dx,dy,ab,ac,u,v,m.maps.w,f,-r.d);
            // Thin glaze (clearcoat <= 0.3) follows substrate POM; thick lacquer stays flush.
            if (m.finish.x<=.3) coatUv=uv;
        }
        float triK=(hasTriplanar && hasSpecAa && useTri && aa>0.) ? triKept(n) : 1.;
        float flipY=(floatBitsToUint(m.pbr.w)&0x80000000u)!=0u ? -1. : 1.;
        // One anisotropic gather site bounds code size even when the
        // optimizer inlines the whole surface function.
        float wetRef=(hasDetail && (m.z.w>0. || m.x.w>0.)) ? m.y.w : 0.;
        float slopeRef=(hasRock && m.finish.w==-2.) ? m.lamp.y : 0.;
        float refs[11]=float[](m.maps.x,m.maps.y,m.maps.z,m.pbr.x,m.pbr.y,m.pbr.z,
                              m.scatter.w,inst ? m.aux_maps.x : 0.,inst ? m.aux_maps.y : 0.,wetRef,slopeRef);
        for (int i=0;i<11;i++) {
            if (refs[i]==0.) continue;
            vec2 ruv=(hasPom && (i==6 || i==7)) ? coatUv : uv,rdx=dx,rdy=dy;
            float blend=1.;
            if (hasRock && i==10) {
                vec2 sz=m.lamp.xw;
                ruv=(uv-m.cone.zw)/sz; rdx=dx/sz; rdy=dy/sz;
                vec2 border=min(ruv,1.-ruv);
                blend=smoothstep(0.,.03,min(border.x,border.y));
                if (blend==0.) continue;
            }
            float strength=i==1 ? m.detail.y : (inst ? m.surface.w : 1.);
            vec3 value=vec3(0);
            vec4 triDelta=vec4(0);
            if (hasTriplanar && useTri) {
                if (i==1 || i==6) triDelta=triNormalDelta(refs[i],s.point,n,triScale,width,flipY,strength);
                else value=triMap(refs[i],s.point,n,triScale,width,i==0 || i==4);
            } else {
                value=footprintMap(refs[i],i==0 || i==4,ruv,rdx,rdy);
            }
            if (i==0) s.base*=value;
            if (i==2) { s.rough*=value.x; if (hasSkin) s.tissue=value.yz; }
            if (i==3) { s.rough*=value.y; s.metal*=value.z; }
            if (i==4) s.emission*=value;
            if (i==5) s.metal*=value.x;
            if (i==7) s.coatRough=saturate(s.coatRough*value.x);
            if (i==8) s.ao=mix(1.,saturate(value.x),saturate(m.spec_tint.w));
            if (hasDetail && i==9) wetTex=value.x;
            if (hasRock && i==10) {
                vec3 slope=2.*value-1.;
                bump=mix(bump,f[0]*slope.x+f[1]*slope.y,blend);
            }
            if (i==1 || i==6) {
                vec3 nb; float nlen;
                if (hasTriplanar && useTri) { nb=triDelta.xyz; nlen=triDelta.w; }
                else {
                    vec3 delta=2.*value-1.; nlen=length(delta);
                    nb=(f[0]*delta.x+f[1]*(delta.y*flipY))*(strength/max(.1,delta.z));
                }
                vec2 nv=normalVar(nlen,strength,aa,triK);
                if (i==1) {
                    if (nv.y>0.) {
                        variance=nv.x; hasVar=true;
                        if (!(m.scatter.w>0.)) { coatVar=nv.x; hasCoatVar=true; }
                    }
                    bump=nb;
                } else {
                    if (nv.y>0.) { coatVar=nv.x; hasCoatVar=true; }
                    float cs=dot(nb,-r.d);
                    if (cs<0.) nb*=min(1.,.8*dot(n,-r.d)/(-cs));
                    s.coatAxes=tangent(unit(n+nb),f[0],f[1]);
                }
            }
        }
    }
    if (paint!=vec2(0)) {
        s.rough=saturate(s.rough+paint.x);
        s.metal=saturate(s.metal+paint.y);
    }
    if (hasFiber && m.finish.w==0. && m.cone.w==6.) {
        applyStrand(s,a,b,c,tr,ab,ac,u,v,gRaw,nRaw,h.uv,-r.d);
        return s;
    }
    float baseCoatRough=s.coatRough;
    if (hasMaps && hasVar)
        s.rough=(hasSpecAa && aa>0.) ? widenRough(s.rough,variance) : sqrt(saturate(sq(s.rough)+variance));
    if (hasMaps && hasCoatVar) {
        if (hasSpecAa && aa>0.) {
            s.coatRough=widenRough(s.coatRough,coatVar);
            if (!(m.scatter.w>0.)) s.coatWiden=sq(sq(s.coatRough))-sq(sq(baseCoatRough));
        } else s.coatRough=sqrt(saturate(sq(s.coatRough)+coatVar));
    }
    if (hasDetail)
        applyDetail(s,m,lp,stHit,u,v,ab,ac,r.d,width,frame,f,painted,dom,baseCoatRough,wetTex,bump);
    if ((hasMaps || hasDetail) && dot(bump,bump)>0.) {
        vec3 tilted=unit(n+bump);
        if (dot(tilted,r.d)<-1.e-5) s.axes=tangent(tilted,f[0],f[1]);
    }
    if (m.medium.w<=1. && !(hasPrio && isDielectric(m,objPrio(h.id)))) {
        s.axes=validReflection(g,-r.d,s.axes);
        if (hasMaps && m.scatter.w>0.) s.coatAxes=validReflection(g,-r.d,s.coatAxes);
    }
    if (!hasMaps || m.scatter.w==0.) s.coatAxes=s.axes;
    s.base=saturate(s.base);
    return s;
}
