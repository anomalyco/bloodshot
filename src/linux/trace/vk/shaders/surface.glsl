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
float roughVariance(vec3 normal,float strength) {
    float n=length(normal);
    return n>.05 && n<.999 ? (1.-n)/n*sq(min(strength,1.5)) : 0.;
}
Surface surfaceAt(Hit h,Ray r,float width,mat3 frame,bool raster) {
    Object m=objects[h.id];
    uvec3 ix=corners(h.id,h.tri);
    Vertex a=vertices[ix.x],b=vertices[ix.y],c=vertices[ix.z];
    mat3 tr=mat3(m.x.xyz,m.y.xyz,m.z.xyz);
    vec3 ab=tr*(b.a.xyz-a.a.xyz),ac=tr*(c.a.xyz-a.a.xyz);
    vec3 g=unit(cross(ab,ac));
    vec3 n=normalAt(m,a,b,c,h.uv,g);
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
    Surface s=Surface(f,f,m.offset.xyz+tr*lp,g,m.base.xyz,m.emit.xyz,m.base.w,m.optic.y,m.emit.w,1.,width,err,front);
    vec2 paint=vec2(0);
    if (hasPaint && (m.mask&0x40000000u)!=0u) {
        uvec3 p=ix+(m.mask&0x1fffffffu);
        Vertex x=vertices[p.x],y=vertices[p.y],z=vertices[p.z];
        s.base*=x.a.xyz+(y.a.xyz-x.a.xyz)*h.uv.x+(z.a.xyz-x.a.xyz)*h.uv.y;
        // Paint3D word 7 holds metallic_delta in [-1, 1], or 2 + alpha in [2, 3]
        // for per-vertex coverage alpha (metallic_delta == 0; bs_paint_metallic_delta).
        vec2 dx=vec2(x.b.z,x.b.w>=2. ? 0. : x.b.w);
        vec2 dy=vec2(y.b.z,y.b.w>=2. ? 0. : y.b.w);
        vec2 dz=vec2(z.b.z,z.b.w>=2. ? 0. : z.b.w);
        paint=dx+(dy-dx)*h.uv.x+(dz-dx)*h.uv.y;
    }
    float variance=0.,coatVar=0.;
    if (hasMaps) {
        vec2 flip=vec2(1,-1)*m.maps.w;
        vec2 uv=(st+h.uv.x*u+h.uv.y*v)*flip+vec2(0,1);
        float pitch=width*(raster ? min(1.,cam.mapPitch*max(0.,dot(r.d,frame[2]))) : 1.);
        vec3 x=cross(ac,r.d),y=cross(r.d,ab);
        float d=dot(x,ab);
        vec2 scale=flip*(abs(d)>1.e-24 ? pitch/d : 0.);
        vec2 dx=scale*(u*dot(x,frame[0])+v*dot(y,frame[0]));
        vec2 dy=scale*(u*dot(x,frame[1])+v*dot(y,frame[1]));
        // One anisotropic gather site bounds code size even when the
        // optimizer inlines the whole surface function.
        float refs[9]=float[](m.maps.x,m.maps.y,m.maps.z,m.pbr.x,m.pbr.y,m.pbr.z,
                             m.scatter.w,m.aux_maps.x,m.aux_maps.y);
        for (int i=0;i<9;i++) {
            if (refs[i]==0.) continue;
            vec3 value=footprintMap(refs[i],i==0 || i==4,uv,dx,dy);
            if (i==0) s.base*=value;
            if (i==2) s.rough*=value.x;
            if (i==3) { s.rough*=value.y; s.metal*=value.z; }
            if (i==4) s.emission*=value;
            if (i==5) s.metal*=value.x;
            if (i==7) s.coatRough=saturate(s.coatRough*value.x);
            if (i==8) s.ao=mix(1.,saturate(value.x),saturate(m.spec_tint.w));
            if (i==1 || i==6) {
                float strength=i==1 ? m.detail.y : (m.finish.w==0. ? m.surface.w : 1.);
                vec3 delta=2.*value-1.;
                vec3 bump=(f[0]*delta.x+f[1]*delta.y*sign(m.pbr.w))*(strength/max(.1,delta.z));
                if (i==1) {
                    variance=roughVariance(delta,strength);
                    if (m.scatter.w==0.) coatVar=variance;
                    vec3 tilted=unit(n+bump);
                    if (dot(tilted,r.d)<-1.e-5) s.axes=tangent(tilted,f[0],f[1]);
                } else {
                    coatVar=roughVariance(delta,strength);
                    float cs=dot(bump,-r.d);
                    if (cs<0.) bump*=min(1.,.8*dot(n,-r.d)/(-cs));
                    s.coatAxes=tangent(unit(n+bump),f[0],f[1]);
                }
            }
        }
    }
    if (paint!=vec2(0)) {
        s.rough=saturate(s.rough+paint.x);
        s.metal=saturate(s.metal+paint.y);
    }
    if (variance>0.) s.rough=sqrt(saturate(sq(s.rough)+variance));
    if (coatVar>0.) s.coatRough=sqrt(saturate(sq(s.coatRough)+coatVar));
    if (m.medium.w<=1.) {
        s.axes=validReflection(g,-r.d,s.axes);
        if (hasMaps && m.scatter.w>0.) s.coatAxes=validReflection(g,-r.d,s.coatAxes);
    }
    if (!hasMaps || m.scatter.w==0.) s.coatAxes=s.axes;
    s.base=saturate(s.base);
    return s;
}
