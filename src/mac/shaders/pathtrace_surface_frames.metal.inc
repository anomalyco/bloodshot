// UV derivatives are constant over a triangle. Carry the handedness across
// mirrored UV islands and nonuniform instance transforms.
struct Frame { float3 n, t, b; };
#if MOVING
inline float4 srt_quat(float3 c0,float3 c1,float3 c2,thread float3 &sc) {
    float sx=length(c0), sy=length(c1), sz=length(c2);
    c0/=max(sx,1e-8f); c1/=max(sy,1e-8f); c2/=max(sz,1e-8f);
    if (dot(c0,cross(c1,c2))<0.f) { c0=-c0; sx=-sx; }
    sc=float3(sx,sy,sz);
    float tr=c0.x+c1.y+c2.z;
    float4 q;
    if (tr>0.f) {
        float s=sqrt(tr+1.f)*2.f;
        q=float4((c1.z-c2.y)/s,(c2.x-c0.z)/s,(c0.y-c1.x)/s,.25f*s);
    } else if (c0.x>c1.y && c0.x>c2.z) {
        float s=sqrt(max(0.f,1.f+c0.x-c1.y-c2.z))*2.f;
        q=float4(.25f*s,(c1.x+c0.y)/s,(c2.x+c0.z)/s,(c1.z-c2.y)/s);
    } else if (c1.y>c2.z) {
        float s=sqrt(max(0.f,1.f+c1.y-c0.x-c2.z))*2.f;
        q=float4((c1.x+c0.y)/s,.25f*s,(c2.y+c1.z)/s,(c2.x-c0.z)/s);
    } else {
        float s=sqrt(max(0.f,1.f+c2.z-c0.x-c1.y))*2.f;
        q=float4((c2.x+c0.z)/s,(c2.y+c1.z)/s,.25f*s,(c0.y-c1.x)/s);
    }
    return normalize(q);
}
inline float3x3 srt_eval(float4 q0,float4 q1,float3 s0,float3 s1,float t) {
    float d=dot(q0,q1);
    float4 q;
    if (d>.9995f) {
        q=normalize(mix(q0,q1,t));
    } else {
        float th=acos(clamp(d,-1.f,1.f));
        float invS=1.f/sin(th);
        q=q0*(sin((1.f-t)*th)*invS)+q1*(sin(t*th)*invS);
    }
    float3 sc=mix(s0,s1,t);
    float xx=q.x*q.x, yy=q.y*q.y, zz=q.z*q.z;
    float xy=q.x*q.y, xz=q.x*q.z, yz=q.y*q.z;
    float wx=q.w*q.x, wy=q.w*q.y, wz=q.w*q.z;
    return float3x3(
        float3(1.f-2.f*(yy+zz),2.f*(xy+wz),2.f*(xz-wy))*sc.x,
        float3(2.f*(xy-wz),1.f-2.f*(xx+zz),2.f*(yz+wx))*sc.y,
        float3(2.f*(xz+wy),2.f*(yz-wx),1.f-2.f*(xx+yy))*sc.z);
}
#endif
float3x3 object_basis(device const Object &o,float time) {
    float3x3 m=float3x3(o.x.xyz,o.y.xyz,o.z.xyz);
#if MOVING
    if (has_srt && o.closeOrigin.w==3.f) {
        // Match the 9-keyframe (8-segment) piecewise-linear SLERP uploaded to MetalRT
        // so reconstructed hit positions and shading normals align with the TLAS.
        float3 s0,s1;
        float4 q0=srt_quat(o.x.xyz,o.y.xyz,o.z.xyz,s0);
        float4 q1=srt_quat(o.closeX.xyz,o.closeY.xyz,o.closeZ.xyz,s1);
        if (dot(q0,q1)<0.f) q1=-q1;
        float u=clamp(time,0.f,1.f)*8.f;
        uint k=min(uint(u),7u);
        float f=u-float(k);
        float3x3 m0=srt_eval(q0,q1,s0,s1,float(k)*.125f);
        float3x3 m1=srt_eval(q0,q1,s0,s1,float(k+1u)*.125f);
        return float3x3(mix(m0[0],m1[0],f),mix(m0[1],m1[1],f),mix(m0[2],m1[2],f));
    }
    if (has_instance_motion && o.closeOrigin.w>0) {
        m[0]=mix(m[0],o.closeX.xyz,time);
        m[1]=mix(m[1],o.closeY.xyz,time);
        m[2]=mix(m[2],o.closeZ.xyz,time);
    }
#endif
    return m;
}
Frame tangent_frame(float3x3 basis, float3 n, Vertex a, Vertex b, Vertex c) {
    float2 u = b.uv-a.uv, v = c.uv-a.uv;
    float d = u.x*v.y-u.y*v.x;
    float3 ab = float3(b.p)-float3(a.p), ac = float3(c.p)-float3(a.p);
    float3 t = (basis*(ab*v.y-ac*u.y))*sign(d);
    t -= n*dot(t,n);
    t = dot(t,t)>1e-24f ? normalize(t) : basis_x(n);
    float3 y = cross(n,t);
    if (dot(y,basis*(ac*u.x-ab*v.x))*sign(d) < 0) y = -y;
    return Frame{n,t,y};
}
Frame reframe(Frame f, float3 n) {
    float3 t = f.t - n*dot(f.t, n);
    t = dot(t, t) > 1e-16f ? normalize(t) : basis_x(n);
    float3 b = cross(n, t);
    return Frame{n, t, b*copysign(1.f, dot(b, f.b))};
}
