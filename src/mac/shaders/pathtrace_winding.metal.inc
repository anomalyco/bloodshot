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

// The authored winding lives in the BLAS. A mirrored instance changes the
// world-space cross product's sign, but never the local front face.
inline bool culls_backfaces(device const Object &o) {
    return o.finish.w==0.f && (uint(o.origin.w)&cull_backfaces_bit)!=0u;
}
// Form both short edges directly. Subtracting two nearly equal long
// edges can round the width of a thin triangle down to zero.
inline float3 winding_normal(float3 a,float3 b,float3 c) {
    float3 e0=b-a, e1=c-b, e2=a-c;
    float l0=dot(e0,e0), l1=dot(e1,e1), l2=dot(e2,e2);
    if (l0>=l1 && l0>=l2) return cross(e1,e2);
    if (l1>=l2) return cross(e2,e0);
    return cross(e0,e1);
}
inline bool front_face(device const Vertex *vertices, device const uint *indices,
                       device const Object &o, uint primitive, float3 localDir, float time) {
    device const uint *tri=indices+o.span.z+3u*primitive;
    device const Vertex *mesh=vertices+o.span.x;
    float3 a=float3(mesh[tri[0]].p), b=float3(mesh[tri[1]].p), c=float3(mesh[tri[2]].p);
#if DEFORMING
    if (o.span.y&kBsTwoPoses) {
        device const Vertex *end=mesh+(o.span.y&kBsCountMask);
        a=mix(a,float3(end[tri[0]].p),time);
        b=mix(b,float3(end[tri[1]].p),time);
        c=mix(c,float3(end[tri[2]].p),time);
    }
#endif
    return dot(winding_normal(a,b,c),localDir)<0.f;
}

// Motion intersectors return a world ray. Apply the inverse basis up to
// a positive scale so even strongly nonuniform instances keep their sign.
inline float3 local_direction(device const Object &o, float3 dir, float time) {
    if (!culls_backfaces(o)) return dir;
    float3x3 m=object_basis(o,time);
    float3x3 cof=float3x3(cross(m[1],m[2]),cross(m[2],m[0]),cross(m[0],m[1]));
    return (dir*cof)*copysign(1.f,dot(m[0],cof[0]));
}
