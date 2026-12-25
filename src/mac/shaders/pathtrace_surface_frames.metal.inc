// UV derivatives are constant over a triangle. Carry the handedness across
// mirrored UV islands and nonuniform instance transforms.
struct Frame { float3 n, t, b; };
float3x3 object_basis(device const Object &o,float time) {
    float3x3 m=float3x3(o.x.xyz,o.y.xyz,o.z.xyz);
#if MOVING
    if (o.closeOrigin.w>0) {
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
    t = dot(t,t)>1e-16f ? normalize(t) : basis_x(n);
    float3 y = cross(n,t);
    if (dot(y,basis*(ac*u.x-ab*v.x))*d < 0) y = -y;
    return Frame{n,t,y};
}
Frame reframe(Frame f, float3 n) {
    float3 t = f.t - n*dot(f.t, n);
    t = dot(t, t) > 1e-16f ? normalize(t) : basis_x(n);
    float3 b = cross(n, t);
    return Frame{n, t, b*copysign(1.f, dot(b, f.b))};
}
