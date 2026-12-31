// TLAS custom index = draw, primitive index = local triangle. Two-sided opaque
// instances stay on the fixed-function path unless a light excludes a housing.
uint coverageSeed;
uvec3 corners(uint id,uint tri) {
    uint i=objects[id].mesh+3u*tri;
    return objects[id].span+uvec3(indices[i],indices[i+1u],indices[i+2u]);
}
// Mirrors pt_is_holdout() and pt_alpha_binding() in world.h (BS_DRAW_HOLDOUT_BIT = 65536).
bool isHoldout(Object m) { return abs(m.pbr.w)>65536.; }
float alphaBinding(Object m) {
    float tag=abs(m.pbr.w)-1.;
    return tag>=65536. ? tag-65536. : tag;
}
bool covered(uint id,uint tri,vec2 q,Ray r) {
    Object m=objects[id];
    float bindingId=alphaBinding(m);
    if (!hasAlpha || bindingId==0.) return true;
    uvec3 ix=corners(id,tri);
    vec2 st=vertices[ix.x].b.zw;
    st+=(vertices[ix.y].b.zw-st)*q.x+(vertices[ix.z].b.zw-st)*q.y;
    vec2 uv=st*vec2(1,-1)*m.maps.w+vec2(0,1);
    float alpha=saturate(textureMap(bindingId,false,uv,0.).r);
    if (hasPaint && (m.mask&0x40000000u)!=0u) {
        uvec3 p=ix+(m.mask&0x1fffffffu);
        float w0=vertices[p.x].b.w,w1=vertices[p.y].b.w,w2=vertices[p.z].b.w;
        float a0=w0>=2. ? w0-2. : 1.,a1=w1>=2. ? w1-2. : 1.,a2=w2>=2. ? w2-2. : 1.;
        alpha*=saturate(a0+q.x*(a1-a0)+q.y*(a2-a0));
    }
    if (m.optic.w>0.) return alpha>=m.optic.w;
    // Independent layers, invariant to traversal order. A probe and the
    // continuation of the same reflected ray must see the same coverage.
    uvec3 a=floatBitsToUint(r.o),b=floatBitsToUint(r.d);
    uint key=hash32(coverageSeed^id);
    key=hash32((key+tri)^a.x^hash32(b.x));
    key=hash32((key+a.y)^b.y);
    return alpha>number(hash32((key+a.z)^b.z));
}
// Keep cyclic winding and form the short edge directly: subtracting two long
// edges after rounding can erase the width of a thin triangle.
vec3 shortestEdgeNormal(vec3 e0,vec3 e1,vec3 e2,out uint anchor) {
    float l0=dot(e0,e0),l1=dot(e1,e1),l2=dot(e2,e2);
    if (l0>=l1 && l0>=l2) { anchor=2u; return cross(e1,e2); }
    if (l1>=l2) { anchor=0u; return cross(e2,e0); }
    anchor=1u;
    return cross(e0,e1);
}
// Fixed-function and Woop ray-query intersectors can report a small positive
// t for a triangle at or behind the ray origin when the ray's dominant axis
// runs along a wide, high-aspect-ratio triangle (e.g. a 200 x 0.12 strip).
// Verify against the plane of the two shortest edges anchored at their shared
// vertex (mirrors tri_hit_behind in pathtrace_surface_facet.metal.inc) without
// inflating the ray-origin offset.
bool triHitBehind(uint id,uint tri,Ray r) {
    uvec3 ix=corners(id,tri);
    vec3 p0=vertices[ix.x].a.xyz,p1=vertices[ix.y].a.xyz,p2=vertices[ix.z].a.xyz;
    mat3 tr=mat3(objects[id].x.xyz,objects[id].y.xyz,objects[id].z.xyz);
    vec3 e0=tr*(p1-p0),e1=tr*(p2-p1),e2=tr*(p0-p2);
    uint anchor;
    vec3 ng=shortestEdgeNormal(e0,e1,e2,anchor);
    vec3 ap=anchor==2u ? p2 : (anchor==0u ? p0 : p1);
    vec3 rel=tr*ap+(objects[id].offset.xyz-r.o);
    float dn=dot(r.d,ng),num=dot(rel,ng);
    if (!(abs(dn)>=1.e-30 && abs(dn)<1.e30 && abs(num)<1.e30)) return false;
    return num==0. || (num<0.)!=(dn<0.);
}
float nextRayT(float t) {
    return t<1.1754944e-38 ? 1.1754944e-38 : uintBitsToFloat(floatBitsToUint(t)+1u);
}
Hit traceRayOnce(Ray r,uint mask,float start,float end,uint skip,bool anyHit,inout bool skipped) {
    rayQueryEXT query;
    uint flags=anyHit ? gl_RayFlagsTerminateOnFirstHitEXT : 0u;
    if (skip!=0u) flags|=gl_RayFlagsNoOpaqueEXT;
    rayQueryInitializeEXT(query,scene,flags,mask,r.o,start,r.d,end);
    while (rayQueryProceedEXT(query)) {
        uint id=rayQueryGetIntersectionInstanceCustomIndexEXT(query,false);
        uint tri=rayQueryGetIntersectionPrimitiveIndexEXT(query,false);
        // BS_DRAW_CULL_BACKFACES: authored winding stays local even under reflection.
        if (objects[id].finish.w==0. && (uint(objects[id].offset.w)&262144u)!=0u) {
            uvec3 ix=corners(id,tri);
            vec3 a=vertices[ix.x].a.xyz,b=vertices[ix.y].a.xyz,c=vertices[ix.z].a.xyz;
            vec3 d=rayQueryGetIntersectionObjectRayDirectionEXT(query,false);
            uint anchor;
            if (!(dot(shortestEdgeNormal(b-a,c-b,a-c,anchor),d)<0.)) continue;
        }
        if (!covered(id,tri,rayQueryGetIntersectionBarycentricsEXT(query,false),r)) continue;
        if (skip!=0u && objects[id].finish.w==0. && ((uint(objects[id].offset.w)>>1)&255u)==skip) {
            skipped=true;
            continue;
        }
        rayQueryConfirmIntersectionEXT(query);
    }
    if (rayQueryGetIntersectionTypeEXT(query,true)==gl_RayQueryCommittedIntersectionNoneEXT)
        return Hit(end,vec2(0),none,none);
    return Hit(rayQueryGetIntersectionTEXT(query,true),rayQueryGetIntersectionBarycentricsEXT(query,true),
               rayQueryGetIntersectionInstanceCustomIndexEXT(query,true),rayQueryGetIntersectionPrimitiveIndexEXT(query,true));
}
Hit traceRaySkipped(Ray r,uint mask,float start,float end,uint skip,bool anyHit,inout bool skipped) {
    float tmin=max(start,1.e-30);
    if (!(end>tmin)) return Hit(end,vec2(0),none,none);
    bool fast=anyHit;
    Hit h=Hit(end,vec2(0),none,none);
    // Single rayQueryEXT site keeps SPIR-V and driver JIT compile time small.
    for (uint k=0u;k<9u;k++) {
        h=traceRayOnce(r,mask,tmin,end,skip,fast,skipped);
        if (h.id==none || !triHitBehind(h.id,h.tri,r)) return h;
        // When an any-hit query returns a behind-origin triangle, re-query
        // closest-hit from the original start so a nearer real occluder is kept.
        if (fast) { fast=false; continue; }
        if (!(h.t<end)) return Hit(end,vec2(0),none,none);
        tmin=nextRayT(h.t);
        if (!(end>tmin)) return Hit(end,vec2(0),none,none);
    }
    return h;
}
Hit traceRay(Ray r,uint mask,float start,float end,uint skip,bool anyHit) {
    bool skipped=false;
    return traceRaySkipped(r,mask,start,end,skip,anyHit,skipped);
}

vec3 normalOf(Vertex v) { return vec3(v.a.w,v.b.xy); }
vec3 normalAt(Object m,Vertex a,Vertex b,Vertex c,vec2 uv,vec3 geometric) {
    vec3 na=normalOf(a),nb=normalOf(b),nc=normalOf(c);
    vec3 n=na==nb && na==nc ? na : na*(1.-uv.x-uv.y)+nb*uv.x+nc*uv.y;
    n=unit(mat3(m.nx.xyz,m.ny.xyz,m.nz.xyz)*n);
    return dot(n,n)<.5 ? geometric : n;
}
vec3 lastStretch(MediumStack media,float t0,float t1) {
    if (hasGlass && t1<0.9e5) {
        uint top=mediumTop(media);
        if (top!=none) {
            float seg=max(0.,t1-t0);
            vec3 sa=objects[top].medium.xyz;
            if (seg>0. && peak(sa)>0.) return exp(-sa*seg);
        }
    }
    return vec3(1);
}
float paneClean(Object m,vec3 p,float ci,float width) {
    float amount=m.lamp.x;
    if (hasMaps && m.maps.z!=0.) {
        vec3 q=p-m.offset.xyz;
        vec2 uv=.5+vec2(m.cone.w*dot(q,m.nx.xyz),-dot(q,m.ny.xyz));
        float size=width/max(.054,ci);
        amount*=footprintMap(m.maps.z,false,uv,vec2(size*length(m.nx.xyz),0.),vec2(0.,size*length(m.ny.xyz))).x;
    }
    return exp(-amount/max(1.e-5,ci));
}
vec3 panePlate(uint id,Object m,float ci) {
    float ct=transmitted(ci,m.medium.w);
    vec3 rho=m.film.x!=0. ? reflectance(id,ci) : vec3(dielectric(ci,1./m.medium.w,ct));
    vec3 beer=exp(-m.medium.xyz*(m.cone.x/max(1.e-6,ct)));
    return beer*(1.-rho)*(1.-rho)/max(vec3(1.e-8),1.-rho*rho*beer*beer);
}
vec3 thinShadowSlab(uint id,Object m) {
    float f0=sq((m.medium.w-1.)/(m.medium.w+1.));
    vec3 R=m.film.x>0. ? reflectance(id,1.) : vec3(f0);
    R*=saturate(m.surface.z);
    vec3 T=exp(-m.medium.xyz*m.media.w);
    vec3 omR=vec3(1)-R;
    return ((omR*omR)*T/max(vec3(1)-(R*R)*(T*T),vec3(1.e-6)))*m.lamp.w;
}
// W is 1 when the ray stepped through an ignored shadow_group caster, else 0.
vec4 visibilityFrom(Ray r,float start,float dist,uint skip,uint starId,out float hitT) {
    hitT=dist;
    bool isStar=hasStellar && starId!=none;
    float end=isStar ? far : dist*(1.-1./262144.);
    if (!isStar && end<=max(start,1.e-30)) return vec4(1,1,1,0);
    bool skipped=false;
    if (!clearShadows) {
        if (isStar) {
            Hit h=traceRaySkipped(r,2u,start,end,skip,false,skipped);
            if (h.id!=starId) return vec4(0);
            hitT=h.t;
            return vec4(1,1,1,skipped ? 1. : 0.);
        }
        return traceRaySkipped(r,2u,start,end,skip,true,skipped).id==none ? vec4(1,1,1,skipped ? 1. : 0.) : vec4(0);
    }
    vec3 trans=vec3(1);
    MediumStack media=emptyMedia();
    uint transHits=0u;
    float segStart=start;
    bool automatic=hasGlass && !hasDispersion && cam.quality.z>0. && cam.history.y==0. &&
                   cam.limits.x>0. && cam.reuse.z==0. && cam.quality.y>=4.;
    for (int k=0;k<32;k++) {
        Hit h=traceRaySkipped(r,2u,start,end,skip,false,skipped);
        if (h.id==none) return isStar ? vec4(0) : vec4(trans*lastStretch(media,segStart,end),skipped ? 1. : 0.);
        if (isStar && h.id==starId) {
            hitT=h.t;
            return vec4(trans*lastStretch(media,segStart,h.t),skipped ? 1. : 0.);
        }
        Object m=objects[h.id];
        if (hasPane && m.finish.w==-6.) {
            float ci=saturate(abs(dot(r.d,unit(cross(m.x.xyz,m.y.xyz)))));
            trans*=sqrt(panePlate(h.id,m,ci));
        } else if (hasPane && m.finish.w==-4.) {
            float ci=-dot(r.d,m.z.xyz);
            if (ci>0.) {
                trans*=panePlate(h.id,m,ci);
                if (m.lamp.x>0.) trans*=paneClean(m,r.o+h.t*r.d,ci,0.);
            }
        } else if (hasGlass && m.finish.w==0. && (uint(m.offset.w)&512u)!=0u && isDielectric(m,objPrio(h.id)) && m.lamp.w>0.) {
            if (m.media.w>0.) {
                if (++transHits>8u) return vec4(0);
                trans*=thinShadowSlab(h.id,m);
            } else {
                uvec3 ix=corners(h.id,h.tri);
                Vertex a=vertices[ix.x],b=vertices[ix.y],c=vertices[ix.z];
                mat3 tr=mat3(m.x.xyz,m.y.xyz,m.z.xyz);
                vec3 g=unit(cross(tr*(b.a.xyz-a.a.xyz),tr*(c.a.xyz-a.a.xyz)));
                bool front=dot(normalAt(m,a,b,c,h.uv,g),r.d)<=0.;
                uint hitPrio=objPrio(h.id);
                uint cur=mediumTop(media);
                bool falseB=mediumFalseBoundary(media,h.id,hitPrio,front);
                float eta=falseB ? 1. : mediumEta(media,h.id,hitPrio,m.medium.w,front,0.);
                if (abs(eta-1.)>=1.e-4) {
                    if (++transHits>8u) return vec4(0);
                    float f0=sq((eta-1.)/(eta+1.));
                    float omc=1.-saturate(abs(dot(r.d,g)));
                    trans*=1.-min(f0+(1.-f0)*sq(sq(omc))*omc,.92);
                }
                float seg=max(0.,h.t-segStart);
                if (seg>0.) {
                    if (cur!=none) {
                        vec3 sa=objects[cur].medium.xyz;
                        if (peak(sa)>0.) trans*=exp(-sa*seg);
                    } else if (!front && peak(m.medium.xyz)>0.) {
                        trans*=exp(-m.medium.xyz*seg);
                    }
                }
                if (front) mediumPush(media,h.id);
                else {
                    mediumRemove(media,h.id);
                    if (!falseB) {
                        trans*=m.lamp.w;
                        if (peak(m.medium.xyz)<=0.) trans*=m.base.xyz;
                    }
                }
                segStart=h.t;
                if (peak(trans)<=0.) return vec4(0);
            }
        } else if (automatic && m.medium.w>1. && m.optic.z==0.) {
            if (m.finish.w==0. && m.media.w>0.) {
                if (m.lamp.w<=0.) return vec4(0);
                trans*=thinShadowSlab(h.id,m);
            } else {
                uvec3 ix=corners(h.id,h.tri);
                Vertex a=vertices[ix.x],b=vertices[ix.y],c=vertices[ix.z];
                mat3 tr=mat3(m.x.xyz,m.y.xyz,m.z.xyz);
                vec3 g=unit(cross(tr*(b.a.xyz-a.a.xyz),tr*(c.a.xyz-a.a.xyz)));
                float f0=sq((m.medium.w-1.)/(m.medium.w+1.));
                trans*=1.-f0;
                if (!(dot(normalAt(m,a,b,c,h.uv,g),r.d)<=0.)) {
                    trans*=peak(m.medium.xyz)>0. ? exp(-m.medium.xyz*max(0.,h.t-start)) : m.base.xyz;
                }
            }
        } else return vec4(0);
        start=h.t+max(1./524288.,h.t/262144.);
        if (start>=end) return isStar ? vec4(0) : vec4(trans*lastStretch(media,segStart,end),skipped ? 1. : 0.);
    }
    return vec4(0);
}
vec4 visibilitySkipped(Ray r,float dist,uint skip) {
    float hitT;
    return visibilityFrom(r,0.,dist,skip,none,hitT);
}
