// Clean-room SAOH binary light-tree traversal (Conty Estevez & Kulla, HPG 2018).
// Mirrors src/gpu/light_tree.h; bound via MapBank.lightTree (id 4270).
constant uint kLightTreeTwoSided = 1u << 0;
constant uint kLightTreeOmni = 1u << 1;

struct LightTreeHeader {
    uint magic, nodeCount, finiteCount, distantCount;
    uint lightCount, orderOffset, distantOffset, maxDepth;
    float pDistantCond, pFiniteJoint;
    float pad[6];
};
static_assert(sizeof(LightTreeHeader) == 64, "LightTreeHeader ABI");

struct LightTreeNode {
    float4 bminFlux;   // xyz = bmin, w = flux
    float4 bmaxCosO;   // xyz = bmax, w = cos(theta_o)
    float4 axisCosE;   // xyz = unit axis, w = cos(theta_e)
    uint4 meta;        // x = child_or_light, y = first, z = count, w = flags
};
static_assert(sizeof(LightTreeNode) == 64, "LightTreeNode ABI");

struct LightTreeDistant {
    uint lightIdx;
    float cdf;
};
static_assert(sizeof(LightTreeDistant) == 8, "LightTreeDistant ABI");

inline bool use_light_tree(device const MapBank &bank) {
    return has_light_tree && bank.lightTree != nullptr;
}

// Receiver normal for light-tree importance. Returns (0,0,0) when the closure
// can accept light from behind m.frame.n (fibers, translucent sheets, or a
// clearcoat with a distinct normal) so no contributing emitter is ever culled.
inline float3 light_tree_normal(Lobes m) {
    if (is_fiber(m) || m.through > 0.f) return float3(0.f);
    if (m.coat > 0.f && dot(m.coatFrame.n, m.frame.n) < 0.9999f) return float3(0.f);
    return m.frame.n;
}

inline float light_pdf_with_pmf(device const Object &lamp, float3 point, float3 dir,
                                float dist2, float p_sel) {
    if (studio_backface(lamp, -dir)) return 0.f;
    float projected = abs(dot(dir, lamp.z.xyz)) * lamp.nx.w;
    float density = 1.f;
    if (soft_panel(lamp)) {
        float3 d = point - lamp.origin.xyz;
        density = panel_density(lamp, float2(dot(d, lamp.nx.xyz), dot(d, lamp.ny.xyz)));
    }
    return density * p_sel * dist2 / max(1e-8f, projected);
}

inline float lt_cos_sub(float sa, float ca, float sb, float cb) {
    return ca >= cb ? 1.f : clamp(ca * cb + sa * sb, -1.f, 1.f);
}

inline float lt_sin_sub(float sa, float ca, float sb, float cb) {
    return ca >= cb ? 0.f : clamp(sa * cb - ca * sb, 0.f, 1.f);
}

inline float light_tree_importance(device const LightTreeNode &nd, float3 p, float3 n) {
    float4 bf = nd.bminFlux;
    if (!(bf.w > 0.f)) return 0.f;
    float4 bo = nd.bmaxCosO;
    float4 ae = nd.axisCosE;
    uint flags = nd.meta.w;
    float3 bmin = bf.xyz, bmax = bo.xyz;
    float3 pc = 0.5f * (bmin + bmax);
    float3 halfExt = 0.5f * (bmax - bmin);
    float r2 = dot(halfExt, halfExt);
    float3 toC = pc - p;
    float d2c = dot(toC, toC);
    float3 dBox = p - clamp(p, bmin, bmax);
    float d2box = dot(dBox, dBox);
    bool hasN = dot(n, n) > 0.25f;
    bool omni = (flags & kLightTreeOmni) != 0u;
    bool two = (flags & kLightTreeTwoSided) != 0u;
    float scaleEps = 1e-5f * max(1.f, sqrt(d2c) + sqrt(r2));

    float maxNd = 0.f;
    if (hasN) {
        maxNd = dot(n, toC) + dot(abs(n), halfExt);
        if (maxNd <= -scaleEps) return 0.f;
    }
    float cosO = bo.w, cosE = ae.w;
    float sinO = sqrt(max(0.f, 1.f - cosO * cosO));
    if (!omni && !two && cosO > 0.f && cosE >= 0.f) {
        float sinE = sqrt(max(0.f, 1.f - cosE * cosE));
        float cosOE = cosO * cosE - sinO * sinE;
        if (cosOE >= 0.f) {
            float maxAd = -dot(ae.xyz, toC) + dot(abs(ae.xyz), halfExt);
            float req = max(0.f, cosOE - 2e-4f) * sqrt(d2box);
            if (maxAd <= req - scaleEps) return 0.f;
        }
    }
    float emitF = 1.f, recvF = 1.f;
    if (d2c > r2 * 1.0002f && d2c > 1e-20f) {
        float invDc = rsqrt(d2c);
        float3 wi = toC * invDc;
        float sinU = min(1.f, sqrt(r2) * invDc);
        float cosU = sqrt(max(0.f, 1.f - sinU * sinU));
        if (!omni) {
            float cosT = -dot(ae.xyz, wi);
            if (two) cosT = abs(cosT);
            cosT = clamp(cosT, -1.f, 1.f);
            float sinT = sqrt(max(0.f, 1.f - cosT * cosT));
            float cosT1 = lt_cos_sub(sinT, cosT, sinO, cosO);
            float sinT1 = lt_sin_sub(sinT, cosT, sinO, cosO);
            float cosTp = lt_cos_sub(sinT1, cosT1, sinU, cosU);
            if (cosTp <= cosE - 2e-4f) return 0.f;
            emitF = cosE >= 0.f ? max(cosTp, 1e-4f) : max(cosTp, 0.25f);
        }
        if (hasN) {
            float cosI = clamp(dot(n, wi), -1.f, 1.f);
            float sinI = sqrt(max(0.f, 1.f - cosI * cosI));
            float cosIp = lt_cos_sub(sinI, cosI, sinU, cosU);
            if (cosIp <= -2e-4f) return 0.f;
            recvF = max(cosIp, 1e-4f);
        }
    } else {
        if (hasN && d2box > 1e-12f) {
            float c = maxNd * rsqrt(max(d2box, maxNd * maxNd));
            recvF = clamp(c, 1e-4f, 1.f);
        }
        if (!omni && !two && cosO > 0.9999f && cosE >= 0.f && d2box > 1e-12f) {
            float ad = -dot(ae.xyz, toC) + dot(abs(ae.xyz), halfExt);
            float c = ad * rsqrt(max(d2box, ad * ad));
            emitF = clamp(c, 1e-4f, 1.f);
        }
    }
    float d2eff = max(d2c, max(0.25f * r2, 1e-4f));
    float imp = (bf.w * emitF * recvF) / d2eff;
    // Bit-level check stays intact under MTLMathModeFast.
    uint bits = as_type<uint>(imp);
    if (bits >= 0x80000000u || bits == 0u || bits > 0x7f800000u) return 0.f;
    return bits == 0x7f800000u ? 1e30f : min(imp, 1e30f);
}

inline float light_tree_branch_prob(device const LightTreeNode &left,
                                    device const LightTreeNode &right,
                                    float3 p, float3 n) {
    float wl = light_tree_importance(left, p, n);
    float wr = light_tree_importance(right, p, n);
    if (wl <= 0.f && wr <= 0.f) {
        wl = left.bminFlux.w;
        wr = right.bminFlux.w;
        if (wl <= 0.f && wr <= 0.f) return 0.5f;
    }
    if (wr <= 0.f) return 1.f;
    if (wl <= 0.f) return 0.f;
    float pl = (wl >= wr) ? (1.f / (1.f + wr / wl)) : ((wl / wr) / (1.f + wl / wr));
    return clamp(pl, 1e-6f, 1.f - 1e-6f);
}

// Stackless O(log N) single-sample descent. `u` is conditional on not choosing
// the environment dome; `outPmf` is the joint selection PMF (including 1 - env.w).
inline bool light_tree_sample(device const MapBank &bank, device const Object *objects,
                              float3 p, float3 n, float u,
                              thread uint &outIdx, thread float &outPmf) {
    device const uint *raw = bank.lightTree;
    device const LightTreeHeader *hdr = reinterpret_cast<device const LightTreeHeader *>(raw);
    u = clamp(u, 0.f, 1.f - 0x1p-24f);
    if (hdr->distantCount > 0u && u < hdr->pDistantCond) {
        float ud = min(u / hdr->pDistantCond, 1.f - 0x1p-24f);
        device const LightTreeDistant *dist =
            reinterpret_cast<device const LightTreeDistant *>(raw + hdr->distantOffset);
        uint lo = 0u, hi = hdr->distantCount - 1u;
        while (lo < hi) {
            uint mid = (lo + hi) >> 1;
            if (ud >= dist[mid].cdf) lo = mid + 1u;
            else hi = mid;
        }
        outIdx = dist[lo].lightIdx;
        outPmf = objects[outIdx].ny.w;
        return outPmf > 0.f;
    }
    if (hdr->pDistantCond > 0.f) {
        float pf = 1.f - hdr->pDistantCond;
        if (pf <= 0.f) return false;
        u = min((u - hdr->pDistantCond) / pf, 1.f - 0x1p-24f);
    }
    device const LightTreeNode *nodes =
        reinterpret_cast<device const LightTreeNode *>(raw + 16u);
    uint idx = 0u;
    float pmf = 1.f;
    uint guard = hdr->maxDepth + 2u;
    [[unroll(1)]] for (uint step = 0u; step < guard; ++step) {
        uint4 meta = nodes[idx].meta;
        if (meta.z <= 1u) {
            outIdx = meta.x;
            outPmf = hdr->pFiniteJoint * pmf;
            return outPmf > 0.f;
        }
        uint li = idx + 1u, ri = meta.x;
        float pl = light_tree_branch_prob(nodes[li], nodes[ri], p, n);
        if (pl >= 1.f) {
            idx = li;
        } else if (pl <= 0.f) {
            idx = ri;
        } else if (u < pl) {
            u = min(u / pl, 1.f - 0x1p-24f);
            pmf *= pl;
            idx = li;
        } else {
            float pr = 1.f - pl;
            u = min((u - pl) / pr, 1.f - 0x1p-24f);
            pmf *= pr;
            idx = ri;
        }
    }
    return false;
}

// Exact joint selection PMF for a finite emitter hit by a BSDF ray from (p, n).
inline float light_tree_pmf(device const MapBank &bank, float3 p, float3 n, uint lightIdx) {
    device const uint *raw = bank.lightTree;
    device const LightTreeHeader *hdr = reinterpret_cast<device const LightTreeHeader *>(raw);
    if (lightIdx >= hdr->lightCount) return 0.f;
    uint rank = raw[hdr->orderOffset + lightIdx];
    if (rank >= hdr->finiteCount) return 0.f;
    device const LightTreeNode *nodes =
        reinterpret_cast<device const LightTreeNode *>(raw + 16u);
    uint idx = 0u;
    float pmf = 1.f;
    uint guard = hdr->maxDepth + 2u;
    [[unroll(1)]] for (uint step = 0u; step < guard; ++step) {
        uint4 meta = nodes[idx].meta;
        if (meta.z <= 1u) return hdr->pFiniteJoint * pmf;
        uint li = idx + 1u, ri = meta.x;
        float pl = light_tree_branch_prob(nodes[li], nodes[ri], p, n);
        uint4 lmeta = nodes[li].meta;
        if (rank < lmeta.y + lmeta.z) {
            pmf *= pl;
            idx = li;
        } else {
            pmf *= (1.f - pl);
            idx = ri;
        }
        if (pmf <= 0.f) return 0.f;
    }
    return 0.f;
}

// Same evaluation as distant_disk(), iterating only over the compact distant
// emitter list so ray misses stay O(distant) instead of O(all lights).
inline float3 distant_disk_tree(device const MapBank &bank, device const Object *objects,
                                float3 dir, float pdf, uint explicitSun, bool skipCaustic = false,
                                thread LightGroups *lg = nullptr, float3 lgScale = float3(0)) {
    device const uint *raw = bank.lightTree;
    device const LightTreeHeader *hdr = reinterpret_cast<device const LightTreeHeader *>(raw);
    uint n = hdr->distantCount;
    if (n == 0u) return float3(0.f);
    device const LightTreeDistant *dist =
        reinterpret_cast<device const LightTreeDistant *>(raw + hdr->distantOffset);
    float3 sky = 0.f;
    for (uint k = 0u; k < n; ++k) {
        uint j = dist[k].lightIdx;
        if (pdf > 0 && j + 1 == explicitSun) continue;
        device const Object &sun = objects[j];
        if (sun.finish.w != 6) continue;
        if (skipCaustic && sun.lamp.z > 0.f) continue;
        float c = sun.cone.x;
        if (c >= 1 || dot(dir, -sun.z.xyz) < c) continue;
        float oneMinusC = 1 - c;
        float omega = (2 * pi) * oneMinusC;
        float balance = pdf > 0 ? mis(pdf, sun.ny.w / omega) : 1.f;
        float3 part = sun.emit.rgb * (balance / (pi * oneMinusC * (1 + c)));
        sky += part;
        lg_add(lg, object_light_group(sun), lgScale * part);
    }
    return sky;
}
