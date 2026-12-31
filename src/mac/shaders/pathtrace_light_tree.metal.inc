// Clean-room SAOH binary light-tree traversal (Conty Estevez & Kulla, HPG 2018).
// Mirrors src/gpu/light_tree.h; bound via MapBank.lightTree (id 4318).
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
    if (has_maps && m.coat > 0.f && dot(m.coatFrame.n, m.frame.n) < 0.9999f) return float3(0.f);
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

inline float light_tree_importance(device const LightTreeNode &nd, float3 p, float3 n, bool hasN) {
    float4 bf = nd.bminFlux;
    if (!(bf.w > 0.f)) return 0.f;
    float4 bo = nd.bmaxCosO;
    float3 bmin = bf.xyz, bmax = bo.xyz;
    float3 pc = 0.5f * (bmin + bmax);
    float3 halfExt = 0.5f * (bmax - bmin);
    float3 toC = pc - p;
    float d2c = dot(toC, toC);
    float r2 = dot(halfExt, halfExt);
    float maxNd = 0.f;
    if (hasN) {
        // Use the exact extreme corner to avoid float32 midpoint rounding at large offsets.
        float3 farC = select(bmin, bmax, n >= 0.f);
        maxNd = dot(n, farC - p);
        // Conservative sqrt-free horizon test: (sqrt(d2c) + sqrt(r2))^2 <= 2*(d2c + r2).
        if (maxNd < -1e-5f && maxNd * maxNd > 2e-10f * (d2c + r2)) {
            float slack = 1e-6f * (1.f + dot(abs(n), abs(farC) + abs(p)));
            if (maxNd < -slack) return 0.f;
        }
    }
    float4 ae = nd.axisCosE;
    uint flags = nd.meta.w;
    bool omni = (flags & kLightTreeOmni) != 0u;
    bool two = (!has_one_sided_lights && !has_spot_lights && !has_point_lights) ||
               (flags & kLightTreeTwoSided) != 0u;
    float cosO = bo.w;
    float cosE = (has_spot_lights || has_point_lights) ? ae.w : 0.f;
    float maxAd = 0.f, sinO2 = 0.f;
    if (!omni) {
        float ad = -dot(ae.xyz, toC);
        float aExt = dot(abs(ae.xyz), halfExt);
        maxAd = (two ? abs(ad) : ad) + aExt;
        sinO2 = max(0.f, 1.f - cosO * cosO);
        if (!two && cosO > 0.f && cosE >= 0.f) {
            // Pad by 2e-3 rad to cover float32 dot==1.0 cone collapse in bs_lt_cone_union
            // (sqrt(2 * FLT_EPSILON) ~= 4.88e-4 rad) and rounding.
            bool checkBack = true;
            if ((has_spot_lights || has_point_lights) && cosE > 0.f &&
                cosO * cosO + cosE * cosE > 1.f) {
                float cosOE = cosO * cosE - sqrt(sinO2 * max(0.f, 1.f - cosE * cosE));
                float req = cosOE - 2e-3f;
                if (req > 0.f) {
                    checkBack = false;
                    float3 dBox = p - clamp(p, bmin, bmax);
                    float d2box = dot(dBox, dBox);
                    float eps = 1e-5f * (1.f + abs(toC.x) + abs(toC.y) + abs(toC.z) +
                                         halfExt.x + halfExt.y + halfExt.z) +
                                1e-6f * dot(abs(ae.xyz), abs(toC) + halfExt + 2.f * abs(p));
                    float lhs = maxAd + eps;
                    if (lhs <= 0.f || lhs * lhs <= (req * req) * d2box) return 0.f;
                }
            }
            if (checkBack && maxAd < -1e-5f) {
                // For cosE >= 0, cos(theta_o + theta_e) >= -sin(theta_o).
                // By AM-GM, 1.02*sinO^2 + 2.1e-4 >= (sinO + 2e-3)^2 for all sinO in [0, 1]
                // (0.02*(s - 0.1)^2 + 6e-6 > 0).
                float3 far = abs(toC) + halfExt;
                float d2max = dot(far, far);
                float bound2 = cosO >= 1.f ? 4e-6f : (1.02f * sinO2 + 2.1e-4f);
                if (maxAd * maxAd > bound2 * d2max) {
                    float slack = 1e-6f * (1.f + dot(abs(ae.xyz), abs(toC) + halfExt + 2.f * abs(p)));
                    float adj = maxAd + slack;
                    if (adj < 0.f && adj * adj > bound2 * d2max) return 0.f;
                }
            }
        }
    }
    float d2eff = max(d2c, max(0.25f * r2, 1e-4f));
    float invD = rsqrt(d2eff);
    float emitF = 1.f, recvF = 1.f;
    float invAng = invD;
    bool haveAng = d2c >= 1e-4f;
    if (d2c <= 9.f * r2) {
        float3 dBox = max(abs(toC) - halfExt, float3(0.f));
        float d2box = dot(dBox, dBox);
        haveAng = d2box > 1e-12f;
        if (haveAng) invAng = as_type<float>(0x5f3759dfu - (as_type<uint>(d2box) >> 1));
    }
    if (haveAng) {
        if (hasN) recvF = clamp(maxNd * invAng, 1e-4f, 1.f);
        if (!omni && cosO > 0.f && (d2c > r2 * 1.0002f || (!two && cosO > 0.9999f && cosE >= 0.f))) {
            // Fast ~3.5% minimax sqrt estimate for the positive weight only (never used to cull).
            float sinO = sinO2 > 1e-12f
                ? as_type<float>((as_type<uint>(sinO2) >> 1) + 0x1fbb4f2eu)
                : 0.f;
            float cosT = maxAd * (maxAd > 0.f ? invAng : invD);
            float floorE = ((has_spot_lights || has_point_lights) && cosE < 0.f) ? 0.25f : 1e-4f;
            emitF = clamp(cosT * cosO + sinO, floorE, 1.f);
        }
    }
    float imp = (bf.w * emitF * recvF) * (invD * invD);
    // Bit-level check stays intact under MTLMathModeFast.
    uint bits = as_type<uint>(imp);
    if (bits > 0x7f800000u) return 0.f;
    return bits == 0x7f800000u ? 1e30f : clamp(imp, 1e-30f, 1e30f);
}

inline float light_tree_branch_prob(device const LightTreeNode &left,
                                    device const LightTreeNode &right,
                                    float3 p, float3 n, bool hasN) {
    float wl = light_tree_importance(left, p, n, hasN);
    float wr = light_tree_importance(right, p, n, hasN);
    if (wl <= 0.f && wr <= 0.f) {
        wl = left.bminFlux.w;
        wr = right.bminFlux.w;
        if (wl <= 0.f && wr <= 0.f) return 0.5f;
    }
    if (wr <= 0.f) return 1.f;
    if (wl <= 0.f) return 0.f;
    // Positive weights and node fluxes stay in [1e-30, 1e30], so wl + wr cannot overflow.
    return clamp(wl / (wl + wr), 1e-6f, 1.f - 1e-6f);
}

// Stackless O(log N) single-sample descent. `u` is conditional on not choosing
// the environment dome; `outPmf` is the joint selection PMF (including 1 - env.w).
inline bool light_tree_sample(device const MapBank &bank, device const Object *objects,
                              float3 p, float3 n, float u,
                              thread uint &outIdx, thread float &outPmf) {
    device const uint *raw = bank.lightTree;
    device const LightTreeHeader *hdr = reinterpret_cast<device const LightTreeHeader *>(raw);
    u = clamp(u, 0.f, 1.f - 0x1p-24f);
    if ((has_stars || has_dir_lights) && hdr->distantCount > 0u && u < hdr->pDistantCond) {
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
    if ((has_stars || has_dir_lights) && hdr->pDistantCond > 0.f) {
        float pf = 1.f - hdr->pDistantCond;
        if (pf <= 0.f) return false;
        u = min((u - hdr->pDistantCond) / pf, 1.f - 0x1p-24f);
    }
    device const LightTreeNode *nodes =
        reinterpret_cast<device const LightTreeNode *>(raw + 16u);
    uint idx = 0u;
    float pmf = 1.f;
    bool hasN = dot(n, n) > 0.25f;
    uint guard = hdr->maxDepth + 2u;
    [[unroll(1)]] for (uint step = 0u; step < guard; ++step) {
        uint4 meta = nodes[idx].meta;
        if (meta.z <= 1u) {
            outIdx = meta.x;
            outPmf = hdr->pFiniteJoint * pmf;
            return outPmf > 0.f;
        }
        uint li = idx + 1u, ri = meta.x;
        float pl = light_tree_branch_prob(nodes[li], nodes[ri], p, n, hasN);
        bool goLeft = (pl >= 1.f) || (pl > 0.f && u < pl);
        float prob = goLeft ? pl : (1.f - pl);
        float num = goLeft ? u : (u - pl);
        if (prob < 1.f) {
            u = min(num / prob, 1.f - 0x1p-24f);
            pmf *= prob;
        }
        idx = goLeft ? li : ri;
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
    bool hasN = dot(n, n) > 0.25f;
    uint guard = hdr->maxDepth + 2u;
    [[unroll(1)]] for (uint step = 0u; step < guard; ++step) {
        uint4 meta = nodes[idx].meta;
        if (meta.z <= 1u) return hdr->pFiniteJoint * pmf;
        uint li = idx + 1u, ri = meta.x;
        float pl = light_tree_branch_prob(nodes[li], nodes[ri], p, n, hasN);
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

// Evaluate local importance directly for small sets without a tree. The
// host supplies the same cap to the PSO key and the runtime fallback.

inline bool is_distant_light(device const Object &lamp) {
    return (has_stars && lamp.finish.w == 4.f) || (has_dir_lights && lamp.finish.w == 6.f);
}

// Strictly conservative local importance weight for a finite emitter at (p, n).
// Returns 0 only when the emitter is disabled or cannot contribute to (p, n).
inline float small_light_weight(device const Object &lamp, float3 p, float3 n, bool cachedPanel = false) {
    if (!(lamp.ny.w > 0.f)) return 0.f;
    float kind = lamp.finish.w;
    bool isPanel = (!has_point_lights || kind != 8.f) && (!has_spot_lights || kind != 5.f);
    if (isPanel) {
        float3 lx = lamp.x.xyz, ly = lamp.y.xyz;
        float r, r2, flux;
        if (cachedPanel) {
            float2 rf = as_type<float2>(lamp.label.zw);
            r = rf.x; flux = rf.y; r2 = r * r;
        } else {
            float3 e = max(lamp.emit.rgb, float3(0.f));
            float energy = 0.5f * (lum(e) + peak(e));
            if (!(energy > 0.f)) return 0.f;
            float3 dp = lx + ly, dm = lx - ly;
            r2 = 0.25f * max(dot(dp, dp), dot(dm, dm));
            r = sqrt(r2);
            flux = lamp.nx.w * energy * ((kind == 3.f || kind == 7.f) ? 0.25f : 1.f);
        }
        if (!(flux > 0.f)) return 0.f;
        float3 toC = lamp.origin.xyz - p;
        float d2c = dot(toC, toC);
        bool hasN = dot(n, n) > 0.25f;
        float nTop = 0.f;
        if (hasN) {
            nTop = dot(n, toC) + 0.5f * (abs(dot(n, lx)) + abs(dot(n, ly)));
            if (nTop <= -1e-5f) { float m = -nTop * 1e5f - r; if (m >= 0.f && m * m >= d2c) return 0.f; }
        }
        float3 z = lamp.z.xyz;
        float z2 = dot(z, z);
        bool validZ = z2 > 1e-24f && (as_type<uint>(z2) & 0x7fffffffu) < 0x7f800000u;
        if (validZ && abs(z2 - 1.f) > 1e-6f) z *= rsqrt(z2);
        bool oneSided = has_one_sided_lights && validZ && kind == 2.f && lamp.cone.x > 0.f;
        float zDot = -dot(z, toC);
        if (oneSided) {
            float zTop = zDot + 0.5f * (abs(dot(z, lx)) + abs(dot(z, ly)));
            if (zTop <= -1e-5f) { float m = -zTop * 1e5f - r; if (m >= 0.f && m * m >= d2c) return 0.f; }
        }
        float emitF = 1.f, recvF = 1.f;
        float d2eff = max(d2c, max(0.25f * r2, 1e-4f));
        float imp;
        if (d2c > r2 * 1.0002f && d2c > 1e-20f) {
            float invDc = rsqrt(d2c);
            if (validZ) emitF = clamp(((oneSided ? zDot : abs(zDot)) + r) * invDc, 1e-4f, 1.f);
            if (hasN) recvF = clamp(nTop * invDc, 1e-4f, 1.f);
            imp = d2c >= 1e-4f ? (flux * emitF * recvF) * (invDc * invDc) : (flux * emitF * recvF) / d2eff;
        } else {
            imp = flux / d2eff;
        }
        uint bits = as_type<uint>(imp);
        if (bits >= 0x80000000u || bits == 0u || bits > 0x7f800000u) return 0.f;
        return bits == 0x7f800000u ? 1e28f : clamp(imp, 1e-28f, 1e28f);
    }
    float3 e = max(lamp.emit.rgb, float3(0.f));
    float energy = 0.5f * (lum(e) + peak(e));
    if (!(energy > 0.f)) return 0.f;

    float3 toC = lamp.origin.xyz - p;
    float d2c = dot(toC, toC);
    bool hasN = dot(n, n) > 0.25f;
    float3 z = lamp.z.xyz;
    float z2 = dot(z, z);
    bool validZ = z2 > 1e-24f && (as_type<uint>(z2) & 0x7fffffffu) < 0x7f800000u;
    if (validZ) z *= rsqrt(z2);

    float r = 0.f, r2 = 0.f, flux = 0.f, d2eff = 1.f;
    bool omni = true, two = false, hasCone = false;
    float cosE = -1.f, cosOuter = -1.f, cosIn = 1.f;
    if (has_point_lights && kind == 8.f) {
        r = max(0.f, lamp.lamp.z);
        r2 = r * r;
        flux = energy;
        d2eff = max(d2c + max(0.f, lamp.cone.z), max(0.25f * r2, 1e-4f));
        float scaleEps = 1e-5f * max(1.f, sqrt(d2c) + r);
        if (hasN && dot(n, toC) + r <= -scaleEps) return 0.f;
        hasCone = validZ && lamp.cone.y >= 0.f;
        omni = !hasCone;
        if (hasCone) {
            cosOuter = lamp.cone.y;
            cosE = cosOuter;
            cosIn = lamp.cone.x;
            if (-dot(z, toC) + r <= -scaleEps) return 0.f;
        }
    } else {
        float3 lx = lamp.x.xyz, ly = lamp.y.xyz;
        float3 dp = lx + ly, dm = lx - ly;
        r2 = 0.25f * max(dot(dp, dp), dot(dm, dm));
        r = sqrt(r2);
        flux = lamp.nx.w * energy * ((kind == 3.f || kind == 7.f) ? 0.25f : 1.f);
        d2eff = max(d2c, max(0.25f * r2, 1e-4f));
        float scaleEps = 1e-5f * max(1.f, sqrt(d2c) + r);
        if (hasN) {
            float extN = 0.5f * (abs(dot(n, lx)) + abs(dot(n, ly)));
            if (dot(n, toC) + extN <= -scaleEps) return 0.f;
        }
        bool isSpot = has_spot_lights && validZ && kind == 5.f;
        bool oneSided = validZ && kind == 2.f && lamp.cone.x > 0.f;
        omni = !validZ;
        two = validZ && !isSpot && !oneSided;
        hasCone = isSpot;
        cosE = isSpot ? lamp.cone.y : 0.f;
        if (isSpot) {
            cosOuter = lamp.cone.y;
            cosIn = lamp.cone.x;
            if ((lamp.cone.z > 0.f || lamp.cone.w > 0.f) && cosE > 0.f) {
                float tanR = sqrt(max(0.f, 1.f - cosE * cosE)) / cosE;
                float dx = lamp.cone.z > 0.f ? min(lamp.cone.z, tanR) : tanR;
                float dy = lamp.cone.w > 0.f ? min(lamp.cone.w, tanR) : tanR;
                float corner2 = dx * dx + dy * dy;
                float rect = (4.f / pi) * atan((dx * dy) * rsqrt(1.f + corner2));
                float boundOmega = 2.f * (1.f - cosE);
                if (corner2 < tanR * tanR) {
                    float invS = rsqrt(1.f + corner2);
                    cosE = max(cosE, invS);
                    boundOmega = 2.f * corner2 / ((1.f / invS) * (1.f + 1.f / invS));
                }
                if (boundOmega > 0.f) flux *= sqrt(max(1e-4f, min(1.f, rect / boundOmega)));
            }
        }
        if ((isSpot || oneSided) && cosE >= 0.f) {
            float extZ = 0.5f * (abs(dot(z, lx)) + abs(dot(z, ly)));
            if (-dot(z, toC) + extZ <= -scaleEps) return 0.f;
        }
    }

    float emitF = 1.f, recvF = 1.f;
    if (d2c > r2 * 1.0002f && d2c > 1e-20f) {
        float invDc = rsqrt(d2c);
        float3 wi = toC * invDc;
        float sinU = min(1.f, r * invDc);
        float cosU = sqrt(max(0.f, 1.f - sinU * sinU));
        if (!omni) {
            float cosT = -dot(z, wi);
            if (two) cosT = abs(cosT);
            cosT = clamp(cosT, -1.f, 1.f);
            float sinT = sqrt(max(0.f, 1.f - cosT * cosT));
            float cosTp = lt_cos_sub(sinT, cosT, sinU, cosU);
            if (cosTp <= cosE - 2e-4f) return 0.f;
            if (hasCone) {
                float beam = cosIn > cosOuter ? smoothstep(cosOuter, cosIn, cosTp + 2e-4f) : 1.f;
                emitF = (kind == 8.f ? 1.f : max(cosTp, 1e-4f)) * max(beam, 1e-4f);
            } else {
                emitF = max(cosTp, 1e-4f);
            }
        }
        if (hasN) {
            float cosI = clamp(dot(n, wi), -1.f, 1.f);
            float sinI = sqrt(max(0.f, 1.f - cosI * cosI));
            float cosIp = lt_cos_sub(sinI, cosI, sinU, cosU);
            if (cosIp <= -2e-4f) return 0.f;
            recvF = max(cosIp, 1e-4f);
        }
    }
    float imp = (flux * emitF * recvF) / d2eff;
    // Bit-level check stays intact under MTLMathModeFast; 1e28 leaves headroom for 16-way sum.
    uint bits = as_type<uint>(imp);
    if (bits >= 0x80000000u || bits == 0u || bits > 0x7f800000u) return 0.f;
    return bits == 0x7f800000u ? 1e28f : clamp(imp, 1e-28f, 1e28f);
}

// Keeps distant emitters (stars, directional disks) at their exact stored joint
// PMF `ny.w` so distant_disk() and star BSDF-hit MIS stay unchanged, while
// redistributing the finite-emitter mass by small_light_weight().
inline bool small_light_sample(device const Object *objects, uint count,
                               float3 p, float3 n, float u,
                               thread uint &outIdx, thread float &outPmf) {
    if (!has_multi_small_lights && !has_stars && !has_dir_lights) {
        float p0 = objects[0].ny.w, p1 = objects[1].ny.w;
        float finMass = (p0 > 0.f ? p0 : 0.f) + (p1 > 0.f ? p1 : 0.f);
        if (!(finMass > 0.f)) return false;
        float w0 = p0 > 0.f ? small_light_weight(objects[0], p, n, true) : 0.f;
        float w1 = p1 > 0.f ? small_light_weight(objects[1], p, n, true) : 0.f;
        if (!(w0 > 0.f) && !(w1 > 0.f)) return false;
        if (!(w1 > 0.f)) { outIdx = 0u; outPmf = finMass; return true; }
        if (!(w0 > 0.f)) { outIdx = 1u; outPmf = finMass; return true; }
        float wSumRaw = w0 + w1;
        float floorW = 1e-6f * wSumRaw;
        float wSum = wSumRaw + 2.f * floorW;
        float uf = clamp(u, 0.f, 1.f - 0x1p-24f);
        bool pick0 = uf * wSum < w0 + floorW;
        outIdx = pick0 ? 0u : 1u;
        outPmf = finMass * (((pick0 ? w0 : w1) + floorW) / wSum);
        return outPmf > 0.f;
    }
    const bool cached = count <= kPanelLoopMax;
    float distMass = 0.f, finMass = 0.f, wSumRaw = 0.f;
    uint active = 0u, lastActive = 0u;
    float2 pair = 0.f;
    [[unroll(1)]] for (uint k = 0u; k < count; ++k) {
        float pmf = objects[k].ny.w;
        if (!(pmf > 0.f)) continue;
        if (is_distant_light(objects[k])) { distMass += pmf; continue; }
        finMass += pmf;
        float w = small_light_weight(objects[k], p, n, cached);
        if (count == 2u) pair[k] = w;
        if (w > 0.f) { wSumRaw += w; ++active; lastActive = k; }
    }
    float allMass = distMass + finMass;
    if (!(allMass > 0.f)) return false;
    u = clamp(u, 0.f, 1.f - 0x1p-24f);
    float pDistCond = distMass > 0.f ? (distMass / allMass) : 0.f;
    if ((has_stars || has_dir_lights) && distMass > 0.f && u < pDistCond) {
        float target = (u / pDistCond) * distMass, run = 0.f;
        uint chosen = 0u;
        [[unroll(1)]] for (uint k = 0u; k < count; ++k) {
            float pmf = objects[k].ny.w;
            if (!(pmf > 0.f) || !is_distant_light(objects[k])) continue;
            chosen = k;
            run += pmf;
            if (target < run) break;
        }
        outIdx = chosen;
        outPmf = objects[chosen].ny.w;
        return outPmf > 0.f;
    }
    if (active == 0u || !(wSumRaw > 0.f) || !(finMass > 0.f)) return false;
    if (active == 1u) { outIdx = lastActive; outPmf = finMass; return true; }
    float pf = 1.f - pDistCond;
    if (!(pf > 0.f)) return false;
    float uf = pDistCond > 0.f ? min((u - pDistCond) / pf, 1.f - 0x1p-24f) : u;
    // Additive floor on strictly active lights matches light_tree_branch_prob's
    // 1e-6 support clamp without a per-thread weight array or a third pass.
    float floorW = 1e-6f * wSumRaw;
    float wSum = wSumRaw + float(active) * floorW;
    float target = uf * wSum, run = 0.f, chosenW = 0.f;
    if (!has_multi_small_lights || count == 2u) {
        // Both lights are active. Reuse their evaluated weights in CDF order.
        outIdx = target < pair.x + floorW ? 0u : 1u;
        outPmf = finMass * ((pair[outIdx] + floorW) / wSum);
        return outPmf > 0.f;
    }
    uint chosen = lastActive;
    [[unroll(1)]] for (uint k = 0u; k < count; ++k) {
        if (!(objects[k].ny.w > 0.f) || is_distant_light(objects[k])) continue;
        float w = small_light_weight(objects[k], p, n, cached);
        if (!(w > 0.f)) continue;
        float we = w + floorW;
        chosen = k; chosenW = we;
        run += we;
        if (target < run) break;
    }
    outIdx = chosen;
    outPmf = finMass * (chosenW / wSum);
    return outPmf > 0.f;
}

inline float small_light_pmf(device const Object *objects, uint count,
                             float3 p, float3 n, uint lightIdx) {
    if (lightIdx >= count) return 0.f;
    if (!has_multi_small_lights && !has_stars && !has_dir_lights) {
        float p0 = objects[0].ny.w, p1 = objects[1].ny.w;
        float finMass = (p0 > 0.f ? p0 : 0.f) + (p1 > 0.f ? p1 : 0.f);
        if (!(finMass > 0.f)) return 0.f;
        float w0 = p0 > 0.f ? small_light_weight(objects[0], p, n, true) : 0.f;
        float w1 = p1 > 0.f ? small_light_weight(objects[1], p, n, true) : 0.f;
        float wTarget = lightIdx == 0u ? w0 : w1;
        if (!(wTarget > 0.f)) return 0.f;
        if (!(w0 > 0.f) || !(w1 > 0.f)) return finMass;
        float wSumRaw = w0 + w1;
        float floorW = 1e-6f * wSumRaw;
        return finMass * ((wTarget + floorW) / (wSumRaw + 2.f * floorW));
    }
    const bool cached = count <= kPanelLoopMax;
    float finMass = 0.f, wSumRaw = 0.f, wTarget = 0.f;
    uint active = 0u;
    [[unroll(1)]] for (uint k = 0u; k < count; ++k) {
        float pmf = objects[k].ny.w;
        if (!(pmf > 0.f) || is_distant_light(objects[k])) continue;
        finMass += pmf;
        float w = small_light_weight(objects[k], p, n, cached);
        if (w > 0.f) {
            wSumRaw += w;
            ++active;
            if (k == lightIdx) wTarget = w;
        }
    }
    if (!(wTarget > 0.f) || active == 0u || !(wSumRaw > 0.f) || !(finMass > 0.f)) return 0.f;
    if (active == 1u) return finMass;
    float floorW = 1e-6f * wSumRaw;
    return finMass * ((wTarget + floorW) / (wSumRaw + float(active) * floorW));
}

inline float finite_light_pmf(device const MapBank &bank, device const Object *objects,
                              uint count, float3 p, float3 n, uint lightIdx) {
    if (use_light_tree(bank)) return light_tree_pmf(bank, p, n, lightIdx);
    if (has_small_light_pick && count > 1u && count <= kSmallLightPickMax)
        return small_light_pmf(objects, count, p, n, lightIdx);
    return objects[lightIdx].ny.w;
}

// Same evaluation as distant_disk(), iterating only over the compact distant
// emitter list so ray misses stay O(distant) instead of O(all lights).
inline float3 distant_disk_tree(device const MapBank &bank, device const Object *objects,
                                float3 dir, float pdf, uint explicitSun, bool skipCaustic = false,
                                thread LightGroups *lg = nullptr, float3 lgScale = float3(0)) {
    if (!has_dir_lights) return float3(0.f);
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
