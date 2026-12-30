struct AdaptGrid { uint2 start; uint2 origin; uint2 full; };

kernel void adapt_step(texture2d<half, access::write> dst [[texture(0)]],
                       texture2d<half, access::write> geometry [[texture(1)]],
                       texture2d<half, access::write> albedo [[texture(2)]],
                       texture2d<half, access::write> glossy [[texture(4)]],
                       texture2d<half, access::write> front [[texture(5)]],
                       texture2d<uint, access::write> labels [[texture(10)]],
                       texture2d<float, access::write> hitDistance [[texture(15)]],
                       constant AdaptGrid &tg [[buffer(8)]],
                       device atomic_uint *queue [[buffer(16)]],
                       device uint2 *pending [[buffer(17)]],
                       device const AdaptState *adaptState [[buffer(25)]],
                       device const float *adaptErr [[buffer(26)]],
                       device const uint *adaptTag [[buffer(27)]],
                       constant AdaptParams &ap [[buffer(28)]],
                       device uchar *adaptAlive [[buffer(29)]],
                       uint2 grid [[thread_position_in_grid]],
                       uint simdLane [[thread_index_in_simdgroup]]) {
    bool inBounds = grid.x < ap.tileW && grid.y < ap.tileH;
    uint idx = grid.y * ap.tileW + grid.x;
    bool alive = inBounds && adaptAlive[idx] != 0u;
    bool stayAlive = false;
    if (alive) {
        uint t = adaptTag[idx];
        bool isMixed = (t & 2u) != 0u;
        uint myObj = t >> 2u;
        float ownErr2 = adaptErr[idx];
        float sumE = ownErr2 * 2.f, sumW = 2.f, maxE = ownErr2;
        if (!isMixed) {
            for (int dy = -1; dy <= 1; ++dy) {
                int ny = int(grid.y) + dy;
                if (ny < 0 || ny >= int(ap.tileH)) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int nx = int(grid.x) + dx;
                    if (nx < 0 || nx >= int(ap.tileW)) continue;
                    uint nidx = uint(ny) * ap.tileW + uint(nx);
                    uint nt = adaptTag[nidx];
                    if ((nt & 2u) != 0u || (nt >> 2u) != myObj) continue;
                    float ne = adaptErr[nidx];
                    float w = (dx == 0 || dy == 0) ? 1.5f : 1.f;
                    sumE += ne * w;
                    sumW += w;
                    maxE = max(maxE, ne);
                }
            }
        }
        float smoothErr2 = sumE / sumW;
        float tol2 = ap.adaptiveError * ap.adaptiveError;
        stayAlive = (isMixed && ap.waveEnd < 32u) || (smoothErr2 > tol2) || (ownErr2 > 2.f * tol2) || (maxE > 4.f * tol2);
    }
    uint mask = uint(simd_vote::vote_t(simd_ballot(stayAlive)));
    if (mask != 0u) {
        uint cnt = popcount(mask);
        uint base = simd_is_first() ? atomic_fetch_add_explicit(queue + ap.outQ * 4u + 3u, cnt, memory_order_relaxed) : 0u;
        base = simd_broadcast_first(base);
        if (stayAlive) {
            uint slot = base + popcount(mask & ((1u << simdLane) - 1u));
            pending[ap.outOff + slot] = grid;
        }
        if (simd_is_first())
            atomic_fetch_max_explicit(queue + ap.outQ * 4u, (base + cnt + 15u) >> 4u, memory_order_relaxed);
    }
    if (!alive || stayAlive) return;
    adaptAlive[idx] = 0u;
    AdaptState st = adaptState[idx];
    float4 a = st.a, b = st.b, normal = st.normal, base = st.base;
    bool needFilter = (ap.outFlags & 1u) != 0u;
    bool needGlint = (ap.outFlags & 2u) != 0u;
    bool needAov = (ap.outFlags & 4u) != 0u;
    bool needGeo = (ap.outFlags & 8u) != 0u;
    bool doWinsor = (ap.outFlags & 16u) != 0u;
    uint count = ap.waveEnd;
    if (doWinsor && count >= 4u) {
        float worst = st.glintW.w, second = st.bGloss.w, third = st.rDiff.w;
        float knee = max(ap.fireflyLimit, third * 4.f);
        if (worst > knee) {
            float factor = knee * (2.f - knee / worst) / worst;
            clamp_moment(a, st.bDiff.xyz, factor);
            clamp_moment(b, st.bGloss.xyz, factor);
        }
        if (second > knee) {
            float factor = knee * (2.f - knee / second) / second;
            clamp_moment(a, st.rDiff.xyz, factor);
            clamp_moment(b, st.rGloss.xyz, factor);
        }
    }
    uint paneImages = st.meta.y & 0xffffu;
    bool mixed = (st.meta.y & 0x10000u) != 0u;
    uint first = st.meta.x;
    float guidesN = float(max(1u, count - paneImages));
    normal /= guidesN;
    base /= guidesN;
    bool mirrorSky = paneImages > 0u && !mixed && first == ~0u;
    if (mirrorSky) {
        base = float4(1, 1, 1, -.5f);
        float z = (paneImages == count && st.rGloss.w > 0.f && st.rGloss.w < 60000.f) ? st.rGloss.w : 60000.f;
        normal = float4(0, 0, 0, z);
    }
    float3 tint = clamp(base.rgb, .015f, 65000.f);
    float expv = ap.exposure;
    float4 scale = float4(float3(expv), expv * expv);
    uint2 p = (tg.start - tg.origin) + grid;
    if (needFilter) {
        if (needGlint) front.write(half4(clamp_plate(float4(st.glintW.xyz * (expv / float(count)), 0))), p);
        dst.write(half4(average(a * scale, float(count), tint)), p);
        glossy.write(half4(average(b * scale, float(count), float3(1))), p);
    } else {
        dst.write(half4(average((a + b) * scale, float(count), float3(1))), p);
    }
    if (needAov) {
        uint2 id = first == ~0u ? uint2(~0u) : st.meta.zw;
        if (mirrorSky) id = uint2(0x7ffffffeu, 0u);
        if (mixed) {
            id.x |= 0x80000000u;
            id.y = first == ~0u ? 0xfffffffeu : ~0u;
        }
        labels.write(uint4(id, 0, 0), p);
    }
    if (needGeo) geometry.write(half4(float4(normal.xyz, clamp(normal.w, 0.f, 65000.f))), p);
    if (needAov) {
        float3 guideAlbedo = needFilter ? tint : clamp(base.rgb, .002f, 65000.f);
        albedo.write(half4(float4(guideAlbedo, clamp(base.w, -1.f, 65000.f))), p);
    }
    if (needFilter) hitDistance.write(float4(st.aux.w / max(st.bDiff.w, 1.f)), p);
}
