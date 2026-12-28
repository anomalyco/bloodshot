// Hermetic C23 unit tests for the portable stamp shader lowerer and planner
// (src/linux/stamp/{strbuf,prepare,lower,plan}.h). Included by stamps_harness.c.
#pragma once
#include <assert.h>
#include <stdint.h>
#include <string.h>
#include "src/linux/stamp/plan.h"

static void expect_prepare_ok(const char *in, const char *want) {
    BsBuf out = {0};
    BsErr err = {0};
    assert(bs_stamp_prepare(in, strlen(in), &out, &err));
    assert(strcmp(bs_buf_cstr(&out), want) == 0);
    bs_buf_free(&out);
}

static void expect_prepare_err(const char *in, const char *want_err) {
    BsBuf out = {0};
    BsErr err = {0};
    assert(!bs_stamp_prepare(in, strlen(in), &out, &err));
    assert(strcmp(err.msg, want_err) == 0);
    bs_buf_free(&out);
}

static void expect_lower_ok(const char *in, const char *on, const char *ot,
                            const char *sn, const char *st, const char *want) {
    BsBuf out = {0};
    BsErr err = {0};
    assert(bs_stamp_lower(in, strlen(in), on, ot, sn, st, &out, &err));
    assert(strcmp(bs_buf_cstr(&out), want) == 0);
    bs_buf_free(&out);
}

static void expect_lower_err(const char *in, const char *want_err) {
    BsBuf out = {0};
    BsErr err = {0};
    assert(!bs_stamp_lower(in, strlen(in), NULL, NULL, NULL, NULL, &out, &err));
    assert(strcmp(err.msg, want_err) == 0);
    bs_buf_free(&out);
}

static void run_stamp_lower_tests(void) {
    #define PRE "#include <metal_stdlib>\nusing namespace metal;\nstruct BmCustomUni { uint w; };\n"

    // Comments (including UTF-8), feature switches, typedefs, and bounded loops.
    expect_prepare_ok(
        "// utf8 \xe2\x80\x94 ok\n/* multi\nline */" PRE
        "#define BM_N 4\n"
        "#ifdef BM_N\n"
        "typedef texture2d<float, access::sample> Tex;\n"
        "Tex t;\n"
        "for (int i = 0; i < BM_N; i++) {}\n"
        "#else\n"
        "int dead;\n"
        "#endif\n",
        "\n\ntexture2d<float, access::sample> t;\n"
        "for(int i = 0, abiTrip0=0;abiTrip0<65536 && ( i < 4); i++,++abiTrip0) {}");

    // Nested inactive #ifdef must not activate #define or #else.
    expect_prepare_ok(
        PRE "#ifdef BM_NO\n#define BM_IN 1\n#ifdef BM_IN\nint a;\n#else\nint b;\n#endif\n"
        "#else\n#ifndef BM_IN\nint c;\n#endif\n#endif\n",
        "\nint c;");

    // Numeric #define literals: unsigned ints, decimal floats, scientific notation.
    expect_prepare_ok(
        PRE
        "#define BM_RIVER_IOR 1.333f\n"
        "#ifndef BM_RIVER_IOR\n"
        "#define BM_RIVER_IOR 9.9f\n"
        "#endif\n"
        "#define BM_U 16u\n"
        "#define BM_UU 32U\n"
        "#define BM_DOT .5F\n"
        "#define BM_TRAIL 2.\n"
        "#define BM_SCI 1.25e-4f\n"
        "#define BM_SCIP 3E+2\n"
        "float a = BM_RIVER_IOR + BM_DOT + BM_TRAIL + BM_SCI + BM_SCIP;\n"
        "uint b = BM_U + BM_UU;\n",
        "\nfloat a = 1.333f + .5F + 2. + 1.25e-4f + 3E+2;\n"
        "uint b = 16u + 32U;");

    // Rejections in prepare().
    expect_prepare_err(PRE "#define BM_EXPR 1.0f + 2.0f\n", "unsupported preprocessor directive");
    expect_prepare_err(PRE "#define BM_PAREN (1.0f)\n", "unsupported preprocessor directive");
    expect_prepare_err(PRE "#define BM_NEG -1.0f\n", "unsupported preprocessor directive");
    expect_prepare_err(PRE "#define BM_DOT .\n", "unsupported preprocessor directive");
    expect_prepare_err(PRE "#define BM_DOTF .f\n", "unsupported preprocessor directive");
    expect_prepare_err(PRE "#define BM_INTF 1f\n", "unsupported preprocessor directive");
    expect_prepare_err(PRE "#define BM_FLTU 1.0u\n", "unsupported preprocessor directive");
    expect_prepare_err(PRE "#define BM_EXP 1e\n", "unsupported preprocessor directive");
    expect_prepare_err(PRE "#define BM_EXPS 1e+\n", "unsupported preprocessor directive");
    expect_prepare_err(PRE "#define BM_DUP 1.2.3\n", "unsupported preprocessor directive");
    expect_prepare_err(PRE "#define BM_BIG 12345678901\n", "unsupported preprocessor directive");
    expect_prepare_err(PRE "#define BM_ID foo\n", "unsupported preprocessor directive");
    expect_prepare_err("int x;", "expected BmCustomUni preamble");
    expect_prepare_err(PRE "int abiFoo = 0;", "unsupported stamp declaration, resource or loop");
    expect_prepare_err(PRE "while (1) {}", "unsupported stamp declaration, resource or loop");
    expect_prepare_err(PRE "float x = \"a\";", "unsupported stamp declaration, resource or loop");
    expect_prepare_err(PRE "int RWx = 0;", "unsupported stamp declaration, resource or loop");
    expect_prepare_err(PRE "int FooBuffer = 0;", "unsupported stamp declaration, resource or loop");
    expect_prepare_err(PRE "#define BAD 1\n", "unsupported preprocessor directive");
    expect_prepare_err(PRE "#ifdef BM_X\n", "unbalanced stamp conditions");
    expect_prepare_err(PRE "typedef float* P;\n", "unsupported type alias");
    expect_prepare_err(PRE "for (int i = 0; i < 70000; i++) {}", "loop exceeds stamp budget");
    expect_prepare_err(PRE "for (int i = 0; i > 0; i++) {}", "expected a monotone loop bound and ++ or --");
    expect_prepare_err(PRE "for (float i = 0; i < 4; i++) {}", "loops require integer induction variables");

    // Word-boundary exemptions that must remain allowed.
    expect_prepare_ok(PRE "int RW = 0; int SV_ = 1; int Interlocked = 2; int BufferX = 3;",
                      "\nint RW = 0; int SV_ = 1; int Interlocked = 2; int BufferX = 3;");

    // Lowering: samplers, methods, as_type, level, return struct, atomics, types, literals.
    expect_lower_ok(
        "constexpr sampler s(coord::pixel, filter::nearest, mip_filter::linear, address::repeat);",
        NULL, NULL, NULL, NULL, "static const uint s=31u;");
    expect_lower_ok(
        "t.get_width() + t.get_height(2) + v.get_depth() + a.get_array_size() + "
        "t.get_num_mip_levels() + t.sample(s, uv, metal::level(0)) + as_type<float4>(x)",
        NULL, NULL, NULL, NULL,
        "abiSize(t,0).x + abiSize(t,2).y + abiDepth(v,0) + abiLayers(a) + "
        "abiLevels(t) + abiSample(t,s, uv, (0)) + asfloat(x)");
    expect_lower_ok(
        "return Hit{t.read(p), 1.0h, 1.h, 2H, 1.H};",
        NULL, NULL, NULL, NULL,
        "{Hit abiValue={abiRead(t,p), 1.0f, 1.f, 2f, 1.H};return abiValue;}");
    expect_lower_ok(
        "0x0p0f 0x1p0 0x1p-23f 0x1p-24f 0x1p-32f",
        NULL, NULL, NULL, NULL,
        "0.0f 1.0f 1.1920928955078125e-07f 5.960464477539063e-08f 2.3283064365386963e-10f");
    expect_lower_ok(
        "device const float *d = 0u; img[i] = snap[uint(d[uint(d[i])])] + img[i]; "
        "float y = obj.d[i]; if (img[i] == 0) {}",
        "img", "uchar4", "snap", "uchar4",
        "uint d = 0u; abiPixels[i]=abiPack(abiRGBA(abiSource[snap+uint(uint(abiAt(d+uint(uint(abiAt(d+uint(i)))))))]) + abiRGBA(abiPixels[uint(i)])); "
        "float y = obj.d[i]; if (abiRGBA(abiPixels[uint(i)]) == 0) {}");
    expect_lower_ok(
        "half4 out = mix(a, b, fract(select(0, 1, c)));",
        NULL, NULL, NULL, NULL,
        "float4 user_out = lerp(a, b, frac(abiChoose(0, 1, c)));");
    expect_lower_err("int x [[unused]];", "unsupported stamp attribute or namespace");
    expect_lower_err("float x = metal::sin(1.0);", "unsupported stamp attribute or namespace");
    expect_lower_err("constexpr sampler s(filter::bicubic);", "unsupported sampler filter::bicubic");

    // Plan: 3D volume (view + _density + _light) and field model+view.
    {
        const char *vol =
            PRE
            "constexpr sampler vs(coord::normalized, filter::linear, address::clamp_to_zero);\n"
            "kernel void cloud_density(texture3d<half, access::write> d [[texture(0)]], "
            "constant BmCustomUni &u [[buffer(1)]], uint3 gid [[thread_position_in_grid]]) "
            "{ d.write(half4(1), gid); }\n"
            "kernel void cloud_light(texture3d<half, access::read> d [[texture(0)]], "
            "texture3d<half, access::write> l [[texture(1)]], "
            "constant BmCustomUni &u [[buffer(1)]], uint3 gid [[thread_position_in_grid]]) "
            "{ l.write(d.read(gid), gid); }\n"
            "kernel void cloud(device half4 *img [[buffer(0)]], constant BmCustomUni &u [[buffer(1)]], "
            "texture3d<half, access::sample> d [[texture(0)]], "
            "texture3d<half, access::sample> l [[texture(1)]], "
            "uint2 gid [[thread_position_in_grid]]) "
            "{ img[0] = d.sample(vs, float3(0), level(0)); }\n";
        BsStampPlan plan = {0};
        BsErr err = {0};
        assert(bs_stamp_plan(vol, strlen(vol), "cloud", "// abi", 6,
                             false, false, false, false, false, &plan, &err));
        assert(plan.len == 3);
        assert(strcmp(plan.items[0].name, "cloud") == 0 && plan.items[0].header[0] == 8 && plan.items[0].header[1] == 1);
        assert(strcmp(plan.items[1].name, "cloud_density") == 0 && plan.items[1].header[0] == 9);
        assert(strcmp(plan.items[2].name, "cloud_light") == 0 && plan.items[2].header[0] == 10);
        assert(strstr(plan.items[1].hlsl, "[numthreads(8,4,4)]") != NULL);
        assert(strstr(plan.items[0].hlsl, "[numthreads(8,8,1)]") != NULL);
        bs_stamp_plan_free(&plan);
    }
    {
        static const char fld[] =
            PRE
            "kernel void field_seed(texture2d<half, access::write> t [[texture(0)]], "
            "device const float *in [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) "
            "{ t.write(half4(in[0]), gid); }\n"
            "kernel void field_scatter(device atomic_uint *sum [[buffer(5)]], "
            "constant BmCustomUni &u [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) "
            "{ atomic_fetch_add_explicit(sum + gid.x, 1u, memory_order_relaxed); }\n"
            "\0"
            "kernel void view(device uchar4 *img [[buffer(0)]], const device uint *sum [[buffer(5)]], "
            "uint2 gid [[thread_position_in_grid]]) { img[0] = uchar4(sum[0]); }\n";
        BsStampPlan plan = {0};
        BsErr err = {0};
        assert(bs_stamp_plan(fld, sizeof fld - 1, "view", "// abi", 6,
                             false, false, false, false, false, &plan, &err));
        assert(plan.len == 3);
        assert(strcmp(plan.items[0].name, "view") == 0);
        assert(strcmp(plan.items[1].name, "field_seed") == 0);
        assert(strcmp(plan.items[2].name, "field_scatter") == 0);
        assert(strstr(plan.items[2].hlsl, "abiAdd(sum + gid.x, 1u)") != NULL);
        bs_stamp_plan_free(&plan);

        // Cached recording keeps only view and scatter.
        assert(bs_stamp_plan(fld, sizeof fld - 1, "view", "// abi", 6,
                             false, false, false, false, true, &plan, &err));
        assert(plan.len == 2);
        assert(strcmp(plan.items[0].name, "view") == 0);
        assert(strcmp(plan.items[1].name, "field_scatter") == 0);
        bs_stamp_plan_free(&plan);
    }

    // SPIR-V binding reflection, including truncated OpDecorate bounds safety.
    {
        uint32_t ok_spv[] = {0x07230203u, 0x10000u, 0, 10, 0,
                             (4u << 16) | 71u, 1, 33, 0,
                             (4u << 16) | 71u, 2, 33, 1};
        uint32_t mask = 0;
        BsErr err = {0};
        assert(bs_stamp_bindings((const uint8_t *)ok_spv, sizeof ok_spv, &mask, &err));
        assert(mask == 3u);

        uint32_t trunc_spv[] = {0x07230203u, 0x10000u, 0, 10, 0,
                                (3u << 16) | 71u, 1, 33};
        err = (BsErr){0};
        assert(!bs_stamp_bindings((const uint8_t *)trunc_spv, sizeof trunc_spv, &mask, &err));
        assert(strcmp(err.msg, "invalid instruction") == 0);

        uint32_t bad_b[] = {0x07230203u, 0x10000u, 0, 10, 0,
                            (4u << 16) | 71u, 1, 33, 12};
        err = (BsErr){0};
        assert(!bs_stamp_bindings((const uint8_t *)bad_b, sizeof bad_b, &mask, &err));
        assert(strcmp(err.msg, "unexpected storage binding") == 0);
    }

    // Helper `device (uchar4|half4) &` parameters lower to `abiPixels` indices
    // and kernel call sites pass `uint(idx)` instead of an unpacked rvalue.
    {
        const char *src = PRE
            "inline void write_px(device uchar4 &dst, float3 c) {\n"
            "    float4 d = float4(dst.bgra) / 255.0f;\n"
            "    dst = uchar4(float4(c + d.rgb, 1.0f));\n"
            "}\n"
            "kernel void k(device uchar4 *img [[buffer(0)]], constant BmCustomUni &u [[buffer(1)]], "
            "uint2 gid [[thread_position_in_grid]]) {\n"
            "    uint idx = gid.x;\n"
            "    write_px(img[idx], float3(1.0f));\n"
            "}\n";
        BsStampPlan plan = {0};
        BsErr err = {0};
        assert(bs_stamp_plan(src, strlen(src), "k", "", 0, false, false, false, false, false, &plan, &err));
        assert(plan.len == 1);
        const char *hlsl = plan.items[0].hlsl;
        assert(strstr(hlsl, "inline void write_px(uint dst, float3 c)") != NULL);
        assert(strstr(hlsl, "abiRGBA(abiPixels[dst]).bgra") != NULL);
        assert(strstr(hlsl, "abiPixels[dst]=abiPack(uint4(") != NULL);
        assert(strstr(hlsl, "write_px(uint(idx), float3(1.0f));") != NULL);
        bs_stamp_plan_free(&plan);

        // Reject passing a non-destination argument to a device pixel reference.
        const char *bad = PRE
            "inline void write_px(device uchar4 &dst) { dst = uchar4(0); }\n"
            "kernel void k(device uchar4 *img [[buffer(0)]], constant BmCustomUni &u [[buffer(1)]], "
            "uint2 gid [[thread_position_in_grid]]) { uchar4 v = uchar4(0); write_px(v); }\n";
        err = (BsErr){0};
        assert(!bs_stamp_plan(bad, strlen(bad), "k", "", 0, false, false, false, false, false, &plan, &err));
        assert(strcmp(err.msg, "device pixel reference requires destination subscript") == 0);
    }

    #undef PRE
}
