#ifndef SHADER_COMMON_H_INCLUDED
#define SHADER_COMMON_H_INCLUDED

#define SPEC_CONSTANT_R11G11B10_NORMAL  (1 << 0)
#define SPEC_CONSTANT_ALPHA_TEST        (1 << 1)
// NFSMW: constants arrive through a dynamic UBO (a constant bank on Maxwell) instead of being read
// through a 64-bit pointer. High bit so as not to clash with the UNLEASHED_RECOMP ones.
#define SPEC_CONSTANT_CONSTANTES_UBO    (1 << 8)
// The tfetch offset is scaled with 1/size taken from the shared constants instead of querying the
// texture for its size. A size query is another texture unit operation, and the library has 160 of
// them for 435 samples.
#define SPEC_CONSTANT_INV_TAMANO_TEX    (1 << 9)
// Cheap PCF. The shaders that sample the shadow map use a 3x3 pattern at half-texel offsets: nine
// samples per pixel. In p_000101 (the smoke and wheel spray, which are full-screen rectangles) there
// are eleven, and that single draw is 21 % of the scene. With this bit the eight outer offsets are
// set to zero: the nine samples become identical, DXC merges them into one and the shadow goes from
// 3x3 filtered to a single texel. Edge smoothness is lost.
#define SPEC_CONSTANT_PCF_BARATO        (1 << 15)
/*
 * The alpha test function, specialized (bits 16-18).
 *
 * g_AlphaFunction used to come from the shared constants, that is, at run time, so alphaTestValue
 * was a 7-case switch: ~8 branches in every pixel shader that does alpha testing. In p_000131 (the
 * distant world, 45 % of the scene's fragments) that was 12 branches for 1 sample and 14 operations.
 * And it was not needed at all: the app already knows the function when it creates the pipeline (it
 * comes from RB_COLORCONTROL, which is already in the key), so with three more bits the compiler
 * keeps the one comparison that applies and drops the other six. The output is bit-identical.
 */
/*
 * The radial blur of the final composition.
 *
 * p_000139 is the race VisualTreatment: one full-screen quad, exactly 1280x720, no overdraw, with
 * twelve samples. It takes 2.8-3.2 ms real, 72-80 % of all post-processing.
 *
 * Of those twelve, seven are offset DIFFUSEMAP taps (plus one HEIGHTMAP tap that only feeds the
 * factor): the radial speed blur. They are blended with `r5*factor + r3`, where r3 is the center tap,
 * so with factor 0 the output is exactly the center tap and the eight samples are dead: DXC and the
 * driver remove them when specializing.
 *
 * The edge blur when accelerating and with NOS is lost. The image is sharper.
 */
#define SPEC_CONSTANT_SIN_DESENFOQUE    (1 << 19)
/*
 * The world shadow map as the minimum of two textures (nfsmw_nativo_sombra_minimo).
 *
 * The game resolves the same 1600x1600 map twice: without cars (sampled by the car body) and with the
 * cars drawn on top (sampled by the world). With this option the renderer draws the cars onto a
 * render target cleared to 1.0, without copying the world underneath, and the shaders that sample the
 * map with cars take the minimum of the two textures: with the game's LESS/LEQUAL depth test,
 * min(world, cars) is exactly what drawing the cars on top produces. The second texture arrives in the
 * 3D index word of the same register (the shadow map is 2D: that word is unused). With the bit off the
 * code is that of tfetch2DSombra.
 */
#define SPEC_CONSTANT_SOMBRA_MINIMO     (1 << 23)
/*
 * The app knows the library has tfetch2DSombraMin because this constant appears in the SPIR-V of the
 * shaders that use it (OpConstant) and nowhere else. The specialization constant never reaches this
 * value (bits 24-30).
 */
#define NFSMW_MARCA_SOMBRA_MINIMO       0x5E3B1A84u
// MW12: render target i (bit 24 + i) is k_16_16 / k_16_16_16_16, signed fixed -32...32 on the Xenos:
// the host's snorm image holds the value / 32 (texture fetches of it scale back with exp_adjust 5).
#define SPEC_CONSTANT_FIXED16_RT0       (1 << 24)
#define SPEC_CONSTANT_ALPHA_FUNC_SHIFT  16
#define SPEC_CONSTANT_ALPHA_FUNC_MASK   (7 << 16)

#ifdef UNLEASHED_RECOMP
    #define SPEC_CONSTANT_BICUBIC_GI_FILTER (1 << 2)
    #define SPEC_CONSTANT_ALPHA_TO_COVERAGE (1 << 3)
    #define SPEC_CONSTANT_REVERSE_Z         (1 << 4)
#endif

#if !defined(__cplusplus) || defined(__INTELLISENSE__)

#define FLT_MIN asfloat(0xff7fffff)
#define FLT_MAX asfloat(0x7f7fffff)

#ifdef __spirv__

/*
 * MW12 contract (the renderer fills these; tools/shaders/mw12_hlsl.cpp writes the accessors).
 *
 * Every constant comes from one of three dynamic uniform buffers in set 4, which NVK keeps in the
 * GPU's constant banks: the vertex shader's 256 float4, the pixel shader's 256 float4 (Xenos
 * constants 256-511), and the shared block below, in uint4 units:
 *   v[0..31]   per fetch constant slot (0-15 pixel, 16-31 vertex): x 2D image index (1D textures are 2D
 *              images of height 1), y 3D image index, z cube image index, w sampler word (MW12_SAMPLER:
 *              heap index and the fetch constant's gamma / bias / exp_adjust)
 *   v[32..63]  per slot (float bits): xy 1/size of the guest texture, zw the scale from its normalized
 *              coordinates to the host image's (1 unless a resolved image is larger or smaller than the
 *              texture the game samples from it)
 *   v[64]      x booleans (vertex b0-15 in bits 0-15, pixel b0-15 in bits 16-31), y swapped texcoords,
 *              zw half pixel offset (float)
 *   v[65]      x alpha test threshold (float), y alpha test function, zw NDC scale (float)
 *   v[66]      xy NDC offset (float)
 *   v[67..70]  vertex input remap, 16 uints
 *   v[71..78]  the 32 loop constants as the GPU registers hold them (count, start, step bytes)
 *   v[79..82]  per vertex fetch instruction k (vertex shaders, 16 at most), from the instruction the GPU
 *              runs: bits 0-11 destination swizzle (3 bits per component: 0-3 source component, 4 = 0,
 *              5 = 1, 7 = keep the register's value), bits 12-13 packed format decoded here (0 none: the
 *              Vulkan attribute format did it, 1 10_11_11, 2 11_11_10, 3 2_10_10_10; the attribute is
 *              then R32 with the raw bits), bit 14 signed, bit 15 normalized, bits 16-21 the fetch's
 *              exp_adjust (signed: the data is scaled by 2^exp_adjust, as compressed positions use)
 *   v[83]      memory export window: x guest byte address of its start, y its size in bytes (set 5 holds
 *              that range of guest memory; the renderer copies it back after the draw)
 */
#define MW12_SHARED_UINT4_COUNT 84
struct Mw12FloatConstants { float4 v[256]; };
struct Mw12SharedConstants { uint4 v[MW12_SHARED_UINT4_COUNT]; };
[[vk::binding(0, 4)]] ConstantBuffer<Mw12FloatConstants> g_UboVertex;
[[vk::binding(1, 4)]] ConstantBuffer<Mw12FloatConstants> g_UboPixel;
[[vk::binding(2, 4)]] ConstantBuffer<Mw12SharedConstants> g_UboShared;

#define MW12_SLOT_TEXTURE_2D(S)    g_UboShared.v[S].x
#define MW12_SLOT_TEXTURE_3D(S)    g_UboShared.v[S].y
#define MW12_SLOT_TEXTURE_CUBE(S)  g_UboShared.v[S].z
// The sampler word keeps its conversion bits (16-31) only in the fetch slots g_SpecTexturePost names: in the
// others the word is cut to the sampler index with a constant mask once the pipeline is specialised, and NIR
// folds every conversion branch on it (mw12TexturePost) away. On the console NAK compiled each fetch's whole
// conversion code behind a runtime branch: a 30-operation shader came out at 811 instructions.
#define MW12_SLOT_SAMPLER(S)       (g_UboShared.v[S].w & (((g_SpecTexturePost >> (S)) & 1u) != 0u ? 0xFFFFFFFFu : 0xFFFFu))
#define MW12_SLOT_INV_SIZE(S)      asfloat(g_UboShared.v[32 + (S)])

#define g_Booleans                 g_UboShared.v[64].x
#define g_SwappedTexcoords         g_UboShared.v[64].y
#define g_HalfPixelOffset          asfloat(g_UboShared.v[64].zw)
#define g_AlphaThreshold           asfloat(g_UboShared.v[65].x)
// Alpha test function (RB_COLORCONTROL.alpha_func): 0 never, 1 <, 2 ==, 3 <=, 4 >, 5 !=, 6 >=, 7 always.
#define g_AlphaFunction            g_UboShared.v[65].y
// Position to host clip space: (1, 1) and (0, 0) for normal draws; with Xenos clipping disabled it
// converts from pixels to NDC.
#define g_NdcScale                 asfloat(g_UboShared.v[65].zw)
#define g_NdcOffset                asfloat(g_UboShared.v[66].xy)
// Where each component of the vertex input at that location comes from. 0xFFF = as is.
#define g_InputRemap(LOC)          g_UboShared.v[67 + (LOC) / 4][(LOC) % 4]

// Xenos loop constant: count in bits 0-7, start of aL in bits 8-15, signed step in bits 16-23.
int4 mw12LoopConstant(uint value)
{
    return int4(value & 0xFF, (value >> 8) & 0xFF, int(value << 8) >> 24, 0);
}
#define MW12_LOOP_CONSTANT(N)      mw12LoopConstant(g_UboShared.v[71 + (N) / 4][(N) % 4])

// A vertex fetch's decode word: fixed per vertex shader, so the renderer passes it as specialisation constant
// 2 + K and mw12Fetch's run-time decode (swizzle, packed formats, sign, normalisation, exp_adjust: ~150 branches
// and 3400 instructions in a vertex shader on the console) folds to the one format. 0xFFFFFFFF = not specialised:
// the word from the shared constants.
#define MW12_FETCH_CODE(K)         (g_SpecFetchCode##K != 0xFFFFFFFFu ? g_SpecFetchCode##K : g_UboShared.v[79 + (K) / 4][(K) % 4])

// Memory export (eA/eM registers): the elements land in a window of guest memory bound as set 5.
[[vk::binding(0, 5)]] RWByteAddressBuffer g_MemExport;

uint mw12Swap32(uint v, uint endian)
{
    if (endian == 1u)  // 8 in 16
        return ((v & 0x00FF00FFu) << 8) | ((v >> 8) & 0x00FF00FFu);
    if (endian == 2u || endian >= 4u)  // 8 in 32 (64/128: plus the word order, done by the caller)
        return (v << 24) | ((v & 0xFF00u) << 8) | ((v >> 8) & 0xFF00u) | (v >> 24);
    if (endian == 3u)  // 16 in 32
        return (v << 16) | (v >> 16);
    return v;
}

uint mw12PackNorm(float value, uint bits, bool isSigned, bool normalized)
{
    float maxValue = isSigned ? float((1u << (bits - 1u)) - 1u) : float((1u << bits) - 1u);
    float v;
    if (normalized)
        v = round((isSigned ? clamp(value, -1.0, 1.0) : saturate(value)) * maxValue);
    else
        v = clamp(round(value), isSigned ? -maxValue - 1.0 : 0.0, maxValue);
    return uint(int(v)) & ((1u << bits) - 1u);
}

// One element of a memory export stream (the SDK's spirv_translator_memexport.cpp describes eA: x the
// base in dwords, y the index, z the format, w the element count, all but x carrying 2^23).
void mw12MemExport(float4 address, uint element, float4 data)
{
    uint4 a = asuint(address);
    if ((a.x >> 30) != 1u || (a.y >> 23) != 0x96u || (a.z >> 23) != 0x96u || (a.w >> 23) != 0x96u)
        return;
    uint index = (a.y & 0x7FFFFFu) + element;
    if (index >= (a.w & 0x7FFFFFu))
        return;
    uint info = a.z & 0x7FFFFFu;
    uint format = (info >> 8) & 0x3Fu;
    uint endian = info & 7u;
    bool isSigned = (info & (1u << 16)) != 0u;
    bool normalized = (info & (1u << 17)) == 0u;
    if ((info & (1u << 19)) != 0u)
        data = data.zyxw;
    uint4 words = 0;
    uint wordCount = 1;
    switch (format)
    {
    case 6:  // 8_8_8_8
        words.x = mw12PackNorm(data.x, 8, isSigned, normalized) | (mw12PackNorm(data.y, 8, isSigned, normalized) << 8) |
                  (mw12PackNorm(data.z, 8, isSigned, normalized) << 16) | (mw12PackNorm(data.w, 8, isSigned, normalized) << 24);
        break;
    case 7:  // 2_10_10_10
        words.x = mw12PackNorm(data.x, 10, isSigned, normalized) | (mw12PackNorm(data.y, 10, isSigned, normalized) << 10) |
                  (mw12PackNorm(data.z, 10, isSigned, normalized) << 20) | (mw12PackNorm(data.w, 2, isSigned, normalized) << 30);
        break;
    case 25:  // 16_16
        words.x = mw12PackNorm(data.x, 16, isSigned, normalized) | (mw12PackNorm(data.y, 16, isSigned, normalized) << 16);
        break;
    case 26:  // 16_16_16_16
        words.x = mw12PackNorm(data.x, 16, isSigned, normalized) | (mw12PackNorm(data.y, 16, isSigned, normalized) << 16);
        words.y = mw12PackNorm(data.z, 16, isSigned, normalized) | (mw12PackNorm(data.w, 16, isSigned, normalized) << 16);
        wordCount = 2;
        break;
    case 31:  // 16_16_FLOAT
        words.x = f32tof16(data.x) | (f32tof16(data.y) << 16);
        break;
    case 32:  // 16_16_16_16_FLOAT
        words.x = f32tof16(data.x) | (f32tof16(data.y) << 16);
        words.y = f32tof16(data.z) | (f32tof16(data.w) << 16);
        wordCount = 2;
        break;
    case 36:  // 32_FLOAT
        words.x = asuint(data.x);
        break;
    case 37:  // 32_32_FLOAT
        words.xy = asuint(data.xy);
        wordCount = 2;
        break;
    case 38:  // 32_32_32_32_FLOAT
        words = asuint(data);
        wordCount = 4;
        break;
    default:
        return;
    }
    words = uint4(mw12Swap32(words.x, endian), mw12Swap32(words.y, endian), mw12Swap32(words.z, endian),
                  mw12Swap32(words.w, endian));
    if (endian == 4u && wordCount >= 2u)  // 8 in 64: also swap the dwords of each qword
        words = words.yxwz;
    else if (endian == 5u && wordCount == 4u)  // 8 in 128: reverse the four dwords
        words = words.wzyx;
    uint byteAddress = (a.x << 2) + index * wordCount * 4u;
    uint windowBase = g_UboShared.v[83].x;
    uint windowSize = g_UboShared.v[83].y;
    if (byteAddress < windowBase || byteAddress + wordCount * 4u > windowBase + windowSize)
        return;
    uint offset = byteAddress - windowBase;
    g_MemExport.Store(offset, words.x);
    if (wordCount >= 2u)
        g_MemExport.Store(offset + 4u, words.y);
    if (wordCount >= 4u)
    {
        g_MemExport.Store(offset + 8u, words.z);
        g_MemExport.Store(offset + 12u, words.w);
    }
}

float mw12UnpackComponent(uint bits, uint offset, uint width, bool isSigned, bool normalized)
{
    uint raw = (bits >> offset) & ((1u << width) - 1u);
    float value;
    if (isSigned)
    {
        int signedValue = int(raw << (32u - width)) >> (32u - width);
        value = float(signedValue);
        if (normalized)
            value = max(value / float((1u << (width - 1u)) - 1u), -1.0);
    }
    else
    {
        value = float(raw);
        if (normalized)
            value /= float((1u << width) - 1u);
    }
    return value;
}

// One Xenos vertex fetch: the fetched data (missing components 0, w 1, as the GPU fills them) placed
// into the destination register by the run-time swizzle.
float4 mw12Fetch(float4 previous, float4 data, uint code)
{
    uint kind = (code >> 12) & 3u;
    if (kind != 0u)
    {
        uint bits = asuint(data.x);
        bool isSigned = (code & (1u << 14)) != 0u;
        bool normalized = (code & (1u << 15)) != 0u;
        if (kind == 1u)
            data = float4(mw12UnpackComponent(bits, 0, 11, isSigned, normalized),
                          mw12UnpackComponent(bits, 11, 11, isSigned, normalized),
                          mw12UnpackComponent(bits, 22, 10, isSigned, normalized), 1.0);
        else if (kind == 2u)
            data = float4(mw12UnpackComponent(bits, 0, 10, isSigned, normalized),
                          mw12UnpackComponent(bits, 10, 11, isSigned, normalized),
                          mw12UnpackComponent(bits, 21, 11, isSigned, normalized), 1.0);
        else
            data = float4(mw12UnpackComponent(bits, 0, 10, isSigned, normalized),
                          mw12UnpackComponent(bits, 10, 10, isSigned, normalized),
                          mw12UnpackComponent(bits, 20, 10, isSigned, normalized),
                          mw12UnpackComponent(bits, 30, 2, isSigned, normalized));
    }
    int expAdjust = int(code << 10) >> 26;
    if (expAdjust != 0)
        data *= exp2(float(expAdjust));
    float4 result = previous;
    [unroll] for (uint i = 0; i < 4; i++)
    {
        uint select = (code >> (i * 3u)) & 7u;
        if (select <= 3u)
            result[i] = data[select];
        else if (select == 4u)
            result[i] = 0.0;
        else if (select == 5u)
            result[i] = 1.0;
    }
    return result;
}

[[vk::constant_id(0)]] const uint g_SpecConstants = 0;
// Fetch slots (bit per slot, 0-31) whose sampler word may carry conversions (MW12_SLOT_SAMPLER). All by default:
// a pipeline the renderer does not specialise keeps every conversion.
[[vk::constant_id(1)]] const uint g_SpecTexturePost = 0xFFFFFFFFu;
[[vk::constant_id(2)]] const uint g_SpecFetchCode0 = 0xFFFFFFFFu;
[[vk::constant_id(3)]] const uint g_SpecFetchCode1 = 0xFFFFFFFFu;
[[vk::constant_id(4)]] const uint g_SpecFetchCode2 = 0xFFFFFFFFu;
[[vk::constant_id(5)]] const uint g_SpecFetchCode3 = 0xFFFFFFFFu;
[[vk::constant_id(6)]] const uint g_SpecFetchCode4 = 0xFFFFFFFFu;
[[vk::constant_id(7)]] const uint g_SpecFetchCode5 = 0xFFFFFFFFu;
[[vk::constant_id(8)]] const uint g_SpecFetchCode6 = 0xFFFFFFFFu;
[[vk::constant_id(9)]] const uint g_SpecFetchCode7 = 0xFFFFFFFFu;
[[vk::constant_id(10)]] const uint g_SpecFetchCode8 = 0xFFFFFFFFu;
[[vk::constant_id(11)]] const uint g_SpecFetchCode9 = 0xFFFFFFFFu;
[[vk::constant_id(12)]] const uint g_SpecFetchCode10 = 0xFFFFFFFFu;
[[vk::constant_id(13)]] const uint g_SpecFetchCode11 = 0xFFFFFFFFu;
[[vk::constant_id(14)]] const uint g_SpecFetchCode12 = 0xFFFFFFFFu;
[[vk::constant_id(15)]] const uint g_SpecFetchCode13 = 0xFFFFFFFFu;
[[vk::constant_id(16)]] const uint g_SpecFetchCode14 = 0xFFFFFFFFu;
[[vk::constant_id(17)]] const uint g_SpecFetchCode15 = 0xFFFFFFFFu;

#define g_SpecConstants() g_SpecConstants

// Vertex shaders have no derivatives: every texture.Sample(s, uv) below samples level 0 there, as the
// Xenos vertex fetch does.
#ifdef MW12_VERTEX_SHADER
#define Sample(SAMPLER, COORD) SampleLevel(SAMPLER, COORD, 0)
#endif

#else

#define DEFINE_SHARED_CONSTANTS() \
    uint g_Booleans : packoffset(c16.x); \
    uint g_SwappedTexcoords : packoffset(c16.y); \
    float2 g_HalfPixelOffset : packoffset(c16.z); \
    float g_AlphaThreshold : packoffset(c17.x); \
    uint g_AlphaFunction : packoffset(c17.y); \
    float2 g_NdcScale : packoffset(c17.z); \
    float2 g_NdcOffset : packoffset(c18.x);

uint g_SpecConstants();

#define g_InputRemap(LOC) 0xFFF

#endif

Texture2D<float4> g_Texture2DDescriptorHeap[] : register(t0, space0);
Texture3D<float4> g_Texture3DDescriptorHeap[] : register(t0, space1);
TextureCube<float4> g_TextureCubeDescriptorHeap[] : register(t0, space2);
SamplerState g_SamplerDescriptorHeap[] : register(s0, space3);

// The sampler word of a fetch slot (MW12_SLOT_SAMPLER) also carries the fetch constant's data
// conversions: bits 0-15 the sampler heap index, 16-21 exp_adjust (signed), 22-25 PWL gamma to linear
// per result component, 26-29 biased (2x - 1) per result component.
#define MW12_SAMPLER(S) g_SamplerDescriptorHeap[(S) & 0xFFFFu]

// The Xenos piecewise linear gamma (the SDK's xenos::PWLGammaToLinear).
float mw12PwlGammaToLinear(float gamma)
{
    gamma = saturate(gamma);
    float scale, offset;
    if (gamma >= 96.0 / 255.0)
    {
        if (gamma >= 192.0 / 255.0)
        {
            scale = 8.0 / 1024.0;
            offset = -1024.0;
        }
        else
        {
            scale = 4.0 / 1024.0;
            offset = -256.0;
        }
    }
    else
    {
        if (gamma >= 64.0 / 255.0)
        {
            scale = 2.0 / 1024.0;
            offset = -64.0;
        }
        else
        {
            scale = 1.0 / 1024.0;
            offset = 0.0;
        }
    }
    float linearValue = gamma * ((255.0 * 1024.0) * scale) + offset;
    linearValue += trunc(linearValue * scale);
    return linearValue * (1.0 / 1023.0);
}

float4 mw12TexturePost(float4 value, uint samplerWord)
{
    // A mask, not a shift: NIR folds it to false when MW12_SLOT_SAMPLER masked the word.
    [branch] if ((samplerWord & 0xFFFF0000u) != 0u)
    {
        uint gamma = (samplerWord >> 22) & 15u;
        uint biased = (samplerWord >> 26) & 15u;
        [unroll] for (uint i = 0; i < 4; i++)
        {
            if ((gamma & (1u << i)) != 0u)
                value[i] = mw12PwlGammaToLinear(value[i]);
            if ((biased & (1u << i)) != 0u)
                value[i] = value[i] * 2.0 - 1.0;
        }
        int expAdjust = int(samplerWord << 10) >> 26;
        if (expAdjust != 0)
            value *= exp2(float(expAdjust));
    }
    return value;
}

uint2 getTexture2DDimensions(Texture2D<float4> texture)
{
    uint2 dimensions;
    texture.GetDimensions(dimensions.x, dimensions.y);
    return dimensions;
}

float4 tfetch2D(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float2 texCoord, float2 offset, float4 invSize)
{
    Texture2D<float4> texture = g_Texture2DDescriptorHeap[resourceDescriptorIndex];
    // With the bit set, the size comes from a constant and the texture does not have to be queried. It
    // is the same computation with the same number: the renderer writes 1/size of the host image. With a
    // ternary, DXC evaluates both branches and the size query stays: an if with [branch] is needed for
    // the dead branch to disappear when the pipeline is specialized.
    float2 desplazamiento;
    [branch] if (g_SpecConstants() & SPEC_CONSTANT_INV_TAMANO_TEX)
        desplazamiento = offset * invSize.xy;
    else
        desplazamiento = offset / getTexture2DDimensions(texture);
    return mw12TexturePost(texture.Sample(MW12_SAMPLER(samplerDescriptorIndex), (texCoord + desplazamiento) * invSize.zw),
                           samplerDescriptorIndex);
}

float2 getWeights2D(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float2 texCoord, float2 offset)
{
    Texture2D<float4> texture = g_Texture2DDescriptorHeap[resourceDescriptorIndex];
    return select(isnan(texCoord), 0.0, frac(texCoord * getTexture2DDimensions(texture) + offset - 0.5));
}

// MW12: the bilinear weights with the size from the shared constants when the pipeline allows it.
float2 getWeights2D(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float2 texCoord, float2 offset, float4 invSize)
{
    Texture2D<float4> texture = g_Texture2DDescriptorHeap[resourceDescriptorIndex];
    float2 size;
    [branch] if (g_SpecConstants() & SPEC_CONSTANT_INV_TAMANO_TEX)
        size = 1.0 / invSize.xy;
    else
        size = getTexture2DDimensions(texture);
    return select(isnan(texCoord), 0.0, frac(texCoord * size + offset - 0.5));
}

// MW12: 1D textures are 2D images of height 1.
float4 tfetch1D(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float texCoord)
{
    return mw12TexturePost(g_Texture2DDescriptorHeap[resourceDescriptorIndex].Sample(MW12_SAMPLER(samplerDescriptorIndex), float2(texCoord, 0.5)),
                           samplerDescriptorIndex);
}

float w0(float a)
{
    return (1.0f / 6.0f) * (a * (a * (-a + 3.0f) - 3.0f) + 1.0f);
}

float w1(float a)
{
    return (1.0f / 6.0f) * (a * a * (3.0f * a - 6.0f) + 4.0f);
}

float w2(float a)
{
    return (1.0f / 6.0f) * (a * (a * (-3.0f * a + 3.0f) + 3.0f) + 1.0f);
}

float w3(float a)
{
    return (1.0f / 6.0f) * (a * a * a);
}

float g0(float a)
{
    return w0(a) + w1(a);
}

float g1(float a)
{
    return w2(a) + w3(a);
}

float h0(float a)
{
    return -1.0f + w1(a) / (w0(a) + w1(a)) + 0.5f;
}

float h1(float a)
{
    return 1.0f + w3(a) / (w2(a) + w3(a)) + 0.5f;
}

// Shadow map sampling. The translator emits tfetch2D for everything; the library rewrite step
// changes the calls whose sampler is SHADOWMAP_SAMPLER to this function, since those are the only
// ones meant to be made cheaper. With the bit set, all the 3x3 samples land on the same texel and
// the compiler keeps only one.
float4 tfetch2DSombra(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float2 texCoord, float2 offset, float4 invSize)
{
    [branch] if (g_SpecConstants() & SPEC_CONSTANT_PCF_BARATO)
        return tfetch2D(resourceDescriptorIndex, samplerDescriptorIndex, texCoord, float2(0.0, 0.0), invSize);
    return tfetch2D(resourceDescriptorIndex, samplerDescriptorIndex, texCoord, offset, invSize);
}

// The shadow map with the minimum of its pair (nfsmw_nativo_sombra_minimo). The library step changes
// all shadow map calls to this function and passes it the 3D index of that same register, which is
// where the app puts the pair: the world map (or the texture itself, which gives the same texel, while
// the app is checking). Both are sampled the same way (same point sampler, same coordinates and
// offsets), so the minimum is per texel. The first comparison is the library marker: it is never
// true and the driver removes it when specializing.
float4 tfetch2DSombraMin(uint resourceDescriptorIndex, uint parejaDescriptorIndex, uint samplerDescriptorIndex, float2 texCoord, float2 offset, float4 invSize)
{
    [branch] if (g_SpecConstants() == NFSMW_MARCA_SOMBRA_MINIMO)
        return float4(0.0, 0.0, 0.0, 0.0);
    float4 valor = tfetch2DSombra(resourceDescriptorIndex, samplerDescriptorIndex, texCoord, offset, invSize);
    [branch] if (g_SpecConstants() & SPEC_CONSTANT_SOMBRA_MINIMO)
        valor = min(valor, tfetch2DSombra(parejaDescriptorIndex, samplerDescriptorIndex, texCoord, offset, invSize));
    return valor;
}

float4 tfetch2DBicubic(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float2 texCoord, float2 offset)
{
    Texture2D<float4> texture = g_Texture2DDescriptorHeap[resourceDescriptorIndex];
    SamplerState samplerState = MW12_SAMPLER(samplerDescriptorIndex);
    uint2 dimensions = getTexture2DDimensions(texture);
    
    float x = texCoord.x * dimensions.x + offset.x;
    float y = texCoord.y * dimensions.y + offset.y;

    x -= 0.5f;
    y -= 0.5f;
    float px = floor(x);
    float py = floor(y);
    float fx = x - px;
    float fy = y - py;

    float g0x = g0(fx);
    float g1x = g1(fx);
    float h0x = h0(fx);
    float h1x = h1(fx);
    float h0y = h0(fy);
    float h1y = h1(fy);

    float4 r =
        g0(fy) * (g0x * texture.Sample(samplerState, float2(px + h0x, py + h0y) / float2(dimensions)) +
            g1x * texture.Sample(samplerState, float2(px + h1x, py + h0y) / float2(dimensions))) +
        g1(fy) * (g0x * texture.Sample(samplerState, float2(px + h0x, py + h1y) / float2(dimensions)) +
            g1x * texture.Sample(samplerState, float2(px + h1x, py + h1y) / float2(dimensions)));

    return mw12TexturePost(r, samplerDescriptorIndex);
}

float4 tfetch3D(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float3 texCoord)
{
    return mw12TexturePost(g_Texture3DDescriptorHeap[resourceDescriptorIndex].Sample(MW12_SAMPLER(samplerDescriptorIndex), texCoord),
                           samplerDescriptorIndex);
}

// MW12: a cube instruction keeps its direction for the texture fetch that follows it, in a ring of four
// (it was an array of two indexed by a counter: in a loop of 32 samples, as Direct3D's cube map filters
// have, every fetch after the second read past the end).
struct CubeMapData
{
    float3 cubeMapDirections[4];
    uint cubeMapIndex;
};

float4 tfetchCube(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float3 texCoord, inout CubeMapData cubeMapData)
{
    return mw12TexturePost(g_TextureCubeDescriptorHeap[resourceDescriptorIndex].Sample(MW12_SAMPLER(samplerDescriptorIndex), cubeMapData.cubeMapDirections[texCoord.z]),
                           samplerDescriptorIndex);
}

// MW12: fetches with an explicit LOD (L: the register LOD of setTexLOD or the instruction's bias) and with
// the computed LOD plus the instruction's bias (B, pixel shaders only).
float4 tfetch1DL(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float texCoord, float lod)
{
    return mw12TexturePost(g_Texture2DDescriptorHeap[resourceDescriptorIndex].SampleLevel(MW12_SAMPLER(samplerDescriptorIndex), float2(texCoord, 0.5), lod),
                           samplerDescriptorIndex);
}
float4 tfetch2DL(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float2 texCoord, float2 offset, float4 invSize, float lod)
{
    Texture2D<float4> texture = g_Texture2DDescriptorHeap[resourceDescriptorIndex];
    float2 desplazamiento;
    [branch] if (g_SpecConstants() & SPEC_CONSTANT_INV_TAMANO_TEX)
        desplazamiento = offset * invSize.xy;
    else
        desplazamiento = offset / getTexture2DDimensions(texture);
    return mw12TexturePost(texture.SampleLevel(MW12_SAMPLER(samplerDescriptorIndex), (texCoord + desplazamiento) * invSize.zw, lod),
                           samplerDescriptorIndex);
}
float4 tfetch3DL(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float3 texCoord, float lod)
{
    return mw12TexturePost(g_Texture3DDescriptorHeap[resourceDescriptorIndex].SampleLevel(MW12_SAMPLER(samplerDescriptorIndex), texCoord, lod),
                           samplerDescriptorIndex);
}
float4 tfetchCubeL(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float3 texCoord, inout CubeMapData cubeMapData, float lod)
{
    return mw12TexturePost(g_TextureCubeDescriptorHeap[resourceDescriptorIndex].SampleLevel(MW12_SAMPLER(samplerDescriptorIndex), cubeMapData.cubeMapDirections[texCoord.z], lod),
                           samplerDescriptorIndex);
}
#ifndef MW12_VERTEX_SHADER
float4 tfetch1DB(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float texCoord, float bias)
{
    return mw12TexturePost(g_Texture2DDescriptorHeap[resourceDescriptorIndex].SampleBias(MW12_SAMPLER(samplerDescriptorIndex), float2(texCoord, 0.5), bias),
                           samplerDescriptorIndex);
}
float4 tfetch2DB(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float2 texCoord, float2 offset, float4 invSize, float bias)
{
    Texture2D<float4> texture = g_Texture2DDescriptorHeap[resourceDescriptorIndex];
    float2 desplazamiento;
    [branch] if (g_SpecConstants() & SPEC_CONSTANT_INV_TAMANO_TEX)
        desplazamiento = offset * invSize.xy;
    else
        desplazamiento = offset / getTexture2DDimensions(texture);
    return mw12TexturePost(texture.SampleBias(MW12_SAMPLER(samplerDescriptorIndex), (texCoord + desplazamiento) * invSize.zw, bias),
                           samplerDescriptorIndex);
}
float4 tfetch3DB(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float3 texCoord, float bias)
{
    return mw12TexturePost(g_Texture3DDescriptorHeap[resourceDescriptorIndex].SampleBias(MW12_SAMPLER(samplerDescriptorIndex), texCoord, bias),
                           samplerDescriptorIndex);
}
float4 tfetchCubeB(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float3 texCoord, inout CubeMapData cubeMapData, float bias)
{
    return mw12TexturePost(g_TextureCubeDescriptorHeap[resourceDescriptorIndex].SampleBias(MW12_SAMPLER(samplerDescriptorIndex), cubeMapData.cubeMapDirections[texCoord.z], bias),
                           samplerDescriptorIndex);
}
#endif

// MW12: rcpf / rsqf: an infinite result becomes 0.
float mw12FlushInf(float value)
{
    return isinf(value) ? 0.0 : value;
}

float4 tfetchR11G11B10(uint4 value)
{
    if (g_SpecConstants() & SPEC_CONSTANT_R11G11B10_NORMAL)
    {
        return float4(
            (value.x & 0x00000400 ? -1.0 : 0.0) + ((value.x & 0x3FF) / 1024.0),
            (value.x & 0x00200000 ? -1.0 : 0.0) + (((value.x >> 11) & 0x3FF) / 1024.0),
            (value.x & 0x80000000 ? -1.0 : 0.0) + (((value.x >> 22) & 0x1FF) / 512.0),
            0.0);
    }
    else
    {
        return asfloat(value);
    }
}

float4 tfetchTexcoord(uint swappedTexcoords, float4 value, uint semanticIndex)
{
    return (swappedTexcoords & (1ull << semanticIndex)) != 0 ? value.yxwz : value;
}

// NFSMW: 3 bits per component: 0-3 = data component, 4 = 0, 5 = 1, 7 = unchanged.
float4 remapInput(float4 value, uint code)
{
    if (code == 0xFFF)
        return value;

    float4 result = value;
    for (uint i = 0; i < 4; i++)
    {
        uint source = (code >> (i * 3)) & 7;
        if (source < 4)
            result[i] = value[source];
        else if (source == 4)
            result[i] = 0.0;
        else if (source == 5)
            result[i] = 1.0;
    }
    return result;
}

// NFSMW: Xenos alpha test with its comparison function. Positive if the pixel passes.
float alphaTestValue(float alpha)
{
    bool pass = true;
    switch ((g_SpecConstants() & SPEC_CONSTANT_ALPHA_FUNC_MASK) >> SPEC_CONSTANT_ALPHA_FUNC_SHIFT)
    {
    case 0: pass = false; break;
    case 1: pass = alpha < g_AlphaThreshold; break;
    case 2: pass = alpha == g_AlphaThreshold; break;
    case 3: pass = alpha <= g_AlphaThreshold; break;
    case 4: pass = alpha > g_AlphaThreshold; break;
    case 5: pass = alpha != g_AlphaThreshold; break;
    case 6: pass = alpha >= g_AlphaThreshold; break;
    default: break;
    }
    return pass ? 1.0 : -1.0;
}

float4 cube(float4 value, inout CubeMapData cubeMapData)
{
    uint index = cubeMapData.cubeMapIndex & 3u;
    cubeMapData.cubeMapDirections[index] = value.xyz;
    cubeMapData.cubeMapIndex = index + 1u;
    
    return float4(0.0, 0.0, 0.0, index);
}

float4 dst(float4 src0, float4 src1)
{
    float4 dest;
    dest.x = 1.0;
    dest.y = src0.y * src1.y;
    dest.z = src0.z;
    dest.w = src1.w;
    return dest;
}

float4 max4(float4 src0)
{
    return max(max(src0.x, src0.y), max(src0.z, src0.w));
}

float2 getPixelCoord(uint resourceDescriptorIndex, float2 texCoord)
{
    return getTexture2DDimensions(g_Texture2DDescriptorHeap[resourceDescriptorIndex]) * texCoord;
}

float computeMipLevel(float2 pixelCoord)
{
    float2 dx = ddx(pixelCoord);
    float2 dy = ddy(pixelCoord);
    float deltaMaxSqr = max(dot(dx, dx), dot(dy, dy));
    return max(0.0, 0.5 * log2(deltaMaxSqr));
}

#endif

#endif
