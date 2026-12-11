// Direct3D's internal clear vertex shader (loaded by IM_LOAD_IMMEDIATE, not in any shader container).
// Run-time microcode: 27 dwords, FNV-1a 388157F6EB93CFF4 (the renderer matches it by that hash).
//
//   vfetch_full r1.xyz1, r0.x, vf95, FMT_32_32_32_FLOAT, Stride=7   (rectangle corner)
//   vfetch_mini r0, Offset=3, FMT_32_32_32_32_FLOAT                  (clear colour)
//   o0 = r0; oPos = r1
//
// Drawn as a rectangle list with the current pixel shader (it reads interpolator 0) and the
// render state D3D set up for the clear (colour mask, depth and stencil writes).
//
// Fetch instructions at 3 and 4 (iv_388157F6EB93CFF4.vfetch).

#define MW12_VERTEX_SHADER
#include "../shader_common.h"

void main(
	[[vk::location(0)]] in float4 iFetch0 : FETCH0,
	[[vk::location(1)]] in float4 iFetch1 : FETCH1,
	out precise float4 oPos : SV_Position,
	out float4 oTexCoord0 : TEXCOORD0,
	out float4 oTexCoord1 : TEXCOORD1,
	out float4 oTexCoord2 : TEXCOORD2,
	out float4 oTexCoord3 : TEXCOORD3,
	out float4 oTexCoord4 : TEXCOORD4,
	out float4 oTexCoord5 : TEXCOORD5,
	out float4 oTexCoord6 : TEXCOORD6,
	out float4 oTexCoord7 : TEXCOORD7,
	out float4 oTexCoord8 : TEXCOORD8,
	out float4 oTexCoord9 : TEXCOORD9,
	out float4 oTexCoord10 : TEXCOORD10,
	out float4 oTexCoord11 : TEXCOORD11,
	out float4 oTexCoord12 : TEXCOORD12,
	out float4 oTexCoord13 : TEXCOORD13,
	out float4 oTexCoord14 : TEXCOORD14,
	out float4 oTexCoord15 : TEXCOORD15,
	out float4 oColor0 : COLOR0,
	out float4 oColor1 : COLOR1,
	out float4 oColor2 : COLOR2,
	out float4 oColor3 : COLOR3,
	out float4 oColor4 : COLOR4,
	out float4 oColor5 : COLOR5)
{
	oTexCoord1 = 0.0; oTexCoord2 = 0.0; oTexCoord3 = 0.0; oTexCoord4 = 0.0; oTexCoord5 = 0.0;
	oTexCoord6 = 0.0; oTexCoord7 = 0.0; oTexCoord8 = 0.0; oTexCoord9 = 0.0; oTexCoord10 = 0.0;
	oTexCoord11 = 0.0; oTexCoord12 = 0.0; oTexCoord13 = 0.0; oTexCoord14 = 0.0; oTexCoord15 = 0.0;
	oColor0 = 0.0; oColor1 = 0.0; oColor2 = 0.0; oColor3 = 0.0; oColor4 = 0.0; oColor5 = 0.0;
	float4 r0 = 0.0;
	float4 r1 = 0.0;
	r1 = mw12Fetch(r1, iFetch0, MW12_FETCH_CODE(0));
	r0 = mw12Fetch(r0, iFetch1, MW12_FETCH_CODE(1));
	oTexCoord0 = r0;
	oPos = r1;
	oPos.xy = oPos.xy * g_NdcScale + g_NdcOffset * oPos.w;
	oPos.xy += g_HalfPixelOffset * oPos.w;
}
