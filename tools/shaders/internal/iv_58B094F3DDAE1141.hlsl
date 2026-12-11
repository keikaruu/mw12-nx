// Direct3D's internal "null point" vertex shader (loaded by IM_LOAD_IMMEDIATE). Run-time microcode:
// 24 dwords, FNV-1a 58B094F3DDAE1141.
//
//   o0 = 0000; oPos = 0001
//
// D3D draws hundreds of these points (usually with colour writes off) around GPU synchronisation
// (seen right before the WAIT_REG_MEM of the render job slots). No vertex fetches.

#define MW12_VERTEX_SHADER
#include "../shader_common.h"

void main(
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
	oTexCoord0 = 0.0; oTexCoord1 = 0.0; oTexCoord2 = 0.0; oTexCoord3 = 0.0; oTexCoord4 = 0.0;
	oTexCoord5 = 0.0; oTexCoord6 = 0.0; oTexCoord7 = 0.0; oTexCoord8 = 0.0; oTexCoord9 = 0.0;
	oTexCoord10 = 0.0; oTexCoord11 = 0.0; oTexCoord12 = 0.0; oTexCoord13 = 0.0; oTexCoord14 = 0.0;
	oTexCoord15 = 0.0;
	oColor0 = 0.0; oColor1 = 0.0; oColor2 = 0.0; oColor3 = 0.0; oColor4 = 0.0; oColor5 = 0.0;
	oPos = float4(0.0, 0.0, 0.0, 1.0);
	oPos.xy = oPos.xy * g_NdcScale + g_NdcOffset * oPos.w;
	oPos.xy += g_HalfPixelOffset * oPos.w;
}
