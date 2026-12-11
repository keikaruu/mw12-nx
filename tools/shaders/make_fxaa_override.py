"""Writes the override of the game's FXAA pixel shader (p_01010008b65c3fe4) from the user's own translation: a lighter
FXAA for the Switch GPU, where it cost ~1.7-3.3 ms a frame.

  python tools/shaders/make_fxaa_override.py <dir with hlsl/>   (writes <dir>/overrides)

Nothing of the game is kept in this repository: the script reads the HLSL the translator made from the user's
SHADERS.BNDL, finds the places by their structure and writes the result next to the other generated overrides.
- The four bilinear corner lumas (alpha taps at +-0.5 texel around the pixel) become two GatherAlpha of the 2x2
  blocks NW and SE of the pixel; NE and SW are the means of three of the five texels those give.
- An edge pixel blends the near pair of taps only (FXAA's rgbyA): the far pair (sampler B) and the choice between
  the pairs are dropped. 3 fetches instead of 5 on flat pixels, 5 instead of 9 on edges.
"""
import re
import sys
from pathlib import Path

NAME = 'p_01010008b65c3fe4.hlsl'

CORNER = re.compile(r'^(\s*)(r\d+\.[xyzw]) = tfetch2DL\((\w+)_Texture2DDescriptorIndex, \3_SamplerDescriptorIndex, '
                    r'(r\d+\.xy), float2\((-?0\.5), (-?0\.5)\), \3_InvTamano, 0\)\.w;\s*$')
FETCH = re.compile(r'^(\s*)(r\d+)\.xyzw = tfetch2DL\((\w+)_Texture2DDescriptorIndex, \3_SamplerDescriptorIndex, '
                   r'r\d+\.\w+, float2\(0, 0\), \3_InvTamano, 0\)\.xyzw;\s*$')
OUTPUT = re.compile(r'^\s*oC0\.xyzw = (r\d+)\.xyzw;\s*$')

HELPER = '''// mw12TexturePost for four alpha values (a gather): the alpha channel's conversions on each.
float4 mw12FxaaAlphaPost(float4 value, uint samplerWord)
{
    [branch] if ((samplerWord & 0xFFFF0000u) != 0u)
    {
        uint gamma = (samplerWord >> 22) & 15u;
        uint biased = (samplerWord >> 26) & 15u;
        [unroll] for (uint i = 0; i < 4; i++)
        {
            if ((gamma & 8u) != 0u)
                value[i] = mw12PwlGammaToLinear(value[i]);
            if ((biased & 8u) != 0u)
                value[i] = value[i] * 2.0 - 1.0;
        }
        int expAdjust = int(samplerWord << 10) >> 26;
        if (expAdjust != 0)
            value *= exp2(float(expAdjust));
    }
    return value;
}

'''


def corners_block(indent, sampler, coord, dest):
    """dest: corner (dx, dy) -> register.component."""
    t = indent + '\t'
    return [
        f'{indent}{{',
        f'{t}// Gather order: x = (left, bottom), y = (right, bottom), z = (right, top), w = (left, top).',
        f'{t}Texture2D<float4> fxaaTexture = g_Texture2DDescriptorHeap[{sampler}_Texture2DDescriptorIndex];',
        f'{t}float2 fxaaHalf;',
        f'{t}[branch] if (g_SpecConstants() & SPEC_CONSTANT_INV_TAMANO_TEX)',
        f'{t}\tfxaaHalf = 0.5 * {sampler}_InvTamano.xy;',
        f'{t}else',
        f'{t}\tfxaaHalf = 0.5 / float2(getTexture2DDimensions(fxaaTexture));',
        f'{t}const SamplerState fxaaSampler = MW12_SAMPLER({sampler}_SamplerDescriptorIndex);',
        f'{t}float4 nw = mw12FxaaAlphaPost(fxaaTexture.GatherAlpha(fxaaSampler, ({coord} - fxaaHalf) * '
        f'{sampler}_InvTamano.zw),',
        f'{t}                              {sampler}_SamplerDescriptorIndex);',
        f'{t}float4 se = mw12FxaaAlphaPost(fxaaTexture.GatherAlpha(fxaaSampler, ({coord} + fxaaHalf) * '
        f'{sampler}_InvTamano.zw),',
        f'{t}                              {sampler}_SamplerDescriptorIndex);',
        f'{t}{dest[("-0.5", "-0.5")]} = dot(nw, 0.25);                       // NW: the block up-left',
        f'{t}{dest[("0.5", "0.5")]} = dot(se, 0.25);                       // SE: the block down-right',
        f'{t}{dest[("-0.5", "0.5")]} = (nw.x + nw.y + se.x) * (1.0 / 3.0);  // SW: (x-1,y) (x,y) (x,y+1)',
        f'{t}{dest[("0.5", "-0.5")]} = (nw.z + nw.y + se.z) * (1.0 / 3.0);  // NE: (x,y-1) (x,y) (x+1,y)',
        f'{indent}}}',
    ]


def rewrite(text):
    nl = '\r\n' if '\r\n' in text else '\n'
    lines = text.split(nl)
    out = []
    i = 0
    corners_done = edge_done = False
    while i < len(lines):
        window = lines[i:i + 4]
        corners = [CORNER.match(l) for l in window]
        if not corners_done and len(window) == 4 and all(corners):
            dest = {(m.group(5), m.group(6)): m.group(2) for m in corners}
            assert len(dest) == 4 and len({m.group(4) for m in corners}) == 1, 'corner taps'
            out += corners_block(corners[0].group(1), corners[0].group(3), corners[0].group(4), dest)
            corners_done = True
            i += 4
            continue
        # The edge blend: two taps of sampler B, two of sampler A, then their combination up to the block's end.
        fetches = [FETCH.match(l) for l in lines[i:i + 4]]
        if (not edge_done and len(fetches) == 4 and all(fetches) and fetches[0].group(3) == fetches[1].group(3) and
                fetches[2].group(3) == fetches[3].group(3) and fetches[0].group(3) != fetches[2].group(3)):
            end = i + 4
            while end < len(lines) and lines[end].strip() != '}':
                end += 1
            output = OUTPUT.match(lines[end + 1]) if end + 1 < len(lines) else None
            assert output, 'edge blend output'
            indent = fetches[2].group(1)
            out.append(f'{indent}// rgbyA: the near pair (sampler A halves each tap).')
            out += lines[i + 2:i + 4]
            out.append(f'{indent}{output.group(1)}.xyzw = {fetches[2].group(2)}.xyzw + {fetches[3].group(2)}.xyzw;')
            edge_done = True
            i = end
            continue
        out.append(lines[i])
        i += 1
    assert corners_done and edge_done, 'FXAA structure not found'
    text = nl.join(out)
    marker = '#ifndef __spirv__' + nl + '[shader("pixel")]'
    assert text.count(marker) == 1, 'entry point marker'
    text = text.replace(marker, HELPER.replace('\n', nl) + marker)
    return ('// MW12 override written by tools/shaders/make_fxaa_override.py: lighter FXAA (gathered corner lumas, near '
            'pair only).' + nl + text)


def main():
    src = Path(sys.argv[1]) / 'hlsl' / NAME
    out_dir = Path(sys.argv[1]) / 'overrides'
    out_dir.mkdir(parents=True, exist_ok=True)
    text = src.read_text(encoding='utf-8', errors='replace')
    (out_dir / NAME).write_text(rewrite(text), encoding='utf-8', newline='')
    print(f'{NAME}: written to {out_dir}')


if __name__ == '__main__':
    main()
