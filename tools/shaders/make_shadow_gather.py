"""Writes overrides (tools/shaders/overrides) of the translated pixel shaders whose shadow filter reads the shadow
map four times with point samples at +-0.5 texel: the four values come from one GatherRed, which reads exactly
those texels when the sampler is point-filtered. The renderer sets SPEC_CONSTANT_SHADOW_GATHER only then (slot 15,
mag and min filters point); otherwise the original four fetches run.

  python tools/shaders/make_shadow_gather.py <dir with hlsl/> [--force]   (writes <dir>/overrides)

Shaders that already have a hand-written override are left alone (the FXAA override has no shadow filter).
"""
import re
import sys
from pathlib import Path

SAMPLER = 'shadowMapSamplerHighDetail'
TAP = re.compile(r'^(\s*)(r\d+)\.([xyzw]) = tfetch2D\(' + SAMPLER + r'_Texture2DDescriptorIndex, ' + SAMPLER +
                 r'_SamplerDescriptorIndex, (r\d+)\.([xyzw]{2}), float2\((-?0\.5), (-?0\.5)\), ' + SAMPLER +
                 r'_InvTamano\)\.x;\s*$')
# Gather order: x = (left, bottom), y = (right, bottom), z = (right, top), w = (left, top).
GATHER = {('-0.5', '-0.5'): 'w', ('0.5', '-0.5'): 'z', ('-0.5', '0.5'): 'x', ('0.5', '0.5'): 'y'}

HELPER = '''#define SPEC_CONSTANT_SHADOW_GATHER (1 << 10)

// The shadow map's four point samples around texCoord (offsets +-0.5 texel) in one gather: the same texels when
// the sampler is point-filtered (SPEC_CONSTANT_SHADOW_GATHER), with tfetch2D's conversions of the first channel.
float4 mw12ShadowGather(uint resourceDescriptorIndex, uint samplerDescriptorIndex, float2 texCoord, float4 invSize)
{
    Texture2D<float4> texture = g_Texture2DDescriptorHeap[resourceDescriptorIndex];
    float4 value = texture.GatherRed(MW12_SAMPLER(samplerDescriptorIndex), texCoord * invSize.zw);
    [branch] if ((samplerDescriptorIndex & 0xFFFF0000u) != 0u)
    {
        uint gamma = (samplerDescriptorIndex >> 22) & 1u;
        uint biased = (samplerDescriptorIndex >> 26) & 1u;
        [unroll] for (uint i = 0; i < 4; i++)
        {
            if (gamma != 0u)
                value[i] = mw12PwlGammaToLinear(value[i]);
            if (biased != 0u)
                value[i] = value[i] * 2.0 - 1.0;
        }
        int expAdjust = int(samplerDescriptorIndex << 10) >> 26;
        if (expAdjust != 0)
            value *= exp2(float(expAdjust));
    }
    return value;
}

'''


def rewrite(text):
    nl = '\r\n' if '\r\n' in text else '\n'
    lines = text.split(nl)
    out = []
    groups = 0
    i = 0
    while i < len(lines):
        window = lines[i:i + 4]
        taps = [TAP.match(l) for l in window]
        if len(window) == 4 and all(taps):
            indent = taps[0].group(1)
            dests = {(t.group(2), t.group(3)) for t in taps}
            coords = {(t.group(4), t.group(5)) for t in taps}
            offsets = {(t.group(6), t.group(7)) for t in taps}
            dest_regs = {t.group(2) for t in taps}
            coord_reg = taps[0].group(4)
            if len(dests) == 4 and len(coords) == 1 and len(offsets) == 4 and coord_reg not in dest_regs:
                coord = f'{coord_reg}.{taps[0].group(5)}'
                out.append(f'{indent}[branch] if (g_SpecConstants() & SPEC_CONSTANT_SHADOW_GATHER)')
                out.append(f'{indent}{{')
                out.append(f'{indent}\tconst float4 mw12Gather = mw12ShadowGather({SAMPLER}_Texture2DDescriptorIndex, '
                           f'{SAMPLER}_SamplerDescriptorIndex, {coord}, {SAMPLER}_InvTamano);')
                for t in taps:
                    out.append(f'{indent}\t{t.group(2)}.{t.group(3)} = mw12Gather.{GATHER[(t.group(6), t.group(7))]};')
                out.append(f'{indent}}}')
                out.append(f'{indent}else')
                out.append(f'{indent}{{')
                out.extend(f'\t{l}' for l in window)
                out.append(f'{indent}}}')
                groups += 1
                i += 4
                continue
        out.append(lines[i])
        i += 1
    if not groups:
        return None, 0
    text = nl.join(out)
    marker = '#ifndef __spirv__' + nl + '[shader("pixel")]'
    assert text.count(marker) == 1, 'entry point marker'
    text = text.replace(marker, HELPER.replace('\n', nl) + marker)
    header = ('// MW12 override written by tools/shaders/make_shadow_gather.py: shadow filter taps as GatherRed.' + nl)
    return header + text, groups


def main():
    src = Path(sys.argv[1]) / 'hlsl'
    force = '--force' in sys.argv
    # Next to the user's translation: derived from the game's shaders, so never in this repository.
    overrides = Path(sys.argv[1]) / 'overrides'
    overrides.mkdir(exist_ok=True)
    written = 0
    for path in sorted(src.glob('p_*.hlsl')) + sorted(src.glob('xp_*.hlsl')):
        target = overrides / path.name
        if target.exists() and not force:
            existing = target.read_text(encoding='utf-8', errors='replace')
            if 'make_shadow_gather.py' not in existing.split('\n', 1)[0]:
                continue  # hand-written
        text = path.read_text(encoding='utf-8', errors='replace')
        new, groups = rewrite(text)
        if new is None:
            continue
        target.write_text(new, encoding='utf-8', newline='')
        written += 1
        print(f'{path.name}: {groups} filter(s)')
    print(f'{written} overrides written')


if __name__ == '__main__':
    main()
