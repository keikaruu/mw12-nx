from pathlib import Path
import re,sys
helper="""
#if defined(__aarch64__)
static inline simde__m128i mw12_reverse128(simde__m128i v) {
  using Bytes = unsigned char __attribute__((vector_size(16)));
  const auto x = __builtin_bit_cast(Bytes, v);
  return __builtin_bit_cast(simde__m128i, __builtin_shufflevector(x,x,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0));
}
#else
static inline simde__m128i mw12_reverse128(simde__m128i v) {
  return simde_mm_shuffle_epi8(v, simde_mm_load_si128((simde__m128i*)VectorMaskL));
}
#endif
"""
def convert(s):
 s,n=re.subn(r'simde_mm_shuffle_epi8\((simde_mm_load_si128\([^\n,]+?\)), simde_mm_load_si128\(\(simde__m128i\*\)VectorMaskL\)\)',r'mw12_reverse128(\1)',s)
 return s.replace('\n','\n'+helper,1),n
def main(folder):
    files = sorted(folder.glob("mw12_recomp.*.cpp"))
    if not files:
        sys.exit("Generate hawaii_xex before building the Switch target.")
    for path in files:
        if path.name == "mw12_recomp.177.cpp":  # GCC 16 ICE
            continue
        text = path.read_text(encoding="utf-8-sig")
        if "*)VectorMaskL)))" in text and "mw12_reverse128(" not in text:
            updated, count = convert(text)
            if count:
                path.write_bytes(updated.encode("utf-8"))

if __name__ == "__main__":
    main(Path(__file__).resolve().parents[2] / "app/generated/hawaii_xex")
