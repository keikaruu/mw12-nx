#include "../../app/src/render/constant_ranges.h"
#include <cassert>
using namespace mw12::render;
int main() {
  uint64_t seed = 43;
  for (unsigned a = 0; a <= 256; ++a) {
    for (unsigned b = a; b <= 256; ++b) {
      for (int k = 0; k < 8; ++k) {
        seed = seed * 6364136223846793005ull + 1;
        const uint64_t mask = k == 0 ? 0 : k == 1 ? UINT64_MAX : seed;
        bool written[256]{};
        UploadConstantRanges(a, b, mask & WholeConstantBlocks(a, b), [&](unsigned i, unsigned j) {
          assert(a <= i && i < j && j <= b);
          for (; i < j; ++i) {
            assert(!written[i]);
            written[i] = true;
          }
        });
        for (unsigned i = a; i < b; ++i) {
          unsigned start = i & ~3u;
          bool skip = start >= a && start + 4 <= b && ((mask >> (i / 4)) & 1);
          assert(written[i] == !skip);
        }
      }
    }
  }
}
