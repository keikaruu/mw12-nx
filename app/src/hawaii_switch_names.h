// hawaii.xex on the Switch: the named guest functions both modules define (the entry point xstart and the
// register save/restore helpers) get module-specific names at compile time. The NRO links with
// --allow-multiple-definition (NVK's Rust libraries need it), so a clash was resolved silently in favour of the
// main module: hawaii's entry point became default.xex's xstart, its CRT init never ran and the first heap
// allocation read a NULL heap. They used to be renamed in the built archive with objcopy --redefine-syms, which
// cannot touch link-time-optimised objects (build_nro.ps1 -Lto).
//
// The generated DEFINE_REX_FUNC (mw12_pch.h defines it only when it is not defined yet) stringizes its argument
// for the alias before macro expansion; this one expands it first, so the definition, its __imp__ entry, the
// alias and every call use the renamed symbol. Force-included before the precompiled header (CMakeLists.txt).
#pragma once

#define MW12_HAWAII_CAT2(a, b) a##b
#define MW12_HAWAII_CAT(a, b) MW12_HAWAII_CAT2(a, b)
#define MW12_HAWAII_STR2(x) #x
#define MW12_HAWAII_STR(x) MW12_HAWAII_STR2(x)
#define DEFINE_REX_FUNC(name)                                                                  \
  extern "C" REX_FUNC(name)                                                                    \
      __attribute__((alias(MW12_HAWAII_STR(MW12_HAWAII_CAT(__imp__, name))), weak, noinline)); \
  REX_EXTERN(MW12_HAWAII_CAT(__imp__, name))

#include "hawaii_switch_names.inc"
