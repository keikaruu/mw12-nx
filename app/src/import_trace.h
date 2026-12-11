// Runtime part of the kernel-import tracer (see tools/gen_import_trace.py).

#pragma once

#include <rex/hook.h>
#include <rex/ppc.h>

// Real implementation of an import, looked up in rexruntime.dll by its exported name.
PPCFunc* Mw12ResolveImport(const char* name);

// Logs a call (after=false: arguments r3..r6) or its result (after=true: r3).
void Mw12TraceCall(const char* name, PPCContext& ctx, bool after);
