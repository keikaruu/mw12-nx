// Debug helper: print a symbolized host stack when the guest touches the null page.
// Enabled only when MW12_CRASH_TRACE=<output file> is set.

#pragma once

namespace rex {
class Runtime;
}

void InstallCrashTraceIfRequested(rex::Runtime* runtime);

// Enabled by MW12_SAMPLE_STACKS=<file>[,delay_s[,interval_s[,count]]] (defaults 20,10,3):
// periodically dumps the stacks of threads that are executing recompiled guest code.
void StartStackSamplerIfRequested(rex::Runtime* runtime);

// Enabled by MW12_WATCH=<file>,<guest hex address>: hardware write watchpoint (4 bytes) that
// logs the new value and the host stack of every write.
void StartWatchIfRequested(rex::Runtime* runtime);
