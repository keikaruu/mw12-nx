// The game's spin-wait loops (e.g. sub_89663868) read the "current time" from
// KTHREAD+0x58 of the running thread and time out after 5000 ms. The real kernel keeps that
// field up to date; the SDK leaves it at 0 (X_KTHREAD::unk_58), so such waits never time out.
// This helper updates it for every guest thread at ~1 kHz.

#pragma once

namespace rex {
class Runtime;
}

void StartKThreadClock(rex::Runtime* runtime);
