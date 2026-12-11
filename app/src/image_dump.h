// Debug helper: dump a range of guest memory to a file once a module is loaded.
//
// Enabled only when MW12_DUMP_IMAGE=<output path> is set. The range defaults to the
// hawaii.xex.dll image (0x88F00000-0x89BF0000); override with MW12_DUMP_BASE /
// MW12_DUMP_SIZE (hex). Used to feed tools/ with the decrypted, decompressed image.

#pragma once

namespace rex {
class Runtime;
}

void StartImageDumpIfRequested(rex::Runtime* runtime);
