// Mounts the console "cache:" utility drive on a host folder.
//
// The game calls XMountUtilityDrive, which links cache: to \Device\cache1, then stores
// its disc cache in cache:\DISC\<hash>. The SDK registers no such device, every create
// fails and the loading screen never finishes.

#pragma once

namespace rex {
class Runtime;
}

void MountCacheDevice(rex::Runtime* runtime);
