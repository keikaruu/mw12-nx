#include <stdio.h>
#include <string.h>
#ifdef __SWITCH__
#include <switch.h>
#else
#include <windows.h>
#include <bcrypt.h>
#endif

#define PACKAGES "/0000000000000000/45410961/00000002/"
#define SPEED "4744C709F64182E37E509112D209582540C3920B45"
#define UPDATE "47EAB624A5D2D6D8415E0A639EE349608C05C5A945"
#define SPEED_SHA "c719b4bf2918688ebab469ee82ca4ff167fe72412a21f09d3bce85e19bc486e1"
#define UPDATE_SHA "9e0863cd7c60bb9a677738637bd0d8622f8e9c7410ac8ce1bb7a6ea741905a80"

static int matches(const char *root, const char *package, const char *expected) {
    char path[1024], hex[65];
    unsigned char hash[32];
    static unsigned char buf[65536];
    if (snprintf(path, sizeof(path), "%s" PACKAGES "%s/HAWAII.XEX.DLL", root, package)
        >= (int)sizeof(path)) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
#ifdef __SWITCH__
    Sha256Context ctx;
    sha256ContextCreate(&ctx);
#else
    BCRYPT_HASH_HANDLE ctx;
    if (BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &ctx, NULL, 0, NULL, 0, 0)) {
        fclose(f);
        return 0;
    }
#endif
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f))) {
#ifdef __SWITCH__
        sha256ContextUpdate(&ctx, buf, n);
#else
        if (BCryptHashData(ctx, buf, (ULONG)n, 0)) break;
#endif
    }
    int ok = feof(f) && !ferror(f);
    fclose(f);
#ifdef __SWITCH__
    sha256ContextGetHash(&ctx, hash);
#else
    if (BCryptFinishHash(ctx, hash, sizeof(hash), 0)) ok = 0;
    BCryptDestroyHash(ctx);
#endif
    for (int i = 0; i < 32; ++i) snprintf(hex + i * 2, 3, "%02x", hash[i]);
    return ok && !strcmp(hex, expected);
}


static unsigned select_version() {
    const char* root = "sdmc:/switch/mw12/user";
    if (matches(root, UPDATE, UPDATE_SHA)) return 0x899C68B8;
    if (matches(root, SPEED, SPEED_SHA)) return 0x899B5228;
    return 0x899AC1F8;
}
extern "C" unsigned mw12_auto_entry() {
    static const unsigned entry = select_version();
    return entry;
}
extern "C" const char* mw12_romfs_library() {
    static const Result rc = romfsInit();
    if (R_FAILED(rc)) return nullptr;
    return "romfs:/shaders.bin";
}
