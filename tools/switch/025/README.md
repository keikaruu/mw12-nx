# MW12 NX 0.2.5 source layout

The five renderer changes are in app/src/render. This directory contains the Switch-specific source differences, the original development scripts and the three shipping profiles. Each variant builds one NRO.

| Profile | SDK patch after runtime.patch | Game module sources |
| --- | --- | --- |
| U4R | universal.patch | Disc, speed and update |
| D7R | update2.patch | update |
| Z4R | base.patch | Disc only |

Start with the SDK revision and dependency patches in [the base guide](../../../docs/install-switch.md). Apply runtime.patch and the chosen SDK patch from the SDK root. Set the boot label in switch_crash_hooks.c to match the profile (U4R by default). Runtime covers input, local error reporting and crash handling. The variant patches cover module selection or base-only content handling.

From the project root, apply the corresponding base, update2 or universal shaders.patch. Build the speed and update patches against separate copies of the original app/src, never on top of each other. These replace the DLC audio, waits and import hooks. The disc copy keeps its original hooks. select.cpp selects a known module by DLL fingerprint and mounts the embedded library. The old launcher source is used only as a helper by prepare.py.

The development scripts are reference material for the Windows devkitPro/Ninja pipeline. They assume the original build directories under app/out, local SDK objects, ReXGlue partitions and files generated from your own disc and DLC. They are not a standalone preset. The dlc-native and ultimate scripts cover module mapping. modules.py and u3build.py prepare separate symbols and remove desktop-only overrides. compact.py produces the shared shader pool and offsets from three locally generated libraries. register4.py verifies the registration tables, compile4.py builds size-optimized units and assemble4.py creates the compact archives. U4R.py, D7R.py and Z4R.py record the final links. Use the matching TOML from config. Earlier intermediate names in scripts refer to development builds.

No game images, DLC files, compiled shaders, generated guest code or object archives are distributed in this source snapshot.

## Installer

From the repository root, run the following with the universal release ZIP.

    python tools/installer/build.py mw12-nx-switch.zip mw12-installer.html

The same HTML feeds GitHub Pages. The workflow separates the embedded NRO and configuration into downloadable files. ISO and LIVE package handling stays on the client.
