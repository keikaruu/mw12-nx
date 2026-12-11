# Publishing checklist

Publish a new repository from an audited source snapshot. The development
history includes 26 historical shader override paths under
`tools/shaders/overrides/` and internal development records.

1. Include the port sources, build glue, translator, patches and documentation.
   Keep disc images, disc files, translated shaders, recompiled guest code,
   caches, logs, captures and saves on the machine that produced them.
2. Run `python tools/publish_audit.py --tree <snapshot>` before importing the
   files. Review each match, upstream submodule, dependency patch and embedded
   resource. After importing, run `python tools/publish_audit.py --history`
   inside the new repository. The audit checks names and recognizable contents.
   Source provenance and rights require separate review.
3. Keep the current `mw12.nro` local. The Switch link includes the generated
   guest modules, including the static Hawaii module. A player can generate that
   code and build the NRO from their own game copy. A downloadable NRO under the
   current approach requires rights to distribute the recompiled game code.
4. Approve a licence for the port and include the complete applicable texts and
   notices. The imported Switch layer and XenosRecomp modifications come from
   GPL-3.0-licensed nfsmw-nx. ReXGlue, libmspack, FFmpeg, Mesa, MoltenVK,
   XenosRecomp, libnx and the rest of the build dependencies have their own
   notices and terms. Review the exact versions and FFmpeg build configuration.
5. Rebuild from a clean checkout with a supported disc, generate shaders locally
   and boot the resulting SD setup on a Switch before marking a release ready.

The [GitHub DMCA policy](https://docs.github.com/en/site-policy/content-removal-policies/dmca-takedown-policy)
also covers allegations involving technical protection measures.
Review the distribution and the tooling separately under the applicable law.

Use the game name to identify the required copy. The README identifies the
project as unofficial. Use project-owned art for any release branding.
