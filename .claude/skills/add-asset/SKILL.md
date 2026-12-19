---
name: add-asset
description: Add a third-party or new 3D asset (vehicle, tree, building part, person, animal) to Truth Tracks with licence checks and attribution. Use when asked to import, add, download or replace models, textures or animations.
---

# Add an asset

1. **Licence first.** The terms must allow commercial use and AI/ML training (`data/assets/release_policy.json`).
   * Allowed: CC0, CC-BY 3.0/4.0, MIT, public domain.
   * Rejected: NC, ND, SA, NoAI clauses, unknown terms, editorial-only. MetaHuman, City Sample, GASP and Mixamo are
     always rejected.
   * Keep the licence page or notice file as evidence next to the catalog record.
2. **Catalog record.** Add an entry to the relevant catalog under `data/assets/` with title, author, source_url,
   license_id, license_url, changes and evidence. Existing catalogs such as `data/assets/vehicles/ground_catalog_v3.json`
   show the shape.
3. **Import** with the matching `tools/import_*` / `tools/prepare_*` tool. These run Blender (`TT_BLENDER`) and/or
   UnrealEditor-Cmd through `tools/ue_lock.py`. Imported packages keep their source path, and that path is how the
   licence is traced.
4. **Attribution.** Regenerate:
   ```
   python tools/release/content_licences.py . <work>/content_licences.json
   python tools/release/content_release.py . . <work>/content_licences.json
   ```
   This rewrites `ATTRIBUTION.md` and `licenses/content_licences.json`. A package that resolves to no licence is left out.
   Fix its catalog record; don't force it in.
5. Run `pytest tests/test_release_hygiene.py` (no local paths in catalogs) and make a targeted render of the asset in context.
