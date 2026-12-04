# JST calibrated multiview reconstruction

This folder contains fail-closed tooling for replacing the panorama-centered
legacy SPZ with a new visual 3DGS.

The collision FBX is used only to propose reachable camera stations. It is not
rendered as the final world and must not be used as RGB supervision.

Generate a plan from Unity with:

`JST > Reconstruction > Build Calibrated Capture Plan`

If Unity is busy in Play Mode, build the identical plan from the retained
water-filtered GLB without touching the editor:

```powershell
. E:\game\dev-gzj\tools\Enter-JST-Reconstruction.ps1
python Tools/JstReconstruction/build_capture_plan.py `
  --collision-glb Tools/CollisionMeshJst/Generated/jst2-solid-runtime-unity.collision.glb `
  --collision-fbx Assets/JST/Collision/JST2_StaticCollision_Candidate.fbx `
  --output E:\game\dev-gzj\JST-Multiview-Dataset\capture_plan.json
```

The generated data root is `E:\game\dev-gzj\JST-Multiview-Dataset`. A plan is
deliberately marked `planned_not_captured` until a camera-conditioned model or
real renderer provides translated RGB/depth/mask frames.

Validate the plan:

```powershell
python Tools/JstReconstruction/validate_capture_plan.py `
  E:\game\dev-gzj\JST-Multiview-Dataset\capture_plan.json
```

Do not run 3DGS training while `visual_source_status` is anything other than
`approved_translation_consistent`.

## Recovered JST-2 SPZ source audit

The repository snapshot contains a real 1,048,576-Gaussian JST-2 SPZ, but its
original generator identity is not recoverable.  It may be registered only as
`recovered_existing_3dgs`; the tooling must never relabel it as HY-World.  The
registration command renders a deterministic 0.5 m translated pair and rejects
an image-plane source unless a fundamental model explains the correspondence
substantially better than a homography:

```powershell
python Tools/JstReconstruction/register_existing_spz_source.py `
  --spz Assets/JST/JST2_WaterfallWorld.spz `
  --planning-geometry Tools/CollisionMeshJst/Generated/jst2-solid-runtime-unity.collision.glb `
  --collision-asset Assets/JST/Collision/JST2_StaticCollision_Candidate.fbx `
  --splat-transform Tools/CollisionMeshJst/node_modules/.bin/splat-transform.cmd `
  --output E:\game\dev-gzj\JST-Multiview-Dataset\source_manifest.json `
  --smoke-dir E:\game\dev-gzj\JST-Multiview-Dataset\source-smoke `
  --gpu 1
```

`prepare_splat_transform_capture.py` converts every approved Unity camera pose
to a single offline camera track using the exact recorded coordinate transform.
GPU 1 is the Intel adapter, so this renderer does not take VRAM from the open
Unity editor on the RTX 3060.

Translation consistency is not the same as complete view coverage.  Run
`validate_source_coverage.py` on translated smoke views before a full capture.
It rejects exact clear-color holes, dark low-chroma void clouds, and severe
splat blur.  A failed report means the recovered source cannot supervise the
full route; use a newly generated source world rather than lowering thresholds.

## Optional Hy-World 2.1 source-world acquisition

Tencent TokenHub can create a translated 3D source world from a public image.
The paid endpoint currently has a reference price of CNY 80 per scene.  It is
not called by the commands below unless the exact cost acknowledgement and an
environment-injected key are both present.

Free preflight (no network request):

```powershell
python Tools/JstReconstruction/tokenhub_hy_world.py preflight `
  --image-url https://PUBLIC-URL/panorama.png `
  --output E:\game\dev-gzj\JST-Multiview-Dataset\tokenhub_preflight.json
```

Paid submission is intentionally separate and must only be run after explicit
approval.  The key must be injected as `TOKENHUB_API_KEY` for the child process;
never put it in a command argument, script, log, or repository.

If `cred` is unavailable, dot-source `Set-TokenHubCredential.ps1`.  It prompts
without echoing and keeps the key only in the current PowerShell process.

After a successful task, `poll` and `download` retrieve the source SPZ, point
cloud, full and simplified collision meshes, spatial metadata, and SHA-256
manifest.  That SPZ is not accepted as the final result: its collision mesh is
used to build a new translated camera plan, its renderer supplies calibrated
RGB frames, and a new independent visual 3DGS is trained from those frames.

Normalize the downloaded collision mesh with the same RUB-to-Unity conversion
used by the SPZ renderer.  `position_info.json` supplies up, facing and center;
the resulting manifest records the exact shared transforms and hashes:

```powershell
python Tools/JstReconstruction/normalize_hy_world_source.py `
  --download-manifest E:\game\dev-gzj\JST-Multiview-Dataset\hy-world\download_manifest.json `
  --position-info E:\game\dev-gzj\JST-Multiview-Dataset\hy-world\position_info.json `
  --scene-spz E:\game\dev-gzj\JST-Multiview-Dataset\hy-world\scene.spz `
  --collision-mesh E:\game\dev-gzj\JST-Multiview-Dataset\hy-world\collision_simplified.ply `
  --output-mesh E:\game\dev-gzj\JST-Multiview-Dataset\hy-world\collision_normalized.glb `
  --output-manifest E:\game\dev-gzj\JST-Multiview-Dataset\hy-world\normalized_source.json
```

Then build the camera plan from `collision_normalized.glb` with
`--source-manifest normalized_source.json`.  The planner verifies both mesh and
SPZ hashes before approving the source.

In Unity, run `JST > Reconstruction > Capture Approved Source RGB > Smoke Test`
first.  The play-mode-only capture runner disables all saved-scene roots,
loads only the approved source SPZ, applies the recorded shared transform, and
renders fixed-intrinsic PNGs at the planned poses.  It never saves scene
changes.  A successful RGB capture remains `masks_pending`; training is still
blocked until water segmentation has produced and validated static-valid masks.

Water segmentation uses the real NVIDIA SegFormer-B5 ADE20K checkpoint, whose
published label map contains water, river, sea, swimming pool, waterfall,
fountain and lake.  Run the dataset mode against the RGB capture manifest.  It
writes dynamic masks, inverse static-valid masks, hashes, per-frame coverage,
and a review contact sheet; its result intentionally remains a candidate until
the visible water/solid boundaries have been reviewed.

`approve_water_masks.py` additionally verifies every file hash, binary mask,
exact static/dynamic complement, full planned-frame coverage, review-sheet
hash, and rejects implausible >=95% water masks.  Approval requires the exact
visual-review acknowledgement.  `materialize_nerfstudio_dataset.py` now refuses
to create a training dataset unless this approved manifest and its hashes are
present.

After mask review promotes the plan to `capture_validated`, run COLMAP feature
extraction with one fixed PINHOLE camera and the `masks_static` directory.  Then
`export_colmap_known_poses.py` reads image/camera IDs from that database and
writes a matching COLMAP text model from the calibrated OpenCV poses.  This
prevents image-ID drift before `point_triangulator`; it refuses unvalidated
plans, missing masks, dimension mismatches, non-orthonormal poses, or database
images that are not in the plan.

`train_visual_3dgs.py` is the final fail-closed training entry point.  It checks
the approved dataset and water manifests, CUDA availability, and refuses to run
while Unity is using the RTX 3060.  Its default mode only writes/prints a
reproducible command.  `--execute` runs Nerfstudio `splatfacto`, held-out
evaluation, Gaussian PLY export, and records hashes for configs, metrics, logs,
and the exported candidate.

Run the offline coordinate/hash/plan regression test with:

```powershell
python -m unittest Tools.JstReconstruction.test_reconstruction_tools
```

## Dataset training gate

After all RGB and static-valid mask files have been captured, set the plan
status to `capture_validated` only after visual review and set
`source.visual_source_status` to `approved_translation_consistent`.  Then run:

```powershell
python Tools/JstReconstruction/materialize_nerfstudio_dataset.py `
  E:\game\dev-gzj\JST-Multiview-Dataset\capture_plan.json
```

The converter rejects missing frames, wrong dimensions, invalid camera
matrices, unapproved sources, and station-level train/eval leakage.  It writes
Nerfstudio's `transforms.json` plus a SHA-256 dataset manifest.  River and
waterfall pixels must be excluded by the static-valid masks; they remain a
separate TrajectoryFlowNet-driven layer in Unity.
