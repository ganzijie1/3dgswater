# JST-2 static collision candidate

This pipeline derives a physics-only collision mesh from the original JST-2
SPZ. It does not replace or modify the rendered SPZ, TrajectoryFlowNet graph,
river, waterfall, scene, camera, or shaders.

## Pinned provenance

- Source: `Assets/JST/JST2_WaterfallWorld.spz`
- Source SHA-256: `007E865340E7070237253559F0DB841844CF8986E825AD2DEF49D1AC0966CB7C`
- Water ownership: `Assets/Resources/TrajectoryFlowNet/jst_appearance_transport.bytes`
- Tool: `@playcanvas/splat-transform` `3.13.1` (`6a750f9`)
- Blender: `5.2.2 LTS`
- Unity: `6000.6.10f1`

## Method

1. `filter-water.mjs` reads the SPZ and the existing per-Gaussian
   TrajectoryFlowNet ownership map. It keeps owner `0` and removes waterfall
   owner `1` and river owner `3`; no rectangular water boundary is guessed.
2. `splat-transform` applies the SPZ-to-Unity 180-degree X rotation, keeps the
   connected environment cluster, removes floaters, voxelizes at 0.20 m, and
   emits direct voxel faces.
3. `prepare_unity_collision.py` drops components below 200 faces, decimates to
   80,000 faces, and exports an FBX.
4. `JstCollisionCandidateValidator` imports the FBX in Unity, checks scale,
   orientation and complexity, bakes the static physics mesh, then writes a
   disabled collider-only prefab. It does not add the prefab to `JSTWorld`.

## Reproduction

From this directory:

```powershell
npm ci --ignore-scripts --no-audit --no-fund
node filter-water.mjs ../../Assets/JST/JST2_WaterfallWorld.spz ../../Assets/Resources/TrajectoryFlowNet/jst_appearance_transport.bytes Generated/jst2-solid-only.spz
npx splat-transform -g 0 Generated/jst2-solid-only.spz --rotate 180,0,0 --filter-cluster --seed-pos 0,0,0 --filter-floaters Generated/jst2-solid-runtime-unity.voxel.json --voxel-size 0.20 --voxel-opacity 0.18 --collision-mesh faces --overwrite --memory --no-tty
& 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe' --background --python prepare_unity_collision.py -- Generated/jst2-solid-runtime-unity.collision.glb ../../Assets/JST/Collision/JST2_StaticCollision_Candidate.fbx
```

Unity validation is run through
`JstCollisionCandidateValidator.ValidateFromCommandLine`.

## Accepted candidate

- Unity bounds: min `(-16.44, -0.40, -18.02)`, max `(17.00, 17.80, 15.20)`
- Unity size: `(33.44, 18.20, 33.22)` meters
- Triangles: `80,000`
- Vertices reported by Unity: `225,766`
- Prefab: `Assets/JST/Collision/JST2_StaticCollision_Candidate.prefab`
- Prefab state: inactive by default, no renderer, one non-convex MeshCollider

This is a candidate, not a final gameplay collider. It passed file, axis,
scale, import, complexity and physics-cooking gates. It has not yet passed an
in-scene traversal or raycast acceptance test, so it remains disabled and is
not referenced by the active scene.
