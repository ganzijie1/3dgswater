# JST-2 Dynamic Water

## Active path: TrajectoryFlowNet water simulation

The static environment and water appearance remain inside the original JST-2 SPZ v4 asset. There is no added river mesh, waterfall sheet, image plane, or transparent overlay.

- `segment_jst_waterfall.py` derives the irregular waterfall silhouette from the source panorama using a vertically coherent water seed and image-boundary segmentation. No hand-authored polygon, rectangle, or guessed boundary coordinates are used.
- The panorama mask is projected onto the SPZ and filtered to the visible depth layer. Hidden sky, cliff, and background splats on the same camera ray remain unowned.
- River ownership remains the previously accepted 125,405-record graph byte-for-byte. Waterfall and river ownership never overlap.
- The waterfall graph follows narrow full-height trajectories and uses TrajectoryFlowNet-predicted speed. Every non-inlet edge advances downward in the canonical view; lateral median drift is approximately zero.
- The waterfall is an open-outlet transport graph. Its 357 continuous inlet-source edges use only top-sheet appearance. Bottom impact foam is never recycled to the lip, so no white reset band can travel down the sheet.
- Gaussian positions, covariance, alpha, and source RGB remain unchanged. Only original source appearance is interpolated over the fixed graph, with an image-distance taper at the semantic edge.
- There is no modulo phase, random/Gaussian phase, sine/cosine wave, diffusion, gas, particle overlay, duplicate transparent surface, or Make It Flow runtime path.
- The exported graph and checkpoint provenance are stored under `Assets/Resources/TrajectoryFlowNet`.

The former Make It Flow experiment is archived outside Unity's `Assets` and `Packages` trees under `ResearchArchive/MakeItFlow`. It is not compiled, loaded, or rendered by this scene.
