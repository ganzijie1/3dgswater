# JST-2 Dynamic Water

## Active path: TrajectoryFlowNet water simulation

The static environment and water appearance remain inside the original JST-2 SPZ v4 asset. There is no added river mesh, waterfall sheet, image plane, or transparent overlay.

- TrajectoryFlowNet deforms selected Gaussian centers and their covariance directly in the existing renderer, so water keeps the source depth sorting, opacity, color, and occlusion.
- A strict cyan/foam classifier is intersected with measured JST-local volumes: a thin river slab around `(0,-0.15,6.15)` and a narrow waterfall column around `(-4.55,3.5,7.65)`. Both tests must pass; rocks, banks, bridge, vegetation, sky, distant terrain, and water-colored pixels outside those 3D regions remain unchanged.
- The river follows a predominantly downstream trajectory; the waterfall follows a predominantly downward trajectory.
- In overlapping impact-pool cells, the waterfall mask has priority and remains gravity-downward until it fades, then hands off to the horizontal river field. Neural lateral turbulence is capped to three percent of the downward component.
- The deformation is single-pass, one-way TrajectoryFlowNet advection. Water Gaussians are spatially staggered when recycled; there is no sine-wave reverse stroke and no competing transparent copy.
- Gaussian centers stay source-anchored during camera interaction because sorting uses source positions. At rest, TrajectoryFlowNet center advection is tightly bounded and source covariance is preserved; this prevents both screen-space sliding and needle-like line artifacts.
- The selected Gaussians carry their original source colors along the bounded trajectory, while a low-amplitude travelling luminance/foam phase moves in the same learned direction. Geometry and water texture therefore advance together instead of looking like particles beneath a fixed image.
- The official TrajectoryFlowNet Net2 checkpoint supplies streamfunction-derived instantaneous velocity.
- The official TrajectoryFlowNet Net1 checkpoint supplies long-range trajectory velocity.
- Unity uploads both neural fields as a 64x64 RGBA-half texture and samples it in the Gaussian shader every rendered frame.

The included TrajectoryFlowNet author checkpoint is a verified lid-driven-cavity model, not a JST waterfall-trained model. The connection is therefore identified as official-model inference with a JST domain-adaptation layer. The exported field and provenance metadata are stored under `Assets/Resources/TrajectoryFlowNet`; they are not relabeled as native waterfall training data.

The former Make It Flow experiment is archived outside Unity's `Assets` and `Packages` trees under `ResearchArchive/MakeItFlow`. It is not compiled, loaded, or rendered by this scene.
