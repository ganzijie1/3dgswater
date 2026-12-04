# JST-2 TrajectoryFlowNet integration contract

This file is the evidence gate for the JST-2 water path. A row marked
`not started`, `blocked`, or `approximation` prevents the Unity scene from
claiming a completed TrajectoryFlowNet integration.

| Requirement | Reference | Target artifact | Verification | Status |
| --- | --- | --- | --- | --- |
| Trajectory Block maps `(x0, y0, t0, tau)` through Fourier features and an FCNN to displacement | Paper equations 5, 6, 11, 12; official `Net1` | JST-specific Net1 checkpoint and Fourier matrix | Held-out trajectory relative L2 and Pearson correlation | implemented; river `y` L2 4.67%, waterfall `y` L2 1.88% |
| Flow Field Block maps `(x, y, t)` to streamfunction and pressure; velocity is the streamfunction curl | Paper equations 7, 8, 11, 13; official `Net2` | JST-specific Net2 checkpoint and Fourier matrix | Held-out velocity relative L2, RMSE, MAE, Pearson correlation | implemented; river 9.53%, waterfall 1.29%, wrong direction 0% |
| Net1 and Net2 are trained jointly with trajectory, velocity, compatibility, and Navier-Stokes losses | Paper equations 14-18; official training code | JST training script and loss log | All four finite losses present; no fallback path | implemented |
| Each different flow scenario is retrained | Paper discussion: scenario-specific retraining | Separate waterfall and river training data/checkpoints | Provenance manifest binds checkpoints to JST datasets | implemented; checkpoint SHA-256 recorded in exported manifest |
| Current paper method is two-dimensional | Paper limitations | Two explicit local 2D domains: waterfall `(x,y)` and river `(x,z)` | Domain transforms and limitations documented | implemented |
| Water/solid ownership is mutually exclusive | JST integrity contract | Source-panorama semantic masks plus visible-depth per-splat owners | Zero duplicate ownership, semantic leakage, and cross-owner edges | pass: 978,357 static/unowned, 10,067 waterfall, 60,152 river; duplicate ownership, outside-mask owners, and cross-owner edges all 0 |
| Waterfall transport is gravity-down and remains inside its silhouette | JST integrity contract | Image-derived boundary plus full-height TrajectoryFlowNet graph | Graph audit, 36-frame fixed-camera sequence, and camera-drag inspection | pass: non-downward edges 0; median optical-flow horizontal component -0.0006 px/frame and vertical component +0.0324 px/frame; no sky or cliff leakage |
| River transport is downstream, tangent to the surface, and cannot reverse | JST integrity contract | River model field plus downstream projection | No negative downstream edge and 36-frame continuity check | pass: backward edges 0; adjacent-frame luma change 1.622 with reset-spike ratio 1.093 |
| Gaussian density and source opacity remain unchanged | JST integrity contract | Fixed large-support waterfall sheet, compact texture-Gaussian advection, and river appearance transport | Packed source asset remains immutable; runtime transport weights are audited | implemented: source SPZ unchanged; large anisotropic sheet support fixed; opacity changes only for one invisible open-boundary source/sink transition frame |
| No visible reset, modulo phase, random phase, waves, diffusion, or hidden fallback | JST integrity contract | Persistent state with an open waterfall outlet and invisible per-Gaussian source reinjection | Graph audit plus 36-frame fixed-camera sequence | pass: waterfall spike ratio 1.257 and river spike ratio 1.093; no rendered outlet-to-inlet return edge or global reset front |

## Current rejected path

`Assets/Resources/TrajectoryFlowNet/cavity_velocity.bytes` is an authentic
export from the authors' lid-driven-cavity checkpoints, but it is not trained
on JST-2. It remains only as an archival asset and is not loaded or bound by
the runtime. The old shader mapping and finite-Gaussian position displacement
path have been removed from the active implementation.
