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
| Water/solid ownership is mutually exclusive | JST integrity contract | Source-image semantic mask plus visible-depth per-splat owners | Zero duplicate ownership and zero cross-owner edges | pass: 912,924 static/unowned, 10,247 waterfall, 125,405 river, duplicate/cross-owner edges 0 |
| Waterfall transport is gravity-down and remains inside its silhouette | JST integrity contract | Image-derived boundary plus full-height TrajectoryFlowNet graph | Fixed-camera sequence and projected-mask inspection | pass: backward edges 0; median horizontal flow approximately 0; median vertical flow downward in every valid interval |
| River transport is downstream, tangent to the surface, and cannot reverse | JST integrity contract | River model field plus downstream projection | No negative downstream velocity in exported field | pass: wrong-direction fraction and backward edges 0; texture moves while luma drift is 0.42% |
| Gaussian density and opacity remain unchanged | JST integrity contract | Appearance transport on fixed Gaussian geometry | Packed position/alpha checksums unchanged before/after | implemented: geometry displacement 0, opacity change 0 |
| No reset, modulo phase, random phase, waves, diffusion, or hidden fallback | JST integrity contract | Persistent appearance-advection state with open waterfall outlet | Graph audit plus fixed-camera frame sequence | pass: waterfall physical recycling edges 0; bottom impact appearance cannot return to inlet; no white reset band in acceptance frames |

## Current rejected path

`Assets/Resources/TrajectoryFlowNet/cavity_velocity.bytes` is an authentic
export from the authors' lid-driven-cavity checkpoints, but it is not trained
on JST-2. It remains only as an archival asset and is not loaded or bound by
the runtime. The old shader mapping and finite-Gaussian position displacement
path have been removed from the active implementation.
