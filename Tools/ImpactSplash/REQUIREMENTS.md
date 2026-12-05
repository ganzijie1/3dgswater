# JST waterfall impact splash implementation contract

This subsystem is additive. It must never mutate the accepted river or
waterfall Gaussian ownership, transport map, source colours, camera, or scene
geometry. Disabling the subsystem must therefore reproduce the protected
TrajectoryFlowNet baseline exactly.

| Requirement | Source | Implementation artifact | Verification |
| --- | --- | --- | --- |
| The impact boundary is image-derived, not a guessed box | `JST-2-impact-semantic-mask.png` | `build_impact_splash.py` reprojects the mask onto the already validated Gaussian set | manifest records mask SHA-256 and selected Gaussian count |
| Falling water transfers momentum to a local incompressible liquid domain | splash derivation document, sections on FLIP/APIC and Hodge projection | 3-D staggered-grid gravity/impact forcing followed by a Poisson pressure solve and velocity projection | divergence before/after and CFL are recorded in the manifest |
| Splash droplets follow gravity and return below the pool surface | ballistic secondary phase after projected impact launch | fixed, deterministic trajectories with hidden source/sink samples below the surface | every visible trajectory has positive then negative vertical velocity and no visible wrap |
| TrajectoryFlowNet is part of the critical path | project integration contract | `train_impact_trajectoryflownet.py` learns trajectories and Eulerian velocity/pressure; Unity asset is exported from Net1 predictions | checkpoint and asset hashes plus validation errors are recorded |
| No random phase, reset, fog, diffusion, black blocks, or full-screen effect | JST integrity contract | deterministic seeds, persistent time, water-coloured instanced droplets only | source scan and 30-second capture; no `Random`, `Repeat`, smoke, fog, or screen-space pass |
| River and main waterfall remain unchanged | protected baseline | separate `JstImpactSplash` component and separate binary asset | byte hashes of the existing appearance map and semantic NPZ are checked before/after |
| One switch restores the baseline | user requirement | inspector/UI/F8 `Splash Enabled` switch | off state emits zero draw calls and leaves `GsplatTrajectoryFlow` enabled |
| Numerical failure restores the baseline automatically | user requirement | finite-value, bounds, frame-time and asset-integrity guards latch the splash off | injected malformed-asset test and runtime log token `JST_SPLASH_FALLBACK` |

The secondary droplets are not a replacement for the continuous Gaussian
waterfall or river. They are rendered only after liquid parcels leave the
impact surface with sufficient upward momentum.
