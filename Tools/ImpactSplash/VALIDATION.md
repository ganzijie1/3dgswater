# Validation record

The generated `validation.json` is the machine-readable source of truth.
The accepted run used Unity 6000.6.10f1 and the project scene
`Assets/Scenes/JSTWorld.unity`.

- The source impact mask selected 2,662 existing waterfall Gaussians and no
  river or static owner.
- The local 3-D projected solve used 80 Poisson iterations; CFL was 0.656.
- The 3-D TrajectoryFlowNet export passed with visible-trajectory RMSE 0.01746
  and median vertical rise 0.13403 asset units.
- Runtime loaded 384 trajectories of 121 frames at 60 Hz.
- A 38-second Play Mode run observed 54--63 visible droplets while enabled.
- The F8-equivalent runtime switch produced zero visible droplets for two
  consecutive samples while the main Gaussian TrajectoryFlowNet stayed on.
- Re-enabling restored the droplets; two camera rotations and the remainder of
  the long run produced no fallback, reset, black block, or full-screen pass.
- `Logs/JstFlowAcceptance/impact-acceptance.json` reported `passed: true`.

The original `jst_appearance_transport.bytes` SHA-256 remained
`51e396c732e9ea0fe426f4d58e00ece67d27741b3bd4b20d275cf810baa790f7`.
