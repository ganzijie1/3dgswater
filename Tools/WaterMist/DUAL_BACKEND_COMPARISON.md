# JST water-mist dual-backend comparison

The Unity scene exposes three runtime choices on `JstWaterMist.Backend`:

- `0` / `Off`: no added dynamic mist volume.
- `1` / `GauSmokeCore`: continuous Gaussian velocity field, persistent
  Eulerian advection-diffusion-decay, Hodge pressure projection and
  Beer--Lambert volume rendering.
- `2` / `PhysGasFluidCore`: Monaghan cubic-spline SPH density/gradient,
  Position Based Fluids density constraints and artificial pressure,
  SPH surface normal, Lagrangian baroclinic vorticity and divergence telemetry;
  particle state is deposited into a continuous density volume and is never
  rendered as sprites or snowflakes.

Click the Game view before using the number keys. The same selector is exposed
in the `JstWaterMist` Inspector. Switching changes only the impact-mist solver;
the TrajectoryFlowNet river/waterfall asset, camera, source colors and scene
geometry are unchanged.

Both names deliberately include `Core`: these are independently verified
paper-core approximations. They are not the unreleased official PhysGasFluid
trainer/weights and not a trained sparse-view GauSmoke reconstruction.

Runtime evidence is logged as `JST_MIST_TELEMETRY`, including density mass,
visible cells, temporal density change, velocity change and the PhysGasFluid
SPH divergence loss.
