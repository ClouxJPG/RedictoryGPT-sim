# Redictory Dynamics — browser-native 3D convection model

The static browser app is `index.html` + `sim.js`. It performs the numerical integration locally using WebGPU compute shaders; no Python runtime, API key, application server, or remote compute service is used by the simulation.

## Run
Deploy the two files as static assets (for example with GitHub Pages or Vercel). WebGPU requires a compatible browser and a secure context (HTTPS or localhost).

## Numerical prototype
- 3D Cartesian grid: 48 × 40 × 32 cells, 250 m spacing.
- Incompressible Boussinesq momentum approximation.
- Semi-Lagrangian trilinear advection.
- Explicit viscous diffusion and buoyancy forcing.
- Jacobi pressure-Poisson iterations and velocity projection.
- Simplified warm-rain closure: vapour condensation, cloud-water autoconversion, rain evaporation and sedimentation.
- GPU compute on the visitor's device; WebGL2 ray-marched volume display.

This is a research prototype, **not CM1**, not an operational forecast, and not a validated severe-storm simulator. It omits ice microphysics, a complete thermodynamic equation of state, surface fluxes, turbulence closure, terrain, radiation and high-order numerics. The warm-bubble initialization is an initial perturbation, not a prescribed storm track. The cloud/rain field is not radar reflectivity.

## Numerical validation required
The solver has not yet been validated against a published benchmark. Before scientific interpretation, verify pressure-projection convergence, boundary conditions, mass/energy budgets, grid/time-step sensitivity and comparison with a reference case. Forty Jacobi iterations are a mobile-oriented starting point and may leave residual divergence.

## Legacy CM1 workflow
`app.py`, `requirements.txt` and the Colab notebook are retained as the earlier CM1 NetCDF viewer/workspace. They are separate from this browser-native solver. CM1 itself still requires a compiled Fortran executable and is not run in this browser app.
