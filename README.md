# Supercell Dynamics — CM1 Research Workbench

**Stage 1: a real-data viewer for Cloud Model 1 output.**  
This repository does not replace CM1 and does not generate synthetic storm fields. It reads CM1 NetCDF output and visualizes the fields produced by the numerical model.

## Why this architecture

- **Solver:** official NCAR/CM1 Fortran model (`cm1r22.0`).
- **Data contract:** CM1 NetCDF output; no invented internal solver.
- **Analysis UI:** Streamlit + xarray + Plotly.
- **Mobile workflow:** the UI can be deployed from GitHub to Streamlit Community Cloud; model computation should run separately on Linux/HPC/Colab and output NetCDF files.

## Current functionality

- Upload one or more CM1 NetCDF files.
- Inspect dimensions, coordinates and available variables.
- Select a variable and time.
- Plot a horizontal level or vertical cross-section.
- Render a 3-D isosurface for a selected field (downsampled for browser memory).
- Show basic diagnostics when recognizable fields are present (`w`, `dbz`, `vort`, `uh`, `buoyancy`).

The viewer deliberately does **not** infer a tornado, mesocyclone, or storm type from CAPE/SRH sliders. Those are environmental diagnostics, not substitutes for the model's resolved state.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy from a phone

1. Create a GitHub repository and upload the contents of this folder.
2. Open https://share.streamlit.io/ and connect that repository.
3. Select `app.py` as the entry point.
4. Open the deployed app on your phone and upload CM1 NetCDF output.

No API key is needed for the viewer. Streamlit hosting requires an account and has resource limits.

## CM1 solver

Use the official CM1 release and read its license before downloading:

- Official CM1 homepage: https://www2.mmm.ucar.edu/people/bryan/cm1/
- Current release download page: https://www2.mmm.ucar.edu/people/bryan/cm1/downloadcode.html
- CM1 user guide: https://cm1.readthedocs.io/en/latest/users_guide/
- CM1 namelist guide: https://cm1.readthedocs.io/en/latest/README.namelist/

As of 2026-12-05, the official CM1 homepage lists **cm1r22.0** (released 2026-09-21). Do not use the NCAR/CM1 GitHub `main` branch as proof of r22.0: the public repository page still describes the 21.1 code snapshot.

### Important r22.0 caveat

The r22.0 change notes state that **NetCDF-format restart files are currently broken**. This concerns restart files; it is not the same as ordinary model output. Use binary restart files unless the official release notes are updated. NetCDF output can be configured separately through `output_format=2`, provided the model is compiled with NetCDF support.

## Scientific limitations

This application is a visualization and diagnostics layer, not a numerical solver. It cannot create a valid CM1 run without CM1 executable output. It does not claim that a rendered isosurface is a validated tornado or that a radar-like field is an operational radar product.

## Suggested first experiment

Start from an official idealized supercell configuration included with the CM1 release, rather than inventing a namelist. Keep the original configuration under version control, make a separate experiment copy, and record:
- CM1 release and source revision
- compiler and compile flags
- namelist and sounding
- grid spacing and domain dimensions
- microphysics and turbulence schemes
- output cadence and enabled diagnostics

Only after a baseline case runs successfully should grid spacing, microphysics, or environmental sounding be changed.
