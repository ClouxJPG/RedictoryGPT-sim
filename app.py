from __future__ import annotations

import io
import re
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xarray as xr

st.set_page_config(
    page_title="Supercell Dynamics | Research Workbench",
    page_icon="🌩️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp { background: #0b1218; color: #e7eef3; }
[data-testid="stSidebar"] { background: #111d26; }
.block-container { padding-top: 1.2rem; }
h1,h2,h3 { letter-spacing: .02em; }
div[data-testid="stMetric"] {
  background: #13232e; border: 1px solid #2b4656;
  padding: 12px; border-radius: 10px;
}
.small-muted { color:#91a7b5; font-size: .82rem; }
</style>
""", unsafe_allow_html=True)

st.title("🌩️ SUPERCELL DYNAMICS")
st.caption("CM1 RESEARCH WORKBENCH · REAL MODEL OUTPUT ONLY")

with st.sidebar:
    st.header("DATA INPUT")
    files = st.file_uploader(
        "Upload CM1 NetCDF output",
        type=["nc", "nc4", "cdf"],
        accept_multiple_files=True,
        help="Upload one file or a sequence of CM1 output files. Large files may exceed hosting limits.",
    )
    st.divider()
    st.markdown("**Display mode**")
    view_mode = st.radio(
        "Visualization",
        ["Horizontal level", "Vertical cross-section", "3-D isosurface"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown(
        '<div class="small-muted">The viewer does not synthesize storm physics. '
        'Every plotted field comes from the uploaded model output.</div>',
        unsafe_allow_html=True,
    )

def find_dim(dims, patterns):
    for pattern in patterns:
        for dim in dims:
            if re.search(pattern, dim, re.I):
                return dim
    return None

def coord_values(ds, dim):
    if dim in ds.coords:
        values = np.asarray(ds.coords[dim].values)
        if values.ndim == 1 and len(values) > 1:
            return values
    return np.arange(ds.sizes[dim])

def pretty_name(name):
    aliases = {
        "w": "Vertical velocity (w)",
        "dbz": "Radar reflectivity (dBZ)",
        "uh": "Updraft helicity (UH)",
        "buoyancy": "Buoyancy",
        "vort": "Vorticity",
        "prs": "Pressure",
        "th": "Potential temperature (θ)",
        "qv": "Water vapor mixing ratio",
        "qc": "Cloud water mixing ratio",
        "qr": "Rainwater mixing ratio",
        "qg": "Graupel mixing ratio",
        "u": "U wind",
        "v": "V wind",
    }
    return aliases.get(name.lower(), name)

def open_uploaded(files):
    datasets = []
    errors = []
    for f in files:
        try:
            raw = f.getvalue()
            ds = xr.open_dataset(io.BytesIO(raw), engine="netcdf4")
            datasets.append(ds.load())
            ds.close()
        except Exception as exc:
            errors.append(f"{f.name}: {exc}")
    if errors:
        for err in errors:
            st.warning(f"Could not read {err}")
    if not datasets:
        return None
    if len(datasets) == 1:
        return datasets[0]
    try:
        return xr.concat(datasets, dim="time", data_vars="minimal", coords="minimal", compat="override")
    except Exception:
        st.info("Files could not be concatenated automatically; using the first readable file.")
        return datasets[0]

if not files:
    st.info("Upload CM1 NetCDF output to begin. No simulated or placeholder storm is shown.")
    st.subheader("Supported analysis fields")
    cols = st.columns(4)
    for col, title, detail in zip(
        cols,
        ["Dynamics", "Thermodynamics", "Microphysics", "Radar"],
        ["u, v, w, vorticity, UH", "θ, buoyancy, pressure", "qv, qc, qr, qi, qs, qg", "dBZ and composite reflectivity"],
    ):
        with col:
            st.markdown(f"**{title}**")
            st.caption(detail)
    st.stop()

with st.spinner("Reading model output..."):
    ds = open_uploaded(files)

if ds is None:
    st.error("No readable NetCDF dataset was found.")
    st.stop()

st.success(f"Loaded dataset · {len(ds.data_vars)} data variables · {dict(ds.sizes)}")

all_dims = list(ds.dims)
time_dim = find_dim(all_dims, [r"^time$", r"^t$"])
z_dim = find_dim(all_dims, [r"^zh$", r"^zf$", r"^z$", r"height", r"altitude", r"^nk$"])
y_dim = find_dim(all_dims, [r"^y$", r"^yh$", r"^j$", r"^ny$"])
x_dim = find_dim(all_dims, [r"^x$", r"^xh$", r"^i$", r"^nx$"])

if not x_dim or not y_dim:
    spatial = [d for d in all_dims if d != time_dim]
    if len(spatial) >= 2:
        y_dim, x_dim = spatial[-2], spatial[-1]

numeric_vars = [
    name for name, da in ds.data_vars.items()
    if np.issubdtype(da.dtype, np.number) and da.ndim >= 2
]
if not numeric_vars:
    st.error("No numeric gridded variables (2-D or higher) were found.")
    st.stop()

preferred = next(
    (v for v in ["dbz", "w", "buoyancy", "vort", "uh", "prs", "th"] if v in [x.lower() for x in numeric_vars]),
    numeric_vars[0],
)
default_var = next((v for v in numeric_vars if v.lower() == preferred), numeric_vars[0])

with st.sidebar:
    selected_var = st.selectbox(
        "Model variable",
        numeric_vars,
        index=numeric_vars.index(default_var),
        format_func=pretty_name,
    )

da = ds[selected_var]
if time_dim and time_dim in da.dims:
    nt = da.sizes[time_dim]
    if nt > 1:
        time_index = st.slider("Time index", 0, nt - 1, 0)
    else:
        time_index = 0
    da = da.isel({time_dim: time_index})

# Remove non-spatial singleton dimensions, then let user select other dimensions.
for dim in list(da.dims):
    if dim not in {x_dim, y_dim, z_dim} and da.sizes[dim] == 1:
        da = da.isel({dim: 0})

if x_dim not in da.dims or y_dim not in da.dims:
    st.error(f"Could not identify horizontal dimensions. Variable dimensions: {da.dims}")
    st.stop()

st.subheader(pretty_name(selected_var))
st.caption(f"Dimensions: {dict(da.sizes)} · Units: {da.attrs.get('units', 'not specified')}")

# Diagnostics from actual fields, when available.
def matching_var(candidates):
    lookup = {name.lower(): name for name in ds.data_vars}
    for c in candidates:
        if c in lookup:
            return ds[lookup[c]]
    return None

w_da = matching_var(["w", "wa"])
dbz_da = matching_var(["dbz", "cref"])
uh_da = matching_var(["uh"])
vort_da = matching_var(["vort", "zvort", "vorticity"])

mcols = st.columns(4)
for col, label, field, fmt in [
    (mcols[0], "Maximum updraft", w_da, "{:.2f}"),
    (mcols[1], "Maximum reflectivity", dbz_da, "{:.1f}"),
    (mcols[2], "Maximum UH", uh_da, "{:.2f}"),
    (mcols[3], "Maximum |vorticity|", vort_da, "{:.4f}"),
]:
    with col:
        if field is not None:
            try:
                value = float(np.nanmax(np.abs(field.values))) if label == "Maximum |vorticity|" else float(np.nanmax(field.values))
                st.metric(label, fmt.format(value), help=f"Source variable: {field.name}")
            except Exception:
                st.metric(label, "N/A")
        else:
            st.metric(label, "Not output")

xvals = coord_values(ds, x_dim)
yvals = coord_values(ds, y_dim)
zvals = coord_values(ds, z_dim) if z_dim and z_dim in da.dims else None

if view_mode == "Horizontal level":
    if zvals is not None:
        zidx = st.slider("Vertical level index", 0, len(zvals)-1, len(zvals)//2)
        field2d = da.isel({z_dim: zidx})
        zlabel = f"{zvals[zidx]} {ds[z_dim].attrs.get('units', '')}" if z_dim in ds.coords else str(zidx)
    else:
        field2d = da
        zlabel = "2-D field"
    field2d = field2d.transpose(y_dim, x_dim)
    values = np.asarray(field2d.values)
    fig = go.Figure(go.Heatmap(
        z=values, x=xvals, y=yvals, colorscale="Turbo",
        colorbar=dict(title=da.attrs.get("units", selected_var)),
        hovertemplate="x=%{x}<br>y=%{y}<br>value=%{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        template="plotly_dark", height=650,
        title=f"{pretty_name(selected_var)} · {zlabel}",
        xaxis_title=x_dim, yaxis_title=y_dim,
        paper_bgcolor="#0b1218", plot_bgcolor="#0b1218",
    )
    st.plotly_chart(fig, use_container_width=True)

elif view_mode == "Vertical cross-section":
    if zvals is None:
        st.warning("This variable has no recognized vertical dimension.")
    else:
        section_axis = st.radio("Section orientation", ["X–Z (fixed Y)", "Y–Z (fixed X)"], horizontal=True)
        if section_axis == "X–Z (fixed Y)":
            yi = st.slider("Y index", 0, da.sizes[y_dim]-1, da.sizes[y_dim]//2)
            section = da.isel({y_dim: yi}).transpose(z_dim, x_dim)
            xx = xvals
            yy = zvals
            x_title, y_title = x_dim, z_dim
        else:
            xi = st.slider("X index", 0, da.sizes[x_dim]-1, da.sizes[x_dim]//2)
            section = da.isel({x_dim: xi}).transpose(z_dim, y_dim)
            xx = yvals
            yy = zvals
            x_title, y_title = y_dim, z_dim
        fig = go.Figure(go.Heatmap(
            z=np.asarray(section.values), x=xx, y=yy,
            colorscale="Turbo",
            colorbar=dict(title=da.attrs.get("units", selected_var)),
        ))
        fig.update_layout(
            template="plotly_dark", height=650,
            title=f"Vertical section · {pretty_name(selected_var)}",
            xaxis_title=x_title, yaxis_title=y_title,
            paper_bgcolor="#0b1218", plot_bgcolor="#0b1218",
        )
        st.plotly_chart(fig, use_container_width=True)

else:
    if zvals is None:
        st.warning("3-D rendering requires a recognized vertical dimension.")
    else:
        stride = st.select_slider("3-D resolution (browser load)", options=[1, 2, 3, 4, 6], value=3)
        volume = da.transpose(z_dim, y_dim, x_dim).isel({
            z_dim: slice(None, None, stride),
            y_dim: slice(None, None, stride),
            x_dim: slice(None, None, stride),
        })
        arr = np.asarray(volume.values, dtype=np.float32)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            st.error("The selected variable contains no finite values.")
        else:
            lo, hi = float(np.nanmin(finite)), float(np.nanmax(finite))
            default_iso = lo + .65*(hi-lo)
            iso = st.slider("Isosurface threshold", min_value=lo, max_value=hi, value=default_iso)
            zz, yy, xx = np.meshgrid(
                zvals[::stride], yvals[::stride], xvals[::stride], indexing="ij"
            )
            fig = go.Figure(go.Isosurface(
                x=xx.ravel(), y=yy.ravel(), z=zz.ravel(),
                value=arr.ravel(),
                isomin=iso, isomax=hi,
                surface_count=3,
                colorscale="Turbo",
                caps=dict(x_show=False, y_show=False, z_show=False),
                colorbar=dict(title=da.attrs.get("units", selected_var)),
            ))
            fig.update_layout(
                template="plotly_dark", height=700,
                title=f"3-D isosurface · {pretty_name(selected_var)}",
                scene=dict(xaxis_title=x_dim, yaxis_title=y_dim, zaxis_title=z_dim),
                paper_bgcolor="#0b1218",
            )
            st.plotly_chart(fig, use_container_width=True)

with st.expander("Dataset metadata and variables"):
    st.write("Global attributes")
    st.json({k: str(v) for k, v in ds.attrs.items()})
    st.write("Variable inventory")
    inventory = []
    for name, var in ds.data_vars.items():
        inventory.append({
            "variable": name,
            "dimensions": " × ".join(var.dims),
            "shape": str(tuple(var.shape)),
            "units": var.attrs.get("units", ""),
            "long_name": var.attrs.get("long_name", ""),
        })
    st.dataframe(pd.DataFrame(inventory), use_container_width=True, hide_index=True)

st.caption("Supercell Dynamics is a post-processing interface. Interpret all diagnostics in the context of the CM1 configuration, grid spacing, physics schemes and model verification.")
