from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xarray as xr

st.set_page_config(
    page_title="Supercell Dynamics",
    page_icon="🌩️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Manrope:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #080e14;
    color: #e5edf5;
    font-family: 'Manrope', sans-serif;
}
[data-testid="stSidebar"] {
    background: #0d1720;
    border-right: 1px solid #203443;
}
.block-container {
    padding-top: 1.5rem;
    max-width: 1600px;
}
h1,h2,h3 {
    font-family: 'Manrope', sans-serif;
    letter-spacing: -0.04em;
}
h1 { font-weight: 800; }
div[data-testid="stMetric"] {
    background: linear-gradient(145deg,#13232e,#0e1922);
    border: 1px solid #294454;
    border-radius: 12px;
    padding: 14px;
}
div[data-testid="stMetricLabel"] {
    color: #8da7b7;
}
div[data-testid="stMetricValue"] {
    color: #eaf5fb;
    font-family: 'IBM Plex Mono', monospace;
}
.stButton button {
    border-radius: 8px;
}
hr {
    border-color: #203443;
}
.header-line {
    display:flex;
    align-items:center;
    justify-content:space-between;
    border-bottom:1px solid #294454;
    padding-bottom:14px;
    margin-bottom:22px;
}
.brand {
    font-size: 13px;
    letter-spacing: .22em;
    color:#8dbbd0;
    font-weight:800;
}
.status {
    font-family:'IBM Plex Mono',monospace;
    font-size:11px;
    color:#80c8a4;
    border:1px solid #285743;
    background:#10251d;
    padding:6px 10px;
    border-radius:6px;
}
.panel {
    background:#101c26;
    border:1px solid #263d4d;
    border-radius:12px;
    padding:16px;
}
.muted {
    color:#8199a9;
    font-size:12px;
}
</style>
""", unsafe_allow_html=True)


def find_dim(dims, patterns):
    for pattern in patterns:
        for dim in dims:
            if re.search(pattern, dim, re.I):
                return dim
    return None


def get_coord(ds, dim):
    if dim in ds.coords:
        values = np.asarray(ds.coords[dim].values)
        if values.ndim == 1 and len(values) > 1:
            return values
    return np.arange(ds.sizes[dim])


def nice_name(name):
    names = {
        "w": "Вертикальная скорость",
        "u": "Ветер U",
        "v": "Ветер V",
        "dbz": "Радиолокационная отражаемость",
        "uh": "Updraft Helicity",
        "vort": "Завихрённость",
        "prs": "Давление",
        "th": "Потенциальная температура",
        "qv": "Водяной пар",
        "qc": "Облачная вода",
        "qr": "Дождевая вода",
        "qg": "Граупель",
        "qi": "Лёд",
        "qs": "Снег",
    }
    return names.get(name.lower(), name)


def open_files(uploaded):
    datasets = []
    for file in uploaded:
        try:
            ds = xr.open_dataset(
                io.BytesIO(file.getvalue()),
                engine="netcdf4"
            )
            datasets.append(ds.load())
            ds.close()
        except Exception as error:
            st.error(f"Ошибка чтения {file.name}: {error}")

    if not datasets:
        return None

    if len(datasets) == 1:
        return datasets[0]

    try:
        return xr.concat(
            datasets,
            dim="time",
            data_vars="minimal",
            coords="minimal",
            compat="override"
        )
    except Exception:
        st.warning(
            "Файлы не удалось объединить автоматически. "
            "Используется первый файл."
        )
        return datasets[0]


def get_var(ds, names):
    lookup = {name.lower(): name for name in ds.data_vars}
    for name in names:
        if name in lookup:
            return ds[lookup[name]]
    return None


# ---------------- HEADER ----------------

st.markdown("""
<div class="header-line">
    <div>
        <div class="brand">CLIMATE RESEARCH SYSTEMS</div>
        <div style="font-size:24px;font-weight:800;margin-top:5px">
            SUPERCELL DYNAMICS
        </div>
        <div class="muted">ЧИСЛЕННОЕ МОДЕЛИРОВАНИЕ И АНАЛИЗ КОНВЕКЦИИ</div>
    </div>
    <div class="status">● СИСТЕМА ГОТОВА</div>
</div>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## КОНСОЛЬ")
    st.caption("Управление исследованием")

    page = st.radio(
        "Раздел",
        [
            "Обзор",
            "Горизонтальный разрез",
            "Вертикальный разрез",
            "3D структура",
            "Переменные модели",
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### ИСТОЧНИК ДАННЫХ")

    uploaded = st.file_uploader(
        "Файлы CM1 NetCDF",
        type=["nc", "nc4", "cdf"],
        accept_multiple_files=True
    )

    st.divider()

    st.markdown("### О СИСТЕМЕ")
    st.caption("Движок: NCAR CM1")
    st.caption("Формат данных: NetCDF")
    st.caption("Визуализация: Plotly")
    st.caption("Физика: рассчитывается CM1")


# ---------------- EMPTY STATE ----------------

if not uploaded:
    st.markdown("## Исследовательская лаборатория")
    st.markdown(
        "Рабочая среда для изучения структуры и динамики "
        "глубокой конвекции."
    )

    st.markdown("")
    cols = st.columns(3)

    cards = [
        (
            "01 / ДИНАМИКА",
            "Вертикальные потоки, горизонтальная циркуляция, "
            "завихрённость и структура восходящего потока."
        ),
        (
            "02 / МИКРОФИЗИКА",
            "Облачная вода, дождь, лёд, снег и граупель "
            "из выходных полей численной модели."
        ),
        (
            "03 / РАДАР",
            "Анализ поля отражаемости и пространственной "
            "структуры гидрометеоров."
        ),
    ]

    for col, (title, description) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="panel" style="min-height:155px">
                    <div style="color:#76b9d4;font-size:12px;
                    font-weight:800;letter-spacing:.1em">
                    {title}</div>
                    <div style="margin-top:16px;font-size:14px;
                    line-height:1.6">{description}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("")
    st.info(
        "Загрузи выходные NetCDF-файлы CM1 через левую панель. "
        "Без них система не отображает искусственные поля шторма."
    )
    st.stop()


# ---------------- LOAD DATA ----------------

with st.spinner("Чтение выходных данных CM1..."):
    ds = open_files(uploaded)

if ds is None:
    st.error("Не удалось открыть файлы.")
    st.stop()

dims = list(ds.dims)

time_dim = find_dim(dims, [r"^time$", r"^t$"])
z_dim = find_dim(
    dims,
    [r"^zh$", r"^zf$", r"^z$", r"height", r"altitude", r"^nk$"]
)
y_dim = find_dim(dims, [r"^y$", r"^yh$", r"^j$", r"^ny$"])
x_dim = find_dim(dims, [r"^x$", r"^xh$", r"^i$", r"^nx$"])

if not x_dim or not y_dim:
    spatial = [d for d in dims if d != time_dim]
    if len(spatial) >= 2:
        y_dim, x_dim = spatial[-2], spatial[-1]

if not x_dim or not y_dim:
    st.error("Не удалось определить пространственные координаты.")
    st.stop()

variables = [
    name for name, da in ds.data_vars.items()
    if np.issubdtype(da.dtype, np.number)
    and da.ndim >= 2
]

if not variables:
    st.error("В файле нет числовых полей.")
    st.stop()

default = next(
    (
        name for name in variables
        if name.lower() in ["dbz", "w", "vort", "uh"]
    ),
    variables[0]
)

selected = st.sidebar.selectbox(
    "Анализируемая переменная",
    variables,
    index=variables.index(default),
    format_func=nice_name
)

da = ds[selected]

# ---------------- TIME ----------------

if time_dim and time_dim in da.dims:
    nt = da.sizes[time_dim]

    if nt > 1:
        time_index = st.sidebar.slider(
            "Временной кадр",
            0,
            nt - 1,
            0
        )
    else:
        time_index = 0

    da = da.isel({time_dim: time_index})

# Remove unrelated singleton dimensions.
for dim in list(da.dims):
    if dim not in {x_dim, y_dim, z_dim} and da.sizes[dim] == 1:
        da = da.isel({dim: 0})

if x_dim not in da.dims or y_dim not in da.dims:
    st.error(f"Неизвестная структура поля: {da.dims}")
    st.stop()

x = get_coord(ds, x_dim)
y = get_coord(ds, y_dim)
z = get_coord(ds, z_dim) if z_dim and z_dim in da.dims else None

# ---------------- DIAGNOSTICS ----------------

w = get_var(ds, ["w"])
dbz = get_var(ds, ["dbz"])
uh = get_var(ds, ["uh"])
vort = get_var(ds, ["vort", "zvort", "vorticity"])

def metric_value(field, absolute=False):
    if field is None:
        return None
    try:
        values = np.asarray(field.values)
        if absolute:
            values = np.abs(values)
        return float(np.nanmax(values))
    except Exception:
        return None


st.markdown("## СОСТОЯНИЕ МОДЕЛИ")

metrics = st.columns(4)

metric_data = [
    ("Макс. восходящий поток", metric_value(w), "м/с"),
    ("Макс. отражаемость", metric_value(dbz), "дБZ"),
    ("Макс. UH", metric_value(uh), "м²/с²"),
    ("Макс. |завихрённость|", metric_value(vort, True), "с⁻¹"),
]

for col, (label, value, unit) in zip(metrics, metric_data):
    with col:
        if value is None:
            st.metric(label, "Нет данных")
        else:
            st.metric(label, f"{value:.3f}", unit)


# ---------------- PLOT STYLE ----------------

def base_layout(fig, title, height=650):
    fig.update_layout(
        title=title,
        template="plotly_dark",
        height=height,
        paper_bgcolor="#080e14",
        plot_bgcolor="#0b151e",
        font=dict(
            family="Manrope",
            color="#dce8f0"
        ),
        margin=dict(l=20, r=20, t=65, b=20),
    )
    return fig


# ---------------- OVERVIEW ----------------

if page == "Обзор":
    st.markdown("## ОБЗОР ЭКСПЕРИМЕНТА")

    a, b = st.columns([1.5, 1])

    with a:
        st.markdown("### Выбранное поле")
        st.markdown(
            f'<div class="panel">'
            f'<div class="muted">ПЕРЕМЕННАЯ</div>'
            f'<div style="font-size:23px;font-weight:800">'
            f'{nice_name(selected)}</div>'
            f'<div class="muted" style="margin-top:10px">'
            f'Размерность: {dict(da.sizes)}</div>'
            f'<div class="muted">'
            f'Единицы: {da.attrs.get("units", "не указаны")}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    with b:
        st.markdown("### Сетка модели")
        st.json({
            "X": ds.sizes.get(x_dim),
            "Y": ds.sizes.get(y_dim),
            "Z": ds.sizes.get(z_dim) if z_dim else None,
            "Время": ds.sizes.get(time_dim) if time_dim else None,
        })

    st.markdown("### Быстрый горизонтальный просмотр")

    if z is not None:
        zi = st.slider(
            "Высота",
            0,
            len(z) - 1,
            len(z) // 2,
            key="overview_z"
        )
        field = da.isel({z_dim: zi})
    else:
        field = da

    field = field.transpose(y_dim, x_dim)

    fig = go.Figure(
        go.Heatmap(
            z=np.asarray(field.values),
            x=x,
            y=y,
            colorscale="Turbo",
            colorbar=dict(
                title=da.attrs.get("units", selected)
            ),
        )
    )

    fig.update_xaxes(title=x_dim)
    fig.update_yaxes(title=y_dim)

    st.plotly_chart(
        base_layout(fig, nice_name(selected)),
        use_container_width=True
    )


# ---------------- HORIZONTAL ----------------

elif page == "Горизонтальный разрез":
    st.markdown("## ГОРИЗОНТАЛЬНЫЙ РАЗРЕЗ")

    if z is not None:
        zi = st.slider(
            "Вертикальный уровень",
            0,
            len(z) - 1,
            len(z) // 2
        )
        field = da.isel({z_dim: zi})
        st.caption(f"Индекс уровня: {zi} · Координата: {z[zi]}")
    else:
        field = da

    field = field.transpose(y_dim, x_dim)

    fig = go.Figure(
        go.Heatmap(
            z=np.asarray(field.values),
            x=x,
            y=y,
            colorscale="Turbo",
            colorbar=dict(
                title=da.attrs.get("units", selected)
            ),
            hovertemplate=(
                "X: %{x}<br>Y: %{y}<br>"
                "Значение: %{z:.4f}<extra></extra>"
            )
        )
    )

    fig.update_xaxes(title=x_dim)
    fig.update_yaxes(title=y_dim)

    st.plotly_chart(
        base_layout(fig, nice_name(selected), 720),
        use_container_width=True
    )


# ---------------- VERTICAL ----------------

elif page == "Вертикальный разрез":
    st.markdown("## ВЕРТИКАЛЬНЫЙ РАЗРЕЗ")

    if z is None:
        st.warning("У выбранной переменной нет вертикальной координаты.")
        st.stop()

    orientation = st.radio(
        "Плоскость сечения",
        ["X–Z · фиксированный Y", "Y–Z · фиксированный X"],
        horizontal=True
    )

    if orientation.startswith("X"):
        yi = st.slider(
            "Индекс Y",
            0,
            da.sizes[y_dim] - 1,
            da.sizes[y_dim] // 2
        )
        section = da.isel({y_dim: yi}).transpose(z_dim, x_dim)
        xx = x
        yy = z
        xlabel = x_dim
    else:
        xi = st.slider(
            "Индекс X",
            0,
            da.sizes[x_dim] - 1,
            da.sizes[x_dim] // 2
        )
        section = da.isel({x_dim: xi}).transpose(z_dim, y_dim)
        xx = y
        yy = z
        xlabel = y_dim

    fig = go.Figure(
        go.Heatmap(
            z=np.asarray(section.values),
            x=xx,
            y=yy,
            colorscale="Turbo",
            colorbar=dict(
                title=da.attrs.get("units", selected)
            ),
        )
    )

    fig.update_xaxes(title=xlabel)
    fig.update_yaxes(title=z_dim)

    st.plotly_chart(
        base_layout(fig, "Вертикальная структура поля", 720),
        use_container_width=True
    )


# ---------------- 3D ----------------

elif page == "3D структура":
    st.markdown("## ТРЁХМЕРНАЯ СТРУКТУРА")

    if z is None:
        st.warning("Для 3D необходима вертикальная координата.")
        st.stop()

    stride = st.select_slider(
        "Детализация",
        options=[1, 2, 3, 4, 6],
        value=3
    )

    volume = da.transpose(z_dim, y_dim, x_dim).isel({
        z_dim: slice(None, None, stride),
        y_dim: slice(None, None, stride),
        x_dim: slice(None, None, stride),
    })

    values = np.asarray(volume.values, dtype=np.float32)
    finite = values[np.isfinite(values)]

    if finite.size == 0:
        st.error("Нет конечных значений.")
        st.stop()

    low = float(np.min(finite))
    high = float(np.max(finite))

    if low == high:
        st.warning("Поле постоянно — изоповерхность построить нельзя.")
        st.stop()

    threshold = st.slider(
        "Порог изоповерхности",
        min_value=low,
        max_value=high,
        value=low + (high - low) * 0.65
    )

    zz, yy, xx = np.meshgrid(
        z[::stride],
        y[::stride],
        x[::stride],
        indexing="ij"
    )

    fig = go.Figure(
        go.Isosurface(
            x=xx.ravel(),
            y=yy.ravel(),
            z=zz.ravel(),
            value=values.ravel(),
            isomin=threshold,
            isomax=high,
            surface_count=3,
            colorscale="Turbo",
            caps=dict(
                x_show=False,
                y_show=False,
                z_show=False
            ),
            colorbar=dict(
                title=da.attrs.get("units", selected)
            ),
        )
    )

    fig.update_layout(
        scene=dict(
            xaxis_title=x_dim,
            yaxis_title=y_dim,
            zaxis_title=z_dim,
            aspectmode="data"
        )
    )

    st.plotly_chart(
        base_layout(fig, "3D поле модели", 780),
        use_container_width=True
    )


# ---------------- INVENTORY ----------------

elif page == "Переменные модели":
    st.markdown("## ПЕРЕМЕННЫЕ МОДЕЛИ")

    rows = []

    for name, var in ds.data_vars.items():
        rows.append({
            "Переменная": name,
            "Описание": var.attrs.get("long_name", ""),
            "Единицы": var.attrs.get("units", ""),
            "Размерность": " × ".join(var.dims),
            "Размер": str(tuple(var.shape)),
        })

    table = pd.DataFrame(rows)

    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True
    )

    with st.expander("Метаданные эксперимента"):
        st.json({
            str(k): str(v)
            for k, v in ds.attrs.items()
        })


st.divider()

st.markdown(
    '<div style="display:flex;justify-content:space-between;'
    'color:#708999;font-size:11px;letter-spacing:.08em">'
    '<span>SUPERCELL DYNAMICS / RESEARCH WORKBENCH</span>'
    '<span>NCAR CM1 DATA POST-PROCESSING</span>'
    '</div>',
    unsafe_allow_html=True
) 
