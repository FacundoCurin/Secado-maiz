"""
App Streamlit — Análisis de llenado y secado de maíz
Chazarreta et al. (2023) Agricultural and Forest Meteorology 334:109427
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import curve_fit, minimize_scalar
import urllib.request, json, warnings
from datetime import date, timedelta

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Secado de Maíz",
    page_icon="🌽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* ── Tipografía global reducida 10% ───────────────────────────────────── */
html, body, [class*="css"] {
    font-size: 90% !important;
}
/* ── Métricas ─────────────────────────────────────────────────────────── */
[data-testid="metric-container"] label {
    font-size: 0.8rem !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 1.7rem !important;
    font-weight: 700 !important;
}
[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-size: 0.9rem !important;
}
/* ── Botón principal "Analizar" ───────────────────────────────────────── */
section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2e7d32, #43a047);
    color: white;
    border: none;
    border-radius: 10px;
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    padding: 0.65rem 1rem;
    box-shadow: 0 4px 12px rgba(46,125,50,0.35);
    transition: transform 0.12s, box-shadow 0.12s;
    width: 100%;
}
section[data-testid="stSidebar"] div.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(46,125,50,0.45);
    background: linear-gradient(135deg, #1b5e20, #2e7d32);
}
section[data-testid="stSidebar"] div.stButton > button[kind="primary"]:active {
    transform: translateY(0px);
    box-shadow: 0 2px 6px rgba(46,125,50,0.3);
}
</style>
""", unsafe_allow_html=True)

# ── Constantes del modelo ─────────────────────────────────────────────────────
KPRE_B0, KPRE_SR, KPRE_VPD    = 0.01160,  0.000349,  0.002154
KPOST_B0, KPOST_SR, KPOST_VPD = -0.01292, 0.003514, -0.005203
K_CONST = 0.062
ME_A, ME_B, ME_C = 0.0001557, 45.5, 2.0

LOCALIDADES_PRED = {
    "Pergamino":     {"lat": -33.96, "lon": -60.57},
    "Balcarce":      {"lat": -37.83, "lon": -58.26},
    "Manfredi":      {"lat": -31.83, "lon": -63.77},
    "Paraná":        {"lat": -31.73, "lon": -60.53},
    "Marcos Juárez": {"lat": -32.70, "lon": -62.10},
}
COLORS = ["#2F5496", "#C55A11", "#375623", "#7030A0", "#BF0000", "#1F6B75"]

def hex_rgba(hex_color, alpha=0.13):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
    return f"rgba({r},{g},{b},{alpha})"

def vline_fecha(fig, x, color, label="", dash="dash"):
    """add_vline compatible con ejes de fecha en plotly antiguo."""
    xs = x.isoformat() if hasattr(x, "isoformat") else str(x)
    fig.add_shape(type="line", xref="x", yref="paper",
                  x0=xs, x1=xs, y0=0, y1=1,
                  line=dict(color=color, dash=dash, width=1.5))
    if label:
        fig.add_annotation(x=xs, y=1, yref="paper", text=label,
                           showarrow=False, xanchor="left",
                           font=dict(color=color, size=11),
                           bgcolor="white", opacity=0.8)


# ── Funciones ─────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def nasa_daily(lat, lon, start, end):
    url = (
        f"https://power.larc.nasa.gov/api/temporal/daily/point"
        f"?parameters=T2M,RH2M,ALLSKY_SFC_SW_DWN,PRECTOTCORR,WS2M"
        f"&community=AG&longitude={lon}&latitude={lat}"
        f"&start={start.strftime('%Y%m%d')}&end={end.strftime('%Y%m%d')}&format=JSON"
    )
    with urllib.request.urlopen(url, timeout=30) as r:
        raw = json.loads(r.read())["properties"]["parameter"]
    df = pd.DataFrame(raw)
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df = df.astype(float).replace(-999.0, np.nan)
    df.columns = ["T", "RH", "SR", "PP", "WS"]
    df["VPS"] = 0.611 * np.exp(17.27 * df["T"] / (df["T"] + 237.3))
    df["VPD"] = df["VPS"] * (1 - df["RH"] / 100)
    Me_db = (np.log(1 - df["RH"] / 100) / (-ME_A * (df["T"] + ME_B))) ** (1 / ME_C)
    df["Me"] = (Me_db / (100 + Me_db)).rolling(3, min_periods=1).mean()
    return df


@st.cache_data(show_spinner=False)
def nasa_climatologia(lat, lon):
    url = (
        f"https://power.larc.nasa.gov/api/temporal/climatology/point"
        f"?parameters=T2M,RH2M,ALLSKY_SFC_SW_DWN,PRECTOTCORR"
        f"&community=AG&longitude={lon}&latitude={lat}&format=JSON"
    )
    with urllib.request.urlopen(url, timeout=30) as r:
        raw = json.loads(r.read())["properties"]["parameter"]
    meses = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"]
    return pd.DataFrame({
        "Mes": meses,
        "T":   list(raw["T2M"].values())[:12],
        "RH":  list(raw["RH2M"].values())[:12],
        "SR":  list(raw["ALLSKY_SFC_SW_DWN"].values())[:12],
        "PP":  list(raw["PRECTOTCORR"].values())[:12],
    })


def calc_hg_p100(ph, ps, ng):
    ph, ps, ng = np.array(ph, float), np.array(ps, float), np.array(ng, float)
    hg   = np.where(ph > 0, (ph - ps) / ph, np.nan)
    p100 = np.where(ng > 0, ps / ng * 100 * 1000, np.nan)  # mg
    return hg, p100


def ajuste_lineal_plateau(dds, p100):
    """Modelo lineal-plateau: W = a + b*DDS para DDS < xc, W = plateau para DDS >= xc."""
    def lin_plat(x, a, b, xc):
        return np.where(x <= xc, a + b * x, a + b * xc)
    mask = np.isfinite(dds) & np.isfinite(p100)
    if mask.sum() < 4:
        return None, None, None, None
    x, y = dds[mask], p100[mask]
    try:
        xc0 = float(x[np.argmax(y)] * 0.85)
        b0  = float(y.max() / max(xc0, 1))
        p0  = [0.0, b0, xc0]
        popt, _ = curve_fit(
            lin_plat, x, y, p0=p0,
            bounds=([-y.max()*0.2, 0, x.min()], [y.max()*0.5, y.max(), x.max()+60]),
            maxfev=8000
        )
        x_fine = np.linspace(x.min(), x.max() + 30, 300)
        pred = lin_plat(x, *popt)
        r2 = 1 - np.sum((y - pred)**2) / np.sum((y - y.mean())**2)
        return popt, lin_plat(x_fine, *popt), x_fine, round(r2, 3)
    except Exception:
        return None, None, None, None


def calc_k(sr_pre, vpd_pre, sr_post, vpd_post):
    kpre  = max(KPRE_B0  + KPRE_SR  * sr_pre  + KPRE_VPD  * vpd_pre,  0.005)
    kpost = max(KPOST_B0 + KPOST_SR * sr_post + KPOST_VPD * vpd_post, 0.005)
    return kpre, kpost


def predecir_secado(kmpm, Me_serie, k, n=180):
    km, curva = kmpm, [kmpm]
    for me in list(Me_serie)[:n]:
        km = km - k * (km - me)
        curva.append(km)
    return np.array(curva)


def dias_a_meta(kmpm, Me_med, k, target):
    if kmpm <= target or Me_med >= target:
        return np.nan
    return -np.log((target - Me_med) / (kmpm - Me_med)) / k


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR — formulario de entrada
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("🌽 Datos del ensayo")

    with st.expander("📍 Identificación y localización", expanded=True):
        hibrido   = st.text_input("Híbrido", placeholder="Ej: NK979")
        localidad = st.text_input("Localidad", placeholder="Ej: Pergamino")
        provincia = st.text_input("Provincia", placeholder="Ej: Buenos Aires")
        col_lat, col_lon = st.columns(2)
        lat = col_lat.number_input("Latitud", value=-33.96, format="%.4f",
                                   help="Negativo para hemisferio Sur")
        lon = col_lon.number_input("Longitud", value=-60.57, format="%.4f",
                                   help="Negativo para oeste de Greenwich")

    with st.expander("📅 Fechas", expanded=True):
        fecha_siem    = st.date_input("Fecha de siembra",    value=date(2022, 12, 10))
        fecha_silking = st.date_input("Fecha de silking (R1)", value=date(2023, 2, 14))

    with st.expander("🧪 Muestreos", expanded=True):
        # ── Subir planilla ────────────────────────────────────────────────
        template_csv = "Fecha,PH (g),PS (g),NG\n2023-03-01,0.81,0.09,15\n2023-03-10,3.76,1.21,15\n"
        st.download_button("⬇️ Descargar template CSV", template_csv,
                           "template_muestreos.csv", "text/csv",
                           use_container_width=True, key="dl_tpl")

        archivo = st.file_uploader("Subir planilla (Excel o CSV)",
                                   type=["xlsx","xls","csv"], key="upload_muest")
        if archivo is not None:
            try:
                if archivo.name.endswith(".csv"):
                    df_up = pd.read_csv(archivo)
                else:
                    df_up = pd.read_excel(archivo)
                # normalizar nombres de columnas
                df_up.columns = [str(c).strip() for c in df_up.columns]
                col_map = {}
                for c in df_up.columns:
                    cl = c.lower()
                    if "fecha" in cl or "date" in cl:
                        col_map[c] = "Fecha"
                    elif cl in ("ph","ph (g)") or "humedo" in cl or "húmedo" in cl or "wet" in cl:
                        col_map[c] = "PH (g)"
                    elif cl in ("ps","ps (g)") or "seco" in cl or "dry" in cl:
                        col_map[c] = "PS (g)"
                    elif cl in ("ng","n granos","ngranos","granos","n") or "grain" in cl:
                        col_map[c] = "NG"
                df_up = df_up.rename(columns=col_map)
                cols_ok = [c for c in ["Fecha","PH (g)","PS (g)","NG"] if c in df_up.columns]
                df_up = df_up[cols_ok].dropna(how="all")
                if "Fecha" in df_up.columns:
                    df_up["Fecha"] = pd.to_datetime(df_up["Fecha"], dayfirst=True).dt.date
                if "NG" in df_up.columns:
                    df_up["NG"] = pd.to_numeric(df_up["NG"], errors="coerce").fillna(15).astype(int)
                for c in ["PH (g)","PS (g)"]:
                    if c in df_up.columns:
                        df_up[c] = pd.to_numeric(df_up[c], errors="coerce")
                st.session_state["tabla_upload"] = df_up
                st.success(f"✅ {len(df_up)} filas cargadas")
            except Exception as e:
                st.error(f"No se pudo leer el archivo: {e}")

        # ── Tabla editable ────────────────────────────────────────────────
        tabla_default = pd.DataFrame({
            "Fecha": [date(2023, 3, 1),  date(2023, 3, 10), date(2023, 3, 20),
                      date(2023, 3, 28), date(2023, 4, 12), date(2023, 5, 5),
                      date(2023, 6, 2),  date(2023, 6, 16), date(2023, 6, 30)],
            "PH (g)": [0.81, 3.76, 5.85, 6.13, 7.23, 7.74, 7.10, 4.93, 6.63],
            "PS (g)": [0.09, 1.21, 2.82, 3.43, 4.43, 5.25, 5.21, 4.14, 5.21],
            "NG":     [15] * 9,
        })
        tabla_init = st.session_state.get("tabla_upload", tabla_default)
        st.caption("**PH** = peso húmedo (g) · **PS** = peso seco (g) · **NG** = nº granos")
        muest_raw = st.data_editor(
            tabla_init,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "Fecha":   st.column_config.DateColumn("Fecha", format="DD/MM/YYYY"),
                "PH (g)":  st.column_config.NumberColumn("PH (g)",  format="%.4f", min_value=0),
                "PS (g)":  st.column_config.NumberColumn("PS (g)",  format="%.4f", min_value=0),
                "NG":      st.column_config.NumberColumn("NG",       format="%d",   min_value=1),
            },
            key="tabla_muest",
        )

    with st.expander("⚙️ Opciones del modelo", expanded=False):
        target_pct = st.number_input("Humedad objetivo de cosecha (%)", value=13.5,
                                      min_value=10.0, max_value=20.0, step=0.5)
        target_hg  = target_pct / 100
        dias_r6    = st.slider("Días estimados Silking → R6", 40, 90, 60,
                                help="Se usa cuando no hay muestreo exacto en R6")

    if st.button("▶ Analizar", type="primary", use_container_width=True):
        st.session_state["analizado"] = True

# ══════════════════════════════════════════════════════════════════════════════
#  PANTALLA INICIAL
# ══════════════════════════════════════════════════════════════════════════════
if not st.session_state.get("analizado", False):
    st.markdown(
        """
        ## Bienvenido al analizador de llenado y secado de maíz

        Esta herramienta aplica el modelo de **Chazarreta et al. (2023)** para:

        - 🌦️ Obtener y visualizar el clima de la campaña desde **NASA POWER**
        - 🌽 Ajustar la curva de **llenado de granos** (modelo lineal-plateau)
        - 💧 Predecir el **secado post-madurez fisiológica** con kpre y kpost
        - 🗺️ Estimar la **fecha de cosecha** para Pergamino, Balcarce y Manfredi

        ### ¿Cómo empezar?
        1. Completá el formulario en el **panel izquierdo** con los datos del ensayo
        2. Ingresá los muestreos en la tabla (fecha, peso húmedo, peso seco, nº granos)
        3. Presioná **▶ Analizar**

        ---
        *Modelo: Chazarreta et al. (2023) · Agric. Forest Meteorol. 334:109427*
        *Clima: NASA POWER (power.larc.nasa.gov)*
        """
    )
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
#  PROCESAMIENTO
# ══════════════════════════════════════════════════════════════════════════════

# Preparar tabla de muestreos
muest = muest_raw.copy().rename(columns={"PH (g)": "PH", "PS (g)": "PS"})
muest["Fecha"] = pd.to_datetime(muest["Fecha"])
muest[["PH","PS","NG"]] = muest[["PH","PS","NG"]].apply(pd.to_numeric, errors="coerce")
muest = muest.dropna(subset=["PH","PS","NG"]).copy()
muest = muest[muest["PH"] > 0].copy()
muest["DDS"]  = (muest["Fecha"] - pd.Timestamp(fecha_silking)).dt.days
muest["HG"], muest["P100"] = calc_hg_p100(muest["PH"], muest["PS"], muest["NG"])

if len(muest) < 2:
    st.error("Necesitás al menos 2 muestreos válidos. Verificá la tabla.")
    st.stop()

# R6 estimado
mask_desc = muest["HG"] < 0.60
if mask_desc.sum() > 0:
    idx_r6   = (muest.loc[mask_desc, "HG"] - 0.36).abs().idxmin()
    fecha_r6 = muest.loc[idx_r6, "Fecha"]
    kmpm_val = float(muest.loc[idx_r6, "HG"])
else:
    fecha_r6 = pd.Timestamp(fecha_silking) + timedelta(days=dias_r6)
    kmpm_val = 0.36

silking_ts = pd.Timestamp(fecha_silking)
siem_ts    = pd.Timestamp(fecha_siem)

# Descargar clima
with st.spinner("🌐 Descargando datos climáticos de NASA POWER..."):
    try:
        clima     = nasa_daily(lat, lon, fecha_siem, date.today())
        historico = nasa_climatologia(lat, lon)
        clima_ok  = True
    except Exception as e:
        st.error(f"Error conectando a NASA POWER: {e}")
        st.stop()

# GDD acumulado desde silking (Tb = 0 °C)
_gdd_diario = clima[clima.index >= silking_ts]["T"].clip(lower=0)
_gdd_acum   = _gdd_diario.cumsum()
muest["GDD"] = muest["Fecha"].map(_gdd_acum)  # °C·d desde silking

# Períodos climáticos
clima_pre  = clima[(clima.index >= silking_ts) & (clima.index <= fecha_r6)]
clima_post = clima[clima.index > fecha_r6]

sr_pre   = float(clima_pre["SR"].mean())  if len(clima_pre)  > 0 else 15.0
vpd_pre  = float(clima_pre["VPD"].mean()) if len(clima_pre)  > 0 else 0.8
sr_post  = float(clima_post["SR"].mean()) if len(clima_post) > 0 else 10.0
vpd_post = float(clima_post["VPD"].mean())if len(clima_post) > 0 else 0.4
Me_post  = clima_post["Me"].values if len(clima_post) > 0 else np.full(180, 0.10)
Me_mean  = float(np.nanmean(Me_post[:60])) if len(Me_post) > 0 else 0.10

kpre, kpost = calc_k(sr_pre, vpd_pre, sr_post, vpd_post)

# ══════════════════════════════════════════════════════════════════════════════
#  CABECERA DE RESULTADOS
# ══════════════════════════════════════════════════════════════════════════════
st.title(f"🌽 {hibrido}  ·  {localidad}{', ' + provincia if provincia else ''}")
st.caption(
    f"Siembra: **{fecha_siem.strftime('%d/%m/%Y')}**  ·  "
    f"Silking: **{fecha_silking.strftime('%d/%m/%Y')}**  ·  "
    f"R6 estimado: **{fecha_r6.strftime('%d/%m/%Y')}**  ·  "
    f"KMPM: **{kmpm_val:.3f}** ({kmpm_val*100:.1f}%)"
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🌦️ Clima", "🌽 Llenado de granos", "💧 Secado post-R6",
    "🗺️ Predicción por localidad", "📋 Desde humedad observada"
])

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — CLIMA
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Clima de la campaña vs. climatología histórica (~40 años)")

    # Métricas rápidas
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("T media campaña",   f"{clima['T'].mean():.1f} °C")
    c2.metric("HR media",          f"{clima['RH'].mean():.1f} %")
    c3.metric("Rad. solar media",  f"{clima['SR'].mean():.1f} MJ/m²/d")
    c4.metric("VPD medio",         f"{clima['VPD'].mean():.2f} kPa")
    c5.metric("Precip. acum.",     f"{clima['PP'].sum():.0f} mm")

    st.divider()
    st.markdown("#### Evolución diaria desde siembra")

    fig_ev = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        subplot_titles=("Temperatura (°C)", "Radiación solar (MJ/m²/d)",
                        "VPD (kPa)", "Precipitación (mm/d)"),
    )
    series = [("T","#2F5496"), ("SR","#C55A11"), ("VPD","#375623"), ("PP","#7030A0")]
    for row, (col_c, color) in enumerate(series, 1):
        fig_ev.add_trace(
            go.Scatter(x=clima.index, y=clima[col_c], mode="lines",
                       line=dict(color=color, width=1.5), name=col_c,
                       fill="tozeroy" if col_c != "PP" else None,
                       fillcolor=hex_rgba(color)),
            row=row, col=1
        )
    vline_fecha(fig_ev, silking_ts, "green",  "Silking")
    vline_fecha(fig_ev, fecha_r6,   "orange", "R6")
    fig_ev.update_layout(height=700, showlegend=False,
                          plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig_ev, width="stretch")

    # Comparación mensual vs histórico
    if historico is not None:
        st.markdown("#### Comparación mensual: campaña vs. histórico 40 años")
        clima["mes_num"] = clima.index.month
        camp_mes = clima.groupby("mes_num")[["T","SR","PP"]].mean().reset_index()
        meses_str = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"]
        camp_mes["Mes"] = camp_mes["mes_num"].apply(lambda x: meses_str[x-1])

        for var, titulo, color_hist, color_camp in [
            ("T",  "Temperatura media (°C)",       "#2F5496", "#C55A11"),
            ("SR", "Radiación solar (MJ/m²/d)",    "#7030A0", "#C55A11"),
            ("PP", "Precipitación (mm/d)",          "#375623", "#C55A11"),
        ]:
            fig_comp = go.Figure()
            fig_comp.add_trace(go.Bar(
                x=historico["Mes"], y=historico[var],
                name="Histórico (~40 años)",
                marker_color=color_hist, opacity=0.7
            ))
            fig_comp.add_trace(go.Scatter(
                x=camp_mes["Mes"], y=camp_mes[var],
                name="Campaña actual",
                mode="lines+markers",
                line=dict(color=color_camp, width=2.5),
                marker=dict(size=7)
            ))
            fig_comp.update_layout(
                title=titulo, height=320,
                plot_bgcolor="white", paper_bgcolor="white",
                legend=dict(x=0.01, y=0.99),
                margin=dict(t=40, b=30)
            )
            st.plotly_chart(fig_comp, width="stretch")

        st.caption("Fuente: NASA POWER · Climatología 1984–2023")

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — LLENADO
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Llenado de granos")

    gdd_ok = muest["GDD"].notna().sum() >= 4
    x_ll   = muest["GDD"].values.astype(float)  if gdd_ok else muest["DDS"].values.astype(float)
    x_label = "Tiempo térmico desde silking (GDD, °C·d)" if gdd_ok else "Días desde silking (DDS)"
    x_col   = "GDD" if gdd_ok else "DDS"

    popt, y_fit, x_fit, r2_fill = ajuste_lineal_plateau(x_ll, muest["P100"].values.astype(float))

    col_izq, col_der = st.columns([3, 2])

    with col_izq:
        st.markdown("#### Curva de llenado — Peso seco por grano (P100, mg)")
        if gdd_ok:
            st.caption("Eje X en tiempo térmico acumulado desde silking · Tb = 0 °C")
        fig_ll = go.Figure()
        fig_ll.add_trace(go.Scatter(
            x=muest[x_col], y=muest["P100"],
            mode="markers", name="Observado",
            marker=dict(color="#2F5496", size=10, line=dict(width=1.5, color="white"))
        ))
        if popt is not None:
            a_lp, b_lp, xc_lp = popt
            plateau_lp = a_lp + b_lp * xc_lp
            fig_ll.add_trace(go.Scatter(
                x=x_fit, y=y_fit, mode="lines",
                name=f"Lineal-plateau (R²={r2_fill})",
                line=dict(color="#C55A11", width=2.5)
            ))
            fig_ll.add_shape(type="line", xref="x", yref="paper",
                              x0=xc_lp, x1=xc_lp, y0=0, y1=1,
                              line=dict(color="gray", dash="dot", width=1.5))
            fig_ll.add_annotation(x=xc_lp, y=0.97, yref="paper",
                                   text=f"Plateau = {xc_lp:.0f} {'GDD' if gdd_ok else 'DDS'}",
                                   showarrow=False, xanchor="left",
                                   font=dict(color="gray", size=11),
                                   bgcolor="white", opacity=0.8)
        fig_ll.add_shape(type="line", xref="x", yref="paper",
                          x0=0, x1=0, y0=0, y1=1,
                          line=dict(color="green", dash="dash", width=1.5))
        fig_ll.add_annotation(x=0, y=0.97, yref="paper", text="Silking",
                               showarrow=False, xanchor="left",
                               font=dict(color="green", size=11),
                               bgcolor="white", opacity=0.8)
        fig_ll.update_layout(
            xaxis_title=x_label, yaxis_title="P100 (mg)", height=420,
            plot_bgcolor="white", paper_bgcolor="white",
            legend=dict(x=0.01, y=0.99)
        )
        st.plotly_chart(fig_ll, width="stretch")

        st.markdown("#### Evolución de la humedad del grano (%)")
        fig_hg = go.Figure()
        fig_hg.add_trace(go.Scatter(
            x=muest[x_col], y=muest["HG"] * 100,
            mode="lines+markers",
            line=dict(color="#375623", width=2.5),
            marker=dict(size=8, line=dict(width=1.5, color="white"))
        ))
        fig_hg.add_hline(y=36, line_dash="dot", line_color="orange", annotation_text="R6 ~36%")
        fig_hg.add_hline(y=target_pct, line_dash="dot", line_color="red",
                          annotation_text=f"Cosecha {target_pct}%")
        fig_hg.update_layout(
            xaxis_title=x_label, yaxis_title="Humedad (%)",
            height=320, plot_bgcolor="white", paper_bgcolor="white", showlegend=False
        )
        st.plotly_chart(fig_hg, width="stretch")

    with col_der:
        st.markdown("#### Parámetros — modelo lineal-plateau")
        if popt is not None:
            a_lp, b_lp, xc_lp = popt
            plateau_lp = a_lp + b_lp * xc_lp
            unidad = "°C·d" if gdd_ok else "d"
            st.metric("Peso plateau (P100 final)",      f"{plateau_lp:.1f} mg")
            st.metric("Tasa de llenado",                f"{b_lp:.3f} mg/grano/{unidad}")
            st.metric(f"GDD al plateau (madurez)" if gdd_ok else "DDS al plateau",
                      f"{xc_lp:.0f} {unidad}")
            st.metric("R² del ajuste",                  f"{r2_fill:.3f}")
            if gdd_ok:
                # estimar fecha de madurez buscando cuándo GDD acumulado supera xc_lp
                fecha_mad = _gdd_acum[_gdd_acum >= xc_lp].index.min()
                st.caption(
                    f"Intercepto: {a_lp:.2f} mg  ·  Tb = 0 °C  ·  "
                    f"Fecha estimada de madurez: "
                    f"**{fecha_mad.strftime('%d/%m/%Y') if not pd.isna(fecha_mad) else 'N/D'}**"
                )
        else:
            st.info("Se necesitan al menos 4 muestreos para ajustar la curva.")

        st.divider()
        st.markdown("#### Tabla de muestreos")
        cols_show = ["Fecha","DDS","GDD","PH","PS","NG","HG","P100"] if gdd_ok else ["Fecha","DDS","PH","PS","NG","HG","P100"]
        tabla_show = muest[cols_show].copy()
        tabla_show["HG (%)"]    = (tabla_show.pop("HG")  * 100).round(1)
        tabla_show["P100 (mg)"] = tabla_show.pop("P100").round(1)
        if gdd_ok:
            tabla_show["GDD"] = tabla_show["GDD"].round(0).astype("Int64")
            tabla_show.columns = ["Fecha","DDS","GDD (°C·d)","PH (g)","PS (g)","NG","HG (%)","P100 (mg)"]
        else:
            tabla_show.columns = ["Fecha","DDS","PH (g)","PS (g)","NG","HG (%)","P100 (mg)"]
        st.dataframe(tabla_show, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — SECADO POST-R6
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Secado post-madurez fisiológica (R6)")

    # Métricas del modelo
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("SR media pre-R6",   f"{sr_pre:.1f} MJ/m²/d",  help="Silking → R6")
    c2.metric("VPD medio pre-R6",  f"{vpd_pre:.2f} kPa",     help="Silking → R6")
    c3.metric("SR media post-R6",  f"{sr_post:.1f} MJ/m²/d", help="R6 → actualidad")
    c4.metric("VPD medio post-R6", f"{vpd_post:.2f} kPa",    help="R6 → actualidad")

    c5, c6, c7 = st.columns(3)
    c5.metric("kpre",        f"{kpre:.5f}")
    c6.metric("kpost",       f"{kpost:.5f}")
    c7.metric("k constante", f"{K_CONST:.3f}", help="Referencia Martinez-Feria et al. 2019")

    st.divider()

    # Curvas de secado
    curva_kpre  = predecir_secado(kmpm_val, Me_post, kpre)
    curva_kpost = predecir_secado(kmpm_val, Me_post, kpost)
    curva_kc    = predecir_secado(kmpm_val, np.full(200, 0.10), K_CONST)
    n_dias = min(len(curva_kpre), len(curva_kpost), len(curva_kc))
    fechas_sec = [fecha_r6 + timedelta(days=int(i)) for i in range(n_dias)]

    fig_sec = go.Figure()
    # Observados post-R6
    muest_post = muest[muest["Fecha"] >= fecha_r6]
    if len(muest_post) > 0:
        dias_obs = (muest_post["Fecha"] - fecha_r6).dt.days.values
        fig_sec.add_trace(go.Scatter(
            x=[fecha_r6 + timedelta(days=int(d)) for d in dias_obs],
            y=muest_post["HG"] * 100,
            mode="markers", name="Observado",
            marker=dict(color="black", size=11, symbol="circle-open",
                        line=dict(width=2.5, color="black"))
        ))
    for curva, nombre, color, dash in [
        (curva_kpre[:n_dias],  "kpre  (pre-R6 SR+VPD)",    COLORS[0], "solid"),
        (curva_kpost[:n_dias], "kpost (post-R6 SR+VPD)",   COLORS[1], "dash"),
        (curva_kc[:n_dias],    "k constante 0.062",         COLORS[4], "dot"),
    ]:
        fig_sec.add_trace(go.Scatter(
            x=fechas_sec, y=curva * 100, mode="lines", name=nombre,
            line=dict(color=color, width=2.5, dash=dash)
        ))
    fig_sec.add_hline(y=target_pct, line_dash="dash", line_color="red",
                       annotation_text=f"Cosecha ({target_pct}%)")
    vline_fecha(fig_sec, fecha_r6, "orange", "R6")
    fig_sec.update_layout(
        xaxis_title="Fecha", yaxis_title="Humedad del grano (%)",
        height=480, plot_bgcolor="white", paper_bgcolor="white",
        legend=dict(x=0.65, y=0.99)
    )
    st.plotly_chart(fig_sec, width="stretch")

    # Fechas de cosecha estimadas
    st.markdown("#### Fecha estimada de cosecha")
    c1, c2, c3 = st.columns(3)
    for col, k_v, k_name in zip(
        [c1, c2, c3],
        [kpre, kpost, K_CONST],
        ["kpre", "kpost", "k constante"]
    ):
        d = dias_a_meta(kmpm_val, Me_mean, k_v, target_hg)
        if not np.isnan(d):
            f_cos = fecha_r6 + timedelta(days=int(d))
            col.metric(f"Con {k_name}", f_cos.strftime("%d/%m/%Y"),
                       f"{int(d)} días desde R6")
        else:
            col.metric(f"Con {k_name}", "No converge")

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — PREDICCIÓN POR LOCALIDAD
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Predicción de secado por localidad")

    col_a, col_b = st.columns(2)
    with col_a:
        fecha_silk_p = st.date_input(
            "Fecha de silking (predicción)",
            value=fecha_silking, key="silk_p"
        )
        kmpm_p = st.number_input(
            "KMPM — Humedad en R6 (fracción)", value=float(round(kmpm_val, 3)),
            min_value=0.28, max_value=0.45, step=0.01, key="kmpm_p"
        )
    with col_b:
        dias_r6_p = st.slider(
            "Días Silking → R6 (estimado)", 40, 90, dias_r6, key="dias_r6_p"
        )
        locs_sel = st.multiselect(
            "Localidades a comparar",
            list(LOCALIDADES_PRED.keys()),
            default=["Pergamino", "Balcarce", "Manfredi"]
        )

    fecha_r6_p = fecha_silk_p + timedelta(days=dias_r6_p)
    st.info(f"R6 estimado: **{fecha_r6_p.strftime('%d/%m/%Y')}**")

    if st.button("🔄 Calcular predicción", type="primary", key="btn_pred"):
        fig_pred = go.Figure()
        tabla_pred = []
        errores_pred = []
        prog = st.progress(0, text="Descargando clima...")

        for i, loc in enumerate(locs_sel):
            loc_d = LOCALIDADES_PRED[loc]
            prog.progress((i + 1) / max(len(locs_sel), 1), text=f"Procesando {loc}...")
            try:
                cl_loc = nasa_daily(
                    loc_d["lat"], loc_d["lon"],
                    fecha_silk_p, fecha_r6_p + timedelta(days=160)
                )
            except Exception as e:
                errores_pred.append(f"{loc}: {e}")
                continue

            pre_loc  = cl_loc[(cl_loc.index >= pd.Timestamp(fecha_silk_p)) &
                               (cl_loc.index <= pd.Timestamp(fecha_r6_p))]
            post_loc = cl_loc[cl_loc.index > pd.Timestamp(fecha_r6_p)]

            sr_pre_l   = float(pre_loc["SR"].mean())   if len(pre_loc)  > 0 else 15.0
            vpd_pre_l  = float(pre_loc["VPD"].mean())  if len(pre_loc)  > 0 else 0.8
            sr_post_l  = float(post_loc["SR"].mean())  if len(post_loc) > 0 else 10.0
            vpd_post_l = float(post_loc["VPD"].mean()) if len(post_loc) > 0 else 0.4
            Me_loc     = post_loc["Me"].values if len(post_loc) > 0 else np.full(180, 0.10)
            Me_med_loc = float(np.nanmean(Me_loc[:60]))

            kpre_l, kpost_l = calc_k(sr_pre_l, vpd_pre_l, sr_post_l, vpd_post_l)
            curva_l  = predecir_secado(kmpm_p, Me_loc, kpre_l, n=160)
            fechas_l = [fecha_r6_p + timedelta(days=int(d)) for d in range(len(curva_l))]
            d_cos    = dias_a_meta(kmpm_p, Me_med_loc, kpre_l, target_hg)
            fecha_cos = (fecha_r6_p + timedelta(days=int(d_cos))
                         if not np.isnan(d_cos) else None)

            col_l = COLORS[i % len(COLORS)]
            fig_pred.add_trace(go.Scatter(
                x=fechas_l, y=curva_l * 100, mode="lines",
                name=f"{loc} (kpre={kpre_l:.4f})",
                line=dict(color=col_l, width=2.5)
            ))
            if fecha_cos:
                vline_fecha(fig_pred, pd.Timestamp(fecha_cos), col_l,
                            f"{loc} {fecha_cos.strftime('%d/%m')}", dash="dot")

            tabla_pred.append({
                "Localidad":            loc,
                "kpre":                 round(kpre_l, 5),
                "kpost":                round(kpost_l, 5),
                "SR pre-R6 (MJ/m²/d)": round(sr_pre_l, 2),
                "VPD pre-R6 (kPa)":    round(vpd_pre_l, 3),
                "Me media post-R6":     round(Me_med_loc, 4),
                "Días R6 → cosecha":    int(d_cos) if not np.isnan(d_cos) else "—",
                "Fecha cosecha est.":   fecha_cos.strftime("%d/%m/%Y") if fecha_cos else "—",
            })

        prog.empty()

        if errores_pred:
            for e in errores_pred:
                st.warning(f"⚠️ {e}")

        if tabla_pred:
            fig_pred.add_hline(y=target_pct, line_dash="dash", line_color="red",
                                annotation_text=f"Cosecha ({target_pct}%)")
            vline_fecha(fig_pred, pd.Timestamp(fecha_r6_p), "orange", "R6")
            fig_pred.update_layout(
                title=f"Silking: {fecha_silk_p.strftime('%d/%m/%Y')}  ·  R6: {fecha_r6_p.strftime('%d/%m/%Y')}",
                xaxis_title="Fecha", yaxis_title="Humedad del grano (%)",
                height=500, plot_bgcolor="white", paper_bgcolor="white",
                legend=dict(x=0.65, y=0.99)
            )
            st.session_state["tab4_fig"]   = fig_pred
            st.session_state["tab4_tabla"] = tabla_pred
            st.session_state["tab4_tpct"]  = target_pct

    # mostrar resultados guardados (persisten al cambiar de pestaña)
    if "tab4_fig" in st.session_state:
        st.plotly_chart(st.session_state["tab4_fig"], width="stretch")
        df_res = pd.DataFrame(st.session_state["tab4_tabla"])
        st.markdown("#### Resumen por localidad")
        st.dataframe(df_res, use_container_width=True, hide_index=True)
        csv = df_res.to_csv(index=False, encoding="utf-8-sig")
        st.download_button("⬇️ Descargar tabla CSV", csv.encode(),
                            "prediccion_localidades.csv", "text/csv",
                            key="dl_pred")

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 5 — PREDICCIÓN DESDE HUMEDAD OBSERVADA
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.subheader("Predicción desde humedad observada")
    st.markdown(
        "Ingresá una o más mediciones de humedad de grano post-R6 junto con datos "
        "climáticos (o elegí una localidad para obtenerlos de NASA POWER). "
        "El modelo ajusta **k** desde tus datos y proyecta hasta la humedad objetivo."
    )

    col5a, col5b = st.columns(2)
    with col5a:
        st.markdown("##### Mediciones de humedad post-R6")
        hum_default = pd.DataFrame({
            "Fecha":  [date(2023, 6, 2), date(2023, 6, 16), date(2023, 6, 30)],
            "HG (%)": [28.5, 22.1, 16.3],
        })
        hum_raw = st.data_editor(
            hum_default, num_rows="dynamic", use_container_width=True,
            column_config={
                "Fecha":   st.column_config.DateColumn("Fecha", format="DD/MM/YYYY"),
                "HG (%)": st.column_config.NumberColumn("HG (%)", format="%.1f",
                                                         min_value=5.0, max_value=60.0),
            }, key="hum5"
        )
        fecha_r6_5 = st.date_input("Fecha de R6 (inicio del secado)",
                                    value=fecha_r6.date() if hasattr(fecha_r6, "date") else fecha_r6,
                                    key="r6_5")
        kmpm_5 = st.number_input("HG en R6 — KMPM (%)", value=round(kmpm_val*100, 1),
                                   min_value=25.0, max_value=50.0, step=0.5, key="kmpm5") / 100

    with col5b:
        st.markdown("##### Clima para el período de secado")
        modo_clima5 = st.radio("Fuente de clima", ["NASA POWER (automático)", "Manual"], key="clim5")
        if modo_clima5 == "NASA POWER (automático)":
            loc5 = st.selectbox("Localidad", list(LOCALIDADES_PRED.keys()), key="loc5")
            lat5 = LOCALIDADES_PRED[loc5]["lat"]
            lon5 = LOCALIDADES_PRED[loc5]["lon"]
            sr5_manual  = None
            vpd5_manual = None
            Me5_manual  = None
        else:
            sr5_manual  = st.number_input("Radiación solar media (MJ/m²/d)", value=12.0,
                                           min_value=5.0, max_value=30.0, step=0.5, key="sr5")
            vpd5_manual = st.number_input("VPD medio (kPa)", value=0.5,
                                           min_value=0.1, max_value=3.0, step=0.05, key="vpd5")
            Me5_manual  = st.number_input("Humedad de equilibrio Me (fracción)", value=0.10,
                                           min_value=0.05, max_value=0.20, step=0.005,
                                           format="%.3f", key="me5")
            lat5, lon5, loc5 = None, None, "Manual"

        target5 = st.number_input("Humedad objetivo de cosecha (%)", value=13.5,
                                   min_value=10.0, max_value=20.0, step=0.5, key="tgt5")

    if st.button("🔄 Calcular desde observaciones", key="calc5"):

        hum_df = hum_raw.copy()
        hum_df["Fecha"]   = pd.to_datetime(hum_df["Fecha"])
        hum_df["HG_frac"] = hum_df["HG (%)"] / 100
        hum_df["DDS_r6"]  = (hum_df["Fecha"] - pd.Timestamp(fecha_r6_5)).dt.days
        hum_df = hum_df[hum_df["DDS_r6"] >= 0].dropna()

        if len(hum_df) < 2:
            st.error("Necesitás al menos 2 mediciones con fecha posterior a R6.")
            st.session_state.pop("tab5_res", None)
        else:
            # obtener clima
            if modo_clima5 == "NASA POWER (automático)":
                with st.spinner(f"Descargando clima de {loc5}..."):
                    try:
                        fin5     = pd.Timestamp(fecha_r6_5) + timedelta(days=150)
                        cl5      = nasa_daily(lat5, lon5, fecha_r6_5, fin5.date())
                        cl5_post = cl5[cl5.index > pd.Timestamp(fecha_r6_5)]
                        sr5_v    = float(cl5_post["SR"].mean())
                        vpd5_v   = float(cl5_post["VPD"].mean())
                        Me5_v    = float(cl5_post["Me"].mean())
                        Me5_serie = cl5_post["Me"].values
                    except Exception as e:
                        st.error(f"Error descargando clima: {e}")
                        st.session_state.pop("tab5_res", None)
                        st.rerun()
            else:
                sr5_v     = sr5_manual
                vpd5_v    = vpd5_manual
                Me5_v     = Me5_manual
                Me5_serie = np.full(180, Me5_manual)

            # ajustar k por minimización de RMSE
            def rmse_k(k_val):
                pred = [(kmpm_5 - Me5_v) * np.exp(-max(k_val,1e-6) * d) + Me5_v
                        for d in hum_df["DDS_r6"]]
                return np.mean((np.array(pred) - hum_df["HG_frac"].values)**2)

            res     = minimize_scalar(rmse_k, bounds=(0.001, 0.25), method="bounded")
            k_ajust = res.x
            rmse_val = np.sqrt(res.fun)

            kpre5, _ = calc_k(sr5_v, vpd5_v, sr5_v, vpd5_v)
            dias_max5 = 180
            curva_aj  = np.array([(kmpm_5 - Me5_v) * np.exp(-k_ajust * d) + Me5_v
                                   for d in range(dias_max5)])
            curva_mod = predecir_secado(kmpm_5, Me5_serie, kpre5, n=dias_max5)
            fechas5   = [pd.Timestamp(fecha_r6_5) + timedelta(days=d) for d in range(dias_max5)]

            def _dias_meta(k_v):
                if kmpm_5 <= target5/100 or Me5_v >= target5/100:
                    return np.nan
                return -np.log((target5/100 - Me5_v) / (kmpm_5 - Me5_v)) / k_v

            d_aj   = _dias_meta(k_ajust)
            d_mod  = _dias_meta(kpre5)
            f_aj   = pd.Timestamp(fecha_r6_5) + timedelta(days=int(d_aj))  if not np.isnan(d_aj)  else None
            f_mod  = pd.Timestamp(fecha_r6_5) + timedelta(days=int(d_mod)) if not np.isnan(d_mod) else None

            fig5 = go.Figure()
            fig5.add_trace(go.Scatter(
                x=[pd.Timestamp(fecha_r6_5) + timedelta(days=int(d)) for d in hum_df["DDS_r6"]],
                y=hum_df["HG (%)"], mode="markers", name="Observado",
                marker=dict(color="black", size=12, symbol="circle-open",
                            line=dict(width=2.5, color="black"))
            ))
            fig5.add_trace(go.Scatter(
                x=fechas5, y=curva_aj * 100, mode="lines",
                name=f"k ajustado = {k_ajust:.5f}",
                line=dict(color=COLORS[0], width=2.5)
            ))
            fig5.add_trace(go.Scatter(
                x=fechas5, y=curva_mod * 100, mode="lines",
                name=f"kpre modelo = {kpre5:.5f}",
                line=dict(color=COLORS[1], width=2.5, dash="dash")
            ))
            fig5.add_hline(y=target5, line_dash="dash", line_color="red",
                            annotation_text=f"Cosecha ({target5}%)")
            vline_fecha(fig5, pd.Timestamp(fecha_r6_5), "orange", "R6")
            if f_aj:
                vline_fecha(fig5, f_aj,  COLORS[0], f"k_aj {f_aj.strftime('%d/%m')}", "dot")
            if f_mod:
                vline_fecha(fig5, f_mod, COLORS[1], f"modelo {f_mod.strftime('%d/%m')}", "dot")
            fig5.update_layout(
                xaxis_title="Fecha", yaxis_title="Humedad del grano (%)",
                height=480, plot_bgcolor="white", paper_bgcolor="white",
                legend=dict(x=0.65, y=0.99)
            )

            st.session_state["tab5_res"] = dict(
                fig=fig5, k_ajust=k_ajust, rmse=rmse_val,
                kpre5=kpre5, f_aj=f_aj, f_mod=f_mod,
                d_aj=d_aj, d_mod=d_mod,
                sr=sr5_v, vpd=vpd5_v, Me=Me5_v, loc=loc5
            )

    # mostrar resultados guardados
    if "tab5_res" in st.session_state:
        r = st.session_state["tab5_res"]
        st.plotly_chart(r["fig"], width="stretch")
        ca, cb, cc, cd = st.columns(4)
        ca.metric("k ajustado",          f"{r['k_ajust']:.5f}")
        cb.metric("RMSE ajuste",         f"{r['rmse']*100:.2f} pp")
        cc.metric("Cosecha (k ajust.)",
                  r["f_aj"].strftime("%d/%m/%Y")  if r["f_aj"]  else "—",
                  f"{int(r['d_aj'])} días desde R6"  if r["f_aj"]  else "")
        cd.metric("Cosecha (modelo)",
                  r["f_mod"].strftime("%d/%m/%Y") if r["f_mod"] else "—",
                  f"{int(r['d_mod'])} días desde R6" if r["f_mod"] else "")
        st.caption(
            f"Me media: {r['Me']:.4f}  ·  SR: {r['sr']:.1f} MJ/m²/d  ·  "
            f"VPD: {r['vpd']:.2f} kPa  ·  Localidad: {r['loc']}"
        )

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Modelo: Chazarreta et al. (2023) Agric. Forest Meteorol. 334:109427  ·  "
    "Clima: NASA POWER (power.larc.nasa.gov)  ·  "
    "Desarrollado para UNNOBA – Tesis Facundo Castro"
)
