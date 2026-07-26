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

# ── Datos de validación — Chazarreta et al. (2023) ────────────────────────────
# Fuente: Modelo_Secado_Maiz.xlsx — hojas K_ajustados y Predicciones_HG
# Campaña 2022-23: Pergamino. Campaña 2023-24: Pergamino.
# kpre/kpost calculados con las ecuaciones del paper a partir del clima observado.
# k_obs ajustado minimizando RMSE entre HG predicho y observado (curva exponencial).
EJEMPLOS_PAPER = {
  "2022-23|NK979|Plot1": {"campania":"2022-23","hibrido":"NK979","plot":1,"silking":"2023-02-14","r6":"2023-04-12","kmpm":0.3869,"me_media":0.1089,"k_obs":0.01376,"sr_pre":19.53,"vpd_pre":1.523,"sr_post":10.2,"vpd_post":0.429,"obs_dias":[0,23,51,65,79],"obs_hg":[38.69,32.25,26.73,18.51,21.34]},
  "2022-23|PO 623 VYGR|Plot1": {"campania":"2022-23","hibrido":"PO 623 VYGR","plot":1,"silking":"2023-02-20","r6":"2023-05-02","kmpm":0.3025,"me_media":0.1125,"k_obs":0.01557,"sr_pre":17.45,"vpd_pre":1.288,"sr_post":9.27,"vpd_post":0.354,"obs_dias":[0,31,45,59,76,90,104],"obs_hg":[30.25,17.69,18.15,15.9,17.04,16.14,12.95]},
  "2022-23|DK72-20|Plot2": {"campania":"2022-23","hibrido":"DK72-20","plot":2,"silking":"2023-02-27","r6":"2023-05-02","kmpm":0.3639,"me_media":0.111,"k_obs":0.01305,"sr_pre":16.89,"vpd_pre":1.231,"sr_post":9.47,"vpd_post":0.366,"obs_dias":[0,31,45,59,76,90,104,118],"obs_hg":[36.39,28.18,25.36,22.85,19.75,17.18,14.28,13.95]},
  "2022-23|PO 623 VYGR|Plot2": {"campania":"2022-23","hibrido":"PO 623 VYGR","plot":2,"silking":"2023-02-09","r6":"2023-03-27","kmpm":0.377,"me_media":0.1045,"k_obs":0.03334,"sr_pre":21.39,"vpd_pre":1.935,"sr_post":12.03,"vpd_post":0.511,"obs_dias":[0,16,39,67,81],"obs_hg":[37.7,29.74,13.31,13.64,15.12]},
  "2022-23|Illinois 550|Plot3": {"campania":"2022-23","hibrido":"Illinois 550","plot":3,"silking":"2023-02-10","r6":"2023-03-28","kmpm":0.3271,"me_media":0.1046,"k_obs":0.03877,"sr_pre":21.29,"vpd_pre":1.898,"sr_post":11.93,"vpd_post":0.509,"obs_dias":[0,38,66,80],"obs_hg":[29.25,12.64,14.21,15.62]},
  "2022-23|NK979|Plot3": {"campania":"2022-23","hibrido":"NK979","plot":3,"silking":"2023-02-28","r6":"2023-06-02","kmpm":0.3281,"me_media":0.1114,"k_obs":0.01513,"sr_pre":14.6,"vpd_pre":0.95,"sr_post":9.12,"vpd_post":0.35,"obs_dias":[0,14,28,45,59,73,87],"obs_hg":[32.81,29.59,27.28,20.56,22.3,17.65,14.84]},
  "2022-23|Stine9820|Plot3": {"campania":"2022-23","hibrido":"Stine9820","plot":3,"silking":"2023-03-08","r6":"2023-06-02","kmpm":0.3525,"me_media":0.1114,"k_obs":0.01377,"sr_pre":13.8,"vpd_pre":0.798,"sr_post":9.12,"vpd_post":0.35,"obs_dias":[0,14,28,45,59,73,87],"obs_hg":[35.25,34.88,28.67,25.17,22.26,18.88,15.62]},
  "2022-23|Illinois 550|Plot4": {"campania":"2022-23","hibrido":"Illinois 550","plot":4,"silking":"2023-03-08","r6":"2023-04-21","kmpm":0.4019,"me_media":0.1109,"k_obs":0.01638,"sr_pre":16.62,"vpd_pre":1.097,"sr_post":9.57,"vpd_post":0.386,"obs_dias":[0,11,42,56,70,87,101,115],"obs_hg":[40.19,40.19,25.56,22.16,19.88,18.46,16.89,13.77]},
  "2022-23|Stine9734|Plot4": {"campania":"2022-23","hibrido":"Stine9734","plot":4,"silking":"2023-02-21","r6":"2023-05-02","kmpm":0.3458,"me_media":0.1125,"k_obs":0.02019,"sr_pre":17.3,"vpd_pre":1.282,"sr_post":9.27,"vpd_post":0.354,"obs_dias":[0,31,45,59,76,90,104],"obs_hg":[34.58,21.32,21.4,17.53,17.95,16.17,13.84]},
  "2022-23|Stine9741|Plot4": {"campania":"2022-23","hibrido":"Stine9741","plot":4,"silking":"2023-02-10","r6":"2023-04-12","kmpm":0.3785,"me_media":0.1089,"k_obs":0.02053,"sr_pre":19.87,"vpd_pre":1.6,"sr_post":10.2,"vpd_post":0.429,"obs_dias":[0,23,51,65,79],"obs_hg":[37.85,26.96,18.12,20.4,16.81]},
  "2022-23|NK979|Plot5": {"campania":"2022-23","hibrido":"NK979","plot":5,"silking":"2023-03-15","r6":"2023-06-16","kmpm":0.3624,"me_media":0.1114,"k_obs":0.0181,"sr_pre":12.52,"vpd_pre":0.581,"sr_post":9.12,"vpd_post":0.352,"obs_dias":[0,14,31,45,59,73],"obs_hg":[36.24,31.15,25.39,22.77,20.16,16.68]},
  "2022-23|Stine9820|Plot5": {"campania":"2022-23","hibrido":"Stine9820","plot":5,"silking":"2023-02-09","r6":"2023-05-02","kmpm":0.3622,"me_media":0.1125,"k_obs":0.02126,"sr_pre":18.41,"vpd_pre":1.386,"sr_post":9.27,"vpd_post":0.354,"obs_dias":[0,3,31,45,59,76,90,104],"obs_hg":[36.22,26.7,16.72,18.65,17.17,20.23,17.73,13.78]},
  "2022-23|Illinois 550|Plot6": {"campania":"2022-23","hibrido":"Illinois 550","plot":6,"silking":"2023-02-24","r6":"2023-04-12","kmpm":0.3746,"me_media":0.1099,"k_obs":0.02133,"sr_pre":18.84,"vpd_pre":1.516,"sr_post":9.88,"vpd_post":0.401,"obs_dias":[0,20,51,65,79,96,110,124],"obs_hg":[37.46,22.74,17.63,17.93,19.79,16.42,15.01,13.8]},
  "2022-23|Stine9734|Plot6": {"campania":"2022-23","hibrido":"Stine9734","plot":6,"silking":"2023-03-07","r6":"2023-03-27","kmpm":0.3932,"me_media":0.1085,"k_obs":0.0083,"sr_pre":18.36,"vpd_pre":1.694,"sr_post":10.64,"vpd_post":0.434,"obs_dias":[0,9,16,25,36,39,67,81,95,112,126,140],"obs_hg":[39.32,62.08,29.82,46.08,46.08,17.62,16.77,15.8,20.86,19.87,17.42,13.82]},
  "2022-23|DK72-20|Plot7": {"campania":"2022-23","hibrido":"DK72-20","plot":7,"silking":"2023-02-11","r6":"2023-03-28","kmpm":0.3701,"me_media":0.1046,"k_obs":0.01979,"sr_pre":21.14,"vpd_pre":1.875,"sr_post":11.93,"vpd_post":0.509,"obs_dias":[0,15,38,66,80],"obs_hg":[37.01,33.36,24.61,15.04,14.82]},
  "2022-23|Stine9741|Plot7": {"campania":"2022-23","hibrido":"Stine9741","plot":7,"silking":"2023-02-25","r6":"2023-06-02","kmpm":0.3612,"me_media":0.1114,"k_obs":0.02466,"sr_pre":14.95,"vpd_pre":0.985,"sr_post":9.12,"vpd_post":0.35,"obs_dias":[0,14,28,45,59,73,87],"obs_hg":[25.78,23.88,20.11,18.48,15.39,14.22,13.73]},
  "2022-23|NK979|Plot8": {"campania":"2022-23","hibrido":"NK979","plot":8,"silking":"2023-03-02","r6":"2023-06-02","kmpm":0.3677,"me_media":0.1114,"k_obs":0.01744,"sr_pre":14.44,"vpd_pre":0.912,"sr_post":9.12,"vpd_post":0.35,"obs_dias":[0,14,28,45,59,73,87],"obs_hg":[30.9,30.74,23.74,23.76,19.07,16.93,13.91]},
  "2022-23|PO 623 VYGR|Plot8": {"campania":"2022-23","hibrido":"PO 623 VYGR","plot":8,"silking":"2023-02-06","r6":"2023-03-27","kmpm":0.364,"me_media":0.1045,"k_obs":0.03112,"sr_pre":21.54,"vpd_pre":1.966,"sr_post":12.03,"vpd_post":0.511,"obs_dias":[0,16,39,67,81],"obs_hg":[36.4,28.72,14.82,13.98,14.35]},
  "2022-23|DK72-20|Plot9": {"campania":"2022-23","hibrido":"DK72-20","plot":9,"silking":"2023-02-27","r6":"2023-05-02","kmpm":0.3679,"me_media":0.1125,"k_obs":0.01576,"sr_pre":16.89,"vpd_pre":1.231,"sr_post":9.27,"vpd_post":0.354,"obs_dias":[0,31,45,59,76,90,104],"obs_hg":[36.79,27.08,22.21,19.82,21.84,18.98,14.61]},
  "2022-23|Stine9741|Plot9": {"campania":"2022-23","hibrido":"Stine9741","plot":9,"silking":"2023-02-10","r6":"2023-04-12","kmpm":0.3512,"me_media":0.1089,"k_obs":0.01872,"sr_pre":19.87,"vpd_pre":1.6,"sr_post":10.2,"vpd_post":0.429,"obs_dias":[0,23,51,65,79],"obs_hg":[35.12,27.1,18.28,20.04,16.04]},
  "2022-23|Stine9820|Plot9": {"campania":"2022-23","hibrido":"Stine9820","plot":9,"silking":"2023-03-07","r6":"2023-06-02","kmpm":0.3535,"me_media":0.1114,"k_obs":0.01632,"sr_pre":13.9,"vpd_pre":0.819,"sr_post":9.12,"vpd_post":0.35,"obs_dias":[0,14,28,45,59,73,87],"obs_hg":[35.35,33.57,27.85,23.89,21.29,16.7,13.93]},
  "2022-23|PO 623 VYGR|Plot10": {"campania":"2022-23","hibrido":"PO 623 VYGR","plot":10,"silking":"2023-02-20","r6":"2023-05-02","kmpm":0.3473,"me_media":0.1125,"k_obs":0.02031,"sr_pre":17.45,"vpd_pre":1.288,"sr_post":9.27,"vpd_post":0.354,"obs_dias":[0,31,45,59,76,90,104],"obs_hg":[34.73,15.3,16.58,14.85,16.68,15.32,13.53]},
  "2022-23|Stine9734|Plot10": {"campania":"2022-23","hibrido":"Stine9734","plot":10,"silking":"2023-02-08","r6":"2023-03-27","kmpm":0.3905,"me_media":0.1045,"k_obs":0.02281,"sr_pre":21.2,"vpd_pre":1.946,"sr_post":12.03,"vpd_post":0.511,"obs_dias":[0,16,39,67,81],"obs_hg":[39.04,31.57,21.21,16.02,15.79]},
  "2022-23|DK72-20|Plot11": {"campania":"2022-23","hibrido":"DK72-20","plot":11,"silking":"2023-03-10","r6":"2023-06-02","kmpm":0.3266,"me_media":0.1114,"k_obs":0.01616,"sr_pre":13.56,"vpd_pre":0.756,"sr_post":9.12,"vpd_post":0.35,"obs_dias":[0,14,28,45,59,73,87],"obs_hg":[32.66,31.55,24.32,23.73,20.26,15.59,14.33]},
  "2022-23|Illinois 550|Plot11": {"campania":"2022-23","hibrido":"Illinois 550","plot":11,"silking":"2023-02-25","r6":"2023-05-02","kmpm":0.3094,"me_media":0.1125,"k_obs":0.02227,"sr_pre":17.16,"vpd_pre":1.256,"sr_post":9.27,"vpd_post":0.354,"obs_dias":[0,31,45,59,76,90,104],"obs_hg":[30.94,18.09,19.43,15.3,17.43,15.19,13.13]},
  "2022-23|NK979|Plot11": {"campania":"2022-23","hibrido":"NK979","plot":11,"silking":"2023-02-13","r6":"2023-05-05","kmpm":0.3382,"me_media":0.1146,"k_obs":0.01728,"sr_pre":17.74,"vpd_pre":1.274,"sr_post":8.94,"vpd_post":0.341,"obs_dias":[0,28,42,56],"obs_hg":[33.82,25.91,19.15,22.41]},
  "2022-23|DK72-20|Plot12": {"campania":"2022-23","hibrido":"DK72-20","plot":12,"silking":"2023-02-12","r6":"2023-04-12","kmpm":0.3835,"me_media":0.1089,"k_obs":0.02395,"sr_pre":19.62,"vpd_pre":1.553,"sr_post":10.2,"vpd_post":0.429,"obs_dias":[0,23,51,65,79],"obs_hg":[38.35,25.21,18.62,18.21,15.42]},
  "2022-23|Stine9741|Plot12": {"campania":"2022-23","hibrido":"Stine9741","plot":12,"silking":"2023-03-11","r6":"2023-06-02","kmpm":0.3791,"me_media":0.1114,"k_obs":0.01796,"sr_pre":13.45,"vpd_pre":0.731,"sr_post":9.12,"vpd_post":0.35,"obs_dias":[0,14,28,45,59,73,87],"obs_hg":[37.91,33.29,27.51,25.03,20.99,17.12,14.34]},
  "2022-23|Stine9820|Plot12": {"campania":"2022-23","hibrido":"Stine9820","plot":12,"silking":"2023-02-24","r6":"2023-05-02","kmpm":0.3999,"me_media":0.1125,"k_obs":0.0165,"sr_pre":17.27,"vpd_pre":1.264,"sr_post":9.27,"vpd_post":0.354,"obs_dias":[0,31,45,59,76,90,104],"obs_hg":[39.99,29.17,25.4,21.38,21.53,16.52,14.99]},
  "2022-23|Illinois 550|Plot13": {"campania":"2022-23","hibrido":"Illinois 550","plot":13,"silking":"2023-03-08","r6":"2023-04-21","kmpm":0.4349,"me_media":0.1109,"k_obs":0.01833,"sr_pre":16.62,"vpd_pre":1.097,"sr_post":9.57,"vpd_post":0.386,"obs_dias":[0,11,42,56,70,87,101,115],"obs_hg":[43.49,43.49,25.69,22.71,18.77,18.63,15.65,12.96]},
  "2022-23|Stine9741|Plot13": {"campania":"2022-23","hibrido":"Stine9741","plot":13,"silking":"2023-02-25","r6":"2023-05-02","kmpm":0.3958,"me_media":0.1125,"k_obs":0.01705,"sr_pre":17.16,"vpd_pre":1.256,"sr_post":9.27,"vpd_post":0.354,"obs_dias":[0,31,45,59,76,90,104],"obs_hg":[39.58,27.15,25.4,22.98,19.9,16.59,13.8]},
  "2022-23|Stine9820|Plot13": {"campania":"2022-23","hibrido":"Stine9820","plot":13,"silking":"2023-02-08","r6":"2023-04-12","kmpm":0.3409,"me_media":0.1089,"k_obs":0.02053,"sr_pre":19.84,"vpd_pre":1.63,"sr_post":10.2,"vpd_post":0.429,"obs_dias":[0,23,51,65,79],"obs_hg":[34.09,27.22,14.9,20.07,15.14]},
  "2022-23|Illinois 550|Plot14": {"campania":"2022-23","hibrido":"Illinois 550","plot":14,"silking":"2023-02-09","r6":"2023-03-28","kmpm":0.3775,"me_media":0.1046,"k_obs":0.03316,"sr_pre":21.38,"vpd_pre":1.914,"sr_post":11.93,"vpd_post":0.509,"obs_dias":[0,15,38,66,80],"obs_hg":[28.17,27.32,15.78,14.08,15.82]},
  "2022-23|Stine9734|Plot14": {"campania":"2022-23","hibrido":"Stine9734","plot":14,"silking":"2023-03-07","r6":"2023-05-02","kmpm":0.36,"me_media":0.1125,"k_obs":0.01771,"sr_pre":15.93,"vpd_pre":1.047,"sr_post":9.27,"vpd_post":0.354,"obs_dias":[0,31,45,59,76,90,104],"obs_hg":[36.0,24.17,18.94,16.92,16.81,16.35,13.94]},
  "2023-24|7220|Plot1": {"campania":"2023-24","hibrido":"7220","plot":1,"silking":"2024-02-21","r6":"2024-04-24","kmpm":0.3755,"me_media":0.1177,"k_obs":0.01337,"sr_pre":15.74,"vpd_pre":0.578,"sr_post":9.48,"vpd_post":0.271,"obs_dias":[0,26,36,50,62,75,83],"obs_hg":[37.55,30.46,26.41,24.52,21.22,15.29,16.45]},
  "2023-24|9741|Plot2": {"campania":"2023-24","hibrido":"9741","plot":2,"silking":"2024-02-19","r6":"2024-05-30","kmpm":0.3685,"me_media":0.1179,"k_obs":0.02803,"sr_pre":13.89,"vpd_pre":0.482,"sr_post":9.06,"vpd_post":0.263,"obs_dias":[0,14,26,39,47],"obs_hg":[28.46,23.7,23.82,18.45,15.87]},
  "2023-24|9946|Plot3": {"campania":"2023-24","hibrido":"9946","plot":3,"silking":"2024-02-14","r6":"2024-04-18","kmpm":0.3614,"me_media":0.1166,"k_obs":0.01862,"sr_pre":17.21,"vpd_pre":0.643,"sr_post":10.92,"vpd_post":0.303,"obs_dias":[0,6,15,22,32],"obs_hg":[36.14,25.54,20.79,23.91,27.09]},
  "2023-24|979|Plot4": {"campania":"2023-24","hibrido":"979","plot":4,"silking":"2024-02-22","r6":"2024-03-27","kmpm":0.3628,"me_media":0.1164,"k_obs":0.005,"sr_pre":17.9,"vpd_pre":0.656,"sr_post":10.35,"vpd_post":0.316,"obs_dias":[0,8,14,22,28,54,64,78,90,103,111],"obs_hg":[36.28,50.02,53.11,44.16,42.43,35.48,32.09,28.0,27.33,23.01,18.47]},
  "2023-24|9820|Plot5": {"campania":"2023-24","hibrido":"9820","plot":5,"silking":"2024-03-01","r6":"2024-05-30","kmpm":0.3613,"me_media":0.1179,"k_obs":0.02892,"sr_pre":13.3,"vpd_pre":0.427,"sr_post":9.06,"vpd_post":0.263,"obs_dias":[0,14,26,39,47],"obs_hg":[27.73,20.3,22.54,19.88,16.67]},
  "2023-24|9734|Plot6": {"campania":"2023-24","hibrido":"9734","plot":6,"silking":"2024-02-29","r6":"2024-04-24","kmpm":0.3394,"me_media":0.1177,"k_obs":0.0141,"sr_pre":15.53,"vpd_pre":0.535,"sr_post":9.48,"vpd_post":0.271,"obs_dias":[0,9,16,26,36,50,62,75,83],"obs_hg":[33.94,32.41,30.33,39.01,22.52,21.26,19.18,13.59,15.05]},
  "2023-24|550|Plot8": {"campania":"2023-24","hibrido":"550","plot":8,"silking":"2024-03-04","r6":"2024-04-24","kmpm":0.3631,"me_media":0.1155,"k_obs":0.02434,"sr_pre":15.21,"vpd_pre":0.515,"sr_post":10.56,"vpd_post":0.302,"obs_dias":[0,9,16,26],"obs_hg":[29.75,24.66,24.47,26.26]},
  "2023-24|9734|Plot9": {"campania":"2023-24","hibrido":"9734","plot":9,"silking":"2024-02-29","r6":"2024-04-24","kmpm":0.3513,"me_media":0.1177,"k_obs":0.01568,"sr_pre":15.53,"vpd_pre":0.535,"sr_post":9.48,"vpd_post":0.271,"obs_dias":[0,26,36,50,62,75,83],"obs_hg":[35.13,25.25,21.85,20.71,17.9,17.11,13.54]},
  "2023-24|9820|Plot10": {"campania":"2023-24","hibrido":"9820","plot":10,"silking":"2024-02-19","r6":"2024-05-30","kmpm":0.371,"me_media":0.1179,"k_obs":0.03019,"sr_pre":13.89,"vpd_pre":0.482,"sr_post":9.06,"vpd_post":0.263,"obs_dias":[0,14,26,39,47],"obs_hg":[24.53,24.31,22.2,17.72,17.63]},
  "2023-24|9741|Plot11": {"campania":"2023-24","hibrido":"9741","plot":11,"silking":"2024-02-21","r6":"2024-05-20","kmpm":0.3366,"me_media":0.1188,"k_obs":0.01646,"sr_pre":14.23,"vpd_pre":0.497,"sr_post":9.02,"vpd_post":0.255,"obs_dias":[0,10,24,36,49,57],"obs_hg":[33.66,26.78,28.95,17.24,20.09,17.42]},
  "2023-24|622|Plot13": {"campania":"2023-24","hibrido":"622","plot":13,"silking":"2024-02-15","r6":"2024-04-18","kmpm":0.3783,"me_media":0.1162,"k_obs":0.0151,"sr_pre":17.02,"vpd_pre":0.643,"sr_post":10.66,"vpd_post":0.329,"obs_dias":[0,6,15,22],"obs_hg":[37.83,31.57,24.29,21.52]},
  "2023-24|7220|Plot14": {"campania":"2023-24","hibrido":"7220","plot":14,"silking":"2024-03-05","r6":"2024-05-20","kmpm":0.3597,"me_media":0.1188,"k_obs":0.02344,"sr_pre":13.48,"vpd_pre":0.433,"sr_post":9.02,"vpd_post":0.255,"obs_dias":[0,10,24,36,49,57],"obs_hg":[30.6,28.15,23.15,21.5,15.32,17.0]},
  "2023-24|550|Plot15": {"campania":"2023-24","hibrido":"550","plot":15,"silking":"2024-02-20","r6":"2024-05-03","kmpm":0.3662,"me_media":0.1173,"k_obs":0.03414,"sr_pre":15.14,"vpd_pre":0.561,"sr_post":10.98,"vpd_post":0.264,"obs_dias":[0,7,17],"obs_hg":[27.68,24.7,29.25]},
  "2023-24|979|Plot16": {"campania":"2023-24","hibrido":"979","plot":16,"silking":"2024-02-23","r6":"2024-05-20","kmpm":0.3594,"me_media":0.1188,"k_obs":0.00842,"sr_pre":14.02,"vpd_pre":0.472,"sr_post":9.02,"vpd_post":0.255,"obs_dias":[0,10,24,36,37,49,57],"obs_hg":[35.93,35.16,29.45,36.54,27.38,22.14,22.94]},
}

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

    with st.expander("📚 Ejemplo del paper — Chazarreta 2023", expanded=False):
        st.caption(
            "Cargá datos de un híbrido publicado en Chazarreta et al. (2023) "
            "en la pestaña **📋 Desde humedad observada** para verificar el modelo."
        )
        camps_disp = sorted(set(v["campania"] for v in EJEMPLOS_PAPER.values()))
        ej_camp_sel = st.selectbox("Campaña", camps_disp, key="ej_camp_sel")
        hibs_disp = sorted(set(
            v["hibrido"] for v in EJEMPLOS_PAPER.values()
            if v["campania"] == ej_camp_sel
        ))
        ej_hib_sel = st.selectbox("Híbrido", hibs_disp, key="ej_hib_sel")
        plots_disp = sorted([
            v["plot"] for v in EJEMPLOS_PAPER.values()
            if v["campania"] == ej_camp_sel and v["hibrido"] == ej_hib_sel
        ])
        ej_plot_sel = st.selectbox("Plot", [str(p) for p in plots_disp], key="ej_plot_sel")
        ej_key_sb = f"{ej_camp_sel}|{ej_hib_sel}|Plot{ej_plot_sel}"
        if ej_key_sb in EJEMPLOS_PAPER:
            ej_d = EJEMPLOS_PAPER[ej_key_sb]
            st.caption(
                f"Silking: **{ej_d['silking']}** · R6: **{ej_d['r6']}** · "
                f"KMPM: **{ej_d['kmpm']*100:.1f}%** · k obs: **{ej_d['k_obs']:.5f}**"
            )
            if st.button("📥 Cargar en Tab 5", use_container_width=True, key="btn_ej"):
                r6_ej = pd.to_datetime(ej_d["r6"]).date()
                hum_ej = pd.DataFrame({
                    "Fecha":  [r6_ej + timedelta(days=int(d)) for d in ej_d["obs_dias"]],
                    "HG (%)": ej_d["obs_hg"],
                })
                st.session_state["ej_hum_df"]    = hum_ej
                st.session_state["ej_r6"]         = r6_ej
                st.session_state["ej_kmpm"]       = round(ej_d["kmpm"] * 100, 1)
                st.session_state["ej_counter"]    = st.session_state.get("ej_counter", 0) + 1
                st.session_state["ej_loaded_key"] = ej_key_sb
                st.success(f"✅ {ej_d['hibrido']} Plot {ej_d['plot']} cargado")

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

    # Si se cargó un ejemplo del paper, mostrarlo
    if "ej_loaded_key" in st.session_state:
        ej_lk = st.session_state["ej_loaded_key"]
        st.info(
            f"📚 Ejemplo cargado: **{ej_lk.replace('|', ' · ')}** "
            f"(Chazarreta et al. 2023, Pergamino) — "
            f"podés editar los datos o limpiarlos con el botón ↓"
        )
        if st.button("🗑 Limpiar ejemplo", key="btn_clear_ej"):
            for k in ["ej_hum_df","ej_r6","ej_kmpm","ej_loaded_key"]:
                st.session_state.pop(k, None)
            st.rerun()

    col5a, col5b = st.columns(2)
    with col5a:
        st.markdown("##### Mediciones de humedad post-R6")
        hum_default = pd.DataFrame({
            "Fecha":  [date(2023, 6, 2), date(2023, 6, 16), date(2023, 6, 30)],
            "HG (%)": [28.5, 22.1, 16.3],
        })
        hum_init = st.session_state.get("ej_hum_df", hum_default)
        ej_count = st.session_state.get("ej_counter", 0)
        hum_raw = st.data_editor(
            hum_init, num_rows="dynamic", use_container_width=True,
            column_config={
                "Fecha":   st.column_config.DateColumn("Fecha", format="DD/MM/YYYY"),
                "HG (%)": st.column_config.NumberColumn("HG (%)", format="%.1f",
                                                         min_value=5.0, max_value=60.0),
            }, key=f"hum5_{ej_count}"
        )
        _r6_default = st.session_state.get(
            "ej_r6", fecha_r6.date() if hasattr(fecha_r6, "date") else fecha_r6
        )
        fecha_r6_5 = st.date_input("Fecha de R6 (inicio del secado)",
                                    value=_r6_default, key="r6_5")
        _kmpm_default = st.session_state.get("ej_kmpm", round(kmpm_val*100, 1))
        kmpm_5 = st.number_input("HG en R6 — KMPM (%)", value=float(_kmpm_default),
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

    # ── Validación con datos del paper ────────────────────────────────────────
    st.divider()
    with st.expander("🔬 Validación con datos de Chazarreta et al. (2023)", expanded=False):
        st.markdown(
            """
            Compará las predicciones del modelo contra datos reales publicados en
            **Chazarreta et al. (2023)**. Se grafican cuatro curvas:

            | Curva | Descripción |
            |-------|-------------|
            | **k obs** | k ajustado a los datos observados de ese híbrido (RMSE mínimo) |
            | **kpre** | k calculado con el clima silking→R6 (ecuación del paper) |
            | **kpost** | k calculado con el clima R6→cosecha (ecuación del paper) |
            | **k cte** | k constante = 0.062 (referencia) |

            La **Me media** usada es el promedio del período post-R6 del ensayo original.
            Un buen modelo debería tener kpre o kpost cercano a k obs.
            """
        )

        camps_v = sorted(set(v["campania"] for v in EJEMPLOS_PAPER.values()))
        col_v1, col_v2, col_v3 = st.columns(3)
        ej_camp_v = col_v1.selectbox("Campaña", camps_v, key="ej_camp_v")
        hibs_v = sorted(set(
            v["hibrido"] for v in EJEMPLOS_PAPER.values()
            if v["campania"] == ej_camp_v
        ))
        ej_hib_v  = col_v2.selectbox("Híbrido", hibs_v, key="ej_hib_v")
        plots_v = sorted([
            v["plot"] for v in EJEMPLOS_PAPER.values()
            if v["campania"] == ej_camp_v and v["hibrido"] == ej_hib_v
        ])
        ej_plot_v = col_v3.selectbox("Plot", [str(p) for p in plots_v], key="ej_plot_v")

        vk = f"{ej_camp_v}|{ej_hib_v}|Plot{ej_plot_v}"
        if vk in EJEMPLOS_PAPER:
            ej = EJEMPLOS_PAPER[vk]
            dias_obs_v  = ej["obs_dias"]
            hg_obs_v    = ej["obs_hg"]
            kmpm_ej     = ej["kmpm"]
            Me_ej       = ej["me_media"]
            k_obs_ej    = ej["k_obs"]
            n_dias_v    = max(dias_obs_v) + 40
            dias_rng    = list(range(n_dias_v))

            # k obs (ajuste original del paper)
            curva_kobs_v = [(kmpm_ej - Me_ej) * np.exp(-k_obs_ej * d) + Me_ej
                             for d in dias_rng]
            # kpre y kpost calculados con las variables climáticas del paper
            kpre_ej, kpost_ej = calc_k(ej["sr_pre"], ej["vpd_pre"],
                                         ej["sr_post"], ej["vpd_post"])
            Me_arr_v          = np.full(n_dias_v, Me_ej)
            curva_kpre_v  = predecir_secado(kmpm_ej, Me_arr_v, kpre_ej,  n=n_dias_v)
            curva_kpost_v = predecir_secado(kmpm_ej, Me_arr_v, kpost_ej, n=n_dias_v)
            curva_kc_v    = predecir_secado(kmpm_ej, np.full(n_dias_v, 0.10),
                                             K_CONST, n=n_dias_v)

            fig_val = go.Figure()
            fig_val.add_trace(go.Scatter(
                x=dias_obs_v, y=hg_obs_v, mode="markers",
                name="Observado (paper)",
                marker=dict(color="black", size=12, symbol="circle-open",
                            line=dict(width=2.5, color="black"))
            ))
            fig_val.add_trace(go.Scatter(
                x=dias_rng, y=[c * 100 for c in curva_kobs_v], mode="lines",
                name=f"k obs = {k_obs_ej:.5f}",
                line=dict(color=COLORS[0], width=2.5)
            ))
            fig_val.add_trace(go.Scatter(
                x=dias_rng, y=curva_kpre_v[:n_dias_v] * 100, mode="lines",
                name=f"kpre = {kpre_ej:.5f}",
                line=dict(color=COLORS[1], width=2.5, dash="dash")
            ))
            fig_val.add_trace(go.Scatter(
                x=dias_rng, y=curva_kpost_v[:n_dias_v] * 100, mode="lines",
                name=f"kpost = {kpost_ej:.5f}",
                line=dict(color=COLORS[2], width=2.5, dash="dot")
            ))
            fig_val.add_trace(go.Scatter(
                x=dias_rng, y=curva_kc_v[:n_dias_v] * 100, mode="lines",
                name=f"k cte = {K_CONST:.3f}",
                line=dict(color=COLORS[4], width=1.5, dash="dashdot")
            ))
            fig_val.update_layout(
                title=(
                    f"{ej['hibrido']} – Plot {ej['plot']} – {ej['campania']}  ·  "
                    f"R6: {ej['r6']}  ·  KMPM: {kmpm_ej*100:.1f}%  ·  "
                    f"Me media: {Me_ej*100:.1f}%"
                ),
                xaxis_title="Días post-R6",
                yaxis_title="Humedad del grano (%)",
                height=450, plot_bgcolor="white", paper_bgcolor="white",
                legend=dict(x=0.55, y=0.99)
            )
            st.plotly_chart(fig_val, width="stretch")

            # Métricas de comparación
            cv1, cv2, cv3, cv4, cv5, cv6 = st.columns(6)
            cv1.metric("KMPM (R6)",       f"{kmpm_ej*100:.1f}%")
            cv2.metric("Me media",         f"{Me_ej*100:.1f}%")
            cv3.metric("k obs (ajust.)",   f"{k_obs_ej:.5f}")
            cv4.metric("kpre (modelo)",    f"{kpre_ej:.5f}")
            cv5.metric("kpost (modelo)",   f"{kpost_ej:.5f}")
            cv6.metric("k constante",      f"{K_CONST:.3f}")
            st.caption(
                f"SR pre-R6: {ej['sr_pre']} MJ/m²/d  ·  VPD pre: {ej['vpd_pre']:.3f} kPa  ·  "
                f"SR post-R6: {ej['sr_post']} MJ/m²/d  ·  VPD post: {ej['vpd_post']:.3f} kPa  ·  "
                f"Localidad: Pergamino (−33.96°, −60.57°)"
            )

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Modelo: Chazarreta et al. (2023) Agric. Forest Meteorol. 334:109427  ·  "
    "Clima: NASA POWER (power.larc.nasa.gov)  ·  "
    "Desarrollado para UNNOBA – Tesis Facundo Castro"
)
