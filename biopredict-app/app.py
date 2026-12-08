import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from tensorflow import keras
import xgboost as xgb

st.set_page_config(
    page_title="BioPredict - Simulation E. coli", page_icon="🦠", layout="wide"
)


# --- FONCTIONS DU MODÈLE MÉCANISTE ---
def gompertz(t, y0, A, mu, lam):
  z = np.clip((mu * np.e / A) * (lam - t) + 1, -50, 50)
  return y0 + A * np.exp(-np.exp(z))


def probas_classes(sec, temp, ph, aw, anaer, n0):
  pr = {"croissance": 0.0, "stable": 0.0, "declin": 0.0}
  if sec["clf"] is None:
    pr[sec["classe_unique"]] = 1.0
    return pr
  x = pd.DataFrame(
      [[temp, ph, aw, anaer, n0]],
      columns=["Temperature", "pH", "Aw", "Anaerobic", "Initial_Log_CFU"],
  )
  for c, p in zip(sec["clf"].classes_, sec["clf"].predict_proba(x)[0]):
    pr[c] = float(p)
  return pr


def courbe_meca(sec, temp, ph, aw, anaer, n0, t):
  x = pd.DataFrame(
      [[temp, ph, aw, anaer, n0]],
      columns=["Temperature", "pH", "Aw", "Anaerobic", "Initial_Log_CFU"],
  )
  t = np.asarray(t, float)
  A, lmu, l1 = sec["reg"].predict(x)[0]
  mu, lam = float(np.exp(lmu)), float(max(np.expm1(l1), 0.0))
  k = (
      float(np.exp(sec["reg_k"].predict(x)[0]))
      if sec["reg_k"] is not None
      else 0.0
  )

  courbes = {
      "croissance": gompertz(t, n0, max(A, 0.05), mu, lam),
      "declin": np.maximum(n0 - k * t, 0.0),
      "stable": np.full_like(t, n0),
  }
  pr = probas_classes(sec, temp, ph, aw, anaer, n0)
  classe_dom = max(pr, key=pr.get)
  return courbes[classe_dom], pr, mu, lam, k


# --- CHARGEMENT DES MODÈLES ---
@st.cache_resource
def charger_artefacts():
  dossier = os.path.dirname(os.path.abspath(__file__))
  with open(os.path.join(dossier, "meta.json"), "r", encoding="utf-8") as f:
    meta = json.load(f)
  sec = joblib.load(os.path.join(dossier, "modele_meca.joblib"))
  model_xgb = xgb.XGBRegressor()
  model_xgb.load_model(os.path.join(dossier, "model_xgb.json"))
  model_mlp = keras.models.load_model(os.path.join(dossier, "model_mlp.keras"))
  scaler_mlp = joblib.load(os.path.join(dossier, "scaler_mlp.joblib"))
  return meta, sec, model_xgb, model_mlp, scaler_mlp


meta, sec, model_xgb, model_mlp, scaler_mlp = charger_artefacts()
dom = meta["domaine"]
horizon = float(meta["horizon_h"])

# --- EN-TÊTE ---
st.title(
    "🦠 BioPredict : Simulateur Prédictif de Cinétique Bactérienne (E. coli)"
)
st.markdown(
    "Modélisation mécaniste en 2 étapes (Gompertz + déclin log-linéaire)"
    " comparée à **XGBoost** et **MLP Keras** sur les données **USDA ComBase**."
)

# --- BARRE LATÉRALE (CURSEURS BORNÉS AU DOMAINE OBSERVÉ) ---
st.sidebar.header("⚙️ Conditions Environnementales")
temp = st.sidebar.slider(
    "Température (°C)",
    dom["Temperature"][0],
    dom["Temperature"][1],
    19.0,
    step=0.5,
)
ph = st.sidebar.slider("pH du milieu", dom["pH"][0], dom["pH"][1], 6.5, step=0.1)
aw = st.sidebar.slider(
    "Activité de l'eau (Aw)", dom["Aw"][0], dom["Aw"][1], 0.989, step=0.001
)
anaer = int(st.sidebar.checkbox("Atmosphère anaérobie", value=False))
n0 = st.sidebar.slider(
    "Concentration initiale N₀ (log10 UFC)",
    dom["Initial_Log_CFU"][0],
    dom["Initial_Log_CFU"][1],
    3.1,
    step=0.1,
)

st.sidebar.header("🚨 Paramètres Sanitaires")
seuil = st.sidebar.slider(
    "Seuil critique (log10 UFC)", 1.0, 12.0, 6.1, step=0.1
)
conservation_h = st.sidebar.slider(
    "Durée de conservation (h)", 24, int(horizon), 168, step=24
)

# --- PRÉDICTIONS SUR L'HORIZON ---
t_grid = np.linspace(0, horizon, 300)
y_meca, pr, mu_max, lam, k_declin = courbe_meca(
    sec, temp, ph, aw, anaer, n0, t_grid
)

df_in = pd.DataFrame({
    "Temperature": temp,
    "pH": ph,
    "Aw": aw,
    "Anaerobic": anaer,
    "Initial_Log_CFU": n0,
    "Time_h": t_grid,
    "Log_Time": np.log1p(t_grid),
})
y_xgb = model_xgb.predict(df_in[meta["features"]])
X_mlp = scaler_mlp.transform(df_in[meta["features"]]).astype("float32")
y_mlp = (
    model_mlp.predict(X_mlp, verbose=0).ravel() * meta["mlp_cible_sd"]
    + meta["mlp_cible_mu"]
)

# --- INDICATEURS MÉTIER ---
atteint = y_meca >= seuil
temps_seuil = float(t_grid[np.argmax(atteint)]) if atteint.any() else None
risque = (
    0.0
    if (temps_seuil is None or temps_seuil > conservation_h)
    else float(1.0 - temps_seuil / conservation_h)
)

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Temps avant seuil",
    f"{temps_seuil:.0f} h" if temps_seuil is not None else "Non atteint",
)
c2.metric("Indice de risque relatif", f"{risque:.0%}")
c3.metric("Probabilité Croissance / Déclin", f"{pr['croissance']:.0%} / {pr['declin']:.0%}")
c4.metric(
    "Paramètres cinétiques",
    f"µmax={mu_max:.2f}/h | λ={lam:.1f}h"
    if pr["croissance"] >= pr["declin"]
    else f"k={k_declin:.4f} log/h",
)

if temps_seuil is not None and temps_seuil <= conservation_h:
  st.error(
      f"⚠️ **ALERTE CONTAMINATION :** Le seuil de **{seuil:.1f} log10 UFC** est"
      f" atteint en **{temps_seuil:.0f} h** (avant la limite de"
      f" {conservation_h} h)."
  )
else:
  st.success(
      f"✅ **MAÎTRISÉ :** Le seuil de **{seuil:.1f} log10 UFC** n'est pas"
      f" dépassé sur la durée de conservation ({conservation_h} h)."
  )

# --- GRAPHIQUE INTERACTIF ---
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=t_grid,
        y=y_meca,
        mode="lines",
        name="Gompertz + déclin (Mécaniste)",
        line=dict(color="#1f77b4", width=3),
    )
)
fig.add_trace(
    go.Scatter(
        x=t_grid,
        y=y_xgb,
        mode="lines",
        name="XGBoost",
        line=dict(color="#ff7f0e", width=2, dash="dot"),
    )
)
fig.add_trace(
    go.Scatter(
        x=t_grid,
        y=y_mlp,
        mode="lines",
        name="MLP Keras",
        line=dict(color="#2ca02c", width=2, dash="dashdot"),
    )
)

fig.add_hline(
    y=seuil,
    line_dash="dash",
    line_color="red",
    annotation_text=f"Seuil critique ({seuil} log10)",
)
fig.add_vline(
    x=conservation_h,
    line_dash="dot",
    line_color="gray",
    annotation_text=f"Conservation ({conservation_h}h)",
)

fig.update_layout(
    title=(
        f"Simulation sur {horizon:.0f}h — {temp}°C | pH {ph} | Aw {aw} |"
        f" {'Anaérobie' if anaer else 'Aérobie'}"
    ),
    xaxis_title="Temps (heures)",
    yaxis_title="Concentration (log10 UFC)",
    template="plotly_white",
    height=460,
)
st.plotly_chart(fig, use_container_width=True)

