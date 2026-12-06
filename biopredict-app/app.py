import os

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="BioPredict - Simulation Bactérienne",
    page_icon="🦠",
    layout="wide",
)


# --- ARCHITECTURE DU MODÈLE PYTORCH ---
class BioMLP(nn.Module):

  def __init__(self):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(4, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )

  def forward(self, x):
    return self.net(x)



# --- CHARGEMENT DES MODÈLES ---
@st.cache_resource
def charger_modeles():
  # Détecte automatiquement le dossier exact où se trouve app.py
  dossier_courant = os.path.dirname(os.path.abspath(__file__))

  model_xgb = joblib.load(os.path.join(dossier_courant, "model_xgb.pkl"))
  scaler = joblib.load(os.path.join(dossier_courant, "scaler.pkl"))

  model_nn = BioMLP()
  model_nn.load_state_dict(
      torch.load(
          os.path.join(dossier_courant, "model_nn.pt"),
          map_location=torch.device("cpu"),
      )
  )
  model_nn.eval()
  return model_xgb, model_nn, scaler



model_xgb, model_nn, scaler = charger_modeles()

# --- EN-TÊTE ---
st.title(
    "🦠 BioPredict : Simulateur Prédictif de Croissance Bactérienne (E. coli)"
)
st.markdown(
    "Projet Master 1 IA & Data Science — Modélisation cinétique basée sur la"
    " base expérimentale **USDA ComBase**."
)

# --- BARRE LATÉRALE (PARAMÈTRES ENVIRONNEMENTAUX) ---
st.sidebar.header("⚙️ Paramètres Environnementaux")
temp = st.sidebar.slider("Température (°C)", 5.0, 45.0, 37.0, step=0.5)
ph = st.sidebar.slider("pH du milieu", 4.0, 8.5, 6.5, step=0.1)
init_cfu = st.sidebar.slider(
    "Concentration initiale (log10 UFC/ml)", 1.0, 5.0, 2.5, step=0.1
)
seuil_critique = st.sidebar.slider(
    "Seuil critique sanitaire (log10 UFC/ml)", 4.0, 8.0, 6.0, step=0.5
)
choix_modele = st.sidebar.radio(
    "Modèle IA actif :",
    ["XGBoost (Machine Learning)", "Réseau de Neurones (PyTorch)"],
)

# --- GÉNÉRATION DE LA PRÉDICTION (0 à 48h) ---
temps_h = np.arange(0, 49, 1.0)
X_sim = np.column_stack([
    np.full_like(temps_h, temp),
    np.full_like(temps_h, ph),
    np.full_like(temps_h, init_cfu),
    temps_h,
])

if "XGBoost" in choix_modele:
  preds = model_xgb.predict(X_sim)
else:
  X_scaled = scaler.transform(X_sim)
  with torch.no_grad():
    preds = (
        model_nn(torch.tensor(X_scaled, dtype=torch.float32)).numpy().flatten()
    )

# Lissage léger pour le calcul propre des dérivées biologiques
preds_lisse = pd.Series(preds).rolling(window=3, min_periods=1, center=True).mean().values
derivee = np.gradient(preds_lisse, temps_h)

# --- CALCUL DES INDICATEURS MICROBIOLOGIQUES ---
mu_max = max(0.0, float(np.max(derivee)))
idx_mu_max = int(np.argmax(derivee))

# Estimation de la phase de latence (temps avant d'atteindre 20% de la vitesse max)
seuil_latence = 0.2 * mu_max
indices_croissance = np.where(derivee > seuil_latence)[0]
lag_time = (
    float(temps_h[indices_croissance[0]])
    if (len(indices_croissance) > 0 and mu_max > 0.02)
    else 48.0
)

# Temps avant dépassement du seuil critique
indices_danger = np.where(preds >= seuil_critique)[0]
temps_danger = (
    f"{int(temps_h[indices_danger[0]])} heures"
    if len(indices_danger) > 0
    else "Non atteint (< 48h)"
)

# --- AFFICHAGE DES KPIs ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Concentration Finale (48h)", f"{preds[-1]:.2f} log10")
col2.metric(
    "Taux Croissance Max (µmax)",
    f"{mu_max:.3f} log10/h",
    f"Pic à t={idx_mu_max}h",
)
col3.metric(
    "Phase de Latence (λ)", f"{lag_time:.1f} h" if lag_time < 48 else "Inhibée"
)
col4.metric("Temps avant Seuil Critique", temps_danger)

# Alerte sanitaire visuelle
if len(indices_danger) > 0:
  st.error(
      f"⚠️ **ALERTE CONTAMINATION :** Le seuil critique de **{seuil_critique}"
      f" log10 UFC/ml** est franchi au bout de **{temps_danger}**."
  )
else:
  st.success(
      f"✅ **MILIEU MAÎTRISÉ :** La population reste sous le seuil critique de"
      f" **{seuil_critique} log10 UFC/ml** pendant 48h."
  )

# --- GRAPHIQUE INTERACTIF PLOTLY ---
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=temps_h,
        y=preds,
        mode="lines+markers",
        name=f"Prédiction ({choix_modele})",
        line=dict(color="#1f77b4", width=3),
    )
)

fig.add_hline(
    y=seuil_critique,
    line_dash="dash",
    line_color="red",
    annotation_text=f"Seuil critique ({seuil_critique} log10)",
    annotation_position="top left",
)

fig.update_layout(
    title=(
        f"Cinétique de croissance simulée à {temp}°C | pH {ph} | Inoculum"
        f" {init_cfu} log10"
    ),
    xaxis_title="Temps d'incubation (heures)",
    yaxis_title="Concentration bactérienne (log10 UFC/ml)",
    yaxis=dict(range=[0, 10]),
    template="plotly_white",
    height=450,
)

st.plotly_chart(fig, use_container_width=True)
