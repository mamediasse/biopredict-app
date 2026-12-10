# 🦠 BioPredict : Simulateur Prédictif de Cinétique Bactérienne (*Escherichia coli*)

[![Streamlit App](https://streamlit.io)](https://biopredict-app-ya4pnm3yejpuouxhlrqebv.streamlit.app/)
![Python](https://shields.io)
![Scikit-Learn](https://shields.io)
![XGBoost](https://shields.io)
![TensorFlow](https://shields.io)

**Projet de fin d'année — Master 1 Intelligence Artificielle (Option : Deep Learning & Séries Temporelles)**  
**Établissement :** Dakar Institute of Technology (DIT) — Année académique 2026–2027

---

## 🎯 Présentation du projet

**BioPredict** est une application interactive d'aide à la décision en **microbiologie prédictive**. Elle permet d'estimer l'évolution de la concentration bactérienne d'*Escherichia coli* (\(\log_{10}\text{ UFC/ml}\)) sur un horizon allant jusqu'à **552 heures** (23 jours) en fonction des paramètres physico-chimiques du milieu :
* **Température** (5 °C à 37 °C)
* **pH** (4,5 à 8,5)
* **Activité de l'eau (\(a_w\))** (0,971 à 0,997)
* **Atmosphère** (Aérobie ou Anaérobie)
* **Concentration initiale (N₀)** (\(\log_{10}\text{ UFC/ml}\))
* **Salinité (NaCl)** (0,5 % à 5,0 %)

L'application calcule également deux indicateurs métier critiques pour la sécurité sanitaire des aliments :
1. Le **temps estimé pour atteindre un seuil critique** de contamination.
2. Un **indice relatif de risque** sur une durée de conservation donnée.

---

## 🌐 Accès à l'application en ligne

* **Application Web (Streamlit Cloud) :** 👉 [Accéder au simulateur BioPredict](https://biopredict-app-ya4pnm3yejpuouxhlrqebv.streamlit.app/)

---

## 📂 Architecture du dépôt

```text
biopredict-app/
├── biopredict-app/                                     # Code source de l'application Streamlit
│   ├── app.py                                          # Interface interactive et moteur d'inférence
│   ├── requirements.txt                                # Dépendances Python (scikit-learn==1.6.1, etc.)
│   └── modeles/                                        # Artefacts entraînés et métadonnées
│       ├── modele_meca.joblib                          # Modèle mécaniste (Gompertz + déclin log-linéaire)
│       ├── model_xgb.json                              # Modèle XGBoost Regressor
│       ├── model_mlp.keras                             # Réseau de neurones MLP (Keras / TensorFlow)
│       ├── scaler_mlp.joblib                           # StandardScaler associé au MLP
│       └── meta.json                                   # Métadonnées, domaine de validité et métriques
├── data/
│   └── combase_ecoli_clean.csv                         # Jeu de données nettoyé (1 540 mesures, 193 courbes)
├── BioPredict_Simulateur_Croissance_Bacterienne.ipynb  # Notebook complet (EDA, entraînement, GroupKFold, ablation)
└── README.md                                           # Documentation du projet
```

---

## 📊 Données et Reproductibilité

* **Source des données brutes :** Les 10 exports expérimentaux initiaux (*Escherichia coli* en milieu de culture BHIB, 200 courbes / 1 560 mesures) proviennent du portail public **USDA ComBase** ([https://combase.cc](https://combase.cc)).
* **Jeu de données nettoyé :** Pour faciliter la reproductibilité et l'exécution rapide du notebook par le jury, le jeu de données pré-traité (`1 540` mesures réelles sans interpolation artificielle, `193` courbes, `63` conditions distinctes, avec extraction de `NaCl_pct`) est directement fourni dans [`data/combase_ecoli_clean.csv`](data/combase_ecoli_clean.csv).
* **Protocole de validation :** Évaluation stricte par **validation croisée groupée par condition expérimentale (`GroupKFold` à 5 plis)** afin d'éliminer toute fuite de données (*data leakage*) entre réplicats.

---

## 📈 Performances comparées (Validation croisée `GroupKFold`, 5 plis)

| Modèle | RMSE moyen ($\log_{10}\text{ UFC/ml}$) | Écart-type ($\pm$) | Caractéristiques principales |
| :--- | :---: | :---: | :--- |
| **Baseline ($N$ constant)** | `3,528` | `± 0,176` | Référence triviale ($N(t) = N_0$) |
| **Gompertz seul** | `1,214` | `± 0,196` | Modèle primaire classique sans inactivation |
| **Gompertz + déclin (Hybride)** | `1,169` | `± 0,176` | Courbe continue interprétable ($\lambda$, $\mu_{\max}$, $k$) |
| **MLP Keras (Deep Learning)** | `1,127` | `± 0,267` | Perceptron multicouche standardisé avec *EarlyStopping* |
| **XGBoost Regressor** | **`1,065`** | **`± 0,187`** | Meilleure précision globale sur données tabulaires |

*(Plancher de bruit expérimental entre réplicats d'une même condition : $\text{RMSE} \approx 0,35\ \log_{10}\text{ UFC/ml}$).*

---

## 💻 Installation et exécution en local

### 1. Cloner le dépôt
```bash
git clone https://github.com
cd biopredict-app/biopredict-app
```

### 2. Créer un environnement virtuel (Python 3.11 ou 3.12 recommandé)
```bash
python -m venv venv
source venv/bin/activate        # Sur Linux / macOS
# venv\Scripts\activate         # Sur Windows
```

### 3. Installer les dépendances et lancer l'application
```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## ⚠️ Limites et cadre d'utilisation

* Les prédictions sont valides **uniquement à l'intérieur du domaine physico-chimique observé** ($5 \le T \le 37\,^\circ\text{C}$, $4,5 \le \text{pH} \le 8,5$, $0,971 \le a_w \le 0,997$).
* Les données d'apprentissage étant issues de milieux de culture de laboratoire (**BHIB**), toute application sur une matrice alimentaire réelle nécessite une validation expérimentale dédiée.
