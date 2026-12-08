# 🦠 BioPredict : Simulateur Prédictif de Cinétique Bactérienne (*Escherichia coli*)

> **Projet de fin d'année — Master 1 Intelligence Artificielle & Data Science**  
> **Option :** Deep Learning & Séries Temporelles · **Domaine :** Microbiologie prédictive  
> **Application déployée en ligne :** [Accéder au simulateur BioPredict sur Streamlit Cloud]([https://streamlit.app](https://biopredict-app-mjrl7zvf7rmscqg2upfy6t.streamlit.app/)) 

---

## 🎯 Objectif du Projet

**BioPredict** est un simulateur prédictif destiné à la sécurité sanitaire et à l'industrie agroalimentaire. Il permet d'anticiper *a priori* l'évolution de la concentration bactérienne (\(\log_{10}\text{ UFC}\)) d'*Escherichia coli* sur un horizon de **552 heures** à partir des seules conditions environnementales initiales :
* **Température** (5°C à 37°C)
* **pH** (4.5 à 8.5)
* **Activité de l'eau (\(a_w\))** (0.971 à 0.997)
* **Atmosphère** (Aérobie / Anaérobie)
* **Concentration en chlorure de sodium (NaCl)** (0.5% à 5.0%)
* **Concentration initiale (N₀)** (\(\log_{10}\text{ UFC}\))

L'interface calcule automatiquement les **indicateurs métier** clés : temps avant dépassement d'un seuil critique sanitaire, indice de risque relatif sur une durée de conservation, probabilité de croissance vs déclin, et paramètres cinétiques (\(\mu_{\max}\), phase de latence λ, taux d'inactivation k).

---

## 📊 Données & Méthodologie Scientifique

### 1. Extraction, Traçabilité et Nettoyage (USDA ComBase)
* **Source :** 10 exports expérimentaux issus de la base mondiale **USDA ComBase** (*Culture medium — BHIB*) regroupant 200 courbes brutes et 1 560 mesures.
* **Contrôle d'intégrité relationnelle :** Vérification systématique des correspondances entre les onglets `Data Records` (métadonnées) et `Logcs` (séries temporelles), élimination des courbes incomplètes (< 5 mesures) et extraction par expression régulière de la concentration en NaCl (`0.5%`, `2.0%`, `3.5%`, `5.0%`) depuis la colonne textuelle `Conditions`.
* **Mesures brutes sans interpolation :** Aucune interpolation artificielle n'est appliquée afin d'éviter la génération de points synthétiques linéaires qui gonfleraient artificiellement les métriques.
* **Jeu de données final :** **1 540 mesures expérimentales réelles** réparties sur **193 courbes** et **63 conditions distinctes** (174 courbes en croissance, 18 en déclin, 1 stable).

### 2. Protocole d'Évaluation Rigoureux (Zéro *Data Leakage*)
* **Séparation groupée par condition (`GroupShuffleSplit` / `GroupKFold` à 5 plis) :** Tous les réplicats d'une même condition environnementale sont maintenus ensemble dans le jeu d'entraînement ou de test afin de mesurer la véritable capacité de généralisation sur des conditions inédites.
* **Plancher de bruit expérimental :** La variance naturelle entre réplicats d'une même condition établit un plancher de bruit irréductible de **\(\text{RMSE} \approx 0.35\ \log_{10}\text{ UFC}\)**.

---

## 🤖 Modèles Comparés & Résultats

### 1. Comparaison Globale (Validation Croisée 5 Plis par Condition)

| Modèle | Approche | RMSE moyen (\(\log_{10}\text{ UFC}\)) | Écart-type (±) |
| :--- | :--- | :---: | :---: |
| **0. Baseline triviale** | Concentration constante (N(t) = N₀) | `3.528` | `± 0.176` |
| **1b. Gompertz seul** | Modèle mécaniste sans gestion du déclin | `1.214` | `± 0.196` |
| **1. Gompertz + déclin** | Modèle mécaniste en 2 étapes (Classification + Régression Random Forest des paramètres \(A, \mu_{\max}, \lambda, k\)) | `1.169` | `± 0.176` |
| **2. XGBoost** | Gradient Boosting avec *Early Stopping* | **`1.065`** | **`± 0.187`** |
| **3. MLP (Keras / TensorFlow)** | Réseau de neurones dense (64-64-32) avec normalisation et *ReduceLROnPlateau* | `1.127` | `± 0.267` |

### 2. Étude d'Ablation : Impact de l'Ajout de la Variable `NaCl_pct` (CV 5 Plis)

| Configuration | Modèle | RMSE moyen | MAE moyen | R² moyen | RMSE global OOF | R² global OOF |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Sans NaCl** | XGBoost | `1.0651 ± 0.2091` | `0.7437 ± 0.1092` | `0.8007 ± 0.0951` | `1.0825` | `0.8075` |
| **Avec NaCl** | **XGBoost** | **`1.0623 ± 0.2195`** | **`0.7440 ± 0.1216`** | **`0.8009 ± 0.0978`** | **`1.0812`** | **`0.8079`** |
| **Sans NaCl** | MLP Keras | `1.1273 ± 0.2984` | `0.7562 ± 0.1964` | `0.7683 ± 0.1392` | `1.1600` | `0.7789` |
| **Avec NaCl** | **MLP Keras** | **`1.1051 ± 0.2029`** | **`0.7483 ± 0.1139`** | **`0.7863 ± 0.0922`** | **`1.1203`** | **`0.7938`** |

### 💡 Enseignements clés
1. **Gain de l'information saline (`NaCl_pct`) :** L'ajout explicite de la teneur en NaCl améliore la précision et réduit nettement la variance inter-plis du réseau **MLP Keras** (le R² moyen passe de `0.768` à `0.786` et l'écart-type du RMSE chute de `0.298` à `0.203`). Pour **XGBoost**, le gain reste marginal car l'activité de l'eau (\(a_w\)) est déjà fortement corrélée à la concentration en sel dans ce milieu.
2. **Apport du modèle d'inactivation :** L'intégration d'une branche de déclin log-linéaire réduit l'erreur RMSE sur les courbes en décroissance de **1.64** à **1.18 \(\log_{10}\text{ UFC}\)**.
3. **Complémentarité IA / Biologie :** **XGBoost** offre la meilleure précision prédictive globale (R² ≈ 0.808), tandis que le **modèle mécaniste en 2 étapes** garantit un plateau stationnaire biologiquement réaliste et fournit des paramètres cinétiques interprétables (\(\mu_{\max}, \lambda, k\)).

---

## 🗂️ Architecture du Dépôt

```text
biopredict-app/
├── README.md                          # Documentation complète du projet
├── entrainement_biopredict.ipynb      # Notebook Colab (EDA, extraction NaCl, modélisation, CV)
└── biopredict-app/                    # Application web Streamlit
    ├── app.py                         # Interface interactive & calcul des KPIs sanitaires
    ├── requirements.txt               # Dépendances Python
    ├── meta.json                      # Métadonnées, bornes du domaine et paramètres de normalisation
    ├── modele_meca.joblib             # Modèle mécaniste en 2 étapes (Gompertz + déclin)
    ├── model_xgb.json                 # Modèle XGBoost entraîné
    ├── model_mlp.keras                # Réseau de neurones MLP (Keras)
    └── scaler_mlp.joblib              # StandardScaler des variables d'entrée du MLP
```

---

## 🚀 Installation et Exécution en Local

1. **Cloner le dépôt :**
   ```bash
   git clone https://github.com
   cd biopredict-app/biopredict-app
   ```

2. **Installer les dépendances :**
   ```bash
   pip install -r requirements.txt
   ```

3. **Lancer l'application Streamlit :**
   ```bash
   streamlit run app.py
   ```

---

## ⚠️ Limites et Perspectives

* **Domaine de validité :** Les curseurs du simulateur sont bornés aux plages observées dans ComBase ($5^\circ\text{C} \le T \le 37^\circ\text{C}$, $4.5 \le \text{pH} \le 8.5$, $0.971 \le a_w \le 0.997$) afin d'éviter toute extrapolation non fiable.
* **Conditions limites :** 53 % de l'erreur quadratique se concentre sur 10 conditions extrêmes (froid, $\text{pH} = 4.5$, $a_w$ bas) où la frontière entre croissance lente et inactivation est difficile à situer.
* **Perspectives :** Extension à des matrices alimentaires complexes (au-delà du bouillon BHIB) et exploration de réseaux de neurones contraints par la physique (**PINNs**).
