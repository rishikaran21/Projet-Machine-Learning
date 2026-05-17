# 📊 Projet Machine Learning — Prédiction des Mouvements Boursiers (S&P 500)

> **DU Sorbonne Data Analytics**
> Date : 2026

---

## 📋 Table des matières

- [Présentation](#présentation)
- [Technologies utilisées](#technologies-utilisées)
- [Dataset](#dataset)
- [Structure du projet](#structure-du-projet)
- [Pipeline de modélisation](#pipeline-de-modélisation)
- [Résultats](#résultats)
- [Lancer le projet](#lancer-le-projet)

---

## Présentation

Ce projet vise à **prédire les mouvements boursiers** (hausse ou baisse) de **50 actions du S&P 500** réparties en 5 secteurs, en utilisant des techniques de machine learning et de deep learning.

**Question de recherche :** Un modèle entraîné sur plusieurs secteurs peut-il apprendre des patterns généralisables, ou chaque secteur nécessite-t-il son propre modèle ?

Le pipeline complet couvre :
- Collecte et nettoyage des données (prix + macro)
- Feature engineering (indicateurs techniques + macro + contexte)
- Modèles classiques : Linear Regression, Random Forest, XGBoost
- Modèles deep learning : LSTM, GRU
- Backtesting de la stratégie de trading
- Explainability avec SHAP Values
- Dashboard interactif

---

## Technologies utilisées

| Outil | Rôle |
|---|---|
| [Python 3](https://www.python.org/) | Langage principal |
| [yfinance](https://github.com/ranaroussi/yfinance) | Téléchargement des données boursières |
| [Pandas](https://pandas.pydata.org/) / [NumPy](https://numpy.org/) | Manipulation des données |
| [Scikit-learn](https://scikit-learn.org/) | Modèles classiques ML |
| [XGBoost](https://xgboost.readthedocs.io/) | Gradient Boosting |
| [PyTorch](https://pytorch.org/) | LSTM & GRU |
| [SHAP](https://shap.readthedocs.io/) | Explainability |
| [Matplotlib](https://matplotlib.org/) / [Seaborn](https://seaborn.pydata.org/) | Visualisations |
| [Streamlit](https://streamlit.io/) | Dashboard interactif |

---

## Dataset

### Univers d'actions — 50 entreprises, 5 secteurs

| Secteur | Moteurs de performance | Comportement |
|---|---|---|
| **Technologie** | IA, innovation | Forte volatilité, rendements élevés |
| **Finance** | Taux d'intérêt, crédit | Sensible à la politique monétaire |
| **Santé** | Démographie, R&D | Défensif, moins cyclique |
| **Énergie** | Prix du pétrole, géopolitique | Corrélé aux matières premières |
| **Industrie** | Cycle économique | Corrélé à la croissance |

### Période couverte : Janvier 2020 → Aujourd'hui

| Période | Événement |
|---|---|
| 2020 | Krach COVID |
| 2021 | Reprise post-COVID |
| 2022 | Cycle de hausse des taux Fed |
| 2023-2024 | Boom de l'IA, normalisation |

### Indicateurs macroéconomiques

| Indicateur | Symbole | Rôle |
|---|---|---|
| VIX | `^VIX` | Indice de la peur / volatilité implicite |
| Taux 10 ans US | `^TNX` | Driver des valorisations actions |
| Taux 2 ans US | — | Signal de politique monétaire |
| S&P 500 | `^GSPC` | Contexte marché global |
| Pétrole Brut | `CL=F` | Signal de demande économique |
| Dollar Index | `DXY` | Impact sur les revenus internationaux |
| Or | `GC=F` | Indicateur de sentiment de marché |
| Nasdaq | `^NDX` | Référence secteur tech |

> ⚠️ Les fichiers de données (`.parquet`) ne sont **pas inclus** dans ce dépôt. Génère-les en exécutant les notebooks dans l'ordre.

---

## Structure du projet

```
📁 Projet ML/
│
├── 01_data_collection.ipynb          # Collecte & nettoyage des données
├── 02_eda.ipynb                      # Analyse exploratoire (EDA)
├── 03_feature_engineering.ipynb      # Création des features
├── 04_models_classical.ipynb         # Linear Regression, Random Forest, XGBoost
├── 05_models_deep_learning.ipynb     # LSTM & GRU
├── 06_backtesting.ipynb              # Simulation de stratégie de trading
├── 07_explainability.ipynb           # SHAP Values
├── 08_dashboard.py                   # Dashboard Streamlit
└── .gitignore
```

---

## Pipeline de modélisation

### Notebook 1 — Collecte & Nettoyage
- Téléchargement des prix ajustés via `yfinance` (50 actions + 8 indicateurs macro)
- Gestion des valeurs manquantes (forward fill, suppression si >10% manquants)
- Suppression des valeurs aberrantes par winsorisation (Z-score)
- Test de stationnarité ADF — utilisation des rendements (pas des prix bruts)
- Export au format **Parquet** (plus rapide et plus léger que CSV)

---

### Notebook 2 — Analyse Exploratoire (EDA)
- Évolution normalisée (base 100) par secteur depuis 2020
- Distribution des rendements par secteur (fat tails)
- Volatilité glissante 30 jours
- Matrice de corrélation inter-secteurs
- Corrélation entre indicateurs macro et rendements sectoriels

**Résultats clés :**
- La Tech a été multipliée par **5.5x** depuis 2020
- Finance & Industrie très corrélées (0.81) — cycles économiques similaires
- Energy & Tech faiblement corrélées (0.30) — dynamiques indépendantes
- Le **Dollar Index (DXY)** est négativement corrélé à tous les secteurs

---

### Notebook 3 — Feature Engineering
- **Indicateurs techniques** : SMA 20/50, EMA 12/26, RSI, MACD, Bollinger Bands, volatilité 20j, lags J-1/J-2/J-5
- **Features macro** : VIX, taux 10 ans, taux 2 ans, S&P500, pétrole, dollar, or, Nasdaq, yield spread
- **Features contextuelles** : secteur (one-hot encoding), jour de la semaine, mois, trimestre
- **Règle anti data leakage** : toutes les features décalées de `.shift(1)` — le modèle ne voit jamais le futur
- **Variables cibles** : `target_return` (régression) et `target_direction` (classification 0/1)

---

### Notebook 4 — Modèles Classiques

**Split temporel :**
- Train : 2020 → fin 2022
- Validation : 2023
- Test : 2024 → aujourd'hui

| Modèle | Accuracy Test | F1 Test | AUC Test | Overfitting |
|---|---|---|---|---|
| Linear Regression | ~47% | ~0.00 | ~0.50 | Non |
| Random Forest v1 | 47% | 0.04 | 0.49 | Oui (gap=0.25) |
| Random Forest v3 | 48% | 0.32 | 0.50 | Partiel (gap=0.10) |
| XGBoost | 52% | 0.66 | 0.50 | Non (gap=-0.01) |
| **XGBoost Walk-Forward** | **62.6%** | **0.676** | **0.677** | **Non** |

**Conclusion :** XGBoost avec walk-forward validation est le meilleur modèle classique. Sa régularisation L1+L2 et son early stopping évitent l'overfitting là où le Random Forest échoue.

---

### Notebook 5 — Deep Learning (LSTM & GRU)

- Séquences temporelles de **10 jours × 47 features**
- Architecture LSTM : `LSTM(64) → Dropout(0.3) → LSTM(32) → Dropout(0.2) → Dense(1)`
- Architecture GRU : identique au LSTM pour comparaison équitable

| Modèle | Accuracy Test | F1 Test | AUC Test |
|---|---|---|---|
| LSTM | ~50% | 0.56 | 0.50 |
| GRU | ~47% | 0.14 | 0.50 |
| **XGBoost (walk-forward)** | **62.6%** | **0.68** | **0.68** |

**Conclusion :** Sur des données financières bruitées et tabulaires, XGBoost surpasse les modèles deep learning. Les LSTM nécessitent plus de données et des signaux plus clairs pour battre les modèles à base d'arbres.

---

### Notebook 6 — Backtesting

**Stratégie :** Si le modèle prédit une hausse → position longue. Sinon → cash. Frais de transaction : 0.1% par trade.

| Métrique | Stratégie XGBoost | Buy & Hold |
|---|---|---|
| Rendement Cumulé | 35.43% | 51.38% |
| Rendement Annualisé | 15.02% | 21.09% |
| Volatilité Annuelle | 13.70% | 14.14% |
| Ratio de Sharpe | 0.725 | 1.071 |
| Maximum Drawdown | -16.28% | -16.28% |

**Conclusion :** Le Buy & Hold surpasse la stratégie en rendement brut, mais le modèle génère **15% de rendement annualisé** avec une volatilité légèrement réduite — un résultat réaliste et honnête.

---

### Notebook 7 — Explainability (SHAP Values)

**Features les plus importantes globalement :**
1. `GOLD_level` — l'or comme indicateur de sentiment de marché
2. `DXY_level` — le dollar comme indicateur macro global
3. `RATE_10Y_level` — les taux longs comme driver des valorisations
4. `OIL_level` — le pétrole comme signal de demande globale
5. `RATE_2Y_level` — les taux courts pour la politique monétaire

**Analyse par secteur :**
- Energy : le pétrole domine
- Technology : DXY et Nasdaq dominent
- Finance : les taux d'intérêt dominent

**Conclusion :** Le contexte macroéconomique est plus prédictif que les indicateurs techniques pour les mouvements boursiers à court terme.

---

## Résultats

| Modèle | Accuracy | F1 | AUC | Recommandation |
|---|---|---|---|---|
| Linear Regression | 47% | 0.00 | 0.50 | Baseline |
| Random Forest | 48% | 0.32 | 0.50 | Overfitting |
| **XGBoost walk-forward** | **62.6%** | **0.68** | **0.68** | ✅ Meilleur modèle |
| LSTM | 50% | 0.56 | 0.50 | Insuffisant |
| GRU | 47% | 0.14 | 0.50 | Insuffisant |

---

## Lancer le projet

### 1. Cloner le dépôt

```bash
git clone https://github.com/rishikaran21/Projet-Machine-Learning.git
cd Projet-Machine-Learning
```

### 2. Installer les dépendances

```bash
pip install yfinance pandas numpy scikit-learn xgboost torch shap matplotlib seaborn streamlit
```

### 3. Exécuter les notebooks dans l'ordre

```
01_data_collection.ipynb       ← génère le dataset propre (.parquet)
02_eda.ipynb
03_feature_engineering.ipynb   ← génère le dataset avec features (.parquet)
04_models_classical.ipynb      ← entraîne et sauvegarde XGBoost
05_models_deep_learning.ipynb
06_backtesting.ipynb           ← nécessite le modèle XGBoost entraîné
07_explainability.ipynb        ← nécessite le modèle XGBoost entraîné
```

### 4. Lancer le dashboard

```bash
streamlit run 08_dashboard.py
```

---

*Projet réalisé dans le cadre du DU Sorbonne Data Analytics — 2026*
