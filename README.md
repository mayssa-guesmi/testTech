# Test Technique Data Scientist — Accidentologie à Paris

Pipeline complet d'analyse sur 33 638 accidents (open-data Ville de Paris).

**Infrastructure :** PostgreSQL (pas de fichiers CSV) — Toutes les données fluent via base de données.

## Pipeline

```
01_data_retrieval.py        # Récupération API opendata.paris.fr
02_data_cleaning.py         # Nettoyage : drop colonnes >50% NaN, drop NaN sur vars clés,
                            # imputation "Inconnu" sur catégorielles secondaires.
                            # PAS d'encodage ici : labels conservés pour analyses.
03_exploratory_analysis.py  # EDA : distributions, outliers, corrélations
04_hypothesis_testing.py    # 5 hypothèses : Chi², Kruskal-Wallis, post-hoc Dunn,
                            # interaction via LRT logit (statsmodels),
                            # IC95 Wilson, correction Benjamini-Hochberg
                            # Crée tables PostgreSQL : synthesis_all_tests,
                            # hypotheses_tests, hypotheses_cramers_v
05_export_dashboard.py      # Agrégations pour Looker Studio (tables PostgreSQL):
                            # by_victime_type, by_age_tranche, by_milieu_type,
                            # synthesis_kpis
06_presentation_structure.md# Trame 10 slides
07_carte_interactive.py     # Carte folium + MarkerCluster + heatmap
08_logistic_regression.py   # Modèle prédictif :
                            #   - split AVANT scaling (pas de leakage)
                            #   - StandardScaler sur 'age' uniquement
                            #     (dummies one-hot conservées en 0/1 pour OR interprétables)
                            #   - class_weight='balanced'
                            #   - Cross-validation 5-fold stratifiée
                            #   - Baseline DummyClassifier
                            #   - p-values + IC95 sur OR via statsmodels
```

## Installation

```bash
pip install -r requirements.txt
```

Sous Windows, exécuter avec encodage UTF-8 :
```powershell
$env:PYTHONIOENCODING = "utf-8"
python 01_data_retrieval.py
python 02_data_cleaning.py
python 03_exploratory_analysis.py
python 04_hypothesis_testing.py
python 05_export_dashboard.py
python 07_carte_interactive.py
python 08_logistic_regression.py
```

## Configuration PostgreSQL

Avant d'exécuter le pipeline, créer la base de données :

```sql
-- Lancer depuis psql ou pgAdmin
CREATE DATABASE accidentologie_paris;
```

**Connexion (fichier `db_config.py`):**
```
Host: localhost
Port: 5432
Database: accidentologie_paris
User: postgres
Password: (prompt lors du connexion first run)
```

Toutes les tables sont créées automatiquement lors du premier run du pipeline.

## Résultats clés (après corrections méthodologiques)

**Source PostgreSQL :** Tables `hypotheses_tests` + `hypotheses_cramers_v`

| Hypothèse | Test | p-value | Cramer's V | Statut |
|---|---|---|---|---|
| H1 — Type de victime → gravité | Chi-square | 2.72e-59 | 0.0672 | ✅ CONFIRMEE |
| H2 — Âge → gravité | Kruskal-Wallis | 3.46e-14 | --- | ✅ CONFIRMEE |
| H3 — Milieu → gravité | Chi-square | 7.89e-01 | 0.0037 | ❌ INFIRMEE |
| H4 — Interaction Type×Milieu | Chi-square (interaction) | 2.53e-01 | 0.0656 | ❌ INFIRMEE |
| H5 — Catégorie → gravité | Chi-square | 5.01e-36 | 0.0505 | ✅ CONFIRMEE |

**Régression logistique** (target : grave vs léger, 7.2 % graves) :
- AUC-ROC test : 0.61 (CV 5-fold cohérente)
- Sensibilité (recall sur graves) : 75 % avec `class_weight='balanced'`
- McFadden pseudo-R² : 0.015 → 1.5 % de la variance expliquée par les variables disponibles ; le reste (heure, météo, vitesse, alcool) n'est pas dans les données.

## Sorties (PostgreSQL Database)

**Base de données :** `accidentologie_paris` (localhost:5432)

| Table | Description | Lignes |
|-------|-------------|--------|
| `data_raw` | Données brutes API (33,638 accidents, 27 variables) | 33,638 |
| `data_clean` | Données nettoyées prêtes analyse | 33,638 |
| `synthesis_all_tests` | Résultats complets 5 hypothèses (stats, p-values, Cramer's V) | 5 |
| `hypotheses_tests` | Synthèse tests (hypothese, test, p_value, statut) | 5 |
| `hypotheses_cramers_v` | Effect sizes (hypothese, cramers_v) | 5 |
| `by_victime_type` | Agrégation par type victime (6 lignes) | 6 |
| `by_age_tranche` | Agrégation par âge (9 tranches) | 9 |
| `by_milieu_type` | Agrégation interaction type × milieu (9 combos) | 9 |
| `synthesis_kpis` | 9 KPIs synthèse (prêt dashboard) | 9 |
| `model_coefficients_inference` | Régression logistique + p-values + IC95 | 10 |
| `model_coefficients` | Feature importance ranking | 9 |

**Visualisations PNG** (dans `results/`) : Histos, boxplots, heatmaps, PNGs hypothèses, ROC, confusion matrix, feature importance, carte interactive HTML

**Accès :**
```python
from db_config import read_table, write_table
df = read_table('hypotheses_tests')  # Exemple : lire synthèse tests
```
