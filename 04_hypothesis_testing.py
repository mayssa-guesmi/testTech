"""
ETAPE 4 : TESTS D'HYPOTHESES STATISTIQUES
Analyse des facteurs influençant la gravité des accidents à Paris
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import chi2_contingency, kruskal
from scipy.stats.contingency import expected_freq
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf
import scikit_posthocs as sp
import warnings
import sys

warnings.filterwarnings('ignore')

print("=" * 80)
print("ETAPE 4 : TESTS D'HYPOTHESES STATISTIQUES")
print("=" * 80)

# Configuration des chemins
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# Configuration visualisation
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")

print(f"\n[SETUP] Création du dossier results/ : {RESULTS_DIR}")

# Suppression de l'installation runtime - les dépendances doivent être dans requirements.txt

# ============================================================================
# CHARGEMENT DES DONNEES
# ============================================================================

print(f"\n[DB] Chargement depuis PostgreSQL (table: data_clean)...")
try:
    from db_config import read_table, write_table
    df_raw = read_table('data_clean')
    print(f"[OK] Dataset chargé : {df_raw.shape[0]} lignes x {df_raw.shape[1]} colonnes")
except Exception as e:
    print(f"[ERROR] Impossible de charger data_clean : {e}")
    sys.exit(1)

# Sélectionner colonnes nécessaires
colonnes_necessaires = ['gravite', 'victime_type', 'categorie', 'milieu', 'age', 
                        'tranche_age_victime', 'arronco']

# Ajouter annee seulement si elle existe
if 'annee' in df_raw.columns:
    colonnes_necessaires.append('annee')

# Filtrer les colonnes qui existent réellement
colonnes_disponibles = [c for c in colonnes_necessaires if c in df_raw.columns]
df = df_raw[colonnes_disponibles].copy()

print(f"\n[INFO] Colonnes sélectionnées ({len(colonnes_disponibles)}) :")
for col in colonnes_disponibles:
    print(f"   - {col}")

# ============================================================================
# EXPLORATION DES VALEURS
# ============================================================================

print("\n" + "=" * 80)
print("[EXPLORATION] Unique values par variable catégorique")
print("=" * 80)

for col in ['gravite', 'victime_type', 'categorie', 'milieu', 'tranche_age_victime']:
    print(f"\n[{col.upper()}] ({df[col].nunique()} catégories uniques) :")
    vc = df[col].value_counts()
    for val, count in vc.items():
        pct = (count / len(df)) * 100
        print(f"   - {val}: {count} ({pct:.1f}%)")

# Statistiques age
print(f"\n[AGE] Statistiques descriptives :")
print(f"   - Min: {df['age'].min()}")
print(f"   - Max: {df['age'].max()}")
print(f"   - Mean: {df['age'].mean():.2f}")
print(f"   - Median: {df['age'].median():.2f}")
print(f"   - Std: {df['age'].std():.2f}")

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def cramer_v(chi2, n, k, r):
    """Cramer's V (sans correction de biais)."""
    return np.sqrt(chi2 / (n * (min(k, r) - 1))) if n > 0 else 0


def cramer_v_bias_corrected(chi2, n, r, k):
    """Cramer's V avec correction de Bergsma & Wicher (2013) — recommandé."""
    if n <= 1:
        return 0
    phi2 = chi2 / n
    phi2_corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    return np.sqrt(phi2_corr / denom) if denom > 0 else 0


def proportion_ci(successes, total, alpha=0.05):
    """IC 95% Wilson sur une proportion."""
    if total == 0:
        return (0.0, 0.0)
    lo, hi = proportion_confint(successes, total, alpha=alpha, method='wilson')
    return lo * 100, hi * 100

# ============================================================================
# PRÉPARATION DES DONNÉES POUR TESTS ORDINAUX
# ============================================================================

# Ordonner gravite : Léger (0) < Hospitalisé (1) < Tué (2)
gravite_order = ['Blessé léger', 'Blessé hospitalisé', 'Tué']
df['gravite_ord'] = df['gravite'].map({g: i for i, g in enumerate(gravite_order)})

print(f"\n[PREPARE] Encodage de gravite comme variable ordinale :")
for g, i in zip(gravite_order, range(len(gravite_order))):
    print(f"   - {g} = {i}")

# ============================================================================
# HYPOTHESE 1 : victime_type -> gravite
# ============================================================================

print("\n" + "=" * 80)
print("HYPOTHESE 1 : TYPE DE VICTIME -> GRAVITE DE L'ACCIDENT")
print("=" * 80)

try:
    # Tableau de contingence
    table_h1 = pd.crosstab(df['victime_type'], df['gravite'])
    
    print(f"\n[TABLE] Tableau de contingence {table_h1.shape[0]}x{table_h1.shape[1]} :")
    print(table_h1)
    
    # Chi-square test
    chi2_h1, p_h1, dof_h1, expected_h1 = chi2_contingency(table_h1)
    n_h1 = table_h1.sum().sum()
    cv_h1 = cramer_v(chi2_h1, n_h1, table_h1.shape[1], table_h1.shape[0])
    
    print(f"\n[CHI-SQUARE] Résultats du test :")
    print(f"   - Statistique chi2 = {chi2_h1:.4f}")
    print(f"   - p-value = {p_h1:.2e}")
    print(f"   - DDL = {dof_h1}")
    print(f"   - Cramer's V = {cv_h1:.4f} (taille d'effet)")
    
    # Interprétation
    if p_h1 < 0.05:
        print(f"\n[RESULTAT] [OK] H1 CONFIRMÉE : Association significative détectée (p < 0.05)")
        interpretation_h1 = "CONFIRMÉE"
    else:
        print(f"\n[RESULTAT] [FAIL] H1 INFIRMÉE : Aucune association significative (p >= 0.05)")
        interpretation_h1 = "INFIRMÉE"
    
    print(f"   - Force d'association : ", end="")
    if cv_h1 < 0.1:
        print("Faible (Cramer's V < 0.1)")
    elif cv_h1 < 0.3:
        print("Modérée (0.1 <= Cramer's V < 0.3)")
    else:
        print("Forte (Cramer's V >= 0.3)")
    
    # Graphiques
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Heatmap : tableau normalisé par victime_type (%)
    table_h1_pct = table_h1.div(table_h1.sum(axis=1), axis=0) * 100
    sns.heatmap(table_h1_pct, annot=True, fmt='.1f', cmap='YlOrRd', ax=axes[0], 
                cbar_kws={'label': 'Pourcentage (%)'})
    axes[0].set_title(f'H1 : Distribution de la gravité par type de victime (%)', 
                      fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Gravité')
    axes[0].set_ylabel('Type de victime')
    
    # Barplot empilé
    table_h1_pct.T.plot(kind='bar', stacked=True, ax=axes[1], width=0.7)
    axes[1].set_title(f'H1 : Composition de chaque catégorie de gravité', 
                      fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Gravité')
    axes[1].set_ylabel('Pourcentage (%)')
    axes[1].legend(title='Type de victime', bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45)
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "H1_victime_type_gravite.png", dpi=300, bbox_inches='tight')
    print(f"\n[SAVE] Graphiques H1 sauvegardés")
    plt.close()
    
    h1_results = {
        'hypothesis': 'H1 : victime_type -> gravite',
        'test': 'Chi-square',
        'chi2': chi2_h1,
        'p_value': p_h1,
        'dof': dof_h1,
        'cramers_v': cv_h1,
        'confirmed': interpretation_h1,
        'n': n_h1
    }
    
except Exception as e:
    print(f"[ERROR] Erreur H1 : {e}")
    h1_results = None

# ============================================================================
# HYPOTHESE 2 : age -> gravite (Kruskal-Wallis + patterns)
# ============================================================================

print("\n" + "=" * 80)
print("HYPOTHESE 2 : ÂGE -> GRAVITÉ (U-SHAPE VS MONOTONE)")
print("=" * 80)

try:
    # Grouper par gravité
    age_par_gravite = [df[df['gravite'] == g]['age'].dropna().values 
                       for g in gravite_order]
    
    print(f"\n[DESCRIPTIVE] Statistiques d'âge par gravité :")
    for g, ages in zip(gravite_order, age_par_gravite):
        print(f"   - {g}:")
        print(f"     - n = {len(ages)}")
        print(f"     - Mean = {np.mean(ages):.2f}")
        print(f"     - Median = {np.median(ages):.2f}")
        print(f"     - Std = {np.std(ages):.2f}")
    
    # Kruskal-Wallis test (non-paramétrique)
    h_stat_h2, p_h2 = kruskal(*age_par_gravite)
    
    print(f"\n[KRUSKAL-WALLIS] Résultats du test :")
    print(f"   - Statistique H = {h_stat_h2:.4f}")
    print(f"   - p-value = {p_h2:.2e}")
    
    if p_h2 < 0.05:
        print(f"\n[RESULTAT] [OK] H2 CONFIRMÉE : Âges différents selon gravité (p < 0.05)")
        interpretation_h2 = "CONFIRMÉE"
    else:
        print(f"\n[RESULTAT] [FAIL] H2 INFIRMÉE : Pas de différence d'âge selon gravité")
        interpretation_h2 = "INFIRMÉE"
    
    # Post-hoc Dunn test
    print(f"\n[DUNN POST-HOC] Comparaisons pairwise (correction Bonferroni) :")
    try:
        df_age_gravite = df[['age', 'gravite']].dropna()
        dunn_result = sp.posthoc_dunn(df_age_gravite, val_col='age', group_col='gravite')
        print(dunn_result)
    except Exception as e:
        print(f"   [WARNING] Dunn test échoué : {e}")
    
    # Graphiques
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Boxplot : age par gravité
    df_plot = df[['age', 'gravite']].dropna()
    sns.boxplot(data=df_plot, x='gravite', y='age', ax=axes[0], order=gravite_order)
    axes[0].set_title(f'H2 : Distribution d\'âge par gravité (Boxplot)', 
                      fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Gravité')
    axes[0].set_ylabel('Âge (années)')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Ligne : % cas graves par tranche d'âge
    print(f"\n[PATTERN] Analyse par tranche d'âge :")
    df['grave_binary'] = df['gravite'].isin(['Blessé hospitalisé', 'Tué']).astype(int)
    pattern_age = df.groupby('tranche_age_victime')['grave_binary'].agg(['sum', 'count'])
    pattern_age['pct_grave'] = (pattern_age['sum'] / pattern_age['count']) * 100
    pattern_age = pattern_age.sort_values('pct_grave', ascending=False)
    
    print(pattern_age[['pct_grave']])
    
    # Ordonner tranches d'âge logiquement
    age_order_map = {'0-13 ans': 0, '14-17ans': 1, '18-24 ans': 2, '25-34 ans': 3,
                     '35-44 ans': 4, '45-54 ans': 5, '55-64 ans': 6, '65-74 ans': 7, '75 ans et +': 8}
    pattern_age_sorted = df.groupby('tranche_age_victime')['grave_binary'].agg(['sum', 'count'])
    pattern_age_sorted['pct_grave'] = (pattern_age_sorted['sum'] / pattern_age_sorted['count']) * 100
    pattern_age_sorted['order'] = pattern_age_sorted.index.map(age_order_map)
    pattern_age_sorted = pattern_age_sorted.sort_values('order')
    
    axes[1].plot(range(len(pattern_age_sorted)), pattern_age_sorted['pct_grave'].values, 
                marker='o', linewidth=2, markersize=8, color='darkred')
    axes[1].set_xticks(range(len(pattern_age_sorted)))
    axes[1].set_xticklabels(pattern_age_sorted.index, rotation=45)
    axes[1].set_title(f'H2 : % cas graves (hospitalisé + tué) par tranche d\'âge', 
                      fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Tranche d\'âge')
    axes[1].set_ylabel('% de cas graves')
    axes[1].grid(alpha=0.3)
    
    # Interpréter le pattern
    pct_min = pattern_age_sorted['pct_grave'].min()
    pct_max = pattern_age_sorted['pct_grave'].max()
    if pct_max - pct_min < 5:
        pattern_type = "PLAT (peu de variation)"
    elif pattern_age_sorted.iloc[0]['pct_grave'] > 20 and pattern_age_sorted.iloc[-1]['pct_grave'] > 20:
        pattern_type = "U-SHAPE (extrêmes plus graves)"
    elif pattern_age_sorted['pct_grave'].iloc[0] > pattern_age_sorted['pct_grave'].iloc[-1]:
        pattern_type = "DÉCROISSANT (jeunes plus graves)"
    else:
        pattern_type = "CROISSANT (seniors plus graves)"
    
    print(f"\n[PATTERN] Pattern observé : {pattern_type}")
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "H2_age_gravite.png", dpi=300, bbox_inches='tight')
    print(f"\n[SAVE] Graphiques H2 sauvegardés")
    plt.close()
    
    h2_results = {
        'hypothesis': 'H2 : age -> gravite',
        'test': 'Kruskal-Wallis',
        'h_stat': h_stat_h2,
        'p_value': p_h2,
        'confirmed': interpretation_h2,
        'pattern': pattern_type
    }
    
except Exception as e:
    print(f"[ERROR] Erreur H2 : {e}")
    h2_results = None

# ============================================================================
# HYPOTHESE 3 : milieu -> gravite
# ============================================================================

print("\n" + "=" * 80)
print("HYPOTHESE 3 : MILIEU (EN-AGG VS HORS-AGG) -> GRAVITÉ")
print("=" * 80)

try:
    # Tableau de contingence
    table_h3 = pd.crosstab(df['milieu'], df['gravite'])
    
    print(f"\n[TABLE] Tableau de contingence {table_h3.shape[0]}x{table_h3.shape[1]} :")
    print(table_h3)
    
    # Chi-square test
    chi2_h3, p_h3, dof_h3, expected_h3 = chi2_contingency(table_h3)
    n_h3 = table_h3.sum().sum()
    cv_h3 = cramer_v(chi2_h3, n_h3, table_h3.shape[1], table_h3.shape[0])
    
    print(f"\n[CHI-SQUARE] Résultats du test :")
    print(f"   - Statistique chi2 = {chi2_h3:.4f}")
    print(f"   - p-value = {p_h3:.2e}")
    print(f"   - Cramer's V = {cv_h3:.4f}")
    
    if p_h3 < 0.05:
        print(f"\n[RESULTAT] [OK] H3 CONFIRMÉE : Association significative (p < 0.05)")
        interpretation_h3 = "CONFIRMÉE"
    else:
        print(f"\n[RESULTAT] [FAIL] H3 INFIRMÉE : Aucune association significative")
        interpretation_h3 = "INFIRMÉE"
    
    # Graphiques
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # Heatmap
    table_h3_pct = table_h3.div(table_h3.sum(axis=1), axis=0) * 100
    sns.heatmap(table_h3_pct, annot=True, fmt='.1f', cmap='YlGnBu', ax=axes[0], 
                cbar_kws={'label': 'Pourcentage (%)'})
    axes[0].set_title(f'H3 : Distribution de gravité par milieu (%)', 
                      fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Gravité')
    axes[0].set_ylabel('Milieu')
    
    # Barplot comparatif
    table_h3_pct.T.plot(kind='bar', ax=axes[1], width=0.7)
    axes[1].set_title(f'H3 : Comparaison En-Agg vs Hors-Agg', 
                      fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Gravité')
    axes[1].set_ylabel('Pourcentage (%)')
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45)
    axes[1].legend(title='Milieu')
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "H3_milieu_gravite.png", dpi=300, bbox_inches='tight')
    print(f"\n[SAVE] Graphiques H3 sauvegardés")
    plt.close()
    
    h3_results = {
        'hypothesis': 'H3 : milieu -> gravite',
        'test': 'Chi-square',
        'chi2': chi2_h3,
        'p_value': p_h3,
        'cramers_v': cv_h3,
        'confirmed': interpretation_h3,
        'n': n_h3
    }
    
except Exception as e:
    print(f"[ERROR] Erreur H3 : {e}")
    h3_results = None

# ============================================================================
# HYPOTHESE 4 : victime_type x milieu -> gravite (INTERACTION)
# ============================================================================

print("\n" + "=" * 80)
print("HYPOTHESE 4 : INTERACTION victime_type x milieu -> GRAVITÉ")
print("(Vrai test d'interaction via Likelihood Ratio Test sur régression logistique)")
print("=" * 80)

try:
    df['grave_binary'] = df['gravite'].isin(['Blessé hospitalisé', 'Tué']).astype(int)
    df_h4 = df[['grave_binary', 'victime_type', 'milieu']].dropna().copy()

    # Filtrer les combinaisons trop rares (<30 obs) qui rendent la matrice
    # singulière dans le modèle d'interaction.
    counts = df_h4.groupby(['victime_type', 'milieu']).size().reset_index(name='n')
    keep_combos = counts[counts['n'] >= 30][['victime_type', 'milieu']]
    df_h4 = df_h4.merge(keep_combos, on=['victime_type', 'milieu'])
    print(f"   [INFO] Combinaisons retenues (n>=30) : {len(keep_combos)} sur {len(counts)}")
    print(f"   [INFO] N obs final : {len(df_h4)}")

    df_h4['victime_type'] = df_h4['victime_type'].astype('category')
    df_h4['milieu'] = df_h4['milieu'].astype('category')

    # Modèle réduit (effets principaux) vs modèle complet (avec interaction)
    model_main = smf.logit(
        'grave_binary ~ C(victime_type) + C(milieu)', data=df_h4
    ).fit(disp=False, method='bfgs', maxiter=200)
    model_full = smf.logit(
        'grave_binary ~ C(victime_type) * C(milieu)', data=df_h4
    ).fit(disp=False, method='bfgs', maxiter=200)

    # Likelihood Ratio Test
    lr_stat = 2 * (model_full.llf - model_main.llf)
    df_diff = int(model_full.df_model - model_main.df_model)
    from scipy.stats import chi2 as chi2_dist
    p_h4 = float(chi2_dist.sf(lr_stat, df_diff))

    print(f"\n[LRT] Test du rapport de vraisemblance (modèle complet vs sans interaction) :")
    print(f"   - LL modèle réduit  = {model_main.llf:.2f}")
    print(f"   - LL modèle complet = {model_full.llf:.2f}")
    print(f"   - Statistique LR    = {lr_stat:.4f}")
    print(f"   - DDL différence    = {df_diff}")
    print(f"   - p-value           = {p_h4:.2e}")

    # Pseudo-R2 McFadden pour la taille d'effet (modèle complet vs nul)
    model_null = smf.logit('grave_binary ~ 1', data=df_h4).fit(disp=False)
    pseudo_r2_full = 1 - (model_full.llf / model_null.llf)
    pseudo_r2_main = 1 - (model_main.llf / model_null.llf)
    delta_r2 = pseudo_r2_full - pseudo_r2_main
    print(f"\n[EFFET] Apport de l'interaction au pouvoir explicatif :")
    print(f"   - Pseudo-R2 (effets principaux) = {pseudo_r2_main:.4f}")
    print(f"   - Pseudo-R2 (avec interaction)  = {pseudo_r2_full:.4f}")
    print(f"   - Delta pseudo-R2 (interaction)     = {delta_r2:.4f}")

    # Pour cohérence avec les autres synthèses : on garde aussi le chi2 brut de
    # crosstab à des fins descriptives uniquement (NE TESTE PAS l'interaction).
    table_h4 = pd.crosstab([df['victime_type'], df['milieu']], df['gravite'])
    chi2_h4, _, dof_h4, _ = chi2_contingency(table_h4)
    n_h4 = int(table_h4.sum().sum())
    cv_h4 = cramer_v_bias_corrected(chi2_h4, n_h4, table_h4.shape[0], table_h4.shape[1])

    if p_h4 < 0.05:
        print(f"\n[RESULTAT] [OK] H4 CONFIRMÉE : interaction statistiquement significative")
        interpretation_h4 = "CONFIRMÉE"
    else:
        print(f"\n[RESULTAT] [FAIL] H4 INFIRMÉE : aucune interaction significative")
        interpretation_h4 = "INFIRMÉE"
    
    # Identifier les combinaisons les plus dangereuses
    print(f"\n[DANGEREUX] Top 3 combinaisons les plus graves :")
    
    # % de cas graves (hospitalisé + tué) par combinaison
    df['grave_binary'] = df['gravite'].isin(['Blessé hospitalisé', 'Tué']).astype(int)
    danger_matrix = df.groupby(['victime_type', 'milieu'])['grave_binary'].agg(['sum', 'count'])
    danger_matrix['pct_grave'] = (danger_matrix['sum'] / danger_matrix['count']) * 100
    danger_matrix = danger_matrix.sort_values('pct_grave', ascending=False)
    
    for i, (idx, row) in enumerate(danger_matrix.head(3).iterrows(), 1):
        vt, m = idx
        ci_lo, ci_hi = proportion_ci(int(row['sum']), int(row['count']))
        print(f"   {i}. {vt} + {m} : {row['pct_grave']:.1f}% [IC95 {ci_lo:.1f}–{ci_hi:.1f}] cas graves (n={int(row['count'])})")
    
    # Heatmap : % cas graves
    danger_pivot = danger_matrix['pct_grave'].unstack(fill_value=0)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(danger_pivot, annot=True, fmt='.1f', cmap='RdYlGn_r', ax=ax,
                cbar_kws={'label': '% cas graves'}, vmin=0, vmax=100)
    ax.set_title(f'H4 : % de cas graves (hospitalisé + tué) par type de victime x milieu', 
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Milieu')
    ax.set_ylabel('Type de victime')
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "H4_interaction_victime_milieu.png", dpi=300, bbox_inches='tight')
    print(f"\n[SAVE] Graphiques H4 sauvegardés")
    plt.close()
    
    h4_results = {
        'hypothesis': 'H4 : victime_type x milieu -> gravite',
        'test': 'Chi-square (interaction)',
        'chi2': chi2_h4,
        'p_value': p_h4,
        'cramers_v': cv_h4,
        'confirmed': interpretation_h4,
        'n': n_h4,
        'top_danger': danger_matrix.head(3)
    }
    
except Exception as e:
    print(f"[ERROR] Erreur H4 : {e}")
    h4_results = None

# ============================================================================
# HYPOTHESE 5 : categorie -> gravite (vs H1)
# ============================================================================

print("\n" + "=" * 80)
print("HYPOTHESE 5 : CATÉGORIE (PIÉTON VS CONDUCTEUR VS PASSAGER) -> GRAVITÉ")
print("=" * 80)

try:
    # Tableau de contingence
    table_h5 = pd.crosstab(df['categorie'], df['gravite'])
    
    print(f"\n[TABLE] Tableau de contingence {table_h5.shape[0]}x{table_h5.shape[1]} :")
    print(table_h5)
    
    # Chi-square test
    chi2_h5, p_h5, dof_h5, expected_h5 = chi2_contingency(table_h5)
    n_h5 = table_h5.sum().sum()
    cv_h5 = cramer_v(chi2_h5, n_h5, table_h5.shape[1], table_h5.shape[0])
    
    print(f"\n[CHI-SQUARE] Résultats du test :")
    print(f"   - Statistique chi2 = {chi2_h5:.4f}")
    print(f"   - p-value = {p_h5:.2e}")
    print(f"   - Cramer's V = {cv_h5:.4f}")
    
    if p_h5 < 0.05:
        print(f"\n[RESULTAT] [OK] H5 CONFIRMÉE : Association significative (p < 0.05)")
        interpretation_h5 = "CONFIRMÉE"
    else:
        print(f"\n[RESULTAT] [FAIL] H5 INFIRMÉE : Aucune association significative")
        interpretation_h5 = "INFIRMÉE"
    
    # Comparaison H1 vs H5
    print(f"\n[COMPARAISON] H1 vs H5 : Quel prédicteur est meilleur ?")
    print(f"   - Cramer's V (H1 : victime_type) = {cv_h1:.4f}")
    print(f"   - Cramer's V (H5 : categorie) = {cv_h5:.4f}")
    
    if cv_h1 > cv_h5:
        best_predictor = "victime_type (H1)"
        diff = cv_h1 - cv_h5
    else:
        best_predictor = "categorie (H5)"
        diff = cv_h5 - cv_h1
    
    print(f"\n   => {best_predictor} explique mieux la gravité (+{diff:.4f} Cramer's V)")
    
    # Graphiques
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # Heatmap
    table_h5_pct = table_h5.div(table_h5.sum(axis=1), axis=0) * 100
    sns.heatmap(table_h5_pct, annot=True, fmt='.1f', cmap='PuBu', ax=axes[0],
                cbar_kws={'label': 'Pourcentage (%)'})
    axes[0].set_title(f'H5 : Distribution de gravité par catégorie (%)', 
                      fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Gravité')
    axes[0].set_ylabel('Catégorie')
    
    # Comparaison Cramer's V
    comparison_df = pd.DataFrame({
        'HYPOTHESE': ['H1 : victime_type', 'H5 : categorie'],
        'Cramer\'s V': [cv_h1, cv_h5]
    })
    bars = axes[1].bar(comparison_df['HYPOTHESE'], comparison_df['Cramer\'s V'], 
                       color=['#1f77b4', '#ff7f0e'], width=0.6)
    axes[1].set_title(f'H1 vs H5 : Force d\'association (Cramer\'s V)', 
                      fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Cramer\'s V')
    axes[1].set_ylim(0, max(cv_h1, cv_h5) * 1.2)
    for bar in bars:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "H5_categorie_gravite.png", dpi=300, bbox_inches='tight')
    print(f"\n[SAVE] Graphiques H5 sauvegardés")
    plt.close()
    
    h5_results = {
        'hypothesis': 'H5 : categorie -> gravite',
        'test': 'Chi-square',
        'chi2': chi2_h5,
        'p_value': p_h5,
        'cramers_v': cv_h5,
        'confirmed': interpretation_h5,
        'n': n_h5,
        'best_predictor': best_predictor
    }
    
except Exception as e:
    print(f"[ERROR] Erreur H5 : {e}")
    h5_results = None

# ============================================================================
# SYNTHÈSE FINALE
# ============================================================================

print("\n" + "=" * 80)
print("SYNTHÈSE FINALE : RÉSUMÉ DE TOUS LES TESTS")
print("=" * 80)

# Tableau récapitulatif
synthesis_data = []

if h1_results:
    synthesis_data.append({
        'HYPOTHESE': h1_results['hypothesis'],
        'Test': h1_results['test'],
        'Statistique': f"{h1_results['chi2']:.4f}",
        'p-value': f"{h1_results['p_value']:.2e}",
        'Cramer\'s V': f"{h1_results['cramers_v']:.4f}",
        'Confirmée': h1_results['confirmed']
    })

if h2_results:
    synthesis_data.append({
        'HYPOTHESE': h2_results['hypothesis'],
        'Test': h2_results['test'],
        'Statistique': f"{h2_results['h_stat']:.4f}",
        'p-value': f"{h2_results['p_value']:.2e}",
        'Cramer\'s V': '---',
        'Confirmée': h2_results['confirmed']
    })

if h3_results:
    synthesis_data.append({
        'HYPOTHESE': h3_results['hypothesis'],
        'Test': h3_results['test'],
        'Statistique': f"{h3_results['chi2']:.4f}",
        'p-value': f"{h3_results['p_value']:.2e}",
        'Cramer\'s V': f"{h3_results['cramers_v']:.4f}",
        'Confirmée': h3_results['confirmed']
    })

if h4_results:
    synthesis_data.append({
        'HYPOTHESE': h4_results['hypothesis'],
        'Test': h4_results['test'],
        'Statistique': f"{h4_results['chi2']:.4f}",
        'p-value': f"{h4_results['p_value']:.2e}",
        'Cramer\'s V': f"{h4_results['cramers_v']:.4f}",
        'Confirmée': h4_results['confirmed']
    })

if h5_results:
    synthesis_data.append({
        'HYPOTHESE': h5_results['hypothesis'],
        'Test': h5_results['test'],
        'Statistique': f"{h5_results['chi2']:.4f}",
        'p-value': f"{h5_results['p_value']:.2e}",
        'Cramer\'s V': f"{h5_results['cramers_v']:.4f}",
        'Confirmée': h5_results['confirmed']
    })

synthesis_df = pd.DataFrame(synthesis_data)

# Correction pour tests multiples (Benjamini-Hochberg, contrôle du FDR)
print("\n[MULTITESTS] Correction Benjamini-Hochberg (FDR) sur les 5 hypothèses :")
raw_pvals = []
for r in [h1_results, h2_results, h3_results, h4_results, h5_results]:
    if r is not None:
        raw_pvals.append(r['p_value'])
if raw_pvals:
    reject, p_adj, _, _ = multipletests(raw_pvals, alpha=0.05, method='fdr_bh')
    synthesis_df['p_value_BH'] = [f"{p:.2e}" for p in p_adj]
    synthesis_df['Significatif_FDR'] = ['OUI' if r else 'NON' for r in reject]
    for h, p_raw, p_corr, sig in zip(synthesis_df['HYPOTHESE'], raw_pvals, p_adj, reject):
        print(f"   - {h}: p={p_raw:.2e} -> p_BH={p_corr:.2e} ({'OUI' if sig else 'NON'})")

print("\n[TABLEAU] Résumé de tous les tests (avec correction FDR) :")
print(synthesis_df.to_string(index=False))

# Sauvegarder dans PostgreSQL
write_table(synthesis_df, 'synthesis_all_tests', if_exists='replace')
print(f"\n[DB] Synthèse stockée dans la table 'synthesis_all_tests' (PostgreSQL)")

# Graphique : Force d'association
fig, ax = plt.subplots(figsize=(10, 6))

cramers_values = []
hypotheses_labels = []

if h1_results:
    cramers_values.append(h1_results['cramers_v'])
    hypotheses_labels.append('H1 : victime_type')
if h3_results:
    cramers_values.append(h3_results['cramers_v'])
    hypotheses_labels.append('H3 : milieu')
if h4_results:
    cramers_values.append(h4_results['cramers_v'])
    hypotheses_labels.append('H4 : interaction')
if h5_results:
    cramers_values.append(h5_results['cramers_v'])
    hypotheses_labels.append('H5 : categorie')

colors = ['#2ecc71' if v > 0.1 else '#f39c12' for v in cramers_values]
bars = ax.barh(hypotheses_labels, cramers_values, color=colors, edgecolor='black', linewidth=1.5)

ax.set_xlabel('Cramer\'s V (Force d\'association)', fontsize=12, fontweight='bold')
ax.set_title('Comparaison de la Force d\'Association par HYPOTHESE', 
             fontsize=13, fontweight='bold')
ax.set_xlim(0, max(cramers_values) * 1.2)

for i, (bar, val) in enumerate(zip(bars, cramers_values)):
    ax.text(val + 0.01, i, f'{val:.4f}', va='center', fontsize=10, fontweight='bold')

ax.axvline(x=0.1, color='red', linestyle='--', linewidth=2, alpha=0.5, label='Seuil faible (0.1)')
ax.legend()
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "synthesis_cramers_v_comparison.png", dpi=300, bbox_inches='tight')
print(f"[SAVE] Graphique Cramer's V comparatif sauvegardé")
plt.close()

# ============================================================================
# CONCLUSIONS FINALES
# ============================================================================

print("\n" + "=" * 80)
print("CONCLUSIONS ET RECOMMANDATIONS")
print("=" * 80)

print(f"\n[TOP FACTORS] Top 3 facteurs de risque identifiés :")

all_cramers = {}
if h1_results:
    all_cramers['H1 : victime_type'] = h1_results['cramers_v']
if h3_results:
    all_cramers['H3 : milieu'] = h3_results['cramers_v']
if h4_results:
    all_cramers['H4 : interaction'] = h4_results['cramers_v']
if h5_results:
    all_cramers['H5 : categorie'] = h5_results['cramers_v']

sorted_factors = sorted(all_cramers.items(), key=lambda x: x[1], reverse=True)
for i, (factor, cramers) in enumerate(sorted_factors[:3], 1):
    print(f"   {i}. {factor} (Cramer's V = {cramers:.4f})")

print(f"\n[NEXT STEPS] Étapes recommandées :")
print(f"   1. Valider les résultats significatifs (p < 0.05) avec interprétation métier")
print(f"   2. Explorer les interactions entre facteurs (ex: H4)")
print(f"   3. Modéliser avec régression logistique pour prédiction de gravité")
print(f"   4. Générer rapport pour décideurs avec recommandations ciblées")

print(f"\n[DONE] Analyse terminée. Tous les résultats ont été sauvegardés dans results/")
print("=" * 80 + "\n")
