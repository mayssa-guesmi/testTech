"""
ÉTAPE 3 : EXPLORATORY DATA ANALYSIS (EDA)
Analyse exploratoire complète des données nettoyées
CHARGEMENT DEPUIS PostgreSQL
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from db_config import read_table
import warnings

warnings.filterwarnings('ignore')

# Configuration
PLOTS_DIR = Path("plots")

# Création du répertoire pour les plots
PLOTS_DIR.mkdir(exist_ok=True)

# Configuration de l'apparence
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 80)
print("ETAPE 3 : EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 80)

# Chargement des données depuis PostgreSQL
print(f"\n[DB] Chargement depuis PostgreSQL (table: data_clean)")
df = read_table('data_clean')
print(f"[OK] Dataset charge : {df.shape[0]} lignes x {df.shape[1]} colonnes\n")

# 1. STATISTIQUES DESCRIPTIVES
print("=" * 80)
print("[STEP1] STATISTIQUES DESCRIPTIVES")
print("=" * 80)

print("\n[SUMMARY] Vue d'ensemble :")
print(df.describe())

print("\n[INFO] Informations detaillees :")
print(df.info())

# Separation des colonnes numeriques et categoriqu
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

print(f"\n[NUMERIC] Colonnes numeriques : {len(numeric_cols)}")
print(f"   {numeric_cols}")

print(f"\n[CATEGORICAL] Colonnes categoriqu/encodees : {len(categorical_cols)}")
print(f"   {categorical_cols}")

# 2. DISTRIBUTION DES VARIABLES NUMERIQUES
print("\n" + "=" * 80)
print("[STEP2] DISTRIBUTION DES VARIABLES NUMERIQUES")
print("=" * 80)

print("\n[HISTOGRAMS] Histogrammes - Distribution de chaque variable :")

# Création d'une grille de subplots
n_cols = 3
n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
axes = axes.flatten()

for idx, col in enumerate(numeric_cols):
    ax = axes[idx]
    
    # Histogramme
    ax.hist(df[col].dropna(), bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    ax.set_title(f'Distribution de {col}', fontsize=12, fontweight='bold')
    ax.set_xlabel(col)
    ax.set_ylabel('Fréquence')
    ax.grid(axis='y', alpha=0.3)
    
    # Statistiques
    stats_text = f"μ={df[col].mean():.2f}\nσ={df[col].std():.2f}\nmed={df[col].median():.2f}"
    ax.text(0.98, 0.97, stats_text, transform=ax.transAxes, 
            fontsize=9, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Suppression des axes vides
for idx in range(len(numeric_cols), len(axes)):
    fig.delaxes(axes[idx])

plt.tight_layout()
plt.savefig(PLOTS_DIR / "01_histograms.png", dpi=300, bbox_inches='tight')
print("[OK] Graphique sauvegarde : 01_histograms.png")
plt.close()

# 3. BOXPLOTS - DETECTION DES OUTLIERS
print("\n[BOXPLOTS] Boxplots - Detection des valeurs aberrantes :")

fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
axes = axes.flatten()

for idx, col in enumerate(numeric_cols):
    ax = axes[idx]
    
    ax.boxplot(df[col].dropna())
    ax.set_title(f'Boxplot de {col}', fontsize=12, fontweight='bold')
    ax.set_ylabel(col)
    ax.grid(axis='y', alpha=0.3)
    
    # Calcul des outliers (méthode IQR)
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)][col]
    
    if len(outliers) > 0:
        outlier_text = f"Outliers: {len(outliers)} ({len(outliers)/len(df)*100:.1f}%)"
        ax.text(0.98, 0.02, outlier_text, transform=ax.transAxes, 
                fontsize=9, verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

for idx in range(len(numeric_cols), len(axes)):
    fig.delaxes(axes[idx])

plt.tight_layout()
plt.savefig(PLOTS_DIR / "02_boxplots.png", dpi=300, bbox_inches='tight')
print("[OK] Graphique sauvegarde : 02_boxplots.png")
plt.close()

# 4. CORRELATIONS
print("\n" + "=" * 80)
print("[STEP3] ANALYSE DES CORRELATIONS")
print("=" * 80)

if len(numeric_cols) > 1:
    print("\n[CORRELATION] Matrice de correlation (Pearson) :")
    correlation_matrix = df[numeric_cols].corr()
    print(correlation_matrix)
    
    # Heatmap de correlation
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                ax=ax, vmin=-1, vmax=1)
    ax.set_title('Matrice de Correlation - Pearson', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "03_correlation_heatmap.png", dpi=300, bbox_inches='tight')
    print("\n[OK] Heatmap de correlation sauvegardee : 03_correlation_heatmap.png")
    plt.close()
    
    # Correlations les plus fortes
    print("\n[STRONG_CORR] Correlations les plus fortes (top 10) :")
    
    # Flatten la matrice de corrélation
    corr_pairs = []
    for i in range(len(correlation_matrix.columns)):
        for j in range(i+1, len(correlation_matrix.columns)):
            corr_pairs.append({
                'Variable1': correlation_matrix.columns[i],
                'Variable2': correlation_matrix.columns[j],
                'Correlation': correlation_matrix.iloc[i, j]
            })
    
    corr_df = pd.DataFrame(corr_pairs)
    corr_df['Abs_Correlation'] = corr_df['Correlation'].abs()
    corr_df = corr_df.sort_values('Abs_Correlation', ascending=False)
    
    print(corr_df.head(10)[['Variable1', 'Variable2', 'Correlation']].to_string(index=False))
else:
    print("[WARNING] Impossible de calculer les correlations : au moins 2 variables numeriques necessaires")

# 5. DISTRIBUTION DES VARIABLES CATEGORIQU
print("\n" + "=" * 80)
print("[STEP4] DISTRIBUTION DES VARIABLES CATEGORIQU/ENCODEES")
print("=" * 80)

if len(categorical_cols) > 0:
    print("\n[CATEGORICAL] Nombre de categories uniques :")
    for col in categorical_cols:
        unique_count = df[col].nunique()
        print(f"   * {col} : {unique_count} categories uniques")

# 6. PATTERNS VISUELS - PAIRPLOT (si possible)
print("\n" + "=" * 80)
print("[STEP5] PATTERNS VISUELS - ANALYSE MULTIVARIEE")
print("=" * 80)

if len(numeric_cols) >= 2:
    print("\n[PAIRPLOT] Matrice de scatter plots (pairplot) :")
    
    # Limiter le nombre de variables pour la clarte
    n_vars_for_pairplot = min(4, len(numeric_cols))
    selected_cols = numeric_cols[:n_vars_for_pairplot]
    
    fig = plt.figure(figsize=(12, 12))
    pairplot = sns.pairplot(df[selected_cols], diag_kind='hist', plot_kws={'alpha': 0.6})
    pairplot.fig.suptitle('Matrice de Scatter Plots - Variables Selectionnees', 
                          fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "04_pairplot.png", dpi=300, bbox_inches='tight')
    print("[OK] Pairplot sauvegarde : 04_pairplot.png")
    plt.close()

# 7. RESUME OBSERVATIONNEL
print("\n" + "=" * 80)
print("[OBSERVATIONS] RESUME DES OBSERVATIONS CLES")
print("=" * 80)

observations = []

# Observations numeriques
print("\n[NUMERIC] Variables Numeriques :")
for col in numeric_cols:
    skewness = df[col].skew()
    kurtosis = df[col].kurtosis()
    cv = (df[col].std() / df[col].mean() * 100) if df[col].mean() != 0 else np.inf
    
    skew_interp = "asymetrique droite" if skewness > 0 else "asymetrique gauche" if skewness < 0 else "symetrique"
    
    obs = f"   * {col}:"
    obs += f"\n      - Distribution : {skew_interp} (skewness={skewness:.2f})"
    obs += f"\n      - Coefficient de variation : {cv:.2f}%"
    obs += f"\n      - Plage : [{df[col].min():.2f}, {df[col].max():.2f}]"
    
    print(obs)
    observations.append(obs)

# Observations categoriqu
print("\n[CATEGORICAL] Variables Categoriqu :")
for col in categorical_cols:
    top_categories = df[col].value_counts().head(3)
    diversity = df[col].nunique()
    
    obs = f"   * {col}:"
    obs += f"\n      - {diversity} categories uniques"
    obs += f"\n      - Top 3 : {', '.join([f'{cat}' for cat in top_categories.index])}"
    
    print(obs)
    observations.append(obs)

# Patterns remarquables
print("\n[PATTERNS] Patterns Remarquables :")

# Detection de valeurs aberrantes globales
total_outliers = 0
for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)][col]
    total_outliers += len(outliers)

print(f"   * Total d'outliers detectes : {total_outliers} ({total_outliers/len(df)*100:.2f}% du dataset)")

# Asymetries
high_skew = [col for col in numeric_cols if abs(df[col].skew()) > 1]
if high_skew:
    print(f"   * Variables fortement asymetriques : {', '.join(high_skew)}")

# Correlations fortes
if len(numeric_cols) > 1 and len(corr_df) > 0:
    strong_corr = corr_df[corr_df['Abs_Correlation'] > 0.7]
    if len(strong_corr) > 0:
        print(f"   * Correlations fortes detectees : {len(strong_corr)} paires")
        for _, row in strong_corr.head(3).iterrows():
            print(f"     - {row['Variable1']} <-> {row['Variable2']} : {row['Correlation']:.3f}")

print("\n" + "=" * 80)
print("[DONE] ANALYSE EXPLORATOIRE COMPLETEE")
print("=" * 80)
print(f"\n[FILES] Fichiers generes dans le dossier 'plots/' :")
print(f"   [OK] 01_histograms.png")
print(f"   [OK] 02_boxplots.png")
print(f"   [OK] 03_correlation_heatmap.png")
print(f"   [OK] 04_pairplot.png")

print("\n" + "=" * 80)
print("[IMPORTANT] REMARQUE IMPORTANTE")
print("=" * 80)
print("""
[STOP] A ce stade, nous avons observe les donnees, identifie les patterns visuels 
et les proprietes statistiques.

[HYPOTHESIS] AUCUNE hypothese n'a ete formulee.

[WAIT] En attente de vos resultats et observations avant de continuer 
   a l'etape de test des hypotheses statistiques.
""")
print("=" * 80 + "\n")
