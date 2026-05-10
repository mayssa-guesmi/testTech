"""
ÉTAPE 2 : NETTOYAGE DES DONNÉES
Pipeline : drop colonnes très incomplètes, trim, suppression doublons,
gestion des manquants (drop sur variables clés, "Inconnu" sur catégorielles
secondaires). On NE LabelEncode PAS : les scripts d'analyse ont besoin des
labels lisibles ; l'encodage one-hot se fait au moment de la modélisation.

CHARGEMENT DEPUIS PostgreSQL - RÉSULTATS VERS PostgreSQL (pas de fichiers CSV)
"""

import pandas as pd
import numpy as np
from db_config import read_table, write_table, get_row_count
import warnings

warnings.filterwarnings('ignore')

# Variables clés : si manquantes, on supprime la ligne (pas d'imputation
# arbitraire qui biaiserait tests stats et régression).
KEY_VARS = ['gravite', 'victime_type', 'age', 'milieu', 'categorie']

print("=" * 80)
print("ÉTAPE 2 : NETTOYAGE ET PRÉPARATION DES DONNÉES")
print("=" * 80)

print(f"\n[DB] Chargement depuis PostgreSQL (table: data_raw)...")
df = read_table('data_raw')
n_initial = len(df)
print(f"[OK] Dataset chargé : {df.shape[0]} lignes x {df.shape[1]} colonnes")

# 1. Suppression des colonnes >50% manquantes
print("\n[STEP1] Suppression colonnes >50% manquantes")
missing_pct = df.isnull().mean() * 100
to_drop = missing_pct[missing_pct > 50].index.tolist()
if to_drop:
    print(f"   Colonnes supprimées : {to_drop}")
    df = df.drop(columns=to_drop)
else:
    print("   Aucune colonne à supprimer")

# 2. Trim espaces sur colonnes texte
print("\n[STEP2] Strip whitespace colonnes texte")
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].astype(str).str.strip()
    # Normaliser les "nan" string -> NaN réel
    df[col] = df[col].replace({'nan': np.nan, '': np.nan, 'None': np.nan})

# 3. Suppression doublons
n_before = len(df)
df = df.drop_duplicates()
print(f"\n[STEP3] Doublons supprimés : {n_before - len(df)}")

# 4. Drop des lignes avec valeurs manquantes sur variables clés
print("\n[STEP4] Drop lignes avec NaN sur variables clés")
key_present = [c for c in KEY_VARS if c in df.columns]
n_before = len(df)
df = df.dropna(subset=key_present)
print(f"   Variables clés vérifiées : {key_present}")
print(f"   Lignes supprimées : {n_before - len(df)}")

# 5. Imputation conservatrice "Inconnu" sur catégorielles secondaires
print("\n[STEP5] Imputation 'Inconnu' sur catégorielles secondaires restantes")
for col in df.select_dtypes(include='object').columns:
    n_missing = df[col].isnull().sum()
    if n_missing > 0:
        df[col] = df[col].fillna('Inconnu')
        print(f"   {col} : {n_missing} valeurs imputées")

# 6. Cast types sûrs
if 'age' in df.columns:
    df['age'] = pd.to_numeric(df['age'], errors='coerce')
    df = df.dropna(subset=['age'])
    df['age'] = df['age'].astype(int)

if 'annee' in df.columns:
    df['annee'] = pd.to_numeric(df['annee'], errors='coerce').astype('Int64')

# 7. Chargement dans PostgreSQL
write_table(df, 'data_clean', if_exists='replace')

print("\n" + "=" * 80)
print("[SUMMARY]")
print("=" * 80)
print(f"   Lignes initiales      : {n_initial}")
print(f"   Lignes finales        : {len(df)}")
print(f"   Taux de conservation  : {len(df)/n_initial*100:.1f}%")
print(f"   Colonnes finales      : {df.shape[1]}")
print(f"   Valeurs manquantes    : {df.isnull().sum().sum()}")
count = get_row_count('data_clean')
print(f"\n[DB] Table 'data_clean' créée avec {count} lignes dans PostgreSQL")
print(f"[NOTE] Pas de fichier CSV - données stockées en base de données")
