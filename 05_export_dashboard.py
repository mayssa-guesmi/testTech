"""
ETAPE 5 : EXPORT DES DONNÉES POUR LOOKER STUDIO (VERS PostgreSQL)
==================================================================

Génère des agrégations optimisées pour visualisation Looker Studio,
stockées directement dans PostgreSQL :
- by_victime_type : Agrégation par type de victime
- by_age_tranche : Distribution par tranche d'âge
- by_milieu_type : Croisement victime_type x milieu (pour H4)
- synthesis_kpis : KPIs clés pour tableaux de bord
"""

import pandas as pd
import numpy as np
from pathlib import Path
from db_config import read_table, write_table

# ==============================================================================
# CONFIGURATION
# ==============================================================================

DASHBOARD_DIR = Path("dashboard")
DASHBOARD_DIR.mkdir(exist_ok=True)

print("=" * 80)
print("ETAPE 5 : EXPORT POUR LOOKER STUDIO (→ PostgreSQL)")
print("=" * 80)

# ==============================================================================
# CHARGEMENT DES DONNÉES
# ==============================================================================

print("\n[DB] Chargement depuis PostgreSQL (table: data_clean)...")
df = read_table('data_clean')
print(f"[OK] Dataset chargé : {df.shape[0]} lignes x {df.shape[1]} colonnes")

# Définir gravité comme variable catégorique ordonnée
gravite_order = ['Blessé léger', 'Blessé hospitalisé', 'Tué']

# ==============================================================================
# 1. BY_VICTIME_TYPE
# ==============================================================================

print("\n[EXPORT 1/5] Création de la table by_victime_type...")

if 'victime_type' in df.columns and 'gravite' in df.columns:
    agg_victime = df.groupby('victime_type', observed=True).size().reset_index(name='nb_total')
    
    # Compter cas graves (Blessé hospitalisé + Tué)
    df_graves = df[df['gravite'].isin(['Blessé hospitalisé', 'Tué'])]
    df_tues = df[df['gravite'] == 'Tué']
    
    graves_by_victime = df_graves.groupby('victime_type', observed=True).size().reset_index(name='nb_graves')
    tues_by_victime = df_tues.groupby('victime_type', observed=True).size().reset_index(name='nb_tues')
    
    # Fusion
    agg_victime = agg_victime.merge(graves_by_victime, on='victime_type', how='left').fillna(0)
    agg_victime = agg_victime.merge(tues_by_victime, on='victime_type', how='left').fillna(0)
    
    # Calculs des pourcentages
    agg_victime['pct_graves'] = (agg_victime['nb_graves'] / agg_victime['nb_total'] * 100).round(2)
    agg_victime['pct_tues'] = (agg_victime['nb_tues'] / agg_victime['nb_total'] * 100).round(2)
    
    # Arrondir les counts en entiers
    agg_victime['nb_total'] = agg_victime['nb_total'].astype(int)
    agg_victime['nb_graves'] = agg_victime['nb_graves'].astype(int)
    agg_victime['nb_tues'] = agg_victime['nb_tues'].astype(int)
    
    # Garder colonnes spécifiées
    agg_victime = agg_victime[['victime_type', 'nb_total', 'nb_graves', 'pct_graves', 'pct_tues']]
    agg_victime = agg_victime.sort_values('nb_total', ascending=False)
    
    write_table(agg_victime, 'by_victime_type', if_exists='replace')
    print(f"   ✓ DB: {len(agg_victime)} types de victime sauvegardés")
    print(agg_victime.to_string(index=False))

# ==============================================================================
# 2. BY_AGE_TRANCHE
# ==============================================================================

print("\n[EXPORT 2/5] Création de la table by_age_tranche...")

if 'tranche_age_victime' in df.columns and 'gravite' in df.columns:
    # Ordre exact des tranches
    tranche_order = [
        '0-13 ans',
        '14-17ans',
        '18-24 ans',
        '25-34 ans',
        '35-44 ans',
        '45-54 ans',
        '55-64 ans',
        '65-74 ans',
        '75 ans et +'
    ]
    
    agg_age = df.groupby('tranche_age_victime', observed=True).size().reset_index(name='nb_total')
    
    df_graves_age = df[df['gravite'].isin(['Blessé hospitalisé', 'Tué'])]
    graves_by_age = df_graves_age.groupby('tranche_age_victime', observed=True).size().reset_index(name='nb_graves')
    
    agg_age = agg_age.merge(graves_by_age, on='tranche_age_victime', how='left').fillna(0)
    agg_age['pct_graves'] = (agg_age['nb_graves'] / agg_age['nb_total'] * 100).round(2)
    
    agg_age['nb_total'] = agg_age['nb_total'].astype(int)
    agg_age['nb_graves'] = agg_age['nb_graves'].astype(int)
    
    # Renommer pour sortie
    agg_age = agg_age.rename(columns={'tranche_age_victime': 'tranche_age'})
    
    # Ordonner selon ordre spécifié
    agg_age['tranche_age'] = pd.Categorical(agg_age['tranche_age'], categories=tranche_order, ordered=True)
    agg_age = agg_age.sort_values('tranche_age')
    
    write_table(agg_age[['tranche_age', 'nb_total', 'nb_graves', 'pct_graves']], 'by_age_tranche', if_exists='replace')
    print(f"   ✓ DB: {len(agg_age)} tranches d'âge sauvegardées")
    print(agg_age[['tranche_age', 'nb_total', 'nb_graves', 'pct_graves']].to_string(index=False))

# ==============================================================================
# 3. BY_MILIEU_TYPE
# ==============================================================================

print("\n[EXPORT 3/5] Création de la table by_milieu_type...")

if 'victime_type' in df.columns and 'milieu' in df.columns and 'gravite' in df.columns:
    # Croiser victime_type x milieu
    agg_milieu = df.groupby(['victime_type', 'milieu'], observed=True).size().reset_index(name='nb_total')
    
    df_graves_milieu = df[df['gravite'].isin(['Blessé hospitalisé', 'Tué'])]
    graves_by_milieu = df_graves_milieu.groupby(['victime_type', 'milieu'], observed=True).size().reset_index(name='nb_graves')
    
    agg_milieu = agg_milieu.merge(graves_by_milieu, on=['victime_type', 'milieu'], how='left').fillna(0)
    agg_milieu['pct_graves'] = (agg_milieu['nb_graves'] / agg_milieu['nb_total'] * 100).round(2)
    
    agg_milieu['nb_total'] = agg_milieu['nb_total'].astype(int)
    agg_milieu['nb_graves'] = agg_milieu['nb_graves'].astype(int)
    
    agg_milieu = agg_milieu.sort_values(['victime_type', 'milieu'])
    
    write_table(agg_milieu, 'by_milieu_type', if_exists='replace')
    print(f"   ✓ DB: {len(agg_milieu)} combinaisons victime_type x milieu")
    print(agg_milieu.to_string(index=False))

# ==============================================================================
# 4. BY_ANNEE
# ==============================================================================

print("\n[EXPORT 4/5] Création de la table by_annee...")

if 'annee' in df.columns and 'gravite' in df.columns:
    agg_annee = df.groupby('annee', observed=True).size().reset_index(name='nb_accidents')
    
    df_graves_annee = df[df['gravite'].isin(['Blessé hospitalisé', 'Tué'])]
    graves_by_annee = df_graves_annee.groupby('annee', observed=True).size().reset_index(name='nb_graves')
    
    agg_annee = agg_annee.merge(graves_by_annee, on='annee', how='left').fillna(0)
    agg_annee['pct_graves'] = (agg_annee['nb_graves'] / agg_annee['nb_accidents'] * 100).round(2)
    
    agg_annee['nb_accidents'] = agg_annee['nb_accidents'].astype(int)
    agg_annee['nb_graves'] = agg_annee['nb_graves'].astype(int)
    
    agg_annee = agg_annee.sort_values('annee')
    
    write_table(agg_annee, 'by_annee', if_exists='replace')
    print(f"   ✓ DB: {len(agg_annee)} années (tendance temporelle)")
    print(agg_annee.to_string(index=False))
else:
    print("   [!] Colonne 'annee' non trouvée - fichier non généré")

# ==============================================================================
# 5. SYNTHESIS_KPIS
# ==============================================================================

print("\n[EXPORT 5/5] Création de la table synthesis_kpis...")

kpis = {}

# KPI 1 : Total accidents
kpis['Total accidents'] = df.shape[0]

# KPI 2 : % graves global
nb_graves_total = len(df[df['gravite'].isin(['Blessé hospitalisé', 'Tué'])])
pct_graves_global = (nb_graves_total / df.shape[0] * 100)
kpis['% accidents graves'] = round(pct_graves_global, 2)

# KPI 3 : % tués global
nb_tues_total = len(df[df['gravite'] == 'Tué'])
pct_tues_global = (nb_tues_total / df.shape[0] * 100)
kpis['% accidents mortels'] = round(pct_tues_global, 2)

# KPI 4 : Groupe le + à risque (par victime_type)
if 'victime_type' in df.columns:
    group_max_risk = agg_victime.loc[agg_victime['pct_graves'].idxmax(), 'victime_type']
    risk_value = agg_victime.loc[agg_victime['pct_graves'].idxmax(), 'pct_graves']
    kpis['Groupe + à risque'] = f"{group_max_risk} ({risk_value}%)"

# KPI 5 : Âge moyen des tués
if 'age' in df.columns:
    age_moyen_tues = df[df['gravite'] == 'Tué']['age'].mean()
    kpis['Age moyen des tués (ans)'] = round(age_moyen_tues, 1)

# KPI 6 : Âge moyen global
if 'age' in df.columns:
    age_moyen_global = df['age'].mean()
    kpis['Age moyen (global)'] = round(age_moyen_global, 1)

# KPI 7 : Nombre de victimes 2-Roues
if 'victime_type' in df.columns:
    nb_2roues = len(df[df['victime_type'] == '2 Roues Motorisées'])
    kpis['Accidents 2-Roues'] = nb_2roues

# KPI 8 : Nombre de piétons
if 'victime_type' in df.columns:
    nb_pieton = len(df[df['victime_type'] == 'Piéton'])
    kpis['Accidents Piétons'] = nb_pieton

# KPI 9 : Top combinaison dangereuse (victime_type + milieu)
if 'victime_type' in df.columns and 'milieu' in df.columns:
    top_combo = agg_milieu.loc[agg_milieu['pct_graves'].idxmax()]
    kpis['Top combinaison dangereuse'] = f"{top_combo['victime_type']} x {top_combo['milieu']}"

# KPI 10 : Plage de données
if 'annee' in df.columns:
    annee_min = int(df['annee'].min())
    annee_max = int(df['annee'].max())
    kpis['Plage de données'] = f"{annee_min}-{annee_max}"

# Créer DataFrame et exporter
kpis_df = pd.DataFrame(list(kpis.items()), columns=['kpi', 'valeur'])
kpis_df['valeur'] = kpis_df['valeur'].apply(lambda x: x.item() if hasattr(x, 'item') else x)
write_table(kpis_df, 'synthesis_kpis', if_exists='replace')

print(f"   OK Sauvegardé : {len(kpis_df)} KPIs clés")
for idx, row in kpis_df.iterrows():
    print(f"   - {row['kpi']} = {row['valeur']}")

# ==============================================================================
# FINALISATION
# ==============================================================================

print("\n" + "=" * 80)
print("[DONE] OK Toutes les tables PostgreSQL pour Looker Studio ont été générées !")
print("=" * 80)
print(f"\n Dossier d'export : {DASHBOARD_DIR.absolute()}")
print("Tables créées dans PostgreSQL :")
for table_name in ['by_victime_type', 'by_age_tranche', 'by_milieu_type', 'synthesis_kpis']:
    print(f"  - {table_name}")

print("\n Prochaines étapes :")
print("  1. Connecter Looker Studio à PostgreSQL")
print("  2. Créer des graphiques interactifs par type de victime, âge, milieu")
print("  3. Utiliser la table synthesis_kpis pour les KPIs en haut de tableau de bord")
