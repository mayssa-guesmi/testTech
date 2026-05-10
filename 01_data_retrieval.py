"""
ÉTAPE 1 : RÉCUPÉRATION DES DONNÉES VIA API → PostgreSQL
Script de récupération des données d'accidentologie de Paris via opendata.paris.fr
DIRECT DANS PostgreSQL (pas de fichiers CSV)
"""

import requests
import pandas as pd
from db_config import write_table, execute_query, table_exists, get_row_count
from io import StringIO

# Configuration
API_URL = "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/accidentologie0/exports/csv"

print("=" * 80)
print("ÉTAPE 1 : RÉCUPÉRATION DES DONNÉES D'ACCIDENTOLOGIE → PostgreSQL")
print("=" * 80)
print(f"\n[URL API] : {API_URL}\n")

# Paramètres de la requête
params = {
    'limit': -1,  # Récupère toutes les lignes
    'offset': 0
}

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
}

try:
    print("[API] Connexion à l'API en cours...")
    response = requests.get(API_URL, params=params, headers=headers, timeout=60)
    response.raise_for_status()
    
    print(f"[OK] Requête réussie (Code: {response.status_code})")
    
    # Lecture du CSV depuis la réponse API
    print("\n[PARSING] Détection du délimiteur...")
    try:
        df = pd.read_csv(StringIO(response.text), sep=None, engine='python', on_bad_lines='skip')
        print(f"[OK] Délimiteur détecté automatiquement")
    except:
        try:
            df = pd.read_csv(StringIO(response.text), sep=';', on_bad_lines='skip')
            print(f"[OK] Délimiteur : point-virgule (;)")
        except:
            df = pd.read_csv(StringIO(response.text), sep='\t', on_bad_lines='skip')
            print(f"[OK] Délimiteur : tabulation")
    
    print(f"\n[INFO] Dimensions : {df.shape[0]} lignes x {df.shape[1]} colonnes")
    
    print(f"\n[COLS] Colonnes ({len(df.columns)}) :")
    for col in df.columns:
        print(f"   - {col}")
    
    print(f"\n[TYPES] Types de données :")
    print(df.dtypes)
    
    print(f"\n[HEAD] Premières lignes :")
    print(df.head())
    
    print(f"\n[MISSING] Statistiques des valeurs manquantes :")
    missing_stats = pd.DataFrame({
        'Colonne': df.columns,
        'Valeurs_Manquantes': df.isnull().sum(),
        'Pourcentage_%': (df.isnull().sum() / len(df) * 100).round(2)
    })
    print(missing_stats.to_string(index=False))
    
    print(f"\n[SUMMARY] Informations générales :")
    print(df.info())
    
    # ========================================================================
    # CHARGEMENT DIRECT DANS PostgreSQL
    # ========================================================================
    
    print("\n" + "=" * 80)
    print("[DATABASE] Chargement dans PostgreSQL...")
    print("=" * 80)
    
    write_table(df, 'data_raw', if_exists='replace')
    count = get_row_count('data_raw')
    print(f"[OK] Table 'data_raw' créée avec {count} lignes")
    
    print(f"\n[DONE] Récupération + chargement terminés avec succès !")
    print(f"[NOTE] Les données sont maintenant dans PostgreSQL (table: data_raw)")
    print(f"[NOTE] Pas de fichier CSV créé - tout est en base de données")
    
except requests.exceptions.RequestException as e:
    print(f"[ERROR] Erreur lors de la récupération : {e}")
except Exception as e:
    print(f"[ERROR] Erreur inattendue : {e}")
