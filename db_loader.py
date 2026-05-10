"""
SCRIPT DE CHARGEMENT : données → PostgreSQL
==========================================
Importe les jeux de données du projet dans une base de données PostgreSQL.

Tables créées :
    - data_raw
    - data_clean
    - synthesis_all_tests
    - model_coefficients_inference
    - model_coefficients
    - synthesis_kpis
    - by_victime_type
    - by_milieu_type
    - by_age_tranche
"""

import pandas as pd
import psycopg2
from psycopg2 import sql
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION PostgreSQL
# ============================================================================

DB_CONFIG = {
    'host': 'localhost',
    'port': 5432,
    'user': 'postgres',
    'password': '04062003',  # ← À adapter si nécessaire
    'database': 'postgres'   # BD par défaut pour créer la nouvelle BD
}

DB_NAME = 'accidentologie_paris'

# Mapping : source locale → nom table PostgreSQL
SOURCE_MAPPING = {
    'data/data_raw.csv': 'data_raw',
    'data/data_clean.csv': 'data_clean',
    'results/synthesis_all_tests.csv': 'synthesis_all_tests',
    'results/model_coefficients_inference.csv': 'model_coefficients_inference',
    'results/model_coefficients.csv': 'model_coefficients',
    'dashboard/synthesis_kpis.csv': 'synthesis_kpis',
    'dashboard/by_victime_type.csv': 'by_victime_type',
    'dashboard/by_milieu_type.csv': 'by_milieu_type',
    'dashboard/by_age_tranche.csv': 'by_age_tranche',
}

print("=" * 80)
print("CHARGEMENT DES DONNÉES → PostgreSQL")
print("=" * 80)

# ============================================================================
# 1. CONNEXION INITIALE (BD par défaut 'postgres')
# ============================================================================

print(f"\n[CONNECT] Connexion à PostgreSQL...")
try:
    conn = psycopg2.connect(**DB_CONFIG)
    conn.autocommit = True  # Important pour CREATE DATABASE
    cursor = conn.cursor()
    print(f"[OK] Connecté à {DB_CONFIG['host']}:{DB_CONFIG['port']}")
except Exception as e:
    print(f"[ERROR] Impossible de se connecter : {e}")
    print(f"[INFO] Assurez-vous que :")
    print(f"       - PostgreSQL est démarré")
    print(f"       - Identifiants corrects (user: {DB_CONFIG['user']})")
    exit(1)

# ============================================================================
# 2. CRÉER LA BASE DE DONNÉES
# ============================================================================

print(f"\n[DATABASE] Création de la base de données '{DB_NAME}'...")
try:
    cursor.execute(f"DROP DATABASE IF EXISTS {DB_NAME};")
    cursor.execute(f"CREATE DATABASE {DB_NAME};")
    print(f"[OK] Base de données '{DB_NAME}' créée")
except Exception as e:
    print(f"[WARNING] {e}")
    print(f"[INFO] La BD existe peut-être déjà, on continue...")

cursor.close()
conn.close()

# ============================================================================
# 3. CONNEXION À LA NOUVELLE BASE DE DONNÉES
# ============================================================================

DB_CONFIG['database'] = DB_NAME

print(f"\n[CONNECT] Connexion à la base '{DB_NAME}'...")
try:
    conn = psycopg2.connect(**DB_CONFIG)
    conn.autocommit = False
    cursor = conn.cursor()
    print(f"[OK] Connecté à {DB_NAME}")
except Exception as e:
    print(f"[ERROR] Impossible de se connecter à {DB_NAME} : {e}")
    exit(1)

# ============================================================================
# 4. CHARGER LES CSV
# ============================================================================

print(f"\n[LOAD] Chargement des sources ({len(SOURCE_MAPPING)} éléments)...")
print("=" * 80)

loaded_tables = []

for source_path, table_name in SOURCE_MAPPING.items():
    file_path = Path(source_path)
    
    if not file_path.exists():
        print(f"\n[SKIP] {source_path} — source non trouvée")
        continue
    
    print(f"\n[LOAD] {source_path}")
    print(f"       Table : {table_name}")
    
    try:
        # Lire la source tabulaire
        df = pd.read_csv(file_path, sep=None, engine='python', on_bad_lines='skip')
        print(f"       Dimensions : {df.shape[0]} lignes × {df.shape[1]} colonnes")
        
        # Normaliser les noms de colonnes PostgreSQL (minuscules, sans espaces)
        df.columns = [col.lower().replace(' ', '_').replace('-', '_') for col in df.columns]
        
        # Créer la table
        # Déterminer les types SQL
        sql_types = {}
        for col in df.columns:
            if df[col].dtype == 'object':
                sql_types[col] = 'TEXT'
            elif df[col].dtype in ['int64', 'int32', 'int16', 'int8']:
                sql_types[col] = 'INTEGER'
            elif df[col].dtype in ['float64', 'float32']:
                sql_types[col] = 'NUMERIC'
            else:
                sql_types[col] = 'TEXT'
        
        # Construire la requête CREATE TABLE
        columns_def = ', '.join([f'"{col}" {sql_types[col]}' for col in df.columns])
        create_table_sql = f'CREATE TABLE IF NOT EXISTS "{table_name}" ({columns_def});'
        
        cursor.execute(create_table_sql)
        conn.commit()
        print(f"       ✓ Table créée")
        
        # Insérer les données
        # Utiliser sqlalchemy pour une insertion plus robuste
        from sqlalchemy import create_engine
        
        engine = create_engine(
            f'postgresql://{DB_CONFIG["user"]}:{DB_CONFIG["password"]}@'
            f'{DB_CONFIG["host"]}:{DB_CONFIG["port"]}/{DB_NAME}'
        )
        
        df.to_sql(table_name, engine, if_exists='replace', index=False)
        print(f"       ✓ {len(df)} lignes insérées")
        
        loaded_tables.append(table_name)
        engine.dispose()
        
    except Exception as e:
        print(f"       [ERROR] {e}")
        conn.rollback()

# ============================================================================
# 5. VÉRIFICATION ET STATISTIQUES
# ============================================================================

print("\n" + "=" * 80)
print("[SUMMARY] STATISTIQUES")
print("=" * 80)

print(f"\n[OK] Tables chargées avec succès : {len(loaded_tables)}")
for i, table in enumerate(loaded_tables, 1):
    try:
        cursor.execute(f'SELECT COUNT(*) FROM "{table}";')
        count = cursor.fetchone()[0]
        print(f"   {i}. {table:40s} → {count:10,} lignes")
    except:
        print(f"   {i}. {table:40s} → [erreur lors du comptage]")

print(f"\n[DATABASE] Informations de connexion :")
print(f"   - Host     : {DB_CONFIG['host']}")
print(f"   - Port     : {DB_CONFIG['port']}")
print(f"   - Database : {DB_NAME}")
print(f"   - User     : {DB_CONFIG['user']}")

# ============================================================================
# 6. EXEMPLES DE REQUÊTES
# ============================================================================

print(f"\n[EXAMPLES] Exemples de requêtes SQL :")
print(f"""
   # Voir toutes les tables
   SELECT table_name FROM information_schema.tables WHERE table_schema='public';

   # Nombre total d'accidents
   SELECT COUNT(*) FROM data_clean;

   # Accidents par type de victime
   SELECT victime_type, COUNT(*) FROM data_clean GROUP BY victime_type;

   # Résultats des hypothèses
   SELECT * FROM synthesis_all_tests;

   # Coefficients du modèle de régression
   SELECT * FROM model_coefficients_inference ORDER BY abs(coef) DESC;
""")

print(f"\n[PYTHON] Connexion dans Python :")
print(f"""
import psycopg2

conn = psycopg2.connect(
    host='{DB_CONFIG["host"]}',
    database='{DB_NAME}',
    user='{DB_CONFIG["user"]}',
    password='{DB_CONFIG["password"]}'
)
cursor = conn.cursor()
cursor.execute("SELECT COUNT(*) FROM data_clean;")
print(cursor.fetchone())
""")

cursor.close()
conn.close()

print(f"\n[FINISH] ✓ Chargement terminé !")
print("=" * 80)
