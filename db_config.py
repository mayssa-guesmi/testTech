"""
Configuration PostgreSQL réutilisable
"""

import psycopg2
from sqlalchemy import create_engine
import pandas as pd

# ============================================================================
# CREDENTIALS
# ============================================================================

DB_HOST = 'localhost'
DB_PORT = 5432
DB_USER = 'postgres'
DB_PASSWORD = '04062003'
DB_NAME = 'accidentologie_paris'

# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================

def get_connection():
    """Retourne une connexion psycopg2 à la BD."""
    return psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME
    )

def get_engine():
    """Retourne un SQLAlchemy engine."""
    return create_engine(
        f'postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}'
    )

def read_table(table_name):
    """Lit une table entière depuis la BD."""
    engine = get_engine()
    df = pd.read_sql_table(table_name, engine)
    engine.dispose()
    df.columns = df.columns.astype(str)
    return df

def write_table(df, table_name, if_exists='replace'):
    """Écrit un DataFrame dans la BD."""
    engine = get_engine()
    df.to_sql(table_name, engine, if_exists=if_exists, index=False)
    engine.dispose()
    print(f"[DB] {len(df)} lignes écrites dans la table '{table_name}'")

def execute_query(query):
    """Exécute une requête SQL et retourne le résultat."""
    engine = get_engine()
    result = pd.read_sql(query, engine)
    engine.dispose()
    return result

def execute_command(query):
    """Exécute une commande SQL (CREATE, DROP, etc)."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(query)
    conn.commit()
    cursor.close()
    conn.close()

def table_exists(table_name):
    """Vérifie si une table existe."""
    query = f"""
    SELECT EXISTS (
        SELECT FROM information_schema.tables 
        WHERE table_schema = 'public' 
        AND table_name = '{table_name}'
    );
    """
    result = execute_query(query)
    return result.iloc[0, 0]

def get_row_count(table_name):
    """Retourne le nombre de lignes d'une table."""
    result = execute_query(f"SELECT COUNT(*) as count FROM {table_name};")
    return result.iloc[0, 0]
