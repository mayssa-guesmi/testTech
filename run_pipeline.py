"""
SCRIPT MASTER : Exécute tout le pipeline
Tous les scripts chargent et sauvegardent vers PostgreSQL.
"""

import subprocess
import sys
from db_config import get_row_count, table_exists

# Liste des scripts à exécuter
PIPELINE = [
    ('01_data_retrieval.py', 'Récupération API → PostgreSQL (data_raw)'),
    ('02_data_cleaning.py', 'Nettoyage → PostgreSQL (data_clean)'),
    ('03_exploratory_analysis.py', 'Exploratory Analysis (graphiques)'),
    ('04_hypothesis_testing.py', 'Tests d\'hypothèses → PostgreSQL'),
    ('05_export_dashboard.py', 'Agrégations dashboard → PostgreSQL'),
    ('07_carte_interactive.py', 'Génération carte interactive'),
    ('08_logistic_regression.py', 'Modèle de régression → PostgreSQL'),
]

print("=" * 80)
print("PIPELINE COMPLET : TOUS LES FICHIERS")
print("=" * 80)
print("\nTous les résultats sont stockés dans PostgreSQL (accidentologie_paris)")
print("Aucun fichier tabulaire local ne sera créé/utilisé\n")

executed_count = 0
failed_scripts = []

for script, description in PIPELINE:
    print("\n" + "=" * 80)
    print(f"[{executed_count + 1}/{len(PIPELINE)}] {script}")
    print(f"Description : {description}")
    print("=" * 80)
    
    try:
        # Exécuter le script
        result = subprocess.run(
            [sys.executable, script],
            check=True,
            capture_output=False,
            text=True,
            timeout=300
        )
        executed_count += 1
        print(f"\n✓ {script} exécuté avec succès")
        
    except subprocess.TimeoutExpired:
        print(f"\n✗ {script} a dépassé le timeout (5 min)")
        failed_scripts.append((script, "Timeout"))
    except subprocess.CalledProcessError as e:
        print(f"\n✗ {script} a échoué avec le code {e.returncode}")
        failed_scripts.append((script, f"Exit code {e.returncode}"))
    except Exception as e:
        print(f"\n✗ {script} a échoué : {e}")
        failed_scripts.append((script, str(e)))

# ============================================================================
# RÉSUMÉ FINAL
# ============================================================================

print("\n" + "=" * 80)
print("RÉSUMÉ FINAL")
print("=" * 80)
print(f"\n[OK] Scripts exécutés avec succès : {executed_count}/{len(PIPELINE)}")

if failed_scripts:
    print(f"[ERROR] Scripts échoués : {len(failed_scripts)}")
    for script, reason in failed_scripts:
        print(f"   - {script} : {reason}")
else:
    print("[OK] TOUS les scripts ont été exécutés avec succès !")

# Vérifier les tables PostgreSQL
print(f"\n[DATABASE] Tables créées dans PostgreSQL :")
tables_to_check = [
    'data_raw',
    'data_clean',
    'synthesis_all_tests',
    'model_coefficients_inference',
    'by_victime_type',
    'by_milieu_type',
    'by_age_tranche'
]

for table in tables_to_check:
    if table_exists(table):
        try:
            count = get_row_count(table)
            print(f"   ✓ {table:40s} → {count:10,} lignes")
        except:
            print(f"   ✓ {table:40s} → créée")
    else:
        print(f"   ✗ {table:40s} → NON TROUVÉE")

print(f"\n[FINISH] Pipeline terminé !")
print("=" * 80)
