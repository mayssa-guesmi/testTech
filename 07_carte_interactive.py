"""
ETAPE 7 : CARTE INTERACTIVE DES ACCIDENTS À PARIS (FOLIUM)
==========================================================

Génère une carte interactive HTML avec :
- Points colorés par gravité (vert/orange/rouge)
- Popups avec détails
- Heatmap des zones dangereuses
- Contrôle de layers pour switcher vues
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Imports optionnels avec gestion d'erreurs
try:
    import folium
    from folium import plugins
    FOLIUM_AVAILABLE = True
except ImportError:
    FOLIUM_AVAILABLE = False
    print("[WARNING] folium non installé — installation en cours...")
    import subprocess
    subprocess.check_call(["pip", "install", "folium"])
    import folium
    from folium import plugins

# ==============================================================================
# CONFIGURATION
# ==============================================================================

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# Coordonnées centre Paris
PARIS_CENTER = [48.8566, 2.3522]

# Définition des couleurs et styles par gravité
GRAVITE_STYLES = {
    'Blessé léger': {
        'color': '#059669',      # Vert
        'opacity': 0.5,
        'radius': 4,
        'weight': 2
    },
    'Blessé hospitalisé': {
        'color': '#D97706',      # Orange
        'opacity': 0.8,
        'radius': 6,
        'weight': 2
    },
    'Tué': {
        'color': '#DC2626',      # Rouge foncé
        'opacity': 1.0,
        'radius': 9,
        'weight': 3
    }
}

print("=" * 80)
print("ETAPE 7 : CARTE INTERACTIVE - ACCIDENTS À PARIS")
print("=" * 80)

# ==============================================================================
# CHARGEMENT DES DONNÉES
# ==============================================================================

print("\n[DB] Chargement depuis PostgreSQL (table: data_clean)...")
try:
    from db_config import read_table
    df = read_table('data_clean')
    print(f"[OK] Dataset chargé : {df.shape[0]} lignes x {df.shape[1]} colonnes")
except Exception as e:
    print(f"[ERROR] Impossible de charger data_clean : {e}")
    exit(1)

# ==============================================================================
# PRÉPARATION DES COORDONNÉES GPS
# ==============================================================================

print("\n[PREPARE] Validation des coordonnées GPS...")

# Fonction pour convertir format français (virgule) en float
def convert_to_float(value):
    """Convertit format français (virgule) en float"""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    # Convertir en string et remplacer virgule par point
    value_str = str(value).strip()
    if value_str == '' or value_str == 'nan':
        return np.nan
    try:
        value_str = value_str.replace(',', '.')
        return float(value_str)
    except ValueError:
        return np.nan

# Nettoyer les coordonnées
try:
    df['latitude_float'] = df['latitude'].apply(convert_to_float)
    df['longitude_float'] = df['longitude'].apply(convert_to_float)
    
    # Filtrer les lignes avec coordonnées valides
    df_gps = df[
        (df['latitude_float'].notna()) & 
        (df['longitude_float'].notna()) &
        (df['latitude_float'] != 0) & 
        (df['longitude_float'] != 0)
    ].copy()
    
    print(f"[OK] Points GPS valides : {len(df_gps)}/{len(df)} ({len(df_gps)/len(df)*100:.1f}%)")
    
    if len(df_gps) == 0:
        print("[ERROR] Aucun point GPS valide trouvé")
        exit(1)
        
except Exception as e:
    print(f"[ERROR] Erreur lors de la conversion des coordonnées : {e}")
    exit(1)

# ==============================================================================
# CRÉATION DE LA CARTE FOLIUM
# ==============================================================================

print("\n[MAP] Création de la carte folium...")

try:
    # Créer la carte centrée sur Paris
    m = folium.Map(
        location=PARIS_CENTER,
        zoom_start=12,
        tiles='OpenStreetMap'
    )
    
    print(f"[OK] Carte créée, zoom initial 12, centré sur Paris (48.8566, 2.3522)")
    
except Exception as e:
    print(f"[ERROR] Impossible de créer la carte : {e}")
    exit(1)

# ==============================================================================
# AJOUT DES POINTS COLORÉS PAR GRAVITÉ
# ==============================================================================

print("\n[POINTS] Ajout des points d'accidents...")

count_points = 0
try:
    # MarkerCluster pour gérer la performance avec ~30k points
    fg_points = folium.FeatureGroup(name='Points accidents (clusterisés)', show=True)
    cluster = plugins.MarkerCluster(
        name='Clusters',
        options={'maxClusterRadius': 40, 'disableClusteringAtZoom': 17}
    )
    fg_points.add_child(cluster)

    for idx, row in df_gps.iterrows():
        try:
            lat = row['latitude_float']
            lon = row['longitude_float']
            gravite = row.get('gravite', 'Inconnu')
            
            # Vérifier que la gravité est dans nos styles
            if gravite not in GRAVITE_STYLES:
                gravite = 'Blessé léger'  # Default
            
            style = GRAVITE_STYLES[gravite]
            
            # Construire le popup
            popup_text = f"""
            <b>Détails de l'accident</b><br>
            <b>Type victime:</b> {row.get('victime_type', '?')}<br>
            <b>Gravité:</b> {gravite}<br>
            <b>Âge:</b> {row.get('age', '?')}<br>
            <b>Année:</b> {row.get('annee', '?')}<br>
            <b>Catégorie:</b> {row.get('categorie', '?')}<br>
            <b>Milieu:</b> {row.get('milieu', '?')}
            """
            
            popup = folium.Popup(popup_text, max_width=250)
            
            # Ajouter le point circulaire dans le cluster
            folium.CircleMarker(
                location=[lat, lon],
                radius=style['radius'],
                popup=popup,
                color=style['color'],
                fill=True,
                fillColor=style['color'],
                fillOpacity=style['opacity'],
                weight=style['weight'],
                opacity=style['opacity']
            ).add_to(cluster)
            
            count_points += 1
            
        except Exception as e:
            # Continuer même si un point échoue
            pass
    
    fg_points.add_to(m)
    print(f"[OK] {count_points} points d'accidents ajoutés à la carte")
    
except Exception as e:
    print(f"[ERROR] Erreur lors de l'ajout des points : {e}")

# ==============================================================================
# AJOUT DE LA HEATMAP (ZONES DANGEREUSES)
# ==============================================================================

print("\n[HEATMAP] Création de la heatmap des zones dangereuses...")

try:
    # Filtrer que les cas graves pour la heatmap
    df_graves = df_gps[
        df_gps['gravite'].isin(['Blessé hospitalisé', 'Tué'])
    ].copy()
    
    if len(df_graves) > 0:
        # Préparer les données pour la heatmap (format [[lat, lon], [lat, lon], ...])
        heat_data = [
            [row['latitude_float'], row['longitude_float']]
            for idx, row in df_graves.iterrows()
        ]
        
        # Créer un FeatureGroup pour la heatmap
        fg_heatmap = folium.FeatureGroup(name='Heatmap zones dangereuses', show=False)
        
        # Ajouter la heatmap avec plugins
        plugins.HeatMap(
            heat_data,
            min_opacity=0.2,
            max_zoom=18,
            radius=15,
            blur=25,
            gradient={0.2: '#059669', 0.5: '#D97706', 0.8: '#DC2626', 1.0: '#7F1D1D'}
        ).add_to(fg_heatmap)
        
        fg_heatmap.add_to(m)
        print(f"[OK] Heatmap créée avec {len(df_graves)} cas graves")
    else:
        print("[WARNING] Aucun cas grave pour la heatmap")
        
except Exception as e:
    print(f"[ERROR] Erreur lors de la création de la heatmap : {e}")

# ==============================================================================
# AJOUT DE LA LÉGENDE
# ==============================================================================

print("\n[LEGEND] Ajout de la légende...")

try:
    # HTML pour la légende
    legend_html = '''
    <div style="position: fixed; 
                bottom: 50px; right: 50px; width: 250px; height: 200px; 
                background-color: white; border:2px solid grey; z-index:9999; 
                font-size:14px; padding: 10px; border-radius: 5px">
        
        <b>LÉGENDE - ACCIDENTS À PARIS</b><br><br>
        
        <i class="fa fa-circle" style="color:#059669; font-size: 20px;"></i>
        <b>Blessé léger</b> (92.8%)<br><br>
        
        <i class="fa fa-circle" style="color:#D97706; font-size: 20px;"></i>
        <b>Blessé hospitalisé</b> (6.5%)<br><br>
        
        <i class="fa fa-circle" style="color:#DC2626; font-size: 20px;"></i>
        <b>Tué</b> (0.7%)<br><br>
        
        <hr>
        <small><b>Contrôle:</b> Layers -> switcher vues</small>
    </div>
    '''
    
    m.get_root().html.add_child(folium.Element(legend_html))
    print("[OK] Légende HTML ajoutée")
    
except Exception as e:
    print(f"[ERROR] Erreur lors de l'ajout de la légende : {e}")

# ==============================================================================
# AJOUT DU CONTRÔLE DE LAYERS
# ==============================================================================

print("\n[LAYERS] Ajout du contrôle de layers...")

try:
    folium.LayerControl(collapsed=False).add_to(m)
    print("[OK] Contrôle de layers ajouté (switcher entre points/heatmap)")
    
except Exception as e:
    print(f"[ERROR] Erreur lors de l'ajout du contrôle : {e}")

# ==============================================================================
# SAUVEGARDE DE LA CARTE
# ==============================================================================

print("\n[SAVE] Sauvegarde de la carte...")

try:
    output_file = RESULTS_DIR / "carte_accidents_paris.html"
    m.save(str(output_file))
    print(f"[OK] Carte sauvegardée : {output_file.absolute()}")
    
except Exception as e:
    print(f"[ERROR] Impossible de sauvegarder la carte : {e}")
    exit(1)

# ==============================================================================
# RÉSUMÉ FINAL
# ==============================================================================

print("\n" + "=" * 80)
print("RÉSUMÉ - CARTE INTERACTIVE")
print("=" * 80)

print(f"\n Points placés sur la carte : {count_points}")
print(f" Cas graves sur heatmap : {len(df_graves)}")
print(f"  Fichier généré : results/carte_accidents_paris.html")

# Statistiques par gravité
print("\n Distribution par gravité (sur carte) :")
gravite_counts = df_gps['gravite'].value_counts()
for gravite, count in gravite_counts.items():
    pct = count / len(df_gps) * 100
    print(f"   - {gravite}: {count} ({pct:.1f}%)")

print("\n Utilisation :")
print("   1. Ouvrir results/carte_accidents_paris.html dans un navigateur")
print("   2. Cliquer sur les points rouges pour voir détails de l'accident")
print("   3. Utiliser contrôle Layers pour switcher entre Points et Heatmap")
print("   4. La heatmap montre les zones les plus dangereuses (cas graves)")

print("\n" + "=" * 80)
print("[DONE] Carte interactive générée avec succès !")
print("=" * 80)
