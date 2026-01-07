#!/usr/bin/env python3
"""
Script simple pour créer un projet Label Studio et importer des données
Utilise le template de détection de doublons avec Repeater
"""
import sys
import os
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.labeling.label_studio_client import LabelStudioClient
from data.labeling.xml_templates import DUPLICATE_DETECTION_XML

# ============================================
# ÉTAPE 1: CONFIGURER ICI
# ============================================
# Option A: Utiliser les variables d'environnement (recommandé)
# Dans PowerShell:
#   $env:LABEL_STUDIO_URL="http://localhost:8080"
#   $env:LABEL_STUDIO_API_KEY="ton-token"

# Option B: Mettre directement ici (moins sécurisé)
LABEL_STUDIO_URL = os.getenv("LABEL_STUDIO_URL", "http://label-studio.roam-ai-internal.com")
LABEL_STUDIO_API_KEY = os.getenv("LABEL_STUDIO_API_KEY", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ0b2tlbl90eXBlIjoicmVmcmVzaCIsImV4cCI6ODA3Mzg1NjM2MCwiaWF0IjoxNzY2NjU2MzYwLCJqdGkiOiJhNWRkZDVjODkyYmE0ODM1YTQwMjkyNTE4NDJmYjE2NiIsInVzZXJfaWQiOjN9.8mKvn2F5OX8yE0rym-SU5gWO6ZzERP_bdwdDtYYc-9E")

if not LABEL_STUDIO_URL or not LABEL_STUDIO_API_KEY:
    print("=" * 60)
    print("ERREUR: Configuration manquante")
    print("=" * 60)
    print("\nConfigurez les variables d'environnement:")
    print("  $env:LABEL_STUDIO_URL='http://localhost:8080'")
    print("  $env:LABEL_STUDIO_API_KEY='ton-token'")
    print("\nOu modifiez directement dans le script (lignes 18-19)")
    sys.exit(1)

# ============================================
# ÉTAPE 2: CRÉER LE PROJET
# ============================================
print("=" * 60)
print("Création du projet Label Studio")
print("=" * 60)

try:
    # Connexion à Label Studio
    client = LabelStudioClient(
        base_url=LABEL_STUDIO_URL,
        api_key=LABEL_STUDIO_API_KEY
    )
    
    # Récupérer le template XML de détection de doublons
    config_xml = DUPLICATE_DETECTION_XML
    
    # Créer le projet
    print("\n[1] Création du projet...")
    project = client.create_project(
        title="Test Doublons Khouloud",
        label_config=config_xml,
        description="Projet de test pour le labeling de doublons"
    )
    
    project_id = project['id']
    print(f"  ✓ Projet créé! ID: {project_id}")
    
    # ============================================
    # ÉTAPE 3: IMPORTER DES DONNÉES DE TEST
    # ============================================
    print("\n[2] Import des données de test...")
    
    # Format des données pour le template de détection de doublons
    test_data = {
        "common_text": "Vérification de doublons - Test initial",
        "text_pairs": [
            {
                "field": "Nom",
                "text_a": "Texte numéro 1 - Exemple de listing A",
                "text_b": "Texte numéro 2 - Exemple de listing B"
            },
            {
                "field": "Description",
                "text_a": "Description détaillée du premier produit avec toutes ses caractéristiques",
                "text_b": "Description du second produit qui pourrait être similaire"
            }
        ]
    }
    
    # Importer la tâche (format Label Studio: {"data": ...})
    tasks = [{"data": test_data}]
    
    result = client.import_tasks(
        project_id=project_id,
        tasks=tasks
    )
    
    print(f"  ✓ {result['tasks_imported']} tâche(s) importée(s)")
    
    # ============================================
    # ÉTAPE 4: AFFICHER LE RÉSULTAT
    # ============================================
    print("\n" + "=" * 60)
    print("SUCCÈS!")
    print("=" * 60)
    print(f"\nProjet créé avec succès!")
    print(f"  ID du projet: {project_id}")
    print(f"  Titre: Test Doublons Khouloud")
    print(f"\nPour labeler:")
    print(f"  1. Ouvrez votre navigateur")
    print(f"  2. Allez sur: {LABEL_STUDIO_URL}/projects/{project_id}/")
    print(f"  3. Cliquez sur 'Label' pour commencer")
    print(f"\nLes données de test sont déjà importées!")
    
except Exception as e:
    print(f"\n❌ ERREUR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

