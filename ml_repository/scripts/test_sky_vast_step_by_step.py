#!/usr/bin/env python3
"""
Step-by-step guide to test Sky Pilot with Vast.ai in VirtualBox
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

def print_step(step_num, title, commands, description=None):
    """Print a step with clear formatting"""
    print("\n" + "=" * 70)
    print(f"ÉTAPE {step_num}: {title}")
    print("=" * 70)
    if description:
        print(f"\n{description}\n")
    if isinstance(commands, str):
        print(f"Commande:\n  {commands}")
    else:
        print("Commandes:")
        for cmd in commands:
            print(f"  {cmd}")
    print()

def main():
    print("=" * 70)
    print("GUIDE ÉTAPE PAR ÉTAPE: Sky Pilot + Vast.ai dans VirtualBox")
    print("=" * 70)
    
    print_step(
        1,
        "Démarrer votre VM Linux dans VirtualBox",
        "Ouvrez VirtualBox et démarrez votre machine virtuelle Linux",
        "Assurez-vous que votre VM Linux est démarrée et que vous pouvez y accéder."
    )
    
    print_step(
        2,
        "Installer Sky Pilot dans la VM",
        [
            "pip install skypilot",
            "# Vérifier l'installation:",
            "sky --version"
        ],
        "Dans votre terminal Linux (dans la VM), installez Sky Pilot."
    )
    
    print_step(
        3,
        "Obtenir votre clé API Vast.ai",
        [
            "1. Allez sur: https://vast.ai/console/account",
            "2. Connectez-vous à votre compte",
            "3. Copiez votre API key (vous en aurez besoin à l'étape suivante)"
        ],
        "Vous devez avoir un compte Vast.ai et récupérer votre clé API."
    )
    
    print_step(
        4,
        "Configurer Sky Pilot pour Vast.ai",
        [
            "sky configure",
            "# Quand demandé:",
            "# - Sélectionnez 'Vast.ai'",
            "# - Entrez votre API key de l'étape 3"
        ],
        "Cette commande configure Sky Pilot pour utiliser Vast.ai."
    )
    
    print_step(
        5,
        "Vérifier la configuration",
        [
            "sky status",
            "# Doit afficher Vast.ai comme disponible"
        ],
        "Vérifiez que Vast.ai est bien configuré."
    )
    
    print_step(
        6,
        "Copier ml_repository dans la VM (si pas déjà fait)",
        [
            "# Option 1: Dossier partagé VirtualBox",
            "# Option 2: git clone",
            "# Option 3: scp depuis Windows vers VM"
        ],
        "Assurez-vous que le dossier ml_repository est accessible dans votre VM."
    )
    
    print_step(
        7,
        "Aller dans ml_repository et vérifier le sample dataset",
        [
            "cd ml_repository",
            "# Vérifier que le sample existe:",
            "python -c \"from utils.s3_utils import S3Client; c = S3Client(); print('Sample:', c.exists('deduplication/datasets/sample_20251219T131536Z/features.jsonl'))\""
        ],
        "Le sample dataset doit exister dans S3."
    )
    
    print_step(
        8,
        "Définir la variable d'environnement",
        [
            "export FEATURES_S3_PATH=deduplication/datasets/sample_20251219T131536Z/features.jsonl",
            "# Vérifier:",
            "echo $FEATURES_S3_PATH"
        ],
        "Cette variable indique à Sky Pilot quel dataset utiliser."
    )
    
    print_step(
        9,
        "Lancer le training sur Vast.ai",
        [
            "sky launch sky_train_sample.yaml",
            "# Sky Pilot va:",
            "# 1. Chercher une instance Vast.ai disponible",
            "# 2. Démarrer l'instance",
            "# 3. Synchroniser votre code",
            "# 4. Installer les dépendances (setup)",
            "# 5. Lancer le training (run)"
        ],
        "C'est le moment où Sky Pilot lance tout automatiquement sur Vast.ai."
    )
    
    print_step(
        10,
        "Surveiller le progrès",
        [
            "# Dans un autre terminal, voir les tâches:",
            "sky queue",
            "",
            "# Voir les logs (remplacez <task_id> par l'ID affiché):",
            "sky logs <task_id>",
            "",
            "# Ou se connecter à l'instance:",
            "sky ssh <task_id>"
        ],
        "Vous pouvez surveiller ce qui se passe sur l'instance Vast.ai."
    )
    
    print_step(
        11,
        "Vérifier les résultats dans S3",
        [
            "# Après la fin du training, vérifiez:",
            "python -c \"from utils.s3_utils import S3Client; c = S3Client(); runs = [f for f in c.list_files('deduplication/runs/') if 'run_' in f]; print('Derniers runs:', sorted(runs)[-3:])\""
        ],
        "Les résultats sont automatiquement uploadés dans S3."
    )
    
    print("\n" + "=" * 70)
    print("RÉSUMÉ RAPIDE")
    print("=" * 70)
    print("""
1. VM Linux démarrée
2. pip install skypilot
3. sky configure (sélectionner Vast.ai, entrer API key)
4. cd ml_repository
5. export FEATURES_S3_PATH=deduplication/datasets/sample_20251219T131536Z/features.jsonl
6. sky launch sky_train_sample.yaml
7. Attendre la fin du training
8. Vérifier les résultats dans S3
    """)
    
    print("\n" + "=" * 70)
    print("IMPORTANT")
    print("=" * 70)
    print("""
- Tout se fait DANS la VM Linux (pas sur Windows)
- Sky Pilot gère automatiquement l'instance Vast.ai
- L'instance s'arrête automatiquement après le training
- Les résultats sont dans S3: deduplication/runs/run_<timestamp>/
    """)

if __name__ == "__main__":
    main()

