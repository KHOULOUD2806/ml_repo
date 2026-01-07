#!/usr/bin/env python3
"""
Vérifier la configuration Sky Pilot + Vast.ai étape par étape
"""
import sys
import subprocess
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

def check_command(cmd, description):
    """Check if a command exists and works"""
    print(f"\n[ ] {description}")
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print(f"[OK] {description} - OK")
            if result.stdout.strip():
                print(f"    Output: {result.stdout.strip()[:100]}")
            return True
        else:
            print(f"[FAIL] {description} - ECHEC")
            if result.stderr.strip():
                print(f"    Error: {result.stderr.strip()[:100]}")
            return False
    except subprocess.TimeoutExpired:
        print(f"[FAIL] {description} - TIMEOUT")
        return False
    except Exception as e:
        print(f"[FAIL] {description} - ERREUR: {e}")
        return False

def main():
    print("=" * 70)
    print("VÉRIFICATION DE LA CONFIGURATION SKY PILOT + VAST.AI")
    print("=" * 70)
    
    checks = []
    
    # Check 1: Sky Pilot installed
    checks.append(check_command("sky --version", "Sky Pilot installé"))
    
    # Check 2: Sky Pilot configured
    checks.append(check_command("sky status", "Sky Pilot configuré (Vast.ai)"))
    
    # Check 3: In ml_repository directory
    cwd = Path.cwd()
    if "ml_repository" in str(cwd):
        print("\n[OK] Dans le dossier ml_repository")
        checks.append(True)
    else:
        print("\n[FAIL] PAS dans ml_repository - allez dans: cd ml_repository")
        checks.append(False)
    
    # Check 4: Sample dataset exists
    try:
        from utils.s3_utils import S3Client
        s3_client = S3Client()
        sample_path = "deduplication/datasets/sample_20251219T131536Z/features.jsonl"
        exists = s3_client.exists(sample_path)
        if exists:
            print(f"\n[OK] Sample dataset existe: {sample_path}")
            checks.append(True)
        else:
            print(f"\n[FAIL] Sample dataset manquant: {sample_path}")
            print("    Creez-le avec: python scripts/create_sample_dataset.py <source_path>")
            checks.append(False)
    except Exception as e:
        print(f"\n[FAIL] Erreur verification S3: {e}")
        checks.append(False)
    
    # Check 5: Environment variable
    features_path = os.environ.get("FEATURES_S3_PATH")
    if features_path:
        print(f"\n[OK] FEATURES_S3_PATH defini: {features_path}")
        checks.append(True)
    else:
        print("\n[FAIL] FEATURES_S3_PATH non defini")
        print("    Definissez-le avec: export FEATURES_S3_PATH=deduplication/datasets/sample_20251219T131536Z/features.jsonl")
        checks.append(False)
    
    # Check 6: YAML file exists
    yaml_file = Path("sky_train_sample.yaml")
    if yaml_file.exists():
        print(f"\n[OK] Fichier de config trouve: {yaml_file}")
        checks.append(True)
    else:
        print(f"\n[FAIL] Fichier de config manquant: {yaml_file}")
        checks.append(False)
    
    # Summary
    print("\n" + "=" * 70)
    print("RESUME")
    print("=" * 70)
    passed = sum(checks)
    total = len(checks)
    print(f"Verifications reussies: {passed}/{total}")
    
    if all(checks):
        print("\n[OK] TOUT EST PRET! Vous pouvez lancer:")
        print("    sky launch sky_train_sample.yaml")
    else:
        print("\n[FAIL] Certaines verifications ont echoue.")
        print("    Corrigez les problemes avant de lancer.")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    main()

