#!/usr/bin/env python3
"""
Setup Vast.ai credentials for Sky Pilot
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

def setup_vast_ai():
    """
    Instructions for setting up Vast.ai with Sky Pilot
    
    Steps:
    1. Get Vast.ai API key from https://vast.ai/console/account
    2. Configure Sky Pilot to use Vast.ai
    3. Launch training
    """
    print("=" * 60)
    print("Vast.ai Setup for Sky Pilot")
    print("=" * 60)
    
    print("\n[1] Get Vast.ai API Key")
    print("  - Go to: https://vast.ai/console/account")
    print("  - Copy your API key")
    
    print("\n[2] Configure Sky Pilot")
    print("  Run this command:")
    print("  sky configure")
    print("\n  When prompted:")
    print("  - Select 'Vast.ai' as cloud provider")
    print("  - Enter your Vast.ai API key")
    
    print("\n[3] Verify Configuration")
    print("  sky status")
    print("  (Should show Vast.ai as available)")
    
    print("\n[4] Launch Training")
    print("  export FEATURES_S3_PATH=deduplication/datasets/sample_20251219T131536Z/features.jsonl")
    print("  sky launch sky_train_sample.yaml")
    
    print("\n[5] Monitor Progress")
    print("  sky queue")
    print("  sky logs <task_id>")
    
    print("\n" + "=" * 60)
    print("Alternative: Use Sky Pilot's automatic provider selection")
    print("Sky Pilot will automatically use Vast.ai if configured")
    print("=" * 60)


if __name__ == "__main__":
    setup_vast_ai()

