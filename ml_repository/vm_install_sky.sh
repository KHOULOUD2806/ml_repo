#!/bin/bash
echo "=== Installation Sky Pilot ==="
pip install -U "skypilot[vast]" "vastai-sdk>=0.1.12"
sky check
cd /media/sf_ml_repository 2>/dev/null || cd ~/ml_repository 2>/dev/null
export FEATURES_S3_PATH=deduplication/datasets/sample_20251219T131536Z/features.jsonl
sky launch sky_train_sample.yaml