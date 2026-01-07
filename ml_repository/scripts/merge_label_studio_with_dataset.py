#!/usr/bin/env python3
"""
Merge Label Studio exports with existing datasets
- Load labels from label_studio/exports/
- Merge with datasets/version_XXX/pairs.jsonl
- Create new dataset version with merged data
"""
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Set, Optional

# Add root directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger

logger = setup_logger("merge_label_studio", level="INFO")


def load_label_studio_export(s3_client: S3Client, export_path: str) -> List[Dict]:
    """Load Label Studio export from S3"""
    logger.info(f"Loading Label Studio export: {export_path}")
    labels = s3_client.download_jsonl(export_path)
    if not labels:
        raise ValueError(f"No labels found at {export_path}")
    logger.info(f"  Loaded {len(labels)} labels")
    return labels


def load_dataset(s3_client: S3Client, dataset_path: str) -> List[Dict]:
    """Load dataset from S3"""
    logger.info(f"Loading dataset: {dataset_path}")
    pairs = s3_client.download_jsonl(dataset_path)
    if not pairs:
        raise ValueError(f"No pairs found at {dataset_path}")
    logger.info(f"  Loaded {len(pairs)} pairs")
    return pairs


def merge_labels_with_dataset(
    labels: List[Dict],
    pairs: List[Dict],
    merge_strategy: str = "update"
) -> List[Dict]:
    """
    Merge Label Studio labels with dataset pairs
    
    Args:
        labels: Label Studio labels
        pairs: Dataset pairs
        merge_strategy: "update" (update existing) or "append" (add new only)
    
    Returns:
        Merged pairs
    """
    logger.info(f"\nMerging {len(labels)} labels with {len(pairs)} pairs...")
    
    # Create index of labels by text_id
    labels_by_text_id = {}
    for label in labels:
        text_id = label.get("text_id")
        if text_id:
            labels_by_text_id[text_id] = label
    
    logger.info(f"  Indexed {len(labels_by_text_id)} labels by text_id")
    
    # Merge pairs with labels
    merged_pairs = []
    updated_count = 0
    new_count = 0
    
    # Track which text_ids have been updated
    updated_text_ids: Set[str] = set()
    
    for pair in pairs:
        # Try to find matching label
        # Check if pair has text_id or if we need to match by listing IDs
        text_id = pair.get("text_id")
        
        if text_id and text_id in labels_by_text_id:
            # Update pair with label
            label = labels_by_text_id[text_id]
            
            # Update real_estate_record with corrected_record
            if "corrected_record" in label:
                pair["real_estate_record"] = label["corrected_record"]
            
            # Add label metadata
            pair["label_source"] = "label_studio"
            pair["annotator_id"] = label.get("annotator_id")
            pair["label_time"] = label.get("label_time")
            pair["project_type"] = label.get("project_type")
            pair["schema_version"] = label.get("schema_version")
            
            updated_count += 1
            updated_text_ids.add(text_id)
        else:
            # Keep original pair
            pass
        
        merged_pairs.append(pair)
    
    # Add new labels that don't match any pair (if append strategy)
    if merge_strategy == "append":
        for text_id, label in labels_by_text_id.items():
            if text_id not in updated_text_ids:
                # Create new pair from label
                new_pair = {
                    "text_id": text_id,
                    "real_estate_record": label.get("corrected_record", {}),
                    "label_source": "label_studio",
                    "annotator_id": label.get("annotator_id"),
                    "label_time": label.get("label_time"),
                    "project_type": label.get("project_type"),
                    "schema_version": label.get("schema_version")
                }
                merged_pairs.append(new_pair)
                new_count += 1
    
    logger.info(f"  Updated: {updated_count} pairs")
    if merge_strategy == "append":
        logger.info(f"  Added: {new_count} new pairs")
    
    return merged_pairs


def merge_and_save(
    label_studio_export_path: str,
    dataset_version: str,
    output_version: Optional[str] = None,
    merge_strategy: str = "update",
    s3_prefix: str = "deduplication"
) -> str:
    """
    Merge Label Studio export with dataset and save new version
    
    Args:
        label_studio_export_path: S3 path to Label Studio export
        dataset_version: Dataset version to merge with (e.g., "version_20250115T100000Z")
        output_version: Output version (if not provided, auto-generated)
        merge_strategy: "update" or "append"
        s3_prefix: S3 prefix
    
    Returns:
        S3 path to new dataset version
    """
    logger.info("=" * 60)
    logger.info("Merge Label Studio with Dataset")
    logger.info("=" * 60)
    
    s3_client = S3Client()
    
    # Load data
    labels = load_label_studio_export(s3_client, label_studio_export_path)
    pairs_path = f"{s3_prefix}/datasets/{dataset_version}/pairs.jsonl"
    pairs = load_dataset(s3_client, pairs_path)
    
    # Merge
    merged_pairs = merge_labels_with_dataset(labels, pairs, merge_strategy)
    
    # Generate output version
    if not output_version:
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%SZ")
        output_version = f"version_{timestamp}"
    
    # Save merged dataset
    output_path = f"{s3_prefix}/datasets/{output_version}/pairs.jsonl"
    logger.info(f"\nSaving merged dataset to: {output_path}")
    
    if s3_client.upload_jsonl(merged_pairs, output_path):
        logger.info(f"  [OK] Merged dataset saved")
        
        # Save metadata
        metadata = {
            "created_at": datetime.now().isoformat(),
            "source_dataset": dataset_version,
            "label_studio_export": label_studio_export_path,
            "merge_strategy": merge_strategy,
            "num_pairs": len(merged_pairs),
            "num_labels_merged": len(labels)
        }
        
        metadata_path = f"{s3_prefix}/datasets/{output_version}/metadata.json"
        if s3_client.upload_json(metadata, metadata_path):
            logger.info(f"  [OK] Metadata saved")
        
        logger.info("\n" + "=" * 60)
        logger.info("Merge completed successfully!")
        logger.info("=" * 60)
        logger.info(f"Output version: {output_version}")
        logger.info(f"Total pairs: {len(merged_pairs)}")
        
        return output_path
    else:
        raise RuntimeError("Failed to save merged dataset")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Merge Label Studio export with existing dataset"
    )
    
    parser.add_argument(
        "label_studio_export",
        type=str,
        help="S3 path to Label Studio export (e.g., deduplication/label_studio/exports/20250115T100000Z/labels.jsonl)"
    )
    
    parser.add_argument(
        "dataset_version",
        type=str,
        help="Dataset version to merge with (e.g., version_20250115T100000Z)"
    )
    
    parser.add_argument(
        "--output-version",
        type=str,
        default=None,
        help="Output version (default: auto-generated)"
    )
    
    parser.add_argument(
        "--merge-strategy",
        type=str,
        choices=["update", "append"],
        default="update",
        help="Merge strategy: update (update existing) or append (add new) (default: update)"
    )
    
    parser.add_argument(
        "--s3-prefix",
        type=str,
        default="deduplication",
        help="S3 prefix (default: deduplication)"
    )
    
    args = parser.parse_args()
    
    try:
        output_path = merge_and_save(
            args.label_studio_export,
            args.dataset_version,
            args.output_version,
            args.merge_strategy,
            args.s3_prefix
        )
        
        logger.info(f"\n[SUCCESS] Merge completed!")
        logger.info(f"Output: {output_path}")
        
    except Exception as e:
        logger.error(f"[ERROR] Merge failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

