"""
Labeling commands
"""
from utils.logging_utils import setup_logger
from utils.s3_utils import S3Client
from data.labeling.manager import LabelManager

logger = setup_logger("cli", level="INFO")


def cmd_upload_labels(args):
    """Upload labeled pairs to S3"""
    import json
    
    s3_client = S3Client()
    label_manager = LabelManager(s3_client)
    
    # Load labels from file
    labels_file = args.labels_file
    if labels_file.endswith('.json') or labels_file.endswith('.jsonl'):
        with open(labels_file, 'r') as f:
            if labels_file.endswith('.jsonl'):
                labels = [json.loads(line) for line in f if line.strip()]
            else:
                labels = json.load(f)
    elif labels_file.endswith('.csv'):
        import csv
        with open(labels_file, 'r') as f:
            reader = csv.DictReader(f)
            labels = list(reader)
    else:
        logger.error(f"Unsupported file format: {labels_file}")
        return
    
    logger.info(f"Uploading {len(labels)} labeled pairs...")
    
    # Use add_labels if merge_with is specified (creates new version automatically)
    if args.merge_with:
        labels_path = label_manager.add_labels(
            labels,
            merge_with_version=args.merge_with,
            new_version=args.version
        )
        logger.info(f"Labels merged with {args.merge_with} and uploaded successfully: {labels_path}")
    else:
        labels_path = label_manager.upload_labels(
            labels,
            version=args.version,
            format=args.format
        )
        logger.info(f"Labels uploaded successfully: {labels_path}")


def cmd_list_labels(args):
    """List all label versions"""
    s3_client = S3Client()
    label_manager = LabelManager(s3_client)
    
    versions = label_manager.list_versions()
    
    if not versions:
        logger.info("No label versions found")
        return
    
    logger.info("=" * 60)
    logger.info("Label Versions")
    logger.info("=" * 60)
    
    for version_info in versions:
        logger.info(f"\nVersion: {version_info.get('version', 'unknown')}")
        logger.info(f"  File: {version_info.get('filename', 'unknown')}")
        logger.info(f"  Pairs: {version_info.get('num_pairs', 0)}")
        logger.info(f"  Uploaded: {version_info.get('uploaded_at', 'unknown')}")


def cmd_download_labels(args):
    """Download labeled pairs from S3"""
    s3_client = S3Client()
    label_manager = LabelManager(s3_client)
    
    labels = label_manager.download_labels(version=args.version, latest=args.latest)
    
    logger.info(f"Downloaded {len(labels)} labeled pairs")
    
    if args.output:
        import json
        with open(args.output, 'w') as f:
            if args.output.endswith('.jsonl'):
                for label in labels:
                    f.write(json.dumps(label) + '\n')
            else:
                json.dump(labels, f, indent=2)
        logger.info(f"Saved to {args.output}")
    else:
        # Print first few
        logger.info("\nFirst 5 pairs:")
        for i, label in enumerate(labels[:5]):
            logger.info(f"  {i+1}. {label}")

