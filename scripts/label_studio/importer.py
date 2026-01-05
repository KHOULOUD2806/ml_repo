"""
Label Studio S3 importer
"""
from pathlib import Path
from datetime import datetime
from typing import Optional
from utils.s3_utils import S3Client
from utils.logging_utils import setup_logger
from scripts.label_studio.parser import parse_label_studio_export

logger = setup_logger("import_label_studio", level="INFO")


def import_to_s3(
    export_file: str,
    project_type: str = "full_edit",
    schema_version: Optional[str] = None,
    timestamp: Optional[str] = None,
    s3_prefix: str = "deduplication/label_studio/exports"
) -> str:
    """Import Label Studio export to S3"""
    logger.info("=" * 60)
    logger.info("Label Studio Export Import")
    logger.info("=" * 60)
    
    labels = parse_label_studio_export(export_file, project_type, schema_version)
    
    if not labels:
        raise ValueError("No labels found in export file")
    
    if not timestamp:
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%SZ")
    
    s3_client = S3Client()
    s3_path = f"{s3_prefix}/{timestamp}/labels.jsonl"
    
    logger.info(f"\nUploading {len(labels)} labels to S3: {s3_path}")
    
    if s3_client.upload_jsonl(labels, s3_path):
        logger.info(f"  [OK] Labels uploaded successfully")
        
        metadata = {
            "imported_at": datetime.now().isoformat(),
            "source_file": str(Path(export_file).name),
            "project_type": project_type,
            "schema_version": schema_version or "v1",
            "num_labels": len(labels),
            "s3_path": s3_path
        }
        
        metadata_path = f"{s3_prefix}/{timestamp}/metadata.json"
        if s3_client.upload_json(metadata, metadata_path):
            logger.info(f"  [OK] Metadata uploaded")
        
        logger.info("\n" + "=" * 60)
        logger.info("Import completed successfully!")
        logger.info("=" * 60)
        logger.info(f"S3 Path: {s3_path}")
        logger.info(f"Labels: {len(labels)}")
        
        return s3_path
    else:
        raise RuntimeError("Failed to upload labels to S3")

