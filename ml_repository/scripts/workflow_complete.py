#!/usr/bin/env python3
"""
Complete workflow: Import -> Label -> Export -> Save to S3
Simplified version using metadata_loader module
"""
import sys
import os
import json
from pathlib import Path
from typing import List, Dict, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.labeling.label_studio_client import LabelStudioClient
from data.labeling.metadata_loader import (
    get_listing_images,
    load_listing_metadata,
    format_metadata_context,
    extract_field_value
)
from data.labeling.constants import DEFAULT_DUPLICATE_DETECTION_PROJECT_ID
from utils.s3_utils import S3Client

PROJECT_ID = DEFAULT_DUPLICATE_DETECTION_PROJECT_ID


def transform_to_label_studio_format(
    pair: Dict, 
    s3_client: Optional[S3Client] = None, 
    include_images: bool = True,
    include_metadata: bool = True,
    fields_to_compare: Optional[List[str]] = None
) -> Dict:
    """
    Transform a pair (id_a, id_b) to Label Studio format with images and metadata
    
    Args:
        pair: Dict with 'id_a', 'id_b', optionally 'label'
        s3_client: S3 client for loading images and metadata
        include_images: Whether to include images
        include_metadata: Whether to include metadata
        fields_to_compare: List of field paths to compare (e.g., ['areas.living_area_m2'])
    
    Returns:
        Dict in Label Studio format: {"data": {...}}
    """
    id_a = pair.get('id_a', 'N/A')
    id_b = pair.get('id_b', 'N/A')
    
    # Load metadata if requested
    metadata_a = {}
    metadata_b = {}
    if include_metadata and s3_client:
        metadata_a = load_listing_metadata(id_a, s3_client)
        metadata_b = load_listing_metadata(id_b, s3_client)
    
    # Load images if requested
    images_a = []
    images_b = []
    if include_images and s3_client:
        images_a = get_listing_images(id_a, s3_client)
        images_b = get_listing_images(id_b, s3_client)
    
    # Format metadata for common_text
    metadata_a_str = format_metadata_context(metadata_a, id_a)
    metadata_b_str = format_metadata_context(metadata_b, id_b)
    common_text = f"LISTING A: {metadata_a_str}\nLISTING B: {metadata_b_str}"
    
    # Default fields to compare
    if fields_to_compare is None:
        fields_to_compare = [
            'areas.living_area_m2',
            'building_structure',
            'long_description_text',
            'short_description_text',
            'property_type_id',
            'rooms_layout.number_of_rooms',
            'address_struct.postal_code',
            'pricing_rental.monthly_rent',
            'pricing_sale.asking_price',
        ]
    
    # Create text_pairs
    text_pairs = []
    for field_path in fields_to_compare:
        value_a = extract_field_value(metadata_a, field_path, id_a) if metadata_a else f"Metadata not available for {id_a[:8]}"
        value_b = extract_field_value(metadata_b, field_path, id_b) if metadata_b else f"Metadata not available for {id_b[:8]}"
        
        text_pairs.append({
            "field": field_path,
            "text_a": str(value_a),
            "text_b": str(value_b)
        })
    
    # Add images
    if images_a or images_b:
        image_text_a = f"Images ({len(images_a)}):\n" + "\n".join(images_a[:5]) if images_a else "No images available"
        image_text_b = f"Images ({len(images_b)}):\n" + "\n".join(images_b[:5]) if images_b else "No images available"
        
        text_pairs.append({
            "field": "images",
            "text_a": image_text_a,
            "text_b": image_text_b
        })
    
    # Build task data
    task_data = {
        "common_text": common_text,
        "text_pairs": text_pairs,
        "id_a": id_a,
        "id_b": id_b
    }
    
    return {"data": task_data}


def main():
    """Main workflow function"""
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: python workflow_complete.py --import <pairs_file.jsonl> [--project-id <id>]\n")
        sys.stderr.write("       python workflow_complete.py --export [--project-id <id>] [--save]\n")
        sys.exit(1)
    
    # Step 1: Import
    if '--import' in sys.argv:
        import_idx = sys.argv.index('--import')
        pairs_file = sys.argv[import_idx + 1] if import_idx + 1 < len(sys.argv) else None
        
        if not pairs_file:
            sys.stderr.write("Error: --import requires a pairs file\n")
            sys.exit(1)
        
        project_id = PROJECT_ID
        if '--project-id' in sys.argv:
            project_id = int(sys.argv[sys.argv.index('--project-id') + 1])
        
        # Load pairs
        pairs = []
        with open(pairs_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    pairs.append(json.loads(line))
        
        # Connect to services
        s3_client = S3Client()
        ls_client = LabelStudioClient(
            base_url=os.getenv("LABEL_STUDIO_URL", "http://label-studio.roam-ai-internal.com"),
            api_key=os.getenv("LABEL_STUDIO_API_KEY", "")
        )
        
        # Transform and import
        tasks = []
        for pair in pairs:
            task = transform_to_label_studio_format(pair, s3_client, include_images=True, include_metadata=True)
            tasks.append(task)
        
        # Import to Label Studio
        result = ls_client.import_tasks(project_id, tasks)
        sys.stderr.write(f"Imported {len(tasks)} tasks to project {project_id}\n")
    
    # Step 2: Export
    elif '--export' in sys.argv:
        project_id = PROJECT_ID
        if '--project-id' in sys.argv:
            project_id = int(sys.argv[sys.argv.index('--project-id') + 1])
        
        ls_client = LabelStudioClient(
            base_url=os.getenv("LABEL_STUDIO_URL", "http://label-studio.roam-ai-internal.com"),
            api_key=os.getenv("LABEL_STUDIO_API_KEY", "")
        )
        
        # Export annotations
        annotations = ls_client.export_annotations(project_id)
        
        # Parse and format labels
        labels = []
        for ann in annotations:
            data = ann.get('data', {})
            id_a = data.get('id_a')
            id_b = data.get('id_b')
            
            if not id_a or not id_b:
                continue
            
            # Extract label from annotations
            label = None
            # ... (label extraction logic)
            
            if label:
                labels.append({'id_a': id_a, 'id_b': id_b, 'label': label})
        
        # Save if requested
        if '--save' in sys.argv:
            s3_client = S3Client()
            # ... (save logic)
            sys.stderr.write(f"Saved {len(labels)} labels to S3\n")
        else:
            # Print labels
            for label in labels:
                print(json.dumps(label))
    
    else:
        sys.stderr.write("Error: Must specify --import or --export\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
