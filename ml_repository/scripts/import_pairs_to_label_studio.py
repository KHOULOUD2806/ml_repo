#!/usr/bin/env python3
"""
Script simple et fonctionnel pour importer des paires dans Label Studio
Format exact : common_text + text_pairs avec field, text_a, text_b
"""
import sys
import os
import json
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.labeling.label_studio_client import LabelStudioClient
from data.labeling.xml_templates import DUPLICATE_DETECTION_XML
from data.labeling.constants import DEFAULT_DUPLICATE_DETECTION_PROJECT_ID
from utils.s3_utils import S3Client
from data.labeling.metadata_loader import (
    get_listing_images,
    load_listing_metadata,
    format_metadata_context,
    extract_field_value
)
from scripts.workflow_complete import transform_to_label_studio_format

# Configuration - Same as setup_label_studio_simple.py
LABEL_STUDIO_URL = os.getenv("LABEL_STUDIO_URL", "http://label-studio.roam-ai-internal.com")
LABEL_STUDIO_API_KEY = os.getenv("LABEL_STUDIO_API_KEY", 
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ0b2tlbl90eXBlIjoicmVmcmVzaCIsImV4cCI6ODA3Mzg1NjM2MCwiaWF0IjoxNzY2NjU2MzYwLCJqdGkiOiJhNWRkZDVjODkyYmE0ODM1YTQwMjkyNTE4NDJmYjE2NiIsInVzZXJfaWQiOjN9.8mKvn2F5OX8yE0rym-SU5gWO6ZzERP_bdwdDtYYc-9E")

if not LABEL_STUDIO_URL or not LABEL_STUDIO_API_KEY:
    sys.stderr.write("=" * 60 + "\n")
    sys.stderr.write("ERROR: LABEL_STUDIO configuration missing\n")
    sys.stderr.write("=" * 60 + "\n")
    sys.stderr.write("\nSet environment variables:\n")
    sys.stderr.write("  $env:LABEL_STUDIO_URL='http://label-studio.roam-ai-internal.com'\n")
    sys.stderr.write("  $env:LABEL_STUDIO_API_KEY='your-token'\n")
    sys.exit(1)


def create_task_from_pair(pair: Dict, s3_client: S3Client) -> Dict:
    """
    Create a Label Studio task in the EXACT format expected by the template
    
    Required format:
    {
        "data": {
            "common_text": "Session Metadata here",
            "text_pairs": [
                {
                    "field": "Title",
                    "text_a": "Text A",
                    "text_b": "Text B"
                }
            ]
        }
    }
    """
    id_a = pair.get('id_a', 'N/A')
    id_b = pair.get('id_b', 'N/A')
    
    # 1. Load metadata from real_estate_records
    sys.stderr.write(f"    Loading metadata for {id_a[:8]}...\n")
    metadata_a = load_listing_metadata(id_a, s3_client) if id_a != 'N/A' else {}
    
    # If no metadata found, at least include the ID
    if not metadata_a and id_a != 'N/A':
        metadata_a = {'listing_id': id_a, 'id': id_a}
    
    sys.stderr.write(f"      Metadata A: {len(metadata_a)} fields found\n")
    if metadata_a:
        sys.stderr.write(f"      Fields: {', '.join(list(metadata_a.keys())[:5])}\n")
    
    sys.stderr.write(f"    Loading metadata for {id_b[:8]}...\n")
    metadata_b = load_listing_metadata(id_b, s3_client) if id_b != 'N/A' else {}
    
    # If no metadata found, at least include the ID
    if not metadata_b and id_b != 'N/A':
        metadata_b = {'listing_id': id_b, 'id': id_b}
    
    sys.stderr.write(f"      Metadata B: {len(metadata_b)} fields found\n")
    if metadata_b:
        sys.stderr.write(f"      Fields: {', '.join(list(metadata_b.keys())[:5])}\n")
    
    # 2. Format common_text with ALL metadata
    metadata_a_str = format_metadata_context(metadata_a, id_a)
    metadata_b_str = format_metadata_context(metadata_b, id_b)
    common_text = f"LISTING A: {metadata_a_str}\nLISTING B: {metadata_b_str}"
    
    # 3. Create text_pairs with fields to compare
    text_pairs = []
    
    # Default fields to compare (use real field names from scraped_data_structured_2)
    fields_to_compare = [
        'areas.living_area_m2',  # Living area
        'building_structure',  # Building structure
        'long_description_text',  # Long description
        'short_description_text',  # Short description
        'property_type_id',  # Property type
        'rooms_layout.number_of_rooms',  # Number of rooms
        'address_struct.postal_code',  # Postal code
        # Price: try rental first, then sale
        'pricing_rental.monthly_rent',  # Monthly rent (if rental)
        'pricing_sale.asking_price',  # Sale price (if sale)
    ]
    
    # 4. Load images first (we'll use them for the images field)
    images_a = get_listing_images(id_a, s3_client) if id_a != 'N/A' else []
    images_b = get_listing_images(id_b, s3_client) if id_b != 'N/A' else []
    
    # Add each field to text_pairs (always include images arrays, empty for non-image fields)
    for field_path in fields_to_compare:
        # Extract values even if metadata is empty (will return informative message)
        value_a = extract_field_value(metadata_a, field_path, id_a) if metadata_a else f"Metadata not available for {id_a[:8]}"
        value_b = extract_field_value(metadata_b, field_path, id_b) if metadata_b else f"Metadata not available for {id_b[:8]}"
        
        # Add even if both values are "NOT PRESENT" so user sees we searched
        # Always include images arrays (empty for non-image fields)
        text_pairs.append({
            "field": field_path,
            "text_a": str(value_a),
            "text_b": str(value_b),
            "images_a": [],  # Empty array for non-image fields
            "images_b": []   # Empty array for non-image fields
        })
    
    # 5. Add images field with ALL image URLs (not just first one)
    if images_a or images_b:
        # Empty text for images field since images are displayed visually (no need for URLs text)
        text_pairs.append({
            "field": "images",
            "text_a": "",  # Empty - images are displayed visually
            "text_b": "",  # Empty - images are displayed visually
            "images_a": images_a,  # Array of all image URLs for Option A
            "images_b": images_b    # Array of all image URLs for Option B
        })
    
    # 5. Create task in EXACT format
    task = {
        "data": {
            "common_text": common_text,
            "text_pairs": text_pairs
        }
    }
    
    return task


def main():
    """Main function"""
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: python import_pairs_to_label_studio.py <pairs_file.jsonl> [project_id]\n")
        sys.stderr.write("  pairs_file.jsonl: File with pairs in format {'id_a': '...', 'id_b': '...'}\n")
        sys.stderr.write(f"  project_id: Label Studio project ID (default: {DEFAULT_DUPLICATE_DETECTION_PROJECT_ID})\n")
        sys.exit(1)
    
    pairs_file = sys.argv[1]
    project_id = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_DUPLICATE_DETECTION_PROJECT_ID
    
    sys.stderr.write("=" * 60 + "\n")
    sys.stderr.write("IMPORT PAIRS TO LABEL STUDIO\n")
    sys.stderr.write("=" * 60 + "\n")
    
    try:
        # 1. Load pairs
        sys.stderr.write(f"\n[1] Loading pairs from {pairs_file}...\n")
        pairs = []
        with open(pairs_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    pairs.append(json.loads(line))
        
        sys.stderr.write(f"  ✓ {len(pairs)} pair(s) loaded\n")
        
        # 2. Connect to S3
        sys.stderr.write("\n[2] Connecting to S3...\n")
        s3_client = S3Client()
        sys.stderr.write("  ✓ Connected to S3\n")
        
        # 3. Connect to Label Studio
        sys.stderr.write("\n[3] Connecting to Label Studio...\n")
        client = LabelStudioClient(
            base_url=LABEL_STUDIO_URL,
            api_key=LABEL_STUDIO_API_KEY
        )
        sys.stderr.write("  ✓ Connected to Label Studio\n")
        
        # 4. Create project if needed
        if project_id is None:
            sys.stderr.write("\n[4] Creating Label Studio project...\n")
            project = client.create_project(
                title="Import Pairs - Duplicate Detection",
                label_config=DUPLICATE_DETECTION_XML,
                description="Project created automatically for pair import"
            )
            project_id = project['id']
            sys.stderr.write(f"  ✓ Project created! ID: {project_id}\n")
        else:
            sys.stderr.write(f"\n[4] Using existing project ID: {project_id}\n")
        
        # 5. Transform pairs to tasks
        sys.stderr.write(f"\n[5] Transforming {len(pairs)} pairs to Label Studio tasks...\n")
        tasks = []
        
        for i, pair in enumerate(pairs, 1):
            sys.stderr.write(f"  [{i}/{len(pairs)}] Processing pair {pair.get('id_a', 'N/A')[:8]}...\n")
            task = create_task_from_pair(pair, s3_client)
            tasks.append(task)
        
        sys.stderr.write(f"  ✓ {len(tasks)} task(s) prepared\n")
        
        # 6. Import to Label Studio
        sys.stderr.write(f"\n[6] Importing {len(tasks)} tasks to Label Studio...\n")
        result = client.import_tasks(project_id=project_id, tasks=tasks)
        
        sys.stderr.write(f"  ✓ {result['tasks_imported']} task(s) imported\n")
        
        # 7. Display result
        sys.stderr.write("\n" + "=" * 60 + "\n")
        sys.stderr.write("SUCCESS!\n")
        sys.stderr.write("=" * 60 + "\n")
        sys.stderr.write(f"\nProject ID: {project_id}\n")
        sys.stderr.write(f"Tasks imported: {result['tasks_imported']}\n")
        sys.stderr.write(f"\nTo label:\n")
        sys.stderr.write(f"  {LABEL_STUDIO_URL}/projects/{project_id}/\n")
        sys.stderr.write(f"\nData format:\n")
        sys.stderr.write(f"  ✓ common_text: Contains all metadata (IDs, prices, area, etc.)\n")
        sys.stderr.write(f"  ✓ text_pairs: List with field, text_a, text_b for each field\n")
        sys.stderr.write(f"  ✓ Images: URLs in text_pairs as text\n")
        
    except Exception as e:
        sys.stderr.write(f"\n❌ ERREUR: {e}\n")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

