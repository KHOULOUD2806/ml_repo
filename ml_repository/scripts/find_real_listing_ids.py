#!/usr/bin/env python3
"""
Find real listing IDs from S3 to use for testing
"""
import sys
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.s3_utils import S3Client

def extract_listing_id_from_path(file_path: str) -> str:
    """Extract listing ID from S3 file path"""
    # Pattern: ...id=LISTING_ID__...
    match = re.search(r'id=([^_]+)', file_path)
    if match:
        return match.group(1)
    return None

def find_real_listing_ids(s3_client: S3Client, max_ids: int = 10) -> list:
    """Find real listing IDs from S3"""
    print("Searching for real listing IDs in S3...")
    
    listing_ids = set()
    
    # Method 1: Extract from HTML files
    print("\n[Method 1] Checking HTML files...")
    prefix = "data/bronze/detail_html/files/source/immowelt/region/Berlin/local_date/"
    files = s3_client.list_files(prefix, max_keys=200)
    
    for file_path in files:
        listing_id = extract_listing_id_from_path(file_path)
        if listing_id and listing_id not in listing_ids:
            listing_ids.add(listing_id)
            if len(listing_ids) >= max_ids:
                break
    
    print(f"  Found {len(listing_ids)} ID(s) from HTML files")
    
    # Method 2: Try to find in features files
    if len(listing_ids) < max_ids:
        print("\n[Method 2] Checking features files...")
        prefix = "deduplication/datasets/"
        files = s3_client.list_files(prefix, max_keys=50)
        
        for file_path in files:
            if 'features.jsonl' in file_path:
                try:
                    # Download and read first few lines
                    import json
                    import tempfile
                    with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.jsonl') as tmp:
                        if s3_client.download_file(file_path, tmp.name):
                            with open(tmp.name, 'r', encoding='utf-8') as f:
                                for i, line in enumerate(f):
                                    if i >= 5:  # Read first 5 lines
                                        break
                                    if line.strip():
                                        data = json.loads(line)
                                        # Try different ID field names
                                        for field in ['id_a', 'id_b', 'listing_id', 'id']:
                                            if field in data:
                                                lid = str(data[field])
                                                if lid and lid not in listing_ids:
                                                    listing_ids.add(lid)
                                                    if len(listing_ids) >= max_ids:
                                                        break
                                        if len(listing_ids) >= max_ids:
                                            break
                    Path(tmp.name).unlink(missing_ok=True)
                    if len(listing_ids) >= max_ids:
                        break
                except Exception as e:
                    print(f"  Error reading {file_path}: {e}")
                    continue
    
    print(f"\nTotal found: {len(listing_ids)} listing ID(s)")
    return list(listing_ids)

if __name__ == "__main__":
    print("=" * 60)
    print("Finding Real Listing IDs from S3")
    print("=" * 60)
    
    s3_client = S3Client()
    listing_ids = find_real_listing_ids(s3_client, max_ids=10)
    
    print(f"\nFound {len(listing_ids)} listing ID(s):")
    for i, lid in enumerate(listing_ids, 1):
        print(f"  {i}. {lid}")
    
    if listing_ids:
        # Create pairs for testing
        pairs = []
        for i in range(0, len(listing_ids) - 1, 2):
            if i + 1 < len(listing_ids):
                pairs.append({
                    "id_a": listing_ids[i],
                    "id_b": listing_ids[i + 1],
                    "label": 0  # Will be labeled in Label Studio
                })
        
        # Save to file
        import json
        output_file = Path(__file__).parent.parent / "test_data" / "real_labels.jsonl"
        output_file.parent.mkdir(exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for pair in pairs:
                f.write(json.dumps(pair) + '\n')
        
        print(f"\n✓ Created test file: {output_file}")
        print(f"  Contains {len(pairs)} pair(s)")
        print(f"\nTo use:")
        print(f"  python scripts/workflow_complete.py --import {output_file}")
    else:
        print("\n✗ No listing IDs found. Check S3 paths.")
