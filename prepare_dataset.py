# -*- coding: utf-8 -*-
"""
Prepare dataset from validation CSV:
1. Convert validation CSV to Pydantic models
2. Generate negative pairs (non-duplicates)
"""

import pandas as pd
import json
import random
import sys
import os
import hashlib
import re
import zipfile
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add current directory and common paths to Python path for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
possible_paths = [
    script_dir,
    os.path.dirname(script_dir),
    '/workspace',
    os.getcwd(),
]

for path in possible_paths:
    if path and os.path.exists(path) and path not in sys.path:
        sys.path.insert(0, path)
        # Check if models.py exists here
        models_path = os.path.join(path, 'models.py')
        if os.path.exists(models_path):
            print(f"[INFO] Found models.py in: {path}")
            break

try:
    from models import Listing, ListingPair, ClassificationLabel, Dataset
except ImportError as e:
    print(f"❌ Could not import models module!")
    print(f"   Error: {e}")
    print(f"   Current directory: {os.getcwd()}")
    print(f"   Script directory: {script_dir}")
    print(f"   Python path: {sys.path[:5]}")
    print(f"   Please ensure models.py is in the same directory or in Python path")
    sys.exit(1)
from qdrant_client import QdrantClient
import boto3

# Qdrant Configuration (for getting S3 prefix)
QDRANT_URL = "https://373b68c9-a30c-420a-9eb9-685f232c210d.eu-west-1-0.aws.cloud.qdrant.io:6333"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.g-czuvP_FZnjVzLc7uBsegXjbeLYSqzmuZL2qmvb7xc"
COLLECTION_NAME = "clip_image_retrieval"

# S3 Configuration
ENDPOINT_URL = os.getenv('ENDPOINT_URL', 'https://p3i6.fra.idrivee2-26.com')
ACCESS_KEY_ID = os.getenv('ACCESS_KEY_ID', '8WnCTirsh2NuPPqf9U0c')
SECRET_ACCESS_KEY = os.getenv('SECRET_ACCESS_KEY', 'zF798XMXcQouOJI51EQadAXO9FeOrKjNC0iqGu1x')
S3_BUCKET = "vone-staging"

# Global caches for performance
_metadata_cache = {}
_images_cache = {}
_json_path_index = {}  # Cache for JSON file locations


# ZIP extraction is now handled by check_and_extract_zip.py script
# This function is kept for backward compatibility but does nothing
def check_and_extract_zip(zip_path, extract_to):
    """Check if ZIP exists and extract if needed - DEPRECATED: use check_and_extract_zip.py instead"""
    if os.path.exists(extract_to):
        return True  # Already extracted
    return False


def find_json_files_recursive(root_dir, max_depth=3):
    """Recursively find all JSON files in directory structure"""
    json_files = []
    for root, dirs, files in os.walk(root_dir):
        depth = root[len(root_dir):].count(os.sep)
        if depth > max_depth:
            dirs[:] = []  # Don't go deeper
        for file in files:
            if file.endswith('.json'):
                json_files.append(os.path.join(root, file))
    return json_files


def build_json_path_index():
    """Build an index of available JSON files to speed up lookups"""
    global _json_path_index
    if _json_path_index:
        return  # Already built
    
    print("[INFO] Building JSON file index for faster lookups...")
    
    # Try to extract ZIP if needed
    zip_paths = [
        "scraped_data_.zip",
        "/workspace/scraped_data_.zip",
        "workspace/scraped_data_.zip",
        "scraped_data_structured_2.zip",
        "../scraped_data_structured_2.zip",
        "workspace/scraped_data_structured_2.zip",
        "/workspace/scraped_data_structured_2.zip",
        os.path.join(os.getcwd(), "scraped_data_structured_2.zip"),
    ]
    
    zip_path = None
    for path in zip_paths:
        if os.path.exists(path):
            zip_path = path
            break
    
    if zip_path:
        extract_to = "real_estate_records/scraped_data_structured_2"
        if not os.path.exists(extract_to) or len(os.listdir(extract_to)) == 0:
            print(f"[INFO] Extracting ZIP: {zip_path} -> {extract_to}")
            try:
                import zipfile
                os.makedirs(extract_to, exist_ok=True)
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(os.path.dirname(extract_to) if os.path.dirname(extract_to) else ".")
                print(f"[INFO] ✅ ZIP extracted successfully")
            except Exception as e:
                print(f"[WARNING] Failed to extract ZIP: {e}")
    
    # Get current working directory
    cwd = os.getcwd()
    
    base_paths = [
        "real_estate_records",
        "/workspace/real_estate_records",
        os.path.join(cwd, "real_estate_records"),
        os.path.join(os.path.dirname(cwd), "real_estate_records"),  # Parent directory
    ]
    
    sources = ['immowelt', 'kleinanzeigen']
    formats = ['scraped_data_structured_2', 'scraped_data_json_2']
    
    found_dirs = []
    for base_path in base_paths:
        if os.path.exists(base_path):
            found_dirs.append(base_path)
            # First try structured search
            structured_count = 0
            for fmt in formats:
                for src in sources:
                    json_dir = os.path.join(base_path, fmt, src)
                    if os.path.exists(json_dir):
                        try:
                            file_count = 0
                            for filename in os.listdir(json_dir):
                                if filename.endswith('.json'):
                                    listing_id = filename[:-5]  # Remove .json
                                    key = (listing_id, src, fmt)
                                    if key not in _json_path_index:
                                        full_path = os.path.join(json_dir, filename)
                                        # Normalize path and use absolute path for reliability
                                        full_path = os.path.abspath(os.path.normpath(full_path))
                                        if os.path.exists(full_path):  # Verify file exists
                                            _json_path_index[key] = full_path
                                            file_count += 1
                            if file_count > 0:
                                print(f"[INFO] Found {file_count} JSON files in {json_dir}")
                                structured_count += file_count
                        except Exception as e:
                            print(f"[WARNING] Error reading {json_dir}: {e}")
            
            # Also try recursive search to catch any files not in standard structure
            # (This helps if files are in nested directories or have unusual paths)
            # Always do recursive search to ensure we find all files
                print(f"[INFO] Trying recursive search in {base_path}...")
                try:
                    json_files = find_json_files_recursive(base_path)
                    print(f"[INFO] Found {len(json_files)} JSON files recursively")
                    
                    for json_file in json_files:
                        # Normalize path first
                        json_file = os.path.abspath(os.path.normpath(json_file))
                        
                        # Skip if file doesn't exist
                        if not os.path.exists(json_file):
                            continue
                        
                        # Try to extract source and listing_id from path
                        path_parts = json_file.split(os.sep)
                        filename = os.path.basename(json_file)
                        listing_id = filename[:-5] if filename.endswith('.json') else None
                        
                        if listing_id:
                            # Try to detect source from path
                            detected_source = None
                            detected_format = None
                            
                            json_file_lower = json_file.lower()
                            if 'immowelt' in json_file_lower:
                                detected_source = 'immowelt'
                            elif 'kleinanzeigen' in json_file_lower:
                                detected_source = 'kleinanzeigen'
                            
                            if 'scraped_data_structured' in json_file:
                                detected_format = 'scraped_data_structured_2'
                            elif 'scraped_data_json' in json_file:
                                detected_format = 'scraped_data_json_2'
                            
                            if detected_source and detected_format:
                                key = (listing_id, detected_source, detected_format)
                                if key not in _json_path_index:
                                    # Fix double nesting issue: scraped_data_structured_2/scraped_data_structured_2/
                                    normalized_path = json_file.replace(
                                        'scraped_data_structured_2/scraped_data_structured_2/',
                                        'scraped_data_structured_2/'
                                    ).replace(
                                        'scraped_data_json_2/scraped_data_json_2/',
                                        'scraped_data_json_2/'
                                    )
                                    # Normalize again after replacement
                                    normalized_path = os.path.abspath(os.path.normpath(normalized_path))
                                    # Verify the file exists before adding to index
                                    if os.path.exists(normalized_path):
                                        _json_path_index[key] = normalized_path
                                    elif os.path.exists(json_file):
                                        _json_path_index[key] = json_file
                            elif detected_source:  # At least we know the source
                                # Try both formats
                                for fmt in formats:
                                    key = (listing_id, detected_source, fmt)
                                    if key not in _json_path_index:
                                        _json_path_index[key] = json_file
                except Exception as e:
                    print(f"[WARNING] Error in recursive search: {e}")
    
    if found_dirs:
        print(f"[INFO] Searched in base paths: {found_dirs}")
    else:
        print(f"[WARNING] No base paths found! Current directory: {cwd}")
        print(f"[WARNING] Tried paths: {base_paths}")
    
    print(f"[INFO] Indexed {len(_json_path_index)} JSON files total")


def get_listing_metadata(listing_id, source=None, debug=False):
    """Get listing metadata from scraped_data_json_2 only"""
    # Use load_metadata_from_json which reads from scraped_data_json_2
    return load_metadata_from_json(listing_id, source=source, debug=debug)


def list_images_from_s3(s3_client, listing_id):
    """List all images for a listing directly from S3 - same as download_images_for_validation.py"""
    try:
        qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, check_compatibility=False)
        scroll_result, _ = qdrant_client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter={"must": [{"key": "listing_id", "match": {"value": listing_id}}]},
            limit=1,
            with_payload=True
        )
        
        if not scroll_result:
            return []
        
        s3_uri = scroll_result[0].payload.get('s3_uri')
        if not s3_uri:
            return []
        
        # Extract prefix: data/bronze/listings_images/files/source/{source}/region/{region}/local_date/{date}/
        match = re.match(r's3://[^/]+/(data/bronze/listings_images/files/source/[^/]+/region/[^/]+/local_date/[^/]+)', s3_uri)
        if not match:
            return []
        
        prefix = f"{match.group(1)}/"
        # Files start with listing_id followed by __
        file_prefix = f"{prefix}{listing_id}__"
        
        # List all images in S3 that start with listing_id__
        image_keys = []
        paginator = s3_client.get_paginator('list_objects_v2')
        for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=file_prefix):
            for obj in page.get('Contents', []):
                key = obj.get('Key', '')
                if key and key.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp')):
                    image_keys.append(key)
        
        return [f"s3://{S3_BUCKET}/{key}" for key in image_keys]
    except Exception:
        return []


def get_images_from_qdrant(listing_id):
    """Get all image URIs for a listing directly from Qdrant (fallback method) - same as download_images_for_validation.py"""
    try:
        qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, check_compatibility=False)
        uris = []
        offset = None
        
        while True:
            scroll_result, next_offset = qdrant_client.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter={"must": [{"key": "listing_id", "match": {"value": listing_id}}]},
                limit=100,
                with_payload=True,
                offset=offset
            )
            
            for point in scroll_result:
                s3_uri = point.payload.get('s3_uri')
                if s3_uri and s3_uri not in uris:
                    uris.append(s3_uri)
            
            offset = next_offset
            if next_offset is None:
                break
        
        return uris
    except Exception:
        return []


def get_listing_images(listing_id, s3_client, source=None, debug=False):
    """Get all image URIs for a listing directly from S3, fallback to Qdrant if empty - same as download_images_for_validation.py"""
    # Check cache first
    cache_key = (listing_id, source)
    if cache_key in _images_cache:
        return _images_cache[cache_key]
    
    # Method 1: Try Qdrant-based S3 search (same as download_images_for_validation.py) - FASTEST
    try:
        images = list_images_from_s3(s3_client, listing_id)
        if images:
            if debug:
                print(f"[DEBUG] Found {len(images)} images via S3 (Qdrant prefix) for {listing_id}")
            _images_cache[cache_key] = images
            return images
    except Exception as e:
        if debug:
            print(f"[DEBUG] Error in Qdrant-based S3 search: {e}")
    
    # Method 2: Direct S3 search (try all sources if source not known) - SLOWER, only if needed
    # Limit to 3 date folders max to avoid long waits
    sources_to_try = [source] if source and source in ['immowelt', 'kleinanzeigen'] else ['immowelt', 'kleinanzeigen']
    
    for try_source in sources_to_try:
        if debug:
            print(f"[DEBUG] Trying direct S3 search for {listing_id} (source: {try_source})")
        
        regions = ['Berlin', 'berlin']
        for region in regions:
            base_prefix = f"data/bronze/listings_images/files/source/{try_source}/region/{region}/local_date/"
            
            try:
                paginator = s3_client.get_paginator('list_objects_v2')
                date_folders = set()
                
                # Get all date folders (limit to first 10 to avoid long waits)
                date_count = 0
                for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=base_prefix, Delimiter='/'):
                    for prefix_info in page.get('CommonPrefixes', []):
                        prefix = prefix_info.get('Prefix', '')
                        if prefix:
                            date_folders.add(prefix)
                            date_count += 1
                            if date_count >= 10:  # Limit to 10 most recent date folders
                                break
                    if date_count >= 10:
                        break
                
                # Search in each date folder (stop at first match)
                for date_prefix in sorted(date_folders, reverse=True)[:5]:  # Try only 5 most recent
                    file_prefix = f"{date_prefix}{listing_id}__"
                    
                    image_keys = []
                    try:
                        for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=file_prefix, MaxKeys=20):  # Limit to 20 keys
                            for obj in page.get('Contents', []):
                                key = obj.get('Key', '')
                                if key and key.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp')):
                                    image_keys.append(f"s3://{S3_BUCKET}/{key}")
                    except Exception as e:
                        if debug:
                            print(f"[DEBUG] Error paginating S3: {e}")
                        continue
                    
                    if image_keys:
                        if debug:
                            print(f"[DEBUG] Found {len(image_keys)} images via direct S3 search (source={try_source}, prefix: {date_prefix})")
                        _images_cache[cache_key] = image_keys
                        return image_keys
            except Exception as e:
                if debug:
                    print(f"[DEBUG] Error in direct S3 search: {e}")
                continue
    
    # Method 3: Fallback to Qdrant
    qdrant_images = get_images_from_qdrant(listing_id)
    if qdrant_images:
        if debug:
            print(f"[DEBUG] Found {len(qdrant_images)} images via Qdrant for {listing_id}")
        _images_cache[cache_key] = qdrant_images
        return qdrant_images
    
    if debug:
        print(f"[DEBUG] No images found for {listing_id}")
    # Cache empty result
    _images_cache[cache_key] = []
    return []


def load_metadata_from_qdrant(listing_id, debug=False):
    """Load metadata from Qdrant payload (fallback if JSON not found)
    
    Qdrant stores metadata in the payload of image points:
    - price, sqm, postal_code, address_hash, number_of_rooms, etc.
    """
    try:
        qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, check_compatibility=False)
        
        # Get first point for this listing to extract metadata
        scroll_result, _ = qdrant_client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter={"must": [{"key": "listing_id", "match": {"value": listing_id}}]},
            limit=1,
            with_payload=True
        )
        
        if not scroll_result:
            if debug:
                print(f"[DEBUG] Listing {listing_id} not found in Qdrant")
            return {}
        
        payload = scroll_result[0].payload
        if debug:
            print(f"[DEBUG] Found metadata in Qdrant for {listing_id}")
        
        # Extract metadata from payload
        metadata = {}
        
        # Source (from s3_uri if available)
        s3_uri = payload.get('s3_uri', '')
        if s3_uri and '/source/' in s3_uri:
            try:
                parts = s3_uri.split('/source/')
                if len(parts) > 1:
                    source = parts[1].split('/')[0]
                    if source in ['immowelt', 'kleinanzeigen']:
                        metadata['source'] = source
            except:
                pass
        
        # Price
        if payload.get('price') is not None:
            try:
                metadata['price'] = float(payload.get('price'))
            except:
                pass
        
        # SQM
        if payload.get('sqm') is not None:
            try:
                metadata['sqm'] = float(payload.get('sqm'))
            except:
                pass
        
        # Rooms
        rooms = payload.get('number_of_rooms') or payload.get('rooms')
        if rooms is not None:
            try:
                metadata['rooms'] = int(rooms) if isinstance(rooms, (int, float)) else None
            except:
                pass
        
        # Address info
        if payload.get('postal_code'):
            metadata['postal_code'] = str(payload.get('postal_code'))
        if payload.get('city'):
            metadata['city'] = str(payload.get('city'))
        if payload.get('street'):
            metadata['street'] = str(payload.get('street'))
        if payload.get('address_hash'):
            metadata['address_hash'] = str(payload.get('address_hash'))
        
        return metadata
        
    except Exception as e:
        if debug:
            print(f"[DEBUG] Error loading metadata from Qdrant: {e}")
        return {}


def load_metadata_from_json(listing_id, source=None, debug=False):
    """Load metadata from JSON files in scraped_data_json_2 directory (already extracted)
    
    Falls back to Qdrant if JSON not found.
    Uses cache and index for faster lookups.
    """
    # Check cache first
    cache_key = (listing_id, source)
    if cache_key in _metadata_cache:
        return _metadata_cache[cache_key]
    
    # Try to find source if not provided
    if not source:
        # Try both immowelt and kleinanzeigen
        sources = ['immowelt', 'kleinanzeigen']
    else:
        sources = [source]
    
    if debug:
        print(f"[DEBUG] Searching JSON for listing_id={listing_id}, sources={sources}")
        print(f"[DEBUG] Index size: {len(_json_path_index)}")
        # Debug: show some keys that match listing_id
        matching_keys = [k for k in _json_path_index.keys() if k[0] == listing_id]
        if matching_keys:
            print(f"[DEBUG] Found {len(matching_keys)} keys in index for this listing_id")
            for k in matching_keys[:3]:
                print(f"[DEBUG]   Key: {k}, Path: {_json_path_index[k]}, Exists: {os.path.exists(_json_path_index[k])}")
    
    # Use index if available, otherwise fall back to path checking
    json_path = None
    detected_source = None
    is_structured = False
    
    # Try structured format first (preferred)
    for src in sources:
        key = (listing_id, src, 'scraped_data_structured_2')
        if key in _json_path_index:
            json_path = _json_path_index[key]
            # Normalize path and verify it exists
            json_path = os.path.normpath(json_path)
            if os.path.exists(json_path):
                detected_source = src
                is_structured = True
                if debug:
                    print(f"[DEBUG] ✅ Found via index (structured): {json_path}")
                break
            else:
                # Path in index doesn't exist, remove it and continue searching
                if debug:
                    print(f"[DEBUG] Path in index doesn't exist: {json_path}")
                json_path = None
    
    # If not found, try original format
    if not json_path:
        for src in sources:
            key = (listing_id, src, 'scraped_data_json_2')
            if key in _json_path_index:
                json_path = _json_path_index[key]
                # Normalize path and verify it exists
                json_path = os.path.normpath(json_path)
                if os.path.exists(json_path):
                    detected_source = src
                    is_structured = False
                    break
                else:
                    # Path in index doesn't exist, remove it and continue searching
                    if debug:
                        print(f"[DEBUG] Path in index doesn't exist: {json_path}")
                    json_path = None
    
    # Fallback: try direct path checking (slower)
    if not json_path:
        possible_paths = []
        for src in sources:
            # Try scraped_data_structured_2 FIRST (structured format - preferred)
            possible_paths.extend([
                f"real_estate_records/scraped_data_structured_2/{src}/{listing_id}.json",
                f"/workspace/real_estate_records/scraped_data_structured_2/{src}/{listing_id}.json",
                os.path.join("real_estate_records", "scraped_data_structured_2", src, f"{listing_id}.json"),
                os.path.join("/workspace", "real_estate_records", "scraped_data_structured_2", src, f"{listing_id}.json"),
            ])
            # Then try scraped_data_json_2 as fallback (original format)
            possible_paths.extend([
                f"real_estate_records/scraped_data_json_2/{src}/{listing_id}.json",
                f"/workspace/real_estate_records/scraped_data_json_2/{src}/{listing_id}.json",
                os.path.join("real_estate_records", "scraped_data_json_2", src, f"{listing_id}.json"),
                os.path.join("/workspace", "real_estate_records", "scraped_data_json_2", src, f"{listing_id}.json"),
            ])
        
        for path in possible_paths:
            if os.path.exists(path):
                json_path = path
                if '/immowelt/' in path or '\\immowelt\\' in path:
                    detected_source = 'immowelt'
                elif '/kleinanzeigen/' in path or '\\kleinanzeigen\\' in path:
                    detected_source = 'kleinanzeigen'
                is_structured = 'scraped_data_structured' in path
                break
    
    # Normalize path
    if json_path:
        json_path = os.path.normpath(json_path)
        # Also try with absolute path if relative doesn't work
        if not os.path.exists(json_path) and not os.path.isabs(json_path):
            abs_path = os.path.abspath(json_path)
            if os.path.exists(abs_path):
                json_path = abs_path
    
    if json_path and os.path.exists(json_path):
            if debug:
                print(f"[DEBUG] Found JSON file: {json_path}")
            try:
                # detected_source and is_structured already set above
                
                with open(json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Extract metadata using the same structure as listing_core_info_generator.py
                metadata = {}
                
                # Extract source - use detected source from path, or provided source, or fallback
                if detected_source:
                    metadata['source'] = detected_source
                elif source:
                    metadata['source'] = source
                else:
                    # Try to infer from sources list (first one)
                    metadata['source'] = sources[0] if sources else 'unknown'
                
                # Check if this is structured format (scraped_data_structured_2) or original format (scraped_data_json_2)
                is_structured = 'scraped_data_structured' in json_path
                
                if is_structured:
                    # Structured format (scraped_data_structured_2)
                    # Extract price
                    try:
                        # Try pricing_sale first (for sale properties)
                        price_str = data.get('pricing_sale', {}).get('asking_price', {}).get('amount')
                        if not price_str:
                            # Try pricing_rental (for rental properties)
                            price_str = data.get('pricing_rental', {}).get('monthly_rent', {}).get('amount')
                        if price_str:
                            metadata['price'] = float(price_str)
                    except:
                        pass
                    
                    # Extract sqm
                    try:
                        sqm_str = data.get('areas', {}).get('living_area_m2')
                        if not sqm_str:
                            sqm_str = data.get('areas', {}).get('area_floor_m2')
                        if sqm_str:
                            metadata['sqm'] = float(sqm_str)
                    except:
                        pass
                    
                    # Extract rooms
                    try:
                        rooms = data.get('rooms_layout', {}).get('number_of_rooms')
                        if rooms:
                            metadata['rooms'] = int(rooms) if isinstance(rooms, (int, float)) else int(str(rooms)) if str(rooms).isdigit() else None
                    except:
                        pass
                    
                    # Extract floor (étage) - try multiple locations
                    try:
                        floor = None
                        # Try building_structure.floor_number first
                        floor = data.get('building_structure', {}).get('floor_number')
                        # Try building_structure.floor
                        if floor is None:
                            floor = data.get('building_structure', {}).get('floor')
                        # Try top-level floor_number
                        if floor is None:
                            floor = data.get('floor_number')
                        # Try top-level floor
                        if floor is None:
                            floor = data.get('floor')
                        # Try in address_struct or other locations
                        if floor is None:
                            floor = data.get('address_struct', {}).get('floor')
                        if floor is not None:
                            metadata['floor'] = int(floor) if isinstance(floor, (int, float)) else int(str(floor)) if str(floor).isdigit() else None
                    except:
                        pass
                    
                    # Extract number of floors
                    try:
                        num_floors = data.get('building_structure', {}).get('number_of_floors')
                        if num_floors is not None:
                            metadata['number_of_floors'] = int(num_floors) if isinstance(num_floors, (int, float)) else None
                    except:
                        pass
                    
                    # Extract bedrooms
                    try:
                        bedrooms = data.get('rooms_layout', {}).get('number_of_bedrooms')
                        if bedrooms:
                            metadata['bedrooms'] = int(bedrooms) if isinstance(bedrooms, (int, float)) else int(str(bedrooms)) if str(bedrooms).isdigit() else None
                    except:
                        pass
                    
                    # Extract building structure features
                    try:
                        building_struct = data.get('building_structure', {})
                        if building_struct.get('ground_floor_unit') is not None:
                            metadata['ground_floor_unit'] = bool(building_struct.get('ground_floor_unit'))
                        if building_struct.get('top_floor_unit') is not None:
                            metadata['top_floor_unit'] = bool(building_struct.get('top_floor_unit'))
                    except:
                        pass
                    
                    # Extract building features
                    try:
                        building_features = data.get('building_features', {})
                        if building_features.get('has_elevator') is not None:
                            metadata['has_elevator'] = bool(building_features.get('has_elevator'))
                    except:
                        pass
                    
                    # Extract construction history
                    try:
                        construction = data.get('construction_history', {})
                        build_year = construction.get('build_year')
                        if build_year is not None:
                            metadata['build_year'] = int(build_year) if isinstance(build_year, (int, float)) else None
                        if construction.get('renovation_status'):
                            metadata['renovation_status'] = str(construction.get('renovation_status'))
                        if construction.get('building_condition'):
                            metadata['building_condition'] = str(construction.get('building_condition'))
                    except:
                        pass
                    
                    # Extract outdoor features
                    try:
                        outdoor = data.get('outdoor_features', {})
                        if outdoor.get('has_balcony') is not None:
                            metadata['has_balcony'] = bool(outdoor.get('has_balcony'))
                        if outdoor.get('has_terrace') is not None:
                            metadata['has_terrace'] = bool(outdoor.get('has_terrace'))
                        if outdoor.get('has_garden') is not None:
                            metadata['has_garden'] = bool(outdoor.get('has_garden'))
                        elif outdoor.get('communal_garden') is not None:
                            metadata['has_garden'] = bool(outdoor.get('communal_garden'))
                    except:
                        pass
                    
                    # Extract interior features
                    try:
                        interior = data.get('interior_features', {})
                        if interior.get('has_equipped_kitchen') is not None:
                            metadata['has_equipped_kitchen'] = interior.get('has_equipped_kitchen') in ['yes', True]
                        if interior.get('has_fitted_kitchen') is not None:
                            metadata['has_fitted_kitchen'] = bool(interior.get('has_fitted_kitchen'))
                    except:
                        pass
                    
                    # Extract parking
                    try:
                        parking = data.get('parking_transport', {})
                        if parking.get('has_parking') is not None:
                            metadata['has_parking'] = bool(parking.get('has_parking'))
                    except:
                        pass
                    
                    # Extract energy & utilities
                    try:
                        energy = data.get('energy_utilities', {})
                        if energy.get('energy_efficiency_class'):
                            metadata['energy_efficiency_class'] = str(energy.get('energy_efficiency_class'))
                        if energy.get('heating_type'):
                            metadata['heating_type'] = str(energy.get('heating_type'))
                    except:
                        pass
                    
                    # Extract characteristics
                    try:
                        characteristics = data.get('characteristics', {})
                        if characteristics.get('is_luxury') is not None:
                            metadata['is_luxury'] = bool(characteristics.get('is_luxury'))
                    except:
                        pass
                else:
                    # Original format (scraped_data_json_2)
                    # Extract price
                    try:
                        price_str = data.get('pricing_rental', {}).get('monthly_rent', {}).get('amount')
                        if not price_str:
                            price_str = data.get('price')
                        if price_str:
                            metadata['price'] = float(price_str)
                    except:
                        pass
                    
                    # Extract sqm
                    try:
                        sqm_str = data.get('areas', {}).get('area_floor_m2')
                        if not sqm_str:
                            sqm_str = data.get('living_area_m2') or data.get('sqm')
                        if sqm_str:
                            metadata['sqm'] = float(sqm_str)
                    except:
                        pass
                    
                    # Extract rooms
                    try:
                        rooms = data.get('rooms_layout', {}).get('number_of_rooms')
                        if not rooms:
                            rooms = data.get('number_of_rooms') or data.get('rooms')
                        if rooms:
                            metadata['rooms'] = int(rooms) if isinstance(rooms, (int, float)) else None
                    except:
                        pass
                    
                    # Extract floor (étage) - try multiple locations
                    try:
                        floor = None
                        # Try building_structure.floor_number first
                        floor = data.get('building_structure', {}).get('floor_number')
                        # Try building_structure.floor
                        if floor is None:
                            floor = data.get('building_structure', {}).get('floor')
                        # Try top-level floor_number
                        if floor is None:
                            floor = data.get('floor_number')
                        # Try top-level floor
                        if floor is None:
                            floor = data.get('floor')
                        # Try in address_struct or other locations
                        if floor is None:
                            floor = data.get('address_struct', {}).get('floor')
                        if floor is not None:
                            metadata['floor'] = int(floor) if isinstance(floor, (int, float)) else int(str(floor)) if str(floor).isdigit() else None
                    except:
                        pass
                    
                    # Extract number of floors
                    try:
                        num_floors = data.get('building_structure', {}).get('number_of_floors')
                        if num_floors is not None:
                            metadata['number_of_floors'] = int(num_floors) if isinstance(num_floors, (int, float)) else None
                    except:
                        pass
                    
                    # Extract bedrooms
                    try:
                        bedrooms = data.get('rooms_layout', {}).get('number_of_bedrooms')
                        if not bedrooms:
                            bedrooms = data.get('number_of_bedrooms')
                        if bedrooms:
                            metadata['bedrooms'] = int(bedrooms) if isinstance(bedrooms, (int, float)) else None
                    except:
                        pass
                    
                    # Extract building structure features
                    try:
                        building_struct = data.get('building_structure', {})
                        if building_struct.get('ground_floor_unit') is not None:
                            metadata['ground_floor_unit'] = bool(building_struct.get('ground_floor_unit'))
                        if building_struct.get('top_floor_unit') is not None:
                            metadata['top_floor_unit'] = bool(building_struct.get('top_floor_unit'))
                    except:
                        pass
                    
                    # Extract building features
                    try:
                        building_features = data.get('building_features', {})
                        if building_features.get('has_elevator') is not None:
                            metadata['has_elevator'] = bool(building_features.get('has_elevator'))
                    except:
                        pass
                    
                    # Extract construction history
                    try:
                        construction = data.get('construction_history', {})
                        build_year = construction.get('build_year')
                        if build_year is not None:
                            metadata['build_year'] = int(build_year) if isinstance(build_year, (int, float)) else None
                        if construction.get('renovation_status'):
                            metadata['renovation_status'] = str(construction.get('renovation_status'))
                        if construction.get('building_condition'):
                            metadata['building_condition'] = str(construction.get('building_condition'))
                    except:
                        pass
                    
                    # Extract outdoor features
                    try:
                        outdoor = data.get('outdoor_features', {})
                        if outdoor.get('has_balcony') is not None:
                            metadata['has_balcony'] = bool(outdoor.get('has_balcony'))
                        if outdoor.get('has_terrace') is not None:
                            metadata['has_terrace'] = bool(outdoor.get('has_terrace'))
                        if outdoor.get('has_garden') is not None:
                            metadata['has_garden'] = bool(outdoor.get('has_garden'))
                        elif outdoor.get('communal_garden') is not None:
                            metadata['has_garden'] = bool(outdoor.get('communal_garden'))
                    except:
                        pass
                    
                    # Extract interior features
                    try:
                        interior = data.get('interior_features', {})
                        if interior.get('has_equipped_kitchen') is not None:
                            metadata['has_equipped_kitchen'] = interior.get('has_equipped_kitchen') in ['yes', True]
                        if interior.get('has_fitted_kitchen') is not None:
                            metadata['has_fitted_kitchen'] = bool(interior.get('has_fitted_kitchen'))
                    except:
                        pass
                    
                    # Extract parking
                    try:
                        parking = data.get('parking_transport', {})
                        if parking.get('has_parking') is not None:
                            metadata['has_parking'] = bool(parking.get('has_parking'))
                    except:
                        pass
                    
                    # Extract energy & utilities
                    try:
                        energy = data.get('energy_utilities', {})
                        if energy.get('energy_efficiency_class'):
                            metadata['energy_efficiency_class'] = str(energy.get('energy_efficiency_class'))
                        if energy.get('heating_type'):
                            metadata['heating_type'] = str(energy.get('heating_type'))
                    except:
                        pass
                    
                    # Extract characteristics
                    try:
                        characteristics = data.get('characteristics', {})
                        if characteristics.get('is_luxury') is not None:
                            metadata['is_luxury'] = bool(characteristics.get('is_luxury'))
                    except:
                        pass
                
                # Extract address info (same for both formats)
                address_struct = data.get('address_struct', {})
                if address_struct:
                    metadata['postal_code'] = address_struct.get('postal_code')
                    metadata['city'] = address_struct.get('city')
                    metadata['street'] = address_struct.get('street')
                    
                    # Generate address_hash if not present
                    if not metadata.get('address_hash'):
                        address_str = f"{metadata.get('street', '')}, {metadata.get('postal_code', '')} {metadata.get('city', '')}"
                        if address_str.strip():
                            metadata['address_hash'] = hashlib.sha256(address_str.encode('utf-8')).hexdigest()
                
                # Extract URL (same for both formats)
                metadata['url'] = data.get('card_url') or data.get('url')
                
                if debug:
                    format_type = "structured" if is_structured else "original"
                    print(f"[DEBUG] Loaded from {format_type} format: {json_path}")
                
                # Cache the result
                _metadata_cache[cache_key] = metadata
                return metadata
            except Exception as e:
                if debug:
                    print(f"[DEBUG] Error reading JSON file {json_path}: {e}")
                # If reading failed, fall through to Qdrant fallback
                pass
    
    if debug:
        print(f"[DEBUG] No JSON file found for listing_id={listing_id} in any location")
    
    # Fallback: Try to get metadata from Qdrant (always try, not just when debug=True)
    if debug:
        print(f"[DEBUG] Trying Qdrant as fallback for metadata...")
    qdrant_metadata = load_metadata_from_qdrant(listing_id, debug=debug)
    if qdrant_metadata:
        if debug:
            print(f"[DEBUG] ✅ Found metadata in Qdrant: price={qdrant_metadata.get('price')}, sqm={qdrant_metadata.get('sqm')}, rooms={qdrant_metadata.get('rooms')}, source={qdrant_metadata.get('source')}")
        # Cache the result
        _metadata_cache[cache_key] = qdrant_metadata
        return qdrant_metadata
    else:
        if debug:
            print(f"[DEBUG] ❌ No metadata found in Qdrant either")
    
    # Cache empty result to avoid repeated lookups
    _metadata_cache[cache_key] = {}
    return {}


def load_metadata_from_parquet(listing_id, parquet_path="listings_core_metadata.parquet"):
    """Fallback: Load metadata from parquet file if Qdrant doesn't have it"""
    try:
        if not os.path.exists(parquet_path):
            return {}
        
        df = pd.read_parquet(parquet_path)
        if 'listing_id' in df.columns or 'unique_ident' in df.columns:
            # Try listing_id first, then unique_ident
            id_col = 'listing_id' if 'listing_id' in df.columns else 'unique_ident'
            row = df[df[id_col] == listing_id]
            
            if not row.empty:
                row = row.iloc[0]
                return {
                    'price': row.get('price'),
                    'sqm': row.get('sqm') or row.get('living_area_m2'),
                    'rooms': row.get('number_of_rooms') or row.get('rooms'),
                    'postal_code': row.get('postal_code'),
                    'city': row.get('city'),
                    'street': row.get('street'),
                    'address_hash': row.get('address_hash'),
                }
    except Exception as e:
        pass  # Silent fail for fallback
    return {}


def check_images_available(listing_id, s3_client, source=None):
    """Check if a listing has images available in S3
    
    Returns:
        tuple: (has_images: bool, image_count: int, images: list)
    """
    images = get_listing_images(listing_id, s3_client, source=source)
    return len(images) > 0, len(images), images


def load_validation_csv(csv_path="validation_table_different_sources.csv", 
                        filter_by_is_duplicate=None, 
                        check_images=True,
                        enforce_transitivity=True,
                        require_metadata=False):
    """Load validation CSV and convert to Pydantic models
    
    Args:
        csv_path: Path to CSV file
        filter_by_is_duplicate: Filter pairs by is_duplicate value
            - None: Load all pairs
            - 1: Load only duplicates (is_duplicate=1)
            - 0: Load only non-duplicates (is_duplicate=0)
        check_images: If True, verify that each listing has images in S3
        enforce_transitivity: If True, filter out pairs that violate transitivity
        require_metadata: If True, skip pairs where both listings lack metadata (price/sqm/rooms)
            - False (default): Keep pairs even without metadata (OpenAI can use images only)
            - True: Exclude pairs without metadata
    
    Works with any CSV that has at minimum:
    - listing_id_a
    - listing_id_b
    
    Optional columns:
    - is_duplicate (for ground truth labels)
    - is_same_building_but_no_duplicate (for ground truth labels)
    - url_a, url_b (for reference)
    """
    if not os.path.exists(csv_path):
        print(f"❌ File {csv_path} not found!")
        print(f"   Please provide a CSV file with at least 'listing_id_a' and 'listing_id_b' columns")
        return None, None
    
    # Detect delimiter by reading first line
    delimiter = ','
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        first_line = f.readline()
        # Count occurrences of each delimiter
        semicolon_count = first_line.count(';')
        comma_count = first_line.count(',')
        # Use the delimiter that appears more often
        if semicolon_count > comma_count:
            delimiter = ';'
            print(f"[INFO] Using semicolon (;) delimiter (detected {semicolon_count} occurrences)")
        else:
            delimiter = ','
            print(f"[INFO] Using comma (,) delimiter (detected {comma_count} occurrences)")
    
    # Read CSV with detected delimiter
    try:
        df = pd.read_csv(csv_path, delimiter=delimiter, encoding='utf-8-sig')
    except Exception as e:
        print(f"❌ Error reading CSV: {e}")
        return None, None
    
    print(f"[OK] Loaded {len(df)} pairs from {csv_path}")
    
    # Remove Unnamed columns (often caused by extra delimiters or encoding issues)
    unnamed_cols = [col for col in df.columns if 'Unnamed' in str(col)]
    if unnamed_cols:
        print(f"[INFO] Removing {len(unnamed_cols)} 'Unnamed' columns: {unnamed_cols}")
        df = df.drop(columns=unnamed_cols)
    
    # Check required columns
    required_columns = ['listing_id_a', 'listing_id_b']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    # Try to find columns with similar names
    if missing_columns:
        print(f"[WARNING] Missing required columns: {missing_columns}")
        print(f"   Available columns: {list(df.columns)}")
        
        # Try to find similar column names
        all_cols_lower = [str(c).lower().strip() for c in df.columns]
        
        # Look for listing_id_a
        if 'listing_id_a' in missing_columns:
            possible_a = [c for c in df.columns if 'listing' in str(c).lower() and ('a' in str(c).lower() or str(c).lower().endswith('_a'))]
            if not possible_a:
                # Maybe first column is listing_id_a
                if len(df.columns) > 0 and 'listing' in str(df.columns[0]).lower():
                    possible_a = [df.columns[0]]
            
            if possible_a:
                print(f"[INFO] Found possible column for listing_id_a: {possible_a[0]}")
                df = df.rename(columns={possible_a[0]: 'listing_id_a'})
                missing_columns.remove('listing_id_a')
        
        # Look for listing_id_b
        if 'listing_id_b' in missing_columns:
            possible_b = [c for c in df.columns if 'listing' in str(c).lower() and ('b' in str(c).lower() or str(c).lower().endswith('_b'))]
            if not possible_b and len(df.columns) > 1:
                # Maybe second column is listing_id_b
                if 'listing' in str(df.columns[1]).lower():
                    possible_b = [df.columns[1]]
            
            if possible_b:
                print(f"[INFO] Found possible column for listing_id_b: {possible_b[0]}")
                df = df.rename(columns={possible_b[0]: 'listing_id_b'})
                missing_columns.remove('listing_id_b')
        
        # Check again after renaming
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            print(f"❌ Still missing required columns: {missing_columns}")
            print(f"   Available columns after cleanup: {list(df.columns)}")
            print(f"\n💡 Suggestion: Run 'python diagnose_csv.py {csv_path}' to diagnose the CSV")
            return None, None
    
    print(f"[OK] Found required columns: {required_columns}")
    optional_columns = ['is_duplicate', 'is_same_building_but_no_duplicate', 'url_a', 'url_b']
    found_optional = [col for col in optional_columns if col in df.columns]
    if found_optional:
        print(f"[INFO] Found optional columns: {found_optional}")
    
    # Filter by is_duplicate if requested
    if filter_by_is_duplicate is not None:
        if 'is_duplicate' not in df.columns:
            print(f"⚠️  WARNING: 'is_duplicate' column not found, cannot filter")
        else:
            # Convert to int for comparison
            df['is_duplicate_int'] = df['is_duplicate'].astype(str).str.strip().apply(
                lambda x: int(x) if x.isdigit() else None
            )
            before_count = len(df)
            df = df[df['is_duplicate_int'] == filter_by_is_duplicate].copy()
            after_count = len(df)
            print(f"[INFO] Filtered by is_duplicate={filter_by_is_duplicate}: {before_count} -> {after_count} pairs")
    
    # Auto-filter unlabeled pairs (is_duplicate = ?) if there are many
    if 'is_duplicate' in df.columns:
        df['is_duplicate_int'] = df['is_duplicate'].astype(str).str.strip().apply(
            lambda x: int(x) if x.isdigit() else None
        )
        unlabeled_count = len(df[df['is_duplicate_int'].isna()])
        total_count = len(df)
        
        if unlabeled_count > 0:
            unlabeled_ratio = unlabeled_count / total_count
            print(f"\n⚠️  {unlabeled_count}/{total_count} paires non étiquetées (is_duplicate = ?)")
            
            # Si plus de 20% sont non étiquetées, proposer de les filtrer
            if unlabeled_ratio > 0.2:
                print(f"   Ratio: {unlabeled_ratio:.1%} (plus de 20%)")
                print(f"   💡 Pour filtrer automatiquement, utilisez: python filter_labeled_pairs.py {csv_path}")
                print(f"   Ou modifiez le CSV pour remplir is_duplicate pour toutes les paires")
            else:
                print(f"   Ratio: {unlabeled_ratio:.1%} (acceptable)")
            
            # Filtrer automatiquement les non étiquetées si demandé (par défaut: oui)
            # On peut ajouter un paramètre pour contrôler ça
            auto_filter_unlabeled = True  # Par défaut, on filtre
            
            if auto_filter_unlabeled:
                before_filter = len(df)
                df = df[df['is_duplicate_int'].notna()].copy()
                after_filter = len(df)
                print(f"\n[INFO] Filtrage automatique: {before_filter} -> {after_filter} paires (supprimé {before_filter - after_filter} non étiquetées)")
        
        # Nettoyer la colonne temporaire
        if 'is_duplicate_int' in df.columns:
            df = df.drop(columns=['is_duplicate_int'])
    
    # Count pairs by is_duplicate before processing
    print(f"\n📊 PAIRS COUNT BEFORE PROCESSING:")
    print(f"="*70)
    if 'is_duplicate' in df.columns:
        df['is_duplicate_int'] = df['is_duplicate'].astype(str).str.strip().apply(
            lambda x: int(x) if x.isdigit() else None
        )
        duplicate_1 = len(df[df['is_duplicate_int'] == 1])
        duplicate_0 = len(df[df['is_duplicate_int'] == 0])
        duplicate_none = len(df[df['is_duplicate_int'].isna()])
        print(f"  is_duplicate = 1 (duplicates): {duplicate_1}")
        print(f"  is_duplicate = 0 (non-duplicates): {duplicate_0}")
        print(f"  is_duplicate = ? (unlabeled): {duplicate_none}")
        print(f"  Total: {len(df)}")
    else:
        print(f"  Total: {len(df)} (no is_duplicate column)")
    print(f"="*70 + "\n")
    
    s3_client = boto3.client(
        's3',
        endpoint_url=ENDPOINT_URL,
        aws_access_key_id=ACCESS_KEY_ID,
        aws_secret_access_key=SECRET_ACCESS_KEY
    )
    
    # Build JSON path index for faster lookups
    build_json_path_index()
    
    # Reset index after filtering to ensure sequential indices
    df = df.reset_index(drop=True)
    
    pairs = []
    metadata_missing_count = 0
    pairs_without_images = []
    pairs_skipped_images = 0
    pairs_skipped_metadata = 0
    pairs_skipped_transitivity = 0
    
    # Build transitivity graph if needed (only for duplicates)
    duplicate_groups = []
    duplicate_pairs = set()
    if enforce_transitivity:
        # First, build graph from duplicates in CSV
        print(f"[INFO] Building transitivity graph from CSV duplicates...")
        temp_duplicate_pairs = []
        for temp_idx, temp_row in df.iterrows():
            is_dup = None
            if 'is_duplicate' in temp_row and pd.notna(temp_row['is_duplicate']):
                try:
                    is_dup = int(str(temp_row['is_duplicate']).strip())
                except:
                    pass
            
            if is_dup == 1:
                listing_a_id = str(temp_row['listing_id_a']).strip()
                listing_b_id = str(temp_row['listing_id_b']).strip()
                # Create temporary pair for graph building
                temp_listing_a = Listing(listing_id=listing_a_id, source="temp", images=[])
                temp_listing_b = Listing(listing_id=listing_b_id, source="temp", images=[])
                temp_pair = ListingPair(
                    listing_a=temp_listing_a,
                    listing_b=temp_listing_b,
                    is_duplicate=1
                )
                temp_duplicate_pairs.append(temp_pair)
        
        if temp_duplicate_pairs:
            duplicate_groups, duplicate_pairs = build_transitivity_graph(temp_duplicate_pairs)
            print(f"[INFO] Found {len(duplicate_groups)} duplicate groups")
            print(f"[INFO] Total duplicate pairs (including transitive): {len(duplicate_pairs)}")
        else:
            print(f"[INFO] No duplicate pairs found in CSV for transitivity graph")
    
    # Process pairs in parallel for better performance
    def process_single_pair(args):
        """Process a single pair - designed for parallel execution"""
        idx, row, duplicate_pairs, enforce_transitivity, check_images, require_metadata = args
        
        listing_a_id = str(row['listing_id_a']).strip()
        listing_b_id = str(row['listing_id_b']).strip()
        
        try:
            # Get metadata
            meta_a = load_metadata_from_json(listing_a_id, source=None, debug=(idx < 3))
            meta_b = load_metadata_from_json(listing_b_id, source=None, debug=(idx < 3))
            
            # Debug output for first 3 pairs
            if idx < 3:
                if meta_a:
                    source_info = f"source={meta_a.get('source')}"
                    if meta_a.get('price') or meta_a.get('sqm') or meta_a.get('rooms'):
                        print(f"[DEBUG] Found metadata for A: price={meta_a.get('price')}, sqm={meta_a.get('sqm')}, rooms={meta_a.get('rooms')}, {source_info}")
                    else:
                        print(f"[DEBUG] Found metadata for A (minimal): {source_info}")
                else:
                    print(f"[DEBUG] No metadata found for listing A: {listing_a_id}")
                if meta_b:
                    source_info = f"source={meta_b.get('source')}"
                    if meta_b.get('price') or meta_b.get('sqm') or meta_b.get('rooms'):
                        print(f"[DEBUG] Found metadata for B: price={meta_b.get('price')}, sqm={meta_b.get('sqm')}, rooms={meta_b.get('rooms')}, {source_info}")
                    else:
                        print(f"[DEBUG] Found metadata for B (minimal): {source_info}")
                else:
                    print(f"[DEBUG] No metadata found for listing B: {listing_b_id}")
            
            # Ensure source is set
            if not meta_a.get('source'):
                meta_a['source'] = 'unknown'
            if not meta_b.get('source'):
                meta_b['source'] = 'unknown'
            
            # Check if metadata is available for both listings
            has_meta_a = any([meta_a.get('price'), meta_a.get('sqm'), meta_a.get('rooms')])
            has_meta_b = any([meta_b.get('price'), meta_b.get('sqm'), meta_b.get('rooms')])
            
            # Skip if require_metadata and missing
            if require_metadata and (not has_meta_a or not has_meta_b):
                return {'skipped': True, 'reason': 'missing_metadata', 'idx': idx, 'has_meta_a': has_meta_a, 'has_meta_b': has_meta_b}
            
            # Extract validation columns
            is_duplicate = None
            is_same_building_but_no_duplicate = None
            
            if 'is_duplicate' in row and pd.notna(row['is_duplicate']):
                try:
                    is_duplicate = int(str(row['is_duplicate']).strip())
                except:
                    pass
            
            if 'is_same_building_but_no_duplicate' in row and pd.notna(row['is_same_building_but_no_duplicate']):
                try:
                    is_same_building_but_no_duplicate = int(str(row['is_same_building_but_no_duplicate']).strip())
                except:
                    pass
            
            # Check transitivity
            if enforce_transitivity and is_duplicate == 0:
                pair_key = tuple(sorted([listing_a_id, listing_b_id]))
                if pair_key in duplicate_pairs:
                    return {'skipped': True, 'reason': 'transitivity', 'idx': idx}
            
            # Get images
            source_a = meta_a.get('source') if meta_a.get('source') != 'unknown' else None
            source_b = meta_b.get('source') if meta_b.get('source') != 'unknown' else None
            
            has_images_a, count_a, images_a = check_images_available(listing_a_id, s3_client, source=source_a)
            has_images_b, count_b, images_b = check_images_available(listing_b_id, s3_client, source=source_b)
            
            if idx < 3:
                print(f"[DEBUG] Listing A images: {count_a} (has_images: {has_images_a}, source: {source_a})")
                print(f"[DEBUG] Listing B images: {count_b} (has_images: {has_images_b}, source: {source_b})")
            
            # Skip if no images
            if check_images and (not has_images_a or not has_images_b):
                return {'skipped': True, 'reason': 'missing_images', 'idx': idx, 'count_a': count_a, 'count_b': count_b}
            
            # Create Listing objects
            listing_a = Listing(
                listing_id=listing_a_id,
                source=meta_a.get('source', 'unknown'),
                images=images_a,
                price=meta_a.get('price'),
                sqm=meta_a.get('sqm'),
                rooms=meta_a.get('rooms'),
                bedrooms=meta_a.get('bedrooms'),
                floor=meta_a.get('floor'),
                number_of_floors=meta_a.get('number_of_floors'),
                postal_code=meta_a.get('postal_code'),
                city=meta_a.get('city'),
                street=meta_a.get('street'),
                address_hash=meta_a.get('address_hash'),
                url=meta_a.get('url'),
                ground_floor_unit=meta_a.get('ground_floor_unit'),
                top_floor_unit=meta_a.get('top_floor_unit'),
                has_elevator=meta_a.get('has_elevator'),
                build_year=meta_a.get('build_year'),
                renovation_status=meta_a.get('renovation_status'),
                building_condition=meta_a.get('building_condition'),
                has_balcony=meta_a.get('has_balcony'),
                has_terrace=meta_a.get('has_terrace'),
                has_garden=meta_a.get('has_garden'),
                has_parking=meta_a.get('has_parking'),
                has_equipped_kitchen=meta_a.get('has_equipped_kitchen'),
                has_fitted_kitchen=meta_a.get('has_fitted_kitchen'),
                energy_efficiency_class=meta_a.get('energy_efficiency_class'),
                heating_type=meta_a.get('heating_type'),
                is_luxury=meta_a.get('is_luxury')
            )
            
            listing_b = Listing(
                listing_id=listing_b_id,
                source=meta_b.get('source', 'unknown'),
                images=images_b,
                price=meta_b.get('price'),
                sqm=meta_b.get('sqm'),
                rooms=meta_b.get('rooms'),
                bedrooms=meta_b.get('bedrooms'),
                floor=meta_b.get('floor'),
                number_of_floors=meta_b.get('number_of_floors'),
                postal_code=meta_b.get('postal_code'),
                city=meta_b.get('city'),
                street=meta_b.get('street'),
                address_hash=meta_b.get('address_hash'),
                url=meta_b.get('url'),
                ground_floor_unit=meta_b.get('ground_floor_unit'),
                top_floor_unit=meta_b.get('top_floor_unit'),
                has_elevator=meta_b.get('has_elevator'),
                build_year=meta_b.get('build_year'),
                renovation_status=meta_b.get('renovation_status'),
                building_condition=meta_b.get('building_condition'),
                has_balcony=meta_b.get('has_balcony'),
                has_terrace=meta_b.get('has_terrace'),
                has_garden=meta_b.get('has_garden'),
                has_parking=meta_b.get('has_parking'),
                has_equipped_kitchen=meta_b.get('has_equipped_kitchen'),
                has_fitted_kitchen=meta_b.get('has_fitted_kitchen'),
                energy_efficiency_class=meta_b.get('energy_efficiency_class'),
                heating_type=meta_b.get('heating_type'),
                is_luxury=meta_b.get('is_luxury')
            )
            
            # Derive label
            label = None
            label_numeric = None
            
            if is_duplicate is not None:
                if is_duplicate == 1:
                    label = ClassificationLabel.DUPLICATE
                    label_numeric = 0
                elif is_duplicate == 0:
                    if is_same_building_but_no_duplicate == 1:
                        label = ClassificationLabel.SAME_HOUSE
                        label_numeric = 1
                    else:
                        label = ClassificationLabel.NONE
                        label_numeric = 2
            
            # Create pair
            pair = ListingPair(
                listing_a=listing_a,
                listing_b=listing_b,
                is_duplicate=is_duplicate,
                is_same_building_but_no_duplicate=is_same_building_but_no_duplicate,
                label=label,
                label_numeric=label_numeric
            )
            
            return {
                'success': True,
                'pair': pair,
                'idx': idx,
                'has_meta_a': has_meta_a,
                'has_meta_b': has_meta_b,
                'count_a': count_a,
                'count_b': count_b
            }
            
        except Exception as e:
            return {'error': str(e), 'idx': idx, 'listing_a_id': listing_a_id, 'listing_b_id': listing_b_id}
    
    # Prepare arguments for parallel processing
    print(f"[INFO] Processing {len(df)} pairs in parallel (max_workers=5)...")
    args_list = [
        (idx, row, duplicate_pairs, enforce_transitivity, check_images, require_metadata)
        for idx, row in df.iterrows()
    ]
    
    # Process in parallel (reduced workers to avoid S3 rate limits)
    processed_count = 0
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(process_single_pair, args): args[0] for args in args_list}
        
        for future in as_completed(futures):
            try:
                # Add timeout to prevent hanging
                result = future.result(timeout=300)  # 5 minutes timeout per pair
            except Exception as e:
                idx = futures.get(future, 'unknown')
                print(f"[ERROR] Pair {idx+1 if isinstance(idx, int) else idx}: Timeout or error: {e}")
                continue
            processed_count += 1
            
            if 'error' in result:
                print(f"[ERROR] Pair {result['idx']+1}: {result['error']}")
                continue
            
            if result.get('skipped'):
                reason = result['reason']
                if reason == 'missing_metadata':
                    pairs_skipped_metadata += 1
                    if pairs_skipped_metadata <= 5:
                        print(f"[SKIP] Pair {result['idx']+1}: Missing metadata - A: {result.get('has_meta_a', False)}, B: {result.get('has_meta_b', False)}")
                elif reason == 'transitivity':
                    pairs_skipped_transitivity += 1
                    if pairs_skipped_transitivity <= 5:
                        print(f"[SKIP] Pair {result['idx']+1}: Violates transitivity")
                elif reason == 'missing_images':
                    pairs_skipped_images += 1
                    if pairs_skipped_images <= 5:
                        print(f"[SKIP] Pair {result['idx']+1}: Missing images - A: {result.get('count_a', 0)}, B: {result.get('count_b', 0)}")
                continue
            
            if result.get('success'):
                pairs.append(result['pair'])
                if not result.get('has_meta_a'):
                    metadata_missing_count += 1
                if not result.get('has_meta_b'):
                    metadata_missing_count += 1
            
            if processed_count % 10 == 0:
                print(f"  Processed {processed_count}/{len(df)} pairs...")
    
    # Report statistics
    total_listings = len(pairs) * 2
    print(f"\n📊 PROCESSING STATISTICS:")
    print(f"="*70)
    print(f"  Pairs loaded: {len(pairs)}")
    print(f"  Pairs skipped (no images): {pairs_skipped_images}")
    if require_metadata and pairs_skipped_metadata > 0:
        print(f"  Pairs skipped (no metadata): {pairs_skipped_metadata}")
    print(f"  Pairs skipped (transitivity): {pairs_skipped_transitivity}")
    
    # Count metadata sources (approximate - based on whether listings have price/sqm/rooms)
    listings_with_metadata = 0
    for pair in pairs:
        if pair.listing_a.price or pair.listing_a.sqm or pair.listing_a.rooms:
            listings_with_metadata += 1
        if pair.listing_b.price or pair.listing_b.sqm or pair.listing_b.rooms:
            listings_with_metadata += 1
    
    print(f"\n  Metadata:")
    print(f"    Listings with metadata (price/sqm/rooms): {listings_with_metadata}/{total_listings}")
    print(f"    Listings missing metadata: {total_listings - listings_with_metadata}/{total_listings}")
    
    if metadata_missing_count > 0:
        print(f"\n  ⚠️  Note: {metadata_missing_count} listings missing metadata (price/sqm/rooms)")
        print(f"     (This is OK - OpenAI can still classify using images only)")
        print(f"     Metadata sources: JSON files (primary) → Qdrant (fallback)")
    else:
        print(f"\n  ✅ All {total_listings} listings have metadata")
    
    # Count by label
    duplicate_count = sum(1 for p in pairs if p.is_duplicate == 1)
    non_duplicate_count = sum(1 for p in pairs if p.is_duplicate == 0)
    unlabeled_count = len(pairs) - duplicate_count - non_duplicate_count
    
    # Count same_building_but_no_duplicate
    same_building_count = sum(1 for p in pairs if p.is_same_building_but_no_duplicate == 1)
    
    print(f"\n  By is_duplicate:")
    print(f"    is_duplicate = 1: {duplicate_count}")
    print(f"    is_duplicate = 0: {non_duplicate_count}")
    print(f"    is_duplicate = ?: {unlabeled_count}")
    print(f"\n  By is_same_building_but_no_duplicate:")
    print(f"    is_same_building_but_no_duplicate = 1: {same_building_count}")
    print(f"="*70 + "\n")
    
    if pairs_without_images and len(pairs_without_images) > 5:
        print(f"[INFO] {len(pairs_without_images)} pairs skipped due to missing images")
        print(f"       (First 5 shown above)")
    
    return pairs, duplicate_groups


def build_transitivity_graph(positive_pairs):
    """Build a graph of duplicate relationships to enforce transitivity
    
    Rules:
    - If A=B (duplicates) and B=C (duplicates), then A=C (duplicates)
    - If A=B (duplicates) and B≠C (not duplicates), then A≠C (not duplicates)
    
    Returns:
        duplicate_groups: Set of sets, each set contains all listings that are duplicates of each other
        duplicate_pairs: Set of all duplicate pairs (as sorted tuples)
    """
    from collections import defaultdict
    
    # Build graph: listing_id -> set of duplicate listing_ids
    duplicate_graph = defaultdict(set)
    
    # First pass: add direct duplicate pairs
    for pair in positive_pairs:
        # Only consider pairs that are confirmed duplicates
        if pair.is_duplicate == 1 or (pair.label == ClassificationLabel.DUPLICATE):
            listing_a = pair.listing_a.listing_id
            listing_b = pair.listing_b.listing_id
            
            # Add bidirectional edges
            duplicate_graph[listing_a].add(listing_b)
            duplicate_graph[listing_b].add(listing_a)
    
    # Second pass: compute transitive closure (if A=B and B=C, then A=C)
    # Use union-find or DFS to find connected components
    visited = set()
    duplicate_groups = []
    
    def dfs(node, current_group):
        """DFS to find all connected duplicates"""
        if node in visited:
            return
        visited.add(node)
        current_group.add(node)
        for neighbor in duplicate_graph[node]:
            if neighbor not in visited:
                dfs(neighbor, current_group)
    
    # Find all connected components (groups of duplicates)
    for listing_id in duplicate_graph:
        if listing_id not in visited:
            group = set()
            dfs(listing_id, group)
            if len(group) > 1:  # Only groups with at least 2 listings
                duplicate_groups.append(group)
    
    # Create set of all duplicate pairs (including transitive ones)
    duplicate_pairs = set()
    for group in duplicate_groups:
        group_list = list(group)
        # Add all pairs within the group
        for i in range(len(group_list)):
            for j in range(i + 1, len(group_list)):
                pair_key = tuple(sorted([group_list[i], group_list[j]]))
                duplicate_pairs.add(pair_key)
    
    return duplicate_groups, duplicate_pairs


def is_valid_negative_pair(listing_a_id, listing_b_id, duplicate_groups, duplicate_pairs):
    """Check if a pair is a valid negative pair (respects transitivity)
    
    A pair (A, B) is valid as negative if:
    1. It's not in duplicate_pairs (not duplicates)
    2. It respects transitivity: if A=C (duplicates) and C≠B, then A≠B is valid
    
    Returns:
        bool: True if the pair is a valid negative pair
    """
    # Check if this pair is already known as duplicates
    pair_key = tuple(sorted([listing_a_id, listing_b_id]))
    if pair_key in duplicate_pairs:
        return False  # This pair is duplicates, cannot be negative
    
    # Check transitivity: if A is in a duplicate group and B is not in that group,
    # then A≠B is valid (respects transitivity)
    # If A and B are in different duplicate groups, then A≠B is valid
    # If A and B are both not in any duplicate group, then A≠B is valid
    
    # Find which groups A and B belong to
    group_a = None
    group_b = None
    
    for group in duplicate_groups:
        if listing_a_id in group:
            group_a = group
        if listing_b_id in group:
            group_b = group
    
    # If both are in the same duplicate group, they should be duplicates (invalid negative)
    if group_a is not None and group_b is not None and group_a == group_b:
        return False  # They are in the same duplicate group, should be duplicates
    
    # Otherwise, it's a valid negative pair
    return True


def generate_negative_pairs(positive_pairs, num_negative=20, s3_client=None, 
                            negative_type="none", same_building_ratio=0.0, 
                            enforce_transitivity=True):
    """Generate negative pairs (non-duplicates) by randomly pairing listings from different pairs
    
    Args:
        positive_pairs: List of positive pairs (duplicates) to avoid
        num_negative: Number of negative pairs to generate
        s3_client: S3 client for downloading images
        negative_type: Type of negative pairs to generate
            - "none": Completely different properties (default)
            - "same_building": Same building but different apartments
            - "mixed": Mix of both types (controlled by same_building_ratio)
        same_building_ratio: Ratio of same_building pairs when negative_type="mixed" (0.0 to 1.0)
        enforce_transitivity: If True, ensures transitivity rules are respected
            - If A=B (duplicates) and B≠C, then A≠C is valid
            - If A=B (duplicates) and B=C (duplicates), then A=C (duplicates)
    
    Returns:
        List of ListingPair objects with is_duplicate=0
    """
    if not s3_client:
        s3_client = boto3.client(
            's3',
            endpoint_url=ENDPOINT_URL,
            aws_access_key_id=ACCESS_KEY_ID,
            aws_secret_access_key=SECRET_ACCESS_KEY
        )
    
    # Collect all unique listing IDs from positive pairs
    all_listing_ids = set()
    # Also collect address hashes to detect same building
    listing_to_address = {}  # listing_id -> address_hash
    
    for pair in positive_pairs:
        all_listing_ids.add(pair.listing_a.listing_id)
        all_listing_ids.add(pair.listing_b.listing_id)
        
        # Store address hashes if available
        if pair.listing_a.address_hash:
            listing_to_address[pair.listing_a.listing_id] = pair.listing_a.address_hash
        if pair.listing_b.address_hash:
            listing_to_address[pair.listing_b.listing_id] = pair.listing_b.address_hash
    
    all_listing_ids = list(all_listing_ids)
    print(f"[INFO] Generating {num_negative} negative pairs from {len(all_listing_ids)} unique listings...")
    print(f"[INFO] Negative type: {negative_type}")
    if negative_type == "mixed":
        print(f"[INFO] Same building ratio: {same_building_ratio:.1%}")
    
    # Build transitivity graph if needed
    duplicate_groups = []
    duplicate_pairs = set()
    if enforce_transitivity:
        print(f"[INFO] Building transitivity graph to enforce consistency...")
        duplicate_groups, duplicate_pairs = build_transitivity_graph(positive_pairs)
        print(f"[INFO] Found {len(duplicate_groups)} duplicate groups")
        print(f"[INFO] Total duplicate pairs (including transitive): {len(duplicate_pairs)}")
        
        # Show some example groups
        if duplicate_groups:
            print(f"[INFO] Example duplicate groups:")
            for i, group in enumerate(duplicate_groups[:3]):  # Show first 3
                print(f"  Group {i+1}: {len(group)} listings (e.g., {list(group)[:2]})")
    
    # Create set of existing pairs for fast lookup (from CSV)
    existing_pairs = set()
    for pair in positive_pairs:
        pair_key = tuple(sorted([pair.listing_a.listing_id, pair.listing_b.listing_id]))
        existing_pairs.add(pair_key)
    
    # Merge with transitive duplicate pairs
    all_duplicate_pairs = existing_pairs | duplicate_pairs
    
    negative_pairs = []
    attempts = 0
    max_attempts = num_negative * 20  # Increased to allow for filtering
    
    same_building_count = 0
    different_building_count = 0
    
    while len(negative_pairs) < num_negative and attempts < max_attempts:
        attempts += 1
        
        # Determine if we want same_building or different building
        want_same_building = False
        if negative_type == "same_building":
            want_same_building = True
        elif negative_type == "mixed":
            # Use ratio to decide
            current_ratio = same_building_count / max(len(negative_pairs), 1)
            if len(negative_pairs) == 0 or current_ratio < same_building_ratio:
                want_same_building = True
        
        # Randomly select two different listings
        listing_a_id, listing_b_id = random.sample(all_listing_ids, 2)
        
        # Check if this pair already exists in positive pairs or transitive duplicates
        pair_key = tuple(sorted([listing_a_id, listing_b_id]))
        if pair_key in all_duplicate_pairs:
            continue
        
        # Check transitivity if enabled
        if enforce_transitivity:
            if not is_valid_negative_pair(listing_a_id, listing_b_id, duplicate_groups, duplicate_pairs):
                continue  # Skip this pair as it violates transitivity
        
        # Get metadata directly from scraped_data_json_2
        meta_a = load_metadata_from_json(listing_a_id, source=None)
        meta_b = load_metadata_from_json(listing_b_id, source=None)
        
        # Check address hash if we need same building
        if want_same_building:
            # Get address hash from metadata or stored value
            address_hash_a = meta_a.get('address_hash') or listing_to_address.get(listing_a_id)
            address_hash_b = meta_b.get('address_hash') or listing_to_address.get(listing_b_id)
            
            # If we don't have address hashes, try to generate them
            if not address_hash_a and meta_a.get('street') and meta_a.get('postal_code'):
                address_str = f"{meta_a.get('street', '')}, {meta_a.get('postal_code', '')} {meta_a.get('city', '')}"
                if address_str.strip():
                    address_hash_a = hashlib.sha256(address_str.encode('utf-8')).hexdigest()
            
            if not address_hash_b and meta_b.get('street') and meta_b.get('postal_code'):
                address_str = f"{meta_b.get('street', '')}, {meta_b.get('postal_code', '')} {meta_b.get('city', '')}"
                if address_str.strip():
                    address_hash_b = hashlib.sha256(address_str.encode('utf-8')).hexdigest()
            
            # Check if same building (same address hash)
            if address_hash_a and address_hash_b and address_hash_a == address_hash_b:
                # Same building - this is what we want
                is_same_building = True
            else:
                # Different building - skip if we want same building
                if negative_type == "same_building":
                    continue
                is_same_building = False
        else:
            # We want different buildings, so is_same_building = False
            is_same_building = False
        
        # Ensure source is set
        if not meta_a.get('source'):
            meta_a['source'] = 'unknown'
        if not meta_b.get('source'):
            meta_b['source'] = 'unknown'
        
        # Get images directly from S3
        images_a = get_listing_images(listing_a_id, s3_client, source=meta_a.get('source'))
        images_b = get_listing_images(listing_b_id, s3_client, source=meta_b.get('source'))
        
        listing_a = Listing(
            listing_id=listing_a_id,
            source=meta_a.get('source', 'unknown'),
            images=images_a,
            price=meta_a.get('price'),
            sqm=meta_a.get('sqm'),
            rooms=meta_a.get('rooms'),
            bedrooms=meta_a.get('bedrooms'),
            floor=meta_a.get('floor'),
            number_of_floors=meta_a.get('number_of_floors'),
            postal_code=meta_a.get('postal_code'),
            city=meta_a.get('city'),
            street=meta_a.get('street'),
            address_hash=meta_a.get('address_hash'),
            url=meta_a.get('url'),
            ground_floor_unit=meta_a.get('ground_floor_unit'),
            top_floor_unit=meta_a.get('top_floor_unit'),
            has_elevator=meta_a.get('has_elevator'),
            build_year=meta_a.get('build_year'),
            renovation_status=meta_a.get('renovation_status'),
            building_condition=meta_a.get('building_condition'),
            has_balcony=meta_a.get('has_balcony'),
            has_terrace=meta_a.get('has_terrace'),
            has_garden=meta_a.get('has_garden'),
            has_parking=meta_a.get('has_parking'),
            has_equipped_kitchen=meta_a.get('has_equipped_kitchen'),
            has_fitted_kitchen=meta_a.get('has_fitted_kitchen'),
            energy_efficiency_class=meta_a.get('energy_efficiency_class'),
            heating_type=meta_a.get('heating_type'),
            is_luxury=meta_a.get('is_luxury')
        )
        
        listing_b = Listing(
            listing_id=listing_b_id,
            source=meta_b.get('source', 'unknown'),
            images=images_b,
            price=meta_b.get('price'),
            sqm=meta_b.get('sqm'),
            rooms=meta_b.get('rooms'),
            bedrooms=meta_b.get('bedrooms'),
            floor=meta_b.get('floor'),
            number_of_floors=meta_b.get('number_of_floors'),
            postal_code=meta_b.get('postal_code'),
            city=meta_b.get('city'),
            street=meta_b.get('street'),
            address_hash=meta_b.get('address_hash'),
            url=meta_b.get('url'),
            ground_floor_unit=meta_b.get('ground_floor_unit'),
            top_floor_unit=meta_b.get('top_floor_unit'),
            has_elevator=meta_b.get('has_elevator'),
            build_year=meta_b.get('build_year'),
            renovation_status=meta_b.get('renovation_status'),
            building_condition=meta_b.get('building_condition'),
            has_balcony=meta_b.get('has_balcony'),
            has_terrace=meta_b.get('has_terrace'),
            has_garden=meta_b.get('has_garden'),
            has_parking=meta_b.get('has_parking'),
            has_equipped_kitchen=meta_b.get('has_equipped_kitchen'),
            has_fitted_kitchen=meta_b.get('has_fitted_kitchen'),
            energy_efficiency_class=meta_b.get('energy_efficiency_class'),
            heating_type=meta_b.get('heating_type'),
            is_luxury=meta_b.get('is_luxury')
        )
        
        # Determine label based on is_same_building
        if is_same_building:
            is_same_building_value = 1
            label = ClassificationLabel.SAME_HOUSE
            label_numeric = 1
            same_building_count += 1
        else:
            is_same_building_value = 0
            label = ClassificationLabel.NONE
            label_numeric = 2
            different_building_count += 1
        
        negative_pair = ListingPair(
            listing_a=listing_a,
            listing_b=listing_b,
            is_duplicate=0,  # Always 0 for negative pairs
            is_same_building_but_no_duplicate=is_same_building_value,
            label=label,
            label_numeric=label_numeric
        )
        
        negative_pairs.append(negative_pair)
    
    print(f"[OK] Generated {len(negative_pairs)} negative pairs")
    print(f"  - Same building (same_house): {same_building_count}")
    print(f"  - Different buildings (none): {different_building_count}")
    return negative_pairs


def main():
    import sys
    
    print("\n=== PREPARING DATASET ===\n")
    
    # Allow specifying CSV file as command line argument or use default
    csv_file = "validation_table_different_sources.csv"
    if len(sys.argv) > 1:
        csv_file = sys.argv[1]
        print(f"[INFO] Using CSV file: {csv_file}")
    else:
        # Try to find cleaned CSV first
        if os.path.exists("validation_table_cleaned.csv"):
            csv_file = "validation_table_cleaned.csv"
            print(f"[INFO] Found cleaned CSV, using: {csv_file}")
        elif os.path.exists("validation_table_different_sources.csv"):
            csv_file = "validation_table_different_sources.csv"
            print(f"[INFO] Using default CSV: {csv_file}")
        else:
            print(f"[INFO] No CSV found, please specify one:")
            print(f"   python prepare_dataset.py <path_to_csv_file>")
            return
    
    # Load all pairs from validation CSV
    print(f"[STEP 1] Loading validation CSV: {csv_file}...")
    print(f"[INFO] Will filter by is_duplicate and check images availability")
    print(f"[INFO] Transitivity enforcement: enabled")
    
    all_pairs, duplicate_groups = load_validation_csv(
        csv_file,
        filter_by_is_duplicate=None,  # Load all pairs (both 1 and 0)
        check_images=True,  # Verify images are available
        enforce_transitivity=True,  # Respect transitivity rules
        require_metadata=False  # Set to True to exclude pairs without metadata (price/sqm/rooms)
    )
    
    if not all_pairs:
        print("❌ No pairs loaded. Please check the CSV file.")
        return
    
    # Separate positive (is_duplicate=1) and negative (is_duplicate=0) pairs
    positive_pairs = [p for p in all_pairs if p.is_duplicate == 1]
    negative_pairs = [p for p in all_pairs if p.is_duplicate == 0]
    
    # Count labels
    duplicate_count = sum(1 for p in all_pairs if p.label == ClassificationLabel.DUPLICATE)
    same_house_count = sum(1 for p in all_pairs if p.label == ClassificationLabel.SAME_HOUSE)
    none_count = sum(1 for p in all_pairs if p.label == ClassificationLabel.NONE)
    unlabeled_count = len(all_pairs) - duplicate_count - same_house_count - none_count
    
    # Count is_same_building_but_no_duplicate=1
    same_building_but_no_duplicate_count = sum(1 for p in all_pairs if p.is_same_building_but_no_duplicate == 1)
    
    print(f"\n[STATS] Final dataset:")
    print(f"  - Total pairs: {len(all_pairs)}")
    print(f"  - Positive pairs (is_duplicate=1): {len(positive_pairs)}")
    print(f"  - Negative pairs (is_duplicate=0): {len(negative_pairs)}")
    print(f"\n  By label:")
    print(f"    - Duplicates: {duplicate_count}")
    print(f"    - Same house: {same_house_count}")
    print(f"    - None: {none_count}")
    print(f"    - Unlabeled: {unlabeled_count}")
    print(f"\n  By is_same_building_but_no_duplicate:")
    print(f"    - is_same_building_but_no_duplicate = 1: {same_building_but_no_duplicate_count}")
    
    # Combine all pairs (already combined, but keep for compatibility)
    all_pairs_combined = all_pairs
    
    # Create dataset
    dataset = Dataset(
        pairs=all_pairs_combined,
        metadata={
            "created_at": pd.Timestamp.now().isoformat(),
            "total_pairs": len(all_pairs_combined),
            "positive_pairs": len(positive_pairs),
            "negative_pairs": len(negative_pairs),
            "duplicate_pairs": duplicate_count,
            "same_house_pairs": same_house_count,
            "none_pairs": none_count,
            "unlabeled_pairs": unlabeled_count,
            "same_building_but_no_duplicate_pairs": same_building_but_no_duplicate_count,
            "transitivity_enforced": True,
            "images_checked": True
        }
    )
    
    # Save dataset as JSON
    output_file = "dataset.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        # IMPORTANT: In Pydantic v2, we need to manually ensure all fields are included
        # Convert to dict and explicitly include all fields even if None
        dataset_dict = dataset.model_dump(mode='json', exclude_none=False, exclude_unset=False)
        
        # Manually add all fields that might be missing (Pydantic v2 quirk)
        # Get all field names from the Listing model
        from models import Listing
        all_listing_fields = list(Listing.model_fields.keys())
        
        # Ensure all fields are present in each listing
        for pair in dataset_dict.get('pairs', []):
            for listing_key in ['listing_a', 'listing_b']:
                if listing_key in pair:
                    listing = pair[listing_key]
                    # Add missing fields as None
                    for field in all_listing_fields:
                        if field not in listing:
                            listing[field] = None
        
        # Serialize to JSON with all fields included
        json.dump(dataset_dict, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"\n[OK] Dataset saved to {output_file}")
    print(f"  - Total pairs: {len(all_pairs_combined)}")
    print(f"  - Positive (is_duplicate=1): {len(positive_pairs)}")
    print(f"  - Negative (is_duplicate=0): {len(negative_pairs)}")
    print(f"  - Same building but no duplicate (is_same_building_but_no_duplicate=1): {same_building_but_no_duplicate_count}")
    print(f"  - Transitivity: enforced ✅")
    print(f"  - Images: verified ✅")
    
    print(f"\n💡 Next steps:")
    print(f"   1. Review the dataset: {output_file}")
    print(f"   2. Run OpenAI classifier: python openai_classifier.py")


if __name__ == "__main__":
    main()

