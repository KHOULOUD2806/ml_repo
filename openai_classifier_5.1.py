# -*- coding: utf-8 -*-
"""
OpenAI GPT-5.1 Vision classifier for duplicate detection
Based on openai_classifier_4.1.py but uses GPT-5.1 model
"""

import os
import sys
import json
import base64
from typing import Optional
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

# Add current directory and common paths to Python path for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
possible_paths = [
    script_dir,
    os.path.dirname(script_dir),
    os.path.join(os.path.dirname(script_dir), 'orkspace'),
    '/workspace',
    '/workspace/orkspace',
    os.getcwd(),
    os.path.join(os.getcwd(), 'orkspace'),
]

for path in possible_paths:
    if path and os.path.exists(path) and path not in sys.path:
        sys.path.insert(0, path)
        models_path = os.path.join(path, 'models.py')
        if os.path.exists(models_path):
            print(f"[INFO] Found models.py in: {path}")
            break

try:
    from models import ListingPair, ClassificationLabel, Dataset
except ImportError as e:
    print(f"❌ Could not import models module!")
    print(f"   Error: {e}")
    sys.exit(1)

import boto3
from io import BytesIO
from PIL import Image

# OpenAI Configuration
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', '')

if not OPENAI_API_KEY:
    try:
        config_path = os.path.join(script_dir, 'config_openai.py')
        if os.path.exists(config_path):
            import importlib.util
            spec = importlib.util.spec_from_file_location("config_openai", config_path)
            config = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(config)
            if hasattr(config, 'OPENAI_API_KEY') and config.OPENAI_API_KEY:
                OPENAI_API_KEY = config.OPENAI_API_KEY
                print("[INFO] Loaded OPENAI_API_KEY from config_openai.py")
    except Exception as e:
        pass

if not OPENAI_API_KEY:
    print("⚠️  WARNING: OPENAI_API_KEY not set.")
    print("   Options:")
    print("   1. Set environment variable: $env:OPENAI_API_KEY='your-key-here' (PowerShell)")
    print("   2. Or edit config_openai.py and add your key there")

# S3 Configuration
ENDPOINT_URL = os.getenv('ENDPOINT_URL', 'https://p3i6.fra.idrivee2-26.com')
ACCESS_KEY_ID = os.getenv('ACCESS_KEY_ID', '8WnCTirsh2NuPPqf9U0c')
SECRET_ACCESS_KEY = os.getenv('SECRET_ACCESS_KEY', 'zF798XMXcQouOJI51EQadAXO9FeOrKjNC0iqGu1x')
S3_BUCKET = "vone-staging"

# Model name
MODEL_NAME = "gpt-5.1"  # GPT-5.1 model (try gpt-5.1 or gpt-5-2025-11-12 if this doesn't work)


def download_image_from_s3(s3_path, s3_client):
    """Download image from S3 and return as base64"""
    try:
        if s3_path.startswith('s3://'):
            parts = s3_path[5:].split('/', 1)
            bucket = parts[0]
            key = parts[1] if len(parts) > 1 else ''
        else:
            bucket = S3_BUCKET
            key = s3_path
        
        response = s3_client.get_object(Bucket=bucket, Key=key)
        image_data = response['Body'].read()
        image_base64 = base64.b64encode(image_data).decode('utf-8')
        return image_base64
    except Exception as e:
        print(f"[WARNING] Could not download image {s3_path}: {e}")
        return None


_image_cache = {}

def prepare_images_for_listing(images_list, s3_client):
    """Prepare images for a single listing - download and encode"""
    prepared_images = []
    
    for img_path in images_list:
        if img_path.startswith('s3://'):
            if img_path in _image_cache:
                img_base64 = _image_cache[img_path]
            else:
                img_base64 = download_image_from_s3(img_path, s3_client)
                if img_base64:
                    _image_cache[img_path] = img_base64
            
            if img_base64:
                prepared_images.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{img_base64}"
                    }
                })
    
    return prepared_images


def create_system_prompt() -> str:
    """Create system prompt - same as GPT-4.1"""
    return """You are an expert in real estate duplicate detection. Your task is to analyze two property listings and determine if they show the same property.

You will receive:
1. First message: Listing A with its metadata and images
2. Second message: Listing B with its metadata and images

Compare the listings carefully by:
- Analyzing the images (same rooms, same layout, same building?)
- Comparing metadata (price, size, location, rooms)
- Determining if they show the same physical property

CLASSIFICATION CATEGORIES:

1. "duplicate" (0): The two listings show the EXACT SAME property/apartment. Same physical space, same rooms, same building. This is a duplicate listing.
   
   IMPORTANT: Duplicate listings may have slightly different information because:
   - Different agencies may list the same property with slightly different prices
   - Information may be updated at different times (prices, availability)
   - There is no guarantee that all information is 100% accurate or up-to-date
   - Focus on the IMAGES and physical space, not just metadata differences
   
   If the images show the same property/apartment (same rooms, same layout, same building), classify as "duplicate" even if price/size/metadata differ slightly.

2. "same_house" (1): The listings are in the SAME BUILDING but show DIFFERENT apartments/units. For example, Apartment 1 vs Apartment 3 in the same building. Same building, different units.

3. "none" (2): The listings show COMPLETELY DIFFERENT properties. Different buildings, different locations, or clearly different properties.

RESPONSE FORMAT:
Respond with ONLY a JSON object in this exact format:
{
    "classification": "duplicate" | "same_house" | "none",
    "confidence": 0.0-1.0,
    "reasoning": "Brief explanation of your decision"
}"""


def create_listing_message(listing, listing_label="A"):
    """Create a message for a single listing with metadata and images"""
    metadata_text = f"""LISTING {listing_label}:
- Listing ID: {listing.listing_id}
- Source: {listing.source}
- Price: {listing.price if listing.price else 'N/A'} €
- Size: {listing.sqm if listing.sqm else 'N/A'} m²
- Rooms: {listing.rooms if listing.rooms else 'N/A'}
- Bedrooms: {listing.bedrooms if listing.bedrooms else 'N/A'}
- Floor: {listing.floor if listing.floor is not None else 'N/A'}
- Postal Code: {listing.postal_code if listing.postal_code else 'N/A'}
- City: {listing.city if listing.city else 'N/A'}
- Street: {listing.street if listing.street else 'N/A'}
- Build Year: {listing.build_year if listing.build_year else 'N/A'}
- Building Condition: {listing.building_condition if listing.building_condition else 'N/A'}
- Renovation Status: {listing.renovation_status if listing.renovation_status else 'N/A'}
- Energy Class: {listing.energy_efficiency_class if listing.energy_efficiency_class else 'N/A'}
- Heating Type: {listing.heating_type if listing.heating_type else 'N/A'}
- Features: Balcony={listing.has_balcony}, Terrace={listing.has_terrace}, Garden={listing.has_garden}, Parking={listing.has_parking}, Elevator={listing.has_elevator}
- URL: {listing.url if listing.url else 'N/A'}"""
    
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": metadata_text},
        ]
    }


def classify_pair(pair: ListingPair, s3_client, openai_client, lock: Lock):
    """Classify a single pair of listings"""
    try:
        # Prepare images
        images_a = prepare_images_for_listing(pair.listing_a.images, s3_client)
        images_b = prepare_images_for_listing(pair.listing_b.images, s3_client)
        
        # Create messages
        message_a = create_listing_message(pair.listing_a, "A")
        message_b = create_listing_message(pair.listing_b, "B")
        
        # Add images to messages
        message_a["content"].extend(images_a)
        message_b["content"].extend(images_b)
        
        # Get system prompt
        system_prompt = create_system_prompt()
        
        # Call OpenAI API
        response = openai_client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                message_a,
                message_b,
                {"role": "user", "content": "Based on the two listings above, classify this pair. Respond with JSON only."}
            ],
            response_format={"type": "json_object"},
            temperature=0.1
        )
        
        # Parse response
        result = json.loads(response.choices[0].message.content)
        classification_str = result.get("classification", "none").lower()
        confidence = result.get("confidence", 0.5)
        reasoning = result.get("reasoning", "")
        
        # Map to ClassificationLabel enum
        if classification_str == "duplicate":
            classification = ClassificationLabel.DUPLICATE
        elif classification_str == "same_house":
            classification = ClassificationLabel.SAME_HOUSE
        else:
            classification = ClassificationLabel.NONE
        
        return {
            "classification": classification,
            "confidence": confidence,
            "reasoning": reasoning
        }
    except Exception as e:
        print(f"[ERROR] Error classifying pair {pair.listing_a.listing_id[:20]}... vs {pair.listing_b.listing_id[:20]}...: {e}")
        return {
            "classification": ClassificationLabel.NONE,
            "confidence": 0.0,
            "reasoning": f"Error: {str(e)}"
        }


def evaluate_dataset(dataset: Dataset, s3_client, openai_client, output_file="evaluation_results_5.1.json", max_workers=20):
    """Evaluate dataset and save results"""
    print(f"=== EVALUATING OPENAI GPT-5.1 CLASSIFIER ===")
    print(f"Model: {MODEL_NAME}")
    print(f"Total pairs: {len(dataset.pairs)}")
    print(f"Parallel workers: {max_workers}")
    print(f"Processing in batches...\n")
    
    results = []
    lock = Lock()
    correct = 0
    total = 0
    
    def process_pair(idx, pair):
        nonlocal correct, total
        result = classify_pair(pair, s3_client, openai_client, lock)
        
        pair_result = {
            "pair_index": idx,
            "listing_a_id": pair.listing_a.listing_id,
            "listing_b_id": pair.listing_b.listing_id,
            "prediction": result["classification"].value,
            "prediction_numeric": result["classification"].value,
            "confidence": result["confidence"],
            "reasoning": result["reasoning"]
        }
        
        # If ground truth exists, check correctness
        if pair.label:
            pair_result["ground_truth"] = pair.label.value
            pair_result["ground_truth_numeric"] = pair.label_numeric
            is_correct = result["classification"] == pair.label
            pair_result["correct"] = is_correct
            with lock:
                total += 1
                if is_correct:
                    correct += 1
        
        return pair_result
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_pair, idx, pair): (idx, pair) for idx, pair in enumerate(dataset.pairs)}
        
        for future in as_completed(futures):
            idx, pair = futures[future]
            try:
                result = future.result()
                results.append(result)
                
                # Print progress
                status = "✅ CORRECT" if result.get("correct", True) else "❌ WRONG"
                print(f"[{len(results)}/{len(dataset.pairs)}] {status} - Pair {idx+1}: {pair.listing_a.listing_id[:20]}... vs {pair.listing_b.listing_id[:20]}...")
                print(f"   Prediction: {result['prediction']} (confidence: {result['confidence']:.2f})")
                if pair.label:
                    print(f"   Ground truth: {pair.label.value}")
                print(f"   Reasoning: {result['reasoning'][:100]}...")
                print()
            except Exception as e:
                print(f"[ERROR] Error processing pair {idx+1}: {e}")
    
    # Save results
    output_data = {
        "model": MODEL_NAME,
        "total_pairs": len(dataset.pairs),
        "labeled_pairs": total,
        "correct_predictions": correct,
        "accuracy": correct / total if total > 0 else None,
        "results": results
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Results saved to {output_file}")
    if total > 0:
        print(f"   Accuracy: {correct}/{total} = {correct/total*100:.2f}%")
    
    return output_data


def main():
    if len(sys.argv) < 2:
        print("Usage: python openai_classifier_5.1.py <dataset.json> [output.json]")
        sys.exit(1)
    
    dataset_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "evaluation_results_5.1.json"
    
    max_workers = int(os.getenv('OPENAI_MAX_WORKERS', '20'))
    
    print("=" * 80)
    print("=== OPENAI GPT-5.1 CLASSIFIER FOR DUPLICATE DETECTION ===")
    print("=" * 80)
    print(f"[INFO] Loading dataset from {dataset_file}...")
    
    with open(dataset_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    dataset = Dataset(**data)
    print(f"[OK] Loaded {len(dataset.pairs)} pairs")
    print(f"[INFO] Using {max_workers} parallel workers")
    print(f"[INFO] Output file: {output_file}")
    print("=" * 80)
    
    # Initialize clients
    if not OPENAI_API_KEY:
        print("❌ OPENAI_API_KEY not set!")
        sys.exit(1)
    
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
    
    s3_client = boto3.client(
        's3',
        endpoint_url=ENDPOINT_URL,
        aws_access_key_id=ACCESS_KEY_ID,
        aws_secret_access_key=SECRET_ACCESS_KEY
    )
    
    # Evaluate
    evaluate_dataset(dataset, s3_client, openai_client, output_file, max_workers)


if __name__ == '__main__':
    main()

