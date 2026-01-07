# -*- coding: utf-8 -*-
"""
OpenAI GPT-4.1 Vision classifier for duplicate detection
Takes ListingPair (Pydantic model) as input and returns classification (0, 1, 2)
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
        # Check if models.py exists here
        models_path = os.path.join(path, 'models.py')
        if os.path.exists(models_path):
            print(f"[INFO] Found models.py in: {path}")
            break

try:
    from models import ListingPair, ClassificationLabel, Dataset
except ImportError as e:
    print(f"❌ Could not import models module!")
    print(f"   Error: {e}")
    print(f"   Current directory: {os.getcwd()}")
    print(f"   Script directory: {script_dir}")
    print(f"   Python path: {sys.path[:5]}")
    print(f"   Please ensure models.py is in the same directory or in Python path")
    sys.exit(1)
import boto3
from io import BytesIO
from PIL import Image

# OpenAI Configuration
# Try to load from environment variable first
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', '')

# If not found, try to load from config file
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
        pass  # Silently fail if config file doesn't exist or has issues

if not OPENAI_API_KEY:
    print("⚠️  WARNING: OPENAI_API_KEY not set.")
    print("   Options:")
    print("   1. Set environment variable: $env:OPENAI_API_KEY='your-key-here' (PowerShell)")
    print("   2. Or edit config_openai.py and add your key there")

# S3 Configuration (to download images)
ENDPOINT_URL = os.getenv('ENDPOINT_URL', 'https://p3i6.fra.idrivee2-26.com')
ACCESS_KEY_ID = os.getenv('ACCESS_KEY_ID', '8WnCTirsh2NuPPqf9U0c')
SECRET_ACCESS_KEY = os.getenv('SECRET_ACCESS_KEY', 'zF798XMXcQouOJI51EQadAXO9FeOrKjNC0iqGu1x')
S3_BUCKET = "vone-staging"


def download_image_from_s3(s3_path, s3_client):
    """Download image from S3 and return as base64"""
    try:
        # Extract bucket and key from s3://bucket/key format
        if s3_path.startswith('s3://'):
            parts = s3_path[5:].split('/', 1)
            bucket = parts[0]
            key = parts[1] if len(parts) > 1 else ''
        else:
            bucket = S3_BUCKET
            key = s3_path
        
        # Download image
        response = s3_client.get_object(Bucket=bucket, Key=key)
        image_data = response['Body'].read()
        
        # Convert to base64
        image_base64 = base64.b64encode(image_data).decode('utf-8')
        return image_base64
    except Exception as e:
        print(f"[WARNING] Could not download image {s3_path}: {e}")
        return None


# Cache for downloaded images to avoid re-downloading
_image_cache = {}

def prepare_images_for_listing(images_list, s3_client):
    """Prepare images for a single listing - download and encode
    Processes ALL images (no limit) for maximum accuracy
    """
    prepared_images = []
    
    for img_path in images_list:
        if img_path.startswith('s3://'):
            # Check cache first to avoid re-downloading
            if img_path in _image_cache:
                img_base64 = _image_cache[img_path]
            else:
                img_base64 = download_image_from_s3(img_path, s3_client)
                if img_base64:
                    _image_cache[img_path] = img_base64  # Cache it
            
            if img_base64:
                prepared_images.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{img_base64}"
                    }
                })
    
    return prepared_images


def create_system_prompt() -> str:
    """Create system prompt explaining how to compare listings - IMPROVED VERSION with better same_house detection"""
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

2. "same_house" (1): The listings are in the SAME BUILDING but show DIFFERENT apartments/units.
   
   ⚠️  STRONG INDICATOR - If metadata shows ALL of these:
      - Same address (address_hash, street, postal_code, city)
      - Same price (exact match or very close, <1% difference)
      - Same size (sqm, exact match or very close, <1% difference)
      - Same number of rooms (exact match)
      - DIFFERENT floor numbers (e.g., Floor 2 vs Floor 5)
   
   → This is DEFINITELY "same_house" (same building, different apartments)
   → Classify as "same_house" with HIGH confidence (0.9+)
   → Even if images look identical (new builds use same marketing images for all units)
   
   CRITICAL RULES - Use "same_house" when:
   
   A) SAME BUILDING ADDRESS/LOCATION:
      - Same street address/postal code/city AND
      - Same building exterior/facade visible in images
   
   B) AND ONE OF THESE CONDITIONS:
      
      B1) ⭐ DIFFERENT FLOOR NUMBERS (STRONGEST INDICATOR):
         - Floor metadata differs (e.g., Floor 2 vs Floor 5)
         - Combined with same address + same price + same sqm + same rooms
         - → "same_house" with HIGH confidence (0.9+)
         - Even if images look identical (new builds use same marketing images)
      
      B2) DIFFERENT INTERIOR IMAGES:
         - Images show different furniture, layouts, room arrangements
         - Different kitchen/bathroom styles or finishes
         - Different views from windows/balconies
         - BUT same building exterior/facade
         - → "same_house" (different units, same building)
      
      B3) DIFFERENT UNIT IDENTIFIERS:
         - Different apartment numbers in floor plans (e.g., "L 03.02" vs "L 05.02")
         - Different unit codes or identifiers
         - → "same_house" (different units, same building)
   
   IMPORTANT FOR NEW BUILDS:
   - New build projects often use IDENTICAL marketing images for multiple units of the same model
   - If images are IDENTICAL but floor numbers/unit identifiers DIFFER → "same_house"
   - If images are IDENTICAL and floor numbers/unit identifiers MATCH → "duplicate"
   - Check metadata carefully: floor number, apartment number, unit identifier
   
   DECISION TREE (PRIORITY ORDER):
   1. Same address + same price + same sqm + same rooms + DIFFERENT floor → "same_house" (0.9+ confidence)
   2. Different buildings/exteriors → "none"
   3. Same building + SAME floor/unit + SAME interior images → "duplicate"
   4. Same building + DIFFERENT floor/unit + SAME interior images → "same_house" (marketing images)
   5. Same building + DIFFERENT interior images → "same_house" (different units)
   6. Same building + SAME floor/unit + DIFFERENT interior images → Check if same apartment (could be staging vs lived-in) → usually "duplicate"

3. "none" (2): The listings show COMPLETELY DIFFERENT properties. Different buildings, different locations, or clearly different properties.

RESPONSE FORMAT:
Respond with ONLY a JSON object in this exact format:
{
    "classification": "duplicate" | "same_house" | "none",
    "confidence": 0.0-1.0,
    "reasoning": "Brief explanation of your decision"
}"""


def create_listing_message(listing, images, listing_label="A"):
    """Create a message for a single listing with its metadata and images
    
    NOTE: This function creates a NEW message object for each listing.
    No shared state between different pairs.
    """
    # Create a fresh message object (no shared state)
    # Build metadata text
    metadata_lines = [
        f"=== LISTING {listing_label} ===",
        f"Listing ID: {listing.listing_id}",
        f"Source: {listing.source}",
        f"- Price: {listing.price}€" if listing.price else "- Price: N/A",
        f"- Size: {listing.sqm} m²" if listing.sqm else "- Size: N/A",
        f"- Rooms: {listing.rooms}" if listing.rooms else "- Rooms: N/A",
        f"- Bedrooms: {listing.bedrooms}" if hasattr(listing, 'bedrooms') and listing.bedrooms else "",
        f"- Floor: {listing.floor}" if hasattr(listing, 'floor') and listing.floor is not None else "",
        f"- Total floors in building: {listing.number_of_floors}" if hasattr(listing, 'number_of_floors') and listing.number_of_floors else "",
        f"- Location: {listing.street}, {listing.postal_code} {listing.city}" if listing.street else f"- Location: {listing.postal_code} {listing.city}" if listing.postal_code else "- Location: N/A",
        f"- Build year: {listing.build_year}" if hasattr(listing, 'build_year') and listing.build_year else "",
        f"- Building condition: {listing.building_condition}" if hasattr(listing, 'building_condition') and listing.building_condition else "",
        f"- Renovation status: {listing.renovation_status}" if hasattr(listing, 'renovation_status') and listing.renovation_status else "",
        f"- Energy class: {listing.energy_efficiency_class}" if hasattr(listing, 'energy_efficiency_class') and listing.energy_efficiency_class else "",
        f"- Heating: {listing.heating_type}" if hasattr(listing, 'heating_type') and listing.heating_type else "",
        f"- Features: " + ", ".join(filter(None, [
            "Elevator" if hasattr(listing, 'has_elevator') and listing.has_elevator else None,
            "Balcony" if hasattr(listing, 'has_balcony') and listing.has_balcony else None,
            "Terrace" if hasattr(listing, 'has_terrace') and listing.has_terrace else None,
            "Garden" if hasattr(listing, 'has_garden') and listing.has_garden else None,
            "Parking" if hasattr(listing, 'has_parking') and listing.has_parking else None,
            "Equipped kitchen" if hasattr(listing, 'has_equipped_kitchen') and listing.has_equipped_kitchen else None,
            "Fitted kitchen" if hasattr(listing, 'has_fitted_kitchen') and listing.has_fitted_kitchen else None,
            "Luxury" if hasattr(listing, 'is_luxury') and listing.is_luxury else None,
            "Ground floor" if hasattr(listing, 'ground_floor_unit') and listing.ground_floor_unit else None,
            "Top floor" if hasattr(listing, 'top_floor_unit') and listing.top_floor_unit else None
        ])) if any([hasattr(listing, 'has_elevator') and listing.has_elevator, 
                    hasattr(listing, 'has_balcony') and listing.has_balcony,
                    hasattr(listing, 'has_terrace') and listing.has_terrace,
                    hasattr(listing, 'has_garden') and listing.has_garden, 
                    hasattr(listing, 'has_parking') and listing.has_parking,
                    hasattr(listing, 'has_equipped_kitchen') and listing.has_equipped_kitchen,
                    hasattr(listing, 'has_fitted_kitchen') and listing.has_fitted_kitchen, 
                    hasattr(listing, 'is_luxury') and listing.is_luxury,
                    hasattr(listing, 'ground_floor_unit') and listing.ground_floor_unit,
                    hasattr(listing, 'top_floor_unit') and listing.top_floor_unit]) else "",
        "",
        f"IMAGES: The following {len(images)} images show this property."
    ]
    # Remove empty lines
    metadata_lines = [line for line in metadata_lines if line]
    
    content = [
        {
            "type": "text",
            "text": "\n".join(metadata_lines)
        }
    ]
    
    # Add all images for this listing (images are already base64-encoded, isolated)
    content.extend(images)
    
    # Return a new message dict (no shared references)
    return {
        "role": "user",
        "content": content
    }


def classify_pair(listing_pair: ListingPair, s3_client, openai_client) -> Optional[dict]:
    """Classify a single ListingPair using OpenAI GPT-4.1 Vision
    
    Sends ALL images from both listings to the model for better accuracy.
    Includes ground truth information if available (is_duplicate, is_same_building_but_no_duplicate).
    
    NOTE: This function is thread-safe. Each call processes a single pair independently.
    """
    try:
        # Extract pair identifiers for logging (ensures we're processing the right pair)
        pair_id_a = listing_pair.listing_a.listing_id
        pair_id_b = listing_pair.listing_b.listing_id
        
        # Prepare images separately for each listing (local variables - thread-safe)
        images_a = prepare_images_for_listing(listing_pair.listing_a.images, s3_client)
        images_b = prepare_images_for_listing(listing_pair.listing_b.images, s3_client)
        
        if not images_a and not images_b:
            print(f"[WARNING] No images available for pair {listing_pair.listing_a.listing_id} vs {listing_pair.listing_b.listing_id}")
            return None
        
        # Create system prompt
        system_prompt = create_system_prompt()
        
        # Create separate messages for each listing (isolated per pair)
        # Each message contains ONLY the data for this specific listing pair
        # NOTE: Each call creates NEW message objects - no shared state between threads
        message_a = create_listing_message(listing_pair.listing_a, images_a, listing_label="A")
        message_b = create_listing_message(listing_pair.listing_b, images_b, listing_label="B")
        
        # Prepare exactly 3 messages: system prompt + listing A + listing B
        # Note: Ground truth context is removed to keep exactly 3 messages as requested
        messages = [
            {"role": "system", "content": system_prompt},
            message_a,  # Listing A with metadata and images
            message_b   # Listing B with metadata and images
        ]
        
        if len(images_a) > 0 or len(images_b) > 0:
            print(f"  [INFO] Sending {len(images_a)} images from Listing A, {len(images_b)} images from Listing B")
        
        # Call OpenAI API with GPT-4.1
        MODEL_NAME = 'gpt-4.1-2025-04-14'  # GPT-4.1 model
        
        # Retry logic for server errors
        max_retries = 3
        retry_delay = 2
        
        for attempt in range(max_retries):
            try:
                # Use seed for reproducibility (if supported by the model)
                create_kwargs = {
                    "model": MODEL_NAME,
                    "messages": messages,
                    "temperature": 0,
                    "response_format": {"type": "json_object"}
                }
                # Add seed if model supports it (GPT-4.1 and later)
                if "gpt-4" in MODEL_NAME.lower() or "gpt-5" in MODEL_NAME.lower():
                    create_kwargs["seed"] = 42  # Fixed seed for reproducibility
                
                response = openai_client.chat.completions.create(**create_kwargs)
                break  # Success, exit retry loop
            except Exception as e:
                error_str = str(e)
                # Check if it's a server error (500, 502, 503, 504) that we should retry
                if attempt < max_retries - 1 and ("500" in error_str or "502" in error_str or 
                                                  "503" in error_str or "504" in error_str or
                                                  "rate_limit" in error_str.lower()):
                    import time
                    time.sleep(retry_delay * (attempt + 1))  # Exponential backoff
                    continue
                else:
                    raise  # Re-raise if not retryable or max retries reached
        
        # Parse response
        result_text = response.choices[0].message.content
        result = json.loads(result_text)
        
        # Map classification to numeric
        classification_str = result.get('classification', '').lower()
        if classification_str == 'duplicate':
            classification_numeric = 0
            classification_label = ClassificationLabel.DUPLICATE
        elif classification_str == 'same_house':
            classification_numeric = 1
            classification_label = ClassificationLabel.SAME_HOUSE
        else:
            classification_numeric = 2
            classification_label = ClassificationLabel.NONE
        
        return {
            'classification': classification_label,
            'classification_numeric': classification_numeric,
            'confidence': result.get('confidence', 0.0),
            'reasoning': result.get('reasoning', '')
        }
        
    except Exception as e:
        error_str = str(e)
        print(f"[ERROR] Classification failed: {e}")
        
        # Check for quota/rate limit errors
        if "insufficient_quota" in error_str or "429" in error_str or "rate_limit" in error_str.lower():
            print("\n❌ RATE LIMIT / QUOTA ERROR:")
            if "429" in error_str or "rate_limit" in error_str.lower():
                print("   ⚠️  Rate limit exceeded - too many requests per minute")
                print("   💡 Solution: Reduce OPENAI_MAX_WORKERS (try 3 or 2)")
            else:
                print("   ⚠️  Insufficient quota")
                print("   Please:")
                print("   1. Go to https://platform.openai.com/account/billing")
                print("   2. Add payment method and credits")
                print("   3. Wait a few minutes for the quota to update")
            raise Exception("Rate limit or quota error - adjust workers or add credits")
        
        return None


def process_single_pair(args):
    """Process a single pair - wrapper for ThreadPoolExecutor"""
    idx, pair, s3_client, openai_client = args
    
    try:
        prediction = classify_pair(pair, s3_client, openai_client)
        
        if not prediction:
            return {
                'idx': idx,
                'pair': pair,
                'success': False,
                'error': 'Classification failed'
            }
        
        # Update pair with prediction
        pair.prediction = prediction['classification']
        pair.prediction_numeric = prediction['classification_numeric']
        pair.confidence = prediction['confidence']
        
        # Check accuracy if label exists
        is_correct = None
        if pair.label_numeric is not None:
            is_correct = pair.prediction_numeric == pair.label_numeric
        
        return {
            'idx': idx,
            'pair': pair,
            'success': True,
            'prediction': prediction,
            'is_correct': is_correct
        }
    except Exception as e:
        error_msg = str(e)
        if "Insufficient quota" in error_msg:
            return {
                'idx': idx,
                'pair': pair,
                'success': False,
                'error': 'QUOTA_ERROR',
                'error_msg': error_msg
            }
        return {
            'idx': idx,
            'pair': pair,
            'success': False,
            'error': error_msg
        }


def evaluate_dataset(dataset: Dataset, s3_client, openai_client, output_file="evaluation_results_4.1.json", max_workers=20):
    """Evaluate OpenAI GPT-4.1 classifier on entire dataset with parallel processing"""
    print(f"\n=== EVALUATING OPENAI GPT-4.1 CLASSIFIER ===\n")
    print(f"Model: gpt-4.1-2025-04-14")
    print(f"Total pairs: {len(dataset.pairs)}")
    print(f"Parallel workers: {max_workers}")
    print(f"Processing in batches...\n")
    
    results = []
    correct = 0
    total_labeled = 0
    
    quota_error_occurred = False
    
    # Prepare arguments for parallel processing
    args_list = [(idx, pair, s3_client, openai_client) for idx, pair in enumerate(dataset.pairs, 1)]
    
    # Process pairs in parallel
    completed = 0
    print_lock = Lock()
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_pair = {executor.submit(process_single_pair, args): args for args in args_list}
        
        # Process completed tasks as they finish
        for future in as_completed(future_to_pair):
            args = future_to_pair[future]
            idx, pair = args[0], args[1]
            
            try:
                result = future.result()
                completed += 1
                
                if not result['success']:
                    if result.get('error') == 'QUOTA_ERROR':
                        quota_error_occurred = True
                        with print_lock:
                            print(f"\n❌ Script stopped due to quota error.")
                            print(f"   Processed {completed-1}/{len(dataset.pairs)} pairs before stopping.")
                        break
                    else:
                        with print_lock:
                            print(f"[{idx}/{len(dataset.pairs)}] ⚠️  Classification failed: {result.get('error', 'Unknown error')}")
                        continue
                
                # Success case
                prediction = result['prediction']
                is_correct = result['is_correct']
                
                with print_lock:
                    predicted_label_str = str(pair.prediction) if pair.prediction else "Unknown"
                    
                    if pair.label_numeric is not None:
                        # Get label as string (handle both enum and string)
                        expected_label_str = str(pair.label) if pair.label else "Unknown"
                        
                        if is_correct:
                            status = "✅ CORRECT"
                        else:
                            status = f"❌ WRONG"
                        
                        reasoning = prediction.get('reasoning', 'N/A')
                        if len(reasoning) > 150:
                            reasoning = reasoning[:150] + "..."
                        
                        print(f"[{idx}/{len(dataset.pairs)}] {status} | Pred: {predicted_label_str} | Truth: {expected_label_str} | Conf: {pair.confidence:.2f}")
                        print(f"  Reasoning: {reasoning}")
                        print(f"  Progress: {completed}/{len(dataset.pairs)}")
                    else:
                        print(f"[{idx}/{len(dataset.pairs)}] ⚠️  No label | Pred: {predicted_label_str} | Conf: {pair.confidence:.2f} | Progress: {completed}/{len(dataset.pairs)}")
                
                # Handle both enum and string labels (Pydantic v2 serialization)
                label_value = None
                if pair.label:
                    if hasattr(pair.label, 'value'):
                        label_value = pair.label.value  # Enum case
                    else:
                        label_value = str(pair.label)  # String case
                
                results.append({
                    'pair_id': f"{pair.listing_a.listing_id}_{pair.listing_b.listing_id}",
                    'prediction': prediction['classification'],
                    'prediction_numeric': prediction['classification_numeric'],
                    'confidence': prediction['confidence'],
                    'reasoning': prediction.get('reasoning', 'N/A'),  # Include reasoning in results
                    'expected_label': label_value,  # Use expected_label for clarity
                    'label': label_value,  # Keep for backward compatibility
                    'label_numeric': pair.label_numeric,
                    'correct': is_correct
                })
                
                if quota_error_occurred:
                    break
                    
            except Exception as e:
                with print_lock:
                    print(f"[{idx}/{len(dataset.pairs)}] ⚠️  Unexpected error: {e}")
                continue
    
    # Calculate metrics from results (thread-safe)
    total_labeled = sum(1 for r in results if r['label_numeric'] is not None)
    correct = sum(1 for r in results if r.get('correct') is True)
    accuracy = correct / total_labeled if total_labeled > 0 else 0
    
    # Calculate F1 score, precision, recall for each class
    from collections import defaultdict
    class_stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})
    
    for result in results:
        if result['label_numeric'] is None:
            continue
        
        label = result['label_numeric']
        pred = result['prediction_numeric']
        
        # True Positive: predicted correctly
        if pred == label:
            class_stats[label]['tp'] += 1
        else:
            # False Negative: should have predicted this class but didn't
            class_stats[label]['fn'] += 1
            # False Positive: predicted this class but shouldn't have
            class_stats[pred]['fp'] += 1
    
    # Calculate precision, recall, F1 for each class
    f1_scores = {}
    precision_scores = {}
    recall_scores = {}
    
    for class_num in [0, 1, 2]:  # duplicate, same_house, none
        class_name = ['duplicate', 'same_house', 'none'][class_num]
        stats = class_stats[class_num]
        
        tp = stats['tp']
        fp = stats['fp']
        fn = stats['fn']
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        precision_scores[class_name] = precision
        recall_scores[class_name] = recall
        f1_scores[class_name] = f1
    
    # Calculate macro-averaged F1 (average of all classes)
    macro_f1 = sum(f1_scores.values()) / len(f1_scores) if f1_scores else 0.0
    
    print(f"\n=== EVALUATION RESULTS (GPT-4.1) ===")
    if quota_error_occurred:
        print(f"⚠️  Script stopped early due to quota error")
        print(f"   Processed pairs: {len(results)}/{len(dataset.pairs)}")
    else:
        print(f"Total pairs: {len(dataset.pairs)}")
    print(f"Labeled pairs: {total_labeled}")
    print(f"Correct predictions: {correct}")
    if total_labeled > 0:
        print(f"\n📊 METRICS:")
        print(f"   Accuracy: {accuracy:.2%}")
        print(f"   Macro F1: {macro_f1:.4f}")
        print(f"\n📈 PER-CLASS METRICS:")
        for class_name in ['duplicate', 'same_house', 'none']:
            print(f"   {class_name.upper()}:")
            print(f"      Precision: {precision_scores[class_name]:.4f}")
            print(f"      Recall:    {recall_scores[class_name]:.4f}")
            print(f"      F1 Score:  {f1_scores[class_name]:.4f}")
    
    # Save results
    evaluation_data = {
        'model': 'gpt-4.1-2025-04-14',
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'precision': precision_scores,
        'recall': recall_scores,
        'f1_scores': f1_scores,
        'class_statistics': {k: dict(v) for k, v in class_stats.items()},
        'total_pairs': len(dataset.pairs),
        'labeled_pairs': total_labeled,
        'correct_predictions': correct,
        'results': results
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(evaluation_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n[OK] Results saved to {output_file}")
    
    return evaluation_data


def main():
    print("\n=== OPENAI GPT-4.1 CLASSIFIER FOR DUPLICATE DETECTION ===\n")
    
    # Check API key
    if not OPENAI_API_KEY:
        print("❌ OPENAI_API_KEY not set!")
        print("   Please set it as environment variable:")
        print("   export OPENAI_API_KEY='your-key-here'")
        return
    
    # Initialize clients
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
    s3_client = boto3.client(
        's3',
        endpoint_url=ENDPOINT_URL,
        aws_access_key_id=ACCESS_KEY_ID,
        aws_secret_access_key=SECRET_ACCESS_KEY
    )
    
    # Load dataset (allow custom file via command line or env var)
    import sys
    dataset_file = sys.argv[1] if len(sys.argv) > 1 else os.getenv('DATASET_FILE', 'dataset.json')
    output_file = sys.argv[2] if len(sys.argv) > 2 else os.getenv('OUTPUT_FILE', 'evaluation_results_4.1.json')
    
    if not os.path.exists(dataset_file):
        print(f"❌ Dataset file {dataset_file} not found!")
        print("   Please run: python prepare_dataset.py first")
        print(f"   Or specify a different file: python openai_classifier_4.1.py <dataset_file> [output_file]")
        return
    
    print(f"[INFO] Loading dataset from {dataset_file}...")
    with open(dataset_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    dataset = Dataset(**data)
    print(f"[OK] Loaded {len(dataset.pairs)} pairs")
    
    # Calculate label_numeric from label if missing
    fixed_count = 0
    for pair in dataset.pairs:
        if pair.label_numeric is None:
            # Handle both string and enum labels
            label_str = str(pair.label).lower() if pair.label else None
            if label_str:
                # Remove "ClassificationLabel." prefix if present
                label_str = label_str.replace('classificationlabel.', '').strip()
                if label_str == 'duplicate':
                    pair.label_numeric = 0
                    fixed_count += 1
                elif label_str == 'same_house':
                    pair.label_numeric = 1
                    fixed_count += 1
                elif label_str == 'none':
                    pair.label_numeric = 2
                    fixed_count += 1
    if fixed_count > 0:
        print(f"[OK] Calculated label_numeric for {fixed_count} pairs")
    
    # Evaluate with parallel processing
    max_workers = int(os.getenv('OPENAI_MAX_WORKERS', '20'))
    
    print(f"[INFO] Using {max_workers} parallel workers")
    print(f"[INFO] If you get rate limit errors (429), reduce workers: export OPENAI_MAX_WORKERS=3")
    print(f"[INFO] Output file: {output_file}")
    
    evaluation_results = evaluate_dataset(dataset, s3_client, openai_client, output_file=output_file, max_workers=max_workers)
    
    print(f"\n✅ Evaluation complete!")
    print(f"   Accuracy: {evaluation_results['accuracy']:.2%}")
    if 'macro_f1' in evaluation_results:
        print(f"   Macro F1: {evaluation_results['macro_f1']:.4f}")


if __name__ == "__main__":
    main()

