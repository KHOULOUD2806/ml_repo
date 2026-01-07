"""
Image loading utilities for Label Studio
"""
import sys
from typing import List
from utils.s3_utils import S3Client


def get_listing_images(listing_id: str, s3_client: S3Client) -> List[str]:
    """
    Get image URLs for a listing from S3
    
    Args:
        listing_id: Listing ID
        s3_client: S3 client instance
    
    Returns:
        List of presigned image URLs (max 10)
    """
    try:
        sources = ['immowelt', 'kleinanzeigen']
        regions = ['Berlin', 'berlin']
        image_urls = []
        
        for source in sources:
            for region in regions:
                base_prefix = f"data/bronze/listings_images/files/source/{source}/region/{region}/local_date/"
                
                # Get date folders (limit to 5 most recent)
                date_folders = []
                all_files = s3_client.list_files(base_prefix, max_keys=100)
                for file_path in all_files:
                    if '/local_date/' in file_path:
                        parts = file_path.split('/local_date/')
                        if len(parts) > 1:
                            date_part = parts[1].split('/')[0]
                            if date_part and date_part not in date_folders:
                                date_folders.append(date_part)
                
                # Search in most recent date folders
                for date_folder in sorted(set(date_folders), reverse=True)[:3]:
                    file_prefix = f"{base_prefix}{date_folder}/{listing_id}__"
                    files = s3_client.list_files(file_prefix, max_keys=20)
                    
                    for file_path in files:
                        if file_path.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp')):
                            try:
                                presigned_url = s3_client.get_presigned_url(file_path, expiration=3600 * 24 * 7)
                                image_urls.append(presigned_url)
                            except:
                                pass
                    
                    if image_urls:
                        return image_urls[:10]
        
        return image_urls[:10]
    except Exception as e:
        sys.stderr.write(f"Warning: Could not load images for {listing_id}: {e}\n")
        return []

