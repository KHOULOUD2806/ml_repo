#!/usr/bin/env python3
"""
Test Label Studio connection with provided access token
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.labeling.label_studio_client import LabelStudioClient
from utils.logging_utils import setup_logger

logger = setup_logger("test_label_studio", level="INFO")


def test_connection():
    """Test Label Studio connection"""
    logger.info("=" * 60)
    logger.info("Testing Label Studio Connection")
    logger.info("=" * 60)
    
    # Get URL and API key from environment or use defaults
    base_url = os.getenv("LABEL_STUDIO_URL")
    api_key = os.getenv("LABEL_STUDIO_API_KEY")
    
    if not base_url:
        logger.error("LABEL_STUDIO_URL not set. Please set it as environment variable.")
        logger.info("Example: export LABEL_STUDIO_URL='https://labelstudio.example.com'")
        return False
    
    if not api_key:
        logger.error("LABEL_STUDIO_API_KEY not set. Please set it as environment variable.")
        logger.info("Example: export LABEL_STUDIO_API_KEY='your-access-token'")
        return False
    
    try:
        client = LabelStudioClient(base_url=base_url, api_key=api_key)
        
        # Test listing projects
        logger.info("\n[1] Testing: List projects...")
        projects = client.list_projects()
        logger.info(f"  [OK] Found {len(projects)} project(s)")
        
        if projects:
            logger.info("\nProjects:")
            for p in projects[:5]:  # Show first 5
                logger.info(f"  - ID: {p['id']}, Title: {p['title']}")
        
        logger.info("\n" + "=" * 60)
        logger.info("Connection test successful!")
        logger.info("=" * 60)
        return True
        
    except Exception as e:
        logger.error(f"\n[FAIL] Connection test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_connection()
    sys.exit(0 if success else 1)

