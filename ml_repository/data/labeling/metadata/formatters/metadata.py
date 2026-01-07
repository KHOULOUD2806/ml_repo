"""
Metadata section formatter
"""
from typing import Dict, List, Optional


def format_metadata_section(metadata: Dict, listing_id: str) -> List[str]:
    """
    Format metadata section
    
    Args:
        metadata: Listing metadata dict
        listing_id: Listing ID
    
    Returns:
        List of lines for metadata section
    """
    lines: List[str] = []
    
    lines.append("METADATA:")
    lines.append(f"ID: {listing_id}")
    
    scraped_at = metadata.get('scraped_at') or metadata.get('created_at')
    if scraped_at:
        lines.append(f"Scraped At: {scraped_at}")
    
    return lines

