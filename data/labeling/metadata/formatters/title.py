"""
Title section formatter
"""
from typing import Dict, List, Optional


def format_title_section(metadata: Dict) -> List[str]:
    """
    Format title and type section
    
    Returns:
        List of lines for title section
    """
    lines: List[str] = []
    
    title = metadata.get('title', '')
    property_type = metadata.get('property_type_id', '')
    purchase_type = metadata.get('purchase_type', '')
    source = metadata.get('source', metadata.get('content_language', ''))
    
    if title:
        lines.append(f"=== {title} ===")
    else:
        lines.append("=== Property Listing ===")
    
    type_parts = []
    if property_type:
        if '111' in str(property_type):
            type_parts.append("House")
        elif '112' in str(property_type):
            type_parts.append("Apartment")
        elif '113' in str(property_type):
            type_parts.append("Flat")
        else:
            type_parts.append(f"Type: {property_type}")
    
    if purchase_type:
        type_parts.append(f"Purchase Type: {purchase_type}")
    elif metadata.get('available_for_sale'):
        type_parts.append("Purchase Type: Sale")
    elif metadata.get('available_for_rent'):
        type_parts.append("Purchase Type: Rent")
    
    if source:
        type_parts.append(f"Source: {source}")
    
    if type_parts:
        lines.append(f"Type: {' | '.join(type_parts)}")
    
    return lines

