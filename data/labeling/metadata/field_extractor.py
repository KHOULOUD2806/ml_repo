"""
Field value extraction utilities
"""
from typing import Dict, Optional


def extract_field_value(metadata: Dict, field_path: str, listing_id: Optional[str] = None) -> str:
    """
    Extract field value from metadata using dot notation
    
    Args:
        metadata: Metadata dict
        field_path: Field path like 'areas.living_area_m2'
        listing_id: Listing ID (for fallback display)
    
    Returns:
        Field value as string, or "(not set)" if not found
    """
    if not metadata or len(metadata) == 0:
        return f"Metadata not available for listing {listing_id[:8]}..." if listing_id else "Metadata not available"
    
    try:
        parts = field_path.split('.')
        value = metadata
        
        for i, part in enumerate(parts):
            if isinstance(value, dict):
                value = value.get(part)
                if value is None:
                    # Try alternative field names
                    if i == len(parts) - 1:
                        value = _try_alternative_field(metadata, parts, part)
                    if value is None:
                        break
            else:
                return "(not set)"
        
        if value is None:
            return "(not set)"
        
        return _format_value(value)
    except Exception as e:
        return "(not set)"


def _try_alternative_field(metadata: Dict, parts: list, part: str) -> Optional:
    """Try to find alternative field names"""
    if part == 'usable_area_m2' and len(parts) > 1 and parts[0] == 'areas':
        areas_dict = metadata.get('areas', {})
        return areas_dict.get('living_area_m2') or areas_dict.get('area_floor_m2')
    elif part == 'monthly_rent' and len(parts) > 1 and parts[0] == 'pricing_rental':
        if 'pricing_rental' not in metadata and 'pricing_sale' in metadata:
            pricing_sale = metadata.get('pricing_sale', {})
            asking_price = pricing_sale.get('asking_price', {})
            if asking_price:
                return asking_price
    elif part == 'number_of_rooms' and len(parts) > 1 and parts[0] == 'rooms_layout':
        rooms_dict = metadata.get('rooms_layout', {})
        return rooms_dict.get('number_of_rooms') or rooms_dict.get('number_of_bedrooms')
    return None


def _format_value(value) -> str:
    """Format a value for display"""
    if isinstance(value, dict):
        if len(value) == 0:
            return "(not set)"
        if 'amount' in value and 'currency_id' in value:
            return f"{value.get('amount')} {value.get('currency_id', '')}".strip()
        # For nested dicts, show key-value pairs in readable format
        items = list(value.items())[:10]  # Show more items
        summary = ", ".join([f"{k}: {v}" for k, v in items if v is not None and v != ""])
        if len(value) > 10:
            summary += f" ... ({len(value)} total keys)"
        return summary if summary else "(not set)"
    elif isinstance(value, list):
        if len(value) == 0:
            return "(not set)"
        items_str = ", ".join([str(v) for v in value[:10] if v is not None])
        if len(value) > 10:
            items_str += f" ... ({len(value)} total)"
        return items_str if items_str else "(not set)"
    elif value == "" or value == "unknown":
        return "(not set)"
    else:
        return str(value)

