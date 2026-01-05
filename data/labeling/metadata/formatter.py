"""
Metadata formatting utilities for Label Studio display
Main formatter that orchestrates section formatters
"""
from typing import Dict, Optional, List
from data.labeling.metadata.formatters import (
    format_title_section,
    format_description_section,
    format_additional_info_section,
    format_pricing_section,
    format_property_details_section,
    format_location_section,
    format_contact_section,
    format_agency_section,
    format_metadata_section
)


def format_metadata_context(metadata: Dict, listing_id: Optional[str] = None) -> str:
    """
    Format metadata as structured context text (Mauritz-style format)
    
    Args:
        metadata: Listing metadata dict
        listing_id: Listing ID (used if metadata is empty)
    
    Returns:
        Formatted context string with organized sections
    """
    if not metadata or len(metadata) == 0:
        return f"ID: {listing_id or 'N/A'}\nMetadata: Not available"
    
    lines: List[str] = []
    listing_id = listing_id or metadata.get('listing_id') or metadata.get('id') or 'N/A'
    
    # Format each section
    sections = [
        format_title_section(metadata),
        format_description_section(metadata),
        format_additional_info_section(metadata),
        format_pricing_section(metadata),
        format_property_details_section(metadata),
        format_location_section(metadata),
        format_contact_section(metadata),
        format_agency_section(metadata),
        format_metadata_section(metadata, listing_id)
    ]
    
    # Combine sections with empty lines between
    for section in sections:
        if section:
            lines.extend(section)
            lines.append("")
    
    # Remove trailing empty line
    if lines and lines[-1] == "":
        lines.pop()
    
    return "\n".join(lines)

