"""
Agency section formatter
"""
from typing import Dict, List


def format_agency_section(metadata: Dict) -> List[str]:
    """
    Format agency section
    
    Returns:
        List of lines for agency section
    """
    lines: List[str] = []
    agency_info = []
    
    agency = metadata.get('agency', {})
    if not agency or not isinstance(agency, dict):
        return lines
    
    agency_name = agency.get('name')
    agency_address = agency.get('address')
    agency_phone = agency.get('phone')
    agency_email = agency.get('email')
    
    if agency_name:
        agency_info.append(f"Agency: {agency_name}")
    if agency_address:
        agency_info.append(f"Address: {agency_address}")
    if agency_phone:
        agency_info.append(f"Phone: {agency_phone}")
    if agency_email:
        agency_info.append(f"Email: {agency_email}")
    
    if agency_info:
        lines.append("AGENCY:")
        lines.extend(agency_info)
    
    return lines

