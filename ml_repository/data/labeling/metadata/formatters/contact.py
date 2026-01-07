"""
Contact section formatter
"""
from typing import Dict, List


def format_contact_section(metadata: Dict) -> List[str]:
    """
    Format contact section
    
    Returns:
        List of lines for contact section
    """
    lines: List[str] = []
    contact_info = []
    
    agency = metadata.get('agency', {})
    contact_person = metadata.get('contact_person')
    if not contact_person and isinstance(agency, dict):
        contact_person = agency.get('name')
    
    company = metadata.get('company')
    if not company and isinstance(agency, dict):
        company = agency.get('name')
    
    if contact_person:
        contact_info.append(f"Contact Person: {contact_person}")
    if company:
        contact_info.append(f"Company: {company}")
    
    if contact_info:
        lines.append("CONTACT:")
        lines.extend(contact_info)
    
    return lines

