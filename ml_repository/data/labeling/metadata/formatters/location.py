"""
Location section formatter
"""
from typing import Dict, List


def format_location_section(metadata: Dict) -> List[str]:
    """
    Format location section
    
    Returns:
        List of lines for location section
    """
    lines: List[str] = []
    address_info = []
    
    address_struct = metadata.get('address_struct', {})
    if address_struct and isinstance(address_struct, dict):
        street = address_struct.get('street')
        city = address_struct.get('city')
        postal_code = address_struct.get('postal_code')
        region = address_struct.get('state_region')
        
        if street or city or postal_code:
            address_parts = []
            if street:
                address_parts.append(street)
            if city:
                if postal_code:
                    address_parts.append(f"{city}({postal_code})")
                else:
                    address_parts.append(city)
            elif postal_code:
                address_parts.append(postal_code)
            
            if address_parts:
                address_info.append(f"Address: {', '.join(address_parts)}")
        
        if street:
            address_info.append(f"Street: {street}")
        if city:
            address_info.append(f"City: {city}")
        if postal_code:
            address_info.append(f"Postal Code: {postal_code}")
        if region:
            address_info.append(f"Region: {region}")
    else:
        # Fallback to simple address field
        address = metadata.get('address', '')
        if address:
            address_info.append(f"Address: {address}")
    
    if address_info:
        lines.append("LOCATION:")
        lines.extend(address_info)
    
    return lines

