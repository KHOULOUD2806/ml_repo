"""
Property details section formatter
"""
from typing import Dict, List


def format_property_details_section(metadata: Dict) -> List[str]:
    """
    Format property details section
    
    Returns:
        List of lines for property details section
    """
    lines: List[str] = []
    property_details = []
    
    areas = metadata.get('areas', {})
    if areas and isinstance(areas, dict):
        living_area = areas.get('living_area_m2')
        if living_area:
            property_details.append(f"Living Area: {living_area} m²")
        
        plot_area = areas.get('area_land_m2') or areas.get('plot_area_m2')
        if plot_area:
            property_details.append(f"Plot Area: {plot_area} m²")
    
    building = metadata.get('building_structure', {})
    build_year = metadata.get('construction_history', {}).get('build_year', {}) if isinstance(metadata.get('construction_history'), dict) else None
    if not build_year:
        build_year = building.get('build_year') if isinstance(building, dict) else None
    if build_year:
        property_details.append(f"Construction Year: {build_year}")
    
    if property_details:
        lines.append("PROPERTY DETAILS:")
        lines.extend(property_details)
    
    return lines

