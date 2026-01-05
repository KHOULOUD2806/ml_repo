"""
Additional information section formatter
"""
from typing import Dict, List


def format_additional_info_section(metadata: Dict) -> List[str]:
    """
    Format additional information section
    
    Returns:
        List of lines for additional information section
    """
    lines: List[str] = []
    additional_info = []
    
    # Building structure
    building = metadata.get('building_structure', {})
    if building and isinstance(building, dict):
        build_year = building.get('build_year') or metadata.get('construction_history', {}).get('build_year', {})
        if build_year:
            additional_info.append(f"Baujahr: {build_year}")
        
        floors = building.get('number_of_floors')
        if floors:
            additional_info.append(f"{floors} Etage(n)")
        
        attic = building.get('building_has_attic_level')
        if attic:
            additional_info.append("Dachgeschoß ausgebaut")
    
    # Areas
    areas = metadata.get('areas', {})
    if areas and isinstance(areas, dict):
        living_area = areas.get('living_area_m2')
        if living_area:
            additional_info.append(f"Wohnfläche: {living_area}m²")
        
        plot_area = areas.get('area_land_m2') or areas.get('plot_area_m2')
        if plot_area:
            additional_info.append(f"Grundstücksfläche: {plot_area}m²")
    
    # Rooms
    rooms = metadata.get('rooms_layout', {})
    if rooms and isinstance(rooms, dict):
        num_rooms = rooms.get('number_of_rooms') or rooms.get('number_of_bedrooms')
        if num_rooms:
            additional_info.append(f"{num_rooms} Zimmer")
    
    if additional_info:
        lines.append("ADDITIONAL INFORMATION:")
        lines.append(", ".join(additional_info))
    
    return lines

