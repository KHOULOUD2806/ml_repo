"""
Description section formatter
"""
from typing import Dict, List


def format_description_section(metadata: Dict) -> List[str]:
    """
    Format description section
    
    Returns:
        List of lines for description section
    """
    lines: List[str] = []
    
    long_desc = metadata.get('long_description_text', '')
    short_desc = metadata.get('short_description_text', '')
    
    if long_desc or short_desc:
        lines.append("DESCRIPTION:")
        if short_desc:
            lines.append(short_desc)
        if long_desc:
            if short_desc:
                lines.append("")
            lines.append(long_desc)
    
    return lines

