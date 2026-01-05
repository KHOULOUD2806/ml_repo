"""
Pricing section formatter
"""
from typing import Dict, List


def format_pricing_section(metadata: Dict) -> List[str]:
    """
    Format pricing section
    
    Returns:
        List of lines for pricing section
    """
    lines: List[str] = []
    pricing_info = []
    
    # Sale price
    pricing_sale = metadata.get('pricing_sale', {})
    if pricing_sale and isinstance(pricing_sale, dict):
        asking_price = pricing_sale.get('asking_price', {})
        if asking_price and isinstance(asking_price, dict):
            amount = asking_price.get('amount')
            currency = asking_price.get('currency_id', 'EUR')
            if amount:
                pricing_info.append(f"Price: {amount} {currency}")
    
    # Rental price
    pricing_rental = metadata.get('pricing_rental', {})
    if pricing_rental and isinstance(pricing_rental, dict):
        monthly_rent = pricing_rental.get('monthly_rent', {})
        if monthly_rent and isinstance(monthly_rent, dict):
            amount = monthly_rent.get('amount')
            currency = monthly_rent.get('currency_id', 'EUR')
            if amount:
                pricing_info.append(f"Monthly Rent: {amount} {currency}")
    
    if pricing_info:
        lines.append("PRICING:")
        lines.extend(pricing_info)
    
    return lines

