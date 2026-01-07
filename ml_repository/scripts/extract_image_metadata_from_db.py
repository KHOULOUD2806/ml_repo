#!/usr/bin/env python3
"""
Extract image metadata from PostgreSQL database (Supabase)

Usage:
    python scripts/extract_image_metadata_from_db.py --output output.jsonl --limit 100
"""
import sys
import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL not set in .env file")


def extract_snapshots_with_images(limit: Optional[int] = None, marketplace: Optional[str] = None) -> List[Dict]:
    """Extract listing snapshots with images from database"""
    engine = create_engine(DATABASE_URL, pool_pre_ping=True)
    
    query = """
    SELECT 
        ls.id as snapshot_id,
        ls.on_platform_id,
        ls.created_at as snapshot_created_at,
        ls.raw_scrape_data,
        m.name as marketplace_name,
        li.image_url,
        li.caption,
        li.is_primary,
        li.is_floorplan
    FROM listing_snapshots ls
    LEFT JOIN marketplaces m ON ls.marketplace_id = m.id
    INNER JOIN listing_images li ON ls.id = li.listing_snapshot_id
    WHERE li.image_url IS NOT NULL
    """
    
    params = {}
    if marketplace:
        query += " AND m.name = :marketplace"
        params['marketplace'] = marketplace
    
    query += " ORDER BY ls.created_at DESC, li.is_primary DESC"
    if limit:
        query += " LIMIT :limit"
        params['limit'] = limit
    
    with engine.connect() as conn:
        rows = conn.execute(text(query), params).fetchall()
    
    # Group by snapshot
    snapshots = {}
    for row in rows:
        sid = str(row.snapshot_id)
        if sid not in snapshots:
            snapshots[sid] = {
                'listing_id': row.on_platform_id,
                'snapshot_id': sid,
                'marketplace': row.marketplace_name,
                'snapshot_created_at': row.snapshot_created_at.isoformat() if row.snapshot_created_at else None,
                'raw_scrape_data': row.raw_scrape_data,
                'images': []
            }
        
        if row.image_url:
            snapshots[sid]['images'].append({
                'image_url': row.image_url,
                'caption': row.caption,
                'is_primary': row.is_primary,
                'is_floorplan': row.is_floorplan
            })
    
    return list(snapshots.values())


def main():
    parser = argparse.ArgumentParser(description='Extract image metadata from database')
    parser.add_argument('--output', required=True, help='Output file path')
    parser.add_argument('--limit', type=int, help='Max number of listings')
    parser.add_argument('--marketplace', help='Filter by marketplace (e.g., immowelt)')
    parser.add_argument('--format', choices=['json', 'jsonl'], default='jsonl')
    
    args = parser.parse_args()
    
    print(f"Extracting listings (limit: {args.limit or 'all'}, marketplace: {args.marketplace or 'all'})...")
    
    snapshots = extract_snapshots_with_images(args.limit, args.marketplace)
    
    # Add stats
    for s in snapshots:
        s['num_images'] = len(s['images'])
        s['has_primary'] = any(img['is_primary'] for img in s['images'])
    
    # Save
    output_file = Path(args.output)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    if args.format == 'jsonl':
        with open(output_file, 'w', encoding='utf-8') as f:
            for item in snapshots:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
    else:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(snapshots, f, ensure_ascii=False, indent=2)
    
    total_images = sum(len(s['images']) for s in snapshots)
    print(f"[OK] Saved {len(snapshots)} listings ({total_images} images) to {output_file}")


if __name__ == '__main__':
    main()
