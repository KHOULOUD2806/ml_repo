#!/usr/bin/env python3
"""
Quick test script to verify database connection
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    print("[ERROR] DATABASE_URL not found in .env file")
    print("Please create ml_repository/.env with:")
    print("DATABASE_URL=postgresql://postgres.dybhdzquvjwipfhhtgcv:XYO2Yvov7JQtmaeF@aws-1-eu-north-1.pooler.supabase.com:5432/postgres")
    sys.exit(1)

print("=" * 60)
print("Testing Database Connection")
print("=" * 60)
print(f"Database URL: {DATABASE_URL.split('@')[1] if '@' in DATABASE_URL else 'Connected'}")
print()

try:
    engine = create_engine(DATABASE_URL, pool_pre_ping=True)
    
    with engine.connect() as conn:
        # Test basic connection
        result = conn.execute(text("SELECT 1 as test"))
        row = result.fetchone()
        print("[OK] Basic connection: OK")
        
        # Test if tables exist
        result = conn.execute(text("""
            SELECT table_name 
            FROM information_schema.tables 
            WHERE table_schema = 'public' 
            AND table_name IN ('listing_snapshots', 'listing_images', 'real_estate_records')
            ORDER BY table_name
        """))
        tables = [row[0] for row in result.fetchall()]
        print(f"[OK] Tables found: {', '.join(tables) if tables else 'None'}")
        
        # Count snapshots
        result = conn.execute(text("SELECT COUNT(*) FROM listing_snapshots"))
        snapshot_count = result.fetchone()[0]
        print(f"[OK] Total listing snapshots: {snapshot_count}")
        
        # Count images
        result = conn.execute(text("SELECT COUNT(*) FROM listing_images"))
        image_count = result.fetchone()[0]
        print(f"[OK] Total images: {image_count}")
        
        # Count snapshots with images
        result = conn.execute(text("""
            SELECT COUNT(DISTINCT ls.id) 
            FROM listing_snapshots ls
            INNER JOIN listing_images li ON ls.id = li.listing_snapshot_id
        """))
        snapshots_with_images = result.fetchone()[0]
        print(f"[OK] Snapshots with images: {snapshots_with_images}")
        
        print()
        print("=" * 60)
        print("[OK] Database connection successful!")
        print("=" * 60)
        
except Exception as e:
    print(f"[ERROR] {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

