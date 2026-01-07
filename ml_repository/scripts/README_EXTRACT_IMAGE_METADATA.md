# Extract Image Metadata from Database

This script extracts listing image metadata from the PostgreSQL database (Supabase).

## Setup

1. **Create `.env` file** in `ml_repository/` directory:
   ```
   DATABASE_URL=postgresql://postgres.dybhdzquvjwipfhhtgcv:XYO2Yvov7JQtmaeF@aws-1-eu-north-1.pooler.supabase.com:5432/postgres
   ```

2. **Install dependencies** (if not already installed):
   ```bash
   pip install psycopg2-binary sqlalchemy python-dotenv
   ```

## Usage

### Basic extraction (all listings):
```bash
python scripts/extract_image_metadata_from_db.py --output output.jsonl
```

### Extract with limit:
```bash
python scripts/extract_image_metadata_from_db.py --output output.jsonl --limit 1000
```

### Filter by marketplace:
```bash
python scripts/extract_image_metadata_from_db.py --output output.jsonl --marketplace immowelt
```

### Include structured metadata:
```bash
python scripts/extract_image_metadata_from_db.py --output output.jsonl --include-metadata
```

### Output as JSON (instead of JSONL):
```bash
python scripts/extract_image_metadata_from_db.py --output output.json --format json
```

## Output Format

Each line (JSONL) or item (JSON) contains:
- `listing_id`: Platform ID (e.g., from immowelt)
- `snapshot_id`: Database snapshot UUID
- `marketplace`: Marketplace name
- `snapshot_created_at`: Timestamp
- `images`: Array of image objects with:
  - `image_url`: Image URL
  - `caption`: Optional caption
  - `is_primary`: Boolean
  - `is_floorplan`: Boolean
- `num_images`: Total number of images
- `has_primary_image`: Boolean
- `has_floorplan`: Boolean
- `raw_scrape_data`: Raw scraped data (if available)
- `structured_metadata`: Structured metadata from real_estate_records (if --include-metadata)

## Notes

- The script connects to Supabase PostgreSQL database
- Images are grouped by listing snapshot
- Use `--limit` for testing with small datasets
- Use `--offset` for pagination when processing large datasets

