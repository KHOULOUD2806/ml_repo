"""
Label Studio export parser
"""
import json
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
from utils.logging_utils import setup_logger

logger = setup_logger("import_label_studio", level="INFO")


def _extract_text_id(entry: Dict) -> Optional[str]:
    """Extract text_id from entry"""
    if 'data' in entry:
        return entry['data'].get('text_id') or entry['data'].get('id')
    elif 'text_id' in entry:
        return entry['text_id']
    elif 'id' in entry:
        return str(entry['id'])
    
    # Try to generate from text hash
    text = None
    if 'data' in entry and 'text' in entry['data']:
        text = entry['data']['text']
    elif 'text' in entry:
        text = entry['text']
    
    if text:
        import hashlib
        return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]
    return None


def _extract_corrected_record(entry: Dict) -> Optional[Dict]:
    """Extract corrected_record from entry"""
    if 'annotations' in entry and len(entry['annotations']) > 0:
        annotation = entry['annotations'][0]
        if 'result' in annotation:
            for result_item in annotation['result']:
                if 'value' in result_item:
                    return result_item['value']
        elif isinstance(annotation.get('result'), dict):
            return annotation['result']
    elif 'corrected_record' in entry:
        return entry['corrected_record']
    elif 'data' in entry and 'real_estate_record' in entry['data']:
        return entry['data']['real_estate_record']
    return None


def _extract_annotator_id(entry: Dict) -> Optional[str]:
    """Extract annotator_id from entry"""
    if 'annotations' in entry and len(entry['annotations']) > 0:
        created_by = entry['annotations'][0].get('created_by', {})
        return created_by.get('username') or created_by.get('id')
    elif 'annotator_id' in entry:
        return entry['annotator_id']
    elif 'created_by' in entry:
        return entry['created_by'].get('username') or entry['created_by'].get('id')
    return None


def _extract_label_time(entry: Dict) -> str:
    """Extract label_time from entry"""
    if 'annotations' in entry and len(entry['annotations']) > 0:
        annotation = entry['annotations'][0]
        return annotation.get('created_at') or annotation.get('updated_at') or datetime.now().isoformat()
    elif 'label_time' in entry:
        return entry['label_time']
    elif 'created_at' in entry:
        return entry['created_at']
    return datetime.now().isoformat()


def parse_label_studio_export(
    export_file: str,
    project_type: str = "full_edit",
    schema_version: Optional[str] = None
) -> List[Dict]:
    """Parse Label Studio export file"""
    logger.info(f"Parsing Label Studio export: {export_file}")
    
    export_path = Path(export_file)
    if not export_path.exists():
        raise FileNotFoundError(f"Export file not found: {export_file}")
    
    is_jsonl = export_path.suffix == '.jsonl' or export_path.name.endswith('.jsonl')
    
    data = []
    if is_jsonl:
        with open(export_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
    else:
        with open(export_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if isinstance(data, dict) and 'data' in data:
                data = data['data']
            if isinstance(data, dict):
                data = [data]
    
    logger.info(f"  Found {len(data)} entries in export")
    
    labels = []
    for i, entry in enumerate(data):
        try:
            text_id = _extract_text_id(entry)
            if not text_id:
                logger.warning(f"  Entry {i}: No text_id found, skipping")
                continue
            
            corrected_record = _extract_corrected_record(entry)
            if not corrected_record:
                logger.warning(f"  Entry {i}: No corrected_record found, skipping")
                continue
            
            annotator_id = _extract_annotator_id(entry)
            label_time = _extract_label_time(entry)
            
            final_schema_version = schema_version
            if not final_schema_version:
                if isinstance(corrected_record, dict) and 'schema_version' in corrected_record:
                    final_schema_version = corrected_record['schema_version']
                elif 'schema_version' in entry:
                    final_schema_version = entry['schema_version']
                else:
                    final_schema_version = "v1"
                    logger.warning(f"  Entry {i}: No schema_version found, using default 'v1'")
            
            label = {
                "text_id": str(text_id),
                "corrected_record": corrected_record,
                "annotator_id": str(annotator_id) if annotator_id else "unknown",
                "schema_version": final_schema_version,
                "project_type": project_type,
                "label_time": label_time
            }
            
            labels.append(label)
        except Exception as e:
            logger.error(f"  Entry {i}: Error parsing entry: {e}")
            continue
    
    logger.info(f"  Successfully parsed {len(labels)} labels")
    return labels

