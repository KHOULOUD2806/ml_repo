"""
Label Studio commands - Using Label Studio SDK
Based on: https://labelstud.io/guide/sdk
"""
from utils.logging_utils import setup_logger
from data.labeling.label_studio_client import LabelStudioClient
from data.labeling.xml_templates import (
    DUPLICATE_DETECTION_XML,
    load_xml_from_file
)

logger = setup_logger("cli", level="INFO")


def cmd_create_project(args):
    """Create a new Label Studio project with XML configuration"""
    client = LabelStudioClient()
    
    # Load XML configuration
    if args.xml_file:
        label_config = load_xml_from_file(args.xml_file)
    elif args.template == "duplicate_detection":
        label_config = DUPLICATE_DETECTION_XML
    else:
        raise ValueError(f"Unknown template: {args.template}. Use 'duplicate_detection' or provide --xml-file")
    
    project = client.create_project(
        title=args.title,
        label_config=label_config,
        description=args.description
    )
    
    logger.info(f"\n[OK] Project created successfully!")
    logger.info(f"  Project ID: {project['id']}")
    logger.info(f"  Title: {project['title']}")
    logger.info(f"\nNext steps:")
    logger.info(f"  1. Import tasks: python -m cli import-tasks {project['id']} <tasks_file.jsonl>")
    logger.info(f"  2. View project: {client.base_url}/projects/{project['id']}/")


def cmd_import_tasks(args):
    """Import tasks into a Label Studio project"""
    import json
    from pathlib import Path
    
    client = LabelStudioClient()
    
    # Load tasks from file
    tasks_file = Path(args.tasks_file)
    if tasks_file.suffix == '.jsonl':
        tasks = []
        with open(tasks_file, 'r') as f:
            for line in f:
                if line.strip():
                    tasks.append(json.loads(line))
    else:
        with open(tasks_file, 'r') as f:
            data = json.load(f)
            tasks = data if isinstance(data, list) else [data]
    
    # Format tasks for Label Studio
    formatted_tasks = []
    for task in tasks:
        formatted_tasks.append({"data": task})
    
    result = client.import_tasks(
        project_id=args.project_id,
        tasks=formatted_tasks
    )
    
    logger.info(f"\n[OK] Tasks imported successfully!")
    logger.info(f"  Project ID: {args.project_id}")
    logger.info(f"  Tasks imported: {result['tasks_imported']}")


def cmd_export_annotations(args):
    """Export annotations from a Label Studio project"""
    from pathlib import Path
    import json
    
    client = LabelStudioClient()
    
    annotations = client.export_annotations(
        project_id=args.project_id,
        export_type=args.format,
        download_all_tasks=args.all_tasks
    )
    
    # Save to file if output specified
    if args.output:
        output_path = Path(args.output)
        if output_path.suffix == '.jsonl':
            with open(output_path, 'w') as f:
                for ann in annotations:
                    f.write(json.dumps(ann) + '\n')
        else:
            with open(output_path, 'w') as f:
                json.dump(annotations, f, indent=2)
        
        logger.info(f"\n[OK] Annotations exported to: {args.output}")
    else:
        logger.info(f"\n[OK] Exported {len(annotations)} annotations")
        logger.info(f"  First annotation: {json.dumps(annotations[0] if annotations else {}, indent=2)}")


def cmd_list_projects(args):
    """List all Label Studio projects"""
    client = LabelStudioClient()
    
    projects = client.list_projects()
    
    if not projects:
        logger.info("No projects found")
        return
    
    logger.info("=" * 60)
    logger.info("Label Studio Projects")
    logger.info("=" * 60)
    
    for p in projects:
        logger.info(f"\nProject ID: {p['id']}")
        logger.info(f"  Title: {p['title']}")
        logger.info(f"  Description: {p.get('description', 'N/A')}")
        logger.info(f"  Tasks: {p.get('num_tasks', 'N/A')}")
        logger.info(f"  Annotations: {p.get('num_annotations', 'N/A')}")
        logger.info(f"  Created: {p.get('created_at', 'N/A')}")


def cmd_get_project(args):
    """Get information about a specific project"""
    client = LabelStudioClient()
    
    project = client.get_project(project_id=args.project_id)
    
    logger.info("=" * 60)
    logger.info(f"Project: {project['title']}")
    logger.info("=" * 60)
    logger.info(f"  ID: {project['id']}")
    logger.info(f"  Description: {project.get('description', 'N/A')}")
    logger.info(f"  Tasks: {project.get('num_tasks', 'N/A')}")
    logger.info(f"  Annotations: {project.get('num_annotations', 'N/A')}")
    logger.info(f"  Created: {project.get('created_at', 'N/A')}")
    logger.info(f"\n  View at: {client.base_url}/projects/{project['id']}/")


def cmd_import_label_studio(args):
    """Import Label Studio export to S3 (legacy - for file-based exports)"""
    from scripts.import_label_studio_export import import_to_s3
    
    s3_path = import_to_s3(
        args.export_file,
        args.project_type,
        args.schema_version,
        args.timestamp,
        args.s3_prefix
    )
    
    logger.info(f"\nLabel Studio import completed! S3 Path: {s3_path}")


def cmd_merge_label_studio(args):
    """Merge Label Studio export with dataset (legacy)"""
    from scripts.merge_label_studio_with_dataset import merge_and_save
    
    output_path = merge_and_save(
        args.label_studio_export,
        args.dataset_version,
        args.output_version,
        args.merge_strategy,
        args.s3_prefix
    )
    
    logger.info(f"\nMerge completed! Output: {output_path}")

