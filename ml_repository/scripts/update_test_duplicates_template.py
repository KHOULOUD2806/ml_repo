#!/usr/bin/env python3
"""
Script to update test_duplicates project template XML in Label Studio
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.labeling.label_studio_client import LabelStudioClient
from data.labeling.xml_templates import DUPLICATE_DETECTION_XML
from data.labeling.constants import DEFAULT_DUPLICATE_DETECTION_PROJECT_ID, DUPLICATE_DETECTION_PROJECT_NAME

# Configuration - Same as setup_label_studio_simple.py
LABEL_STUDIO_URL = os.getenv("LABEL_STUDIO_URL", "http://label-studio.roam-ai-internal.com")
LABEL_STUDIO_API_KEY = os.getenv("LABEL_STUDIO_API_KEY", 
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ0b2tlbl90eXBlIjoicmVmcmVzaCIsImV4cCI6ODA3Mzg1NjM2MCwiaWF0IjoxNzY2NjU2MzYwLCJqdGkiOiJhNWRkZDVjODkyYmE0ODM1YTQwMjkyNTE4NDJmYjE2NiIsInVzZXJfaWQiOjN9.8mKvn2F5OX8yE0rym-SU5gWO6ZzERP_bdwdDtYYc-9E")

if not LABEL_STUDIO_URL or not LABEL_STUDIO_API_KEY:
    sys.stderr.write("=" * 60 + "\n")
    sys.stderr.write("ERROR: LABEL_STUDIO configuration missing\n")
    sys.stderr.write("=" * 60 + "\n")
    sys.stderr.write("\nSet environment variables:\n")
    sys.stderr.write("  $env:LABEL_STUDIO_URL='http://label-studio.roam-ai-internal.com'\n")
    sys.stderr.write("  $env:LABEL_STUDIO_API_KEY='your-token'\n")
    sys.exit(1)


def find_and_update_project(project_name: str = None, project_id: int = None):
    """Find project by name or ID and update its template"""
    sys.stderr.write("=" * 60 + "\n")
    sys.stderr.write(f"UPDATE PROJECT TEMPLATE\n")
    sys.stderr.write("=" * 60 + "\n")
    
    try:
        client = LabelStudioClient(
            base_url=LABEL_STUDIO_URL,
            api_key=LABEL_STUDIO_API_KEY
        )
        
        # Use project_id if provided, otherwise search by name
        if project_id:
            sys.stderr.write(f"\n[1] Using project ID: {project_id}...\n")
            target_project = client.get_project(project_id)
            project_id = target_project['id']
            sys.stderr.write(f"  ✓ Found project: ID={project_id}, Title={target_project.get('title')}\n")
        else:
            # List all projects and search
            search_name = project_name or "testduplicates"
            sys.stderr.write(f"\n[1] Searching for project '{search_name}'...\n")
            projects = client.list_projects()
            
            target_project = None
            for p in projects:
                if search_name.lower() in p.get('title', '').lower():
                    target_project = p
                    break
            
            if not target_project:
                sys.stderr.write(f"  ✗ Project '{search_name}' not found\n")
                sys.stderr.write(f"\nAvailable projects:\n")
                for p in projects[:10]:
                    sys.stderr.write(f"  - ID: {p['id']}, Title: {p.get('title', 'N/A')}\n")
                sys.exit(1)
            
            project_id = target_project['id']
            sys.stderr.write(f"  ✓ Found project: ID={project_id}, Title={target_project.get('title')}\n")
        
        # Update template
        sys.stderr.write(f"\n[2] Updating template XML...\n")
        result = client.update_project_template(project_id, DUPLICATE_DETECTION_XML)
        
        sys.stderr.write(f"  ✓ Template updated successfully\n")
        sys.stderr.write(f"\n[3] Project updated:\n")
        sys.stderr.write(f"  ID: {result['id']}\n")
        sys.stderr.write(f"  Title: {result['title']}\n")
        sys.stderr.write(f"\n[4] View project:\n")
        sys.stderr.write(f"  {LABEL_STUDIO_URL}/projects/{project_id}/\n")
        sys.stderr.write(f"\n[5] Settings:\n")
        sys.stderr.write(f"  {LABEL_STUDIO_URL}/projects/{project_id}/settings\n")
        
    except Exception as e:
        sys.stderr.write(f"\nERROR: {e}\n")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    project_id = None
    project_name = None
    
    if len(sys.argv) > 1:
        # Try to parse as integer (project ID)
        try:
            project_id = int(sys.argv[1])
        except ValueError:
            # If not integer, use as project name
            project_name = sys.argv[1]
    
    # Default: use default duplicate detection project
    if not project_id and not project_name:
        project_id = DEFAULT_DUPLICATE_DETECTION_PROJECT_ID
        project_name = DUPLICATE_DETECTION_PROJECT_NAME
    
    find_and_update_project(project_name=project_name, project_id=project_id)

