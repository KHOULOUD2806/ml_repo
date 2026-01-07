"""
Label Studio Client - Integration with Label Studio SDK v2.0
Based on: https://api.labelstud.io/api-reference/introduction/getting-started
"""
from typing import List, Dict, Optional
from pathlib import Path
import os
import requests
from label_studio_sdk import LabelStudio
from label_studio_sdk.core.api_error import ApiError
from utils.logging_utils import setup_logger

logger = setup_logger("label_studio_client", level="INFO")


class LabelStudioClient:
    """Client for Label Studio API using Python SDK v2.0"""
    
    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None, timeout: Optional[int] = None):
        """
        Initialize Label Studio client
        
        Args:
            base_url: Label Studio URL (without trailing slash)
            api_key: Access token/API key
            timeout: Request timeout in seconds (default: 5)
        """
        self.base_url = base_url or os.getenv("LABEL_STUDIO_URL")
        self.api_key = api_key or os.getenv("LABEL_STUDIO_API_KEY")
        
        if not self.base_url:
            raise ValueError("Label Studio URL must be provided via base_url or LABEL_STUDIO_URL env var")
        if not self.api_key:
            raise ValueError("Label Studio API key must be provided via api_key or LABEL_STUDIO_API_KEY env var")
        
        # Remove trailing slash as per documentation
        self.base_url = self.base_url.rstrip('/')
        
        # Validate URL format
        if not (self.base_url.startswith('http://') or self.base_url.startswith('https://')):
            raise ValueError("LABEL_STUDIO_URL must start with http:// or https://")
        
        # Initialize client with optional timeout
        client_kwargs = {
            "base_url": self.base_url,
            "api_key": self.api_key
        }
        if timeout:
            client_kwargs["timeout"] = timeout
        
        self.client = LabelStudio(**client_kwargs)
        
        # Verify connection
        try:
            me = self.client.users.whoami()
            logger.info(f"Connected to Label Studio at {self.base_url}")
            logger.info(f"  User: {me.username} ({me.email})")
        except ApiError as e:
            logger.warning(f"Could not verify connection (API Error): {e}")
            logger.info(f"Connected to Label Studio at {self.base_url} (connection not verified)")
        except Exception as e:
            logger.warning(f"Could not verify connection: {e}")
            logger.info(f"Connected to Label Studio at {self.base_url} (connection not verified)")
    
    def create_project(self, title: str, label_config: str, description: Optional[str] = None) -> Dict:
        """Create a new Label Studio project with XML configuration"""
        logger.info(f"Creating Label Studio project: {title}")
        
        try:
            project = self.client.projects.create(
                title=title,
                label_config=label_config,
                description=description or ""
            )
            
            logger.info(f"  [OK] Project created: ID={project.id}, Title={project.title}")
            return {
                "id": project.id,
                "title": project.title,
                "description": project.description,
                "label_config": project.label_config
            }
        except ApiError as e:
            logger.error(f"Failed to create project (API Error): {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to create project: {e}")
            raise
    
    def create_project_from_xml_file(self, title: str, xml_file: str, description: Optional[str] = None) -> Dict:
        """Create project from XML file"""
        xml_path = Path(xml_file)
        if not xml_path.exists():
            raise FileNotFoundError(f"XML file not found: {xml_file}")
        
        with open(xml_path, 'r', encoding='utf-8') as f:
            label_config = f.read()
        
        return self.create_project(title, label_config, description)
    
    def import_tasks(self, project_id: int, tasks: List[Dict], preannotations: Optional[List[Dict]] = None) -> Dict:
        """Import tasks into a Label Studio project"""
        logger.info(f"Importing {len(tasks)} tasks to project {project_id}")
        
        try:
            project = self.client.projects.get(id=project_id)
            
            # SDK v2.0: Use import_tasks method on project
            # Try different methods for SDK v2.0 compatibility
            try:
                # Method 1: Direct import_tasks (if available)
                import_result = project.import_tasks(tasks)
            except AttributeError:
                # Method 2: Use tasks.create for each task
                import_result = []
                for task in tasks:
                    created = self.client.tasks.create(project=project_id, data=task.get('data', task))
                    import_result.append(created)
            
            logger.info(f"  [OK] Imported {len(tasks)} tasks")
            
            return {
                "project_id": project_id,
                "tasks_imported": len(tasks),
                "result": import_result
            }
        except ApiError as e:
            logger.error(f"Failed to import tasks (API Error): {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to import tasks: {e}")
            raise
    
    def export_annotations(self, project_id: int, export_type: str = "JSON", download_all_tasks: bool = True) -> List[Dict]:
        """Export annotations from a Label Studio project"""
        logger.info(f"Exporting annotations from project {project_id}")
        
        try:
            project = self.client.projects.get(id=project_id)
            
            # SDK v2.0: Get tasks with annotations
            # Use tasks.list() to get all tasks with their annotations
            all_tasks = []
            
            # Get tasks from the project
            tasks = self.client.tasks.list(project=project_id)
            
            for task in tasks:
                task_data = {
                    "id": task.id,
                    "data": task.data,
                    "annotations": []
                }
                
                # Get annotations for this task
                if hasattr(task, 'annotations') and task.annotations:
                    for ann in task.annotations:
                        task_data["annotations"].append({
                            "id": ann.id if hasattr(ann, 'id') else None,
                            "result": ann.result if hasattr(ann, 'result') else [],
                            "created_at": ann.created_at if hasattr(ann, 'created_at') else None
                        })
                
                if download_all_tasks or task_data["annotations"]:
                    all_tasks.append(task_data)
            
            logger.info(f"  [OK] Exported {len(all_tasks)} task(s)")
            return all_tasks
        except ApiError as e:
            logger.error(f"Failed to export annotations (API Error): {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to export annotations: {e}")
            raise
    
    def list_projects(self) -> List[Dict]:
        """List all Label Studio projects"""
        try:
            projects = self.client.projects.list()
            
            return [
                {
                    "id": p.id,
                    "title": p.title,
                    "description": p.description,
                    "created_at": p.created_at,
                    "num_tasks": getattr(p, 'task_number', None),
                    "num_annotations": getattr(p, 'annotations_number', None)
                }
                for p in projects
            ]
        except ApiError as e:
            logger.error(f"Failed to list projects (API Error): {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to list projects: {e}")
            raise
    
    def get_project(self, project_id: int) -> Dict:
        """Get project information"""
        try:
            project = self.client.projects.get(id=project_id)
            
            return {
                "id": project.id,
                "title": project.title,
                "description": project.description,
                "label_config": project.label_config,
                "created_at": project.created_at,
                "num_tasks": getattr(project, 'task_number', None),
                "num_annotations": getattr(project, 'annotations_number', None)
            }
        except ApiError as e:
            logger.error(f"Failed to get project (API Error): {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to get project: {e}")
            raise
    
    def update_project_template(self, project_id: int, label_config: str) -> Dict:
        """Update project label configuration (template XML)"""
        logger.info(f"Updating template for project {project_id}")
        
        try:
            # Use SDK's internal HTTP client for authentication
            # Get the project first
            project = self.client.projects.get(id=project_id)
            
            # Use the SDK's update method if available, otherwise use direct API
            try:
                # Try using the SDK's update method
                updated = self.client.projects.update(
                    id=project_id,
                    label_config=label_config
                )
                project = updated
            except (AttributeError, TypeError):
                # Fallback: Use requests with SDK's session/auth
                url = f"{self.base_url}/api/projects/{project_id}/"
                # Use the SDK's session which has proper auth
                session = self.client._session if hasattr(self.client, '_session') else None
                if session:
                    response = session.patch(url, json={"label_config": label_config})
                    response.raise_for_status()
                else:
                    # Last resort: direct request with proper auth header
                    headers = {
                        "Authorization": f"Token {self.api_key}",
                        "Content-Type": "application/json"
                    }
                    response = requests.patch(url, json={"label_config": label_config}, headers=headers)
                    response.raise_for_status()
                
                # Get updated project
                project = self.client.projects.get(id=project_id)
            
            logger.info(f"  [OK] Template updated successfully")
            return {
                "id": project.id,
                "title": project.title,
                "label_config": project.label_config
            }
        except ApiError as e:
            logger.error(f"Failed to update template (API Error): {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to update template: {e}")
            raise

