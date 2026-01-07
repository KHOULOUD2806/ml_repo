"""
Next steps suggestions
"""
from typing import Dict
from utils.logging_utils import setup_logger

logger = setup_logger("check_repo", level="INFO")


def suggest_next_steps(results: Dict):
    """Suggest next steps"""
    logger.info("\n" + "=" * 60)
    logger.info("RECOMMENDED NEXT STEPS")
    logger.info("=" * 60)
    
    suggestions = []
    
    if "train_with_s3.py" not in [s.split("/")[-1] for s in results["scripts"]["existing"]]:
        suggestions.append({
            "priority": "HIGH",
            "task": "Create training script for S3",
            "details": [
                "Script that loads data from iDrive S3",
                "Saves training runs to S3",
                "Manages metrics and models in S3"
            ]
        })
    
    suggestions.append({
        "priority": "MEDIUM",
        "task": "Create run management system",
        "details": [
            "RunManager class to manage runs",
            "Save config, metrics, predictions",
            "Compare between runs"
        ]
    })
    
    suggestions.append({
        "priority": "MEDIUM",
        "task": "Improve documentation",
        "details": [
            "README with installation instructions",
            "Script usage guide",
            "iDrive S3 structure documentation"
        ]
    })
    
    for i, suggestion in enumerate(suggestions, 1):
        priority_icon = {
            "HIGH": "[!!!]",
            "MEDIUM": "[!!]",
            "LOW": "[!]"
        }.get(suggestion["priority"], "[?]")
        
        logger.info(f"\n{i}. {priority_icon} {suggestion['task']}")
        for detail in suggestion["details"]:
            logger.info(f"   - {detail}")

