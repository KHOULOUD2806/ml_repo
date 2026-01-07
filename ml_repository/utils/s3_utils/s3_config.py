"""
S3 configuration loading
"""
import os
from typing import Optional, Tuple


def load_s3_config(
    endpoint_url: Optional[str] = None,
    access_key_id: Optional[str] = None,
    secret_access_key: Optional[str] = None,
    bucket: Optional[str] = None
) -> Tuple[str, str, str, str]:
    """Load S3 configuration from config file or env vars"""
    try:
        import sys
        from pathlib import Path
        workspace_root = Path(__file__).parent.parent.parent
        if str(workspace_root) not in sys.path:
            sys.path.insert(0, str(workspace_root))
        import importlib.util
        config_path = workspace_root / "src" / "config.py"
        spec = importlib.util.spec_from_file_location("config", config_path)
        config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_module)
        s3_config = config_module.config.s3
        return (
            endpoint_url or s3_config.endpoint_url,
            access_key_id or s3_config.access_key_id,
            secret_access_key or s3_config.secret_access_key,
            bucket or s3_config.bucket
        )
    except Exception:
        return (
            endpoint_url or os.getenv("ENDPOINT_URL", "https://p3i6.fra.idrivee2-26.com"),
            access_key_id or os.getenv("ACCESS_KEY_ID", "8WnCTirsh2NuPPqf9U0c"),
            secret_access_key or os.getenv("SECRET_ACCESS_KEY", "zF798XMXcQouOJI51EQadAXO9FeOrKjNC0iqGu1x"),
            bucket or os.getenv("S3_BUCKET", "vone-staging")
        )

