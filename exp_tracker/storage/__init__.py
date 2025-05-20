"""
Storage package for artifact management.
"""
import os
from typing import Optional

from .base import StorageBackend
from .local import LocalStorage
from .s3 import S3Storage


def get_storage_backend(
    storage_type: Optional[str] = None,
    **kwargs
) -> StorageBackend:
    """
    Factory function to get storage backend.

    Args:
        storage_type: Type of storage ("local", "s3"), defaults to env var or "local"
        **kwargs: Additional arguments for the storage backend

    Returns:
        StorageBackend instance

    Environment variables:
        STORAGE_TYPE: Storage type (local or s3)
        STORAGE_PATH: Path for local storage
        S3_BUCKET: S3 bucket name
        S3_PREFIX: S3 key prefix
        AWS_ACCESS_KEY_ID: AWS access key
        AWS_SECRET_ACCESS_KEY: AWS secret key
        AWS_REGION: AWS region
        S3_ENDPOINT_URL: Custom S3 endpoint
    """
    storage_type = storage_type or os.getenv("STORAGE_TYPE", "local")

    if storage_type == "local":
        base_path = kwargs.get("base_path") or os.getenv("STORAGE_PATH", "./artifacts")
        return LocalStorage(base_path=base_path)

    elif storage_type == "s3":
        bucket = kwargs.get("bucket") or os.getenv("S3_BUCKET")
        if not bucket:
            raise ValueError("S3 bucket must be specified via bucket argument or S3_BUCKET env var")

        return S3Storage(
            bucket=bucket,
            prefix=kwargs.get("prefix", os.getenv("S3_PREFIX", "")),
            aws_access_key_id=kwargs.get("aws_access_key_id", os.getenv("AWS_ACCESS_KEY_ID")),
            aws_secret_access_key=kwargs.get("aws_secret_access_key", os.getenv("AWS_SECRET_ACCESS_KEY")),
            region_name=kwargs.get("region_name", os.getenv("AWS_REGION")),
            endpoint_url=kwargs.get("endpoint_url", os.getenv("S3_ENDPOINT_URL"))
        )

    else:
        raise ValueError(f"Unknown storage type: {storage_type}")


__all__ = [
    "StorageBackend",
    "LocalStorage",
    "S3Storage",
    "get_storage_backend",
]
