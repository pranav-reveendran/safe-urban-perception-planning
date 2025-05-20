"""
S3 storage backend using boto3.
"""
import os
from pathlib import Path
from typing import BinaryIO, Optional

try:
    import boto3
    from botocore.exceptions import ClientError
    BOTO3_AVAILABLE = True
except ImportError:
    BOTO3_AVAILABLE = False

from .base import StorageBackend


class S3Storage(StorageBackend):
    """S3 storage backend."""

    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        region_name: Optional[str] = None,
        endpoint_url: Optional[str] = None
    ):
        """
        Initialize S3 storage.

        Args:
            bucket: S3 bucket name
            prefix: Prefix for all keys (e.g., "experiments/")
            aws_access_key_id: AWS access key (or use env var)
            aws_secret_access_key: AWS secret key (or use env var)
            region_name: AWS region (or use env var)
            endpoint_url: Custom endpoint URL (for S3-compatible services)
        """
        if not BOTO3_AVAILABLE:
            raise ImportError(
                "boto3 is required for S3 storage. "
                "Install it with: pip install boto3"
            )

        self.bucket = bucket
        self.prefix = prefix.rstrip("/")

        # Initialize S3 client
        session_kwargs = {}
        if aws_access_key_id:
            session_kwargs["aws_access_key_id"] = aws_access_key_id
        if aws_secret_access_key:
            session_kwargs["aws_secret_access_key"] = aws_secret_access_key
        if region_name:
            session_kwargs["region_name"] = region_name

        client_kwargs = {}
        if endpoint_url:
            client_kwargs["endpoint_url"] = endpoint_url

        self.s3_client = boto3.client("s3", **session_kwargs, **client_kwargs)

    def _get_key(self, remote_path: str) -> str:
        """Get full S3 key from remote path."""
        # Remove s3:// prefix if present
        if remote_path.startswith("s3://"):
            remote_path = remote_path.split("/", 3)[-1]  # Remove s3://bucket/

        # Combine with prefix
        if self.prefix:
            return f"{self.prefix}/{remote_path.lstrip('/')}"
        return remote_path.lstrip("/")

    def upload_file(
        self,
        local_path: Path,
        remote_path: str,
        metadata: Optional[dict] = None
    ) -> str:
        """Upload a file to S3."""
        key = self._get_key(remote_path)

        extra_args = {}
        if metadata:
            # Convert all metadata values to strings
            extra_args["Metadata"] = {k: str(v) for k, v in metadata.items()}

        self.s3_client.upload_file(
            str(local_path),
            self.bucket,
            key,
            ExtraArgs=extra_args if extra_args else None
        )

        return self.get_uri(remote_path)

    def upload_fileobj(
        self,
        fileobj: BinaryIO,
        remote_path: str,
        metadata: Optional[dict] = None
    ) -> str:
        """Upload a file object to S3."""
        key = self._get_key(remote_path)

        extra_args = {}
        if metadata:
            extra_args["Metadata"] = {k: str(v) for k, v in metadata.items()}

        self.s3_client.upload_fileobj(
            fileobj,
            self.bucket,
            key,
            ExtraArgs=extra_args if extra_args else None
        )

        return self.get_uri(remote_path)

    def download_file(
        self,
        remote_path: str,
        local_path: Path
    ) -> Path:
        """Download a file from S3."""
        key = self._get_key(remote_path)

        local_path.parent.mkdir(parents=True, exist_ok=True)

        self.s3_client.download_file(
            self.bucket,
            key,
            str(local_path)
        )

        return local_path

    def download_fileobj(
        self,
        remote_path: str,
        fileobj: BinaryIO
    ) -> None:
        """Download a file to a file object."""
        key = self._get_key(remote_path)

        self.s3_client.download_fileobj(
            self.bucket,
            key,
            fileobj
        )

    def list_files(
        self,
        prefix: str = "",
        max_keys: int = 1000
    ) -> list[str]:
        """List files in S3."""
        list_prefix = self._get_key(prefix) if prefix else self.prefix

        paginator = self.s3_client.get_paginator("list_objects_v2")
        pages = paginator.paginate(
            Bucket=self.bucket,
            Prefix=list_prefix,
            PaginationConfig={"MaxItems": max_keys}
        )

        files = []
        for page in pages:
            if "Contents" in page:
                for obj in page["Contents"]:
                    key = obj["Key"]
                    # Remove prefix if present
                    if self.prefix and key.startswith(self.prefix):
                        key = key[len(self.prefix):].lstrip("/")
                    files.append(key)

        return files

    def delete_file(self, remote_path: str) -> None:
        """Delete a file from S3."""
        key = self._get_key(remote_path)

        self.s3_client.delete_object(
            Bucket=self.bucket,
            Key=key
        )

    def file_exists(self, remote_path: str) -> bool:
        """Check if a file exists in S3."""
        key = self._get_key(remote_path)

        try:
            self.s3_client.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                return False
            raise

    def get_uri(self, remote_path: str) -> str:
        """Get the full URI for a remote path."""
        key = self._get_key(remote_path)
        return f"s3://{self.bucket}/{key}"
