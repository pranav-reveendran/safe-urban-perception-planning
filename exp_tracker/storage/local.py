"""
Local filesystem storage backend.
"""
import os
import shutil
from pathlib import Path
from typing import BinaryIO, Optional

from .base import StorageBackend


class LocalStorage(StorageBackend):
    """Local filesystem storage backend."""

    def __init__(self, base_path: str = "./artifacts"):
        """
        Initialize local storage.

        Args:
            base_path: Base directory for storing artifacts
        """
        self.base_path = Path(base_path).resolve()
        self.base_path.mkdir(parents=True, exist_ok=True)

    def _get_full_path(self, remote_path: str) -> Path:
        """Get full local path from remote path."""
        # Remove file:// prefix if present
        if remote_path.startswith("file://"):
            remote_path = remote_path[7:]

        # Ensure path is relative to base_path
        full_path = (self.base_path / remote_path).resolve()

        # Security check: ensure path is within base_path
        if not str(full_path).startswith(str(self.base_path)):
            raise ValueError(f"Path {remote_path} is outside base path")

        return full_path

    def upload_file(
        self,
        local_path: Path,
        remote_path: str,
        metadata: Optional[dict] = None
    ) -> str:
        """Upload a file to local storage."""
        dest_path = self._get_full_path(remote_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(local_path, dest_path)

        # Store metadata if provided
        if metadata:
            metadata_path = dest_path.with_suffix(dest_path.suffix + ".meta")
            import json
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

        return self.get_uri(remote_path)

    def upload_fileobj(
        self,
        fileobj: BinaryIO,
        remote_path: str,
        metadata: Optional[dict] = None
    ) -> str:
        """Upload a file object to local storage."""
        dest_path = self._get_full_path(remote_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        with open(dest_path, "wb") as f:
            shutil.copyfileobj(fileobj, f)

        # Store metadata if provided
        if metadata:
            metadata_path = dest_path.with_suffix(dest_path.suffix + ".meta")
            import json
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

        return self.get_uri(remote_path)

    def download_file(
        self,
        remote_path: str,
        local_path: Path
    ) -> Path:
        """Download a file from local storage."""
        source_path = self._get_full_path(remote_path)

        if not source_path.exists():
            raise FileNotFoundError(f"File not found: {remote_path}")

        local_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, local_path)

        return local_path

    def download_fileobj(
        self,
        remote_path: str,
        fileobj: BinaryIO
    ) -> None:
        """Download a file to a file object."""
        source_path = self._get_full_path(remote_path)

        if not source_path.exists():
            raise FileNotFoundError(f"File not found: {remote_path}")

        with open(source_path, "rb") as f:
            shutil.copyfileobj(f, fileobj)

    def list_files(
        self,
        prefix: str = "",
        max_keys: int = 1000
    ) -> list[str]:
        """List files in local storage."""
        prefix_path = self._get_full_path(prefix) if prefix else self.base_path

        if not prefix_path.exists():
            return []

        files = []
        if prefix_path.is_file():
            files.append(str(prefix_path.relative_to(self.base_path)))
        else:
            for path in prefix_path.rglob("*"):
                if path.is_file() and not path.name.endswith(".meta"):
                    rel_path = str(path.relative_to(self.base_path))
                    files.append(rel_path)
                    if len(files) >= max_keys:
                        break

        return files

    def delete_file(self, remote_path: str) -> None:
        """Delete a file from local storage."""
        file_path = self._get_full_path(remote_path)

        if file_path.exists():
            file_path.unlink()

            # Also delete metadata file if it exists
            metadata_path = file_path.with_suffix(file_path.suffix + ".meta")
            if metadata_path.exists():
                metadata_path.unlink()

    def file_exists(self, remote_path: str) -> bool:
        """Check if a file exists in local storage."""
        try:
            file_path = self._get_full_path(remote_path)
            return file_path.exists() and file_path.is_file()
        except ValueError:
            return False

    def get_uri(self, remote_path: str) -> str:
        """Get the full URI for a remote path."""
        full_path = self._get_full_path(remote_path)
        return f"file://{full_path}"
