"""
Base storage interface for artifacts.
"""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import BinaryIO, Optional


class StorageBackend(ABC):
    """Abstract base class for storage backends."""

    @abstractmethod
    def upload_file(
        self,
        local_path: Path,
        remote_path: str,
        metadata: Optional[dict] = None
    ) -> str:
        """
        Upload a file to storage.

        Args:
            local_path: Local file path
            remote_path: Remote path/key
            metadata: Optional metadata to attach

        Returns:
            Full URI of the uploaded file
        """
        pass

    @abstractmethod
    def upload_fileobj(
        self,
        fileobj: BinaryIO,
        remote_path: str,
        metadata: Optional[dict] = None
    ) -> str:
        """
        Upload a file object to storage.

        Args:
            fileobj: File-like object
            remote_path: Remote path/key
            metadata: Optional metadata to attach

        Returns:
            Full URI of the uploaded file
        """
        pass

    @abstractmethod
    def download_file(
        self,
        remote_path: str,
        local_path: Path
    ) -> Path:
        """
        Download a file from storage.

        Args:
            remote_path: Remote path/key or full URI
            local_path: Local destination path

        Returns:
            Path to the downloaded file
        """
        pass

    @abstractmethod
    def download_fileobj(
        self,
        remote_path: str,
        fileobj: BinaryIO
    ) -> None:
        """
        Download a file to a file object.

        Args:
            remote_path: Remote path/key or full URI
            fileobj: File-like object to write to
        """
        pass

    @abstractmethod
    def list_files(
        self,
        prefix: str = "",
        max_keys: int = 1000
    ) -> list[str]:
        """
        List files in storage.

        Args:
            prefix: Path prefix to filter by
            max_keys: Maximum number of keys to return

        Returns:
            List of file paths/keys
        """
        pass

    @abstractmethod
    def delete_file(self, remote_path: str) -> None:
        """
        Delete a file from storage.

        Args:
            remote_path: Remote path/key or full URI
        """
        pass

    @abstractmethod
    def file_exists(self, remote_path: str) -> bool:
        """
        Check if a file exists in storage.

        Args:
            remote_path: Remote path/key or full URI

        Returns:
            True if file exists, False otherwise
        """
        pass

    @abstractmethod
    def get_uri(self, remote_path: str) -> str:
        """
        Get the full URI for a remote path.

        Args:
            remote_path: Remote path/key

        Returns:
            Full URI (e.g., s3://bucket/path, file:///path)
        """
        pass
