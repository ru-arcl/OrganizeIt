"""
Abstract base class for pipeline steps. Each step has a single working directory (folder).
"""

from abc import ABC, abstractmethod
from pathlib import Path


class Procedure(ABC):
    """
    One step in the pipeline. Input/output are defined by ready_to_start and is_finished.
    """

    @abstractmethod
    def ready_to_start(self, folder: Path) -> bool:
        """True iff all required inputs are present (files exist and, if needed, pkl flags set)."""

    @abstractmethod
    def is_finished(self, folder: Path) -> bool:
        """True iff this step's outputs are complete (files exist and, if needed, pkl flags/fields set)."""

    @abstractmethod
    def run(self, folder: Path) -> None:
        """Execute this step. Caller should ensure ready_to_start(folder) is True before calling."""
