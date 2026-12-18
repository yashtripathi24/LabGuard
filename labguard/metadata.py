"""Structured experiment metadata."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentMetadata:
    """Metadata shown in reports and kept separate from observations."""

    title: str
    aim: str = ""
    apparatus: str = ""
    methodology: str = ""
    student_name: str = ""
    student_id: str = ""
    course: str = ""
    date: str = ""
