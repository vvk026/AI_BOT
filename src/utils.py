from pathlib import Path
from typing import Iterable


def validate_pdf_file(filename: str, max_size_bytes: int = 20 * 1024 * 1024) -> bool:
    return bool(filename) and filename.lower().endswith(".pdf")


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def deduplicate_filenames(paths: Iterable[Path]) -> list[Path]:
    seen: set[str] = set()
    unique: list[Path] = []
    for path in paths:
        name = path.name.lower()
        if name not in seen:
            seen.add(name)
            unique.append(path)
    return unique
