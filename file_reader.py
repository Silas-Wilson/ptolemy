from pathlib import Path

def get_paths(root: str, extension: str = "wav") -> list[str]:
    return [str(p.resolve()) for p in Path(root).rglob(f"*.{extension}")]