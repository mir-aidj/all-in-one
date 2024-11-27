from pathlib import Path
from typing import List, Union

def get_stems(path: Path) -> Path:
    """Validates a directory containing stems."""
    if not path.is_dir():
        raise ValueError(f"Path {path} is not a directory")
        
    required_stems = ['bass.wav', 'drums.wav', 'other.wav', 'vocals.wav']
    for stem in required_stems:
        if not (path / stem).is_file():
            raise ValueError(f"Missing required stem {stem} in {path}")
            
    return path 