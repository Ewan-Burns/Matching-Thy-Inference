#File that saves dataset

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from ..progress import progress_write
from ..results import read_json, write_json, write_jsonl
from ..types import DatasetManifest



def artifact_root(root_dir: Path) -> str:
    #Find artifact root
    return str(root_dir.parents[2]) if len(root_dir.parents) >= 3 else str(root_dir.parent)




def assign_splits(
    rows: list[dict[str, Any]],
    *,
    seed: int,
    train_ratio: float = 0.5,
    val_ratio: float = 0.1,
) -> list[dict[str, Any]]:
    
    
    # Use a dedicated Random instance so we never disturb global RNG state, assigned splits manually
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    for idx, row in enumerate(shuffled):
        if idx < train_end:
            row["split"] = "train"
        elif idx < val_end:
            row["split"] = "validation"
        else:
            row["split"] = "test"
    return shuffled


#Cache-aware loading and saving

def try_load_cached(
    manifest_path: Path,
    records_path: Path,
    expected_metadata: dict[str, Any],
    *,
    dataset_name: str,
    track: str,
    external: bool,
    root_dir: Path,
    cache_label: str,
) -> DatasetManifest | None:
    if not (records_path.exists() and manifest_path.exists()):
        return None
    cached = read_json(manifest_path)

    # Any metadata mismatch (changed seed, ratios, source file) invalidates cache, ends
    if not all(cached.get(k) == v for k, v in expected_metadata.items()):
        return None
    progress_write(f"Reusing cached {cache_label} at {root_dir}")
    return DatasetManifest(
        name=dataset_name, track=track, external=external,
        root_dir=root_dir, records_path=records_path, metadata=cached,
    )


def save_dataset(
    rows: list[dict[str, Any]],
    *,
    records_path: Path,
    manifest_path: Path,
    root_dir: Path,
    dataset_name: str,
    track: str,
    external: bool,
    expected_metadata: dict[str, Any],
    extra_metadata: dict[str, Any] | None = None,
) -> DatasetManifest:
    
    #Saves dataset
    write_jsonl(records_path, rows)
    metadata = {
        **expected_metadata,
        **(extra_metadata or {}),
        "artifact_root": artifact_root(root_dir),
    }
    
    write_json(manifest_path, metadata)
    return DatasetManifest(
        name=dataset_name, track=track, external=external,
        root_dir=root_dir, records_path=records_path, metadata=metadata,
    )
