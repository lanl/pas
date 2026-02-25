# © 2026. Triad National Security, LLC. All rights reserved.
# This program was produced under U.S. Government contract 89233218CNA000001
# for Los Alamos National Laboratory (LANL), which is operated by Triad
# National Security, LLC for the U.S. Department of Energy/National Nuclear
# Security Administration. All rights in the program are reserved by Triad
# National Security, LLC, and the U.S. Department of Energy/National Nuclear
# Security Administration. The Government is granted for itself and others
# acting on its behalf a nonexclusive, paid-up, irrevocable worldwide license
# in this material to reproduce, prepare derivative works, distribute copies
# to the public, perform publicly and display publicly, and to permit others
# to do so.
"""Experiment data management for PAS evaluation pipelines.

Provides Pydantic-based models and I/O utilities for creating, loading,
and saving experiment metadata (dataset info, model config, output paths).
"""

import logging
from typing import Optional, ClassVar, Literal
from pathlib import Path

from pydantic import BaseModel, field_serializer, field_validator, ValidationInfo


logger = logging.getLogger(__name__)


class ExperimentData(BaseModel):
    experiment_name: str
    dataset_name: Literal['coco', 'voc']
    model_name: str
    prompt_key: str
    generation_input_json: Optional[Path] = None
    generation_output_json: Optional[Path] = None
    metrics_path: Optional[Path] = None
    raw_scores_path: Optional[Path] = None

    PATH_FIELDS: ClassVar[tuple] = (
        'generation_input_json', 'generation_output_json', 'metrics_path', 'raw_scores_path'
    )

    @field_serializer(*PATH_FIELDS, when_used='json-unless-none')
    def serialize_path(self, path: Optional[Path]) -> Optional[str]:
        """Serializes the Path to just its filename."""
        return path.name if path else None

    @field_validator(*PATH_FIELDS, mode='after')
    @classmethod
    def make_path_absolute(cls, v: Optional[Path], info: ValidationInfo) -> Optional[Path]:
        """
        After Pydantic creates a Path object, this validator makes it absolute
        using the 'experiment_root' from the context.
        """
        # If the path is None or already absolute, we don't need to do anything.
        if v is None or v.is_absolute():
            return v

        # If context is provided, join the relative path with the experiment_root.
        if info.context and "experiment_root" in info.context:
            return Path(info.context["experiment_root"]) / v

        # Otherwise, return the relative path as is.
        return v


def load_experiment(
    name: str,
    output_root: str | Path,
) -> ExperimentData:
    """Load experiment metadata from ``<output_root>/<name>/data.json``.

    Args:
        name: Experiment name (subdirectory under *output_root*).
        output_root: Root directory containing experiment folders.

    Returns:
        Deserialized :class:`ExperimentData` with absolute paths resolved.
    """
    experiment_root = Path(output_root) / name

    # load the data JSON and get the experiment data
    data_file = experiment_root / "data.json"
    with open(data_file, "r", encoding="utf-8") as f:
        experiment_data = ExperimentData.model_validate_json(f.read(), context={"experiment_root": experiment_root})

    return experiment_data


def save_experiment(
    name: str,
    output_root: str | Path,
    data: ExperimentData,
    overwrite: bool = False,
) -> None:
    """Persist experiment metadata to ``<output_root>/<name>/data.json``.

    Args:
        name: Experiment name (subdirectory under *output_root*).
        output_root: Root directory containing experiment folders.
        data: The experiment metadata to serialize.
        overwrite: If ``False`` (default), raise if the file already exists.
    """
    output_root = Path(output_root)
    experiment_root = output_root / name

    if not experiment_root.exists():
        experiment_root.mkdir(parents=True, exist_ok=True)

    # serialize to JSON
    data_path = experiment_root / "data.json"

    if data_path.exists() and not overwrite:
        raise ValueError(f"Experiment data file {data_path} already exists.")

    with open(data_path, "w", encoding="utf-8") as f:
        f.write(data.model_dump_json(indent=2))