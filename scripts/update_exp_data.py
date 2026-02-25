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
"""Utility: Batch-update a field across multiple experiment data.json files."""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv, find_dotenv

from pas.experiments import save_experiment, ExperimentData


if __name__ == "__main__":
    # find all json files named "data.json" in a directory and its subdirectories
    # load them, update a specific field, and save them back
    load_dotenv(find_dotenv())
    parser = argparse.ArgumentParser(description="Update experiment data JSON files.")
    parser.add_argument(
        "--input_root", type=str,
        default="experiments/",
        help="Root directory containing experiment subdirectories.",
    )
    parser.add_argument(
        "--field", type=str, required=True,
        help="Field in the ExperimentData to update.",
    )
    parser.add_argument(
        "--value", type=str, required=True,
        help="New value to set for the specified field.",
    )
    parser.add_argument(
        "--default", type=str, required=True,
        help="Only update if the current value matches this default.",
    )
    args = parser.parse_args()

    assert args.field in ExperimentData.model_fields, f"Field {args.field} does not exist in ExperimentData."

    input_root = Path(args.input_root)
    data_files = list(input_root.rglob("data.json"))
    print(f"Found {len(data_files)} data.json files in {input_root}")

    # Iterate over each file, load, update, but don't save yet
    new_experiments = []
    for data_file in data_files:
        with open(data_file, "r", encoding="utf-8") as f:
            experiment_data = ExperimentData.model_validate_json(f.read(), context={"experiment_root": data_file.parent})

        if getattr(experiment_data, args.field) != args.default:
            print(f"Skipping {data_file} as {args.field} is not {args.default} (current: {getattr(experiment_data, args.field)})")
            continue

        setattr(experiment_data, args.field, Path(args.value) if 'path' in args.field else args.value)
        
        new_experiments.append((data_file.parent.name, data_file.parent.parent, experiment_data))
    
    # Now save all updates
    for exp_name, exp_dir, experiment_data in new_experiments:
        save_experiment(
            name=exp_name,
            output_root=exp_dir,
            data=experiment_data,
            overwrite=True,
        )
        print(f"Updated {exp_name} and saved to {exp_dir / exp_name / 'data.json'}")
    print(f"Updated {len(new_experiments)} experiments.")
