"""Export the three public CSV tables from the local Parquet files."""

import argparse
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq


def export_table(source: Path, target: Path) -> None:
    table = pq.read_table(source)
    # Preserve the existing CSV dialects, including the speaker age arrays.
    episodes = source.stem == "episodes"
    with target.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output, table.column_names, lineterminator="\r\n" if episodes else "\n"
        )
        writer.writeheader()
        for row in table.to_pylist():
            for key, value in row.items():
                if not isinstance(value, list):
                    continue
                if key == "ages_at_episodes":
                    value = [float(age) if age is not None else float("nan") for age in value]
                row[key] = json.dumps(
                    value, ensure_ascii=False, separators=(",", ":") if episodes else None
                )
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("episodes", "speakers", "music"):
        export_table(args.input_dir / f"{name}.parquet", args.output_dir / f"{name}.csv")


if __name__ == "__main__":
    main()
