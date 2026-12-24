"""Build a compact survey-to-imagery index without modifying the download manifest.

Rows are grouped by (mode, SurveyID, source). The latest successful row whose
file exists and is nonempty wins; otherwise the latest row wins. "Latest" means
CSV order, since the download manifest has no timestamps. Paths remain relative
to the imagery directory, even when the summary is written elsewhere.
"""

import argparse
from collections import Counter
import csv
from pathlib import Path
import tempfile


HERE = Path(__file__).resolve().parent
EXTRA_COLUMNS = ["file_exists", "file_nonempty", "ready_for_embedding", "manifest_entries"]
REQUIRED_COLUMNS = {"mode", "SurveyID", "source", "tile_key", "path", "status", "error"}


def summarize(manifest, output, imagery_dir=None):
    """Write one row per survey/source, returning counts of input and ready rows."""
    manifest, output = Path(manifest), Path(output)
    imagery_dir = Path(imagery_dir) if imagery_dir is not None else manifest.parent
    if manifest.resolve() == output.resolve():
        raise ValueError("Summary output must differ from the input manifest")
    selected = {}
    counts = Counter()
    file_checks = {}
    with manifest.open(newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        missing = REQUIRED_COLUMNS - set(columns)
        if missing:
            raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing))}")
        if set(columns) & set(EXTRA_COLUMNS):
            raise ValueError("Input must be the original download manifest, not a summary")
        for line, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Incomplete or malformed manifest row at line {line}; retry after downloads finish")
            key = (row["mode"], row["SurveyID"], row["source"])
            counts[key] += 1
            path = imagery_dir / row["path"]
            if path not in file_checks:
                exists = bool(row["path"]) and path.is_file()
                file_checks[path] = (exists, exists and path.stat().st_size > 0)
            exists, nonempty = file_checks[path]
            ready = row["status"] == "ok" and nonempty
            row.update(file_exists=exists, file_nonempty=nonempty, ready_for_embedding=ready)
            previous = selected.get(key)
            if previous is None or ready or not previous["ready_for_embedding"]:
                selected[key] = row

    # Publish a complete CSV atomically, so consumers never see a partial index.
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", newline="", dir=output.parent,
                                         prefix=output.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=columns + EXTRA_COLUMNS)
            writer.writeheader()
            for key, row in selected.items():
                writer.writerow(dict(row, manifest_entries=counts[key]))
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return sum(counts.values()), len(selected), sum(row["ready_for_embedding"] for row in selected.values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["coregistered", "fixed"],
                        help="Choose the default imagery_<mode>/manifest.csv; does not filter rows")
    parser.add_argument("--manifest", type=Path,
                        help="Override input manifest; otherwise --mode is required")
    parser.add_argument("--output", type=Path, help="Default: manifest_summary.csv beside the input")
    parser.add_argument("--imagery-dir", type=Path, help="Base for tile paths; default: input manifest directory")
    args = parser.parse_args(argv)
    if args.manifest is None:
        if args.mode is None:
            parser.error("Specify --mode or --manifest")
        args.manifest = HERE / f"imagery_{args.mode}" / "manifest.csv"
    output = args.output if args.output is not None else args.manifest.with_name("manifest_summary.csv")
    try:
        total, unique, ready = summarize(args.manifest, output, args.imagery_dir)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"{total:,} manifest entries -> {unique:,} survey/source rows; "
          f"{ready:,} ready for embedding; {unique - ready:,} unavailable\nWrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
