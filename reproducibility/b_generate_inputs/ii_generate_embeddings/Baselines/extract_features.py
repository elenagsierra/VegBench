"""Extract one manifest-defined expert feature set."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[4]
EMBEDDING_ROOT = Path(__file__).resolve().parents[1]
BASELINE_ROOT = Path(__file__).resolve().parent
SOURCES_ROOT = BASELINE_ROOT / "sources"
DEFAULT_EXPERT_FEATURES_ROOT = REPO_ROOT / "reproducibility" / "expert_features"
sys.path.insert(0, str(EMBEDDING_ROOT))
sys.path.insert(0, str(BASELINE_ROOT))

from data_variants import add_data_variant_argument, embeddings_root  # noqa: E402
import embedding_utils as eu  # noqa: E402
from baseline_utils import extract_features, load_manifest  # noqa: E402
from baseline_utils import write_extracted_features  # noqa: E402


def discover_manifests() -> dict[str, Path]:
    manifests: dict[str, Path] = {}
    for path in sorted(SOURCES_ROOT.glob("*.json")):
        manifest = load_manifest(path)
        name = str(manifest["name"])
        if name in manifests:
            raise ValueError(f"Duplicate baseline feature set: {name}")
        manifests[name] = path
    if not manifests:
        raise ValueError(f"No source manifests found in {SOURCES_ROOT}")
    return manifests


def parse_args() -> argparse.Namespace:
    manifests = discover_manifests()
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_variant_argument(parser)
    parser.add_argument("--num-workers", type=int, default=4,
                        help="Concurrent raster layers (default: 4)")
    parser.add_argument("--feature-set", required=True, choices=sorted(manifests))
    parser.add_argument(
        "--expert-features-root",
        type=Path,
        default=DEFAULT_EXPERT_FEATURES_ROOT,
        help="Expert input root; defaults to <repo>/reproducibility/expert_features.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Embedding root; defaults to embeddings_fixed for these static features.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.num_workers < 1:
        parser.error("--num-workers must be positive")
    return args


def main() -> None:
    load_dotenv(REPO_ROOT / ".env", override=False)
    args = parse_args()
    manifests = discover_manifests()
    manifest = load_manifest(manifests[args.feature_set])
    # Expert rasters and coordinates are static and shared by both date variants.
    root = args.output_root or embeddings_root(REPO_ROOT, "fixed")
    output = root / str(manifest["output"]["directory"])
    if (output / "embeddings.parquet").exists() and not args.overwrite:
        print(f"Output already exists at {output}; use --overwrite to replace it")
        return
    surveys = eu.load_surveys("fixed")
    extracted = extract_features(
        manifest, surveys, expert_features_root=args.expert_features_root,
        num_workers=args.num_workers
    )
    write_extracted_features(extracted, output)
    print(
        f"Wrote {len(extracted.frame):,} rows and "
        f"{len(extracted.frame.columns) - 1:,} features to {output}"
    )


if __name__ == "__main__":
    main()
