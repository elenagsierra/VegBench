"""Focused tests for native MOSAIKS imagery and statewide filter sampling."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.transform import from_origin
from shapely.geometry import box

MODULE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(MODULE_ROOT))

import build_filter_bank as bank
import generate_embeddings as mosaiks


class MosaiksNativeImageryTests(unittest.TestCase):
    def test_coregistered_defaults_to_fixed_bank_and_preserves_explicit_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for variant in ('fixed', 'coregistered'):
                with mock.patch.dict(os.environ, {'VEGBENCH_EMBEDDINGS_DIR': str(root)}), \
                     mock.patch.object(sys, 'argv', ['generate_embeddings.py', '--data-variant', variant]):
                    args = mosaiks.parse_args()
                self.assertEqual(args.output_root, root / f'embeddings_{variant}/MOSAIKS')
                self.assertEqual(args.filter_bank, mosaiks.default_naip_filter_bank(root / 'embeddings_fixed/MOSAIKS'))
            explicit = root / 'explicit.pt'
            with mock.patch.object(sys, 'argv', ['generate_embeddings.py', '--data-variant', 'coregistered',
                                                 '--filter-bank', str(explicit)]):
                self.assertEqual(mosaiks.parse_args().filter_bank, explicit)

    def test_existing_features_from_other_bank_require_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(output_root=root, naip_native_size=8, batch_size=1,
                                   filter_batch_size=2, workers=0, device='cpu', overwrite=False,
                                   filter_bank=root / 'fixed.pt')
            output = mosaiks.output_path(args)
            output.parent.mkdir(parents=True)
            output.write_bytes(b'original table')
            output.with_suffix('.config.json').write_text('{"filter_checkpoint": "old_coregistered.pt"}')
            with mock.patch.object(mosaiks, 'load_rows', return_value=pd.DataFrame()):
                with self.assertRaisesRegex(ValueError, 'different or unknown filter bank.*--overwrite'):
                    mosaiks.generate(args)
            self.assertEqual(output.read_bytes(), b'original table')

    def test_centered_window(self) -> None:
        window = mosaiks.centered_window(12, 14, 8)
        self.assertEqual((window.col_off, window.row_off), (3, 2))
        self.assertEqual((window.width, window.height), (8, 8))

    def test_naip_dataset_center_crops_without_resizing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tile.tif"
            values = np.arange(12 * 12, dtype=np.uint8).reshape(12, 12)
            data = np.stack([values, values + 1, values + 2])
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                height=12,
                width=12,
                count=3,
                dtype="uint8",
                crs="EPSG:3310",
                transform=from_origin(0, 12, 0.6, 0.6),
            ) as output:
                output.write(data)

            rows = pd.DataFrame([{"survey_point_id": "point", "tile_path": path}])
            identifier, image = mosaiks.TileDataset(rows, naip_native_size=8)[0]

            self.assertEqual(identifier, "point")
            self.assertEqual(tuple(image.shape), (3, 8, 8))
            expected = torch.from_numpy(data[:, 2:10, 2:10].astype("float32") / 255)
            torch.testing.assert_close(image, expected)

    def test_released_patch_normalization_is_deterministic(self) -> None:
        patches = np.random.default_rng(4).random((30, 3, 3, 3)).astype("float32")
        first = mosaiks.normalize_patches(patches.copy())
        second = mosaiks.normalize_patches(patches.copy())
        self.assertEqual(first.shape, patches.shape)
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_array_equal(first, second)


class StatewideFilterBankTests(unittest.TestCase):
    def test_shared_footprints_resolve_california_2018_index_and_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            footprints = root / 'tiff_shpfiles'
            index = footprints / 'ca_shpfl_2018/NAIP_18_CA.shp'
            index.parent.mkdir(parents=True)
            index.touch()
            archive = root / '2018/ca_060cm_2018'
            archive.mkdir(parents=True)
            with mock.patch.dict(os.environ, {'NAIP_TIFF_SHPFILES': str(footprints)}, clear=True):
                self.assertEqual(bank.resolve_naip_inputs(), (archive, index))
                explicit = root / 'explicit.shp'
                explicit.touch()
                self.assertEqual(bank.resolve_naip_inputs(archive, explicit), (archive, explicit))
                index.with_name('ambiguous.shp').touch()
                with self.assertRaisesRegex(ValueError, 'Expected one California'):
                    bank.resolve_naip_inputs()

    def test_default_filter_bank_is_benchmark_independent(self) -> None:
        output = mosaiks.default_naip_filter_bank(Path("embeddings/MOSAIKS"))
        self.assertEqual(
            output,
            Path("embeddings/MOSAIKS/filter_banks")
            / "naip2018_statewide_survey_excluded_rgb"
            / "filters.pt",
        )

    def test_explicit_naip_path_precedes_environment(self) -> None:
        with mock.patch.dict(bank.os.environ, {"NAIP_2018_ROOT": "/environment"}):
            resolved = bank.resolve_data_path(Path("explicit"), "NAIP_2018_ROOT")
        self.assertEqual(resolved, Path("explicit"))

    def test_naip_path_uses_absolute_environment_value(self) -> None:
        with mock.patch.dict(bank.os.environ, {"NAIP_2018_ROOT": "/environment"}):
            resolved = bank.resolve_data_path(None, "NAIP_2018_ROOT")
        self.assertEqual(resolved, Path("/environment"))

    def test_naip_environment_path_must_be_absolute(self) -> None:
        with (
            mock.patch.dict(bank.os.environ, {"NAIP_2018_ROOT": "relative"}),
            self.assertRaisesRegex(ValueError, "must be an absolute path"),
        ):
            bank.resolve_data_path(None, "NAIP_2018_ROOT")

    def test_naip_path_uses_footprint_fields(self) -> None:
        row = SimpleNamespace(
            APFONAME="4212360",
            FileName="m_4212360_sw_10_060_20181011_20190210.tif",
        )
        self.assertEqual(
            bank.resolve_naip_path(Path("/imagery"), row),
            Path("/imagery/42123") / row.FileName,
        )

    def test_exclusion_geometry_uses_every_canonical_survey(self) -> None:
        surveys = pd.DataFrame(
            {
                "survey_point_id": ["train", "val", "test"],
                "longitude": [-120.0, -121.0, -122.0],
                "latitude": [38.0, 39.0, 40.0],
            }
        )
        with mock.patch.object(bank.eu, "load_surveys", return_value=surveys):
            exclusion, count = bank.load_exclusion_geometry("coregistered")

        points = gpd.GeoSeries(
            gpd.points_from_xy(surveys["longitude"], surveys["latitude"]),
            crs="EPSG:4326",
        ).to_crs(bank.METRIC_CRS)
        self.assertEqual(count, 3)
        self.assertTrue(all(exclusion.covers(point) for point in points))

    def test_sampled_center_keeps_complete_chip_in_eligible_area(self) -> None:
        tiles = gpd.GeoDataFrame(
            {"FileName": ["tile.tif"], "APFONAME": ["00000"]},
            geometry=[box(0, 0, 100, 100)],
            crs=bank.METRIC_CRS,
        )
        exclusion = box(0, 0, 20, 100)
        with mock.patch.multiple(
            bank,
            NAIP_FILTER_CHIP_SIZE=10,
            NAIP_NATIVE_GSD_M=1.0,
        ):
            sampled = bank.sample_chip_centers(
                tiles, exclusion, np.random.default_rng(7)
            )

        half_diagonal = 10 * math.sqrt(2) / 2
        center = sampled.loc[0, "chip_center"]
        self.assertTrue(tiles.geometry.iloc[0].buffer(-half_diagonal).covers(center))
        self.assertFalse(exclusion.buffer(half_diagonal).covers(center))

    def test_candidate_patch_sampling_is_deterministic(self) -> None:
        image = np.arange(3 * 16 * 16, dtype="float32").reshape(3, 16, 16)
        first = bank.sample_patches(image, 10, np.random.default_rng(7))
        second = bank.sample_patches(image, 10, np.random.default_rng(7))
        np.testing.assert_array_equal(first, second)

    def test_end_to_end_bank_skips_missing_indexed_tiff(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            imagery_root = root / "imagery"
            filenames = [
                "m_0000101_ne_10_060_20180101_20190101.tif",
                "m_0000201_ne_10_060_20180101_20190101.tif",
                "m_0000301_ne_10_060_20180101_20190101.tif",
            ]
            apfos = ["00001", "00002", "00003"]
            polygons = []
            for index, (filename, apfo) in enumerate(zip(filenames, apfos, strict=True)):
                left = index * 50.0
                polygons.append(box(left, 0, left + 38.4, 38.4))
                if index == 2:
                    continue
                path = imagery_root / apfo / filename
                path.parent.mkdir(parents=True)
                with rasterio.open(
                    path,
                    "w",
                    driver="GTiff",
                    height=64,
                    width=64,
                    count=3,
                    dtype="uint8",
                    crs=bank.METRIC_CRS,
                    transform=from_origin(left, 38.4, 0.6, 0.6),
                ) as output:
                    output.write(np.full((3, 64, 64), 80 + index * 20, dtype=np.uint8))

            index_path = root / "index.gpkg"
            gpd.GeoDataFrame(
                {"FileName": filenames, "APFONAME": apfos},
                geometry=polygons,
                crs=bank.METRIC_CRS,
            ).to_file(index_path, driver="GPKG")

            canonical_surveys = pd.DataFrame(
                [
                    {
                        "survey_point_id": "val-point",
                        "longitude": -120.0,
                        "latitude": 40.0,
                    },
                    {
                        "survey_point_id": "test-point",
                        "longitude": -120.1,
                        "latitude": 40.1,
                    },
                ]
            )
            output_path = root / "bank" / "filters.pt"
            args = SimpleNamespace(
                naip_root=imagery_root,
                naip_index=index_path,
                output=output_path,
                data_variant="coregistered",
                overwrite=False,
            )

            with (
                mock.patch.object(
                    bank.eu, "load_surveys", return_value=canonical_surveys
                ),
                mock.patch.multiple(
                    bank,
                    NAIP_FILTER_CHIP_SIZE=16,
                    NAIP_NATIVE_GSD_M=0.6,
                    MOSAIKS_CANDIDATE_PATCHES=20,
                    MOSAIKS_NUM_FILTERS=4,
                    MOSAIKS_FILTER_SEED=3,
                ),
            ):
                bank.build(args)

            checkpoint = torch.load(output_path, weights_only=True)
            self.assertEqual(tuple(checkpoint["filters"].shape), (4, 3, 3, 3))
            samples = pd.read_parquet(output_path.with_name("samples.parquet"))
            self.assertEqual(len(samples), 2)
            self.assertEqual(int(samples["patches_sampled"].sum()), 20)
            self.assertSetEqual(set(samples["filename"]), set(filenames[:2]))
            self.assertFalse(output_path.with_name("config.json").exists())

            manifest_path = root / "manifest.csv"
            pd.DataFrame([
                dict(SurveyID=sid, mode="coregistered", source="naip", status="ok",
                     path=str(Path(apfo) / filename), bands='["R","G","B"]', acquisition_dates='[]')
                for sid, apfo, filename in zip(['val-point', 'test-point'], apfos, filenames)
            ]).iloc[:2].to_csv(manifest_path, index=False)
            surveys = pd.DataFrame([
                dict(SurveyID=sid, survey_point_id=sid, alliance_label=label)
                for sid, label in [('val-point', 'alliance-a'), ('test-point', 'alliance-b')]
            ])
            embedding_args = SimpleNamespace(
                manifest=manifest_path,
                tiles_root=imagery_root,
                output_root=root / "embeddings" / "MOSAIKS",
                naip_native_size=16,
                filter_bank=output_path,
                batch_size=1,
                filter_batch_size=2,
                workers=0,
                device="cpu",
                overwrite=False,
                data_variant="coregistered",
            )
            with mock.patch.object(mosaiks.eu, 'load_surveys', return_value=surveys):
                embedding_path = mosaiks.generate(embedding_args)
            embeddings = pd.read_parquet(embedding_path)
            self.assertEqual(len(embeddings), 2)
            self.assertEqual(
                len([column for column in embeddings if column.startswith("embedding_")]),
                8,
            )
            self.assertEqual(
                embedding_path,
                embedding_args.output_root / "naip" / "embeddings.parquet",
            )


if __name__ == "__main__":
    unittest.main()
