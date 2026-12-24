# Prepare BioClim rasters

Deepbiosphere needs 19 WorldClim BioClim rasters and the supplied California
boundary. Follow the [project setup](../README.md) first.

## Steps

1. Obtain the WorldClim 2.1 BioClim TIFFs at 30 arc-second resolution.
   Place them in `bioclim_current/wc_30s_current/` in this directory.
2. Check that all 19 files are present, named `wc2.1_30s_bio_1.tif` through
   `wc2.1_30s_bio_19.tif`. Keep the supplied `california.geojson` here; it is
   used for BioClim normalization.
3. Follow the [embedding steps](../b_generate_inputs/ii_generate_embeddings/README.md)
   to run Deepbiosphere with its image inputs and checkpoint.
   Use `--bioclim-dir PATH` and `--state-boundary PATH` when running its generator
   directly to override the default locations.

## Contents

```text
reproducibility/rasters/
├── README.md
├── california.geojson
└── bioclim_current/
    └── wc_30s_current/
        ├── wc2.1_30s_bio_1.tif
        ├── ...
        └── wc2.1_30s_bio_19.tif
```

The boundary is supplied; the raster directory must be populated separately.
