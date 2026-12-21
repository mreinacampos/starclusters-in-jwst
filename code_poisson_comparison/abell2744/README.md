# Abell 2744: GCs as tracers of the galactic components

Scripts used in Reina-Campos, Speagle & Harris (2026), [arXiv:2605.20352](https://arxiv.org/abs/2605.20352).

The analysis assumes that the positions of GCs follow an inhomogeneous Poisson point process whose rate is set by a map of a galactic component (lensing convergence, stellar light, X-ray emission, ...). It computes:
1. **point-to-map**: the log-likelihood of the observed GC positions given each map, and a bootstrap distribution to estimate uncertaintites;
2. **map-to-map**: the expected log-likelihood distribution when points are drawn from one map and compared to another, which calibrates the point-to-map results;
3. **pixel-by-pixel**: Spearman rank correlations between the smoothed GC number density and each map.
4. **radial-profile**: normalised radial profiles of the GCs and all the galactic components around the three main BCGs in the cluster

## Requirements

Python ≥ [3.13.5] and the packages in [`requirements.txt`](../../requirements.txt) (astropy, numpy, scipy, matplotlib, reproject, scikit-image, seaborn, marimo, jupyter).

Most `.py` files are [marimo](https://marimo.io) notebooks. They can be opened interactively or run as scripts:

```bash
marimo edit 02_poisson_process_points_to_map.py   # interactive
python 02_poisson_process_points_to_map.py        # run as a script
```

Run all scripts from inside this directory.

## Input data (not included)

The input data are not distributed with this repository. Place them in `data/`:

| Content | Source |
|---|---|
| Photometric catalogue of GC/UCD candidates | [Zenodo](https://zenodo.org/records/17089402) |
| Observational recovery probability of GCs | [Zenodo](https://zenodo.org/records/17089402) |
| Lensing convergence map from Bergamini+ (2023b) | [Paper](https://scixplorer.org/abs/2023ApJ...952...84B/abstract)  -- private comm|
| Lensing convergence map from Price+ (2025) | [Paper](https://scixplorer.org/abs/2025ApJ...982...51P/abstract) - [Lensing map](https://jwst-uncover.github.io/DR4.html#LensingMaps) |
| Lensing convergence maps from Cha+ (2024) | [Paper](https://scixplorer.org/abs/2024ApJ...961..186C/abstract) -- private comm|
| Modelled stellar light mosaic from UNCOVER | [Models](https://jwst-uncover.github.io/DR3.html#PhotometricCatalogs:~:text=Images%20%C2%A0%20%C2%A0%20README-,Models,-PSFs) |
| Chandra X-ray image (ObsID 8477) | [Archive](https://cda.cfa.harvard.edu/chaser/) |

Outputs are written to `imgs/` (figures) and `tables/` (log-likelihood tables, Spearman coefficients, validation figures).

## Files

**Shared modules**
| File | Content |
|---|---|
| `master_functions_abell2744.py` | Loaders for the GC catalogue and all maps. **Edit this file to apply the method to another cluster.** |
| `master_class_galaxy_cluster.py` | `GalaxyCluster` class (cluster properties) |
| `master_class_gcs.py` | `DataPoints` and `GCs` classes (point samples with RA/Dec) |
| `master_class_fits.py` | `FitsMap` class (generic FITS image) |
| `master_class_lambdamaps.py` | `LambdaMap` classes (maps used as Poisson rates) |
| `master_functions_continuous.py` | Likelihood under the continuous assumption |
| `master_functions_discrete.py` | Likelihood under the discrete (pixelised) assumption |
| `master_validation_figures.py` | Validation figures |

**Analysis scripts** (run roughly in numerical order)
| File | Content |
|---|---|
| `00_convert_logsky_table_to_fits_image.py` | Converts a table column (e.g. the sky noise grid) into a FITS image with WCS |
| `00_cut_stellar_light_mosaics.ipynb` | Cuts and rebins the stellar light mosaics |
| `00_plot_photometric_catalogue.py` / `.ipynb` | Plots the GC catalogue |
| `00_test_Chandra_data.ipynb` | Inspects the Chandra X-ray data |
| `00_playground_resizing_images.py` | Tests of image rebinning methods (not needed for the paper) |
| `01_spatial_distributions.ipynb`, `01b_detailed_spatial_distributions.ipynb`, `01c_spatial_distributions_simplified.ipynb` | Visualisations of the galactic components and the GCs |
| `01_visualization_cross_map_comparison.py` | Visualisation of the map-to-map comparisons |
| `02_poisson_process_points_to_map.py` | Point-to-map log-likelihoods (continuous) |
| `02_poisson_process_cross_maps.py` | Map-to-map log-likelihoods (continuous) |
| `02b_discrete_poisson_process_points_to_map.py` | Point-to-map log-likelihoods (discrete) |
| `02b_discrete_poisson_process_cross_maps.py` | Map-to-map log-likelihoods (discrete) |
| `02d_plot_poisson_process.py` | Figures of the log-likelihoods and Z-scores |
| `03_pixel_by_pixel_correlation.py` | Pixel-by-pixel Spearman correlations |
| `04_radial_profiles.ipynb` | Radial profiles |

# Reproducing results on the paper

The observational log-likelihoods for the GC samples and the bootstrapping distributions were produced with `02_poisson_process_points_to_map.py`, and the maps-to-maps comparisons with `02_poisson_process_cross_maps.py`.

The figures of the paper were produced in the following scripts:
* Fig. 2, 3, 4, and 5 -> `01_spatial_distributions.ipynb`
* Fig. 6 -> `04_radial_profiles.ipynb`
* Fig. 7 -> `03_pixel_by_pixel_correlation.py`
* Fig. 8 and 9 -> `02d_plot_poisson_process.py`