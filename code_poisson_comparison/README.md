### Author: Marta Reina-Campos
### Date: November 2025
---

This is the README file for the code in the code_poisson_comparison directory. The goal of these scripts is to, given a sample of GCs in a galaxy cluster, and a series of images describing the distribution of mass, stellar light, and/or X-ray emitting gas in the cluster, to compute the log-likelihood that an inhomogeneous Poisson point process can describe the observed distribution of GCs given a galactic component. This analysis assesses how similar the observed distribution of GCs is to the different galactic components, i.e. how well it traces them. A similar analysis is done between the maps, spawning datapoint according to a map 1 and the observational probability of recovery and comparing against a map 2. This calculation ('map-to-map') establishes the values against which to compare the observational 'point-to-map' results.

The directory abell2744 is the sandbox containing all the scripts and directories:
* data -> location of the input maps and GC catalogue
* imgs -> location of the resulting images
* tables -> location of the output tables for the observational results ('point-to-map') and the 'map-to-map' comparisons, as well as their validation images

Key scripts are:
* master_functions_abell2744.py -> contains the loaders for all the maps and GC catalogue, and needs to be updated for every galaxy cluster
* 01_spatial_distributions.ipynb -> Jupyter Notebook with visualizations of the different galactic components
* 02_poisson_process_points_to_map.py -> calculation of the log-likelihood between the distribution of GCs and different maps ('point-to-map')
* 02_poisson_process_cross_maps.py -> calculation of the log-likelihood between two sets of maps ('map-to-map')
* 02d_plot_poisson_process.py -> visualization routines of the log-likelihoods between the different galactic components
* 03_pixel_by_pixel_correlation.py -> pixel-by-pixel comparison between the smoothed number density distribution of an observed sample of GCs and a given galactic component

* 04_radial_profiles.ipynb -> Jupyter Notebook to calculate and show the radial profiles of the number density of GCs, or any of the galactic components, around any of the BCGs of the galaxy cluster

The scripts prefixed with 02b_ perform the same calculations under the discrete (pixelised) assumption. See [abell2744/README.md](abell2744/README.md) for the full list of files, the required input data, and how to run the marimo notebooks.

The directory bullet_cluster applies the same method to the Bullet Cluster (work in progress).

This code accompanies Reina-Campos, Speagle & Harris (2026), [arXiv:2605.20352](https://arxiv.org/abs/2605.20352).
