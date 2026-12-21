#!/bin/bash
# run_maps_and_points.sh
# Script to run map and point generation for JWST Star Clusters Paper IV Comparisons

set -euo pipefail

# Add your commands below
source activate science
# run the model comparison
# run the GCs
python 02_poisson_process_points_to_map.py
python 02_poisson_process_cross_maps.py
