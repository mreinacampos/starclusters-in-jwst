# RESCUE - REdshifted Star ClUster Exploration
Marta Reina-Campos (November 2025)

---

Main repository of the website for the RESCUE collaboration, and of the scripts to compare an observed distribution of globular clusters (GCs) against different galactic components.

See the [website](https://mreinacampos.github.io/starclusters-in-jwst/).

## Associated publication

The code in [`code_poisson_comparison/`](code_poisson_comparison/) accompanies:

> Reina-Campos, M., Speagle, J. S., & Harris, W. E. (2026), *On the correlation between globular clusters and the distribution of dark matter in galaxy clusters: the case of Abell 2744*, submitted to ApJ, [arXiv:2605.20352](https://arxiv.org/abs/2605.20352)

## Repository structure

| Path | Content |
|---|---|
| [`code_poisson_comparison/`](code_poisson_comparison/) | Scripts to compute the likelihood that the GC distribution follows an inhomogeneous Poisson point process set by a given galactic component. See its [README](code_poisson_comparison/README.md). |
| ├── [`abell2744/`](code_poisson_comparison/abell2744/) | Analysis of Abell 2744 used in the paper. See its [README](code_poisson_comparison/abell2744/README.md). |
| └── [`bullet_cluster/`](code_poisson_comparison/bullet_cluster/) | Same analysis for the Bullet Cluster (work in progress, not part of the paper). |
| `docs/`, `web/`, `assets/`, `build_website.sh` | Source files and build script for the RESCUE website. |

## Status

- `code_poisson_comparison/abell2744/`: **stable**. Tag [`v1.1.0`](../../releases/tag/v1.1.0) is the version used in the published paper (after the referee report). Tag [`v1.0.0`](../../releases/tag/v1.0.0) is the version cited in the arXiv v1 submission.
- `code_poisson_comparison/bullet_cluster/`: under development.
- Website: actively updated.

## Installation

```bash
git clone https://github.com/mreinacampos/starclusters-in-jwst.git
cd starclusters-in-jwst
pip install -r requirements.txt
```

## Citation

If you use this code, please cite the paper above and this repository. Citation metadata is in [`CITATION.cff`](CITATION.cff); GitHub's "Cite this repository" button exports it as BibTeX or APA.

## License

The code is released under the [MIT License](LICENSE).
