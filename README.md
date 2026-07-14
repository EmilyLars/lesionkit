# lesionkit
![CI](https://github.com/EmilyLars/lesionkit/actions/workflows/ci.yml/badge.svg)

Group-level analyses for brain lesion data. Designed for pediatric and adult TBI research, works with any binary lesion masks in a common template space.

Provides:

- **Lesion overlap maps** — voxelwise counts across a cohort, with summary statistics
- **Lesion volume regression** — associations between total lesion burden and outcome measures
- **Voxelwise lesion-symptom mapping (VLSM)** — via PALM with TFCE and permutation testing
- **Tensor-based morphometry (TBM)** — group comparisons on log-Jacobian maps
- **Multi-site harmonization** — ComBat wrapper for cross-site cohorts

lesionkit takes over where the [ENIGMA Lesion Registration Pipeline](https://github.com/EmilyLars/enigma-lesion-pipeline) leaves off: once you have lesion masks in template space (from any registration pipeline, not just that one), lesionkit provides the group-level analyses.

## Install

```bash
pip install lesionkit
```

For VLSM you also need [PALM](https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/PALM) installed and on your `PATH`. For harmonization, install with `pip install lesionkit[harmonize]`. For example notebooks, `pip install lesionkit[notebooks]`.

## Quickstart

Compute a cohort lesion overlap map:

```python
import lesionkit as lk

overlap = lk.overlap.overlap_map(
    lesion_files=[
        "sub-001_Lesion_warped.nii.gz",
        "sub-002_Lesion_warped.nii.gz",
        # ...
    ],
    output="cohort_overlap.nii.gz",
)
print(overlap.summary())
# Total subjects: 172
# Max overlap: 28 subjects at any single voxel
# Voxels with >=5 subjects: 12,847
```

Test whether lesion volume predicts a cognitive outcome:

```python
import pandas as pd
import lesionkit as lk

subjects = pd.read_csv("subjects.csv")
subjects["lesion_volume_mm3"] = lk.volumes.compute_volumes(
    subjects["lesion_file"]
)

result = lk.volumes.volume_regression(
    df=subjects,
    outcome="dkefs_trails4_s",
    covariates=["age", "sex", "time_since_injury"],
    log_transform_volume=True,
)
print(result)
#   term                estimate    std_err    t      p_value
#   log(lesion_volume)  -0.685      0.331     -2.07   0.049
#   age                  0.023      0.014      1.65   0.101
#   ...
```

Run VLSM (requires PALM):

```python
import lesionkit as lk

result = lk.vlsm.run_vlsm(
    subjects_df=subjects,
    lesion_column="lesion_file",
    outcome="dkefs_trails4_s",
    covariates=["age", "sex", "time_since_injury"],
    n_permutations=10000,
    tfce=True,
    output_dir="vlsm_out/",
)
result.plot()  # renders significant clusters on MNI template
```

## Documentation

Full docs at <https://lesionkit.readthedocs.io>. Example Jupyter notebooks in [`examples/`](examples/).

## Citation

If you use lesionkit in a paper:

> Dennis, E.L., et al. (2026). lesionkit: Group-level analyses for brain lesion data. Version 0.1.0. https://github.com/EmilyLars/lesionkit

And for the underlying methods:

- **VLSM**: Winkler et al. (2014), NeuroImage — PALM
- **TFCE**: Smith & Nichols (2009), NeuroImage
- **ComBat harmonization**: Fortin et al. (2017), NeuroImage — for the harmonization module

## Contributing

Bug reports, feature requests, and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for details.

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgments

Developed by the ENIGMA Brain Injury working group with support from the University of Utah TBI and Concussion Center. Design informed by extensive collaboration with the pediatric TBI VLSM literature, particularly work by Sperber & Karnath on the pitfalls of lesion volume as a covariate.
