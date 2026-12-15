# Peak-flow normalisation and flow–volume curve variability

Reproducible analysis code for comparing individual and shared peak-flow references when measuring within-session variability of expiratory flow–volume curves. The analysis uses public NHANES 2007–2012 spirometry data and includes survey-weighted estimates, sensitivity analyses, simulations, tables, and figures.

## Data

The repository does not contain NHANES participant-level data. The 12 public source files and their official NCHS download URLs, expected sizes, and SHA-256 hashes are listed in [`code/inputs.csv`](code/inputs.csv). Download them into a local directory with:

```sh
python -B code/fetch_inputs.py --inputs ../inputs
```

The downloader only accepts HTTPS URLs under the official NCHS NHANES data host. Existing matching files are skipped; mismatching files are preserved and reported for review.

## Reproduce

Tested with Python 3.12.2. Install the pinned dependencies:

```sh
python -m pip install -r code/requirements.txt
```

Then run the analysis from the repository root, choosing a new output directory:

```sh
python -B code/reproduce.py \
  --inputs ../inputs \
  --output ../replication \
  --compare results/summary.json
```

The script verifies each local input against the manifest before analysis. `--compare` checks all summary values against the included aggregate reference within an absolute tolerance of 1e-9. The output directory must not already exist. Add `--no-figures` to produce tables and numerical results only, or `--english-only` to omit Chinese figure variants.

Chinese figures require a system font that supports Chinese characters. Figure rendering can vary slightly across operating systems and font versions; the statistical comparison is numerical.

## Contents

- `code/curves.py`: participant and curve selection, waveform reconstruction, and distance calculations.
- `code/estimation.py`: survey-weighted estimation, uncertainty intervals, and retention measures.
- `code/analysis.py`: primary analysis, simulations, and sensitivity analyses.
- `code/figures.py`: figure generation.
- `code/reproduce.py`: input validation, analysis orchestration, output generation, and numerical comparison.
- `code/fetch_inputs.py`: optional downloader for the public NCHS source files.
- `results/summary.json`: aggregate reference values used by `--compare`; contains no participant-level records.

All generated tables and figures are written to the selected output directory. The source data and generated outputs are not committed here, except for the aggregate comparison summary.
