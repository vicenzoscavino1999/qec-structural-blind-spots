# Structural blind spots and certified logical risk in postselected quantum decoding

Vicenzo Scavino Alfaro · 2026

A local decoder can report zero error probability even when its prediction disagrees with a measured logical outcome.  
The paper gives an algebraic test for this blind spot and finite-model bounds on the risk after postselection.  
On Willow and Kunlun, paired hardware records show how much of the retained population receives a zero score and how often those predictions fail. [Read the paper](manuscript/main.pdf) · [Implementation and numerical notes](TECHNICAL_NOTES.md)

## Quick verification (under four minutes on the reference PC)

From the unpacked package, use 64-bit Python 3.12, a C++20 compiler, Poppler (`pdftotext` and `pdfinfo`), and pdfLaTeX with BibTeX. The reference PC used Windows, an Intel Core i5-14400F, 32 GB RAM, MSVC 14.44, CPython 3.12.10 and MiKTeX-pdfTeX 4.23 (MiKTeX 25.12). Matching the pinned Python packages, TeX version and fonts matters for byte-for-byte graphics and PDF comparisons. On Windows, this PowerShell setup keeps the environment outside the verified tree.

```powershell
$envRoot = Join-Path ([IO.Path]::GetTempPath()) "qec-public-env"
py -3.12 -m venv $envRoot
$env:PATH = (Join-Path $envRoot "Scripts") + [IO.Path]::PathSeparator + $env:PATH
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m pip install -r requirements.txt
```

```console
python -B verify_all.py
```

With dependencies installed, the command checks all seven stages using the packaged extracts and builds native kernels in temporary directories. Run a subset with `--stage N` (repeatable). `--no-latex` skips the TeX builds and still checks the published PDF. `--regen-figures` redraws and compares all ten external images. Use `--from-cache` with Stage 4 to check previously reconstructed hardware inputs.

| Stage | What the verifier checks |
| --- | --- |
| 0 | Complete file inventory by size and SHA-256, eight source-linked extracts, local imports, and checks for private paths and bytecode caches. |
| 1 | Canonical recomposition with four solvers, all 4,096 HGP10 syndromes, scalar/vector recurrence and numerical decision tests. |
| 2 | BB72 and BB144 witnesses, orbit-based circuit distance, exponent brackets and positive integer projections for the exterior bounds. |
| 3 | Exact weight-law and completion arithmetic at distance seven. Six equal-acceptance comparisons cover three selection rules under the DEM and ideal-circuit laws. |
| 4 | Twelve hardware cells and their confirmatory subsets. Paired row hashes, numerical replay of the island decisions, conditional risks, bootstrap intervals and retention curves. |
| 5 | Deployable predictors at matched retention, exact conditional tails, the BB144 timing band and regeneration of 250,000 synthetic detector/outcome pairs. |
| 6 | All 26 numerical manuscript blocks, measured-outcome tests on the full LSD unions, citation keys and figure hashes. The BibTeX and embedded builds must both reproduce the published PDF byte for byte. |

## Paper-to-code map

Section, figure and table numbers refer to the typeset paper. The mathematical proofs and the three conceptual diagrams are in [main.tex](manuscript/main.tex). The paths below identify the computations that test finite cases and generate the reported numbers.

| Paper | Stage | Source and calculation |
| --- | --- | --- |
| §1, Table 1 | 6 | [Manuscript](manuscript/main.tex) and [bibliography](manuscript/refs.bib), for the literature comparison. [Manuscript verifier](src/stage6_paper/verify_manuscript.py) checks citations. |
| §2, Theorem 1 (canonical recomposition), Proposition 1 (simultaneous bilateral certificates), App. A.1–A.3 | 1 | [Island growth and solvers](src/core/island_decoder.py), [exact finite comparisons](src/stage1_certification/certificates.py), [native recurrence check](src/stage1_certification/recurrence_check.cpp). |
| §3, Theorem 2 (exterior support and low-noise risk), Lemma 1 (exterior gap), Remark 1 (half-distance witness), Table 2, App. A.4–A.5, Table 6 | 2 | [Class minima, orbit witnesses and catalogues](src/stage2_blindspot/catalogues.py), [circuit-distance search](src/stage2_blindspot/distance.cpp). Table 2 states the limiting cases from the proof. |
| §3.4, Proposition 2 (obstruction at fixed exterior distance), App. A.6–A.7, Table 7 | 2, 6 | [Fixed-distance construction and proof](manuscript/main.tex), [integer check-projection DP](src/stage2_blindspot/projections.py), [printed bounds](src/stage6_paper/verify_manuscript.py). |
| §4, Proposition 3 (non-neutral completions), Table 3, App. C, Tables 10–12 | 3, 6 | [Rational completion and acceptance transport](src/stage3_heavy_tail/certificate.py), [manuscript tables](src/stage6_paper/verify_manuscript.py). Tables 10, 11 and 12 give support multiplicities, heavy-mass components and acceptance enclosures, respectively. |
| §5.1–5.4, App. D.1–D.4 | 4 | [Hardware rows and score strata](src/stage4_hardware/replay.py), [temporal statistics](src/stage4_hardware/temporal.py). Tables 13–14 give paired all-shot and accepted risks. Tables 15–16 condition on a defined score and 17–18 on acceptance, for each predictor. Table 19 changes the block length, 20–21 compare acquisition halves, and 22 gives size lift. D.4 contains the threshold curves. |
| §5.5, Table 4 | 5, 6 | [Equal-count masks and interior explanations](src/stage5_deployable/comparisons.py), [conditional hypergeometric convolution](src/stage5_deployable/statistics.py), [joint-union rank, feasible corrections and base rates](src/stage6_paper/verify_manuscript.py). |
| §5.5, Table 5(a) and 5(b) | 5 | [Matched DEM samples](src/stage5_deployable/sampling.py), [synthetic contrasts](src/stage5_deployable/synthetic_stats.py), [BB144 forced competitors](src/stage5_deployable/bb_probe.py) and [paired comparisons](src/stage5_deployable/comparisons.py). |
| §6 | 1–6 | [Discussion](manuscript/main.tex) interprets the finite proofs, hardware coverage and transfer comparisons above. Hardware outcomes constrain logical classes in the fitted model. Physical fault trajectories remain unobserved. |
| App. B, Tables 8–9 | 1, 3, 6 | [Class-weight arithmetic](src/core/island_decoder.py), [core tests](tests/test_core_safety.py), [law transport](src/stage3_heavy_tail/certificate.py) and [vector recurrence](src/stage1_certification/certificates.py). The [manuscript verifier](src/stage6_paper/verify_manuscript.py) checks the historical matched-discard counts in B.4. |
| Figures 1, 3, 5, 7 and 8 | 6 | The [figure build](src/stage6_paper/verify_manuscript.py) uses the renderers `plots.fig1` through `plots.fig5`, in that order. They render architecture, blind spots, heavy tails, paired hardware results and numerical margins/coverage. |
| Figures 2, 4 and 6 | 1–3, 6 | TikZ in [main.tex](manuscript/main.tex), labels `fig:tikz_recompose`, `fig:tikz_blind` and `fig:tikz_tail`. They compile with the article. |
| App. E, Tables 23–24 | 0, 6 | [Manuscript verifier](src/stage6_paper/verify_manuscript.py), [input provenance](data/manifest.json) and [package inventory](MANIFEST_SHA256.json). The tables list the five vector figures and nineteen original numerical sources. |

## Full reproduction from scratch

Run the five steps from the package root in the PowerShell session used for setup.

### Step 1. Finite models and multi-hour sources

Recompute the finite-model checks and risk bounds from the archived inputs.

```console
python -B verify_all.py --stage 1 --stage 2 --stage 3
```

To rerun the multi-hour enumerations, restore the [campaign sources](src/full_campaigns/) to an empty directory outside the package. Run the Windows/MSVC generators there in dependency order. The quick verification uses the archived census for the surface bound and the recorded counts for the BB144 matched-discard comparison.

```console
python -B -m src.full_campaigns.prepare ../qec-campaign-work
```

For the BB144 matched-discard run, `python -B -m src.full_campaigns.prepare --help` lists the option that prepares its archived inputs and compiles the pinned LSD source.

### Step 2. Hardware acquisition

The downloader reads selected members of the Willow ZIP using HTTP byte ranges and checks their CRC32 values. It retrieves Kunlun files from a fixed Git commit and checks their blob SHA-1 values. The cache replay checks SHA-256 for all 54 files (136,233,134 bytes). [Willow release](https://zenodo.org/records/13273331) · [Kunlun release](https://github.com/ZhideLu/Exp_BivariateBicycleCode/tree/09cc674091116ee898f8c8bbb2c9c57817e36f1c)

```powershell
$env:QEC_HW_CACHE = Join-Path ([IO.Path]::GetTempPath()) "qec-hardware-sources"
$env:QEC_REPLAY_WORK = Join-Path ([IO.Path]::GetTempPath()) "qec-decoder-replay"
python -B -m src.stage4_hardware.sources
```

### Step 3. Paired hardware replay

Create an interpreter for the Kunlun comparator, then rebuild the paired records for both processors and compare their row hashes. The original five-worker hardware run took about 21 minutes on the reference PC. A serial replay can take longer.

```powershell
$legacy = Join-Path ([IO.Path]::GetTempPath()) "qec-kunlun-authors"
py -3.12 -m venv $legacy
$legacyPy = Join-Path $legacy "Scripts/python.exe"
& $legacyPy -m pip install numpy scipy ldpc==0.1.53
python -B -m src.stage4_hardware.replay --legacy-python $legacyPy
python -B verify_all.py --stage 4 --from-cache
```

### Step 4. Deployable-decoder and DEM-matched replay

Rebuild the hardware and BB72 comparisons, the BB144 forced-gap benchmark, and five samples of 50,000 shots from matched detector error models (DEMs). The native extension preserves the recorded LSD cluster-merge order. Its source archive and nine headers are pinned by hash. Build products and checkpoints go in the external work directory.

```console
python -B -m src.stage5_deployable.raw_replay --workers 4 --bb144 --synthetic
python -B verify_all.py --stage 5
```

Reference times were about 25 minutes for the deployable-decoder benchmark, 20 minutes for the BB144 forced-gap benchmark and 5 minutes for the five-model synthetic control.

### Step 5. Figures and PDF build

Regenerate the five external figures in both formats and compile the paper with BibTeX and with the embedded bibliography. The verifier compares the rendered images and both compiled PDFs byte for byte with the [distributed figures](manuscript/figures/) and [paper](manuscript/main.pdf).

```console
python -B verify_all.py --stage 6 --regen-figures
```

## Licensing

Author-written code is available under MIT. The manuscript and author-created derived data are available under CC BY 4.0. Original hardware data and third-party software retain their upstream terms and attribution. [License](LICENSE)
