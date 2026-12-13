# State and Physics Coverage for LeWorldModel on OGBench Cube

Supplementary code and numerical data for **State and Physics Coverage for LeWorldModel on OGBench Cube: A Fixed-Budget Empirical Study**.

The December 2026 supplement includes per-seed summaries and per-group results for 20 evaluated models. The accompanying CPU script recomputes selected comparisons on held-out mass plus delay. The original supplementary archive is also available for reproducing the earlier analysis.

## Paper and downloads

- [Manuscript (PDF)](paper/ieee_access_2.pdf)
- [Manuscript LaTeX source](paper/main.tex) and [source ZIP](paper/ieee_access_2.zip)
- [Manuscript build instructions](paper/BUILD_README.txt)
- [December 2026 numerical supplement (ZIP)](https://github.com/ArmstrongAviation/state-physics-coverage/releases/download/r2-data-20261212/Supplementary_Materials_20261213.zip) and [guide to the revised analyses](revision_r2_20261211/README_Supplement.md)
- [Nine principal ViT-tiny checkpoints](https://github.com/ArmstrongAviation/state-physics-coverage/releases/tag/r2-checkpoints-20261212)
- [Original supplementary code and data (ZIP)](archive/IEEE_Access_Supplementary_Code_Data.zip)
- [Original supplementary README](docs/README.txt)
- [Data dictionary](docs/DATA_DICTIONARY.txt)
- [Requirements for retraining and visual re-evaluation](docs/FULL_EXPERIMENT_REQUIREMENTS.txt)

## Repository layout

| Folder | Contents |
| --- | --- |
| `revision_r2_20261211/` | Per-seed and per-group results for 20 models, partition and coverage audits, and the CPU table-check script. |
| `code/original_code/` | Original training, latent evaluation, simulation, cache-building, and source-audit scripts. |
| `code/revision_minimal_20261030/` | Added evaluation and aggregation scripts, configuration, frozen protocol, environment record, and source hashes. |
| `code/tools/` | Portable numerical reproduction and verification script. |
| `code/manuscript_assets/scripts/` | Manuscript table and figure generation scripts. |
| `code/lewm_snapshot/` | Partial LeWorldModel source snapshot with its original README and MIT license. See the [illustrated upstream README at the recorded model revision](https://github.com/lucas-maes/le-wm/blob/ca231f9f9d9ab041034b6d05e90b6e04bd6cff82/README.md). |
| `code/requirements-*.txt` | Numerical analysis and figure-generation dependencies. |
| `data/` | Four non-image replay-array exports, source and cache manifests, replay inventory, and package inventory. |
| `data/revision_minimal_20261030/` | Nine-checkpoint latent and physical reports, fitted ridge decoders, assignment audit, summaries, and completion records. |
| `data/training_metadata/` | Training arguments, curves, and metadata for the principal checkpoints. |
| `data/historical_reports/` | Earlier ablation, sampling, scaling, control, and audit reports. |
| `data/manuscript_assets/` | Archived report inputs, generated figures, and table sources. |
| `docs/` | Original supplementary documentation, integrity manifest, and archived verification report. |
| `paper/` | Revised manuscript PDF, corresponding source ZIP and editable LaTeX files, figures, tables, author images, and template/font assets. |
| `archive/` | Unmodified original supplementary ZIP. |

## Build the manuscript

The revised source ZIP in `paper/` contains 75 build inputs. Each file is also available there at its original relative path. From the repository root, use a TeX Live or MiKTeX installation.

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Keep `latexmkrc` enabled so TeX can find the classes, bibliography style and fonts in `template/`. On Overleaf, upload the source ZIP, choose `main.tex` as the main document and use pdfLaTeX. See the [build notes](paper/BUILD_README.txt).

## Recompute selected revised results

Run the following commands from the repository root.

```bash
python -m pip install -r code/requirements-analysis.txt
python revision_r2_20261211/reproduce_r2_tables.py
```

The script reads the saved results for 64 held-out groups per model. It prints selected latent and physical contrasts in Table IV, pooled three-partition contrasts and hierarchical intervals in Table VI, and raw rollout errors and contrasts for the two single-factor policies in Table VIII. The [supplement guide](revision_r2_20261211/README_Supplement.md) lists the endpoints.

## Reproduce the original numerical package

The extracted `code/` and `data/` folders make the materials easy to browse separately. The original scripts use the archive's relative paths. **Run the following commands from the repository root to restore that original layout in a separate working folder before running them.** Python 3.10 or later is required.

```bash
python -m zipfile -e archive/IEEE_Access_Supplementary_Code_Data.zip reproduction
cd reproduction
python -m pip install -r requirements-analysis.txt
python tools/reproduce_and_verify.py
```

The portable verifier reaggregates the nine models over four test conditions with the original 10,000-replicate bootstrap, compares the results with the manuscript reference, checks non-image replay data, and writes `verification_report.json`. This is CPU-only numerical postprocessing; it does not train models or run visual inference.

To rebuild the tables and figures from the original package, run these commands inside the same `reproduction/` folder.

```bash
python -m pip install -r requirements-figures.txt
python manuscript_assets/scripts/build_tables_figures.py
```

The original `MANIFEST_SHA256.json` is preserved in `docs/` and inside the ZIP. Its paths refer to the original archive layout. [SUPPLEMENTARY_FILE_MAP.json](SUPPLEMENTARY_FILE_MAP.json) maps the original 140 files and records SHA-256 checksums for the current paper, source ZIP, revised supplement ZIP, and revised numerical files.

## Scope and limitations

The numerical packages support reaggregation from saved outputs and source/replay auditing. The checkpoint release contains three state, three paired, and three original unpaired models. Re-evaluating those models from images also requires the matching RGB replays and evaluation code. Additional partitions and single-factor runs use separate checkpoints.

The four simulator exports in `data/` provide state and action arrays. Their corresponding RGB replay files occupy approximately 550 MB in total. For replay generation and retraining, consult the [data dictionary](docs/DATA_DICTIONARY.txt) and [full experiment requirements](docs/FULL_EXPERIMENT_REQUIREMENTS.txt). The fitted ridge-decoder parameters are provided for the physical readout.

Archived training and visual evaluation launchers retain historical server paths and require additional inputs and environment configuration. The partial LeWorldModel snapshot is not a complete upstream checkout. The original supplementary documentation does not claim public availability of the omitted artifacts.

The older scaling/control reports are development evidence and have source-episode overlap between training and test data. No closed-loop control result is reported for the nine principal checkpoints. Consult the manuscript and frozen protocol when interpreting the results.

## Attribution and contact

Authors: Yanfei Liu, Liangzhong Lin, Zhiying Cao, Chengliang Li, and Weichang Li.

Corresponding author: Weichang Li — aumax@mail.scut.edu.cn.

The LeWorldModel components retain their original [MIT license](code/lewm_snapshot/LICENSE). No new blanket license is granted over the manuscript, datasets, or other third-party software. Cite the manuscript, LeWorldModel, OGBench, and MuJoCo when using the corresponding material. Original provenance and AI-assistance disclosures are retained in the manuscript and supplementary documentation.
