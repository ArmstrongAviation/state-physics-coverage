# Supplementary Materials — Access-2026-56429 (Revised Resubmission)

## Recompute selected results on the CPU
```bash
python3 reproduce_r2_tables.py
```
Run this command from `revision_r2_20261211/` with NumPy installed. It reads `per_group_20_md.json` and prints the following results for held-out mass plus delay (MD).

- **Table IV.** Paired minus state for raw, standardized, and target-variance-normalized rollout mean squared error, plus teacher-forced block-position error under the ridge and multilayer perceptron decoders.
- **Table VI.** Paired minus pooled unpaired and pooled unpaired minus state for the same three latent rollout metrics and the two decoders' free-running block-position errors. Intervals resample partitions, training seeds, and test groups.
- **Table VIII.** Raw rollout mean squared error for the nominal-plus-mass and nominal-plus-delay policies and their contrasts with state coverage.

`VERIFICATION_OK` marks the end of the calculation. Compare the printed estimates and 95% intervals with the corresponding table entries.

## Contents (`revision_r2_20261211/`)
- `reproduce_r2_tables.py` recomputes the selected table entries listed above from the saved per-group arrays.
- `per_group_20_md.json`: Per-group (64 test episodes) MD arrays for all 20 evaluated models (`9` principal + `d9_cf_state_s2` + `4` `d10` single-factor + `6` `d12`/`d13` unpaired partitions).
- `per_seed_md.csv` / `per_seed_md.md` / `per_seed_20_md.json`: Exact per-seed summary tables for all 20 models (using `d10_cf_mass_s0/1` and `d10_cf_delay_s0/1`, matching Table VIII).
- `r2_summary.json` contains the historical 14-model summaries, including the principal models, the state seed-2 sensitivity check, and the earlier `d9` single-factor runs.
- `d10_single_factor_summary.json` contains the strict-split `d10` single-factor results used in Table VIII.
- `unpaired_3partitions_summary.json` contains the three unpaired partitions and the pooled contrasts used in Table VI.
- `source_coverage_audit.json`, `data_audit_d12.json`, `data_audit_d13.json`: Source-coverage statistics (Table I) and partition audits for `U2` (seed 20261031) and `U3` (seed 20261101).
- `run_r2_cpu.py` is the historical checkpoint evaluator for the nine principal models, the additional state seed, and four `d9` single-factor models (14 tags). For the current `d10` single-factor and `d12`/`d13` partition results, use the files and numerical checks listed above.

## Checkpoint availability

The numerical checks above use saved per-group results for all 20 models. Image-based re-evaluation of the nine principal models requires their checkpoints, matching RGB replay inputs, and the evaluation code. Download the nine principal ViT-tiny checkpoints from the [checkpoint release](https://github.com/ArmstrongAviation/state-physics-coverage/releases/tag/r2-checkpoints-20261212). The archive covers three state, three paired, and three original unpaired models. The fourth state seed, additional partitions, and single-factor runs use separate checkpoints. For principal-model inference, place the weights under `exp5b_runs/<tag>/weights_final.pt` in the data-study checkout and follow the [archived environment and replay requirements](../docs/FULL_EXPERIMENT_REQUIREMENTS.txt). The historical `run_r2_cpu.py` launcher defaults to all 14 tags, including five outside this release.

## Development Notes Moved from Main Manuscript Appendix A
1. **Temporal-sampling diagnostic** (2,000 windows from 200 training episodes, 20,000 updates, shared disjoint probe episodes):
   - Uniform (3 seeds): contact MSE 1.078 +/- 0.012, p95 1.460 +/- 0.017, block probe 0.790 +/- 0.003, gripper probe 0.722 +/- 0.017.
   - High contact (3 seeds): contact MSE 1.158 +/- 0.023, p95 1.554 +/- 0.030, block probe 0.762 +/- 0.002, gripper probe 0.605 +/- 0.020.
   - Low contact (2 seeds): contact MSE 1.224 +/- 0.008, p95 1.619 +/- 0.016, block probe 0.756 +/- 0.019, gripper probe 0.672 +/- 0.005.
   - Balanced tails (2 seeds): contact MSE 1.091 +/- 0.000 (exact sample std across 2 seeds: 2.64e-5), p95 1.494 +/- 0.015, block probe 0.797 +/- 0.008, gripper probe 0.710 +/- 0.027.
2. **Earlier inverse-dynamics action decoding and direct control** (on the earlier overlapping-episode split, 2 state and 3 paired checkpoints): normalized action MSE 0.9764 +/- 0.0273 (state) vs. 1.0454 +/- 0.0113 (paired); mean action correlations 0.352 +/- 0.019 vs. 0.324 +/- 0.009; direct inverse-dynamics Cube control yielded 0/20 successes for each of the five checkpoints.
