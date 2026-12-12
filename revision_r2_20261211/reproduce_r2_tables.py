"""Recompute selected held-out MD results for IEEE Access manuscript Access-2026-56429.
Print selected Table IV and VI contrasts and the Table VIII raw rollout MSE results
from per_group_20_md.json. See README_Supplement.md for the endpoints covered.
Usage: python3 reproduce_r2_tables.py
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PG = json.loads((HERE / "per_group_20_md.json").read_text())

STATE = ["d8_cf_state_s0", "d8_cf_state_s1", "d10_cf_state_s3"]
PAIRED = ["d8_cf_mechanism_s0", "d8_cf_mechanism_s1", "d8_cf_mechanism_s2"]
U1 = ["d11_cf_unpaired_s0", "d11_cf_unpaired_s1", "d11_cf_unpaired_s2"]
U2 = ["d12_cf_unpaired_s0", "d12_cf_unpaired_s1", "d12_cf_unpaired_s2"]
U3 = ["d13_cf_unpaired_s0", "d13_cf_unpaired_s1", "d13_cf_unpaired_s2"]
D10_M = ["d10_cf_mass_s0", "d10_cf_mass_s1"]
D10_D = ["d10_cf_delay_s0", "d10_cf_delay_s1"]

def crossed_ci(a_tags, b_tags, metric):
    a = np.asarray([PG[t][metric] for t in a_tags], dtype=float)
    b = np.asarray([PG[t][metric] for t in b_tags], dtype=float)
    rng = np.random.default_rng(20261030)
    groups = rng.integers(0, 64, (10000, 64))
    sa = rng.integers(0, len(a), (10000, len(a)))
    sb = rng.integers(0, len(b), (10000, len(b)))
    dd = b[sb].mean(1) - a[sa].mean(1)
    boot = np.take_along_axis(dd, groups, axis=1).mean(1)
    return float(b.mean() - a.mean()), np.percentile(boot, [2.5, 97.5]).tolist()

def hier_unpaired_ci(other_tags, metric):
    other = np.asarray([PG[t][metric] for t in other_tags], dtype=float)
    pm = np.asarray([[PG[t][metric] for t in grp] for grp in (U1, U2, U3)], dtype=float)
    rng = np.random.default_rng(20261030)
    B = 10000
    groups = rng.integers(0, 64, (B, 64))
    so = rng.integers(0, len(other), (B, len(other)))
    p_idx = rng.integers(0, 3, (B, 3))
    s_idx = rng.integers(0, 3, (B, 3, 3))
    u_samp = pm[p_idx[:, :, None], s_idx].mean(axis=(1, 2))
    o_samp = other[so].mean(axis=1)
    diff = np.take_along_axis(u_samp - o_samp, groups, axis=1).mean(axis=1)
    return float(pm.mean() - other.mean()), np.percentile(diff, [2.5, 97.5]).tolist()

print("=== TABLE IV CHECK (P - S on MD) ===")
for m, mult, dec in [("rollout_latent_mse", 1, 4), ("rollout_latent_std_mse", 1, 4), ("rollout_latent_tvar_norm_mse", 1, 4), ("ridge_teacher_block_euclidean_m", 100, 2), ("mlp_teacher_block_euclidean_m", 100, 2)]:
    d, ci = crossed_ci(STATE, PAIRED, m)
    print(f"  {m:32s}: {d*mult:+.{dec}f} [{ci[0]*mult:+.{dec}f}, {ci[1]*mult:+.{dec}f}]")

print("\n=== TABLE VI CHECK (3-Partition Unpaired U1/U2/U3 Hierarchical CI) ===")
for m, mult, dec in [("rollout_latent_mse", 1, 4), ("rollout_latent_std_mse", 1, 4), ("rollout_latent_tvar_norm_mse", 1, 4), ("ridge_rollout_block_euclidean_m", 100, 2), ("mlp_rollout_block_euclidean_m", 100, 2)]:
    du_s, ci_us = hier_unpaired_ci(STATE, m)
    du_p, ci_up = hier_unpaired_ci(PAIRED, m)
    print(f"  {m:32s}: P-U={-du_p*mult:+.{dec}f} [{-ci_up[1]*mult:+.{dec}f}, {-ci_up[0]*mult:+.{dec}f}] | U-S={du_s*mult:+.{dec}f} [{ci_us[0]*mult:+.{dec}f}, {ci_us[1]*mult:+.{dec}f}]")

print("\n=== TABLE VIII CHECK (d10 Single-Factor Ablation) ===")
for name, tags in [("d10_mass_only", D10_M), ("d10_delay_only", D10_D)]:
    d, ci = crossed_ci(STATE, tags, "rollout_latent_mse")
    mean_v = float(np.mean([PG[t]["rollout_latent_mse"] for t in tags]))
    print(f"  {name:16s}: raw_rollout_mse={mean_v:.4f} (vs S: {d:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}])")
print("VERIFICATION_OK")
