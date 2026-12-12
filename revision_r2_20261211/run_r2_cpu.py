"""CPU-only revision analyses for IEEE Access Access-2026-56429 resubmission.
Computes:
1. Source-state & action coverage audit across State, Paired, Unpaired.
2. Latent coordinate scale, target-variance-normalized MSE, standardized MSE (all 4 variants).
3. Trivial latent baselines from the same encoders (copy-last-observed, calibration-mean).
4. Ridge held-out nominal validation fit + 2-layer MLP nonlinear probe + full CIs for all Table 6 columns.
5. Single-factor d9 (mass-only, delay-only) & d9_cf_state_s2 full evaluation.
6. Crossed seed+group bootstrap 95% CIs and per-seed tables.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import hdf5plugin  # noqa
import numpy as np
import torch
import torch.nn as nn

ROOT = Path('/data/chenyizi/lewm-data-study')
REV_OLD = ROOT / 'revision_minimal_20261030'
OUT = ROOT / 'revision_r2_20261211'
EVAL_DIR = OUT / 'evals'
DATA = ROOT / 'counterfactual_v3_episode_disjoint'

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REV_OLD))
import train_data_arm as t
import evaluate_physical as ep

VARIANTS = ['nominal', 'mass_high', 'delay_2', 'mass_high_delay_2']
TAGS = [
    'd8_cf_state_s0', 'd8_cf_state_s1', 'd10_cf_state_s3',
    'd8_cf_mechanism_s0', 'd8_cf_mechanism_s1', 'd8_cf_mechanism_s2',
    'd11_cf_unpaired_s0', 'd11_cf_unpaired_s1', 'd11_cf_unpaired_s2',
    'd9_cf_state_s2',
    'd9_cf_mass_s0', 'd9_cf_mass_s1',
    'd9_cf_delay_s0', 'd9_cf_delay_s1',
]


def r2_score_np(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - y_true.mean(axis=0)) ** 2, axis=0)
    return float(np.mean(1.0 - ss_res / np.maximum(ss_tot, 1e-12)))


def fit_ridge_with_val(z, y, episodes):
    unique = np.unique(episodes)
    perm = np.random.default_rng(20261030).permutation(unique)
    nv = max(1, int(np.ceil(len(unique) * 0.2)))
    val_eps = perm[:nv]
    mask = np.repeat(np.isin(episodes, val_eps), z.shape[1])
    x, yy = z.reshape(-1, z.shape[-1]), y.reshape(-1, 6)
    grid = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    scores = []
    val_models = []
    for alpha in grid:
        m = ep.ridge_fit(x[~mask], yy[~mask], alpha)
        pred_v = ep.decode(x[mask], m)
        score = float(np.mean(((pred_v - yy[mask]) / m['ys']) ** 2))
        scores.append(score)
        val_models.append((m, pred_v))
    best_i = int(np.argmin(scores))
    best_alpha = grid[best_i]
    best_pred_v = val_models[best_i][1]
    val_block_euc = float(np.linalg.norm(best_pred_v[:, :3] - yy[mask, :3], axis=-1).mean())
    val_eff_euc = float(np.linalg.norm(best_pred_v[:, 3:6] - yy[mask, 3:6], axis=-1).mean())
    val_r2_block = r2_score_np(yy[mask, :3], best_pred_v[:, :3])
    val_r2_eff = r2_score_np(yy[mask, 3:6], best_pred_v[:, 3:6])
    val_r2_all = r2_score_np(yy[mask], best_pred_v)
    model = ep.ridge_fit(x, yy, best_alpha)
    info = dict(
        alpha=best_alpha,
        val_normalized_mse=scores[best_i],
        val_block_euclidean_m=val_block_euc,
        val_effector_euclidean_m=val_eff_euc,
        val_r2_block=val_r2_block,
        val_r2_effector=val_r2_eff,
        val_r2_all=val_r2_all,
        n_val_frames=int(mask.sum()),
        n_fit_frames=int((~mask).sum()),
    )
    return model, info, mask


def train_mlp_torch(x_tr, y_tr, x_va=None, y_va=None, max_epochs=200, seed=20261030):
    torch.manual_seed(seed)
    xm = x_tr.mean(0)
    xs = np.maximum(x_tr.std(0), 1e-6)
    ym = y_tr.mean(0)
    ys = np.maximum(y_tr.std(0), 1e-6)

    xtr = torch.from_numpy(((x_tr - xm) / xs).astype(np.float32))
    ytr = torch.from_numpy(((y_tr - ym) / ys).astype(np.float32))

    net = nn.Sequential(
        nn.Linear(x_tr.shape[1], 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, 6),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = nn.MSELoss()

    n = len(xtr)
    bs = 128
    g = torch.Generator().manual_seed(seed)

    if x_va is not None:
        xva = torch.from_numpy(((x_va - xm) / xs).astype(np.float32))
        yva = torch.from_numpy(((y_va - ym) / ys).astype(np.float32))
        best_val = float('inf')
        best_epoch = 1
        best_state = None
        for ep_i in range(1, max_epochs + 1):
            net.train()
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                opt.zero_grad()
                loss = loss_fn(net(xtr[idx]), ytr[idx])
                loss.backward()
                opt.step()
            net.eval()
            with torch.inference_mode():
                vloss = float(loss_fn(net(xva), yva).item())
            if vloss < best_val:
                best_val = vloss
                best_epoch = ep_i
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_state)
        net.eval()
        with torch.inference_mode():
            pred_va = net(xva).numpy() * ys + ym
        return net, dict(xm=xm, xs=xs, ym=ym, ys=ys), best_epoch, best_val, pred_va
    else:
        for _ in range(max_epochs):
            net.train()
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                opt.zero_grad()
                loss = loss_fn(net(xtr[idx]), ytr[idx])
                loss.backward()
                opt.step()
        net.eval()
        return net, dict(xm=xm, xs=xs, ym=ym, ys=ys)


def decode_mlp(x, net, stats):
    shape = x.shape[:-1]
    xx = ((x.reshape(-1, x.shape[-1]) - stats['xm']) / stats['xs']).astype(np.float32)
    with torch.inference_mode():
        out = net(torch.from_numpy(xx)).numpy() * stats['ys'] + stats['ym']
    return out.reshape(*shape, 6)


def fit_mlp_with_val(z, y, mask):
    x, yy = z.reshape(-1, z.shape[-1]), y.reshape(-1, 6)
    _, _, best_epoch, best_val, pred_v = train_mlp_torch(
        x[~mask], yy[~mask], x[mask], yy[mask], max_epochs=200, seed=20261030
    )
    val_block_euc = float(np.linalg.norm(pred_v[:, :3] - yy[mask, :3], axis=-1).mean())
    val_eff_euc = float(np.linalg.norm(pred_v[:, 3:6] - yy[mask, 3:6], axis=-1).mean())
    val_r2_block = r2_score_np(yy[mask, :3], pred_v[:, :3])
    val_r2_eff = r2_score_np(yy[mask, 3:6], pred_v[:, 3:6])
    val_r2_all = r2_score_np(yy[mask], pred_v)
    # Refit on all calibration frames for best_epoch (matching ridge refit protocol)
    net_full, stats_full = train_mlp_torch(x, yy, None, None, max_epochs=best_epoch, seed=20261030)
    info = dict(
        arch='192-128-128-6 ReLU AdamW(lr=1e-3, wd=1e-2)',
        best_epoch=int(best_epoch),
        val_normalized_mse=float(best_val),
        val_block_euclidean_m=val_block_euc,
        val_effector_euclidean_m=val_eff_euc,
        val_r2_block=val_r2_block,
        val_r2_effector=val_r2_eff,
        val_r2_all=val_r2_all,
    )
    return (net_full, stats_full), info


def eval_one_tag(tag):
    out_path = EVAL_DIR / f'{tag}.json'
    if out_path.exists():
        return tag, 'cached'
    t0 = time.time()
    torch.set_num_threads(6)
    torch.manual_seed(0)
    device = torch.device('cpu')
    ckpt = ROOT / 'exp5b_runs' / tag / 'weights_final.pt'
    jepa = t.build_jepa_random(device)
    jepa.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    jepa.eval().requires_grad_(False)

    # Encode calibration set (nominal groups 0:192, frames 0:20)
    z_cal, y_cal, _, eps_cal, _ = ep.encode_file(jepa, DATA / 'cube_nominal.h5', 0, 192, device, frames=20, batch_groups=8)
    ridge_model, ridge_info, val_mask = fit_ridge_with_val(z_cal, y_cal, eps_cal)
    (mlp_net, mlp_stats), mlp_info = fit_mlp_with_val(z_cal, y_cal, val_mask)

    xs = ridge_model['xs']
    xm = ridge_model['xm']
    calib_scale = dict(
        mean_std=float(xs.mean()),
        rms_std=float(np.sqrt(np.mean(xs ** 2))),
        mean_var=float(np.mean(xs ** 2)),
        min_std=float(xs.min()),
        max_std=float(xs.max()),
    )

    result = dict(
        tag=tag,
        checkpoint=str(ckpt),
        calib_scale=calib_scale,
        ridge_val=ridge_info,
        mlp_val=mlp_info,
        variants={},
    )

    for variant in VARIANTS:
        zz, yy, raw, test_eps, _ = ep.encode_file(jepa, DATA / f'cube_{variant}.h5', 192, 256, device, batch_groups=8)
        assert not (set(eps_cal.tolist()) & set(test_eps.tolist()))
        pred_tf, pred_roll = ep.latent_predictions(jepa, zz, raw, device, batch=8)
        true_z = zz[:, 3:]   # (64, 18, 192)
        true_y = yy[:, 3:]   # (64, 18, 6)

        # Target variance on test future frames (mean over 192 dims of variance across 64*18 frames)
        target_var_per_dim = np.var(true_z.reshape(-1, true_z.shape[-1]), axis=0)
        target_mean_var = float(np.mean(target_var_per_dim))
        calib_mean_var = calib_scale['mean_var']

        # Trivial latent baselines from the same encoder
        pred_copylast = np.broadcast_to(zz[:, 2:3], true_z.shape)
        pred_meanlat = np.broadcast_to(xm[None, None, :], true_z.shape)

        metrics = {}
        def add_m(name, arr2d):
            arr2d = np.asarray(arr2d, dtype=np.float64)
            metrics[name] = dict(
                mean=float(arr2d.mean()),
                per_group=arr2d.mean(1).tolist(),
                per_horizon=arr2d.mean(0).tolist(),
            )

        for label, pred in [
            ('teacher', pred_tf),
            ('rollout', pred_roll),
            ('copylast', pred_copylast),
            ('meanlatent', pred_meanlat),
        ]:
            raw_mse = np.mean((pred - true_z) ** 2, axis=-1)
            std_mse = np.mean(((pred - true_z) / xs) ** 2, axis=-1)
            tvar_norm = raw_mse / max(target_mean_var, 1e-12)
            cvar_norm = raw_mse / max(calib_mean_var, 1e-12)
            cos_err = ep.cosine_error(pred, true_z)
            add_m(f'{label}_latent_mse', raw_mse)
            add_m(f'{label}_latent_std_mse', std_mse)
            add_m(f'{label}_latent_tvar_norm_mse', tvar_norm)
            add_m(f'{label}_latent_cvar_norm_mse', cvar_norm)
            add_m(f'{label}_latent_cosine_error', cos_err)

        # Ridge & MLP physical decoding
        ridge_dec = {
            'observed': ep.decode(true_z, ridge_model),
            'teacher': ep.decode(pred_tf, ridge_model),
            'rollout': ep.decode(pred_roll, ridge_model),
            'decoded_persistence': np.broadcast_to(ep.decode(zz[:, 2:3], ridge_model), true_y.shape),
            'true_state_persistence': np.broadcast_to(yy[:, 2:3], true_y.shape),
        }
        mlp_dec = {
            'observed': decode_mlp(true_z, mlp_net, mlp_stats),
            'teacher': decode_mlp(pred_tf, mlp_net, mlp_stats),
            'rollout': decode_mlp(pred_roll, mlp_net, mlp_stats),
            'decoded_persistence': np.broadcast_to(decode_mlp(zz[:, 2:3], mlp_net, mlp_stats), true_y.shape),
        }
        for prefix, dec_dict in [('ridge', ridge_dec), ('mlp', mlp_dec)]:
            for label, pred in dec_dict.items():
                for obj, sl in [('block', slice(0, 3)), ('effector', slice(3, 6))]:
                    diff = pred[..., sl] - true_y[..., sl]
                    add_m(f'{prefix}_{label}_{obj}_euclidean_m', np.linalg.norm(diff, axis=-1))

        result['variants'][variant] = dict(
            target_mean_var=target_mean_var,
            calib_mean_var=calib_mean_var,
            metrics=metrics,
        )

    tmp = out_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    tmp.replace(out_path)
    return tag, f'{time.time() - t0:.1f}s'


def compute_source_coverage_audit():
    audit_d11 = json.loads((REV_OLD / 'data_audit.json').read_text())
    unpaired_groups = audit_d11['group_ids_by_variant']

    # Load metadata from cube_nominal.h5 (groups 0:192) and physics variants
    h5_data = {}
    for v in ['nominal', 'mass_high', 'delay_2']:
        with h5py.File(DATA / f'cube_{v}.h5', 'r') as f:
            h5_data[v] = dict(
                source_episode=np.asarray(f['source_episode'][:192]),
                source_start=np.asarray(f['source_start'][:192]),
                block_pos=np.asarray(f['block_pos'][:192]),       # (192, 21, 3)
                effector_pos=np.asarray(f['effector_pos'][:192]), # (192, 21, 3)
                action=np.asarray(f['action'][:192]),             # (192, 100, 5)
                contact=np.asarray(f['gripper_contact'][:192, :, 0]),
            )

    policies = {
        'state': [('nominal', list(range(192)))],
        'paired': [('nominal', list(range(64))), ('mass_high', list(range(64))), ('delay_2', list(range(64)))],
        'unpaired': [(v, unpaired_groups[v]) for v in ['nominal', 'mass_high', 'delay_2']],
    }

    cov = {}
    for name, parts in policies.items():
        all_eps = []
        all_keys = []
        all_block0 = []
        all_eff0 = []
        all_act = []
        all_contact = []
        all_block_all = []
        for v, gids in parts:
            d = h5_data[v]
            for g in gids:
                ep_id = int(d['source_episode'][g])
                st_id = int(d['source_start'][g])
                # Two windows per group: latent starts 0 and 10
                for w_start in [0, 10]:
                    all_eps.append(ep_id)
                    all_keys.append((ep_id, st_id, w_start))
                    all_block0.append(d['block_pos'][g, w_start])
                    all_eff0.append(d['effector_pos'][g, w_start])
                    all_block_all.append(d['block_pos'][g, w_start:w_start + 10])
                    all_act.append(d['action'][g, w_start * 5:(w_start + 10) * 5])
                    all_contact.append(d['contact'][g, w_start:w_start + 10])

        # Group-level dynamical source keys (ep, start)
        grp_keys = [(ep_id, st_id) for (ep_id, st_id, ws) in all_keys if ws == 0]
        from collections import Counter
        grp_counts = Counter(grp_keys)
        mult_hist = dict(sorted(Counter(grp_counts.values()).items()))

        block0 = np.asarray(all_block0)       # (384, 3)
        eff0 = np.asarray(all_eff0)           # (384, 3)
        act = np.asarray(all_act)             # (384, 50, 5)
        contact = np.asarray(all_contact)     # (384, 10)

        # Unique initial block positions (dedup by (ep, st, ws))
        uniq_idx = {}
        for i, k in enumerate(all_keys):
            if k not in uniq_idx:
                uniq_idx[k] = i
        u_idx = list(uniq_idx.values())
        u_block0 = block0[u_idx]
        u_eff0 = eff0[u_idx]
        u_act = act[u_idx]

        # Mean nearest-neighbor distance among unique initial states (6D block+eff)
        u_state0 = np.concatenate([u_block0, u_eff0], axis=-1)
        dists = np.linalg.norm(u_state0[:, None, :] - u_state0[None, :, :], axis=-1)
        np.fill_diagonal(dists, np.inf)
        nn_dist = float(dists.min(axis=1).mean())

        cov[name] = dict(
            total_window_records=len(all_keys),
            distinct_source_episodes=len(set(all_eps)),
            distinct_group_dynamical_starts=len(grp_counts),
            distinct_window_dynamical_starts=len(u_idx),
            group_reuse_multiplicity_hist={str(k): int(v) for k, v in mult_hist.items()},
            mean_group_reuse_multiplicity=float(len(grp_keys) / len(grp_counts)),
            unique_block0_std_m=np.std(u_block0, axis=0).tolist(),
            unique_block0_trace_var_m2=float(np.var(u_block0, axis=0).sum()),
            unique_eff0_trace_var_m2=float(np.var(u_eff0, axis=0).sum()),
            unique_state0_mean_nn_dist_m=nn_dist,
            all_windows_action_norm_mean=float(np.linalg.norm(act, axis=-1).mean()),
            all_windows_action_norm_std=float(np.linalg.norm(act, axis=-1).std()),
            unique_action_trace_var=float(np.var(u_act.reshape(-1, 5), axis=0).sum()),
            contact_frame_fraction=float(contact.mean()),
        )

    (OUT / 'source_coverage_audit.json').write_text(json.dumps(cov, indent=2) + '\n')
    return cov


def compare_crossed(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape[1] == b.shape[1] == 64
    rng = np.random.default_rng(20261030)
    groups = rng.integers(0, 64, (10000, 64))
    delta = b.mean(0) - a.mean(0)
    conditional = delta[groups].mean(1)
    sa = rng.integers(0, len(a), (10000, len(a)))
    sb = rng.integers(0, len(b), (10000, len(b)))
    dd = b[sb].mean(1) - a[sa].mean(1)
    crossed = np.take_along_axis(dd, groups, axis=1).mean(1)
    return dict(
        mean_delta=float(delta.mean()),
        relative_change=float(delta.mean() / a.mean()) if abs(a.mean()) > 1e-12 else None,
        conditional_ci95=np.percentile(conditional, [2.5, 97.5]).tolist(),
        seed_group_ci95=np.percentile(crossed, [2.5, 97.5]).tolist(),
    )


def summarize_all():
    evals = {tag: json.loads((EVAL_DIR / f'{tag}.json').read_text()) for tag in TAGS}
    families = {
        'state': ['d8_cf_state_s0', 'd8_cf_state_s1', 'd10_cf_state_s3'],
        'paired': ['d8_cf_mechanism_s0', 'd8_cf_mechanism_s1', 'd8_cf_mechanism_s2'],
        'unpaired': ['d11_cf_unpaired_s0', 'd11_cf_unpaired_s1', 'd11_cf_unpaired_s2'],
    }
    extra_families = {
        'state_s012': ['d8_cf_state_s0', 'd8_cf_state_s1', 'd9_cf_state_s2'],
        'state_s0123': ['d8_cf_state_s0', 'd8_cf_state_s1', 'd9_cf_state_s2', 'd10_cf_state_s3'],
        'mass_only': ['d9_cf_mass_s0', 'd9_cf_mass_s1'],
        'delay_only': ['d9_cf_delay_s0', 'd9_cf_delay_s1'],
    }

    summary = dict(
        calib_scales={},
        probe_validation={},
        principal={},
        single_factor={},
        state_seed2_sensitivity={},
        per_seed={},
    )

    # Calibration scales & probe validation
    for arm, tags in {**families, **extra_families}.items():
        scales = [evals[t]['calib_scale'] for t in tags]
        summary['calib_scales'][arm] = {
            k: dict(
                mean=float(np.mean([s[k] for s in scales])),
                std=float(np.std([s[k] for s in scales], ddof=1)) if len(scales) > 1 else 0.0,
                per_seed=[s[k] for s in scales],
            )
            for k in ['mean_std', 'rms_std', 'mean_var']
        }
        for pname in ['ridge_val', 'mlp_val']:
            vals = [evals[t][pname] for t in tags]
            summary['probe_validation'].setdefault(arm, {})[pname] = {
                k: dict(
                    mean=float(np.mean([v[k] for v in vals])),
                    std=float(np.std([v[k] for v in vals], ddof=1)) if len(vals) > 1 else 0.0,
                )
                for k in ['val_block_euclidean_m', 'val_effector_euclidean_m', 'val_r2_block', 'val_r2_effector', 'val_r2_all']
            }

    # Principal 3-arm comparisons across all variants & metrics
    all_metric_names = list(evals['d8_cf_state_s0']['variants']['mass_high_delay_2']['metrics'].keys())
    for variant in VARIANTS:
        summary['principal'][variant] = {}
        for m in all_metric_names:
            mats = {
                arm: [evals[tag]['variants'][variant]['metrics'][m]['per_group'] for tag in tags]
                for arm, tags in families.items()
            }
            arm_stats = {}
            for arm, mat in mats.items():
                arr = np.asarray(mat, dtype=float)
                arm_stats[arm] = dict(
                    mean=float(arr.mean()),
                    seed_std=float(arr.mean(1).std(ddof=1)),
                    seed_means=arr.mean(1).tolist(),
                )
            comps = {
                f'{b}_minus_{a}': compare_crossed(mats[a], mats[b])
                for a, b in [('state', 'paired'), ('state', 'unpaired'), ('unpaired', 'paired')]
            }
            summary['principal'][variant][m] = dict(arms=arm_stats, comparisons=comps)

    # Single-factor d9 summary on all 4 variants
    sf_metrics = [
        'teacher_latent_mse', 'rollout_latent_mse', 'rollout_latent_std_mse',
        'rollout_latent_tvar_norm_mse', 'rollout_latent_cosine_error',
        'copylast_latent_mse', 'meanlatent_latent_mse',
        'ridge_observed_block_euclidean_m', 'ridge_teacher_block_euclidean_m', 'ridge_rollout_block_euclidean_m',
        'ridge_rollout_effector_euclidean_m',
        'mlp_observed_block_euclidean_m', 'mlp_rollout_block_euclidean_m',
    ]
    for variant in VARIANTS:
        summary['single_factor'][variant] = {}
        for m in sf_metrics:
            s_mat = [evals[t]['variants'][variant]['metrics'][m]['per_group'] for t in families['state']]
            p_mat = [evals[t]['variants'][variant]['metrics'][m]['per_group'] for t in families['paired']]
            entry = {}
            for sf_arm in ['mass_only', 'delay_only']:
                mat = [evals[t]['variants'][variant]['metrics'][m]['per_group'] for t in extra_families[sf_arm]]
                arr = np.asarray(mat, dtype=float)
                entry[sf_arm] = dict(
                    mean=float(arr.mean()),
                    seed_std=float(arr.mean(1).std(ddof=1)),
                    seed_means=arr.mean(1).tolist(),
                    minus_state=compare_crossed(s_mat, mat),
                    minus_paired=compare_crossed(p_mat, mat),
                )
            summary['single_factor'][variant][m] = entry

    # State seed-2 sensitivity on MD
    for m in ['rollout_latent_mse', 'rollout_latent_std_mse', 'rollout_latent_tvar_norm_mse', 'rollout_latent_cosine_error', 'ridge_rollout_block_euclidean_m', 'mlp_rollout_block_euclidean_m']:
        p_mat = [evals[t]['variants']['mass_high_delay_2']['metrics'][m]['per_group'] for t in families['paired']]
        s012 = [evals[t]['variants']['mass_high_delay_2']['metrics'][m]['per_group'] for t in extra_families['state_s012']]
        s0123 = [evals[t]['variants']['mass_high_delay_2']['metrics'][m]['per_group'] for t in extra_families['state_s0123']]
        summary['state_seed2_sensitivity'][m] = dict(
            state_s012_mean=float(np.mean(s012)),
            paired_minus_state_s012=compare_crossed(s012, p_mat),
            state_s0123_mean=float(np.mean(s0123)),
            paired_minus_state_s0123=compare_crossed(s0123, p_mat),
        )

    # Per-seed table on MD
    for tag in TAGS:
        md = evals[tag]['variants']['mass_high_delay_2']['metrics']
        summary['per_seed'][tag] = dict(
            calib_mean_std=evals[tag]['calib_scale']['mean_std'],
            calib_mean_var=evals[tag]['calib_scale']['mean_var'],
            teacher_mse=md['teacher_latent_mse']['mean'],
            teacher_cos=md['teacher_latent_cosine_error']['mean'],
            rollout_mse=md['rollout_latent_mse']['mean'],
            rollout_std_mse=md['rollout_latent_std_mse']['mean'],
            rollout_tvar_norm_mse=md['rollout_latent_tvar_norm_mse']['mean'],
            rollout_cos=md['rollout_latent_cosine_error']['mean'],
            copylast_mse=md['copylast_latent_mse']['mean'],
            meanlatent_mse=md['meanlatent_latent_mse']['mean'],
            ridge_obs_block_cm=md['ridge_observed_block_euclidean_m']['mean'] * 100.0,
            ridge_tf_block_cm=md['ridge_teacher_block_euclidean_m']['mean'] * 100.0,
            ridge_roll_block_cm=md['ridge_rollout_block_euclidean_m']['mean'] * 100.0,
            ridge_roll_eff_cm=md['ridge_rollout_effector_euclidean_m']['mean'] * 100.0,
            mlp_obs_block_cm=md['mlp_observed_block_euclidean_m']['mean'] * 100.0,
            mlp_tf_block_cm=md['mlp_teacher_block_euclidean_m']['mean'] * 100.0,
            mlp_roll_block_cm=md['mlp_rollout_block_euclidean_m']['mean'] * 100.0,
            mlp_roll_eff_cm=md['mlp_rollout_effector_euclidean_m']['mean'] * 100.0,
        )

    (OUT / 'r2_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print('SUMMARY_SAVED', OUT / 'r2_summary.json', flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    print('Running source coverage audit...', flush=True)
    compute_source_coverage_audit()
    print('Source coverage audit done.', flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(eval_one_tag, tag): tag for tag in TAGS}
        for fut in as_completed(futs):
            tag, status = fut.result()
            print(f'DONE {tag}: {status}', flush=True)
    print(f'All {len(TAGS)} evals done in {time.time() - t0:.1f}s', flush=True)
    summarize_all()


if __name__ == '__main__':
    main()
