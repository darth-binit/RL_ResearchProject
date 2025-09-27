from __future__ import annotations
import argparse, pickle
from pathlib import Path
import sys

import numpy as np
import copy, math
from collections import deque, defaultdict, Counter
import yaml

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from model.utils import (
    set_global_seed, build_optimizer_for_agent, _smooth_curriculum_schedule, _apply_env_knobs_safely,
    RunningMeanStd, dump_bad_episode, _dense_upper_bound_oracle, _summarize_reward_components,
    _curriculum_phase_for_iter, apply_curriculum_phase, _linstep, _simple_auc, _brier
)
from model.env import MultiDistrictDisasterEnv
from model.agent import ARMaskedPPO_KRows_LSTM
from model.masks import build_masks_from_env, _qtybin_to_units
from model.precompute_paths import convert_to_simple_graph as make_simple_graph
import osmnx as ox, networkx as nx, geopandas as gpd

##------ device to run -----

def pick_device(requested: str = "cuda", gpu_index: int = 0) -> torch.device:
    """
    Returns a torch.device based on availability and the user's request.
    Priorities:
      1) CUDA (with index) if requested=="cuda" and available
      2) MPS (Apple Silicon) if requested in {"mps","auto"} and available
      3) CPU
    """
    requested = (requested or "auto").lower()
    # CUDA path
    if requested in {"cuda", "auto"} and torch.cuda.is_available():
        if gpu_index is not None:
            torch.cuda.set_device(gpu_index)
        dev = torch.device(f"cuda:{gpu_index}")
        # Nice-to-have performance toggles
        torch.backends.cudnn.benchmark = True
        print(f"[device] Using CUDA:{gpu_index} → {torch.cuda.get_device_name(dev)}", file=sys.stderr)
        return dev
    # Apple Silicon path
    if requested in {"mps", "auto"} and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        dev = torch.device("mps")
        print("[device] Using Apple MPS", file=sys.stderr)
        return dev
    # CPU fallback
    print("[device] Using CPU", file=sys.stderr)
    return torch.device("cpu")

# === Training with diagnostics ===
def train_pdppo_multi_AR(
        env, agent,
        total_iters=600,
        steps_per_iter=256,
        k_actions_per_step=3,
        gamma=0.99, lam=0.95, clip_eps=0.2, gae_horizon=96, update_epochs=4,
        device="cpu",
        warmup_iters=300,
        mask_scheme_warmup="hard_truth",
        mask_scheme_main="minimal_sane",
        mix_alpha=0.9,
        entropy_coef=0.03,
        use_oracle_baseline=False,
        critic_polish=False,
        verbose=True,
):

    agent.to(device)
    opt = build_optimizer_for_agent(agent)

    ## suppose to be kl_stop and target_kl
    ent_min, ent_max = 0.01, 0.06
    entropy_coef_base = float(entropy_coef)

    # init
    obs_np, _ = env.reset()
    obs = torch.tensor(obs_np, dtype=torch.float32, device=device)
    hc  = agent.init_hidden(1, device) if hasattr(agent, "init_hidden") else None
    agent.train()

    # # <<< NEW: detect deterministic once >>>
    # is_det = (getattr(env, "mode", None) == "deterministic")

    logs = {
        "policy_losses": [], "state_vloss": [], "post_vloss": [],
        "entropy": [], "iter_rewards": [], "episode_returns": [],
        "approx_kl": [], "ratio_mean": [], "ratio_p05": [], "ratio_p95": [],
        "grad_norm": [], "adv_mean": [], "adv_std": [], "ret_mean": [], "ret_std": [],
        "vpost_r2": [], "valid_z": [], "valid_m": [], "valid_r": [], "valid_t": [], "valid_q": [],
        "H_zone": [], "H_mode": [], "H_res": [], "H_trips": [], "H_qty": [],
        "mask_zone_frac": [], "mask_mode_frac": [], "mask_res_frac": [], "mask_trips_frac": [], "mask_qty_frac": [],
        "fail_total": [], "fail_endpoint": [], "fail_no_road": [], "fail_no_air": [], "fail_cap": [],
        "vnorm_mean": [], "vnorm_std": [],
        "reward": [], "R_help": [], "R_cov": [], "R_deq": [],
        "P_cost": [], "P_failU": [], "P_block": [], "P_noops": [], "R_raeb": [],
        "frac_reduction": [], "cost_per_unit_fixedscale": [], "noops_term": [],
        "debug_log": [], "episode_returns_by_iter": [], "oracle_reward": [], "oracle_ratio": [],
    }

    rms_returns = RunningMeanStd()
    ep_return = 0.0

    bel_pred_hist = deque(maxlen=8192)  # each item is (N,3) float32: road, air, sortie
    bel_tgt_hist  = deque(maxlen=8192)
    alpha_gate = 0.0

    import numpy as np
    for it in tqdm(range(total_iters), desc="AR-PPO"):

        # --- for debuging agent action
        sampled_actions_this_iter = []
        agg_mode  = Counter(); agg_zone  = Counter(); agg_trips = Counter(); agg_qty = Counter()
        MAX_SAMPLE_ROWS = 10

        # ----- curriculum -----
        per_iter_logs = []  # <- fixes your NameError; used only for optional prints
        belief_pred_buf = []   # (T, Z, 3) float
        belief_tgt_buf  = []   # (T, Z, 3) float (labels from t+1 state)

        phase_name = _curriculum_phase_for_iter(it, warmup_iters)
        apply_curriculum_phase(env, phase_name)

        update_epochs_local = 4 if phase_name == "full_stochastic" else update_epochs # decide update epoch by phase

        # smooth schedule on top of your phase switch
        sched = _smooth_curriculum_schedule(
            it, total_iters=total_iters,
            warm_iters=180, mild_iters=120,  # 150 hard, 150 mild, rest full
            trans_warm2mild=80, trans_mild2full=80)

        entropy_coef_eff = float(np.clip(entropy_coef_base * (1.0 - 0.45 * sched['k_stoch']), ent_min, ent_max))
        _apply_env_knobs_safely(env, sched)

        mask_scheme = mask_scheme_warmup if phase_name == "warm_stationary" else mask_scheme_main

        # use the smoother schedule to decide rollout length & oracle mix
        steps_this_iter = (512 if phase_name == "warm_stationary" else 384 if phase_name == "mild_stochastic"
        else steps_per_iter)

        use_oracle_baseline_local = (use_oracle_baseline and sched["use_oracle"])
        mix_alpha_local = float(sched["oracle_alpha"])

        # rollout buffers
        per_iter_returns = []
        obs_buf, actK_buf, logp_old_buf = [], [], []
        rew_buf, done_buf = [], []
        v_state_buf, v_post_buf = [], []
        mask_buf, hc_buf = [], []
        iter_reward_sum = 0.0

        oracle_steps, oracle_buf, step_rewards = [], [], []

        fail_agg = {"total" :0, "endpoint" :0, "no_road" :0, "no_air" :0, "cap_exhausted" :0}

        # ----- rollout -----
        for _ in range(steps_this_iter):
            # --- belief prediction from current obs ---
            with torch.no_grad():
                bb_logits = agent.belief_logits(obs.unsqueeze(0), hc)  # (1,Z,3)
                bb = torch.sigmoid(bb_logits)
                p_open = bb.squeeze(0).detach().cpu().numpy()        # (Z,3) numpy
                # collapse to "any mode looks open" (soft OR) for zone steering
                p_any_head = p_open[..., 0] + p_open[..., 1] - p_open[..., 0 ] *p_open[..., 1]
                p_sortie_head = p_open[..., 2]

            # --- EMA belief maintained by env (teacher) --- only for MILD
            if not hasattr(env, "_p_open_road"):
                Z = int(env.num_zones)
                env._p_open_road = np.full(Z, 0.7, dtype=np.float32)
                env._p_open_air  = np.full(Z, 0.7, dtype=np.float32)
                env._belief_alpha = 0.15

            p_any_ema = env._p_open_road + env._p_open_air - env._p_open_road * env._p_open_air
            p_any_ema = p_any_ema.astype(np.float32)

            # better: compute directly from your existing schedule windows (same as _smooth_curriculum_schedule)
            t_warm_end = 180  # match call warm_iters=180
            t_mild_end = t_warm_end + 120
            alpha_sched = _linstep(0.0, 1.0, t_mild_end - 80, t_mild_end + 80, it)  # trans_mild2full=80

            # quality gate (smoothed across iters); defaults to 0.0 early on
            alpha_head = float(np.clip(alpha_sched * alpha_gate, 0.0, 1.0))

            # steering belief:
            if phase_name == "warm_stationary":
                p_mix = np.zeros_like(p_any_ema, dtype=np.float32)  # no steering
            elif phase_name == "mild_stochastic":
                p_mix = p_any_ema                                 # EMA only
            else:  # full_stochastic
                p_mix = (1.0 - alpha_head) * p_any_ema + alpha_head * p_any_head


            respect = False
            mp = build_masks_from_env(env, scheme=mask_scheme, respect_closures=respect)  # start respecting closures in mild/full)
            # if phase_name != "warm_stationary":
            #     mp["mode_mask_for_zone"] = np.ones_like(mp["mode_mask_for_zone"], dtype=np.int8)
            mp["zone_belief"] = p_mix.astype(np.float32)
            mp["p_sortie_ok"]  = p_sortie_head.astype(np.float32)
            mp["qty_penalty"] = float(sched.get("qty_penalty", 0.0))

            # ----- Observational mode masks (no leakage) -----
            tau_mode = 0.35  # threshold; tune 0.3..0.5

            # Mix EMA with head only in full_stochastic and only as gated by alpha_head
            p_road_obs = (env._p_open_road if phase_name != "full_stochastic"
                          else (1.0 - alpha_head) * env._p_open_road + alpha_head * p_open[..., 0])
            p_air_obs  = (env._p_open_air  if phase_name != "full_stochastic"
                          else (1.0 - alpha_head) * env._p_open_air  + alpha_head * p_open[..., 1])

            obs_mode_mask = np.stack([
                (p_road_obs > tau_mode).astype(np.int8),
                (p_air_obs  > tau_mode).astype(np.int8)
            ], axis=1)  # (Z,2)

            if "mode_mask_for_zone" in mp:
                mm = np.asarray(mp["mode_mask_for_zone"], dtype=np.int8)
                mp["mode_mask_for_zone"] = (mm & obs_mode_mask).astype(np.int8)
            else:
                mp["mode_mask_for_zone"] = obs_mode_mask.astype(np.int8)

            # Zone must have at least one feasible mode and one feasible resource
            modes_any = (mp["mode_mask_for_zone"].sum(axis=1) > 0).astype(np.int8)
            res_any   = (mp["res_mask_for_zone"].sum(axis=1) > 0).astype(np.int8)
            mp["zone_mask"] = (mp["zone_mask"].astype(np.int8) & modes_any & res_any).astype(np.int8)

            belief_pred_buf.append(p_open.astype(np.float32))

            # ---- Disable steering in warm + mild; keep masks only ----
            if (phase_name == "full_stochastic" and getattr(env, "use_belief_bias", False) and alpha_head < 0.5):
                mp["belief_bias_beta"] = float(getattr(env, "belief_bias_beta", 0.3))
            else:
                mp.pop("belief_bias_beta", None)

            mp["sortie_bias_beta"] = float(sched.get("sortie_bias_beta" ,0.0))

            # ---- Per-(zone,resource,TRIPS) qty mask ----
            Q = int(env.action_space.nvec[2])  # qty bins
            T = int(env.action_space.nvec[3])  # trips bins (0..max)

            qty_masks_zrt = np.zeros((env.num_zones, env.num_resources, T, Q), dtype=np.int8)

            for z in range(env.num_zones):
                for r in range(env.num_resources):
                    # ceiling for TOTAL units at this step for (z,r)
                    max_units = int(min(float(env.demand[z, r]),
                                        float(env.depot_stock[r]),
                                        float(env.max_dispatch_per_resource[r])))
                    for tbin in range(T):
                        trips_cnt = tbin
                        allowed = [0] * Q
                        for qbin in range(1, Q):             # bin 0 forbidden by design
                            units_per_trip = int(_qtybin_to_units(env, qbin))
                            total_units = trips_cnt * units_per_trip
                            allowed[qbin] = 1 if total_units <= max_units else 0
                        qty_masks_zrt[z, r, tbin] = np.asarray(allowed, dtype=np.int8)

            # keep the legacy (Z,R,Q) view by "any trips"
            qty_masks_any = qty_masks_zrt.any(axis=2).astype(np.int8)      # (Z,R,Q)

            mp["qty_mask_zrt"] = qty_masks_zrt    # (Z,R,T,Q)
            mp["qty_mask_zr"]  = qty_masks_any    # (Z,R,Q)

            # --- Per-(z,r) scarcity features for qty conditioning ---
            # stock fraction per resource, normalized to reset-time scale
            stock_scale = getattr(env, "_stock_scale", np.maximum(np.asarray(env.depot_stock_initial, float), 1.0))
            stock = np.asarray(env.depot_stock, float).reshape(-1)[:env.num_resources]
            stock_frac = (stock / (np.asarray(stock_scale, float) + 1e-6)).clip(0.0, 1.0).astype(np.float32)
            stock_frac_tile = np.tile(stock_frac[None, :], (env.num_zones, 1))  # (Z,R)

            # demand “gap” (here: normalized current demand); consistent with env.get_state
            droll = getattr(env, "demand_roll_max", None)
            if droll is None or droll.shape != env.demand.shape:
                droll = np.maximum(env.demand, 50.0)  # same guard as get_state
            demand_gap = (env.demand / (droll + 1e-6)).clip(0.0, 1.0).astype(np.float32)  # (Z,R)

            qty_extra = np.stack([stock_frac_tile, demand_gap], axis=-1)  # (Z,R,2), float32

            mp["qty_extra"] = qty_extra


            # --- Propagate qty feasibility up to (z,r) and zone ---
            m_zr_any = qty_masks_zrt.any(axis=(2, 3)).astype(np.int8)
            mp["res_mask_for_zone"] = (mp["res_mask_for_zone"].astype(np.int8) & m_zr_any).astype(np.int8)

            # If a zone has no feasible resource this step, make the zone invalid
            zone_has_any_res = (mp["res_mask_for_zone"].sum(axis=1) > 0).astype(np.int8)
            mp["zone_mask"] = (mp["zone_mask"].astype(np.int8) & zone_has_any_res).astype(np.int8)

            mask_buf.append(mp)

            # step-time mask tightness diagnostics
            logs.setdefault("qty_mask_bins_mean_trips", []).append(float(np.mean(mp["qty_mask_zrt"])))  # (Z,R,T,Q)
            logs.setdefault("qty_mask_bins_mean", []).append(float(np.mean(mp["qty_mask_zr"])))         # (Z,R,Q)

            hc_store = (hc[0].detach().clone(), hc[1].detach().clone()) if isinstance(hc, tuple) else hc.detach().clone()
            hc_buf.append(hc_store)

            mp_for_sample = copy.deepcopy(mp)
            mp_for_sample["qty_penalty"] = 0.0
            mp_for_sample["qty_extra"] = qty_extra

            actions_k, joint_logp, hc_new = agent.sample_k(obs, k_actions_per_step, mp_for_sample, hc)
            action_batch = actions_k.detach().cpu().numpy().astype("int64").tolist()

            # ---- Debug: sample/aggregate actions for this iteration ----
            for row in action_batch:
                z, r, q, t, m = int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(row[4])
                if len(sampled_actions_this_iter) < MAX_SAMPLE_ROWS:
                    sampled_actions_this_iter.append((z, r, m, q, t))
                agg_mode.update([m]); agg_zone.update([z]); agg_trips.update([t]); agg_qty.update([q])

            # ----- ORACLE: compute only if requested -----
            if use_oracle_baseline_local:
                oracle_step = _dense_upper_bound_oracle(env, mp, k_actions_per_step)
                oracle_steps.append(float(oracle_step))
                oracle_buf.append(float(oracle_step))

            # let the env’s reward gate see our belief for this step
            try:
                env.last_zone_belief_any[:] = p_mix
            except Exception:
                env.last_zone_belief_any = p_mix.copy()

            # quick diag: how many chosen rows had NO qty available? later remove
            bad_rows = 0
            for row in action_batch:
                z, r = int(row[0]), int(row[1])
                if mp["qty_mask_zr"][z, r].sum() == 0:
                    bad_rows += 1
            if "bad_zr_frac" not in logs:
                logs["bad_zr_frac"] = []
            logs["bad_zr_frac"].append(bad_rows / max(1, len(action_batch)))

            zero_rows = 0
            if "qty_mask_zrt" in mp:
                for row in action_batch:
                    z, r, q, t, m = map(int, row)
                    if mp["qty_mask_zrt"][z, r, t].sum() == 0:
                        zero_rows += 1
            logs.setdefault("zero_feasible_frac", []).append(zero_rows / max(1, len(action_batch)))

            next_obs_np, reward, done, _, info = env.step(action_batch)

            # depot-side access at t+1
            depot_road_ok = bool(env.is_accessible(env.depots_idx, "Road"))
            depot_air_ok  = bool(env.is_accessible(env.depots_idx, "Air"))

            # label = whether each zone can be serviced via Road/Air at t+1
            road_ok = np.array \
                ([1.0 if (depot_road_ok and env.is_accessible(z, "Road")) else 0.0 for z in range(env.num_zones)], dtype=np.float32)
            air_ok = np.array \
                ([1.0 if (depot_air_ok and env.is_accessible(z, "Air")) else 0.0 for z in range(env.num_zones)], dtype=np.float32)

            # sortie availability at t+1 (global, broadcast to all zones)
            sortie_ok_scalar = 1.0 if getattr(env, "air_sorties_left", 0) > 0 else 0.0
            sortie_ok = np.full(env.num_zones, sortie_ok_scalar, dtype=np.float32)

            # (Z,3): [road, air, air_sortie]
            belief_tgt_buf.append(np.stack([road_ok, air_ok, sortie_ok], axis=-1))

            # ---------- UPDATE PREDICTIVE BELIEFS (EMA) ----------
            if not hasattr(env, "_p_open_road"):
                # lazy-init if you didn’t do it inside env.reset()
                Z = int(env.num_zones)
                env._p_open_road = np.full(Z, 0.7, dtype=np.float32)
                env._p_open_air  = np.full(Z, 0.7, dtype=np.float32)
                env._belief_alpha = 0.15

            alpha = float(getattr(env, "_belief_alpha", 0.15))

            # We consider a corridor "open next step" only if both depot-side and zone-side
            # are open for that mode (matches your masking logic).

            open_road = np.zeros(env.num_zones, dtype=np.float32)
            open_air  = np.zeros(env.num_zones, dtype=np.float32)
            for z in range(env.num_zones):
                open_road[z] = 1.0 if (depot_road_ok and env.is_accessible(z, "Road")) else 0.0
                open_air[z]  = 1.0 if (depot_air_ok  and env.is_accessible(z, "Air"))  else 0.0

            # EMA toward "next" observed openness
            env._p_open_road = (1.0 - alpha) * env._p_open_road + alpha * open_road
            env._p_open_air  = (1.0 - alpha) * env._p_open_air  + alpha * open_air


            if use_oracle_baseline_local:
                step_rewards.append(float(reward))

            if getattr(env, "reward_log", None):
                per_iter_logs.append(env.reward_log[-1].copy())

            v_state, v_post, _ = agent.forward(obs.unsqueeze(0), hc)
            obs_buf.append(obs.detach().cpu().numpy())
            actK_buf.append(actions_k.detach().cpu())
            logp_old_buf.append(joint_logp.detach().cpu())
            v_state_buf.append(v_state.squeeze(0).detach().cpu())
            v_post_buf.append(v_post.squeeze(0).detach().cpu())
            rew_buf.append(float(reward)); done_buf.append(float(done))

            iter_reward_sum += float(reward); ep_return += float(reward)

            if "fail_reasons_counts" in info:
                d = info["fail_reasons_counts"]
                fail_agg["endpoint"]      += int(d.get("endpoint_blocked", 0))
                fail_agg["no_road"]       += int(d.get("no_road_path", 0))
                fail_agg["no_air"]        += int(d.get("no_air_path", 0))
                fail_agg["cap_exhausted"] += int(d.get("cap_exhausted", 0))
                fail_agg["total"]         += sum(int(v) for v in d.values())

            obs = torch.tensor(next_obs_np, dtype=torch.float32, device=device)
            hc  = agent.init_hidden(1, device) if (done and hasattr(agent, "init_hidden")) else hc_new
            if done:
                logs["episode_returns"].append(ep_return)
                per_iter_returns.append(ep_return)
                dump_bad_episode(env, thresh=-20.0)
                ep_return = 0.0
                obs_np, _ = env.reset()
                obs = torch.tensor(obs_np, dtype=torch.float32, device=device)
                hc  = agent.init_hidden(1, device) if hasattr(agent, "init_hidden") else hc

        # --- per-iter episode returns summary (do this ONCE per iteration) ---
        logs["episode_returns_by_iter"].append(per_iter_returns)
        if verbose:
            n_ep = len(per_iter_returns)
            mean_ep = float(np.mean(per_iter_returns)) if n_ep else float('nan')
            print(f"[iter {it:03d}] episodes this iter = {n_ep}; mean return = {mean_ep:.3f}")
            if n_ep:
                msg = ", ".join(f"{r:.3f}" for r in per_iter_returns)
                print(f"           returns: {msg}")

        # --- ORACLE summaries (or NaN if disabled) ---
        if use_oracle_baseline_local and oracle_steps:
            mean_oracle = float(np.mean(oracle_steps))
            mean_agent  = float(np.mean(step_rewards)) if step_rewards else 0.0
            ratio = (mean_agent / (mean_oracle + 1e-8)) if mean_oracle > 0.0 else 0.0
        else:
            mean_oracle = mean_agent = ratio = 0.0  # ← avoid NaN spam

        logs["oracle_reward"].append(mean_oracle)
        logs["oracle_ratio"].append(ratio)

        # ---- per-iter reward calibration summary (once per iter) ----
        rc = _summarize_reward_components(env, tail=steps_this_iter)
        if "reward_log_by_iter" not in logs:
            logs["reward_log_by_iter"] = []
        logs["reward_log_by_iter"].append(per_iter_logs)
        # --- quick spike detector over this rollout ---
        spikes = []
        if rc["p95_time_delay_pen"] > 0.55: spikes.append(f"time95={rc['p95_time_delay_pen']:.2f}")
        if rc["max_time_delay_pen"] > 0.90: spikes.append(f"timeMax={rc['max_time_delay_pen']:.2f}")
        if rc["p95_P_cost"] > 0.60:        spikes.append(f"cost95={rc['p95_P_cost']:.2f}")
        if rc["p95_P_block"] > 0.25:       spikes.append(f"block95={rc['p95_P_block']:.2f}")
        if np.isnan(logs["ret_mean"][-1]) if logs["ret_mean"] else False: spikes.append("ret=NaN")

        spike_msg = (" | spikes: " + ", ".join(spikes)) if spikes else ""

        if verbose:
            print(
                f"[iter {it:03d}] "
                f"R={rc.get('reward' ,0):.3f} | "
                f"help={rc.get('R_help' ,0):.3f} cov={rc.get('R_cov' ,0):.3f} deq={rc.get('R_deq' ,0):.3f} "
                f"| cost={rc.get('P_cost' ,0):.3f} failU={rc.get('P_failU' ,0):.3f} block={rc.get('P_block' ,0):.3f} noops={rc.get('P_noops' ,0):.3f} "
                f"| frac_red={rc.get('frac_reduction' ,0):.3f} cpu~={rc.get('cost_per_unit_fixedscale' ,0):.3f} noop={rc.get('noops_term' ,0):.2f} "
                f"| delay={rc.get('time_delay_pen' ,0):.3f} (road={rc.get('delay_road' ,0):.3f}, sw={rc.get('delay_switch' ,0):.3f}, redir={rc.get('delay_redirect' ,0):.3f}) "
                f"| p95(delay)={rc.get('p95_time_delay_pen' ,0):.2f} max(delay)={rc.get('max_time_delay_pen' ,0):.2f} cap_hits~{rc.get('air_cap_hits_mean' ,0):.2f} "
                f"| oracle_mean={mean_oracle:.3f} agent_mean={mean_agent:.3f} ratio={ratio:.3f}"
                f"{spike_msg}")

        if verbose and per_iter_logs:
            # worst offenders in this rollout
            r = per_iter_logs
            worst_idx = int(np.argmin([float(x.get("reward", 0.0)) for x in r]))
            w = r[worst_idx]
            print(
                f"      worst_step at t={w.get('timestep' ,'?')} "
                f"reward={w.get('reward' ,0):.3f} | "
                f"cost={w.get('P_cost' ,0):.3f} block={w.get('P_block' ,0):.3f} failU={w.get('P_failU' ,0):.3f} "
                f"delay={w.get('time_delay_pen' ,0):.3f} "
                f"(road={w.get('delay_road' ,0):.3f}, sw={w.get('delay_switch' ,0):.3f}, redir={w.get('delay_redirect' ,0):.3f}) "
                f"| trips={w.get('trips_used' ,0)} blocked_ev={w.get('blocked_events' ,0)} delivered={w.get('delivered_total' ,0):.1f}")

        def _topk(c: Counter, k=3):
            return ",".join(f"{k_}:{v}" for k_, v in c.most_common(k))

        if verbose:
            print(f"      actions(sample)={sampled_actions_this_iter} | "
                  f"modes[{_topk(agg_mode)}] zones[{_topk(agg_zone)}] "
                  f"trips[{_topk(agg_trips)}] qty[{_topk(agg_qty)}]")

        for k, v in rc.items():
            if k not in logs:
                logs[k] = []
            logs[k].append(v)

        # ---- mask coverage stats (averaged over rollout) ----
        z_f = []; m_f = []; r_f = []; t_f = []; q_f = []
        for mp in mask_buf:
            z_f.append(float(np.mean(mp.get("zone_mask", np.ones(env.num_zones)))))
            m_arr = np.asarray(mp.get("mode_mask_for_zone", []), dtype=float)
            r_arr = np.asarray(mp.get("res_mask_for_zone",  []), dtype=float)
            q_arr = np.asarray(mp.get("qty_mask",          []), dtype=float)
            if q_arr.size == 0 and "qty_mask_zr" in mp:
                q_arr = np.asarray(mp["qty_mask_zr"], dtype=float)  # fallback

            if mp.get("trips_mask", None) is not None:
                t_arr = np.asarray(mp["trips_mask"], dtype=float)               # user-supplied mask (Z,T) or (T,)
                t_f.append(float(np.mean(t_arr)))
            elif "qty_mask_zrt" in mp:
                # True when a (z,r,t) has ANY qty bin feasible → aggregate across r
                tm = (np.asarray(mp["qty_mask_zrt"], dtype=np.int8).sum(axis=3) > 0).astype(np.float32)  # (Z,R,T)
                t_f.append(float(tm.mean()))
            else:
                t_f.append(0.0)

            m_f.append(float(np.mean(m_arr)) if m_arr.size else 0.0)
            r_f.append(float(np.mean(r_arr)) if r_arr.size else 0.0)
            q_f.append(float(np.mean(q_arr)) if q_arr.size else 0.0)

        logs["valid_z"].append(float(np.mean(z_f)) if z_f else 0.0)
        logs["valid_m"].append(float(np.mean(m_f)) if m_f else 0.0)
        logs["valid_r"].append(float(np.mean(r_f)) if r_f else 0.0)
        logs["valid_t"].append(float(np.mean(t_f)) if t_f else 0.0)
        logs["valid_q"].append(float(np.mean(q_f)) if q_f else 0.0)
        logs["mask_zone_frac"].append(logs["valid_z"][-1])
        logs["mask_mode_frac"].append(logs["valid_m"][-1])
        logs["mask_res_frac"].append(logs["valid_r"][-1])
        logs["mask_trips_frac"].append(logs["valid_t"][-1])
        logs["mask_qty_frac"].append(logs["valid_q"][-1])

        logs["fail_total"].append(float(fail_agg["total"]))
        logs["fail_endpoint"].append(float(fail_agg["endpoint"]))
        logs["fail_no_road"].append(float(fail_agg["no_road"]))
        logs["fail_no_air"].append(float(fail_agg["no_air"]))
        logs["fail_cap"].append(float(fail_agg["cap_exhausted"]))

        # ---- tensorize rollout ----
        obs_t      = torch.tensor(np.array(obs_buf), dtype=torch.float32, device=device)
        actsK_t    = torch.tensor(np.array([a.numpy() for a in actK_buf]), dtype=torch.long, device=device)
        logp_old_t = torch.stack(logp_old_buf).to(device)
        rewards_t  = torch.tensor(rew_buf, dtype=torch.float32, device=device)
        dones_t    = torch.tensor(done_buf, dtype=torch.float32, device=device)
        v_state_t  = torch.stack(v_state_buf).to(device)
        v_post_t   = torch.stack(v_post_buf).to(device)
        belief_pred_t = torch.tensor(np.array(belief_pred_buf), dtype=torch.float32, device=device)  # (T,Z,3)
        belief_tgt_t  = torch.tensor(np.array(belief_tgt_buf),  dtype=torch.float32, device=device)  # (T,Z,3)

        # ---- qty vs scarcity correlations (per iteration) ----
        try:
            sel_z = actsK_t[..., 0].detach().cpu().numpy().ravel().astype(int)
            sel_r = actsK_t[..., 1].detach().cpu().numpy().ravel().astype(int)
            sel_q = actsK_t[..., 2].detach().cpu().numpy().ravel().astype(int)
            sel_t = actsK_t[..., 3].detach().cpu().numpy().ravel().astype(int)

            # use the last step's qty_extra as proxy for the iter (fine for correlation)
            QE_last = np.array(qty_extra, dtype=np.float32)  # (Z,R,2)
            stock = QE_last[..., 0]; dgap = QE_last[..., 1]

            q_units = np.array([_qtybin_to_units(env, q) for q in sel_q], dtype=np.float32)
            attempted = q_units * sel_t

            sf = stock[sel_z, sel_r].astype(np.float32)
            dg = dgap[sel_z, sel_r].astype(np.float32)

            def _pcorr(a, b):
                if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0: return np.nan
                a = (a - a.mean()) / (a.std() + 1e-8)
                b = (b - b.mean()) / (b.std() + 1e-8)
                return float((a * b).mean())

            logs.setdefault("corr_qty_stock", []).append(_pcorr(attempted, sf))   # expect negative
            logs.setdefault("corr_qty_dgap",  []).append(_pcorr(attempted, dg))   # expect positive
        except Exception:
            logs.setdefault("corr_qty_stock", []).append(np.nan)
            logs.setdefault("corr_qty_dgap",  []).append(np.nan)

        # --- qty diagnostics (one row per iter) --- this is for debugg later delete it please
        if "qty_penalty" not in logs: logs["qty_penalty"] = []
        if "alpha_gate_log" not in logs: logs["alpha_gate_log"] = []  # avoid clashing with your 'belief_alpha_gate'
        if "qty_hist" not in logs: logs["qty_hist"] = []

        logs["qty_penalty"].append(float(sched.get("qty_penalty", 0.0)))
        logs["alpha_gate_log"].append(float(alpha_gate))  # value used this iter

        q_sel = actsK_t[..., 2].detach().cpu().numpy().ravel().astype(np.int64)  # (T*K,)
        Q = int(getattr(agent, "Qdim", int(env.action_space.nvec[2])))
        hist = np.bincount(q_sel, minlength=Q)
        logs["qty_hist"].append(hist.tolist())

        t_sel = actsK_t[..., 3].detach().cpu().numpy().ravel().astype(np.int64)
        logs.setdefault("trips_zero_frac", []).append(float((t_sel == 0).mean()))

        # --- log head metrics on a rolling window ---
        pred_np = belief_pred_t.detach().cpu().numpy().reshape(-1, 3)
        tgt_np  = belief_tgt_t.detach().cpu().numpy().reshape(-1, 3)

        bel_pred_hist.append(pred_np)
        bel_tgt_hist.append(tgt_np)

        def _stack(dq):
            return np.vstack(list(dq)) if len(dq) > 0 else np.zeros((0 ,3), dtype=np.float32)

        P = _stack(bel_pred_hist)
        T = _stack(bel_tgt_hist)

        # Road & Air only (cols 0,1). We expect both classes present in rolling window.
        auc_road  = _simple_auc(T[: ,0], P[: ,0])
        auc_air   = _simple_auc(T[: ,1], P[: ,1])
        brier_road= _brier(T[: ,0], P[: ,0])
        brier_air = _brier(T[: ,1], P[: ,1])

        logs.setdefault("belief_auc_road", []).append(auc_road)
        logs.setdefault("belief_auc_air",  []).append(auc_air)
        logs.setdefault("belief_brier_road", []).append(brier_road)
        logs.setdefault("belief_brier_air",  []).append(brier_air)

        # ---- update the alpha gate (EMA) for the *next* iteration ----
        # gate goes to 1 when AUC≥0.90 and Brier≤0.12; ~0 around AUC≤0.70 or Brier≥0.22
        def _finite(x, default=0.0):
            return float(x) if np.isfinite(x) else float(default)

        q_auc   = np.nanmean([auc_road, auc_air])
        q_brier = np.nanmean([brier_road, brier_air])

        # If either aggregate is NaN, fall back to a neutral gate contribution.
        q_auc   = _finite(q_auc,   0.0)
        q_brier = _finite(q_brier, 0.22)   # 0.22 is your "bad" brier threshold

        gate_auc   = np.clip((q_auc - 0.55) / 0.15, 0.0, 1.0) if np.isfinite(q_auc)   else 0.0
        gate_brier = np.clip((0.18 - q_brier) / 0.08, 0.0, 1.0) if np.isfinite(q_brier) else 0.0
        gate = 0.5 * gate_auc + 0.5 * gate_brier
        gate = _finite(gate, 0.0)

        prev_alpha = _finite(alpha_gate, 0.0)
        alpha_gate = 0.75 * prev_alpha + 0.25 * gate

        logs.setdefault("belief_alpha_gate", []).append(alpha_gate)

        # ---- GAE (post critic) + optional oracle mixing
        with torch.no_grad():

            # ---- variance guard: λ schedule (mild→full) ----
            lam_local = float(np.clip(0.95 - 0.10 * sched["k_stoch"], 0.82, 0.95))

            adv = torch.zeros_like(rewards_t)
            last = 0.0; next_v = 0.0
            steps_seen = 0
            for t in reversed(range(rewards_t.size(0))):
                nonterm = 1.0 - dones_t[t]
                delta = rewards_t[t] + gamma * next_v * nonterm - v_post_t[t]
                last = delta + gamma * lam_local * nonterm * last
                adv[t] = last
                next_v = v_post_t[t]
                steps_seen += 1
                if steps_seen >= gae_horizon: # hardcut: stop letting far past influence the present
                    last = 0.0; next_v = 0.0; steps_seen = 0

            returns_t = adv + v_post_t

            # ----Trial phase please if it doesnt work remember to delete it -------
            eta = float(min(0.30, 0.25 * sched["k_stoch"]))  # 0 → 0.30 as stochasticity rises
            v_next = torch.roll(v_post_t, -1)
            v_next[-1] = 0.0                            # no bootstrap after terminal
            td0 = rewards_t + gamma * (1.0 - dones_t) * v_next
            returns_t = (1.0 - eta) * returns_t + eta * td0

            if use_oracle_baseline_local:
                # align oracle buffer to T and mix
                oracle_t = torch.as_tensor(np.array(oracle_buf), dtype=torch.float32, device=v_post_t.device)
                T = v_post_t.shape[0]
                if oracle_t.shape[0] < T:
                    oracle_t = torch.nn.functional.pad(oracle_t, (0, T - oracle_t.shape[0]))
                elif oracle_t.shape[0] > T:
                    oracle_t = oracle_t[:T]
                baseline = mix_alpha_local * v_post_t + (1.0 - mix_alpha_local) * oracle_t
            else:
                baseline = v_post_t

            adv = returns_t - baseline
            # adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8) ## if something wrong revert back
            # adv_norm = adv_norm.clamp(-3.0, 3.0)
            median = adv.median()
            mad = (adv - median).abs().median()
            scale = torch.clamp(1.4826 * mad, min = 1e-6) ##1.4826 = std-from-MAD
            adv_norm = ((adv -median) / scale).clamp(-3.0, 3.0)
            rms_returns.update(returns_t)

            logs["vnorm_mean"].append(float(rms_returns.mean))
            logs["vnorm_std"].append(float(rms_returns.var ** 0.5))
            logs["adv_mean"].append(float(adv.mean().item()))
            logs["adv_std"].append(float(adv.std().item()))
            logs["ret_mean"].append(float(returns_t.mean().item()))
            logs["ret_std"].append(float(returns_t.std().item()))

        # ---- PPO updates ----
        last_entropy = torch.tensor(0.0, device=device)
        p05 = p95 = 1.0
        vpost_r2 = float('nan')
        last_grad_norm = 0.0
        H_zone_sum = H_mode_sum = H_res_sum = H_trips_sum = H_qty_sum = 0.0
        H_count    = 0
        kl_beta = 0.0

        # before updates
        if phase_name == "full_stochastic":
            target_kl, kl_stop_factor = 0.05, 4.0   # was 0.03, 3.0
        else:
            target_kl, kl_stop_factor = 0.03, 5.0

        for _ in range(update_epochs_local):
            lp_new_list, ent_list = [], []
            per_iter_logs = []

            for t in range(obs_t.size(0)):
                ob   = obs_t[t].unsqueeze(0)
                acts = actsK_t[t]             # shape: (K, 5) — rows: [z, r, q, t, m]
                mp   = mask_buf[t]
                hc_t = hc_buf[t]

                assert acts.dim() == 2 and acts.size(1) == 5, f"acts has shape {acts.shape}, expected (K,5)"
                K = acts.size(0)

                # 1) log-prob with your AR + masks (unchanged)
                lp = agent.joint_logprob(ob, acts, mp, hc_t)
                lp_new_list.append(lp)

                # 2) joint-entropy across all 5 heads, matching AR conditioning
                feats, _ = agent.forward_core(ob, hc_t)

                # Zone entropy doesn't depend on a chosen row — compute once
                z_logits = agent._zone_logits_with_bias(feats, mp)
                Dz = torch.distributions.Categorical(logits=z_logits)
                Hz = Dz.entropy().mean()

                # For the remaining heads, entropy depends on the chosen (z,m,r,t) per row.
                # Average those entropies across the K rows.
                Hm = Hr = Ht = Hq = 0.0
                K = acts.size(0)

                for k in range(K):
                    z_k, r_k, q_k, t_k, m_k = acts[k]

                    # mode: condition on zone z_k
                    z_one  = F.one_hot(z_k, num_classes=agent.Zdim).float()
                    feats_z = feats + torch.tanh(agent.cond_z(z_one))

                    m_logits = agent.mode_head(feats_z)
                    m_logits = agent._masked_logits(m_logits, mp["mode_mask_for_zone"][int(z_k.item())])
                    Dm = torch.distributions.Categorical(logits=m_logits)
                    Hm = Hm + Dm.entropy().mean()

                    # resource: condition on (z_k, m_k)
                    m_one   = F.one_hot(m_k, num_classes=agent.Mdim).float()
                    feats_zm = feats_z + torch.tanh(agent.cond_m(m_one))
                    r_logits = agent._masked_logits(agent.res_head(feats_zm), mp["res_mask_for_zone"][int(z_k.item())])
                    Dr = torch.distributions.Categorical(logits=r_logits)
                    Hr = Hr + Dr.entropy().mean()

                    # trips: condition on (z_k, m_k, r_k)
                    r_one    = F.one_hot(r_k, num_classes=agent.Rdim).float()
                    feats_zmr = feats_zm + torch.tanh(agent.cond_r(r_one))
                    t_logits  = agent._masked_logits(agent.trips_head(feats_zmr), mp.get("trips_mask", None))
                    Dt = torch.distributions.Categorical(logits=t_logits)
                    Ht = Ht + Dt.entropy().mean()

                    # qty: condition on (z_k, m_k, r_k, t_k)
                    t_one     = F.one_hot(t_k, num_classes=agent.Tdim).float()
                    feats_zmrt = feats_zmr + torch.tanh(agent.cond_t(t_one))

                    extra = mp.get("qty_extra", None)
                    if extra is not None:
                        s = extra[int(z_k.item()), int(r_k.item())]
                        s = torch.as_tensor(s, dtype=feats_zmrt.dtype, device=feats_zmrt.device).unsqueeze(0)
                        feats_zmrt = agent._apply_qty_film(feats_zmrt, s)

                    q_mask = mp.get("qty_mask", None)
                    if "qty_mask_zr" in mp:
                        q_mask_zr = mp["qty_mask_zr"][int(z_k.item()), int(r_k.item())]
                        q_mask = q_mask_zr if q_mask is None else (np.asarray(q_mask) & np.asarray(q_mask_zr))

                    # ---- Fallback: ensure at least one qty bin is legal (prefer bin 1; bin 0 is forbidden) ----
                    q_mask = np.asarray(q_mask, dtype=np.int8)
                    if q_mask.sum() == 0:
                        q_mask = np.zeros(agent.Qdim, dtype=np.int8)
                        q_mask[1 if agent.Qdim > 1 else 0] = 1  # prefer first nonzero bin

                    # logits with mask
                    q_logits = agent._masked_logits(agent.qty_head(feats_zmrt), q_mask)

                    # guard against NaNs/Infs in logits (make invalid → very negative)
                    q_logits = torch.nan_to_num(q_logits, nan=-1e9, posinf=1e9, neginf=-1e9)

                    # loss-side small-bin preference (sampling uses mp_for_sample with penalty = 0)
                    if agent.training and mp.get("qty_penalty", 0.0) > 0.0:
                        ar = torch.arange(agent.Qdim, device=q_logits.device, dtype=q_logits.dtype).float()
                        ar = ar / max(1, agent.Qdim - 1)  # 0..1

                        # >>> NaN-safe alpha_gate and penalty <<<
                        pen = float(mp.get("qty_penalty", 0.0))
                        ag  = float(np.nan_to_num(alpha_gate, nan=0.0, posinf=0.0, neginf=0.0))
                        ag  = float(np.clip(ag, 0.0, 1.0))
                        eff = pen * (1.0 - ag)           # guaranteed finite now

                        q_logits = q_logits - eff * ar

                    # final guard: never pass NaNs/±Inf to Categorical
                    q_logits = torch.nan_to_num(q_logits, nan=-1e9, posinf=1e9, neginf=-1e9)

                    Dq = torch.distributions.Categorical(logits=q_logits)
                    Hq = Hq + Dq.entropy().mean()

                    N_active = max(1, int(np.asarray(q_mask, dtype=np.int8).sum()))
                    Hq_this  = Dq.entropy().mean()
                    KL_unif  = math.log(N_active + 1e-8) - float(Hq_this.detach().item())
                    logs.setdefault("KL_qty_to_uniform", []).append(KL_unif)

                # average over K rows for m/r/t/q, add zone once
                H_joint = Hz + (Hm + Hr + Ht + Hq) / K
                ent_list.append(H_joint)

                # per-head averages for logs
                H_zone_sum += float(Hz.detach().item())
                H_mode_sum += float((Hm / K).detach().mean().item())
                H_res_sum  += float((Hr / K).detach().mean().item())
                H_trips_sum+= float((Ht / K).detach().mean().item())
                H_qty_sum  += float((Hq / K).detach().mean().item())
                H_count    += 1

            logp_new_t  = torch.stack(lp_new_list)
            last_entropy = torch.stack(ent_list).mean()

            # r_lo, r_hi = (0.2, 5.0) if sched["k_stoch"] > 0.7 else (0.1, 10.0)
            clip_eps_local = 0.20 if phase_name != "full_stochastic" else clip_eps

            ratio = (logp_new_t - logp_old_t).exp()

            # diagnostic before we clip
            ratio_stats = ratio.detach().cpu()
            p05 =  float(torch.quantile(ratio_stats, 0.05))
            p95 = float(torch.quantile(ratio_stats, 0.95))

            # rnp = ratio.detach().cpu().numpy()
            obj1 = ratio * adv_norm
            obj2 = torch.clamp(ratio, 1 - clip_eps_local, 1 + clip_eps_local) * adv_norm

            policy_loss = -torch.min(obj1, obj2).mean()

            ## for logging
            with torch.no_grad():
                clip_mask = ((ratio - 1.0).abs() > clip_eps_local).float()
                clip_frac = float(clip_mask.mean().item())
                logs.setdefault("clip_frac", []).append(clip_frac)
                logs.setdefault("obj1_mean",  []).append(float(obj1.mean().item()))
                logs.setdefault("obj2_mean",  []).append(float(obj2.mean().item()))
                logs.setdefault("adv_pos_frac", []).append(float((adv_norm > 0).float().mean().item()))


            # critic
            v_s_list, v_p_list = [], []
            for t in range(obs_t.size(0)):
                vs, vp, _ = agent.forward(obs_t[t].unsqueeze(0), hc_buf[t])
                v_s_list.append(vs.squeeze(0)); v_p_list.append(vp.squeeze(0))
            v_s = torch.stack(v_s_list); v_p = torch.stack(v_p_list)

            v_s_old = v_state_t.detach()
            v_p_old = v_post_t.detach()

            # Robust state value too
            state_raw  = F.smooth_l1_loss(v_s, returns_t)
            state_clip = F.smooth_l1_loss(v_s.clamp(v_s_old - clip_eps, v_s_old + clip_eps), returns_t)
            state_vloss = torch.max(state_raw, state_clip)

            # --- Huber value loss for robustness --- Earlier it was MSE
            post_raw   = F.smooth_l1_loss(v_p, returns_t)
            post_clip  = F.smooth_l1_loss(v_p.clamp(v_p_old - clip_eps, v_p_old + clip_eps), returns_t)
            post_vloss = torch.max(post_raw, post_clip)

            # --- Auxiliary belief loss (one-step-ahead) ---
            # We need feats for the same (obs_t, hc_buf[t]) timesteps; re-run forward_core
            feats_list = []
            for t_ in range(obs_t.size(0)):
                f_, _ = agent.forward_core(obs_t[t_].unsqueeze(0), hc_buf[t_])
                feats_list.append(f_.squeeze(0))
            feats_all = torch.stack(feats_list, dim=0)                # (T,H)

            pred_logits = agent.predict_open_from_feats(feats_all) # (T,Z,3)
            tgt = belief_tgt_t[..., :pred_logits.size(-1)].detach() # (T,Z,3), 0/1

            ## --- class-balanced pos_weight from the current rollout
            with torch.no_grad():
                y = tgt.reshape(-1, pred_logits.size(-1)) # (T*Z,3)
                pos = y.sum(dim=0).clamp(min=1.0)
                neg = (1.0 - y).sum(dim=0).clamp(min=1.0)
                pos_w = (neg / pos).clamp(0.5, 5.0)

            bce_logits = F.binary_cross_entropy_with_logits(pred_logits, tgt, pos_weight = pos_w)
            aux_belief_loss = bce_logits

            # aux_term = aux_coef * aux_belief_loss
            # aux_term = torch.clamp(aux_term, max=0.5)  # optional guard

            aux_coef = float(sched["aux_belief_coef"])

            kl = (logp_old_t - logp_new_t).mean()   # KL(old || new)
            excess = (kl.abs() - target_kl).clamp(min=0.0)
            kl_beta = 25.0 * excess.detach()
            kl_pen = kl_beta * kl

            c2_eff = float(np.clip(entropy_coef_eff, ent_min, ent_max))  # start from scheduled value
            if float(kl.abs()) > 1.5 * target_kl:
                c2_eff = max(c2_eff * 0.9, ent_min)

            c1_state, c1_post = 0.10, 0.50

            ### ---- main loss function -----
            loss = (policy_loss
                    + 0.5 * (c1_state * state_vloss + c1_post * post_vloss)
                    - c2_eff * last_entropy
                    + kl_pen
                    + aux_coef * aux_belief_loss)

            if not torch.isfinite(loss):
                print(f"[iter {it:03d}] WARN: non-finite loss; skipping this update step")
                continue

            opt.zero_grad()
            loss.backward()
            gn = nn.utils.clip_grad_norm_(agent.parameters(), 0.4)
            last_grad_norm = float(gn.item() if isinstance(gn, torch.Tensor) else gn)
            opt.step()

            # grad debug every 20 iters
            if it % 20 == 0:
                tot = 0.0
                for p in agent.parameters():
                    if p.grad is not None:
                        tot += float(p.grad.detach().abs().mean().item())
                print(f"[iter {it:03d}] mean|grad| = {tot:.3e}")

        if H_count > 0:
            logs["H_zone"].append(H_zone_sum   / H_count)
            logs["H_mode"].append(H_mode_sum   / H_count)
            logs["H_res"].append(H_res_sum     / H_count)
            logs["H_trips"].append(H_trips_sum / H_count)
            logs["H_qty"].append(H_qty_sum     / H_count)
        else:
            for k in ["H_zone" ,"H_mode" ,"H_res" ,"H_trips" ,"H_qty"]:
                logs[k].append(0.0)

        with torch.no_grad():
            approx_kl  = float((logp_old_t - logp_new_t).mean().abs().item())

            if approx_kl > 3.0 * target_kl or p95 > 4.0 or np.isnan(approx_kl):
                print(f"[iter {it:03d}] WARN: KL/ratio spike: KL={approx_kl:.3f}, p95={p95:.2f}")

            ratio_mean = float(ratio_stats.mean().item())

            v_p_list_eval = []
            for t in range(obs_t.size(0)):
                _, vp_eval, _ = agent.forward(obs_t[t].unsqueeze(0), hc_buf[t])
                v_p_list_eval.append(vp_eval.squeeze(0))
            v_p_eval = torch.stack(v_p_list_eval).float()
            resid = (returns_t.float() - v_p_eval)
            var   = torch.var(returns_t.float(), unbiased=False) + 1e-8
            mse   = torch.mean(resid * resid)
            vpost_r2 = float((1.0 - mse / var).clamp(-1.0, 1.0).item())

        measured_kl = max(1e-8, float(kl.item())) if 'kl' in locals() else float(approx_kl)
        if measured_kl < 0.5 * target_kl: entropy_coef_base *= 1.02
        elif measured_kl > 2.0 * target_kl: entropy_coef_base *= 0.98
        entropy_coef_base = float(np.clip(entropy_coef_base, ent_min, ent_max))

        logs["approx_kl"].append(approx_kl)
        logs["ratio_mean"].append(ratio_mean)
        logs["ratio_p05"].append(p05)
        logs["ratio_p95"].append(p95)
        logs["policy_losses"].append(float(policy_loss.item()))
        logs["state_vloss"].append(float(state_vloss.item()))
        logs["post_vloss"].append(float(post_vloss.item()))
        logs["entropy"].append(float(last_entropy.item()))
        logs["grad_norm"].append(float(last_grad_norm))
        logs["iter_rewards"].append(iter_reward_sum)
        logs["vpost_r2"].append(vpost_r2)
        logs.setdefault("aux_belief_loss", []).append(float(aux_belief_loss.item()))
        logs.setdefault("pos_w_belief", []).append([float(x) for x in pos_w.detach().cpu()])
        logs.setdefault("belief_coef", []).append(aux_coef)

        logs["debug_log"].append({
            "iter": it,
            "iter_reward": iter_reward_sum,
            "approx_kl": approx_kl,
            "ratio_mean": ratio_mean,
            "ratio_p05": p05,
            "ratio_p95": p95,
            "vpost_r2": vpost_r2,
            "grad_norm": last_grad_norm,
            "fail_modes": dict(fail_agg),
            "valid_frac": {
                "z": logs["valid_z"][-1], "m": logs["valid_m"][-1],
                "r": logs["valid_r"][-1], "t": logs["valid_t"][-1], "q": logs["valid_q"][-1],
            }
        })

    agent.eval()
    return agent, logs

## ---- config ------
def build_env_from_cache(cache_pkl: Path):
    """Recreate the exact notebook config (names, arrays, extras)."""
    repo_root = Path(__file__).resolve().parents[1]
    with open(cache_pkl, "rb") as f:
        pre = pickle.load(f)

    # District order exactly as in your notebook config
    districts = [
        'Bhaktapur', 'Chitawan', 'Dhading', 'Gorkha', 'Kathmandu',
        'Kavrepalanchok', 'Lalitpur', 'Makwanpur', 'Nuwakot',
        'Rasuwa', 'Sindhupalchok', 'Tanahu'
    ]

    # Reindex GeoDataFrame to that order (so everything lines up)
    gdf = pre["filtered_districts_gdf"].copy()
    gdf = gdf.set_index("HRRP_DNAME").loc[districts].reset_index()

    # Build per-district lists by name (exact notebook values)
    pop_map = {
        "Bhaktapur": 75000,  "Chitawan": 45000,  "Dhading": 35000,
        "Gorkha": 18000,     "Kathmandu": 115000, "Kavrepalanchok": 48000,
        "Lalitpur": 85000,   "Makwanpur": 45000, "Nuwakot": 50000,
        "Rasuwa": 10000,     "Sindhupalchok": 27000, "Tanahu": 22000
    }
    prosperity_map = {
        "Bhaktapur":0.80, "Chitawan":0.50, "Dhading":0.40, "Gorkha":0.28,
        "Kathmandu":0.85, "Kavrepalanchok":0.33, "Lalitpur":0.80, "Makwanpur":0.52,
        "Nuwakot":0.27, "Rasuwa":0.29, "Sindhupalchok":0.31, "Tanahu":0.26
    }
    remoteness_map = {
        "Bhaktapur":0.25, "Chitawan":0.50, "Dhading":0.50, "Gorkha":0.75,
        "Kathmandu":0.15, "Kavrepalanchok":0.40, "Lalitpur":0.20, "Makwanpur":0.40,
        "Nuwakot":0.38, "Rasuwa":0.72, "Sindhupalchok":0.65, "Tanahu":0.62
    }
    health_access_map = {
        "Bhaktapur":0.75, "Chitawan":0.65, "Dhading":0.60, "Gorkha":0.25,
        "Kathmandu":0.85, "Kavrepalanchok":0.60, "Lalitpur":0.80, "Makwanpur":0.55,
        "Nuwakot":0.58, "Rasuwa":0.20, "Sindhupalchok":0.30, "Tanahu":0.25
    }
    hazard_exposure_map = {
        "Bhaktapur":0.20, "Chitawan":0.25, "Dhading":0.45, "Gorkha":0.70,
        "Kathmandu":0.35, "Kavrepalanchok":0.25, "Lalitpur":0.30, "Makwanpur":0.25,
        "Nuwakot":0.55, "Rasuwa":0.60, "Sindhupalchok":0.65, "Tanahu":0.20
    }

    population = [pop_map[d] for d in districts]
    prosperity = [prosperity_map[d] for d in districts]
    remoteness = [remoteness_map[d] for d in districts]
    health_access = [health_access_map[d] for d in districts]
    hazard_exposure = [hazard_exposure_map[d] for d in districts]

    # Rebuild zone_cords in the same (districts) order
    # (your pre had centroids by gdf order; we recompute to be safe)
    projected_gdf = gdf.to_crs(epsg=32644)
    centroids = projected_gdf.geometry.centroid.to_crs(epsg=4326)
    zones_cords = {i: (pt.x, pt.y) for i, pt in enumerate(centroids)}

    # Load graph to get nodes/edges gdfs (optional for maps)
    graphml = repo_root / "data" / "raw" / "road_network.graphml"
    G = ox.load_graphml(filepath=str(graphml))
    G_proj = ox.project_graph(G, to_crs='EPSG:32644')
    nodes_proj, edges_proj = ox.graph_to_gdfs(G_proj, nodes=True, edges=True)
    G_simple = make_simple_graph(G_proj)  # ← reuse your implementation

    cfg = {
        'num_zones': 12,
        'num_resources': 3,
        'depot': "Kathmandu",
        'districts': districts,
        'population': population,                    # list (not dict), like notebook
        'districts_gdf': gdf,
        'zone_cords': zones_cords,
        'nodes_gdf': nodes_proj,
        'edges_gdf': edges_proj,
        'condition_matrix_per_zone': {
            'Normal':    [0.92, 0.07, 0.01, 0.00],
            'HeavyRain': [0.18, 0.80, 0.02, 0.00],
            'Landslide': [0.05, 0.10, 0.83, 0.02],
            'Both':      [0.10, 0.10, 0.05, 0.75],
        },
        'hilly_condition_matrix': {
            'Normal':    [0.87, 0.10, 0.03, 0.00],
            'HeavyRain': [0.12, 0.78, 0.08, 0.02],
            'Landslide': [0.04, 0.08, 0.86, 0.02],
            'Both':      [0.08, 0.10, 0.08, 0.74],
        },
        'conditions': ['Normal', 'HeavyRain', 'Landslide', 'Both'],
        'G_proj': G_proj,
        'G_simple': G_simple,
        'zone_to_node': pre["zone_to_nodes"],
        'node_to_zone': pre["node_to_zone"],
        'max_timesteps': 50,
        'decay_factor': 0.98,
        'road_cache': pre["road_cache"],
        'alt_cache': pre["alt_cache"],
        'air_cache': pre["air_cache"],
        "prosperity": prosperity,
        "remoteness": remoteness,
        "health_access": health_access,
        "hazard_exposure": hazard_exposure,
        "allow_air_preposition": True,
        # action bin sizes (match your env)
        "Qdim": 21, "Tdim": 5, "Mdim": 5,
    }
    return MultiDistrictDisasterEnv(cfg)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=str(Path(__file__).resolve().parents[1] / "configs" / "nepal.yaml"))
    p.add_argument("--device", type=str, default="cuda", help="cuda | mps | cpu | auto")
    p.add_argument("--gpu-index", type=int, default=0, help="CUDA device index to use")  # <-- ADD THIS
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", type=str, default=str(Path(__file__).resolve().parents[1] / "cache" / "runs"))
    args = p.parse_args()

    repo_root = Path(__file__).resolve().parents[1]

    # Resolve config path robustly
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (repo_root / cfg_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    cfg = yaml.safe_load(cfg_path.read_text())

    # Resolve outdir
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = (repo_root / outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    # ---- device selection ----
    dev = pick_device(args.device, args.gpu_index)

    # Resolve precompute cache similarly (if you use it)
    cache_pkl = (repo_root / "cache" / "precompute.pkl").resolve()
    env = build_env_from_cache(cache_pkl)

    # Agent
    obs_dim = env.reset()[0].size  # adapt if your obs is not flat
    action_dims = [int(n) for n in env.action_space.nvec]
    agent = ARMaskedPPO_KRows_LSTM(obs_dim=obs_dim, action_dims=action_dims, hidden_dim=256)

    # Train
    agent, logs = train_pdppo_multi_AR(
        env, agent,
        device=str(dev),
        verbose=True
    )

    with open(outdir / "logs.pkl", "wb") as f:
        pickle.dump(logs, f)
    torch.save(agent.state_dict(), outdir / "agent.pt")
    print("Saved to", outdir)

if __name__ == "__main__":
    main()