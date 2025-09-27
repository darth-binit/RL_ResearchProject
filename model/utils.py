from __future__ import annotations
import math, numpy as np, torch, torch.nn.functional as F
from dataclasses import dataclass
from model.masks import _reachable_modes

def set_global_seed(seed: int = 42):
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _to_mask_tensor(mask, logits, device=None, dtype=None):
    """
    Convert any mask-like input to a torch tensor shaped/broadcastable to logits.
    mask: {np.ndarray | list | tuple | torch.Tensor} of 0/1 or bool
    logits: torch.Tensor of shape (..., Z) or (B, Z)
    """
    if device is None: device = logits.device
    if dtype  is None: dtype  = logits.dtype

    # ---- normalize to a single numpy array (fast path) ----
    if isinstance(mask, torch.Tensor):
        m = mask.detach().to(device=device, dtype=dtype)
    else:
        # list/tuple of arrays? stack; else just asarray
        if isinstance(mask, (list, tuple)):
            if len(mask) > 0 and isinstance(mask[0], (list, tuple, np.ndarray)):
                mask_np = np.stack([np.asarray(m, dtype=np.float32) for m in mask], axis=0)
            else:
                mask_np = np.asarray(mask, dtype=np.float32)
        elif isinstance(mask, np.ndarray):
            mask_np = mask.astype(np.float32, copy=False)
        else:
            mask_np = np.asarray(mask, dtype=np.float32)

        # ensure 2D if logits are 2D (B, Z)
        if logits.ndim >= 2 and mask_np.ndim == 1 and mask_np.shape[-1] == logits.shape[-1]:
            # broadcast later in torch
            pass
        # now make one tensor
        m = torch.from_numpy(mask_np).to(device=device, dtype=dtype)

    # ---- broadcast to logits shape if needed ----
    # If mask is (Z,) and logits is (B,Z) or (...,Z), unsqueeze to match batch dims
    if m.dim() == 1 and logits.dim() >= 2 and m.shape[-1] == logits.shape[-1]:
        # prepend singleton dims to match logits.ndim
        expand_shape = list(logits.shape[:-1]) + [m.shape[-1]]
        m = m.view(*([1] * (logits.dim() - 1)), m.shape[-1]).expand(expand_shape)
    else:
        # try generic expand if shapes are broadcastable
        try:
            m = m.expand_as(logits)
        except RuntimeError:
            # final fallback: reshape with leading ones to match
            need_leading = logits.dim() - m.dim()
            if need_leading > 0:
                m = m.view(*([1]*need_leading), *m.shape).expand_as(logits)

    return m


class RunningMeanStd:
    def __init__(self, eps=1e-8):
        self.mean = 0.0
        self.var  = 1.0
        self.count = eps
    def update(self, x: torch.Tensor):
        x = x.detach().cpu().numpy().astype(np.float64)
        batch_mean = x.mean(); batch_var = x.var(); batch_count = x.size
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        self.mean += delta * batch_count / tot
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta**2 * self.count * batch_count / tot
        self.var = M2 / tot; self.count = tot


def clip_tensor(x, lo, hi):
    return torch.clamp(x, lo, hi)
def _avg_tail_from_reward_log(env, key, tail):
    import numpy as np
    if not hasattr(env, "reward_log") or not env.reward_log:
        return float("nan")
    vals = [d.get(key, 0.0) for d in env.reward_log[-tail:]]
    return float(np.mean(vals)) if vals else float("nan")


## -- for logging ----
def _percentile(xs, p):
    if not xs: return 0.0
    import numpy as _np
    xs = _np.array(xs, dtype=float)
    return float(_np.percentile(xs, p))

def _summarize_reward_components(env, tail=512):
    import numpy as _np
    want = [
        "reward", "R_help", "R_cov", "R_deq",
        "P_cost", "P_failU", "P_block", "P_noops",
        "frac_reduction", "cost_per_unit_fixedscale", "noops_term", "R_raeb",
        "time_delay_pen", "delay_road", "delay_switch", "delay_redirect",
        "air_cap_hits",
    ]
    out = {k: 0.0 for k in want}
    for k in ["p95_time_delay_pen", "max_time_delay_pen", "p95_P_cost", "p95_P_block"]:
        out[k] = 0.0

    rows = (env.reward_log[-int(tail):] if getattr(env, "reward_log", None) else [])
    if not rows:
        out["air_cap_hits_mean"] = 0.0
        return out

    # means
    for k in want:
        vals = [float(r.get(k, 0.0)) for r in rows]
        out[k] = float(_np.mean(vals)) if len(vals) else 0.0

    # rename the mean you want to print
    out["air_cap_hits_mean"] = out["air_cap_hits"]

    # percentiles / max for the ones you print
    for k in ["time_delay_pen", "P_cost", "P_block"]:
        vals = [float(r.get(k, 0.0)) for r in rows]
        out[f"p95_{k}"] = _percentile(vals, 95)
        out[f"max_{k}"] = (float(max(vals)) if len(vals) else 0.0)

    return out

def _safe_mask(arr, fallback_value=1.0):
    """Return a float mask with at least one 1.0; if empty/all-zero, fallback to all-ones."""
    m = np.asarray(arr, dtype=np.float32)
    if m.size == 0 or not np.any(m > 0):
        return np.ones_like(m if m.size else np.array([1.0], dtype=np.float32), dtype=np.float32)
    return m

def _masked_logits(logits, mask_np):
    """Simple mask -> -inf on invalid entries (expects torch logits and numpy mask)."""
    mask = torch.as_tensor(mask_np, dtype=logits.dtype, device=logits.device)
    # broadcast if needed
    while mask.dim() < logits.dim():
        mask = mask.unsqueeze(0)
    very_neg = torch.finfo(logits.dtype).min
    return torch.where(mask > 0, logits, very_neg)

# — use the SAME env_snap (mp) that sampling/logprob used
def biased_zone_logits(agent, env_snap, feats, zone_mask):
    z_logits = agent._masked_logits(agent.zone_head(feats), zone_mask)
    beta = float(env_snap.get("belief_bias_beta", 0.0))
    zb = env_snap.get("zone_belief", None)
    if beta > 0.0 and zb is not None:
        belief = torch.as_tensor(zb, dtype=z_logits.dtype, device=z_logits.device)
        while belief.dim() < z_logits.dim():
            belief = belief.unsqueeze(0)
        z_logits = z_logits - beta * (1.0 - belief)
    return z_logits


## --- for debugging the bad episodes
def dump_bad_episode(env, thresh=-20.0):
    import pandas as pd
    df = pd.DataFrame(env.reward_log)
    if df.empty: return
    ret_total = float(df["reward"].sum())
    if ret_total < thresh:
        cols = ["timestep", "reward", "R_help", "R_cov", "R_deq",
                "P_cost", "P_failU", "P_block", "P_noops", "time_delay_pen",
                "blocked_events", "trips_used", "zones_covered",
                "weighted_delivered", "weighted_backlog"]
        print(df[cols].tail(15).to_string(index=False))


## -- accuracy of belief head
def _simple_auc(y, p):
    """Fast ROC-AUC via rank trick; returns NaN if only one class present."""
    y = np.asarray(y, dtype=np.int32);
    p = np.asarray(p, dtype=np.float64)
    if y.size == 0 or y.min() == y.max(): return np.nan
    ranks = p.argsort().argsort().astype(np.float64)  # 0..N-1; ties ≈ average if many
    n1 = float(y.sum());
    n0 = float(y.size - y.sum())
    # sum of ranks of positives minus the 'ideal' triangle
    auc = (ranks[y == 1].sum() - n1 * (n1 - 1) / 2.0) / max(1.0, n1 * n0)
    return float(auc)
def _brier(y, p):
    y = np.asarray(y, dtype=np.float32);
    p = np.asarray(p, dtype=np.float32)
    if y.size == 0: return np.nan
    return float(np.mean((p - y) ** 2))


# ---------- Smooth curriculum helpers ----------
def _linstep(x0, x1, t0, t1, t):
    if t <= t0: return x0
    if t >= t1: return x1
    alpha = (t - t0) / max(1, (t1 - t0))
    return (1 - alpha) * x0 + alpha * x1


def _smooth_curriculum_schedule(it, *, total_iters, warm_iters=150, mild_iters=150,
                                trans_warm2mild=50, trans_mild2full=100):
    t_warm_end = warm_iters
    t_mild_end = warm_iters + mild_iters

    # accessibility/stochasticity
    # k_stoch = 0.0
    # k_stoch = _linstep(0.0, 0.4, t_warm_end - trans_warm2mild, t_warm_end + trans_warm2mild, it)
    # k_stoch = _linstep(k_stoch, 1.0, t_mild_end - trans_mild2full, t_mild_end + trans_mild2full, it)
    def _sigmoid_ease(x, k=6.0):
        return 1.0 / (1.0 + np.exp(-k * x))

    # center the sigmoid accross the transition window
    x1 = (it - (t_warm_end)) / max(1, trans_warm2mild)
    x2 = (it - (t_mild_end)) / max(1, trans_mild2full)
    # first ease up to ~0.4 by end of warm->mild, then up to 1.0 by end of mild->full
    k_stoch = 0.4 * _sigmoid_ease(x1) + 0.6 * _sigmoid_ease(x2)
    k_stoch = float(np.clip(k_stoch, 0.0, 1.0))

    # oracle mixing fades out over transition windows
    use_oracle = it < (t_mild_end + trans_mild2full)
    oracle_alpha = 0.6
    if use_oracle:
        oracle_alpha = _linstep(0.6, 0.9, t_warm_end - trans_warm2mild, t_warm_end + trans_warm2mild, it)
        oracle_alpha = _linstep(oracle_alpha, 1.0, t_mild_end - trans_mild2full, t_mild_end + trans_mild2full, it)

    # belief bias (actor steering) gradually increases
    belief_beta = _linstep(0.05, 0.45,
                           t_warm_end - trans_warm2mild,
                           t_mild_end + trans_mild2full, it)

    # NEW: aux belief loss weight ramps from 0 → 0.02 → 0.05 across mild→full
    aux_belief_coef = _linstep(0.00, 0.10,
                               t_warm_end - trans_warm2mild,
                               t_warm_end + trans_warm2mild, it)
    aux_belief_coef = _linstep(aux_belief_coef, 0.30,
                               t_mild_end - trans_mild2full,
                               t_mild_end + trans_mild2full, it)

    # mild → full: gradually prefer smaller qty bins
    qty_penalty = _linstep(0.05, 0.00,
                           warm_iters - trans_warm2mild,
                           warm_iters + mild_iters + trans_mild2full, it)

    # NEW: bias strength against Air when sorties look scarce (mild→full)
    sortie_bias_beta = _linstep(0.00, 0.60,
                                t_warm_end - trans_warm2mild,
                                t_mild_end + trans_mild2full, it)

    # ramp w_deq from 0.05 -> 0.15 across warm->mild->full
    w_deq = _linstep(0.08, 0.15,
                     t_warm_end - trans_warm2mild,
                     t_warm_end + trans_warm2mild, it)
    w_deq = _linstep(w_deq, 0.25,
                     t_mild_end - trans_mild2full,
                     t_mild_end + trans_mild2full, it)

    return {
        "k_stoch": float(k_stoch),
        "use_oracle": bool(use_oracle),
        "oracle_alpha": float(oracle_alpha),
        "belief_beta": float(belief_beta),
        "aux_belief_coef": float(aux_belief_coef),
        "qty_penalty": float(qty_penalty),
        "sortie_bias_beta": float(sortie_bias_beta),
        "w_deq": float(w_deq),
    }

def _apply_env_knobs_safely(env, sched):
    # Optional env knobs if they exist; safe no-ops if not present
    if hasattr(env, "stochastic_scale"): env.stochastic_scale = float(sched["k_stoch"])
    if hasattr(env, "belief_bias_beta"): env.belief_bias_beta = float(sched["belief_beta"])
    if hasattr(env, "use_belief_bias"):  env.use_belief_bias = True
    if hasattr(env, "sortie_bias_beta"):
        env.sortie_bias_beta = float(sched["sortie_bias_beta"])
    else:
        setattr(env, "sortie_bias_beta", float(sched["sortie_bias_beta"]))
    if hasattr(env, "w_deq"):
        env.w_deq = float(sched["w_deq"])
    else:
        setattr(env, "w_deq", float(sched["w_deq"]))


## ----- Curriculum -----------
def _curriculum_phase_for_iter(it: int, warmup_iters: int):
    """3 phases: first half = warm_stationary, second half = mild_stochastic, then full_stochastic."""
    if it < max(1, warmup_iters // 2):
        return "warm_stationary"
    elif it < warmup_iters:
        return "mild_stochastic"
    else:
        return "full_stochastic"

def apply_curriculum_phase(env, phase_name: str):
    # ensure flags exist on the env
    # Only set if env supports it; defaults are safe.
    if hasattr(env, "freeze_conditions"): env.freeze_conditions = (phase_name == "warm_stationary")
    if hasattr(env, "freeze_caps"):       env.freeze_caps = (phase_name == "warm_stationary")
    if hasattr(env, "force_road_only"):   env.force_road_only = (phase_name == "warm_stationary")
    if hasattr(env, "ignore_qty_bin"):    env.ignore_qty_bin = (phase_name == "warm_stationary")

    if phase_name == "warm_stationary":
        env.freeze_conditions = True
        env.freeze_caps = True
        env.allow_mid_restock = False
        env.allow_aftershock = False
        env.ground_air_in_heavyrain = False  # keep Air usable
        env.force_road_only = True
        env.ignore_qty_bin = True

        env._max_closed_zones = 0
        env._cooldown_anneal_T = 10_000

        env.helped_clip_anneal_T = 8
        env.helped_clip_frac_start = 0.55
        env.helped_clip_frac_final = 0.35

        env.max_trip_count = 1
        env.max_distinct_zones_per_step = 1

        env.pen_noops_scale = 0.3
        env.pen_block_scale = 0.5
        env.pen_fail_scale = 0.8
        env.air_cost_factor = 1.0

    elif phase_name == "mild_stochastic":
        env.freeze_conditions = False
        env.freeze_caps = False
        env.allow_mid_restock = False
        env.allow_aftershock = False
        env.ground_air_in_heavyrain = False
        env.force_road_only = False
        env.ignore_qty_bin = False

        env._max_closed_zones = 1
        env._cooldown_anneal_T = 6_000

        env.helped_clip_anneal_T = 12

        env.max_trip_count = 2
        env.max_distinct_zones_per_step = 2

        env.pen_noops_scale = 0.5
        env.pen_block_scale = 0.7
        env.pen_fail_scale = 0.9
        env.air_cost_factor = 1.05

    elif phase_name == "full_stochastic":
        env.freeze_conditions = False
        env.freeze_caps = False
        env.allow_mid_restock = True
        env.allow_aftershock = True
        env.ground_air_in_heavyrain = True
        env.force_road_only = False
        # keep ignore_qty_bin as configured
        env._max_closed_zones = int(max(1, 0.20 * env.num_zones))  # can reduce it to 0.10
        env._cooldown_anneal_T = 3_000
        env.ignore_qty_bin = False

        env.helped_clip_anneal_T = 20

        env.max_trip_count = int(env.config.get("max_trip_count", 4)) if hasattr(env, "config") else 4
        env.max_distinct_zones_per_step = int(env.config.get("max_distinct_zones_per_step", 3)) if hasattr(env,
                                                                                                           "config") else 3

        env.pen_noops_scale = 0.8
        env.pen_block_scale = 0.9
        env.pen_fail_scale = 1.0
        env.air_cost_factor = float(env.config.get("air_cost_factor", 1.05)) if hasattr(env, "config") else 1.05


## ----- Optimizer Scheduler -------
def build_optimizer_for_agent(agent):
    """
    Optimizer with tuned per-group LRs and safe weight decay:
      - Lower LR for LSTM/core
      - Standard LR for heads/critics (3e-4)
      - No weight decay on RNN params, biases, and norm layers
    """
    # treat these as "no weight decay"
    def _no_wd_param(param_name: str) -> bool:
        n = param_name.lower()
        return (
            n.endswith(".bias")
            or "rnn" in n or "lstm" in n
            or "norm" in n or "layernorm" in n or "batchnorm" in n or "groupnorm" in n or "ln" in n
        )

    groups = []
    seen = set()  # track id(p) to avoid duplicates

    def add_group(module, *, lr: float, wd: float):
        if module is None:
            return
        for name, p in module.named_parameters(recurse=True):
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)

            # no WD on biases/RNN/norms
            this_wd = 0.0 if _no_wd_param(name) else wd
            groups.append({"params": [p], "lr": lr, "weight_decay": this_wd})

    # ---- Actor trunk / core
    add_group(getattr(agent, "encoder", None), lr=1e-4, wd=0.01)
    add_group(getattr(agent, "core",    None), lr=1e-4, wd=0.01)  # (if you have a transformer core)

    # Recurrent core — lower LR, always no WD
    if hasattr(agent, "rnn") and agent.rnn is not None:
        for n, p in agent.rnn.named_parameters():
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            groups.append({"params": [p], "lr": 1e-4, "weight_decay": 0.0})

    # Feature norm (LayerNorm etc.) — no WD
    if hasattr(agent, "feat_norm") and agent.feat_norm is not None:
        for n, p in agent.feat_norm.named_parameters():
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            groups.append({"params": [p], "lr": 3e-4, "weight_decay": 0.0})

    # ---- Policy heads & conditioners
    for name in ["zone_head", "mode_head", "res_head", "trips_head", "qty_head"]:
        add_group(getattr(agent, name, None), lr=3e-4, wd=0.01)
    for name in ["cond_z", "cond_m", "cond_r", "cond_t"]:
        add_group(getattr(agent, name, None), lr=1e-4, wd=0.01)

    # ---- Critics
    add_group(getattr(agent, "state_critic", None), lr=3e-4, wd=0.01)
    add_group(getattr(agent, "post_critic",  None), lr=3e-4, wd=0.01)

    # ---- Belief head (aux)
    add_group(getattr(agent, "belief_head", None), lr=1e-4, wd=0.01)

    # Fallback
    if not groups:
        groups = [{"params": list(agent.parameters()), "lr": 3e-4, "weight_decay": 0.01}]

    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-5)

## ------- oracle ----
def _safe_lookup(container, z, default=np.inf):
    """Return float distance or +inf if missing/None."""
    if container is None:
        return default
    try:
        v = container[z]
    except Exception:
        v = container.get(z, None) if hasattr(container, "get") else None
    if v is None:
        return default
    try:
        return float(v)
    except Exception:
        return default

def _dense_upper_bound_oracle(env, mask_pack, K_rows: int):
    """Greedy per-step ceiling that also optimizes quantity; robust to None/missing distances."""
    Z, R = env.num_zones, env.num_resources
    Q = int(env.action_space.nvec[2])   # qty bins

    zone_mask = np.asarray(mask_pack["zone_mask"], dtype=np.int8)
    res_mask  = np.asarray(mask_pack["res_mask_for_zone"], dtype=np.int8)  # (Z,R)

    # importance weights (same style as your reward)
    sev = np.asarray(getattr(env, "severity", np.ones(Z)), dtype=np.float32)
    haz = np.asarray(getattr(env, "hazard_exposure", np.zeros(Z)), dtype=np.float32)
    need_w = np.asarray(getattr(env, "need_w", np.ones(Z)), dtype=np.float32)
    sev_w = (sev - 1.0) * 0.5 + 1.0
    haz_w = 0.5 + 0.5 * np.clip(haz, 0.0, 1.0)
    imp_w = sev_w * haz_w * need_w

    # distances / cost params
    road_d = getattr(env, "road_distance_dynamic", None)
    air_d  = getattr(env, "air_distance_km", None)
    air_mult = float(getattr(env, "air_cost_factor", 1.3))

    # reward scaling anchors (match env)
    target_help = float(getattr(env, "_target_help_ema", 10.0) or 10.0)
    cpu_scale   = float(getattr(env, "_cpu_scale_fixed", 50.0) or 50.0)

    # working copies (do NOT mutate env)
    demand = np.array(getattr(env, "demand"), copy=True, dtype=np.float32)       # (Z,R)
    stock  = np.array(getattr(env, "depot_stock"), copy=True, dtype=np.float32)  # (R,)
    cap    = np.array(getattr(env, "max_dispatch_per_resource", np.full(R, np.inf)),
                      copy=True, dtype=np.float32)

    covered = np.zeros(Z, dtype=np.int8)

    def row_score(z, r, q_idx, mode):
        units = _qtybin_to_units(env, q_idx)
        if units <= 0 or units > stock[r] or units > demand[z, r] or units > cap[r]:
            return -np.inf, 0.0

        road_ok, air_ok = _reachable_modes(env, z)
        if mode == 0 and not road_ok: return -np.inf, 0.0
        if mode == 1 and not air_ok:  return -np.inf, 0.0

        rd = _safe_lookup(road_d, z, default=np.inf)
        ad = _safe_lookup(air_d,  z, default=np.inf)

        if mode == 0:
            if not np.isfinite(rd): return -np.inf, 0.0
            base_cost = rd * units
        else:
            if not np.isfinite(ad): return -np.inf, 0.0
            base_cost = ad * air_mult * units

        cost_term = float(np.clip(base_cost / (cpu_scale + 1e-6), 0.0, 1.2))
        help_raw  = float(imp_w[z] * units)
        help_term = float(np.tanh(help_raw / max(target_help, 1.0)))
        cov_term  = 0.0 if covered[z] else 1.0 / max(1, Z)

        score = 1.00 * help_term + 0.25 * cov_term - 0.10 * cost_term
        return score, units

    oracle_step = 0.0
    for _ in range(int(K_rows)):
        best = (-np.inf, None)
        for z in range(Z):
            if zone_mask[z] <= 0:
                continue
            for r in range(R):
                if res_mask[z, r] <= 0:
                    continue
                for q_idx in range(Q-1, -1, -1):
                    # precheck fast bounds
                    units = _qtybin_to_units(env, q_idx)
                    if units <= 0 or units > stock[r] or units > demand[z, r] or units > cap[r]:
                        continue
                    for mode in (0, 1):  # 0=Road, 1=Air
                        s, eff_units = row_score(z, r, q_idx, mode)
                        if s > best[0]:
                            best = (s, (z, r, q_idx, mode, eff_units))

        if best[1] is None or not np.isfinite(best[0]):
            break

        s, (z, r, q_idx, mode, units) = best
        oracle_step += s
        demand[z, r] -= units
        stock[r]     -= units
        cap[r]       -= units
        covered[z] = 1

    return float(max(0.0, oracle_step))