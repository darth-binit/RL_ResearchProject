from __future__ import annotations
import numpy as np, gym
from gym import spaces
from collections import deque, defaultdict, Counter


class MultiDistrictDisasterEnv(gym.Env):
    """
    Gym-compatible wrapper for MultiDistrict Disaster Environment.
    This is for working with custom A2C agent to be written in pytorch
    num_zones: total districts that we have
    num_resources: in our case we have 3 food, medical and shelter
    max_timesteps: default is 50
    base_dispatch_factor: we have 0.5 for food, 0.3 for medicine and 0.2 for shelter
    districts: list of names of districts
    decay_factor: total population helped will decay over time
    districts_gdf: geopandas dataframe with spatial info
    zones: districts with long/lat
    depot name: for now its kathmandu/capital city
    nodes/edges: it is a dictionary of each city with road network nodes and egdes
    road_graph: geopandas dataframe of road network of selected i.e. 12 districts
    conditions: we have 4 conditions i.e. normal/landslides/heavy rain/both

    """

    def _subset_to_active_zones(self,
                                active_idx: np.ndarray):  ## used to shrink the environment to micro env like shrinking zone and so on
        """Subset all per-zone structures to active_idx (must include depot)."""
        active_idx = np.asarray(active_idx, dtype=int)
        assert active_idx.ndim == 1 and active_idx.size >= 1
        Znew = int(active_idx.size)

        # mappings
        self._old2new = {int(o): i for i, o in enumerate(active_idx.tolist())}
        self._new2old = active_idx.tolist()

        # --- lists / arrays of length Z ---
        def ztake(x):
            return np.asarray(x)[active_idx]

        self.districts = [self.districts[i] for i in active_idx]
        self.zones = [self.zones[i] for i in active_idx]
        self.population = ztake(self.population)
        self.prosperity = ztake(self.prosperity)
        self.remoteness = ztake(self.remoteness)
        self.health_access = ztake(self.health_access)
        self.hazard_exposure = ztake(self.hazard_exposure)

        # terrain partitions → re‑derive safely
        all_idx = set(range(Znew))
        self.valley_zones = set(i for i, o in enumerate(active_idx) if o in self.valley_zones) if hasattr(self,
                                                                                                          "valley_zones") else set()
        self.plain_zones = set(i for i, o in enumerate(active_idx) if o in self.plain_zones) if hasattr(self,
                                                                                                        "plain_zones") else set()
        self.hilly_zones = all_idx - self.valley_zones - self.plain_zones

        # depot index
        self.depots_idx = int(self._old2new[int(self.depots_idx)])

        # --- dicts keyed by zone id ---
        def zfilter_dict(d, default=None):
            out = {}
            for o in active_idx:
                o = int(o)
                val = d.get(o, default)
                if isinstance(val, dict):
                    # remap inner {old_dst: v} -> {new_dst: v} for active dsts only
                    inner = {}
                    for old_dst, v in val.items():
                        if old_dst in self._old2new:
                            inner[self._old2new[old_dst]] = v
                    val = inner
                out[self._old2new[o]] = val
            return out

        self.road_distance_cache = zfilter_dict(self.road_distance_cache, None)
        self.air_distance_cache = zfilter_dict(self.air_distance_cache, None)
        self.alt_paths_cache = zfilter_dict(self.alt_paths_cache, [])
        self.road_distance_dynamic = dict(self.road_distance_cache)  # reset dyn to base

        # condition matrices are per condition, not per zone → keep as-is

        # graphs / mappings: keep originals but make node_to_zone consistent
        if hasattr(self, "node_to_zone"):
            inv = {}
            for node, oldz in self.node_to_zone.items():
                if oldz in self._old2new:
                    inv[node] = self._old2new[oldz]
            self.node_to_zone = inv
        if hasattr(self, "zone_to_node"):
            self.zone_to_node = {self._old2new[z]: n for z, n in self.zone_to_node.items() if z in self._old2new}

        # finally, update sizes
        self.num_zones = Znew

    def __init__(self, config):
        super().__init__()
        self.config = config

        # --- mode: "stochastic" (default) or "deterministic"
        self.mode = str(config.get("mode", "stochastic")).lower()
        self._det = (self.mode == "deterministic")
        self.force_road_only = bool(self._det)  # Road-only if deterministic
        self.ignore_qty_bin = bool(self._det)

        # --- RNG
        seed = int(config.get("seed", 42))
        self.np_random = np.random.default_rng(seed)

        # --- Core sizes
        self.num_zones = int(config['num_zones'])
        self.num_resources = int(config['num_resources'])
        self.max_timesteps = int(config.get('max_timesteps', 50))

        # --- geography / names / depot (RAW, unsubset) ---
        self.districts = list(config['districts'])
        self.districts_gdf = config['districts_gdf']
        self.zones = config['zone_cords']
        self.depot_name = str(config['depot'])
        if self.depot_name not in self.districts:
            raise ValueError(f"Depot '{self.depot_name}' not in districts list.")
        self.depots_idx = int(self.districts.index(self.depot_name))

        # --- socio‑econ (RAW) ---
        self.population = np.asarray(config['population'])
        self.prosperity = np.array(config["prosperity"], dtype=float)
        self.remoteness = np.array(config["remoteness"], dtype=float)
        self.health_access = np.array(config["health_access"], dtype=float)
        self.hazard_exposure = np.array(config["hazard_exposure"], dtype=float)

        # --- graphs & caches (RAW) ---
        self.nodes_gdf = config['nodes_gdf']
        self.edges_gdf = config['edges_gdf']
        self.zone_to_node = config['zone_to_node']
        self.node_to_zone = config['node_to_zone']
        self.G_simple = config['G_simple']
        self.road_graph = config['G_proj']

        self.road_distance_cache = dict(config["road_cache"])
        self.alt_paths_cache = dict(config["alt_cache"])
        self.air_distance_cache = dict(config["air_cache"])
        self.road_distance_dynamic = dict(self.road_distance_cache)

        self.air_sorties_cap = int(config.get("air_sorties_cap", 4))
        self.air_cost_factor = float(config.get("air_cost_factor", 1.3))

        # --- conditions / transition matrices (RAW) ---
        self.conditions = list(config['conditions'])
        self._cond_to_idx = {c: i for i, c in enumerate(self.conditions)}

        # --- Optional subsetting for micro env ---
        active = config.get("active_zone_idx", None)
        if active is not None:
            depot_old = int(self.districts.index(self.depot_name))
            active = list(dict.fromkeys(list(active)))  # unique, keep order
            if depot_old not in active:
                active = [depot_old] + [i for i in active if i != depot_old]
            target_Z = int(config.get("num_zones", len(active)))
            active = np.array(active[:target_Z], dtype=int)

        # Terrain sets in OLD id space (before subsetting)
        all_old = set(range(len(self.districts)))
        self.valley_zones = set(config.get("valley_zones", {0, 4, 6})) & all_old
        self.plain_zones = set(config.get("plain_zones", {1, 7})) & all_old
        # (hilly for full space or remapped after subset)

        if active is not None:
            self._subset_to_active_zones(active)  # remaps valley/plain and derives hilly
        else:
            all_idx = set(range(self.num_zones))
            self.hilly_zones = all_idx - self.valley_zones - self.plain_zones

        # all_idx           = set(range(self.num_zones))
        # self.hilly_zones  = all_idx - self.valley_zones - self.plain_zones
        # assert self.valley_zones | self.plain_zones | self.hilly_zones == all_idx
        # assert min(all_idx) >= 0 and max(all_idx) == self.num_zones - 1

        # --- Cooldowns / churn / depot policy
        self._cooldown_anneal_T = int(config.get('_cooldown_anneal_T', 5000))
        self._max_zone_changes_per_step = max(1, int(0.10 * self.num_zones))
        self._max_closed_zones = int(config.get('_max_closed_zones', 4))
        self._depot_min_cooldown = int(config.get('_depot_min_cooldown', 12))
        self._depot_close_budget = int(config.get('_depot_close_budget', 2))
        self._depot_closures_used = 0

        # --- Reward & caps
        self.base_dispatch_factor = np.array(config.get('base_dispatch_factor', [0.5, 0.3, 0.2]), dtype=float)
        self.decay_factor = float(config.get('decay_factor', 0.97))
        self.episode_count = int(config.get('episode_count', 300))
        self.per_step_cap = np.array(config.get("per_step_cap", [450, 270, 180]), dtype=float)
        self.fleet_capacity = float(config.get("fleet_capacity", 900.0))

        self.use_raeb_bonus = getattr(self, "use_raeb_bonus", False)
        self.raeb_beta = getattr(self, "raeb_beta", 0.06)  # scale for RAEB

        self.use_deprivation_shaping = getattr(self, "use_deprivation_shaping", False)
        self.depr_lambda = getattr(self, "depr_lambda", 0.05)  # scale for deprivation

        self.use_equity_shaping = getattr(self, "use_equity_shaping", False)
        self.eq_lambda = getattr(self, "eq_lambda", 0.05)  # scale for equity delta
        self._equity_ema = getattr(self, "_equity_ema", 0.0)  # tracks equity baseline
        self._target_help_ema = 10.0  # seed (units) – tweak

        # (Depot stock sizing knobs used in initialize_depot_stock)
        self.initial_stock_ratio = float(config.get("initial_stock_ratio", 0.95))
        self.initial_stock_min = int(config.get("initial_stock_min", 200_000))
        self.initial_stock_max = int(config.get("initial_stock_max", 300_000))
        self.base_restock_fraction = 0.25

        # --- Diversity knobs
        self.coverage_coef = float(config.get("coverage_coef", 0.8))
        self.repeat_window = int(config.get("repeat_window", 5))
        self.repeat_coef = float(config.get("repeat_coef", 0.25))
        self.helped_clip = float(config.get("helped_clip", 2.0))
        self.zone_eps = float(config.get("zone_eps", 0.15))
        self.zone_temp = float(config.get("zone_temp", 0.8))

        # --- POMDP memories
        self.zone_road_ok_ema = np.full(self.num_zones, 0.5, np.float32)
        self.zone_air_ok_ema = np.full(self.num_zones, 0.5, np.float32)
        self.served_ema = np.zeros(self.num_zones, np.float32)

        # --- initialize state (sets scales used by get_state) ---
        self.reward_log = []
        self.debug_conditions = bool(config.get("debug_conditions", False))
        self.districts_condition = ["Normal"] * self.num_zones

        # --- Spaces (keep consistent with get_state)
        # --- observation/action spaces (consistent with get_state) ---
        Z, R = self.num_zones, self.num_resources
        obs_dim = (Z * R) + (2 * R) + (10 * Z) + 3
        self.observation_space = spaces.Box(low=-1e9, high=1e9, shape=(obs_dim,), dtype=np.float32)

        cfg_max_trip = int(config.get("max_trip_count", 4))
        self.max_trip_count = 1 if self._det else cfg_max_trip
        self.qty_unit = int(config.get("qty_unit", 5))
        self.action_space = spaces.MultiDiscrete(
            [self.num_zones, self.num_resources, 21, self.max_trip_count + 1, 2])

        # Reorder and normalize rows to match self.conditions
        def _prep_matrix(d):
            # Ensure every condition has a row
            missing = [c for c in self.conditions if c not in d]
            if missing:
                raise ValueError(f"Missing transition rows for: {missing}")
            M = {}
            for state, probs in d.items():
                p = np.asarray(probs, dtype=float)
                if p.shape[0] != len(self.conditions):
                    raise ValueError(f"Row '{state}' must have {len(self.conditions)} probs (got {p.shape[0]}).")
                s = p.sum()
                if s <= 0:
                    raise ValueError(f"Bad transition probabilities for '{state}'.")
                M[state] = (p / s)
            return M

        self.condition_matrix_per_zone = _prep_matrix(dict(config['condition_matrix_per_zone']))
        self.hilly_condition_matrix = _prep_matrix(dict(config['hilly_condition_matrix']))

        # --- curriculum flags (safe defaults) ---
        self.freeze_caps = False
        self.freeze_conditions = False
        self.allow_mid_restock = True
        self.allow_aftershock = True
        self.ground_air_in_heavyrain = True
        # early‑space shrinkers (read by step/select_zones)
        self.max_distinct_zones_per_step = int(self.config.get("max_distinct_zones_per_step", 2))
        # penalty scalers (reward)
        self.pen_noops_scale = 1.0
        self.pen_block_scale = 1.0
        self.pen_fail_scale = 1.0

        self.last_zone_belief_any = np.ones(self.num_zones, dtype=np.float32)  # default: “all open”
        self.zone_open_belief_step_mean = 1.0

        self.reset_internal_state()

    def update_conditions_dynamic(self):

        if getattr(self, "freeze_conditions", False):
            return

        t = int(self.timestep)

        # snapshot for diffs/logging
        prev_closed = {z for z in range(self.num_zones) if not self.is_accessible(z, "Road")}
        eligible = [z for z in range(self.num_zones) if t >= int(self.next_condition_change_per_zone[z])]
        self._shuffle_inplace(eligible)  # deterministic-friendly shuffle if you implemented it that way
        eligible = eligible[:self._max_zone_changes_per_step]

        # 3) current closed budget (road-closed)
        closed_budget_left = max(0, self._max_closed_zones - len(prev_closed))
        changed = []

        for z in eligible:
            curr = self.districts_condition[z]
            P = self.hilly_condition_matrix if z in self.hilly_zones else self.condition_matrix_per_zone
            nxt = self._choice(self.conditions, p=P[curr])  # should be argmax in deterministic mode

            # depot safeguards
            if z == self.depots_idx and nxt in ('Landslide', 'Both'):
                if self._depot_closures_used >= self._depot_close_budget:
                    nxt = 'HeavyRain' if curr != 'HeavyRain' else 'Normal'
                else:
                    self._depot_closures_used += 1

            # mild reopen bias for long-closed hilly zones
            if curr in ('Landslide', 'Both') and z in self.hilly_zones and nxt in ('Landslide', 'Both'):
                if self._bernoulli(0.25, z=z, t=t, salt=1):
                    nxt = 'HeavyRain'

            cd = int(self.sample_cooldown(z, t, next_state=nxt))
            if z == self.depots_idx:
                cd = max(self._depot_min_cooldown, cd)

            curr_closed = (curr in ('Landslide', 'Both'))
            next_closed = (nxt in ('Landslide', 'Both'))
            if (not curr_closed) and next_closed:
                if closed_budget_left > 0:
                    self.districts_condition[z] = nxt
                    closed_budget_left -= 1
                else:
                    self.districts_condition[z] = 'HeavyRain' if curr != 'HeavyRain' else 'Normal'
            else:
                self.districts_condition[z] = nxt

            self.next_condition_change_per_zone[z] = t + cd
            if self.districts_condition[z] != curr:
                changed.append((z, curr, self.districts_condition[z], cd))

        # emergency reopen if over cap
        closed_idxs = [i for i in range(self.num_zones) if self.districts_condition[i] in ('Landslide', 'Both')]
        if len(closed_idxs) > self._max_closed_zones:
            _unmet = self.demand.sum(axis=1).astype(float)
            if _unmet.max() <= 0:
                need_scores = np.ones(self.num_zones, dtype=float)
            else:
                need_scores = (self.need_w.astype(float) + 0.5 * (self.severity.astype(float) / 3.0) + 0.2
                               * (_unmet / (_unmet.max() + 1e-6)))
            closed_sorted = sorted(closed_idxs, key=lambda i: need_scores[i])
            to_reopen = closed_sorted[:len(closed_idxs) - self._max_closed_zones]
            for z in to_reopen:
                old = self.districts_condition[z]
                self.districts_condition[z] = 'HeavyRain'
                cd = int(self.sample_cooldown(z, t, next_state='HeavyRain'))
                self.next_condition_change_per_zone[z] = t + cd
                changed.append((z, old, 'HeavyRain', cd))

        now_closed = {z for z in range(self.num_zones) if not self.is_accessible(z, "Road")}
        closures = sorted(now_closed - prev_closed)
        openings = sorted(prev_closed - now_closed)
        if self.debug_conditions or getattr(self, "debug_fail", False):
            print(f"[Conditions @t={t}] closures={closures} openings={openings}")
            if changed:
                prev_cond = getattr(self, "districts_condition_prev", None)  # optional
                print("  changed:", [(z, c, self.districts_condition[z]) for z, c, _, _ in changed])

        if changed or closures or openings:
            self.update_dynamic_road_cache(now_closed)

    def sample_cooldown(self, z: int, t: int, next_state: str = None) -> int:
        """
        Terrain-conditioned cooldown with anneal + state-aware multipliers.
        If next_state is provided, we lengthen for closures and shorten for openings.
        """
        # 1) base ranges by terrain (start softer for hilly)
        if z in self.plain_zones:
            base_lo, base_hi = 3, 5
            tgt_lo, tgt_hi = 3, 5
        elif z in self.valley_zones:
            base_lo, base_hi = 6, 12
            tgt_lo, tgt_hi = 6, 12
        else:
            base_lo, base_hi = 8, 16
            tgt_lo, tgt_hi = 12, 24

        alpha = min(max(t / max(1, int(self._cooldown_anneal_T)), 0.0), 1.0)
        lo = int(round((1 - alpha) * base_lo + alpha * tgt_lo))
        hi = int(round((1 - alpha) * base_hi + alpha * tgt_hi))

        mult = 1.0
        if next_state is not None:
            next_closed = (next_state in ('Landslide', 'Both'))
            next_open = (next_state in ('Normal', 'HeavyRain'))
            if next_closed:
                mult *= 1.2
            elif next_open:
                mult *= 0.8

        return self._cooldown_from_range(lo, hi, mult=mult)

    def initialize_depot_stock(self):
        steps = int(self.max_timesteps)
        pipe_total = float(self.fleet_capacity) * steps

        total_stock = int(self.initial_stock_ratio * pipe_total)
        total_stock = max(self.initial_stock_min, min(self.initial_stock_max, total_stock))

        R = int(self.num_resources)
        mix = np.asarray(self.base_dispatch_factor, dtype=float).reshape(-1)
        if mix.size != R:
            # robust: take first R entries or broadcast a scalar
            mix = (mix[:R] if mix.size >= R else np.full(R, float(mix[0] if mix.size else 1.0)))
        mix = mix / (mix.sum() + 1e-9)

        per_res = np.maximum(1, (total_stock * mix).astype(int))

        self.depot_stock_initial = per_res.astype(float).copy()
        self.depot_stock = per_res.astype(float).copy()

        self.update_max_dispatch()

        if getattr(self, "debug_caps", False):
            print(
                f"[Init Depot] total_stock={int(per_res.sum())} split={per_res.tolist()} (mix {np.round(mix, 2).tolist()})")
            print(f"[Init Caps] per_step_cap={np.asarray(self.per_step_cap, int).reshape(-1)[:R].tolist()}, "
                  f"fleet_capacity={int(self.fleet_capacity)} -> "
                  f"initial max_dispatch={np.asarray(self.max_dispatch_per_resource, int).reshape(-1)[:R].tolist()}")

    def apply_midpoint_restock(self):
        """
        Mid-episode restock with context-aware scaling.
        Also starts a short 'aid ramp' over the next few steps.
        """
        # ---- safe defaults
        if not hasattr(self, "base_restock_fraction"):
            self.base_restock_fraction = 0.25

        blocked_ratio = sum(1 for c in self.districts_condition if c in ('Both', 'Landslide')) / max(1, self.num_zones)
        freed_ratio = sum(1 for s in self.severity if s == 1) / max(1, self.num_zones)

        pop = np.asarray(self.population, dtype=float)
        sev = np.asarray(self.severity, dtype=int)

        # Build weights of length R
        R = int(self.num_resources)
        weights = np.ones(R, dtype=float)
        if R == 3:
            food_weight = pop.sum()
            medicine_weight = pop[sev == 3].sum() * 2.0 + pop[sev == 2].sum()
            shelter_weight = pop[sev >= 2].sum() * 0.5
            weights = np.array([food_weight, medicine_weight, shelter_weight], dtype=float)
        else:
            # generic: weight by population (safe, monotone)
            weights = np.full(R, max(pop.sum(), 1.0), dtype=float)

        proportions = weights / (weights.sum() + 1e-9)

        adjusted_fraction = float(self.base_restock_fraction) * (1 - 0.3 * blocked_ratio) * (1 + 0.2 * freed_ratio)

        avg_severity = float(np.mean(sev)) if sev.size else 1.0
        unmet_ratio = float(np.sum(self.demand)) / (float(np.sum(pop)) + 1e-6) if pop.sum() > 0 else 0.0
        unmet_ratio = float(np.clip(unmet_ratio, 0.0, 1.0))

        base_aid = 1.5
        severity_boost = 0.3 * (avg_severity / 3.0)
        unmet_boost = 0.5 * unmet_ratio
        international_aid_multiplier = base_aid + severity_boost + unmet_boost

        target_stock = np.minimum(self.depot_stock_initial * international_aid_multiplier,
                                  self.depot_stock_initial * 2.0)

        remaining_steps = max(1, int(self.max_timesteps - self.timestep))
        cap_days = float(self.config.get("mid_restock_days", 3))
        max_restock_by_flow = np.asarray(self.per_step_cap, dtype=float).reshape(-1)[:R] * min(cap_days,
                                                                                               remaining_steps)

        immediate_restock = adjusted_fraction * self.depot_stock_initial * proportions
        restock_amt_per_res = np.minimum(immediate_restock, max_restock_by_flow)
        restock_amt_per_res = np.maximum(0.0, restock_amt_per_res)

        self.depot_stock = np.minimum(self.depot_stock + restock_amt_per_res, self.depot_stock_initial * 2.0)

        delta = np.maximum(0.0, target_stock - self.depot_stock)
        self.aid_restock_increment = delta / 5.0
        self.aid_restock_steps_remaining = 5

        self.update_max_dispatch()

        if getattr(self, "debug_caps", False):
            print(f"[Restock @Midpoint] Blocked={blocked_ratio:.2f} Freed={freed_ratio:.2f} "
                  f"| AidMult={international_aid_multiplier:.2f} -> Immediate={np.round(restock_amt_per_res, 1).tolist()} "
                  f"| ramp(5)~{np.round(self.aid_restock_increment, 1).tolist()}")

    def update_max_dispatch(self):
        """
        Dynamically adjust max_dispatch_per_resource based on:
        - Current depot stock health
        - Transport condition (share of road-closed zones)
        - Priority/severity tilts (need_w, priority)
        """
        if getattr(self, "freeze_caps", False):
            return

        if not hasattr(self, "depot_stock_initial"):
            return

        sev = np.asarray(getattr(self, "severity", np.ones(self.num_zones, dtype=int)), dtype=int)
        self.severity = sev
        self.need_w = np.asarray(getattr(self, "need_w", np.ones(self.num_zones, dtype=float)), dtype=float)
        self.priority = np.asarray(getattr(self, "priority", np.ones(self.num_zones, dtype=float) * 2.0), dtype=float)

        denom = np.maximum(1.0, np.asarray(self.depot_stock_initial, dtype=float))
        stock_ratio = (np.asarray(self.depot_stock, dtype=float) / denom).clip(0.0, 10.0)

        blocked_zones_ratio = sum(1 for c in self.districts_condition if c in ('Both', 'Landslide')) / max(1,
                                                                                                           self.num_zones)
        if not hasattr(self, "blocked_ratio_avg"):
            self.blocked_ratio_avg = blocked_zones_ratio
        self.blocked_ratio_avg = 0.8 * self.blocked_ratio_avg + 0.2 * blocked_zones_ratio

        reduction_factor = float(np.clip(stock_ratio.mean(), 0.3, 1.0))
        condition_factor = float(max(0.5, 1.0 - (blocked_zones_ratio * 0.3)))

        R = int(self.num_resources)
        if R == 3:
            sev3_need = float((self.need_w[sev == 3]).sum()) if np.any(sev == 3) else 0.0
            sev2_need = float((self.need_w[sev == 2]).sum()) if np.any(sev == 2) else 0.0
            all_need = float(self.need_w.sum())
            weights = np.array([
                0.5 * all_need + 0.5 * (sev2_need + sev3_need),  # Food
                0.2 * all_need + 0.8 * (sev3_need + 0.5 * sev2_need),  # Medicine
                0.4 * all_need + 0.6 * (sev2_need + sev3_need),  # Shelter
            ], dtype=float)
        else:
            weights = np.full(R, max(float(self.need_w.sum()), 1.0), dtype=float)

        sw = weights / (weights.sum() + 1e-9)
        sw = np.maximum(sw, 0.10)
        sw = sw / (sw.sum() + 1e-9)

        avg_priority_all = float(np.mean(self.priority)) if self.priority.size else 2.0
        boosts = np.clip(np.full(R, 1.0 + 0.15 * (avg_priority_all - 2.0), dtype=float), 0.85, 1.2)

        per_step_cap = np.asarray(self.per_step_cap, dtype=float).reshape(-1)[:R]
        target_dispatch = per_step_cap * sw * reduction_factor * condition_factor * boosts

        total_td = float(target_dispatch.sum())
        scale = min(1.0, float(self.fleet_capacity) / total_td) if total_td > 1e-9 else 1.0
        target_dispatch = np.maximum(0.0, target_dispatch * scale)

        if hasattr(self, "max_dispatch_per_resource"):
            prev = np.asarray(self.max_dispatch_per_resource, dtype=float).reshape(-1)[:R]
            target_dispatch = np.clip(target_dispatch, prev * 0.8, prev * 1.2)

        self.max_dispatch_per_resource = np.minimum(
            np.floor(target_dispatch).astype(int),
            np.maximum(0, np.asarray(self.depot_stock, int).reshape(-1)[:R]))

    def reset_internal_state(self):
        # --- episode clock ---
        self.timestep = 0

        # --- start conditions ---
        self.districts_condition = ['Normal'] * self.num_zones

        # --- initial severity ---
        if not self._det:
            self.severity = np.array([
                self.np_random.choice(
                    [1, 2, 3],
                    p=([0.30, 0.40, 0.30] if self.hazard_exposure[z] <= 0.30 else
                       [0.10, 0.30, 0.60] if self.hazard_exposure[z] > 0.50 else
                       [0.15, 0.35, 0.50]))
                for z in range(self.num_zones)
            ], dtype=int)
        else:
            hx = np.asarray(self.hazard_exposure, dtype=float)
            self.severity = np.where(hx > 0.66, 3, np.where(hx > 0.33, 2, 1)).astype(int)

        # --- accumulators & memories ---
        self.cumulative_lives_helped = np.zeros(self.num_zones, dtype=float)
        self.time_since_served = np.zeros(self.num_zones, dtype=int)
        # removed: self.served_counts (unused)

        # fixed triggers
        if not self._det:
            self.restock_trigger = int(self.max_timesteps // 2) + int(self.np_random.integers(-5, 6))
            self.aftershock_trigger = int(self.np_random.integers(3, 10))
        else:
            self.restock_trigger = int(self.max_timesteps // 2)
            self.aftershock_trigger = 6

        # --- derived need weight (static per ep) ---
        nw = (0.30 * (1.0 - self.prosperity)
              + 0.20 * self.remoteness
              + 0.20 * (1.0 - self.health_access)
              + 0.10 * self.hazard_exposure)
        self.need_w = np.clip(nw, 0.2, 1.5)

        # --- initial priority ---
        if not self._det:
            unmet_base = self.np_random.uniform(0.5, 1.5, self.num_zones)
        else:
            zids = np.arange(self.num_zones)
            unmet_base = 0.5 + (zids % 5) * (1.0 / 5.0)

        inv_pop = 1.0 / (np.asarray(self.population, dtype=float) + 1e-6)
        inv_pop = inv_pop / (inv_pop.max() + 1e-9)
        equity_deficit = np.clip(inv_pop, 0.0, 1.0)
        noise = (0.0 if self._det else self.np_random.normal(0.0, 0.05, self.num_zones))

        priority_score = (0.6 * self.severity
                          + 0.3 * unmet_base
                          + 0.1 * (1.0 - equity_deficit)
                          + noise)
        self.priority = np.clip(np.round(priority_score), 1, 3).astype(int)

        # --- depot stock once (remove duplicate call) ---
        if not hasattr(self, "base_restock_fraction"):
            self.base_restock_fraction = 0.25
        self.initialize_depot_stock()

        # --- demand ---
        self.population = np.asarray(self.population, dtype=np.float64)
        sev_norm = self.severity.astype(np.float64) / 3.0

        R = int(self.num_resources)
        # Use the same shapes but slice/broadcast to R
        a = (np.array([0.9, 1.2, 1.0], dtype=np.float64)[:R] if R > 1 else np.array([1.0], dtype=np.float64))
        b = (np.array([0.4, 0.8, 0.6], dtype=np.float64)[:R] if R > 1 else np.array([0.6], dtype=np.float64))
        scale = (np.array([90.0, 55.0, 65.0], dtype=np.float64)[:R] if R > 1 else np.array([90.0], dtype=np.float64))

        if not self._det:
            rnd = self.np_random.random((self.num_zones, R))
            jitter = 0.85 + 0.3 * self.np_random.random((self.num_zones, R))
        else:
            zgrid = (np.arange(self.num_zones)[:, None] % 7) / 7.0
            rnd = 0.2 + 0.6 * zgrid
            jitter = 0.85 + 0.15 * zgrid
            # ensure R dimension
            rnd = np.repeat(rnd[:, :1], R, axis=1)
            jitter = np.repeat(jitter[:, :1], R, axis=1)

        base = a[None, :] * self.need_w[:, None] + b[None, :] * sev_norm[:, None] + 0.2 * rnd
        demand = scale[None, :] * base * jitter
        demand = np.asarray(demand, dtype=np.float64)

        per_cap_ceiling = (np.array([0.18, 0.10, 0.12], dtype=np.float64)[:R] if R > 1
                           else np.array([0.18], dtype=np.float64))
        cap = np.asarray(self.population, dtype=np.float64)[:, None] * per_cap_ceiling[None, :]
        self.demand = np.minimum(np.round(demand), cap).astype(np.float64)

        # --- trackers for demand and severity groups ---
        self.total_expected_demand = [float(self.demand.sum())]
        self.expected_demand_by_severity = {
            1: [float(self.demand[self.severity == 1].sum())],
            2: [float(self.demand[self.severity == 2].sum())],
            3: [float(self.demand[self.severity == 3].sum())],
        }

        # --- next condition change times ---
        self.next_condition_change_per_zone = np.zeros(self.num_zones, dtype=int)
        for z in range(self.num_zones):
            self.next_condition_change_per_zone[z] = self.timestep + int(self.sample_cooldown(z, t=0))

        # --- repeat/served EMAs & histories ---
        self.recent_zones = deque(maxlen=self.repeat_window)
        self.served_ema = np.full(self.num_zones, 0.1, dtype=np.float32)
        self.zone_road_ok_ema = np.full(self.num_zones, 0.7, np.float32)
        self.zone_air_ok_ema = np.full(self.num_zones, 0.7, np.float32)

        # --- attempted/blocked EMA
        self.zone_road_blocked_ema = np.full(self.num_zones, 0.15, np.float32)
        self.zone_air_blocked_ema = np.full(self.num_zones, 0.15, np.float32)
        self.zone_road_attempt_ema = np.zeros(self.num_zones, np.float32)
        self.zone_air_attempt_ema = np.zeros(self.num_zones, np.float32)
        # removed: self.deliveries_by_severity (unused)

        # --- helped clipping anneal (curriculum‑tunable) ---
        self.helped_clip_frac_start = float(getattr(self, "helped_clip_frac_start", 0.50))
        self.helped_clip_frac_final = float(getattr(self, "helped_clip_frac_final", 0.30))
        self.helped_clip_anneal_T = int(getattr(self, "helped_clip_anneal_T", 20))

        # --- severity hysteresis & moving averages ---
        self.severity_cooldown = 8
        self._last_sev_update = np.full(self.num_zones, -10, dtype=int)
        self.expected_demand_ma = np.array([float(self.demand[z].sum()) for z in range(self.num_zones)], dtype=float)
        self.priority_ema = np.zeros(self.num_zones, dtype=float)

        # --- per-episode depot closure counters ---
        self._depot_closures_used = 0

        # --- per-episode normalization baselines for get_state() ---
        self.demand_roll_max = None
        self._stock_scale = np.asarray(self.depot_stock_initial, dtype=np.float64).reshape(-1)[:R].copy()
        self._cap_scale = np.asarray(self.per_step_cap, dtype=np.float64).reshape(-1)[:R].copy()

        # --- dynamic road cache ---
        if hasattr(self, "update_dynamic_road_cache"):
            self.update_dynamic_road_cache(set())

        # --- sorties counter (clean init for get_state) ---
        self.air_sorties_used = 0

        # --- belief: force re-init of latent condition posterior (history-only) ---
        self._cond_belief = None  # NEW

        # --- expected openness features for obs (history-only forecast) ---
        self.include_expected_open = getattr(self, "include_expected_open", True)
        self._update_expected_open_cache(W=6)

        if getattr(self, "include_expected_open", False) and \
                (getattr(self, "exp_open_road", None) is not None) and \
                (getattr(self, "exp_open_air", None) is not None):
            self.last_zone_belief_any = 0.5 * (self.exp_open_road + self.exp_open_air)  # NEW
        else:
            self.last_zone_belief_any = np.full(self.num_zones, 0.7, dtype=np.float32)

        self._prev_unmet_by_zone = np.maximum(self.demand, 0.0).sum(axis=1).astype(np.float64)

        # --- reward log ---
        self.reward_log = []

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.reset_internal_state()
        return self.get_state(), {}

    def get_state(self):
        """
        Observation with NO per-zone 'current condition' one-hots.
        Contents (concatenated):
          [ demand_norm (Z*R),
            depot_stock_norm (R),
            severity_norm (Z),
            globals_vec (3+R),
            road_belief (Z),
            air_belief  (Z),
            service_ema (Z) ]
        """
        Z, R = self.num_zones, self.num_resources
        eps = 1e-6

        demand = self.demand.astype(np.float64, copy=False)
        if (getattr(self, "demand_roll_max", None) is None) or (self.demand_roll_max.shape != demand.shape):
            self.demand_roll_max = np.maximum(demand, 50.0)
        else:
            self.demand_roll_max = np.maximum(0.99 * self.demand_roll_max + 0.01 * demand, 50.0)
        demand_norm = (demand / (self.demand_roll_max + eps)).clip(0.0, 1.0).astype(np.float32).flatten()

        # depot stock norm (length R)
        depot_stock = np.asarray(self.depot_stock, dtype=np.float64).reshape(-1)[:R]
        stock_scale = np.maximum(np.asarray(self._stock_scale, dtype=np.float64).reshape(-1)[:R], 1.0)
        depot_stock_norm = (depot_stock / (stock_scale + eps)).clip(0.0, 1.0).astype(np.float32)

        severity_norm = (self.severity.astype(np.float32) - 1.0) / 2.0

        # sorties guard
        air_cap = int(getattr(self, "air_sorties_cap", 0))
        air_used = int(getattr(self, "air_sorties_used", 0))
        sorties_left_ratio = float(max(air_cap - air_used, 0)) / float(air_cap + 1e-6) if air_cap > 0 else 0.0

        cap_left = np.asarray(self.max_dispatch_per_resource, dtype=np.float64).reshape(-1)[:R]
        cap_scale = np.maximum(np.asarray(self._cap_scale, dtype=np.float64).reshape(-1)[:R], 1.0)
        cap_left_ratio = (cap_left / (cap_scale + eps)).clip(0.0, 1.0).astype(np.float32)

        globals_vec = np.array([
            1.0 if self.is_accessible(self.depots_idx, "Road") else 0.0,
            1.0 if self.is_accessible(self.depots_idx, "Air") else 0.0,
            sorties_left_ratio,
        ], dtype=np.float32)
        globals_vec = np.concatenate([globals_vec, cap_left_ratio], axis=0).astype(np.float32)

        road_belief = self.zone_road_ok_ema.astype(np.float32)
        air_belief = self.zone_air_ok_ema.astype(np.float32)
        service_ema = self.served_ema.astype(np.float32)

        # --- new per-mode history features ---
        road_blocked = getattr(self, "zone_road_blocked_ema", np.zeros(self.num_zones, np.float32)).astype(np.float32)
        air_blocked = getattr(self, "zone_air_blocked_ema", np.zeros(self.num_zones, np.float32)).astype(np.float32)
        road_attempt = getattr(self, "zone_road_attempt_ema", np.zeros(self.num_zones, np.float32)).astype(np.float32)
        air_attempt = getattr(self, "zone_air_attempt_ema", np.zeros(self.num_zones, np.float32)).astype(np.float32)

        # optional derived posteriors (cheap; improve calibration a bit)
        eps = 1e-6
        road_open_ratio = (road_belief / (road_belief + road_blocked + eps)).astype(np.float32)
        air_open_ratio = (air_belief / (air_belief + air_blocked + eps)).astype(np.float32)

        # --- expected openness features (optional) ---
        if getattr(self, "include_expected_open", False) and \
                (getattr(self, "exp_open_road", None) is not None) and \
                (getattr(self, "exp_open_air", None) is not None):
            expected_open_feats = np.stack(
                [self.exp_open_road, self.exp_open_air], axis=0
            ).astype(np.float32).reshape(-1)
        else:
            expected_open_feats = np.zeros(2 * self.num_zones, dtype=np.float32)

        obs = np.concatenate([
            demand_norm,  # Z*R
            depot_stock_norm,  # R
            severity_norm,  # Z
            globals_vec,  # 3 + R
            expected_open_feats,  # 2*Z
            road_belief,  # Z
            air_belief,  # Z
            road_blocked,  # Z  <-- added
            air_blocked,  # Z  <-- added
            road_attempt,  # Z  <-- added
            air_attempt,  # Z  <-- added
            service_ema,  # Z
        ]).astype(np.float32)

        expected = Z * R + 2 * R + 10 * Z + 3
        assert obs.shape[0] == expected, f"Obs length {obs.shape[0]} != expected {expected}"
        return obs

    # ---- Access check (OPTIONAL tweak: keep Air available in HeavyRain)
    def is_accessible(self, zone_id, mode) -> bool:
        cond = self.districts_condition[zone_id]
        if cond == 'Normal':
            return True

        if cond == 'HeavyRain':
            # Road: allowed (you already slow it down elsewhere)
            if mode == 'Road':
                return True

            # curriculum: optionally disable air grounding during warmup
            if not getattr(self, "ground_air_in_heavyrain", True):
                return True

            # Air: sometimes grounded in HeavyRain (more often in hilly zones)
            # No new state: use a deterministic hash over a small time window to create short-lived grounding.
            # This yields persistence for ~8 steps and higher probability with higher hazard exposure.
            window = 8  # steps per “weather window” of persistent grounding
            hz = float(self.hazard_exposure[zone_id])
            # base grounding prob by terrain
            if zone_id in self.hilly_zones:
                p0 = 0.20  # baseline in hills
            elif zone_id in self.valley_zones:
                p0 = 0.10
            else:  # plains
                p0 = 0.06
            p = max(0.0, min(0.5, p0 + 0.30 * hz))  # cap to 50%

            # deterministic pseudo‑random in [0,1) per (zone, window)
            w = int(self.timestep // window)
            u = (hash((zone_id, w, int(hz * 1000))) % 10_000) / 10_000.0

            return u >= p  # grounded if u < p

        if cond == 'Landslide':
            return mode == 'Air'

        if cond == 'Both':
            return False

        return False

    def decode_action(self, raw_action):
        """
        Deliver only:
          [zone, res, qty_bin, trips, mode]
        -> qty = qty_bin * qty_unit, trips>=1, mode in {'Road','Air'}.
        """
        a = list(map(int, raw_action))
        if len(a) != 5:
            raise ValueError(f"Action must have 5 integers, got {a}")
        zone, res, qty_bin, trips, mode_code = a
        qty = max(1, int(qty_bin)) * int(getattr(self, "qty_unit", 1))
        trips = max(1, int(trips))
        mode = "Road" if int(mode_code) == 0 else "Air"
        return int(zone), int(res), int(qty), int(trips), mode

    def step(self, action_batch, penalty_scale=1.0):
        """
        Execute K actions in one timestep.
        Each action row: [zone, res, qty_bin, trips, mode]  (mode: 0=Road, 1=Air)
        - Multi-zone & multi-trip supported by passing multiple rows.
        - Environment does NOT invent extra trips/zones; it runs exactly what the agent provided.
        """

        # ===== Config flags (safe defaults if not set in __init__) =====
        use_raeb_bonus = getattr(self, "use_raeb_bonus", False)
        raeb_beta = getattr(self, "raeb_beta", 0.03)

        use_deprivation_shaping = getattr(self, "use_deprivation_shaping", False)
        depr_lambda = getattr(self, "depr_lambda", 0.05)

        use_equity_shaping = getattr(self, "use_equity_shaping", False)
        eq_lambda = getattr(self, "eq_lambda", 0.05)
        if not hasattr(self, "_equity_ema"):
            self._equity_ema = 0.0

        # ---- robust action parser ----
        def _to_rows(ab):
            if ab is None:
                return []
            # numpy -> list
            if isinstance(ab, np.ndarray):
                if ab.ndim == 1 and ab.size == 5:
                    return [ab.tolist()]
                if ab.ndim == 2 and ab.shape[1] == 5:
                    return ab.tolist()
                ab = ab.tolist()
            # list/tuple cases
            if isinstance(ab, (list, tuple)):
                if len(ab) == 5 and all(np.isscalar(x) for x in ab):
                    return [list(map(int, ab))]
                try:
                    arr = np.asarray(ab, dtype=int)
                    if arr.ndim == 1 and arr.size == 5:
                        return [arr.tolist()]
                    if arr.ndim == 2 and arr.shape[1] == 5:
                        return arr.tolist()
                except Exception:
                    pass
            return []

        action_rows = _to_rows(action_batch)

        # -- Backup plan --
        allow_redirect = getattr(self, "allow_redirect", True)
        mode_switch_tax = float(getattr(self, "mode_switch_tax", 0.02))  # small extra delay/cost
        redirect_tax_units = float(getattr(self, "redirect_tax_units", 0.05))  # units lost when redirecting

        # 1) evolve conditions
        self.update_conditions_dynamic()

        ## for updating road or air condition to obs
        # self._update_expected_open_cache(W=6)   # <- add this line here

        # --- hard guard: demand must be finite at step start ---
        self.demand = np.nan_to_num(self.demand, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64, copy=False)

        # gentle restock ramp, if active
        if getattr(self, "aid_restock_steps_remaining", 0) > 0:
            if not hasattr(self, "aid_restock_increment"):
                self.aid_restock_increment = np.zeros_like(self.depot_stock, dtype=float)
            self.depot_stock = np.minimum(
                self.depot_stock + self.aid_restock_increment,
                self.depot_stock_initial * 2.0
            )
            self.aid_restock_steps_remaining -= 1
            self.update_max_dispatch()

        # === snapshot unmet-by-zone *before* any deliveries this step ===
        prev_unmet_snapshot = np.maximum(self.demand, 0.0).sum(axis=1).astype(np.float64)  # shape [Z]

        # route belief & history decay (per step)
        DECAY = 0.995
        self.zone_road_ok_ema *= DECAY
        self.zone_air_ok_ema *= DECAY
        # NEW: blocked & attempt EMAs
        self.zone_road_blocked_ema *= DECAY
        self.zone_air_blocked_ema *= DECAY
        self.zone_road_attempt_ema *= DECAY
        self.zone_air_attempt_ema *= DECAY

        EMA_ALPHA = 0.30  # success/open update step-size
        BLOCK_ALPHA = float(getattr(self, "blocked_ema_alpha", 0.30))
        ATTEMPT_ALPHA = float(getattr(self, "attempt_ema_alpha", 0.15))

        # keep demand in float64 for safety
        if self.demand.dtype != np.float64:
            self.demand = self.demand.astype(np.float64, copy=True)

        # apply any pending aftershock carryover at step start
        if hasattr(self, 'aftershock_carryover') and self.aftershock_carryover:
            for z, extra in list(self.aftershock_carryover.items()):
                self.demand[z] = np.maximum(self.demand[z] + extra.astype(np.float64), 0.0)
                del self.aftershock_carryover[z]
            if getattr(self, "debug_fail", False):
                print("[Aftershock Carryover] Applied at step start")

        # 2) accumulators
        Z, Rn = self.num_zones, self.num_resources
        delivered_per_zone = np.zeros(Z, dtype=float)
        dispatch_count = np.zeros(Rn, dtype=float)
        transport_cost = 0.0
        total_failed = 0.0
        trips_used = 0
        self.air_sorties_used = 0  # reset per step
        time_delay_pen = 0.0
        road_trips_used = 0
        air_trips_used = 0
        raeb_signal = 0.0
        air_time_shaping_total = 0.0  # <-- NEW: sum of air-time bonuses over all successful trips this step
        delay_road = 0.0
        delay_switch = 0.0
        delay_redirect = 0.0
        air_cap_hits_this_step = 0

        # debug/notes
        fail_notes = []
        fail_counts = defaultdict(int)

        def _note(msg):
            s = str(msg)
            fail_notes.append(s)
            if getattr(self, "debug_fail", False):
                print(s)

        # caps/units
        max_cap = np.array(self.max_dispatch_per_resource, dtype=float)
        qty_unit = int(getattr(self, "qty_unit", 1))

        # 3) parse rows as given (K = len(action_rows))
        deliveries_raw = []  # (zone, res, qty_per_trip, trips, mode_str)
        requested_units = 0

        for raw in action_rows:
            arr = list(map(int, raw))
            if len(arr) != 5:
                continue
            zone, res, qty_bin, trips, mode = arr
            if not (0 <= zone < self.num_zones):     continue
            if not (0 <= res < self.num_resources): continue
            qty_per_trip = max(0, int(qty_bin)) * qty_unit
            trips = max(0, int(trips))
            if qty_per_trip <= 0 or trips <= 0:
                continue
            mode_str = "Road" if int(mode) == 0 else "Air"
            deliveries_raw.append((int(zone), int(res), int(qty_per_trip), int(trips), mode_str))

        # --- merge/cap: limit distinct zones and per-zone trips ---
        max_trip = int(getattr(self, "max_trip_count", 4))
        Nz_max = int(getattr(self, "max_distinct_zones_per_step", 2))

        agg = defaultdict(lambda: [0, 0])  # (qty_sum, trips_sum)
        for (z, r, q, tr, m) in deliveries_raw:
            agg[(z, r, m)][0] += int(q)
            agg[(z, r, m)][1] += int(tr)

        by_zone = {}
        for (z, r, m), (qs, ts) in agg.items():
            by_zone.setdefault(int(z), []).append((int(r), m, int(qs), int(ts)))

        top_z = self.select_zones(list(by_zone.keys()), Nz_max)

        deliveries = []
        for z in top_z:
            zone_trip_budget = max_trip
            for (r, m, qs, ts) in by_zone[z]:
                if zone_trip_budget <= 0:
                    break
                trips = max(1, min(int(ts), zone_trip_budget))
                qty_per_trip = max(1, int(round(qs / trips)))
                deliveries.append((z, r, qty_per_trip, trips, m))
                zone_trip_budget -= trips

        # --- clip Air trips to the remaining per-step budget (no hard mask) ---
        clipped_air_trips = 0
        if int(getattr(self, "air_sorties_cap", 0)) > 0:
            budget = int(self.air_sorties_cap) - int(self.air_sorties_used)
            clipped = []
            for (z, r, q, tr, m) in deliveries:
                if m == "Air":
                    take = min(int(tr), max(0, budget))
                    clipped_row = max(0, int(tr) - take)
                    clipped_air_trips += clipped_row
                    air_cap_hits_this_step += clipped_row
                    budget -= take
                    tr = take
                clipped.append((z, r, q, tr, m))
            deliveries = clipped

        deliveries = [(z, r, q, tr, m) for (z, r, q, tr, m) in deliveries if tr > 0]

        requested_deliveries = len(deliveries)
        requested_units = int(sum(q * tr for _, _, q, tr, _ in deliveries))

        # Bookkeep the clip as a blocked event (so it shows up in your plots / penalties)
        if clipped_air_trips > 0:
            fail_counts["air_sorties_cap"] = fail_counts.get("air_sorties_cap", 0) + int(clipped_air_trips)

        # 4) execute exactly what was requested
        for zone, res_id, qty_per_trip, trips, mode in deliveries:

            # --- curriculum overrides (apply here; do NOT use qty_bin) ---
            m = mode
            if getattr(self, "force_road_only", False): m = "Road"
            if getattr(self, "ignore_qty_bin", False): qty_per_trip = self.qty_unit  # override to base unit

            # skip zones with zero demand for that resource (but still count failure)
            if float(self.demand[zone, res_id]) <= 0.0:
                fail_counts["no_demand"] += 1
                _note(f"[FAIL] zone={zone} res={res_id}: no_demand")
                continue

            for _ in range(trips):
                # per-resource cap
                if dispatch_count[res_id] >= max_cap[res_id]:
                    fail_counts["cap_exhausted"] += 1
                    _note(f"[FAIL] zone={zone} res={res_id}: cap_exhausted")
                    total_failed += qty_per_trip
                    break

                # amount bounded by stock/demand/cap
                ship = min(qty_per_trip, int(self.depot_stock[res_id]), int(self.demand[zone, res_id]),
                           int(max_cap[res_id] - dispatch_count[res_id]))

                if ship <= 0:
                    fail_counts["ship_leq0"] += 1
                    reasons = []
                    if int(self.depot_stock[res_id]) <= 0:                reasons.append("depot_empty")
                    if int(self.demand[zone, res_id]) <= 0:               reasons.append("no_demand")
                    if (max_cap[res_id] - dispatch_count[res_id]) <= 0:   reasons.append("cap_exhausted")
                    _note(
                        f"[FAIL] depot->{zone} {m} res={res_id} qty={qty_per_trip}: {('|'.join(reasons) or 'ship<=0')}")

                    # bounded, reason-aware weight
                    w = 1.0
                    if "no_demand" in reasons: w = min(w, 0.25)
                    if "depot_empty" in reasons: w = min(w, 0.50)
                    # cap_exhausted stays 1.0

                    total_failed += w * qty_per_trip
                    continue

                # withdraw from depot now (refund on hard travel fail)
                self.depot_stock[res_id] -= ship

                # ---- finalize (zone, mode) we will actually use ----
                cur_zone = int(zone)
                cur_mode = m

                # NEW: attempted this (zone, mode)
                sel_att = self.zone_road_attempt_ema if cur_mode == "Road" else self.zone_air_attempt_ema
                sel_att[cur_zone] = (1.0 - ATTEMPT_ALPHA) * sel_att[cur_zone] + ATTEMPT_ALPHA

                # 1) observe initial endpoint accessibility and update belief for the chosen mode
                init_depot_ok = self.is_accessible(self.depots_idx, cur_mode)
                init_zone_ok = self.is_accessible(cur_zone, cur_mode)
                obs_ok = 1.0 if (init_depot_ok and init_zone_ok) else 0.0

                sel_ok = self.zone_road_ok_ema if cur_mode == "Road" else self.zone_air_ok_ema
                sel_blk = self.zone_road_blocked_ema if cur_mode == "Road" else self.zone_air_blocked_ema
                sel_ok[cur_zone] = (1.0 - EMA_ALPHA) * sel_ok[cur_zone] + EMA_ALPHA * obs_ok
                sel_blk[cur_zone] = (1.0 - BLOCK_ALPHA) * sel_blk[cur_zone] + BLOCK_ALPHA * (1.0 - obs_ok)

                # 2) if initial route blocked, try fallback(s)
                if not (init_depot_ok and init_zone_ok) and allow_redirect:
                    # a) same zone, other mode
                    other = "Air" if cur_mode == "Road" else "Road"
                    other_depot_ok = self.is_accessible(self.depots_idx, other)
                    other_zone_ok = self.is_accessible(cur_zone, other)
                    other_ok_bool = other_depot_ok and other_zone_ok

                    if other_ok_bool and (other == "Road" or self.air_sorties_used < self.air_sorties_cap):
                        # ----- penalty/tax for switching mode -----
                        delay_switch += mode_switch_tax

                        other_att = self.zone_road_attempt_ema if other == "Road" else self.zone_air_attempt_ema
                        other_ok_ema = self.zone_road_ok_ema if other == "Road" else self.zone_air_ok_ema
                        other_blk_ema = self.zone_road_blocked_ema if other == "Road" else self.zone_air_blocked_ema
                        other_att[cur_zone] = (1.0 - ATTEMPT_ALPHA) * other_att[cur_zone] + ATTEMPT_ALPHA
                        other_ok_ema[cur_zone] = (1.0 - EMA_ALPHA) * other_ok_ema[cur_zone] + EMA_ALPHA * 1.0
                        other_blk_ema[cur_zone] = (1.0 - BLOCK_ALPHA) * other_blk_ema[cur_zone] + BLOCK_ALPHA * 0.0

                        cur_mode = other
                    else:
                        # b) pick best reachable backup zone in the original mode
                        bzone = self._pick_backup_zone(res_id, cur_mode)
                        if bzone is not None:
                            # ----- penalty/tax for redirecting -----
                            # units tax (you already have) + OPTIONAL time tax for scramble
                            loss_units = int(round(redirect_tax_units * ship))  # you already have this param
                            ship = max(ship - loss_units, 0)
                            self.depot_stock[res_id] += loss_units
                            delay_redirect += float(getattr(self, "redirect_time_tax",
                                                            0.0))  # OPTIONAL: add this param in __init__, e.g., 0.03

                            cur_zone = int(bzone)
                            sel_att = self.zone_road_attempt_ema if cur_mode == "Road" else self.zone_air_attempt_ema
                            sel_att[cur_zone] = (1.0 - ATTEMPT_ALPHA) * sel_att[cur_zone] + ATTEMPT_ALPHA
                            fail_counts["redirected"] += 1
                            _note(f"[REDIRECT] res={res_id} mode={cur_mode} -> zone {cur_zone} (lost {loss_units})")

                # 3) final endpoint check for the (cur_zone, cur_mode)
                depot_ok = self.is_accessible(self.depots_idx, cur_mode)
                zone_ok = self.is_accessible(cur_zone, cur_mode)
                if not (depot_ok and zone_ok):
                    # fully fail this trip
                    self.depot_stock[res_id] += ship
                    fail_counts["endpoint_blocked"] += 1
                    _note(f"[FAIL] depot->{cur_zone} {cur_mode} res={res_id} ship={ship}: endpoint_blocked")
                    total_failed += ship

                    # NEW: final blocked mark for the final mode
                    if cur_mode == "Road":
                        self.zone_road_blocked_ema[cur_zone] = (1.0 - BLOCK_ALPHA) * self.zone_road_blocked_ema[
                            cur_zone] + BLOCK_ALPHA * 1.0
                    else:
                        self.zone_air_blocked_ema[cur_zone] = (1.0 - BLOCK_ALPHA) * self.zone_air_blocked_ema[
                            cur_zone] + BLOCK_ALPHA * 1.0
                    continue

                # 4) distance/speed & air sortie cap for the confirmed (cur_zone, cur_mode)
                if cur_mode == "Road":
                    dist_km = self.road_distance_dynamic.get(cur_zone)
                    if dist_km is None and cur_zone == int(self.depots_idx):
                        dist_km = 0.0
                    if dist_km is None:
                        self.zone_road_blocked_ema[cur_zone] = (1.0 - BLOCK_ALPHA) * self.zone_road_blocked_ema[
                            cur_zone] + BLOCK_ALPHA * 1.0
                        self.depot_stock[res_id] += ship
                        fail_counts["no_road_path"] += 1
                        _note(f"[FAIL] depot->{cur_zone} Road ship={ship}: no_road_path")
                        total_failed += ship
                        continue
                    speed_kmph = 25.0
                    if self.districts_condition[cur_zone] == 'HeavyRain':
                        speed_kmph *= 0.6
                else:  # Air
                    dist_km = self.air_distance_cache.get(cur_zone, None)
                    if dist_km is None and cur_zone == int(self.depots_idx):
                        dist_km = 0.0
                    if dist_km is None:
                        self.zone_air_blocked_ema[cur_zone] = (1.0 - BLOCK_ALPHA) * self.zone_air_blocked_ema[
                            cur_zone] + BLOCK_ALPHA * 1.0
                        self.depot_stock[res_id] += ship
                        fail_counts["no_air_path"] += 1
                        _note(f"[FAIL] depot->{cur_zone} Air ship={ship}: no_air_path")
                        total_failed += ship
                        continue
                    if self.air_sorties_used >= self.air_sorties_cap:
                        air_cap_hits_this_step += 1
                        self.depot_stock[res_id] += ship
                        fail_counts["air_sorties_cap"] += 1
                        _note(f"[FAIL] depot->{cur_zone} Air ship={ship}: sorties_cap")
                        total_failed += 0.1 * ship
                        ## time_delay += 0.02 optional
                        continue
                    self.air_sorties_used += 1
                    speed_kmph = 400.0

                if not np.isfinite(dist_km):
                    if cur_mode == "Road":
                        self.zone_road_blocked_ema[cur_zone] = (1.0 - BLOCK_ALPHA) * self.zone_road_blocked_ema[
                            cur_zone] + BLOCK_ALPHA * 1.0
                    else:
                        self.zone_air_blocked_ema[cur_zone] = (1.0 - BLOCK_ALPHA) * self.zone_air_blocked_ema[
                            cur_zone] + BLOCK_ALPHA * 1.0

                    self.depot_stock[res_id] += ship
                    fail_counts["bad_distance"] += 1
                    _note(f"[FAIL] depot->{cur_zone} {cur_mode} ship={ship}: bad_distance")
                    total_failed += ship
                    continue

                # >>> SUCCESS REINFORCEMENT (after path & cap checks; true success) <<<
                sel_ok = self.zone_road_ok_ema if cur_mode == "Road" else self.zone_air_ok_ema
                sel_blk = self.zone_road_blocked_ema if cur_mode == "Road" else self.zone_air_blocked_ema
                sel_ok[cur_zone] = (1.0 - EMA_ALPHA) * sel_ok[cur_zone] + EMA_ALPHA * 1.0
                sel_blk[cur_zone] = (1.0 - BLOCK_ALPHA) * sel_blk[cur_zone] + BLOCK_ALPHA * 0.0

                # travel time, penalties, spoilage (use final cur_zone/cur_mode)
                delivery_time_hrs = float(dist_km) / max(speed_kmph, 1e-6)
                if (self.severity[cur_zone] == 3) and (cur_mode == "Road") and (delivery_time_hrs > 5.0):
                    # time_delay_pen += (delivery_time_hrs - 5.0) * 0.5
                    over = max(0.0, delivery_time_hrs - 5.0)
                    delay_road += 0.06 * np.tanh(over / 3.0)

                delivered = int(ship)
                if res_id == 1 and cur_mode == "Road" and delivery_time_hrs > 6.0:
                    spoil = int(0.15 * delivered)
                    delivered = max(delivered - spoil, 0)
                    if delivered <= 0:
                        fail_counts["spoil_all"] += 1
                        _note(f"[FAIL] depot->{cur_zone} Road res=1 ship={ship}: spoiled_all")
                        total_failed += ship
                        continue

                # ---- RAEB intrinsic signal (per successful trip) ----
                if delivered > 0 and use_raeb_bonus:
                    ok_ema = self.zone_road_ok_ema[cur_zone] if cur_mode == "Road" else self.zone_air_ok_ema[cur_zone]
                    uncertainty = float(1.0 - np.clip(ok_ema, 0.0, 1.0))
                    unmet_zone = float(self.demand[cur_zone].sum())
                    help_frac = float(delivered) / (delivered + unmet_zone + 1e-6)
                    raeb_signal += uncertainty * help_frac * float(self.need_w[cur_zone])

                # apply
                trips_used += 1
                if cur_mode == "Road":
                    road_trips_used += 1
                else:
                    air_trips_used += 1
                self.demand[cur_zone, res_id] -= delivered
                delivered_per_zone[cur_zone] += delivered
                dispatch_count[res_id] += delivered

                # ------------------ COST (with curriculum air multiplier) ------------------
                air_mult = getattr(self, "air_cost_factor", 1.3)  # default if not set
                cost = float(dist_km) * (air_mult if cur_mode == "Air" else 1.0) * delivered
                transport_cost += cost

                air_time_bonus = 0.0
                if delivered > 0 and cur_mode == "Air":
                    road_km = self.road_distance_dynamic.get(cur_zone, None)
                    if road_km is None:
                        road_t = float('inf')
                    else:
                        spd = 25.0
                        if self.districts_condition[cur_zone] == 'HeavyRain':
                            spd *= 0.6
                        road_t = float(road_km) / max(spd, 1e-6)

                    time_saved = max(0.0, road_t - delivery_time_hrs)
                    urgent = 1.0 if int(self.severity[cur_zone]) == 3 else 0.0
                    need = float(self.need_w[cur_zone])
                    air_time_bonus = 0.02 * urgent * need * np.tanh(time_saved / 3.0)

                # accumulate shaping for this step
                air_time_shaping_total += float(air_time_bonus)

        if not hasattr(self, "cumulative_lives_helped"):
            self.cumulative_lives_helped = np.zeros(self.num_zones, dtype=np.float64)

        unmet_after = np.maximum(self.demand, 0.0).sum(axis=1).astype(np.float64)
        # local per-zone progress signal this step
        helped = delivered_per_zone / (delivered_per_zone + unmet_after + 1e-6)
        # light need weighting
        helped_w = helped * self.need_w.astype(np.float64)
        # slow EMA
        self.cumulative_lives_helped = 0.92 * self.cumulative_lives_helped + 0.08 * helped_w

        delay_road = float(np.clip(delay_road, 0.0, 0.8))
        delay_switch = float(np.clip(delay_switch, 0.0, 0.3))
        delay_redirect = float(np.clip(delay_redirect, 0.0, 0.3))

        time_delay_pen = delay_road + delay_switch + delay_redirect

        # === Reward calculation ===
        no_ops = (requested_deliveries == 0) or (trips_used == 0)
        Z = self.num_zones
        eps = 1e-6

        if not hasattr(self, "_target_help_ema") or not np.isfinite(self._target_help_ema):
            self._target_help_ema = 10.0

        # --- Importance weights ---
        sev_w = (self.severity.astype(np.float64) - 1.0) * 0.5 + 1.0
        haz_w = 0.5 + 0.5 * np.clip(self.hazard_exposure.astype(np.float64), 0.0, 1.0)
        imp_w = sev_w * haz_w * self.need_w.astype(np.float64)
        imp_w = np.where(np.isfinite(imp_w), imp_w, 1.0)  # safe default

        # --- Weighted help ---
        weighted_delivered = float((imp_w * delivered_per_zone).sum())
        self._target_help_ema = 0.95 * self._target_help_ema + 0.05 * max(weighted_delivered, 1.0)

        if self._target_help_ema > 0:
            frac_reduction = weighted_delivered / self._target_help_ema
        else:
            frac_reduction = 0.0
        frac_reduction = float(np.tanh(frac_reduction))

        # --- Coverage ---
        zones_served_idx = np.nonzero(delivered_per_zone > 0)[0]
        zones_covered = int(zones_served_idx.size)
        # coverage_term = zones_covered / max(1, Z)
        # if not hasattr(self, "_prev_unmet_by_zone"):
        #     self._prev_unmet_by_zone = np.maximum(self.demand, 0.0).sum(axis=1).astype(np.float64)
        #
        need_prev = np.maximum(self._prev_unmet_by_zone, 0.0).astype(np.float64)

        coverage_term = self._coverage_term_practical(delivered_per_zone, need_prev)

        #  --- Cost per unit (step-level), clipped to avoid spikes ---
        delivered_total = float(delivered_per_zone.sum())
        transport_cost = max(0.0, float(transport_cost))
        if delivered_total > 0:
            cost_per_unit = transport_cost / delivered_total
        else:
            cost_per_unit = 0.0
        if not np.isfinite(cost_per_unit):
            cost_per_unit = 0.0

        if not hasattr(self, "_cpu_scale_fixed") or not np.isfinite(self._cpu_scale_fixed):
            vals = [d for d in self.road_distance_dynamic.values() if d is not None]
            self._cpu_scale_fixed = float(np.mean(vals)) if vals else 50.0
        # hard floor to prevent division blow-ups
        if self._cpu_scale_fixed < 1.0:
            self._cpu_scale_fixed = 50.0

        cost_term = cost_per_unit / (self._cpu_scale_fixed + 1e-6)
        cost_term = float(np.log1p(10.0 * np.clip(cost_term, 0.0, 10.0)) / np.log1p(10.0))

        ## --- CPU penalty normalization (robust) -----
        if not hasattr(self, "_cpu_hist"):
            self._cpu_hist = deque(maxlen=256)
            self._cpu_median = 1.0

        if np.isfinite(cost_term):
            self._cpu_hist.append(float(cost_term))
            if len(self._cpu_hist) >= 16:
                self._cpu_median = float(np.median(self._cpu_hist))

        den = max(1e-6, self._cpu_median)
        cost_term = float(np.clip(cost_term / den, 0.0, 1.2))

        # --- Failures & blocked ---
        denom = delivered_total + total_failed
        failed_units_term = total_failed / denom if denom > 0 else 0.0

        blocked_events = (
                int(fail_counts.get("endpoint_blocked", 0)) +
                int(fail_counts.get("no_road_path", 0)) +
                int(fail_counts.get("no_air_path", 0)) +
                int(fail_counts.get("air_sorties_cap", 0))
        )
        blocked_term = blocked_events / max(1, trips_used)

        # --- No-ops ---
        def _reachable(z):
            return (self.is_accessible(self.depots_idx, "Road") and self.is_accessible(z, "Road")) or \
                (self.is_accessible(self.depots_idx, "Air") and self.is_accessible(z, "Air"))

        reachable_idx = [z for z in range(Z) if _reachable(z)]
        reachable_unmet = float(np.maximum(self.demand, 0.0)[reachable_idx].sum()) if reachable_idx else 0.0
        noops_term = 1.0 if (no_ops and reachable_unmet > 1e-3) else 0.0

        # --- service cadence updates (after all deliveries, before reward) ---
        served_mask = (delivered_per_zone > 0)
        self.time_since_served = np.where(served_mask, 0, self.time_since_served + 1)
        # EMA toward 1 if served this step; decay otherwise
        self.served_ema = 0.90 * self.served_ema + 0.10 * served_mask.astype(np.float32)

        # ---- Equity (safe) ----
        helped_pc = self.cumulative_lives_helped / (self.population + 1e-6)
        m_help = float(np.mean(helped_pc))
        if not np.isfinite(m_help) or m_help < 1e-9:
            equity_now = 0.0  # define equity as 0 when nothing helped yet
        else:
            gini = self._gini(helped_pc)
            if not np.isfinite(gini):
                gini = 1.0
            equity_now = float(np.clip(1.0 - gini, 0.0, 1.0))

        # --- Equity baselining (advantage-style) ---
        if not hasattr(self, "_equity_ema"):
            self._equity_ema = equity_now
        equity_adv = equity_now - self._equity_ema
        self._equity_ema = 0.98 * self._equity_ema + 0.02 * equity_now

        # clamp to avoid spikes; keep it symmetric
        equity_adv = max(0.0, equity_now - self._equity_ema)

        # weight for equity (you can start small and ramp later)
        w_deq = float(getattr(self, "w_deq", 0.25))

        # --- Reward assembly (explicit safe defaults) ---
        reward_help = 0.75 * frac_reduction
        reward_cov = 0.60 * coverage_term
        reward_deq = w_deq * equity_adv if np.isfinite(equity_adv) else 0.0
        pen_cost = 0.08 * cost_term  # initial 0.08
        pen_failU = 0.20 * failed_units_term
        pen_block = 0.06 * blocked_term
        pen_noops = 0.18 * noops_term

        # ---- Equity (safe) ---- | Underserved bonus (very small, local)
        q25 = np.quantile(helped_pc, 0.25) if np.isfinite(helped_pc).all() else 0.0
        underserved = np.maximum(q25 - helped_pc, 0.0)
        bonus = float((underserved * served_mask.astype(np.float32)).sum() / max(1, served_mask.sum()))
        reward_deq += 0.02 * bonus

        # curriculum scalers (defaults = 1.0)
        pen_noops *= float(getattr(self, "pen_noops_scale", 1.0))
        pen_block *= float(getattr(self, "pen_block_scale", 1.0))
        pen_failU *= float(getattr(self, "pen_fail_scale", 1.0))

        # --- NEW: softly discount positives by open-belief of targeted zones -----------
        # As a coarse global fallback, discount by mean predicted-open prob this step.
        if hasattr(self, "zone_open_belief_step_mean"):
            g = float(np.clip(self.zone_open_belief_step_mean, 0.4, 1.0))
            gate = 0.85 + 0.15 * (g - 0.4) / (1.0 - 0.4)
            # reward_help *= gate
            reward_cov *= gate

        # --- Cap fairness so it never dominates base positives ---
        pos = reward_help + reward_cov + max(0.0, reward_deq)
        max_equity = 0.30 * max(1e-6, pos)  # equity ≤ 30% of other positives
        if reward_deq > max_equity:
            reward_deq = max_equity

        # --- NEW: "blocked gamble tax" that increases when we keep trying into closures
        if not hasattr(self, "_block_attempt_ema"):
            self._block_attempt_ema = 0.0
        closed_attempts = int(fail_counts.get("no_road_path", 0)) \
                          + int(fail_counts.get("no_air_path", 0)) \
                          + int(fail_counts.get("endpoint_blocked", 0))
        self._block_attempt_ema = 0.9 * self._block_attempt_ema + 0.1 * closed_attempts
        pen_block += float(getattr(self, "repeat_block_beta", 0.04)) * min(3.0, self._block_attempt_ema)
        # ------------------------------------------------------------------------------

        reward_raeb = raeb_beta * float(raeb_signal) if use_raeb_bonus else 0.0
        reward = (reward_raeb + reward_help + reward_cov + reward_deq + air_time_shaping_total - (
                    pen_cost + pen_failU + pen_block + pen_noops + time_delay_pen))
        reward = float(reward if np.isfinite(reward) else 0.0)

        # --- Weighted backlog metrics ---
        w_del = float((imp_w * delivered_per_zone).sum()) if np.isfinite(delivered_per_zone).all() else 0.0
        w_back = float((imp_w * prev_unmet_snapshot).sum()) if np.isfinite(prev_unmet_snapshot).all() else 0.0

        # --- Update unmet snapshot for next step ---
        new_unmet_by_zone = np.maximum(self.demand, 0.0).sum(axis=1).astype(np.float64)
        self._prev_unmet_by_zone = new_unmet_by_zone.copy()

        # -------- Logging --------
        # PUT THIS BLOCK FIRST
        if not np.isfinite(reward):
            print("[NaN GUARD]", dict(
                delivered_total=float(delivered_per_zone.sum()),
                transport_cost=float(transport_cost),
                cost_term=float(cost_term),
                failed_units_term=float(failed_units_term),
                blocked_term=float(blocked_term),
                noops_term=float(noops_term),
                equity_now=float(equity_now),
                frac_reduction=float(frac_reduction),
                raeb=float(reward_raeb),
                time_delay=float(time_delay_pen),
                any_nan_in_demand=np.isnan(self.demand).any(),
            ))

        # -------- Logging --------
        self.reward_log.append({
            "timestep": self.timestep,
            "reward": reward,

            "delivered_total": delivered_total,
            "zones_covered": zones_covered,
            "transport_cost": transport_cost,
            "failed_units": total_failed,
            "blocked_events": blocked_events,
            "trips_used": trips_used,
            "requested_deliveries": requested_deliveries,
            "requested_units": requested_units,
            "fail_reasons": fail_notes,
            "fail_reasons_counts": dict(fail_counts),
            "delivered_per_zone": delivered_per_zone.tolist(),

            # reward terms
            "R_help": reward_help,
            "R_cov": reward_cov,
            "R_deq": reward_deq,
            "P_cost": pen_cost,
            "time_delay_pen": time_delay_pen,
            "cost_term": cost_term,
            "failed_units_term": failed_units_term,
            "blocked_term": blocked_term,
            "P_failU": pen_failU,
            "P_block": pen_block,
            "P_noops": pen_noops,
            "frac_reduction": frac_reduction,
            "cost_per_unit_fixedscale": cost_term,
            "noops_term": noops_term,
            "weighted_delivered": w_del,
            "weighted_backlog": w_back,
            "R_raeb": reward_raeb,
            "air_time_bonus_total": float(air_time_shaping_total),
            "air_cap_hits": int(air_cap_hits_this_step),

            # equity diagnostics
            "equity_now": equity_now,
            "equity_adv": equity_adv,
        })

        self.timestep += 1

        if self.timestep % 10 == 0:
            self.demand = np.nan_to_num(self.demand, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64, copy=False)
            for z in range(self.num_zones):
                unmet = float(self.demand[z].sum())
                need_base = 30.0 + 70.0 * float(self.need_w[z])
                unmet_norm = unmet / (1e-6 + max(need_base, self.expected_demand_ma[z]))
                helped_norm = self.cumulative_lives_helped[z] / (1e-6 + 100.0 * float(self.need_w[z]))
                can_change = (self.timestep - self._last_sev_update[z]) >= self.severity_cooldown
                if can_change and helped_norm < 0.30 and unmet_norm > 1.10:
                    self.severity[z] = min(3, int(self.severity[z]) + 1);
                    self._last_sev_update[z] = self.timestep
                elif can_change and helped_norm > 0.85 and unmet_norm < 0.20:
                    self.severity[z] = max(1, int(self.severity[z]) - 1);
                    self._last_sev_update[z] = self.timestep
                raw_score = 0.6 * float(self.severity[z]) + 0.4 * (1.0 + 3.0 * unmet_norm)
                self.priority_ema[z] = 0.7 * self.priority_ema[z] + 0.3 * raw_score
                self.priority[z] = int(np.clip(np.round(self.priority_ema[z]), 1, 3))

        # stable demand growth (pop-capped)
        R = int(self.num_resources)
        if R == 3:
            PER_CAP_CEIL = np.array([0.18, 0.10, 0.12], dtype=np.float64)
        else:
            # generic ceiling for arbitrary R (same value for all resources)
            PER_CAP_CEIL = np.full(R, 0.18, dtype=np.float64)  # pick your default

        GLOBAL_MAX_DEMAND = 1e9
        WINDOW_STEPS = 30.0

        for z in range(self.num_zones):
            # ensure shape (R,)
            zone_caps = (self.population[z] * PER_CAP_CEIL) * WINDOW_STEPS
            zone_caps = np.clip(zone_caps, 50.0, GLOBAL_MAX_DEMAND)

            base_g = 0.05 if self.severity[z] == 3 else (0.03 if self.severity[z] == 2 else 0.01)
            neglect_days = max(0, float(self.time_since_served[z]) - 1.0)
            neglect = min(0.02 * (neglect_days ** 0.8), 0.20)
            hazard = float(np.clip(self.hazard_exposure[z], 0.0, 1.0))
            hazard_mult = 1.0 + 0.5 * hazard
            g = np.clip(base_g * (1.0 + neglect) * hazard_mult, 0.0, 0.15)

            for r in range(self.num_resources):
                cur = float(max(0.0, self.demand[z, r]))
                cap = float(zone_caps[r])  # now guaranteed to exist
                headroom = max(cap - cur, 0.0)
                incr = g * headroom
                new_val = float(np.clip(cur + incr, 0.0, min(cap, GLOBAL_MAX_DEMAND)))
                self.demand[z, r] = new_val

        self.demand = np.nan_to_num(self.demand, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64, copy=False)

        for z in range(self.num_zones):
            self.expected_demand_ma[z] = 0.8 * self.expected_demand_ma[z] + 0.2 * float(self.demand[z].sum())

        self.total_expected_demand.append(self.demand.sum())
        for sev in [1, 2, 3]:
            self.expected_demand_by_severity[sev].append(self.demand[self.severity == sev].sum())

        # midpoint restock
        if self.timestep == self.restock_trigger and getattr(self, "allow_mid_restock", True):
            self.apply_midpoint_restock()
            if getattr(self, "debug_fail", False):
                print(f"[Restock Event] t={self.timestep}")

        self.update_max_dispatch()

        # aftershock
        if self.timestep == self.aftershock_trigger and getattr(self, "allow_aftershock", True):
            if not self._det:
                surge = self.np_random.choice(self.num_zones, size=2, replace=False)
            else:
                z_idx = np.argsort(-np.asarray(self.hazard_exposure, dtype=float))
                surge = z_idx[:2]
            for z in surge:
                self.severity[z] = min(3, int(self.severity[z] + 1))
                dz = np.nan_to_num(self.demand[z], nan=0.0, posinf=0.0, neginf=0.0)
                mult = (1.3 if self._det else self.np_random.uniform(1.2, 1.4))
                inc = dz * (mult - 1.0)
                self.demand[z] += (inc * 0.5)
                if not hasattr(self, 'aftershock_carryover'):
                    self.aftershock_carryover = {}
                self.aftershock_carryover[z] = (inc * 0.5)
            if getattr(self, "debug_fail", False):
                print(f"[Aftershock] surge zones {surge}")

        done = self.timestep >= self.max_timesteps

        # accessibility for t+1 and filled info/fail_reasons_counts
        if hasattr(self, "last_zone_belief_any"):
            self.zone_open_belief_step_mean = float(np.mean(self.last_zone_belief_any))
        else:
            self.zone_open_belief_step_mean = 1.0

        # before return
        if getattr(self, "include_expected_open", True):
            self._update_expected_open_cache(W=6)
            # keep these two lines if you rely on them for reward gating / logging
            self.last_zone_belief_any = 0.5 * (self.exp_open_road + self.exp_open_air)
            self.zone_open_belief_step_mean = float(np.mean(self.last_zone_belief_any))

        return self.get_state(), float(reward), done, False, self.reward_log[-1]

    # ---- coverage term calc ---------------
    def _coverage_term_practical(self, delivered_per_zone, need_prev):
        # macro capacity (same as above)
        if not hasattr(self, "_plan_per_step"):
            self._plan_per_step = 0.25 * self._target_help_ema
        else:
            self._plan_per_step = 0.95 * self._plan_per_step + 0.05 * (0.25 * self._target_help_ema)
        macro_cap = float(np.clip(delivered_per_zone.sum() / (self._plan_per_step + 1e-6), 0.0, 1.0))

        # depot-side availability (treat air closed if sorties exhausted)
        depot_road_ok = bool(self.is_accessible(self.depots_idx, "Road"))
        depot_air_ok = bool(self.is_accessible(self.depots_idx, "Air"))
        if getattr(self, "air_sorties_left", None) is not None and self.air_sorties_left <= 0:
            depot_air_ok = False

        # zones reachable this step
        reachable = np.array([
            (depot_road_ok and self.is_accessible(z, "Road")) or
            (depot_air_ok and self.is_accessible(z, "Air"))
            for z in range(self.num_zones)
        ], dtype=bool) & (need_prev > 0)

        served = (delivered_per_zone > 0) & reachable
        reach = served.sum() / max(1, reachable.sum())

        return float(0.5 * reach + 0.5 * macro_cap)

    # --- Fairness helper: Gini of per-capita helped ---
    def _gini(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float).flatten()
        if x.size == 0 or np.allclose(x, 0): return 0.0
        x = np.sort(x);
        n = x.size;
        cum = np.cumsum(x)
        return (n + 1 - 2 * np.sum(cum) / cum[-1]) / n

    def select_zones(self, candidate_zones, k):
        """
        Pick up to k zones from candidate_zones.
        Scoring = need-only (severity, need_w, unmet ratio, hazard).
        Weather scales HOW MANY we pick (feasibility), not the scores.
        """
        cand = np.array(candidate_zones, dtype=int)
        if cand.size == 0 or k <= 0:
            return []

        # 1) need-only score
        unmet = self.demand.sum(axis=1).astype(float)
        sev = (self.severity.astype(float) / 3.0)
        # strictly positive to avoid log(0)
        scores_all = np.clip(
            0.35 * sev
            + 0.40 * self.need_w
            + 0.20 * (unmet / (1e-6 + 100.0 + 200.0 * self.need_w))
            + 0.05 * self.hazard_exposure,
            1e-8, None
        )
        scores = scores_all[cand]

        # 2) feasibility: candidate-only weather
        wf_all = np.array([
            1.0 if c == 'Normal' else (0.8 if c == 'HeavyRain' else (0.7 if c == 'Landslide' else 0.5))
            for c in self.districts_condition
        ], dtype=float)
        avg_weather_cand = float(np.mean(wf_all[cand])) if cand.size else 1.0

        base_pick = min(int(k), int(cand.size))
        feasible_k = int(round(base_pick * avg_weather_cand))
        feasible_k = max(1, min(feasible_k, base_pick))  # clamp to [1, base_pick]

        # 3) choose
        if self._det:
            # deterministic: take top feasible_k by score (stable sort for tie‑breaks)
            order = np.argsort(-scores, kind="mergesort")[:feasible_k]
            return cand[order].tolist()
        else:
            # stochastic: ε-greedy softmax over candidate scores
            ztemp = max(1e-6, float(getattr(self, "zone_temp", 0.8)))
            logits = np.log(scores)
            probs = np.exp(logits / ztemp)
            probs /= probs.sum()  # scores>0 ensures sum>0
            eps = float(getattr(self, "zone_eps", 0.15))
            if self.np_random.random() < eps:
                idx = self.np_random.choice(cand.size, size=feasible_k, replace=False)
            else:
                idx = self.np_random.choice(cand.size, size=feasible_k, replace=False, p=probs)
            return cand[idx].tolist()

    def _pick_backup_zone(self, res_id, mode):
        best = None
        for z in range(self.num_zones):
            if z == self.depots_idx:
                continue
            if float(self.demand[z, res_id]) <= 0.0:
                continue
            if not self.is_accessible(z, mode):
                continue
            # distance by mode
            if mode == "Road":
                d = self.road_distance_dynamic.get(int(z))
            else:
                d = self.air_distance_cache.get(int(z), None)
            if d is None:
                continue
            unmet = float(self.demand[z].sum())
            score = float(self.priority_ema[z]) * unmet / (d + 1e-6)
            if (best is None) or (score > best[0]):
                best = (score, z, d)
        return None if best is None else best[1]

    def update_dynamic_road_cache(self, blocked_zones):
        base = dict(self.road_distance_cache)
        dyn = {}

        for z in range(self.num_zones):
            if z == self.depots_idx:
                dyn[z] = None if z in blocked_zones else 0.0
                continue
            if self.depots_idx in blocked_zones:
                dyn[z] = None
                continue

            valid_path = None
            min_dist = None
            for path in self.alt_paths_cache.get(z, []):
                intermediate_zones = {self.node_to_zone.get(n) for n in path if self.node_to_zone.get(n) is not None}
                if intermediate_zones.isdisjoint(blocked_zones):
                    dist = sum(self.G_simple[u][v]['length'] for u, v in zip(path[:-1], path[1:]))
                    if min_dist is None or dist < min_dist:
                        min_dist = dist
                        valid_path = path
            dyn[z] = min_dist / 1000.0 if valid_path else None

        for z in range(self.num_zones):
            self.road_distance_dynamic[z] = dyn.get(z, base.get(z, None))

    def render(self, metric: str = 'helped_cum'):
        """
        Renders current district zones with reward-related color overlay using Folium.
        Shows lives helped and adds icons for blocked roads/air per zone.
        """
        # Get reward values for current timestep
        # ---- choose per-zone values ----
        if metric == "delivered_step":
            zone_vals = np.asarray(self.reward_log[-1]["delivered_per_zone"], dtype=float)
            caption = "Delivered (this step, units)"
        elif metric == "unmet":
            zone_vals = np.asarray(self.demand, dtype=float).sum(axis=1)
            caption = "Unmet demand (units)"
        elif metric == "priority":
            zone_vals = np.asarray(self.priority, dtype=float)
            caption = "Zone priority"
        elif metric == "severity":
            zone_vals = np.asarray(self.severity, dtype=float)
            caption = "Zone severity"
        else:  # "helped_cum"
            zone_vals = np.asarray(self.cumulative_lives_helped, dtype=float)
            caption = "Cumulative lives helped (EMA)"

        # guard against all-zeros (keep scale meaningful)
        vmin = float(np.nanmin(zone_vals)) if np.any(np.isfinite(zone_vals)) else 0.0
        vmax = float(np.nanmax(zone_vals)) if np.any(np.isfinite(zone_vals)) else 1.0
        if vmax <= vmin + 1e-9:
            vmax = vmin + 1.0

        colormap = linear.YlOrRd_09.scale(vmin, vmax)
        colormap.caption = caption

        # Center map
        lats = [lat for _, lat in self.zones.values()]
        lons = [lon for lon, _ in self.zones.values()]
        map_center = (sum(lats) / len(lats), sum(lons) / len(lons))

        m = folium.Map(location=map_center, zoom_start=9, width='50%', height='500px')

        # Add district polygons
        for i, row in self.districts_gdf.iterrows():
            # assume zones are aligned by row order; if not, map i -> zone id as needed
            zidx = int(row.get("zone_id", i))
            val = float(zone_vals[zidx]) if 0 <= zidx < len(zone_vals) else 0.0
            color = colormap(val)

            # capture 'color' per-feature in default arg to avoid late binding
            folium.GeoJson(
                row.geometry,
                style_function=lambda feature, color=color: {
                    "fillColor": color,
                    "color": "black",
                    "weight": 1.5,
                    "fillOpacity": 0.7,
                },
                tooltip=f"{row.get('HRRP_DNAME', f'Zone {zidx}')} : {val:.2f}"
            ).add_to(m)

        # --- OSM Road Network (edges) ---
        for _, road in self.edges_gdf.iterrows():
            folium.GeoJson(
                road.geometry,
                style_function=lambda x: {
                    'color': 'blue',
                    'weight': 1.5,
                    'opacity': 0.7
                }
            ).add_to(m)

        # Add depot markers
        for depot_id in [self.depots_idx]:
            lon, lat = self.zones[depot_id]
            folium.Marker(
                location=[lat, lon],
                icon=folium.Icon(color='green'),
                tooltip=f"Depot {depot_id}"
            ).add_to(m)

        # Add blocked road/air icons
        for z in range(self.num_zones):
            lon, lat = self.zones[z]
            condition = self.districts_condition[z]
            is_road_blocked = condition in ['Landslide', 'Both']
            is_air_blocked = condition in ['HeavyRain', 'Both']

            if is_road_blocked:
                folium.Marker(
                    location=[lat, lon],
                    icon=folium.Icon(color='gray', icon='remove', prefix='glyphicon'),
                    tooltip=f"Zone {z} Road Blocked"
                ).add_to(m)

            if is_air_blocked:
                folium.Marker(
                    location=[lat + 0.05, lon],  # slight offset so icons don't overlap
                    icon=folium.Icon(color='red', icon='plane', prefix='fa'),
                    tooltip=f"Zone {z} Air Blocked"
                ).add_to(m)

        # Add legend
        colormap.add_to(m)

        # Display in notebook or fallback save
        try:
            display(m)
        except Exception:
            pass

        m.save(f"/Users/binit/PycharmProjects/ResearchProject/model/map_html/map_timestep_{self.timestep}.html")
        print(f"Map saved to map_timestep_{self.timestep}.html")

    def _choice(self, arr, p=None):
        """Pick one element from arr. In deterministic mode: argmax(p) or first element."""
        if not self._det:
            return arr[self.np_random.choice(len(arr), p=p)]
        if p is not None:
            return arr[int(np.argmax(p))]
        return arr[0]

    def _shuffle_inplace(self, x):
        """Only shuffle in stochastic mode."""
        if not self._det:
            self.np_random.shuffle(x)

    def _bernoulli(self, prob, *, z=None, t=None, salt=0):
        """
        Bernoulli(prob). In deterministic mode, convert prob into a deterministic
        threshold using a hashed pseudo‑random u ∈ [0,1) based on (z,t,salt).
        """
        if not self._det:
            return (self.np_random.random() < prob)
        # deterministic u in [0,1)
        key = (int(z) if z is not None else 0, int(t) if t is not None else 0, int(salt))
        u = (hash(key) % 10_000) / 10_000.0
        return u < float(prob)

    def _cooldown_from_range(self, lo, hi, mult=1.0):
        """Cooldown sampler. Deterministic => mid‑point; Stochastic => uniform int."""
        lo = max(1, int(round(lo * mult)))
        hi = max(lo, int(round(hi * mult)))
        if not self._det:
            return int(self.np_random.integers(lo, hi + 1))
        return int((lo + hi) // 2)

    def _update_expected_open_cache(self, W=6):
        """
        Compute & cache expected openness for Road/Air over the next W steps, per zone.
        Produces:
          self.exp_open_road: (Z,) float32 in [0,1]
          self.exp_open_air : (Z,) float32 in [0,1]
        If include_expected_open is False, clears both to None.
        """
        if not getattr(self, "include_expected_open", False):
            self.exp_open_road = None
            self.exp_open_air = None
            return

        Z = int(self.num_zones)
        # --- matrices in the fixed order
        order = ["Normal", "HeavyRain", "Landslide", "Both"]
        T_def = np.stack([np.asarray(self.condition_matrix_per_zone[s], dtype=float) for s in order], axis=0)
        T_hil = np.stack([np.asarray(self.hilly_condition_matrix[s], dtype=float) for s in order], axis=0)

        # mode-open vectors; Air in HeavyRain depends on terrain (prob grounded)
        road_open_vec = np.array([1.0, 1.0, 0.0, 0.0], dtype=float)
        p_air_def = float(getattr(self, "p_air_in_heavyrain_default", 0.20))
        p_air_hil = float(getattr(self, "p_air_in_heavyrain_hilly", 0.30))

        # lazy-init belief: near-stationary prior from uniform via a few power steps
        if getattr(self, "_cond_belief", None) is None or self._cond_belief.shape != (Z, 4):
            self._cond_belief = np.zeros((Z, 4), dtype=np.float64)
            for z in range(Z):
                Tz = (T_hil if (hasattr(self, "hilly_zones") and z in self.hilly_zones) else T_def)
                s = np.full(4, 0.25, dtype=np.float64)  # uniform
                for _ in range(6):  # short burn-in toward stationary
                    s = s @ Tz
                self._cond_belief[z] = s / (s.sum() + 1e-12)

        # EMAs are “observations” from history; default to 0.5 if missing
        road_ema = np.asarray(getattr(self, "zone_road_ok_ema", np.full(Z, 0.5)), dtype=np.float64)
        air_ema = np.asarray(getattr(self, "zone_air_ok_ema", np.full(Z, 0.5)), dtype=np.float64)

        e_r = np.zeros(Z, dtype=np.float32)
        e_a = np.zeros(Z, dtype=np.float32)
        tau = 0.05  # likelihood floor to avoid degenerate posteriors

        Z = int(self.num_zones)
        e_r = np.zeros(Z, dtype=np.float32)
        e_a = np.zeros(Z, dtype=np.float32)

        # --- per-zone compute ---
        for z in range(Z):
            is_hilly = hasattr(self, "hilly_zones") and (z in self.hilly_zones)
            Tz = (T_hil if is_hilly else T_def)
            p_hr = (p_air_hil if is_hilly else p_air_def)
            air_open_vec = np.array([1.0, 1.0 - p_hr, 1.0, 0.0], dtype=np.float64)

            # prior belief over {N,H,L,B}
            s0 = self._cond_belief[z].astype(np.float64, copy=False)

            # soft evidence from EMAs: P(obs | state)
            rhat = float(np.clip(road_ema[z], 0.0, 1.0))
            ahat = float(np.clip(air_ema[z], 0.0, 1.0))
            L_r = road_open_vec * rhat + (1.0 - road_open_vec) * (1.0 - rhat)
            L_a = air_open_vec * ahat + (1.0 - air_open_vec) * (1.0 - ahat)
            L = np.clip(L_r * L_a, tau, 1.0)

            # posterior (no true state used)
            post = s0 * L
            post /= (post.sum() + 1e-12)

            # forecast W steps ahead: s_{k+1} = s_k @ T
            s_k = post.copy()
            exp_r = 0.0;
            exp_a = 0.0
            for _ in range(int(W)):
                s_k = s_k @ Tz
                exp_r += float(s_k @ road_open_vec)
                exp_a += float(s_k @ air_open_vec)

            e_r[z] = exp_r / W
            e_a[z] = exp_a / W

            # keep belief memory slowly adapting
            self._cond_belief[z] = 0.85 * s0 + 0.15 * post

        self.exp_open_road = e_r
        self.exp_open_air = e_a