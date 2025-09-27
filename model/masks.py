from __future__ import annotations
import numpy as np

def _qtybin_to_units(env, q_idx: int) -> float:
    if hasattr(env, "qty_bin_units"):
        return float(env.qty_bin_units[q_idx])
    return float(max(1, int(q_idx)))

def _reachable_modes(env, z: int):
    road_ok = env.is_accessible(env.depots_idx, "Road") and env.is_accessible(z, "Road")
    air_ok  = env.is_accessible(env.depots_idx, "Air")  and env.is_accessible(z, "Air")
    return road_ok, air_ok

## -------- masking ----------
def build_masks_from_env(env, scheme="minimal_sane", *, respect_closures=False):
    """
    schemes:
      - "hard_truth": forbid modes that are blocked now; forbid zones with no (demand & path)
      - "minimal_sane": mask out only zones with literally no actionable resource.
                        If respect_closures=True, also zero out the per-zone mode mask when blocked.
      - "minimal_strict": almost no masking; env handles penalties/fallbacks.
      - "none": no masks anywhere (except qty=0)
    """
    Z, R = env.num_zones, env.num_resources
    n_trips = int(env.action_space.nvec[3])
    n_qty = int(env.action_space.nvec[2])

    if scheme == "hard_truth":
        zone_mask = np.zeros(Z, dtype=np.int8)
        mode_mask_for_zone = np.zeros((Z, 2), dtype=np.int8)
        res_mask_for_zone = np.zeros((Z, R), dtype=np.int8)
        for z in range(Z):
            road_ok = env.is_accessible(env.depots_idx, "Road") and env.is_accessible(z, "Road")
            air_ok = env.is_accessible(env.depots_idx, "Air") and env.is_accessible(z, "Air")
            # NEW: also respect sortie budget
            if getattr(env, "air_sorties_left", None) is not None and env.air_sorties_left <= 0:
                air_ok = False

            mode_mask_for_zone[z] = np.array([road_ok, air_ok], dtype=np.int8)
            res_mask_for_zone[z] = (env.demand[z] > 0).astype(np.int8)
            zone_mask[z] = 1 if (res_mask_for_zone[z].any() and (road_ok or air_ok)) else 0

    elif scheme == "minimal_sane":
        zone_mask = np.ones(Z, dtype=np.int8)
        # by default allow both modes; optionally clip by closures:
        if respect_closures:
            mode_mask_for_zone = np.zeros((Z, 2), dtype=np.int8)
            depot_road_ok = bool(env.is_accessible(env.depots_idx, "Road"))
            depot_air_ok = bool(env.is_accessible(env.depots_idx, "Air"))
            for z in range(Z):
                r_ok = depot_road_ok and env.is_accessible(z, "Road")
                a_ok = depot_air_ok and env.is_accessible(z, "Air")
                # NEW: also respect sortie budget
                if getattr(env, "air_sorties_left", None) is not None and env.air_sorties_left <= 0:
                    a_ok = False

                mode_mask_for_zone[z] = np.array([r_ok, a_ok], dtype=np.int8)
        else:
            mode_mask_for_zone = np.ones((Z, 2), dtype=np.int8)

        if getattr(env, "force_road_only", False):
            mode_mask_for_zone[:, 1] = 0  # disallow Air everywhere

        res_mask_for_zone = np.zeros((Z, R), dtype=np.int8)
        have_stock = (env.depot_stock > 0).astype(np.int8)
        for z in range(Z):
            need = (env.demand[z] > 0).astype(np.int8)
            m = (have_stock & need).astype(np.int8)
            res_mask_for_zone[z] = m
            if not m.any():  # <-- bring this back
                zone_mask[z] = 0

        if respect_closures:
            zones_with_any_mode = (mode_mask_for_zone.sum(axis=1) > 0).astype(np.int8)
            zone_mask = (zone_mask & zones_with_any_mode).astype(np.int8)

    elif scheme == "minimal_strict":
        zone_mask = np.ones(Z, dtype=np.int8)
        mode_mask_for_zone = np.ones((Z, 2), dtype=np.int8)
        res_mask_for_zone = np.ones((Z, R), dtype=np.int8)
    else:
        zone_mask = np.ones(Z, dtype=np.int8)
        mode_mask_for_zone = np.ones((Z, 2), dtype=np.int8)
        res_mask_for_zone = np.ones((Z, R), dtype=np.int8)

    trips_mask = np.ones(n_trips, dtype=np.int8);
    trips_mask[0] = 0
    qty_mask = np.ones(n_qty, dtype=np.int8);
    qty_mask[0] = 0

    return dict(
        zone_mask=zone_mask,
        mode_mask_for_zone=mode_mask_for_zone,
        res_mask_for_zone=res_mask_for_zone,
        trips_mask=trips_mask,
        qty_mask=qty_mask,
    )