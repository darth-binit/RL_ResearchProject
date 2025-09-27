from __future__ import annotations
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from model.utils import _masked_logits, _to_mask_tensor

class ARMaskedPPO_KRows_LSTM(nn.Module):
    """
    Autoregressive masked policy:
      Order: zone -> mode -> resource -> trips -> qty
    Shared trunk + LSTM. Masks applied at each subdecision.
    """
    def __init__(self, obs_dim, action_dims, hidden_dim=256):
        super().__init__()
        assert len(action_dims) == 5
        self.Zdim, self.Rdim, self.Qdim, self.Tdim, self.Mdim = action_dims

        self.rnn_layers = 3
        self.hidden_dim = hidden_dim
        self.num_layers = self.rnn_layers

        # trunk
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.rnn = nn.LSTM(hidden_dim, hidden_dim,
                           num_layers=self.rnn_layers,
                           batch_first=True, dropout=0.15)

        self.feat_norm = nn.LayerNorm(hidden_dim)
        # ---- NEW: LSTM weight init (helps long horizons) ----
        for name, param in self.rnn.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
                n = param.shape[0] // 4  # i,f,g,o
                param.data[n:2 * n].fill_(1.0)  # forget gate bias = 1.0

        self.cond_q_film = nn.Linear(2, 2 * self.hidden_dim)  ## inputs: [stock, gap]

        # AR heads
        self.zone_head = nn.Linear(hidden_dim, self.Zdim)
        self.mode_head = nn.Linear(hidden_dim, self.Mdim)
        self.res_head = nn.Linear(hidden_dim, self.Rdim)
        self.trips_head = nn.Linear(hidden_dim, self.Tdim)
        self.qty_head = nn.Sequential(nn.Linear(hidden_dim, 128), nn.GELU(),
                                      nn.Linear(128, self.Qdim))

        # light conditioners so later heads can “feel” earlier choices
        self.cond_z = nn.Linear(self.Zdim, hidden_dim)
        self.cond_m = nn.Linear(self.Mdim, hidden_dim)
        self.cond_r = nn.Linear(self.Rdim, hidden_dim)
        self.cond_t = nn.Linear(self.Tdim, hidden_dim)

        # critics
        self.state_critic = nn.Linear(hidden_dim, 1)
        self.post_critic = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.ReLU(),
            nn.Linear(128, 1))

        nn.init.orthogonal_(self.state_critic.weight, gain=1.0)
        nn.init.zeros_(self.state_critic.bias)
        for m in self.post_critic.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0);
                nn.init.zeros_(m.bias)

        # --- NEW: simple forecaster of accessibility (per-zone, per mode) ---
        # Predicts p_open for Road and Air for each zone, from the shared features.
        # Shape: (B, Z, 2) after sigmoid
        self.belief_head = nn.Sequential(nn.Linear(hidden_dim, 128),
                                         nn.ReLU(),
                                         nn.Linear(128, self.Zdim * 3),
                                         )  # [Z*3] -> reshape to (Z,3)
        self.belief_tau = 0.15  # used only for optional hard gating (we'll stay soft)

    def belief_logits_from_feats(self, feats):
        """Raw logits for (road, air, sortie) per zone. (B, Z, 3)"""
        raw = self.belief_head(feats)  # (B, Z*3)
        return raw.reshape(-1, self.Zdim, 3)

    def belief_probs_from_feats(self, feats):
        """Sigmoid probs for (road, air, sortie). (B, Z, 3)"""
        return torch.sigmoid(self.belief_logits_from_feats(feats))

    @torch.no_grad()
    def belief_logits(self, obs_batch, hc):
        """Convenience: obs -> feats -> logits. (B, Z, 3)"""
        feats, _ = self.forward_core(obs_batch, hc)
        return self.belief_logits_from_feats(feats)

    @torch.no_grad()
    def belief_probs(self, obs_batch, hc):
        """Convenience: obs -> feats -> probs. (B, Z, 3)"""
        feats, _ = self.forward_core(obs_batch, hc)
        return self.belief_probs_from_feats(feats)

    # --- Alias to match your trainer call ---
    # (or change the trainer to call `belief_logits_from_feats`)
    def predict_open_from_feats(self, feats):
        return self.belief_logits_from_feats(feats)

    def _mode_logits_with_bias(self, feats_z, env_snap, z_idx):
        """Return masked mode logits for a specific zone index, with Air bump & sortie depletion bias."""
        m_logits = self.mode_head(feats_z)

        # finally apply the mask
        mask_row = None
        mmfz = env_snap.get("mode_mask_for_zone", None)
        if mmfz is not None:
            mask_row = mmfz[int(z_idx.item())]
        m_logits = self._masked_logits(m_logits, mask_row)

        return m_logits

    def init_hidden(self, batch_size, device):
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        return (h0, c0)

    def forward_core(self, obs_batch, hc):
        x = self.encoder(obs_batch)  # (B,H)
        out, hc_new = self.rnn(x.unsqueeze(1), hc)  # (B,1,H), ((L,B,H), (L,B,H))
        feats = out[:, -1, :]  # (B,H)
        feats = self.feat_norm(feats)
        return feats, hc_new

    def critics(self, feats):
        v_state = self.state_critic(feats).squeeze(-1)
        v_post = self.post_critic(feats).squeeze(-1)
        return v_state, v_post

    @staticmethod
    def _masked_logits(logits, mask):
        """
        mask: 1=allowed, 0=forbid. Works with (Z,), (B,Z), or broadcastable shapes.
        If an entire row is all-zero, we fall back to *unmasked* logits for that row,
        rather than producing uniform(-1e9) which yields a uniform Categorical over impossibilities.
        """
        if mask is None:
            return logits
        m = _to_mask_tensor(mask, logits)  # float {0,1}, broadcast to logits
        masked = logits + (1.0 - m) * (-1e4)

        # rows with all-zero mask along the last dim
        all_zero = (m.sum(dim=-1, keepdim=True) == 0)
        # fallback: if all entries masked -> do NOT mask that row
        if all_zero.any():
            masked = torch.where(all_zero, logits, masked)
        return masked

    @torch.no_grad()
    def sample_k(self, obs_vec, K, env_snap, hc):
        feats, hc1 = self.forward_core(obs_vec.unsqueeze(0), hc)
        _ = self.critics(feats)

        actions = []
        joint_logp = 0.0

        for _ in range(K):
            # 1) zone (with identical biasing)
            z_logits = self._zone_logits_with_bias(feats, env_snap)
            Dz = torch.distributions.Categorical(logits=z_logits)
            z = Dz.sample()
            logp = Dz.log_prob(z)
            z_one = F.one_hot(z, num_classes=self.Zdim).float()
            feats_z = feats + torch.tanh(self.cond_z(z_one))

            # 2) mode (Air bump + sortie bias), then sample
            m_logits = self._mode_logits_with_bias(feats_z, env_snap, z)
            Dm = torch.distributions.Categorical(logits=m_logits)
            m = Dm.sample()
            logp = logp + Dm.log_prob(m)
            m_one = F.one_hot(m, num_classes=self.Mdim).float()
            feats_zm = feats_z + torch.tanh(self.cond_m(m_one))

            # 3) resource
            res_mask = env_snap["res_mask_for_zone"][int(z.item())]
            assert np.asarray(res_mask,
                              dtype=np.int8).sum() > 0, "Empty res_mask_for_zone[z] reached actor — mask propagation broken."
            r_logits = self._masked_logits(self.res_head(feats_zm), res_mask)
            Dr = torch.distributions.Categorical(logits=r_logits)
            r = Dr.sample()
            logp = logp + Dr.log_prob(r)
            r_one = F.one_hot(r, num_classes=self.Rdim).float()
            feats_zmr = feats_zm + torch.tanh(self.cond_r(r_one))

            # 4) trips
            t_mask = env_snap.get("trips_mask", None)
            if "qty_mask_zrt" in env_snap:
                tm = env_snap["qty_mask_zrt"][int(z.item()), int(r.item())]  # (T,Q)
                t_mask = (tm.sum(axis=1) > 0).astype(np.int8)  # (T,)
                if t_mask.shape[0] > 1 and t_mask[0] == 1 and t_mask[1:].sum() > 0:
                    t_mask = t_mask.copy();
                    t_mask[0] = 0  # disallow idle if any positive trips feasible
            t_logits = self._masked_logits(self.trips_head(feats_zmr), t_mask)
            Dt = torch.distributions.Categorical(logits=t_logits)
            t = Dt.sample()
            logp = logp + Dt.log_prob(t)
            t_one = F.one_hot(t, num_classes=self.Tdim).float()
            feats_zmrt = feats_zmr + torch.tanh(self.cond_t(t_one))

            extra = env_snap.get("qty_extra", None)
            if extra is not None:
                s = extra[int(z.item()), int(r.item())]  # (2,)
                s = torch.as_tensor(s, dtype=feats_zmrt.dtype, device=feats_zmrt.device).unsqueeze(0)  # (1,2)
                feats_zmrt = self._apply_qty_film(feats_zmrt, s)

            # 5) qty  ----------------------------------------
            # combine per-(z,r) mask with global qty_mask (AND)
            q_mask = None
            if "qty_mask_zrt" in env_snap:
                q_mask = env_snap["qty_mask_zrt"][int(z.item()), int(r.item()), int(t.item())]
            elif "qty_mask_zr" in env_snap:
                q_mask = env_snap["qty_mask_zr"][int(z.item()), int(r.item())]
            else:
                q_mask = env_snap.get("qty_mask", None)

            # if there is also a global qty_mask, AND it
            q_mask_g = env_snap.get("qty_mask", None)
            if q_mask_g is not None:
                q_mask = (np.asarray(q_mask, dtype=np.int8) & np.asarray(q_mask_g, dtype=np.int8))

            q_mask = np.asarray(q_mask, dtype=np.int8)
            if q_mask.sum() == 0:
                # fallback: guarantee at least one legal bin (prefer bin 1; bin 0 is disallowed)
                q_mask = np.zeros(self.Qdim, dtype=np.int8)
                q_mask[1 if self.Qdim > 1 else 0] = 1

            q_logits = self._masked_logits(self.qty_head(feats_zmrt), q_mask)

            # optional monotone penalty on large bins
            if self.training and env_snap.get("qty_penalty", 0.0) > 0.0:
                ar = torch.arange(self.Qdim, device=q_logits.device, dtype=q_logits.dtype)
                ar = ar / max(1, self.Qdim - 1)  # 0..1
                q_logits = q_logits - float(env_snap["qty_penalty"]) * ar

            Dq = torch.distributions.Categorical(logits=q_logits)
            q = Dq.sample()
            logp = logp + Dq.log_prob(q)

            row = torch.stack([z, r, q, t, m], dim=-1).long().squeeze(0)
            actions.append(row)
            joint_logp = joint_logp + logp

        actions = torch.stack(actions, dim=0)
        return actions, joint_logp.squeeze(), hc1

    def joint_logprob(self, obs_batch, actions_k, env_snap, hc):
        feats, _ = self.forward_core(obs_batch, hc)
        total_logp = 0.0
        for k in range(actions_k.size(0)):
            z, r, q, t, m = actions_k[k]

            # zone (same biasing as sampling)
            Dz = torch.distributions.Categorical(logits=self._zone_logits_with_bias(feats, env_snap))
            lp = Dz.log_prob(z)
            z_one = F.one_hot(z, num_classes=self.Zdim).float()
            fz = feats + torch.tanh(self.cond_z(z_one))

            # mode (+ identical Air bump)
            # (same biases as sampling)
            m_logits = self._mode_logits_with_bias(fz, env_snap, z)
            Dm = torch.distributions.Categorical(logits=m_logits)
            lp = lp + Dm.log_prob(m)
            m_one = F.one_hot(m, num_classes=self.Mdim).float()
            fzm = fz + torch.tanh(self.cond_m(m_one))

            # resource
            res_mask = env_snap["res_mask_for_zone"][int(z.item())]
            assert np.asarray(res_mask,
                              dtype=np.int8).sum() > 0, "Empty res_mask_for_zone[z] reached actor — mask propagation broken."
            Dr = torch.distributions.Categorical(logits=self._masked_logits(self.res_head(fzm), res_mask))
            lp = lp + Dr.log_prob(r)
            r_one = F.one_hot(r, num_classes=self.Rdim).float()
            fzmr = fzm + torch.tanh(self.cond_r(r_one))

            # trips
            t_mask = env_snap.get("trips_mask", None)
            if "qty_mask_zrt" in env_snap:
                # (T,Q) for this (z,r)
                tm = env_snap["qty_mask_zrt"][int(z.item()), int(r.item())]  # shape: (T, Q)
                t_mask = (tm.sum(axis=1) > 0).astype(np.int8)  # (T,)
                # If any positive trips feasible, disallow t=0 (idle)
                if t_mask.shape[0] > 1 and t_mask[0] == 1 and t_mask[1:].sum() > 0:
                    t_mask = t_mask.copy();
                    t_mask[0] = 0

            t_logits = self._masked_logits(self.trips_head(fzmr), t_mask)
            Dt = torch.distributions.Categorical(logits=t_logits)
            lp = lp + Dt.log_prob(t)

            t_one = F.one_hot(t, num_classes=self.Tdim).float()
            fzmrt = fzmr + torch.tanh(self.cond_t(t_one))

            # -------- adding scarcity features before qty -----
            extra = env_snap.get("qty_extra", None)
            if extra is not None:
                s = extra[int(z.item()), int(r.item())]  # (2,)
                s = torch.as_tensor(s, dtype=fzmrt.dtype, device=fzmrt.device).unsqueeze(0)
                fzmrt = self._apply_qty_film(fzmrt, s)

            # qty  -------------------------------------------
            # Prefer the trips-aware mask; fall back to zr/ global if needed.
            if "qty_mask_zrt" in env_snap:
                q_mask = env_snap["qty_mask_zrt"][int(z.item()), int(r.item()), int(t.item())]
            elif "qty_mask_zr" in env_snap:
                q_mask = env_snap["qty_mask_zr"][int(z.item()), int(r.item())]
            else:
                q_mask = env_snap.get("qty_mask", None)

            # AND with any global qty_mask if provided
            q_mask_g = env_snap.get("qty_mask", None)
            if q_mask_g is not None:
                q_mask = (np.asarray(q_mask, dtype=np.int8) &
                          np.asarray(q_mask_g, dtype=np.int8))

            # Fallback: guarantee at least one legal bin (prefer bin 1; bin 0 is disallowed)
            q_mask = np.asarray(q_mask, dtype=np.int8)
            if q_mask.sum() == 0:
                q_mask = np.zeros(self.Qdim, dtype=np.int8)
                q_mask[1 if self.Qdim > 1 else 0] = 1

            q_logits = self._masked_logits(self.qty_head(fzmrt), q_mask)

            Dq = torch.distributions.Categorical(logits=q_logits)
            lp = lp + Dq.log_prob(q)

            total_logp = total_logp + lp

        return total_logp

    def forward(self, obs_batch, hc):
        feats, hc_new = self.forward_core(obs_batch, hc)
        v_state, v_post = self.critics(feats)
        return v_state, v_post, hc_new

    def _zone_logits_with_bias(self, feats, env_snap):
        z_logits = self._masked_logits(self.zone_head(feats), env_snap.get("zone_mask", None))
        beta = float(env_snap.get("belief_bias_beta", 0.0))
        zb = env_snap.get("zone_belief", None)
        if beta > 0.0 and zb is not None:
            belief = torch.as_tensor(zb, dtype=z_logits.dtype, device=z_logits.device)
            while belief.dim() < z_logits.dim():
                belief = belief.unsqueeze(0)
            z_logits = z_logits - beta * (1.0 - belief)  # small steer toward open-ish zones
        return z_logits

    ## ---- for apply FiLM for qty_
    def _apply_qty_film(self, feats, two_feats_vec):
        """
        feats: (B,H)
        two_feats_vec: (B,2) with [stock_frac, demand_gap]
        returns: (B,H) FiLM-conditioned features
        """
        gb = self.cond_q_film(two_feats_vec)  # (B, 2H)
        gamma, beta = gb.chunk(2, dim=-1)  # each (B,H)
        return feats * (1.0 + torch.tanh(gamma)) + torch.tanh(beta)
