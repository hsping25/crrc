"""
CRRC Stage 7g: Final 5/5 Verification — Compound Competitive+Sharpness Gate & Multi-Domain Coexistence
=======================================================================================================
Final verification suite for Two-Plane CRRC-LRW (0-Backprop Open-Schema Memory) on RTX 3060 12GB:
  1. Compound Scale-Invariant Gate (fixes Stage 7f's single remaining KILL: Reactor No-Op FPR):
       ratio     = max_unseen / max_base.clamp(min=0.05)       [Domain competition vs. Slot 0 W_0=I]
       z1_unseen = (max_unseen - mean_u) / (std_u + 1e-5)      [Within-atlas peak sharpness, K-invariant]
       Fire LRW  iff  (ratio >= ratio_thresh) & (z1_unseen >= 2.0) & (max_unseen >= 0.08)
     Rejects weak incidental lexical overlaps on unseen No-Op distractors (returning them to Slot 0
     where CRRC's own event_gate already holds FPR <= 2.4%) while preserving full open-schema gains.
  2. Simultaneous Multi-Domain Coexistence Test (Base + Reactor + Escrow in ONE 24-slot Atlas):
     Loads both Reactor (12 slots) and Escrow (12 slots) simultaneously (87.0 KB BF16 total)
     alongside Slot-0 Base (48 prototypes) in a single fused BF16 GEMM [N, 1536] x [1536, 72]
     to prove zero Base forgetting AND zero cross-domain interference across K=8 and K=32.

Usage (existing venv312, zero extra dependencies, ~6 min on RTX 3060 12GB):
  python crrc_stage7g_final_verify.py
"""

import inspect
import math
import re
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_SENT_TOKS = 36

SLOTS = [
    ["IDLE", "EDIT", "REVIEW", "LOCKED"],
    ["GUEST", "USER", "ADMIN"],
    ["COLD", "WARM", "DIRTY"],
    ["OK", "WARN", "CRIT"],
]
EVENT_NAMES = [
    "open_edit", "submit_rev", "lock_doc", "login_user", "escalate", "revoke",
    "warm_cache", "flush_cache", "raise_warn", "raise_crit", "clear_alert", "noop",
]
EV_TO_IDX = {e: i for i, e in enumerate(EVENT_NAMES)}

BASE_EVENTS = {
    "open_edit": [
        "The user opens the document for editing, dirtying the cache.",
        "API call start_edit() switches mode to EDIT and marks cache DIRTY.",
        "Someone started revising the file directly, leaving cached copies stale.",
        "A writer began modifying the content and invalidated stored snapshots.",
    ],
    "submit_rev": [
        "The author submits the draft for review.",
        "Workflow event submit_review() transitions the document into review.",
        "The draft was handed over to colleagues for editorial inspection.",
        "Pending revisions were sent into the peer approval queue.",
    ],
    "lock_doc": [
        "The manager locks the document and clears any active alert.",
        "API call lock_resource() freezes mode to LOCKED and resets alert to OK.",
        "Leadership permanently sealed the file and silenced every open alarm.",
        "The record was frozen after sign-off, closing all active warnings.",
    ],
    "login_user": [
        "Standard user credentials are verified, setting auth to USER.",
        "API auth_login() grants USER level access.",
        "A regular member signed in with valid personal credentials.",
        "Normal account sign-in succeeded for the active visitor.",
    ],
    "escalate": [
        "Privilege escalation succeeds, promoting auth to ADMIN.",
        "Security service grants ADMIN authority to the active session.",
        "Operations promoted the caller to full superuser control.",
        "The operator was granted top-level root authority.",
    ],
    "revoke": [
        "Session token is revoked, dropping auth to GUEST and mode to IDLE.",
        "API logout_all() resets auth to GUEST and returns mode to IDLE.",
        "Security forcibly signed the session out back to anonymous standby.",
        "Access tokens expired, returning the caller to unauthenticated rest.",
    ],
    "warm_cache": [
        "Background job preloads keys, warming the cache to WARM.",
        "API cache_warm() transitions cache state to WARM.",
        "A worker preloaded hot entries into fast memory ahead of traffic.",
        "Frequently accessed items were hydrated into memory.",
    ],
    "flush_cache": [
        "Operators flush all cache entries back to COLD.",
        "API cache_purge() empties memory so cache becomes COLD.",
        "Engineers emptied the entire in-memory store from scratch.",
        "All temporary cached entries were completely wiped out.",
    ],
    "raise_warn": [
        "Latency spike detected, elevating alert level to WARN.",
        "Monitor emits a WARN alert on the service.",
        "Response times breached the soft threshold, flagging a minor caution.",
        "Monitoring spotted elevated error rates and raised a non-fatal concern.",
    ],
    "raise_crit": [
        "Disk failure triggered, escalating alert to CRIT.",
        "Pager fires a CRIT incident alert immediately.",
        "A severe storage outage triggered an urgent red-level emergency.",
        "Production crashed hard, waking the commander for a catastrophic fault.",
    ],
    "clear_alert": [
        "On-call engineer acknowledges and clears alert back to OK.",
        "API alert_resolve() restores alert status to OK.",
        "Everything stabilized and engineers closed out all incident alarms.",
        "Health checks turned completely green again with no remaining issues.",
    ],
    "noop": [
        "Heartbeat ping succeeded on worker node with no state change.",
        "Telemetry metrics were exported to Prometheus cleanly.",
        "An automated clock sync finished quietly without touching anything.",
        "Weekly billing snapshots were archived to backup storage.",
    ],
}

UNSEEN_REACTOR_SUPPORT = {
    "open_edit":   "Control rods are withdrawn into active burn, destabilizing coolant equilibrium.",
    "submit_rev":  "Reactor core enters neutron flux inspection sequence.",
    "lock_doc":    "Containment dome is hermetically sealed and all radiation sirens are muted.",
    "login_user":  "Shift technician badge is accepted at the reactor console.",
    "escalate":    "Chief nuclear officer keycard unlocks override clearance.",
    "revoke":      "Console keycard is ejected, reverting shift clearance and idling the core.",
    "warm_cache":  "Primary coolant loop reaches nominal thermal operating temperature.",
    "flush_cache": "Secondary heat exchanger is purged down to ambient chill.",
    "raise_warn":  "Geiger sensor registers minor radiation drift above baseline.",
    "raise_crit":  "Core meltdown klaxon triggers emergency scram protocol.",
    "clear_alert": "Radiation sweep confirms nominal containment and silences alarms.",
    "noop":        "Turbine telemetry frame v1.3.0 logged by auxiliary recorder.",
}
UNSEEN_REACTOR_TEST = {
    "open_edit": [
        "Operators pull control rods upward for active burn, unsettling coolant balance.",
        "Fuel rod withdrawal starts active burn and disturbs coolant equilibrium.",
    ],
    "submit_rev": [
        "The reactor core is switched over to neutron flux inspection.",
        "Engineers initiate a neutron flux inspection check on the core.",
    ],
    "lock_doc": [
        "The containment dome locks shut permanently and silences radiation sirens.",
        "Hermetic containment seal engages while muting every radiation siren.",
    ],
    "login_user": [
        "A shift technician swipes a valid badge at the reactor console.",
        "Reactor console accepts standard shift technician credentials.",
    ],
    "escalate": [
        "The chief nuclear officer inserts an override keycard for full clearance.",
        "Override clearance is granted via chief nuclear officer keycard.",
    ],
    "revoke": [
        "Forced keycard ejection strips console clearance and idles the reactor core.",
        "Shift keycard is pulled, dropping clearance and placing the core in standby.",
    ],
    "warm_cache": [
        "Primary coolant circulation warms up to nominal operating temperature.",
        "Thermal preheat brings the primary coolant loop to nominal warmth.",
    ],
    "flush_cache": [
        "Operators drain the secondary heat exchanger down to ambient chill.",
        "Full coolant purge cools the heat exchanger back to ambient chill.",
    ],
    "raise_warn": [
        "Geiger counters detect a minor radiation drift above baseline.",
        "Subtle radiation drift triggers a low-level sensor caution.",
    ],
    "raise_crit": [
        "Emergency scram klaxon blares for an imminent core meltdown.",
        "Catastrophic meltdown alarm fires the emergency scram horn.",
    ],
    "clear_alert": [
        "Post-sweep radiation readings return nominal and cancel all alarms.",
        "Containment sweep passes cleanly, turning off every siren.",
    ],
    "noop": [
        "Auxiliary recorder archived turbine telemetry v2.4.1 without changes.",
        "Routine barometer calibration e.g. sensor B completed silently.",
    ],
}

UNSEEN_ESCROW_SUPPORT = {
    "open_edit":   "Underwriter opens the escrow ledger for amendment, marking settlement stale.",
    "submit_rev":  "Escrow packet is forwarded to compliance auditors for verification.",
    "lock_doc":    "Wire transfer is notarized into final settlement and dispute flags clear.",
    "login_user":  "Counterparty broker signs into the clearinghouse desk.",
    "escalate":    "Managing director countersigns for treasury executive authority.",
    "revoke":      "Broker session is terminated, dropping clearinghouse role and idling ledger.",
    "warm_cache":  "Liquidity buffer is pre-funded with ready settlement capital.",
    "flush_cache": "Clearinghouse sweeps idle liquidity buffer back to zero.",
    "raise_warn":  "Spread monitor flags a mild collateral margin shortfall.",
    "raise_crit":  "Counterparty default triggers an urgent liquidity freeze.",
    "clear_alert": "Collateral top-up settles and clears all margin notices.",
    "noop":        "Daily FX rate feed v4.0.2 synced with no ledger mutation.",
}
UNSEEN_ESCROW_TEST = {
    "open_edit": [
        "An underwriter unlocks the escrow ledger to amend terms, making settlement stale.",
        "Ledger amendment begins on the escrow file, invalidating settlement balance.",
    ],
    "submit_rev": [
        "Compliance auditors receive the escrow packet for formal verification.",
        "The escrow docket is dispatched to compliance for audit review.",
    ],
    "lock_doc": [
        "Final notarization seals the wire settlement and clears every dispute flag.",
        "Settlement is permanently notarized while resetting all dispute flags.",
    ],
    "login_user": [
        "A counterparty broker authenticates on the clearinghouse terminal.",
        "Clearinghouse desk verifies a standard counterparty broker login.",
    ],
    "escalate": [
        "Treasury executive authority is unlocked by managing director countersignature.",
        "Managing director approves full treasury executive permissions.",
    ],
    "revoke": [
        "Clearinghouse forcibly terminates the broker session and idles the ledger.",
        "Broker logout revokes desk privileges and parks the escrow ledger.",
    ],
    "warm_cache": [
        "Treasury pre-funds the liquidity buffer with ready settlement capital.",
        "Settlement liquidity buffer is hydrated ahead of clearing.",
    ],
    "flush_cache": [
        "End-of-day sweep empties the entire liquidity buffer back to zero.",
        "Operators drain all idle funds out of the liquidity buffer.",
    ],
    "raise_warn": [
        "Risk desk flags a mild collateral margin shortfall on the account.",
        "Margin monitor reports a non-fatal collateral coverage dip.",
    ],
    "raise_crit": [
        "Counterparty default fires an immediate emergency liquidity freeze.",
        "Severe settlement default triggers a red-alert liquidity halt.",
    ],
    "clear_alert": [
        "Fresh collateral arrives and resolves every open margin notice.",
        "Margin shortfall is cured, clearing all risk notices.",
    ],
    "noop": [
        "External FX ticker v4.1.0 refreshed quietly without altering balances.",
        "Compliance archive job e.g. monthly zip finished with no state change.",
    ],
}

PROC_PREFIXES = ["", "[LOG] ", "Event: ", "Step note: ", "Notice — "]
_ABBR_PAT = re.compile(r"\b(?:e\.g|i\.e|Dr|Mr|Ms|Mrs|vs|Inc|Ltd|St|No)\.|v\d+\.\d+(?:\.\d+)?", re.I)
INCONTEXT_HEADER = "Initial state: MODE=IDLE, AUTH=GUEST, CACHE=COLD, ALERT=OK. "


def blind_split_sentences(text: str):
    protected = []

    def _mask(m):
        protected.append(m.group(0))
        return f"__PROT{len(protected)-1}__"

    safe = _ABBR_PAT.sub(_mask, text)
    raw_parts = re.split(r"(?<=[.!?])\s+", safe.strip())
    out = []
    for p in raw_parts:
        if not p.strip():
            continue
        for idx, orig in enumerate(protected):
            p = p.replace(f"__PROT{idx}__", orig)
        out.append(p.strip())
    return out


def apply_event(state, ev: str):
    mode, auth, cache, alert = state
    if ev == "open_edit":
        mode, cache = 1, 2
    elif ev == "submit_rev":
        if mode == 1:
            mode = 2
        else:
            mode, alert = 2, max(alert, 1)
    elif ev == "lock_doc":
        mode, alert = 3, 0
    elif ev == "login_user":
        auth = 1
    elif ev == "escalate":
        auth = 2
    elif ev == "revoke":
        auth, mode = 0, 0
    elif ev == "warm_cache":
        cache = 1
    elif ev == "flush_cache":
        cache = 0
    elif ev == "raise_warn":
        alert = 1
    elif ev == "raise_crit":
        alert = 2
    elif ev == "clear_alert":
        alert = 0
    elif ev == "noop":
        pass
    return (mode, auth, cache, alert)


class L20ZScoreWhitener:
    def __init__(self, mu: torch.Tensor, std: torch.Tensor):
        self.mu = mu.to(torch.bfloat16)
        self.inv_std = (1.0 / std.float().clamp(min=1e-3)).to(torch.bfloat16)

    @torch.no_grad()
    def transform_bf16(self, x: torch.Tensor) -> torch.Tensor:
        z = (x.to(torch.bfloat16) - self.mu) * self.inv_std
        inv_norm = z.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-6).rsqrt()
        return z * inv_norm


class CompoundCompetitiveProtoAtlas:
    """
    0-Backprop LRW v1.3 Compound Competitive + Sharpness Prototype Delta Atlas:
      - Slot 0 (W_0 = I, Base domain) represented by 48 in-context Base prototypes (144 KB BF16).
      - Supports 1 or multiple stacked unseen domains (e.g., 12 slots = 43.5 KB, 24 slots = 87.0 KB).
      - Single fused BF16 GEMM computes [Unseen (S_u) | Base (48)] simultaneously.
      - Compound Scale-Invariant Gate:
          (ratio >= ratio_thresh) & (z1_unseen >= z_sharp) & (max_u >= min_sim_floor)
        cancels K-depth cosine dilution algebraically, keeps Base Fire = 0.0%, and rejects
        ambiguous weak-overlap unseen No-Op distractors back to Slot 0 (W_0 = I).
    """
    def __init__(self, whitener: L20ZScoreWhitener, base_protos_bf16: torch.Tensor,
                 d_val: int, device: str, ratio_thresh: float = 1.00,
                 z_sharp: float = 2.0, min_sim_floor: float = 0.08):
        self.whitener = whitener
        self.base_protos_bf16 = base_protos_bf16.to(torch.bfloat16).contiguous()
        self.d_val = d_val
        self.device = device
        self.ratio_thresh = ratio_thresh
        self.z_sharp = z_sharp
        self.min_sim_floor = min_sim_floor
        self.mus = []
        self.vals = []
        self.ev_ids = []
        self._M_all_bf16_T = None
        self._V_bf16 = None
        self._ev_ids_t = None

    def _invalidate(self):
        self._M_all_bf16_T = None
        self._V_bf16 = None
        self._ev_ids_t = None

    def _ensure_cache(self):
        if self._M_all_bf16_T is None and len(self.mus) > 0:
            m_unseen = torch.stack(self.mus, dim=0).to(torch.bfloat16)
            self._M_all_bf16_T = torch.cat([m_unseen, self.base_protos_bf16], dim=0).T.contiguous()
            self._V_bf16 = torch.stack(self.vals, dim=0).to(torch.bfloat16).contiguous()
            self._ev_ids_t = torch.tensor(self.ev_ids, device=self.device, dtype=torch.long)

    @torch.no_grad()
    def write(self, h_l20_mean: torch.Tensor, v_obs: torch.Tensor, ev_idx: int):
        k_u = self.whitener.transform_bf16(h_l20_mean.reshape(1, -1))[0].float()
        v_obs = v_obs.float().reshape(-1)
        self._invalidate()
        self.mus.append(k_u.clone())
        self.vals.append(v_obs.clone())
        self.ev_ids.append(ev_idx)

    @torch.no_grad()
    def query_stats(self, h_l20_mean: torch.Tensor):
        self._ensure_cache()
        n_u = len(self.mus)
        kf = self.whitener.transform_bf16(h_l20_mean.reshape(-1, self._M_all_bf16_T.size(0)))
        sims_all = (kf @ self._M_all_bf16_T).float()
        sims_u = sims_all[:, :n_u]
        max_u, best_idx = sims_u.max(dim=-1)
        max_b = sims_all[:, n_u:].max(dim=-1).values
        ratio = max_u / max_b.clamp(min=0.05)
        z1_u = (max_u - sims_u.mean(dim=-1)) / (sims_u.std(dim=-1, unbiased=False) + 1e-5)
        return max_u, max_b, ratio, z1_u, self._ev_ids_t[best_idx]

    @torch.no_grad()
    def map_or_identity(self, h_l20_mean: torch.Tensor, u_base: torch.Tensor):
        if len(self.mus) == 0:
            return u_base, None, None
        self._ensure_cache()
        B, S_ev, D_in = h_l20_mean.shape
        n_u = len(self.mus)
        kf = self.whitener.transform_bf16(h_l20_mean.reshape(-1, D_in))
        sims_all = (kf @ self._M_all_bf16_T).float()
        sims_u = sims_all[:, :n_u]
        max_u, best_idx = sims_u.max(dim=-1)
        max_b = sims_all[:, n_u:].max(dim=-1).values
        ratio = max_u / max_b.clamp(min=0.05)
        z1_u = (max_u - sims_u.mean(dim=-1)) / (sims_u.std(dim=-1, unbiased=False) + 1e-5)
        matched = (ratio >= self.ratio_thresh) & (z1_u >= self.z_sharp) & (max_u >= self.min_sim_floor)

        u_flat = u_base.reshape(-1, self.d_val)
        v_sel = self._V_bf16[best_idx].to(u_flat.dtype)
        out = torch.where(matched.unsqueeze(-1), v_sel, u_flat)
        best_ev = self._ev_ids_t[best_idx]
        return out.reshape(B, S_ev, self.d_val), matched.reshape(B, S_ev), best_ev.reshape(B, S_ev)

    def mem_bytes_bf16(self) -> int:
        if len(self.mus) == 0:
            return 0
        return len(self.mus) * (self.mus[0].numel() + self.d_val) * 2


class RadialNorm(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.inv_r2 = 1.0 / float(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(1.0 + (x * x).sum(dim=-1, keepdim=True) * self.inv_r2)


class TernaryLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bias: bool = True):
        super().__init__()
        self.q_mix = 1.0
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
        self.register_buffer("w_served", None, persistent=False)
        self.register_buffer("b_served", None, persistent=False)

    def freeze_for_serving(self, dtype: torch.dtype = torch.bfloat16):
        with torch.no_grad():
            w = self.weight
            scale = w.abs().mean().clamp(min=1e-6)
            w_q = torch.clamp(torch.round(w / scale), -1.0, 1.0) * scale
            self.w_served = w_q.to(dtype)
            self.b_served = self.bias.to(dtype) if self.bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and self.w_served is not None:
            return F.linear(x, self.w_served, self.b_served)
        w = self.weight
        if self.q_mix > 0.0:
            scale = w.abs().mean().clamp(min=1e-6)
            w_q = torch.clamp(torch.round(w / scale), -1.0, 1.0) * scale
            w_eff = w_q if self.q_mix >= 1.0 else ((1.0 - self.q_mix) * w + self.q_mix * w_q)
            w = w + (w_eff - w).detach()
        return F.linear(x, w, self.bias)


class LowRankSentenceAttnReader(nn.Module):
    def __init__(self, d_model: int, d_loop: int, r_read: int = 64, n_heads: int = 4, drop: float = 0.25):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_loop // n_heads
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.in_drop = nn.Dropout(drop)
        self.shared_down = nn.Linear(d_model, r_read, bias=False)
        self.k_up = nn.Linear(r_read, d_loop, bias=False)
        self.v_up = nn.Linear(r_read, d_loop, bias=False)
        self.queries = nn.Parameter(torch.randn(n_heads, self.d_head) * 0.1)
        self.out_norm = nn.LayerNorm(d_loop)

    def forward(self, tok_h: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        B, S, M, _ = tok_h.shape
        x = self.in_drop(self.norm(tok_h.float()))
        z = F.silu(self.shared_down(x))
        k = self.k_up(z).view(B, S, M, self.n_heads, self.d_head)
        v = self.v_up(z).view(B, S, M, self.n_heads, self.d_head)
        scores = torch.einsum("bsmhd,hd->bsmh", k, self.queries) / math.sqrt(self.d_head)
        scores = scores.masked_fill(~tok_mask.unsqueeze(-1), -1e4)
        attn = F.softmax(scores, dim=2)
        pooled = torch.einsum("bsmh,bsmhd->bshd", attn, v).reshape(B, S, self.n_heads * self.d_head)
        return self.out_norm(pooled)


def masked_sentence_mean(tok_h: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
    m = tok_mask.unsqueeze(-1).to(tok_h.dtype)
    return (tok_h * m).sum(dim=2) / m.sum(dim=2).clamp(min=1.0)


class CRRCv8FinalLRW(nn.Module):
    def __init__(self, d_model: int, d_loop: int = 320):
        super().__init__()
        self.d_loop = d_loop
        self.reader = LowRankSentenceAttnReader(d_model, d_loop, r_read=64, n_heads=4, drop=0.25)
        self.nh = RadialNorm(d_loop)
        self.w_in = TernaryLinear(d_loop * 2, d_loop * 2)
        self.w_out = TernaryLinear(d_loop, d_loop)
        self.event_gate = nn.Linear(d_loop, 1)
        self.aux_heads = nn.ModuleList([nn.Linear(d_loop, len(s)) for s in SLOTS])
        self._serving_bf16 = False

    def set_q_mix(self, q_mix: float):
        for m in self.modules():
            if isinstance(m, TernaryLinear):
                m.q_mix = q_mix

    def freeze_for_serving(self):
        for m in self.modules():
            if isinstance(m, TernaryLinear):
                m.freeze_for_serving(torch.bfloat16)
        self._serving_bf16 = True

    def forward_spans(self, tok_h: torch.Tensor, tok_mask: torch.Tensor,
                      atlas: CompoundCompetitiveProtoAtlas = None):
        u_seq = self.reader(tok_h, tok_mask)
        matched_mask, best_ev = None, None
        if atlas is not None and u_seq.size(1) > 1:
            h_ev_mean = masked_sentence_mean(tok_h[:, 1:, :, :], tok_mask[:, 1:, :])
            u_ev_mapped, matched_mask, best_ev = atlas.map_or_identity(h_ev_mean, u_seq[:, 1:, :])
            u_seq = torch.cat([u_seq[:, :1, :], u_ev_mapped], dim=1)

        gates = torch.sigmoid(self.event_gate(u_seq))
        B, S, D = u_seq.shape

        if not self.training and self._serving_bf16:
            u_bf = u_seq.to(torch.bfloat16)
            g_bf = gates.to(torch.bfloat16)
            h = torch.zeros(B, D, device=u_seq.device, dtype=torch.bfloat16)
            for s in range(S):
                us = u_bf[:, s, :]
                g_ff, v_ff = self.w_in(torch.cat([self.nh(h), us], -1)).chunk(2, -1)
                h_cand = 0.5 * h + 0.5 * self.nh(self.w_out(F.silu(g_ff) * v_ff))
                h = h_cand if s == 0 else (h + g_bf[:, s, :] * (h_cand - h))
            return h.float().unsqueeze(1), gates, matched_mask, best_ev

        h = torch.zeros(B, D, device=u_seq.device, dtype=torch.float32)
        feats = []
        for s in range(S):
            us = u_seq[:, s, :]
            g_ff, v_ff = self.w_in(torch.cat([self.nh(h), us], -1)).chunk(2, -1)
            h_cand = 0.5 * h + 0.5 * self.nh(self.w_out(F.silu(g_ff) * v_ff))
            h = h_cand if s == 0 else (h + gates[:, s, :] * (h_cand - h))
            feats.append(h)
        return torch.stack(feats, dim=1), gates, matched_mask, best_ev


class OpenSchemaTask:
    def __init__(self, tok, ev_map: dict, seed: int = 42, use_prefixes: bool = True):
        self.tok = tok
        self.ev_map = ev_map
        self.rng = np.random.default_rng(seed)
        self.use_prefixes = use_prefixes
        self.active_keys = [k for k in EVENT_NAMES if k != "noop"]

    def _gen_one(self, k_steps: int):
        st = (
            int(self.rng.integers(0, 4)),
            int(self.rng.integers(0, 3)),
            int(self.rng.integers(0, 3)),
            int(self.rng.integers(0, 3)),
        )
        init_s = (
            f"Initial state: MODE={SLOTS[0][st[0]]}, AUTH={SLOTS[1][st[1]]}, "
            f"CACHE={SLOTS[2][st[2]]}, ALERT={SLOTS[3][st[3]]}."
        )
        sents, trace, is_active, ev_seq = [init_s], [st], [1], [-1]
        for _ in range(k_steps):
            if self.rng.random() < 0.20:
                ev = "noop"
                is_active.append(0)
            else:
                ev = self.active_keys[int(self.rng.integers(0, len(self.active_keys)))]
                is_active.append(1)
            ev_seq.append(EV_TO_IDX[ev])
            st = apply_event(st, ev)
            ph = self.ev_map[ev]
            sent = ph[int(self.rng.integers(0, len(ph)))]
            if self.use_prefixes:
                sent = PROC_PREFIXES[int(self.rng.integers(0, len(PROC_PREFIXES)))] + sent
            sents.append(sent)
            trace.append(st)

        blind_sents = blind_split_sentences(" ".join(sents))
        p_ids, sent_spans = [], []
        for idx, s in enumerate(blind_sents):
            start = len(p_ids)
            chunk = self.tok.encode(s if idx == 0 else " " + s, add_special_tokens=(idx == 0))
            p_ids.extend(chunk)
            sent_spans.append((start, len(p_ids)))
        p_ids.extend(self.tok.encode(" Final 4-letter state code:", add_special_tokens=False))
        return p_ids, sent_spans, trace, is_active, ev_seq

    def sample_batch(self, batch_size: int, k_steps: int):
        p_list, sp_list, tr_list, act_list, ev_list = [], [], [], [], []
        for _ in range(batch_size):
            p, sp, tr, ac, evs = self._gen_one(k_steps)
            p_list.append(p)
            sp_list.append(sp)
            tr_list.append(tr)
            act_list.append(ac)
            ev_list.append(evs)

        pad_id = self.tok.pad_token_id
        max_p = max(len(p) for p in p_list)
        max_S = max(len(sp) for sp in sp_list)
        p_padded, attn_masks = [], []
        span_idx = np.zeros((batch_size, max_S, MAX_SENT_TOKS), dtype=np.int64)
        span_mask = np.zeros((batch_size, max_S, MAX_SENT_TOKS), dtype=np.bool_)
        for bi, (p, sp) in enumerate(zip(p_list, sp_list)):
            pad_len = max_p - len(p)
            p_padded.append([pad_id] * pad_len + p)
            attn_masks.append([0] * pad_len + [1] * len(p))
            for si, (st, en) in enumerate(sp):
                st_s, en_s = st + pad_len, en + pad_len
                length = min(en_s - st_s, MAX_SENT_TOKS)
                span_idx[bi, si, :length] = np.arange(en_s - length, en_s, dtype=np.int64)
                span_mask[bi, si, :length] = True

        return (
            torch.tensor(p_padded, dtype=torch.long),
            torch.tensor(attn_masks, dtype=torch.long),
            torch.from_numpy(span_idx),
            torch.from_numpy(span_mask),
            torch.tensor(tr_list, dtype=torch.long),
            torch.tensor(act_list, dtype=torch.float32),
            torch.tensor(ev_list, dtype=torch.long),
        )


def gather_sentence_tokens(hidden: torch.Tensor, span_idx: torch.Tensor) -> torch.Tensor:
    B, S, M = span_idx.shape
    D = hidden.size(-1)
    flat_idx = span_idx.reshape(B, S * M).unsqueeze(-1).expand(-1, -1, D)
    return torch.gather(hidden, 1, flat_idx).view(B, S, M, D)


def detect_logits_keep_kwarg(model) -> dict:
    sig = inspect.signature(model.forward).parameters
    if "logits_to_keep" in sig:
        return {"logits_to_keep": 1}
    if "num_logits_to_keep" in sig:
        return {"num_logits_to_keep": 1}
    return {}


class _StopAfterTap(Exception):
    pass


@torch.no_grad()
def extract_incontext_support_l20(base_model, tok, tap_layer: int, sentences: list, device: str):
    buf = {"h": None}

    def hook(_m, _i, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()
        raise _StopAfterTap()

    prefix_ids = tok.encode(INCONTEXT_HEADER, add_special_tokens=True)
    pref_len = len(prefix_ids)
    seqs, sent_lens = [], []
    for s in sentences:
        s_ids = tok.encode(s, add_special_tokens=False)[:MAX_SENT_TOKS]
        seqs.append(prefix_ids + s_ids)
        sent_lens.append(len(s_ids))

    max_len = max(len(x) for x in seqs)
    pad_id = tok.pad_token_id
    p_ids = torch.tensor([x + [pad_id] * (max_len - len(x)) for x in seqs], dtype=torch.long, device=device)
    p_mask = torch.tensor([[1] * len(x) + [0] * (max_len - len(x)) for x in seqs], dtype=torch.long, device=device)

    hd = base_model.model.layers[tap_layer].register_forward_hook(hook)
    try:
        base_model(input_ids=p_ids, attention_mask=p_mask, use_cache=False)
    except _StopAfterTap:
        pass
    hd.remove()

    H = buf["h"]
    B, _, D = H.shape
    h_out = torch.zeros(B, 1, MAX_SENT_TOKS, D, device=device, dtype=H.dtype)
    m_out = torch.zeros(B, 1, MAX_SENT_TOKS, device=device, dtype=torch.bool)
    means = []
    for bi, slen in enumerate(sent_lens):
        seg = H[bi, pref_len:pref_len + slen, :]
        h_out[bi, 0, :slen, :] = seg
        m_out[bi, 0, :slen] = True
        means.append(seg.float().mean(dim=0))
    return h_out, m_out, torch.stack(means, dim=0)


def train_base_and_fit_whitener(base_model, tok, tap_layer: int, device: str):
    print("\n================ STEP 1: BASE CRRC v8 + WHITENER + SLOT-0 PROTOTYPES ================")
    torch.manual_seed(42)
    np.random.seed(42)
    t0 = time.time()
    buf = {"h": None}

    def h_tap(_m, _i, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()
        raise _StopAfterTap()

    hd = base_model.model.layers[tap_layer].register_forward_hook(h_tap)
    task_ex = OpenSchemaTask(tok, BASE_EVENTS, seed=101, use_prefixes=True)
    pools, all_means = {}, []
    for k in (2, 3, 4, 5):
        xs, ms, ys, acts = [], [], [], []
        for _ in range(1024 // 64):
            p_ids, p_mask, span_idx, span_mask, trace_t, act_t, _ = task_ex.sample_batch(64, k)
            if span_idx.size(1) != k + 1:
                continue
            try:
                base_model(input_ids=p_ids.to(device), attention_mask=p_mask.to(device), use_cache=False)
            except _StopAfterTap:
                pass
            th = gather_sentence_tokens(buf["h"], span_idx.to(device))
            all_means.append(masked_sentence_mean(th[:, 1:, :, :], span_mask[:, 1:, :].to(device)).reshape(-1, th.size(-1)).float().cpu())
            xs.append(th.to(torch.float16).cpu())
            ms.append(span_mask)
            ys.append(trace_t)
            acts.append(act_t)
        pools[k] = (torch.cat(xs, 0), torch.cat(ms, 0), torch.cat(ys, 0), torch.cat(acts, 0))
    hd.remove()

    mat = torch.cat(all_means, dim=0)
    whitener = L20ZScoreWhitener(mat.mean(dim=0).to(device), mat.std(dim=0).to(device))
    base_cal_vecs = mat[:1024].to(device)

    all_base_sents = [s for ev in EVENT_NAMES for s in BASE_EVENTS[ev]]
    _, _, h_base_means = extract_incontext_support_l20(base_model, tok, tap_layer, all_base_sents, device)
    base_protos_bf16 = whitener.transform_bf16(h_base_means)
    print(f"  [Pre-extracted Base L20 spans, Whitener & 48 Slot-0 Base protos ({base_protos_bf16.numel()*2/1024:.1f} KB) in {time.time()-t0:.1f}s]")

    d_model = base_model.config.hidden_size
    core = CRRCv8FinalLRW(d_model, d_loop=320).to(device)
    opt = torch.optim.AdamW([
        {"params": core.reader.parameters(), "lr": 2.0e-3, "weight_decay": 1e-2},
        {"params": [p for n, p in core.named_parameters() if not n.startswith("reader")], "lr": 2.5e-3, "weight_decay": 1e-4},
    ])
    p1_steps = 1600
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=p1_steps, eta_min=1e-4)
    ks = (2, 3, 4, 5)
    ema, qat_start = 4.0, None
    for step in range(1, p1_steps + 1):
        core.train()
        k = ks[step % len(ks)]
        xp, mp, yp, ap = pools[k]
        idx = torch.randint(0, xp.size(0), (128,))
        xb, mb, yb, ab = xp[idx].to(device), mp[idx].to(device), yp[idx].to(device), ap[idx].to(device)
        if qat_start is None and (ema < 0.60 or step >= 450):
            qat_start = step
        core.set_q_mix(0.0 if qat_start is None else min(1.0, (step - qat_start) / 500.0))
        feats, gates, _, _ = core.forward_spans(xb, mb, atlas=None)
        loss_st = sum(
            F.cross_entropy(core.aux_heads[s_i](feats).reshape(-1, len(SLOTS[s_i])), yb[:, :, s_i].reshape(-1))
            for s_i in range(4)
        )
        loss_gate = F.binary_cross_entropy(gates[:, 1:, 0].clamp(1e-5, 1 - 1e-5), ab[:, 1:])
        loss = loss_st + 0.5 * loss_gate
        ema = 0.95 * ema + 0.05 * float(loss_st.item())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()
        sched.step()
    core.set_q_mix(1.0)
    core.eval()
    core.freeze_for_serving()
    print(f"  [Base CRRC v8 done | 4-slot aux_ema={ema:.4f} | Core frozen as real BF16]")
    return core, whitener, base_cal_vecs, base_protos_bf16


@torch.no_grad()
def build_compound_atlas(base_model, core: CRRCv8FinalLRW, whitener: L20ZScoreWhitener,
                         base_protos_bf16: torch.Tensor, base_cal_vecs: torch.Tensor,
                         tok, tap_layer: int, support_maps: list, label: str, device: str,
                         z_sharp: float = 2.0):
    core.eval()
    atlas = CompoundCompetitiveProtoAtlas(whitener, base_protos_bf16, core.d_loop, device, z_sharp=z_sharp)
    t0 = time.perf_counter()
    # Precompute Base event v_obs once
    v_obs_cache = {}
    for ev in EVENT_NAMES:
        h_b, m_b, _ = extract_incontext_support_l20(base_model, tok, tap_layer, BASE_EVENTS[ev], device)
        v_obs_cache[ev] = core.reader(h_b, m_b)[:, 0, :].mean(dim=0)

    for smap in support_maps:
        for ev_idx, ev in enumerate(EVENT_NAMES):
            _, _, h_u_mean = extract_incontext_support_l20(base_model, tok, tap_layer, [smap[ev]], device)
            atlas.write(h_u_mean[0], v_obs_cache[ev], ev_idx)
    write_ms = (time.perf_counter() - t0) * 1000.0

    _, _, ratio_b, _, _ = atlas.query_stats(base_cal_vecs)
    rb_np = ratio_b.cpu().numpy()
    cal_ratio = max(1.00, float(np.percentile(rb_np, 99) + 0.05))
    atlas.ratio_thresh = cal_ratio
    print(f"  [{label}] {len(atlas.mus)} slots ({atlas.mem_bytes_bf16()/1024:.1f} KB BF16) in {write_ms:.1f}ms "
          f"| Base ratio p99/max={np.percentile(rb_np,99):.2f}/{rb_np.max():.2f} | ratio_th={cal_ratio:.2f}, z_sharp={z_sharp:.1f}")
    return atlas


@torch.no_grad()
def eval_arm(base_model, core: CRRCv8FinalLRW, tok, tap_layer: int, device: str,
             ev_map: dict, k_steps: int, n_eval: int, batch_size: int, seed: int,
             atlas: CompoundCompetitiveProtoAtlas = None):
    core.eval()
    lk_kwargs = detect_logits_keep_kwarg(base_model)
    task = OpenSchemaTask(tok, ev_map, seed=seed, use_prefixes=True)
    batches = [task.sample_batch(batch_size, k_steps) for _ in range(n_eval // batch_size)]

    buf = {"h": None}

    def h_tap(_m, _i, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()

    hd = base_model.model.layers[tap_layer].register_forward_hook(h_tap)

    w_ids, w_mask = batches[0][0][:min(4, batch_size)].to(device), batches[0][1][:min(4, batch_size)].to(device)
    _ = base_model(input_ids=w_ids, attention_mask=w_mask, use_cache=True, **lk_kwargs)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    ev_t0, ev_t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev_c0, ev_c1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    joint_ok, slot_ok, total = 0, 0, 0
    tot_fired, tot_ev_sents, top1_ev_ok, top1_ev_tot = 0, 0, 0, 0
    noop_fp, noop_tot = 0, 0
    tot_ms, core_ms = 0.0, 0.0

    for p_ids, p_mask, span_idx, span_mask, trace_t, act_t, ev_t in batches:
        B = p_ids.size(0)
        p_ids_g, p_mask_g = p_ids.to(device), p_mask.to(device)
        span_idx_g, span_mask_g = span_idx.to(device), span_mask.to(device)

        ev_t0.record()
        _ = base_model(input_ids=p_ids_g, attention_mask=p_mask_g, use_cache=True, **lk_kwargs)

        ev_c0.record()
        tok_h = gather_sentence_tokens(buf["h"], span_idx_g)
        feats, gates, matched_mask, best_ev = core.forward_spans(tok_h, span_mask_g, atlas=atlas)
        preds = [core.aux_heads[s_i](feats[:, -1, :]).argmax(dim=-1) for s_i in range(4)]
        ev_c1.record()
        ev_t1.record()
        torch.cuda.synchronize()
        tot_ms += ev_t0.elapsed_time(ev_t1)
        core_ms += ev_c0.elapsed_time(ev_c1)

        if matched_mask is not None:
            tot_fired += int(matched_mask.sum().item())
            tot_ev_sents += int(matched_mask.numel())
        if best_ev is not None and best_ev.size(1) == ev_t.size(1) - 1:
            top1_ev_ok += int((best_ev.cpu() == ev_t[:, 1:]).sum().item())
            top1_ev_tot += int(best_ev.numel())

        pred_mat = torch.stack(preds, dim=1).cpu()
        eq = (pred_mat == trace_t[:, -1, :])
        joint_ok += int(eq.all(dim=1).sum().item())
        slot_ok += int(eq.sum().item())
        total += B

        if gates.size(1) == act_t.size(1):
            g_ev = gates[:, 1:, 0].cpu()
            is_noop = (act_t[:, 1:] < 0.5)
            noop_fp += int((g_ev[is_noop] > 0.5).sum().item())
            noop_tot += int(is_noop.sum().item())

    hd.remove()
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    return {
        "em": 100.0 * joint_ok / total,
        "slot": 100.0 * slot_ok / (total * 4),
        "ms_per_q": tot_ms / total,
        "core_pct": 100.0 * core_ms / max(tot_ms, 1e-6),
        "fire_pct": 100.0 * tot_fired / max(tot_ev_sents, 1),
        "top1_ev": 100.0 * top1_ev_ok / max(top1_ev_tot, 1) if top1_ev_tot > 0 else 0.0,
        "noop_fpr": 100.0 * noop_fp / max(noop_tot, 1),
        "peak_gb": peak_gb,
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== CRRC Stage 7g: Compound Gate & Multi-Domain Coexistence | device={device} ===")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    tap_layer = int(0.71 * len(base_model.model.layers))
    core, whitener, base_cal_vecs, base_protos_bf16 = train_base_and_fit_whitener(base_model, tok, tap_layer, device)

    print("\n================ STEP 2: SINGLE- & MULTI-DOMAIN COMPOUND ATLAS (0-BACKPROP) ================")
    atlas_r = build_compound_atlas(base_model, core, whitener, base_protos_bf16, base_cal_vecs, tok, tap_layer,
                                   [UNSEEN_REACTOR_SUPPORT], "Reactor (12-Slot)", device, z_sharp=2.0)
    atlas_e = build_compound_atlas(base_model, core, whitener, base_protos_bf16, base_cal_vecs, tok, tap_layer,
                                   [UNSEEN_ESCROW_SUPPORT], "Escrow (12-Slot)", device, z_sharp=2.0)
    atlas_m = build_compound_atlas(base_model, core, whitener, base_protos_bf16, base_cal_vecs, tok, tap_layer,
                                   [UNSEEN_REACTOR_SUPPORT, UNSEEN_ESCROW_SUPPORT], "Multi-Domain (24-Slot)", device, z_sharp=2.0)

    rows = [
        ("Base (K=8, No LRW)",               BASE_EVENTS,         8,  128, 16, 801, None),
        ("Base (K=8, +Multi 24-Slot)",       BASE_EVENTS,         8,  128, 16, 801, atlas_m),
        ("Reactor (K=8, CRRC Only)",         UNSEEN_REACTOR_TEST, 8,  128, 16, 802, None),
        ("Reactor (K=8, Single 12-Slot)",    UNSEEN_REACTOR_TEST, 8,  128, 16, 802, atlas_r),
        ("Reactor (K=8, Multi 24-Slot)",     UNSEEN_REACTOR_TEST, 8,  128, 16, 802, atlas_m),
        ("Reactor (K=32, CRRC Only)",        UNSEEN_REACTOR_TEST, 32,  64, 16, 803, None),
        ("Reactor (K=32, Single 12-Slot)",   UNSEEN_REACTOR_TEST, 32,  64, 16, 803, atlas_r),
        ("Reactor (K=32, Multi 24-Slot)",    UNSEEN_REACTOR_TEST, 32,  64, 16, 803, atlas_m),
        ("Escrow (K=8, CRRC Only)",          UNSEEN_ESCROW_TEST,  8,  128, 16, 805, None),
        ("Escrow (K=8, Single 12-Slot)",     UNSEEN_ESCROW_TEST,  8,  128, 16, 805, atlas_e),
        ("Escrow (K=8, Multi 24-Slot)",      UNSEEN_ESCROW_TEST,  8,  128, 16, 805, atlas_m),
        ("Escrow (K=32, CRRC Only)",         UNSEEN_ESCROW_TEST,  32,  64, 16, 806, None),
        ("Escrow (K=32, Single 12-Slot)",    UNSEEN_ESCROW_TEST,  32,  64, 16, 806, atlas_e),
        ("Escrow (K=32, Multi 24-Slot)",     UNSEEN_ESCROW_TEST,  32,  64, 16, 806, atlas_m),
    ]

    print(f"\n  {'Benchmark / Arm':<34} | {'Joint EM':>8} {'Slot':>6} | {'Fire%':>6} {'Top1Ev':>6} | {'Tot ms':>7} {'Core%':>6} | {'FPR':>5}")
    print("  " + "-" * 98)
    res_map = {}
    for lbl, emap, k, n, bs, sd, atl in rows:
        r = eval_arm(base_model, core, tok, tap_layer, device, emap, k, n, bs, sd, atlas=atl)
        res_map[lbl] = r
        print(f"  {lbl:<34} | {r['em']:7.1f}% {r['slot']:5.1f}% | {r['fire_pct']:5.1f}% {r['top1_ev']:5.1f}% | "
              f"{r['ms_per_q']:6.1f}m {r['core_pct']:5.2f}% | {r['noop_fpr']:4.1f}%")

    print("\n================ STAGE 7g FINAL 5/5 VERDICT ================")
    base_drop = res_map["Base (K=8, No LRW)"]["em"] - res_map["Base (K=8, +Multi 24-Slot)"]["em"]
    r_g8 = res_map["Reactor (K=8, Single 12-Slot)"]["em"] - res_map["Reactor (K=8, CRRC Only)"]["em"]
    e_g8 = res_map["Escrow (K=8, Single 12-Slot)"]["em"] - res_map["Escrow (K=8, CRRC Only)"]["em"]
    rm_g8 = res_map["Reactor (K=8, Multi 24-Slot)"]["em"] - res_map["Reactor (K=8, CRRC Only)"]["em"]
    em_g8 = res_map["Escrow (K=8, Multi 24-Slot)"]["em"] - res_map["Escrow (K=8, CRRC Only)"]["em"]
    max_core = max(
        res_map["Reactor (K=32, Single 12-Slot)"]["core_pct"],
        res_map["Escrow (K=32, Single 12-Slot)"]["core_pct"],
        res_map["Reactor (K=32, Multi 24-Slot)"]["core_pct"],
        res_map["Escrow (K=32, Multi 24-Slot)"]["core_pct"],
    )
    max_fpr_single = max(
        res_map["Reactor (K=32, Single 12-Slot)"]["noop_fpr"],
        res_map["Escrow (K=32, Single 12-Slot)"]["noop_fpr"],
    )
    max_fpr_multi = max(
        res_map["Reactor (K=32, Multi 24-Slot)"]["noop_fpr"],
        res_map["Escrow (K=32, Multi 24-Slot)"]["noop_fpr"],
    )

    print(f"  1. Base Forgetting (Multi 24-Slot): {base_drop:+.2f}%p -> {'PASS' if base_drop <= 0.5 else 'KILL'}")
    print(f"  2. Single-Domain Gain (K=8)       : Reactor {r_g8:+.1f}%p | Escrow {e_g8:+.1f}%p (>= +20%p) -> {'PASS' if min(r_g8, e_g8) >= 20.0 else 'KILL'}")
    print(f"  3. Multi-Domain 24-Slot Gain (K=8): Reactor {rm_g8:+.1f}%p | Escrow {em_g8:+.1f}%p (>= +20%p) -> {'PASS' if min(rm_g8, em_g8) >= 20.0 else 'KILL'}")
    print(f"  4. Core+LRW Overhead @ K=32       : {max_core:.2f}% (<= 3.0%) -> {'PASS' if max_core <= 3.0 else 'KILL'}")
    print(f"  5. No-Op FPR @ K=32 (Single/Multi): {max_fpr_single:.2f}% / {max_fpr_multi:.2f}% (<= 5.0%) -> {'PASS' if max(max_fpr_single, max_fpr_multi) <= 5.0 else 'KILL'}")


if __name__ == "__main__":
    main()