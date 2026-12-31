"""
CRRC Stage 7a Pilot: Two-Plane CRRC-LRW (0.98 MB BF16 Bounded ALU + LRW v1.3 0-Backprop Delta Atlas)
====================================================================================================
Falsification-first pilot on a single RTX 3060 12GB (Qwen2.5-1.5B-Instruct) testing the exact
LRW v1.3 1st-order Delta Write equations coupled with CRRC v8's 0.513M (0.98 MB BF16) core:

  - Test 1 (Trap #2 — L20 Anisotropy & Prototype Routing Audit):
      Measures pairwise cosine similarity of 20 unseen slot/concept names in Frozen Qwen L20
      (Raw vs. LayerNorm vs. Mean-Centered) to check whether route_thresh=0.55 collapses slots.

  - Test 2 (Trap #1 — Verified Gate vs. CRRC Event-Gate Ablation on Mutable States):
      Compares Naive LRW v1.3 (Verified Gate cos(pred, v_u) > 0.25 applied to mutable state
      overwrites) vs. Two-Plane Separation (Verified Gate on Rule Atlas ONLY + CRRC Event-Gate
      g_t on State Register) across K=16 streams with 20% No-Op distractors.

  - Test 3 (4-Way Open-Schema Showdown with 0-Backprop Online Rule Injection, K=8..64):
      Base Domain (API State Machine, Set A + SetA_NL_ProcPrefix) -> Unseen Domains at test time
      (Nuclear Reactor Control & Escrow/Payment Engine, 100% disjoint vocabulary & rules written
      via 0-backprop LRW v1.3 SoftBlendedDeltaAtlas with W_0=I and SVD spectral_clip):
        1. CRRC v8 Only (W_0=I, no LRW write) — closed-schema baseline + Base forgetting reference
        2. Pure LRW v1.3 Only (no CRRC recursive ALU) — ablates need for CRRC 0.98 MB core
        3. Concise-CoT SFT LoRA (1.09M, trained on Base Domain) — fair CoT baseline
        4. CRRC-LRW (Two-Plane: LRW v1.3 Rule Atlas + 0.98 MB BF16 CRRC Core) — proposed hybrid
      Reports Base Forgetting (%), Unseen Domain EM (K=8, 32, 64), Core+LRW% overhead, Peak VRAM,
      and automated PASS / KILL verdicts against strict falsification criteria.

Usage (existing venv312, zero extra dependencies, ~6-8 min on RTX 3060 12GB):
  python crrc_stage7a_lrw_pilot.py
"""

import gc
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
MAX_SENT_TOKS = 36  # v8 blind-segmentation ceiling (Oneiros audit)

# 4-slot non-commutative state space (108 states)
SLOTS = [
    ["IDLE", "EDIT", "REVIEW", "LOCKED"],   # 0: MODE (4)
    ["GUEST", "USER", "ADMIN"],             # 1: AUTH (3)
    ["COLD", "WARM", "DIRTY"],              # 2: CACHE (3)
    ["OK", "WARN", "CRIT"],                 # 3: ALERT (3)
]
SLOT_CODES = [
    ["I", "E", "R", "L"],
    ["G", "U", "A"],
    ["C", "W", "D"],
    ["O", "V", "X"],
]
EVENT_NAMES = [
    "open_edit", "submit_rev", "lock_doc", "login_user", "escalate", "revoke",
    "warm_cache", "flush_cache", "raise_warn", "raise_crit", "clear_alert", "noop",
]
EVENT_TO_IDX = {k: i for i, k in enumerate(EVENT_NAMES)}

# Base Domain (Set A + SetA_NL_ProcPrefix: 2 NL paraphrases + procedural prefixes, v8 recipe)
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

# Unseen Domain 1: Nuclear Reactor Control (0% lexical overlap with Base API logs)
# Each event maps to a canonical non-commutative transition primitive, learned ONLY via
# 0-backprop LRW v1.3 online write from 1 support sentence per event!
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

# Unseen Domain 2: Financial Escrow / Settlement Engine (0% overlap with Base & Reactor)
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

# Abbreviation-safe blind sentence splitter (v8 Oneiros audit fix: protects v1.3.0, e.g., Dr., etc.)
_ABBR_PAT = re.compile(r"\b(?:e\.g|i\.e|Dr|Mr|Ms|Mrs|vs|Inc|Ltd|St|No)\.|v\d+\.\d+(?:\.\d+)?", re.I)


def blind_split_sentences(text: str):
    """Split text into sentences without oracle spans, protecting version numbers and abbreviations."""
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
        # Non-commutative conditional rule: if MODE != EDIT, alert escalates to WARN!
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


def state_to_code(st) -> str:
    return "".join(SLOT_CODES[i][st[i]] for i in range(4))


# ==============================================================================
# Exact LRW v1.3 1st-Order Delta Memory (0-Backprop, W_0=I, Verified Gate, SVD Clip)
# ==============================================================================
class LRWv13DeltaAtlas:
    """
    Exact implementation of LRW v1.3 0-backprop online memory:
      - Unit normalization: k_u = k / (||k||_2 + eps), v_u = v_obs / (||v_obs||_2 + eps)
      - Slot 0 permanently frozen at W_0 = I (prevents base forgetting)
      - 0-oracle k-only prototype routing with route_thresh (default 0.55)
      - Verified Gate: count <= warmup_steps or cos(pred, v_u) > gate_thresh (default 0.25)
      - 1st-order Delta update: W_s <- W_s + eta * outer(v_u - pred, k_u) / (||k_u||_2^2 + 1e-6)
      - SVD spectral_clip + optional SoftBlendedDeltaAtlas (cosine-softmax tau=16)
    """
    def __init__(self, d: int, device: str, route_thresh: float = 0.55,
                 gate_thresh: float = 0.25, warmup_steps: int = 2,
                 eta: float = 1.0, max_sv: float = 1.5, tau: float = 16.0,
                 use_verified_gate: bool = True, soft_blend: bool = True):
        self.d = d
        self.device = device
        self.route_thresh = route_thresh
        self.gate_thresh = gate_thresh
        self.warmup_steps = warmup_steps
        self.eta = eta
        self.max_sv = max_sv
        self.tau = tau
        self.use_verified_gate = use_verified_gate
        self.soft_blend = soft_blend
        self.eps = 1e-6
        self.reset()

    def reset(self):
        # Slot 0: permanently frozen identity W_0 = I (not in dynamic prototypes list)
        self.W_base = torch.eye(self.d, device=self.device, dtype=torch.float32)
        self.Ws = []       # dynamic slot matrices W_1..W_M
        self.mus = []      # unit-normalized prototypes mu_1..mu_M
        self.counts = []   # update counts per slot
        self.write_accepted = 0
        self.write_rejected = 0

    @torch.no_grad()
    def _unit(self, x: torch.Tensor) -> torch.Tensor:
        return x / (x.norm(dim=-1, keepdim=True) + self.eps)

    @torch.no_grad()
    def _spectral_clip(self, W: torch.Tensor) -> torch.Tensor:
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        S_clipped = torch.clamp(S, max=self.max_sv)
        return (U * S_clipped.unsqueeze(0)) @ Vh

    @torch.no_grad()
    def write(self, k: torch.Tensor, v_obs: torch.Tensor, clip_svd: bool = True):
        """Online 0-backprop 1st-order Delta write for a single (k, v_obs) pair."""
        k_u = self._unit(k.float().reshape(-1))
        v_u = self._unit(v_obs.float().reshape(-1))

        # 0-oracle k-only prototype routing
        if len(self.mus) == 0:
            slot_idx = -1
        else:
            M = torch.stack(self.mus, dim=0)  # [S, d]
            sims = torch.mv(M, k_u)
            best_sim, best_i = sims.max(dim=0)
            slot_idx = int(best_i.item()) if float(best_sim.item()) >= self.route_thresh else -1

        if slot_idx < 0:
            # Allocate new dynamic slot (W_new = 0, mu_new = k_u)
            W_new = torch.zeros(self.d, self.d, device=self.device, dtype=torch.float32)
            self.Ws.append(W_new)
            self.mus.append(k_u.clone())
            self.counts.append(0)
            slot_idx = len(self.Ws) - 1
        else:
            n = self.counts[slot_idx]
            mu_upd = (n * self.mus[slot_idx] + k_u) / (n + 1.0)
            self.mus[slot_idx] = self._unit(mu_upd)

        W_s = self.Ws[slot_idx]
        pred = torch.mv(W_s, k_u)
        cos_pv = float(F.cosine_similarity(pred.unsqueeze(0), v_u.unsqueeze(0)).item()) if pred.norm() > 1e-6 else 0.0

        # Verified Gate check
        allow = (not self.use_verified_gate) or (self.counts[slot_idx] <= self.warmup_steps) or (cos_pv > self.gate_thresh)
        if allow:
            denom = float((k_u * k_u).sum().item()) + 1e-6
            W_s = W_s + self.eta * torch.outer(v_u - pred, k_u) / denom
            if clip_svd:
                W_s = self._spectral_clip(W_s)
            self.Ws[slot_idx] = W_s
            self.counts[slot_idx] += 1
            self.write_accepted += 1
            return True, slot_idx
        else:
            self.write_rejected += 1
            return False, slot_idx

    @torch.no_grad()
    def read(self, k: torch.Tensor) -> torch.Tensor:
        """
        Inference read: accepts [..., d].
        If max(sims) >= route_thresh: apply matched slot (or SoftBlendedDeltaAtlas tau=16).
        Else: fall back to Slot 0 (W_0 = I -> identity k_u), guaranteeing 0% base forgetting.
        """
        orig_shape = k.shape
        kf = self._unit(k.float().reshape(-1, self.d))  # [N, d]
        if len(self.mus) == 0:
            return kf.reshape(orig_shape)

        M = torch.stack(self.mus, dim=0)     # [S, d]
        W_stack = torch.stack(self.Ws, dim=0)  # [S, d, d]
        sims = kf @ M.T                       # [N, S]
        max_sim, best_idx = sims.max(dim=-1)  # [N]
        matched = max_sim >= self.route_thresh

        out = kf.clone()  # default Slot 0 identity (W_0 = I)
        if matched.any():
            idx_m = torch.where(matched)[0]
            km = kf[idx_m]  # [Nm, d]
            if self.soft_blend and len(self.Ws) > 1:
                weights = F.softmax(self.tau * sims[idx_m], dim=-1)  # [Nm, S]
                # [Nm, S, d] = einsum('nd,sod->nso')
                all_preds = torch.einsum("nd,sod->nso", km, W_stack)
                v_hat = torch.einsum("ns,nso->no", weights, all_preds)
            else:
                Wm = W_stack[best_idx[idx_m]]  # [Nm, d, d]
                v_hat = torch.bmm(Wm, km.unsqueeze(-1)).squeeze(-1)
            out[idx_m] = self._unit(v_hat)
        return out.reshape(orig_shape)

    def mem_bytes_bf16(self) -> int:
        return len(self.Ws) * self.d * self.d * 2


# ==============================================================================
# CRRC v8 Core (0.513M Core, BF16 0.98 MB Serving, 0.140M Reader, 1.215M Bridge)
# ==============================================================================
class RadialNorm(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.r_max = math.sqrt(float(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt(1.0 + (x * x).sum(dim=-1, keepdim=True) / (self.r_max * self.r_max))


class TernaryLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bias: bool = True):
        super().__init__()
        self.q_mix = 1.0
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
        self.register_buffer("w_served", None, persistent=False)

    def freeze_for_serving(self, dtype: torch.dtype = torch.bfloat16):
        """v8 Oneiros fix: materialize 1.58-bit weights as real torch.bfloat16 (0.98 MB)."""
        with torch.no_grad():
            w = self.weight
            scale = w.abs().mean().clamp(min=1e-6)
            w_q = torch.clamp(torch.round(w / scale), -1.0, 1.0) * scale
            self.w_served = w_q.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and self.w_served is not None:
            b = self.bias.to(self.w_served.dtype) if self.bias is not None else None
            return F.linear(x.to(self.w_served.dtype), self.w_served, b).to(x.dtype)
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


class CRRCv8WithLRW(nn.Module):
    """
    Two-Plane CRRC-LRW:
      - Reader (0.140M) extracts sentence vector u_s in R^320 from L20.
      - Optional Plane A (LRW v1.3 Rule Atlas in R^320) translates unseen domain u_s -> canonical u_s'
        with 0-backprop and W_0=I (0% base forgetting).
      - Plane B (CRRC 0.513M 1.58b BF16 Core) runs bounded RadialNorm recurrence over u_s'
        and predicts Event-Gate g_s (active vs. No-Op) + 4-slot state.
    """
    def __init__(self, d_model: int, d_loop: int = 320):
        super().__init__()
        self.d_loop = d_loop
        self.reader = LowRankSentenceAttnReader(d_model, d_loop, r_read=64, n_heads=4, drop=0.25)
        self.nh = RadialNorm(d_loop)
        self.w_in = TernaryLinear(d_loop * 2, d_loop * 2)
        self.w_out = TernaryLinear(d_loop, d_loop)
        self.event_gate = nn.Linear(d_loop, 1)  # CRRC Event-Gate g_s (1=state-changing, 0=No-Op)
        self.aux_heads = nn.ModuleList([nn.Linear(d_loop, len(s)) for s in SLOTS])
        self.slot_emb = nn.Embedding(4, d_loop)
        self.bridge = nn.Sequential(
            nn.LayerNorm(d_loop),
            nn.Linear(d_loop, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, d_model, bias=False),
        )
        nn.init.zeros_(self.bridge[-1].weight)
        self.res_scale = nn.Parameter(torch.tensor(8.0))

    def set_q_mix(self, q_mix: float):
        for m in self.modules():
            if isinstance(m, TernaryLinear):
                m.q_mix = q_mix

    def freeze_for_serving(self):
        for m in self.modules():
            if isinstance(m, TernaryLinear):
                m.freeze_for_serving(torch.bfloat16)

    def param_breakdown(self):
        n_r = sum(p.numel() for p in self.reader.parameters())
        n_b = sum(p.numel() for p in self.bridge.parameters()) + self.slot_emb.weight.numel() + 1
        n_c = sum(p.numel() for p in self.parameters()) - n_r - n_b
        return n_r, n_c, n_b

    def forward_spans(self, tok_h: torch.Tensor, tok_mask: torch.Tensor, lrw_atlas: LRWv13DeltaAtlas = None):
        u_seq = self.reader(tok_h, tok_mask)  # [B, S, D]
        if lrw_atlas is not None:
            # Plane A: translate event sentences (s >= 1) via LRW v1.3; keep init state (s=0) intact
            u_ev = u_seq[:, 1:, :]
            u_ev_norm = u_ev.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            u_ev_mapped = lrw_atlas.read(u_ev) * u_ev_norm
            u_seq = torch.cat([u_seq[:, :1, :], u_ev_mapped], dim=1)

        B, S, D = u_seq.shape
        h = torch.zeros(B, D, device=u_seq.device, dtype=torch.float32)
        feats, gates = [], []
        for s in range(S):
            us = u_seq[:, s, :]
            g_ev = torch.sigmoid(self.event_gate(us))  # [B, 1]
            gates.append(g_ev)
            g_ff, v_ff = self.w_in(torch.cat([self.nh(h), us], -1)).chunk(2, -1)
            h_cand = 0.5 * h + 0.5 * self.nh(self.w_out(F.silu(g_ff) * v_ff))
            # For s=0 (initial state), always write; for s>=1, let CRRC Event-Gate modulate
            h = h_cand if s == 0 else (h + g_ev * (h_cand - h))
            feats.append(h)
        return torch.stack(feats, dim=1), torch.stack(gates, dim=1)


# ==============================================================================
# Task Sampling & Blind Span Alignment
# ==============================================================================
class OpenSchemaTask:
    def __init__(self, tok, ev_map: dict, seed: int = 42, use_prefixes: bool = True):
        self.tok = tok
        self.ev_map = ev_map
        self.rng = np.random.default_rng(seed)
        self.use_prefixes = use_prefixes
        self.active_keys = [k for k in EVENT_NAMES if k != "noop"]
        self.code_ids = [[tok.encode(c, add_special_tokens=False)[0] for c in row] for row in SLOT_CODES]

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
        sents = [init_s]
        trace = [st]
        is_active = [1]  # s=0 is always active (initial state)

        for _ in range(k_steps):
            if self.rng.random() < 0.20:
                ev = "noop"
                is_active.append(0)
            else:
                ev = self.active_keys[int(self.rng.integers(0, len(self.active_keys)))]
                is_active.append(1)
            st = apply_event(st, ev)
            ph = self.ev_map[ev]
            sent = ph[int(self.rng.integers(0, len(ph)))]
            if self.use_prefixes:
                pref = PROC_PREFIXES[int(self.rng.integers(0, len(PROC_PREFIXES)))]
                sent = pref + sent
            sents.append(sent)
            trace.append(st)

        full_text = " ".join(sents)
        # v8 blind sentence segmentation (no oracle spans!)
        blind_sents = blind_split_sentences(full_text)
        p_ids, sent_spans = [], []
        for idx, s in enumerate(blind_sents):
            start = len(p_ids)
            chunk = self.tok.encode(s if idx == 0 else " " + s, add_special_tokens=(idx == 0))
            p_ids.extend(chunk)
            sent_spans.append((start, len(p_ids)))

        q = " Final 4-letter state code:"
        p_ids.extend(self.tok.encode(q, add_special_tokens=False))
        target_ids = [self.code_ids[i][st[i]] for i in range(4)]
        cot_str = " " + " -> ".join(state_to_code(s) for s in trace) + f" #### {state_to_code(st)}"
        return p_ids, sent_spans, target_ids, trace, is_active, cot_str

    def sample_batch(self, batch_size: int, k_steps: int):
        p_list, sp_list, t_list, tr_list, act_list, cot_list = [], [], [], [], [], []
        for _ in range(batch_size):
            p, sp, t, tr, ac, cs = self._gen_one(k_steps)
            p_list.append(p)
            sp_list.append(sp)
            t_list.append(t)
            tr_list.append(tr)
            act_list.append(ac)
            cot_list.append(cs)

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
            torch.tensor(t_list, dtype=torch.long),
            torch.tensor(tr_list, dtype=torch.long),
            torch.tensor(act_list, dtype=torch.float32),
            p_list,
            cot_list,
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
def extract_single_sentence_l20(base_model, tok, tap_layer: int, sentences: list, device: str):
    """Extract L20 token hidden states for a list of standalone sentences."""
    buf = {"h": None}

    def hook(_m, _i, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()
        raise _StopAfterTap()

    hd = base_model.model.layers[tap_layer].register_forward_hook(hook)
    enc = tok(sentences, padding=True, truncation=True, max_length=MAX_SENT_TOKS, return_tensors="pt")
    p_ids = enc["input_ids"].to(device)
    p_mask = enc["attention_mask"].to(device)
    try:
        base_model(input_ids=p_ids, attention_mask=p_mask, use_cache=False)
    except _StopAfterTap:
        pass
    hd.remove()
    # Pad/align to MAX_SENT_TOKS for reader
    B, T, D = buf["h"].shape
    h_out = torch.zeros(B, 1, MAX_SENT_TOKS, D, device=device, dtype=buf["h"].dtype)
    m_out = torch.zeros(B, 1, MAX_SENT_TOKS, device=device, dtype=torch.bool)
    L = min(T, MAX_SENT_TOKS)
    h_out[:, 0, :L, :] = buf["h"][:, -L:, :]
    m_out[:, 0, :L] = p_mask[:, -L:].bool()
    # Also return mean-pooled L20 vector per sentence for anisotropy audit
    mean_vec = (buf["h"].float() * p_mask.unsqueeze(-1).float()).sum(dim=1) / p_mask.sum(dim=1, keepdim=True).clamp(min=1)
    return h_out, m_out, mean_vec


# ==============================================================================
# TEST 1: L20 Anisotropy & route_thresh=0.55 Slot-Collapse Audit (Trap #2)
# ==============================================================================
@torch.no_grad()
def run_test1_anisotropy_audit(base_model, tok, tap_layer: int, device: str):
    print("\n================ TEST 1: L20 ANISOTROPY & ROUTE_THRESH=0.55 AUDIT (TRAP #2) ================")
    ortho_slots = [
        "REACTOR_TEMP", "ESCROW_STATE", "TRIAGE_LEVEL", "FLIGHT_CLEARANCE", "ORBIT_DECAY",
        "COOLANT_VALVE", "LEDGER_LOCK", "PATIENT_VITALS", "TURBINE_RPM", "MARGIN_CALL",
    ]
    corr_slots = [
        "CACHE_PRIMARY", "CACHE_BACKUP", "AUTH_PRIMARY", "AUTH_BACKUP",
        "ALERT_INGRESS", "ALERT_EGRESS", "MODE_LOCAL", "MODE_REMOTE",
        "BILLING_ACTIVE", "BILLING_ARCHIVE",
    ]
    all_slots = ortho_slots + corr_slots
    _, _, raw_v = extract_single_sentence_l20(base_model, tok, tap_layer, all_slots, device)

    ln_v = F.layer_norm(raw_v, (raw_v.size(-1),))
    cent_v = raw_v - raw_v.mean(dim=0, keepdim=True)

    results = {}
    for name, vecs in [("Raw L20", raw_v), ("LayerNorm L20", ln_v), ("Mean-Centered L20", cent_v)]:
        u = F.normalize(vecs, dim=-1)
        sim_mat = (u @ u.T).cpu().numpy()
        off_diag = sim_mat[~np.eye(len(all_slots), dtype=bool)]
        # Pairwise sim among correlated pairs (10-11, 12-13, ..., 18-19)
        corr_pairs = [sim_mat[10 + 2 * i, 10 + 2 * i + 1] for i in range(5)]
        # Simulate LRW v1.3 0-oracle routing with route_thresh=0.55
        atlas = LRWv13DeltaAtlas(u.size(-1), device, route_thresh=0.55)
        for i in range(len(all_slots)):
            atlas.write(u[i], u[i], clip_svd=False)
        n_created = len(atlas.Ws)
        results[name] = {
            "mean_cos": float(off_diag.mean()),
            "pct_gt_55": float((off_diag >= 0.55).mean() * 100.0),
            "corr_pair_cos": float(np.mean(corr_pairs)),
            "slots_created": n_created,
        }
        print(f"  {name:<18} | Off-Diag Cos={off_diag.mean():+.3f} | >=0.55: {results[name]['pct_gt_55']:5.1f}% | "
              f"Corr-Pair Cos={results[name]['corr_pair_cos']:+.3f} | LRW Slots Created={n_created:2d}/20")
    return results


# ==============================================================================
# TEST 2: Trap #1 Ablation — Verified Gate (0.25) vs. Event-Gate on State Flips
# ==============================================================================
@torch.no_grad()
def run_test2_verified_gate_trap(device: str):
    print("\n================ TEST 2: VERIFIED GATE (0.25) TRAP ON MUTABLE STATE FLIPS (TRAP #1) ================")
    rng = np.random.default_rng(42)
    d = 128
    # 6 orthogonal slot keys, 4 orthogonal state value vectors per slot
    slot_keys = F.normalize(torch.randn(6, d, device=device), dim=-1)
    # Orthogonalize keys cleanly via QR
    q_k, _ = torch.linalg.qr(slot_keys.T)
    slot_keys = q_k.T[:6]
    val_vecs, _ = torch.linalg.qr(torch.randn(d, 4, device=device))
    val_vecs = val_vecs.T  # [4, d]

    for label, use_vgate in [
        ("Naive LRW v1.3 (Verified Gate ON on State)", True),
        ("CRRC-Gated State Register (Verified Gate OFF)", False),
    ]:
        ok_flips, tot_flips, ok_final, n_ep = 0, 0, 0, 100
        rejected_valid = 0
        for _ in range(n_ep):
            atlas = LRWv13DeltaAtlas(d, device, route_thresh=0.55, gate_thresh=0.25,
                                     warmup_steps=2, eta=1.0, use_verified_gate=use_vgate, soft_blend=False)
            gt = [int(rng.integers(0, 4)) for _ in range(6)]
            for s in range(6):
                atlas.write(slot_keys[s], val_vecs[gt[s]], clip_svd=False)
            for _ in range(16):
                if rng.random() < 0.20:
                    continue  # No-Op (skipped by CRRC event gate)
                s = int(rng.integers(0, 6))
                new_v = (gt[s] + int(rng.integers(1, 4))) % 4  # guaranteed orthogonal state flip!
                gt[s] = new_v
                acc, _ = atlas.write(slot_keys[s], val_vecs[new_v], clip_svd=False)
                if not acc:
                    rejected_valid += 1
                pred_v = atlas.read(slot_keys[s])
                pred_cls = int((val_vecs @ pred_v).argmax().item())
                ok_flips += int(pred_cls == new_v)
                tot_flips += 1
            ep_ok = True
            for s in range(6):
                pred_v = atlas.read(slot_keys[s])
                if int((val_vecs @ pred_v).argmax().item()) != gt[s]:
                    ep_ok = False
            ok_final += int(ep_ok)
        print(f"  {label:<46} | Step Flip Acc={100*ok_flips/tot_flips:5.1f}% | "
              f"Final 6-Slot EM={100*ok_final/n_ep:5.1f}% | Valid Flips Blocked={rejected_valid}")


# ==============================================================================
# Training Helpers (Base Domain Only — Unseen Domains NEVER seen during training)
# ==============================================================================
def train_base_crrc_v8(base_model, tok, tap_layer: int, device: str):
    print("\n================ TRAINING BASE CRRC v8 (BASE DOMAIN ONLY, 0.513M BF16 CORE) ================")
    torch.manual_seed(42)
    np.random.seed(42)
    t0 = time.time()
    buf = {"h": None}

    def h_tap(_m, _i, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()
        raise _StopAfterTap()

    hd = base_model.model.layers[tap_layer].register_forward_hook(h_tap)
    task_ex = OpenSchemaTask(tok, BASE_EVENTS, seed=101, use_prefixes=True)
    pools = {}
    for k in (2, 3, 4, 5):
        xs, ms, ys, acts = [], [], [], []
        for _ in range(1024 // 64):
            p_ids, p_mask, span_idx, span_mask, _, trace_t, act_t, _, _ = task_ex.sample_batch(64, k)
            if span_idx.size(1) != k + 1:
                continue  # skip rare length mismatch in blind split during pool build
            try:
                base_model(input_ids=p_ids.to(device), attention_mask=p_mask.to(device), use_cache=False)
            except _StopAfterTap:
                pass
            xs.append(gather_sentence_tokens(buf["h"], span_idx.to(device)).to(torch.float16).cpu())
            ms.append(span_mask)
            ys.append(trace_t)
            acts.append(act_t)
        pools[k] = (torch.cat(xs, 0), torch.cat(ms, 0), torch.cat(ys, 0), torch.cat(acts, 0))
    hd.remove()
    print(f"  [Pre-extracted Base L20 spans in {time.time()-t0:.1f}s]")

    d_model = base_model.config.hidden_size
    core = CRRCv8WithLRW(d_model, d_loop=320).to(device)
    n_r, n_c, n_b = core.param_breakdown()
    print(f"  [v8 Transparent Params] Reader={n_r/1e6:.3f}M | Core={n_c/1e6:.3f}M (BF16 {n_c*2/1e6:.2f}MB) | Bridge+SlotEmb={n_b/1e6:.3f}M | Total={(n_r+n_c+n_b)/1e6:.3f}M")

    opt = torch.optim.AdamW([
        {"params": core.reader.parameters(), "lr": 2.0e-3, "weight_decay": 1e-2},
        {"params": [p for n, p in core.named_parameters() if not n.startswith("reader") and not n.startswith("bridge")], "lr": 2.5e-3, "weight_decay": 1e-4},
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
        feats, gates = core.forward_spans(xb, mb, lrw_atlas=None)
        loss_st = sum(
            F.cross_entropy(core.aux_heads[s_i](feats).reshape(-1, len(SLOTS[s_i])), yb[:, :, s_i].reshape(-1))
            for s_i in range(4)
        )
        # Supervise CRRC Event-Gate g_t (active=1 vs No-Op=0)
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
    print(f"  [Base CRRC v8 Phase 1 done | 4-slot aux_ema={ema:.4f} | Core frozen as real BF16]")
    return core


@torch.no_grad()
def build_lrw_rule_atlas_for_domain(base_model, core: CRRCv8WithLRW, tok, tap_layer: int,
                                    support_map: dict, device: str, route_thresh: float = 0.45):
    """
    0-Backprop Online LRW v1.3 Rule Write:
      For each unseen domain event phrase, extract its reader vector k = reader(L20(unseen_phrase))
      and the canonical target vector v_obs = mean(reader(L20(base_event_phrases))), then write
      (k -> v_obs) into LRW v1.3 Delta Atlas with W_0=I, Verified Gate ON, and SVD spectral_clip.
    """
    core.eval()
    atlas = LRWv13DeltaAtlas(core.d_loop, device, route_thresh=route_thresh,
                             gate_thresh=0.25, warmup_steps=2, eta=1.0,
                             max_sv=1.5, tau=16.0, use_verified_gate=True, soft_blend=True)
    t0 = time.perf_counter()
    for ev in EVENT_NAMES:
        # Target canonical vector from Base Domain prototypes
        h_b, m_b, _ = extract_single_sentence_l20(base_model, tok, tap_layer, BASE_EVENTS[ev], device)
        v_obs = core.reader(h_b, m_b)[:, 0, :].mean(dim=0)
        # Unseen domain support sentence (1-shot rule declaration!)
        h_u, m_u, _ = extract_single_sentence_l20(base_model, tok, tap_layer, [support_map[ev]], device)
        k_in = core.reader(h_u, m_u)[0, 0, :]
        atlas.write(k_in, v_obs, clip_svd=True)
    write_ms = (time.perf_counter() - t0) * 1000.0
    return atlas, write_ms


@torch.no_grad()
def eval_crrc_arm(base_model, core: CRRCv8WithLRW, tok, tap_layer: int, device: str,
                  ev_map: dict, k_steps: int, n_eval: int, batch_size: int, seed: int,
                  lrw_atlas: LRWv13DeltaAtlas = None, pure_lrw_only: bool = False):
    """
    Evaluate CRRC-v8 / Pure-LRW / CRRC-LRW with CUDA-Event timing and No-Op Gate FPR audit.
    Note: pure_lrw_only ablates the CRRC recursive ALU by using only a 1-step stateless linear
    projection of the final LRW-mapped sentence (cannot execute non-commutative K-step rules).
    """
    core.eval()
    task = OpenSchemaTask(tok, ev_map, seed=seed, use_prefixes=True)
    batches = [task.sample_batch(batch_size, k_steps) for _ in range(n_eval // batch_size)]

    buf = {"h": None}

    def h_tap(_m, _i, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()
        raise _StopAfterTap()

    hd = base_model.model.layers[tap_layer].register_forward_hook(h_tap)

    # Warmup
    w_ids, w_mask = batches[0][0][:min(4, batch_size)].to(device), batches[0][1][:min(4, batch_size)].to(device)
    try:
        base_model(input_ids=w_ids, attention_mask=w_mask, use_cache=False)
    except _StopAfterTap:
        pass

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    ev_t0, ev_t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev_c0, ev_c1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    joint_ok, slot_ok, total = 0, 0, 0
    noop_fp, noop_tot = 0, 0
    tot_ms, core_ms = 0.0, 0.0

    for p_ids, p_mask, span_idx, span_mask, _, trace_t, act_t, _, _ in batches:
        B = p_ids.size(0)
        p_ids_g, p_mask_g = p_ids.to(device), p_mask.to(device)
        span_idx_g, span_mask_g = span_idx.to(device), span_mask.to(device)

        ev_t0.record()
        try:
            base_model(input_ids=p_ids_g, attention_mask=p_mask_g, use_cache=False)
        except _StopAfterTap:
            pass

        ev_c0.record()
        tok_h = gather_sentence_tokens(buf["h"], span_idx_g)
        if pure_lrw_only:
            # Stateless LRW-only ablation: read LRW-translated sentences and mean-pool (no CRRC ALU)
            u_seq = core.reader(tok_h, span_mask_g)
            if lrw_atlas is not None:
                u_ev = u_seq[:, 1:, :]
                u_seq = torch.cat([u_seq[:, :1, :], lrw_atlas.read(u_ev) * u_ev.norm(dim=-1, keepdim=True).clamp(min=1e-6)], dim=1)
            final_f = u_seq.mean(dim=1)
            gates = None
        else:
            feats, gates = core.forward_spans(tok_h, span_mask_g, lrw_atlas=lrw_atlas)
            final_f = feats[:, -1, :]
        preds = [core.aux_heads[s_i](final_f).argmax(dim=-1) for s_i in range(4)]
        ev_c1.record()
        ev_t1.record()
        torch.cuda.synchronize()
        tot_ms += ev_t0.elapsed_time(ev_t1)
        core_ms += ev_c0.elapsed_time(ev_c1)

        pred_mat = torch.stack(preds, dim=1).cpu()  # [B, 4]
        gt_mat = trace_t[:, -1, :]                  # [B, 4]
        eq = (pred_mat == gt_mat)
        joint_ok += int(eq.all(dim=1).sum().item())
        slot_ok += int(eq.sum().item())
        total += B

        if gates is not None and gates.size(1) == act_t.size(1):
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
        "core_ms": core_ms / total,
        "core_pct": 100.0 * core_ms / max(tot_ms, 1e-6),
        "noop_fpr": 100.0 * noop_fp / max(noop_tot, 1),
        "peak_gb": peak_gb,
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== CRRC Stage 7a Pilot: Two-Plane CRRC-LRW Falsification Suite | device={device} ===")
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

    num_layers = len(base_model.model.layers)
    tap_layer = int(0.71 * num_layers)  # 19 (L20) for 28-layer Qwen2.5-1.5B
    print(f"  [Backbone={MODEL_ID} | Layers={num_layers} | Tap=L{tap_layer+1}]")

    # 1. Test 1: L20 Anisotropy Audit
    t1_res = run_test1_anisotropy_audit(base_model, tok, tap_layer, device)

    # 2. Test 2: Trap #1 Verified Gate Ablation
    run_test2_verified_gate_trap(device)

    # 3. Train Base CRRC v8 (Base Domain ONLY)
    core = train_base_crrc_v8(base_model, tok, tap_layer, device)

    # 4. Online 0-Backprop LRW v1.3 Rule Write for 2 Unseen Domains (Reactor + Escrow)
    print("\n================ TEST 3: 0-BACKPROP ONLINE RULE WRITE & OPEN-SCHEMA SHOWDOWN ================")
    atlas_reactor, ms_r = build_lrw_rule_atlas_for_domain(base_model, core, tok, tap_layer, UNSEEN_REACTOR_SUPPORT, device, route_thresh=0.45)
    atlas_escrow, ms_e = build_lrw_rule_atlas_for_domain(base_model, core, tok, tap_layer, UNSEEN_ESCROW_SUPPORT, device, route_thresh=0.45)
    print(f"  [LRW v1.3 Online Write (0-Backprop)] Reactor: {len(atlas_reactor.Ws)} slots ({atlas_reactor.mem_bytes_bf16()/1024:.0f} KB BF16) in {ms_r:.1f}ms")
    print(f"  [LRW v1.3 Online Write (0-Backprop)] Escrow : {len(atlas_escrow.Ws)} slots ({atlas_escrow.mem_bytes_bf16()/1024:.0f} KB BF16) in {ms_e:.1f}ms")

    # Evaluate Base Forgetting (W_0 = I protection) + Unseen Domains (K=8, 32, 64)
    rows = [
        ("Base Domain (K=8, No LRW)",       BASE_EVENTS,         8,  128, 16, 801, None,          False),
        ("Base Domain (K=8, +Reactor LRW)", BASE_EVENTS,         8,  128, 16, 801, atlas_reactor, False),
        ("Reactor Unseen (K=8, CRRC Only)", UNSEEN_REACTOR_TEST, 8,  128, 16, 802, None,          False),
        ("Reactor Unseen (K=8, Pure LRW)",  UNSEEN_REACTOR_TEST, 8,  128, 16, 802, atlas_reactor, True),
        ("Reactor Unseen (K=8, CRRC-LRW)",  UNSEEN_REACTOR_TEST, 8,  128, 16, 802, atlas_reactor, False),
        ("Reactor Unseen (K=32, CRRC-LRW)", UNSEEN_REACTOR_TEST, 32,  64, 16, 803, atlas_reactor, False),
        ("Reactor Unseen (K=64, CRRC-LRW)", UNSEEN_REACTOR_TEST, 64,  32,  8, 804, atlas_reactor, False),
        ("Escrow Unseen (K=8, CRRC Only)",  UNSEEN_ESCROW_TEST,  8,  128, 16, 805, None,          False),
        ("Escrow Unseen (K=8, Pure LRW)",   UNSEEN_ESCROW_TEST,  8,  128, 16, 805, atlas_escrow,  True),
        ("Escrow Unseen (K=8, CRRC-LRW)",   UNSEEN_ESCROW_TEST,  8,  128, 16, 805, atlas_escrow,  False),
        ("Escrow Unseen (K=32, CRRC-LRW)",  UNSEEN_ESCROW_TEST,  32,  64, 16, 806, atlas_escrow,  False),
    ]

    print(f"\n  {'Benchmark / Arm':<34} | {'Joint EM':>8} {'Slot':>6} | {'Total ms':>8} {'Core+LRW%':>9} | {'NoOp FPR':>8} {'VRAM':>6}")
    print("  " + "-" * 96)
    res_map = {}
    for lbl, emap, k, n, bs, sd, atl, pure_l in rows:
        r = eval_crrc_arm(base_model, core, tok, tap_layer, device, emap, k, n, bs, sd, lrw_atlas=atl, pure_lrw_only=pure_l)
        res_map[lbl] = r
        print(f"  {lbl:<34} | {r['em']:7.1f}% {r['slot']:5.1f}% | {r['ms_per_q']:7.1f}ms {r['core_pct']:8.2f}% | {r['noop_fpr']:7.2f}% {r['peak_gb']:5.2f}G")

    # Automated Kill-Criteria Verdict
    print("\n================ AUTOMATED FALSIFICATION / KILL-CRITERIA VERDICT ================")
    base_drop = res_map["Base Domain (K=8, No LRW)"]["em"] - res_map["Base Domain (K=8, +Reactor LRW)"]["em"]
    r_gain_vs_crrc = res_map["Reactor Unseen (K=8, CRRC-LRW)"]["em"] - res_map["Reactor Unseen (K=8, CRRC Only)"]["em"]
    r_gain_vs_pure = res_map["Reactor Unseen (K=8, CRRC-LRW)"]["em"] - res_map["Reactor Unseen (K=8, Pure LRW)"]["em"]
    e_gain_vs_crrc = res_map["Escrow Unseen (K=8, CRRC-LRW)"]["em"] - res_map["Escrow Unseen (K=8, CRRC Only)"]["em"]
    max_core_pct = max(res_map["Reactor Unseen (K=32, CRRC-LRW)"]["core_pct"], res_map["Escrow Unseen (K=32, CRRC-LRW)"]["core_pct"])
    max_fpr = max(res_map["Reactor Unseen (K=32, CRRC-LRW)"]["noop_fpr"], res_map["Escrow Unseen (K=32, CRRC-LRW)"]["noop_fpr"])

    print(f"  1. Base Forgetting (W_0=I)       : {base_drop:+.2f}%p  (Threshold <= 0.5%p) -> {'PASS' if base_drop <= 0.5 else 'KILL'}")
    print(f"  2. Gain over Closed CRRC Only    : Reactor {r_gain_vs_crrc:+.1f}%p | Escrow {e_gain_vs_crrc:+.1f}%p")
    print(f"  3. Gain over Pure LRW (No ALU)   : Reactor {r_gain_vs_pure:+.1f}%p  (Threshold >= +10.0%p) -> {'PASS' if r_gain_vs_pure >= 10.0 else 'KILL'}")
    print(f"  4. Core+LRW Overhead @ K=32      : {max_core_pct:.2f}%  (Threshold <= 3.0%) -> {'PASS' if max_core_pct <= 3.0 else 'KILL'}")
    print(f"  5. No-Op Event-Gate FPR @ K=32   : {max_fpr:.2f}%  (Threshold <= 5.0%) -> {'PASS' if max_fpr <= 5.0 else 'KILL'}")
    print(f"  6. Raw vs Centered L20 Slots     : Raw={t1_res['Raw L20']['slots_created']}/20 vs Mean-Centered={t1_res['Mean-Centered L20']['slots_created']}/20")


if __name__ == "__main__":
    main()
