"""
CRRC Stage 7c: Sink-Free Whitened L20 + Prototype Delta Atlas (Attention-Sink Bug Fix)
======================================================================================
Fixes the exact mechanistic bug uncovered in Stage 7b:
  - In Qwen2.5-1.5B L20, Token Position 0 is a massive Attention Sink (norm ~100x larger
    than normal tokens). Stage 7b's extract_single_sentence_l20() averaged over ALL tokens
    including Position 0, causing every standalone sentence to collapse to the identical
    Attention Sink vector (Off-Diag Cos = +0.999 -> 1/12 slots, 0% test coverage!).
  - Fix: Extract standalone rule sentences with a neutral BOS/context prefix ("Log: ") and
    pool ONLY over the sentence tokens (strictly excluding Position 0 Attention Sink),
    putting standalone rule writes in the EXACT same L20 manifold as in-context event spans!
  - Also prints exact Token-0 norm vs. Non-Sink token norm so the Attention Sink effect is
    verified directly on RTX 3060, and runs full 28-layer timing denominator for fair Core+LRW%.

Usage (existing venv312, zero extra dependencies, ~5-6 min on RTX 3060 12GB):
  python crrc_stage7c_sinkfree_lrw.py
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
        self.mu = mu.float()
        self.inv_std = 1.0 / (std.float().clamp(min=1e-3))

    @torch.no_grad()
    def transform(self, x: torch.Tensor) -> torch.Tensor:
        z = (x.float() - self.mu) * self.inv_std
        return F.normalize(z, dim=-1)


class WhitenedProtoDeltaAtlas:
    """0-Backprop LRW v1.3 Prototype Delta Atlas in Sink-Free Whitened L20 Space (44.5 KB BF16)."""
    def __init__(self, whitener: L20ZScoreWhitener, d_val: int, device: str,
                 slot_merge_thresh: float = 0.82, route_thresh: float = 0.35,
                 gate_thresh: float = 0.25, warmup_steps: int = 2,
                 eta: float = 1.0, tau: float = 20.0):
        self.whitener = whitener
        self.d_val = d_val
        self.device = device
        self.slot_merge_thresh = slot_merge_thresh
        self.route_thresh = route_thresh
        self.gate_thresh = gate_thresh
        self.warmup_steps = warmup_steps
        self.eta = eta
        self.tau = tau
        self.mus = []
        self.vals = []
        self.counts = []
        self._M_cache = None
        self._V_cache = None

    def _invalidate(self):
        self._M_cache = None
        self._V_cache = None

    def _ensure_cache(self):
        if self._M_cache is None and len(self.mus) > 0:
            self._M_cache = torch.stack(self.mus, dim=0)
            self._V_cache = torch.stack(self.vals, dim=0)

    @torch.no_grad()
    def write(self, h_l20_mean: torch.Tensor, v_obs: torch.Tensor):
        k_u = self.whitener.transform(h_l20_mean.reshape(-1))
        v_obs = v_obs.float().reshape(-1)
        self._invalidate()

        if len(self.mus) == 0:
            slot_idx = -1
        else:
            M = torch.stack(self.mus, dim=0)
            sims = torch.mv(M, k_u)
            best_sim, best_i = sims.max(dim=0)
            slot_idx = int(best_i.item()) if float(best_sim.item()) >= self.slot_merge_thresh else -1

        if slot_idx < 0:
            self.mus.append(k_u.clone())
            self.vals.append(v_obs.clone())
            self.counts.append(1)
            return True, len(self.mus) - 1

        pred = self.vals[slot_idx]
        cos_pv = float(F.cosine_similarity(pred.unsqueeze(0), v_obs.unsqueeze(0)).item())
        if self.counts[slot_idx] <= self.warmup_steps or cos_pv > self.gate_thresh:
            n = self.counts[slot_idx]
            self.mus[slot_idx] = F.normalize((n * self.mus[slot_idx] + k_u) / (n + 1.0), dim=-1)
            self.vals[slot_idx] = pred + self.eta * (v_obs - pred) / (n + 1.0)
            self.counts[slot_idx] += 1
            return True, slot_idx
        return False, slot_idx

    @torch.no_grad()
    def max_sim_to_atlas(self, h_l20_mean: torch.Tensor) -> torch.Tensor:
        self._ensure_cache()
        kf = self.whitener.transform(h_l20_mean.reshape(-1, self._M_cache.size(-1)))
        return (kf @ self._M_cache.T).max(dim=-1).values

    @torch.no_grad()
    def map_or_identity(self, h_l20_mean: torch.Tensor, u_base: torch.Tensor) -> torch.Tensor:
        if len(self.mus) == 0:
            return u_base
        self._ensure_cache()
        B, S_ev, D_in = h_l20_mean.shape
        kf = self.whitener.transform(h_l20_mean.reshape(-1, D_in))
        sims = kf @ self._M_cache.T
        max_sim = sims.max(dim=-1).values
        matched = (max_sim >= self.route_thresh)

        out = u_base.reshape(-1, self.d_val).clone()
        if matched.any():
            idx_m = torch.where(matched)[0]
            w = F.softmax(self.tau * sims[idx_m], dim=-1)
            v_hat = w @ self._V_cache
            out[idx_m] = v_hat.to(out.dtype)
        return out.reshape(B, S_ev, self.d_val)

    def mem_bytes_bf16(self) -> int:
        if len(self.mus) == 0:
            return 0
        return len(self.mus) * (self.mus[0].numel() + self.d_val) * 2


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


def masked_sentence_mean(tok_h: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
    m = tok_mask.unsqueeze(-1).float()
    return (tok_h.float() * m).sum(dim=2) / m.sum(dim=2).clamp(min=1.0)


class CRRCv8WithWhitenedLRW(nn.Module):
    def __init__(self, d_model: int, d_loop: int = 320):
        super().__init__()
        self.d_loop = d_loop
        self.reader = LowRankSentenceAttnReader(d_model, d_loop, r_read=64, n_heads=4, drop=0.25)
        self.nh = RadialNorm(d_loop)
        self.w_in = TernaryLinear(d_loop * 2, d_loop * 2)
        self.w_out = TernaryLinear(d_loop, d_loop)
        self.event_gate = nn.Linear(d_loop, 1)
        self.aux_heads = nn.ModuleList([nn.Linear(d_loop, len(s)) for s in SLOTS])

    def set_q_mix(self, q_mix: float):
        for m in self.modules():
            if isinstance(m, TernaryLinear):
                m.q_mix = q_mix

    def freeze_for_serving(self):
        for m in self.modules():
            if isinstance(m, TernaryLinear):
                m.freeze_for_serving(torch.bfloat16)

    def forward_spans(self, tok_h: torch.Tensor, tok_mask: torch.Tensor, atlas: WhitenedProtoDeltaAtlas = None):
        u_seq = self.reader(tok_h, tok_mask)
        if atlas is not None and u_seq.size(1) > 1:
            h_ev_mean = masked_sentence_mean(tok_h[:, 1:, :, :], tok_mask[:, 1:, :])
            u_ev_mapped = atlas.map_or_identity(h_ev_mean, u_seq[:, 1:, :])
            u_seq = torch.cat([u_seq[:, :1, :], u_ev_mapped], dim=1)

        B, S, D = u_seq.shape
        h = torch.zeros(B, D, device=u_seq.device, dtype=torch.float32)
        feats, gates = [], []
        for s in range(S):
            us = u_seq[:, s, :]
            g_ev = torch.sigmoid(self.event_gate(us))
            gates.append(g_ev)
            g_ff, v_ff = self.w_in(torch.cat([self.nh(h), us], -1)).chunk(2, -1)
            h_cand = 0.5 * h + 0.5 * self.nh(self.w_out(F.silu(g_ff) * v_ff))
            h = h_cand if s == 0 else (h + g_ev * (h_cand - h))
            feats.append(h)
        return torch.stack(feats, dim=1), torch.stack(gates, dim=1)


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
        sents = [init_s]
        trace = [st]
        is_active = [1]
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
        return p_ids, sent_spans, trace, is_active

    def sample_batch(self, batch_size: int, k_steps: int):
        p_list, sp_list, tr_list, act_list = [], [], [], []
        for _ in range(batch_size):
            p, sp, tr, ac = self._gen_one(k_steps)
            p_list.append(p)
            sp_list.append(sp)
            tr_list.append(tr)
            act_list.append(ac)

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


SINK_PREFIX = "System log entry: "


@torch.no_grad()
def extract_sinkfree_sentence_l20(base_model, tok, tap_layer: int, sentences: list, device: str):
    """
    SINK-FREE L20 EXTRACTION:
      Prepends SINK_PREFIX so Position 0's massive Attention Sink absorbs onto the prefix,
      then slices ONLY the actual sentence tokens (strictly excluding Position 0..prefix_len-1)!
    """
    buf = {"h": None}

    def hook(_m, _i, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()
        raise _StopAfterTap()

    prefix_ids = tok.encode(SINK_PREFIX, add_special_tokens=True)
    pref_len = len(prefix_ids)
    # Build right-padded sequences explicitly so we know exact start/end of sentence tokens!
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

    H = buf["h"]  # [B, max_len, D]
    B, _, D = H.shape
    sink_norm = float(H[:, 0, :].float().norm(dim=-1).mean().item())
    h_out = torch.zeros(B, 1, MAX_SENT_TOKS, D, device=device, dtype=H.dtype)
    m_out = torch.zeros(B, 1, MAX_SENT_TOKS, device=device, dtype=torch.bool)
    means = []
    for bi, slen in enumerate(sent_lens):
        seg = H[bi, pref_len:pref_len + slen, :]  # strictly sink-free!
        h_out[bi, 0, :slen, :] = seg
        m_out[bi, 0, :slen] = True
        means.append(seg.float().mean(dim=0))
    mean_vec = torch.stack(means, dim=0)
    nonsink_norm = float(mean_vec.norm(dim=-1).mean().item())
    return h_out, m_out, mean_vec, sink_norm, nonsink_norm


def train_base_and_fit_whitener(base_model, tok, tap_layer: int, device: str):
    print("\n================ STEP 1: BASE CRRC v8 + SINK-FREE L20 Z-SCORE WHITENER ================")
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
    all_sent_means = []
    for k in (2, 3, 4, 5):
        xs, ms, ys, acts = [], [], [], []
        for _ in range(1024 // 64):
            p_ids, p_mask, span_idx, span_mask, trace_t, act_t = task_ex.sample_batch(64, k)
            if span_idx.size(1) != k + 1:
                continue
            try:
                base_model(input_ids=p_ids.to(device), attention_mask=p_mask.to(device), use_cache=False)
            except _StopAfterTap:
                pass
            th = gather_sentence_tokens(buf["h"], span_idx.to(device))
            all_sent_means.append(masked_sentence_mean(th[:, 1:, :, :], span_mask[:, 1:, :].to(device)).reshape(-1, th.size(-1)).cpu())
            xs.append(th.to(torch.float16).cpu())
            ms.append(span_mask)
            ys.append(trace_t)
            acts.append(act_t)
        pools[k] = (torch.cat(xs, 0), torch.cat(ms, 0), torch.cat(ys, 0), torch.cat(acts, 0))
    hd.remove()

    mat = torch.cat(all_sent_means, dim=0)
    whitener = L20ZScoreWhitener(mat.mean(dim=0).to(device), mat.std(dim=0).to(device))
    print(f"  [Pre-extracted Base L20 spans & fitted Z-Score Whitener ({mat.size(0)} sents) in {time.time()-t0:.1f}s]")

    d_model = base_model.config.hidden_size
    core = CRRCv8WithWhitenedLRW(d_model, d_loop=320).to(device)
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
        feats, gates = core.forward_spans(xb, mb, atlas=None)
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
    return core, whitener


@torch.no_grad()
def run_test1_sinkfree_audit(base_model, tok, tap_layer: int, whitener: L20ZScoreWhitener, device: str):
    print("\n================ TEST 1: ATTENTION-SINK NORM PROOF & SINK-FREE WHITENED L20 AUDIT ================")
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
    _, _, sf_v, sink_n, nonsink_n = extract_sinkfree_sentence_l20(base_model, tok, tap_layer, all_slots, device)
    print(f"  [Attention Sink Proof] Token-0 Norm = {sink_n:.1f} vs. Sink-Free Mean Norm = {nonsink_n:.1f} ({sink_n/max(nonsink_n,1e-3):.1f}x ratio!)")

    z_v = whitener.transform(sf_v)
    for name, u in [("Sink-Free Raw L20", F.normalize(sf_v, dim=-1)), ("Sink-Free Whitened L20", z_v)]:
        sim_mat = (u @ u.T).cpu().numpy()
        off_diag = sim_mat[~np.eye(len(all_slots), dtype=bool)]
        corr_pairs = [sim_mat[10 + 2 * i, 10 + 2 * i + 1] for i in range(5)]
        mus = []
        for i in range(len(all_slots)):
            if not mus or float((torch.stack(mus) @ u[i]).max().item()) < 0.55:
                mus.append(u[i])
        print(f"  {name:<24} | Off-Diag Cos={off_diag.mean():+.3f} | >=0.55: {(off_diag>=0.55).mean()*100:5.1f}% | "
              f"Corr-Pair Cos={np.mean(corr_pairs):+.3f} | Slots Created={len(mus):2d}/20")


@torch.no_grad()
def build_whitened_atlas_and_audit_margin(base_model, core: CRRCv8WithWhitenedLRW, whitener: L20ZScoreWhitener,
                                          tok, tap_layer: int, support_map: dict, test_map: dict,
                                          domain_name: str, device: str):
    core.eval()
    atlas = WhitenedProtoDeltaAtlas(whitener, core.d_loop, device,
                                    slot_merge_thresh=0.82, route_thresh=0.35, tau=20.0)
    t0 = time.perf_counter()
    for ev in EVENT_NAMES:
        h_b, m_b, _, _, _ = extract_sinkfree_sentence_l20(base_model, tok, tap_layer, BASE_EVENTS[ev], device)
        v_obs = core.reader(h_b, m_b)[:, 0, :].mean(dim=0)
        _, _, h_u_mean, _, _ = extract_sinkfree_sentence_l20(base_model, tok, tap_layer, [support_map[ev]], device)
        atlas.write(h_u_mean[0], v_obs)
    write_ms = (time.perf_counter() - t0) * 1000.0

    base_sents = [s for lst in BASE_EVENTS.values() for s in lst]
    test_sents = [s for lst in test_map.values() for s in lst]
    _, _, h_base, _, _ = extract_sinkfree_sentence_l20(base_model, tok, tap_layer, base_sents, device)
    _, _, h_test, _, _ = extract_sinkfree_sentence_l20(base_model, tok, tap_layer, test_sents, device)
    sim_base = atlas.max_sim_to_atlas(h_base).cpu().numpy()
    sim_test = atlas.max_sim_to_atlas(h_test).cpu().numpy()

    cal_thresh = float(np.percentile(sim_base, 100) + 0.02)
    atlas.route_thresh = cal_thresh
    print(f"  [{domain_name} Atlas (0-Backprop)] {len(atlas.mus)}/12 slots ({atlas.mem_bytes_bf16()/1024:.1f} KB BF16) in {write_ms:.1f}ms")
    print(f"    Margin Audit (Sink-Free Whitened L20) | Base max_sim={sim_base.max():.3f} (mean {sim_base.mean():.3f}) "
          f"| Unseen Test min/mean={sim_test.min():.3f}/{sim_test.mean():.3f} | Calibrated route_thresh={cal_thresh:.3f} "
          f"(Test coverage={(sim_test >= cal_thresh).mean()*100:.1f}%)")
    return atlas


@torch.no_grad()
def eval_arm(base_model, core: CRRCv8WithWhitenedLRW, tok, tap_layer: int, device: str,
             ev_map: dict, k_steps: int, n_eval: int, batch_size: int, seed: int,
             atlas: WhitenedProtoDeltaAtlas = None, pure_lrw_only: bool = False):
    """Full 28-layer Prefill (logits_to_keep=1) for honest end-to-end Core+LRW% denominator."""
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

    joint_ok, slot_ok, total, noop_fp, noop_tot = 0, 0, 0, 0, 0
    tot_ms, core_ms = 0.0, 0.0

    for p_ids, p_mask, span_idx, span_mask, trace_t, act_t in batches:
        B = p_ids.size(0)
        p_ids_g, p_mask_g = p_ids.to(device), p_mask.to(device)
        span_idx_g, span_mask_g = span_idx.to(device), span_mask.to(device)

        ev_t0.record()
        _ = base_model(input_ids=p_ids_g, attention_mask=p_mask_g, use_cache=True, **lk_kwargs)

        ev_c0.record()
        tok_h = gather_sentence_tokens(buf["h"], span_idx_g)
        if pure_lrw_only:
            u_seq = core.reader(tok_h, span_mask_g)
            if atlas is not None and u_seq.size(1) > 1:
                h_ev_mean = masked_sentence_mean(tok_h[:, 1:, :, :], span_mask_g[:, 1:, :])
                u_seq = torch.cat([u_seq[:, :1, :], atlas.map_or_identity(h_ev_mean, u_seq[:, 1:, :])], dim=1)
            final_f = u_seq.mean(dim=1)
            gates = None
        else:
            feats, gates = core.forward_spans(tok_h, span_mask_g, atlas=atlas)
            final_f = feats[:, -1, :]
        preds = [core.aux_heads[s_i](final_f).argmax(dim=-1) for s_i in range(4)]
        ev_c1.record()
        ev_t1.record()
        torch.cuda.synchronize()
        tot_ms += ev_t0.elapsed_time(ev_t1)
        core_ms += ev_c0.elapsed_time(ev_c1)

        pred_mat = torch.stack(preds, dim=1).cpu()
        gt_mat = trace_t[:, -1, :]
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
    print(f"=== CRRC Stage 7c: Sink-Free Whitened L20 + Prototype Delta Atlas | device={device} ===")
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
    core, whitener = train_base_and_fit_whitener(base_model, tok, tap_layer, device)

    run_test1_sinkfree_audit(base_model, tok, tap_layer, whitener, device)

    print("\n================ STEP 2: 0-BACKPROP SINK-FREE PROTOTYPE ATLAS & MARGIN AUDIT ================")
    atlas_r = build_whitened_atlas_and_audit_margin(
        base_model, core, whitener, tok, tap_layer, UNSEEN_REACTOR_SUPPORT, UNSEEN_REACTOR_TEST, "Reactor", device
    )
    atlas_e = build_whitened_atlas_and_audit_margin(
        base_model, core, whitener, tok, tap_layer, UNSEEN_ESCROW_SUPPORT, UNSEEN_ESCROW_TEST, "Escrow", device
    )

    rows = [
        ("Base Domain (K=8, No LRW)",       BASE_EVENTS,         8,  128, 16, 801, None,    False),
        ("Base Domain (K=8, +Reactor LRW)", BASE_EVENTS,         8,  128, 16, 801, atlas_r, False),
        ("Reactor Unseen (K=8, CRRC Only)", UNSEEN_REACTOR_TEST, 8,  128, 16, 802, None,    False),
        ("Reactor Unseen (K=8, Pure LRW)",  UNSEEN_REACTOR_TEST, 8,  128, 16, 802, atlas_r, True),
        ("Reactor Unseen (K=8, CRRC-LRW)",  UNSEEN_REACTOR_TEST, 8,  128, 16, 802, atlas_r, False),
        ("Reactor Unseen (K=32, CRRC-LRW)", UNSEEN_REACTOR_TEST, 32,  64, 16, 803, atlas_r, False),
        ("Reactor Unseen (K=64, CRRC-LRW)", UNSEEN_REACTOR_TEST, 64,  32,  8, 804, atlas_r, False),
        ("Escrow Unseen (K=8, CRRC Only)",  UNSEEN_ESCROW_TEST,  8,  128, 16, 805, None,    False),
        ("Escrow Unseen (K=8, Pure LRW)",   UNSEEN_ESCROW_TEST,  8,  128, 16, 805, atlas_e, True),
        ("Escrow Unseen (K=8, CRRC-LRW)",   UNSEEN_ESCROW_TEST,  8,  128, 16, 805, atlas_e, False),
        ("Escrow Unseen (K=32, CRRC-LRW)",  UNSEEN_ESCROW_TEST,  32,  64, 16, 806, atlas_e, False),
        ("Escrow Unseen (K=64, CRRC-LRW)",  UNSEEN_ESCROW_TEST,  64,  32,  8, 807, atlas_e, False),
    ]

    print(f"\n  {'Benchmark / Arm':<34} | {'Joint EM':>8} {'Slot':>6} | {'Total ms':>8} {'Core+LRW%':>9} | {'NoOp FPR':>8} {'VRAM':>6}")
    print("  " + "-" * 96)
    res_map = {}
    for lbl, emap, k, n, bs, sd, atl, pure_l in rows:
        r = eval_arm(base_model, core, tok, tap_layer, device, emap, k, n, bs, sd, atlas=atl, pure_lrw_only=pure_l)
        res_map[lbl] = r
        print(f"  {lbl:<34} | {r['em']:7.1f}% {r['slot']:5.1f}% | {r['ms_per_q']:7.1f}ms {r['core_pct']:8.2f}% | {r['noop_fpr']:7.2f}% {r['peak_gb']:5.2f}G")

    print("\n================ STAGE 7c FALSIFICATION / KILL-CRITERIA VERDICT ================")
    base_drop = res_map["Base Domain (K=8, No LRW)"]["em"] - res_map["Base Domain (K=8, +Reactor LRW)"]["em"]
    r_gain_crrc = res_map["Reactor Unseen (K=8, CRRC-LRW)"]["em"] - res_map["Reactor Unseen (K=8, CRRC Only)"]["em"]
    e_gain_crrc = res_map["Escrow Unseen (K=8, CRRC-LRW)"]["em"] - res_map["Escrow Unseen (K=8, CRRC Only)"]["em"]
    r_gain_pure = res_map["Reactor Unseen (K=8, CRRC-LRW)"]["em"] - res_map["Reactor Unseen (K=8, Pure LRW)"]["em"]
    max_core_pct = max(res_map["Reactor Unseen (K=32, CRRC-LRW)"]["core_pct"], res_map["Escrow Unseen (K=32, CRRC-LRW)"]["core_pct"])
    max_fpr = max(res_map["Reactor Unseen (K=32, CRRC-LRW)"]["noop_fpr"], res_map["Escrow Unseen (K=32, CRRC-LRW)"]["noop_fpr"])

    print(f"  1. Base Forgetting (W_0=I)       : {base_drop:+.2f}%p  (Threshold <= 0.5%p) -> {'PASS' if base_drop <= 0.5 else 'KILL'}")
    print(f"  2. Gain over Closed CRRC Only    : Reactor {r_gain_crrc:+.1f}%p | Escrow {e_gain_crrc:+.1f}%p (Threshold >= +20%p) -> {'PASS' if min(r_gain_crrc, e_gain_crrc) >= 20.0 else 'KILL'}")
    print(f"  3. Gain over Pure LRW (No ALU)   : Reactor {r_gain_pure:+.1f}%p  (Threshold >= +10.0%p) -> {'PASS' if r_gain_pure >= 10.0 else 'KILL'}")
    print(f"  4. Core+LRW Overhead @ K=32      : {max_core_pct:.2f}%  (Threshold <= 3.0%) -> {'PASS' if max_core_pct <= 3.0 else 'KILL'}")
    print(f"  5. No-Op Event-Gate FPR @ K=32   : {max_fpr:.2f}%  (Threshold <= 5.0%) -> {'PASS' if max_fpr <= 5.0 else 'KILL'}")


if __name__ == "__main__":
    main()
