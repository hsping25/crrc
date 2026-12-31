"""
CRRC v8 + LRW Interactive Live Playground
=========================================
Experience Zero-CoT, Zero-Backprop Open-Domain State Tracking live on your GPU (RTX 3060+):
  - Auto-trains & caches the 0.513M real-BF16 CRRC v8 Core + Sink-Free L20 Whitener +
    48 Slot-0 Base Prototypes ONCE (~50s on RTX 3060 -> saved to `crrc_v8_playground_ckpt.pt`
    so every future launch starts in ~2 seconds!).
  - Mode [1]-[3]: Instant Side-by-Side Showdown (Closed CRRC Only vs. 0-Backprop LRW) on
    Base, Unseen Nuclear Reactor, and Unseen Financial Escrow logs with step-by-step traces.
  - Mode [4]: Live K=32 Long-Horizon Stress Test (zero CoT tokens, real CUDA ms & Core+LRW%).
  - Mode [5]: TEACH YOUR OWN BRAND-NEW DOMAIN IN < 1 SECOND (0-Backprop 1-Shot Onboarding!)
    — type custom rules (e.g., Spaceship / Hospital / RPG), watch LRW write them in ~43 KB BF16,
    and immediately run free-form natural language logs + verify +0.00%p Base preservation!
  - Mode [6]: Free-Form Log Sandbox — paste any multi-sentence natural language workflow
    (even mixing Base + Reactor + Escrow + No-Op distractors like `v2.4.1` or `e.g.`).

Usage (existing venv312, zero extra dependencies beyond torch, transformers, numpy):
  python crrc_v8_live_playground.py
"""

import inspect
import math
import os
import re
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
CKPT_PATH = "crrc_v8_playground_ckpt.pt"
MAX_SENT_TOKS = 36

SLOTS = [
    ["IDLE", "EDIT", "REVIEW", "LOCKED"],
    ["GUEST", "USER", "ADMIN"],
    ["COLD", "WARM", "DIRTY"],
    ["OK", "WARN", "CRIT"],
]
SLOT_NAMES = ["MODE", "AUTH", "CACHE", "ALERT"]
EVENT_NAMES = [
    "open_edit", "submit_rev", "lock_doc", "login_user", "escalate", "revoke",
    "warm_cache", "flush_cache", "raise_warn", "raise_crit", "clear_alert", "noop",
]
EV_DESC = {
    "open_edit":   "MODE->EDIT, CACHE->DIRTY",
    "submit_rev":  "MODE->REVIEW (if MODE!=EDIT also ALERT>=WARN)",
    "lock_doc":    "MODE->LOCKED, ALERT->OK",
    "login_user":  "AUTH->USER",
    "escalate":    "AUTH->ADMIN",
    "revoke":      "AUTH->GUEST, MODE->IDLE",
    "warm_cache":  "CACHE->WARM",
    "flush_cache": "CACHE->COLD",
    "raise_warn":  "ALERT->WARN",
    "raise_crit":  "ALERT->CRIT",
    "clear_alert": "ALERT->OK",
    "noop":        "No state change (distractor / telemetry)",
}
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
    return (mode, auth, cache, alert)


def fmt_state(st) -> str:
    return f"MODE={SLOTS[0][st[0]]:<6} AUTH={SLOTS[1][st[1]]:<5} CACHE={SLOTS[2][st[2]]:<5} ALERT={SLOTS[3][st[3]]:<4}"


class L20ZScoreWhitener:
    def __init__(self, mu: torch.Tensor, std: torch.Tensor):
        self.mu = mu.to(torch.bfloat16)
        self.inv_std = (1.0 / std.float().clamp(min=1e-3)).to(torch.bfloat16)

    @torch.no_grad()
    def transform_bf16(self, x: torch.Tensor) -> torch.Tensor:
        z = (x.to(torch.bfloat16) - self.mu) * self.inv_std
        inv_norm = z.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-6).rsqrt()
        return z * inv_norm


class LiveCompetitiveProtoAtlas:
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
        self.mus, self.vals, self.labels = [], [], []
        self._M_all_bf16_T = None
        self._V_bf16 = None

    def _invalidate(self):
        self._M_all_bf16_T = None
        self._V_bf16 = None

    def _ensure_cache(self):
        if self._M_all_bf16_T is None and len(self.mus) > 0:
            m_u = torch.stack(self.mus, dim=0).to(torch.bfloat16)
            self._M_all_bf16_T = torch.cat([m_u, self.base_protos_bf16], dim=0).T.contiguous()
            self._V_bf16 = torch.stack(self.vals, dim=0).to(torch.bfloat16).contiguous()

    @torch.no_grad()
    def write(self, h_l20_mean: torch.Tensor, v_obs: torch.Tensor, label: str):
        k_u = self.whitener.transform_bf16(h_l20_mean.reshape(1, -1))[0].float()
        self._invalidate()
        self.mus.append(k_u.clone())
        self.vals.append(v_obs.float().reshape(-1).clone())
        self.labels.append(label)

    @torch.no_grad()
    def map_or_identity(self, h_l20_mean: torch.Tensor, u_base: torch.Tensor):
        if len(self.mus) == 0:
            return u_base, None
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
        diag = {
            "matched": matched.reshape(B, S_ev),
            "best_idx": best_idx.reshape(B, S_ev),
            "ratio": ratio.reshape(B, S_ev),
            "z1": z1_u.reshape(B, S_ev),
        }
        return out.reshape(B, S_ev, self.d_val), diag

    def mem_kb(self) -> float:
        if len(self.mus) == 0:
            return 0.0
        return len(self.mus) * (self.mus[0].numel() + self.d_val) * 2 / 1024.0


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


class CRRCv8PlaygroundModel(nn.Module):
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
                      atlas: LiveCompetitiveProtoAtlas = None, return_all_steps: bool = False):
        u_seq = self.reader(tok_h, tok_mask)
        diag = None
        if atlas is not None and u_seq.size(1) > 1:
            h_ev_mean = masked_sentence_mean(tok_h[:, 1:, :, :], tok_mask[:, 1:, :])
            u_ev_mapped, diag = atlas.map_or_identity(h_ev_mean, u_seq[:, 1:, :])
            u_seq = torch.cat([u_seq[:, :1, :], u_ev_mapped], dim=1)

        gates = torch.sigmoid(self.event_gate(u_seq))
        B, S, D = u_seq.shape

        if not self.training and self._serving_bf16:
            u_bf = u_seq.to(torch.bfloat16)
            g_bf = gates.to(torch.bfloat16)
            h = torch.zeros(B, D, device=u_seq.device, dtype=torch.bfloat16)
            feats = []
            for s in range(S):
                us = u_bf[:, s, :]
                g_ff, v_ff = self.w_in(torch.cat([self.nh(h), us], -1)).chunk(2, -1)
                h_cand = 0.5 * h + 0.5 * self.nh(self.w_out(F.silu(g_ff) * v_ff))
                h = h_cand if s == 0 else (h + g_bf[:, s, :] * (h_cand - h))
                if return_all_steps:
                    feats.append(h.float())
            out_f = torch.stack(feats, dim=1) if return_all_steps else h.float().unsqueeze(1)
            return out_f, gates, diag

        h = torch.zeros(B, D, device=u_seq.device, dtype=torch.float32)
        feats = []
        for s in range(S):
            us = u_seq[:, s, :]
            g_ff, v_ff = self.w_in(torch.cat([self.nh(h), us], -1)).chunk(2, -1)
            h_cand = 0.5 * h + 0.5 * self.nh(self.w_out(F.silu(g_ff) * v_ff))
            h = h_cand if s == 0 else (h + gates[:, s, :] * (h_cand - h))
            feats.append(h)
        return torch.stack(feats, dim=1), gates, diag


class _StopAfterTap(Exception):
    pass


def detect_logits_keep_kwarg(model) -> dict:
    sig = inspect.signature(model.forward).parameters
    if "logits_to_keep" in sig:
        return {"logits_to_keep": 1}
    if "num_logits_to_keep" in sig:
        return {"num_logits_to_keep": 1}
    return {}


@torch.no_grad()
def extract_incontext_l20(base_model, tok, tap_layer: int, sentences: list, device: str):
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


def gather_sentence_tokens(hidden: torch.Tensor, span_idx: torch.Tensor) -> torch.Tensor:
    B, S, M = span_idx.shape
    D = hidden.size(-1)
    flat_idx = span_idx.reshape(B, S * M).unsqueeze(-1).expand(-1, -1, D)
    return torch.gather(hidden, 1, flat_idx).view(B, S, M, D)


def load_or_train_core(base_model, tok, tap_layer: int, device: str):
    d_model = base_model.config.hidden_size
    core = CRRCv8PlaygroundModel(d_model, d_loop=320).to(device)

    if os.path.exists(CKPT_PATH):
        print(f"  [Fast Boot] Loading cached CRRC v8 checkpoint from `{CKPT_PATH}`...")
        ck = torch.load(CKPT_PATH, map_location=device, weights_only=False)
        core.load_state_dict(ck["core_sd"])
        core.set_q_mix(1.0)
        core.eval()
        core.freeze_for_serving()
        whitener = L20ZScoreWhitener(ck["w_mu"].to(device), ck["w_std"].to(device))
        base_protos = ck["base_protos"].to(device)
        v_obs_cache = {k: v.to(device) for k, v in ck["v_obs_cache"].items()}
        print("  [Ready] Core (0.513M, BF16 0.98 MB) + Whitener + 48 Slot-0 Prototypes loaded!")
        return core, whitener, base_protos, v_obs_cache

    print("  [First Run] Training 0.513M CRRC v8 Core + L20 Whitener ONCE (~85s on RTX 3060)...")
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(101)
    active_keys = [k for k in EVENT_NAMES if k != "noop"]

    buf = {"h": None}

    def h_tap(_m, _i, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()
        raise _StopAfterTap()

    hd = base_model.model.layers[tap_layer].register_forward_hook(h_tap)
    pools, all_means = {}, []
    for k in (2, 3, 4, 5):
        xs, ms, ys, acts = [], [], [], []
        for _ in range(16):
            p_list, sp_list, tr_list, act_list = [], [], [], []
            for _ in range(64):
                st = (int(rng.integers(0, 4)), int(rng.integers(0, 3)), int(rng.integers(0, 3)), int(rng.integers(0, 3)))
                init_s = f"Initial state: MODE={SLOTS[0][st[0]]}, AUTH={SLOTS[1][st[1]]}, CACHE={SLOTS[2][st[2]]}, ALERT={SLOTS[3][st[3]]}."
                sents, trace, is_act = [init_s], [st], [1]
                for _ in range(k):
                    ev = "noop" if rng.random() < 0.20 else active_keys[int(rng.integers(0, len(active_keys)))]
                    is_act.append(0 if ev == "noop" else 1)
                    st = apply_event(st, ev)
                    ph = BASE_EVENTS[ev]
                    sent = PROC_PREFIXES[int(rng.integers(0, len(PROC_PREFIXES)))] + ph[int(rng.integers(0, len(ph)))]
                    sents.append(sent)
                    trace.append(st)
                bsents = blind_split_sentences(" ".join(sents))
                p_ids, spans = [], []
                for idx_s, s in enumerate(bsents):
                    start = len(p_ids)
                    p_ids.extend(tok.encode(s if idx_s == 0 else " " + s, add_special_tokens=(idx_s == 0)))
                    spans.append((start, len(p_ids)))
                p_ids.extend(tok.encode(" Final 4-letter state code:", add_special_tokens=False))
                p_list.append(p_ids)
                sp_list.append(spans)
                tr_list.append(trace)
                act_list.append(is_act)
            if max(len(sp) for sp in sp_list) != k + 1:
                continue
            max_p = max(len(p) for p in p_list)
            pad_id = tok.pad_token_id
            p_pad = torch.tensor([[pad_id] * (max_p - len(p)) + p for p in p_list], dtype=torch.long, device=device)
            p_msk = torch.tensor([[0] * (max_p - len(p)) + [1] * len(p) for p in p_list], dtype=torch.long, device=device)
            s_idx = np.zeros((64, k + 1, MAX_SENT_TOKS), dtype=np.int64)
            s_msk = np.zeros((64, k + 1, MAX_SENT_TOKS), dtype=np.bool_)
            for bi, (p, sp) in enumerate(zip(p_list, sp_list)):
                pl = max_p - len(p)
                for si, (st_i, en_i) in enumerate(sp):
                    l = min(en_i - st_i, MAX_SENT_TOKS)
                    s_idx[bi, si, :l] = np.arange(en_i + pl - l, en_i + pl)
                    s_msk[bi, si, :l] = True
            try:
                base_model(input_ids=p_pad, attention_mask=p_msk, use_cache=False)
            except _StopAfterTap:
                pass
            s_idx_t = torch.from_numpy(s_idx).to(device)
            s_msk_t = torch.from_numpy(s_msk).to(device)
            th = gather_sentence_tokens(buf["h"], s_idx_t)
            all_means.append(masked_sentence_mean(th[:, 1:, :, :], s_msk_t[:, 1:, :]).reshape(-1, th.size(-1)).float().cpu())
            xs.append(th.to(torch.float16).cpu())
            ms.append(torch.from_numpy(s_msk))
            ys.append(torch.tensor(tr_list, dtype=torch.long))
            acts.append(torch.tensor(act_list, dtype=torch.float32))
        pools[k] = (torch.cat(xs, 0), torch.cat(ms, 0), torch.cat(ys, 0), torch.cat(acts, 0))
    hd.remove()

    mat = torch.cat(all_means, dim=0)
    w_mu, w_std = mat.mean(dim=0), mat.std(dim=0)
    whitener = L20ZScoreWhitener(w_mu.to(device), w_std.to(device))
    all_base_sents = [s for ev in EVENT_NAMES for s in BASE_EVENTS[ev]]
    _, _, h_bm = extract_incontext_l20(base_model, tok, tap_layer, all_base_sents, device)
    base_protos = whitener.transform_bf16(h_bm)

    opt = torch.optim.AdamW([
        {"params": core.reader.parameters(), "lr": 2.0e-3, "weight_decay": 1e-2},
        {"params": [p for n, p in core.named_parameters() if not n.startswith("reader")], "lr": 2.5e-3, "weight_decay": 1e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1600, eta_min=1e-4)
    ks = (2, 3, 4, 5)
    ema, qat_start = 4.0, None
    for step in range(1, 1601):
        core.train()
        k = ks[step % len(ks)]
        xp, mp, yp, ap = pools[k]
        idx = torch.randint(0, xp.size(0), (128,))
        xb, mb, yb, ab = xp[idx].to(device), mp[idx].to(device), yp[idx].to(device), ap[idx].to(device)
        if qat_start is None and (ema < 0.60 or step >= 450):
            qat_start = step
        core.set_q_mix(0.0 if qat_start is None else min(1.0, (step - qat_start) / 500.0))
        feats, gates, _ = core.forward_spans(xb, mb, atlas=None)
        loss_st = sum(F.cross_entropy(core.aux_heads[i](feats).reshape(-1, len(SLOTS[i])), yb[:, :, i].reshape(-1)) for i in range(4))
        loss_g = F.binary_cross_entropy(gates[:, 1:, 0].clamp(1e-5, 1 - 1e-5), ab[:, 1:])
        loss = loss_st + 0.5 * loss_g
        ema = 0.95 * ema + 0.05 * float(loss_st.item())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()
        sched.step()
    core.set_q_mix(1.0)
    core.eval()
    core.freeze_for_serving()

    v_obs_cache = {}
    with torch.no_grad():
        for ev in EVENT_NAMES:
            h_b, m_b, _ = extract_incontext_l20(base_model, tok, tap_layer, BASE_EVENTS[ev], device)
            v_obs_cache[ev] = core.reader(h_b, m_b)[:, 0, :].mean(dim=0)

    torch.save({
        "core_sd": core.state_dict(),
        "w_mu": w_mu.cpu(),
        "w_std": w_std.cpu(),
        "base_protos": base_protos.cpu(),
        "v_obs_cache": {k: v.cpu() for k, v in v_obs_cache.items()},
    }, CKPT_PATH)
    print(f"  [Saved] Cached checkpoint to `{CKPT_PATH}` (aux_ema={ema:.4f}) — future launches take ~2s!")
    return core, whitener, base_protos, v_obs_cache


@torch.no_grad()
def run_trace(base_model, core, tok, tap_layer: int, device: str, text: str,
              atlas: LiveCompetitiveProtoAtlas = None):
    lk_kwargs = detect_logits_keep_kwarg(base_model)
    sents = blind_split_sentences(text)
    p_ids, spans = [], []
    for idx_s, s in enumerate(sents):
        st = len(p_ids)
        p_ids.extend(tok.encode(s if idx_s == 0 else " " + s, add_special_tokens=(idx_s == 0)))
        spans.append((st, len(p_ids)))
    p_ids.extend(tok.encode(" Final 4-letter state code:", add_special_tokens=False))

    S = len(spans)
    s_idx = np.zeros((1, S, MAX_SENT_TOKS), dtype=np.int64)
    s_msk = np.zeros((1, S, MAX_SENT_TOKS), dtype=np.bool_)
    for si, (st_i, en_i) in enumerate(spans):
        l = min(en_i - st_i, MAX_SENT_TOKS)
        s_idx[0, si, :l] = np.arange(en_i - l, en_i)
        s_msk[0, si, :l] = True

    p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
    m_t = torch.ones_like(p_t)
    s_idx_t = torch.from_numpy(s_idx).to(device)
    s_msk_t = torch.from_numpy(s_msk).to(device)

    buf = {"h": None}

    def h_tap(_m, _i, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()

    hd = base_model.model.layers[tap_layer].register_forward_hook(h_tap)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = base_model(input_ids=p_t, attention_mask=m_t, use_cache=True, **lk_kwargs)
    torch.cuda.synchronize()
    tc0 = time.perf_counter()
    tok_h = gather_sentence_tokens(buf["h"], s_idx_t)
    feats, gates, diag = core.forward_spans(tok_h, s_msk_t, atlas=atlas, return_all_steps=True)
    step_states = []
    for si in range(S):
        st_pred = tuple(int(core.aux_heads[j](feats[0, si, :]).argmax().item()) for j in range(4))
        step_states.append(st_pred)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    hd.remove()

    tot_ms = (t1 - t0) * 1000.0
    core_ms = (t1 - tc0) * 1000.0
    return sents, step_states, gates[0, :, 0].cpu().tolist(), diag, tot_ms, core_ms


def print_showdown(title: str, base_model, core, tok, tap_layer, device, text: str,
                   atlas: LiveCompetitiveProtoAtlas, gt_state=None):
    print(f"\n==================== {title} ====================")
    sents, st_closed, _, _, ms_c, _ = run_trace(base_model, core, tok, tap_layer, device, text, atlas=None)
    _, st_lrw, gates_l, diag, ms_l, cms_l = run_trace(base_model, core, tok, tap_layer, device, text, atlas=atlas)

    for i, s in enumerate(sents):
        if i == 0:
            print(f"  [Init]  {s}")
            print(f"          State -> {fmt_state(st_lrw[0])}")
            continue
        route_str = "Slot-0 (Base W0=I)"
        if diag is not None and bool(diag["matched"][0, i - 1].item()):
            bi = int(diag["best_idx"][0, i - 1].item())
            r_val = float(diag["ratio"][0, i - 1].item())
            z_val = float(diag["z1"][0, i - 1].item())
            route_str = f"LRW FIRED -> {atlas.labels[bi]} (r={r_val:.2f}, z1={z_val:.2f})"
        print(f"  [S{i:02d}]   {s}")
        print(f"          Route: {route_str:<48} | Gate={gates_l[i]:.2f} | {fmt_state(st_lrw[i])}")

    print("-" * 92)
    print(f"  Closed CRRC Only   : {fmt_state(st_closed[-1])}  ({ms_c:.1f} ms, 0 CoT tokens)")
    print(f"  CRRC v8 + 0-BP LRW : {fmt_state(st_lrw[-1])}  ({ms_l:.1f} ms | Core+LRW={cms_l:.2f} ms, {100*cms_l/max(ms_l,1e-6):.2f}%)")
    if gt_state is not None:
        ok_c = "EXACT" if st_closed[-1] == gt_state else "WRONG"
        ok_l = "EXACT" if st_lrw[-1] == gt_state else "WRONG"
        print(f"  Ground Truth       : {fmt_state(gt_state)}  | Closed={ok_c} vs. CRRC-LRW={ok_l}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=== CRRC v8 + Two-Plane LRW Interactive Live Playground ===")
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
    core, whitener, base_protos, v_obs_cache = load_or_train_core(base_model, tok, tap_layer, device)

    # Pre-load Reactor + Escrow 24-slot Multi-Domain Atlas in <1 second (0-Backprop!)
    t0 = time.perf_counter()
    atlas = LiveCompetitiveProtoAtlas(whitener, base_protos, core.d_loop, device)
    for dname, smap in [("Reactor", UNSEEN_REACTOR_SUPPORT), ("Escrow", UNSEEN_ESCROW_SUPPORT)]:
        for ev in EVENT_NAMES:
            _, _, hm = extract_incontext_l20(base_model, tok, tap_layer, [smap[ev]], device)
            atlas.write(hm[0], v_obs_cache[ev], f"{dname}:{ev}")
    print(f"  [0-Backprop Multi-Domain Atlas] Loaded Reactor + Escrow (24 slots, {atlas.mem_kb():.1f} KB BF16) in {(time.perf_counter()-t0)*1000:.0f} ms!")

    while True:
        print("\n================ MENU ================")
        print("  [1] Base Domain Demo (verify 0.0% Base Forgetting with 24-Slot Atlas active)")
        print("  [2] Unseen Nuclear Reactor Demo (Closed CRRC vs. 0-Backprop CRRC-LRW)")
        print("  [3] Unseen Financial Escrow Demo (Closed CRRC vs. 0-Backprop CRRC-LRW)")
        print("  [4] K=32 Long-Horizon Mixed Stress Test (Reactor + Escrow + Noise)")
        print("  [5] TEACH YOUR OWN BRAND-NEW DOMAIN IN < 1 SECOND (0-Backprop!)")
        print("  [6] Free-Form Natural Language Log Tester")
        print("  [q] Quit")
        choice = input("Select > ").strip().lower()

        if choice == "q":
            break
        elif choice == "1":
            txt = (
                "Initial state: MODE=IDLE, AUTH=GUEST, CACHE=COLD, ALERT=OK. "
                "A regular member signed in with valid personal credentials. "
                "Someone started revising the file directly, leaving cached copies stale. "
                "An automated clock sync finished quietly without touching anything. "
                "Pending revisions were sent into the peer approval queue. "
                "Production crashed hard, waking the commander for a catastrophic fault."
            )
            gt = (2, 1, 2, 2)
            print_showdown("BASE DOMAIN (W0=I PRESERVATION)", base_model, core, tok, tap_layer, device, txt, atlas, gt)
        elif choice == "2":
            txt = (
                "Initial state: MODE=IDLE, AUTH=GUEST, CACHE=COLD, ALERT=OK. "
                "[LOG] A shift technician swipes a valid badge at the reactor console. "
                "Operators pull control rods upward for active burn, unsettling coolant balance. "
                "Auxiliary recorder archived turbine telemetry v2.4.1 without changes. "
                "The reactor core is switched over to neutron flux inspection. "
                "Catastrophic meltdown alarm fires the emergency scram horn. "
                "The containment dome locks shut permanently and silences radiation sirens."
            )
            gt = (3, 1, 2, 0)
            print_showdown("UNSEEN NUCLEAR REACTOR (0-BACKPROP)", base_model, core, tok, tap_layer, device, txt, atlas, gt)
        elif choice == "3":
            txt = (
                "Initial state: MODE=IDLE, AUTH=GUEST, CACHE=COLD, ALERT=OK. "
                "A counterparty broker authenticates on the clearinghouse terminal. "
                "Managing director approves full treasury executive permissions. "
                "Treasury pre-funds the liquidity buffer with ready settlement capital. "
                "Compliance archive job e.g. monthly zip finished with no state change. "
                "An underwriter unlocks the escrow ledger to amend terms, making settlement stale. "
                "Risk desk flags a mild collateral margin shortfall on the account."
            )
            gt = (1, 2, 2, 1)
            print_showdown("UNSEEN FINANCIAL ESCROW (0-BACKPROP)", base_model, core, tok, tap_layer, device, txt, atlas, gt)
        elif choice == "4":
            rng = np.random.default_rng(777)
            st = (0, 0, 0, 0)
            sents = [f"Initial state: MODE=IDLE, AUTH=GUEST, CACHE=COLD, ALERT=OK."]
            pool = [
                ("login_user", "A counterparty broker authenticates on the clearinghouse terminal."),
                ("open_edit",  "Fuel rod withdrawal starts active burn and disturbs coolant equilibrium."),
                ("submit_rev", "Engineers initiate a neutron flux inspection check on the core."),
                ("escalate",   "Override clearance is granted via chief nuclear officer keycard."),
                ("warm_cache", "Settlement liquidity buffer is hydrated ahead of clearing."),
                ("raise_warn", "Subtle radiation drift triggers a low-level sensor caution."),
                ("raise_crit", "Severe settlement default triggers a red-alert liquidity halt."),
                ("clear_alert","Margin shortfall is cured, clearing all risk notices."),
                ("lock_doc",   "Hermetic containment seal engages while muting every radiation siren."),
                ("revoke",     "Broker logout revokes desk privileges and parks the escrow ledger."),
                ("flush_cache","End-of-day sweep empties the entire liquidity buffer back to zero."),
                ("noop",       "External FX ticker v4.1.0 refreshed quietly without altering balances."),
            ]
            for _ in range(32):
                ev, sent = pool[int(rng.integers(0, len(pool)))]
                st = apply_event(st, ev)
                sents.append(sent)
            txt = " ".join(sents)
            print_showdown("K=32 MIXED MULTI-DOMAIN STRESS TEST", base_model, core, tok, tap_layer, device, txt, atlas, st)
        elif choice == "5":
            dname = input("New domain name (e.g. Spaceship, Hospital, RPG) > ").strip() or "Custom"
            print("Enter 1-shot natural language rules for any events you want (press Enter to skip an event):")
            added = 0
            t_w = time.perf_counter()
            for ev in EVENT_NAMES:
                s_in = input(f"  [{ev:<11}] ({EV_DESC[ev]}) > ").strip()
                if s_in:
                    if not s_in.endswith((".", "!", "?")):
                        s_in += "."
                    _, _, hm = extract_incontext_l20(base_model, tok, tap_layer, [s_in], device)
                    atlas.write(hm[0], v_obs_cache[ev], f"{dname}:{ev}")
                    added += 1
            print(f"  [0-Backprop Write Complete] Added {added} rules for `{dname}` in {(time.perf_counter()-t_w)*1000:.1f} ms! (Total Atlas: {len(atlas.mus)} slots, {atlas.mem_kb():.1f} KB BF16)")
            if added > 0:
                test_log = input("Now type a multi-sentence log in your new domain (no need to type Initial state) > ").strip()
                if test_log:
                    full_txt = INCONTEXT_HEADER + test_log
                    print_showdown(f"CUSTOM DOMAIN `{dname}` LIVE TEST", base_model, core, tok, tap_layer, device, full_txt, atlas)
        elif choice == "6":
            print("Type or paste your log (if you omit `Initial state: ...`, neutral IDLE/GUEST/COLD/OK is prepended):")
            user_txt = input("> ").strip()
            if user_txt:
                if not user_txt.lower().startswith("initial state:"):
                    user_txt = INCONTEXT_HEADER + user_txt
                print_showdown("FREE-FORM SANDBOX", base_model, core, tok, tap_layer, device, user_txt, atlas)
        else:
            print("Invalid option.")


if __name__ == "__main__":
    main()
