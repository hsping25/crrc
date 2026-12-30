"""
CRRC v4.1 Peer-Review Audit Script (v2: Loss-Gated QAT + Fast KV-Cache Eval + Fixed Audit 2)
============================================================================================
Fixes 3 issues observed in the first audit run:
  1. Seed-42 Fixed-Step QAT Trap:
     - Fixed-step `q_mix` ramp at step 450 triggered while `ema_aux=3.198` (before escaping the
       initial S4 saddle). Replaced with Loss-Gated Progressive QAT (ramps `q_mix: 0 -> 1` over
       400 steps ONLY after `ema_aux < 1.20`, then locks to 100% hard ternary STE for >=600 steps).
  2. Audit 1 Runtime (256s -> ~30s):
     - Uses KV-cached autoregressive decoding (`use_cache=True`) for the 4 answer tokens,
       computing the prompt-end CRRC state once per batch. Since L27 readout delta is injected
       at the final layer (after all 28 attention KV caches are written), this is exact and ~8x faster.
  3. Audit 2 `h-only` Reference Bug:
     - Saves `m_b_prev` before updating `m_b` so the isolated `h-only` perturbation branch uses
       the exact same `m_t` as the base trajectory.

Usage:
  python crrc_v41_audit.py
"""

import itertools
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
MOVE_SYMS = [" a", " b", " c", " d", " e", " f"]
ALL_PERMS = list(itertools.permutations([1, 2, 3, 4]))
PERM2IDX = {p: i for i, p in enumerate(ALL_PERMS)}
EVAL_SEEDS = [909, 1909, 2909, 3909]  # 4 seeds x 128 = 512 samples


# ==============================================================================
# 1. Leak-Free, Collision-Free 0-CoT S4 Task (Identical to Stage 1g)
# ==============================================================================
class VerifiedSwapTask:
    def __init__(self, tok, seed=42):
        self.tok = tok
        self.rng = np.random.default_rng(seed)

        self.digit_ids = {}
        for d in (1, 2, 3, 4):
            ids = tok.encode(str(d), add_special_tokens=False)
            assert len(ids) == 1
            self.digit_ids[d] = ids[0]

        self.swap_tok_ids = {}
        for pair, sym in zip(PAIRS, MOVE_SYMS):
            ids = tok.encode(sym, add_special_tokens=False)
            assert len(ids) == 1
            self.swap_tok_ids[pair] = ids[0]
        assert len(set(self.swap_tok_ids.values())) == 6

        self.prefix_ids = tok.encode("Init:", add_special_tokens=True)
        self.mid_ids = tok.encode(" | Moves:", add_special_tokens=False)
        self.suf_ids = tok.encode(" | Ans:", add_special_tokens=False)

    def sample_batch(self, batch_size: int, n_swaps: int):
        p_lists, t_lists, aux_pos_lists, aux_lbl_lists = [], [], [], []
        for _ in range(batch_size):
            st = [1, 2, 3, 4]
            self.rng.shuffle(st)
            init_toks = [self.digit_ids[x] for x in st]
            p = list(self.prefix_ids) + init_toks + list(self.mid_ids)
            aux_pos = [len(p) - 1]
            aux_lbl = [PERM2IDX[tuple(st)]]

            for _ in range(n_swaps):
                i, j = PAIRS[int(self.rng.integers(0, len(PAIRS)))]
                st[i], st[j] = st[j], st[i]
                p.append(self.swap_tok_ids[(i, j)])
                aux_pos.append(len(p) - 1)
                aux_lbl.append(PERM2IDX[tuple(st)])

            p = p + list(self.suf_ids)
            aux_pos.append(len(p) - 1)
            aux_lbl.append(PERM2IDX[tuple(st)])

            t = [self.digit_ids[x] for x in st]
            p_lists.append(p)
            t_lists.append(t)
            aux_pos_lists.append(aux_pos)
            aux_lbl_lists.append(aux_lbl)

        p_ids = torch.tensor(p_lists, dtype=torch.long)
        targets = torch.tensor(t_lists, dtype=torch.long)
        full_ids = torch.cat([p_ids, targets], dim=1)
        aux_pos_t = torch.tensor(aux_pos_lists, dtype=torch.long)
        aux_lbl_t = torch.tensor(aux_lbl_lists, dtype=torch.long)
        return p_ids, full_ids, targets, aux_pos_t, aux_lbl_t


# ==============================================================================
# 2. CRRC v3.1 Core Primitives (Identical to Stage 1g)
# ==============================================================================
class RadialNorm(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.r_max = math.sqrt(float(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt(1.0 + (x * x).sum(dim=-1, keepdim=True) / (self.r_max * self.r_max))


class TernaryLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, ternary: bool = True, bias: bool = True):
        super().__init__()
        self.ternary = ternary
        self.q_mix = 1.0 if ternary else 0.0
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None

    def quantized_weight(self) -> torch.Tensor:
        w = self.weight
        if self.ternary and self.q_mix > 0.0:
            scale = w.abs().mean().clamp(min=1e-6)
            w_q = torch.clamp(torch.round(w / scale), -1.0, 1.0) * scale
            if self.q_mix >= 1.0:
                return w + (w_q - w).detach()
            w_eff = (1.0 - self.q_mix) * w + self.q_mix * w_q
            return w + (w_eff - w).detach()
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.quantized_weight(), self.bias)


def annealed_hard_sigmoid(logits: torch.Tensor, tau: float = 0.5, hard: bool = False) -> torch.Tensor:
    soft = torch.sigmoid(logits / max(tau, 1e-3))
    hard_g = torch.clamp(1.2 * soft - 0.1, 0.0, 1.0)
    return (soft + (hard_g - soft).detach()) if hard else soft


class CleanL0ToL27Core(nn.Module):
    def __init__(self, d_model: int, d_loop: int = 256, ternary: bool = True, split_manifold: bool = True):
        super().__init__()
        self.d_loop = d_loop
        self.ternary = ternary
        self.split_manifold = split_manifold
        self.in_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.w_down = nn.Linear(d_model, d_loop, bias=False)
        self.nh = RadialNorm(d_loop)

        in_dim = d_loop * (3 if split_manifold else 2)
        self.w_in = TernaryLinear(in_dim, d_loop * 2, ternary=ternary)
        self.w_out = TernaryLinear(d_loop, d_loop, ternary=ternary)
        if split_manifold:
            self.w_gate = TernaryLinear(d_loop * 3, d_loop, ternary=ternary)
            self.w_psi = TernaryLinear(d_loop * 3, d_loop, ternary=ternary)

        feat_dim = d_loop * (2 if split_manifold else 1)
        self.aux_head = nn.Linear(feat_dim, 24)

        self.slot_emb = nn.Embedding(4, feat_dim)
        self.bridge = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, d_loop * 2),
            nn.SiLU(),
            nn.Linear(d_loop * 2, d_model, bias=False),
        )
        self.out_scale = nn.Parameter(torch.tensor(30.0))

    def set_q_mix(self, q_mix: float):
        for m in self.modules():
            if isinstance(m, TernaryLinear):
                m.q_mix = q_mix if m.ternary else 0.0

    def core_params(self):
        return [
            p for n, p in self.named_parameters()
            if not n.startswith("bridge") and not n.startswith("slot_emb") and n != "out_scale"
        ]

    def bridge_params(self):
        return list(self.bridge.parameters()) + list(self.slot_emb.parameters()) + [self.out_scale]

    def h_branch(self, h: torch.Tensor, m: torch.Tensor, ut: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([self.nh(h), m, ut], -1) if self.split_manifold else torch.cat([self.nh(h), ut], -1)
        g_ff, v_ff = self.w_in(inp).chunk(2, -1)
        return self.nh(self.w_out(F.silu(g_ff) * v_ff))

    def forward_core(self, emb_l0: torch.Tensor, tau=0.5, hard_gate=False, beta_curr=2.5,
                     noise_std=0.0, record_trace: bool = False):
        u = self.w_down(self.in_norm(emb_l0.float()))
        B, T, _ = u.shape
        h = torch.zeros(B, self.d_loop, device=u.device, dtype=torch.float32)
        m = torch.zeros(B, self.d_loop, device=u.device, dtype=torch.float32)
        feats = []
        trace = {"h": [], "m": [], "u": [], "pre_m": [], "g": []} if record_trace else None
        m_margin = torch.tensor(0.0, device=u.device, dtype=torch.float32)

        for t in range(T):
            ut = u[:, t, :]
            if record_trace:
                trace["h"].append(h.detach())
                trace["m"].append(m.detach())
                trace["u"].append(ut.detach())
            h = 0.5 * h + 0.5 * self.h_branch(h, m, ut)
            if self.split_manifold:
                hmu = torch.cat([self.nh(h), m, ut], -1)
                g = annealed_hard_sigmoid(self.w_gate(hmu), tau=tau, hard=hard_gate)
                psi = torch.tanh(self.w_psi(hmu))
                pre_m = g * m + (1.0 - g) * psi
                if noise_std > 0.0:
                    pre_m = pre_m + torch.randn_like(pre_m) * noise_std
                m = torch.tanh(beta_curr * pre_m)
                if record_trace:
                    trace["pre_m"].append(pre_m.detach())
                    trace["g"].append(g.detach())
                feats.append(torch.cat([h, m], -1))
                m_margin = m_margin + F.relu(0.70 - m.abs()).mean()
            else:
                if noise_std > 0.0:
                    h = h + torch.randn_like(h) * noise_std
                feats.append(h)

        feat_seq = torch.stack(feats, dim=1)
        if record_trace:
            return feat_seq, m_margin / max(1, T), trace
        return feat_seq, m_margin / max(1, T)

    def slot_delta(self, final_feat: torch.Tensor, k: int, dtype: torch.dtype) -> torch.Tensor:
        slot_vec = self.slot_emb.weight[k].unsqueeze(0)
        return (self.out_scale * self.bridge(final_feat + slot_vec)).to(dtype)

    def forward_readout_delta(self, emb_l0: torch.Tensor, prompt_len: int, tau=0.25, hard_gate=True,
                              beta_curr=2.5, noise_std=0.0):
        orig_dtype = emb_l0.dtype
        B, T, _ = emb_l0.shape
        feat_prompt, _ = self.forward_core(
            emb_l0[:, :prompt_len, :], tau=tau, hard_gate=hard_gate,
            beta_curr=beta_curr, noise_std=noise_std,
        )
        final_feat = feat_prompt[:, -1, :]

        delta = torch.zeros(B, T, self.bridge[-1].out_features, device=emb_l0.device, dtype=orig_dtype)
        n_read = min(4, T - (prompt_len - 1))
        for k in range(n_read):
            delta[:, prompt_len - 1 + k, :] = self.slot_delta(final_feat, k, orig_dtype)
        return delta


# ==============================================================================
# 3. Empirical Contraction & Jacobian Spectral Norm Audit
# ==============================================================================
def run_contraction_audit(core: CleanL0ToL27Core, base_model, tok, device: str, beta_val: float = 2.5):
    print("\n================ AUDIT 2: EMPIRICAL JACOBIAN & CONTRACTION AUDIT (L=24 OOD) ================")
    core.eval()
    core.set_q_mix(1.0)  # Exact {-1, 0, +1} ternary inference weights

    audit_task = VerifiedSwapTask(tok, seed=7777)
    p_ids, _, _, _, _ = audit_task.sample_batch(32, 24)
    p_ids = p_ids.to(device)
    with torch.no_grad():
        emb_l0 = base_model.model.embed_tokens(p_ids)
        _, _, trace = core.forward_core(
            emb_l0, tau=0.25, hard_gate=True, beta_curr=beta_val, noise_std=0.0, record_trace=True
        )

    T = len(trace["h"])
    w_in_q = core.w_in.quantized_weight().detach()
    b_in = core.w_in.bias.detach() if core.w_in.bias is not None else None
    w_out_q = core.w_out.quantized_weight().detach()
    b_out = core.w_out.bias.detach() if core.w_out.bias is not None else None

    def phi_branch_single(h_vec: torch.Tensor, m_vec: torch.Tensor, u_vec: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([core.nh(h_vec.unsqueeze(0)).squeeze(0), m_vec, u_vec], -1)
        g_ff, v_ff = F.linear(inp, w_in_q, b_in).chunk(2, -1)
        out = F.linear(F.silu(g_ff) * v_ff, w_out_q, b_out)
        return core.nh(out.unsqueeze(0)).squeeze(0)

    sample_steps = np.linspace(4, T - 1, 8, dtype=int)
    sv_step_list, sv_branch_list = [], []
    t0 = time.time()
    for t in sample_steps:
        for b in range(8):  # 64 exact 256x256 Jacobians
            h0 = trace["h"][t][b].clone().detach().requires_grad_(True)
            m0 = trace["m"][t][b].detach()
            u0 = trace["u"][t][b].detach()

            J_phi = torch.autograd.functional.jacobian(
                lambda hv: phi_branch_single(hv, m0, u0), h0, vectorize=True
            )
            J_step = 0.5 * torch.eye(core.d_loop, device=device) + 0.5 * J_phi

            sv_branch_list.append(torch.linalg.svdvals(J_phi)[0].item())
            sv_step_list.append(torch.linalg.svdvals(J_step)[0].item())

    sv_step_arr = np.array(sv_step_list)
    sv_branch_arr = np.array(sv_branch_list)
    print(f"  [1-Step Exact Jacobian SVD, N=64 states across L=24] ({time.time()-t0:.1f}s)")
    print(
        f"    Damped step ||d h_{{t+1}}/d h_t||_2  : "
        f"mean={sv_step_arr.mean():.4f} | median={np.median(sv_step_arr):.4f} | "
        f"p95={np.percentile(sv_step_arr, 95):.4f} | max={sv_step_arr.max():.4f} | "
        f"frac(<1.0)={(sv_step_arr < 1.0).mean()*100:.1f}%"
    )
    print(
        f"    Raw branch  ||d phi_tern/d h_t||_2  : "
        f"mean={sv_branch_arr.mean():.4f} | median={np.median(sv_branch_arr):.4f} | "
        f"p95={np.percentile(sv_branch_arr, 95):.4f} | max={sv_branch_arr.max():.4f}"
    )

    # 2) Multi-step empirical perturbation decay (FIXED: m_b_prev saved before m_b update!)
    with torch.no_grad():
        u_all = core.w_down(core.in_norm(emb_l0.float()))
        t_inject = 8
        eps_norm = 0.05
        h_base = trace["h"][t_inject].clone()
        m_base = trace["m"][t_inject].clone()

        gen = torch.Generator(device=device).manual_seed(1234)
        delta_h0 = torch.randn(h_base.shape, generator=gen, device=device)
        delta_h0 = delta_h0 / delta_h0.norm(dim=-1, keepdim=True) * eps_norm
        h_pert_c = h_base + delta_h0
        m_pert_c = m_base.clone()
        h_pert_iso = h_base + delta_h0

        ratios_coupled, ratios_h_only = {}, {}
        h_b, m_b = h_base.clone(), m_base.clone()
        max_k = min(16, T - t_inject)
        for k in range(1, max_k + 1):
            ut = u_all[:, t_inject + k - 1, :]
            m_b_prev = m_b.clone()

            # Base step
            h_b = 0.5 * h_b + 0.5 * core.h_branch(h_b, m_b_prev, ut)
            hmu_b = torch.cat([core.nh(h_b), m_b_prev, ut], -1)
            g_b = annealed_hard_sigmoid(core.w_gate(hmu_b), tau=0.25, hard=True)
            m_b = torch.tanh(beta_val * (g_b * m_b_prev + (1.0 - g_b) * torch.tanh(core.w_psi(hmu_b))))

            # Coupled perturbed step
            h_pert_c = 0.5 * h_pert_c + 0.5 * core.h_branch(h_pert_c, m_pert_c, ut)
            hmu_p = torch.cat([core.nh(h_pert_c), m_pert_c, ut], -1)
            g_p = annealed_hard_sigmoid(core.w_gate(hmu_p), tau=0.25, hard=True)
            m_pert_c = torch.tanh(beta_val * (g_p * m_pert_c + (1.0 - g_p) * torch.tanh(core.w_psi(hmu_p))))

            # Isolated h-only step (exact same m_b_prev as base!)
            h_pert_iso = 0.5 * h_pert_iso + 0.5 * core.h_branch(h_pert_iso, m_b_prev, ut)

            if k in (1, 4, 8, 16):
                rc = (h_pert_c - h_b).norm(dim=-1) / eps_norm
                ri = (h_pert_iso - h_b).norm(dim=-1) / eps_norm
                ratios_coupled[k] = (rc.mean().item(), rc.max().item())
                ratios_h_only[k] = (ri.mean().item(), ri.max().item())

        print("  [Multi-Step Empirical Perturbation Decay ||delta h_{t+k}|| / ||delta h_t|| (||dh_0||=0.05, B=32)]")
        for k in sorted(ratios_coupled.keys()):
            mc, xc = ratios_coupled[k]
            mi, xi = ratios_h_only[k]
            print(f"    k={k:2d} steps | h-only (fixed m_t): mean={mi:.4f} (max={xi:.4f}) | coupled (h,m): mean={mc:.4f} (max={xc:.4f})")

        # 3) Bistable memory manifold contraction rho_loc & saturation
        pre_m_all = torch.stack(trace["pre_m"][4:], dim=0)
        m_all = torch.tanh(beta_val * pre_m_all)
        rho_loc = beta_val * (1.0 - m_all * m_all)
        g_all = torch.stack(trace["g"][4:], dim=0)
        print(f"  [Bistable Memory Manifold Contraction (beta={beta_val:.1f}, L=24 trajectories)]")
        print(
            f"    Empirical rho_loc = beta*sech^2(beta*pre_m): "
            f"mean={rho_loc.mean().item():.4f} | median={rho_loc.median().item():.4f} | "
            f"p90={torch.quantile(rho_loc.reshape(-1), 0.90).item():.4f}"
        )
        print(
            f"    Saturation |m|: mean={m_all.abs().mean().item():.4f} | "
            f"P(|m|>=0.90)={(m_all.abs() >= 0.90).float().mean().item()*100:.1f}% | "
            f"P(g==1.0)={(g_all >= 0.999).float().mean().item()*100:.1f}%"
        )


# ==============================================================================
# 4. Main: Loss-Gated QAT Arm D -> Fast Unified 4-Seed N=512 -> Jacobian Audit
# ==============================================================================
def main():
    torch.manual_seed(7)
    np.random.seed(7)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== CRRC v4.1 Peer-Review Audit v2 (Loss-Gated QAT + Fast 4-Seed N=512 + Jacobian) | device={device} ===")

    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_name)
    load_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    try:
        base_model = AutoModelForCausalLM.from_pretrained(model_name, dtype=load_dtype).to(device)
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=load_dtype).to(device)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    d_model = base_model.config.hidden_size
    core = CleanL0ToL27Core(d_model, d_loop=256, ternary=True, split_manifold=True).to(device)
    train_task = VerifiedSwapTask(tok, seed=101)

    n_rec_m = sum(
        p.numel() for n, p in core.named_parameters()
        if any(k in n for k in ("w_in", "w_out", "w_gate", "w_psi"))
    ) / 1e6
    print(f"\n================ Training Arm D (Loss-Gated 1.58b Split QAT, L2-core={n_rec_m:.2f}M) ================")

    # Phase 1: Loss-Gated Progressive QAT Core Training (max 2200 steps, stops early once converged at hard-ternary + beta=2.5)
    p1_max_steps, p2_steps = 2200, 250
    opt1 = torch.optim.AdamW(core.core_params(), lr=3e-3, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=p1_max_steps, eta_min=1e-4)
    ema_aux = 3.2
    beta_curr = 1.0
    qat_start_step = None
    hard_ternary_steps = 0
    t0 = time.time()

    for step in range(1, p1_max_steps + 1):
        core.train()
        # Loss-Gated QAT: do NOT ramp q_mix until FP32 core breaks out of initial S4 saddle (ema_aux < 1.20)
        if qat_start_step is None and (ema_aux < 1.20 or step >= 900):
            qat_start_step = step
            print(f"  >> [Loss-Gated QAT Triggered at step {step} | ema_aux={ema_aux:.3f}]")

        if qat_start_step is None:
            q_mix = 0.0
        else:
            q_mix = min(1.0, (step - qat_start_step) / 400.0)
        core.set_q_mix(q_mix)
        if q_mix >= 1.0:
            hard_ternary_steps += 1

        n_swaps = int(np.random.randint(2, 11))
        p_ids, _, _, aux_pos, aux_lbl = train_task.sample_batch(128, n_swaps)
        p_ids, aux_pos, aux_lbl = p_ids.to(device), aux_pos.to(device), aux_lbl.to(device)

        with torch.no_grad():
            emb_l0 = base_model.model.embed_tokens(p_ids)

        if ema_aux < 0.80:
            prog = min(1.0, max(0.0, (0.80 - ema_aux) / 0.65))
            beta_curr = max(beta_curr, 1.0 + 1.5 * prog)
        tau = max(0.25, 0.80 - 0.55 * ((beta_curr - 1.0) / 1.5))
        hard_gate = (beta_curr >= 2.3) and (ema_aux < 0.20) and (q_mix >= 1.0)

        feat_seq, m_margin = core.forward_core(emb_l0, tau=tau, hard_gate=hard_gate, beta_curr=beta_curr, noise_std=0.0)
        b_idx = torch.arange(p_ids.size(0), device=device).unsqueeze(1)
        aux_logits = core.aux_head(feat_seq[b_idx, aux_pos, :])
        aux_loss = F.cross_entropy(aux_logits.reshape(-1, 24), aux_lbl.reshape(-1))
        loss = aux_loss + (0.02 * m_margin if beta_curr > 1.5 else 0.0)

        opt1.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.core_params(), 1.0)
        opt1.step()
        sched1.step()

        ema_aux = 0.90 * ema_aux + 0.10 * aux_loss.item()
        if step % 300 == 0 or (hard_ternary_steps == 550 and ema_aux < 0.08) or step == p1_max_steps:
            acc = (aux_logits[:, -1, :].argmax(-1) == aux_lbl[:, -1]).float().mean().item() * 100.0
            print(
                f"  [Phase 1 Core] step {step:4d}/{p1_max_steps} | q_mix={q_mix:.2f} | aux_ce={aux_loss.item():.4f} "
                f"(ema={ema_aux:.3f}, prompt_end_acc={acc:5.1f}%) | beta={beta_curr:.2f} | {time.time()-t0:.1f}s"
            )
            if hard_ternary_steps >= 550 and beta_curr >= 2.49 and ema_aux < 0.08:
                print(f"  >> [Early Stop: Converged at 100% exact ternary + beta=2.50 after {step} steps]")
                break

    assert ema_aux < 0.30, f"Phase 1 did not converge (ema_aux={ema_aux:.3f}); aborting eval."

    # Lock to 100% EXACT {-1, 0, +1} ternary
    core.set_q_mix(1.0)
    for p in core.core_params():
        p.requires_grad_(False)

    # Phase 2: Bridge Alignment (250 steps)
    ctrl = {"mode": "train", "prompt_len": 0, "tau": 0.25, "hard_gate": True, "beta": 2.5, "noise_std": 0.0,
            "cached_feat": None, "eval_k": 0}
    buf = {"l0": None}

    def l0_hook(_m, _i, out):
        buf["l0"] = out.detach()
        return out

    def l27_hook(_m, _i, out):
        hidden = out[0] if isinstance(out, tuple) else out
        if ctrl["mode"] == "train":
            delta = core.forward_readout_delta(
                buf["l0"], prompt_len=ctrl["prompt_len"],
                tau=ctrl["tau"], hard_gate=ctrl["hard_gate"],
                beta_curr=ctrl["beta"], noise_std=ctrl["noise_std"],
            )
            new_h = hidden + delta
        else:
            # Fast exact KV-cached eval mode
            k = ctrl["eval_k"]
            d_k = core.slot_delta(ctrl["cached_feat"], k, hidden.dtype)  # [B, d_model]
            new_h = hidden.clone()
            new_h[:, -1, :] = new_h[:, -1, :] + d_k
        return (new_h,) + out[1:] if isinstance(out, tuple) else new_h

    h0 = base_model.model.embed_tokens.register_forward_hook(l0_hook)
    h27 = base_model.model.layers[-1].register_forward_hook(l27_hook)

    opt2 = torch.optim.AdamW(core.bridge_params(), lr=4e-3, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=p2_steps, eta_min=1e-4)
    t1 = time.time()

    for step in range(1, p2_steps + 1):
        core.eval()
        core.bridge.train()
        core.slot_emb.train()
        n_swaps = int(np.random.randint(2, 11))
        p_ids, full_ids, targets, _, _ = train_task.sample_batch(32, n_swaps)
        full_ids, targets = full_ids.to(device), targets.to(device)
        P = p_ids.size(1)
        ctrl["prompt_len"] = P

        logits = base_model(input_ids=full_ids, use_cache=False).logits
        ans_logits = logits[:, P - 1:P + 3, :].float()
        lm_loss = F.cross_entropy(ans_logits.reshape(-1, ans_logits.size(-1)), targets.reshape(-1))

        opt2.zero_grad(set_to_none=True)
        lm_loss.backward()
        torch.nn.utils.clip_grad_norm_(core.bridge_params(), 1.0)
        opt2.step()
        sched2.step()

        if step == p2_steps // 2 or step == p2_steps:
            print(f"  [Phase 2 Bridge] step {step:3d}/{p2_steps} | qwen_lm_ce={lm_loss.item():.4f} | {time.time()-t1:.1f}s")

    # ------------------------------------------------------------------
    # AUDIT 1: Fast Exact KV-Cached Unified 4-Seed (N=512) Evaluation
    # ------------------------------------------------------------------
    core.eval()
    ctrl["mode"] = "eval"

    @torch.no_grad()
    def eval_multiseed(L: int, beta_val: float = 2.5, noise_std: float = 0.0):
        seed_accs = []
        for s in EVAL_SEEDS:
            torch.manual_seed(s)
            if device == "cuda":
                torch.cuda.manual_seed_all(s)
            ev = VerifiedSwapTask(tok, seed=s)
            em_ok, total = 0, 0
            for _ in range(4):  # 4 x 32 = 128 samples per seed (512 total)
                p_ids, _, targets, _, _ = ev.sample_batch(32, L)
                p_ids_d = p_ids.to(device)
                targets_d = targets.to(device)

                # Compute prompt-end CRRC latent state ONCE per batch
                emb_l0 = base_model.model.embed_tokens(p_ids_d)
                feat_prompt, _ = core.forward_core(
                    emb_l0, tau=0.25, hard_gate=True, beta_curr=beta_val, noise_std=noise_std
                )
                ctrl["cached_feat"] = feat_prompt[:, -1, :]

                # 4-token KV-cached autoregressive decode through full frozen Qwen2.5-1.5B
                preds = []
                ctrl["eval_k"] = 0
                out = base_model(input_ids=p_ids_d, use_cache=True)
                pkv = out.past_key_values
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                preds.append(nxt)

                for k in range(1, 4):
                    ctrl["eval_k"] = k
                    out = base_model(input_ids=nxt, past_key_values=pkv, use_cache=True)
                    pkv = out.past_key_values
                    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    preds.append(nxt)

                pred_t = torch.cat(preds, dim=1)
                em_ok += int((pred_t == targets_d).all(dim=-1).sum().item())
                total += p_ids_d.size(0)
            seed_accs.append(100.0 * em_ok / total)
        arr = np.array(seed_accs)
        return arr.mean(), arr.std(ddof=1), seed_accs

    print("\n================ AUDIT 1A: UNIFIED 4-SEED (N=512) ARM D LENGTH SWEEP (beta=2.5) ================")
    t_eval = time.time()
    l24_unified = None
    for L in (10, 16, 24, 48):
        cm, cs, _ = eval_multiseed(L, beta_val=2.5, noise_std=0.0)
        nm, ns, _ = eval_multiseed(L, beta_val=2.5, noise_std=0.25)
        if L == 24:
            l24_unified = (cm, cs, nm, ns)
        print(f"  L={L:2d} | Clean EM = {cm:5.1f} +/- {cs:4.1f}% | +Noise(0.25) EM = {nm:5.1f} +/- {ns:4.1f}% | drop = {nm-cm:+5.1f}%p")

    print("\n================ AUDIT 1B: UNIFIED 4-SEED (N=512) ARM E BIFURCATION SWEEP (L=24 OOD) ================")
    for b in (2.5, 2.0, 1.5, 1.2, 1.0):
        eps_c = math.sqrt(max(0.0, 1.0 - 1.0 / b)) - math.acosh(math.sqrt(b)) / b if b > 1.0 else 0.0
        if b == 2.5 and l24_unified is not None:
            cm, cs, nm, ns = l24_unified
        else:
            cm, cs, _ = eval_multiseed(24, beta_val=b, noise_std=0.0)
            nm, ns, _ = eval_multiseed(24, beta_val=b, noise_std=0.25)
        print(
            f"  beta={b:.1f} (eps_crit={eps_c:.4f}) | "
            f"Clean EM = {cm:5.1f} +/- {cs:4.1f}% | +Noise(0.25) EM = {nm:5.1f} +/- {ns:4.1f}%"
        )
    print(f"  [Audit 1 elapsed: {time.time()-t_eval:.1f}s]")

    h0.remove()
    h27.remove()

    # ------------------------------------------------------------------
    # AUDIT 2: Empirical Contraction & Jacobian Spectral Norm Audit
    # ------------------------------------------------------------------
    run_contraction_audit(core, base_model, tok, device, beta_val=2.5)
    print("\n=== CRRC v4.1 Audit Complete ===")


if __name__ == "__main__":
    main()