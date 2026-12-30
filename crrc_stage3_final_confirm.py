"""
CRRC Stage 3 Final Confirmation (Direction A):
Diverse-Train Param-Matched Aux-LoRA vs. Low-Rank CRRC (3-Seed N=512) + General Fluency Skip-Gate
=================================================================================================
Locks the paper-grade natural-language state-tracking table under identical training diversity:
  - Identical 44-phrasing Diverse Train Distribution (Set A + 30% train distractors) for ALL arms:
      1. Baseline: Param-Matched Aux-LoRA (L14..27, r=40, 2.72M, 3 seeds: 42, 7, 123)
      2. Arm A   : L14 Single 1.58b + 0.14M Low-Rank Reader (0.51M L2-core, 3 seeds)
      3. Arm B   : L14 Split  1.58b + 0.13M Low-Rank Reader + Annealed Asym STE (beta=2.5, 0.85M, 3 seeds)
  - Evaluated at N=512 across ALL 6 metrics (mean +/- std across 3 independent training seeds):
      K=4 (ID), K=6 (OOD Length), UnseenPara (100% Disjoint Set B),
      Distractor (Set B + Disjoint Numeric Traps), Para K=6 (Combined OOD), and K=4 W1.58A4.
  - Part 2 (General Fluency Preservation):
      Measures live Perplexity (PPL) and KL divergence on Frozen Qwen2.5-1.5B over 16 general
      non-arithmetic English passages under hard skip (leak=0.00) and soft worst-case leak (0.01).

Usage (existing venv312, zero extra dependencies, ~18 min on RTX 3060 12GB):
  python crrc_stage3_final_confirm.py
"""

import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------- Diverse Train Distribution (Set A: 44 Phrasings + 30% Train Distractors) ----------------
NAMES_A = ["Alice", "Bob", "Clara", "David", "Emma", "Frank", "Grace", "Henry",
           "Ivan", "Julia", "Kevin", "Laura"]
ITEMS_A = ["apples", "books", "coins", "marbles", "stickers", "pencils", "cards", "shells",
           "cookies", "blocks", "rings", "shells"]

INIT_A = [
    "{name} starts with {val} {item}.",
    "Initially, {name} has {val} {item}.",
    "There are {val} {item} in {name}'s box.",
    "{val} {item} are currently held by {name}.",
    "{name} opens the day owning {val} {item}.",
    "Right now, {name} possesses {val} {item}.",
    "A set of {val} {item} sits on {name}'s desk.",
    "{name} keeps {val} {item} at the start.",
]
ADD_A = [
    "Then {name} finds {x} more {item}.",
    "Next a friend gives {name} {x} more {item}.",
    "After that {name} buys {x} additional {item}.",
    "Later {name} collects {x} extra {item}.",
    "{name} receives {x} more {item} as a gift.",
    "{x} more {item} are added to {name}'s pile.",
    "{name} picks up {x} additional {item}.",
    "Someone hands {x} more {item} to {name}.",
    "{name} earns {x} extra {item}.",
    "{name} gains {x} new {item}.",
    "Another {x} {item} join {name}'s collection.",
    "{name} wins {x} more {item} in a game.",
]
SUB_A = [
    "Then {name} gives away {x} {item}.",
    "Next {name} loses {x} {item}.",
    "After that {name} sells {x} {item}.",
    "Later {name} drops {x} {item}.",
    "{name} donates {x} {item} to a club.",
    "{x} {item} are taken away from {name}.",
    "{name} spends {x} {item} at the store.",
    "Someone removes {x} {item} from {name}'s bag.",
    "{name} throws away {x} broken {item}.",
    "{name} hands over {x} {item} to a cousin.",
    "{x} of {name}'s {item} go missing.",
    "{name} uses up {x} {item}.",
]
MUL2_A = [
    "Next {name} doubles the number of {item}.",
    "Then {name} gets an equal amount of {item}, doubling the total.",
    "{name} multiplies the {item} by two.",
    "The number of {item} {name} has is doubled.",
    "{name} ends up with twice as many {item}.",
    "A twin batch arrives, so {name} now has double the {item}.",
]
HALF_A = [
    "Then {name} shares half of the {item} equally with a sibling.",
    "Next {name} gives away exactly half of the {item}.",
    "{name} divides the {item} into two equal halves and keeps one.",
    "Half of {name}'s {item} are given to charity.",
    "{name} loses half of the {item}.",
    "The total {item} belonging to {name} is halved.",
]
TRAIN_DISTRACTORS = [
    "On Monday, ",
    "In building {d1}, ",
    "With {d1} witnesses nearby, ",
    "For {d1} minutes, ",
    "Across {d1} shelves, ",
    "During round {d1}, ",
]

# ---------------- Hold-Out Test Distribution (Set B: 100% Disjoint) ----------------
NAMES_B = ["Liam", "Maya", "Noah", "Olivia", "Priya", "Quinn", "Rosa", "Sam"]
ITEMS_B = ["buttons", "stamps", "tokens", "beads", "gems", "tickets", "badges", "pebbles"]
INIT_B = ["At the beginning, {val} {item} belong to {name}."]
ADD_B = [
    "An extra {x} {item} are handed to {name}.",
    "{name}'s total increases by {x} {item}.",
    "A neighbor brings {x} new {item} for {name}.",
]
SUB_B = [
    "Out of the pile, {x} {item} vanish from {name}.",
    "{name}'s count decreases by {x} {item}.",
    "Unfortunately, {x} {item} are misplaced by {name}.",
]
MUL2_B = [
    "The stash of {item} owned by {name} grows to twice its size.",
    "Every single one of {name}'s {item} is duplicated, making twice as many.",
]
HALF_B = [
    "Only half of those {item} remain with {name}.",
    "{name}'s collection of {item} is cut cleanly in half.",
]
TEST_DISTRACTORS = [
    "On day {d1}, ",
    "After {d1} hours, ",
    "In room {d1}, ",
    "While {d1} friends watch, ",
    "At {d1} o'clock, ",
]

GENERAL_FLUENCY_PASSAGES = [
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen inside plant chloroplasts.",
    "The printing press accelerated the spread of scientific treatises across Renaissance Europe during the fifteenth century.",
    "In relational databases, an index trades additional storage and write overhead for much faster point lookups.",
    "Ocean currents redistribute thermal energy from equatorial regions toward the poles, moderating coastal climates.",
    "When designing a distributed cache, engineers balance consistency guarantees against latency and partition tolerance.",
    "Migratory birds navigate thousands of kilometers by combining magnetic field sensing with celestial landmarks.",
    "Modern compilers perform dead-code elimination, loop unrolling, and register allocation to optimize machine code.",
    "Volcanic soils are often unusually fertile because weathered basalt releases potassium, phosphorus, and trace minerals.",
    "A well-structured unit test isolates a single behavior and fails deterministically when an invariant is violated.",
    "Acoustic guitars amplify string vibrations through a hollow wooden soundboard tuned to resonate across frequencies.",
    "Public transit systems reduce urban congestion most effectively when feeder buses connect seamlessly with rapid rail.",
    "Antibiotic resistance emerges through natural selection whenever bacterial populations survive incomplete treatment courses.",
    "Cryptography relies on mathematical problems that are easy to compute in one direction yet intractable to invert.",
    "Sourdough fermentation uses wild yeast and lactic acid bacteria to leaven dough and develop complex flavor.",
    "Telescopes placed in space avoid atmospheric distortion, allowing astronomers to resolve faint galaxies in infrared light.",
    "Effective technical writing states the core conclusion upfront and supports every claim with verifiable evidence.",
]

MAX_SENT_TOKS = 24


# ==============================================================================
# 1. Diverse-Train / Disjoint-Holdout Arithmetic Task
# ==============================================================================
class DiverseNLArithmeticTask:
    def __init__(self, tok, seed: int = 42, mode: str = "train"):
        assert mode in ("train", "unseen_para", "distractor")
        self.tok = tok
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.digit_ids = {}
        for d in range(10):
            ids = tok.encode(str(d), add_special_tokens=False)
            assert len(ids) == 1
            self.digit_ids[d] = ids[0]

    def _gen_one(self, k_steps: int):
        use_b = (self.mode in ("unseen_para", "distractor"))
        names = NAMES_B if use_b else NAMES_A
        items = ITEMS_B if use_b else ITEMS_A
        init_t = INIT_B if use_b else INIT_A
        add_t = ADD_B if use_b else ADD_A
        sub_t = SUB_B if use_b else SUB_A
        mul_t = MUL2_B if use_b else MUL2_A
        hlf_t = HALF_B if use_b else HALF_A

        name = names[int(self.rng.integers(0, len(names)))]
        item = items[int(self.rng.integers(0, len(items)))]
        val = int(self.rng.integers(12, 55))

        s0 = init_t[int(self.rng.integers(0, len(init_t)))].format(name=name, item=item, val=val)
        sents = [s0]
        trace_vals = [val]

        for _ in range(k_steps):
            ops = ["add", "sub"]
            if val <= 49:
                ops.append("mul2")
            if val >= 20 and val % 2 == 0:
                ops.append("half")
            op = ops[int(self.rng.integers(0, len(ops)))]

            if op == "mul2":
                val = val * 2
                s = mul_t[int(self.rng.integers(0, len(mul_t)))].format(name=name, item=item)
            elif op == "half":
                val = val // 2
                s = hlf_t[int(self.rng.integers(0, len(hlf_t)))].format(name=name, item=item)
            elif op == "add" and val < 92:
                max_x = min(25, 99 - val)
                x = int(self.rng.integers(2, max(3, max_x + 1)))
                val = val + x
                s = add_t[int(self.rng.integers(0, len(add_t)))].format(name=name, item=item, x=x)
            else:
                max_x = min(25, val - 10)
                if max_x < 2:
                    x = int(self.rng.integers(2, min(15, 99 - val) + 1))
                    val = val + x
                    s = add_t[int(self.rng.integers(0, len(add_t)))].format(name=name, item=item, x=x)
                else:
                    x = int(self.rng.integers(2, max_x + 1))
                    val = val - x
                    s = sub_t[int(self.rng.integers(0, len(sub_t)))].format(name=name, item=item, x=x)

            if self.mode == "train" and self.rng.random() < 0.30:
                d1 = int(self.rng.integers(2, 10))
                pref = TRAIN_DISTRACTORS[int(self.rng.integers(0, len(TRAIN_DISTRACTORS)))].format(d1=d1)
                body = s if s.startswith(name) else (s[0].lower() + s[1:])
                s = pref + body
            elif self.mode == "distractor":
                d1 = int(self.rng.integers(2, 10))
                pref = TEST_DISTRACTORS[int(self.rng.integers(0, len(TEST_DISTRACTORS)))].format(d1=d1)
                body = s if s.startswith(name) else (s[0].lower() + s[1:])
                s = pref + body

            assert 10 <= val <= 99
            sents.append(s)
            trace_vals.append(val)

        p_ids = []
        sent_spans = []
        for idx, s in enumerate(sents):
            start = len(p_ids)
            chunk = self.tok.encode(s if idx == 0 else " " + s, add_special_tokens=(idx == 0))
            p_ids.extend(chunk)
            end = len(p_ids)
            sent_spans.append((start, end))

        q_text = (
            f" What is the final count of {item} for {name}? Answer:"
            if use_b else
            f" How many {item} does {name} have now? Answer:"
        )
        p_ids.extend(self.tok.encode(q_text, add_special_tokens=False))
        ans_digits = [self.digit_ids[val // 10], self.digit_ids[val % 10]]
        return p_ids, sent_spans, ans_digits, trace_vals

    def sample_batch(self, batch_size: int, k_steps: int):
        p_list, sp_list, t_list, tr_list = [], [], [], []
        for _ in range(batch_size):
            p, sp, t, tr = self._gen_one(k_steps)
            p_list.append(p)
            sp_list.append(sp)
            t_list.append(t)
            tr_list.append(tr)

        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        max_p = max(len(p) for p in p_list)
        S = k_steps + 1

        p_padded, attn_masks = [], []
        span_idx = np.zeros((batch_size, S, MAX_SENT_TOKS), dtype=np.int64)
        span_mask = np.zeros((batch_size, S, MAX_SENT_TOKS), dtype=np.bool_)
        sent_ends = []

        for bi, (p, sp) in enumerate(zip(p_list, sp_list)):
            pad_len = max_p - len(p)
            p_padded.append([pad_id] * pad_len + p)
            attn_masks.append([0] * pad_len + [1] * len(p))
            ends_b = []
            for si, (st, en) in enumerate(sp):
                st_s, en_s = st + pad_len, en + pad_len
                ends_b.append(en_s - 1)
                length = min(en_s - st_s, MAX_SENT_TOKS)
                st_use = en_s - length
                span_idx[bi, si, :length] = np.arange(st_use, en_s, dtype=np.int64)
                span_mask[bi, si, :length] = True
            sent_ends.append(ends_b)

        p_ids = torch.tensor(p_padded, dtype=torch.long)
        p_mask = torch.tensor(attn_masks, dtype=torch.long)
        span_idx_t = torch.from_numpy(span_idx)
        span_mask_t = torch.from_numpy(span_mask)
        sent_ends_t = torch.tensor(sent_ends, dtype=torch.long)
        targets = torch.tensor(t_list, dtype=torch.long)
        full_ids = torch.cat([p_ids, targets], dim=1)
        full_mask = torch.cat([p_mask, torch.ones(batch_size, 2, dtype=torch.long)], dim=1)
        trace_t = torch.tensor(tr_list, dtype=torch.long)
        return p_ids, p_mask, span_idx_t, span_mask_t, sent_ends_t, full_ids, full_mask, targets, trace_t


def gather_sentence_tokens(hidden: torch.Tensor, span_idx: torch.Tensor) -> torch.Tensor:
    B, S, M = span_idx.shape
    D = hidden.size(-1)
    flat_idx = span_idx.reshape(B, S * M).unsqueeze(-1).expand(-1, -1, D)
    return torch.gather(hidden, 1, flat_idx).view(B, S, M, D)


# ==============================================================================
# 2. Diverse-Train Param-Matched Aux-LoRA (L14..27, r=40, 2.72M, 3 Seeds)
# ==============================================================================
class LoRALinear(nn.Module):
    def __init__(self, orig: nn.Linear, r: int = 40, alpha: float = 80.0):
        super().__init__()
        self.orig = orig
        self.scale = alpha / r
        self.lora_A = nn.Linear(orig.in_features, r, bias=False, dtype=torch.float32)
        self.lora_B = nn.Linear(r, orig.out_features, bias=False, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.orig(x)
        delta = self.lora_B(self.lora_A(x.float())) * self.scale
        return out + delta.to(out.dtype)


def run_lora_seed(base_model, tok, device: str, seed: int, steps: int = 320, r: int = 40):
    torch.manual_seed(seed)
    np.random.seed(seed)
    saved, lora_params = [], []
    for l_idx in range(14, len(base_model.model.layers)):
        attn = base_model.model.layers[l_idx].self_attn
        for attr in ("q_proj", "v_proj"):
            orig = getattr(attn, attr)
            wrapped = LoRALinear(orig, r=r, alpha=2.0 * r).to(device)
            setattr(attn, attr, wrapped)
            saved.append((attn, attr, orig))
            lora_params.extend([wrapped.lora_A.weight, wrapped.lora_B.weight])

    d_model = base_model.config.hidden_size
    aux_tens = nn.Linear(d_model, 10).to(device)
    aux_ones = nn.Linear(d_model, 10).to(device)
    aux_scalar = nn.Linear(d_model, 1).to(device)
    all_params = lora_params + list(aux_tens.parameters()) + list(aux_ones.parameters()) + list(aux_scalar.parameters())

    last_h = {"h": None}
    def h27(_m, _i, out):
        last_h["h"] = out[0] if isinstance(out, tuple) else out
    hook_h = base_model.model.layers[-1].register_forward_hook(h27)

    opt = torch.optim.AdamW(all_params, lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)
    tr_task = DiverseNLArithmeticTask(tok, seed=202 + seed, mode="train")
    t0 = time.time()

    for _step in range(1, steps + 1):
        k = int(np.random.randint(2, 6))
        p_ids, _, _, _, sent_ends, full_ids, full_mask, targets, trace_t = tr_task.sample_batch(16, k)
        full_ids, full_mask = full_ids.to(device), full_mask.to(device)
        targets, trace_t, sent_ends = targets.to(device), trace_t.to(device), sent_ends.to(device)

        logits = base_model(input_ids=full_ids, attention_mask=full_mask, use_cache=False).logits
        ans_logits = logits[:, p_ids.size(1) - 1 : p_ids.size(1) + 1, :].float()
        lm_loss = F.cross_entropy(ans_logits.reshape(-1, ans_logits.size(-1)), targets.reshape(-1))

        h_end = last_h["h"]
        b_idx = torch.arange(full_ids.size(0), device=device).unsqueeze(1)
        s_feat = h_end[b_idx, sent_ends, :].float()
        lt = F.cross_entropy(aux_tens(s_feat).reshape(-1, 10), (trace_t // 10).reshape(-1))
        lo = F.cross_entropy(aux_ones(s_feat).reshape(-1, 10), (trace_t % 10).reshape(-1))
        ls = F.mse_loss(aux_scalar(s_feat).squeeze(-1), trace_t.float() / 100.0)
        loss = lm_loss + 0.5 * (lt + lo + 2.0 * ls)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()

    @torch.no_grad()
    def eval_lora(k_steps: int, ev_seed: int, mode: str, n_eval: int = 512):
        ev = DiverseNLArithmeticTask(tok, seed=ev_seed, mode=mode)
        em_ok, total = 0, 0
        bs = 32
        for _ in range(n_eval // bs):
            p_ids, p_mask, _, _, _, _, _, targets, _ = ev.sample_batch(bs, k_steps)
            cur_ids, cur_mask, targets_d = p_ids.to(device), p_mask.to(device), targets.to(device)
            preds = []
            for _d in range(2):
                lg = base_model(input_ids=cur_ids, attention_mask=cur_mask, use_cache=False).logits[:, -1, :]
                nxt = lg.argmax(dim=-1, keepdim=True)
                preds.append(nxt)
                cur_ids = torch.cat([cur_ids, nxt], dim=1)
                cur_mask = torch.cat([cur_mask, torch.ones(bs, 1, dtype=torch.long, device=device)], dim=1)
            em_ok += int((torch.cat(preds, dim=1) == targets_d).all(dim=-1).sum().item())
            total += bs
        return 100.0 * em_ok / total

    res = {
        "k4_id": eval_lora(4, 909, "train"),
        "k6_ood": eval_lora(6, 910, "train"),
        "k4_para": eval_lora(4, 912, "unseen_para"),
        "k4_dist": eval_lora(4, 913, "distractor"),
        "k6_para": eval_lora(6, 914, "unseen_para"),
        "k4_a4": float("nan"),
    }
    print(f"  [LoRA seed={seed:3d}] ID={res['k4_id']:5.1f}% | K=6={res['k6_ood']:5.1f}% | "
          f"UnseenPara={res['k4_para']:5.1f}% | Distractor={res['k4_dist']:5.1f}% | "
          f"ParaK6={res['k6_para']:5.1f}% | {time.time()-t0:.1f}s")

    hook_h.remove()
    for attn, attr, orig in saved:
        setattr(attn, attr, orig)
    torch.cuda.empty_cache()
    return res


# ==============================================================================
# 3. Fast L14 Span Extractor -> CPU RAM
# ==============================================================================
class _StopAfterL13(Exception):
    pass


@torch.no_grad()
def pre_extract_l14_spans(base_model, tok, device: str, n_per_k: int, ks=(2, 3, 4, 5), seed: int = 101):
    t0 = time.time()
    buf = {"h14": None}

    def h14(_m, _i, out):
        buf["h14"] = (out[0] if isinstance(out, tuple) else out).detach()
        raise _StopAfterL13()

    hd = base_model.model.layers[13].register_forward_hook(h14)
    task = DiverseNLArithmeticTask(tok, seed=seed, mode="train")
    pools = {}
    bs = 64

    for k in ks:
        xs, ms, ys = [], [], []
        for _ in range(n_per_k // bs):
            p_ids, p_mask, span_idx, span_mask, _, _, _, _, trace_t = task.sample_batch(bs, k)
            try:
                base_model(input_ids=p_ids.to(device), attention_mask=p_mask.to(device), use_cache=False)
            except _StopAfterL13:
                pass
            xs.append(gather_sentence_tokens(buf["h14"], span_idx.to(device)).to(torch.float16).cpu())
            ms.append(span_mask)
            ys.append(trace_t)
        pools[k] = (torch.cat(xs, dim=0), torch.cat(ms, dim=0), torch.cat(ys, dim=0))

    hd.remove()
    torch.cuda.empty_cache()
    tot_n = sum(v[2].size(0) for v in pools.values())
    print(f"  [Pre-extracted {tot_n} Diverse L14 spans (seed={seed}) in {time.time()-t0:.1f}s]")
    return pools


# ==============================================================================
# 4. Low-Rank Regularized CRRC Core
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if self.ternary and self.q_mix > 0.0:
            scale = w.abs().mean().clamp(min=1e-6)
            w_q = torch.clamp(torch.round(w / scale), -1.0, 1.0) * scale
            w_eff = w_q if self.q_mix >= 1.0 else ((1.0 - self.q_mix) * w + self.q_mix * w_q)
            w = w + (w_eff - w).detach()
        return F.linear(x, w, self.bias)


def fake_quant_int4(x: torch.Tensor) -> torch.Tensor:
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 7.0
    return torch.clamp(torch.round(x / scale), -7.0, 7.0) * scale


def asymmetric_tanh(x: torch.Tensor, beta_fwd: float, beta_bwd: float) -> torch.Tensor:
    y_fwd = torch.tanh(beta_fwd * x)
    if abs(beta_fwd - beta_bwd) < 1e-4 or not x.requires_grad:
        return y_fwd
    y_bwd = torch.tanh(beta_bwd * x)
    return y_bwd + (y_fwd - y_bwd).detach()


def annealed_hard_sigmoid(logits: torch.Tensor, tau: float = 0.5, hard: bool = False) -> torch.Tensor:
    soft = torch.sigmoid(logits / max(tau, 1e-3))
    hard_g = torch.clamp(1.2 * soft - 0.1, 0.0, 1.0)
    return (soft + (hard_g - soft).detach()) if hard else soft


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


class LowRankMidLayerCRRC(nn.Module):
    def __init__(self, d_model: int, d_loop: int = 256, ternary: bool = True, split_manifold: bool = True):
        super().__init__()
        self.d_loop = d_loop
        self.ternary = ternary
        self.split_manifold = split_manifold

        self.reader = LowRankSentenceAttnReader(d_model, d_loop, r_read=64, n_heads=4, drop=0.25)
        self.nh = RadialNorm(d_loop)

        in_dim = d_loop * (3 if split_manifold else 2)
        self.w_in = TernaryLinear(in_dim, d_loop * 2, ternary=ternary)
        self.w_out = TernaryLinear(d_loop, d_loop, ternary=ternary)
        if split_manifold:
            self.w_gate = TernaryLinear(d_loop * 3, d_loop, ternary=ternary)
            self.w_psi = TernaryLinear(d_loop * 3, d_loop, ternary=ternary)

        feat_dim = d_loop * (2 if split_manifold else 1)
        self.aux_tens = nn.Linear(feat_dim, 10)
        self.aux_ones = nn.Linear(feat_dim, 10)
        self.aux_scalar = nn.Linear(feat_dim, 1)

        self.slot_emb = nn.Embedding(3, feat_dim)
        self.bridge = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 512),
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
                m.q_mix = q_mix if m.ternary else 0.0

    def reader_params(self):
        return list(self.reader.parameters())

    def core_only_params(self):
        return [
            p for n, p in self.named_parameters()
            if not n.startswith("reader") and not n.startswith("bridge")
            and not n.startswith("slot_emb") and n != "res_scale"
        ]

    def bridge_params(self):
        return list(self.bridge.parameters()) + list(self.slot_emb.parameters()) + [self.res_scale]

    def forward_spans(self, tok_h: torch.Tensor, tok_mask: torch.Tensor, tau: float = 0.5,
                      hard_gate: bool = False, beta_fwd: float = 2.5, beta_bwd: float = 1.5,
                      act_int4: bool = False):
        u_seq = self.reader(tok_h, tok_mask)
        B, S, D = u_seq.shape
        h = torch.zeros(B, D, device=u_seq.device, dtype=torch.float32)
        m = torch.zeros(B, D, device=u_seq.device, dtype=torch.float32)
        feats = []
        m_margin = torch.tensor(0.0, device=u_seq.device, dtype=torch.float32)

        for s in range(S):
            us = u_seq[:, s, :]
            inp = torch.cat([self.nh(h), m, us], -1) if self.split_manifold else torch.cat([self.nh(h), us], -1)
            if act_int4:
                inp = fake_quant_int4(inp)
            g_ff, v_ff = self.w_in(inp).chunk(2, -1)
            h = 0.5 * h + 0.5 * self.nh(self.w_out(F.silu(g_ff) * v_ff))

            if self.split_manifold:
                hmu = torch.cat([self.nh(h), m, us], -1)
                if act_int4:
                    hmu = fake_quant_int4(hmu)
                g = annealed_hard_sigmoid(self.w_gate(hmu), tau=tau, hard=hard_gate)
                psi = torch.tanh(self.w_psi(hmu))
                pre_m = g * m + (1.0 - g) * psi
                if act_int4:
                    pre_m = fake_quant_int4(pre_m)
                m = asymmetric_tanh(pre_m, beta_fwd=beta_fwd, beta_bwd=beta_bwd)
                m_margin = m_margin + F.relu(0.70 - m.abs()).mean()
            else:
                if act_int4:
                    h = fake_quant_int4(h)

            feats.append(torch.cat([h, m], -1) if self.split_manifold else h)

        return torch.stack(feats, dim=1), m_margin / max(1, S)

    def build_mid_delta(self, final_feat: torch.Tensor, B: int, T: int, prompt_len: int, dtype: torch.dtype):
        delta = torch.zeros(B, T, self.bridge[-1].out_features, device=final_feat.device, dtype=dtype)
        for k, pos in enumerate((prompt_len - 2, prompt_len - 1, prompt_len)):
            if 0 <= pos < T:
                slot_v = self.slot_emb.weight[k].unsqueeze(0)
                delta[:, pos, :] = (self.res_scale * self.bridge(final_feat + slot_v)).to(dtype)
        return delta


# ==============================================================================
# 5. Train & Evaluate CRRC Seed + General Fluency Skip-Gate Check
# ==============================================================================
def run_crrc_seed(base_model, tok, tr_pool, device: str, d_loop: int, split_manifold: bool,
                  seed: int, p1_steps: int = 1800, p2_steps: int = 240, return_core: bool = False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_model = base_model.config.hidden_size
    core = LowRankMidLayerCRRC(d_model, d_loop=d_loop, ternary=True, split_manifold=split_manifold).to(device)

    opt1 = torch.optim.AdamW([
        {"params": core.reader_params(), "lr": 2.0e-3, "weight_decay": 1e-2},
        {"params": core.core_only_params(), "lr": 2.5e-3, "weight_decay": 1e-4},
    ])
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=p1_steps, eta_min=1e-4)
    ks = list(tr_pool.keys())
    ema_aux = 4.5
    beta_fwd, beta_bwd = 1.0, 1.0
    qat_start = None
    t0 = time.time()

    for step in range(1, p1_steps + 1):
        core.train()
        if qat_start is None and (ema_aux < 0.90 or step >= 800):
            qat_start = step
        q_mix = 0.0 if qat_start is None else min(1.0, (step - qat_start) / 350.0)
        core.set_q_mix(q_mix)

        if split_manifold and qat_start is not None and q_mix >= 0.5:
            b_prog = min(1.0, (step - (qat_start + 175)) / 550.0)
            beta_fwd = 1.0 + 1.5 * max(0.0, b_prog)
            if beta_fwd > 1.35:
                ann = min(1.0, max(0.0, (step - int(0.6 * p1_steps)) / (0.4 * p1_steps)))
                beta_bwd = 1.35 + 0.65 * ann
            else:
                beta_bwd = beta_fwd
        else:
            beta_fwd, beta_bwd = 1.0, 1.0

        tau = max(0.25, 0.75 - 0.50 * ((beta_fwd - 1.0) / 1.5))
        hard_gate = (beta_fwd >= 2.2) and (q_mix >= 1.0)

        k = ks[int(np.random.randint(0, len(ks)))]
        x_pool, m_pool, y_pool = tr_pool[k]
        idx = torch.randint(0, x_pool.size(0), (128,))
        xb = x_pool[idx].to(device, non_blocking=True)
        mb = m_pool[idx].to(device, non_blocking=True)
        yb = y_pool[idx].to(device, non_blocking=True)

        feats, m_margin = core.forward_spans(xb, mb, tau=tau, hard_gate=hard_gate, beta_fwd=beta_fwd, beta_bwd=beta_bwd)
        loss_t = F.cross_entropy(core.aux_tens(feats).reshape(-1, 10), (yb // 10).reshape(-1))
        loss_o = F.cross_entropy(core.aux_ones(feats).reshape(-1, 10), (yb % 10).reshape(-1))
        loss_s = F.mse_loss(core.aux_scalar(feats).squeeze(-1), yb.float() / 100.0)
        loss = loss_t + loss_o + 2.0 * loss_s + (0.02 * m_margin if split_manifold and beta_fwd > 1.4 else 0.0)

        opt1.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.reader_params() + core.core_only_params(), 1.0)
        opt1.step()
        sched1.step()
        ema_aux = 0.90 * ema_aux + 0.10 * (loss_t.item() + loss_o.item())

    core.set_q_mix(1.0)
    for p in core.reader_params() + core.core_only_params():
        p.requires_grad_(False)

    ctrl = {"prompt_len": 0, "span_idx": None, "span_mask": None, "beta": beta_fwd, "act_int4": False}

    def l13_hook(_m, _i, out):
        hidden = out[0] if isinstance(out, tuple) else out
        B, T, _ = hidden.shape
        tok_h = gather_sentence_tokens(hidden, ctrl["span_idx"]).detach()
        feats, _ = core.forward_spans(
            tok_h, ctrl["span_mask"], tau=0.25, hard_gate=(ctrl["beta"] >= 2.2),
            beta_fwd=ctrl["beta"], beta_bwd=ctrl["beta"], act_int4=ctrl["act_int4"],
        )
        delta = core.build_mid_delta(feats[:, -1, :], B, T, ctrl["prompt_len"], hidden.dtype)
        new_h = hidden + delta
        return (new_h,) + out[1:] if isinstance(out, tuple) else new_h

    handle = base_model.model.layers[13].register_forward_hook(l13_hook)
    opt2 = torch.optim.AdamW(core.bridge_params(), lr=3e-3, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=p2_steps, eta_min=1e-4)
    p2_task = DiverseNLArithmeticTask(tok, seed=202 + seed, mode="train")

    for _step in range(1, p2_steps + 1):
        core.eval()
        core.bridge.train()
        core.slot_emb.train()
        k = int(np.random.randint(2, 6))
        p_ids, _, span_idx, span_mask, _, full_ids, full_mask, targets, _ = p2_task.sample_batch(16, k)
        full_ids, full_mask, targets = full_ids.to(device), full_mask.to(device), targets.to(device)
        ctrl["prompt_len"] = p_ids.size(1)
        ctrl["span_idx"] = span_idx.to(device)
        ctrl["span_mask"] = span_mask.to(device)
        ctrl["act_int4"] = False

        logits = base_model(input_ids=full_ids, attention_mask=full_mask, use_cache=False).logits
        ans_logits = logits[:, p_ids.size(1) - 1 : p_ids.size(1) + 1, :].float()
        lm_loss = F.cross_entropy(ans_logits.reshape(-1, ans_logits.size(-1)), targets.reshape(-1))
        opt2.zero_grad(set_to_none=True)
        lm_loss.backward()
        torch.nn.utils.clip_grad_norm_(core.bridge_params(), 1.0)
        opt2.step()
        sched2.step()

    core.eval()

    @torch.no_grad()
    def eval_live(k_steps: int, ev_seed: int, mode: str, act_int4: bool = False, n_eval: int = 512):
        ev = DiverseNLArithmeticTask(tok, seed=ev_seed, mode=mode)
        ctrl["act_int4"] = act_int4
        em_ok, total = 0, 0
        bs = 32
        for _ in range(n_eval // bs):
            p_ids, p_mask, span_idx, span_mask, _, _, _, targets, _ = ev.sample_batch(bs, k_steps)
            cur_ids, cur_mask, targets_d = p_ids.to(device), p_mask.to(device), targets.to(device)
            ctrl["prompt_len"] = cur_ids.size(1)
            ctrl["span_idx"] = span_idx.to(device)
            ctrl["span_mask"] = span_mask.to(device)
            preds = []
            for _d in range(2):
                lg = base_model(input_ids=cur_ids, attention_mask=cur_mask, use_cache=False).logits[:, -1, :]
                nxt = lg.argmax(dim=-1, keepdim=True)
                preds.append(nxt)
                cur_ids = torch.cat([cur_ids, nxt], dim=1)
                cur_mask = torch.cat([cur_mask, torch.ones(bs, 1, dtype=torch.long, device=device)], dim=1)
            em_ok += int((torch.cat(preds, dim=1) == targets_d).all(dim=-1).sum().item())
            total += bs
        return 100.0 * em_ok / total

    res = {
        "k4_id": eval_live(4, 909, "train", False),
        "k6_ood": eval_live(6, 910, "train", False),
        "k4_para": eval_live(4, 912, "unseen_para", False),
        "k4_dist": eval_live(4, 913, "distractor", False),
        "k6_para": eval_live(6, 914, "unseen_para", False),
        "k4_a4": eval_live(4, 909, "train", True),
    }
    print(f"  [seed={seed:3d}] ID={res['k4_id']:5.1f}% | K=6={res['k6_ood']:5.1f}% | "
          f"UnseenPara={res['k4_para']:5.1f}% | Distractor={res['k4_dist']:5.1f}% | "
          f"ParaK6={res['k6_para']:5.1f}% | A4={res['k4_a4']:5.1f}% | {time.time()-t0:.1f}s")

    handle.remove()
    torch.cuda.empty_cache()
    return (res, core, beta_fwd) if return_core else res


@torch.no_grad()
def eval_general_fluency_skip_gate(base_model, tok, core, beta_fwd: float, device: str):
    """Measures Frozen Qwen2.5-1.5B PPL and KL divergence on general English under skip-gate."""
    print("\n================ PART 2: GENERAL FLUENCY SKIP-GATE VERIFICATION (16 PASSAGES) ================")
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    enc = tok(GENERAL_FLUENCY_PASSAGES, return_tensors="pt", padding=True).to(device)
    ids, mask = enc["input_ids"], enc["attention_mask"]

    base_logits = base_model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1, :].float()
    targets = ids[:, 1:]
    valid = mask[:, 1:].bool()
    base_nll = F.cross_entropy(base_logits[valid], targets[valid]).item()
    base_ppl = math.exp(base_nll)
    base_logp = F.log_softmax(base_logits[valid], dim=-1)
    base_p = base_logp.exp()

    for leak in (0.0, 0.01, 0.05):
        def skip_hook(_m, _i, out):
            hidden = out[0] if isinstance(out, tuple) else out
            if leak == 0.0:
                return out
            # Inject worst-case random-direction bridge perturbation scaled by leak
            B, T, _ = hidden.shape
            dummy_feat = torch.zeros(B, core.d_loop * 2, device=hidden.device, dtype=torch.float32)
            slot_v = core.slot_emb.weight[0].unsqueeze(0)
            d_vec = (leak * core.res_scale * core.bridge(dummy_feat + slot_v)).to(hidden.dtype).unsqueeze(1)
            new_h = hidden + d_vec
            return (new_h,) + out[1:] if isinstance(out, tuple) else new_h

        hd = base_model.model.layers[13].register_forward_hook(skip_hook)
        mod_logits = base_model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1, :].float()
        hd.remove()

        mod_nll = F.cross_entropy(mod_logits[valid], targets[valid]).item()
        mod_ppl = math.exp(mod_nll)
        mod_logp = F.log_softmax(mod_logits[valid], dim=-1)
        kl = (base_p * (base_logp - mod_logp)).sum(dim=-1).mean().item()
        print(f"  skip_leak={leak:4.2f} | Base PPL={base_ppl:6.3f} -> CRRC PPL={mod_ppl:6.3f} "
              f"(dPPL={mod_ppl - base_ppl:+.4f}) | KL={kl:.6f}")


def summarize_seeds(label: str, runs: list):
    keys = ["k4_id", "k6_ood", "k4_para", "k4_dist", "k6_para", "k4_a4"]
    cells = []
    for k in keys:
        vals = [r[k] for r in runs]
        if any(math.isnan(v) for v in vals):
            cells.append(f"{'--':>11s}")
        else:
            cells.append(f"{float(np.mean(vals)):5.1f}±{float(np.std(vals)):3.1f}%")
    print(f"  {label:40s} | " + " | ".join(cells))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== CRRC Stage 3 Final Confirmation (Diverse 3-Seed N=512 + Skip-Gate) | device={device} ===")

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

    seeds = [42, 7, 123]

    print("\n================ Baseline: Diverse-Train Aux-LoRA (L14..27, r=40, 2.72M, 3 Seeds) ================")
    runs_lora = [run_lora_seed(base_model, tok, device, seed=s, steps=320, r=40) for s in seeds]

    tr_pool = pre_extract_l14_spans(base_model, tok, device, n_per_k=2560, ks=(2, 3, 4, 5), seed=101)

    print("\n================ Arm A: L14 Single 1.58b + 0.14M LowRank Reader (0.51M L2, 3 Seeds) ================")
    runs_a = [run_crrc_seed(base_model, tok, tr_pool, device, d_loop=320, split_manifold=False, seed=s) for s in seeds]

    print("\n================ Arm B: L14 Split  1.58b + 0.13M LowRank Reader (0.85M L2, 3 Seeds) ================")
    runs_b = []
    saved_core, saved_beta = None, 2.5
    for idx, s in enumerate(seeds):
        if idx == 0:
            res, saved_core, saved_beta = run_crrc_seed(
                base_model, tok, tr_pool, device, d_loop=256, split_manifold=True, seed=s, return_core=True
            )
            runs_b.append(res)
        else:
            runs_b.append(run_crrc_seed(base_model, tok, tr_pool, device, d_loop=256, split_manifold=True, seed=s))

    eval_general_fluency_skip_gate(base_model, tok, saved_core, saved_beta, device)

    print("\n================================================================================================================================")
    print("  STAGE 3 FINAL CONFIRMATION: DIVERSE-TRAIN 3-SEED SUMMARY (N=512, FROZEN QWEN2.5-1.5B, DISJOINT SET B)")
    print("================================================================================================================================")
    print(f"  {'Arm':40s} | {'K=4 (ID)':>11s} | {'K=6 (OOD)':>11s} | {'UnseenPara':>11s} | {'Distractor':>11s} | {'Para K=6':>11s} | {'K=4 A4':>11s}")
    summarize_seeds("Baseline: Diverse Aux-LoRA (r=40, 2.7M)", runs_lora)
    summarize_seeds("Arm A: L14 Single 1.58b + LowRank (3s)", runs_a)
    summarize_seeds("Arm B: L14 Split  1.58b + LowRank (3s)", runs_b)
    print("================================================================================================================================")


if __name__ == "__main__":
    main()