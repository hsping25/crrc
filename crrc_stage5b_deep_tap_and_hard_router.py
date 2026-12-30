"""
CRRC Stage 5b: Deep/Multi-Layer Semantic Tap + Suffix-Free Hard Router Audit
============================================================================
Directly tests the Stage 5a discovery:
  - In Stage 5a, Concise-CoT SFT LoRA (L14..27) achieved 94.5% on UnseenPara Set B
    while collapsing to 11.7%/4.7% on K=6/8; conversely, L14 CRRC achieved 96.1%/86.7%
    on K=6/8 while dropping to 72.7% on UnseenPara and 64.8% on Distractor.
  - Hypothesis: Qwen's upper layers (L14..22) already resolve unseen paraphrases and
    ignore distractors, so tapping CRRC at L14 cut off semantic resolution too early.
  - Experiment (Part 1): Compares 4 tap depths on identical 5,120 diverse training spans
    with 0.51M Single 1.58-bit CRRC + 0.14M Low-Rank Reader (evaluated live on N=256):
      * Arm 1: L14 Tap -> L14 Inject (Stage 5a baseline)
      * Arm 2: L20 Tap -> L20 Inject (deep semantic tap, 7 upper layers decode)
      * Arm 3: L22 Tap -> L22 Inject (deeper semantic tap, 5 upper layers decode)
      * Arm 4: Multi-Layer Fusion (L14 + L20 + L22 learned softmax weights) -> L22 Inject
  - Experiment (Part 2): Suffix-Bias-Free Binary Router Audit
    Tests the L20 Binary Router on 40 strictly disjoint MMLU-style general & numeric-fact
    Q&A prompts that ALL end with "Answer:" (eliminating any suffix shortcut) vs. 256
    disjoint Set B UnseenPara & Distractor prompts.

Usage (existing venv312, zero extra dependencies, ~8-10 min on RTX 3060 12GB):
  python crrc_stage5b_deep_tap_and_hard_router.py
"""

import gc
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_SENT_TOKS = 24

# ==============================================================================
# 1. Diverse Train (Set A: 44 Phrasings) & 100% Disjoint Hold-Out (Set B)
# ==============================================================================
NAMES_A = ["Alice", "Bob", "Clara", "David", "Emma", "Frank", "Grace", "Henry",
           "Ivan", "Julia", "Kevin", "Laura"]
ITEMS_A = ["apples", "books", "coins", "marbles", "stickers", "pencils", "cards", "shells",
           "cookies", "blocks", "rings", "keys"]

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


class DiverseNLArithmeticTask:
    def __init__(self, tok, seed: int = 42, mode: str = "train"):
        self.tok = tok
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.digit_ids = {d: tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)}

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

        sents = [init_t[int(self.rng.integers(0, len(init_t)))].format(name=name, item=item, val=val)]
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
                val += x
                s = add_t[int(self.rng.integers(0, len(add_t)))].format(name=name, item=item, x=x)
            else:
                max_x = min(25, val - 10)
                if max_x < 2:
                    x = int(self.rng.integers(2, min(15, 99 - val) + 1))
                    val += x
                    s = add_t[int(self.rng.integers(0, len(add_t)))].format(name=name, item=item, x=x)
                else:
                    x = int(self.rng.integers(2, max_x + 1))
                    val -= x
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

            sents.append(s)
            trace_vals.append(val)

        p_ids, sent_spans = [], []
        for idx, s in enumerate(sents):
            start = len(p_ids)
            chunk = self.tok.encode(s if idx == 0 else " " + s, add_special_tokens=(idx == 0))
            p_ids.extend(chunk)
            sent_spans.append((start, len(p_ids)))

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

        for bi, (p, sp) in enumerate(zip(p_list, sp_list)):
            pad_len = max_p - len(p)
            p_padded.append([pad_id] * pad_len + p)
            attn_masks.append([0] * pad_len + [1] * len(p))
            for si, (st, en) in enumerate(sp):
                st_s, en_s = st + pad_len, en + pad_len
                length = min(en_s - st_s, MAX_SENT_TOKS)
                st_use = en_s - length
                span_idx[bi, si, :length] = np.arange(st_use, en_s, dtype=np.int64)
                span_mask[bi, si, :length] = True

        p_ids = torch.tensor(p_padded, dtype=torch.long)
        p_mask = torch.tensor(attn_masks, dtype=torch.long)
        targets = torch.tensor(t_list, dtype=torch.long)
        full_ids = torch.cat([p_ids, targets], dim=1)
        full_mask = torch.cat([p_mask, torch.ones(batch_size, 2, dtype=torch.long)], dim=1)
        return (
            p_ids, p_mask, torch.from_numpy(span_idx), torch.from_numpy(span_mask),
            full_ids, full_mask, targets, torch.tensor(tr_list, dtype=torch.long),
        )


def gather_sentence_tokens(hidden: torch.Tensor, span_idx: torch.Tensor) -> torch.Tensor:
    B, S, M = span_idx.shape
    D = hidden.size(-1)
    flat_idx = span_idx.reshape(B, S * M).unsqueeze(-1).expand(-1, -1, D)
    return torch.gather(hidden, 1, flat_idx).view(B, S, M, D)


# ==============================================================================
# 2. Single-Pass Multi-Layer Span Extractor (L14, L20, L22 -> CPU RAM)
# ==============================================================================
class _StopAfterMaxLayer(Exception):
    pass


@torch.no_grad()
def pre_extract_multilayer_spans(base_model, tok, device: str, tap_layers=(13, 19, 21),
                                 n_per_k: int = 1280, ks=(2, 3, 4, 5)):
    """Captures output of layers[13] (L14), layers[19] (L20), layers[21] (L22) in ONE pass."""
    t0 = time.time()
    max_li = max(tap_layers)
    buf = {}
    handles = []

    for li in tap_layers:
        def make_hook(idx):
            def _h(_m, _i, out):
                buf[idx] = (out[0] if isinstance(out, tuple) else out).detach()
                if idx == max_li:
                    raise _StopAfterMaxLayer()
            return _h
        handles.append(base_model.model.layers[li].register_forward_hook(make_hook(li)))

    task = DiverseNLArithmeticTask(tok, seed=101, mode="train")
    pools = {li: {} for li in tap_layers}
    masks_pool, ys_pool = {}, {}
    bs = 64

    for k in ks:
        xs_by_l = {li: [] for li in tap_layers}
        ms, ys = [], []
        for _ in range(n_per_k // bs):
            p_ids, p_mask, span_idx, span_mask, _, _, _, trace_t = task.sample_batch(bs, k)
            si_dev = span_idx.to(device)
            try:
                base_model(input_ids=p_ids.to(device), attention_mask=p_mask.to(device), use_cache=False)
            except _StopAfterMaxLayer:
                pass
            for li in tap_layers:
                xs_by_l[li].append(gather_sentence_tokens(buf[li], si_dev).to(torch.float16).cpu())
            ms.append(span_mask)
            ys.append(trace_t)
        for li in tap_layers:
            pools[li][k] = torch.cat(xs_by_l[li], dim=0)
        masks_pool[k] = torch.cat(ms, dim=0)
        ys_pool[k] = torch.cat(ys, dim=0)

    for hd in handles:
        hd.remove()
    tot = sum(v.size(0) for v in ys_pool.values())
    print(f"  [Pre-extracted {tot} spans across L14/L20/L22 in ONE pass ({time.time()-t0:.1f}s)]")
    return pools, masks_pool, ys_pool


# ==============================================================================
# 3. Single 1.58b CRRC (Supports Single-Layer Tap or Multi-Layer Gated Fusion)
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if self.q_mix > 0.0:
            scale = w.abs().mean().clamp(min=1e-6)
            w_q = torch.clamp(torch.round(w / scale), -1.0, 1.0) * scale
            w_eff = w_q if self.q_mix >= 1.0 else ((1.0 - self.q_mix) * w + self.q_mix * w_q)
            w = w + (w_eff - w).detach()
        return F.linear(x, w, self.bias)


class LowRankSentenceAttnReader(nn.Module):
    def __init__(self, d_model: int, d_loop: int, n_taps: int = 1, r_read: int = 64,
                 n_heads: int = 4, drop: float = 0.25):
        super().__init__()
        self.n_taps = n_taps
        self.n_heads = n_heads
        self.d_head = d_loop // n_heads
        self.tap_logits = nn.Parameter(torch.zeros(n_taps)) if n_taps > 1 else None
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.in_drop = nn.Dropout(drop)
        self.shared_down = nn.Linear(d_model, r_read, bias=False)
        self.k_up = nn.Linear(r_read, d_loop, bias=False)
        self.v_up = nn.Linear(r_read, d_loop, bias=False)
        self.queries = nn.Parameter(torch.randn(n_heads, self.d_head) * 0.1)
        self.out_norm = nn.LayerNorm(d_loop)

    def forward(self, tok_h_list, tok_mask: torch.Tensor) -> torch.Tensor:
        if self.n_taps == 1:
            x = self.norm(tok_h_list[0].float())
        else:
            w = F.softmax(self.tap_logits, dim=0)
            x = sum(w[i] * self.norm(tok_h_list[i].float()) for i in range(self.n_taps))
        B, S, M, _ = x.shape
        x = self.in_drop(x)
        z = F.silu(self.shared_down(x))
        k = self.k_up(z).view(B, S, M, self.n_heads, self.d_head)
        v = self.v_up(z).view(B, S, M, self.n_heads, self.d_head)
        scores = torch.einsum("bsmhd,hd->bsmh", k, self.queries) / math.sqrt(self.d_head)
        scores = scores.masked_fill(~tok_mask.unsqueeze(-1), -1e4)
        attn = F.softmax(scores, dim=2)
        pooled = torch.einsum("bsmh,bsmhd->bshd", attn, v).reshape(B, S, self.n_heads * self.d_head)
        return self.out_norm(pooled)


class DeepTapCRRC(nn.Module):
    def __init__(self, d_model: int, d_loop: int = 320, n_taps: int = 1):
        super().__init__()
        self.d_loop = d_loop
        self.n_taps = n_taps
        self.reader = LowRankSentenceAttnReader(d_model, d_loop, n_taps=n_taps, r_read=64, n_heads=4, drop=0.25)
        self.nh = RadialNorm(d_loop)
        self.w_in = TernaryLinear(d_loop * 2, d_loop * 2)
        self.w_out = TernaryLinear(d_loop, d_loop)

        self.aux_tens = nn.Linear(d_loop, 10)
        self.aux_ones = nn.Linear(d_loop, 10)
        self.aux_scalar = nn.Linear(d_loop, 1)

        self.slot_emb = nn.Embedding(3, d_loop)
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

    def forward_spans(self, tok_h_list, tok_mask: torch.Tensor):
        u_seq = self.reader(tok_h_list, tok_mask)
        B, S, D = u_seq.shape
        h = torch.zeros(B, D, device=u_seq.device, dtype=torch.float32)
        feats = []
        for s in range(S):
            us = u_seq[:, s, :]
            g_ff, v_ff = self.w_in(torch.cat([self.nh(h), us], -1)).chunk(2, -1)
            h = 0.5 * h + 0.5 * self.nh(self.w_out(F.silu(g_ff) * v_ff))
            feats.append(h)
        return torch.stack(feats, dim=1)

    def build_mid_delta(self, final_feat: torch.Tensor, B: int, T: int, prompt_len: int, dtype: torch.dtype):
        delta = torch.zeros(B, T, self.bridge[-1].out_features, device=final_feat.device, dtype=dtype)
        for k, pos in enumerate((prompt_len - 2, prompt_len - 1, prompt_len)):
            if 0 <= pos < T:
                slot_v = self.slot_emb.weight[k].unsqueeze(0)
                delta[:, pos, :] = (self.res_scale * self.bridge(final_feat + slot_v)).to(dtype)
        return delta


def train_and_eval_tap_arm(base_model, tok, pools, masks_pool, ys_pool, device: str,
                           name: str, read_layers, inject_layer: int,
                           p1_steps: int = 2000, p2_steps: int = 300):
    print(f"\n================ {name} ================")
    torch.manual_seed(42)
    np.random.seed(42)
    d_model = base_model.config.hidden_size
    core = DeepTapCRRC(d_model, d_loop=320, n_taps=len(read_layers)).to(device)

    opt1 = torch.optim.AdamW([
        {"params": core.reader_params(), "lr": 2.0e-3, "weight_decay": 1e-2},
        {"params": core.core_only_params(), "lr": 2.5e-3, "weight_decay": 1e-4},
    ])
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=p1_steps, eta_min=1e-4)
    ks = list(ys_pool.keys())
    ema_aux, qat_start = 4.5, None
    t0 = time.time()

    for step in range(1, p1_steps + 1):
        core.train()
        k = ks[step % len(ks)]
        yp = ys_pool[k]
        idx = torch.randint(0, yp.size(0), (128,))
        x_list = [pools[li][k][idx].to(device) for li in read_layers]
        mb = masks_pool[k][idx].to(device)
        yb = yp[idx].to(device)

        if qat_start is None and (ema_aux < 0.90 or step >= 600):
            qat_start = step
        q_mix = 0.0 if qat_start is None else min(1.0, (step - qat_start) / 600.0)
        core.set_q_mix(q_mix)

        feats = core.forward_spans(x_list, mb)
        loss = (
            F.cross_entropy(core.aux_tens(feats).reshape(-1, 10), (yb // 10).reshape(-1))
            + F.cross_entropy(core.aux_ones(feats).reshape(-1, 10), (yb % 10).reshape(-1))
            + 0.25 * F.smooth_l1_loss(core.aux_scalar(feats).squeeze(-1), yb.float() / 50.0)
        )
        ema_aux = 0.95 * ema_aux + 0.05 * float(loss.item())
        opt1.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt1.step()
        sched1.step()

    w_str = ""
    if core.reader.tap_logits is not None:
        ws = F.softmax(core.reader.tap_logits, dim=0).detach().cpu().tolist()
        w_str = " | tap_w=[" + ", ".join(f"{v:.2f}" for v in ws) + "]"
    print(f"  [Phase 1 done in {time.time()-t0:.1f}s] aux_ema={ema_aux:.3f}{w_str}")

    # Phase 2 Bridge
    core.set_q_mix(1.0)
    for p in core.reader_params() + core.core_only_params():
        p.requires_grad_(False)
    opt2 = torch.optim.AdamW(core.bridge_params(), lr=2.5e-3, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=p2_steps, eta_min=1e-4)
    task_tr = DiverseNLArithmeticTask(tok, seed=555, mode="train")
    dtype = next(base_model.parameters()).dtype
    t1 = time.time()

    for step in range(1, p2_steps + 1):
        core.eval()
        core.bridge.train()
        k = ks[step % len(ks)]
        p_ids, p_mask, span_idx, span_mask, full_ids, full_mask, targets, _ = task_tr.sample_batch(8, k)
        full_ids, full_mask = full_ids.to(device), full_mask.to(device)
        span_idx, span_mask, targets = span_idx.to(device), span_mask.to(device), targets.to(device)
        prompt_len = p_ids.size(1)

        captured = {}
        handles = []
        for li in read_layers:
            if li != inject_layer:
                def mk_cap(idx):
                    def _hc(_m, _i, out):
                        captured[idx] = (out[0] if isinstance(out, tuple) else out).detach()
                    return _hc
                handles.append(base_model.model.layers[li].register_forward_hook(mk_cap(li)))

        def hook_inj(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[inject_layer] = h.detach()
            with torch.no_grad():
                tok_h_list = [gather_sentence_tokens(captured[li], span_idx) for li in read_layers]
                final_f = core.forward_spans(tok_h_list, span_mask)[:, -1, :]
            delta = core.build_mid_delta(final_f, h.size(0), h.size(1), prompt_len, dtype)
            h_new = h + delta
            return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

        handles.append(base_model.model.layers[inject_layer].register_forward_hook(hook_inj))
        out = base_model(input_ids=full_ids, attention_mask=full_mask, use_cache=False)
        for hd in handles:
            hd.remove()

        logits = out.logits[:, prompt_len - 1:prompt_len + 1, :]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        opt2.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.bridge_params(), 1.0)
        opt2.step()
        sched2.step()
    print(f"  [Phase 2 Bridge done in {time.time()-t1:.1f}s] final lm_ce={loss.item():.4f}")

    # Live Frozen Qwen Evaluation (N=256 per regime)
    @torch.no_grad()
    def eval_live(mode: str, k_steps: int, n_eval: int = 256, seed: int = 900):
        core.eval()
        task = DiverseNLArithmeticTask(tok, seed=seed, mode=mode)
        bs = 16
        correct, total = 0, 0
        for _ in range(n_eval // bs):
            p_ids, p_mask, span_idx, span_mask, _, _, targets, _ = task.sample_batch(bs, k_steps)
            p_ids, p_mask = p_ids.to(device), p_mask.to(device)
            span_idx, span_mask, targets = span_idx.to(device), span_mask.to(device), targets.to(device)
            prompt_len = p_ids.size(1)

            state = {"final_f": None}
            captured = {}
            handles = []
            for li in read_layers:
                if li != inject_layer:
                    def mk_c(idx):
                        def _hc(_m, _i, out):
                            h = out[0] if isinstance(out, tuple) else out
                            if h.size(1) == prompt_len:
                                captured[idx] = h.detach()
                        return _hc
                    handles.append(base_model.model.layers[li].register_forward_hook(mk_c(li)))

            def hook_i(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.size(1) == prompt_len:
                    captured[inject_layer] = h.detach()
                    tok_h_list = [gather_sentence_tokens(captured[li], span_idx) for li in read_layers]
                    state["final_f"] = core.forward_spans(tok_h_list, span_mask)[:, -1, :]
                    delta = core.build_mid_delta(state["final_f"], bs, prompt_len, prompt_len, dtype)
                    h_new = h + delta
                else:
                    slot_v = core.slot_emb.weight[2].unsqueeze(0)
                    d_tok = (core.res_scale * core.bridge(state["final_f"] + slot_v)).to(dtype).unsqueeze(1)
                    h_new = h + d_tok
                return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

            handles.append(base_model.model.layers[inject_layer].register_forward_hook(hook_i))
            out0 = base_model(input_ids=p_ids, attention_mask=p_mask, use_cache=True)
            d1 = out0.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            full_m = torch.cat([p_mask, torch.ones((bs, 1), dtype=torch.long, device=device)], dim=1)
            out1 = base_model(input_ids=d1, attention_mask=full_m, past_key_values=out0.past_key_values, use_cache=True)
            d2 = out1.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            for hd in handles:
                hd.remove()

            preds = torch.cat([d1, d2], dim=1)
            correct += int((preds == targets).all(dim=1).sum().item())
            total += bs
        return 100.0 * correct / max(1, total)

    res = {
        "ID_K4":      eval_live("train",       4, 256, 901),
        "OOD_K6":     eval_live("train",       6, 256, 903),
        "OOD_K8":     eval_live("train",       8, 256, 904),
        "UnseenPara": eval_live("unseen_para", 4, 256, 912),
        "Distractor": eval_live("distractor",  4, 256, 913),
        "Para_K6":    eval_live("unseen_para", 6, 256, 914),
    }
    print(f"  => Live (N=256) | ID={res['ID_K4']:5.1f}% | K=6={res['OOD_K6']:5.1f}% | K=8={res['OOD_K8']:5.1f}% "
          f"| UnseenPara={res['UnseenPara']:5.1f}% | Distractor={res['Distractor']:5.1f}% | ParaK6={res['Para_K6']:5.1f}%")
    return core, res


# ==============================================================================
# 4. Part 2: Suffix-Bias-Free Binary Router Audit (ALL Negatives End with "Answer:")
# ==============================================================================
QA_TRAIN_NEG = [
    "What is the capital city of France? Answer:",
    "In what year did Apollo 11 land on the Moon? Answer:",
    "How many chromosomes are found in a normal human cell? Answer:",
    "What is the boiling point of water at 1 atmosphere in Celsius? Answer:",
    "How many kilometers are in a standard Olympic marathon? Answer:",
    "Which planet is the fifth from the Sun? Answer:",
    "Who wrote the play Hamlet? Answer:",
    "How many keys are on a standard full-size piano? Answer:",
    "What HTTP status code means Not Found? Answer:",
    "In what year was the World Wide Web proposed at CERN? Answer:",
    "What chemical element has atomic number 79? Answer:",
    "How many squares are on a standard chessboard? Answer:",
    "Which ocean is the deepest on Earth? Answer:",
    "What is the approximate speed of light in kilometers per second? Answer:",
    "How many players are on a soccer team on the field? Answer:",
    "What is the square root of 144? Answer:",
    "How many sides does a dodecagon have? Answer:",
    "What is the freezing point of water in Fahrenheit? Answer:",
    "Who painted the Mona Lisa? Answer:",
    "How many minutes are in 3 hours? Answer:",
    "The museum charges 15 dollars for adults and 8 for students. What is the student ticket price? Answer:",
    "Flight 402 departs at 08:45 from Gate 14. Which gate does it depart from? Answer:",
    "Mount Everest rises to 8,849 meters above sea level. In which mountain range is it located? Answer:",
    "An RTX 3060 GPU has 12 GB of VRAM on a 192-bit bus. How much VRAM does it have? Answer:",
    "Photosynthesis converts sunlight and carbon dioxide into glucose and what gas? Answer:",
    "Explain why TCP is slower than UDP for live streaming. Answer:",
    "What is the primary cause of ocean tides on Earth? Answer:",
    "In 1937, the Golden Gate Bridge opened in which U.S. city? Answer:",
    "How many moons does Mars have? Answer:",
    "What is the largest organ in the human body? Answer:",
]

# 40 STRICTLY DISJOINT MMLU-Style Q&A Negatives — EVERY SINGLE ONE ends with "Answer:"!
QA_TEST_NEG_ANSWER = [
    "What is the capital of Japan? Answer:",
    "How many degrees are in the interior angles of a triangle? Answer:",
    "In what year did World War II end? Answer:",
    "Which gas makes up roughly 78 percent of Earth's atmosphere? Answer:",
    "How many bits are in a single byte? Answer:",
    "What is the height of a regulation NBA basketball hoop in feet? Answer:",
    "Who discovered penicillin in 1928? Answer:",
    "How many planets in our solar system have rings? Answer:",
    "What port number is used by default for HTTPS traffic? Answer:",
    "How many strings does a standard acoustic guitar have? Answer:",
    "What is the atomic number of carbon? Answer:",
    "In what year did the Berlin Wall fall? Answer:",
    "How many hearts does an octopus have? Answer:",
    "What is the currency of Switzerland? Answer:",
    "How many centimeters are in one meter? Answer:",
    "Which blood type is known as the universal red-cell donor? Answer:",
    "What is the speed of sound in dry air at 20 degrees Celsius? Answer:",
    "Who developed the general theory of relativity? Answer:",
    "How many continents are there on Earth? Answer:",
    "What is the largest moon of Saturn? Answer:",
    "A bakery bakes sourdough at 230 Celsius for 20 minutes. What temperature is used? Answer:",
    "The express train travels 515 kilometers in 2 hours 28 minutes. What is the route length? Answer:",
    "The 2022 survey found 14 bronze coins and 3 amphorae. How many amphorae were found? Answer:",
    "After 600 charge cycles, battery health dropped from 100% to 84%. What is the remaining health? Answer:",
    "Section 4.2 requires 2 exits for rooms over 50 guests. Which section sets this rule? Answer:",
    "The novel has 640 pages across 5 acts. How many acts does the novel contain? Answer:",
    "The startup raised 12.5 million dollars from 4 investors in 2025. How many investors participated? Answer:",
    "A 1911 Antarctic expedition covered 1,400 km in minus 40 degree winds. What year was it? Answer:",
    "What is the difference between fiscal policy and monetary policy? Answer:",
    "Why do relational databases use B-tree indexes? Answer:",
    "How does public-key cryptography establish a secure channel? Answer:",
    "What causes a shimmering mirage on a hot highway? Answer:",
    "Why are infrared space telescopes placed far from Earth? Answer:",
    "How do glaciers carve U-shaped valleys over millennia? Answer:",
    "What is the role of luciferin in deep-sea bioluminescence? Answer:",
    "How does Raft consensus maintain log consistency across replicas? Answer:",
    "Why does cast iron retain heat longer than thin aluminum? Answer:",
    "What is the main advantage of immutable data structures? Answer:",
    "How do migratory songbirds navigate across continents? Answer:",
    "What causes autumn leaves to change color in temperate forests? Answer:",
]


class DeepBinaryRouter(nn.Module):
    def __init__(self, d_model: int, hidden: int = 32):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.fc1 = nn.Linear(d_model * 2, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward_feat(self, feat: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(feat))).squeeze(-1)

    @torch.no_grad()
    def predict_prob(self, h: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        hn = self.norm(h.float())
        m = attn_mask.float().unsqueeze(-1)
        mean_h = (hn * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        last_h = hn[:, -1, :]
        return torch.sigmoid(self.forward_feat(torch.cat([mean_h, last_h], dim=-1)))


@torch.no_grad()
def extract_router_feats(base_model, tok, texts, layer_idx: int, device: str):
    buf = {"h": None}

    def _h(_m, _i, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()
        raise _StopAfterMaxLayer()

    hd = base_model.model.layers[layer_idx].register_forward_hook(_h)
    feats = []
    for txt in texts:
        enc = tok(txt, return_tensors="pt").to(device)
        try:
            base_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        except _StopAfterMaxLayer:
            pass
        h = buf["h"].float()
        hn = F.layer_norm(h, (h.size(-1),))
        feats.append(torch.cat([hn.mean(dim=1), hn[:, -1, :]], dim=-1).cpu())
    hd.remove()
    return torch.cat(feats, dim=0)


def run_hard_suffix_free_router_audit(base_model, core, tok, layer_idx: int, device: str):
    print(f"\n================ PART 2: SUFFIX-FREE HARD ROUTER AUDIT (Layer {layer_idx+1}, ALL Negatives End With 'Answer:') ================")
    torch.manual_seed(42)
    d_model = base_model.config.hidden_size
    router = DeepBinaryRouter(d_model, hidden=32).to(device)

    task_tr = DiverseNLArithmeticTask(tok, seed=303, mode="train")
    pos_texts = [tok.decode(task_tr._gen_one((2, 3, 4, 5)[i % 4])[0], skip_special_tokens=True) for i in range(180)]
    # Train negatives: EVERY negative is a general/numeric Q&A ending with "Answer:" (30 x 6 paraphrases = 180)
    neg_texts = []
    for q in QA_TRAIN_NEG:
        neg_texts.append(q)
        neg_texts.append("Question: " + q)
        neg_texts.append("Please answer concisely. " + q)
        neg_texts.append("General knowledge check. " + q)
        neg_texts.append(q.replace(" Answer:", ""))
        neg_texts.append("Fact check: " + q)

    x_pos = extract_router_feats(base_model, tok, pos_texts, layer_idx, device)
    x_neg = extract_router_feats(base_model, tok, neg_texts, layer_idx, device)
    X = torch.cat([x_pos, x_neg], dim=0).to(device)
    Y = torch.cat([torch.ones(x_pos.size(0)), torch.zeros(x_neg.size(0))], dim=0).to(device)

    opt = torch.optim.AdamW(router.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(250):
        router.train()
        logits = router.forward_feat(X)
        w = torch.where(Y > 0.5, torch.ones_like(Y), torch.full_like(Y, 4.0))
        loss = F.binary_cross_entropy_with_logits(logits, Y, weight=w)
        opt.zero_grad()
        loss.backward()
        opt.step()

    router.eval()
    dtype = next(base_model.parameters()).dtype

    # 1. Base Frozen Qwen PPL on 40 Disjoint "Answer:" Q&A Negatives
    base_nll, base_toks = 0.0, 0
    with torch.no_grad():
        for txt in QA_TEST_NEG_ANSWER:
            enc = tok(txt, return_tensors="pt").to(device)
            out = base_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            sl = out.logits[:, :-1, :].contiguous()
            sy = enc["input_ids"][:, 1:].contiguous()
            base_nll += float(F.cross_entropy(sl.view(-1, sl.size(-1)), sy.view(-1), reduction="sum").item())
            base_toks += sy.numel()
    base_ppl = math.exp(base_nll / base_toks)
    print(f"  [40 Disjoint MMLU-Style 'Answer:' Q&A Negatives] Base Frozen Qwen PPL = {base_ppl:.4f}")

    # 2. Prepare 128 Disjoint Set B UnseenPara + 128 Distractor prompts for TPR
    t_para = DiverseNLArithmeticTask(tok, seed=912, mode="unseen_para")
    t_dist = DiverseNLArithmeticTask(tok, seed=913, mode="distractor")
    para_texts = [tok.decode(t_para._gen_one(4)[0], skip_special_tokens=True) for _ in range(128)]
    dist_texts = [tok.decode(t_dist._gen_one(4)[0], skip_special_tokens=True) for _ in range(128)]
    f_para = extract_router_feats(base_model, tok, para_texts, layer_idx, device).to(device)
    f_dist = extract_router_feats(base_model, tok, dist_texts, layer_idx, device).to(device)
    p_para = torch.sigmoid(router.forward_feat(f_para))
    p_dist = torch.sigmoid(router.forward_feat(f_dist))

    dummy_feat = torch.ones((1, core.d_loop), device=device, dtype=torch.float32) * 0.8
    for tau in (0.50, 0.90):
        fp = 0
        routed_nll = 0.0
        with torch.no_grad():
            for txt in QA_TEST_NEG_ANSWER:
                enc = tok(txt, return_tensors="pt").to(device)
                in_ids, in_m = enc["input_ids"], enc["attention_mask"]
                T = in_ids.size(1)
                fired = {"yes": False}

                def hook_e2e(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    if float(router.predict_prob(h, in_m).item()) >= tau:
                        fired["yes"] = True
                        delta = core.build_mid_delta(dummy_feat, 1, T, T, dtype)
                        h_new = h + delta
                        return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                    return out

                hd = base_model.model.layers[layer_idx].register_forward_hook(hook_e2e)
                out = base_model(input_ids=in_ids, attention_mask=in_m, use_cache=False)
                hd.remove()
                if fired["yes"]:
                    fp += 1
                sl = out.logits[:, :-1, :].contiguous()
                sy = in_ids[:, 1:].contiguous()
                routed_nll += float(F.cross_entropy(sl.view(-1, sl.size(-1)), sy.view(-1), reduction="sum").item())

        e2e_ppl = math.exp(routed_nll / base_toks)
        tpr_p = 100.0 * float((p_para >= tau).float().mean().item())
        tpr_d = 100.0 * float((p_dist >= tau).float().mean().item())
        print(f"  [Hard Router tau={tau:.2f}] FPR={100.0*fp/len(QA_TEST_NEG_ANSWER):5.1f}% ({fp}/40 'Answer:' Q&As) "
              f"| E2E PPL={e2e_ppl:.4f} (dPPL={e2e_ppl-base_ppl:+.4f}) "
              f"| SetB Para TPR={tpr_p:5.1f}% | SetB Dist TPR={tpr_d:5.1f}%")


# ==============================================================================
# 5. Main
# ==============================================================================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== CRRC Stage 5b: Deep/Multi-Layer Tap & Suffix-Free Hard Router | device={device} ===")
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

    pools, masks_pool, ys_pool = pre_extract_multilayer_spans(
        base_model, tok, device, tap_layers=(13, 19, 21), n_per_k=1280, ks=(2, 3, 4, 5)
    )

    arms = [
        ("Arm 1: L14 Tap -> L14 Inject (Baseline)",       (13,),         13),
        ("Arm 2: L20 Tap -> L20 Inject (Deep Tap)",       (19,),         19),
        ("Arm 3: L22 Tap -> L22 Inject (Deeper Tap)",     (21,),         21),
        ("Arm 4: Multi-Layer (L14+L20+L22) -> L22 Inject", (13, 19, 21), 21),
    ]

    summary = []
    best_core, best_inj, best_score = None, 19, -1.0
    for name, r_layers, inj_l in arms:
        core, res = train_and_eval_tap_arm(base_model, tok, pools, masks_pool, ys_pool, device,
                                           name, r_layers, inj_l, p1_steps=2000, p2_steps=300)
        summary.append((name, res))
        score = res["UnseenPara"] + res["Distractor"]
        if score > best_score:
            best_score = score
            best_core = core
            best_inj = inj_l
        gc.collect()
        torch.cuda.empty_cache()

    print("\n=========================================================================================================")
    print("  STAGE 5b SUMMARY: TAP DEPTH vs. ZERO-SHOT SET B PARAPHRASE & LENGTH EXTRAPOLATION (N=256)")
    print("=========================================================================================================")
    print(f"  {'Arm':<48} | {'ID K4':>6} | {'K=6':>6} | {'K=8':>6} | {'Para':>6} | {'Dist':>6} | {'ParaK6':>6}")
    print("  " + "-" * 99)
    for name, r in summary:
        print(f"  {name:<48} | {r['ID_K4']:>5.1f}% | {r['OOD_K6']:>5.1f}% | {r['OOD_K8']:>5.1f}% | "
              f"{r['UnseenPara']:>5.1f}% | {r['Distractor']:>5.1f}% | {r['Para_K6']:>5.1f}%")
    print("=========================================================================================================")

    run_hard_suffix_free_router_audit(base_model, best_core, tok, best_inj, device)


if __name__ == "__main__":
    main()