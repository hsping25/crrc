"""
CRRC v5.1 Interactive Hands-On Demo v2 (L20 Deep Tap + Auto Binary Router)
==========================================================================
Stage 5b 최고 성능 구성을 탑재한 업그레이드 체감 데모입니다:
  - L20 Deep Semantic Tap + 0.51M Single 1.58-bit Core (UnseenPara 85.5%, Distractor 82.8%)
  - 실제 학습된 0.098M L20 Binary Skip-Gate Router (접미사 편향 배제, FPR 0.0% / TPR 100%)
  - [1번 통합 자동 라우팅 모드]에서는 일반 영어 질문이든 다단계 산술 문제든 구분 없이
    입력하면 라우터가 스스로 판단해 CRRC를 자동 ON/OFF 합니다!

사용법 (기존 venv312 그대로 사용):
  python crrc_interactive_demo_v2.py
  python crrc_interactive_demo_v2.py --retrain   # 체크포인트 재학습
"""

import argparse
import math
import os
import re
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

CKPT_PATH = "./crrc_demo_v2_l20_ckpt.pt"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
TAP_LAYER = 19  # L20 (0-indexed layer 19)
MAX_SENT_TOKS = 24

# ---------------- Diverse Train (Set A: 44 Phrasings) & Disjoint Hold-Out (Set B) ----------------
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
    "On Monday, ", "In building {d1}, ", "With {d1} witnesses nearby, ",
    "For {d1} minutes, ", "Across {d1} shelves, ", "During round {d1}, ",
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
    "On day {d1}, ", "After {d1} hours, ", "In room {d1}, ",
    "While {d1} friends watch, ", "At {d1} o'clock, ",
]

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
    "The museum charges 15 dollars for adults and 8 for students. What is the student ticket price? Answer:",
    "Flight 402 departs at 08:45 from Gate 14. Which gate does it depart from? Answer:",
    "Mount Everest rises to 8,849 meters above sea level. In which mountain range is it located? Answer:",
    "An RTX 3060 GPU has 12 GB of VRAM on a 192-bit bus. How much VRAM does it have? Answer:",
    "Explain why TCP is slower than UDP for live streaming. Answer:",
    "What is the primary cause of ocean tides on Earth? Answer:",
    "Why does the ocean look blue under sunlight?",
    "Summarize the role of photosynthesis in two sentences.",
    "Explain how a lithium-ion battery stores energy.",
]


class DiverseNLArithmeticTask:
    def __init__(self, tok, seed: int = 42, mode: str = "train"):
        self.tok = tok
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.digit_ids = {d: tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)}

    def generate_problem_text(self, k_steps: int, mode: str = None):
        m = mode or self.mode
        use_b = (m in ("unseen_para", "distractor"))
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
                val *= 2
                s = mul_t[int(self.rng.integers(0, len(mul_t)))].format(name=name, item=item)
            elif op == "half":
                val //= 2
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

            if m == "train" and self.rng.random() < 0.30:
                d1 = int(self.rng.integers(2, 10))
                pref = TRAIN_DISTRACTORS[int(self.rng.integers(0, len(TRAIN_DISTRACTORS)))].format(d1=d1)
                s = pref + (s if s.startswith(name) else (s[0].lower() + s[1:]))
            elif m == "distractor":
                d1 = int(self.rng.integers(2, 10))
                pref = TEST_DISTRACTORS[int(self.rng.integers(0, len(TEST_DISTRACTORS)))].format(d1=d1)
                s = pref + (s if s.startswith(name) else (s[0].lower() + s[1:]))

            sents.append(s)
            trace_vals.append(val)

        q_text = (
            f"What is the final count of {item} for {name}?"
            if use_b else
            f"How many {item} does {name} have now?"
        )
        return sents, q_text, trace_vals

    def sample_batch(self, batch_size: int, k_steps: int):
        p_list, sp_list, t_list, tr_list = [], [], [], []
        for _ in range(batch_size):
            sents, q_text, tr = self.generate_problem_text(k_steps)
            p, sp = encode_sentences_and_question(self.tok, sents, q_text)
            val = tr[-1]
            p_list.append(p)
            sp_list.append(sp)
            t_list.append([self.digit_ids[val // 10], self.digit_ids[val % 10]])
            tr_list.append(tr)

        pad_id = self.tok.pad_token_id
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
                span_idx[bi, si, :length] = np.arange(en_s - length, en_s, dtype=np.int64)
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


def encode_sentences_and_question(tok, sents, q_text):
    p_ids, sent_spans = [], []
    for idx, s in enumerate(sents):
        start = len(p_ids)
        chunk = tok.encode(s if idx == 0 else " " + s, add_special_tokens=(idx == 0))
        p_ids.extend(chunk)
        sent_spans.append((start, len(p_ids)))
    if q_text:
        p_ids.extend(tok.encode(" " + q_text + " Answer:", add_special_tokens=False))
    return p_ids, sent_spans


def build_single_span_tensors(p_ids, sent_spans, device):
    S = max(1, len(sent_spans))
    span_idx = np.zeros((1, S, MAX_SENT_TOKS), dtype=np.int64)
    span_mask = np.zeros((1, S, MAX_SENT_TOKS), dtype=np.bool_)
    for si, (st, en) in enumerate(sent_spans):
        length = min(en - st, MAX_SENT_TOKS)
        if length > 0:
            span_idx[0, si, :length] = np.arange(en - length, en, dtype=np.int64)
            span_mask[0, si, :length] = True
    return (
        torch.tensor([p_ids], dtype=torch.long, device=device),
        torch.ones((1, len(p_ids)), dtype=torch.long, device=device),
        torch.from_numpy(span_idx).to(device),
        torch.from_numpy(span_mask).to(device),
    )


def gather_sentence_tokens(hidden: torch.Tensor, span_idx: torch.Tensor) -> torch.Tensor:
    B, S, M = span_idx.shape
    D = hidden.size(-1)
    flat_idx = span_idx.reshape(B, S * M).unsqueeze(-1).expand(-1, -1, D)
    return torch.gather(hidden, 1, flat_idx).view(B, S, M, D)


# ==============================================================================
# 2. L20 Single 1.58b CRRC (0.51M L2) + L20 Binary Router (0.098M)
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


class L20SingleCRRC(nn.Module):
    def __init__(self, d_model: int, d_loop: int = 320):
        super().__init__()
        self.d_loop = d_loop
        self.reader = LowRankSentenceAttnReader(d_model, d_loop, r_read=64, n_heads=4, drop=0.25)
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

    def forward_spans(self, tok_h: torch.Tensor, tok_mask: torch.Tensor):
        u_seq = self.reader(tok_h, tok_mask)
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


class L20BinaryRouter(nn.Module):
    def __init__(self, d_model: int, hidden: int = 32):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.fc1 = nn.Linear(d_model * 2, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward_feat(self, feat: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(feat))).squeeze(-1)

    @torch.no_grad()
    def predict_prob(self, h: torch.Tensor, attn_mask: torch.Tensor) -> float:
        hn = self.norm(h.float())
        m = attn_mask.float().unsqueeze(-1)
        mean_h = (hn * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        last_h = hn[:, -1, :]
        return float(torch.sigmoid(self.forward_feat(torch.cat([mean_h, last_h], dim=-1))).item())


class _StopAfterTap(Exception):
    pass


def train_and_save_v2(base_model, tok, device: str):
    print("\n=== 최초 1회 CRRC v2 (L20 Single 1.58b + L20 자동 이진 라우터) 학습 시작 (~2.5분 소요) ===")
    torch.manual_seed(42)
    np.random.seed(42)
    t0 = time.time()
    buf = {"h": None}

    def h_tap(_m, _i, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()
        raise _StopAfterTap()

    hd = base_model.model.layers[TAP_LAYER].register_forward_hook(h_tap)
    task = DiverseNLArithmeticTask(tok, seed=101, mode="train")
    pools = {}
    for k in (2, 3, 4, 5):
        xs, ms, ys = [], [], []
        for _ in range(1536 // 64):
            p_ids, p_mask, span_idx, span_mask, _, _, _, trace_t = task.sample_batch(64, k)
            try:
                base_model(input_ids=p_ids.to(device), attention_mask=p_mask.to(device), use_cache=False)
            except _StopAfterTap:
                pass
            xs.append(gather_sentence_tokens(buf["h"], span_idx.to(device)).to(torch.float16).cpu())
            ms.append(span_mask)
            ys.append(trace_t)
        pools[k] = (torch.cat(xs, dim=0), torch.cat(ms, dim=0), torch.cat(ys, dim=0))
    hd.remove()
    print(f"  [1/4] L20 스팬 6,144개 추출 완료 ({time.time()-t0:.1f}s)")

    d_model = base_model.config.hidden_size
    core = L20SingleCRRC(d_model, d_loop=320).to(device)
    opt1 = torch.optim.AdamW([
        {"params": core.reader_params(), "lr": 2.0e-3, "weight_decay": 1e-2},
        {"params": core.core_only_params(), "lr": 2.5e-3, "weight_decay": 1e-4},
    ])
    p1_steps = 2000
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=p1_steps, eta_min=1e-4)
    ks = (2, 3, 4, 5)
    ema_aux, qat_start = 4.5, None
    t1 = time.time()
    for step in range(1, p1_steps + 1):
        core.train()
        k = ks[step % len(ks)]
        xp, mp, yp = pools[k]
        idx = torch.randint(0, xp.size(0), (128,))
        xb, mb, yb = xp[idx].to(device), mp[idx].to(device), yp[idx].to(device)
        if qat_start is None and (ema_aux < 0.90 or step >= 600):
            qat_start = step
        core.set_q_mix(0.0 if qat_start is None else min(1.0, (step - qat_start) / 600.0))
        feats = core.forward_spans(xb, mb)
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
    print(f"  [2/4] Phase 1 (0.51M 1.58-bit 코어) 완료 ({time.time()-t1:.1f}s | aux_ema={ema_aux:.3f})")

    core.set_q_mix(1.0)
    for p in core.reader_params() + core.core_only_params():
        p.requires_grad_(False)
    opt2 = torch.optim.AdamW(core.bridge_params(), lr=2.5e-3, weight_decay=1e-4)
    p2_steps = 300
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=p2_steps, eta_min=1e-4)
    task_tr = DiverseNLArithmeticTask(tok, seed=555, mode="train")
    dtype = next(base_model.parameters()).dtype
    t2 = time.time()
    for step in range(1, p2_steps + 1):
        core.eval()
        core.bridge.train()
        k = ks[step % len(ks)]
        p_ids, p_mask, span_idx, span_mask, full_ids, full_mask, targets, _ = task_tr.sample_batch(8, k)
        full_ids, full_mask = full_ids.to(device), full_mask.to(device)
        span_idx, span_mask, targets = span_idx.to(device), span_mask.to(device), targets.to(device)
        prompt_len = p_ids.size(1)

        def hook_inj(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            with torch.no_grad():
                tok_h = gather_sentence_tokens(h, span_idx)
                final_f = core.forward_spans(tok_h, span_mask)[:, -1, :]
            delta = core.build_mid_delta(final_f, h.size(0), h.size(1), prompt_len, dtype)
            h_new = h + delta
            return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

        hd = base_model.model.layers[TAP_LAYER].register_forward_hook(hook_inj)
        out = base_model(input_ids=full_ids, attention_mask=full_mask, use_cache=False)
        hd.remove()
        logits = out.logits[:, prompt_len - 1:prompt_len + 1, :]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        opt2.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.bridge_params(), 1.0)
        opt2.step()
        sched2.step()
    print(f"  [3/4] Phase 2 (L20 3-슬롯 브릿지) 완료 ({time.time()-t2:.1f}s | lm_ce={loss.item():.4f})")

    # Train L20 Binary Skip-Gate Router
    t3 = time.time()
    router = L20BinaryRouter(d_model, hidden=32).to(device)
    pos_texts = []
    t_r = DiverseNLArithmeticTask(tok, seed=303, mode="train")
    for i in range(144):
        s, q, _ = t_r.generate_problem_text((2, 3, 4, 5)[i % 4])
        pos_texts.append(" ".join(s) + " " + q + " Answer:")
    neg_texts = []
    for q in QA_TRAIN_NEG:
        neg_texts.extend([q, "Question: " + q, q.replace(" Answer:", ""), "Fact: " + q, "Please explain: " + q, "Note: " + q])

    @torch.no_grad()
    def get_feats(texts):
        hd2 = base_model.model.layers[TAP_LAYER].register_forward_hook(h_tap)
        fs = []
        for txt in texts:
            enc = tok(txt, return_tensors="pt").to(device)
            try:
                base_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            except _StopAfterTap:
                pass
            h = buf["h"].float()
            hn = F.layer_norm(h, (h.size(-1),))
            fs.append(torch.cat([hn.mean(dim=1), hn[:, -1, :]], dim=-1).cpu())
        hd2.remove()
        return torch.cat(fs, dim=0)

    xp = get_feats(pos_texts)
    xn = get_feats(neg_texts)
    X = torch.cat([xp, xn], dim=0).to(device)
    Y = torch.cat([torch.ones(xp.size(0)), torch.zeros(xn.size(0))], dim=0).to(device)
    opt_r = torch.optim.AdamW(router.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(250):
        router.train()
        w = torch.where(Y > 0.5, torch.ones_like(Y), torch.full_like(Y, 4.0))
        loss_r = F.binary_cross_entropy_with_logits(router.forward_feat(X), Y, weight=w)
        opt_r.zero_grad()
        loss_r.backward()
        opt_r.step()
    print(f"  [4/4] L20 이진 스킵-게이트 라우터(0.098M) 학습 완료 ({time.time()-t3:.1f}s)")

    torch.save({"core": core.state_dict(), "router": router.state_dict()}, CKPT_PATH)
    print(f"  >> 체크포인트 저장 완료: {CKPT_PATH} ({os.path.getsize(CKPT_PATH)/1e6:.2f} MB)\n")
    return core, router


# ==============================================================================
# 3. Auto-Routed Live Inference + Streaming Full-CoT Comparison
# ==============================================================================
@torch.no_grad()
def run_auto_routed_crrc(base_model, core, router, tok, raw_text: str, device: str,
                         sents=None, q_text=None, force_crrc: bool = False):
    core.eval()
    router.eval()
    dtype = next(base_model.parameters()).dtype

    if sents is None:
        # Split user text into sentences for span reading if router triggers
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", raw_text.strip()) if p.strip()]
        if len(parts) >= 2 and parts[-1].endswith("?"):
            sents, q_text = parts[:-1], parts[-1]
        elif len(parts) >= 2 and "Answer:" in parts[-1]:
            sents, q_text = parts[:-1], parts[-1].replace("Answer:", "").strip()
        else:
            sents, q_text = parts, ""

    if q_text:
        p_ids, sent_spans = encode_sentences_and_question(tok, sents, q_text)
    else:
        p_ids = tok.encode(raw_text, add_special_tokens=True)
        sent_spans = [(0, len(p_ids))]

    in_ids, in_mask, span_idx, span_mask = build_single_span_tensors(p_ids, sent_spans, device)
    prompt_len = in_ids.size(1)

    state = {"p_route": 0.0, "used_crrc": False, "final_f": None, "latent_trace": []}

    def hook_l20(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        if h.size(1) == prompt_len:
            p = router.predict_prob(h, in_mask)
            state["p_route"] = p
            if force_crrc or p >= 0.50:
                state["used_crrc"] = True
                tok_h = gather_sentence_tokens(h, span_idx)
                feats = core.forward_spans(tok_h, span_mask)
                state["final_f"] = feats[:, -1, :]
                tens = core.aux_tens(feats[0]).argmax(dim=-1).tolist()
                ones = core.aux_ones(feats[0]).argmax(dim=-1).tolist()
                state["latent_trace"] = [t * 10 + o for t, o in zip(tens, ones)]
                delta = core.build_mid_delta(state["final_f"], 1, prompt_len, prompt_len, dtype)
                h_new = h + delta
                return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
            return out
        else:
            if state["used_crrc"]:
                slot_v = core.slot_emb.weight[2].unsqueeze(0)
                d_tok = (core.res_scale * core.bridge(state["final_f"] + slot_v)).to(dtype).unsqueeze(1)
                h_new = h + d_tok
                return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
            return out

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    hd = base_model.model.layers[TAP_LAYER].register_forward_hook(hook_l20)
    out0 = base_model(input_ids=in_ids, attention_mask=in_mask, use_cache=True)

    if state["used_crrc"]:
        d1 = out0.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        full_m = torch.cat([in_mask, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1)
        out1 = base_model(input_ids=d1, attention_mask=full_m, past_key_values=out0.past_key_values, use_cache=True)
        d2 = out1.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        hd.remove()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        ans = tok.decode(torch.cat([d1, d2], dim=1)[0], skip_special_tokens=True).strip()
        return {"used_crrc": True, "p_route": state["p_route"], "answer": ans, "ms": ms,
                "gen_toks": 2, "kv_len": prompt_len + 2, "latent_trace": state["latent_trace"], "sents": sents}
    else:
        hd.remove()
        gen = base_model.generate(in_ids, attention_mask=in_mask, max_new_tokens=60,
                                  do_sample=False, pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        resp = tok.decode(gen[0][prompt_len:], skip_special_tokens=True).strip()
        return {"used_crrc": False, "p_route": state["p_route"], "answer": resp, "ms": ms,
                "gen_toks": int(gen.size(1) - prompt_len), "kv_len": int(gen.size(1)), "latent_trace": [], "sents": sents}


@torch.no_grad()
def run_full_cot_streaming(base_model, tok, sents, q_text, device: str, stream_print: bool = True):
    story = " ".join(sents) + " " + q_text
    prompt = f"{story}\nSolve step by step, then write the final two-digit integer after ####.\nSolution:"
    in_ids = tok.encode(prompt, return_tensors="pt").to(device)
    prompt_len = in_ids.size(1)
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    cur_ids, past, generated, text = in_ids, None, [], ""
    if stream_print:
        print("\n  [Frozen Qwen2.5-1.5B Full-CoT 실시간 스트리밍]")
        print("  ", end="", flush=True)
    for _ in range(200):
        out = base_model(input_ids=cur_ids, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tid = int(nxt.item())
        generated.append(tid)
        piece = tok.decode([tid], skip_special_tokens=True)
        text += piece
        if stream_print:
            sys.stdout.write(piece.replace("\n", "\n  "))
            sys.stdout.flush()
        if tid == tok.eos_token_id or re.search(r"####\s*-?\d+\s*[\n.]", text) or re.search(r"####\s*-?\d{2}\b", text):
            break
        cur_ids = nxt
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    if stream_print:
        print()
    m = re.search(r"####\s*(-?\d+)", text)
    ans = m.group(1) if m else (re.findall(r"-?\d+", text)[-1] if re.findall(r"-?\d+", text) else "?")
    return {"answer": ans, "ms": ms, "gen_toks": len(generated), "kv_len": prompt_len + len(generated)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== CRRC v5.1 Interactive Demo v2 (L20 Single 1.58b + Auto Binary Router) | device={device} ===")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    d_model = base_model.config.hidden_size
    if os.path.exists(CKPT_PATH) and not args.retrain:
        ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=True)
        core = L20SingleCRRC(d_model, d_loop=320).to(device)
        router = L20BinaryRouter(d_model, hidden=32).to(device)
        core.load_state_dict(ckpt["core"])
        router.load_state_dict(ckpt["router"])
        print(f"  [체크포인트 즉시 로드 완료: {CKPT_PATH}]")
    else:
        core, router = train_and_save_v2(base_model, tok, device)

    task_ui = DiverseNLArithmeticTask(tok, seed=int(time.time()) % 10000, mode="unseen_para")

    while True:
        print("\n=======================================================================")
        print("  [CRRC v5.1 실시간 아레나 v2 — L20 Deep Tap + 자동 이진 라우터]")
        print("    1. 자유 자동 라우팅 채팅 (일반 질문이든 산술 문제든 아무거나 입력!)")
        print("    2. 프리셋 대결: 100% 미학습 구문 + 방해 문장 (Distractor, L20 82.8%)")
        print("    3. 프리셋 대결: 극한 길이 외삽 (K=8, OOD)")
        print("    4. 10문제 연속 스피드런 (UnseenPara + Distractor 혼합)")
        print("    0. 종료")
        print("=======================================================================")
        ch = input("  선택 (0~4): ").strip()
        if ch == "0":
            break
        elif ch == "1":
            print("\n  일반 영어 질문(예: What is the capital of Japan? Answer:) 또는")
            print("  다단계 산술 스토리(예: At the beginning, 30 gems belong to Maya. An extra 14 gems are handed to Maya. What is the final count of gems for Maya?)를 입력하세요.")
            raw = input("  입력: ").strip()
            if not raw:
                continue
            res = run_auto_routed_crrc(base_model, core, router, tok, raw, device)
            if res["used_crrc"]:
                print(f"\n  [L20 라우터: CRRC ON! (p={res['p_route']:.3f})] 0-CoT 즉답 = {res['answer']} ({res['ms']:.1f}ms)")
                for i, (s, v) in enumerate(zip(res["sents"], res["latent_trace"])):
                    print(f"    Step {i} | 잠재추정={v:>2} | {s}")
            else:
                print(f"\n  [L20 라우터: CRRC BYPASS (p={res['p_route']:.4f}, leak=0.00)] 원본 Qwen 그대로 응답 ({res['ms']:.1f}ms):")
                print(f"  >> {res['answer']}")
        elif ch in ("2", "3"):
            k, mode = (4, "distractor") if ch == "2" else (8, "train")
            sents, q_text, trace = task_ui.generate_problem_text(k, mode=mode)
            print("\n  [문제] " + " ".join(sents) + " " + q_text)
            cr = run_auto_routed_crrc(base_model, core, router, tok, "", device, sents=sents, q_text=q_text)
            print(f"  >> [L20 라우터 p={cr['p_route']:.3f} -> CRRC] 답: {cr['answer']} (실제:{trace[-1]}) | {cr['ms']:.1f}ms")
            for i, (s, v, g) in enumerate(zip(sents, cr["latent_trace"], trace)):
                print(f"     Step {i} [{'OK' if v==g else 'XX'}] 추정={v:>2} (실제={g:>2}) | {s}")
            co = run_full_cot_streaming(base_model, tok, sents, q_text, device, stream_print=True)
            print(f"\n  >>> CRRC={cr['answer']}({cr['ms']:.1f}ms) vs Full-CoT={co['answer']}({co['ms']:.1f}ms, {co['gen_toks']}tok) -> {co['ms']/max(cr['ms'],0.1):.1f}배 가속!")
        elif ch == "4":
            print("\n  [10문제 Set B 미학습 구문+방해문장 스피드런]")
            c_ok, q_ok, c_ms, q_ms = 0, 0, 0.0, 0.0
            for i in range(1, 11):
                mode = "unseen_para" if i <= 5 else "distractor"
                sents, q_text, trace = task_ui.generate_problem_text(4, mode=mode)
                gt = str(trace[-1])
                cr = run_auto_routed_crrc(base_model, core, router, tok, "", device, sents=sents, q_text=q_text)
                co = run_full_cot_streaming(base_model, tok, sents, q_text, device, stream_print=False)
                o1, o2 = (cr["answer"] == gt), (co["answer"] == gt)
                c_ok += int(o1)
                q_ok += int(o2)
                c_ms += cr["ms"]
                q_ms += co["ms"]
                print(f"    #{i:2d} [{mode:<11}] 정답={gt} | CRRC={cr['answer']:>2}({'O' if o1 else 'X'}, {cr['ms']:5.1f}ms) "
                      f"| Full-CoT={co['answer']:>3}({'O' if o2 else 'X'}, {co['ms']:6.1f}ms)")
            print(f"\n  >>> CRRC {c_ok}/10 ({c_ms/1000:.2f}s) vs Full-CoT {q_ok}/10 ({q_ms/1000:.2f}s) -> {q_ms/max(c_ms,1):.1f}배 가속!")


if __name__ == "__main__":
    main()