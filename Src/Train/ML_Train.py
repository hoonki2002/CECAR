"""
Learned cache policies of CECAR: training and hit-rate evaluation.

For every MoE layer, two small expert-independent scorers are trained from routing histories
(``MultiEvictionScorer`` = ML_CECAR). ``EvictionScorerMLCache`` (ML_FlashMoE) is a reference implementation of the
learned eviction model of FlashMoE, used only for comparison.

How it maps to the paper
------------------------
* Input features per expert (Eq. 1-2): recency score ``1 / (steps since last use)`` and frequency score
  ``count / max count`` (see ``build_lru_lfu_scores`` and ``run_pipeline``).
* Targets: the Belady reuse distance ``D`` of every expert (steps until it is requested again, infinite if never).
    - ``ffn_short`` (FFN_Hot in the paper, Eq. 3): linear, ``(D - 1) / (K - 1)`` clipped to [0, 1]; ``K`` is
      ``belady_topk`` in ``MODEL_CONFIGS`` (98 for Qwen3-30B-A3B, 48 for the other two models); never reused counts as ``K``.
    - ``ffn_long``  (FFN_Cold in the paper, Eq. 4): three-level step with ``D_cold = COLD_REUSE_DISTANCE`` (15):
      0 if ``D < D_cold``, 0.5 if ``D_cold <= D < 2 * D_cold``, 1 otherwise (including never reused).
  This is the target definition with which the shipped Qwen3-30B-A3B policy was trained.
* Loss / optimisation: MSE, AdamW (lr 2e-3, batch 512), early stopping with
  patience 5 on the training loss. The last 10 % of the samples (at most 20,000) are held out of training;
  they are not used for model selection.
* Eviction score used by the cache simulation (Eq. 5-6):
  ``s = (1 - w) * score_short + w * score_long`` with ``w = min(0.5, 0.5 * C / C_cap)``;
  the expert with the largest score is evicted. ``C`` is the cache size and ``C_cap`` is set with ``--c_cap``
  (default 24, the same value as in the inference / evaluation code).
* Evaluation: layer-wise cache hit rates of LRU, LFU, LIFO, Belady and the learned policies on routing histories of
  several datasets, for the cache sizes in ``CACHE_SIZES``.

Usage (through the ``./train`` wrapper in the repository root, see the README):
    ./train --model_name Qwen3_30B_A3B --mode train_eval --train_ffn_model ML_CECAR --eval_model both
Trained models are written to ``Src/Train/Trained_FFN/<model>/<policy>/base_layer<l>.pt`` and the hit-rate tables to
``Src/Train/Hitrate_Evaluation/``.
"""
import argparse
import os
import time
from collections import defaultdict, deque

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


# ============================================================
# Config
# ============================================================
CACHE_SIZES = [8, 12, 16, 20, 24, 28, 32]
C_CAP_DEFAULT = 24                  # cache size at which both heads get the same weight (w = 0.5), Eq. 6
COLD_REUSE_DISTANCE = 15            # D_cold of the cold target (Eq. 4): steps 0 below D_cold, 0.5 below 2 * D_cold, 1 above
ML_CECAR_BATCH_SIZE = 512           # training batch size of ML_CECAR (as in the training run of the shipped Qwen3-30B-A3B policy)

# num_experts      : routed experts per layer
# belady_topk (K)  : horizon of the linear (hot) Belady reuse-distance target (see the module docstring)
# default_top_k    : experts routed per token by the original router
MODEL_CONFIGS = {
    "OLMoE_1B_7B_0125_Instruct": {
        "num_experts": 64,
        "belady_topk": 48,
        "default_top_k": 8,
        "train_dataset": "triviaqa",
        "ood_datasets": ["triviaqa", "mbpp", "math", "gpqa", "humaneval"],
    },
    "Qwen3_30B_A3B": {
        "num_experts": 128,
        "belady_topk": 98,
        "default_top_k": 8,
        "train_dataset": "triviaqa",
        "ood_datasets": ["triviaqa", "mbpp", "math", "gpqa", "humaneval"],
    },
    "DeepSeek_v2_Lite_Chat": {
        "num_experts": 64,
        "num_shared_experts": 2,
        "belady_topk": 48,
        "default_top_k": 6,
        "train_dataset": "triviaqa",
        "ood_datasets": ["triviaqa", "mbpp", "math", "gpqa", "humaneval"],
    },
}

# size of the ML_CECAR scorers ("base" is the setting used in the paper: 3 layers, hidden size 32)
MODEL_SIZE_CONFIGS = {
    "small": {"hidden_dim": 16, "num_layers": 2},
    "base": {"hidden_dim": 32, "num_layers": 3},
    "large": {"hidden_dim": 64, "num_layers": 4},
}

ML_CECAR = "ML_CECAR"
ML_FlashMoE = "ML_FlashMoE"

# ML_FlashMoE reference implementation
FLASHMOE_HIDDEN_DIM = 64
FLASHMOE_NUM_LAYERS = 3

LEARNING_RATE = 2e-3
EARLY_STOPPING_PATIENCE = 5

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROUTING_DATA_DIR = os.path.join(BASE_DIR, "src", "Routing_history")     # filled by ./build
TRAINED_ROOT = os.path.join(BASE_DIR, "Trained_FFN")                    # trained scorers (read by ./evaluation and ./inference)
EVAL_OUT_ROOT = os.path.join(BASE_DIR, "Hitrate_Evaluation")


# ============================================================
# Timing utilities
# ============================================================
def _sync_if_cuda(device: str):
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


class Timer:
    def __init__(self, device="cuda", enabled=True):
        self.device = device
        self.enabled = enabled
        self.t0 = None
        self.dt = 0.0

    def __enter__(self):
        if self.enabled:
            _sync_if_cuda(self.device)
            self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.enabled:
            _sync_if_cuda(self.device)
            self.dt = time.perf_counter() - self.t0


def fmt_sec(s: float) -> str:
    if s < 1.0:
        return f"{s*1000:.2f} ms"
    return f"{s:.3f} s"


# ============================================================
# Routing PT loader (decode-only payload)
# ============================================================
def _extract_tensor_from_dict(d: dict, pt_path: str):
    preferred_keys = ["tensor", "routing", "routing_logits", "router_logits", "logits", "scores", "data", "x"]
    for k in preferred_keys:
        if k in d and torch.is_tensor(d[k]):
            return d[k]

    tensor_items = [(k, v) for k, v in d.items() if torch.is_tensor(v)]
    if len(tensor_items) == 1:
        return tensor_items[0][1]

    if len(tensor_items) > 1:
        tensor_items.sort(key=lambda kv: kv[1].numel(), reverse=True)
        return tensor_items[0][1]

    raise TypeError(f"{pt_path}: dict element has no tensor values. keys={list(d.keys())}")


def load_decode_routing_as_TBLE(pt_path: str, device: str = "cuda"):
    """
    Returns x as (T, B, L, E) on device.
    Accepts saved payload shapes:
      - (B, T, 1, L, E) or (T, B, L, E) or (B, T, L, E) etc.
    """
    payload = torch.load(pt_path, map_location="cpu")

    if isinstance(payload, dict):
        if "routing_decode" not in payload:
            keys = list(payload.keys())
            raise KeyError(f"{pt_path} missing key 'routing_decode'. Available keys: {keys}")

        routing_list = payload["routing_decode"]
        if not isinstance(routing_list, list) or len(routing_list) == 0:
            raise ValueError(f"{pt_path} payload['routing_decode'] is empty or not a list.")

        if isinstance(routing_list[0], dict):
            routing_list = [_extract_tensor_from_dict(d, pt_path) for d in routing_list]

        x = torch.stack(routing_list, dim=0)

    elif torch.is_tensor(payload):
        x = payload
    else:
        raise TypeError(f"{pt_path} must be dict or tensor. Got type={type(payload)}")

    if x.dim() == 5:
        B, T, b1, L, E = x.shape
        if b1 != 1:
            raise RuntimeError(f"{pt_path} expects inner batch dim=1. Got {b1}")
        x = x.squeeze(2).permute(1, 0, 2, 3)

    elif x.dim() == 4:
        s0, s1, s2, s3 = x.shape
        if s0 <= 64 and s1 > 64:
            x = x.permute(1, 0, 2, 3)

    else:
        raise RuntimeError(f"{pt_path} routing tensor must be 4D or 5D. Got shape={tuple(x.shape)}")

    return x.contiguous().to(device)


# ============================================================
# CPU-side feature/target build
# ============================================================
def get_topk_sequence(data, top_k=8):
    B, T, E = data.shape
    seq = [[[] for _ in range(T)] for _ in range(B)]
    for b in range(B):
        for t in range(T):
            seq[b][t] = torch.topk(data[b, t], top_k).indices.tolist()
    return seq


def build_belady_distance(sequence, num_experts: int):
    """
    Returns dist_tensor: (B, T, E) where dist = next_use_t - t, inf if never used again.
    """
    B, T = len(sequence), len(sequence[0])
    dist_tensor = torch.full((B, T, num_experts), float("inf"), dtype=torch.float32)

    for b in range(B):
        next_use = defaultdict(list)
        for t in range(T):
            for e in sequence[b][t]:
                next_use[e].append(t)
        for e in next_use:
            next_use[e].sort(reverse=True)

        for t in range(T):
            dist_list = []
            for e in range(num_experts):
                while next_use[e] and next_use[e][-1] <= t:
                    next_use[e].pop()
                d = next_use[e][-1] - t if next_use[e] else float("inf")
                dist_list.append(d)
            dist_tensor[b, t] = torch.tensor(dist_list, dtype=torch.float32)

    return dist_tensor


def belady_target_from_dist(dist_tensor: torch.Tensor, belady_topk: int):
    """
    dist_tensor: (B, T, E), inf allowed.
    Output target: (B, T, E) normalized to [0,1].
    """
    target = dist_tensor.clone()
    target[torch.isinf(target)] = float(belady_topk)
    target = target.clamp(min=1.0, max=float(belady_topk))
    target = (target - 1.0) / (float(belady_topk) - 1.0)
    return target


def belady_cold_target_from_dist(dist_tensor: torch.Tensor, d_cold: int = COLD_REUSE_DISTANCE):
    """
    Cold target of the paper (Eq. 4): 0 for D < d_cold, 0.5 for d_cold <= D < 2 * d_cold, 1 otherwise
    (inf = never used again counts as far). dist_tensor: (B, T, E); output has the same shape.
    """
    target = torch.ones_like(dist_tensor)
    target[dist_tensor < 2 * d_cold] = 0.5
    target[dist_tensor < d_cold] = 0.0
    return target


def build_lru_lfu_scores(sequence, num_experts=64, window_size=0):
    B, T = len(sequence), len(sequence[0])
    if window_size == 0:
        window_size = T

    lru_scores = torch.full((B, T, num_experts), fill_value=float("inf"), dtype=torch.float32)
    lfu_scores = torch.zeros((B, T, num_experts), dtype=torch.float32)

    for b in range(B):
        last_used = [-1] * num_experts
        recent_usage = [deque(maxlen=window_size) for _ in range(num_experts)]

        for t in range(T):
            current_experts = set(sequence[b][t])

            for e in range(num_experts):
                recent_usage[e].append(1 if e in current_experts else 0)
                if e in current_experts:
                    last_used[e] = t

            for e in range(num_experts):
                lru_scores[b, t, e] = (t - last_used[e]) if last_used[e] != -1 else float("inf")
                lfu_scores[b, t, e] = sum(recent_usage[e])

    lru_scores = lru_scores + 1.0
    return lru_scores, lfu_scores


# ============================================================
# Models
# ============================================================
class MultiEvictionScorer(nn.Module):
    """
    ML_CECAR:
      input  : x (B*T, E, 2)
      output : (score_short, score_long) each (B*T, E)
    """
    def __init__(self, input_dim=2, hidden_dim=32, num_layers=3):
        super().__init__()

        def make_mlp():
            layers = [nn.Linear(input_dim, hidden_dim), nn.SiLU()]
            for _ in range(num_layers - 2):
                layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
            layers.append(nn.Linear(hidden_dim, 1))
            return nn.Sequential(*layers)

        self.ffn_short = make_mlp()
        self.ffn_long = make_mlp()

    def forward(self, x):
        BTE, E, F_dim = x.shape
        x_flat = x.view(BTE * E, F_dim)
        score_short = self.ffn_short(x_flat)
        score_long = self.ffn_long(x_flat)
        return torch.abs(score_short.view(BTE, E)), torch.abs(score_long.view(BTE, E))


class EvictionScorerMLCache(nn.Module):
    """
    ML_FlashMoE:
      input  : x (B*T, E, 2) or (B*T, 2E)
      output : scores (B*T, E)
    """
    def __init__(self, num_experts: int, hidden_dim=64, num_layers=3):
        super().__init__()
        input_dim = 2 * num_experts
        output_dim = num_experts

        layers = [nn.Linear(input_dim, hidden_dim), nn.SiLU()]
        for _ in range(num_layers - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        layers += [nn.Linear(hidden_dim, output_dim)]
        self.ffn = nn.Sequential(*layers)

    def forward(self, x):
        if x.dim() == 3:
            x = x.reshape(x.size(0), -1) 
        elif x.dim() == 2:
            pass
        else:
            raise ValueError(f"Unexpected x shape: {tuple(x.shape)}")
        return torch.abs(self.ffn(x))


# ============================================================
# Loss
# ============================================================
def distance_regression_loss(pred, target):
    mask = ~torch.isinf(target)
    return F.mse_loss(pred[mask], target[mask])


# ============================================================
# GPU cache eval (tensorized) — supports evaluating ML_CECAR, ML_FlashMoE, or both
# ============================================================
@torch.no_grad()
def evaluate_model_multiple_caches_gpu(
    X_eval,
    model_cecar,
    model_flash,
    routing_weights_eval,
    dist_tensor_eval,
    top_k=8,
    num_samples=None,
    seq_len=None,
    cache_sizes=CACHE_SIZES,
    device="cuda",
    dedup_per_token=True,
    c_cap=C_CAP_DEFAULT,
):
    """
    Always computes: LRU/LFU/LIFO/Belady.
    Optionally computes:
      - ML_CECAR if model_cecar is not None
      - ML_FlashMoE if model_flash is not None
    """
    assert device.startswith("cuda"), "GPU eval requires cuda device"

    total_len, E = routing_weights_eval.shape
    if num_samples is None or seq_len is None:
        B = 1
        T = total_len
    else:
        assert num_samples * seq_len == total_len, f"Expected total_len==B*T. Got {total_len} vs {num_samples}*{seq_len}"
        B = num_samples
        T = seq_len

    X_eval = X_eval.to(device, non_blocking=True)
    routing_weights_eval = routing_weights_eval.to(device, non_blocking=True)
    dist_tensor_eval = dist_tensor_eval.to(device, non_blocking=True)

    # ------------------------------------------------
    # Score inference (only for selected models)
    # ------------------------------------------------
    score1 = score2 = None
    if model_cecar is not None:
        model_cecar.eval()
        s1, s2 = model_cecar(X_eval)          
        score1 = s1.view(B, T, E)
        score2 = s2.view(B, T, E)

    score_flash = None
    if model_flash is not None:
        model_flash.eval()
        s = model_flash(X_eval)              
        score_flash = s.view(B, T, E)

    dist_bt = dist_tensor_eval.view(B, T, E)

    # ------------------------------------------------
    # Precompute requests
    # ------------------------------------------------
    topk_idx = torch.topk(routing_weights_eval, k=top_k, dim=1).indices.view(B, T, top_k)

    if dedup_per_token:
        topk_sorted, _ = topk_idx.sort(dim=2)
        uniq_mask = torch.ones((B, T, top_k), device=device, dtype=torch.bool)
        uniq_mask[:, :, 1:] = topk_sorted[:, :, 1:] != topk_sorted[:, :, :-1]
        topk_idx_eff = topk_sorted
        valid_mask = uniq_mask
    else:
        topk_idx_eff = topk_idx
        valid_mask = torch.ones((B, T, top_k), device=device, dtype=torch.bool)

    cache_sizes_t = torch.tensor(cache_sizes, device=device, dtype=torch.int32)
    C = cache_sizes_t.numel()

    if model_cecar is not None:
        cs_f = cache_sizes_t.to(torch.float32)
        # w = min(0.5, 0.5 * C / C_cap): weight of the long-term head (Eq. 6); the short-term head gets 1 - w
        c_cap_f = float(c_cap)
        w2 = torch.where(cs_f >= c_cap_f, torch.full_like(cs_f, 0.5), 0.5 * (cs_f / c_cap_f))
        w1 = torch.where(cs_f >= c_cap_f, torch.full_like(cs_f, 0.5), 1.0 - w2)

    # ------------------------------------------------
    # Cache states
    # ------------------------------------------------
    in_cache_cecar = torch.zeros((B, C, E), device=device, dtype=torch.bool)   
    in_cache_flash = torch.zeros((B, C, E), device=device, dtype=torch.bool)   
    in_cache_bd = torch.zeros((B, C, E), device=device, dtype=torch.bool)
    in_cache_lru = torch.zeros((B, C, E), device=device, dtype=torch.bool)
    in_cache_lfu = torch.zeros((B, C, E), device=device, dtype=torch.bool)
    in_cache_lifo = torch.zeros((B, C, E), device=device, dtype=torch.bool)

    count_cecar = torch.zeros((B, C), device=device, dtype=torch.int32)
    count_flash = torch.zeros((B, C), device=device, dtype=torch.int32)
    count_bd = torch.zeros((B, C), device=device, dtype=torch.int32)
    count_lru = torch.zeros((B, C), device=device, dtype=torch.int32)
    count_lfu = torch.zeros((B, C), device=device, dtype=torch.int32)
    count_lifo = torch.zeros((B, C), device=device, dtype=torch.int32)

    INF_INT = 1_000_000_000
    NEG_INT = -1

    # LRU metadata
    last_used = torch.full((B, C, E), INF_INT, device=device, dtype=torch.int32)

    # LFU metadata
    freq = torch.full((B, C, E), INF_INT, device=device, dtype=torch.int32)

    # LIFO metadata
    insert_time = torch.full((B, C, E), NEG_INT, device=device, dtype=torch.int32)

    # ------------------------------------------------
    # Hit counters
    # ------------------------------------------------
    cecar_hits = torch.zeros((C,), device=device, dtype=torch.int64)
    flash_hits = torch.zeros((C,), device=device, dtype=torch.int64)
    bd_hits = torch.zeros((C,), device=device, dtype=torch.int64)
    lru_hits = torch.zeros((C,), device=device, dtype=torch.int64)
    lfu_hits = torch.zeros((C,), device=device, dtype=torch.int64)
    lifo_hits = torch.zeros((C,), device=device, dtype=torch.int64)
    total_requests = torch.zeros((), device=device, dtype=torch.int64)

    # ------------------------------------------------
    # Small helpers
    # ------------------------------------------------
    def _masked_evict_and_insert(in_cache, need_mask, evict_idx_bc, new_e_bc):
        if need_mask.any():
            bc = torch.nonzero(need_mask, as_tuple=False)
            b_ids = bc[:, 0]
            c_ids = bc[:, 1]
            ev = evict_idx_bc[b_ids, c_ids].to(torch.long)
            ne = new_e_bc[b_ids, c_ids].to(torch.long)
            in_cache[b_ids, c_ids, ev] = False
            in_cache[b_ids, c_ids, ne] = True

    def _masked_insert_only(in_cache, ins_mask, new_e_bc):
        if ins_mask.any():
            bc = torch.nonzero(ins_mask, as_tuple=False)
            b_ids = bc[:, 0]
            c_ids = bc[:, 1]
            ne = new_e_bc[b_ids, c_ids].to(torch.long)
            in_cache[b_ids, c_ids, ne] = True

    # ------------------------------------------------
    # Main loop
    # ------------------------------------------------
    for t in range(T):
        d = dist_bt[:, t, :]  

        if model_cecar is not None:
            s1 = score1[:, t, :]
            s2 = score2[:, t, :]
            total_score_cecar = (s1[:, None, :] * w1[None, :, None]) + (s2[:, None, :] * w2[None, :, None])

        for k in range(top_k):
            e_req = topk_idx_eff[:, t, k]        
            v = valid_mask[:, t, k]              
            total_requests += v.sum().to(torch.int64)

            req_time = t * top_k + k
            v_bc = v[:, None].expand(B, C)

            # ------------------------
            # ML_CECAR cache
            # ------------------------
            if model_cecar is not None:
                in_cecar = in_cache_cecar.gather(2, e_req[:, None, None].expand(B, C, 1)).squeeze(2)
                cecar_hits += (in_cecar & v_bc).sum(dim=0).to(torch.int64)

                miss = (~in_cecar) & v_bc
                if miss.any():
                    not_full = (count_cecar < cache_sizes_t[None, :]) & miss
                    need_evict = (count_cecar >= cache_sizes_t[None, :]) & miss

                    _masked_insert_only(in_cache_cecar, not_full, e_req[:, None].expand(B, C))
                    count_cecar = count_cecar + not_full.to(torch.int32)

                    if need_evict.any():
                        masked_score = total_score_cecar.masked_fill(~in_cache_cecar, -1e30)
                        evict_idx = masked_score.argmax(dim=2) 
                        _masked_evict_and_insert(in_cache_cecar, need_evict, evict_idx, e_req[:, None].expand(B, C))

            # ------------------------
            # ML_FlashMoE cache
            # ------------------------
            if model_flash is not None:
                s_flash = score_flash[:, t, :] 
                s_flash_bcE = s_flash[:, None, :].expand(B, C, E)

                in_flash = in_cache_flash.gather(2, e_req[:, None, None].expand(B, C, 1)).squeeze(2)
                flash_hits += (in_flash & v_bc).sum(dim=0).to(torch.int64)

                miss = (~in_flash) & v_bc
                if miss.any():
                    not_full = (count_flash < cache_sizes_t[None, :]) & miss
                    need_evict = (count_flash >= cache_sizes_t[None, :]) & miss

                    _masked_insert_only(in_cache_flash, not_full, e_req[:, None].expand(B, C))
                    count_flash = count_flash + not_full.to(torch.int32)

                    if need_evict.any():
                        masked_score = s_flash_bcE.masked_fill(~in_cache_flash, -1e30)
                        evict_idx = masked_score.argmax(dim=2)  
                        _masked_evict_and_insert(in_cache_flash, need_evict, evict_idx, e_req[:, None].expand(B, C))

            # ------------------------
            # LRU
            # ------------------------
            in_lru = in_cache_lru.gather(2, e_req[:, None, None].expand(B, C, 1)).squeeze(2)
            lru_hits += (in_lru & v_bc).sum(dim=0).to(torch.int64)

            hit = in_lru & v_bc
            if hit.any():
                bc = torch.nonzero(hit, as_tuple=False)
                b_ids, c_ids = bc[:, 0], bc[:, 1]
                last_used[b_ids, c_ids, e_req[b_ids].to(torch.long)] = int(req_time)

            miss = (~in_lru) & v_bc
            if miss.any():
                not_full = (count_lru < cache_sizes_t[None, :]) & miss
                need_evict = (count_lru >= cache_sizes_t[None, :]) & miss

                _masked_insert_only(in_cache_lru, not_full, e_req[:, None].expand(B, C))
                if not_full.any():
                    bc = torch.nonzero(not_full, as_tuple=False)
                    b_ids, c_ids = bc[:, 0], bc[:, 1]
                    last_used[b_ids, c_ids, e_req[b_ids].to(torch.long)] = int(req_time)
                count_lru = count_lru + not_full.to(torch.int32)

                if need_evict.any():
                    lu_masked = last_used.clone()
                    lu_masked[~in_cache_lru] = INF_INT
                    evict_idx = lu_masked.argmin(dim=2)

                    bc = torch.nonzero(need_evict, as_tuple=False)
                    b_ids, c_ids = bc[:, 0], bc[:, 1]
                    ev = evict_idx[b_ids, c_ids].to(torch.long)
                    ne = e_req[b_ids].to(torch.long)

                    in_cache_lru[b_ids, c_ids, ev] = False
                    last_used[b_ids, c_ids, ev] = INF_INT
                    in_cache_lru[b_ids, c_ids, ne] = True
                    last_used[b_ids, c_ids, ne] = int(req_time)

            # ------------------------
            # LFU
            # ------------------------
            in_lfu = in_cache_lfu.gather(2, e_req[:, None, None].expand(B, C, 1)).squeeze(2)
            lfu_hits += (in_lfu & v_bc).sum(dim=0).to(torch.int64)

            hit = in_lfu & v_bc
            if hit.any():
                bc = torch.nonzero(hit, as_tuple=False)
                b_ids, c_ids = bc[:, 0], bc[:, 1]
                e_long = e_req[b_ids].to(torch.long)
                freq[b_ids, c_ids, e_long] += 1

            miss = (~in_lfu) & v_bc
            if miss.any():
                not_full = (count_lfu < cache_sizes_t[None, :]) & miss
                need_evict = (count_lfu >= cache_sizes_t[None, :]) & miss

                if not_full.any():
                    bc = torch.nonzero(not_full, as_tuple=False)
                    b_ids, c_ids = bc[:, 0], bc[:, 1]
                    ne = e_req[b_ids].to(torch.long)
                    in_cache_lfu[b_ids, c_ids, ne] = True
                    freq[b_ids, c_ids, ne] = 1
                    count_lfu = count_lfu + not_full.to(torch.int32)

                if need_evict.any():
                    freq_masked = freq.clone()
                    freq_masked[~in_cache_lfu] = INF_INT
                    evict_idx = freq_masked.argmin(dim=2)

                    bc = torch.nonzero(need_evict, as_tuple=False)
                    b_ids, c_ids = bc[:, 0], bc[:, 1]
                    ev = evict_idx[b_ids, c_ids].to(torch.long)
                    ne = e_req[b_ids].to(torch.long)

                    in_cache_lfu[b_ids, c_ids, ev] = False
                    freq[b_ids, c_ids, ev] = INF_INT
                    in_cache_lfu[b_ids, c_ids, ne] = True
                    freq[b_ids, c_ids, ne] = 1

            # ------------------------
            # LIFO
            # ------------------------
            in_lifo = in_cache_lifo.gather(2, e_req[:, None, None].expand(B, C, 1)).squeeze(2)
            lifo_hits += (in_lifo & v_bc).sum(dim=0).to(torch.int64)

            miss = (~in_lifo) & v_bc
            if miss.any():
                not_full = (count_lifo < cache_sizes_t[None, :]) & miss
                need_evict = (count_lifo >= cache_sizes_t[None, :]) & miss

                _masked_insert_only(in_cache_lifo, not_full, e_req[:, None].expand(B, C))
                if not_full.any():
                    bc = torch.nonzero(not_full, as_tuple=False)
                    b_ids, c_ids = bc[:, 0], bc[:, 1]
                    insert_time[b_ids, c_ids, e_req[b_ids].to(torch.long)] = int(req_time)
                count_lifo = count_lifo + not_full.to(torch.int32)

                if need_evict.any():
                    it_masked = insert_time.clone().to(torch.int64)
                    it_masked[~in_cache_lifo] = -10**18
                    evict_idx = it_masked.argmax(dim=2)

                    bc = torch.nonzero(need_evict, as_tuple=False)
                    b_ids, c_ids = bc[:, 0], bc[:, 1]
                    ev = evict_idx[b_ids, c_ids].to(torch.long)
                    ne = e_req[b_ids].to(torch.long)

                    in_cache_lifo[b_ids, c_ids, ev] = False
                    insert_time[b_ids, c_ids, ev] = NEG_INT
                    in_cache_lifo[b_ids, c_ids, ne] = True
                    insert_time[b_ids, c_ids, ne] = int(req_time)

            # ------------------------
            # Belady
            # ------------------------
            in_bd = in_cache_bd.gather(2, e_req[:, None, None].expand(B, C, 1)).squeeze(2)
            bd_hits += (in_bd & v_bc).sum(dim=0).to(torch.int64)

            miss = (~in_bd) & v_bc
            if miss.any():
                not_full = (count_bd < cache_sizes_t[None, :]) & miss
                need_evict = (count_bd >= cache_sizes_t[None, :]) & miss

                _masked_insert_only(in_cache_bd, not_full, e_req[:, None].expand(B, C))
                count_bd = count_bd + not_full.to(torch.int32)

                if need_evict.any():
                    dist_expand = d[:, None, :].expand(B, C, E)
                    masked_dist = dist_expand.masked_fill(~in_cache_bd, -1e30)
                    evict_idx = masked_dist.argmax(dim=2)
                    _masked_evict_and_insert(in_cache_bd, need_evict, evict_idx, e_req[:, None].expand(B, C))

    total_requests_f = total_requests.to(torch.float32).clamp_min(1.0)

    out = {}
    for i, cs in enumerate(cache_sizes):
        out[int(cs)] = {
            "LRU": float((lru_hits[i].float() / total_requests_f).item()),
            "LFU": float((lfu_hits[i].float() / total_requests_f).item()),
            "LIFO": float((lifo_hits[i].float() / total_requests_f).item()),
            "Belady": float((bd_hits[i].float() / total_requests_f).item()),
            ML_CECAR: (float((cecar_hits[i].float() / total_requests_f).item()) if model_cecar is not None else None),
            ML_FlashMoE: (float((flash_hits[i].float() / total_requests_f).item()) if model_flash is not None else None),
        }
    return out


# ============================================================
# Training
# ============================================================
def _fit(model, X_train, targets, loss_fn, epochs, batch_size, device, profile, tag):
    """AdamW + early stopping on the training loss; returns the model with the best weights (eval mode)."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    best_loss = float("inf")
    best_state = None
    patience, wait = EARLY_STOPPING_PATIENCE, 0

    with Timer(device=device, enabled=profile) as t_train:
        for epoch in range(epochs):
            model.train()
            perm = torch.randperm(X_train.size(0), device=device)
            Xb = X_train[perm]
            tb = [t[perm] for t in targets]

            n = Xb.size(0)
            step_loss = 0.0
            for i in range(0, n, batch_size):
                xb = Xb[i:i + batch_size]
                ts = [t[i:i + batch_size] for t in tb]

                loss = loss_fn(model(xb), *ts)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                step_loss += float(loss.item())

            step_loss /= max(1, (n + batch_size - 1) // batch_size)

            if step_loss < best_loss:
                best_loss = step_loss
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    model.eval()

    if profile:
        print(f"    [{tag}] train_total={fmt_sec(t_train.dt)} best_loss={best_loss:.6f}")

    return model


def train_ffn(
    train_ffn_model: str,
    X,
    y_short,
    y_long,
    hidden_dim=32,
    num_layers=3,
    epochs=30,
    batch_size=ML_CECAR_BATCH_SIZE,
    device="cuda",
    profile=False,
):
    """
    Train the scorer of one layer.
      X       : (N, E, 2)  recency / frequency features of every expert
      y_short : (N, E)     target with the short horizon
      y_long  : (N, E)     target with the long horizon
    train_ffn_model:
      - ML_CECAR     -> MultiEvictionScorer, trained on (y_short, y_long)
      - ML_FlashMoE  -> EvictionScorerMLCache (single head), trained on y_long
    """
    X = X.to(device)
    y_short = y_short.to(device)
    y_long = y_long.to(device)

    total_len, E, _ = X.shape

    # hold out the last 10 % (at most 20,000 samples) of the history; they are not used for model selection
    eval_len = min(total_len // 10, 20000)
    eval_len = max(eval_len, min(2048, total_len // 5))
    eval_len = min(eval_len, total_len - 1)

    X_train = X[:-eval_len]
    yS_train = y_short[:-eval_len]
    yL_train = y_long[:-eval_len]

    if train_ffn_model == ML_CECAR:
        model = MultiEvictionScorer(hidden_dim=hidden_dim, num_layers=num_layers).to(device)

        def loss_fn(out, ys, yl):
            return distance_regression_loss(out[0], ys) + distance_regression_loss(out[1], yl)

        return _fit(model, X_train, [yS_train, yL_train], loss_fn, epochs, batch_size, device, profile, ML_CECAR)

    if train_ffn_model == ML_FlashMoE:
        model = EvictionScorerMLCache(num_experts=E, hidden_dim=FLASHMOE_HIDDEN_DIM, num_layers=FLASHMOE_NUM_LAYERS).to(device)

        def loss_fn(out, yl):
            return distance_regression_loss(out, yl)

        return _fit(model, X_train, [yL_train], loss_fn, epochs, batch_size, device, profile, ML_FlashMoE)

    raise ValueError(f"Unknown train_ffn_model={train_ffn_model}")


def build_layer_inputs(layer_probs, top_k, num_experts, lfu_window_size):
    """
    layer_probs: (B, T, E) routing probabilities of one layer.
    Returns (sequence, dist, X): the top-k expert ids per token, the Belady reuse distances (B, T, E) and the
    features X (B*T, E, 2) = [recency score, frequency score].
    """
    sequence = get_topk_sequence(layer_probs, top_k)
    dist = build_belady_distance(sequence, num_experts=num_experts)

    lru, lfu = build_lru_lfu_scores(sequence, num_experts=num_experts, window_size=lfu_window_size)
    lru = 1.0 / lru + 1e-6
    lfu = lfu / (lfu.max(dim=2, keepdim=True).values + 1e-6)
    X = torch.stack([lru, lfu], dim=-1).view(-1, num_experts, 2).contiguous()
    return sequence, dist, X


def _load_scorer(kind, ckpt, num_experts, hidden_dim, num_layers, device, required):
    """Load a trained scorer; a missing file is an error when it is required."""
    if not os.path.exists(ckpt):
        if required:
            raise FileNotFoundError(f"missing {kind} checkpoint: {ckpt} (train it first with ./train, or pass the checkpoint directory)")
        return None
    if kind == ML_CECAR:
        model = MultiEvictionScorer(hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    else:
        model = EvictionScorerMLCache(num_experts=num_experts, hidden_dim=FLASHMOE_HIDDEN_DIM, num_layers=FLASHMOE_NUM_LAYERS).to(device)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    model.eval()
    return model


# ============================================================
# Pipeline
# ============================================================
def run_pipeline(
    model_name="OLMoE_1B_7B_0125_Instruct",
    model_size="base",
    top_k=None,
    epochs=200,
    save_dir=TRAINED_ROOT,
    eval_out_dir=EVAL_OUT_ROOT,
    lfu_window_size=0,
    profile=True,
    device="cuda",
    dedup_per_token=True,
    mode_eval=False,
    train_only=False,
    CECAR_ckpt_dir=None,
    FlashMoE_ckpt_dir=None,
    train_ffn_model=ML_CECAR,
    eval_model="both",
    c_cap=C_CAP_DEFAULT,
    seed=None,
):
    """
    mode_eval  : evaluate existing checkpoints only (no training)
    train_only : train, skip the hit-rate evaluation
    otherwise  : train layer by layer and evaluate
    """
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    cfg = MODEL_CONFIGS[model_name]
    belady_topk = int(cfg["belady_topk"])
    train_dataset = cfg["train_dataset"]
    ood_datasets = cfg["ood_datasets"]

    if top_k is None:
        top_k = int(cfg["default_top_k"])

    size_cfg = MODEL_SIZE_CONFIGS[model_size]
    hidden_dim = int(size_cfg["hidden_dim"])
    num_layers = int(size_cfg["num_layers"])

    # checkpoint locations: trained models go to <save_dir>/<model>/<policy>/; evaluation reads from there by default
    cecar_dir = CECAR_ckpt_dir or os.path.join(save_dir, model_name, ML_CECAR)
    flash_dir = FlashMoE_ckpt_dir or os.path.join(save_dir, model_name, ML_FlashMoE)
    if not mode_eval:
        os.makedirs(cecar_dir, exist_ok=True)
        os.makedirs(flash_dir, exist_ok=True)
    if not train_only:
        eval_out_dir = os.path.join(eval_out_dir, model_name, eval_model)
        os.makedirs(eval_out_dir, exist_ok=True)

    # --------------------------------------------
    # Load TRAIN routing (for per-layer training)
    # --------------------------------------------
    train_pt = os.path.join(ROUTING_DATA_DIR, model_name, f"{model_name}_{train_dataset}.pt")
    if not os.path.exists(train_pt):
        raise FileNotFoundError(f"Missing routing history: {train_pt} (record it first with ./collect --model_name {model_name} --datasets triviaqa)")

    with Timer(device=device, enabled=profile) as t_load_train:
        x_train = load_decode_routing_as_TBLE(train_pt, device=device)
        x_train = x_train.permute(2, 1, 0, 3).contiguous()                # (L, B, T, E)
    if profile:
        print(f"[time] load TRAIN PT {os.path.basename(train_pt)} -> CUDA: {fmt_sec(t_load_train.dt)}")

    L, B_tr, T_tr, E = x_train.shape

    ood_data_list, ood_names, ood_filenames = [], [], []
    if train_only:
        if profile:
            print("[mode] train_only: skip OOD loading")
    else:
        # --------------------------------------------
        # Load the routing histories used for the hit-rate evaluation
        # --------------------------------------------
        ood_paths = [os.path.join(ROUTING_DATA_DIR, model_name, f"{model_name}_{ds}.pt") for ds in ood_datasets]
        for p in ood_paths:
            if not os.path.exists(p):
                if profile:
                    print(f"[skip] missing OOD PT: {p}")
                continue
            with Timer(device=device, enabled=profile) as t_load_ood:
                od = load_decode_routing_as_TBLE(p, device=device)
                od = od.permute(2, 1, 0, 3).contiguous()                  # (L, B, T, E)
            if profile:
                print(f"[time] load OOD PT {os.path.basename(p)} -> CUDA: {fmt_sec(t_load_ood.dt)}")
            ood_data_list.append(od)
            ood_names.append(os.path.splitext(os.path.basename(p))[0])

        if len(ood_data_list) == 0:
            raise FileNotFoundError("No routing histories found for the evaluation.")

        # --------------------------------------------
        # Output text files (one per dataset)
        # --------------------------------------------
        ood_filenames = [name + "_Evaluation.txt" for name in ood_names]
        for txt in ood_filenames:
            path = os.path.join(eval_out_dir, txt)
            if os.path.exists(path):
                os.remove(path)
            with open(path, "w") as f:
                f.write(f"Layer-wise Cache Hit Rates ({txt.replace('_Evaluation.txt', '')})\n\n")

    layer_range = range(L)
    if model_name in ["DeepSeek_v2_Lite_Chat"]:
        layer_range = range(1, L)                                         # the first layer is dense

    for l in tqdm(layer_range, desc="Layers"):
        layer_total_t0 = time.perf_counter()

        cecar_ckpt = os.path.join(cecar_dir, f"{model_size}_layer{l}.pt")
        flash_ckpt = os.path.join(flash_dir, f"{model_size}_layer{l}.pt")

        model_cecar = None
        model_flash = None

        if mode_eval:
            # --------------------------------------------
            # Evaluate existing checkpoints
            # --------------------------------------------
            if eval_model in ["both", ML_CECAR]:
                model_cecar = _load_scorer(ML_CECAR, cecar_ckpt, E, hidden_dim, num_layers, device, required=True)
            if eval_model in ["both", ML_FlashMoE]:
                model_flash = _load_scorer(ML_FlashMoE, flash_ckpt, E, hidden_dim, num_layers, device, required=True)
        else:
            # --------------------------------------------
            # Train this layer from the routing history
            # --------------------------------------------
            with Timer(device=device, enabled=profile) as t_prep_train:
                layer_tr = F.softmax(x_train[l].float(), dim=-1)
                _, dist_tr, X_layer = build_layer_inputs(layer_tr, top_k, E, lfu_window_size)
                y_lin = belady_target_from_dist(dist_tr, belady_topk).view(-1, E).contiguous()          # hot target (Eq. 3)
                y_cold = belady_cold_target_from_dist(dist_tr).view(-1, E).contiguous()                # cold target (Eq. 4)

            if train_ffn_model == ML_CECAR:
                model_cecar = train_ffn(
                    train_ffn_model=ML_CECAR, X=X_layer, y_short=y_lin, y_long=y_cold,
                    hidden_dim=hidden_dim, num_layers=num_layers, epochs=epochs, batch_size=ML_CECAR_BATCH_SIZE,
                    device=device, profile=profile,
                )
                torch.save({k: v.detach().cpu() for k, v in model_cecar.state_dict().items()}, cecar_ckpt)
                if eval_model == "both":
                    model_flash = _load_scorer(ML_FlashMoE, flash_ckpt, E, hidden_dim, num_layers, device, required=False)

            elif train_ffn_model == ML_FlashMoE:
                model_flash = train_ffn(
                    train_ffn_model=ML_FlashMoE, X=X_layer, y_short=y_lin, y_long=y_lin,
                    hidden_dim=FLASHMOE_HIDDEN_DIM, num_layers=FLASHMOE_NUM_LAYERS, epochs=epochs, batch_size=256,
                    device=device, profile=profile,
                )
                torch.save({k: v.detach().cpu() for k, v in model_flash.state_dict().items()}, flash_ckpt)
                if eval_model == "both":
                    model_cecar = _load_scorer(ML_CECAR, cecar_ckpt, E, hidden_dim, num_layers, device, required=False)
            else:
                raise ValueError(f"train_ffn_model must be {ML_CECAR} or {ML_FlashMoE}. Got {train_ffn_model}")

        if eval_model == ML_CECAR:
            model_flash = None
        elif eval_model == ML_FlashMoE:
            model_cecar = None

        if train_only:
            if profile:
                print(f"[train-only] layer={l} done (skip eval)")
                print(f"[layer done] layer={l} total={fmt_sec(time.perf_counter() - layer_total_t0)}")
            continue

        # --------------------------------------------
        # Hit rates on every evaluation dataset for this layer
        # --------------------------------------------
        for od, name, out_txt in zip(ood_data_list, ood_names, ood_filenames):
            with Timer(device=device, enabled=profile) as t_prep_ood:
                layer_od = F.softmax(od[l].float(), dim=-1)
                B_od, T_od, _ = layer_od.shape
                _, dist_od, X_od = build_layer_inputs(layer_od, top_k, E, lfu_window_size)
                routing_flat = layer_od.view(-1, E).contiguous()
                dist_flat = dist_od.view(-1, E).contiguous()

            if profile:
                print(f"[time] prep OOD {name} layer{l}: {fmt_sec(t_prep_ood.dt)}")

            with Timer(device=device, enabled=profile) as t_eval:
                results = evaluate_model_multiple_caches_gpu(
                    X_eval=X_od,
                    model_cecar=model_cecar,
                    model_flash=model_flash,
                    routing_weights_eval=routing_flat,
                    dist_tensor_eval=dist_flat,
                    top_k=top_k,
                    num_samples=B_od,
                    seq_len=T_od,
                    device=device,
                    dedup_per_token=dedup_per_token,
                    c_cap=c_cap,
                )

            if profile:
                print(f"[time] eval OOD {name} layer{l}: {fmt_sec(t_eval.dt)}")

            line = f"Layer {l:02d} | \n"
            for cs in CACHE_SIZES:
                r = results[int(cs)]
                line += (f"C{cs:02d} "
                         f"LRU={r['LRU']:.4f} "
                         f"LFU={r['LFU']:.4f} "
                         f"LIFO={r['LIFO']:.4f} "
                         f"BD={r['Belady']:.4f} ")
                if r.get(ML_CECAR) is not None:
                    line += f"{ML_CECAR}={r[ML_CECAR]:.4f} "
                if r.get(ML_FlashMoE) is not None:
                    line += f"{ML_FlashMoE}={r[ML_FlashMoE]:.4f} "
                line += "| \n"

            with open(os.path.join(eval_out_dir, out_txt), "a") as f:
                f.write(line + "\n")

        if profile:
            print(f"[layer done] layer={l} total={fmt_sec(time.perf_counter() - layer_total_t0)}")

    if profile:
        print("[done] All layers processed.")
    return True


# ============================================================
# CLI
# ============================================================
def parse_args():
    p = argparse.ArgumentParser(description="Train / evaluate the learned cache policies (ML_CECAR, ML_FlashMoE).")
    p.add_argument("--model_name", type=str, default="OLMoE_1B_7B_0125_Instruct", choices=list(MODEL_CONFIGS.keys()))
    p.add_argument("--model_size", type=str, default="base", choices=list(MODEL_SIZE_CONFIGS.keys()))
    p.add_argument("--top_k", type=int, default=None, help="experts routed per token (default: the model's own value)")
    p.add_argument("--epochs", type=int, default=200, help="maximum number of epochs (early stopping usually ends sooner)")
    p.add_argument("--save_dir", type=str, default=TRAINED_ROOT, help="where trained scorers are written")
    p.add_argument("--eval_out_dir", type=str, default=EVAL_OUT_ROOT, help="where hit-rate tables are written")
    p.add_argument("--lfu_window_size", type=int, default=0, help="window of the frequency feature (0 = whole sequence)")
    p.add_argument("--profile", action="store_true", help="print timings")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--no_dedup", action="store_true", help="do not de-duplicate the experts requested by one token")
    p.add_argument("--c_cap", type=float, default=C_CAP_DEFAULT,
                   help="cache size at which both heads get the same weight (Eq. 6 of the paper)")
    p.add_argument("--seed", type=int, default=None, help="optional random seed (training is random if it is not given)")

    p.add_argument("--mode", type=str, default="train_eval", choices=["train_eval", "train_only", "eval_only"],
                   help="train_eval: train + evaluate, train_only: train only, eval_only: evaluate trained checkpoints")
    p.add_argument("--CECAR_ckpt_dir", type=str, default=None,
                   help="ML_CECAR checkpoints (default: <save_dir>/<model_name>/ML_CECAR)")
    p.add_argument("--FlashMoE_ckpt_dir", type=str, default=None,
                   help="ML_FlashMoE checkpoints (default: <save_dir>/<model_name>/ML_FlashMoE)")

    p.add_argument("--train_ffn_model", type=str, default=ML_CECAR, choices=[ML_CECAR, ML_FlashMoE])
    p.add_argument("--eval_model", type=str, default="both", choices=["both", ML_CECAR, ML_FlashMoE])

    return p.parse_args()


def main():
    args = parse_args()
    run_pipeline(
        model_name=args.model_name,
        model_size=args.model_size,
        top_k=args.top_k,
        epochs=args.epochs,
        save_dir=args.save_dir,
        eval_out_dir=args.eval_out_dir,
        lfu_window_size=args.lfu_window_size,
        profile=args.profile,
        device=args.device,
        dedup_per_token=(not args.no_dedup),
        mode_eval=(args.mode == "eval_only"),
        train_only=(args.mode == "train_only"),
        CECAR_ckpt_dir=args.CECAR_ckpt_dir,
        FlashMoE_ckpt_dir=args.FlashMoE_ckpt_dir,
        train_ffn_model=args.train_ffn_model,
        eval_model=args.eval_model,
        c_cap=args.c_cap,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
