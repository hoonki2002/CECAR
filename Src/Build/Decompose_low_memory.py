"""
Decompose a Qwen3/OLMoE MoE checkpoint into the same files as Decompose_moe_model_repo.py, without loading the
whole model: tensors are read one at a time from the safetensors shards, so it runs on a machine with less memory
than the model (Qwen3-30B-A3B is about 57 GB in BF16; this needs a few GB).

    python Decompose_low_memory.py --model_name Qwen3_30B_A3B

Writes ./models/<model_name>/{non_expert,experts}/ like the original script. DeepSeek-V2-Lite (remote code,
shared experts) still goes through Decompose_moe_model_repo.py.
"""
import argparse
import json
import os
import re
import shutil

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from Decompose_moe_model_repo import copy_repo_runtime_files, resolve_paths

EXPERT_KEY = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


def expert_module(model_name, config):
    if model_name == "Qwen3_30B_A3B":
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeMLP
        return Qwen3MoeMLP(config, intermediate_size=config.moe_intermediate_size)
    from transformers.models.olmoe.modeling_olmoe import OlmoeMLP
    return OlmoeMLP(config)


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--model_name", required=True, choices=["Qwen3_30B_A3B", "OLMoE_1B_7B_0125_Instruct"])
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()

    paths = resolve_paths(args.model_name)
    expert_dir, skeleton_dir = paths["save_expert_dir"], paths["save_non_expert_dir"]
    os.makedirs(expert_dir, exist_ok=True)
    os.makedirs(skeleton_dir, exist_ok=True)

    snap = snapshot_download(repo_id=paths["repo_id"], revision=args.revision)
    with open(os.path.join(snap, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]

    torch.set_default_dtype(torch.bfloat16)
    config = AutoConfig.from_pretrained(snap)

    # 1) Experts: one module per (layer, expert), its three weights read straight from the shards.
    experts, rest = {}, {}
    for key, shard in weight_map.items():
        m = EXPERT_KEY.match(key)
        if m:
            experts.setdefault((int(m[1]), int(m[2])), {})[m[3]] = shard
        else:
            rest.setdefault(shard, []).append(key)
    for i, ((layer, eid), parts) in enumerate(sorted(experts.items())):
        out = os.path.join(expert_dir, f"layer{layer}_expert{eid}.pt")
        if os.path.isfile(out):
            continue
        state = {}
        for proj, shard in parts.items():
            with safe_open(os.path.join(snap, shard), framework="pt") as f:
                state[f"{proj}.weight"] = f.get_tensor(f"model.layers.{layer}.mlp.experts.{eid}.{proj}.weight")
        module = expert_module(args.model_name, config)
        module.load_state_dict(state)
        torch.save(module, out)
        if i % 500 == 0:
            print(f"[experts] {i}/{len(experts)}", flush=True)

    # 2) Skeleton: the model with zero-size experts, loaded with every other tensor, saved without its experts.
    small = AutoConfig.from_pretrained(snap, use_cache=True)   # as the original script loads it
    if args.model_name == "Qwen3_30B_A3B":
        small.moe_intermediate_size = 0
    else:
        small.intermediate_size = 0
    model = AutoModelForCausalLM.from_config(small, torch_dtype=torch.bfloat16)
    state = {}
    for shard, keys in rest.items():
        with safe_open(os.path.join(snap, shard), framework="pt") as f:
            for key in keys:
                state[key] = f.get_tensor(key)
    if "lm_head.weight" not in state and getattr(small, "tie_word_embeddings", False):
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not EXPERT_KEY.match(k)]
    assert not missing and not unexpected, (missing, unexpected)
    for layer in model.model.layers:
        layer.mlp.experts = None
    model.save_pretrained(skeleton_dir)
    model.config.save_pretrained(skeleton_dir)
    AutoTokenizer.from_pretrained(snap).save_pretrained(skeleton_dir)
    copy_repo_runtime_files(snap, skeleton_dir)
    shutil.copy2(os.path.join(snap, "generation_config.json"), skeleton_dir)   # the model's, not from_config's default
    print(f"[DONE] {len(experts)} experts -> {expert_dir}; skeleton -> {skeleton_dir}")


if __name__ == "__main__":
    main()
