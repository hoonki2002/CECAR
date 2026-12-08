# CECAR on a Mac (Apple silicon)

`./inference` also runs on Apple silicon, on the GPU (PyTorch's MPS backend) or on the CPU. Everything else is as in [README.md](README.md); this page lists only what differs on a Mac.

## Videos

A series that runs this port on an M5 Mac with 24 GB, filmed from this branch (more episodes to come):

- English: [CECAR on Apple Silicon](https://www.youtube.com/playlist?list=PLPtFFpkR9vzA)
  - Ep. 1, Why MoE models need an expert cache: https://youtu.be/TeGLwTm4UUg
  - Shorts: https://youtu.be/9OPH1P67c08, https://youtu.be/ZtCh9fcAj50, https://youtu.be/KwvdxfYsFyE
- Hindi (Hinglish): [Apple Silicon पर CECAR](https://www.youtube.com/playlist?list=PLLzNSRD5YjHg)
  - Ep. 1, बड़े model को expert cache की ज़रूरत क्यों: https://youtu.be/O3itgvQc3PQ
  - Shorts: https://youtu.be/4h2m8OhtcBY, https://youtu.be/BbN6MoJrWW0

## Setup

Install the default PyTorch wheel (no CUDA index URL), then the requirements:

```bash
git clone https://github.com/hoonki2002/CECAR && cd CECAR
pip install torch
pip install -r requirements.txt
```

`./build` loads the whole model into memory (about 57 GB for Qwen3-30B-A3B). On a machine with less, split it one tensor at a time instead (a few GB, the same files):

```bash
cd Src/Build && python Decompose_low_memory.py --model_name Qwen3_30B_A3B    # or OLMoE_1B_7B_0125_Instruct
```

DeepSeek-V2-Lite still goes through `./build`.

## Device

The device is CUDA if present, then MPS, then the CPU; set `CECAR_DEVICE` (`cuda`, `mps` or `cpu`) to choose:

```bash
CECAR_DEVICE=cpu ./inference \
  --model OLMoE_1B_7B_0125_Instruct \
  --test-task humaneval \
  --task-num 0 \
  --cache-policy lru \
  --mode none \
  --bonus-strategy cecar \
  --temperature 0
```

## Results on an M5 with 24 GB

OLMoE-1B-7B, `humaneval` problem 0, 128 tokens, `--temperature 0`:

| Device | `--bonus-strategy` (`--cache-policy lru`) | Hit rate | Decode (tokens/s) |
|---|---|---|---|
| MPS | `none` | 81.1% | 10.3 |
| MPS | `cecar` | 97.8% | 11.8 |
| CPU | `none` | 81.2% | 15.4 |
| CPU | `cecar` | 97.7% | 23.0 |

## Notes

- A Mac has unified memory: there is no separate VRAM cache, `lock_dram.py` does not apply, and expert files that fit in memory are served from the OS file cache, so the speeds are not comparable to the paper's.
- Batch-1 decoding is faster on the CPU than on MPS here: each layer makes several small calls that wait for the GPU.
- BF16 rounds differently on MPS and on the CPU, so greedy outputs can differ by a token.
- `./evaluation`, `./train` and the demo still expect CUDA.
