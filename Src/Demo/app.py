#!/usr/bin/env python3
"""
CECAR chat: talk to Qwen3-30B-A3B running with expert offloading, and switch CECAR on / off at any point of the conversation.

    CECAR on : ML_CECAR cache policy + cache-aware routing (bonus and pruning)
    CECAR off: conventional offloading = exact top-k routing + LRU cache

Both modes use the same VRAM expert cache (24 experts per layer by default; the size can be changed in the page, up to what
the GPU holds and at most half of the 128 experts). The model is loaded once; switching the mode or the size only rebuilds
the expert cache.  For realistic speeds limit the host DRAM first (see lock_dram.py and the README), otherwise
the operating system serves the expert files from its page cache and the difference becomes small.

    python Src/Demo/app.py                 # then open http://127.0.0.1:7860
    python Src/Demo/app.py --dry-run       # user interface only, no model (simulated numbers)

Only the Python standard library is used for the web part.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(DEMO_DIR))
ENGINE_DIR = os.path.join(ROOT, "Src", "Inference", "Qwen3_30B_A3B")
MODEL_DIR = os.path.join(ROOT, "Src", "Build", "models", "Qwen3_30B_A3B")
FFN_DIR = os.path.join(ROOT, "Src", "Demo", "Pretrained_FFN", "Qwen3_30B_A3B")      # the shipped policy of the demo

DEFAULT_CACHE_SIZE = 24              # VRAM expert cache: experts per layer (the paper setting)
MIN_CACHE_SIZE = 8                   # Qwen3-30B-A3B activates 8 experts per token
MAX_CACHE_SIZE = 64                  # half of the 128 experts of a layer
VRAM_RESERVE_GB = 2.0                # kept free for activations and the KV cache when the largest cache size is computed
EXAMPLES = [                         # prompts of the single-question tab
    ("Test (1)", "The solution to $-4 < 2(x - 1) < 8$ is expressed in the form $a < x < b$. Find the value of $a + b$."),
    ("Test (2)", "Janet\u2019s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. "
                 "She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?\n"
                 "Please reason step by step, and put your final answer within \\boxed{}."),
]
MAX_CONTEXT_TOKENS = 8192            # the KV cache keeps the whole conversation up to this length; then the oldest turns are dropped
KV_BYTES_PER_TOKEN = 2 * 48 * 4 * 128 * 2   # Qwen3-30B-A3B: K and V, 48 layers, 4 KV heads, head size 128, bf16 (about 96 KB)
MAX_MESSAGES = 60


# ----------------------------------------------------------------------------------------------
# Host memory information
# ----------------------------------------------------------------------------------------------
def read_meminfo():
    info = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                key, value = line.split(":", 1)
                info[key] = int(value.split()[0]) * 1024          # bytes
    except OSError:
        pass
    return info


def dir_size_bytes(path):
    total = 0
    try:
        with os.scandir(path) as it:
            for entry in it:
                if entry.is_file():
                    total += entry.stat().st_size
    except OSError:
        pass
    return total


def gpu_info():
    """VRAM of the GPU the demo runs on (nvidia-smi; index 0 unless CUDA_VISIBLE_DEVICES says otherwise)."""
    try:
        index = (os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0").strip()
        out = subprocess.run(["nvidia-smi", "-i", index, "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().split(",")
        name, total, used = out[0].strip(), float(out[1]), float(out[2])
        mine = 0.0                                                # memory of this process
        apps = subprocess.run(["nvidia-smi", "-i", index, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        for line in apps:
            pid, mem = [x.strip() for x in line.split(",")]
            if pid == str(os.getpid()):
                mine = float(mem)
        return {"name": name, "total_gb": round(total / 1024, 1), "used_gb": round(used / 1024, 1), "demo_gb": round(mine / 1024, 1)}
    except Exception:
        return None


def max_cache_for_vram(free_gb, expert_mb, n_layers=48):
    """Largest cache (experts per layer) whose experts fit into the free VRAM, between the limits above."""
    fit = int((free_gb - VRAM_RESERVE_GB) * 1024 / (expert_mb * n_layers)) if expert_mb else DEFAULT_CACHE_SIZE
    return max(MIN_CACHE_SIZE, min(MAX_CACHE_SIZE, fit))


def hardware_info(expert_bytes, cache_size):
    """What the machine has and where the expert weights end up (all numbers are measured on this machine)."""
    gb = 1024 ** 3
    experts_dir = os.path.join(MODEL_DIR, "experts")
    try:
        n_files = sum(1 for n in os.listdir(experts_dir) if n.endswith(".pt"))
    except OSError:
        n_files = 0
    n_layers, n_per_layer = 48, 128                               # Qwen3-30B-A3B
    n_experts = n_files or n_layers * n_per_layer
    expert_gb = expert_bytes / gb / n_experts if expert_bytes else 9.0 / 1024
    cache_experts = min(cache_size * n_layers, n_experts)
    mi = read_meminfo()
    avail = mi.get("MemAvailable", 0) / gb
    try:
        du = shutil.disk_usage(experts_dir if os.path.isdir(experts_dir) else ROOT)
        ssd = {"total_gb": round(du.total / gb, 1), "free_gb": round(du.free / gb, 1)}
    except OSError:
        ssd = None
    # experts that are not in the VRAM cache live in files; the part of them that fits into the DRAM the OS may still
    # use as page cache is (in the best case) served from RAM, the rest comes from the SSD
    rest = n_experts - cache_experts
    in_dram = max(0, min(rest, int(avail / expert_gb))) if expert_gb else 0
    return {
        "gpu": gpu_info(),
        "dram": {"total_gb": round(mi.get("MemTotal", 0) / gb, 1), "available_gb": round(avail, 1), "locked_gb": round(mi.get("Mlocked", 0) / gb, 1)},
        "ssd": ssd,
        "expert_mb": round(expert_gb * 1024, 1),
        "n_layers": n_layers, "experts_per_layer": n_per_layer, "n_experts": n_experts,
        "experts_total_gb": round(expert_bytes / gb, 1),
        "cache_per_layer": cache_size, "cache_experts": cache_experts,
        "cache_gb": round(cache_experts * expert_gb, 1),
        "placement": {"vram": cache_experts, "dram": in_dram, "ssd": rest - in_dram},
    }


def dram_status(expert_bytes):
    gb = 1024 ** 3
    mi = read_meminfo()
    avail = mi.get("MemAvailable", 0) / gb
    locked = mi.get("Mlocked", 0) / gb
    experts = expert_bytes / gb
    limited = bool(experts) and avail < 0.25 * experts
    return {
        "mem_total_gb": round(mi.get("MemTotal", 0) / gb, 1),
        "mem_available_gb": round(avail, 1),
        "mlocked_gb": round(locked, 1),
        "expert_files_gb": round(experts, 1),
        "limited": limited,
        "message": (
            f"DRAM is limited: {avail:.1f} GB can be used by the OS cache, the expert files are {experts:.0f} GB, "
            "so expert loads really go to the SSD."
            if limited else
            f"DRAM is NOT limited: {avail:.1f} GB are free for the OS cache and the expert files are only {experts:.0f} GB, "
            "so most loads are served from RAM and CECAR on/off will look similar. Run lock_dram.py first."
        ),
    }


# ----------------------------------------------------------------------------------------------
# Backends
# ----------------------------------------------------------------------------------------------
class StopGeneration(Exception):
    pass


class QwenBackend:
    """The real model (needs ./build and ./train to be done)."""

    name = "Qwen3-30B-A3B"

    def __init__(self, cache_size):
        for path, what in ((os.path.join(MODEL_DIR, "non_expert"), "the decomposed model (run ./build --model_name Qwen3_30B_A3B)"),
                           (os.path.join(MODEL_DIR, "experts"), "the expert files (run ./build --model_name Qwen3_30B_A3B)"),
                           (os.path.join(FFN_DIR, "ML_CECAR"), "the shipped cache policy (Src/Demo/Pretrained_FFN, part of this repository)")):
            if not os.path.isdir(path):
                sys.exit(f"Missing {what}: {path}")

        work = os.path.join(DEMO_DIR, "work")
        os.makedirs(work, exist_ok=True)
        os.chdir(work)                                           # the engine writes Results/ into the working directory
        sys.path.insert(0, ENGINE_DIR)
        import infer_Qwen3_30B_A3B as infer                      # reuse the argument handling of ./inference
        self.infer = infer

        args = infer.build_argparser().parse_args([
            "--model", os.path.join(MODEL_DIR, "non_expert"),
            "--expert_path", os.path.join(MODEL_DIR, "experts"),
            "--cache-size", str(cache_size),
            "--cache-policy", "lru",
            "--bonus-strategy", "none",
            "--ffn-model-path", FFN_DIR,
        ])
        args = infer.normalize_args(args)
        print("Loading the model ...", flush=True)
        tick = time.time()
        self.engine = infer.FiddlerQwen3Moe(args)
        print(f"Model loaded in {time.time() - tick:.0f} s", flush=True)
        self.tokenizer = infer.AutoTokenizer.from_pretrained(args.model)
        self.cecar = None
        self.session = None            # the conversation whose KV cache the engine holds (None = nothing valid)
        expert0 = os.path.join(MODEL_DIR, "experts", "layer0_expert0.pt")
        self.expert_mb = os.path.getsize(expert0) / 1024 ** 2 if os.path.exists(expert0) else 9.4
        import torch
        free_gb = torch.cuda.mem_get_info()[0] / 1024 ** 3 if torch.cuda.is_available() else 0.0   # the cache is still empty
        total_gb = torch.cuda.mem_get_info()[1] / 1024 ** 3 if torch.cuda.is_available() else 0.0
        self.vram_total_gb, self.vram_base_gb = total_gb, max(0.0, total_gb - free_gb)    # base: model without experts (+ other programs)
        self.max_cache = max_cache_for_vram(free_gb, self.expert_mb)
        if self.engine.cache_size > self.max_cache:
            print(f"A cache of {self.engine.cache_size} experts per layer does not fit into the free VRAM ({free_gb:.1f} GB); using {self.max_cache}.", flush=True)
            self.engine.cache_size = self.max_cache

    @property
    def cache_size(self):
        """Experts per layer that the engine uses right now (a change asked for during a reply shows up here once it is applied)."""
        return self.engine.cache_size

    def set_mode(self, cecar_on, cache_size=None):
        """Switch CECAR on/off: the expert cache is rebuilt (empty), optionally with a new size."""
        self.engine.set_cecar(cecar_on, self.cache_size if cache_size is None else cache_size)
        self.cecar = cecar_on

    def resize_now(self, cache_size):
        """No reply is running: change the cache size at once, the cached experts stay."""
        self.engine.resize_cache(cache_size)

    def request_resize(self, cache_size):
        """A reply is running: the engine applies the new size between two tokens."""
        self.engine.request_cache_size(cache_size)

    def build_prompt(self, messages):
        """Chat template of the whole conversation; the oldest turns are dropped when it gets too long."""
        msgs = list(messages)
        dropped = 0
        while True:
            text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            n_tokens = len(self.tokenizer(text, add_special_tokens=False).input_ids)
            if n_tokens <= MAX_CONTEXT_TOKENS // 2 or len(msgs) <= 1:
                return text, n_tokens, dropped
            cut = 2 if len(msgs) > 2 else 1                     # one user/assistant pair
            msgs = msgs[cut:]
            dropped += cut

    def continuation_ids(self, user_text):
        """Tokens that follow the previous reply: close it, then the new user turn and the start of the answer."""
        text = f"<|im_end|>\n<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return self.tokenizer(text, add_special_tokens=False).input_ids

    def generate(self, messages, max_new_tokens, on_text, greedy=False):
        """
        greedy: decode with argmax (used by the single-question comparison); otherwise the sampling of ./inference is used.
        The KV cache of the conversation is kept between replies: when the conversation is the one the engine already
        holds, only the new user turn is processed; otherwise the (trimmed) conversation is read from the start.
        """
        history = messages[:-1]
        cont = self.continuation_ids(messages[-1]["content"])
        reuse = (self.session is not None and self.session == history and
                 self.engine.past_key_values_length + len(cont) + max_new_tokens <= MAX_CONTEXT_TOKENS)
        dropped = 0
        if reuse:
            new_ids = cont
        else:
            text, _, dropped = self.build_prompt(messages)
            new_ids = self.tokenizer(text, add_special_tokens=False).input_ids
            self.engine.reset_chat()
        self.session = None                                     # valid again only after a complete reply

        cfg = self.engine.sampling_config
        sampled = cfg.do_sample
        cfg.do_sample = sampled and not greedy
        try:
            res = self.engine.chat_generate(new_ids, output_token=max_new_tokens,
                                            on_token=lambda piece, is_prompt: on_text(piece))
        finally:
            cfg.do_sample = sampled
        self.session = list(messages) + [{"role": "assistant", "content": res["text"]}]
        return {
            "prompt_tokens": res["new_prompt_tokens"],          # tokens processed for this reply
            "context_tokens": res["context_tokens"],            # tokens in the KV cache after the reply
            "kv_reused": bool(reuse),
            "dropped_messages": dropped,
            "prefill_s": res["prefill_s"],
            "decode_s": res["decode_s"],
            "tokens": len(res["generated_ids"]),
            "tokens_per_s": res["tokens_per_s"],
            "hit_rate": res["hit_rate"],
            "experts_fetched": res["experts_fetched"],
            "cache_size_start": res["cache_size_start"],
            "cache_size_end": res["cache_size_end"],
            "ssd_mb": res["experts_fetched"] * self.expert_mb,
        }


class FakeBackend:
    """No model: lets you try the page. All numbers are simulated."""

    name = "dry run (no model)"

    def __init__(self, cache_size):
        self.cecar = None
        self.cache_size = cache_size
        self.max_cache = MAX_CACHE_SIZE
        self.expert_mb = 9.4
        self.vram_total_gb, self.vram_base_gb = 40.0, 3.0                    # made-up GPU for the page
        self.words = ("This is a simulated answer. No model is loaded in dry-run mode, so the text, the speed and the "
                      "cache numbers you see here are made up and only show how the page works. ").split()

    def set_mode(self, cecar_on, cache_size=None):
        time.sleep(0.5)
        self.cecar = cecar_on
        self.cache_size = self.cache_size if cache_size is None else cache_size

    def resize_now(self, cache_size):
        self.cache_size = cache_size

    def request_resize(self, cache_size):
        self.cache_size = cache_size                           # read again at every token of the simulated reply

    def generate(self, messages, max_new_tokens, on_text, greedy=False):
        n = min(max_new_tokens, 60)
        start_size, hits, speeds = self.cache_size, [], []
        start = time.time()
        for i in range(n):
            frac = min(1.0, self.cache_size / DEFAULT_CACHE_SIZE)          # a smaller cache hits less, a larger one a bit more
            tps, hit = (12.0, 0.96) if self.cecar else (3.0, 0.68)
            hits.append(min(0.995, hit * (0.85 + 0.15 * frac) + (0.02 if self.cache_size > DEFAULT_CACHE_SIZE else 0.0)))
            speeds.append(tps)
            time.sleep(1.0 / tps)
            on_text(self.words[i % len(self.words)] + " ")
        decode = time.time() - start
        hit = sum(hits) / len(hits)
        fetched = int(n * 48 * 8 * (1 - hit))
        self.turns = getattr(self, "turns", 0) + 1
        return {"prompt_tokens": 25, "context_tokens": 25 * self.turns + 40 * (self.turns - 1), "kv_reused": self.turns > 1,
                "dropped_messages": 0,
                "prefill_s": 1.5, "decode_s": decode, "tokens": n, "tokens_per_s": n / decode, "hit_rate": hit,
                "experts_fetched": fetched, "ssd_mb": fetched * 9.4,
                "cache_size_start": start_size, "cache_size_end": self.cache_size}


# ----------------------------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------------------------
class State:
    backend = None
    lock = threading.Lock()
    expert_bytes = 0
    presets = []
    dry_run = False


def load_presets():
    return [{"name": name, "prompt": prompt} for name, prompt in EXAMPLES]


class Handler(BaseHTTPRequestHandler):
    server_version = "CECARDemo/1.0"

    def log_message(self, fmt, *args):                          # keep the terminal quiet
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(DEMO_DIR, "index.html"), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/info":
            self._json({
                "model": State.backend.name,
                "dry_run": State.dry_run,
                "cache_size": State.backend.cache_size,
                "expert_mb": round(State.backend.expert_mb, 1),
                "vram_total_gb": round(State.backend.vram_total_gb, 1), "vram_base_gb": round(State.backend.vram_base_gb, 1),
                "vram_reserve_gb": VRAM_RESERVE_GB,
                "cache_min": MIN_CACHE_SIZE, "cache_max": State.backend.max_cache, "cache_default": min(DEFAULT_CACHE_SIZE, State.backend.max_cache),
                "cecar": State.backend.cecar,
                "presets": State.presets,
                "dram": dram_status(State.expert_bytes),
                "max_context_tokens": MAX_CONTEXT_TOKENS,
                "kv_gb": round(MAX_CONTEXT_TOKENS * KV_BYTES_PER_TOKEN / 1024 ** 3, 2),
            })
        elif self.path == "/api/hardware":
            info = hardware_info(State.expert_bytes, State.backend.cache_size)
            info["vram_base_gb"] = round(State.backend.vram_base_gb, 1)      # model without experts, measured after loading
            info["vram_reserve_gb"] = VRAM_RESERVE_GB
            self._json(info)
        else:
            self.send_error(404)

    def _set_cache_size(self):
        """Slider moved: applied at once when idle, between two tokens when a reply is being generated."""
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            size = max(MIN_CACHE_SIZE, min(int(req["cache_size"]), State.backend.max_cache))
        except (ValueError, KeyError, TypeError):
            self._json({"error": "send {\"cache_size\": <experts per layer>}"}, 400)
            return
        if State.backend.cecar is None:                          # nothing is running yet: the first reply builds the cache with this size
            State.backend.engine.cache_size = size if hasattr(State.backend, "engine") else None
            if not hasattr(State.backend, "engine"):
                State.backend.cache_size = size
            self._json({"cache_size": size, "applied": True})
            return
        if State.lock.acquire(blocking=False):
            try:
                State.backend.resize_now(size)
            finally:
                State.lock.release()
            self._json({"cache_size": size, "applied": True})
        else:
            State.backend.request_resize(size)
            self._json({"cache_size": size, "applied": False})

    def do_POST(self):
        if self.path == "/api/cache-size":
            self._set_cache_size()
            return
        if self.path != "/api/generate":
            self.send_error(404)
            return
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        messages = req.get("messages")
        if messages is None and str(req.get("prompt", "")).strip():          # single question (older clients)
            messages = [{"role": "user", "content": str(req["prompt"]).strip()}]
        cecar_on = bool(req.get("cecar", True))
        greedy = bool(req.get("greedy", False))
        try:
            cache_size = int(req.get("cache_size", State.backend.cache_size))
        except (TypeError, ValueError):
            cache_size = State.backend.cache_size
        cache_size = max(MIN_CACHE_SIZE, min(cache_size, State.backend.max_cache))
        max_new = max(8, min(int(req.get("max_new_tokens", 256)), 2048))
        ok = (isinstance(messages, list) and 0 < len(messages) <= MAX_MESSAGES and
              all(isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
                  and 0 < len(m["content"]) <= 20000 for m in messages) and messages[-1]["role"] == "user")
        if not ok:
            self._json({"error": "send a conversation that ends with a user message"}, 400)
            return
        if not State.lock.acquire(blocking=False):
            self._json({"error": "a generation is already running"}, 409)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(obj):
            try:
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                raise StopGeneration()

        try:
            if State.backend.cecar != cecar_on:
                send({"type": "status", "text": f"Switching to CECAR {'ON' if cecar_on else 'OFF'}, cache {cache_size} experts per layer (rebuilding the expert cache) ..."})
                State.backend.set_mode(cecar_on, cache_size)
            elif State.backend.cache_size != cache_size:
                State.backend.resize_now(cache_size)                 # in place: the cached experts stay
            send({"type": "status", "text": "Generating ..."})
            stats = State.backend.generate(messages, max_new, lambda piece: send({"type": "token", "text": piece}), greedy)
            stats["cecar"] = cecar_on
            stats["cache_size"] = stats.get("cache_size_end", cache_size)
            send({"type": "done", "stats": stats})
        except StopGeneration:
            pass                                                # the page was closed or Stop was pressed
        except Exception as exc:                                # report instead of silently dying
            try:
                send({"type": "error", "text": f"{type(exc).__name__}: {exc}"})
            except StopGeneration:
                pass
        finally:
            State.lock.release()


def main():
    ap = argparse.ArgumentParser(description="CECAR on/off demo (Qwen3-30B-A3B with expert offloading).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--dry-run", action="store_true", help="user interface only: no model is loaded, numbers are simulated")
    ap.add_argument("--cache-size", type=int, default=DEFAULT_CACHE_SIZE,
                    help="initial VRAM expert cache, experts per layer (default %(default)s); it can be changed in the page up to what the GPU holds")
    ap.add_argument("--max-context-tokens", type=int, default=MAX_CONTEXT_TOKENS,
                    help="the KV cache keeps the conversation up to this many tokens; beyond it the oldest turns are dropped (default %(default)s)")
    args = ap.parse_args()
    globals()["MAX_CONTEXT_TOKENS"] = args.max_context_tokens

    State.dry_run = args.dry_run
    State.presets = load_presets()
    State.expert_bytes = dir_size_bytes(os.path.join(MODEL_DIR, "experts"))
    if args.dry_run:
        State.expert_bytes = State.expert_bytes or 57 * 1024 ** 3
    State.backend = FakeBackend(args.cache_size) if args.dry_run else QwenBackend(args.cache_size)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"\nCECAR chat is running: http://{args.host}:{args.port}   (Ctrl-C to stop)")
    print(dram_status(State.expert_bytes)["message"])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
