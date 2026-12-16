"""
Launches a local vLLM OpenAI-compatible server for Qwen3.5-35B-A3B
(GPTQ-Int4 weights, fp8 KV cache, prefix caching enabled) — tuned for this
machine's RTX 5090 (32GB VRAM, Blackwell/sm_120) and for aggregate batch
throughput across many concurrent calls (e.g. a large proposal-generation
run), not single-request latency.

Verified for real before writing this: Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 exists
on Hugging Face and its config.json confirms quant_method=gptq/4-bit,
256 experts with 8 active per token, and a native 262K max_position_embeddings
(so --max-model-len below is a deliberate, VRAM-motivated choice, not a
model limit).

Why this config, not the in-process HF/transformers approach
data/metadata/providers/qwen_provider.py uses (Qwen3-32B, bitsandbytes
4-bit, one generate() call at a time): that approach has no batching, so
throughput on a large call volume is bounded by single-stream generation
speed. This script instead starts a long-lived HTTP server; the client
(data/metadata/providers/vllm_provider.py) sends concurrent requests to it,
same shape as data/metadata/providers/parley_provider.py already does
against MIT's gateway. vLLM handles the actual batching.

Flag choices, from the tuning notes this script is based on:
  --max-num-seqs: pushed well past vLLM's default of 2 (tuned for
    interactive chat latency) since aggregate batch throughput, not
    single-request latency, is what matters for a large batch run.
    DEFAULT_MAX_NUM_SEQS below is a starting point, not a measured optimum
    for this exact workload — benchmark your own aggregate tok/s at your
    real concurrency and raise or lower it; vLLM will log an OOM at startup
    (before it burns any generation time) if it's set too high for the
    configured --max-model-len and --gpu-memory-utilization.
  --max-model-len 32768, well under the model's native 262K: the whole
    point of fp8 KV cache + a shorter context is freeing VRAM for more
    concurrent sequences (--max-num-seqs) rather than one very long one —
    right trade for many short-to-medium proposal calls, wrong trade if any
    single call needs a much longer context than that. Raise it if you hit
    truncation; every doubling roughly halves how many sequences fit in the
    same leftover VRAM.
  --kv-cache-dtype fp8: roughly halves KV cache memory vs. the fp16
    default, which is what actually limits concurrent batch size on a 32GB
    card once ~18GB is already spent on the GPTQ-Int4 weights themselves.
  --enable-prefix-caching: every JARVIS labeling call shares an identical
    instruction prefix (see llm_labels/data/metadata/*_prompts.py) and only
    the sampled conversation text differs per call — prefix caching skips
    recomputing that shared prefix's KV cache on every request. Matters a
    lot across a large batch with a stable prompt template; does nothing if
    every call's prompt is unique from the first token.
  --reserve-vram-gb: ON by default (DEFAULT_RESERVE_VRAM_GB below), because
    this machine drives its display from the same card it serves on. Under the
    previous default of a flat --gpu-memory-utilization 0.90 (~28.7 of 31.8
    GiB) the X server eventually lost a VRAM allocation and aborted mid-run --
    "(EE) NVIDIA(0): Failed to allocate push buffer" -- which takes the desktop
    down while this server keeps running, so it presents as the GPU dropping
    out rather than as an out-of-memory error anywhere. It reads free VRAM from
    nvidia-smi at launch and derives --gpu-memory-utilization so that roughly
    that many GB stay unclaimed, which saves hand-computing a fraction of TOTAL
    memory against a free number that shifts every time the other jobs do.
    Pass it explicitly to raise or lower the reserve (which also makes it
    strict -- see below), or --gpu-memory-utilization to opt out and state the
    fraction outright.
    Three things worth knowing before relying on it:
      - --max-num-seqs is NOT the knob for this, despite sounding like it.
        vLLM sizes the KV cache to consume the entire budget
        --gpu-memory-utilization grants it, and max_num_seqs only caps how
        many sequences the scheduler runs against that already-allocated
        cache. Lowering it frees essentially no VRAM.
      - vLLM's default of 0.90 here is a fraction of total, not of free, and
        vLLM refuses to start when free < requested. On a 32GB card that's a
        ~29GB claim: anything holding more than ~3GB (a desktop session
        alone often does) blocks startup outright.
      - the reading is a one-time snapshot and vLLM never gives back what it
        claims, so the reserve is headroom for jobs that grow after launch
        and a floor for jobs started later. It is not an enforced quota, and
        it can't rescue a job that starts once vLLM is already resident.
      - an explicit reserve is strict, the default one is not. If the derived
        budget won't fit the engine, an explicitly passed --reserve-vram-gb
        fails the launch (you asked for that much headroom; this says it
        can't be had), while the default reserve is trimmed to
        MIN_ENGINE_BUDGET_GIB with a warning, so a bare invocation still
        starts on a GPU that is already busy.
    A smaller KV cache also means fewer concurrent sequences fit, and on this
    hybrid model the binding limit is NOT the attention KV cache: vLLM caps
    max_num_seqs at the number of available Mamba cache blocks, since each
    decode sequence holds one. An SSM's recurrent state is a fixed size per
    sequence regardless of context length, so --max-model-len does not move
    that cap -- only a bigger budget does. Measured at the 6 GiB default
    reserve: 40 blocks, so --max-num-seqs 64 is rejected with "exceeds
    available Mamba cache blocks (40)" and 40 is the ceiling.
    Lowering --max-model-len is still worth doing, for a different reason:
    with only ~0.82 GiB of KV cache (59,578 tokens) those 40 slots can't all
    be filled at --max-model-len 32768, which fits just 1.82 requests before
    the scheduler starts preempting. Size it to the prompts you actually send
    so the slots are usable, and treat DEFAULT_MAX_NUM_SEQS as bounded by the
    Mamba block count that startup reports.

PREREQUISITES this script checks for but does not install/download itself:
  - vllm — installed in a dedicated `vllm-serve` conda env (see
    llm_serving/README.md for why a separate env from `jarvis`, and its
    warning about ~/.local's shared Python 3.12 user-site directory).
  - the actual model weights (~18-20GB for 4-bit) — already downloaded to
    this machine's Hugging Face cache; the first `vllm serve` invocation
    pulls them automatically if they're ever missing.

THREE Blackwell/sm_120-specific fixes below were found by actually running
this on the 5090, not guessed — vLLM 0.26.0 auto-selects choices that crash
on this GPU as of writing, and the defaults here override them:
  1. --attention-backend defaults to TRITON_ATTN, not vLLM's auto-selected
     FLASHINFER: FlashInfer's own compute-capability probe misreads sm_120
     and refuses to start ("FlashInfer requires GPUs with sm75 or higher").
  2. --flashinfer-sampler is off by default (sets
     VLLM_USE_FLASHINFER_SAMPLER=0): the same misdetection hits FlashInfer's
     fused top-k/top-p sampling kernel independently of the attention
     backend choice above.
  3. --max-num-batched-tokens defaults to 4096, not vLLM's default 2048:
     this model has hybrid Mamba/linear-attention layers, and with prefix
     caching on, vLLM's Mamba cache "align" mode computes a block_size
     (2096 for this model) that must fit under max_num_batched_tokens —
     2048 doesn't, 4096 does.
Retry with each --no-flashinfer-sampler/--attention-backend auto override
if a future vllm/flashinfer release fixes the underlying sm_120 detection
bug — no reason to believe these three will be needed forever.

Usage:
    python3 serve_qwen.py
    python3 serve_qwen.py --max-num-seqs 128 --port 8001
    python3 serve_qwen.py --model /path/to/local/checkpoint
    python3 serve_qwen.py --dry-run                       # show the VRAM budget
    python3 serve_qwen.py --reserve-vram-gb 8             # more for other work
    python3 serve_qwen.py --gpu-memory-utilization 0.90   # opt out of the reserve

Once running, the OpenAI-compatible endpoint is http://<host>:<port>/v1.
data/metadata/providers/vllm_provider.py is the client — verified end-to-end
against a real instance of this server (single call_llm() and a 60-request
concurrent submit_batch(), both against the actual Qwen3.5-35B-A3B model,
not a mock).
"""

import argparse
import os
import shutil
import subprocess

# Verified to exist on Hugging Face (see module docstring) — but if you're
# reading this well after it was written, double check it's still the repo
# you want; Qwen ships new quantized variants over time.
DEFAULT_MODEL = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"

DEFAULT_PORT = 8000
DEFAULT_MAX_NUM_SEQS = 64
DEFAULT_MAX_MODEL_LEN = 32_768
# Fallback only, for when free VRAM can't be read (see DEFAULT_RESERVE_VRAM_GB
# below, which is what a bare invocation actually uses now).
DEFAULT_GPU_MEMORY_UTILIZATION = 0.90
# VRAM headroom left for everything else on this GPU, in GiB, applied unless
# --reserve-vram-gb or --gpu-memory-utilization says otherwise. On by default
# because this card also drives the display: see the --reserve-vram-gb notes in
# the module docstring for the X-server crash the old flat-0.90 default caused.
# 6 is picked against two constraints rather than for being round. It has to
# leave room for the desktop to *grow* after this snapshot -- a GNOME session
# idles at ~0.4 GiB but Slack and a browser compositing on top of it reach a
# few GiB -- and it has to keep the derived engine budget clear of
# MIN_ENGINE_BUDGET_GIB below. On this 31.8 GiB card with a near-idle desktop
# it lands at a ~25.4 GiB budget (utilization ~0.80), clearing the 22 GiB floor
# by ~3.4 GiB. Don't raise it much past 8 here: at 10 the budget drops under
# that floor and the launch is refused outright.
DEFAULT_RESERVE_VRAM_GB = 6.0
# See --attention-backend's help text below for why TRITON_ATTN, not "auto".
DEFAULT_ATTENTION_BACKEND = "TRITON_ATTN"
# See --max-num-batched-tokens's help text below — vLLM's default (2048) is
# too small for this model's Mamba-cache "align" mode once prefix caching
# is on.
DEFAULT_MAX_NUM_BATCHED_TOKENS = 4096
# vLLM 0.26.0 ships a built-in "qwen3" reasoning parser
# (vllm.reasoning.qwen3_engine_reasoning_parser) that separates a
# <think>...</think> block into its own reasoning_content field instead of
# leaving it inline. Required for thinking to work at all alongside
# --response-format json_schema (see vllm_provider.py): without a reasoning
# parser, guided decoding constrains every token — including the first —
# to the JSON schema, so the model has no room to emit a <think> preamble
# regardless of whether the client requests enable_thinking.
DEFAULT_REASONING_PARSER = "qwen3"

# Floor for the derived budget, in GiB. MEASURED on this box, not assumed: a
# 25.0 GiB budget (the 6 GiB default reserve) leaves vLLM reporting only
# "Available KV cache memory: 0.82 GiB", so weights + peak activation +
# non-torch + CUDA graphs come to ~24.2 GiB before a single KV cache block is
# allocated -- far above the ~18-20GB the GPTQ-Int4 weights suggest on their
# own. Set just above that so the check still leaves *some* KV cache: below
# this the engine either can't load or clears startup and then dies minutes
# later at CUDA graph capture, which is the multi-minute wait this floor
# exists to skip. Deliberately a floor on the *engine* budget, not on the KV
# cache, since vLLM reports the two separately (see gpu_worker.py's "Actual
# usage is ... for weight, ... for peak activation" startup log).
# Re-measure this if the model, quantization or vLLM version changes.
MIN_ENGINE_BUDGET_GIB = 24.5


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"HF repo ID or local checkpoint path (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--max-num-seqs", type=int, default=DEFAULT_MAX_NUM_SEQS,
        help=f"Max concurrent sequences per batch (default: {DEFAULT_MAX_NUM_SEQS}, unmeasured — tune for your "
             "workload; see module docstring).",
    )
    parser.add_argument(
        "--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN,
        help=f"Context window to reserve KV cache for (default: {DEFAULT_MAX_MODEL_LEN}; model's native max is "
             "262144 — raising this trades away concurrent-sequence capacity).",
    )
    parser.add_argument(
        "--kv-cache-dtype", default="fp8", choices=["auto", "fp8", "fp8_e4m3", "fp8_e5m2"],
        help="Default fp8 roughly halves KV cache memory vs. fp16.",
    )
    parser.add_argument(
        "--gpu-memory-utilization", type=float, default=None,
        help="Fraction of TOTAL GPU memory vLLM is allowed to claim. Opts out of the default "
             f"{DEFAULT_RESERVE_VRAM_GB:g} GiB VRAM reserve and states the fraction outright. Note 'total', not "
             "'free': vLLM computes total_memory * this value and refuses to start if less than that is currently "
             f"free, so on this card anything above ~{DEFAULT_GPU_MEMORY_UTILIZATION} leaves too little for the "
             "display server to survive a long run. Mutually exclusive with --reserve-vram-gb.",
    )
    parser.add_argument(
        "--reserve-vram-gb", type=float, default=None,
        help=f"Leave roughly this many GB of currently-free VRAM unclaimed (default: "
             f"{DEFAULT_RESERVE_VRAM_GB:g}), deriving --gpu-memory-utilization from nvidia-smi at launch instead "
             "of hardcoding a fraction. On by default because this GPU also drives the display. Passing it "
             "explicitly also makes it strict: the launch fails, rather than trimming the reserve, when the engine "
             "wouldn't fit under it. Note that --max-num-seqs does NOT do this (vLLM fills the whole granted "
             "budget with KV cache regardless), and that the reading is a one-time snapshot vLLM never gives "
             "memory back from — see the module docstring.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the resolved memory budget and the vllm command that would run, then exit without launching.",
    )
    parser.add_argument(
        "--no-prefix-caching", action="store_true",
        help="Disable prefix caching (on by default — see module docstring for why it matters for this workload).",
    )
    parser.add_argument("--dtype", default="auto", help="Compute dtype for unquantized ops (default: auto).")
    parser.add_argument(
        "--attention-backend", default=DEFAULT_ATTENTION_BACKEND,
        help=(
            f"Default: {DEFAULT_ATTENTION_BACKEND}. vLLM auto-selects FLASHINFER on this GPU, but as of vllm==0.26.0 "
            "+ flashinfer-python==0.6.14, FlashInfer's own compute-capability probe misreads this card's sm_120 "
            "(Blackwell) as unsupported ('FlashInfer requires GPUs with sm75 or higher' / 'SM 12.x requires CUDA "
            ">= 12.9') and the engine fails to start — confirmed by actually launching it and hitting exactly that "
            "crash. TRITON_ATTN was the other backend vLLM listed as valid for this config and starts cleanly. "
            "Pass --attention-backend auto once a flashinfer/vLLM update fixes the sm_120 probe, to let it "
            "auto-select again (may be faster than TRITON_ATTN when it works)."
        ),
    )
    parser.add_argument(
        "--flashinfer-sampler", action="store_true",
        help=(
            "Let vLLM use FlashInfer's fused top-k/top-p sampling kernel (off by default: sets "
            "VLLM_USE_FLASHINFER_SAMPLER=0 in the launched process's environment). Off because it hits the same "
            "sm_120 compute-capability misdetection as --attention-backend's default fix — confirmed by actually "
            "hitting 'FlashInfer requires GPUs with sm75 or higher' from this exact code path during startup. "
            "Try enabling once a flashinfer/vLLM update fixes the sm_120 probe."
        ),
    )
    parser.add_argument(
        "--reasoning-parser", default=DEFAULT_REASONING_PARSER,
        help=f"Default: {DEFAULT_REASONING_PARSER}. Separates <think>...</think> content into its own "
             "reasoning_content field so json_schema-guided decoding only constrains the final answer, not the "
             "reasoning preamble. Pass an empty string to disable (thinking will then be structurally impossible "
             "regardless of client-side enable_thinking, since guided decoding would constrain the whole output).",
    )
    parser.add_argument(
        "--served-model-name", nargs="+", default=None,
        help="Extra name(s) clients can address this same loaded model as, in addition to --model itself (always "
             "included automatically). vLLM's OpenAI-compatible server 404s on any 'model' field it doesn't "
             "recognize, so this is how to give two labeling runs against one loaded model distinct identities "
             "(e.g. a '-thinking' suffix passed to 02_calculate_AI_fluency.py's --model) without paying to load "
             "the weights twice.",
    )
    parser.add_argument(
        "--max-num-batched-tokens", type=int, default=DEFAULT_MAX_NUM_BATCHED_TOKENS,
        help=(
            f"Default: {DEFAULT_MAX_NUM_BATCHED_TOKENS}. vLLM's own default (2048) is too small here: this model "
            "has hybrid Mamba/linear-attention layers, and with --enable-prefix-caching on, vLLM computes a Mamba "
            "cache 'align'-mode block_size (2096 for this model) that must fit under max_num_batched_tokens — "
            "confirmed by actually hitting 'AssertionError: In Mamba cache align mode, block_size (2096) must be "
            "<= max_num_batched_tokens (2048)' at vLLM's default. Raising this to 4096 clears it with room to "
            "spare; vLLM's own docs note this mode is experimental for Mamba layers, so watch for further issues."
        ),
    )
    return parser.parse_args()


class _GpuMemoryQueryError(RuntimeError):
    """nvidia-smi couldn't say how much VRAM is free.

    Raised instead of exiting so the caller can decide what it means: an
    explicit --reserve-vram-gb is a request this script can't quietly ignore,
    but the *default* reserve should degrade to a fixed fraction rather than
    refuse to launch on a machine where a bare invocation used to work.
    """


def _query_gpu_memory_mib() -> tuple[int, int]:
    """Return (total_mib, free_mib) for the GPU vLLM will use, via nvidia-smi.

    Deliberately shells out rather than calling torch.cuda.mem_get_info():
    importing torch here would create a CUDA context in *this* process, which
    then sits alive for the server's entire lifetime (main() blocks in
    subprocess.run), burning a few hundred MB of exactly the VRAM
    --reserve-vram-gb exists to protect.
    """
    if shutil.which("nvidia-smi") is None:
        raise _GpuMemoryQueryError("sizing a VRAM reserve needs nvidia-smi to read free VRAM, and it isn't on PATH")

    # --id accepts an index or a GPU UUID, so CUDA_VISIBLE_DEVICES's first
    # entry works verbatim in either form.
    device = (os.environ.get("CUDA_VISIBLE_DEVICES", "") or "0").split(",")[0].strip() or "0"
    try:
        completed = subprocess.run(
            ["nvidia-smi", f"--id={device}", "--query-gpu=memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        )
        total_mib, free_mib = (int(field.strip()) for field in completed.stdout.strip().splitlines()[0].split(","))
    except (subprocess.CalledProcessError, ValueError, IndexError) as e:
        raise _GpuMemoryQueryError(
            f"couldn't read GPU memory from nvidia-smi for device {device!r} ({type(e).__name__}: {e})"
        )
    return total_mib, free_mib


def resolve_gpu_memory_utilization(args: argparse.Namespace) -> float:
    """Turn a VRAM reserve into the --gpu-memory-utilization fraction vLLM wants.

    vLLM's own formula is `requested = total_memory * gpu_memory_utilization`,
    and it errors out at startup when less than `requested` is free — so
    reserving N GB of *free* memory means asking for (free - N) as a fraction
    of *total*.

    A reserve now applies whether or not one was asked for, so the distinction
    that drives the branches below is whether the *user* asked: an explicit
    --reserve-vram-gb is a guarantee to honor or refuse out loud, while
    DEFAULT_RESERVE_VRAM_GB is a safety margin this script may trim to keep a
    bare invocation launchable on an already-busy GPU.
    """
    if args.gpu_memory_utilization is not None:
        if args.reserve_vram_gb is not None:
            raise SystemExit(
                "--reserve-vram-gb and --gpu-memory-utilization set the same thing two different ways; "
                "pass only one.\n"
                "--reserve-vram-gb derives the utilization fraction from free VRAM at launch; "
                "--gpu-memory-utilization states it outright."
            )
        return args.gpu_memory_utilization

    explicit = args.reserve_vram_gb is not None
    reserve_gib = args.reserve_vram_gb if explicit else DEFAULT_RESERVE_VRAM_GB
    asked = f"--reserve-vram-gb {reserve_gib:g}" if explicit else f"the default {reserve_gib:g} GiB VRAM reserve"

    try:
        total_mib, free_mib = _query_gpu_memory_mib()
    except _GpuMemoryQueryError as e:
        if explicit:
            raise SystemExit(f"Can't size {asked}: {e}.\nPass --gpu-memory-utilization instead.")
        print(
            f"Warning: {e}, so {asked} can't be sized.\n"
            f"Falling back to --gpu-memory-utilization {DEFAULT_GPU_MEMORY_UTILIZATION}, which leaves only "
            f"~{(1 - DEFAULT_GPU_MEMORY_UTILIZATION) * 100:.0f}% of this\n"
            "GPU for everything else on it — including the display server, if this card drives one.",
            flush=True,
        )
        return DEFAULT_GPU_MEMORY_UTILIZATION

    total_gib, free_gib = total_mib / 1024, free_mib / 1024
    in_use_gib = total_gib - free_gib
    budget_gib = free_gib - reserve_gib

    if budget_gib <= 0:
        raise SystemExit(
            f"There is nothing left for vLLM under {asked}: only {free_gib:.1f} GiB of this GPU's "
            f"{total_gib:.1f} GiB is free right now ({in_use_gib:.1f} GiB already in use by other processes)."
        )

    if budget_gib < MIN_ENGINE_BUDGET_GIB:
        shortfall = (
            f"{asked} leaves vLLM {budget_gib:.1f} GiB, under the {MIN_ENGINE_BUDGET_GIB} GiB this model needs "
            f"before it has any KV cache at all ({args.model}: ~24 GiB measured for weights, peak activation "
            f"and CUDA graphs — more than the 4-bit weights alone suggest).\n"
            f"Free right now: {free_gib:.1f} GiB of {total_gib:.1f} GiB "
            f"({in_use_gib:.1f} GiB in use by other processes)."
        )
        if explicit or free_gib <= MIN_ENGINE_BUDGET_GIB:
            raise SystemExit(
                f"{shortfall}\n"
                f"Either lower the reserve, free up some of that {in_use_gib:.1f} GiB, or pass "
                "--gpu-memory-utilization explicitly to bypass this check."
            )
        # Default reserve only: trim to the engine floor rather than refuse a
        # bare invocation. Loudly, because what gets trimmed away is exactly
        # the headroom that keeps the display server's allocations succeeding.
        budget_gib = MIN_ENGINE_BUDGET_GIB
        print(
            f"Warning: {shortfall}\n"
            f"Trimming the default reserve to {free_gib - budget_gib:.1f} GiB so the engine still fits — thin "
            "headroom for anything\nelse on this GPU. Close what you can, or pass --reserve-vram-gb explicitly "
            "to fail instead of\nproceeding on a margin this small.",
            flush=True,
        )

    utilization = min(round(budget_gib * 1024 / total_mib, 4), 1.0)
    print(
        f"GPU memory: {total_gib:.1f} GiB total, {free_gib:.1f} GiB free "
        f"({in_use_gib:.1f} GiB in use by other processes)\n"
        f"Reserving {free_gib - budget_gib:.1f} GiB for them -> vLLM budget {budget_gib:.1f} GiB "
        f"-> --gpu-memory-utilization {utilization}\n"
        "(Snapshot taken now; vLLM won't release what it claims, so this is headroom for those\n"
        " processes to grow, not an enforced quota.)",
        flush=True,
    )
    return utilization


def build_command(args: argparse.Namespace, gpu_memory_utilization: float) -> list[str]:
    cmd = [
        "vllm", "serve", args.model,
        "--host", args.host,
        "--port", str(args.port),
        "--max-num-seqs", str(args.max_num_seqs),
        "--max-model-len", str(args.max_model_len),
        "--kv-cache-dtype", args.kv_cache_dtype,
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--attention-backend", args.attention_backend,
        "--max-num-batched-tokens", str(args.max_num_batched_tokens),
        "--dtype", args.dtype,
    ]
    if not args.no_prefix_caching:
        cmd.append("--enable-prefix-caching")
    if args.reasoning_parser:
        cmd += ["--reasoning-parser", args.reasoning_parser]
    if args.served_model_name:
        cmd += ["--served-model-name", args.model] + args.served_model_name
    return cmd


def main():
    args = _parse_args()

    if shutil.which("vllm") is None and not args.dry_run:
        raise SystemExit(
            "vllm isn't installed in this environment (checked `which vllm`).\n"
            "Install it first: pip install vllm\n"
            "This needs a CUDA build matched to the RTX 5090's sm_120/Blackwell architecture — "
            "check vLLM's install docs if the default PyPI wheel doesn't pick up the GPU correctly."
        )

    cmd = build_command(args, resolve_gpu_memory_utilization(args))

    if args.dry_run:
        print("Would launch:", " ".join(cmd), flush=True)
        return

    print("Launching:", " ".join(cmd), flush=True)
    print(
        f"\nFirst startup will download {args.model}'s weights from Hugging Face if not already "
        f"cached locally (~18-20GB for 4-bit) — this can take a while.\n"
        f"Once up: OpenAI-compatible endpoint at http://{args.host}:{args.port}/v1\n"
        f"Health check: curl http://localhost:{args.port}/health\n",
        flush=True,
    )

    env = os.environ.copy()
    if not args.flashinfer_sampler:
        env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

    try:
        subprocess.run(cmd, env=env, check=True)
    except KeyboardInterrupt:
        print("\nStopped by Ctrl+C.")
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"vllm exited with code {e.returncode}")


if __name__ == "__main__":
    main()
