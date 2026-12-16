"""
Launches a local vLLM OpenAI-compatible server for Gemma 4 26B-A4B (AWQ
4-bit weights, fp8 KV cache, prefix caching enabled) — tuned for this
machine's RTX 5090 (32GB VRAM, Blackwell/sm_120) and for aggregate batch
throughput across many concurrent calls, same intent as serve_qwen.py.
Structural sibling of that script; read its docstring too if you haven't —
several of the choices below are carried over from it by analogy rather than
independently re-verified for this model, and that distinction is called out
explicitly everywhere it applies.

Verified for real before writing this (via HF model card + vLLM docs, not
guessed): google/gemma-4-26B-A4B-it exists, is a Mixture-of-Experts model
with 25.2B total / 3.8B active parameters (8 active experts of 128, plus 1
always-on shared expert), a native 256K max_position_embeddings, and hybrid
attention that interleaves local sliding-window layers (1024-token window)
with full global-attention layers — NOT Qwen3.5's Mamba/linear-attention
hybrid, so that model's --max-num-batched-tokens Mamba-cache-alignment fix
does not apply here (see DEFAULT_MAX_NUM_BATCHED_TOKENS below). vLLM ships a
built-in "gemma4" reasoning parser (vllm.reasoning.gemma4_reasoning_parser)
for this model's <|channel>thought ... <channel|> reasoning format, parallel
to serve_qwen.py's "qwen3" parser. cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit is a
real, published AWQ 4-bit quantization of the -it checkpoint, 17.19GB on
disk — comparable footprint to serve_qwen.py's GPTQ-Int4 Qwen weights, and
the reason AWQ was picked over the also-real google-published QAT/GGUF
quantizations: vLLM's continuous-batching throughput path is more mainline
for AWQ/GPTQ than GGUF, which matters for this script's aggregate-throughput
intent the same way it did for serve_qwen.py's GPTQ choice.

Thinking is enabled the same way as Qwen3.5 from the CLIENT side — via
chat_template_kwargs: {"enable_thinking": true} in the request body (Gemma4
translates that into injecting a <|think|> system turn) — so
data/metadata/providers/vllm_provider.py's existing _EXTRA_BODY should work
against this server unmodified; nothing server-side needs to change for
that part.

VERIFIED END-TO-END against a real running instance of this exact script
(vllm==0.26.0), not just --dry-run — the server was actually launched on
this machine and exercised with real requests before this docstring was
finalized:
  - Clean startup with every default flag below, weights loading at 16.66
    GiB (matches the ~17GB expected), KV cache sized to 288,398 tokens
    (8.8x concurrency headroom at --max-model-len 32768), multimodal warmup
    completing without error, /health returning 200.
  - A plain single-turn chat completion, returning correct content.
  - enable_thinking=true with enough max_tokens: reasoning and content both
    came back correctly separated and populated (confirmed the gemma4
    parser genuinely splits <|channel>thought...<channel|> into the
    `reasoning` field, not left inline). At a tight max_tokens (300) the
    reasoning trace alone consumed the whole budget and content came back
    null — the exact same "thinking eats the completion budget before an
    answer" failure mode 02_calculate_AI_fluency.py's Qwen runs hit
    (01_partition_conversations.py's MAX_MESSAGE_CHARS fix and this
    project's VLLM_MAX_PROMPT_TOKENS-lowering retries are the established
    playbook for it) — budget for it the same way, not a Gemma-specific bug.
  - response_format={"type":"json_schema",...} with enable_thinking=false:
    returned valid schema-conforming JSON, finish_reason="stop".
  - 10 concurrent chat completions via a thread pool: all resolved together
    in 2.66s (not serialized), confirming genuine continuous batching under
    this config, not just single-stream generation.
  - --attention-backend TRITON_ATTN ran clean, no FlashInfer/sm_120 crash —
    but --attention-backend auto was NOT separately tried, so whether it
    would also have crashed (like it did for Qwen3.5 on this same card) or
    would have worked fine is still genuinely unknown; TRITON_ATTN is
    confirmed-working, not confirmed-necessary.

TWO OPEN vLLM ISSUES found during research that motivated the two tests
above — checked directly against this server and NEITHER reproduced here
(vllm==0.26.0, this exact config):
  1. github.com/vllm-project/vllm/issues/38855 — reasoning_content
     allegedly failing to separate from content under default
     skip_special_tokens=True. Did not reproduce: reasoning came back
     correctly split without needing the documented "skip_special_tokens":
     false client-side workaround. Re-check if a future vLLM upgrade
     regresses this.
  2. github.com/vllm-project/vllm/issues/39130 — `--reasoning-parser gemma4`
     allegedly disabling structured/guided output when enable_thinking is
     false. Did not reproduce: the json_schema test above returned valid
     guided output correctly. Same re-check caveat on upgrade.
Neither being reproduced now doesn't mean either is actually fixed upstream
in general — could be this specific request shape, model, or vLLM version
combination just doesn't trigger them. If output looks wrong after a vLLM
version bump, these are still worth revisiting first.

NOT yet tested: an actual llm_labels/*.py labeling run against this server
(only hand-written curl/urllib smoke tests above) — verify with a small
--max-iterations/--pids-limited real run before trusting this for a full
batch job, the same way serve_qwen.py's claimed vllm_provider.py
verification was a real single-call-plus-batch test, not a launch check
alone.

PREREQUISITES this script checks for but does not install/download itself:
  - vllm — same dedicated `vllm-serve` conda env as serve_qwen.py (see
    llm_serving/README.md). Confirmed present and working (version 0.26.0)
    in that env as of the verification run above.
  - AWQ kernel support for loading the quantized checkpoint — the separate
    `autoawq` pip package is NOT installed in the vllm-serve env as of
    writing, but that turned out not to matter: vLLM 0.26.0 loaded this AWQ
    checkpoint fine using its own bundled AWQ inference kernels, which don't
    require the autoawq package (that package is mainly for producing new
    AWQ quantizations, not for vLLM to serve an already-quantized one).
  - the actual model weights (~17GB for this AWQ checkpoint) — vLLM's first
    `vllm serve` invocation pulls them from Hugging Face automatically if
    not already cached locally. Confirmed cached/loadable as of the
    verification run above.

Usage:
    python3 serve_gemma.py
    python3 serve_gemma.py --max-num-seqs 128 --port 8001
    python3 serve_gemma.py --model /path/to/local/checkpoint
    python3 serve_gemma.py --reserve-vram-gb 10        # share the GPU
    python3 serve_gemma.py --reserve-vram-gb 10 --dry-run

Once running, the OpenAI-compatible endpoint is http://<host>:<port>/v1.
data/metadata/providers/vllm_provider.py is the intended client — the raw
single-call and 10-way concurrent smoke tests above used plain curl/urllib
directly against the server, not vllm_provider.py itself, so that specific
integration point (and a real llm_labels/*.py labeling call) is the one
piece still worth a real run before trusting this for production batch
labeling — see the "NOT yet tested" note above.
"""

import argparse
import os
import shutil
import subprocess

# Verified to exist on Hugging Face (see module docstring) — but if you're
# reading this well after it was written, double check it's still the repo
# you want; quantized community checkpoints can disappear or get superseded.
DEFAULT_MODEL = "cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit"

DEFAULT_PORT = 8000
DEFAULT_MAX_NUM_SEQS = 64
DEFAULT_MAX_MODEL_LEN = 32_768
DEFAULT_GPU_MEMORY_UTILIZATION = 0.90
# See --attention-backend's help text below — inherited from serve_qwen.py's
# sm_120 finding by analogy, NOT independently confirmed for this model.
DEFAULT_ATTENTION_BACKEND = "TRITON_ATTN"
# Confirmed by actually launching this model (not guessed, unlike the
# attention-backend/flashinfer-sampler flags below): vLLM's default (2048)
# fails at startup with "ValueError: Chunked MM input disabled but
# max_tokens_per_mm_item (2496) is larger than max_num_batched_tokens
# (2048)". Gemma-4-26B-A4B is natively multimodal (image input), and vLLM's
# multimodal encoder budget requires max_num_batched_tokens to cover at
# least one image's worth of tokens (2496 here) even though this pipeline
# only ever sends text — the requirement is unconditional, not something
# text-only usage exempts you from. Unlike serve_qwen.py's Mamba-cache
# reason for raising this same flag, this is a multimodal-input-budget
# floor, not a state-space-cache one; 4096 (double serve_qwen.py's chosen
# value, comfortably above the 2496 floor) leaves headroom the same way.
DEFAULT_MAX_NUM_BATCHED_TOKENS = 4096
# vLLM's built-in "gemma4" reasoning parser (vllm.reasoning.gemma4_reasoning_
# parser) separates <|channel>thought ... <channel|> content into its own
# reasoning_content field — required for thinking to coexist with
# response_format=json_schema guided decoding, same reason serve_qwen.py
# sets a reasoning parser. See the two open-issue caveats in the module
# docstring before trusting this blindly.
DEFAULT_REASONING_PARSER = "gemma4"

# Floor for --reserve-vram-gb's derived budget, in GiB. This AWQ checkpoint
# is ~17GB on disk (smaller than serve_qwen.py's ~18-20GB GPTQ-Int4 Qwen
# weights), but peak activation + non-torch + CUDA graph memory still sit on
# top of that before any KV cache is allocated — kept at the same floor as
# serve_qwen.py pending an actual measurement for this model specifically.
MIN_ENGINE_BUDGET_GIB = 20.0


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
        help=f"Max concurrent sequences per batch (default: {DEFAULT_MAX_NUM_SEQS}, unmeasured for this model — "
             "tune for your workload; see module docstring).",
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
        help=f"Fraction of TOTAL GPU memory vLLM is allowed to claim (default: {DEFAULT_GPU_MEMORY_UTILIZATION}). "
             "Note 'total', not 'free': vLLM computes total_memory * this value and refuses to start if less than "
             "that is currently free. Pass --reserve-vram-gb instead to express the same thing as an amount to leave "
             "for other processes; the two are mutually exclusive.",
    )
    parser.add_argument(
        "--reserve-vram-gb", type=float, default=None,
        help="Leave roughly this many GB of currently-free VRAM unclaimed, deriving --gpu-memory-utilization from "
             "nvidia-smi at launch instead of hardcoding a fraction. Use when this GPU is shared with other work. "
             "Note that --max-num-seqs does NOT do this (vLLM fills the whole granted budget with KV cache "
             "regardless), and that the reading is a one-time snapshot vLLM never gives memory back from — see "
             "serve_qwen.py's module docstring for the full explanation (identical mechanism here).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the resolved memory budget and the vllm command that would run, then exit without launching.",
    )
    parser.add_argument(
        "--no-prefix-caching", action="store_true",
        help="Disable prefix caching (on by default — see module docstring's caveat: not independently confirmed "
             "compatible with this model, unlike serve_qwen.py's claim for Qwen3.5).",
    )
    parser.add_argument("--dtype", default="auto", help="Compute dtype for unquantized ops (default: auto).")
    parser.add_argument(
        "--attention-backend", default=DEFAULT_ATTENTION_BACKEND,
        help=(
            f"Default: {DEFAULT_ATTENTION_BACKEND}. Carried over from serve_qwen.py's confirmed sm_120/Blackwell "
            "FlashInfer-detection workaround on this same GPU, NOT independently re-confirmed by actually launching "
            "this model — the underlying FlashInfer bug is a GPU-detection issue rather than model-specific, so "
            "it's a reasonable starting assumption, not a verified fact for Gemma-4. Pass --attention-backend auto "
            "to let vLLM auto-select (try this first if you can — it may just work, or may reproduce the same "
            "'FlashInfer requires GPUs with sm75 or higher' crash serve_qwen.py hit)."
        ),
    )
    parser.add_argument(
        "--flashinfer-sampler", action="store_true",
        help=(
            "Let vLLM use FlashInfer's fused top-k/top-p sampling kernel (off by default: sets "
            "VLLM_USE_FLASHINFER_SAMPLER=0 in the launched process's environment). Off by the same "
            "carried-over-not-independently-confirmed reasoning as --attention-backend above."
        ),
    )
    parser.add_argument(
        "--reasoning-parser", default=DEFAULT_REASONING_PARSER,
        help=f"Default: {DEFAULT_REASONING_PARSER}. Separates <|channel>thought...<channel|> content into its own "
             "reasoning_content field. Pass an empty string to disable (thinking becomes structurally impossible "
             "regardless of client-side enable_thinking, same tradeoff as serve_qwen.py) — the fallback if either "
             "of the two open vLLM issues in the module docstring turn out to affect this deployment.",
    )
    parser.add_argument(
        "--served-model-name", nargs="+", default=None,
        help="Extra name(s) clients can address this same loaded model as, in addition to --model itself (always "
             "included automatically). vLLM's OpenAI-compatible server 404s on any 'model' field it doesn't "
             "recognize — see serve_qwen.py's equivalent flag for the motivating use case (multiple labeling runs "
             "against one loaded model under distinct identities).",
    )
    parser.add_argument(
        "--max-num-batched-tokens", type=int, default=DEFAULT_MAX_NUM_BATCHED_TOKENS,
        help=(
            f"Default: {DEFAULT_MAX_NUM_BATCHED_TOKENS}. Must stay >= 2496 — confirmed by actually hitting "
            "'ValueError: Chunked MM input disabled but max_tokens_per_mm_item (2496) is larger than "
            "max_num_batched_tokens' at vLLM's own default (2048). This model is natively multimodal, and vLLM "
            "enforces that floor even for text-only usage — see module docstring."
        ),
    )
    return parser.parse_args()


def _query_gpu_memory_mib() -> tuple[int, int]:
    """Return (total_mib, free_mib) for the GPU vLLM will use, via nvidia-smi.

    Deliberately shells out rather than calling torch.cuda.mem_get_info():
    importing torch here would create a CUDA context in *this* process, which
    then sits alive for the server's entire lifetime (main() blocks in
    subprocess.run), burning a few hundred MB of exactly the VRAM
    --reserve-vram-gb exists to protect.
    """
    if shutil.which("nvidia-smi") is None:
        raise SystemExit(
            "--reserve-vram-gb needs nvidia-smi to read free VRAM, and it isn't on PATH.\n"
            "Pass --gpu-memory-utilization <fraction of total> directly instead."
        )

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
        raise SystemExit(
            f"Couldn't read GPU memory from nvidia-smi for device {device!r} ({type(e).__name__}: {e}).\n"
            "Pass --gpu-memory-utilization <fraction of total> directly instead."
        )
    return total_mib, free_mib


def resolve_gpu_memory_utilization(args: argparse.Namespace) -> float:
    """Turn --reserve-vram-gb into the --gpu-memory-utilization fraction vLLM wants.

    vLLM's own formula is `requested = total_memory * gpu_memory_utilization`,
    and it errors out at startup when less than `requested` is free — so
    reserving N GB of *free* memory means asking for (free - N) as a fraction
    of *total*.
    """
    if args.reserve_vram_gb is None:
        return DEFAULT_GPU_MEMORY_UTILIZATION if args.gpu_memory_utilization is None else args.gpu_memory_utilization

    if args.gpu_memory_utilization is not None:
        raise SystemExit(
            "--reserve-vram-gb and --gpu-memory-utilization set the same thing two different ways; pass only one.\n"
            "--reserve-vram-gb derives the utilization fraction from free VRAM at launch; "
            "--gpu-memory-utilization states it outright."
        )

    total_mib, free_mib = _query_gpu_memory_mib()
    in_use_gib = (total_mib - free_mib) / 1024
    budget_gib = (free_mib / 1024) - args.reserve_vram_gb

    if budget_gib <= 0:
        raise SystemExit(
            f"--reserve-vram-gb {args.reserve_vram_gb} leaves nothing for vLLM: only "
            f"{free_mib / 1024:.1f} GiB of this GPU's {total_mib / 1024:.1f} GiB is free right now "
            f"({in_use_gib:.1f} GiB already in use by other processes)."
        )
    if budget_gib < MIN_ENGINE_BUDGET_GIB:
        raise SystemExit(
            f"--reserve-vram-gb {args.reserve_vram_gb} leaves vLLM {budget_gib:.1f} GiB, under the "
            f"{MIN_ENGINE_BUDGET_GIB} GiB floor this model is assumed to need just to load ({args.model}: ~17GB of "
            f"AWQ 4-bit weights, plus activations and CUDA graphs, before any KV cache).\n"
            f"Free right now: {free_mib / 1024:.1f} GiB of {total_mib / 1024:.1f} GiB "
            f"({in_use_gib:.1f} GiB in use by other processes).\n"
            f"Either lower the reserve, free up some of that {in_use_gib:.1f} GiB, or pass "
            f"--gpu-memory-utilization explicitly to bypass this check."
        )

    utilization = min(round(budget_gib * 1024 / total_mib, 4), 1.0)
    print(
        f"GPU memory: {total_mib / 1024:.1f} GiB total, {free_mib / 1024:.1f} GiB free "
        f"({in_use_gib:.1f} GiB in use by other processes)\n"
        f"Reserving {args.reserve_vram_gb:.1f} GiB for them -> vLLM budget {budget_gib:.1f} GiB "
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
        f"cached locally (~17GB for this AWQ checkpoint) — this can take a while.\n"
        f"Once up: OpenAI-compatible endpoint at http://{args.host}:{args.port}/v1\n"
        f"Health check: curl http://localhost:{args.port}/health\n"
        f"Read this script's module docstring before your first real run — two open vLLM issues around the "
        f"gemma4 reasoning parser are worth knowing about, and several defaults here are inherited from "
        f"serve_qwen.py by analogy rather than independently confirmed for this model.\n",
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
