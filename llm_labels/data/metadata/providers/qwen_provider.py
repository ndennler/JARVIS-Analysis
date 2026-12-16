"""
Local Qwen3-32B provider — call_llm(model_id, prompt). model_id is ignored
(always loads Qwen/Qwen3-32B); kept only for interface symmetry with the
other providers.

The caller (02_calculate_AI_fluency.py) already builds one prompt per behavior
via PROMPT_TEMPLATE — this just runs it through the local model. The only
thing specific to running locally is truncating the conversation text if it
would blow the context window (see _SAFE_CONV_TOKENS below).
"""

import os
# Must be set before torch is imported anywhere.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import re
import gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from labeling_utils import parse_llm_response

_model = None
_tokenizer = None

# Thinking budget: 0 = no thinking (fastest), higher = more reasoning.
THINKING_BUDGET = 512
_ANSWER_TOKENS = 256  # tokens reserved for the JSON answer after thinking
# thinking_budget is a soft hint — model can exceed it, so give 2x headroom
_MAX_NEW_TOKENS = THINKING_BUDGET * 2 + _ANSWER_TOKENS

# Hard cap on conversation tokens measured by Qwen's own tokenizer — a single
# message with a large code/document paste can be far more tokens in Qwen
# than tiktoken reports, so tiktoken-based splitting upstream won't catch it.
# 6 000 Qwen tokens leaves ~2.5 GB headroom given the ~27.5 GB 4-bit footprint.
_SAFE_CONV_TOKENS = 6_000

# Markers PROMPT_TEMPLATE wraps the conversation text in — used to locate and
# truncate just that portion without disturbing the behavior description or
# response-format instructions around it.
_CONV_MARKER = "\n\nCONVERSATION:\n"
_END_MARKER = "\n\nRespond ONLY"


def _load_once():
    global _model, _tokenizer
    if _model is not None:
        return
    model_id = "Qwen/Qwen3-32B"
    print(f"Loading {model_id} (4-bit) …", flush=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    _tokenizer = AutoTokenizer.from_pretrained(model_id)
    _model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    _model.eval()


def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks Qwen3 emits before its answer. If the
    block is unclosed (truncated by max_new_tokens), discard everything from
    <think> onward since there's no JSON after it anyway."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in text:
        text = text[:text.index("<think>")]
    return text.strip()


def _generate(prompt_text: str) -> str:
    """Single generate call. Explicitly frees GPU tensors before returning."""
    messages = [{"role": "user", "content": prompt_text}]
    text = _tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=THINKING_BUDGET > 0,
        thinking_budget=THINKING_BUDGET,
    )
    inputs = _tokenizer(text, return_tensors="pt").to(_model.device)
    with torch.inference_mode():
        output_ids = _model.generate(
            **inputs,
            max_new_tokens=_MAX_NEW_TOKENS,
            do_sample=False,
        )
    prompt_len = inputs["input_ids"].shape[-1]
    raw = _tokenizer.decode(output_ids[0][prompt_len:], skip_special_tokens=True)
    del inputs, output_ids
    gc.collect()
    torch.cuda.empty_cache()
    return _strip_thinking(raw)


def _truncate_conversation(prompt: str) -> str:
    if _CONV_MARKER not in prompt or _END_MARKER not in prompt:
        return prompt  # unexpected shape — pass through as-is
    before, rest = prompt.split(_CONV_MARKER, 1)
    conversation_text, after = rest.split(_END_MARKER, 1)
    conv_ids = _tokenizer.encode(conversation_text)
    if len(conv_ids) <= _SAFE_CONV_TOKENS:
        return prompt
    print(f"  [qwen] truncating conversation from {len(conv_ids)} -> {_SAFE_CONV_TOKENS} tokens", flush=True)
    conversation_text = _tokenizer.decode(conv_ids[:_SAFE_CONV_TOKENS])
    return before + _CONV_MARKER + conversation_text + _END_MARKER + after


def call_llm(model_id: str, prompt: str) -> dict:
    _load_once()
    prompt = _truncate_conversation(prompt)
    response = _generate(prompt)
    try:
        return parse_llm_response(response)
    except (ValueError, KeyError) as e:
        print(f"  [qwen parse error] error={e!r} raw={response!r}", flush=True)
        return {"present": False, "message_numbers": []}
