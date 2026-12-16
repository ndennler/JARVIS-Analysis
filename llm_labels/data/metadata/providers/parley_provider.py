"""
Parley (MIT's AI gateway) provider — call_llm(model_id, prompt) works for any
model Parley proxies, e.g. "claude-haiku-4-5". Parley exposes an
OpenAI-compatible /v1/chat/completions endpoint, so this just points the
OpenAI SDK at Parley's base URL instead of OpenAI's:

    curl https://parley.api.mit.edu/v1/chat/completions \\
      -H "Authorization: Bearer $PARLEY_API_KEY" \\
      -H "Content-Type: application/json" \\
      -d '{"model": "claude-haiku-4-5", "messages": [...]}'

Requires PARLEY_API_KEY in .env.
"""

import os
import openai
from labeling_utils import parse_llm_response

_BASE_URL = "https://parley.api.mit.edu/v1"
_client = None


def _get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        _client = openai.OpenAI(base_url=_BASE_URL, api_key=os.environ["PARLEY_API_KEY"])
    return _client


def call_llm(model_id: str, prompt: str) -> dict:
    response = _get_client().chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
    )
    return parse_llm_response(response.choices[0].message.content)
