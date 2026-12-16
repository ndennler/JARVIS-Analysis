"""Trivial provider for testing the pipeline without calling any real API."""


def call_llm(model_id: str, prompt: str) -> dict:
    return {"present": False, "message_numbers": []}
