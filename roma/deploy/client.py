"""OpenAI-compatible vision-language client for serving RoMA checkpoints."""

from __future__ import annotations

import argparse
import base64
import mimetypes
import os
from pathlib import Path
from typing import Any, Sequence

from roma.protocol.prompt import DEFAULT_SYSTEM_PROMPT, build_openai_messages
from roma.sim.http_client import post_json

_SUPPORTED_IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp"}


def encode_image_data_url(path: Path) -> str:
    """Read a local image file and return a base64 ``data:`` URL."""
    mime = mimetypes.guess_type(path.name)[0]
    if mime not in _SUPPORTED_IMAGE_MIMES:
        raise ValueError(f"Expected a JPEG, PNG, or WebP image: {path}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def normalize_model_reply(message: dict[str, Any]) -> str:
    """Reassemble a canonical ``<think>...</think>\\n\\n...`` reply from OpenAI message fields.

    Works both when vLLM is launched with ``--reasoning-parser qwen3`` (where
    thinking is returned in ``reasoning_content`` / ``reasoning``) and when the
    server returns raw completion text directly in ``content``.
    """
    content = (message.get("content") or "").strip()
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if reasoning:
        reasoning_text = str(reasoning).strip()
        reply = f"<think>\n{reasoning_text}\n</think>\n\n{content}" if content else f"<think>\n{reasoning_text}\n</think>"
    else:
        reply = content
        if "</think>" in reply and "<think>" not in reply:
            reply = f"<think>\n{reply}"
    if not reply.strip():
        raise ValueError("The model server returned an empty reply")
    return reply


def predict(
    base_url: str,
    model: str,
    system: str,
    observation: str,
    images: Sequence[str],
    *,
    temperature: float = 0.3,
    top_p: float = 1.0,
    max_tokens: int = 4096,
    enable_thinking: bool = True,
    reasoning_effort: str | None = "medium",
    api_key: str | None = None,
    timeout: float = 300.0,
) -> str:
    """Query an OpenAI-compatible vLLM server for one RoMA turn reply."""
    chat_template_kwargs: dict[str, Any] = {"enable_thinking": bool(enable_thinking)}
    if enable_thinking and reasoning_effort:
        chat_template_kwargs["reasoning_effort"] = reasoning_effort

    payload: dict[str, Any] = {
        "model": model,
        "messages": build_openai_messages(system, observation, images),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": int(max_tokens),
        "chat_template_kwargs": chat_template_kwargs,
    }
    key = api_key if api_key is not None else os.getenv("ROMA_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else None
    result = post_json(base_url.rstrip("/") + "/chat/completions", payload, headers=headers, timeout=timeout)
    choices = result.get("choices") or []
    if not choices or "message" not in choices[0]:
        raise ValueError(f"Malformed chat completion response: {result!r}")
    return normalize_model_reply(choices[0]["message"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Send one RoMA observation turn to an OpenAI-compatible vLLM server.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--system-file", type=Path, default=None, help="Optional system prompt file (defaults to RoMA contract)")
    parser.add_argument("--observation", required=True, help="Turn observation text (or @path/to/file.txt)")
    parser.add_argument("--image", type=Path, action="append", default=[], help="Ordered camera image paths (front, then wrist)")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--reasoning-effort", default="medium")
    args = parser.parse_args()

    system = args.system_file.read_text(encoding="utf-8") if args.system_file else DEFAULT_SYSTEM_PROMPT
    obs_text = (
        Path(args.observation[1:]).read_text(encoding="utf-8").rstrip("\r\n")
        if args.observation.startswith("@")
        else args.observation
    )
    image_urls = [encode_image_data_url(path) for path in args.image]
    reply = predict(
        args.base_url,
        args.model,
        system,
        obs_text,
        image_urls,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        enable_thinking=not args.no_thinking,
        reasoning_effort=None if args.no_thinking else args.reasoning_effort,
    )
    print(reply)


if __name__ == "__main__":
    main()
