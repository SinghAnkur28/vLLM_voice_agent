"""Vision-language model adapters: streamed chat completions with images.

`OpenAICompatVLM` talks to any OpenAI-compatible `/v1/chat/completions` endpoint with
`stream: true`:
- local: a vLLM server (`.venv-vllm`, inside a Slurm GPU job) listening on a Unix socket
  in the project folder, so no TCP port is opened on the shared host
  (`VLM_BASE_URL=unix:/path/to/vllm.sock`)
- hosted: e.g. Gemini's OpenAI-compatible endpoint
  (`VLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai`, `VLM_API_KEY`)

Cancelling the consuming task closes the HTTP stream; vLLM then aborts the request, which
is what barge-in relies on.

`build_messages` assembles the prompt: a short system prompt asking for spoken-style
answers that open with a short clause, the rolling history (text only), and the current
turn's frames (oldest first, labelled with their age) plus the transcript.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import AsyncIterator
from typing import Protocol

log = logging.getLogger("inference.vlm")

SYSTEM_PROMPT = (
    "You are a friendly voice assistant on a live video call. You see the user through their webcam: "
    "the images are frames from the last seconds, oldest first, each labelled with how long ago it was captured; "
    "the last one is what the camera shows now. "
    "Your reply is spoken aloud, so answer in one or two short sentences of plain speech: no lists, no markdown, no emoji. "
    "Start with a short clause of a few words, then give the detail. "
    "If you cannot see something clearly, say so briefly. "
    "Answer the user's latest question itself and do not repeat an earlier reply. "
    "The earlier turns of this conversation are above: use them for questions about things shown before."
)


class VLM(Protocol):
    name: str

    def stream(self, messages: list[dict]) -> AsyncIterator[str]: ...


def build_messages(history: list[dict], text: str, images: list[tuple[bytes, float]]) -> list[dict]:
    """images: (jpeg, age_s) oldest first."""
    content: list[dict] = []
    for jpeg, age in images:
        label = "Current frame:" if age < 0.25 else f"Frame from {age:.0f} s ago:"
        content.append({"type": "text", "text": label})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()},
            }
        )
    content.append({"type": "text", "text": text})
    return [{"role": "system", "content": SYSTEM_PROMPT}, *history, {"role": "user", "content": content}]


class OpenAICompatVLM:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        max_tokens: int = 120,
        temperature: float = 0.2,
        extra_body: dict | None = None,
    ) -> None:
        import httpx2

        self.model = model
        self.name = f"openai-compat:{model}"
        self.max_tokens, self.temperature = max_tokens, temperature
        self.extra_body = extra_body or {}
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        timeout = httpx2.Timeout(30.0, connect=5.0)
        if base_url.startswith("unix:"):
            transport = httpx2.AsyncHTTPTransport(uds=base_url.removeprefix("unix:"))
            self.client = httpx2.AsyncClient(
                base_url="http://vllm/v1", transport=transport, headers=headers, timeout=timeout
            )
        else:
            self.client = httpx2.AsyncClient(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            **self.extra_body,
        }
        async with self.client.stream("POST", "/chat/completions", json=body) as r:
            if r.status_code != 200:
                detail = (await r.aread())[:500]
                raise RuntimeError(f"VLM HTTP {r.status_code}: {detail!r}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                try:
                    delta = json.loads(data)["choices"][0]["delta"].get("content")
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
                if delta:
                    yield delta

    async def health(self) -> bool:
        try:
            r = await self.client.get("/models", timeout=2.0)
            return r.status_code == 200
        except Exception:  # noqa: BLE001  any failure means "not ready"
            return False

    async def aclose(self) -> None:
        await self.client.aclose()


class FakeVLM:
    """For tests and for running the pipeline without a GPU: a canned answer, token by token."""

    name = "fake"

    def __init__(
        self,
        answer: str = "You're holding a card. It says PENCIL in black letters.",
        first_token_s: float = 0.02,
        per_token_s: float = 0.005,
    ) -> None:
        self.answer, self.first_token_s, self.per_token_s = answer, first_token_s, per_token_s
        self.calls = 0

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        self.calls += 1
        self.last_messages = messages
        await asyncio.sleep(self.first_token_s)
        for i, word in enumerate(self.answer.split(" ")):
            if i:
                await asyncio.sleep(self.per_token_s)
            yield ("" if i == 0 else " ") + word
