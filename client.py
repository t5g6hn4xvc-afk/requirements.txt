"""Minimal client that tries free LLM APIs in order until one answers.

Providers and limits come from https://github.com/mnfst/awesome-free-llm-apis
(free tiers change often - check each provider's own page).

Usage:
    pip install -r requirements.txt
    cp .env.example .env   # add your keys
    python client.py "Explain recursion in one sentence"   # one question
    python client.py --provider groq "Hello"
    python client.py                                       # interactive chat with history
    python client.py --no-stream "Hello"                   # print the reply only when complete

Chat commands: /reset (clear history), /exit (or Ctrl+D)
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Callable

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    model: str
    key_env: str | None  # None = no API key required

    def api_key(self) -> str | None:
        if self.key_env is None:
            return "anonymous"  # the SDK requires a non-empty value
        return os.getenv(self.key_env) or None


# Order = fallback priority. All endpoints are OpenAI-compatible.
PROVIDERS: list[Provider] = [
    Provider("groq", "https://api.groq.com/openai/v1",
             "openai/gpt-oss-120b", "GROQ_API_KEY"),
    Provider("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/",
             "gemini-2.5-flash", "GEMINI_API_KEY"),
    Provider("openrouter", "https://openrouter.ai/api/v1",
             "google/gemma-4-31b-it:free", "OPENROUTER_API_KEY"),
    # Free with an NVIDIA Developer Program account (key starts with "nvapi-").
    # Rate limits vary per model; meant for prototyping, not production.
    Provider("nvidia", "https://integrate.api.nvidia.com/v1",
             "nvidia/nemotron-3-ultra-550b-a55b", "NVIDIA_API_KEY"),
    # No key: ~200 requests/hour per IP. kilo-auto/free routes to whichever free
    # model is in Kilo's (often changing) pool; it may log prompts.
    Provider("kilo", "https://api.kilo.ai/api/gateway",
             "kilo-auto/free", None),
    # Anonymous tier: ~2 requests/min per IP per model, no signup.
    Provider("ovhcloud", "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
             "gpt-oss-120b", None),
]


Message = dict[str, str]


OnToken = Callable[[str, str], None]  # (provider_name, text_piece)


def chat(messages: list[Message], provider: str | None = None, timeout: float = 60.0,
         on_token: OnToken | None = None) -> tuple[str, str]:
    """Send the conversation and return (provider_name, full_reply).

    If `on_token` is given the reply is streamed and `on_token` is called for each
    piece of text as it arrives. The next provider is tried only if the current one
    fails before sending any text; a failure mid-answer raises right away, so a
    half-printed reply is never followed by a second, different one.
    Raises RuntimeError if every provider fails.
    """
    candidates = [p for p in PROVIDERS if provider in (None, p.name)]
    if not candidates:
        raise ValueError(f"Unknown provider {provider!r}; choose from {[p.name for p in PROVIDERS]}")

    errors: list[str] = []
    for p in candidates:
        key = p.api_key()
        if key is None:
            errors.append(f"{p.name}: {p.key_env} not set")
            continue
        client = OpenAI(base_url=p.base_url, api_key=key, timeout=timeout, max_retries=1)
        parts: list[str] = []
        try:
            if on_token is None:
                resp = client.chat.completions.create(model=p.model, messages=messages)
                return p.name, (resp.choices[0].message.content or "").strip()

            stream = client.chat.completions.create(model=p.model, messages=messages, stream=True)
            for chunk in stream:
                if not chunk.choices:  # some providers send usage-only chunks
                    continue
                piece = chunk.choices[0].delta.content
                if piece:
                    parts.append(piece)
                    on_token(p.name, piece)
            return p.name, "".join(parts).strip()
        except OpenAIError as e:  # rate limit, auth, network, model removed...
            if parts:
                raise RuntimeError(f"{p.name} failed mid-answer: {type(e).__name__}: {e}") from e
            errors.append(f"{p.name}: {type(e).__name__}: {e}")
    raise RuntimeError("All providers failed:\n  " + "\n  ".join(errors))


def ask(messages: list[Message], provider: str | None, stream: bool, prefix: str) -> str:
    """Call `chat`, print the reply (streamed or whole) after `prefix`, return the reply text.

    `prefix` may contain `{name}`, replaced by the provider that answered.
    """
    if not stream:
        name, reply = chat(messages, provider)
        print(prefix.format(name=name) + reply)
        return reply

    started = False

    def on_token(name: str, piece: str) -> None:
        nonlocal started
        if not started:
            print(prefix.format(name=name), end="", flush=True)
            started = True
        print(piece, end="", flush=True)

    try:
        _, reply = chat(messages, provider, on_token=on_token)
    finally:
        if started:
            print()  # finish the line, even if the stream broke
    return reply


def trim(history: list[Message], max_messages: int) -> list[Message]:
    """Keep the system prompt (if any) plus the last `max_messages` messages.

    Free tiers have small token limits, so very long histories would start failing.
    """
    system = [m for m in history[:1] if m["role"] == "system"]
    rest = history[len(system):]
    return system + rest[-max_messages:]


def repl(provider: str | None, system: str | None, max_messages: int, stream: bool) -> int:
    base: list[Message] = [{"role": "system", "content": system}] if system else []
    history = list(base)
    print("Chat started. Commands: /reset, /exit (or Ctrl+D).")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text in ("/exit", "/quit"):
            return 0
        if text == "/reset":
            history = list(base)
            print("(history cleared)")
            continue

        history.append({"role": "user", "content": text})
        history = trim(history, max_messages)
        try:
            reply = ask(history, provider, stream, prefix="[{name}]> ")
        except RuntimeError as e:
            history.pop()  # drop the unanswered message so the user can retry
            print(e, file=sys.stderr)
            continue
        history.append({"role": "assistant", "content": reply})


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("prompt", nargs="?", help="one-off question; omit to start an interactive chat")
    parser.add_argument("--provider", choices=[p.name for p in PROVIDERS],
                        help="use only this provider (default: try all in order)")
    parser.add_argument("--system", help="system prompt for the chat")
    parser.add_argument("--max-history", type=int, default=20,
                        help="messages kept in chat history (default: 20)")
    parser.add_argument("--no-stream", dest="stream", action="store_false",
                        help="print the reply only once it is complete")
    args = parser.parse_args()

    if args.prompt is None:
        return repl(args.provider, args.system, args.max_history, args.stream)

    messages: list[Message] = [{"role": "system", "content": args.system}] if args.system else []
    messages.append({"role": "user", "content": args.prompt})
    try:
        ask(messages, args.provider, args.stream, prefix="[{name}] ")
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
