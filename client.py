"""Minimal client that tries free LLM APIs in order until one answers.

No dependencies: only the Python standard library, so it starts instantly.
Providers and limits come from https://github.com/mnfst/awesome-free-llm-apis

Usage:
    cp .env.example .env                                   # add your keys
    python client.py "Explain recursion in one sentence"   # one question
    python client.py --provider groq "Hello"
    python client.py                                       # interactive chat with history
    python client.py --no-stream "Hello"                   # print the reply only when complete

Chat commands: /reset (clear history), /exit (or Ctrl+D)
"""

from __future__ import annotations

import http.client
import json
import os
import sys
import urllib.error
import urllib.request

# (name, base_url, model, key_env). Order = fallback priority; all are OpenAI-compatible.
# key_env None = no key needed. {VAR} in the URL is filled from the environment.
PROVIDERS = [
    ("groq", "https://api.groq.com/openai/v1", "openai/gpt-oss-120b", "GROQ_API_KEY"),
    ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
     "gemini-2.5-flash", "GEMINI_API_KEY"),
    ("openrouter", "https://openrouter.ai/api/v1", "google/gemma-4-31b-it:free", "OPENROUTER_API_KEY"),
    ("nvidia", "https://integrate.api.nvidia.com/v1", "nvidia/nemotron-3-ultra-550b-a55b", "NVIDIA_API_KEY"),
    ("cloudflare", "https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1",
     "@cf/openai/gpt-oss-120b", "CLOUDFLARE_API_TOKEN"),
    ("axforge", "https://api.axforge.ai/v1", "qwen3.8-27b", "AXFORGE_API_KEY"),
    ("runcrate", "https://api.runcrate.ai/v1", "deepseek-ai/DeepSeek-V4.1-Flash", "RUNCRATE_API_KEY"),
    ("zai", "https://api.z.ai/api/paas/v4", "glm-4.7-flash", "ZAI_API_KEY"),
    ("gonka", "https://proxy.gonkabroker.com/v1", "deepseek-ai/DeepSeek-V4-Flash-0731", "GONKA_API_KEY"),
    ("cohere", "https://api.cohere.ai/compatibility/v1", "command-a-03-2025", "COHERE_API_KEY"),
    ("kilo", "https://api.kilo.ai/api/gateway", "kilo-auto/free", None),
    ("ovhcloud", "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1", "gpt-oss-120b", None),
    ("llm7", "https://api.llm7.io/v1", "gpt-oss:20b", None),
]
BY_NAME = {p[0]: p for p in PROVIDERS}
NAMES = list(BY_NAME)
TIMEOUT = 30  # seconds without data before giving up on a provider


def load_env(path: str = ".env") -> None:
    """Read KEY=VALUE lines from .env (existing environment variables win)."""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                key, sep, value = line.strip().partition("=")
                if sep and key and not key.startswith("#"):
                    os.environ.setdefault(key.strip(), value.strip().strip("'\""))
    except FileNotFoundError:
        pass


def call(name: str, base_url: str, model: str, key_env: str | None,
         messages: list[dict], on_token) -> str:
    """Send one request; stream pieces to `on_token` if given. Returns the full reply."""
    try:
        url = base_url.format_map(os.environ)
    except KeyError as e:
        raise LookupError(f"{e.args[0]} not set") from None
    key = os.environ.get(key_env) if key_env else "anonymous"
    if not key:
        raise LookupError(f"{key_env} not set")

    body = {"model": model, "messages": messages, "stream": on_token is not None}
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "User-Agent": "free-llm-client/1.0"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        if on_token is None:
            return (json.load(resp)["choices"][0]["message"].get("content") or "").strip()
        parts: list[str] = []
        for raw in resp:  # Server-Sent Events: "data: {...}" lines
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            choices = json.loads(data).get("choices")
            piece = choices and (choices[0].get("delta") or {}).get("content")
            if piece:
                parts.append(piece)
                on_token(name, piece)
        return "".join(parts).strip()


def http_error(e: Exception) -> str:
    if isinstance(e, urllib.error.HTTPError):
        detail = e.read(300).decode("utf-8", "replace").strip()
        return f"HTTP {e.code}: {detail}"
    return f"{type(e).__name__}: {e}"


def chat(messages: list[dict], order: list[str], on_token=None) -> tuple[str, str]:
    """Try providers in `order`; return (provider_name, reply).

    The next provider is tried only if the current one fails before sending any text,
    so a half-printed reply is never followed by a different one.
    """
    errors = []
    for p in map(BY_NAME.get, order):
        sent = False

        def track(name, piece):
            nonlocal sent
            sent = True
            on_token(name, piece)

        try:
            return p[0], call(*p, messages, track if on_token else None)
        except LookupError as e:  # key not configured
            errors.append(f"{p[0]}: {e}")
        except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError) as e:  # network, HTTP, bad JSON
            if sent:
                raise RuntimeError(f"{p[0]} failed mid-answer: {http_error(e)}") from e
            errors.append(f"{p[0]}: {http_error(e)}")
    raise RuntimeError("All providers failed:\n  " + "\n  ".join(errors))


def ask(messages: list[dict], order: list[str], stream: bool, prefix: str) -> tuple[str, str]:
    """Print the reply after `prefix` ({name} = provider). Returns (provider, reply)."""
    if not stream:
        name, reply = chat(messages, order)
        print(prefix.format(name=name) + reply)
        return name, reply

    started = False

    def on_token(name: str, piece: str) -> None:
        nonlocal started
        if not started:
            sys.stdout.write(prefix.format(name=name))
            started = True
        sys.stdout.write(piece)
        sys.stdout.flush()

    try:
        return chat(messages, order, on_token)
    finally:
        if started:
            print()


def repl(order: list[str], system: str | None, max_messages: int, stream: bool) -> int:
    base = [{"role": "system", "content": system}] if system else []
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
        # Keep the system prompt + the last N messages (free tiers have small limits).
        history = base + history[len(base):][-max_messages:]
        try:
            name, reply = ask(history, order, stream, prefix="[{name}]> ")
        except RuntimeError as e:
            history.pop()  # drop the unanswered message so the user can retry
            print(e, file=sys.stderr)
            continue
        except KeyboardInterrupt:  # Ctrl+C stops the current answer, not the chat
            history.pop()
            print("\n(interrupted)")
            continue
        history.append({"role": "assistant", "content": reply})
        order = [name] + [n for n in order if n != name]  # reuse the provider that worked


def main() -> int:
    import argparse  # only needed here; keeps module import light

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("prompt", nargs="?", help="one-off question; omit to start an interactive chat")
    parser.add_argument("--provider", choices=NAMES, help="use only this provider (default: try all in order)")
    parser.add_argument("--system", help="system prompt for the chat")
    parser.add_argument("--max-history", type=int, default=20, help="messages kept in chat history (default: 20)")
    parser.add_argument("--no-stream", dest="stream", action="store_false",
                        help="print the reply only once it is complete")
    args = parser.parse_args()
    load_env()
    order = [args.provider] if args.provider else NAMES

    if args.prompt is None:
        return repl(order, args.system, args.max_history, args.stream)

    messages = [{"role": "system", "content": args.system}] if args.system else []
    messages.append({"role": "user", "content": args.prompt})
    try:
        ask(messages, order, args.stream, prefix="[{name}] ")
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print()
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
