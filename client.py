"""Minimal client that tries free LLM APIs in order until one answers.

Providers and limits come from https://github.com/mnfst/awesome-free-llm-apis
(free tiers change often - check each provider's own page).

Usage:
    pip install -r requirements.txt
    cp .env.example .env   # add your keys
    python client.py "Explain recursion in one sentence"
    python client.py --provider groq "Hello"
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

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
    # Anonymous tier: ~2 requests/min per IP per model, no signup.
    Provider("ovhcloud", "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
             "gpt-oss-120b", None),
]


def chat(prompt: str, provider: str | None = None, timeout: float = 60.0) -> tuple[str, str]:
    """Send `prompt` and return (provider_name, reply). Raises RuntimeError if all fail."""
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
        try:
            resp = client.chat.completions.create(
                model=p.model,
                messages=[{"role": "user", "content": prompt}],
            )
            return p.name, (resp.choices[0].message.content or "").strip()
        except OpenAIError as e:  # rate limit, auth, network, model removed...
            errors.append(f"{p.name}: {type(e).__name__}: {e}")
    raise RuntimeError("All providers failed:\n  " + "\n  ".join(errors))


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("prompt")
    parser.add_argument("--provider", choices=[p.name for p in PROVIDERS],
                        help="use only this provider (default: try all in order)")
    args = parser.parse_args()
    try:
        name, reply = chat(args.prompt, args.provider)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"[{name}] {reply}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
