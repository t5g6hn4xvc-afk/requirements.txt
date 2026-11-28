# requirements.txt


Sample Python client that calls free LLM APIs (from
[awesome-free-llm-apis](https://github.com/mnfst/awesome-free-llm-apis)) and
falls back to the next provider when one fails.

```bash
pip install -r requirements.txt
cp .env.example .env        # add GROQ / GEMINI / OPENROUTER / NVIDIA keys
python client.py "Explain recursion in one sentence"
python client.py --provider groq "Hello"
python client.py            # interactive chat that remembers the conversation
python client.py --system "Answer in Russian" --max-history 30
python client.py --no-stream "Hello"   # wait for the full reply instead of streaming
```

Replies are streamed (printed as they are generated) by default. If a provider
fails before sending any text, the next one is tried; if it fails mid-answer,
the error is shown instead of starting a different reply.

In chat mode: `/reset` clears the history, `/exit` (or Ctrl+D) quits. Only the
last `--max-history` messages (default 20) are sent, to stay within free-tier
token limits.

Providers tried in order: Groq → Gemini → OpenRouter → NVIDIA NIM → Kilo Code
(no key) → OVHcloud (no key). An NVIDIA key is free with an NVIDIA Developer
Program account at build.nvidia.com. Kilo's `kilo-auto/free` picks a model from its free pool and
may log prompts, so don't send it anything private.
Edit `PROVIDERS` in `client.py` to change models or order.
