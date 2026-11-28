# requirements.txt


Sample Python client that calls free LLM APIs (from
[awesome-free-llm-apis](https://github.com/mnfst/awesome-free-llm-apis)) and
falls back to the next provider when one fails.

```bash
pip install -r requirements.txt
cp .env.example .env        # add GROQ / GEMINI / OPENROUTER keys
python client.py "Explain recursion in one sentence"
python client.py --provider groq "Hello"
python client.py            # interactive chat that remembers the conversation
python client.py --system "Answer in Russian" --max-history 30
```

In chat mode: `/reset` clears the history, `/exit` (or Ctrl+D) quits. Only the
last `--max-history` messages (default 20) are sent, to stay within free-tier
token limits.

Providers tried in order: Groq → Gemini → OpenRouter → OVHcloud (anonymous, no key).
Edit `PROVIDERS` in `client.py` to change models or order.
