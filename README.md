# requirements.txt


Sample Python client that calls free LLM APIs (from
[awesome-free-llm-apis](https://github.com/mnfst/awesome-free-llm-apis)) and
falls back to the next provider when one fails.

```bash
pip install -r requirements.txt
cp .env.example .env        # add GROQ / GEMINI / OPENROUTER keys
python client.py "Explain recursion in one sentence"
python client.py --provider groq "Hello"
```

Providers tried in order: Groq → Gemini → OpenRouter → OVHcloud (anonymous, no key).
Edit `PROVIDERS` in `client.py` to change models or order.
