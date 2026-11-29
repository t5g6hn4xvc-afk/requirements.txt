# requirements.txt


Sample Python client that calls free LLM APIs (from
[awesome-free-llm-apis](https://github.com/mnfst/awesome-free-llm-apis)) and
falls back to the next provider when one fails.

No dependencies — only the Python standard library, so there is nothing to
install and it starts instantly.

```bash
cp .env.example .env        # add the keys you have (any subset works)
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
token limits. Once a provider answers, the chat keeps using it first, and
Ctrl+C stops the current answer without leaving the chat.

Providers tried in order (ones without a key set are skipped):

| # | Provider | Model | Needs | Free tier |
|---|---|---|---|---|
| 1 | Groq | `openai/gpt-oss-120b` | `GROQ_API_KEY` | 1,000 requests/day |
| 2 | Google Gemini | `gemini-2.5-flash` | `GEMINI_API_KEY` | quotas in AI Studio |
| 3 | OpenRouter | `google/gemma-4-31b-it:free` | `OPENROUTER_API_KEY` | 50 requests/day |
| 4 | NVIDIA NIM | `nvidia/nemotron-3-ultra-550b-a55b` | `NVIDIA_API_KEY` | per-model, prototyping only |
| 5 | Cloudflare Workers AI | `@cf/openai/gpt-oss-120b` | `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID` | 10K Neurons/day |
| 6 | AxForge | `qwen3.8-27b` | `AXFORGE_API_KEY` | 3M tokens / 30 days, no logging |
| 7 | Runcrate | `deepseek-ai/DeepSeek-V4.1-Flash` | `RUNCRATE_API_KEY` | weekly allowance (GitHub sign-in) |
| 8 | Z AI | `glm-4.7-flash` | `ZAI_API_KEY` | free, 1 request at a time |
| 9 | Gonka Broker | `deepseek-ai/DeepSeek-V4-Flash-0731` | `GONKA_API_KEY` | ~1M tokens/month (SMS verification) |
| 10 | Cohere | `command-a-03-2025` | `COHERE_API_KEY` | 1,000 calls/month, non-commercial |
| 11 | Kilo Code | `kilo-auto/free` | nothing | ~200 requests/hour; may log prompts |
| 12 | OVHcloud | `gpt-oss-120b` | nothing | 2 requests/min |
| 13 | LLM7.io | `gpt-oss:20b` | nothing | undocumented, may stop anytime |

Free tiers and model names change often; see
[awesome-free-llm-apis](https://github.com/mnfst/awesome-free-llm-apis) for the
current list. Edit `PROVIDERS` in `client.py` to change models or order.
