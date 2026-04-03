# QuantAgent (Telegram bot) 

Multi-agent LLM market analysis via **Telegram**. Example: `/analyze BTC 4h`.

## Setup

1. Python 3.11+ and the [TA-Lib](https://github.com/TA-Lib/ta-lib-python) C library, then:

   ```bash
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and set `OPENAI_API_KEY`, `TELEGRAM_BOT_TOKEN`, and `TELEGRAM_CHAT_ID` / `TELEGRAM_ALLOWED_IDS` as needed.

3. Run:

   ```bash
   python telegram_bot.py
   ```

## Docker

```bash
docker compose up --build
```

## Acknowledgements

This project is derived from **QuantAgent: Price-Driven Multi-Agent LLMs for High-Frequency Trading** ([arXiv:2509.09995](https://arxiv.org/abs/2509.09995), [project site](https://Y-Research-SBU.github.io/QuantAgent)). The core multi-agent analysis pipeline follows that work; this fork focuses on a Telegram-only interface and Docker packaging.

Upstream and related projects: [QuantAgent (Y-Research-SBU)](https://github.com/Y-Research-SBU/QuantAgent), [LangGraph](https://github.com/langchain-ai/langgraph), [LangChain](https://github.com/langchain-ai/langchain), [OpenAI](https://openai.com/), TA-Lib, [yfinance](https://github.com/ranaroussi/yfinance), [matplotlib](https://matplotlib.org/) / [mplfinance](https://github.com/matplotlib/mplfinance).

## Security

- Keep **`.env` local** — it is gitignored; never commit API keys or Telegram tokens.
- **`docker-compose.yml`** only references `${VAR}` placeholders, not real secrets.
- **`default_config.py`** uses non-secret placeholders (`sk-`); real keys belong in `.env` or the environment.
- **`data/custom_assets.json`** only lists ticker symbols (no account data).

## License

MIT — see `LICENSE`.
