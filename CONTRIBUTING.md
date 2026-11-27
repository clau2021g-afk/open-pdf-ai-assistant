# Contributing to Open PDF AI Assistant

Thanks for considering a contribution! This project is small and
intentionally simple, so most contributions fall into one of a few
categories below.

## Ways to contribute

- **Bug reports.** Open an issue with: what you ran, what you
  expected, what happened instead, and your Python version. A minimal
  reproducible example (even a 5-line script) makes a fix much faster.
- **New providers.** Adding an `EmbeddingProvider` or `LLMProvider` for
  a backend we don't support yet (Cohere, Mistral, a local llama.cpp
  model, etc.) is one of the most useful contributions. See
  [Adding a provider](#adding-a-provider) below.
- **Bug fixes and small improvements.** Always welcome.
- **Documentation.** Clearer examples, typo fixes, better docstrings —
  all genuinely useful.

## Development setup

```bash
git clone https://github.com/clau2021g-afk/open-pdf-ai-assistant.git
cd open-pdf-ai-assistant
pip install -e ".[all,dev]"
pytest -v
```

The full test suite runs offline with no API keys required, so you
can develop and test without signing up for anything.

## Adding a provider

1. Create `src/pdfai/embeddings/<name>.py` (or `src/pdfai/llm/<name>.py`),
   subclassing `EmbeddingProvider` (or `LLMProvider`) from `base.py`.
2. Import the third-party SDK **lazily**, inside `__init__`, and raise
   a clear `ImportError` with an install hint if it's missing — look
   at `openai_embeddings.py` or `openai_llm.py` for the pattern.
3. Read API keys from an environment variable by default, but accept
   an explicit `api_key` argument too. Never hardcode credentials or
   commit a `.env` file.
4. Add the new SDK as an optional extra in `pyproject.toml`
   (`[project.optional-dependencies]`), not a hard dependency —
   this project stays installable with zero API-provider SDKs.
5. Add tests using a fake/stub implementation where possible (see
   `tests/test_assistant.py` for the pattern of fake providers that
   don't require real network calls or API keys).
6. Update the provider table in `README.md`.

## Pull request checklist

- [ ] `pytest -v` passes locally
- [ ] New code has type hints and a docstring
- [ ] No secrets, API keys, personal data, or third-party copyrighted
      content are included anywhere in the diff
- [ ] README/examples updated if behavior or the public API changed

## Code style

Plain, readable Python. Type hints on public functions. Docstrings in
the Google style (see existing modules for examples). No
contribution is too small — fixing a typo in a docstring is a valid
pull request.

## Reporting security issues

Please open a regular GitHub issue; this project has no infrastructure
or user data beyond what runs on your own machine, so there is no
separate private disclosure process at this stage.
