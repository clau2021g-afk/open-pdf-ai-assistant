# Open PDF AI Assistant

Build specialized AI assistants over your own PDF documents — contracts, manuals, reports, policies — with a small, dependency-light Python library. Pick your embedding backend and your LLM provider independently: **OpenAI**, **Anthropic (Claude)**, **Google Gemini**, or a free local model, mixed and matched however you like.

[![Tests](https://github.com/clau2021g-afk/open-pdf-ai-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/clau2021g-afk/open-pdf-ai-assistant/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

## Why this exists

Most "chat with your PDF" tutorials hard-code a single provider and a single vector database, which makes them annoying to adapt or to run without a specific paid API key. This project is the opposite on purpose:

- **Provider-agnostic by design.** The embedding step and the answer-generation step are two separate, swappable interfaces. Use OpenAI for both, Claude for answers with free local embeddings, Gemini for everything — any combination works.
- **Zero-cost path included.** `LocalEmbeddings` runs entirely on your machine via [sentence-transformers](https://www.sbert.net/), no API key, no network calls, no cost. You only need an API key for the LLM you choose for *generating* the answer.
- **No hidden infrastructure.** No vector database server to run. The included `InMemoryVectorStore` is a transparent ~100-line numpy implementation — read it in five minutes, or swap it for FAISS/Chroma/pgvector behind the same two methods (`add`, `search`) if you need to scale.
- **A note on Anthropic:** Anthropic does not currently publish an embeddings API, so there is no `AnthropicEmbeddings` class — this is a limitation of the provider, not of this library. Use Claude for the *answer* step and `LocalEmbeddings`/`OpenAIEmbeddings`/`GeminiEmbeddings` for the *retrieval* step.

## Installation

```bash
pip install open-pdf-ai-assistant

# add only the provider(s) you actually plan to use:
pip install "open-pdf-ai-assistant[local]"       # free local embeddings (sentence-transformers)
pip install "open-pdf-ai-assistant[openai]"      # OpenAI embeddings + chat
pip install "open-pdf-ai-assistant[anthropic]"   # Claude for answer generation
pip install "open-pdf-ai-assistant[gemini]"      # Gemini embeddings + chat
pip install "open-pdf-ai-assistant[all]"         # everything
```

From source:

```bash
git clone https://github.com/clau2021g-afk/open-pdf-ai-assistant.git
cd open-pdf-ai-assistant
pip install -e ".[all,dev]"
```

## Quick start

```python
from pdfai import PDFAssistant
from pdfai.embeddings.local import LocalEmbeddings
from pdfai.llm.openai_llm import OpenAILLM

assistant = PDFAssistant(
    embedder=LocalEmbeddings(),   # free, offline, no API key
    llm=OpenAILLM(),              # reads OPENAI_API_KEY from the environment
)

assistant.ingest("contract.pdf")
print(assistant.ask("What is the termination notice period?"))
```

Mixing Claude for answers with free local embeddings:

```python
from pdfai import PDFAssistant
from pdfai.embeddings.local import LocalEmbeddings
from pdfai.llm.anthropic_llm import AnthropicLLM

assistant = PDFAssistant(embedder=LocalEmbeddings(), llm=AnthropicLLM())
assistant.ingest("manual.pdf")
print(assistant.ask("How do I reset the device to factory settings?"))
```

### Command line

```bash
export OPENAI_API_KEY=sk-...
pdfai ask contract.pdf "What is the termination notice period?" --embedder local --llm openai
```

See [`examples/`](examples/) for a complete runnable example with a real sample PDF.

## How it works

1. **Load** — extract text from the PDF with [pypdf](https://pypdf.readthedocs.io/).
2. **Chunk** — split the text into overlapping, word-boundary-aware chunks (`pdfai.chunking`).
3. **Embed** — turn each chunk into a vector with your chosen `EmbeddingProvider`.
4. **Index** — store the vectors in `InMemoryVectorStore` (brute-force cosine similarity via numpy).
5. **Retrieve** — at question time, embed the question and fetch the `top_k` most similar chunks.
6. **Generate** — pass the question plus retrieved chunks to your chosen `LLMProvider` to produce a grounded answer.

This is classic Retrieval-Augmented Generation (RAG), kept intentionally small and readable rather than hidden behind a framework.

## Supported providers

| | Embeddings | Answer generation |
|---|---|---|
| OpenAI | ✅ `OpenAIEmbeddings` | ✅ `OpenAILLM` |
| Anthropic (Claude) | ❌ not offered by Anthropic | ✅ `AnthropicLLM` |
| Google Gemini | ✅ `GeminiEmbeddings` | ✅ `GeminiLLM` |
| Local (sentence-transformers) | ✅ `LocalEmbeddings` | ❌ (no local LLM provider yet — see [Roadmap](ROADMAP.md)) |

## Configuration

Copy [`.env.example`](.env.example) to `.env` and fill in only the keys for the provider(s) you use. **Never commit your `.env` file** — it's already excluded in [`.gitignore`](.gitignore). Each provider class also accepts an `api_key` argument directly if you prefer not to use environment variables.

## Development

```bash
pip install -e ".[all,dev]"
pytest -v
```

The test suite runs fully offline: no network calls, no API keys required. It uses small fake embedding/LLM providers to verify the retrieval-and-generation logic, plus real PDF fixtures generated on the fly to verify text extraction.

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

## Roadmap

See [ROADMAP.md](ROADMAP.md).

## License

[MIT](LICENSE)
