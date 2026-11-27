# Roadmap

This reflects current intent, not commitments or dates. Contributions
toward any of these are very welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

## Near term

- [ ] Local LLM provider (e.g. via [Ollama](https://ollama.com/) or
      `llama-cpp-python`) so the full pipeline — embeddings *and*
      answer generation — can run with zero API keys and zero cost.
- [ ] Persist an index to disk (`assistant.save(path)` /
      `PDFAssistant.load(path)`) so you don't have to re-embed a PDF
      every time you run the CLI.
- [ ] Source citations in answers (which chunk / page a claim came
      from), not just the raw answer text.
- [ ] `pip install`-able OCR fallback for scanned PDFs with no text
      layer (current behavior: empty string per page, documented, not
      silently wrong).

## Medium term

- [ ] Optional FAISS-backed vector store for larger document
      collections, behind the same `add`/`search` interface as
      `InMemoryVectorStore`.
- [ ] Batch ingestion CLI command for a whole folder of PDFs at once.
- [ ] Cohere and Mistral provider implementations.
- [ ] Streaming answers (token-by-token) for the LLM providers that
      support it.

## Exploratory / under discussion

- [ ] Simple web UI (a thin wrapper, not a new framework) for
      non-technical users to upload a PDF and ask questions.
- [ ] Multi-document conversation memory (follow-up questions that
      reference earlier answers in the same session).

Have an idea not listed here? Open an issue — this list is driven by
what people actually want to use this for.
