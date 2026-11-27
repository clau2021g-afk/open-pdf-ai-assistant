# Examples

## `basic_usage.py`

Ingests the included sample PDF (`sample_docs/sample_policy.pdf`, a tiny
fictional refund/warranty policy with real extractable text) and asks
it two questions, using free local embeddings and an LLM provider of
your choice.

```bash
pip install "open-pdf-ai-assistant[local,openai]"
export OPENAI_API_KEY=sk-...
python examples/basic_usage.py

# or, to use a different provider:
pip install "open-pdf-ai-assistant[local,anthropic]"
export ANTHROPIC_API_KEY=sk-ant-...
PDFAI_LLM=anthropic python examples/basic_usage.py
```

## CLI equivalent

The same thing from the command line, no Python code required:

```bash
pip install "open-pdf-ai-assistant[local,openai]"
export OPENAI_API_KEY=sk-...
pdfai ask examples/sample_docs/sample_policy.pdf \
    "How many days does the warranty last?" \
    --embedder local --llm openai
```
