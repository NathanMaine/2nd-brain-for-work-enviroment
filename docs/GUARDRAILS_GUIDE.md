# Guardrails

Rails run natively in `forge/guardrails/rails.py` (no external guardrail service). Upstream
NeuralForge used NeMo Guardrails, which depends on NVIDIA infrastructure. Rails apply to the
chat endpoint (`/v1/chat/completions`). PII redaction is off by default (below).

## Input rails

| Rail | Behaviour |
| --- | --- |
| Prompt injection | Narrow phrase patterns ("ignore previous instructions", "reveal your system prompt", "developer mode"...) block the request with HTTP 403. Deliberately narrow so ordinary questions are not blocked. |
| PII scrub (only with `PII_REDACTION=true`) | SSNs, emails, phone, card and IP numbers are replaced with `[REDACTED]` in every message of the request, including content parts, before retrieval and generation. |

There is no topic-relevance rail. Blocking "off-topic" questions is counterproductive for a
general work knowledge base.

## Output rails

Output rails annotate. They never block.

| Rail | Behaviour |
| --- | --- |
| Attribution | Names cited as sources ("According to X", "X recommends") must exist as graph nodes. Unknown names are listed in a visible note. Sentence-initial words ("The", "This team") are ignored. |
| Groundedness judge | `GUARDRAILS_JUDGE=true` adds one LLM call that judges the answer against the retrieved chunks and appends the verdict if the answer is contradicted or unsupported. Off by default (latency). |
| Provenance | Appends a `[Sources]` list: one line per source document (its path in the knowledge folder). Added even when guardrails are off, and as a last chunk on streamed answers. The JSON response also has `neuralforge_provenance.sources` with chunk ids and rerank scores. |

Streaming responses get the input rails and context injection. Output rails need the full
text, so they are not applied to streams.

## Redaction

Off by default: content is stored and sent to the AI service as written. `PII_REDACTION=true`
redacts the same patterns on every ingestion path before embedding, and in chat messages.

## Configuration

| Var | Default |
| --- | --- |
| `GUARDRAILS_ENABLED` | `true` |
| `GUARDRAILS_JUDGE` | `false` |
| `PII_REDACTION` | `false` |
