---
name: Bug report
about: Something does not work as documented
title: ''
labels: 'bug'
assignees: ''
---

## What happened

## What you expected

## Steps to reproduce

1.
2.
3.

## Environment

- `AI_BACKEND` (`remote` or `local`):
- Computer and OS (and memory, for local models):
- Which AI service/gateway kind and OpenAI-compatible? (no URLs or keys):
- `llama-server --version` (local mode only):
- `docker compose version`:
- Output of `curl -s 127.0.0.1:8090/health`:
- Output of `python3 scripts/smoke_test.py`:

## Logs

Remove any document content, personal data, API keys and internal URLs before pasting.

```text
docker compose logs --tail 100 neuralforge
```
