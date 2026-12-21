# Contributing

Changes are welcome through pull requests to this repository.

## Workflow

1. Create a branch: `git checkout -b <type>/<short-name>` (for example `fix/sync-deletes`).
2. Make the change with tests.
3. Run the suite and, if you have the models installed, the smoke test:

   ```bash
   ruff check .
   python -m pytest -q
   python3 scripts/smoke_test.py
   ```

4. Update the documentation in the same pull request (see below).
5. Open a pull request describing what changed, why, and how it was verified.

## Development setup

No models, AI service access or Docker are needed for development; the test suite simulates them.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt ruff==0.17.6
ruff check .
python -m pytest -q
```

To run the API directly against running model servers and Qdrant (publish Qdrant first, it is
closed by default):

```bash
docker compose -f docker-compose.yml -f docker-compose.qdrant-port.yml up -d qdrant
QDRANT_URL=http://127.0.0.1:6333 LLM_URL=http://127.0.0.1:8080 \
EMBED_URL=http://127.0.0.1:8081 RERANK_URL=http://127.0.0.1:8082 \
KNOWLEDGE_DIR=$HOME/Knowledge uvicorn forge.api.main:app --port 8091
```

## Standards

- Python 3.12 for the application; `examples/kb.py` and `scripts/smoke_test.py` must also run
  on the macOS system Python (3.9), standard library only.
- `ruff check .` must pass (rules in `pyproject.toml`). CI runs it and the full test suite on every
  push to `main` and on pull requests. A handler that must catch broad `Exception` carries
  `# noqa: BLE001 - reason`.
- Follow the patterns of the surrounding code; type hints on public functions.
- Every behaviour change gets a test. Tests must not contact real services: use
  `tests/fakes.py`, `httpx.MockTransport` or mocks.
- Dependencies are pinned to exact versions in `requirements.txt`.
- No content, credentials or personal data in the repository. `.env` (which holds `AI_API_KEY`),
  `data/` and model files are ignored by git. Never put a real key, URL of a private service or
  document text in tests, docs, issues or pull requests; use placeholders such as
  `https://ai.example.com`.

## Documentation is part of the change

`tests/test_docs.py` fails when:

| You add | Document it in |
| --- | --- |
| an HTTP route | [docs/API_REFERENCE.md](docs/API_REFERENCE.md) |
| an environment variable | [docs/CONFIGURATION.md](docs/CONFIGURATION.md) |
| an MCP tool (declare it once with `@tool` in `forge/mcp/tools.py`) | [docs/MCP_TOOLS.md](docs/MCP_TOOLS.md) |
| an `examples/kb.py` command | [docs/USER_GUIDE.md](docs/USER_GUIDE.md) |
| a `scripts/models.sh` command | [docs/OPERATIONS.md](docs/OPERATIONS.md) or [docs/SETUP.md](docs/SETUP.md) |
| a node or edge type | [docs/GRAPH_ALGORITHMS.md](docs/GRAPH_ALGORITHMS.md) |

It also checks that every relative link in the documentation resolves. Record user-visible
changes in [CHANGELOG.md](CHANGELOG.md).

## Code map

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#modules).
