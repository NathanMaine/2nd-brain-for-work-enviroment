# Ingestion guide

Every path ends the same way: chunking, embedding with Qwen3-Embedding,
storage in Qdrant, and (for the folder and notes) links in the graph.

| Path | Use it for | Trigger | Tracked for updates? |
| --- | --- | --- | --- |
| Knowledge folder | Your curated documents (OneDrive/SharePoint synced) | automatic every 15 min; `POST /api/ingest/folder/sync`; MCP `sync_knowledge`; `kb.py sync` | Yes: changes re-index, deletions remove |
| Notes | Updates, decisions, meeting takeaways from your AI tools | `POST /api/ingest/note`; MCP `add_knowledge`; `kb.py note` | Each note is a new document |
| Document upload | One-off files outside the folder | `POST /api/ingest/documents`; `kb.py upload` | No: re-uploading duplicates |
| Conversations | Exported chats (Claude, ChatGPT, Slack, JSONL, Markdown) | `POST /api/ingest/conversations` | No |
| Auto-capture | Messages pushed by a client hook | `POST /api/ingest/auto-capture` | No |
| Blog scraping | Public blogs (outbound internet requests) | `POST /api/ingest/blog`, or daily at 02:00; both only with `SCRAPE_ENABLED=true` | No |

Content is indexed as written. With `PII_REDACTION=true`, every path redacts personal data
first ([patterns](SECURITY.md#pii-redaction)). Folder syncs that change
something, notes, uploads, conversations and blog scrapes publish an `ingest_complete` event
that refreshes the dashboard.

## Knowledge folder

Mounted read-only at `/data/knowledge` from `KNOWLEDGE_HOST_DIR` (default `~/Knowledge`).

### Entity mapping

| Path | Entity | Node type |
| --- | --- | --- |
| `projects/alpha/plan.md` | `alpha` | project |
| `people/sample-person.md` or `people/sample-person/1on1.md` | `sample-person` | expert |
| `teams/<x>/...`, `systems/<x>/...`, `customers/<x>/...`, `products/<x>/...` | `<x>` | team / system / customer / product |
| `decisions/<anything>` | `decisions` | decision |
| `<other>/...` | `<other>` | concept |
| file at the root | `general` | concept |

Folder names are case-insensitive (`Projects/` works).

### Incremental behaviour

- Unchanged size and mtime: skipped without reading.
- Changed mtime but the same SHA-256: skipped (for example a OneDrive re-download).
- Changed content: old chunks are deleted, then re-embedded. Contradictions detected on the
  old text are replaced once a contradiction check of the new text completes (ones it finds
  again are recorded afresh). If the check cannot run (chat model or Qdrant down, or
  `CONTRADICTION_CHECK_ON_INGEST=false`), the old ones stay. A check that failed is retried on
  later syncs, for new files too. Each old conflict is re-checked against the closest passages
  of the new text, in addition to the usual limited search.
- Deleted file: chunks removed, the document node's edges expired (history kept).
- Nothing is removed when the absence cannot be trusted: files under a folder or path that
  could not be read are kept, and an empty folder with indexed files is reported as an error
  (often an unmounted share or a wrong `KNOWLEDGE_HOST_DIR`). To really remove everything,
  leave one supported file in the folder and sync again.
- If Qdrant cannot delete a file's old chunks, the file stays pending and is retried.
- Skipped: hidden files and folders, `node_modules` folders, Office lock files (`~$*`), zero-byte files (includes OneDrive
  online-only placeholders), unsupported extensions.
- One unreadable file is reported in `errors` and does not stop the run.
- Version tags in file names (`Proposal_v1.10.docx`, `Proposal_v1.12.docx`) are linked after each sync: the
  newer document gets a `supersedes` edge to the older one. See [VERSION_AWARENESS.md](VERSION_AWARENESS.md).

State: `data/knowledge_manifest.json`. Last run: `GET /api/ingest/folder/status`.

### Formats

| Extension | Extraction |
| --- | --- |
| `.md` `.txt` | as-is |
| `.pdf` | PyMuPDF text per page (no OCR; scanned PDFs yield nothing) |
| `.docx` | paragraphs and tables in document order, headings as `##`, rows as `a \| b`; includes tracked insertions, content controls and text boxes; headers, footers and footnotes are not read |
| `.pptx` | per slide: title, text boxes, tables, speaker notes |
| `.xlsx` | per sheet: rows as `Header: value; ...` (formula cells use cached values; every row is read) |
| `.html` | trafilatura main-text extraction |
| `.csv` | a `Columns:` line, then `Row N: header: value \| ...` per row |

## Chunking

Every path uses fixed-size character windows: `CHUNK_SIZE=1200`, `CHUNK_OVERLAP=150`.
Folder files and notes also prefix each chunk with `<title> (<entity>)` so it stands on its
own in retrieval and in answers.

## Blog sources

`POST /api/ingest/sources` stores sources in `forge/ingest/sources.json` inside the container.
They are lost when the image is rebuilt (`docker compose up --build`); keep your own list.

## Notes

```bash
curl -s -X POST 127.0.0.1:8090/api/ingest/note -H 'content-type: application/json' -d '{
  "entity": "alpha", "entity_type": "project",
  "title": "Go-live update",
  "text": "Go-live slipped to September; waiting on the gizmo API."
}'
```

Each note is saved as `data/notes/<entity>/<timestamp>-<title>.md`, indexed immediately, and
checked for contradictions against existing knowledge. The response lists any conflicts found.
