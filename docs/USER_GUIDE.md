# User guide

How to feed the knowledge base and use each feature. Examples use the command-line client
`examples/kb.py`. Every feature is also available through the
[REST API](API_REFERENCE.md), the [MCP tools](MCP_TOOLS.md) and, for questions, any
OpenAI-compatible chat client.

## Concepts

| Term | Meaning |
| --- | --- |
| Knowledge folder | The folder on your Mac that is indexed. Read-only to the system. |
| Entity | A project, person, team, system, customer, product, decision set or topic. Every document belongs to one entity, decided by its folder. |
| Chunk | A passage of about 1,200 characters. Documents are searched and cited at chunk level. |
| Graph | Entities, documents and the relationships between them, each with a start date and, once superseded, an end date. |
| Note | Text added directly through the API or an AI tool instead of the folder. |

## 1. Organize the knowledge folder

The first one or two folder levels decide the entity:

```text
Knowledge/
  projects/alpha/plan.md             -> entity "alpha"      (project)
  people/sample-person.md                 -> entity "sample-person"   (person)
  people/sample-person/1on1-notes.md      -> entity "sample-person"   (person)
  teams/data/charter.docx            -> entity "data"       (team)
  systems/gadget/design.pdf        -> entity "gadget"   (system)
  customers/customer-a/account-plan.pptx   -> entity "customer-a"       (customer)
  products/widget/pricing.xlsx       -> entity "widget"     (product)
  decisions/2026-04-01-event-bus.md  -> entity "decisions"  (decision)
  onboarding/checklist.md            -> entity "onboarding" (topic)
  readme.md                          -> entity "general"    (topic)
```

Guidelines:

- **Formats:** `.md .txt .pdf .docx .pptx .xlsx .html .csv`. Scanned PDFs without a text layer
  produce no text.
- **Names:** folder names become entity names exactly as written. Use one spelling per entity
  (`sample-person`, not sometimes `Sample Person`).
- **Dates:** put dates in decision and status file names or first lines. Contradiction checks
  use the file's modified date to report which claim is newer.
- **Updates:** edit or replace files freely. Changed files are re-indexed and removed files
  are removed from the index within 15 minutes, or immediately with `kb.py sync`. An empty
  or unreadable folder removes nothing; the sync reports an error instead.

## 2. Add notes from anywhere

Notes capture what is not in a document: meeting takeaways, decisions, status changes.

```bash
python3 examples/kb.py note alpha "Go-live slipped to September; waiting on gizmo API." --type project --title "Go-live update"
```

From an AI tool with MCP, ask it to save the note. It calls `add_knowledge`.

Each note is indexed immediately, linked to its entity in the graph, checked against existing
knowledge for contradictions, and stored as a Markdown file in the data volume.

Entity types: `expert` (person), `project`, `team`, `system`, `customer`, `product`,
`decision`, `concept` (topic, default).

## 3. Ask questions

```bash
python3 examples/kb.py ask "When is the Alpha go-live and what is it waiting on?"
```

Or use any OpenAI-compatible client pointed at `http://127.0.0.1:8090/v1`. For every
question the system:

1. blocks prompt-injection attempts,
2. retrieves the 8 most relevant chunks (vector search, keyword fusion, reranking),
3. adds graph context: who is most connected to the topic and any known contradictions,
4. generates the answer with the chat model (your organization's API, or the local model),
5. flags cited names that do not exist in the graph and appends a `[Sources]` list of the documents (their paths in your folder).

Send the header `X-NeuralForge-Bypass: true` to talk to the model without retrieval. For decisions and "what is the best way to ..." questions, send `X-NeuralForge-Review: true` (or use the dashboard's **Review a question** panel) to get a slower, checked answer: [REVIEW_MODE.md](REVIEW_MODE.md).

## 4. Search

```bash
python3 examples/kb.py search "event bus migration" --limit 5
python3 examples/kb.py search "rate limits" --expert gadget
```

Results show the entity, document title, source path and relevance score. The dashboard has
the same search box.

## 5. Compare two entities

```bash
python3 examples/kb.py compare alpha data "rate limits"
```

Returns the relationship (`agrees`, `disagrees`, `extends`, `unrelated`), a confidence
score, a summary, agreement points, disagreement points with citations (`A1` = first excerpt
from the first entity, `B2` = second excerpt from the second), and the excerpts themselves.
Add `--persist` to store the result as a graph relationship (only when confidence is at least
0.6).

## 6. Judge a statement

```bash
python3 examples/kb.py judge "The Alpha go-live is in May"
python3 examples/kb.py judge "Sample owns gadget" --expert sample-person
```

Verdicts:

| Verdict | Meaning |
| --- | --- |
| `supported` | The evidence states or directly implies it |
| `contradicted` | Some evidence states something incompatible |
| `insufficient` | The knowledge base does not cover it |
| `null` with `error` | The embedding or LLM server was unavailable; no judgement was made |

Supporting and contradicting evidence is cited as `S1`, `S2`...

## 7. Find contradictions

Contradictions are found automatically when a document or note is added or changes. To
list them:

```bash
python3 examples/kb.py contradictions
python3 examples/kb.py contradictions --topic go-live
```

To scan a topic now across all documents:

```bash
python3 examples/kb.py scan "alpha go-live"
```

Each finding names both documents, both claims, their modified dates and which is newer.
Findings are judged by the LLM. Verify them before acting on them.

## 8. Communities, influence and relationships

```bash
python3 examples/kb.py communities       # clusters of related entities
python3 examples/kb.py rankings gadget  # entities with the most weight on "gadget"
```

Relationships between entities are discovered by a background job every 6 hours. How each
algorithm works: [GRAPH_ALGORITHMS.md](GRAPH_ALGORITHMS.md).

## 9. What changed

```bash
curl -s "127.0.0.1:8090/api/graph/timeline?since=2026-09-01" | python3 -m json.tool
```

Lists relationships created since the date, optionally filtered with `&topic=`.

## 10. Dashboard

<http://127.0.0.1:8090> shows service status, counts of graph nodes, relationships and
indexed chunks, node types, a person list with connections, and a search box. It refreshes
when ingestion events arrive. If an API token is configured, the dashboard asks for it once
per browser session.

## 11. Check status

```bash
python3 examples/kb.py health
```

Prints `/health`: `healthy`, or `degraded` with the failing parts listed. Troubleshooting:
[OPERATIONS.md](OPERATIONS.md#troubleshooting).

## 12. Upload a single file

For a file you do not want in the folder:

```bash
python3 examples/kb.py upload ./vendor-proposal.pdf --creator customer-a
```

Uploaded files are not tracked by folder sync. Re-uploading creates duplicate chunks.
