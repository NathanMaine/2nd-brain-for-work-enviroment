# How each feature works

For each capability in the [README](../README.md#what-it-does): what happens when you use it,
which calls go to your organization's AI service and which run on your computer, and where the
limits are. Every statement here comes from the code; the file in each section is where to
check it.

## Where the AI service is used

| Feature | Embeddings | Rerank | Chat model | Runs on your computer |
| --- | --- | --- | --- | --- |
| [Ask](#ask) | 1 (the question, cached 5 min) | 1, if enabled | 1 (2 with `GUARDRAILS_JUDGE`) | context assembly, guardrails |
| [Search](#search) | 1 (the query) | 1, if enabled | none | keyword scoring, context layers |
| [Compare](#compare) | the topic, cached | 1 per side, if enabled | 1 | evidence selection |
| [Judge](#judge) | 1 (the claim or topic) | 1, if enabled | 1 | evidence selection |
| [Contradictions](#contradictions) | none at check time (stored vectors are reused) | none | up to 12 pairs, each retried once on bad JSON | pair selection |
| [Relationships](#relationships) | the topic, cached | 1 per side, if enabled | 1 per pair checked | topic finding, edge storage |
| [Communities and influence](#communities-and-influence) | none | none | none | all of it (networkx) |
| [Timeline](#timeline) | none | none | none | all of it |
| [Notes](#notes) | each chunk, once | none | up to 12 pairs if the contradiction check is on | file write, chunking |
| [Guardrails](#guardrails) | none | none | none by default; 1 with `GUARDRAILS_JUDGE` | all of it |

All indexing (files and notes) also embeds each chunk once. Call volume and cost are in
[API usage and cost](OPERATIONS.md#api-usage-and-cost). In every case a failed model call
degrades to "no result" or a visible error instead of an invented answer.

## Two stores underneath

| Store | Holds | Used for |
| --- | --- | --- |
| Qdrant (vector database) | Every chunk of text with its vector and details: entity (`creator`), title, source path, modified date | Ask, Search, Compare, Judge, Contradictions, Relationships |
| Knowledge graph (two Parquet files, analysed with networkx) | Entities, documents and the relationships between them, each with a confidence and dates | Contradictions, Relationships, Communities and influence, Timeline, and the graph context in Ask |

The folder layout decides the entities. `projects/alpha/plan.md` becomes the project `alpha`,
`people/jane.md` the person `jane`, and so on
([`entity_for`](../forge/ingest/folder_sync.py)). Compare, Judge and Search filters take those
names.

## Ask

*Code: [`forge/api/routes/proxy.py`](../forge/api/routes/proxy.py),
[`forge/layers/engine.py`](../forge/layers/engine.py),
[`forge/guardrails/rails.py`](../forge/guardrails/rails.py)*

Ask is the OpenAI-compatible endpoint `POST /v1/chat/completions` (also the dashboard chat).
Your chat client sends a normal question; the system retrieves, answers and checks.

1. **Input rails.** The last user message is checked for prompt-injection phrases (blocked with
   HTTP 403). The text is otherwise passed on as written ([Guardrails](#guardrails)).
2. **Retrieve.** One hybrid search for the cleaned question, top 12 passages (`CHAT_PASSAGES`)
   ([Search](#search) describes the pipeline).
3. **Build context.** The passages and a graph summary are assembled within a 4,000-token
   budget:
   - Layer 0: a fixed instruction to answer only from the context and cite names.
   - Layer 1: graph context. The 5 most influential entities for the question (PageRank times
     the number of their relationships that match the topic) and up to 3 active
     contradictions. The lookup runs for the whole question and for each of its keywords, so "When is the Alpha
     go-live?" also matches entities connected to "alpha".
   - Layer 2: the retrieved passages.
4. **Generate.** This context is added as a system message and the request goes to your chat
   model. `X-NeuralForge-Bypass: true` skips the rails, retrieval and context (steps 1 to 3 and 5)
   and forwards the request unchanged. If the embedding server or vector database is down,
   the request fails with 503 instead of being answered without your documents.
5. **Output rails.** The answer gets a `[Sources]` list of the documents the passages came from (one line per document, by path; a document a newer version replaced is marked `(superseded)`, see [VERSION_AWARENESS.md](VERSION_AWARENESS.md)), a note for any
   unverifiable cited names, and, if enabled, a groundedness check.
6. The response carries a `neuralforge_provenance` block: entities referenced and, per source,
   the title, path, chunk id and rerank score.

Limits: the answer is only as good as the retrieved passages and the chat model. Streamed
responses get steps 1 to 3 but not step 5, because the full text is not available until the
stream ends. The model is told to use only the context; nothing stops a model from ignoring it,
which is what the optional groundedness check is for.

## Search

*Code: [`forge/core/retrieval.py`](../forge/core/retrieval.py),
[`forge/api/routes/search.py`](../forge/api/routes/search.py)*

`GET /api/search?q=...` runs one hybrid retrieval that every other feature also uses:

1. **Embed the query** with your embedding model (one call; the result is cached for
   `EMBED_CACHE_TTL`, 300 seconds by default, so the same text is not embedded twice).
2. **Vector search.** Qdrant returns the nearest chunks by cosine similarity, `3 x limit`
   candidates (at least 20), optionally limited to one entity with `expert=`.
3. **Keyword blend.** Words in the query are reduced to keywords (stop words and words under
   the minimum length removed). The candidates are scored with BM25 and combined with the
   vector score: 70% vector, 30% keyword, each scaled 0 to 1 first. This catches exact terms
   such as a ticket number or a name that vector similarity alone ranks low.
4. **Rerank (optional).** If `RERANK_ENABLED=true`, your rerank model rescores the candidates
   against the query and the list is re-sorted by that score. If reranking is disabled or the
   call fails, the blended order is kept. With `RERANK_BACKEND=judge` this step is done by your
   chat model instead (search and chat only): the search takes `JUDGE_CANDIDATES` (100) candidates,
   drops old versions, and the model rates the first `JUDGE_MAX_PASSAGES` (30) current passages
   0 to 9 for how well each answers the question. Passages are ordered by the whole-number
   score, ties keep the blended order, and a rating failure keeps the blended order.
5. **Return** the top `limit` chunks, plus the layered context text described in
   [Ask](#ask).

If the embedding call fails, the search reports an error instead of an empty result, so an
outage is not mistaken for "nothing found".

## Compare

*Code: `compare_entities` in [`forge/graph/analysis.py`](../forge/graph/analysis.py)*

`POST /api/compare` with two entity names and a topic (MCP: `compare_experts`).

1. For each entity, run the hybrid search for the topic limited to that entity: 4 passages
   each.
2. Label the passages A1 to A4 and B1 to B4, each shortened to 900 characters, and send both
   sets to the chat model in one request with the instruction to use only those excerpts and
   cite labels.
3. The model returns JSON: a relationship (`agrees`, `disagrees`, `extends`, `unrelated`), a
   confidence, a summary, agreement points and disagreements (what A says, what B says,
   cited labels).
4. The labels are mapped back to real documents, so every disagreement carries the title,
   path and chunk id of its source.
5. With `persist: true` and confidence of at least `DISCOVERY_CONFIDENCE_FLOOR` (0.6), the
   verdict is stored as a graph edge between the two entities.

If either entity has no passages on the topic, the response says which one, without calling
the model. Limits: the verdict rests on at most 4 passages per side, so it describes what
those passages say, not everything either entity has written.

## Judge

*Code: `judge_claim` and `judge_against_chunks` in
[`forge/graph/analysis.py`](../forge/graph/analysis.py)*

`POST /api/judge` with a statement (MCP: `judge_claim`).

1. Retrieve up to 6 passages with the hybrid search, for the statement itself or for `topic`
   if given, optionally limited to one entity.
2. If nothing is found, the verdict is `insufficient` and the model is not called.
3. Otherwise the passages (labelled S1, S2...) and the statement go to the chat model in one
   request. The rules in the prompt: `supported` means the evidence states or directly implies
   it, `contradicted` means some evidence states something incompatible, anything else is
   `insufficient`.
4. The response has the verdict, a confidence, a short explanation, and the supporting and
   contradicting passages mapped back to titles and paths.

The same function backs the optional groundedness check on Ask answers. Limits: "not covered"
means "not found in the 6 retrieved passages", which can differ from "not in any document".

## Contradictions

*Code: `check_document_contradictions`, `scan_contradictions` and `_check_pair` in
[`forge/graph/analysis.py`](../forge/graph/analysis.py)*

Detection runs automatically whenever a document is added or changes (folder sync or a note),
if `CONTRADICTION_CHECK_ON_INGEST=true`.

1. Take the first `CONTRADICTION_MAX_CHUNKS` (8) chunks of the new or changed document, using the vectors already stored.
2. For each, find the 4 most similar chunks from other documents (`CONTRADICTION_NEIGHBORS`),
   without reranking. Pairs with similarity under 0.55 are dropped, and so are pairs whose text is
   identical apart from the title line (a copy or another format of the same file cannot conflict).
   Pairs are also dropped when either file is an older version or sits in an archive folder (see
   [Version awareness](VERSION_AWARENESS.md)): an old version disagreeing with the current one is the
   version history, not a conflict. A file that is itself old is not checked at all. When a document is edited, the re-check of its old conflicts follows the same rule: one with an older version or an archived file is retired, not asked about again.
3. Keep the 12 most similar pairs. This cap bounds the cost.
4. For each pair, ask the chat model whether the two passages make incompatible claims about
   the same subject, such as different dates, owners, numbers, designs or decisions. The prompt
   states that different topics, added detail or different emphasis are not conflicts. A reply
   that is not valid JSON is retried once.
5. A conflict with confidence of at least 0.6 becomes a `contradicts` edge between the two
   document nodes. The edge stores both claims, both chunk ids, the subject, and which document
   is newer by modified date. The same conflict on the same pair is not stored twice.

`POST /api/contradictions/scan` (MCP: `scan_contradictions`) runs steps 4 and 5 on demand
for the top passages on a topic. `GET /api/graph/contradictions` lists the stored conflicts;
when the same two nodes also agree on another topic, both are shown together.

Limits: only passages that are similar enough (0.55 or more) are compared, so a conflict
between passages worded very differently can be missed. Only the first `CONTRADICTION_MAX_CHUNKS` passages
(8 by default) of a long document are checked, so a conflict later in a long file can be missed. Whether two claims truly conflict is the chat model's
judgement; the stored evidence lets you check it.

## Relationships

*Code: [`forge/graph/discovery.py`](../forge/graph/discovery.py),
[`forge/workers/discovery_worker.py`](../forge/workers/discovery_worker.py)*

A background job runs every `DISCOVERY_INTERVAL_HOURS` (6).

1. Take a random sample of `DISCOVERY_PAIRS_PER_RUN` (20) entity pairs; a different sample
   each run.
2. Find a topic both entities have documents about: identical titles first, then shared title
   keywords of 4 or more letters. Pairs with no shared topic are skipped.
3. Retrieve each entity's top 3 passages on the first shared topic.
4. Ask the chat model to classify the pair as `agrees`, `disagrees`, `extends` or
   `unrelated`, with a confidence and a one-line summary.
5. Below confidence 0.6, or `unrelated`, nothing is stored. Otherwise the result becomes an
   edge: `agrees_with`, `contradicts` or `derived_from`, with the chunk ids as evidence and the
   topic and summary as metadata.

Limits: each run examines at most 20 pairs and one topic per pair, so a large organization is
covered gradually over many runs, not at once. The same classification is available on demand
through [Compare](#compare).

## Communities and influence

*Code: [`forge/graph/engine.py`](../forge/graph/engine.py) (`pagerank`, `find_communities`,
`expert_authority`)*

No AI calls. These are graph algorithms (networkx) over the active edges, run in the API
container.

- **Influence on a topic** (`GET /api/graph/rankings?topic=`; MCP: `find_experts_for`):
  `pagerank(entity) x (number of the entity's active relationships that match the topic)`.
  PageRank is the standard directed measure: a node scores higher when high-scoring nodes
  point to it. A relationship matches when the entity at the other end has the topic in its
  name, or the relationship's topic or summary contains it. Ranked types: person, team,
  project, system, product, customer. Entities with no matching relationship are not listed.
- **PageRank** (`GET /api/graph/pagerank`): the raw score for every node.
- **Communities** (`GET /api/graph/communities`; MCP: `communities`): Louvain community
  detection on the undirected graph with a fixed seed, so the same graph gives the same
  groups. Entities and documents that are more connected to each other than to the rest end up
  together.

Limits: the results are only as rich as the graph. Folder-owned documents give every entity
`covers` edges, but relationships between entities appear only after Relationships and
Contradictions have found them (or after you add them through the API or MCP), so on a new
install the rankings are thin until the first discovery runs.
[Details and timings](GRAPH_ALGORITHMS.md).

## Timeline

*Code: `timeline`, `find_changes_since` and `get_graph_as_of` in
[`forge/graph/engine.py`](../forge/graph/engine.py)*

No AI calls. Every relationship stored in the graph carries `created_at`, `valid_from` and,
once it stops being true, `valid_to`.

- **What changed since a date** (`GET /api/graph/timeline?since=`; MCP: `graph_timeline`):
  relationships dated on or after the date, optionally limited to those touching entities
  whose name contains a topic. By default (`basis=document`) a relationship that touches
  documents is dated by the newest modified date of those documents, so a file last edited in
  November is not a December change just because it was indexed in December, and a conflict
  between a 2024 and a 2026 document is a 2026 event. Relationships between entities only are
  dated by when they were recorded. Each result carries `event_date` and `date_source`
  (`document` or `recorded`). `basis=recorded` dates every relationship by when it was
  created. Folder sync keeps each document's modified date current, edited files included.
- **State on a date** (`GET /api/graph/traverse?as_of=`): only relationships valid on that
  date.
- **Expiry.** When a file disappears from the folder, folder sync sets `valid_to` on its edges.
  When a file's text changes, it does the same for the contradictions detected on the old
  text, once a check of the new text has completed. Expired edges leave current analysis but stay in the history. `expire_edge` does the
  same by hand.

Limits: a document's date is its file's modified time, which a copy or download can reset;
documents without a usable date, and relationships between entities, are dated when the system
recorded them. Dates with a time zone and plain dates are compared as UTC.

## Notes

*Code: [`forge/ingest/notes.py`](../forge/ingest/notes.py)*

`POST /api/ingest/note` (MCP: `add_knowledge`), with the text, the entity it is about and its
type.

1. The note is written as a Markdown file under `data/notes/<entity>/<timestamp>-<title>.md`,
   with front matter (entity, type, title, created time). The file is the durable copy: it
   survives a rebuild of the vector database.
2. The text (redacted first only if `PII_REDACTION=true`) is split into chunks of about
   `CHUNK_SIZE` characters with `CHUNK_OVERLAP` overlap, each prefixed with the title and
   entity, embedded, and stored in Qdrant under the entity name.
3. The graph is updated: the entity node, a document node, and an `entity --covers--> document`
   edge.
4. If the contradiction check is on, it runs as described in
   [Contradictions](#contradictions) and any conflicts are returned in the response.
5. A progress event is published for the dashboard.

Because steps 2 to 4 happen before the call returns, the note is searchable immediately. If
embedding or the Qdrant write fails, the response says `stored: false`.

## Guardrails

*Code: [`forge/guardrails/rails.py`](../forge/guardrails/rails.py),
[`forge/guardrails/actions.py`](../forge/guardrails/actions.py),
[`forge/ingest/pii_scrubber.py`](../forge/ingest/pii_scrubber.py)*

Guardrails are rules run by the application itself (regular expressions and graph lookups), not
a separate AI model. Controlled by `GUARDRAILS_ENABLED` (default on).

| Stage | Rail | How |
| --- | --- | --- |
| Before indexing | PII redaction (off by default) | With `PII_REDACTION=true`, regular expressions replace SSNs, email addresses, phone, card and IP numbers with `[REDACTED]` before embedding |
| Question in | Prompt-injection block | A short list of phrases such as "ignore previous instructions" or "reveal your system prompt" returns HTTP 403 |
| Question in | PII redaction (off by default) | With `PII_REDACTION=true`, the same patterns are redacted from every chat message |
| Answer out | Attribution check | Names the answer cites as sources ("According to X") must exist as nodes in the graph; unknown names get a visible note |
| Answer out | Groundedness check (off by default) | `GUARDRAILS_JUDGE=true` runs [Judge](#judge) on the answer against the retrieved passages and appends the verdict if it is contradicted or unsupported |
| Answer out | Sources | A `[Sources]` list: one line per source document, by its path in the knowledge folder (`expert: title` when a passage has no path). Added with guardrails off and on streamed answers too |

Output rails add notes and a sources list; they do not block or rewrite an answer.

Limits: these are pattern rules. The injection list is deliberately narrow, to avoid blocking
real work, so it stops common phrasings, not every attack. Redaction is off by default; when on,
its patterns match common US formats and will not catch, for example, a name or an address. Output
rails are not applied to streamed responses.
