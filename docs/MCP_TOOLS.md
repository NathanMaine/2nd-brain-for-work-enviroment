# MCP tools

The MCP server lets AI tools (Claude Code and other MCP clients that support the HTTP
transport) search, analyse and add knowledge.

| Item | Value |
| --- | --- |
| Endpoint | `http://127.0.0.1:8090/mcp` |
| Transport | Streamable HTTP, JSON responses |
| Protocol versions | `2025-06-18`, `2025-03-26`, `2024-11-05` |
| Capabilities | tools |
| Auth | `Authorization: Bearer <FORGE_API_TOKEN>` when a token is configured |

Claude Code:

```bash
claude mcp add --transport http neuralforge http://127.0.0.1:8090/mcp
# with a token:
claude mcp add --transport http neuralforge http://127.0.0.1:8090/mcp --header "Authorization: Bearer <token>"
```

Every tool returns one text content item containing JSON. Tool exceptions return
`isError: true` with the message; unknown tools or bad arguments return a JSON-RPC error.
Required parameters are marked *.

## Knowledge and search

| Tool | Parameters | Returns |
| --- | --- | --- |
| `search_experts` | `query`*, `limit` (10), `expert` | Hybrid search results (same fields as `GET /api/search`), or `error` if embeddings are unavailable |
| `get_context` | `query`*, `max_tokens` (4000), `expert` | Layered context ready for a prompt: `context`, `total_tokens`, `layers_used`, `experts_referenced` |
| `list_experts` | none | Person (`expert`) nodes: `id`, `name` |
| `stats` | none | Graph statistics |

## Analysis

| Tool | Parameters | Returns |
| --- | --- | --- |
| `compare_experts` | `a`*, `b`*, `topic`*, `persist` (false) | Relationship, confidence, agreements, disagreements with citations, evidence from both sides |
| `review_question` | `question`* | Review mode: draft, three searches, compare source groups, challenge, revise; returns the answer, confidence, steps and sources. Up to 7 model calls ([REVIEW_MODE.md](REVIEW_MODE.md)) |
| `judge_claim` | `claim`*, `topic`, `expert` | `supported`, `contradicted` or `insufficient`, with cited evidence |
| `scan_contradictions` | `topic`*, `limit` (12) | Conflicting claims between documents (stored in the graph) |
| `find_contradictions` | `topic` | Recorded contradictions |
| `find_experts_for` | `topic`* | Entities ranked by authority on the topic |
| `pagerank` | none | Every node's PageRank score, highest first |
| `communities` | none | Louvain communities as node ids (`communities`) and as `{id, name, type}` (`members`) |
| `shortest_path` | `source_id`*, `target_id`* | Node ids on the shortest path, `length`, `found` |
| `traverse_graph` | `node_id`*, `depth` (2) | Nodes and edges within `depth` hops |
| `query_graph` | `query`*, `node_type`, `limit` (20) | Nodes whose name contains `query` |
| `graph_timeline` | `since`* (ISO date), `topic`, `basis` (`document` default, or `recorded`) | Relationships that changed since the date, dated by their documents' modified dates |

## Adding knowledge

| Tool | Parameters | Returns |
| --- | --- | --- |
| `add_knowledge` | `text`*, `entity`*, `entity_type` (`concept`), `title` | Stored note path, chunks, any contradictions found |
| `sync_knowledge` | none | Folder sync summary |
| `add_node` | `name`*, `node_type`*, `description` | The created node |
| `add_edge` | `source_id`*, `target_id`*, `edge_type`*, `weight` (1.0), `confidence` (1.0) | The created edge |
| `update_edge` | `edge_id`*, `weight`, `confidence` | The updated edge |
| `expire_edge` | `edge_id`* | The edge with `valid_to` set (kept for history) |
| `auto_capture_status` | none | Auto-capture counters |

`entity_type` and `node_type` values: `expert`, `concept`, `technique`, `tool`, `dataset`,
`model`, `paper`, `institution`, `project`, `system`, `decision`, `team`, `customer`,
`product`, `document`. Edge types: [GRAPH_ALGORITHMS.md](GRAPH_ALGORITHMS.md#edge-types).

## Example prompts for an AI tool

| You say | Tool used |
| --- | --- |
| "What do we know about the Alpha go-live?" | `get_context` or `search_experts` |
| "Save this: Alpha go-live moved to September, blocked on gizmo API." | `add_knowledge` |
| "Do the data team and Alpha agree on rate limits?" | `compare_experts` |
| "Is it true that gadget moves to the event bus in Q3?" | `judge_claim` |
| "Are there conflicting statements about the Alpha cutover?" | `scan_contradictions` |
| "Who knows the most about gadget?" | `find_experts_for` |
| "What changed since September 1?" | `graph_timeline` |
