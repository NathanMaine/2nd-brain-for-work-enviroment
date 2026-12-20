# Graph and analysis

The knowledge graph records entities, documents and how they relate. It is stored as two
Parquet files (`nodes.parquet`, `edges.parquet`) and analysed in memory with networkx.

## Node types

| Type | Created by | Meaning |
| --- | --- | --- |
| `expert` | `people/` folder, notes, API | A person (subject-matter expert, stakeholder) |
| `project` | `projects/` folder | A project or initiative |
| `team` | `teams/` folder | A team |
| `system` | `systems/` folder | A system, service or platform |
| `customer` | `customers/` folder | A customer or account |
| `product` | `products/` folder | A product |
| `decision` | `decisions/` folder | The decision log |
| `concept` | any other folder, notes, `BOOTSTRAP_CONCEPTS` | A topic |
| `document` | every indexed file or note | One source document |
| `technique`, `tool`, `dataset`, `model`, `paper`, `institution` | API or MCP only | Retained from upstream for manual use |

## Edge types

| Type | Created by | Meaning |
| --- | --- | --- |
| `covers` | folder sync, notes | entity --covers--> document it owns |
| `agrees_with` | discovery, compare (`persist`) | two entities say compatible things on a topic |
| `contradicts` | discovery, compare, contradiction detection | incompatible statements (between entities or documents) |
| `derived_from` | discovery, compare | one extends or builds on the other |
| `related_to` | API, MCP | generic relationship |
| `expert_in`, `authored_by`, `depends_on`, `alternative_to`, `recommends`, `preferred_over`, `incompatible_with`, `used_by`, `is_a`, `has_part`, `cites`, `funds` | API, MCP | available for manual modelling |
| `supersedes` | folder sync | newer file version to the older one (see [VERSION_AWARENESS.md](VERSION_AWARENESS.md)) |

Every edge has `weight`, `confidence` (0-1), `source` (`manual`, `auto-discovered`, `mined`),
`evidence` (chunk ids), free-form `metadata` (`topic`, `summary`, claims), `valid_from` and
`valid_to`. An edge with `valid_to` set is **expired**: kept for history, ignored by current
analysis.

## Relationship discovery

Every `DISCOVERY_INTERVAL_HOURS` (6), a background job:

1. Takes a random sample of `DISCOVERY_PAIRS_PER_RUN` (20) entity pairs.
2. Finds topics both have documents about: identical titles first, then shared title
   keywords (4+ letters, common words removed).
3. Retrieves each entity's top 3 passages on the first shared topic.
4. Asks the LLM to classify the pair: `agrees`, `disagrees`, `extends`, `unrelated`, with a
   confidence.
5. Stores `agrees_with`, `contradicts` or `derived_from` edges with confidence at least
   `DISCOVERY_CONFIDENCE_FLOOR` (0.6), the chunk ids as evidence, and the topic and summary
   as metadata. `unrelated` creates nothing.

The same classification runs on demand through `POST /api/compare` / `compare_experts`.

## Contradiction detection

Two sources of contradictions:

**Between documents (claim level).** When a document or note is added or changes:

1. Each of its first `CONTRADICTION_MAX_CHUNKS` (8) passages is compared with the `CONTRADICTION_NEIGHBORS` (4) most similar
   passages from other documents (cosine similarity at least 0.55). A pair whose text is identical
   apart from the title line is skipped, so copies do not use up the 12 model calls. So is a pair
   where either file is an older version or in an archive folder. Version tags written as `v1_4`
   are not recognised as versions, so those pairs are still checked. The re-check of a document's old
   conflicts, when it is edited, leaves out the same pairs.
2. Up to 12 of the most similar pairs are sent to the LLM, which decides whether they make
   incompatible claims about the same subject (dates, owners, numbers, designs, decisions).
   Added detail or different emphasis is not a conflict.
3. Conflicts with confidence at least 0.6 become `contradicts` edges between the two document
   nodes, with both chunk ids as evidence and the subject, both claims and which document is
   newer (by modified date) in the metadata. The same conflict is not recorded twice.

`POST /api/contradictions/scan` / `scan_contradictions` runs the same check on demand for the
top passages on a topic.

**Between entities.** `contradicts` edges from discovery or compare.

Listing (`GET /api/graph/contradictions`, `find_contradictions`) returns every active
`contradicts` or `incompatible_with` edge. When the same two nodes also have an active
`agrees_with` edge, the two are reported together (they agree on one topic and disagree on
another). A topic filter matches node names and edge `topic`/`summary` metadata.

## Influence ranking

`GET /api/graph/rankings?topic=`, `find_experts_for`:

```text
authority(entity, topic) = pagerank(entity) x (number of the entity's active edges that match the topic)
```

An edge matches when the node at its other end has the topic in its name, or the edge's
`topic`/`summary` metadata contains it. Ranked entity types: `expert`, `team`, `project`,
`system`, `product`, `customer`.

For chat answers, the ranking runs for the whole question and for each of its keywords, so
"When is the Alpha go-live?" matches entities connected to "alpha".

## PageRank

`GET /api/graph/pagerank`, `pagerank`. Standard directed PageRank over active edges: a node
scores higher when high-scoring nodes point to it. `covers` edges point from an entity to its
documents, so documents inherit weight from the entities that own them; relationship edges
(`agrees_with`, `contradicts`, `derived_from`...) point from one entity to another.

## Communities

`GET /api/graph/communities`, `communities`. Louvain community detection (networkx,
`seed=42`) on the undirected graph of active edges. Groups entities and documents that are
more connected to each other than to the rest, for example a project, its team, the
systems it touches and the documents they share.

## Traversal and paths

| Operation | Endpoint / tool | Behaviour |
| --- | --- | --- |
| Traversal | `GET /api/graph/traverse`, `traverse_graph` | Breadth-first from a node up to `depth` hops (1-10); optional edge-type filter. Includes expired edges unless an `as_of` date is given |
| Shortest path | `GET /api/graph/shortest-path`, `shortest_path` | Shortest directed path between two nodes over active edges |

## Time

| Operation | Endpoint / tool | Behaviour |
| --- | --- | --- |
| Timeline | `GET /api/graph/timeline?since=`, `graph_timeline` | Edges that changed since a date (dated by their documents' modified dates, or `basis=recorded`), optional topic filter |
| As-of view | `GET /api/graph/traverse?as_of=` | Only edges valid on that date |
| Expire | MCP `expire_edge`; folder sync on file deletion | Sets `valid_to`; the edge leaves current analysis but stays in history |

## Performance

networkx runs on the CPU. Measured on an Apple M3 Max with a random graph of 3,000 nodes and
10,000 edges: PageRank 0.09 s, Louvain
0.39 s, shortest path under 1 ms. Single run, networkx 3.6.1; timings vary with graph shape.
