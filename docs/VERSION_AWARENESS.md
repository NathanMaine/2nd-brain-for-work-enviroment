# Version awareness

A knowledge folder keeps every draft of a document, so a search can quote a price from a version
that no longer applies. Version awareness tells current documents from replaced ones, using only
the file path (no model call).

> **Important for folders that keep several versions.** A client folder can hold the same
> proposal as `v1.10`, `v1.11` and `v1.12`, in Word and PDF, plus an `archive/superseded/`
> folder. Without this feature a question such as "what is the price in the proposal?" can be answered
> from an old version. Any deployment on a folder like that should have it on (it always is) and
> should keep version tags in file names.

## What counts as superseded

1. **Archive folders.** A path with a directory named `superseded`, `archive`, `archived`,
   `deprecated` or `obsolete` (any capitalisation). There is no replacement link, because the
   replacement is unknown.
2. **Older versions.** Files whose names differ only by a `v1.2` style tag, dates and the
   extension form a family, whatever folder they are in. Every version except the highest is
   superseded by the next higher one (`v1.10` by `v1.11`, `v1.11` by `v1.12`). Versions compare
   as numbers, so `v1.9` is older than `v1.10`; `v2` equals `v2.0`. A date in the name
   (`2026-11-19`, `20261119`) is ignored. The Word and PDF copy of one version do not supersede
   each other.

Files without a version tag in the name are never detected. A word that merely contains `v` and
a digit (`dev1`, `avg2`) is not a tag.

## What changes

- **Search and chat.** Results from superseded documents are dropped when enough current ones
  match, and otherwise placed after the current ones. A question that names a version
  (`what did v1.4 say about the price?`) is asking for that version, so it is not demoted for
  that question.
- **What the chat model is shown.** In chat, passages are shown newest document first (superseded ones last, undated ones after dated ones) and each header carries `(modified: YYYY-MM-DD)`. A passage from the newest version of a document that exists in several versions is marked `[CURRENT VERSION: the newest of several versions]` and shown first, and the instruction tells the model that it is authoritative over notes that quote earlier figures. Which passages are chosen is still decided by relevance; only their order and labels change.
- **Notes that predate the current version.** When a passage from a current version is among the results, documents with no version tag (notes, registers, logs) whose modified date is earlier than that version's are labelled `[PREDATES THE CURRENT VERSION: may quote earlier figures]`, ordered after the current passages and dropped when enough other passages match, like superseded ones. They are not marked `(superseded)` in the source list, because nothing replaced them by name. A question that names a version (`v1.4`) turns this off, and web pages and undated documents are never flagged.
- **Source list.** Each superseded source in the `[Sources]` list ends with `(superseded)`, and
  each entry of `neuralforge_provenance.sources` has `"superseded": true` or `false`.
- **Graph.** After each folder sync, the newer version's document node gets a `supersedes` edge
  to the older one. Edges are kept in step: added when a version appears, expired when it no
  longer holds (the newer file was deleted, or a version appeared in between).

## Limits

- **Old figures can still reach the answer.** Notes, registers and change logs that quote an earlier figure are not versions of anything, so only the date rule above applies to them, and a model that sees several of them can follow them over the one current passage. On one client question set the chat answer still stated the v1.6 first-year price in 2 of 3 version questions after the current-version label and ordering were added (measured before the date rule; the date rule has not been measured live yet). Measure your own set with [golden questions](EVALUATION.md); a file's modified date can also mislead (a register re-saved after its content was written looks newer than the current proposal).

- Detection is by file name only. A final proposal named `Proposal_FINAL.docx` next to
  `Proposal_v1.12.docx` is not linked.
- Families match across folders, so two unrelated files that differ only by version tag (for
  example `notes_v1.md` in two clients' folders) are treated as versions of one document.
- A question that names a version (`v2`) un-demotes every superseded `v2` document of every
  family, not only the one being discussed. Only the `v1.4` form is recognised, not "version 1.4".
- Files uploaded through `/ingest` carry only their bare file name as source, so they are not
  matched against the knowledge folder's versions. Web addresses are never treated as archived.
- Contradiction checks and relationship discovery search through the same ranking, so they
  see fewer superseded passages whenever enough current ones match.
- Only links made by folder sync are kept in step; a `supersedes` edge added by hand through the
  API or MCP is left alone.
- Files named like parallel builds (`Plan_v1.4_pipeline.docx`) are a separate family from
  `Plan_v1.4.docx`.
