# Golden questions

A golden question set is a list of questions whose answers you already know, kept in a file. Running it
against the platform measures what it retrieves and what it says, so a change (a new embedding model, a
different chunk size, version awareness, review mode) is judged by numbers instead of by feel. It answers
questions such as "did the latest proposal version come back, or an old one?" and "does review mode beat a
plain answer on decisions?".

Scoring is exact text matching. No model judges anything, so a run is repeatable and a pass cannot be argued.

## The question file

JSON Lines, one question per line. Blank lines and lines starting with `#` are skipped.

```json
{"id": "price-year-one", "category": "version", "question": "What is the first-year price?",
 "expected_sources": ["releases/v1.12/Proposal_v1.12.docx"], "expected_facts": ["$12,300"],
 "forbidden_sources": ["releases/v1.6/Proposal_v1.6.docx"], "forbidden_facts": ["$19,000"],
 "notes": "v1.6 carried the older figure"}
```

| Field | Meaning |
| --- | --- |
| `id` | Unique name; shown in reports |
| `question` | Asked exactly as written |
| `category` | `lookup` (one fact in one place), `version` (an old document says something different), `decision` (a "what should we do" question; the only category review mode runs on by default) |
| `expected_sources` | Paths, relative to the knowledge folder, written exactly as the index names them (no `./`, no `..`, same letter case; `verify` rejects anything else). Where the answer lives. A search "hits" when any of them is among the top results |
| `expected_facts` | Text that must appear (search: in the top passages; chat and review: in the answer). Case, quote style, dashes and spacing are ignored, `$225-$255 per month`, `$225-$255/mo` and `$225 to $255 a month` count as the same figure (money ranges and small number ranges such as `8-10` are read as "to"; "per" and a slash unit such as `/month`, `/mo`, `/yr` or `/hr` are read as "a month", "a year", "an hour"; dates are left alone). It must match as a whole token: `10` is not found in `100 hours`, and `45,000` is not found in `$145,000`. Write other wordings of one claim as alternatives separated by ` \| `, for example `"belong to you \| assigned to you"`: any one is enough. In `forbidden_facts` any one alternative counts as the old figure being stated |
| `forbidden_sources` | Older or wrong documents. Listing one in an answer's `[Sources]` without the `(superseded)` mark is counted |
| `forbidden_facts` | Text from those documents that must not appear in the answer as the current figure. An answer that quotes one and names it as old is not counted as a leak: the figure's own sentence says so (`earlier`, `previous`, `superseded`, `old`, `no longer`, `used to`, `replaced`, `outdated`, `history`), or it sits under a heading or a line ending in a colon that does. A version tag such as `v1.6` does not count as a label. One unlabelled mention is enough for a leak |
| `notes` | Free text |

At least one of `expected_sources` or `expected_facts` is required.

**Keep facts short and exact.** Search returns chunks, and a table can be split across lines or chunks, so a
long phrase may be present in the document and still not appear whole in one passage. Prefer `$10,000` to
`50 hours at $200 per hour: $10,000`.

## Check the set against the files first

```bash
python -m forge.eval.golden verify --set questions.jsonl --knowledge-dir "/path/to/folder"
```

`verify` opens the real files and reports a problem when a source does not exist or is not spelled exactly as the index names it, a source is both expected and forbidden, an expected fact is not in
any expected source, a forbidden fact is not in any forbidden source (so it would prove nothing), or a
forbidden fact is also in an expected source. It exits 1 on any problem. Fix the set before running it:
a wrong expectation otherwise looks like a platform failure.

## Run it

```bash
python -m forge.eval.golden run --set questions.jsonl --base-url http://127.0.0.1:8090 --mode search
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--mode` | `search` | `search` (top passages from `/api/search`, fast), `chat` (a normal answer from `/v1/chat/completions`), `review` (review mode, slow), or `all` |
| `-k` | `8` | How many top passages count as "the results" in search mode |
| `--review-categories` | `decision` | Which categories review mode runs on |
| `--timeout` | | Seconds to wait for each answer |
| `--out` | | Write the full per-question results as JSON |
| `--fail-under` | | Exit 1 if the search hit rate is below this (0 to 1), for use in a script. Needs `--mode search` or `all` (otherwise exit 2) |

If the instance requires a token, set `FORGE_API_TOKEN` in the environment.

## What the numbers mean

| Mode | Numbers |
| --- | --- |
| search | `hit rate` (an expected source is in the top k), `facts present` (every expected fact is in the top passages), `MRR` (how high the first expected source ranks; 1.0 is always first), and how often a forbidden source shows up |
| chat, review | fact rate (every expected fact in the answer), forbidden fact rate (an old figure stated as current; figures quoted but labelled as old are counted separately and are not a miss), source rate (an expected source is in the `[Sources]` list), and how often a superseded document is listed without its mark |

A question that errors (timeout, bad reply) counts as a miss and the error is shown. The exit code is 1 when any question
errored or when nothing was scored (for example `--mode review` on a set with no `decision` questions), so an outage or a
typo cannot look like a pass; it is 0 only for a run with no errors. Compare two runs by running the same set before and after a change.

## Client-confidential sets

A question file contains the client's real figures. Keep it out of the repository (for example
`~/.neuralforge/eval/<client>.jsonl`) and commit only a small example built from non-confidential text.
