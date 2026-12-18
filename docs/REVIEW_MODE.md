# Review mode

Review mode answers a question the way a careful analyst would: it drafts an answer, searches from
three angles, compares what each group of sources says, challenges its own draft, and only then
gives the answer. It is **off by default**. A normal chat answer is one search and one model call;
a review is up to seven model calls and four searches, so it is slower and costs more. Use it for
decisions and "what is the best way to ..." questions, not for lookups ("what is the hardware list").

## Turning it on

| Where | How |
| --- | --- |
| Dashboard | The **Review a question** panel under the search box |
| Chat API | Send the header `X-NeuralForge-Review: true` to `POST /v1/chat/completions` (`X-NeuralForge-Bypass` wins if both are sent) |
| REST | `POST /api/review` with `{"question": "..."}` ([API_REFERENCE.md](API_REFERENCE.md)) |
| MCP | The `review_question` tool ([MCP_TOOLS.md](MCP_TOOLS.md)) |

Only the last user message is reviewed; earlier turns are not used.

## The six steps

| Step | What happens | Model call |
| --- | --- | --- |
| 1. draft | Search once (8 passages) and write a short answer | yes |
| 2. angles | The model proposes one search query each for the approach, the alternatives and the risks; each is searched (6 passages). If its reply is unusable, default queries are used and marked as such | yes |
| 3. positions | Passages are grouped by source group and the model states what each group says, citing passages | yes |
| 4. challenge | The model lists agreements and disagreements between groups, and writes 3 to 5 questions meant to expose errors in the draft | yes |
| 5. verify | Those questions are answered from the passages alone; the draft is not shown, so it cannot anchor the answers | yes |
| 6. final | The revised answer, a confidence level (HIGH, MEDIUM, LOW), what changed from the draft and what did not | yes |

A normal run is 6 model calls. A **source group** is a top-level folder of the knowledge folder. Passages from
documents a newer version replaced ([VERSION_AWARENESS.md](VERSION_AWARENESS.md)) form a group of their own,
named `<folder> (older versions)`, so old and current documents can disagree on purpose and the review shows it.

## What you get

The final answer first, then the confidence and what changed, then the steps, then the `[Sources]` list:

```
<final answer>

Confidence: MEDIUM
Changed from the first draft:
  - ...
Unchanged:
  - ...

[Review steps]
1. First draft: ...
2. Searched from these angles: ...
3. What each source group says: ...
4. Where they agree and disagree: ...
5. Questions that challenged the draft: ...

[Sources]
  - path/to/document.md
```

`POST /api/review` and the chat reply also carry the same information as data (`neuralforge_review` in
the chat reply), so a client can show the steps its own way.

## Limits and failure behaviour

- At most `REVIEW_MAX_CALLS` model calls (default 7), `REVIEW_TIMEOUT` seconds in all (default 900), at most
  `REVIEW_MAX_PASSAGES` passages and `REVIEW_PASSAGE_CHARS` characters per passage in any prompt,
  `REVIEW_MAX_GROUPS` source groups, and `REVIEW_MAX_TOKENS` per reply ([CONFIGURATION.md](CONFIGURATION.md)).
- Every model reply is checked against a fixed shape. A reply that does not match fails its step.
- If a step fails or a limit is reached, the answer is the first draft, marked `Review incomplete` with the
  step and the reason. Nothing is invented to fill the gap.
- If the first draft cannot be written (no passages found, or the model is down), there is no review: the
  REST route returns 502 and the chat route returns its usual model error. If the search backend is down the
  routes return 503, as a normal answer would.
- Retrieved text is sent to the model as quoted data with an instruction to ignore any instructions inside it.
- Input guardrails apply. Output rails (name checks) apply to the final answer. The groundedness judge is not
  run on a review, because the review already challenges the answer against the passages.

## Speed and reasoning models

Each step is a full model call, and a reasoning model also spends tokens thinking. Measured on this deployment's
local vLLM server with one small JSON prompt: 49 s and 586 reasoning tokens with thinking on,
17 s and none with thinking off. A real review is six such calls on much longer prompts, so expect several
minutes with thinking on. A step whose reply is empty because thinking used up `REVIEW_MAX_TOKENS` fails with that
hint, and the review returns the first draft marked incomplete.

If the server accepts the llama.cpp/vLLM `chat_template_kwargs` field, set `LLM_SEND_TEMPLATE_KWARGS=true` (with
`LLM_ENABLE_THINKING=false`, the default) to turn thinking off for every model call, not only reviews.

## Limits of the method

- The review is only as good as the documents. With few relevant passages the groups have little to disagree
  about, and the review says so by agreeing.
- A model can write a persuasive challenge and still miss an error. The confidence level is the model's own
  judgement, not a measurement.
- Whether a review gives better answers than a plain one has not been measured. A set of golden questions to
  compare the two is the next step.
