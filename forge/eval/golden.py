"""Golden questions: questions with known answers, to measure what the platform retrieves and says.

A question set is a JSON Lines file, one question per line (``#`` lines and blank lines are
skipped).  Each question names where the answer lives and what it must contain::

    {"id": "price-current", "category": "version", "question": "What is the year one price?",
     "expected_sources": ["releases/v1.12/Proposal_v1.12.docx"], "expected_facts": ["$31,870"],
     "forbidden_sources": ["releases/v1.10/Proposal_v1.10.docx"], "forbidden_facts": ["$46,000"]}

``verify`` checks a set against the knowledge folder itself (every source exists and every fact is
really in it), so a wrong expectation cannot hide behind a pass.  ``run`` asks a running instance
and scores the replies by exact text matching, with no model judging.  Modes:

* ``search``: the top-k passages from ``/api/search`` (is the right document there, and the fact?)
* ``chat``: a plain answer from ``/v1/chat/completions``
* ``review``: the same with ``X-NeuralForge-Review: true`` (slow; only the chosen categories)

Usage: ``python -m forge.eval.golden verify|run --set questions.jsonl ...``
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Literal
from collections.abc import Callable

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

Category = Literal["lookup", "version", "decision"]


# A fact may list other wordings of the same claim: "belong to you | assigned to you" matches either.
ALTERNATIVES = " | "


class Question(BaseModel):
    id: str
    question: str
    category: Category = "lookup"
    expected_sources: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    forbidden_sources: list[str] = Field(default_factory=list)
    forbidden_facts: list[str] = Field(default_factory=list)
    notes: str = ""

    @field_validator("id", "question")
    @classmethod
    def _not_blank(cls, v):
        if not v.strip():
            raise ValueError("must not be blank")
        return v.strip()

    @field_validator("expected_sources", "expected_facts", "forbidden_sources", "forbidden_facts")
    @classmethod
    def _no_blank_items(cls, items):
        if any(not item.strip() for item in items):
            raise ValueError("list items must not be blank")
        return items

    @field_validator("expected_facts", "forbidden_facts")
    @classmethod
    def _no_blank_alternatives(cls, items):
        if any(not alt.strip() for item in items for alt in item.split(ALTERNATIVES)):
            raise ValueError(f"an alternative in a fact must not be blank (alternatives are separated by {ALTERNATIVES!r})")
        return items

    @model_validator(mode="after")
    def _needs_an_expectation(self):
        if not (self.expected_sources or self.expected_facts):
            raise ValueError("needs expected_sources or expected_facts")
        return self


def load_set(path: str) -> list[Question]:
    """Read a question set; any bad line raises ``ValueError`` naming its line number."""
    questions: list[Question] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                q = Question.model_validate(json.loads(line))
            except (json.JSONDecodeError, ValidationError) as exc:
                reason = exc.errors()[0]["msg"] if isinstance(exc, ValidationError) else str(exc)
                raise ValueError(f"{path}: line {number}: {reason}") from exc
            if q.id in seen:
                raise ValueError(f"{path}: line {number}: duplicate id {q.id}")
            seen.add(q.id)
            questions.append(q)
    if not questions:
        raise ValueError(f"{path}: no questions")
    return questions


_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")
_QUOTES = {ord(c): "'" for c in "‘’‚"} | {ord(c): '"' for c in "“”„"}


# "$317-$347", "$317-347" and "8-10" are read as "to" ranges ("$317 to $347", "8 to 10"); also with \u00a3 and \u20ac; dates (2026-11-09) and long numbers are not.
_MONEY_RANGE = re.compile(r"([$\u00a3\u20ac])(\s?[\d,]+(?:\.\d+)?[km]?)\s*-\s*[$\u00a3\u20ac]?(?=\d)", re.IGNORECASE)
_SMALL_RANGE = re.compile(r"(?<![\w-])(\d{1,2})-(\d{1,2})(?![\w-])")  # no spaces: "1 - 2 engineers" is not a range
_PER = re.compile(r"\bper\b", re.IGNORECASE)
_UNITS = {"mo": "month", "month": "month", "yr": "year", "year": "year", "day": "day", "week": "week",
          "wk": "week", "hr": "hour", "hour": "hour"}
_SLASH_UNIT = re.compile(r"(?<=\w)/(mo|month|yr|year|day|week|wk|hr|hour)\b(?![\w/])", re.IGNORECASE)


def norm(text: str) -> str:
    """Lower-case, with dashes, quotes, white space, number ranges and "per" made uniform, for matching.

    ``$317\u2013$347 per month``, ``$317-$347/mo`` and ``$317 to $347 a month`` come out the same, so a correct
    answer is not scored as missing a figure because of how it punctuates it.
    """
    text = unicodedata.normalize("NFKC", text).translate(_DASHES).translate(_QUOTES)
    text = _SMALL_RANGE.sub(r"\1 to \2", _MONEY_RANGE.sub(r"\1\2 to \1", text))
    text = _SLASH_UNIT.sub(lambda m: " a " + _UNITS[m.group(1).lower()], text)
    return " ".join(_PER.sub("a", text).split()).casefold()


def has(text: str, fact: str) -> bool:
    """Whether the normalised *text* contains *fact* as a whole token: ``10`` is not in ``100``, ``45,000`` not in ``$145,000``.

    A *fact* with alternatives (``"belong to you | assigned to you"``) matches when any one of them does.
    """
    if ALTERNATIVES in fact:
        return any(has(text, alternative) for alternative in fact.split(ALTERNATIVES))
    f = norm(fact)
    before = r"(?<!\w)" if f[:1].isalnum() or f[:1] == "_" else ""
    after = r"(?!\w)" if f[-1:].isalnum() or f[-1:] == "_" else ""
    return bool(f) and re.search(before + re.escape(f) + after, text) is not None


# ----- verifying a set against the files -----

def _exact(root: Path, rel: str) -> bool:
    """Whether *rel* is a relative path whose every part is spelled as it is on disk."""
    current = root
    for part in rel.split("/"):
        if not current.is_dir() or part not in os.listdir(current):  # also rejects "", "." and ".."
            return False
        current = current / part
    return True


def _read(root: Path, rel: str, cache: dict) -> tuple[str | None, str | None]:
    """(normalised text, problem) for one file under *root*; cached."""
    if rel in cache:
        return cache[rel]
    path = (root / rel).resolve()
    if root.resolve() not in path.parents or not path.is_file():
        cache[rel] = (None, f"{rel} not found in the knowledge folder")
    elif not _exact(root, rel):
        cache[rel] = (None, f"{rel} must be written exactly as the index names it (relative, no . or .., "
                            f"same letter case)")
    else:
        try:
            from forge.ingest.document_loader import load_document
            cache[rel] = (norm(load_document(str(path))["text"]), None)
        except Exception as exc:  # noqa: BLE001 - any unreadable file is reported, not fatal
            cache[rel] = (None, f"could not read {rel}: {type(exc).__name__}: {exc}")
    return cache[rel]


def verify_set(questions: list[Question], knowledge_dir: str) -> list[str]:
    """Problems found in *questions* when checked against the files; empty when the set is sound."""
    root, problems = Path(knowledge_dir), []
    cache: dict[str, tuple[str | None, str | None]] = {}

    def texts(qid, paths):
        found = []
        for rel in paths:
            text, problem = _read(root, rel, cache)
            if problem:
                problems.append(f"{qid}: {problem}")
            else:
                found.append(text)
        return found

    for q in questions:
        expected, forbidden = texts(q.id, q.expected_sources), texts(q.id, q.forbidden_sources)
        for both in sorted(set(q.expected_sources) & set(q.forbidden_sources)):
            problems.append(f"{q.id}: {both} is both expected and forbidden")
        if q.expected_facts and not q.expected_sources:
            problems.append(f"{q.id}: expected_facts need expected_sources so they can be verified")
        for fact in q.expected_facts if expected else []:
            if not any(has(t, fact) for t in expected):
                problems.append(f"{q.id}: fact {fact!r} not found in any expected source")
        for fact in q.forbidden_facts:
            if forbidden and not any(has(t, fact) for t in forbidden):
                problems.append(f"{q.id}: forbidden fact {fact!r} is not in any forbidden source, so it proves nothing")
            if not q.forbidden_sources:
                problems.append(f"{q.id}: forbidden fact {fact!r} needs forbidden_sources to be verified")
            if any(has(t, fact) for t in expected):
                problems.append(f"{q.id}: forbidden fact {fact!r} is also in an expected source")
    return problems


# ----- scoring -----

def score_search(q: Question, results: list[dict], k: int) -> dict:
    top = results[:k]
    sources = [r.get("source", "") for r in top]
    rank = next((i for i, s in enumerate(sources, 1) if s in q.expected_sources), None)
    text = norm(" ".join(r.get("text", "") for r in top))
    return {
        "hit": rank is not None if q.expected_sources else not [f for f in q.expected_facts if not has(text, f)],
        "rank": rank,
        "facts_missing": [f for f in q.expected_facts if not has(text, f)],
        "forbidden_sources": [s for s in dict.fromkeys(sources) if s in q.forbidden_sources],
        "sources": list(dict.fromkeys(sources)),
    }


_SOURCES_TAIL = re.compile(r"\[Sources\]\s*\n((?:\s*- .*(?:\n|$))+)")


def _last_footer(answer: str):
    matches = list(_SOURCES_TAIL.finditer(answer or ""))
    return matches[-1] if matches else None


def parse_sources(answer: str) -> list[tuple[str, bool]]:
    """The ``[Sources]`` list of an answer as (path, marked superseded) pairs."""
    match = _last_footer(answer)
    if not match:
        return []
    out = []
    for line in match.group(1).splitlines():
        line = line.strip()[2:].strip() if line.strip().startswith("- ") else ""
        if line:
            old = line.endswith(" (superseded)")
            out.append((line[: -len(" (superseded)")] if old else line, old))
    return out


# Words that say a figure is history, not the answer. A version tag (v1.6) is deliberately not one:
# "Proposal v1.12 costs $46,000" states the figure as current.
_OLD_MARKER = re.compile(
    r"\b(supersed\w*|earlier|previous(?:ly)?|prior|older|old|former(?:ly)?|replaced|outdated|obsolete|"
    r"no longer|used to|historical(?:ly)?|history)\b")
_SENTENCES = re.compile(r"(?<=[.!?;])\s+")


def _labelled_as_old(lines: list[str], i: int, fact: str) -> bool:
    """Whether the figure on ``lines[i]`` is named as old: in its own sentence, or by its heading or lead-in line.

    The lead-in is the nearest heading above, or the line just above when it ends with a colon.
    """
    own = [s for s in _SENTENCES.split(lines[i]) if has(norm(s), fact)] or [lines[i]]
    if any(_OLD_MARKER.search(norm(s)) for s in own):
        return True
    heading = next((lines[j] for j in range(i - 1, -1, -1) if lines[j].lstrip().startswith("#")), "")
    above = next((lines[j] for j in range(i - 1, -1, -1) if lines[j].strip()), "")
    return bool(_OLD_MARKER.search(norm(heading))) or (
        above.rstrip().endswith(":") and bool(_OLD_MARKER.search(norm(above))))


def split_forbidden(text: str, facts: list[str]) -> tuple[list[str], list[str]]:
    """(stated as current, quoted but labelled as old) among *facts* in the answer *text*.

    A fact counts as stated unless every place it appears is named as old; one unlabelled mention is a leak.
    """
    lines = text.splitlines()
    stated: list[str] = []
    labelled: list[str] = []
    for fact in facts:
        where = [i for i, line in enumerate(lines) if has(norm(line), fact)]
        if where:
            (labelled if all(_labelled_as_old(lines, i, fact) for i in where) else stated).append(fact)
        elif has(norm(text), fact):  # spread over lines: no way to tell, so it counts as stated
            stated.append(fact)
    return stated, labelled


def score_answer(q: Question, answer: str) -> dict:
    footer = _last_footer(answer)
    text = answer[: footer.start()] if footer else answer
    body = norm(text)
    sources = parse_sources(answer)
    stated, labelled = split_forbidden(text, q.forbidden_facts)
    return {
        "facts_missing": [f for f in q.expected_facts if not has(body, f)],
        "forbidden_facts": stated,
        "forbidden_labelled": labelled,
        "source_hit": (any(p in q.expected_sources for p, _ in sources) if q.expected_sources else True),
        "superseded_listed": [p for p, old in sources if old],
        "forbidden_unmarked": [p for p, old in sources if p in q.forbidden_sources and not old],
        "sources": [p for p, _ in sources],
    }


# ----- running -----

def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 3) if denominator else None


def _summarize_search(rows: list[tuple[Question, dict]]) -> dict:
    forbid = [(q, s) for q, s in rows if q.forbidden_sources]
    facts = [(q, s) for q, s in rows if q.expected_facts]
    out = {
        "questions": len(rows),
        "errors": sum("error" in s for _, s in rows),
        "hit_rate": _rate(sum(s["hit"] for _, s in rows), len(rows)),
        "fact_rate": _rate(sum(not s["facts_missing"] for _, s in facts), len(facts)),
        "mrr": round(sum(1 / s["rank"] for _, s in rows if s["rank"]) / len(rows), 3),
        "forbidden_questions": len(forbid),
        "forbidden_rate": _rate(sum(bool(s["forbidden_sources"]) for _, s in forbid), len(forbid)),
    }
    out["by_category"] = {
        cat: {"questions": len(sub), "hit_rate": _rate(sum(s["hit"] for _, s in sub), len(sub))}
        for cat in dict.fromkeys(q.category for q, _ in rows)
        for sub in [[(q, s) for q, s in rows if q.category == cat]]}
    return out


def _summarize_answers(rows: list[tuple[Question, dict]]) -> dict:
    facts = [(q, s) for q, s in rows if q.expected_facts]
    forbid = [(q, s) for q, s in rows if q.forbidden_facts]
    srcs = [(q, s) for q, s in rows if q.expected_sources]
    return {
        "questions": len(rows),
        "errors": sum("error" in s for _, s in rows),
        "fact_rate": _rate(sum(not s["facts_missing"] for _, s in facts), len(facts)),
        "forbidden_questions": len(forbid),
        "forbidden_fact_rate": _rate(sum(bool(s["forbidden_facts"]) for _, s in forbid), len(forbid)),
        "forbidden_labelled": sum(bool(s["forbidden_labelled"]) for _, s in forbid),
        "source_rate": _rate(sum(s["source_hit"] for _, s in srcs), len(srcs)),
        "superseded_listed": sum(bool(s["superseded_listed"]) for _, s in rows),
        "forbidden_unmarked": sum(bool(s["forbidden_unmarked"]) for _, s in rows),
    }


def _failed_answer(q: Question, exc: Exception) -> dict:
    return {"error": f"{type(exc).__name__}: {exc}", "facts_missing": list(q.expected_facts),
            "forbidden_facts": [], "forbidden_labelled": [], "source_hit": False, "superseded_listed": [], "forbidden_unmarked": [], "sources": []}


def run(questions: list[Question], mode: str = "search", k: int = 8,
        search: Callable | None = None, chat: Callable | None = None, review: Callable | None = None,
        review_categories: set | None = None) -> dict:
    """Ask every question in the chosen mode(s) and score the replies. *mode*: search, chat, review or all."""
    modes = ["search", "chat", "review"] if mode == "all" else [mode]
    review_categories = {"decision"} if review_categories is None else review_categories
    results: list[dict] = [{"id": q.id, "category": q.category} for q in questions]
    rows: dict[str, list] = {m: [] for m in modes}
    for q, result in zip(questions, results):
        if "search" in modes:
            started = time.time()
            try:
                if search is None:
                    raise ValueError("no search function given")
                score = score_search(q, search(q.question, k), k)
            except Exception as exc:  # noqa: BLE001 - the error is recorded in this question's result
                score = {"error": f"{type(exc).__name__}: {exc}", "hit": False, "rank": None,
                         "facts_missing": list(q.expected_facts), "forbidden_sources": [], "sources": []}
            score["seconds"] = round(time.time() - started, 1)
            result["search"] = score
            rows["search"].append((q, score))
        for name, caller in (("chat", chat), ("review", review)):
            if name not in modes or (name == "review" and q.category not in review_categories):
                continue
            started = time.time()
            try:
                if caller is None:
                    raise ValueError(f"no {name} function given")
                answer = score_answer(q, caller(q.question))
            except Exception as exc:  # noqa: BLE001 - the error is recorded in this question's result
                answer = _failed_answer(q, exc)
            answer["seconds"] = round(time.time() - started, 1)
            result[name] = answer
            rows[name].append((q, answer))
    summary = {}
    if rows.get("search"):
        summary["search"] = _summarize_search(rows["search"])
    for name in ("chat", "review"):
        if rows.get(name):
            summary[name] = _summarize_answers(rows[name])
    return {"mode": mode, "k": k, "summary": summary, "results": results}


def _pct(value) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def format_report(report: dict) -> str:
    lines = []
    s = report["summary"].get("search")
    if s:
        lines += [f"search (top {report['k']}, {s['questions']} questions, {s['errors']} errors): hit rate {_pct(s['hit_rate'])}, "
                  f"facts present {_pct(s['fact_rate'])}, MRR {s['mrr']}, "
                  f"superseded or archived sources in the top results {_pct(s['forbidden_rate'])} "
                  f"of {s['forbidden_questions']} questions that forbid some"]
        lines += [f"  {cat}: hit rate {_pct(v['hit_rate'])} ({v['questions']})" for cat, v in s["by_category"].items()]
    for name in ("chat", "review"):
        a = report["summary"].get(name)
        if a:
            lines.append(f"{name} ({a['questions']} questions, {a['errors']} errors): facts present "
                         f"{_pct(a['fact_rate'])}, old figures stated {_pct(a['forbidden_fact_rate'])} of "
                         f"{a['forbidden_questions']} questions that forbid some (quoted but labelled as old {a['forbidden_labelled']}), expected source listed "
                         f"{_pct(a['source_rate'])}, answers listing a superseded source {a['superseded_listed']}, "
                         f"answers listing an old source without the mark {a['forbidden_unmarked']}")
    failures = []
    for r in report["results"]:
        if "search" in r:
            x = r["search"]
            if not x["hit"] or x["facts_missing"] or x["forbidden_sources"] or x.get("error"):
                why = [x["error"]] if x.get("error") else []
                why += ["not in top results"] if not x["hit"] else []
                why += [f"fact missing: {f}" for f in x["facts_missing"]]
                why += [f"old source present: {f}" for f in x["forbidden_sources"]]
                failures.append(f"  MISS search {r['id']}: " + "; ".join(why))
        for name in ("chat", "review"):
            x = r.get(name)
            if x and (x["facts_missing"] or x["forbidden_facts"] or x["forbidden_unmarked"]
                      or not x["source_hit"] or x.get("error")):
                why = [x["error"]] if x.get("error") else []
                why += [f"fact missing: {f}" for f in x["facts_missing"]]
                why += [f"old figure stated: {f}" for f in x["forbidden_facts"]]
                why += [f"old source listed without the mark: {f}" for f in x["forbidden_unmarked"]]
                why += ["expected source not listed"] if not x["source_hit"] and not x.get("error") else []
                failures.append(f"  MISS {name} {r['id']}: " + "; ".join(why))
    if not report["summary"]:
        lines.append("nothing was scored: no question matched the chosen mode and review categories")
    return "\n".join(lines + (["", "Misses:"] + failures if failures else ["", "No misses."]))


# ----- talking to a running instance -----

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so the API token is never sent to a host other than the one given."""

    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _request(url: str, timeout: float, body: dict | None = None, headers: dict | None = None):
    h = {"Content-Type": "application/json", **(headers or {})}
    token = os.environ.get("FORGE_API_TOKEN")
    if token:
        h["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers=h)
    with _OPENER.open(req, timeout=timeout) as resp:
        return json.load(resp)


def make_callers(base_url: str, timeout: float):
    base = base_url.rstrip("/")

    def search(question: str, k: int) -> list[dict]:
        query = urllib.parse.urlencode({"q": question, "limit": k, "layers": 0})
        data = _request(f"{base}/api/search?{query}", timeout)
        if data.get("error"):
            raise RuntimeError(data["error"])
        return data.get("results", [])

    def answer(extra_headers: dict, max_tokens: int):
        def call(question: str) -> str:
            data = _request(f"{base}/v1/chat/completions", timeout, headers=extra_headers,
                            body={"messages": [{"role": "user", "content": question}], "max_tokens": max_tokens})
            content = data["choices"][0]["message"].get("content")
            if not content:
                raise RuntimeError("the model returned an empty answer")
            return content
        return call

    return search, answer({}, 3000), answer({"X-NeuralForge-Review": "true"}, 3000)


def exit_code(report: dict, fail_under: float | None) -> int:
    """0 clean, 1 errors or nothing scored or search hit rate under *fail_under*, 2 if the options cannot work."""
    summary = report["summary"]
    if fail_under is not None and "search" not in summary:
        return 2
    if not summary or any(part.get("errors") for part in summary.values()):
        return 1
    if fail_under is not None and (summary["search"]["hit_rate"] or 0) < fail_under:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m forge.eval.golden", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("verify", help="check a question set against the knowledge folder")
    r = sub.add_parser("run", help="ask a running instance and score the replies")
    for p in (v, r):
        p.add_argument("--set", required=True, help="question set (JSON Lines)")
    v.add_argument("--knowledge-dir", required=True, help="the knowledge folder the paths are relative to")
    r.add_argument("--base-url", default="http://127.0.0.1:8090")
    r.add_argument("--mode", choices=["search", "chat", "review", "all"], default="search")
    r.add_argument("-k", type=int, default=8, help="passages that count for search mode (default 8)")
    r.add_argument("--review-categories", default="decision", help="comma list; review is slow (default: decision)")
    r.add_argument("--timeout", type=float, default=900.0, help="seconds per request")
    r.add_argument("--out", help="write the full report as JSON here")
    r.add_argument("--fail-under", type=float, help="exit 1 if the search hit rate is below this (0 to 1)")
    args = parser.parse_args(argv)
    if args.command == "run" and not 1 <= args.k <= 100:
        parser.error("-k must be between 1 and 100")

    try:
        questions = load_set(args.set)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.command == "verify":
        problems = verify_set(questions, args.knowledge_dir)
        for problem in problems:
            print(problem)
        print(f"{len(questions)} questions, {len(problems)} problems")
        return 1 if problems else 0

    search, chat, review = make_callers(args.base_url, args.timeout)
    report = run(questions, mode=args.mode, k=args.k, search=search, chat=chat, review=review,
                 review_categories={c.strip() for c in args.review_categories.split(",") if c.strip()})
    print(format_report(report))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    code = exit_code(report, args.fail_under)
    if code == 2:
        print("error: --fail-under needs --mode search or all", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
