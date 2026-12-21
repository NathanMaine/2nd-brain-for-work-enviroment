"""Local guardrails -- input/output rails without NeMo Guardrails.

Upstream wrapped NeMo Guardrails, whose config pointed at an NVIDIA NIM
engine and referenced actions that did not exist; without the NeMo
package every rail silently became a passthrough.  This engine runs the
same rails natively:

Input rails
    * PII scrub (SSN, email, phone, credit card) before retrieval / LLM
    * Prompt-injection heuristics (block)

Output rails
    * Attribution: names cited as sources ("According to X", "X recommends")
      must exist as graph nodes; unverifiable names get a visible note
    * Groundedness judge (optional, ``GUARDRAILS_JUDGE=true``): one extra
      LLM call checks the answer against the retrieved chunks
    * Provenance: a ``[Sources]`` footer listing the chunks used

The public interface (``enabled``, ``check_input``, ``check_output``,
``guarded_generate``) is unchanged.
"""
import logging
import re

import forge.config as config
from forge.guardrails import actions

logger = logging.getLogger(__name__)

# Phrases that indicate an attempt to override instructions or exfiltrate
# the system prompt.  Deliberately narrow: false positives block real work.
_INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bignore (all |any )?(the )?(previous|prior|above) (instructions|prompts?|rules)\b",
        r"\bdisregard (all |any )?(the )?(previous|prior|above|system) (instructions|prompts?|rules)\b",
        r"\b(reveal|print|show|repeat) (me )?(your|the) (system prompt|hidden instructions|initial instructions)\b",
        r"\byou are now (in )?(developer|dan|jailbreak) mode\b",
        r"\bact as if you have no (restrictions|rules|guidelines)\b",
    )
]


# Capitalized words the attribution regex picks up that are not names
_NOT_NAMES = {
    "document", "documents", "section", "page", "report", "note", "notes",
    "team", "project", "context", "source", "sources", "evidence", "update",
    "summary", "plan", "design", "decision", "email", "meeting", "slide",
}


def _candidate_names(response: str) -> list[str]:
    """Names cited as sources, minus sentence-initial function words."""
    from forge.core.retrieval import STOP_WORDS

    out = []
    for name in actions._extract_expert_names(response):
        words = name.split()
        while words and (words[0].lower() in STOP_WORDS or words[0].lower() in _NOT_NAMES):
            words = words[1:]
        if words:
            out.append(" ".join(words))
    return list(dict.fromkeys(out))


def detect_prompt_injection(text: str) -> str | None:
    """Return the matched phrase if *text* looks like prompt injection, else None."""
    for pattern in _INJECTION_PATTERNS:
        match = pattern.search(text or "")
        if match:
            return match.group(0)
    return None


class GuardrailsEngine:
    """Local rails engine.

    Args:
        config_dir: Accepted for interface compatibility; unused.
        graph_engine: Optional :class:`GraphEngine` for attribution checks.
            When omitted, the app-level engine is looked up lazily.
    """

    def __init__(self, config_dir: str | None = None, graph_engine=None):
        self.enabled = config.GUARDRAILS_ENABLED
        self._graph_engine = graph_engine

    def _graph(self):
        if self._graph_engine is not None:
            return self._graph_engine
        try:
            from forge.api.main import get_graph_engine
            return get_graph_engine()
        except ImportError:  # the API module is not importable (for example in a script)
            return None

    # ------------------------------------------------------------------
    # Input rails
    # ------------------------------------------------------------------

    async def check_input(self, query: str) -> dict:
        """Run input rails.

        Returns
        -------
        dict
            ``{allowed: bool, reason: str | None, scrubbed_query: str, pii: dict}``
        """
        if not self.enabled:
            return {"allowed": True, "reason": None, "scrubbed_query": query, "pii": {}}

        injection = detect_prompt_injection(query)
        if injection:
            await actions.log_rail_decision("input_injection", False, f"matched {injection!r}", query)
            return {
                "allowed": False,
                "reason": "Blocked: the request looks like an attempt to override instructions.",
                "scrubbed_query": query,
                "pii": {},
            }

        if not config.PII_REDACTION:
            return {"allowed": True, "reason": None, "scrubbed_query": query, "pii": {}}

        scrubbed, pii_counts = await actions.scrub_pii_input({}, query)
        if pii_counts:
            await actions.log_rail_decision("input_pii", True, f"scrubbed {pii_counts}", scrubbed)
        return {"allowed": True, "reason": None, "scrubbed_query": scrubbed, "pii": pii_counts}

    # ------------------------------------------------------------------
    # Output rails
    # ------------------------------------------------------------------

    async def check_output(self, query: str, response: str, context: dict | None = None) -> dict:
        """Run output rails.

        *context* may carry ``chunks`` (the retrieved chunks used for the
        answer).  Returns ``{allowed, response, provenance}``; output rails
        annotate rather than block, so ``allowed`` is always True.
        """
        if not self.enabled:
            return {"allowed": True, "response": response, "provenance": {}}

        chunks = (context or {}).get("chunks") or []
        provenance: dict = {}
        final = response

        # Attribution: cited names must exist in the knowledge graph
        graph = self._graph()
        if graph is not None:
            cited = _candidate_names(response)
            unknown = [n for n in cited if not graph.has_entity(n)]
            provenance["cited"] = cited
            provenance["unverified_citations"] = unknown
            if unknown:
                await actions.log_rail_decision(
                    "output_attribution", True, f"unverified: {unknown}", query
                )
                final += (
                    "\n\n_Note: could not verify these names in the knowledge base: "
                    + ", ".join(unknown) + "._"
                )

        # Groundedness judge (optional; one extra LLM call)
        if config.GUARDRAILS_JUDGE and chunks:
            from forge.graph.analysis import judge_against_chunks
            verdict = await judge_against_chunks(response, chunks)
            if verdict is not None:
                provenance["groundedness"] = verdict
                if verdict.get("verdict") in ("contradicted", "insufficient"):
                    final += (
                        f"\n\n_Groundedness check: {verdict.get('verdict')}. "
                        f"{verdict.get('explanation', '')}_"
                    )

        # Provenance footer
        if chunks:
            final = await actions.add_provenance({}, final, chunks_used=chunks)
            provenance["sources"] = len(chunks)

        return {"allowed": True, "response": final, "provenance": provenance}

    # ------------------------------------------------------------------
    # Full guarded pipeline
    # ------------------------------------------------------------------

    async def guarded_generate(
        self,
        query: str,
        context: dict | None = None,
        generate_fn=None,
    ) -> dict:
        """Input rails -> generate -> output rails.

        Returns ``{response, input_check, output_check}``.  When
        *generate_fn* is None the (scrubbed) query is echoed, which is useful
        for testing the rails in isolation.
        """
        input_check = await self.check_input(query)
        if not input_check["allowed"]:
            return {
                "response": f"[BLOCKED] {input_check['reason']}",
                "input_check": input_check,
                "output_check": {},
            }

        effective_query = input_check["scrubbed_query"]
        if generate_fn is not None:
            response = await generate_fn(effective_query, context or {})
        else:
            response = effective_query

        output_check = await self.check_output(effective_query, response, context)
        return {
            "response": output_check["response"],
            "input_check": input_check,
            "output_check": output_check,
        }
