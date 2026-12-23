"""Cross-conversation memory, beside the RAG core (2026-12-23).

Document RAG answers from ingested chunks with citations. Memory is a
separate layer: a rolling per-user summary of past conversations,
stored in the same hosted Postgres (Neon) as auth/conversations, so
it survives Render restarts. Memory answers are labelled as memory
(route="memory", sources=[]) and are never presented as document
sources.

Summaries are extractive (topic = the user's question, gist = first
sentence of the answer, plus cited document titles). No LLM call is
spent on summarising — Gemini quota is tight — and extractive
summaries cannot invent topics that were never discussed.
"""
from __future__ import annotations

import re

# Questions about the conversation itself, not about documents.
_MEMORY_PATTERNS = [
    r"\b(previously|last time|earlier|before)\b.*\b(studying|discussing|talking|asking|working on|learning)\b",
    r"\bwhat (were|was|did) (we|i|you)\b.*\b(studying|discussing|discuss|talking about|talk about|working on|ask|asked|learn|cover)",
    r"\bwhat (were|was) (we|i)\b.*\b(previously|last time|earlier|before)\b",
    r"\b(remember|recall)\b.*\b(previous|last|earlier|we|i)\b",
    r"\bour (previous|last|earlier) (chat|conversation|discussion)\b",
    r"\b(previous|last|earlier) (chat|conversation|discussion)s?\b",
    r"\bwhat have (we|i) (studied|discussed|talked about|covered|learned)\b",
    r"\btopics? (we|i) (studied|discussed|covered)\b",
]
_MEMORY_RE = [re.compile(p, re.IGNORECASE) for p in _MEMORY_PATTERNS]

# Phrases that make it a document question even if it mentions the past.
_DOC_HINTS = ("document", "file", "pdf", "source", "cite", "citation",
              "according to", "in the guide", "uploaded")


def is_memory_question(question: str) -> bool:
    q = (question or "").strip().lower()
    if not q or any(h in q for h in _DOC_HINTS):
        return False
    return any(r.search(q) for r in _MEMORY_RE)


def _gist(answer: str, limit: int = 220) -> str:
    text = re.sub(r"\s+", " ", (answer or "")).strip()
    text = re.sub(r"\[(\d{1,2})\]", "", text).strip()
    if not text:
        return ""
    # First sentence, capped.
    m = re.search(r"^(.{20,}?[.!?])(\s|$)", text)
    out = m.group(1) if m else text[:limit]
    return out[:limit].strip()


def summarize_turn(question: str, answer: str, sources: list | None = None) -> str:
    """One extractive memory line for one chat turn."""
    q = re.sub(r"\s+", " ", (question or "")).strip()[:200]
    titles = []
    for s in sources or []:
        t = (s or {}).get("source") or (s or {}).get("title") or ""
        if t and t not in titles:
            titles.append(str(t)[:80])
    line = f"Asked: {q}"
    gist = _gist(answer)
    if gist:
        line += f" — {gist}"
    if titles:
        line += f" (docs: {', '.join(titles[:3])})"
    return line


def build_summary(turns: list[dict], limit_lines: int = 30) -> str:
    """Rolling summary from conversation rows (newest first in,
    chronological lines out). Memory-route turns themselves are
    skipped so memory does not summarise itself."""
    lines = []
    for t in reversed(turns):
        trace = t.get("trace") or {}
        if trace.get("route") == "memory":
            continue
        q = (t.get("question") or "").strip()
        if not q or is_memory_question(q):
            continue
        lines.append(summarize_turn(q, t.get("answer") or "",
                                    t.get("sources") or []))
    return "\n".join(lines[-limit_lines:])


def answer_from_memory(summary: str) -> str:
    lines = [l for l in (summary or "").splitlines() if l.strip()]
    if not lines:
        return ("I don't have memory of any previous conversations yet — "
                "this looks like our first chat. Ask me about your "
                "documents, and I'll remember what we cover for next time.")
    recent = lines[-8:]
    bullets = "\n".join(f"- {l}" for l in recent)
    return ("From memory of your previous conversations (not from your "
            "documents), here's what we were studying and discussing, "
            f"most recent last:\n\n{bullets}")
