"""Prompt building.

A flat, numbered "reference examples" layout (distinct from the Markdown-heading
style used elsewhere), kept identical at fine-tune and inference time. The
retrieved exemplars are the RAG context.
"""
from __future__ import annotations

_SUBSET_LANG = {
    "Lug_Uga": "Luganda", "Swa_Ken": "Swahili", "Amh_Eth": "Amharic",
    "Aka_Gha": "Akan", "Eng_Ken": "English", "Eng_Uga": "English",
    "Eng_Gha": "English", "Eng_Eth": "English",
}


def language_of(subset: str) -> str:
    return _SUBSET_LANG.get(subset, "the user's language")


SYSTEM = (
    "You are a careful medical question-answering assistant for maternal, "
    "sexual and reproductive health in low-resource African languages. Answer "
    "only from the reference examples and the question; reply in {lang}; do not "
    "add disclaimers or talk about yourself."
)


def system_prompt(subset: str) -> str:
    return SYSTEM.format(lang=language_of(subset))


def format_prompt(question: str, retrieved: list[tuple[str, str]]) -> str:
    """Render the user turn: numbered RAG context + the question."""
    lines: list[str] = []
    if retrieved:
        lines.append("Reference examples (most similar first):")
        for n, (rq, ra) in enumerate(retrieved, 1):
            lines.append(f"[{n}] Q: {rq}\n    A: {ra}")
        lines.append("")
    lines.append(f"Question: {question}")
    lines.append("Answer:")
    return "\n".join(lines)


def build_messages(question: str, subset: str, retrieved: list[tuple[str, str]],
                   answer: str | None = None) -> list[dict]:
    msgs = [
        {"role": "system", "content": system_prompt(subset)},
        {"role": "user", "content": format_prompt(question, retrieved)},
    ]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs
