"""Markdown-headed prompt builders for the Nailiw pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


_SUBSET_LANG: dict[str, str] = dict([
    ("Lug_Uga", "Luganda"),
    ("Swa_Ken", "Swahili"),
    ("Amh_Eth", "Amharic"),
    ("Aka_Gha", "Akan"),
    ("Eng_Ken", "English"),
    ("Eng_Uga", "English"),
    ("Eng_Gha", "English"),
    ("Eng_Eth", "English"),
])


def language_for(subset: str) -> str:
    return _SUBSET_LANG.get(subset, subset)


@dataclass(slots=True)
class PromptBundle:
    """Pre-rendered Markdown bundle for a single row."""

    question: str
    subset: str
    sources: list[str]
    exemplars: list[tuple[str, str]] = None  # type: ignore[assignment]

    def as_user_turn(self) -> str:
        return PromptBuilder().build(self)


class PromptBuilder:
    """Builds Nailiw's Markdown user turn.

    Layout (always Markdown headings, never XML or flat text):
        ## Task          -- one-line role + language
        ## Sources       -- numbered evidence list
        ## Worked examples  (optional, only if exemplars supplied)
        ## User question
        ## Answer        -- empty anchor for the model to continue
    """

    TASK_HEADER = "## Task"
    SOURCES_HEADER = "## Sources"
    EXAMPLES_HEADER = "## Worked examples"
    QUESTION_HEADER = "## User question"
    ANSWER_HEADER = "## Answer"

    def _task_block(self, language: str) -> str:
        return (
            f"{self.TASK_HEADER}\n"
            f"You are a domain expert on maternal, sexual and reproductive health for "
            f"speakers of African low-resource languages. Reply in **{language}**.\n\n"
            f"Treat the Sources block as the only legitimate ground truth: lift exact "
            f"wording from it where it answers the question, do not insert disclaimers, "
            f"and do not refer to yourself."
        )

    def _sources_block(self, sources: list[str]) -> str:
        bullets = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sources))
        return f"{self.SOURCES_HEADER}\n{bullets}"

    def _examples_block(self, exemplars: Iterable[tuple[str, str]]) -> str:
        rows = []
        for q, a in exemplars:
            rows.append(f"- **Q:** {q}\n  **A:** {a}")
        return f"{self.EXAMPLES_HEADER}\n" + "\n".join(rows)

    def _question_block(self, question: str) -> str:
        return f"{self.QUESTION_HEADER}\n{question}"

    def _answer_block(self) -> str:
        return f"{self.ANSWER_HEADER}\n"

    def build(self, bundle: PromptBundle) -> str:
        sections: list[str] = [
            self._task_block(language_for(bundle.subset)),
            self._sources_block(bundle.sources),
        ]
        if bundle.exemplars:
            sections.append(self._examples_block(bundle.exemplars))
        sections.append(self._question_block(bundle.question))
        sections.append(self._answer_block())
        return "\n\n".join(sections)
