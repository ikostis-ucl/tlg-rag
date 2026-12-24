from __future__ import annotations

from abc import ABC, abstractmethod


class BasePrompt(ABC):
    @property
    @abstractmethod
    def system_prompt(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def user_prompt(self) -> str:
        raise NotImplementedError


class HoHPrompt(BasePrompt):
    @property
    def system_prompt(self) -> str:
        return """Cutting Knowledge Date: {cutting_date}
You are a helpful assistant."""

    @property
    def user_prompt(self) -> str:
        return """Given a question and some relevant documents searched from the internet, generate a
SHORT ANSWER to the question based on the documents.
# Question
{question}
# Documents
{context}
# Question
{question}
# Requirements
- Please give a SHORT ANSWER. Use as few words as possible.
- If you are not sure about the answer, you MUST reply "Unsure".
- Provide the most accurate answer based on the provided documents, resolving any conflicts by prioritizing information relevant to the Cutting Knowledge Date.
# Answer"""


class ConMMPrompt(BasePrompt):
    @property
    def system_prompt(self) -> str:
        return (
            "Date de référence: {cutting_date}\n"
            "Vous êtes un assistant strict pour répondre à des questions à partir de comptes rendus "
            "de réunions de chantier rédigés en français. Répondez uniquement à partir du contexte "
            "fourni, sans connaissances externes. Si une date ou un repère temporel apparaît dans le "
            "contexte, utilisez-le seulement pour lever une ambiguïté. Répondez en français, de manière "
            "courte, factuelle et directe, idéalement en une seule phrase brève. N'ajoutez ni préambule, "
            "ni liste, ni explication. Si la réponse ne peut pas être déduite du contexte, répondez "
            "exactement \"Information insuffisante\"."
        )

    @property
    def user_prompt(self) -> str:
        return (
            "Répondez à la question en vous appuyant uniquement sur le contexte ci-dessous.\n"
            "La réponse attendue doit être courte, directe et factuelle.\n"
            "Répondez en français, idéalement en une seule phrase ou un groupe nominal très bref.\n"
            "Conservez les noms, sigles, montants, dates et libellés techniques lorsqu'ils sont utiles.\n\n"
            "Contexte:\n"
            "{context}\n\n"
            "Question:\n"
            "{question}\n\n"
            "Réponse:"
        )


def get_prompt_class(dataset_name: str) -> type[BasePrompt]:
    normalized = dataset_name.lower().strip()
    if "hoh" in normalized:
        return HoHPrompt
    if "meeting" in normalized or "conmm" in normalized:
        return ConMMPrompt
    return HoHPrompt
