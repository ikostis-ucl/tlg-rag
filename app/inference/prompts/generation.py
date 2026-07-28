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


class MHQAPrompt(BasePrompt):
    @property
    def system_prompt(self) -> str:
        return (
            "You are a strict, analytical evaluation system designed exclusively to resolve multi-hop temporal queries. "
            "Your only task is to analyze the temporal information, publication dates, and chronological sequence of events provided in the retrieved text. "
            "You must base your answer entirely on the provided context. Do not output conversational text or explanations; you must output exactly one word."
        )

    @property
    def user_prompt(self) -> str:
        return (
            "Context:\n"
            "{context}\n\n"
            "Temporal Query: {question}\n\n"
            "Note: The context should include source and publication-time metadata when available.\n\n"
            "Instructions:\n"
            "1. Analyze the provided context to compare the consistency or sequence of the reported events across the different time points.\n"
            "2. Determine the chronological ordering of the events or reports.\n"
            "3. Provide your final answer as concisely as possible, restricting it to a single word or a very short phrase (strictly under 50 characters). The answer must directly resolve the query without any conversational filler.\n"
            "4. If the provided context lacks the necessary temporal evidence to determine the sequence, output exactly \"insufficient information\"."
        )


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
    if "multihop" in normalized or "mhqa" in normalized:
        return MHQAPrompt
    if "meeting" in normalized or "conmm" in normalized:
        return ConMMPrompt
    return HoHPrompt
