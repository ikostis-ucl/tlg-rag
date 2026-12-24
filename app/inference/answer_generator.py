from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime, timezone

from langchain_groq import ChatGroq

from app.inference.prompts import get_prompt_class

_INSUFFICIENT_INFORMATION = "insufficient information"
_INSUFFICIENT_RE = re.compile(r"^\s*insufficient(?: information)?(?:\s*[\.!?])?\s*$", re.IGNORECASE)


def _is_insufficient_information(answer: str) -> bool:
    return bool(_INSUFFICIENT_RE.match(answer.strip()))


def _has_retrieved_evidence(retrieved_evidence: list[str]) -> bool:
    return any(item.strip() for item in retrieved_evidence)


class AnswerGenerator:
    """Dataset-aware answer generation wrapper around a chat LLM invoker."""

    def __init__(
            self,
            groq_api_key: str,
            llm_model: str,
            llm_seed: int = 42,
            global_insufficient_max_attempts: int = 3,
            llm_invoker: Callable[[str, str], str] | None = None,
    ) -> None:
        if not groq_api_key and llm_invoker is None:
            raise ValueError("groq_api_key is required when llm_invoker is not provided")
        self.groq_api_key = groq_api_key
        self.llm_model = llm_model
        self.llm_seed = llm_seed
        self.global_insufficient_max_attempts = max(1, global_insufficient_max_attempts)
        self._llm_invoker = llm_invoker or self._build_langchain_groq_invoker()

    def _build_langchain_groq_invoker(self) -> Callable[[str, str], str]:

        chat = ChatGroq(
            model=self.llm_model,
            api_key=self.groq_api_key,
            temperature=0.0,
            model_kwargs={"seed": self.llm_seed},
        )

        def _invoke(system_prompt: str, user_prompt: str) -> str:
            response = chat.invoke([
                ("system", system_prompt),
                ("human", user_prompt),
            ])
            if isinstance(response.content, str):
                return response.content
            if isinstance(response.content, list):
                text_parts: list[str] = []
                for block in response.content:
                    if isinstance(block, str):
                        text_parts.append(block)
                    elif isinstance(block, dict) and isinstance(block.get("text"), str):
                        text_parts.append(block["text"])
                return "\n".join(text_parts)
            return str(response.content)

        return _invoke

    def _build_global_reconsideration_prompt(
            self,
            *,
            question: str,
            context: str,
            previous_answer: str,
            attempt_index: int,
    ) -> str:
        return (
            f"Context:\n{context}\n\n"
            f"Temporal Query: {question}\n\n"
            f"Previous answer (attempt {attempt_index}): {previous_answer}\n\n"
            "Re-evaluate ONLY using the provided context. "
            "Be careful about temporal wording and source agreement/disagreement. "
            "If the context is enough, provide the best direct answer. "
            "Use 'insufficient information' only when the context truly cannot support an answer."
        )

    def generate(
            self,
            question: str,
            retrieved_evidence: list[str],
            dataset_name: str,
            retriever_mode: str = "local",
            query_timestamp: str | None = None,
            today_date: str | None = None,
    ) -> str:
        prompt_cls = get_prompt_class(dataset_name)
        prompt = prompt_cls()
        cutting_date = (query_timestamp or "").strip() or "unknown"
        today_value = today_date or datetime.now(timezone.utc).date().isoformat()
        context = "\n".join(f"- {e}" for e in retrieved_evidence if e.strip())
        if not context:
            context = "(no retrieved evidence)"

        system_prompt = prompt.system_prompt.format(cutting_date=cutting_date, today_date=today_value)
        user_prompt = prompt.user_prompt.format(
            question=question,
            context=context,
            cutting_date=cutting_date,
            today_date=today_value,
        )

        has_evidence = _has_retrieved_evidence(retrieved_evidence)
        max_attempts = 1

        current_user_prompt = user_prompt
        answer = ""
        for attempt_index in range(max_attempts):
            raw_answer = self._llm_invoker(system_prompt, current_user_prompt)
            answer = raw_answer.strip()
            if not _is_insufficient_information(answer):
                return answer or "Unsure"
            if attempt_index == max_attempts - 1:
                break
            current_user_prompt = self._build_global_reconsideration_prompt(
                question=question,
                context=context,
                previous_answer=answer,
                attempt_index=attempt_index,
            )

        if has_evidence and _is_insufficient_information(answer):
            return _INSUFFICIENT_INFORMATION
        return answer or "Unsure"
