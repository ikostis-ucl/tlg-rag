from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime, timezone

from langchain_groq import ChatGroq

from app.inference.prompts import get_prompt_class

# Regex that matches structurally YES/NO questions for MHQA:
# starts with a yes/no auxiliary verb and contains a comparison/agreement verb.
_MHQA_YES_NO_PATTERN = re.compile(
    r"^(was|were|is|are|did|do|does|has|have|had|can|could|would|should)\b"
    r".*\b(agree|disagree|agreement|disagreement|consistent|consistency|"
    r"inconsistent|inconsistency|change|changed|same|different|difference|match|conflict)\b",
    re.IGNORECASE,
)

# Answers that are valid YES/NO or fallback outputs — no correction needed.
_MHQA_YES_NO_VALID = re.compile(r"^(yes|no|insufficient(?: information)?)$", re.IGNORECASE)
_INSUFFICIENT_INFORMATION = "insufficient information"
_INSUFFICIENT_RE = re.compile(r"^\s*insufficient(?: information)?(?:\s*[\.!?])?\s*$", re.IGNORECASE)


def _is_mhqa_yes_no_question(question: str) -> bool:
    return bool(_MHQA_YES_NO_PATTERN.match(question.strip()))


def _looks_like_factual_span(answer: str) -> bool:
    """True when the answer is clearly a factual extraction, not yes/no/insufficient."""
    # For multi-line answers (edge case: query extraction error), check each line.
    # If all lines are valid YES/NO, treat as valid; otherwise treat as factual.
    lines = [line.strip() for line in answer.strip().split("\n") if line.strip()]
    if not lines:
        return True
    if all(_MHQA_YES_NO_VALID.match(line) for line in lines):
        return False
    return True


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

    def _correct_mhqa_yes_no(
            self,
            question: str,
            context: str,
            system_prompt: str,
            bad_answer: str,
    ) -> str:
        """Corrective second call when a YES/NO question returned a factual span."""
        correction_user = (
            f"Context:\n{context}\n\n"
            f"Temporal Query: {question}\n\n"
            f"You previously answered '{bad_answer}', but that is incorrect.\n"
            f"This question asks whether something is true or whether sources agree — it is a YES/NO question.\n"
            f"Output ONLY the single word: yes or no.\n"
            f"Do NOT output any factual detail, number, name, or phrase from the context."
        )
        return self._llm_invoker(system_prompt, correction_user).strip()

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

    def _apply_mhqa_post_processing(
            self,
            *,
            answer: str,
            question: str,
            context: str,
            system_prompt: str,
            dataset_name: str,
    ) -> str:
        is_mhqa = "mhqa" in dataset_name.lower() or "multihop" in dataset_name.lower()
        out = answer.strip()

        if is_mhqa and _is_mhqa_yes_no_question(question) and _looks_like_factual_span(out):
            corrected = self._correct_mhqa_yes_no(question, context, system_prompt, out)
            if corrected:
                out = corrected

        if is_mhqa:
            lines = [line.strip() for line in out.split("\n") if line.strip()]
            if len(lines) > 1 and all(_MHQA_YES_NO_VALID.match(line) for line in lines):
                out = lines[0]

        return out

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
            answer = self._apply_mhqa_post_processing(
                answer=raw_answer,
                question=question,
                context=context,
                system_prompt=system_prompt,
                dataset_name=dataset_name,
            ).strip()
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
