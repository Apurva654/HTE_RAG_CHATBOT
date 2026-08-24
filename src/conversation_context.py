"""Small, bounded helpers for resolving follow-up questions."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.prompts import ChatPromptTemplate


MAX_CONTEXT_MESSAGES = 8
_FOLLOW_UP_PATTERN = re.compile(
    r"\b(it|this|that|they|them|those|above|this\s+gr|that\s+gr|this\s+scheme|"
    r"that\s+scheme|what\s+about|and\s+what|who\s+is\s+eligible|what\s+documents|"
    r"what\s+is\s+the\s+deadline|explain\s+more|why\??|how\??)\b",
    re.IGNORECASE,
)


def _recent_context(messages: list[dict[str, Any]]) -> str:
    recent = messages[-MAX_CONTEXT_MESSAGES:]
    return "\n".join(
        f"{message['role'].title()}: {str(message['content']).strip()[:800]}"
        for message in recent
        if message.get("content")
    )


def needs_context(current_question: str, messages: list[dict[str, Any]]) -> bool:
    """Return true for likely references while leaving standalone questions alone."""
    if not messages:
        return False
    question = current_question.strip()
    if not question:
        return False
    # An explicit GR identifier normally makes the question self-contained.
    if re.search(r"\b(?:GR|G\.R\.|Government Resolution)\s*[A-Za-z0-9][A-Za-z0-9_./-]*", question, re.IGNORECASE):
        return False
    # Short does not mean follow-up: standalone factual questions such as
    # "Number of accredited Institutes in HTE department?" must retain their
    # retrieval terms. Explicit reference language remains contextualized.
    return bool(_FOLLOW_UP_PATTERN.search(question))


def _deterministic_contextualization(current_question: str, messages: list[dict[str, Any]]) -> str:
    recent = messages[-MAX_CONTEXT_MESSAGES:]
    previous_user = next(
        (str(message["content"]).strip() for message in reversed(recent) if message.get("role") == "user"),
        "",
    )
    previous_answer = next(
        (str(message["content"]).strip()[:500] for message in reversed(recent) if message.get("role") == "assistant"),
        "",
    )
    if previous_answer:
        return (
            f"Previous user question: {previous_user}\n"
            f"Relevant prior answer summary for resolving references only: {previous_answer}\n"
            f"Current follow-up question: {current_question}"
        )
    return f"Previous user question: {previous_user}\nCurrent follow-up question: {current_question}"


def contextualize_question(
    current_question: str,
    conversation_history: list[dict[str, Any]],
    llm=None,
) -> str:
    """Resolve a likely follow-up into a retrieval query without using history as evidence."""
    if not needs_context(current_question, conversation_history):
        return current_question.strip()

    context = _recent_context(conversation_history)
    if llm is not None:
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Rewrite follow-up questions into one standalone search query. "
                "Use conversation only to resolve references. Return only the query, "
                "do not answer it, and do not add facts that are not in the conversation.",
            ),
            ("human", "Conversation:\n{conversation}\n\nCurrent question:\n{question}"),
        ])
        try:
            response = (prompt | llm).invoke({"conversation": context, "question": current_question})
            resolved = response.content if hasattr(response, "content") else str(response)
            if resolved and resolved.strip():
                return resolved.strip().strip('"')
        except Exception:
            pass

    return _deterministic_contextualization(current_question, conversation_history)
