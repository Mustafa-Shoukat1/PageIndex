"""
PageIndex RAG Pipeline
======================

Complete Retrieval-Augmented Generation pipeline using PageIndex tree-based retrieval.

This module implements a vectorless, reasoning-based RAG system that:

1. **Retrieval**: Uses LLM reasoning over document tree structure to find relevant sections
2. **Augmentation**: Extracts and formats context from retrieved nodes
3. **Generation**: Produces answers grounded in the retrieved context

Key Components
--------------
RAGPipeline : class
    Main pipeline for single queries
ConversationalRAG : class
    Pipeline with conversation history support
RAGResult : dataclass
    Structured result with answer, sources, and reasoning

Example
-------
>>> from pageindex import RAGPipeline
>>> pipeline = RAGPipeline(tree_structure)
>>> result = await pipeline.query("What is the main topic?", return_details=True)
>>> print(result.answer)
>>> print(result.retrieved_nodes)

Notes
-----
- Requires CHATGPT_API_KEY or OPENAI_API_KEY in environment
- Default model: gpt-4o-2024-11-20
- Context window: 100,000 tokens (configurable)
"""

import json
import asyncio
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass, field

from .utils import (
    ChatGPT_API,
    ChatGPT_API_async,
    extract_json,
    remove_fields,
    structure_to_list,
    count_tokens,
)


__all__ = [
    "RAGPipeline",
    "ConversationalRAG",
    "RAGResult",
    "tree_search",
    "create_node_mapping",
    "extract_context_from_nodes",
    "build_augmented_prompt",
    "generate_answer",
]

# =============================================================================
# Data Classes
# =============================================================================


@dataclass
class RAGResult:
    """
    Complete RAG pipeline result.

    Attributes
    ----------
    answer : str
        Generated answer text
    retrieved_nodes : List[str]
        List of node IDs that were retrieved
    reasoning : str
        LLM's reasoning for retrieval decisions
    context_length : int
        Character length of context used
    sections : List[Dict[str, str]]
        Metadata for retrieved sections (node_id, title, pages)
    """

    answer: str
    retrieved_nodes: List[str] = field(default_factory=list)
    reasoning: str = ""
    context_length: int = 0
    sections: List[Dict[str, str]] = field(default_factory=list)


# =============================================================================
# Core Functions
# =============================================================================


async def tree_search(
    query: str,
    tree_structure: Union[Dict, List],
    model: str = "gpt-4o-2024-11-20",
) -> Dict[str, Any]:
    """
    Perform reasoning-based retrieval using tree search.

    Uses LLM reasoning to navigate the document's hierarchical structure
    and identify nodes most likely to contain relevant information.

    Parameters
    ----------
    query : str
        User's question or search query
    tree_structure : Union[Dict, List]
        PageIndex tree structure with node summaries
    model : str, optional
        LLM model for reasoning (default: gpt-4o-2024-11-20)

    Returns
    -------
    Dict[str, Any]
        Dictionary with keys:
        - 'node_list': List of relevant node IDs
        - 'thinking': LLM's reasoning explanation
    """
    tree_without_text = remove_fields(tree_structure, fields=["text"])

    prompt = f"""You are given a question and a document's tree structure.
Each node has: node_id, title, and summary.
Find all nodes likely to contain the answer.

Question: {query}

Document structure:
{json.dumps(tree_without_text, indent=2, ensure_ascii=False)}

Reply in JSON:
{{"thinking": "<reasoning>", "node_list": ["node_id_1", ...]}}
"""

    response = await ChatGPT_API_async(model=model, prompt=prompt)
    return extract_json(response)


def create_node_mapping(tree_structure: Union[Dict, List]) -> Dict[str, Dict]:
    """
    Create mapping from node_id to node data.

    Parameters
    ----------
    tree_structure : Union[Dict, List]
        PageIndex tree structure

    Returns
    -------
    Dict[str, Dict]
        Dictionary mapping node IDs to their full node data
    """
    nodes = structure_to_list(tree_structure)
    return {node["node_id"]: node for node in nodes if "node_id" in node}


def extract_context_from_nodes(
    node_ids: List[str],
    node_mapping: Dict[str, Dict],
    include_metadata: bool = True,
    max_tokens: int = 100000,
) -> str:
    """
    Extract and format context from retrieved nodes.

    Parameters
    ----------
    node_ids : List[str]
        List of node IDs to extract
    node_mapping : Dict[str, Dict]
        Mapping from node_id to node data
    include_metadata : bool, optional
        Include title and page info (default: True)
    max_tokens : int, optional
        Maximum tokens to include (default: 100000)

    Returns
    -------
    str
        Formatted context string
    """
    parts = []
    total_tokens = 0

    for node_id in node_ids:
        if node_id not in node_mapping:
            continue

        node = node_mapping[node_id]
        text = node.get("text", "")

        tokens = count_tokens(text, model="gpt-4o")
        if total_tokens + tokens > max_tokens:
            break

        total_tokens += tokens

        if include_metadata:
            title = node.get("title", "Untitled")
            start = node.get("start_index", "?")
            end = node.get("end_index", "?")
            parts.append(f"--- {title} (Pages {start}-{end}) ---\n{text}")
        else:
            parts.append(text)

    return "\n\n".join(parts)


def build_augmented_prompt(
    query: str,
    context: str,
    system_instructions: Optional[str] = None,
) -> str:
    """
    Build augmented prompt with context and question.

    Parameters
    ----------
    query : str
        User's question
    context : str
        Retrieved context from documents
    system_instructions : str, optional
        Custom system instructions

    Returns
    -------
    str
        Complete prompt for LLM generation
    """
    if system_instructions is None:
        system_instructions = """Answer based on the provided context.
Be accurate, clear, and cite sections when relevant.
If context is insufficient, acknowledge it."""

    return f"""{system_instructions}

Context:
{context}

Question: {query}

Answer:"""


async def generate_answer(prompt: str, model: str = "gpt-4o-2024-11-20") -> str:
    """
    Generate answer using LLM.

    Parameters
    ----------
    prompt : str
        Augmented prompt with context
    model : str, optional
        LLM model for generation

    Returns
    -------
    str
        Generated answer
    """
    return await ChatGPT_API_async(model=model, prompt=prompt)


# =============================================================================
# Pipeline Classes
# =============================================================================


class RAGPipeline:
    """
    Complete RAG Pipeline using PageIndex tree-based retrieval.

    This class provides the main interface for querying documents using
    vectorless, reasoning-based retrieval.

    Parameters
    ----------
    tree_structure : Union[Dict, List]
        PageIndex tree structure (from page_index function)
    model : str, optional
        LLM model for reasoning and generation (default: gpt-4o-2024-11-20)
    max_context_tokens : int, optional
        Maximum context size (default: 100000)

    Example
    -------
    >>> pipeline = RAGPipeline(tree_structure)
    >>> result = await pipeline.query("What is discussed?", return_details=True)
    >>> print(result.answer)
    >>> print(f"Retrieved {len(result.retrieved_nodes)} sections")
    """

    def __init__(
        self,
        tree_structure: Union[Dict, List],
        model: str = "gpt-4o-2024-11-20",
        max_context_tokens: int = 100000,
    ):
        self.tree_structure = tree_structure
        self.model = model
        self.max_context_tokens = max_context_tokens
        self.node_mapping = create_node_mapping(tree_structure)

    async def query(
        self,
        question: str,
        system_instructions: Optional[str] = None,
        return_details: bool = False,
    ) -> Union[str, RAGResult]:
        """
        Execute RAG pipeline.

        Parameters
        ----------
        question : str
            User's question
        system_instructions : str, optional
            Custom system instructions for generation
        return_details : bool, optional
            Return full RAGResult vs just answer string

        Returns
        -------
        Union[str, RAGResult]
            Answer string or RAGResult with full details
        """
        # 1. Retrieval
        search_result = await tree_search(
            question, self.tree_structure, self.model
        )
        node_ids = search_result.get("node_list", [])
        reasoning = search_result.get("thinking", "")

        # 2. Augmentation
        context = extract_context_from_nodes(
            node_ids,
            self.node_mapping,
            max_tokens=self.max_context_tokens,
        )
        prompt = build_augmented_prompt(question, context, system_instructions)

        # 3. Generation
        answer = await generate_answer(prompt, self.model)

        if not return_details:
            return answer

        return RAGResult(
            answer=answer,
            retrieved_nodes=node_ids,
            reasoning=reasoning,
            context_length=len(context),
            sections=[
                {
                    "node_id": nid,
                    "title": self.node_mapping.get(nid, {}).get("title", ""),
                    "pages": f"{self.node_mapping.get(nid, {}).get('start_index', '?')}-"
                    f"{self.node_mapping.get(nid, {}).get('end_index', '?')}",
                }
                for nid in node_ids
                if nid in self.node_mapping
            ],
        )

    def query_sync(self, question: str, **kwargs) -> Union[str, RAGResult]:
        """
        Synchronous query method.

        Convenience wrapper for non-async contexts.
        """
        return asyncio.run(self.query(question, **kwargs))


class ConversationalRAG(RAGPipeline):
    """
    RAG Pipeline with conversation history support.

    Extends RAGPipeline to maintain conversation context across
    multiple queries, enabling follow-up questions.

    Parameters
    ----------
    *args
        Arguments passed to RAGPipeline
    max_history : int, optional
        Maximum conversation turns to retain (default: 5)
    **kwargs
        Keyword arguments passed to RAGPipeline

    Example
    -------
    >>> conv = ConversationalRAG(tree_structure)
    >>> await conv.chat("What is the main topic?")
    >>> await conv.chat("Can you elaborate on that?")  # Uses context
    >>> conv.clear_history()  # Reset conversation
    """

    def __init__(self, *args, max_history: int = 5, **kwargs):
        super().__init__(*args, **kwargs)
        self.history: List[Dict[str, str]] = []
        self.max_history = max_history

    async def chat(
        self, message: str, return_details: bool = False
    ) -> Union[str, RAGResult]:
        """
        Chat with conversation context.

        Parameters
        ----------
        message : str
            User's message
        return_details : bool, optional
            Return full RAGResult vs just answer

        Returns
        -------
        Union[str, RAGResult]
            Answer or full result with details
        """
        history_text = ""
        if self.history:
            history_text = "\n\nConversation:\n" + "\n".join(
                f"User: {t['user']}\nAssistant: {t['assistant']}"
                for t in self.history[-self.max_history :]
            )

        instructions = f"""Answer based on context. Consider conversation history.
{history_text}"""

        result = await self.query(message, instructions, return_details=True)

        self.history.append(
            {
                "user": message,
                "assistant": result.answer
                if isinstance(result, RAGResult)
                else result,
            }
        )

        return result if return_details else result.answer

    def clear_history(self) -> None:
        """Clear conversation history."""
        self.history.clear()
