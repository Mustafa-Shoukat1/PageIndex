"""
PageIndex - Vectorless, Reasoning-based RAG
============================================

A hierarchical document indexing system that enables LLMs to perform
reasoning-based retrieval over long documents without vector databases.

Components
----------
page_index : function
    Generate tree structure index from PDF documents
rag_pipeline : module
    Complete RAG pipeline with retrieval, augmentation, and generation
cli : module
    Command-line interface

Quick Start
-----------
>>> from pageindex import page_index, RAGPipeline
>>> tree = page_index("document.pdf")
>>> pipeline = RAGPipeline(tree)
>>> answer = await pipeline.query("What is the main topic?")

For more information, see:
- GitHub: https://github.com/VectifyAI/PageIndex
- Docs: https://docs.pageindex.ai
"""

__version__ = "0.1.0"
__author__ = "VectifyAI"

# Core indexing
from .page_index import page_index, page_index_main

# Markdown support  
from .page_index_md import md_to_tree

# RAG Pipeline
from .rag_pipeline import (
    RAGPipeline,
    ConversationalRAG,
    RAGResult,
    tree_search,
    create_node_mapping,
    extract_context_from_nodes,
    build_augmented_prompt,
    generate_answer,
)

# Utilities
from .utils import (
    get_page_tokens,
    add_node_text,
    structure_to_list,
    remove_fields,
    print_toc,
    ConfigLoader,
)

__all__ = [
    # Version
    "__version__",
    "__author__",
    # Indexing
    "page_index",
    "page_index_main",
    "md_to_tree",
    # RAG Pipeline
    "RAGPipeline",
    "ConversationalRAG",
    "RAGResult",
    "tree_search",
    "create_node_mapping",
    "extract_context_from_nodes",
    "build_augmented_prompt",
    "generate_answer",
    # Utilities
    "get_page_tokens",
    "add_node_text",
    "structure_to_list",
    "remove_fields",
    "print_toc",
    "ConfigLoader",
]
