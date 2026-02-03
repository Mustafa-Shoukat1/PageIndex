# PageIndex

**Vectorless, Reasoning-based RAG** - A hierarchical document indexing system for LLM retrieval.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

PageIndex is a **vectorless, reasoning-based RAG** system that builds a hierarchical tree index from documents and uses LLMs to reason over that index for context-aware retrieval. Unlike traditional vector-based RAG that relies on semantic similarity, PageIndex simulates how human experts navigate complex documents.

### Key Features

- **No Vector DB** - Uses document structure and LLM reasoning
- **No Chunking** - Documents organized into natural sections  
- **Human-like Retrieval** - Tree search mimics expert navigation
- **Explainable Results** - Traceable reasoning with page references

## Installation

```bash
# From source
git clone https://github.com/VectifyAI/PageIndex.git
cd PageIndex
pip install -e .

# Or install dependencies directly
pip install -r requirements.txt
```

## Quick Start

### 1. Set up API Key

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 2. Generate Tree Structure

```python
from pageindex import page_index

# Generate tree from PDF
tree = page_index("document.pdf")
```

Or via CLI:

```bash
pageindex --pdf document.pdf
```

### 3. Query with RAG

```python
from pageindex import RAGPipeline

pipeline = RAGPipeline(tree)
result = await pipeline.query("What is the main topic?", return_details=True)

print(result.answer)
print(f"Sources: {result.retrieved_nodes}")
```

Or via CLI:

```bash
pageindex-rag --structure tree.json --query "What is the main topic?"
pageindex-rag --structure tree.json --interactive
```

## Architecture

```
PageIndex RAG Pipeline
======================

┌─────────────────────────────────────────────────────────────────────┐
│                           Document                                   │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    1. TREE INDEXING                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐              │
│  │  TOC Extract │→ │ Structure    │→ │ Node Summary │              │
│  │              │  │ Generation   │  │ Generation   │              │
│  └──────────────┘  └──────────────┘  └──────────────┘              │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
                    ┌─────────────────────┐
                    │   Tree Structure    │
                    │   (JSON Index)      │
                    └─────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    2. RAG PIPELINE                                   │
│                                                                      │
│   Query ──→ [RETRIEVAL] ──→ [AUGMENTATION] ──→ [GENERATION] ──→ Answer│
│               │                   │                 │                │
│               ▼                   ▼                 ▼                │
│          Tree Search      Context Build       LLM Generate          │
│          (Reasoning)      (Format Text)       (GPT-4o)              │
└─────────────────────────────────────────────────────────────────────┘
```

## API Reference

### Core Functions

```python
# Tree Generation
from pageindex import page_index, page_index_main, md_to_tree

tree = page_index("document.pdf")  # Quick PDF indexing
tree = md_to_tree("document.md")   # Markdown indexing

# RAG Pipeline
from pageindex import RAGPipeline, ConversationalRAG, RAGResult

pipeline = RAGPipeline(tree)
result = await pipeline.query("Question?", return_details=True)

# Conversational
conv = ConversationalRAG(tree)
await conv.chat("First question")
await conv.chat("Follow-up question")  # Maintains context
conv.clear_history()
```

### Utilities

```python
from pageindex import (
    tree_search,              # LLM-based tree search
    create_node_mapping,      # node_id → node data mapping
    extract_context_from_nodes,  # Get text from nodes
    build_augmented_prompt,   # Build RAG prompt
    get_page_tokens,          # Extract PDF pages
    structure_to_list,        # Flatten tree to list
)
```

## CLI Reference

### Tree Generation

```bash
# PDF
pageindex --pdf document.pdf
pageindex --pdf document.pdf --model gpt-4o --if-add-node-summary yes

# Markdown  
pageindex --md document.md
```

### RAG Query

```bash
# Single query
pageindex-rag --structure tree.json --query "What is X?"

# With PDF (generates tree if needed)
pageindex-rag --pdf document.pdf --query "Summarize"

# Interactive mode
pageindex-rag --structure tree.json --interactive
```

## Project Structure

```
PageIndex/
├── pageindex/
│   ├── __init__.py        # Package exports
│   ├── cli.py             # CLI entry points
│   ├── page_index.py      # Tree generation (PDF)
│   ├── page_index_md.py   # Tree generation (Markdown)
│   ├── rag_pipeline.py    # RAG pipeline
│   ├── utils.py           # Utilities
│   └── config.yaml        # Default configuration
├── tests/
│   └── test_pipeline.py   # Test suite
├── pyproject.toml         # Package configuration
├── requirements.txt       # Dependencies
└── README.md
```

## Configuration

Environment variables (`.env`):

```bash
CHATGPT_API_KEY=your-openai-api-key
# or
OPENAI_API_KEY=your-openai-api-key
```

## Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run directly
python tests/test_pipeline.py
```

## License

MIT License - see [LICENSE](LICENSE) file.

## Links

- **Homepage**: https://vectify.ai/pageindex
- **Documentation**: https://docs.pageindex.ai
- **GitHub**: https://github.com/VectifyAI/PageIndex
