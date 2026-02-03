#!/usr/bin/env python3
"""
PageIndex Test Suite
====================

Unit and integration tests for the PageIndex RAG pipeline.

Usage
-----
Run with pytest:
    python -m pytest tests/ -v

Run directly:
    python tests/test_pipeline.py

Notes
-----
- API tests are skipped if CHATGPT_API_KEY is not set
- Non-API tests run without any external dependencies
"""

import asyncio
import os
import sys

import pytest

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# =============================================================================
# Test Data
# =============================================================================

SAMPLE_TREE = [
    {
        "title": "Introduction",
        "node_id": "0001",
        "start_index": 1,
        "end_index": 2,
        "summary": "Overview of the document topic.",
        "text": "This document covers machine learning fundamentals "
        "including supervised and unsupervised learning.",
        "nodes": [
            {
                "title": "Supervised Learning",
                "node_id": "0002",
                "start_index": 2,
                "end_index": 3,
                "summary": "Explanation of supervised learning methods.",
                "text": "Supervised learning uses labeled data. "
                "Key algorithms: Linear Regression, Decision Trees, Neural Networks.",
            }
        ],
    },
    {
        "title": "Conclusion",
        "node_id": "0003",
        "start_index": 3,
        "end_index": 4,
        "summary": "Summary and final thoughts.",
        "text": "Machine learning has transformed many industries. "
        "Future developments will focus on efficiency.",
    },
]


# =============================================================================
# Test Utilities (for direct execution)
# =============================================================================


class _TestResults:
    """Accumulator for test results (used in direct execution mode)."""

    def __init__(self):
        self.passed = 0
        self.failed = 0

    def ok(self, name: str) -> None:
        self.passed += 1
        print(f"  ✅ {name}")

    def fail(self, name: str, reason: str) -> None:
        self.failed += 1
        print(f"  ❌ {name}: {reason}")


# =============================================================================
# Pytest Test Functions
# =============================================================================


class TestImports:
    """Test module imports."""

    def test_import_pipeline_classes(self):
        """Test importing RAGPipeline and ConversationalRAG."""
        from pageindex import RAGPipeline, ConversationalRAG

        assert RAGPipeline is not None
        assert ConversationalRAG is not None

    def test_import_functions(self):
        """Test importing tree_search and create_node_mapping."""
        from pageindex import tree_search, create_node_mapping

        assert tree_search is not None
        assert create_node_mapping is not None

    def test_import_indexing(self):
        """Test importing page_index and md_to_tree."""
        from pageindex import page_index, md_to_tree

        assert page_index is not None
        assert md_to_tree is not None


class TestNodeMapping:
    """Test node mapping creation."""

    def test_node_0001_found(self):
        """Test node 0001 is in mapping."""
        from pageindex import create_node_mapping

        mapping = create_node_mapping(SAMPLE_TREE)
        assert "0001" in mapping

    def test_node_0002_found(self):
        """Test node 0002 (nested) is in mapping."""
        from pageindex import create_node_mapping

        mapping = create_node_mapping(SAMPLE_TREE)
        assert "0002" in mapping

    def test_node_0003_found(self):
        """Test node 0003 is in mapping."""
        from pageindex import create_node_mapping

        mapping = create_node_mapping(SAMPLE_TREE)
        assert "0003" in mapping

    def test_node_has_required_fields(self):
        """Test node has title and text fields."""
        from pageindex import create_node_mapping

        mapping = create_node_mapping(SAMPLE_TREE)
        node = mapping.get("0001", {})
        assert "title" in node
        assert "text" in node


class TestContextExtraction:
    """Test context extraction."""

    def test_single_node_extraction(self):
        """Test extracting context from a single node."""
        from pageindex import create_node_mapping, extract_context_from_nodes

        mapping = create_node_mapping(SAMPLE_TREE)
        context = extract_context_from_nodes(["0001"], mapping)
        assert "machine learning" in context.lower()

    def test_multiple_node_extraction(self):
        """Test extracting context from multiple nodes."""
        from pageindex import create_node_mapping, extract_context_from_nodes

        mapping = create_node_mapping(SAMPLE_TREE)
        context = extract_context_from_nodes(["0001", "0002"], mapping)
        assert "supervised" in context.lower()

    def test_metadata_included(self):
        """Test metadata is included in context."""
        from pageindex import create_node_mapping, extract_context_from_nodes

        mapping = create_node_mapping(SAMPLE_TREE)
        context = extract_context_from_nodes(["0001"], mapping, include_metadata=True)
        assert "Introduction" in context


class TestPromptBuilding:
    """Test prompt building."""

    def test_query_in_prompt(self):
        """Test query is included in prompt."""
        from pageindex import build_augmented_prompt

        query = "What is ML?"
        context = "Machine learning is AI..."
        prompt = build_augmented_prompt(query, context)
        assert query in prompt

    def test_context_in_prompt(self):
        """Test context is included in prompt."""
        from pageindex import build_augmented_prompt

        query = "What is ML?"
        context = "Machine learning is AI..."
        prompt = build_augmented_prompt(query, context)
        assert context in prompt

    def test_custom_instructions(self):
        """Test custom instructions are included in prompt."""
        from pageindex import build_augmented_prompt

        query = "What is ML?"
        context = "Machine learning is AI..."
        custom = "You are an expert."
        prompt = build_augmented_prompt(query, context, custom)
        assert custom in prompt


class TestPipelineInit:
    """Test pipeline initialization."""

    def test_rag_pipeline_init(self):
        """Test RAGPipeline initialization."""
        from pageindex import RAGPipeline

        pipeline = RAGPipeline(SAMPLE_TREE)
        assert pipeline is not None

    def test_conversational_rag_init(self):
        """Test ConversationalRAG initialization."""
        from pageindex import ConversationalRAG

        conv = ConversationalRAG(SAMPLE_TREE)
        assert conv is not None

    def test_node_mapping_created(self):
        """Test node mapping is created on pipeline init."""
        from pageindex import RAGPipeline

        pipeline = RAGPipeline(SAMPLE_TREE)
        assert hasattr(pipeline, "node_mapping")
        assert len(pipeline.node_mapping) > 0


class TestApiCalls:
    """Test with actual API calls (requires API key)."""

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not (os.getenv("CHATGPT_API_KEY") or os.getenv("OPENAI_API_KEY")),
        reason="No API key available",
    )
    async def test_query_returns_answer(self):
        """Test API query returns an answer."""
        from pageindex import RAGPipeline

        pipeline = RAGPipeline(SAMPLE_TREE)
        result = await pipeline.query(
            "What is supervised learning?", return_details=True
        )
        assert result.answer is not None
        assert len(result.answer) > 0

    @pytest.mark.asyncio
    @pytest.mark.skipif(
        not (os.getenv("CHATGPT_API_KEY") or os.getenv("OPENAI_API_KEY")),
        reason="No API key available",
    )
    async def test_nodes_retrieved(self):
        """Test API query retrieves nodes."""
        from pageindex import RAGPipeline

        pipeline = RAGPipeline(SAMPLE_TREE)
        result = await pipeline.query(
            "What is supervised learning?", return_details=True
        )
        assert result.retrieved_nodes is not None
        assert len(result.retrieved_nodes) > 0


# =============================================================================
# Direct Execution (standalone test runner)
# =============================================================================


def _run_direct_test_imports() -> _TestResults:
    """Test module imports."""
    print("\n📦 Testing imports...")
    results = _TestResults()

    try:
        from pageindex import RAGPipeline, ConversationalRAG

        results.ok("Import RAGPipeline, ConversationalRAG")
    except Exception as e:
        results.fail("Import RAGPipeline", str(e))

    try:
        from pageindex import tree_search, create_node_mapping

        results.ok("Import tree_search, create_node_mapping")
    except Exception as e:
        results.fail("Import functions", str(e))

    try:
        from pageindex import page_index, md_to_tree

        results.ok("Import page_index, md_to_tree")
    except Exception as e:
        results.fail("Import indexing", str(e))

    return results


def _run_direct_test_node_mapping() -> _TestResults:
    """Test node mapping creation."""
    print("\n🗺️  Testing node mapping...")
    results = _TestResults()

    from pageindex import create_node_mapping

    mapping = create_node_mapping(SAMPLE_TREE)

    if "0001" in mapping:
        results.ok("Node 0001 found")
    else:
        results.fail("Node 0001", "Not in mapping")

    if "0002" in mapping:
        results.ok("Node 0002 found")
    else:
        results.fail("Node 0002", "Not in mapping")

    if "0003" in mapping:
        results.ok("Node 0003 found")
    else:
        results.fail("Node 0003", "Not in mapping")

    node = mapping.get("0001", {})
    if "title" in node and "text" in node:
        results.ok("Node has required fields")
    else:
        results.fail("Node fields", "Missing title or text")

    return results


def _run_direct_test_context_extraction() -> _TestResults:
    """Test context extraction."""
    print("\n📄 Testing context extraction...")
    results = _TestResults()

    from pageindex import create_node_mapping, extract_context_from_nodes

    mapping = create_node_mapping(SAMPLE_TREE)

    context = extract_context_from_nodes(["0001"], mapping)
    if "machine learning" in context.lower():
        results.ok("Single node extraction")
    else:
        results.fail("Single node extraction", "Content not found")

    context = extract_context_from_nodes(["0001", "0002"], mapping)
    if "supervised" in context.lower():
        results.ok("Multiple node extraction")
    else:
        results.fail("Multiple node extraction", "Content not found")

    context = extract_context_from_nodes(["0001"], mapping, include_metadata=True)
    if "Introduction" in context:
        results.ok("Metadata included")
    else:
        results.fail("Metadata", "Title not in context")

    return results


def _run_direct_test_prompt_building() -> _TestResults:
    """Test prompt building."""
    print("\n📝 Testing prompt building...")
    results = _TestResults()

    from pageindex import build_augmented_prompt

    query = "What is ML?"
    context = "Machine learning is AI..."

    prompt = build_augmented_prompt(query, context)

    if query in prompt:
        results.ok("Query in prompt")
    else:
        results.fail("Query", "Not found in prompt")

    if context in prompt:
        results.ok("Context in prompt")
    else:
        results.fail("Context", "Not found in prompt")

    custom = "You are an expert."
    prompt = build_augmented_prompt(query, context, custom)
    if custom in prompt:
        results.ok("Custom instructions")
    else:
        results.fail("Custom instructions", "Not found")

    return results


def _run_direct_test_pipeline_init() -> _TestResults:
    """Test pipeline initialization."""
    print("\n🏗️  Testing pipeline init...")
    results = _TestResults()

    from pageindex import RAGPipeline, ConversationalRAG

    try:
        pipeline = RAGPipeline(SAMPLE_TREE)
        results.ok("RAGPipeline init")
    except Exception as e:
        results.fail("RAGPipeline init", str(e))

    try:
        conv = ConversationalRAG(SAMPLE_TREE)
        results.ok("ConversationalRAG init")
    except Exception as e:
        results.fail("ConversationalRAG init", str(e))

    if hasattr(pipeline, "node_mapping") and len(pipeline.node_mapping) > 0:
        results.ok("Node mapping created")
    else:
        results.fail("Node mapping", "Empty or missing")

    return results


async def _run_direct_test_api_calls() -> _TestResults:
    """Test with actual API calls (if key available)."""
    print("\n🌐 Testing API calls...")
    results = _TestResults()

    api_key = os.getenv("CHATGPT_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("  ⚠️  Skipping (no API key)")
        return results

    from pageindex import RAGPipeline

    try:
        pipeline = RAGPipeline(SAMPLE_TREE)
        result = await pipeline.query(
            "What is supervised learning?", return_details=True
        )

        if result.answer:
            results.ok("Query returned answer")
        else:
            results.fail("Query", "No answer")

        if result.retrieved_nodes:
            results.ok("Nodes retrieved")
        else:
            results.fail("Retrieval", "No nodes")

    except Exception as e:
        results.fail("API call", str(e))

    return results


def run_all_tests() -> bool:
    """Run all tests directly and return success status."""
    print(
        """
╔═══════════════════════════════════════════════════════════╗
║              PageIndex Test Suite                         ║
╚═══════════════════════════════════════════════════════════╝
"""
    )

    all_results = [
        _run_direct_test_imports(),
        _run_direct_test_node_mapping(),
        _run_direct_test_context_extraction(),
        _run_direct_test_prompt_building(),
        _run_direct_test_pipeline_init(),
        asyncio.run(_run_direct_test_api_calls()),
    ]

    total_passed = sum(r.passed for r in all_results)
    total_failed = sum(r.failed for r in all_results)
    total = total_passed + total_failed

    print(
        f"""
{'=' * 50}
RESULTS: {total_passed}/{total} passed
{'=' * 50}
"""
    )

    if total_failed == 0:
        print("✅ All tests passed!")
        return True
    else:
        print(f"❌ {total_failed} tests failed")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
