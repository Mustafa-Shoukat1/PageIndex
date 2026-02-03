"""
PageIndex CLI Module
====================

Command-line interface for PageIndex operations.

Commands
--------
pageindex : Main entry point for tree structure generation
pageindex-rag : RAG query interface
"""

import argparse
import asyncio
import json
import os
import sys
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


def main() -> int:
    """
    Main CLI entry point for tree structure generation.
    
    Generates hierarchical tree structure from PDF or Markdown documents.
    
    Returns
    -------
    int
        Exit code (0 for success, 1 for failure)
    """
    from . import page_index_main
    from .page_index_md import md_to_tree
    from .utils import ConfigLoader
    from types import SimpleNamespace as config
    
    parser = argparse.ArgumentParser(
        prog="pageindex",
        description="PageIndex - Generate tree structure from documents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  pageindex --pdf document.pdf
  pageindex --pdf document.pdf --model gpt-4o
  pageindex --md document.md --if-add-node-summary yes

For more information: https://docs.pageindex.ai
        """,
    )
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--pdf", dest="pdf_path", type=str, help="PDF file path")
    input_group.add_argument("--md", dest="md_path", type=str, help="Markdown file path")
    
    # Model options
    parser.add_argument(
        "--model", 
        type=str, 
        default="gpt-4o-2024-11-20",
        help="LLM model to use (default: gpt-4o-2024-11-20)"
    )
    
    # PDF-specific options
    parser.add_argument(
        "--toc-check-pages", 
        type=int, 
        default=20,
        help="Pages to check for table of contents (default: 20)"
    )
    parser.add_argument(
        "--max-pages-per-node", 
        type=int, 
        default=10,
        help="Max pages per node (default: 10)"
    )
    parser.add_argument(
        "--max-tokens-per-node", 
        type=int, 
        default=20000,
        help="Max tokens per node (default: 20000)"
    )
    
    # Output options
    parser.add_argument(
        "--if-add-node-id", 
        type=str, 
        default="yes",
        choices=["yes", "no"],
        help="Add node IDs (default: yes)"
    )
    parser.add_argument(
        "--if-add-node-summary", 
        type=str, 
        default="yes",
        choices=["yes", "no"],
        help="Add node summaries (default: yes)"
    )
    parser.add_argument(
        "--if-add-doc-description", 
        type=str, 
        default="no",
        choices=["yes", "no"],
        help="Add document description (default: no)"
    )
    parser.add_argument(
        "--if-add-node-text", 
        type=str, 
        default="no",
        choices=["yes", "no"],
        help="Add full text to nodes (default: no)"
    )
    
    # Output path
    parser.add_argument(
        "-o", "--output",
        type=str,
        help="Output JSON file path (default: ./results/<filename>_structure.json)"
    )
    
    args = parser.parse_args()
    
    try:
        if args.pdf_path:
            # Validate PDF
            if not os.path.isfile(args.pdf_path):
                print(f"❌ File not found: {args.pdf_path}")
                return 1
            if not args.pdf_path.lower().endswith(".pdf"):
                print("❌ File must have .pdf extension")
                return 1
            
            print(f"📄 Processing PDF: {args.pdf_path}")
            
            # Configure options
            opt = config(
                model=args.model,
                toc_check_page_num=args.toc_check_pages,
                max_page_num_each_node=args.max_pages_per_node,
                max_token_num_each_node=args.max_tokens_per_node,
                if_add_node_id=args.if_add_node_id,
                if_add_node_summary=args.if_add_node_summary,
                if_add_doc_description=args.if_add_doc_description,
                if_add_node_text=args.if_add_node_text,
            )
            
            # Process
            result = page_index_main(args.pdf_path, opt)
            
            # Output path
            if args.output:
                output_file = args.output
            else:
                name = os.path.splitext(os.path.basename(args.pdf_path))[0]
                output_file = f"./results/{name}_structure.json"
            
        else:
            # Markdown
            if not os.path.isfile(args.md_path):
                print(f"❌ File not found: {args.md_path}")
                return 1
            
            print(f"📝 Processing Markdown: {args.md_path}")
            
            config_loader = ConfigLoader()
            opt = config_loader.load({
                "model": args.model,
                "if_add_node_summary": args.if_add_node_summary,
                "if_add_doc_description": args.if_add_doc_description,
                "if_add_node_text": args.if_add_node_text,
                "if_add_node_id": args.if_add_node_id,
            })
            
            result = asyncio.run(md_to_tree(
                md_path=args.md_path,
                if_add_node_summary=opt.if_add_node_summary == "yes",
                model=opt.model,
                if_add_doc_description=opt.if_add_doc_description == "yes",
                if_add_node_text=opt.if_add_node_text == "yes",
                if_add_node_id=opt.if_add_node_id == "yes",
            ))
            
            # Output path
            if args.output:
                output_file = args.output
            else:
                name = os.path.splitext(os.path.basename(args.md_path))[0]
                output_file = f"./results/{name}_structure.json"
        
        # Save result
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Tree structure saved to: {output_file}")
        return 0
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1


def rag_main() -> int:
    """
    RAG CLI entry point for querying documents.
    
    Returns
    -------
    int
        Exit code (0 for success, 1 for failure)
    """
    from . import RAGPipeline, ConversationalRAG, page_index_main
    from .utils import get_page_tokens, add_node_text, ConfigLoader
    
    parser = argparse.ArgumentParser(
        prog="pageindex-rag",
        description="PageIndex RAG - Query documents using tree-based retrieval",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  pageindex-rag --structure tree.json --query "What is the main topic?"
  pageindex-rag --pdf document.pdf --query "Summarize section 2"
  pageindex-rag --structure tree.json --interactive

For more information: https://docs.pageindex.ai
        """,
    )
    
    # Input
    parser.add_argument("--pdf", type=str, help="PDF file path")
    parser.add_argument("--structure", type=str, help="Pre-built structure JSON")
    
    # Query options
    parser.add_argument("-q", "--query", type=str, help="Question to ask")
    parser.add_argument("-i", "--interactive", action="store_true", help="Interactive mode")
    
    # Model
    parser.add_argument("--model", default="gpt-4o-2024-11-20", help="LLM model")
    
    # Output
    parser.add_argument("-v", "--verbose", action="store_true", default=True)
    
    args = parser.parse_args()
    
    # Validation
    if not args.structure and not args.pdf:
        parser.error("Provide --pdf or --structure")
    if not args.query and not args.interactive:
        parser.error("Provide --query or --interactive")
    
    try:
        tree = None
        
        # Load structure
        if args.structure:
            print(f"📂 Loading: {args.structure}")
            with open(args.structure, "r", encoding="utf-8") as f:
                data = json.load(f)
            tree = data.get("structure", data)
        
        # Process PDF
        if args.pdf:
            if not os.path.isfile(args.pdf):
                print(f"❌ File not found: {args.pdf}")
                return 1
            
            print(f"📄 Loading PDF: {args.pdf}")
            pdf_pages = get_page_tokens(args.pdf)
            print(f"   {len(pdf_pages)} pages")
            
            if tree is None:
                print("🌲 Generating tree structure...")
                from types import SimpleNamespace as config
                opt = ConfigLoader().load({
                    "model": args.model,
                    "if_add_node_summary": "yes",
                    "if_add_node_text": "yes",
                })
                result = page_index_main(args.pdf, opt)
                tree = result.get("structure", result)
            else:
                add_node_text(tree, pdf_pages)
        
        # Execute
        if args.interactive:
            pipeline = ConversationalRAG(tree, model=args.model)
            return asyncio.run(_run_interactive(pipeline))
        else:
            pipeline = RAGPipeline(tree, model=args.model)
            return asyncio.run(_run_query(pipeline, args.query, args.verbose))
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1


async def _run_query(pipeline, query: str, verbose: bool) -> int:
    """Execute single query."""
    from . import RAGResult
    
    print(f"\n📝 Query: {query}")
    print("⏳ Processing...\n")
    
    result = await pipeline.query(query, return_details=True)
    
    print("=" * 60)
    print("ANSWER:")
    print("=" * 60)
    print(result.answer)
    
    if verbose and isinstance(result, RAGResult):
        print("\n" + "-" * 60)
        print(f"Retrieved {len(result.retrieved_nodes)} sections:")
        for s in result.sections:
            print(f"  • [{s['node_id']}] {s['title']} (Pages {s['pages']})")
    print("=" * 60)
    
    return 0


async def _run_interactive(pipeline) -> int:
    """Run interactive mode."""
    print("\n🔄 Interactive Mode (type 'quit' to exit, 'clear' to reset)")
    print("-" * 60)
    
    while True:
        try:
            query = input("\n❓ Question: ").strip()
            if not query:
                continue
            if query.lower() == "quit":
                break
            if query.lower() == "clear":
                pipeline.clear_history()
                print("🗑️  History cleared.")
                continue
            
            result = await pipeline.chat(query, return_details=True)
            print(f"\n💬 Answer: {result.answer}")
            
        except (KeyboardInterrupt, EOFError):
            break
    
    print("\n👋 Goodbye!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
