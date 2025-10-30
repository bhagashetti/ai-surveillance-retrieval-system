# src/rag_qa.py
# RAG Q&A over Pinecone-indexed frame metadata.
# Prefers a local LLM via Ollama; falls back to a deterministic summary if unavailable.

import os
import sys
from typing import List, Dict, Any
from dotenv import load_dotenv
from jinja2 import Template

# Our Pinecone retriever wrapper
from retriever import PineconeFrameRetriever

# Try to import the Ollama backend from LangChain.
# If not installed or not running, we'll fallback.
try:
    from langchain_community.llms import Ollama
    _HAS_OLLAMA = True
except Exception:
    _HAS_OLLAMA = False


load_dotenv()

# ---------------------------
# Prompt templates
# ---------------------------

SYSTEM_PROMPT = """You are an assistant for surveillance video analysis.
You will receive a user question and a list of retrieved frame summaries (captions + metadata).
Answer concisely using ONLY the provided context. If something is unknown from the context, state that clearly.
Always include a short summary and a bulleted list of the matched frame IDs with timestamps and paths."""

USER_PROMPT_TMPL = Template(
"""Question: {{ question }}

Context (top-{{ k }} frames):
{{ context }}

Instructions:
- Summarize what the retrieved frames indicate in relation to the question.
- If timing matters, list timestamps.
- Include a bullet list of matched frame IDs with their paths for quick review.
- Do NOT fabricate information not present in the context.

Answer:
"""
)

# ---------------------------
# Helpers
# ---------------------------

def build_context_snippets(hits: List[Dict[str, Any]]) -> str:
    """Render a compact, line-based context from retriever hits."""
    lines = []
    for h in hits:
        md = h["metadata"]
        line = (
            f"- id: {h['id']} | score: {h['score']:.3f} | "
            f"timestamp: {md.get('timestamp')} | people: {md.get('n_people')} | "
            f"brightness: {md.get('brightness')} | tags: {md.get('tags')} | "
            f"caption: {md.get('caption')} | path: {md.get('path')}"
        )
        lines.append(line)
    return "\n".join(lines)


def load_llm():
    """
    Try to create an Ollama LLM client if available.
    Reads model name and URL from env, else uses sensible defaults.
    Returns an LLM instance or None (if Ollama is not present or fails).
    """
    if not _HAS_OLLAMA:
        print("[WARN] langchain-community Ollama backend not installed. Falling back.")
        return None

    model = os.getenv("OLLAMA_MODEL", "llama2")   # e.g. "llama2", "llama3.1", "mistral"
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    try:
        print(f"[INFO] Using Ollama at {base_url} with model: {model}")
        llm = Ollama(model=model, base_url=base_url, temperature=0.2)
        # Quick probe: some backends lazily connect; run a tiny noop prompt.
        _ = llm("ok")  # If server down, this likely raises.
        return llm
    except Exception as e:
        print(f"[WARN] Ollama not reachable or model not pulled ({e}). Falling back.")
        return None


def fallback_answer(question: str, hits: List[Dict[str, Any]]) -> str:
    """Deterministic, non-LLM summary so you can test the RAG wiring without a model."""
    if not hits:
        return f"No matching frames retrieved for: {question}"

    # Simple aggregate stats
    people_counts = [h["metadata"].get("n_people", 0) for h in hits]
    avg_bright = (
        sum(h["metadata"].get("brightness", 0.0) for h in hits) / len(hits)
        if hits else 0.0
    )

    lines = []
    lines.append("Summary (fallback, no LLM):")
    lines.append(f"- Top {len(hits)} frames avg brightness ≈ {avg_bright:.1f}")
    lines.append(f"- People counts by rank: {people_counts}")
    lines.append("")
    lines.append("Matches:")
    for h in hits:
        md = h["metadata"]
        lines.append(
            f"  • id={h['id']} | ts={md.get('timestamp')} | path={md.get('path')} | "
            f"caption={md.get('caption')} | people={md.get('n_people')} | "
            f"brightness={md.get('brightness')} | tags={md.get('tags')}"
        )
    return "\n".join(lines)


def answer_with_llm(llm, question: str, hits: List[Dict[str, Any]], k: int) -> str:
    """Render the final prompt and get an answer from the LLM."""
    context = build_context_snippets(hits)
    prompt = SYSTEM_PROMPT + "\n\n" + USER_PROMPT_TMPL.render(
        question=question, k=k, context=context
    )
    try:
        return llm(prompt)
    except Exception as e:
        # If the model fails mid-call, fall back
        print(f"[WARN] LLM call failed ({e}). Falling back to deterministic summary.")
        return fallback_answer(question, hits)


def answer_question(question: str, k: int = 5) -> str:
    """Main entry: retrieve from Pinecone, then answer via LLM or fallback."""
    retriever = PineconeFrameRetriever()
    hits = retriever.search(question, k=k)

    llm = load_llm()
    if llm is None:
        return fallback_answer(question, hits)
    return answer_with_llm(llm, question, hits, k)


# ---------------------------
# CLI
# ---------------------------

def main():
    print("Ask a question about your frames (e.g., 'Do we see a person?', 'low light scenes with people'). Ctrl+C to exit.")
    while True:
        try:
            q = input("\nQ> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Exiting.")
            break

        if not q:
            continue

        ans = answer_question(q, k=5)
        print("\n" + "="*80 + "\n" + ans + "\n" + "="*80 + "\n")


if __name__ == "__main__":
    # Optional: quick sanity check for Pinecone env before starting interactive loop
    missing = []
    for key in ("PINECONE_API_KEY", "PINECONE_INDEX_NAME", "PINECONE_NAMESPACE"):
        if not os.getenv(key):
            missing.append(key)
    if missing:
        print(f"[WARN] Missing env vars: {', '.join(missing)}. Check your .env if you run into issues.", file=sys.stderr)

    main()
