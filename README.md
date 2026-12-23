# AiAgentRag

A lightweight Python Document Q&A CLI implementing **Retrieval-Augmented Generation (RAG)** with **OpenRouter**, **heading-aware chunking**, **inline source citations**, and **out-of-context guardrails**.

## Features

- **Zero Local Model Downloads:** Uses OpenRouter's OpenAI-compatible API (`openrouter/free`).
- **Heading-Aware Chunking:** Splits `doc.txt` by Markdown headings (`#`, `##`, `###`) with configurable character size and overlap, assigning each chunk an ID (`C1`, `C2`, ...).
- **Keyword-Overlap Retrieval:** Scores chunks against non-stopword tokens in the user's question and selects the top matching sections (`top_k=3`).
- **Source Citations:** Prints inline chunk citations (`[C1]`) and lists the retrieved section titles below each answer.
- **Out-of-Context Guardrails:**
  - *Pre-LLM check:* Short-circuits and skips the API call when no meaningful keyword overlap is found.
  - *System prompt rule:* Instructs the model to answer strictly from retrieved context or respond with `Not found in the provided document.`
- **Multi-Turn Context:** Retains the last few Q&A pairs in memory while keeping retrieved context scoped to the current turn.

## Project Structure

```text
AiAgentRag/
├── rag_chat.py   # Main RAG CLI script
├── doc.txt       # Knowledge base document (Neutrinos POC documentation)
├── .gitignore    # Excludes Python caches and .env files
└── README.md     # Project documentation
