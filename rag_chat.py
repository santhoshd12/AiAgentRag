import os
import re
from pathlib import Path
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

MODEL = "openrouter/free"
DOC_PATH = "doc.txt"
MIN_OVERLAP_SCORE = 1


def load_doc(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing {path}. Create it with your reference text first.")
    return p.read_text(encoding="utf-8")


def chunk_with_headings(text: str, size: int = 500, overlap: int = 80) -> list[dict]:
    chunks = []
    current_section = "General"
    buffer = []
    buffer_len = 0

    def flush():
        nonlocal buffer, buffer_len
        content = "\n".join(buffer).strip()
        if content:
            chunks.append({
                "id": f"C{len(chunks) + 1}",
                "section": current_section,
                "text": content,
            })
        tail = content[-overlap:] if overlap > 0 and len(content) > overlap else ""
        buffer = [tail] if tail else []
        buffer_len = len(tail)

    for line in text.splitlines():
        heading_match = re.match(r"^#{1,3}\s+(.+)$", line.strip())
        if heading_match:
            flush()
            current_section = heading_match.group(1).strip()
            continue

        buffer.append(line)
        buffer_len += len(line) + 1
        if buffer_len >= size:
            flush()

    flush()
    return chunks


def tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    stopwords = {"the", "is", "are", "a", "an", "to", "of", "in", "for", "on", "what", "how", "which", "do", "does"}
    return tokens - stopwords


def retrieve_chunks(question: str, chunks: list[dict], top_k: int = 3) -> list[dict]:
    q_tokens = tokenize(question)
    if not q_tokens:
        return []

    scored = []
    for idx, chunk in enumerate(chunks):
        c_tokens = tokenize(f"{chunk['section']} {chunk['text']}")
        overlap = len(q_tokens & c_tokens)
        if overlap >= MIN_OVERLAP_SCORE:
            scored.append((overlap, -idx, chunk))

    scored.sort(reverse=True)
    return [item[2] for item in scored[:top_k]]


chunks = chunk_with_headings(load_doc(DOC_PATH))
history = []

SYSTEM_PROMPT = (
    "You are a strict document Q&A assistant. Answer ONLY using the provided [C#] context blocks. "
    "Do not use outside knowledge or assumptions. "
    "If the context does not contain enough information to answer, reply strictly with: "
    "'Not found in the provided document.' "
    "When answering, cite supporting chunk IDs inline like [C1]."
)

while True:
    q = input("\nAsk a question (or 'exit'): ").strip()
    if not q or q.lower() == "exit":
        break

    matched = retrieve_chunks(q, chunks)
    if not matched:
        print("\nNot found in the provided document.")
        print("Sources: none")
        continue

    context = "\n\n".join(
        f"[{c['id']} | {c['section']}]\n{c['text']}" for c in matched
    )

    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + history[-6:]
        + [{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q}"}]
    )

    resp = client.chat.completions.create(model=MODEL, messages=messages)
    answer = (resp.choices[0].message.content or "").strip()

    history.append({"role": "user", "content": q})
    history.append({"role": "assistant", "content": answer})

    print("\n" + answer)
    sources = ", ".join(f"{c['id']} ({c['section']})" for c in matched)
    print(f"Sources: {sources}")