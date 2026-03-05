import subprocess
from rag.config import LLM_MODEL


def generate_answer_stream(chunks, question):
    # HARD limit context for speed
    context = "\n".join(
        f"(page {c.get('page','')}): {c['text'][:300]}"
        for c in chunks
    )

    prompt = f"""
Answer ONLY from the context.
Answer in at most 3 short sentences.

Context:
{context}

Question:
{question}

Answer:
"""

    process = subprocess.Popen(
        ["ollama", "run", LLM_MODEL],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL
    )

    process.stdin.write(prompt.encode("utf-8"))
    process.stdin.close()

    for line in process.stdout:
        yield line.decode("utf-8", errors="ignore")
