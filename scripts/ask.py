"""CLI smoke test.  Usage: python -m scripts.ask "your question" """
import sys

from core.assistant import build_assistant
from core.errors import AppError


def main() -> int:
    if len(sys.argv) < 2:
        print('Usage: python -m scripts.ask "your question"')
        return 2
    try:
        ans = build_assistant().ask(" ".join(sys.argv[1:]))
    except AppError as e:
        print(f"Error: {e}")
        return 1
    print(ans.text)
    for s in ans.sources:
        print(f"  [{s.ref}] {s.chunk_id}  (score {s.score})")
    if ans.generation:
        g = ans.generation
        est = "~" if g.tokens_estimated else ""
        print(f"\nretrieval {ans.retrieval_latency_s:.2f}s | generation {g.latency_s:.2f}s | "
              f"{est}{g.total_tokens} tokens | {g.model} | prompt {ans.prompt_version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
