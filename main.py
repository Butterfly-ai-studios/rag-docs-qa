"""Command line entry point.

    python main.py ingest docs/          # build the index
    python main.py ask "your question"   # answer from the index
"""
import glob
import json
import sys

from rag_docs_qa.pipeline import RagPipeline


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1
    pipe = RagPipeline()
    if argv[1] == "ingest":
        total = 0
        for path in sorted(glob.glob(f"{argv[2]}/*.md") + glob.glob(f"{argv[2]}/*.txt")):
            total += pipe.ingest_file(path)
        print(f"Indexed {total} chunks.")
    elif argv[1] == "ask":
        print(json.dumps(pipe.ask(" ".join(argv[2:])), indent=2))
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
