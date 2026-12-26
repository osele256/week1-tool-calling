"""CLI: python main.py "What's the status of order A123?" (add --quiet to hide raw responses)"""
import sys

from agent import ask, setup_logging

if __name__ == "__main__":
    setup_logging()
    args = [a for a in sys.argv[1:] if a != "--quiet"]
    question = " ".join(args) or "What's the status of order A123?"
    print(f"USER: {question}")
    answer = ask(question, verbose="--quiet" not in sys.argv)
    print(f"\n=== FINAL ANSWER ===\n{answer}")
