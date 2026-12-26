"""One clean take for your screen recording: three scenarios back to back."""
import time

from agent import ask, make_client, setup_logging

SCENARIOS = [
    ("1. Known order (tool-grounded answer)", "What's the status of order A123?"),
    ("2. Unknown order (honest 'not found')", "What's the status of order Z999?"),
    ("3. Chained tools (stretch goal)",
     "Amina (amina@example.com) wants to know the status of all her orders."),
]

if __name__ == "__main__":
    setup_logging()
    client = make_client()
    for title, question in SCENARIOS:
        print("\n" + "=" * 60 + f"\n{title}\nUSER: {question}\n" + "=" * 60)
        print(f"\nFINAL ANSWER: {ask(question, client=client, verbose=False)}")
        time.sleep(1)
