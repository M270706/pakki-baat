"""Command line: python main.py "Which products are running low?" """
import argparse

from store_assistant import Assistant


def show(result) -> None:
    print(f"\n{result.answer}\n")
    for number, chunk in result.sources:
        print(f"  [{number}] {chunk.citation}")
    print("\n".join(f"  - {step}" for step in result.trace))
    if result.proposal:
        print("  - Stock changes can only be confirmed in the app")
    print(f"  ({result.mode}, {result.seconds:.2f}s)\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pakki Baat: ask the store assistant")
    parser.add_argument("question", nargs="?", help="leave empty for a chat session")
    args = parser.parse_args()
    assistant = Assistant()
    print(f"Model: {assistant.brain.name} | Search: {assistant.retriever.mode}")
    if args.question:
        show(assistant.ask(args.question))
        return
    history = []
    while question := input("Question (Enter to quit): ").strip():
        history.append(assistant.ask(question, history))
        show(history[-1])


if __name__ == "__main__":
    main()
