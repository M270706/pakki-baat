"""Command line: python main.py "What is overfitting?" --docs data/sample"""
import argparse

from agentic_rag import Assistant


def show(result) -> None:
    print(f"\n{result.answer}\n")
    for number, chunk in result.sources:
        print(f"  [{number}] {chunk.citation}")
    print("\n" + "\n".join(f"  - {step}" for step in result.trace))
    print(f"  ({result.mode}, {result.seconds:.2f}s)\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions about your documents")
    parser.add_argument("question", nargs="?", help="leave empty for a chat session")
    parser.add_argument("--docs", default="data/sample", help="folder of documents")
    args = parser.parse_args()

    assistant = Assistant()
    count = assistant.add_folder(args.docs)
    if not count:
        parser.error(f"no readable documents found in {args.docs}")
    print(f"Indexed {count} chunks | {assistant.brain.name} | {assistant.retriever.mode} search")

    if args.question:
        show(assistant.ask(args.question))
        return
    history = []
    while question := input("Question (Enter to quit): ").strip():
        history.append(assistant.ask(question, history))
        show(history[-1])


if __name__ == "__main__":
    main()
