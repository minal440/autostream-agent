"""Command-line chat with the AutoStream agent.

    python app.py            # uses Groq if GROQ_API_KEY is set, otherwise answers from the documents
    python app.py --debug    # also prints intent, answer method, grounding score and sources
"""
import sys
import uuid

from autostream.agent import AutoStreamAgent


def main() -> None:
    debug = "--debug" in sys.argv
    agent = AutoStreamAgent()
    llm = getattr(agent.llm, "model", "none (answers quoted from documents)")
    print(f"AutoStream assistant | embedder: {agent.embedder.name} | LLM: {llm}")
    print("Ask about plans, pricing, features or policies. Type 'quit' to exit.\n")
    thread = uuid.uuid4().hex
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message.lower() in {"quit", "exit"}:
            break
        if not message:
            continue
        state = agent.chat(message, thread)
        print("Bot:", state["reply"], "\n")
        if debug:
            print(f"   [intent={state.get('intent')} via {state.get('intent_method')} | "
                  f"answer={state.get('answer_method')} | grounding={state.get('grounding')} | "
                  f"sources={state.get('sources')}]\n")


if __name__ == "__main__":
    main()
