#!/usr/bin/env python3
"""
RAG Memory System - Command Line Chat Interface

Usage:
    uv run python chat.py
    uv run python chat.py --user myname
    uv run python chat.py --simple  # Without RAG, just memory
    uv run python chat.py --debug   # Show memory retrieval details
"""
import sys
import os
import argparse
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

DEBUG = False


def print_header():
    print("\n" + "=" * 60)
    print("  RAG MEMORY SYSTEM - Chat Interface")
    print("=" * 60)
    print("  Commands:")
    print("    /quit or /exit  - Exit the chat")
    print("    /new            - Start a new session")
    print("    /history        - Show conversation history")
    print("    /facts          - Show known facts about you")
    print("    /sessions       - Show your past sessions")
    print("    /help           - Show this help")
    print("=" * 60 + "\n")


def show_history(session_id: str):
    from memory.storage import memory_storage
    messages = memory_storage.get_conversation_history(session_id, limit=20)

    if not messages:
        print("\n  No messages in this session yet.\n")
        return

    print("\n" + "-" * 40)
    print("  Conversation History")
    print("-" * 40)
    for msg in messages:
        role = "You" if msg['role'] == 'user' else "AI"
        print(f"  [{role}]: {msg['content'][:100]}{'...' if len(msg['content']) > 100 else ''}")
    print("-" * 40 + "\n")


def show_facts(user_id: str):
    from memory.entity_extraction import entity_extractor
    entities = entity_extractor.get_user_entities(user_id)

    if not entities:
        print("\n  No facts known about you yet.\n")
        return

    print("\n" + "-" * 40)
    print("  Known Facts About You")
    print("-" * 40)
    for entity in entities:
        print(f"  - {entity['name']}: {entity['value']} ({entity['type']})")
    print("-" * 40 + "\n")


def show_sessions(user_id: str):
    from memory.storage import memory_storage
    sessions = memory_storage.get_user_sessions(user_id, limit=10)

    if not sessions:
        print("\n  No past sessions found.\n")
        return

    print("\n" + "-" * 40)
    print("  Your Past Sessions")
    print("-" * 40)
    for i, session in enumerate(sessions, 1):
        print(f"  {i}. {session['session_id'][:8]}... ({session['message_count']} messages)")
    print("-" * 40 + "\n")


def chat_loop(user_id: str, use_rag: bool = True, debug: bool = False):
    from rag.chain import rag_chain
    from memory.retrieval import memory_retrieval
    from memory.storage import memory_storage

    session_id = str(uuid.uuid4())

    print_header()
    print(f"  User ID: {user_id}")
    print(f"  Session: {session_id[:8]}...")
    print(f"  Mode: {'RAG + Memory' if use_rag else 'Memory Only'}")
    if debug:
        print(f"  Debug: ON (showing memory retrieval details)")
    print()

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            # Handle commands
            if user_input.lower() in ['/quit', '/exit', '/q']:
                print("\nGoodbye! Your conversation has been saved.\n")
                break

            elif user_input.lower() == '/new':
                session_id = str(uuid.uuid4())
                print(f"\n  New session started: {session_id[:8]}...\n")
                continue

            elif user_input.lower() == '/history':
                show_history(session_id)
                continue

            elif user_input.lower() == '/facts':
                show_facts(user_id)
                continue

            elif user_input.lower() == '/sessions':
                show_sessions(user_id)
                continue

            elif user_input.lower() == '/help':
                print_header()
                continue

            elif user_input.lower() == '/debug':
                debug = not debug
                print(f"\n  Debug mode: {'ON' if debug else 'OFF'}\n")
                continue

            # Debug: Show what memory will be retrieved
            if debug:
                print("\n  [DEBUG] Memory Retrieval:")

                # Recent context from current session
                recent = memory_retrieval.get_recent_context(session_id, limit=10)
                print(f"    - Recent messages (this session): {len(recent)}")

                # Semantic search across all conversations
                semantic = memory_retrieval.semantic_search(user_id, user_input, limit=5)
                print(f"    - Semantic search results: {len(semantic)}")
                for i, s in enumerate(semantic[:3]):
                    print(f"      [{i+1}] similarity={s['similarity']:.2f}: {s['content'][:50]}...")

                # Total messages in DB for this user
                sessions = memory_storage.get_user_sessions(user_id, limit=100)
                total_msgs = sum(s['message_count'] for s in sessions)
                print(f"    - Total messages in DB: {total_msgs}")
                print()

            # Regular chat
            print("AI: ", end="", flush=True)

            if use_rag:
                result = rag_chain.query(
                    user_id=user_id,
                    session_id=session_id,
                    question=user_input,
                    use_memory=True,
                    use_rag=True
                )
                print(result['answer'])
            else:
                answer = rag_chain.simple_chat(
                    user_id=user_id,
                    session_id=session_id,
                    message=user_input
                )
                print(answer)

            print()

        except KeyboardInterrupt:
            print("\n\nGoodbye! Your conversation has been saved.\n")
            break
        except Exception as e:
            print(f"\n  Error: {e}\n")


def main():
    parser = argparse.ArgumentParser(description="RAG Memory System CLI Chat")
    parser.add_argument('--user', '-u', default='cli_user', help='User ID (default: cli_user)')
    parser.add_argument('--simple', '-s', action='store_true', help='Simple mode without RAG')
    parser.add_argument('--debug', '-d', action='store_true', help='Show memory retrieval details')

    args = parser.parse_args()

    chat_loop(user_id=args.user, use_rag=not args.simple, debug=args.debug)


if __name__ == "__main__":
    main()
