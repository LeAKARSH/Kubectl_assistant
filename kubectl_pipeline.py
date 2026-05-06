"""
Thin wrapper around main.py kubectl generation.
"""
import main


def generate_kubectl(user_message: str, history=None) -> dict:
    """Returns dict with 'command', 'reasoning', 'clarify'."""
    return main.generate(user_message, history)


def get_kubectl_rag_collection():
    """Return the Chroma collection for kubectl docs (or None)."""
    return main.rag_collection