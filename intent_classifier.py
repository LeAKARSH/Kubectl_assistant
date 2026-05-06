"""
Deterministic intent classifier using keywords + optional embedding fallback.
"""
import re
from typing import Set

# Keywords for kubectl actions
KUBECTL_ACTION_WORDS: Set[str] = {
    "get", "list", "show", "display", "fetch", "retrieve",
    "delete", "remove", "kill", "terminate",
    "create", "make", "spin up", "launch",
    "scale", "resize", "replicas",
    "logs", "tail", "view logs",
    "exec", "execute", "enter", "access",
    "describe", "inspect", "details",
    "expose", "publish",
    "run", "deploy",
    "apply", "manifest",
    "restart", "reboot",
    "rollback", "undo", "revert",
    "set image", "update image",
    "top", "resource usage",
    "config", "switch context",
    "port forward",
}
# Keywords for document queries
DOC_QUERY_WORDS: Set[str] = {
    "summarize", "summary", "explain", "what does the doc say",
    "find in pdf", "what is in the document", "according to the file",
    "chart", "table", "figure", "diagram",
    "document", "pdf", "word file", "upload", "attached file",
    "analyze", "analysis", "review", "read",
}

def classify_intent(user_input: str) -> str:
    """
    Returns one of: 'kubectl', 'document', 'hybrid', 'clarify'.
    """
    text = user_input.lower()
    kubectl_hits = any(word in text for word in KUBECTL_ACTION_WORDS)
    doc_hits = any(word in text for word in DOC_QUERY_WORDS)

    if kubectl_hits and doc_hits:
        return "hybrid"
    elif kubectl_hits:
        return "kubectl"
    elif doc_hits:
        return "document"
    else:
        # If nothing matches, try a simple embedding check (optional)
        # For now, return clarify
        return "clarify"