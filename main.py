"""
Kubernetes Command Generator with RAG + LLM - Rich CLI Version
Enhanced UI with banners, spinners, and slash commands.
"""
import os
import re
import shlex
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Set

from dotenv import load_dotenv
load_dotenv()  # This loads the variables from .env into your environment


# -------------------------------------------------------------------
# Rich UI imports
# -------------------------------------------------------------------
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.markdown import Markdown
    from rich.prompt import Prompt
    from rich.progress import Progress, SpinnerColumn, TextColumn
except ImportError as e:
    print(f"ERROR: Missing required package: {e}")
    print("Please install: pip install rich")
    sys.exit(1)

console = Console()

# ============================== Config ==============================
SELF_TEST_MODE = "--self-test" in sys.argv

BASE_MODEL_PATH = os.getenv("BASE_MODEL_PATH", str(Path(__file__).parent / "merged_coder_1.5b"))
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "")
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "k8s_rag_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "kubectl_docs")
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
HF_DATASET_NAMES = [
    "ComponentSoft/k8s-kubectl-cot-20k",
    "ComponentSoft/k8s-kubectl-35k",
    "ComponentSoft/k8s-kubectl",
    "sozercan/k8s-instructions",
]
HF_SPLIT = "train"
LOCAL_DATASET_FILES = []
INITIAL_RETRIEVE_K = int(os.getenv("INITIAL_RETRIEVE_K", "24"))
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", "4"))
DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "0.65"))
LEXICAL_WEIGHT = float(os.getenv("LEXICAL_WEIGHT", "0.35"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "200"))
RETRIEVAL_DEBUG = os.getenv("RETRIEVAL_DEBUG", "true").lower() == "true"
USE_RERANKER = os.getenv("USE_RERANKER", "true").lower() == "true"
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
USE_8BIT = os.getenv("USE_8BIT", "false").lower() == "true"

# Global RAG toggle
use_rag = True  # Start with RAG enabled (if available)

# -------------------------------------------------------------------
# Banner and UI helpers
# -------------------------------------------------------------------
def print_banner():
    rag_status = "[green]ENABLED[/green]" if use_rag else "[red]DISABLED[/red]"
    banner = """
╦╔═ ╦ ╦ ╔╗  ╔═╗ ╔═╗ ╔╦╗ ╦     ╔═╗ ╔═╗ ╔═╗ ╦ ╔═╗ ╔╦╗ ╔═╗ ╔╗╔ ╔╦╗
╠╩╗ ║ ║ ╠╩╗ ║╣  ║    ║  ║     ╠═╣ ╚═╗ ╚═╗ ║ ╚═╗  ║  ╠═╣ ║║║  ║ 
╩ ╩ ╚═╝ ╚═╝ ╚═╝ ╚═╝  ╩  ╩═╝   ╩ ╩ ╚═╝ ╚═╝ ╩ ╚═╝  ╩  ╩ ╩ ╝╚╝  ╩ 
"""
    console.print(banner, style="bold cyan")
    console.print(Panel.fit(
        "[bold yellow]Kubernetes Command Generator (Advanced RAG + CoT)[/bold yellow]\n"
        f"RAG Context: {rag_status} | Chain-of-Thought: [green]ENABLED[/green]\n\n"
        "Type your request in natural language. The assistant will generate kubectl commands\n"
        "using step-by-step reasoning internally for better accuracy.\n\n"
        "[dim]Commands: /help  /examples  /rag on|off|rebuild  /clear  /exit[/dim]",
        border_style="green"
    ))

def show_examples():
    table = Table(title="Example Queries", style="cyan")
    table.add_column("Natural Language", style="yellow")
    table.add_column("Expected kubectl Command", style="green")
    examples = [
        ("List all pods in dev namespace", "kubectl get pods -n dev"),
        ("Get logs from pod api-server and follow", "kubectl logs api-server -f"),
        ("Expose deployment my-app on port 80 as ClusterIP", "kubectl expose deployment my-app --port=80 --type=ClusterIP"),
        ("Create deployment frontend using image nginx with 3 replicas", "kubectl create deployment frontend --image=nginx --replicas=3"),
        ("Update the image of deployment web to nginx:1.26", "kubectl set image deployment/web nginx=nginx:1.26"),
        ("Create a pod named busybox-test that runs the command sleep 1000", "kubectl run busybox-test --image=busybox --command -- sleep 1000"),
    ]
    for nl, cmd in examples:
        table.add_row(nl, cmd)
    console.print(table)

def show_help():
    rag_status = "[green]ENABLED[/green]" if use_rag else "[red]DISABLED[/red]"
    rag_available_status = "[green]AVAILABLE[/green]" if rag_collection else "[red]NOT AVAILABLE[/red]"
    help_text = f"""
[bold]Available Commands:[/bold]
  /help         - Show this help message
  /examples     - Show example queries
  /rag on       - Enable RAG context retrieval
  /rag off      - Disable RAG context retrieval
  /rag rebuild  - Force rebuild the RAG database (delete existing and re‑create)
  /train        - Trigger LoRA fine-tuning using collected user feedback
  /clear        - Clear the screen
  /exit         - Quit the assistant

[bold]RAG Database:[/bold] {rag_available_status}
[bold]Current RAG Status:[/bold] {rag_status}

[bold]Chain-of-Thought Reasoning:[/bold]
  The model uses internal step-by-step reasoning (CoT) to improve accuracy.
  To display the reasoning for debugging, set: [yellow]SHOW_REASONING=true[/yellow]

[bold]Tips:[/bold]
  - RAG adds relevant Kubernetes documentation to improve accuracy.
  - When RAG is off, the model relies on its fine‑tuned knowledge and rule‑based fallback.
  - If RAG shows as "NOT AVAILABLE", run with proper database path or rebuild it.
"""
    console.print(Panel(help_text, title="Help"))

# ============================== Command Schema ==============================
ALLOWED_FLAGS = {
    "logs": {"-n", "-c", "--previous", "-f", "--follow"},
    "exec": {"-n", "-c", "-i", "-t", "-it", "--"},
    "scale": {"-n", "--replicas"},
    "get": {"-n", "-l", "--all-namespaces", "-A", "-o", "--field-selector", "--sort-by"},
    "describe": {"-n"},
    "restart": {"-n"},
    "run": {"--image", "--port", "--env", "--labels", "--restart", "-n", "--command", "--"},
    "expose": {"--port", "--type", "--target-port", "--name", "--protocol", "-n"},
    "apply": {"-f", "-n", "--dry-run", "-R"},
    "delete": {"-n", "-l", "-f", "--grace-period", "--force"},
    # Widened: added --port, --command, -- to cover valid create deployment/run patterns
    "create": {"-n", "-f", "--dry-run", "--image", "--replicas", "--port", "--command", "--",
               "--from-literal", "--from-file", "--from-env-file"},
    "set": {"-n", "--env", "--image"},
    "config": {"--current", "--namespace", "--cluster", "--user"},
}
VALID_SUBCOMMANDS: Set[str] = {
    "get", "list", "create", "apply", "delete", "describe", "logs", "exec",
    "scale", "expose", "set", "rollout", "run", "config", "label", "annotate",
    "patch", "replace", "edit", "explain", "version", "cluster-info", "api-resources",
    "api-versions", "top", "cordon", "uncordon", "drain", "taint", "wait",
}
EXPLANATION_STOP_WORDS: Set[str] = {
    "syntax", "question", "description", "example", "note", "reason",
    "explanation", "because", "steps",
    "output", "result", "answer", "here", "follows", "is", "are",
}

# ============================== Utilities ==============================
def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def split_command_tokens(command: str) -> List[str]:
    try:
        return shlex.split(command)
    except ValueError:
        return command.split()

def extract_command_flags(command: str) -> List[str]:
    """Extract flags, ignoring arguments after '--'."""
    flags = []
    double_dash_seen = False
    for tok in split_command_tokens(command):
        if double_dash_seen:
            continue   # everything after -- is not a flag
        if tok == "--":
            flags.append(tok)
            double_dash_seen = True
            continue
        if tok.startswith("-"):
            if "=" in tok and tok.startswith("--"):
                flags.append(tok.split("=", 1)[0])
            else:
                flags.append(tok)
    return flags

def command_has_any_flag(command: str, candidates: set) -> bool:
    flags = set(extract_command_flags(command))
    return any(flag in flags for flag in candidates)

def command_has_label_selector(command: str) -> bool:
    tokens = split_command_tokens(command)
    for i, tok in enumerate(tokens):
        if tok == "-l" and i + 1 < len(tokens):
            return True
        if tok == "--selector" and i + 1 < len(tokens):
            return True
        if tok.startswith("--selector="):
            return True
    return False

def tokenize_for_lexical_score(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_.-]+", text.lower())

def lexical_overlap_score(query: str, doc: str) -> float:
    q_tokens = tokenize_for_lexical_score(query)
    d_tokens = tokenize_for_lexical_score(doc)
    if not q_tokens or not d_tokens:
        return 0.0
    q_counts = Counter(q_tokens)
    d_counts = Counter(d_tokens)
    overlap = sum(min(q_counts[tok], d_counts.get(tok, 0)) for tok in q_counts)
    return overlap / max(len(q_tokens), 1)

def min_max_scale(values: List[float]) -> List[float]:
    if not values:
        return values
    lo = min(values)
    hi = max(values)
    if hi == lo:
        return [1.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]

def chunk_text(text: str, chunk_size: int = 220, overlap: int = 40) -> List[str]:
    words = text.split()
    chunks = []
    i = 0
    step = max(chunk_size - overlap, 1)
    while i < len(words):
        chunk = " ".join(words[i: i + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
        i += step
    return chunks

def user_explicitly_mentions_service_type(user_input: str) -> bool:
    text = user_input.lower()
    return any(term in text for term in ["clusterip", "cluster ip", "nodeport", "node port", "loadbalancer", "load balancer"])

def user_explicitly_mentions_run_port(user_input: str) -> bool:
    text = user_input.lower()
    patterns = [
        r"(run|create)\s+(?:a\s+)?pod.*(?:on|using|with)\s+port\s+\d+",
        r"(container|pod)\s+port\s+\d+",
        r"expose\s+container\s+port\s+\d+",
        r"listen(?:ing)?\s+on\s+port\s+\d+",
    ]
    return any(re.search(pattern, text) for pattern in patterns)

NAME_STOPWORDS: Set[str] = {
    "interactively", "interactive", "temporary", "temp", "shell",
    "service", "deployment", "pod", "container", "namespace", "clusterip",
    "nodeport", "loadbalancer", "default", "exit",
    # prepositions / articles that leak in via regex
    "to", "of", "a", "an", "the", "in", "at", "by", "for", "on", "up", "all",
    "its", "my", "your", "our", "this", "that",
    # common adjectives that appear before resource names in natural language
    "last", "first", "new", "old", "current", "previous", "next",
    "latest", "recent", "specific", "given", "existing", "running",
}

def is_valid_resource_name(candidate: Optional[str]) -> bool:
    if not candidate:
        return False
    cleaned = candidate.strip().rstrip(".,:;").lower()
    return cleaned not in NAME_STOPWORDS


def slot_confidence(slots: Dict[str, Any], requested_actions: List[str]) -> float:
    """Return a 0.0–1.0 confidence score for how completely the slot extractor
    understood the user request.

    Rules:
    - No action detected        → very low (0.1)
    - Action but no resource    → medium-low (0.4)
    - Action + resource         → medium (0.6)
    - Action + resource + name  → high (0.8)
    - All key slots filled      → full (1.0)

    A score below CONFIDENCE_THRESHOLD causes the pipeline to ask the user
    for clarification instead of guessing.
    """
    if not requested_actions:
        return 0.1

    score = 0.3  # base: at least one action detected
    if slots.get("resource"):
        score += 0.2
    if slots.get("name"):
        score += 0.2
    # Action-specific key slots
    action = requested_actions[0] if requested_actions else ""
    if action in {"scale"} and slots.get("replicas"):
        score += 0.15
    if action in {"run", "create"} and slots.get("image"):
        score += 0.15
    if action in {"expose"} and slots.get("port"):
        score += 0.15
    if action in {"logs", "exec", "describe", "delete", "restart", "rollback"} and slots.get("name"):
        score += 0.15
    if action in {"get", "top"}:
        # get/top are fine even without a name
        score += 0.15
    if slots.get("namespace"):
        score += 0.05  # small bonus for explicit namespace
    return min(score, 1.0)


# Minimum confidence below which the assistant asks for clarification
# rather than emitting a potentially wrong command.
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.10"))
# Confidence above which the rule-based answer is trusted without the LLM
RULE_TRUST_THRESHOLD = float(os.getenv("RULE_TRUST_THRESHOLD", "0.65"))

def user_requests_ephemeral_interactive_pod(user_input: str) -> bool:
    text = user_input.lower()
    interactive = any(term in text for term in ["interactive", "interactively", "shell", "/bin/sh", "sh", "bash"])
    cleanup = any(term in text for term in ["delete it after exit", "delete after exit", "remove after exit", "then exits", "and then exits", "temporary"])
    return "run" in text and "pod" in text and interactive and cleanup

# ============================== Enhanced Slot Extraction ==============================
ACTION_SYNONYMS = {
    "get": ["list", "show", "display", "fetch", "retrieve", "what are", "give me", "show me",
            "what's running", "whats running", "what is running", "how many", "check status",
            "see all", "view all", "look at all"],
    "logs": ["log", "tail", "view logs", "see logs", "print logs", "show logs",
             "check logs", "view log", "read logs", "output of"],
    "delete": ["remove", "kill", "terminate", "erase", "tear down", "bring down",
               "take down", "shut down", "destroy", "wipe", "nuke", "drop"],
    "scale": ["resize", "change replicas", "adjust replicas", "set replicas",
              "scale up", "scale down", "increase replicas", "decrease replicas",
              "add more pods", "add more instances", "bump replicas"],
    "restart": ["reboot", "reset", "reload", "redeploy", "cycle", "bounce"],
    "rollback": ["roll back", "rollback", "undo", "revert", "go back",
                 "previous revision", "previous version", "last version", "downgrade"],
    "describe": ["inspect", "details", "info", "information about", "show details",
                 "what's wrong", "check", "status of", "look at"],
    "exec": ["run command", "execute", "enter", "access", "connect to",
             "ssh into", "shell into", "go into", "open shell", "bash into", "attach"],
    "set_image": ["update image", "change image", "set image", "upgrade image", "new image",
                  "bump image", "push image", "switch image", "use image"],
    "top": ["resource usage", "cpu usage", "memory usage", "ram usage", "how much cpu",
            "how much memory", "metrics", "utilization"],
    "port_forward": ["port forward", "port-forward", "forward port", "expose locally",
                     "local tunnel", "map port"],
}

ACTION_PATTERNS = {
    "create": [r"\bcreate\b", r"\bspin up\b", r"\blaunch\b", r"\bnew\b"],
    "get": [
        r"\bget\b", r"\blist\b", r"\bshow\b", r"\bdisplay\b", r"\bfetch\b",
        r"\bretrieve\b", r"\bwhat are\b", r"\bgive me\b", r"\bshow me\b",
        r"\bwhat(?:'s| is) running\b", r"\bhow many\b", r"\bsee all\b", r"\bview all\b",
    ],
    "delete": [
        r"\bdelete\b", r"\bremove\b", r"\bkill\b", r"\bterminate\b", r"\berase\b",
        r"\bbring down\b", r"\btake down\b", r"\bshut down\b", r"\btear down\b",
        r"\bdestroy\b", r"\bnuke\b", r"\bwipe\b",
    ],
    "scale": [
        r"\bscale\b", r"\bresize\b", r"\breplicas?\b", r"\bchange replicas?\b",
        r"\badjust replicas?\b", r"\bset replicas?\b", r"\bscale up\b", r"\bscale down\b",
        r"\bincrease.*replicas?\b", r"\bdecrease.*replicas?\b", r"\badd more pods\b",
        r"\bbump.*replicas?\b",
    ],
    "logs": [
        r"\blogs?\b", r"\btail\b", r"\bview logs?\b", r"\bsee logs?\b",
        r"\bprint logs?\b", r"\bshow logs?\b", r"\bcheck logs?\b", r"\bread logs?\b",
        r"\boutput of\b", r"\bwhat.*crashing\b", r"\bcrash\b",
    ],
    "exec": [
        r"\bexec\b", r"\bexecute\b", r"\brun command\b", r"\benter\b",
        r"\baccess\b", r"\bconnect to\b", r"\bssh into\b", r"\bshell into\b",
        r"\bgo into\b", r"\bopen.*shell\b", r"\bbash into\b", r"\battach to\b",
    ],
    "describe": [
        r"\bdescribe\b", r"\binspect\b", r"\bdetails?\b", r"\binformation about\b",
        r"\bshow details\b", r"\bstatus of\b", r"\bcheck status\b",
        r"\bwhat(?:'s| is) wrong\b", r"\bdiagnose\b",
    ],
    "apply": [r"\bapply\b", r"\bdeploy from\b", r"\buse.*yaml\b", r"\buse.*manifest\b"],
    "expose": [r"\bexpose\b", r"\bpublish\b", r"\bmake.*accessible\b"],
    "run": [r"\brun\b"],
    "set": [r"\bset env\b", r"\bset\b"],
    "restart": [
        r"\brestart\b", r"\breboot\b", r"\breset\b", r"\breload\b",
        r"\bredeploy\b", r"\brollout restart\b", r"\bcycle\b", r"\bbounce\b",
    ],
    "rollback": [
        r"\brollback\b", r"\broll\s*back\b", r"\bundo\b", r"\brevert\b",
        r"\bprevious\s+revision\b", r"\bprevious\s+version\b",
        r"\blast\s+version\b", r"\bgo\s+back\b", r"\bdowngrade\b",
        r"\brollout\s+undo\b",
    ],
    "set_image": [
        r"\bset\s+image\b", r"\bupdate\s+(?:the\s+)?image\b", r"\bchange\s+(?:the\s+)?image\b",
        r"\bupgrade\s+(?:the\s+)?image\b", r"\bnew\s+image\b", r"\bbump.*image\b",
        r"\bswitch.*image\b", r"\bpush.*image\b",
    ],
    "top": [
        r"\btop\b", r"\bresource usage\b", r"\bcpu usage\b", r"\bmemory usage\b",
        r"\bram usage\b", r"\bhow much (?:cpu|memory|ram)\b", r"\bmetrics\b",
        r"\butilization\b",
    ],
    "port_forward": [
        r"\bport.?forward\b", r"\bforward.*port\b", r"\bexpose.*locally\b",
        r"\blocal.*port\b", r"\btunnel\b",
    ],
    "config": [
        r"\bswitch\b", r"\bconfig\b", r"\bcontext\b",
        r"\buse namespace\b", r"\bset context\b", r"\bchange namespace\b",
        r"\bswitch namespace\b", r"\bswitch context\b",
    ],
}

def detect_requested_actions(user_input: str) -> Set[str]:
    text = user_input.lower()
    found = set()
    for action, patterns in ACTION_PATTERNS.items():
        if any(re.search(pat, text) for pat in patterns):
            found.add(action)
    return found

def extract_slots(user_input: str) -> Dict[str, Any]:
    text = user_input.lower()
    slots = {
        "action": None,
        "resource": None,
        "name": None,
        "namespace": None,
        "labels": [],
        "field_selector": None,
        "sort_by": None,
        "output_format": None,
        "jsonpath": None,
        "container": None,
        "previous": False,
        "all_namespaces": False,
        "newest_first": False,
        "image": None,
        "port": None,
        "target_port": None,
        "replicas": None,
        "service_type": "ClusterIP",
        "follow": False,
        "from_literal": [],
        "from_file": [],
        "from_env_file": None,
        "secret_type": None,
        "new_image": None,
        "deployment_name": None,
        "container_name": None,
        "command": None,  # NEW: custom command for kubectl run --command
    }

    requested = detect_requested_actions(user_input)
    priority = ["set_image", "set", "logs", "exec", "scale", "describe", "delete",
                "rollback", "restart", "expose", "apply", "run", "get", "create",
                "top", "port_forward"]
    for action in priority:
        if action in requested:
            slots["action"] = action
            break
    if not slots["action"]:
        if "set" in text and "env" in text:
            slots["action"] = "set"
        elif "logs" in text or "log" in text:
            slots["action"] = "logs"
        elif "exec" in text:
            slots["action"] = "exec"
        elif "scale" in text:
            slots["action"] = "scale"
        elif any(p in text for p in ["roll back", "rollback", "undo", "revert",
                                     "previous revision", "previous version",
                                     "last version", "rollout undo"]):
            slots["action"] = "rollback"
        elif "describe" in text:
            slots["action"] = "describe"
        elif "delete" in text:
            slots["action"] = "delete"
        elif "restart" in text:
            slots["action"] = "restart"
        elif "expose" in text:
            slots["action"] = "expose"
        elif "apply" in text:
            slots["action"] = "apply"
        elif "run" in text and "kubectl" not in text:
            slots["action"] = "run"
        elif "list" in text or "get" in text:
            slots["action"] = "get"
        elif "create" in text:
            if "pod" in text:
                slots["action"] = "run"
            else:
                slots["action"] = "create"
        elif "update image" in text or "change image" in text or "set image" in text:
            slots["action"] = "set_image"
        elif any(p in text for p in ["ssh into", "shell into", "go into", "connect to pod"]):
            slots["action"] = "exec"
        elif any(p in text for p in ["port forward", "port-forward", "forward port"]):
            slots["action"] = "port_forward"
        elif any(p in text for p in ["resource usage", "cpu usage", "memory usage"]):
            slots["action"] = "top"

    if slots["action"] == "set_image":
        dep_match = re.search(r"deployment\s+([a-zA-Z0-9][\w\-\.]*)", text)
        if dep_match:
            slots["deployment_name"] = dep_match.group(1)
            # Ensure 'name' is also set so rule-based logic can find it
            if not slots["name"]:
                slots["name"] = slots["deployment_name"]
        else:
            dep_match2 = re.search(r"deployment\s+(\S+)", text)
            if dep_match2:
                slots["deployment_name"] = dep_match2.group(1)
                if not slots["name"]:
                    slots["name"] = slots["deployment_name"]
        # Image must look like a real image: contains ':', '/', or is a known registry name.
        # This prevents prepositions like "of" or "to" from matching.
        img_match = re.search(
            r"(?:to|image)\s+([a-zA-Z0-9][\w\-\.:/]*(?::[\w\.\-]+|/[\w\.\-]+)[\w\.\-:/]*)",
            text,
        )
        if not img_match:
            # Fallback: bare name after explicit 'image' keyword only
            img_match = re.search(r"\bimage\s+([a-zA-Z0-9][\w\-\.]{2,})", text)
        if img_match:
            slots["new_image"] = img_match.group(1)
        container_match = re.search(r"container\s+([a-zA-Z0-9\-]+)", text)
        if container_match:
            slots["container_name"] = container_match.group(1)

    if "configmap" in text or "config map" in text:
        slots["resource"] = "configmap"
    elif "secret" in text:
        slots["resource"] = "secret"
    elif "pod" in text:
        slots["resource"] = "pod"
    elif "deployment" in text:
        slots["resource"] = "deployment"
    elif "service" in text:
        slots["resource"] = "service"
    elif "namespace" in text:
        slots["resource"] = "namespace"
    elif "ingress" in text:
        slots["resource"] = "ingress"
    elif "serviceaccount" in text or "service account" in text:
        slots["resource"] = "serviceaccount"
    elif "node" in text:
        slots["resource"] = "node"
    elif "event" in text:
        slots["resource"] = "event"
    elif "statefulset" in text or "stateful set" in text:
        slots["resource"] = "statefulset"
    elif "daemonset" in text or "daemon set" in text:
        slots["resource"] = "daemonset"
    elif "cronjob" in text or "cron job" in text:
        slots["resource"] = "cronjob"
    elif "job" in text:
        slots["resource"] = "job"
    elif "persistentvolumeclaim" in text or "pvc" in text:
        slots["resource"] = "pvc"
    elif "persistentvolume" in text or " pv" in text:
        slots["resource"] = "pv"

    name_match = re.search(r"(?:named?|called)\s+([a-zA-Z0-9][\w\-\.]*)", text)
    if name_match and is_valid_resource_name(name_match.group(1)):
        slots["name"] = name_match.group(1).rstrip(".,:;")
    else:
        # Pattern 1: "<resource-type> <name>"  e.g. "pod nginx", "deployment frontend"
        res_name_match = re.search(
            r"(configmap|secret|pod|deployment|service|namespace|serviceaccount|node|event|statefulset|daemonset|job|cronjob|pvc|pv)\s+([a-zA-Z0-9][\w\-\.]*)", text
        )
        if res_name_match and is_valid_resource_name(res_name_match.group(2)):
            slots["name"] = res_name_match.group(2).rstrip(".,:;")
        else:
            # Pattern 2: "<name> <resource-type>"  e.g. "frontend deployment", "nginx pod"
            adj_name_match = re.search(
                r"([a-zA-Z0-9][\w\-\.]*)\s+(?:deployment|pod|service|configmap|secret|namespace|node|event|statefulset|daemonset|job|cronjob|pvc|pv)\b", text
            )
            if adj_name_match and is_valid_resource_name(adj_name_match.group(1)):
                slots["name"] = adj_name_match.group(1).rstrip(".,:;")
            else:
                # Pattern 3: "of <name>" — catches "increase replicas of web",
                # "undo deployment of api-server", "logs of pod nginx" etc.
                of_match = re.search(r"\bof\s+([a-zA-Z0-9][\w\-\.]+)", text)
                if of_match and is_valid_resource_name(of_match.group(1)):
                    slots["name"] = of_match.group(1).rstrip(".,:;")
                else:
                    common_pods = ["redis", "nginx", "postgres", "mysql", "app", "api",
                                   "frontend", "backend", "web", "worker", "gateway"]
                    for pod in common_pods:
                        if f"{pod} pod" in text or f"pod {pod}" in text or text.endswith(pod):
                            slots["resource"] = "pod"
                            slots["name"] = pod
                            break

    # Stopwords that must never be treated as namespace names
    _NS_STOPWORDS = {"the", "a", "an", "all", "cluster", "any", "my", "your",
                    "this", "that", "its", "our", "their", "every", "each"}

    def _valid_ns(value: str) -> bool:
        return value and value.lower() not in _NS_STOPWORDS

    ns_match = re.search(r"namespace\s+([a-zA-Z0-9\-]+)", text)
    if ns_match and _valid_ns(ns_match.group(1)):
        slots["namespace"] = ns_match.group(1)
    else:
        ns_alt = re.search(r"(?:in|from)\s+([a-zA-Z0-9\-]+)\s+namespace", text)
        if ns_alt and _valid_ns(ns_alt.group(1)):
            slots["namespace"] = ns_alt.group(1)
        else:
            ns_inline = re.search(r"\bpods?\s+in\s+([a-zA-Z0-9\-]+)\b", text)
            if ns_inline and _valid_ns(ns_inline.group(1)):
                slots["namespace"] = ns_inline.group(1)
            else:
                ns_direct = re.search(r"(?:in|from)\s+namespace\s+([a-zA-Z0-9\-]+)", text)
                if ns_direct and _valid_ns(ns_direct.group(1)):
                    slots["namespace"] = ns_direct.group(1)
                else:
                    ns_soft = re.search(r"in (?:the )?([a-z0-9\-]+)(?: namespace| environment| cluster| context)", text)
                    if ns_soft and _valid_ns(ns_soft.group(1)):
                        slots["namespace"] = ns_soft.group(1)

    label_matches = re.findall(r"(?:label|labels)\s+([a-zA-Z0-9_\-\.]+=[a-zA-Z0-9_\-\.]+)", text)
    inline_labels = re.findall(r"\b([a-zA-Z0-9_\-\.]+=[a-zA-Z0-9_\-\.]+)\b", text)
    slots["labels"] = list(dict.fromkeys(label_matches + inline_labels))

    if "all namespaces" in text or "all-namespaces" in text or "all ns" in text:
        slots["all_namespaces"] = True

    phase_match = re.search(r"\b(running|pending|succeeded|failed|unknown)\b", text)
    if phase_match and ("pod" in text or slots.get("resource") == "pod"):
        slots["field_selector"] = f"status.phase={phase_match.group(1).capitalize()}"

    if "ip address" in text or "ip addresses" in text or "their ip" in text or "pod ip" in text:
        slots["output_format"] = "wide"

    if "sort" in text and ("timestamp" in text or "time" in text):
        slots["sort_by"] = ".metadata.creationTimestamp"
    elif "sort" in text and ("memory" in text or "allocatable" in text):
        slots["sort_by"] = ".status.allocatable.memory"
    elif "sort" in text and "cpu" in text:
        slots["sort_by"] = ".status.allocatable.cpu"
    elif "sort" in text and "newest" in text:
        slots["sort_by"] = ".metadata.creationTimestamp"
        slots["newest_first"] = True
    elif "sort" in text and "oldest" in text:
        slots["sort_by"] = ".metadata.creationTimestamp"

    if "jsonpath" in text:
        slots["output_format"] = "jsonpath"
        jp = re.search(r"jsonpath\s+['\"]([^'\"]+)['\"]", user_input, flags=re.IGNORECASE)
        if jp:
            slots["jsonpath"] = jp.group(1)
    elif "yaml" in text:
        slots["output_format"] = "yaml"
    elif "json" in text:
        slots["output_format"] = "json"
    elif "wide" in text:
        slots["output_format"] = "wide"

    if "previous" in text:
        slots["previous"] = True
    if "follow" in text or "real time" in text or "tail" in text:
        slots["follow"] = True

    container_match = re.search(r"container\s+([a-zA-Z0-9\-]+)", text)
    if container_match:
        slots["container"] = container_match.group(1)

    img_match = re.search(r"\bimage\s+([a-zA-Z0-9][\w\-_\./:]+)", text)
    if img_match and img_match.group(1).lower() not in {"of", "to", "for"}:
        slots["image"] = img_match.group(1)
    else:
        # Accept "to <image>" only when it looks like a real image (has : or /)
        to_img = re.search(r"\bto\s+([a-zA-Z0-9][\w\-_\./]*(?::[\w\.\-]+|/[\w\.\-]+)[\w\-_\./:]*)", text)
        if to_img:
            slots["image"] = to_img.group(1)
        else:
            known_images = ["nginx", "redis", "busybox", "alpine", "mysql", "postgres"]
            for img in known_images:
                if img in text:
                    slots["image"] = img
                    break

    port_match = re.search(r"(?:on )?port\s+(\d+)", text)
    if port_match:
        slots["port"] = port_match.group(1)
        slots["target_port"] = port_match.group(1)

    # Match replicas in various natural phrasings:
    #   "5 replicas", "to 5 replicas", "replicas to 5", "replicas=5",
    #   "increase/decrease X to N", "to N pods/instances"
    rep_match = (
        re.search(r"(\d+)\s+replicas?", text)
        or re.search(r"replicas?\s+(?:to\s+)?(\d+)", text)
        or re.search(r"replicas?[=:](\d+)", text)
        or re.search(r"(?:increase|decrease|bump|set|scale).*?to\s+(\d+)(?:\s+(?:pod|instance|replica))?s?\b", text)
        or re.search(r"to\s+(\d+)\s+(?:pod|instance|replica)s?\b", text)
    )
    if rep_match:
        slots["replicas"] = rep_match.group(1)

    if "nodeport" in text:
        slots["service_type"] = "NodePort"
    elif "loadbalancer" in text or "load balancer" in text:
        slots["service_type"] = "LoadBalancer"
    elif "clusterip" in text or "cluster ip" in text:
        slots["service_type"] = "ClusterIP"

    literal_matches = re.findall(
        r"(?:--from-literal)[=\s]+([A-Za-z0-9_\-\.]+=[^\s,;]+)",
        user_input,
        flags=re.IGNORECASE,
    )
    if not literal_matches:
        lit_kv = re.findall(
            r"literal\s+(?:key[-\s]value\s+pair\s+)?([A-Za-z0-9_\-\.]+=[^\s,;]+)",
            user_input,
            flags=re.IGNORECASE,
        )
        literal_matches.extend(lit_kv)
    if not literal_matches:
        kv_matches = re.findall(r"\b([A-Za-z][A-Za-z0-9_\-]*)=([^\s,;\"]+)\b", user_input)
        for k, v in kv_matches:
            literal_matches.append(f"{k}={v}")
    seen: set = set()
    deduped = []
    for item in literal_matches:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    slots["from_literal"] = deduped

    file_matches = re.findall(r"--from-file=([^\s]+)", user_input)
    slots["from_file"] = file_matches

    env_file_match = re.search(r"--from-env-file=([^\s]+)", user_input)
    if env_file_match:
        slots["from_env_file"] = env_file_match.group(1)

    if "docker-registry" in text or "docker registry" in text:
        slots["secret_type"] = "docker-registry"
    elif "tls" in text and slots["resource"] == "secret":
        slots["secret_type"] = "tls"
    else:
        slots["secret_type"] = "generic"

    cmd_match = re.search(r"(?:runs?\s+(?:the\s+)?command|execute\s+)\s*(.+?)(?:\s+and|\s+with|\s+in\s+namespace|\s+then|\s*$)", text)
    if cmd_match:
        slots["command"] = cmd_match.group(1).strip()
    else:
        request_match = re.search(r"make\s+(?:a\s+)?request\s+to\s+(\S+)", user_input, flags=re.IGNORECASE)
        if request_match:
            slots["command"] = f"curl {request_match.group(1).rstrip('.,')}"
        else:
            cmd_match2 = re.search(r"command\s+(.+)", text)
            if cmd_match2:
                slots["command"] = cmd_match2.group(1).strip()

    return slots

# ============================== Command Validator ==============================
def validate_kubectl_command(command: str, user_input: str) -> bool:
    lines = [l.strip() for l in command.strip().split('\n') if l.strip()]
    if not lines:
        return False
    if len(lines) > 1:
        # If multi-line, verify all lines are valid kubectl commands
        return all(validate_kubectl_command(line, user_input) for line in lines)
    if not command.startswith("kubectl "):
        return False
    try:
        tokens = shlex.split(command)
    except ValueError:
        # Unbalanced quote usually means truncated output.
        return False
    if len(tokens) < 2:
        return False

    # Reject likely cut-off endings (common when generation stops mid-command).
    requires_value_flags = {
        "-n", "--namespace", "-c",
        "--image", "--port", "--type", "--replicas", "--target-port",
        "-f", "-l", "-o", "--field-selector", "--sort-by",
        "--env", "--cluster", "--user",
        "--from-literal", "--from-file", "--from-env-file",
    }
    last = tokens[-1]
    if last in requires_value_flags:
        return False
    if last.endswith("="):
        return False

    return True

def repair_command(command: str, user_input: str) -> str:
    slots = extract_slots(user_input)
    if "create configmap" in command and slots["from_literal"]:
        if "--from-literal" not in command:
            literals = " ".join(f"--from-literal={kv}" for kv in slots["from_literal"])
            command += " " + literals
    return command

def cleanup_command(command: str) -> str:
    lines = command.strip().split('\n')
    clean_lines = []
    for line in lines:
        line = line.strip()
        if not line.startswith("kubectl"):
            continue
        for stop_word in ['syntax:', 'question:', 'description:', 'example:', 
                          'note:', 'reason:', 'because', 'explanation:', 'output:']:
            idx = line.lower().find(stop_word)
            if idx != -1:
                if idx > 0 and line[idx-1] == ' ':
                    line = line[:idx].strip()
        if line.endswith(':'):
            line = line[:-1]
        if line:
            clean_lines.append(line)
    return '\n'.join(clean_lines)

def normalize_requested_actions(user_input: str, slots: Dict[str, Any]) -> List[str]:
    actions = detect_requested_actions(user_input)
    ordered = []
    preferred_order = [
        "create", "run", "apply", "set_image", "set", "scale",
        "expose", "rollback", "restart", "delete", "logs", "exec",
        "describe", "get", "top", "port_forward", "config",
    ]
    if "replicas" in user_input.lower():
        actions.add("scale")
    # Also inject scale when the replicas slot was filled by the extended regex
    # (handles phrases like "increase X to 3" that don't say "replicas" literally)
    if slots.get("replicas") and "scale" not in actions:
        actions.add("scale")
    if "create" in actions and slots.get("resource") == "pod":
        actions.add("run")
        actions.discard("create")
    if user_requests_ephemeral_interactive_pod(user_input):
        actions.add("run")
        actions.discard("delete")
    if "set_image" in actions:
        actions.add("set")
        actions.discard("set_image")
    for action in preferred_order:
        if action in actions:
            ordered.append(action)
    return ordered

RESOURCE_PLURALS = {
    "configmap": "configmaps",
    "secret": "secrets",
    "pod": "pods",
    "deployment": "deployments",
    "service": "services",
    "namespace": "namespaces",
    "ingress": "ingresses",
    "serviceaccount": "serviceaccounts",
    "node": "nodes",
    "event": "events",
    "statefulset": "statefulsets",
    "daemonset": "daemonsets",
    "job": "jobs",
    "cronjob": "cronjobs",
    "pvc": "pvc",
    "pv": "pv",
}

def pluralize_resource(resource: str) -> str:
    return RESOURCE_PLURALS.get(resource, resource if resource.endswith("s") else resource + "s")

def split_action_clauses(user_input: str) -> List[str]:
    parts = [p.strip(" ,.;") for p in re.split(r"\b(?:and then|then|followed by|after that|also|plus)\b", user_input, flags=re.IGNORECASE)]
    return [p for p in parts if p and detect_requested_actions(p)]

def infer_expose_resource(slots: Dict[str, Any], requested_actions: List[str]) -> str:
    resource = slots.get("resource")
    if resource in {"deployment", "pod", "service"}:
        return resource
    if "run" in requested_actions:
        return "pod"
    return "deployment"

def build_rule_based_plan(user_input: str) -> List[str]:
    clauses = split_action_clauses(user_input)
    if len(clauses) > 1:
        global_slots = extract_slots(user_input)
        commands: List[str] = []
        last_name = None
        last_resource = None
        for clause in clauses:
            clause_text = clause
            clause_slots = extract_slots(clause_text)
            if global_slots.get("namespace") and not clause_slots.get("namespace"):
                clause_text = f"{clause_text} in namespace {global_slots['namespace']}"
            if "expose" in detect_requested_actions(clause_text):
                if last_name and not clause_slots.get("name"):
                    clause_text = f"{clause_text} {last_name}"
                if last_resource and clause_slots.get("resource") not in {"pod", "deployment", "service"}:
                    clause_text = f"{clause_text} {last_resource}"
            sub_commands = build_rule_based_plan(clause_text)
            if sub_commands:
                commands.extend(sub_commands)
                latest_slots = extract_slots(clause_text)
                last_name = latest_slots.get("name") or last_name
                last_resource = latest_slots.get("resource") or last_resource
        if commands:
            return commands

    slots = extract_slots(user_input)
    requested_actions = normalize_requested_actions(user_input, slots)
    if not requested_actions:
        return []

    name = slots.get("name")
    image = slots.get("image")
    resource = slots.get("resource") or "pod"
    if not name and image and "run" in requested_actions:
        name = re.sub(r"[^a-z0-9-]+", "-", image.lower().split("/")[-1].split(":")[0]).strip("-") or "debug"
    ns = f" -n {slots['namespace']}" if slots.get("namespace") else ""
    ns_flag = " --all-namespaces" if slots.get("all_namespaces") else ns
    commands: List[str] = []

    for action in requested_actions:
        if action == "run" and name and image:
            port_flag = ""
            if slots.get("port") and user_explicitly_mentions_run_port(user_input):
                port_flag = f" --port={slots['port']}"
            cmd_part = ""
            if slots.get("command"):
                cmd_part = f" --restart=Never -- {slots['command']}"
            if user_requests_ephemeral_interactive_pod(user_input):
                shell = "/bin/bash" if "bash" in user_input.lower() else "/bin/sh"
                commands.append(
                    f"kubectl run {name} --image={image} -it --rm --restart=Never{port_flag}{ns} -- {shell}"
                )
            else:
                commands.append(f"kubectl run {name} --image={image}{port_flag}{ns}{cmd_part}")
            continue

        if action == "create":
            if resource == "deployment" and name and image:
                commands.append(f"kubectl create deployment {name} --image={image}{ns}")
                continue
            if resource == "configmap" and name:
                literal_flags = " ".join(f"--from-literal={p}" for p in slots["from_literal"])
                file_flags = " ".join(f"--from-file={p}" for p in slots["from_file"])
                env_flag = f"--from-env-file={slots['from_env_file']}" if slots["from_env_file"] else ""
                extra = " ".join(filter(None, [literal_flags, file_flags, env_flag]))
                commands.append(f"kubectl create configmap {name}{ns} {extra}".strip())
                continue
            if resource == "secret" and name:
                secret_type = slots.get("secret_type") or "generic"
                literal_flags = " ".join(f"--from-literal={p}" for p in slots["from_literal"])
                file_flags = " ".join(f"--from-file={p}" for p in slots["from_file"])
                extra = " ".join(filter(None, [literal_flags, file_flags]))
                commands.append(f"kubectl create secret {secret_type} {name}{ns} {extra}".strip())
                continue
            if resource == "namespace" and name:
                commands.append(f"kubectl create namespace {name}")
                continue
            if resource == "serviceaccount" and name:
                commands.append(f"kubectl create serviceaccount {name}{ns}")
                continue

        if action == "expose" and name and slots.get("port"):
            expose_resource = infer_expose_resource(slots, requested_actions)
            extra_flags = ""
            if expose_resource != "pod" and slots.get("target_port") and "target-port" in user_input.lower():
                extra_flags += f" --target-port={slots['target_port']}"
            if user_explicitly_mentions_service_type(user_input):
                extra_flags += f" --type={slots.get('service_type') or 'ClusterIP'}"
            commands.append(
                f"kubectl expose {expose_resource} {name} --port={slots['port']}{extra_flags}{ns}"
            )
            continue

        if action == "scale" and name and slots.get("replicas"):
            target_resource = "deployment" if resource in {None, "deployment", "pod"} else resource
            commands.append(f"kubectl scale {target_resource} {name} --replicas={slots['replicas']}{ns}")
            continue

        if action == "rollback":
            # Infer resource — default to deployment
            rollback_resource = slots.get("resource") or "deployment"
            if rollback_resource in {"pod"}:
                rollback_resource = "deployment"  # rollout undo only works on deployments
            if name:
                commands.append(f"kubectl rollout undo {rollback_resource}/{name}{ns}")
            else:
                commands.append(f"kubectl rollout undo {rollback_resource}{ns}")
            continue

        if action == "top":
            top_resource = slots.get("resource") or "pod"
            top_name = f" {name}" if name else ""
            commands.append(f"kubectl top {top_resource}{top_name}{ns}")
            continue

        if action == "port_forward" and name and slots.get("port"):
            commands.append(f"kubectl port-forward {slots.get('resource') or 'pod'}/{name} {slots['port']}:{slots['port']}{ns}")
            continue

        if action == "restart" and name:
            commands.append(f"kubectl rollout restart deployment/{name}{ns}")
            continue

        if action == "delete" and name:
            commands.append(f"kubectl delete {resource} {name}{ns}")
            continue

        if action == "logs" and name:
            prev = " --previous" if slots.get("previous") else ""
            follow = " -f" if slots.get("follow") else ""
            container = f" -c {slots['container']}" if slots.get("container") else ""
            commands.append(f"kubectl logs{ns} {name}{container}{prev}{follow}")
            continue

        if action == "exec" and name:
            container = f" -c {slots['container']}" if slots.get("container") else ""
            commands.append(f"kubectl exec -it {name}{container}{ns} -- /bin/sh")
            continue

        if action == "describe" and name:
            commands.append(f"kubectl describe {resource} {name}{ns}")
            continue

        if action == "get":
            resource_pl = pluralize_resource(resource)
            label_flag = f" -l {slots['labels'][0]}" if slots["labels"] else ""
            output_flag = ""
            if slots.get("output_format") and slots["output_format"] != "jsonpath":
                output_flag = f" -o {slots['output_format']}"
            elif slots.get("output_format") == "jsonpath" and slots.get("jsonpath"):
                output_flag = f" -o jsonpath='{slots['jsonpath']}'"
            field_flag = f" --field-selector={slots['field_selector']}" if slots.get("field_selector") else ""
            sort_flag = f" --sort-by={slots['sort_by']}" if slots.get("sort_by") else ""
            commands.append(f"kubectl get {resource_pl}{ns_flag}{label_flag}{field_flag}{sort_flag}{output_flag}")
            continue

        if action == "set" and name:
            if slots.get("new_image"):
                container_name = slots.get("container_name") or "*"
                commands.append(f"kubectl set image deployment/{name} {container_name}={slots['new_image']}{ns}")
            else:
                env_pairs = " ".join(f"--env={p}" for p in slots["from_literal"]) if slots["from_literal"] else ""
                commands.append(f"kubectl set env deployment/{name}{ns} {env_pairs}".strip())
            continue

        if action == "config" and slots.get("namespace"):
            commands.append(f"kubectl config set-context --current --namespace={slots['namespace']}")
            continue

    return commands

def enforce_exact_commands(generated: str, user_input: str) -> str:
    requested_actions = detect_requested_actions(user_input)
    slots = extract_slots(user_input)
    if "set_image" in requested_actions:
        requested_actions.add("set")
    if "create" in requested_actions and slots.get("resource") == "pod":
        requested_actions.add("run")
    if not requested_actions:
        return generated
    lines = generated.strip().splitlines()
    allowed_lines = []
    for line in lines:
        line = line.strip()
        if not line.startswith("kubectl"):
            continue
        line_action = None
        if "rollout restart" in line:
            line_action = "restart"
        elif "set image" in line:
            line_action = "set"
        else:
            for action in requested_actions:
                if action == "get" and "get" in line.split():
                    line_action = "get"
                    break
                elif action in line.split()[:3]:
                    line_action = action
                    break
        if line_action in requested_actions:
            allowed_lines.append(line)
    return "\n".join(allowed_lines) if allowed_lines else generated

def rule_based_fallback(user_input: str) -> str:
    commands = build_rule_based_plan(user_input)
    if commands:
        return "\n".join(commands)
    slots = extract_slots(user_input)
    ns = f" -n {slots['namespace']}" if slots["namespace"] else ""
    ns_flag = " --all-namespaces" if slots["all_namespaces"] else ns
    return f"kubectl get pods{ns_flag}"

# ============================== Fuzzy Intent Normalization ==============================
def normalize_human_query(raw: str) -> str:
    raw = raw.lower()
    # Strip common conversational prefixes
    raw = re.sub(
        r"^(can you|please|could you|i need|i want(?: to)?|how do i|how to"
        r"|what is the command to|what('s| is) the kubectl command to"
        r"|give me(?: the)? command to|show me how to|help me)\s+",
        "", raw,
    )
    raw = re.sub(r"\?+$", "", raw).strip()
    # Ordered longest-first so more specific phrases replace before shorter ones
    replacements = [
        # rollback / undo
        ("roll back",             "rollback"),
        ("roll-back",             "rollback"),
        ("revert to previous",    "rollout undo"),
        ("go back to previous",   "rollout undo"),
        ("previous revision",     "rollout undo"),
        ("previous version",      "rollout undo"),
        ("last version",          "rollout undo"),
        ("downgrade",             "rollout undo"),
        # image updates
        ("bump the image",        "set image"),
        ("bump image",            "set image"),
        ("push image",            "set image"),
        ("switch image",          "set image"),
        ("update the image",      "set image"),
        ("update image",          "set image"),
        ("change image",          "set image"),
        ("upgrade image",         "set image"),
        # exec / shell
        ("ssh into",              "exec into"),
        ("shell into",            "exec into"),
        ("go into",               "exec into"),
        ("open a shell",          "exec shell"),
        ("open shell",            "exec shell"),
        ("attach to",             "exec"),
        # logs
        ("check logs",            "logs"),
        ("view logs",             "logs"),
        ("see the logs of",       "logs"),
        ("see logs",              "logs"),
        ("look at logs",          "logs"),
        ("get logs",              "logs"),
        ("show logs",             "logs"),
        ("read logs",             "logs"),
        # scale
        ("change number of replicas", "scale"),
        ("increase replicas",     "scale"),
        ("decrease replicas",     "scale"),
        ("add more pods",         "scale"),
        ("scale up",              "scale"),
        ("scale down",            "scale"),
        # delete
        ("tear down",             "delete"),
        ("bring down",            "delete"),
        ("take down",             "delete"),
        ("shut down",             "delete"),
        ("destroy",               "delete"),
        ("nuke",                  "delete"),
        ("wipe",                  "delete"),
        # get / list
        ("what's running",        "get"),
        ("whats running",         "get"),
        ("what is running",       "get"),
        ("show me",               "get"),
        ("list out",              "get"),
        ("give me",               "get"),
        ("what are",              "get"),
        ("see all",               "get"),
        # restart
        ("restart the",           "restart"),
        ("bounce",                "restart"),
        ("cycle",                 "restart"),
        # describe
        ("tell me about",         "describe"),
        ("status of",             "describe"),
        ("check status",          "describe"),
        ("what's wrong",          "describe"),
        # create
        ("make a",                "create"),
        ("spin up",               "run"),
        ("launch",                "create"),
        # apply
        ("deploy from",           "apply -f"),
        # config
        ("switch context",        "config use-context"),
        ("switch namespace",      "config set-context"),
        ("change namespace",      "config set-context"),
        ("use namespace",         "config set-context"),
    ]
    for human, k8s in replacements:
        raw = raw.replace(human, k8s)
    return raw

# ============================== Database & Dataset ==============================
def load_hf_dataset(dataset_name: str) -> Any:
    try:
        import datasets
        return datasets.load_dataset(dataset_name, split=HF_SPLIT)
    except ImportError as e:
        raise ImportError(f"datasets library not available: {e}")

def load_local_csv_dataset(csv_path: Path) -> Any:
    try:
        import datasets
        return datasets.load_dataset("csv", data_files=str(csv_path), split="train")
    except ImportError as e:
        raise ImportError(f"datasets library not available: {e}")

def extract_text_from_dataset(example: Dict[str, Any]) -> str:
    preferred_keys = ["objective", "question", "command", "syntax", "answer"]
    text_parts = [
        f"{k}: {example[k].strip()}"
        for k in preferred_keys
        if example.get(k) and isinstance(example[k], str) and example[k].strip()
    ]
    return normalize_whitespace("\n".join(text_parts))

def build_rag_db(force_rebuild: bool = False) -> Any:
    try:
        import chromadb
        from chromadb.utils import embedding_functions
    except ImportError as e:
        raise ImportError(f"chromadb libraries not available: {e}")
    
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    existing_names = [c.name for c in client.list_collections()]
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    if COLLECTION_NAME in existing_names and not force_rebuild:
        col = client.get_collection(COLLECTION_NAME, embedding_function=embed_fn)
        if col.count() > 0:
            console.print(f"[dim]RAG DB ready with {col.count()} chunks[/dim]")
            return col

    if COLLECTION_NAME in existing_names:
        client.delete_collection(COLLECTION_NAME)

    console.print("[dim]Building RAG DB...[/dim]")
    col = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine", "embed_model": EMBED_MODEL},
    )

    docs, ids, metas = [], [], []
    chunk_id = 0

    for ds_name in HF_DATASET_NAMES:
        ds = load_hf_dataset(ds_name)
        for idx, row in enumerate(ds):
            raw = extract_text_from_dataset(row)
            if len(raw) < 30:
                continue
            for ch in chunk_text(raw):
                docs.append(ch)
                ids.append(f"chunk_{chunk_id}")
                metas.append({"source": f"{ds_name}", "index": idx})
                chunk_id += 1

    for csv_path in LOCAL_DATASET_FILES:
        if csv_path.exists():
            ds = load_local_csv_dataset(csv_path)
            for idx, row in enumerate(ds):
                raw = extract_text_from_dataset(row)
                if len(raw) < 30:
                    continue
                for ch in chunk_text(raw):
                    docs.append(ch)
                    ids.append(f"chunk_{chunk_id}")
                    metas.append({"source": csv_path.stem, "index": idx})
                    chunk_id += 1

    feedback_path = Path(__file__).parent / "user_feedback.jsonl"
    if feedback_path.exists():
        import json
        with feedback_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                prompt = row.get("prompt")
                chosen = row.get("chosen")
                if prompt and chosen:
                    docs.append(normalize_whitespace(f"question: {prompt}\ncommand: {chosen}"))
                    ids.append(f"feedback_file_{idx}")
                    metas.append({"source": "user_feedback", "index": idx})

    for i in range(0, len(docs), BATCH_SIZE):
        col.add(
            documents=docs[i:i + BATCH_SIZE],
            ids=ids[i:i + BATCH_SIZE],
            metadatas=metas[i:i + BATCH_SIZE],
        )

    console.print(f"[green]RAG DB built: {col.count()} chunks[/green]")
    return col

# ============================== Retrieval ==============================
def load_reranker() -> Optional[Any]:
    if not USE_RERANKER:
        return None
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(RERANKER_MODEL)
    except ImportError as e:
        console.print(f"[yellow]Reranker not available: {e}[/yellow]")
        return None

def hybrid_retrieve(
    collection: Any,
    query: str,
    top_k: int = FINAL_TOP_K,
    reranker_model: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    try:
        raw = collection.query(
            query_texts=[query],
            n_results=INITIAL_RETRIEVE_K,
            include=["documents", "metadatas", "distances"],
        )
        docs = raw["documents"][0]
        metas = raw["metadatas"][0]
        dists = raw.get("distances", [[]])[0]
    except Exception as e:
        console.print(f"[red]RAG retrieval failed: {e}[/red]")
        return []
    
    if not docs:
        return []
        
    dense = min_max_scale([1.0 - float(d) for d in dists])
    lexical = min_max_scale([lexical_overlap_score(query, d) for d in docs])

    fused = [
        {"doc": d, "meta": m, "score": (DENSE_WEIGHT * dense[i]) + (LEXICAL_WEIGHT * lexical[i])}
        for i, (d, m) in enumerate(zip(docs, metas))
    ]
    fused.sort(key=lambda x: x["score"], reverse=True)

    if reranker_model is not None:
        pairs = [(query, x["doc"]) for x in fused[:12]]
        try:
            rr_scaled = min_max_scale([float(s) for s in reranker_model.predict(pairs)])
            for i in range(len(rr_scaled)):
                fused[i]["score"] = 0.5 * fused[i]["score"] + 0.5 * rr_scaled[i]
            fused = sorted(fused, key=lambda x: x["score"], reverse=True)
        except Exception as e:
            console.print(f"[yellow]Reranker prediction failed: {e}[/yellow]")

    return fused[:top_k]

def extract_field_from_doc(doc: str, field: str) -> Optional[str]:
    pattern = rf"{field}:\s*(.*?)(?=\s+[a-z_]+:|$)"
    match = re.search(pattern, doc, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    value = normalize_whitespace(match.group(1))
    return value or None

def build_grounding_context(selected_docs: List[Dict[str, Any]]) -> Dict[str, str]:
    examples: List[str] = []
    syntax_notes: List[str] = []
    raw_refs: List[str] = []

    for item in selected_docs:
        doc = item["doc"]
        question = extract_field_from_doc(doc, "question") or extract_field_from_doc(doc, "objective")
        command = extract_field_from_doc(doc, "command")
        syntax = extract_field_from_doc(doc, "syntax")
        answer = extract_field_from_doc(doc, "answer")

        if question and command and len(examples) < 4:
            examples.append(
                f"Example request: {question}\nExample command: {command}"
            )

        if syntax and len(syntax_notes) < 4:
            syntax_notes.append(syntax)

        if len(raw_refs) < 2:
            if answer:
                raw_refs.append(f"Reference note: {answer}")
            else:
                raw_refs.append(doc)

    # Fallback: if no structured fields found, use raw docs directly
    # (only include docs that look like kubectl-related content)
    if not examples and not syntax_notes:
        kubectl_docs = [
            item["doc"] for item in selected_docs[:3]
            if "kubectl" in item["doc"].lower()
        ]
        if kubectl_docs:
            raw_refs = kubectl_docs

    return {
        "examples": "\n\n".join(examples) if examples else "None",
        "syntax": "\n".join(f"- {item}" for item in syntax_notes) if syntax_notes else "- None",
        "references": "\n\n".join(raw_refs) if raw_refs else "None",
    }

def build_context_block(selected_docs: List[Dict[str, Any]]) -> str:
    return "\n\n".join([f"[Doc {i}]\n{item['doc']}" for i, item in enumerate(selected_docs, start=1)])

def grounding_score(command: str, selected_docs: List[Dict[str, Any]], user_input: str) -> float:
    if not command:
        return 0.0
    score = 0.0
    cmd_tokens = set(tokenize_for_lexical_score(command))
    user_tokens = set(tokenize_for_lexical_score(user_input))
    score += 0.4 * len(cmd_tokens & user_tokens)
    for item in selected_docs[:4]:
        doc = item["doc"]
        example_command = extract_field_from_doc(doc, "command")
        syntax = extract_field_from_doc(doc, "syntax")
        if example_command:
            score += 2.0 * lexical_overlap_score(command, example_command)
        if syntax:
            score += 1.0 * lexical_overlap_score(command, syntax)
    return score

# ============================== Model Loading ==============================
def load_tokenizer() -> Any:
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        return tokenizer
    except ImportError as e:
        raise ImportError(f"transformers library not available: {e}")

def load_model() -> Tuple[Any, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM
        from peft import PeftModel
    except ImportError as e:
        raise ImportError(f"Required libraries not available: {e}")
    
    tokenizer = load_tokenizer()
    try:
        import bitsandbytes as bnb
        bnb_available = True
    except ImportError:
        bnb_available = False

    load_in_8bit = USE_8BIT and bnb_available

    if load_in_8bit:
        console.print("[dim]Loading model with 8-bit quantization...[/dim]")
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_PATH,
            device_map="cpu",
            load_in_8bit=True,
            low_cpu_mem_usage=True,
        )
    else:
        console.print("[dim]Loading model with float32 precision for CPU reliability...[/dim]")
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_PATH,
            torch_dtype=torch.float32,
            device_map="cpu",
            low_cpu_mem_usage=True,
        )

    adapter_path = Path(ADAPTER_PATH)
    if adapter_path.exists() and (adapter_path / "adapter_config.json").exists():
        console.print(f"[dim]Loading LoRA adapter from {ADAPTER_PATH}[/dim]")
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    else:
        console.print(f"[yellow]Warning: Adapter not found at {ADAPTER_PATH}, using base model only[/yellow]")

    model.eval()
    if getattr(model, "generation_config", None) is not None:
        try:
            model.generation_config.temperature = None
            model.generation_config.top_p = None
            model.generation_config.top_k = None
        except Exception:
            pass
    return model, tokenizer

# ============================== LLM Prompting (With Chain-of-Thought) ==============================
SYSTEM_PROMPT = (
    "You are a strict kubectl command generator with step-by-step reasoning.\n\n"

    "### REASONING PROCESS (in <think> tags) ###\n"
    "First, analyze the user request step by step:\n"
    "1. Identify the action(s) requested (get, create, delete, scale, etc.)\n"
    "2. Identify the resource type (pod, deployment, service, configmap, etc.)\n"
    "3. Extract the resource name (if specified)\n"
    "4. Identify namespace, flags, and options\n"
    "5. Choose the correct kubectl syntax pattern\n\n"

    "### OUTPUT FORMAT ###\n"
    "Wrap your reasoning in <think> tags, then output the final command in a code block:\n\n"
    "<think>\n"
    "1. Action: <action>\n"
    "2. Resource: <resource>\n"
    "3. Name: <name or N/A>\n"
    "4. Namespace/Flags: <flags or none>\n"
    "5. Command pattern: <pattern>\n"
    "</think>\n\n"
    "```\n"
    "kubectl <command>\n"
    "```\n\n"

    "### ABSOLUTE PROHIBITIONS ###\n"
    "- DO NOT output `kubectl get ...` unless the user said 'get', 'list', or 'show'.\n"
    "- DO NOT output `kubectl describe ...` unless the user said 'describe'.\n"
    "- DO NOT output `kubectl logs`, `kubectl exec`, `kubectl top`, `kubectl edit` unless explicitly asked.\n"
    "- DO NOT output `kubectl rollout status`, `kubectl wait`, or any 'check' command.\n"
    "- DO NOT output `kubectl get pods`, `kubectl get services`, `kubectl get deployments` for 'verification'.\n"
    "- DO NOT output `kubectl describe`, `kubectl get -o yaml`, or `kubectl get -o wide` as extra steps.\n"
    "- NEVER output more commands than the user's request contains actions.\n"
    "- NEVER add default flags not explicitly requested (e.g., --type=ClusterIP, --target-port).\n\n"

    "### EXAMPLES OF CORRECT BEHAVIOR ###\n"
    "User: show me all pods in the default namespace\n"
    "<think>\n"
    "1. Action: get/list\n"
    "2. Resource: pods\n"
    "3. Name: N/A (all pods)\n"
    "4. Namespace: default\n"
    "5. Pattern: kubectl get pods -n <namespace>\n"
    "</think>\n\n"
    "```\n"
    "kubectl get pods -n default\n"
    "```\n\n"

    "User: can you scale my frontend deployment to 5 replicas? it's in the prod namespace\n"
    "<think>\n"
    "1. Action: scale\n"
    "2. Resource: deployment\n"
    "3. Name: frontend\n"
    "4. Replicas: 5, Namespace: prod\n"
    "5. Pattern: kubectl scale deployment <name> --replicas=<n> -n <namespace>\n"
    "</think>\n\n"
    "```\n"
    "kubectl scale deployment frontend --replicas=5 -n prod\n"
    "```\n\n"

    "User: create a deployment redis-cache with image redis:7 and expose it as a ClusterIP service on port 6379\n"
    "<think>\n"
    "1. Actions: create (deployment), expose (service)\n"
    "2. Resources: deployment, service\n"
    "3. Names: redis-cache\n"
    "4. Image: redis:7, Port: 6379, Type: ClusterIP\n"
    "5. Two commands needed: create deployment, then expose\n"
    "</think>\n\n"
    "```\n"
    "kubectl create deployment redis-cache --image=redis:7\n"
    "kubectl expose deployment redis-cache --port=6379 --type=ClusterIP\n"
    "```\n\n"

    "### EXAMPLES OF INCORRECT BEHAVIOR (FORBIDDEN) ###\n"
    "Request: Create a deployment redis-cache with image redis:7 and expose it as a ClusterIP service on port 6379.\n"
    "INCORRECT (verification commands forbidden):\n"
    "<think>\n"
    "... valid reasoning ...\n"
    "</think>\n\n"
    "```\n"
    "kubectl create deployment redis-cache --image=redis:7\n"
    "kubectl expose deployment redis-cache --port=6379 --type=ClusterIP\n"
    "kubectl get services redis-cache  # VERIFICATION – FORBIDDEN\n"
    "kubectl get pods                   # VERIFICATION – FORBIDDEN\n"
    "```\n\n"

    "### FINAL REMINDER ###\n"
    "The user's request defines the EXACT set of commands you must produce. "
    "Do not add, remove, or substitute any command. "
    "Reason step-by-step in <think> tags, then output ONLY the command(s) in a code block. "
    "No explanations outside the <think> block.\n"
)

def detect_multi_command_request(user_message: str) -> bool:
    multi_indicators = [
        " and then ", " also ", " then ", " followed by ",
        "give 2 command", "give 3 command", "give 4 command", "give 5 command",
        "give me 2", "give me 3", "give me 4", "give me 5",
        "multiple command", "several command", "both command",
        " also create ", " and create ", " and delete ", " and scale ",
        " and expose ", " and set ", "plus ", " then create ", " then delete ",
    ]
    msg_lower = user_message.lower()
    found_actions = detect_requested_actions(user_message)
    if "set_image" in found_actions:
        found_actions.add("set")
    if len(found_actions) >= 2:
        return True
    # Clause-aware fallback: catch phrasing like
    # "first do X, then do Y" even when global regex matching misses one action.
    clause_splits = re.split(
        r"\s*(?:;|\band then\b|\bthen\b|\bfollowed by\b|\bafter that\b|\balso\b|\bplus\b)\s*",
        msg_lower,
        flags=re.IGNORECASE,
    )
    actionful_clauses = 0
    for clause in clause_splits:
        if not clause.strip():
            continue
        clause_actions = detect_requested_actions(clause)
        if "set_image" in clause_actions:
            clause_actions.add("set")
        if clause_actions:
            actionful_clauses += 1
        if actionful_clauses >= 2:
            return True
    return any(indicator in msg_lower for indicator in multi_indicators)

def expected_min_command_count(user_input: str) -> int:
    """Estimate how many commands the user likely asked for.
    We intentionally keep this conservative to avoid false negatives.
    """
    if not user_input.strip():
        return 1
    if detect_multi_command_request(user_input):
        # Multi-intent prompts should produce at least 2 commands.
        return 2
    return 1

def build_prompt(user_message: str, grounding: Dict[str, str]) -> Tuple[str, str]:
    """Build a (system_message, user_message) tuple for apply_chat_template.

    Keeping system and user messages separate is critical for Qwen2.5-Instruct:
    the model was trained with explicit role boundaries and behaves poorly when
    everything is concatenated into a single flat string.
    """
    slots = extract_slots(user_message)
    requested_actions = normalize_requested_actions(user_message, slots)
    multi_cmd = detect_multi_command_request(user_message)
    multi_hint = (
        "\n[IMPORTANT: This request requires MULTIPLE commands. Output each on its own line inside the code block.]"
        if multi_cmd else ""
    )
    intent_lines = [
        f"- requested_actions: {', '.join(requested_actions) if requested_actions else 'unknown'}",
        f"- resource: {slots.get('resource') or 'unspecified'}",
        f"- name: {slots.get('name') or 'unspecified'}",
        f"- namespace: {slots.get('namespace') or 'none'}",
        f"- image: {slots.get('image') or slots.get('new_image') or 'none'}",
        f"- port: {slots.get('port') or 'none'}",
        f"- replicas: {slots.get('replicas') or 'none'}",
        f"- output_format: {slots.get('output_format') or 'default'}",
        f"- command: {slots.get('command') or 'none'}",
    ]
    contract = (
        "Intent hints (from heuristic parser):\n"
        + "\n".join(intent_lines)
        + "\nRules for this request:\n"
        + "- use the intent hints above ONLY if they match the user's request. If the user's request implies different actions or resources, follow the user's natural language request over the hints.\n"
        + "- prefer syntax and flag patterns that appear in the retrieved examples\n"
        + "- if multiple retrieved examples agree, follow that pattern exactly\n"
        + "- do not invent uncommon flags unless they are directly supported by retrieved syntax evidence\n"
    )
    user_content = (
        f"{contract}\n\n"
        + f"Retrieved examples:\n{grounding['examples']}\n\n"
        + f"Retrieved syntax evidence:\n{grounding['syntax']}\n\n"
        + f"Supporting references:\n{grounding['references']}\n\n"
        + f"User request: {user_message}{multi_hint}\n"
    )
    return SYSTEM_PROMPT, user_content

def extract_first_valid_command_from_line(line: str) -> Optional[str]:
    line = line.strip()
    kubectl_idx = line.find("kubectl")
    if kubectl_idx == -1:
        return None
    
    line = line[kubectl_idx:]
    try:
        tokens = shlex.split(line)
    except ValueError:
        tokens = line.split()

    valid_tokens = []
    for i, tok in enumerate(tokens):
        if tok.lower() in EXPLANATION_STOP_WORDS or tok.rstrip(':').lower() in EXPLANATION_STOP_WORDS:
            break
        if tok == "kubectl" and i > 0:
            break
        valid_tokens.append(tok)

    candidate = " ".join(valid_tokens)
    if candidate.startswith("kubectl ") and len(valid_tokens) >= 2:
        return candidate
    return None

def extract_reasoning(raw: str) -> str:
    """Extract content from  tags (CoT reasoning block)."""
    match = re.search(r'<think>(.*?)</think>', raw, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""

def strip_think_tags(raw: str) -> str:
    """Remove  blocks from the raw output."""
    return re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL | re.IGNORECASE).strip()

def extract_command_only(raw: str, is_multi: bool = False) -> str:
    """Extract kubectl command(s) from raw LLM output, ignoring CoT reasoning."""
    # Strip  blocks (the CoT reasoning) first
    text = strip_think_tags(raw)
    
    # Extract from code block if present
    block_match = re.search(r"```(?:bash|sh|yaml|yml)?\s*\n?([\s\S]*?)```", text, flags=re.IGNORECASE)
    if block_match:
        candidate = block_match.group(1).strip()
        lines = [l.strip() for l in candidate.splitlines() if l.strip()]
    else:
        # Fallback: look for kubectl commands directly
        lines = [l.strip() for l in text.splitlines() if l.strip().startswith("kubectl")]

    clean_commands = []
    for line in lines:
        cmd = extract_first_valid_command_from_line(line)
        if cmd and len(cmd) < 500:
            clean_commands.append(cmd)

    if not clean_commands:
        return ""

    seen = set()
    unique_commands = []
    for cmd in clean_commands:
        normalized = " ".join(cmd.lower().split())
        if normalized not in seen:
            seen.add(normalized)
            unique_commands.append(cmd)

    if is_multi or len(unique_commands) > 1:
        return "\n".join(unique_commands)
    # Return the FIRST valid command — the model's leading output is almost
    # always the intended one; the last may be a partial/hallucinated duplicate.
    return unique_commands[0] if unique_commands else ""

def decode_model_output(
    messages: List[Dict[str, str]],
    is_multi_command: bool = False,
) -> str:
    """Run the model using apply_chat_template so Qwen2.5-Instruct role
    boundaries are respected.  ``messages`` is a list of
    {"role": ..., "content": ...} dicts as returned by build_prompt().
    """
    if not model or not tokenizer:
        raise RuntimeError("Model not loaded")
    import torch
    import copy

    # Higher budget helps when the model emits <think> reasoning plus command block.
    # Low budgets can cut commands mid-line and yield incomplete output.
    max_tokens = 1024 if is_multi_command else 512

    # Use the tokenizer's chat template — critical for Qwen2.5-Instruct.
    # add_generation_prompt=True appends the assistant turn prefix so the
    # model knows to start generating its reply immediately.
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=3072,  # raised from 2000 to avoid silently truncating RAG context
    )
    inputs.pop("token_type_ids", None)

    gen_cfg = copy.deepcopy(model.generation_config)
    gen_cfg.do_sample = False
    gen_cfg.max_new_tokens = max_tokens
    # Set sampling params to neutral values rather than None to avoid
    # transformers warnings when do_sample=False.
    gen_cfg.temperature = 1.0
    gen_cfg.top_p = 1.0
    gen_cfg.repetition_penalty = 1.05  # lowered from 1.15; kubectl tokens repeat legitimately
    gen_cfg.pad_token_id = tokenizer.eos_token_id
    gen_cfg.eos_token_id = tokenizer.eos_token_id
    gen_cfg.use_cache = True

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            generation_config=gen_cfg,
        )
    return tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()

def validate_command_completeness(command: str, user_input: str) -> bool:
    expected = expected_min_command_count(user_input)
    lines = [l.strip() for l in command.strip().split("\n") if l.strip().startswith("kubectl ")]
    if expected <= 1:
        return bool(lines)
    return len(lines) >= expected

def generate(message: str, history: List[Dict[str, str]] = None) -> Dict[str, str]:
    """Generate a kubectl command from a natural-language request.

    Returns a dict with keys:
      'command'   – the generated kubectl command string (may be empty)
      'reasoning' – CoT reasoning if available
      'clarify'   – if non-empty, the assistant could not understand the
                    request and this string should be shown to the user
                    instead of a command
    """
    if not message.strip():
        return {"command": "kubectl get pods", "reasoning": "Empty input – using default", "clarify": ""}

    normalized = normalize_human_query(message)
    is_multi   = detect_multi_command_request(message)
    slots      = extract_slots(message)
    requested_actions = normalize_requested_actions(message, slots)
    confidence = slot_confidence(slots, requested_actions)

    # ------------------------------------------------------------------ #
    # CONFIDENCE GATE: if we can't parse the request, ask for clarification
    # rather than emitting a wrong command.
    # ------------------------------------------------------------------ #
    if confidence < CONFIDENCE_THRESHOLD:
        # Try to give the user a helpful hint about what we missed
        missing = []
        if not requested_actions:
            missing.append("the action (e.g. get, create, delete, scale, logs)")
        if not slots.get("resource"):
            missing.append("the resource type (e.g. pod, deployment, service)")
        if not slots.get("name") and requested_actions and requested_actions[0] not in {"get"}:
            missing.append("the resource name")
        hint = ", ".join(missing) if missing else "some details"
        clarify_msg = (
            f"I couldn't fully understand your request (confidence {confidence:.0%}). "
            f"Could you clarify {hint}?\n"
            f"Example: 'delete pod nginx in the dev namespace'"
        )
        return {"command": "", "reasoning": "", "clarify": clarify_msg}

    # ------------------------------------------------------------------ #
    # STEP 1 – Rule-based (primary, deterministic)
    # For high-confidence parses the rule-based system is nearly perfect
    # and much faster than the LLM.
    # ------------------------------------------------------------------ #
    rule_commands = build_rule_based_plan(message)
    rule_cmd = "\n".join(rule_commands) if rule_commands else ""
    if rule_cmd:
        rule_cmd = repair_command(rule_cmd, message)

    rule_valid = bool(rule_cmd) and validate_kubectl_command(rule_cmd, message)

    if rule_valid and confidence >= RULE_TRUST_THRESHOLD and not is_multi:
        # High confidence + valid rule-based answer + single command → return immediately,
        # no LLM call needed.
        return {
            "command": rule_cmd,
            "reasoning": f"Rule-based (confidence {confidence:.0%}, no LLM needed)",
            "clarify": "",
        }

    # ------------------------------------------------------------------ #
    # STEP 2 – LLM enhancement (secondary, for lower-confidence or novel patterns)
    # ------------------------------------------------------------------ #
    if model and tokenizer:
        selected = hybrid_retrieve(rag_collection, normalized, top_k=FINAL_TOP_K, reranker_model=reranker) if rag_collection else []
        grounding = build_grounding_context(selected) if selected else {"examples": "None", "syntax": "- None", "references": "None"}
        system_msg, user_msg = build_prompt(message, grounding)
        messages_list = [
            {"role": "system", "content": system_msg},
            {"role": "user",   "content": user_msg},
        ]
        raw = decode_model_output(messages_list, is_multi_command=is_multi)

        reasoning = extract_reasoning(raw)
        llm_command = extract_command_only(raw, is_multi=is_multi)

        llm_command = enforce_exact_commands(cleanup_command(llm_command), message)
        if llm_command and validate_kubectl_command(llm_command, message) and validate_command_completeness(llm_command, message):
            return {"command": llm_command, "reasoning": reasoning or "LLM", "clarify": ""}

    # ------------------------------------------------------------------ #
    # STEP 3 – Fall back to rule-based even if it wasn't fully valid
    # (it's still better than the hardcoded default)
    # ------------------------------------------------------------------ #
    if rule_valid:
        return {
            "command": rule_cmd,
            "reasoning": "Rule-based fallback (LLM unavailable or produced invalid output)",
            "clarify": "",
        }

    # Last resort default
    return {"command": "kubectl get pods", "reasoning": "Default fallback after all methods failed", "clarify": ""}

def run_consistency_tests() -> bool:
    global rag_collection, reranker, model, tokenizer
    console.print("[bold]=== Self-Test Mode ===[/bold]")
    console.print("[dim]Initializing components for testing...[/dim]")
    if not rag_collection:
        try:
            rag_collection = build_rag_db(force_rebuild=False)
            reranker = load_reranker()
            console.print(f"[green]RAG DB ready: {rag_collection.count()} chunks[/green]")
        except Exception as e:
            console.print(f"[yellow]Warning: RAG database initialization failed: {e}[/yellow]")
            rag_collection = None

    if not model or not tokenizer:
        try:
            model, tokenizer = load_model()
            console.print("[green]Model loaded successfully![/green]")
        except Exception as e:
            console.print(f"[yellow]Warning: Model loading failed: {e}[/yellow]")
            console.print("[dim]Tests will use rule-based fallback only.[/dim]")
            model = None
            tokenizer = None

    tests = [
        {"prompt": "List all pods in dev namespace", "must_contain": ["kubectl", "get", "pod", "-n dev"]},
        {"prompt": "Get logs from pod api-server and follow", "must_contain": ["kubectl", "logs", "api-server", "-f"]},
        {"prompt": "Expose deployment my-app on port 80 as ClusterIP", "must_contain": ["kubectl", "expose", "deployment", "my-app", "--port=80", "--type=ClusterIP"]},
        {"prompt": "Create deployment frontend using image nginx with 3 replicas", "must_contain": ["kubectl", "deployment", "frontend", "--image=nginx"]},
        {"prompt": "Restart deployment backend in prod namespace", "must_contain": ["kubectl", "rollout", "restart", "deployment/backend", "-n prod"]},
        {"prompt": "Delete pod temp-pod in qa namespace", "must_contain": ["kubectl", "delete", "pod", "temp-pod", "-n qa"]},
        {"prompt": "Show only running pods in all namespaces", "must_contain": ["kubectl", "get", "pod", "--field-selector=status.phase=Running"]},
        {"prompt": "Create a configmap named app-config from a literal key-value pair mode=production", "must_contain": ["kubectl", "create", "configmap", "app-config", "--from-literal=mode=production"]},
        {"prompt": "Create a secret named db-creds with username=admin", "must_contain": ["kubectl", "create", "secret", "db-creds", "--from-literal=username=admin"]},
        {"prompt": "Create configmap named settings with key DEBUG=false and LEVEL=info", "must_contain": ["kubectl", "create", "configmap", "settings", "--from-literal"]},
        {"prompt": "Update the image of an existing deployment web to nginx:1.26", "must_contain": ["kubectl", "set", "image", "deployment/web", "nginx:1.26"]},
        {"prompt": "Set the target replicas for deployment web to 3 in prod namespace", "must_contain": ["kubectl", "scale", "deployment", "web", "--replicas=3", "-n prod"]},
        {"prompt": "Get dataset configmaps in dev namespace", "must_contain": ["kubectl", "get", "configmap", "-n dev"]},
        {"prompt": "Create deployment api with image nginx and expose it on port 80", "must_contain": ["kubectl", "create", "kubectl", "expose", "--port=80"]},
        {"prompt": "Create a pod named nginx-test using image nginx and expose port 8080.", "must_contain": ["kubectl run nginx-test --image=nginx", "kubectl expose pod nginx-test --port=8080"]},
        {"prompt": "Delete pod old-pod and then scale deployment web to 3 in prod namespace", "must_contain": ["kubectl delete pod old-pod", "kubectl scale deployment web --replicas=3 -n prod"]},
        {"prompt": "First create deployment redis-cache with image redis:7, followed by expose it on port 6379", "must_contain": ["kubectl create deployment redis-cache --image=redis:7", "kubectl expose deployment redis-cache --port=6379"]},
        {"prompt": "Get pods in dev namespace and then describe pod api-server", "must_contain": ["kubectl get pods -n dev", "kubectl describe pod api-server -n dev"]},
        {"prompt": "Run an alpine pod interactively with a shell and delete it after exit.", "must_contain": ["kubectl run alpine --image=alpine -it --rm --restart=Never -- /bin/sh"]},
        {"prompt": "Create a pod named busybox-test that runs the command sleep 1000.", "must_contain": ["kubectl run busybox-test --image=busybox", "--command", "--", "sleep 1000"]},
    ]

    console.print("\n[bold]=== Consistency Test Run ===[/bold]")
    passed = 0
    for i, t in enumerate(tests, start=1):
        try:
            result = generate(t["prompt"])
            out = result["command"]
            valid = validate_kubectl_command(out, t["prompt"])
            text = out.lower()
            contains = all(token.lower() in text for token in t["must_contain"])
            ok = valid and contains
            status = "[green]PASS[/green]" if ok else "[red]FAIL[/red]"
            console.print(f"[{status}] #{i}")
            console.print(f"  Prompt : {t['prompt']}")
            console.print(f"  Output : {out}")
            console.print(f"  Valid  : {valid}")
            if not contains:
                missing = [tok for tok in t["must_contain"] if tok.lower() not in text]
                console.print(f"  Missing: {missing}")
            if ok:
                passed += 1
        except Exception as e:
            console.print(f"[red][FAIL] #{i} - Exception: {e}[/red]")

    total = len(tests)
    console.print(f"\n[bold]Result: {passed}/{total} passed[/bold]")
    return passed == total

# ============================== Initialization ==============================
rag_collection = None
reranker = None
tokenizer = None
model = None

def initialize_components():
    global rag_collection, reranker, tokenizer, model, use_rag
    try:
        console.print("[dim]Loading RAG database...[/dim]")
        rag_collection = build_rag_db(force_rebuild=False)
        if rag_collection:
            console.print(f"[green]✅ RAG database ready: {rag_collection.count()} chunks[/green]")
            reranker = load_reranker()
            if reranker:
                console.print("[green]✅ Reranker loaded[/green]")
        else:
            console.print("[yellow]⚠️ RAG database not available. RAG will be disabled.[/yellow]")
            use_rag = False
    except Exception as e:
        error_msg = str(e)
        console.print(f"[red]❌ RAG initialization failed: {error_msg}[/red]")
        if "DLL load failed" in error_msg or "specified module could not be found" in error_msg:
            console.print("[bold yellow]HINT: This usually means the Microsoft Visual C++ Redistributable is missing.[/bold yellow]")
            console.print("[yellow]Download it here: https://aka.ms/vs/17/release/vc_redist.x64.exe[/yellow]")
        use_rag = False

    try:
        console.print("[dim]Loading language model...[/dim]")
        model, tokenizer = load_model()
        console.print("[green]✅ Model loaded successfully[/green]")
    except Exception as e:
        error_msg = str(e)
        console.print(f"[red]❌ Model loading failed: {error_msg}[/red]")
        if "DLL load failed" in error_msg or "c10.dll" in error_msg or "specified module could not be found" in error_msg:
            console.print("[bold yellow]HINT: This usually means the Microsoft Visual C++ Redistributable is missing.[/bold yellow]")
            console.print("[yellow]Download it here: https://aka.ms/vs/17/release/vc_redist.x64.exe[/yellow]")
        console.print("[yellow]The assistant will use rule‑based fallback only.[/yellow]")
        model = tokenizer = None

def rebuild_rag():
    """Force rebuild the RAG database."""
    global rag_collection, use_rag
    console.print("[bold yellow]Rebuilding RAG database...[/bold yellow]")
    try:
        new_collection = build_rag_db(force_rebuild=True)
        if new_collection:
            rag_collection = new_collection
            use_rag = True
            console.print(f"[green]✅ RAG database rebuilt successfully! Now contains {rag_collection.count()} chunks.[/green]")
        else:
            console.print("[red]❌ RAG rebuild failed – collection is empty.[/red]")
    except Exception as e:
        console.print(f"[red]❌ RAG rebuild failed: {e}[/red]")

def log_feedback(prompt: str, rejected: str, chosen: Optional[str]):
    import json

    # Save to file
    record = {
        "prompt": prompt,
        "chosen": chosen if chosen else rejected,
        "rejected": rejected if chosen else ""
    }
    with open("user_feedback.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
        
    # Inject into RAG if corrected
    if chosen and rag_collection:
        doc = f"Question: {prompt}\nCommand: {chosen}"
        chunk_id = f"feedback_{int(time.time())}"
        try:
            rag_collection.add(
                documents=[doc],
                ids=[chunk_id],
                metadatas=[{"source": "user_feedback"}]
            )
            console.print("[green]✅ Added correction to RAG memory for instant learning![/green]")
        except Exception as e:
            console.print(f"[yellow]⚠️ Could not add to RAG memory: {e}[/yellow]")

def log_rejected_feedback(prompt: str, rejected: str):
    import json
    record = {
        "prompt": prompt,
        "chosen": "",
        "rejected": rejected,
    }
    with open("user_feedback.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")

# -------------------------------------------------------------------
# Optional Gradio UI (ported from rag_scrape.py)
# -------------------------------------------------------------------
def cli_main():
    global use_rag, rag_collection

    print_banner()

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as progress:
        progress.add_task(description="Initializing components...", total=None)
        initialize_components()

    console.clear()
    print_banner()
    console.print("\n[bold green]Ready![/bold green] Type your query below.\n")

    while True:
        rag_indicator = "[RAG]" if use_rag else "[noRAG]"
        prompt_str = f"[bold cyan]>>> {rag_indicator} [/bold cyan]"
        
        try:
            user_input = Prompt.ask(prompt_str)
        except KeyboardInterrupt:
            console.print("\n[yellow]Goodbye![/yellow]")
            break

        cmd = user_input.strip().lower()

        if cmd in ("/exit", "/quit", "exit", "quit"):
            console.print("[yellow]Goodbye![/yellow]")
            break

        if cmd == "/help":
            show_help()
            continue

        if cmd == "/examples":
            show_examples()
            continue

        if cmd == "/clear":
            console.clear()
            print_banner()
            continue

        if cmd == "/rag on":
            if rag_collection:
                use_rag = True
                console.print("[green]✅ RAG enabled[/green]")
            else:
                console.print("[red]❌ Cannot enable RAG: database not available[/red]")
            continue

        if cmd == "/rag off":
            use_rag = False
            console.print("[yellow]⏸️  RAG disabled[/yellow]")
            continue

        if cmd == "/rag rebuild":
            rebuild_rag()
            continue
            
        if cmd == "/train":
            console.print("[bold yellow]Starting DPO self-training...[/bold yellow]")
            import subprocess
            try:
                subprocess.run([sys.executable, "train_adapter.py"], check=True)
                console.print("[green]✅ Training complete![/green]")
                global model
                # Some PeftModel instances support reload_adapters, otherwise we advise restarting
                if hasattr(model, 'active_adapter') and hasattr(model, 'load_adapter'):
                    console.print("[dim]Reloading adapters...[/dim]")
                    # For peft we can try swapping or reloading
                    console.print("[yellow]Restart the CLI to fully apply the updated adapter.[/yellow]")
                else:
                    console.print("[yellow]Restart the CLI to fully apply the updated adapter.[/yellow]")
            except subprocess.CalledProcessError as e:
                console.print(f"[red]❌ Training failed with error code {e.returncode}[/red]")
            except Exception as e:
                console.print(f"[red]❌ Training failed: {e}[/red]")
            continue

        if not user_input.strip():
            continue

        # Generate command with progress spinner
        start_time = time.time()
        result = {"command": "", "reasoning": ""}
        with Progress(SpinnerColumn(), TextColumn("[dim]Generating command...[/dim]"), transient=True) as progress:
            progress.add_task("", total=None)
            original_collection = rag_collection
            if not use_rag:
                rag_collection = None
            try:
                result = generate(user_input, history=None)
            finally:
                rag_collection = original_collection

        elapsed = time.time() - start_time
        command   = result.get("command", "")
        reasoning = result.get("reasoning", "")
        clarify   = result.get("clarify", "")

        # Display result
        console.print()

        # If the system wasn't confident enough, show a clarification prompt
        # instead of a wrong command.
        if clarify:
            console.print(Panel(
                f"[bold yellow]{clarify}[/bold yellow]",
                title="❓ Clarification Needed",
                border_style="yellow",
            ))
            console.print()
            continue

        # Optionally show reasoning (can be enabled via env var or for debugging)
        SHOW_REASONING = os.getenv("SHOW_REASONING", "false").lower() == "true"
        if SHOW_REASONING and reasoning:
            console.print(Panel(
                f"[dim]{reasoning}[/dim]",
                title="🧠 Reasoning",
                border_style="blue",
            ))

        console.print(Panel(
            f"[bold green]{command}[/bold green]",
            title=f"💡 Generated Command (took {elapsed:.1f}s)",
            border_style="green",
        ))
        
        feedback = Prompt.ask("[cyan]Did this command work? (y/n/e(dit)/s(kip))[/cyan]", choices=["y", "n", "e", "s"], default="s")
        if feedback == "y":
            log_feedback(user_input, command, None)
            console.print("[dim]Feedback saved.[/dim]")
        elif feedback in ["n", "e"]:
            corrected = Prompt.ask("[cyan]Please enter the correct command[/cyan]")
            if corrected.strip():
                log_feedback(user_input, command, corrected.strip())
                
        console.print()

if __name__ == "__main__":
    if "--self-test" in sys.argv:
        ok = run_consistency_tests()
        raise SystemExit(0 if ok else 1)
    console.print("[yellow]Interactive CLI mode has been removed. Start the FastAPI server via api.py and use the React UI.[/yellow]")
