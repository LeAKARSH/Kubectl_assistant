"""
Lazy‑load the 2B document QA model (8‑bit quantized).
Unloads after 120 seconds of inactivity.
"""
import threading
import time
import gc
from typing import Optional, Tuple, Any

_model: Any = None
_tokenizer: Any = None
_last_used: float = 0.0
_lock = threading.Lock()

def _lazy_load():
    """Load the document model if not already loaded."""
    global _model, _tokenizer
    if _model is None:
        from config import DOC_MODEL_PATH, USE_8BIT_DOC
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"⏳ Loading document model {DOC_MODEL_PATH} ...")
        _tokenizer = AutoTokenizer.from_pretrained(DOC_MODEL_PATH)
        if _tokenizer.pad_token is None:
            _tokenizer.pad_token = _tokenizer.eos_token
        import torch
        load_in_8bit = USE_8BIT_DOC and torch.cuda.is_available()
        if load_in_8bit:
            _model = AutoModelForCausalLM.from_pretrained(
                DOC_MODEL_PATH,
                load_in_8bit=True,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
        else:
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            device_map = "auto" if torch.cuda.is_available() else "cpu"
            _model = AutoModelForCausalLM.from_pretrained(
                DOC_MODEL_PATH,
                torch_dtype=dtype,
                device_map=device_map,
                low_cpu_mem_usage=True,
            )
        _model.eval()
        print("✅ Document model loaded.")
    global _last_used
    _last_used = time.time()

def _unload_if_idle():
    """Check every 30 seconds; unload if idle > 120s."""
    global _model, _tokenizer
    while True:
        time.sleep(30)
        with _lock:
            if _model is not None and (time.time() - _last_used) > 120:
                print("🔄 Unloading document model (idle timeout).")
                del _model, _tokenizer
                _model, _tokenizer = None, None
                gc.collect()

# Start unload watchdog thread
threading.Thread(target=_unload_if_idle, daemon=True).start()

def generate_doc_answer(prompt: str, max_tokens: int = 512) -> str:
    """Generate answer from the document model."""
    import torch
    with _lock:
        _lazy_load()
        global _last_used
        _last_used = time.time()
    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3072)
    model_device = next(_model.parameters()).device
    inputs = {k: v.to(model_device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = _model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            pad_token_id=_tokenizer.eos_token_id,
            eos_token_id=_tokenizer.eos_token_id,
            use_cache=True,
        )
    response = _tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return response