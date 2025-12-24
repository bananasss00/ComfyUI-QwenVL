# AILab_QwenVL_GGUF_worker.py
# This script runs in a separate process to handle model loading and inference,
# preventing memory leaks in the main ComfyUI process.

import gc
import inspect
import json
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

# --- Setup sys.path to allow imports from the main ComfyUI environment ---
current_node_path = Path(__file__).parent
comfyui_path = current_node_path.parent.parent
sys.path.insert(0, str(current_node_path))
sys.path.insert(1, str(comfyui_path))

# --- Local imports after path setup ---
import folder_paths
from AILab_OutputCleaner import OutputCleanConfig, clean_model_output


@dataclass(frozen=True)
class GGUFVLResolved:
    display_name: str
    repo_id: str | None
    alt_repo_ids: list[str]
    author: str | None
    repo_dirname: str
    model_filename: str
    mmproj_filename: str | None
    context_length: int
    image_max_tokens: int
    n_batch: int
    gpu_layers: int
    top_k: int
    pool_size: int

def _resolve_base_dir(base_dir_value: str) -> Path:
    base_dir = Path(base_dir_value)
    return base_dir if base_dir.is_absolute() else Path(folder_paths.models_dir) / base_dir

def _safe_dirname(value: str) -> str:
    value = (value or "").strip()
    return "".join(ch for ch in value if ch.isalnum() or ch in "._- ").strip() or "unknown" if value else "unknown"

def _model_name_to_filename_candidates(model_name: str) -> set[str]:
    raw = (model_name or "").strip()
    if not raw: return set()
    candidates = {raw, f"{raw}.gguf"}
    if " / " in raw:
        tail = raw.split(" / ", 1)[1].strip()
        candidates.update({tail, f"{tail}.gguf"})
    if "/" in raw:
        tail = raw.rsplit("/", 1)[-1].strip()
        candidates.update({tail, f"{tail}.gguf"})
    return candidates

def _send_status_update(status: str, file: str = None):
    """Helper function to send a JSON status update to stdout."""
    message = {"status": status}
    if file:
        message["file"] = file
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()

def _download_single_file(repo_ids: list[str], filename: str, target_path: Path):
    from huggingface_hub import hf_hub_download
    if target_path.exists():
        # No need to print here, the main process is not waiting for this.
        return

    target_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Send "downloading" status before the blocking call
    _send_status_update("downloading", file=filename)
    
    last_exc: Exception | None = None
    for repo_id in repo_ids:
        if not repo_id: continue
        print(f"[QwenVL Worker] Attempting download of {filename} from {repo_id}", file=sys.stderr)
        try:
            downloaded = hf_hub_download(
                repo_id=repo_id, filename=filename, repo_type="model",
                local_dir=str(target_path.parent), local_dir_use_symlinks=False
            )
            Path(downloaded).replace(target_path)
            
            # Send "download_complete" status
            _send_status_update("download_complete", file=filename)
            
            print(f"[QwenVL Worker] Download complete: {target_path}", file=sys.stderr)
            return
        except Exception as exc:
            last_exc = exc
            print(f"[QwenVL Worker] Download from {repo_id} failed: {exc}", file=sys.stderr)
            
    # If the loop finishes without returning, the download failed.
    raise FileNotFoundError(f"Download failed for {filename} from all repositories: {last_exc}")

def _resolve_model_entry(model_name: str, catalog: dict) -> GGUFVLResolved:
    all_models = catalog.get("models") or {}
    entry = all_models.get(model_name) or {}
    if not entry:
        wanted = _model_name_to_filename_candidates(model_name)
        for candidate in all_models.values():
            filename = candidate.get("filename")
            if filename and Path(filename).name in wanted:
                entry = candidate
                break

    if not entry.get("filename"):
        raise ValueError(f"gguf_vl_models.json entry missing 'filename' for: {model_name}")

    repo_id = entry.get("repo_id")
    repo_dirname_val = repo_id.split("/")[-1] if isinstance(repo_id, str) and "/" in repo_id else model_name
    repo_dirname = entry.get("repo_dirname") or repo_dirname_val

    def _int(name: str, default: int) -> int:
        try: return int(entry.get(name, default))
        except (ValueError, TypeError): return default

    return GGUFVLResolved(
        display_name=model_name,
        repo_id=repo_id,
        alt_repo_ids=[str(x) for x in entry.get("alt_repo_ids", []) if x],
        author=str(entry.get("author")) if entry.get("author") else None,
        repo_dirname=_safe_dirname(repo_dirname),
        model_filename=str(entry.get("filename")),
        mmproj_filename=str(mm) if (mm := entry.get("mmproj_filename")) else None,
        context_length=_int("context_length", 8192), image_max_tokens=_int("image_max_tokens", 4096),
        n_batch=_int("n_batch", 512), gpu_layers=_int("gpu_layers", -1),
        top_k=_int("top_k", 0), pool_size=_int("pool_size", 4194304)
    )

def _filter_kwargs_for_callable(fn, kwargs: dict) -> dict:
    try: sig = inspect.signature(fn)
    except Exception: return dict(kwargs)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()): return dict(kwargs)
    allowed = {p.name for p in params.values() if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    return {k: v for k, v in kwargs.items() if k in allowed}


class ModelWorker:
    def __init__(self):
        self.llm = None
        self.chat_handler = None
        self.current_signature = None
        from AILab_QwenVL_GGUF import GGUF_VL_CATALOG
        self.catalog = GGUF_VL_CATALOG

    def _load_model(self, task: dict):
        import torch
        
        model_name = task['model_name']
        resolved = _resolve_model_entry(model_name, self.catalog)
        base_dir = _resolve_base_dir(self.catalog.get("base_dir") or "llm/GGUF")
        target_dir = base_dir / _safe_dirname(resolved.author) / _safe_dirname(resolved.repo_dirname)

        model_path = target_dir / Path(resolved.model_filename).name
        mmproj_path = target_dir / Path(resolved.mmproj_filename).name if resolved.mmproj_filename else None

        repo_ids = [resolved.repo_id] + resolved.alt_repo_ids
        if not model_path.exists():
            _download_single_file(repo_ids, resolved.model_filename, model_path)
        if mmproj_path and not mmproj_path.exists():
            _download_single_file(repo_ids, resolved.mmproj_filename, mmproj_path)

        def pick_device(choice: str) -> str:
            if choice == "auto":
                if torch.cuda.is_available(): return "cuda"
                if getattr(torch.backends, "mps", {}).is_available(): return "mps"
                return "cpu"
            return choice if choice != "cpu" else "cpu"
        
        device = pick_device(task['device'])
        n_gpu_layers = resolved.gpu_layers if task['gpu_layers'] is None else int(task['gpu_layers'])
        if device != "cuda": n_gpu_layers = 0
        
        signature = (str(model_path), str(mmproj_path), task.get('ctx'), task.get('n_batch'), n_gpu_layers)
        if self.llm and self.current_signature == signature: return

        self.release_model()
        from llama_cpp import Llama
        
        if mmproj_path and mmproj_path.exists():
            try: from llama_cpp.llama_chat_format import Qwen3VLChatHandler as QH
            except ImportError: from llama_cpp.llama_chat_format import Qwen25VLChatHandler as QH
            img_max = task['image_max_tokens'] or resolved.image_max_tokens
            handler_kwargs = {"clip_model_path": str(mmproj_path), "image_max_tokens": img_max, "verbose": False}
            self.chat_handler = QH(**_filter_kwargs_for_callable(QH, handler_kwargs))

        llm_kwargs = {
            "model_path": str(model_path), "n_gpu_layers": n_gpu_layers,
            "n_ctx": task['ctx'] or resolved.context_length,
            "n_batch": task['n_batch'] or resolved.n_batch,
            "top_k": task['top_k'] or resolved.top_k,
            "pool_size": task['pool_size'] or resolved.pool_size,
            "verbose": False
        }
        if self.chat_handler: llm_kwargs["chat_handler"] = self.chat_handler

        print(f"[QwenVL Worker] Loading GGUF: {model_path.name} (gpu_layers={n_gpu_layers})", file=sys.stderr)
        self.llm = Llama(**_filter_kwargs_for_callable(Llama, llm_kwargs))
        self.current_signature = signature

    def _invoke(self, task: dict) -> str:
        content = [{"type": "text", "text": task['user_prompt']}]
        if self.chat_handler:
            content.extend([{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}} for img in task.get('images_b64', [])])

        messages = [
            {"role": "system", "content": "You are a helpful vision-language assistant. Answer directly with the final answer only."},
            {"role": "user", "content": content if len(content) > 1 else task['user_prompt']},
        ]
        
        start_time = time.perf_counter()
        result = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=task['max_tokens'], temperature=task['temperature'],
            top_p=task['top_p'], repeat_penalty=task['repetition_penalty'],
            seed=task['seed'], stop=["<|im_end|>", "<|im_start|>"]
        )
        elapsed = time.perf_counter() - start_time
        
        usage = result.get("usage", {})
        if (tokens := usage.get("completion_tokens", 0)) > 0:
            print(f"[QwenVL Worker] Inference: {tokens} tokens in {elapsed:.2f}s ({tokens / elapsed:.2f} tok/s)", file=sys.stderr)

        output = (result.get("choices", [{}])[0].get("message", {}).get("content", ""))
        return clean_model_output(str(output or ""), OutputCleanConfig(mode="text")).strip()

    def process_task(self, task: dict) -> str:
        self._load_model(task)
        return self._invoke(task)

    def release_model(self):
        if self.llm: del self.llm
        if self.chat_handler: del self.chat_handler
        self.llm, self.chat_handler, self.current_signature = None, None, None
        gc.collect()

    def run_loop(self):
        """Main worker loop: reads tasks from stdin and writes results to stdout."""
        print("WORKER_READY", flush=True)
        for line in sys.stdin:
            try:
                task = json.loads(line)
                if task.get("command") == "shutdown":
                    print("[QwenVL Worker] Shutdown command received.", file=sys.stderr)
                    break # Exit the loop to terminate
                
                result = self.process_task(task)
                response = {"status": "success", "result": result}
                
            except Exception:
                # Catch all exceptions to ensure a JSON error is always sent
                response = {
                    "status": "error",
                    "error": str(sys.exc_info()[1]),
                    "traceback": traceback.format_exc()
                }
            
            # The final response is sent here after all operations (including downloads) are complete
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()
        
        self.release_model()

if __name__ == "__main__":
    worker = ModelWorker()
    worker.run_loop()