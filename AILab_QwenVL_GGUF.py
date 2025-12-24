# ComfyUI-QwenVL (GGUF)
# GGUF nodes powered by llama.cpp for Qwen-VL models, including Qwen3-VL and Qwen2.5-VL.
# Provides vision-capable GGUF inference and prompt execution.
#
# Models are loaded via llama-cpp-python and configured through gguf_models.json.
# This integration script follows GPL-3.0 License.
# When using or modifying this code, please respect both the original model licenses
# and this integration's license terms.
#
# Source: https://github.com/1038lab/ComfyUI-QwenVL
# MODIFIED: Refactored to use a subprocess worker for model management to prevent VRAM leaks.

import base64
import io
import inspect
import json
import sys
import time
import atexit
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import folder_paths
from AILab_OutputCleaner import OutputCleanConfig, clean_model_output

NODE_DIR = Path(__file__).parent
CONFIG_PATH = NODE_DIR / "hf_models.json"
SYSTEM_PROMPTS_PATH = NODE_DIR / "AILab_System_Prompts.json"
GGUF_CONFIG_PATH = NODE_DIR / "gguf_models.json"


def _load_prompt_config():
    preset_prompts = ["🖼️ Detailed Description"]
    system_prompts: dict[str, str] = {}

    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh) or {}
        preset_prompts = data.get("_preset_prompts") or preset_prompts
        system_prompts = data.get("_system_prompts") or system_prompts
    except Exception as exc:
        print(f"[QwenVL] Config load failed: {exc}")

    try:
        with open(SYSTEM_PROMPTS_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh) or {}
        qwenvl_prompts = data.get("qwenvl") or {}
        preset_override = data.get("_preset_prompts") or []
        if isinstance(qwenvl_prompts, dict) and qwenvl_prompts:
            system_prompts = qwenvl_prompts
        if isinstance(preset_override, list) and preset_override:
            preset_prompts = preset_override
    except FileNotFoundError:
        pass
    except Exception as exc:
        print(f"[QwenVL] System prompts load failed: {exc}")

    return preset_prompts, system_prompts


PRESET_PROMPTS, SYSTEM_PROMPTS = _load_prompt_config()


def _load_gguf_vl_catalog():
    if not GGUF_CONFIG_PATH.exists():
        return {"base_dir": "LLM/GGUF", "models": {}}
    try:
        with open(GGUF_CONFIG_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh) or {}
    except Exception as exc:
        print(f"[QwenVL] gguf_models.json load failed: {exc}")
        return {"base_dir": "LLM/GGUF", "models": {}}

    base_dir = data.get("base_dir") or "LLM/GGUF"
    flattened: dict[str, dict] = {}
    repos = data.get("qwenVL_model") or data.get("vl_repos") or data.get("repos") or {}
    seen_display_names: set[str] = set()
    for repo_key, repo in repos.items():
        if not isinstance(repo, dict):
            continue
        author = repo.get("author") or repo.get("publisher")
        repo_name = repo.get("repo_name") or repo.get("repo_name_override") or repo_key
        repo_id = repo.get("repo_id") or (f"{author}/{repo_name}" if author and repo_name else None)
        alt_repo_ids = repo.get("alt_repo_ids") or []
        defaults = repo.get("defaults") or {}
        mmproj_file = repo.get("mmproj_file")
        model_files = repo.get("model_files") or []
        for model_file in model_files:
            display = Path(model_file).name
            if display in seen_display_names:
                display = f"{display} ({repo_key})"
            seen_display_names.add(display)
            flattened[display] = {**defaults, "author": author, "repo_dirname": repo_name, "repo_id": repo_id, "alt_repo_ids": alt_repo_ids, "filename": model_file, "mmproj_filename": mmproj_file}
    legacy_models = data.get("models") or {}
    for name, entry in legacy_models.items():
        if isinstance(entry, dict):
            flattened[name] = entry
    return {"base_dir": base_dir, "models": flattened}


GGUF_VL_CATALOG = _load_gguf_vl_catalog()


def _tensor_to_base64_png(tensor) -> str | None:
    if tensor is None:
        return None
    if tensor.ndim == 4:
        tensor = tensor[0]
    array = (tensor * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    pil_img = Image.fromarray(array, mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _sample_video_frames(video, frame_count: int):
    if video is None:
        return []
    if video.ndim != 4:
        return [video]
    total = int(video.shape[0])
    frame_count = max(int(frame_count), 1)
    if total <= frame_count:
        return [video[i] for i in range(total)]
    idx = np.linspace(0, total - 1, frame_count, dtype=int)
    return [video[i] for i in idx]


class ModelWorkerManager:
    """A singleton to manage the lifecycle of the model worker subprocess."""
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelWorkerManager, cls).__new__(cls)
            cls._instance.process = None
            cls._instance.lock = threading.Lock()
            atexit.register(cls._instance.shutdown_worker)
        return cls._instance

    def _ensure_worker_is_running(self):
        """Starts or restarts the worker subprocess if it's not running."""
        if self.process and self.process.poll() is None:
            return

        python_executable = sys.executable
        worker_script = Path(__file__).parent / "AILab_QwenVL_GGUF_worker.py"
        
        self.process = subprocess.Popen(
            [python_executable, str(worker_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            encoding='utf-8',
            errors='ignore',
            bufsize=1
        )
        
        line = self.process.stdout.readline()
        if "WORKER_READY" not in line:
            self.shutdown_worker()
            raise RuntimeError(f"Worker process failed to initialize. First line was: '{line.strip()}'")
        print("[QwenVL Manager] Worker process started successfully.")

    def shutdown_worker(self):
        """Sends a shutdown command and terminates the worker process."""
        with self.lock:
            if not self.process or self.process.poll() is not None:
                return
            
            print("[QwenVL Manager] Shutting down worker process...")
            try:
                shutdown_command = json.dumps({"command": "shutdown"}) + "\n"
                self.process.stdin.write(shutdown_command)
                self.process.stdin.flush()
                self.process.wait(timeout=5)
            except (IOError, BrokenPipeError, subprocess.TimeoutExpired):
                self.process.kill()
            finally:
                self.process = None
                print("[QwenVL Manager] Worker process stopped.")

    def run_task(self, task: dict) -> str:
        """Sends a task to the worker, waits for intermediate status updates, and returns the final result."""
        with self.lock:
            self._ensure_worker_is_running()
            
            try:
                payload = json.dumps(task) + "\n"
                self.process.stdin.write(payload)
                self.process.stdin.flush()

                # Loop to handle multiple responses from the worker (e.g., download status)
                while True:
                    response_line = self.process.stdout.readline()
                    
                    if not response_line:
                        # This can happen if the process exits without a proper final message
                        raise RuntimeError("Worker process ended unexpectedly. Check the console for errors.")

                    response = json.loads(response_line)
                    status = response.get("status")

                    if status == "downloading":
                        print(f"[QwenVL Manager] Worker started downloading: {response.get('file')}")
                        continue # Wait for the next message
                    
                    elif status == "download_complete":
                        print(f"[QwenVL Manager] Worker finished downloading: {response.get('file')}")
                        continue # Wait for the next message (usually the final result)

                    elif status == "success":
                        return response.get("result") # Final result received

                    elif status == "error":
                        print(f"[QwenVL Worker Error]: {response.get('traceback', response['error'])}")
                        raise RuntimeError(f"Error in worker process: {response['error']}")
                    
                    else:
                        # Should not happen with a well-behaved worker
                        raise RuntimeError(f"Received unknown status from worker: {status}")

            except (IOError, BrokenPipeError) as e:
                print(f"[QwenVL Manager] Communication error: {e}. Restarting worker.")
                self.shutdown_worker()
                raise RuntimeError("Worker connection lost. Please try the operation again.")


manager = ModelWorkerManager()


class QwenVLGGUFBase:
    """Base class for nodes, delegating operations to the worker manager."""
    
    def run(self, **kwargs):
        torch.manual_seed(int(kwargs['seed']))

        prompt = SYSTEM_PROMPTS.get(kwargs['preset_prompt'], kwargs['preset_prompt'])
        if kwargs.get('custom_prompt', "").strip():
            prompt = kwargs['custom_prompt'].strip()

        images_b64: list[str] = []
        if kwargs.get('image') is not None:
            if img_b64 := _tensor_to_base64_png(kwargs['image']):
                images_b64.append(img_b64)
        if kwargs.get('video') is not None:
            for frame in _sample_video_frames(kwargs['video'], int(kwargs['frame_count'])):
                if img_b64 := _tensor_to_base64_png(frame):
                    images_b64.append(img_b64)
        
        task = {k: v for k, v in kwargs.items() if k not in ['image', 'video']}
        task['user_prompt'] = prompt
        task['images_b64'] = images_b64
        
        result_text = manager.run_task(task)
        
        if not kwargs.get('keep_model_loaded', True):
            print("[QwenVL] Unloading model as 'keep_model_loaded' is False.")
            manager.shutdown_worker()
            
        return (result_text,)


class AILab_QwenVL_GGUF(QwenVLGGUFBase):
    @classmethod
    def INPUT_TYPES(cls):
        models = GGUF_VL_CATALOG.get("models") or {}
        model_keys = sorted([k for k, v in models.items() if (v or {}).get("mmproj_filename")]) or ["(edit gguf_models.json)"]
        default_model = model_keys[0]
        prompts = PRESET_PROMPTS or ["🖼️ Detailed Description"]
        default_prompt = "🖼️ Detailed Description" if "🖼️ Detailed Description" in prompts else prompts[0]

        return {
            "required": {
                "model_name": (model_keys, {"default": default_model}),
                "preset_prompt": (prompts, {"default": default_prompt}),
                "custom_prompt": ("STRING", {"default": "", "multiline": True}),
                "max_tokens": ("INT", {"default": 512, "min": 64, "max": 2048}),
                "keep_model_loaded": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1}),
            },
            "optional": {"image": ("IMAGE",), "video": ("IMAGE",)},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("RESPONSE",)
    FUNCTION = "process"
    CATEGORY = "🧪AILab/QwenVL"

    def process(self, model_name, preset_prompt, custom_prompt, max_tokens, keep_model_loaded, seed, image=None, video=None):
        return self.run(
            model_name=model_name, preset_prompt=preset_prompt, custom_prompt=custom_prompt,
            image=image, video=video, frame_count=16, max_tokens=max_tokens,
            temperature=0.6, top_p=0.9, repetition_penalty=1.2,
            seed=seed, keep_model_loaded=keep_model_loaded,
            device="auto", ctx=None, n_batch=None, gpu_layers=None,
            image_max_tokens=None, top_k=None, pool_size=None
        )


class AILab_QwenVL_GGUF_Advanced(QwenVLGGUFBase):
    @classmethod
    def INPUT_TYPES(cls):
        models = GGUF_VL_CATALOG.get("models") or {}
        model_keys = sorted([k for k, v in models.items() if (v or {}).get("mmproj_filename")]) or ["(edit gguf_models.json)"]
        default_model = model_keys[0]
        prompts = PRESET_PROMPTS or ["🖼️ Detailed Description"]
        default_prompt = "🖼️ Detailed Description" if "🖼️ Detailed Description" in prompts else prompts[0]
        
        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        device_options = ["auto", "cpu", "mps"] + [f"cuda:{i}" for i in range(num_gpus)]

        return {
            "required": {
                "model_name": (model_keys, {"default": default_model}),
                "device": (device_options, {"default": "auto"}),
                "preset_prompt": (prompts, {"default": default_prompt}),
                "custom_prompt": ("STRING", {"default": "", "multiline": True}),
                "max_tokens": ("INT", {"default": 512, "min": 64, "max": 4096}),
                "temperature": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0}),
                "repetition_penalty": ("FLOAT", {"default": 1.2, "min": 0.5, "max": 2.0}),
                "frame_count": ("INT", {"default": 16, "min": 1, "max": 64}),
                "ctx": ("INT", {"default": 8192, "min": 1024, "max": 262144, "step": 512}),
                "n_batch": ("INT", {"default": 512, "min": 64, "max": 32768, "step": 64}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 200}),
                "image_max_tokens": ("INT", {"default": 4096, "min": 256, "max": 1024000, "step": 256}),
                "top_k": ("INT", {"default": 0, "min": 0, "max": 32768}),
                "pool_size": ("INT", {"default": 4194304, "min": 1048576, "max": 10485760, "step": 524288}),
                "keep_model_loaded": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1}),
            },
            "optional": {"image": ("IMAGE",), "video": ("IMAGE",)},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("RESPONSE",)
    FUNCTION = "process"
    CATEGORY = "🧪AILab/QwenVL"

    def process(self, **kwargs):
        return self.run(**kwargs)


class AnyType(str):
    def __ne__(self, __value: object) -> bool: return False

class AILab_QwenVL_Unload_GGUF:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"any_input": (AnyType('*'), ), "unload_model": ("BOOLEAN", {"default": True})}}
    
    RETURN_TYPES = (AnyType('*'),)
    RETURN_NAMES = ("output",)
    OUTPUT_NODE = True
    FUNCTION = "unload"
    CATEGORY = "🧪AILab/QwenVL"

    def unload(self, any_input, unload_model):
        if unload_model:
            print("[QwenVL Unloader] Requesting model unload.")
            manager.shutdown_worker()
        return (any_input,)


NODE_CLASS_MAPPINGS = {
    "AILab_QwenVL_GGUF": AILab_QwenVL_GGUF,
    "AILab_QwenVL_GGUF_Advanced": AILab_QwenVL_GGUF_Advanced,
    "AILab_QwenVL_Unload_GGUF": AILab_QwenVL_Unload_GGUF,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AILab_QwenVL_GGUF": "QwenVL (GGUF)",
    "AILab_QwenVL_GGUF_Advanced": "QwenVL Advanced (GGUF)",
    "AILab_QwenVL_Unload_GGUF": "QwenVL Unload Model (GGUF)",
}