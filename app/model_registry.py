"""Generation choices and their shared download packages."""
import sys

MODELS = {
    'bf16': {'label': 'YuE2 3B', 'description': 'Full precision · Metal / MLX CUDA', 'backend': 'mlx'},
    'ftw': {'label': 'YuE2 FTW 4.6B', 'description': 'Ruach Studio · BF16 · RS x3 v2 decoder · No 3B LoRAs', 'backend': 'mlx'},
    'cuda-bf16': {'label': 'YuE2 CUDA BF16', 'description': 'Original YuE2 · full precision', 'backend': 'cuda'},
    'cuda-fp8': {'label': 'YuE2 CUDA FP8', 'description': 'Experimental FP8 token generation · BF16 synthesis', 'backend': 'cuda'},
}


def default_model():
    return 'bf16' if sys.platform == 'darwin' else 'cuda-bf16'


def is_cuda(model):
    return MODELS.get(model, {}).get('backend') == 'cuda'


def available_models():
    if sys.platform == 'win32':
        return {'cuda-bf16': MODELS['cuda-bf16']}
    # The MLX worker only runs on a Mac; everywhere else the CUDA runtime renders.
    return {key:value for key,value in MODELS.items() if is_cuda(key) == (sys.platform != 'darwin')}
