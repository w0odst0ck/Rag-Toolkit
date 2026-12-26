"""模型路径解析 — scripts 共享 helper。

统一处理：
- 环境变量为空串时回退默认（`RAGBRICKS_MODEL_BGE_M3=` 这种 CI/docker-compose 常见写法）
- 尊重 HF_HOME（relocated 缓存目录）
- 目录 / 关键文件缺失时给出清晰错误，避免底层 HF 报出令人困惑的 repo-id 错误

环境变量：
    RAGBRICKS_MODEL_BGE_M3         bge-m3 模型目录
    RAGBRICKS_MODEL_BGE_RERANKER   bge-reranker-v2-m3 模型目录
    HF_HOME                        默认 ~/.cache/huggingface
"""

from __future__ import annotations

import os

# 模型名 → 覆盖环境变量名（与 MODEL_PATHS 的 key 对应，供报错信息指引用）
MODEL_ENV_NAMES: dict[str, str] = {
    "bge-m3": "RAGBRICKS_MODEL_BGE_M3",
    "bge-reranker-v2-m3": "RAGBRICKS_MODEL_BGE_RERANKER",
}


def _hf_cache() -> str:
    raw = os.environ.get("HF_HOME") or "~/.cache/huggingface"
    return os.path.expandvars(os.path.expanduser(raw))


def _override(name: str) -> str:
    """读取覆盖环境变量（空串视为未设；展开 ~ 与 $VAR）。"""
    value = os.environ.get(name) or ""
    return os.path.expandvars(os.path.expanduser(value)) if value else ""


def bge_m3_dir() -> str:
    return _override("RAGBRICKS_MODEL_BGE_M3") or os.path.join(_hf_cache(), "bge-m3")


def bge_reranker_dir() -> str:
    return _override("RAGBRICKS_MODEL_BGE_RERANKER") or os.path.join(
        _hf_cache(), "bge-reranker-v2-m3"
    )


# 每种模型加载必需的文件（防止空目录/半下载蒙混过关）
# 每一项：必需文件；或 Tuple[str, ...] 表示「这些名字至少存在一个」（权重格式二选一）
REQUIRED_FILES: dict[str, tuple[str | tuple[str, ...], ...]] = {
    "bge-m3": ("config.json", "tokenizer_config.json", ("pytorch_model.bin", "model.safetensors")),
    "bge-reranker-v2-m3": ("config.json", "tokenizer_config.json", ("pytorch_model.bin", "model.safetensors")),
}


def require_dir(
    path: str,
    env_name: str,
    required_files: tuple[str | tuple[str, ...], ...] | None = None,
    model_name: str | None = None,
) -> str:
    """目录 + 关键文件校验；缺失时抛带指引的 FileNotFoundError。

    Args:
        path: 模型目录
        env_name: 用于覆盖路径的环境变量名（写进报错指引）
        required_files: 必须存在的文件（默认 config.json + tokenizer_config.json）
    """
    if not os.path.isdir(path):
        raise FileNotFoundError(
            f"local model directory not found: {path} — "
            f"请先下载模型到该目录，或用环境变量 {env_name} 指定路径"
        )
    if required_files is not None:
        files = required_files
    elif model_name and model_name in REQUIRED_FILES:
        files = REQUIRED_FILES[model_name]
    else:
        files = ("config.json", "tokenizer_config.json")
    missing = []
    for f in files:
        if isinstance(f, tuple):
            if not any(os.path.isfile(os.path.join(path, x)) for x in f):
                missing.append("|".join(f))
        elif not os.path.isfile(os.path.join(path, f)):
            missing.append(f)
    if missing:
        raise FileNotFoundError(
            f"model directory incomplete: {path}（缺 {', '.join(missing)}）— "
            f"下载未完成或目录选错，请重新下载或用环境变量 {env_name} 指定正确路径"
        )
    return path
