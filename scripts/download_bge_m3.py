"""下载 BAAI/bge-m3 模型到本地目录（默认 ~/.cache/huggingface/bge-m3）。

用法:
    python scripts/download_bge_m3.py
    RAGBRICKS_MODEL_BGE_M3=/path/to/bge-m3 python scripts/download_bge_m3.py

下载后 model_server.py / smoke_milvus_lite.py 默认读取同一目录。
下载先落到同级临时目录，**校验通过后**才原子换入；失败不留半成品、不清旧目录。
"""

import os
import shutil
import sys

# 以仓库根目录（而非 CWD）为准，支持 `python /any/path/scripts/download_bge_m3.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download

from scripts._model_paths import MODEL_ENV_NAMES, bge_m3_dir, require_dir

MODEL_DIR = os.path.normpath(bge_m3_dir())
# 路径安全校验：后面要 rmtree/replace，必须确认「绝对路径 + 非空 basename + 非根/家目录」
if not os.path.isabs(MODEL_DIR):
    raise SystemExit(f"{MODEL_ENV_NAMES['bge-m3']} 必须是绝对路径（当前值 {MODEL_DIR!r}）")
_HOME = os.path.expanduser("~")
_PARENT = os.path.dirname(MODEL_DIR)
_BASENAME = os.path.basename(MODEL_DIR)
if (
    not _PARENT
    or _PARENT in {os.sep, _HOME}
    or os.path.realpath(MODEL_DIR) in {os.sep, os.path.realpath(_HOME)}
    or not _BASENAME
    or _BASENAME in {".", ".."}
):
    raise SystemExit(
        f"{MODEL_ENV_NAMES['bge-m3']} 不是可用的模型目录: {MODEL_DIR!r} "
        f"（拒绝根目录/家目录级路径，避免误删无关目录）"
    )
TMP_DIR = os.path.join(_PARENT, f".{_BASENAME}.download")
BACKUP_DIR = os.path.join(_PARENT, f".{_BASENAME}.old")

# 只拉 bgem3 实际加载的文件（根级精确名单：fnmatch 的 * 跨目录，宽通配会拉 openvino/onnx 大件）
# 权重格式二选一：先试 safetensors，没有才补 pytorch_model.bin（避免两种各 2.3GB 都下载）
BASE_PATTERNS = [
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "*.txt",
    # sparse/colbert 分支（FlagEmbedding 加载；return_sparse 需要）
    "colbert_linear.pt",
    "sparse_linear.pt",
]

# 自愈：上次换入中断留下 BACKUP_DIR 而 MODEL_DIR 不在 → 先还原
if not os.path.isdir(MODEL_DIR) and os.path.isdir(BACKUP_DIR):
    os.replace(BACKUP_DIR, MODEL_DIR)

if os.path.isdir(TMP_DIR):
    shutil.rmtree(TMP_DIR)

print(f"Downloading BAAI/bge-m3 → {MODEL_DIR} ...")
try:
    snapshot_download(
        repo_id="BAAI/bge-m3", local_dir=TMP_DIR, allow_patterns=[*BASE_PATTERNS, "model.safetensors"]
    )
    if not os.path.isfile(os.path.join(TMP_DIR, "model.safetensors")):
        snapshot_download(
            repo_id="BAAI/bge-m3",
            local_dir=TMP_DIR,
            allow_patterns=[*BASE_PATTERNS, "pytorch_model.bin"],
        )
except Exception:
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    raise

# 先校验下载结果（结构契约同 model_server/smoke），再换入 MODEL_DIR
require_dir(TMP_DIR, MODEL_ENV_NAMES["bge-m3"], model_name="bge-m3")

# 原子换入：旧目录改名备份 → 新目录就位 → 校验 → 删备份
try:
    if os.path.isdir(MODEL_DIR):
        # 旧目录必须是完整模型目录（同 _model_paths 契约），否则误指到共享目录会删错东西
        try:
            require_dir(MODEL_DIR, MODEL_ENV_NAMES["bge-m3"], model_name="bge-m3")
        except FileNotFoundError as exc:
            raise SystemExit(f"{MODEL_DIR} 不是完整模型目录，拒绝替换/删除：{exc}") from None
        if os.path.isdir(BACKUP_DIR):
            shutil.rmtree(BACKUP_DIR, ignore_errors=True)
        os.replace(MODEL_DIR, BACKUP_DIR)
    os.replace(TMP_DIR, MODEL_DIR)
except Exception:
    if os.path.isdir(BACKUP_DIR) and not os.path.isdir(MODEL_DIR):
        os.replace(BACKUP_DIR, MODEL_DIR)
    raise
print("Download finished.")

# 推理验证（需 FlagEmbedding；未装则保留备份并提示）
try:
    from FlagEmbedding import BGEM3FlagModel
except ImportError:
    print(
        "FlagEmbedding not installed; cannot verify the new model. "
        f"保留旧模型备份于 {BACKUP_DIR}，请手动验证后再删。"
    )
    sys.exit(0)

try:
    model = BGEM3FlagModel(MODEL_DIR, use_fp16=False)
    out = model.encode(["hello world", "示例文本"])
    print("Embed dim:", out["dense_vecs"].shape)
except Exception:
    # 验证失败可能是依赖/版本问题而非模型损坏 —— 保留现场，不直接删 2.3GB
    failed_dir = os.path.join(_PARENT, f".{_BASENAME}.failed")
    if os.path.isdir(failed_dir):
        shutil.rmtree(failed_dir, ignore_errors=True)
    os.replace(MODEL_DIR, failed_dir)
    if os.path.isdir(BACKUP_DIR):
        os.replace(BACKUP_DIR, MODEL_DIR)
        print(f"验证失败：已回滚旧模型；新下载保留在 {failed_dir}")
    else:
        print(f"验证失败：新下载保留在 {failed_dir}，{MODEL_DIR} 需重新下载")
    raise

# 校验通过后才清理备份
if os.path.isdir(BACKUP_DIR):
    shutil.rmtree(BACKUP_DIR, ignore_errors=True)
print("DONE")
