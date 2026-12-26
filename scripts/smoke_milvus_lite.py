"""冒烟：bge-m3 embed → Milvus Lite 写入 → 检索 闭环

关键验证点：
1. ragbricks 的 MilvusManager 直接注入 Milvus Lite client
2. bge-m3 多语言 embedding（中/英/日）
3. 默认 schema（含 BM25 函数）+ dense 检索命中

前置：bge-m3 模型已下载到本地（见 scripts/download_bge_m3.py）
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── 1. bge-m3 embedding ──
from FlagEmbedding import BGEM3FlagModel
from pymilvus import MilvusClient

from ragbricks.storage.milvus_manager import MilvusManager
from scripts._model_paths import MODEL_ENV_NAMES, bge_m3_dir, require_dir

MODEL_DIR = require_dir(bge_m3_dir(), MODEL_ENV_NAMES["bge-m3"], model_name="bge-m3")
print(f"加载 bge-m3 ({MODEL_DIR}) ...")
model = BGEM3FlagModel(MODEL_DIR, use_fp16=False)

docs = [
    {"id": 1, "text": "Milvus is an open-source vector database built for similarity search."},
    {"id": 2, "text": "订单发货后一般 3-5 天送达。"},
    {"id": 3, "text": "ベクトル検索は類似した文書を見つけるために使われます。"},
    {"id": 4, "text": "Hybrid search combines dense vectors with sparse BM25 retrieval."},
]
texts = [d["text"] for d in docs]
emb = model.encode(texts)["dense_vecs"]

# ── 2. Milvus Lite + ragbricks MilvusManager（注入 client）──
db_path = os.path.join(tempfile.mkdtemp(), "smoke.db")
lite = MilvusClient(uri=db_path)
mgr = MilvusManager(client=lite)
print("MilvusManager 初始化 OK | 集合:", mgr.list_collections())

collection = "smoke_demo"
if mgr.has_collection(collection):
    mgr.drop_collection(collection)
ok = mgr.create_collection(collection_name=collection, dimension=emb.shape[1], auto_id=False)
print(f"集合创建 {'OK' if ok else 'FAIL'} | dim={emb.shape[1]}")

rows = [
    {"id": d["id"], "vector": emb[i].tolist(), "text": d["text"], "sparse_text": d["text"]}
    for i, d in enumerate(docs)
]
ids = mgr.insert(collection, rows)
print("插入 OK | ids:", ids)

# ── 3. 检索验证（dense + hybrid 双通道）──
queries = {
    "vector db (en)": "a database for vector similarity search",
    "发货 (zh)": "几天能送到？",
    "検索 (ja)": "類似文書の検索",
}
for label, q in queries.items():
    qv = model.encode([q])["dense_vecs"][0].tolist()
    hits = mgr.search(collection, vectors=[qv], limit=1, output_fields=["text"])
    top = hits[0][0] if hits and hits[0] else None
    if top:
        ent = top.get("entity", {})
        print(f"\n[{label}] 命中 id={top.get('id')} dist={top.get('distance'):.4f}")
        print(f"  -> {str(ent.get('text'))[:70]}")
    else:
        print(f"\n[{label}] ❌ 无命中")

    # hybrid（dense + BM25）
    try:
        hh = mgr.hybrid_search(collection, vec_data=[qv], text_data=[q], limit=1, output_fields=["text"])
        if hh and hh[0]:
            print(f"  hybrid 命中 id={hh[0][0].get('id')} score={hh[0][0].get('distance'):.4f}")
    except Exception as e:  # noqa: BLE001 — 探针脚本：打印错误继续
        print(f"  hybrid ❌: {type(e).__name__}: {str(e)[:100]}")

mgr.drop_collection(collection)
print("\n冒烟测试结束 ✅")
