# ragbricks

可复用的 Python RAG 构建组件库：Milvus 混合检索、重排、Query 扩展、上下文压缩与通用 RAG Pipeline。

## 安装

```bash
# 核心能力（Milvus 存储 + 重排 + Pipeline）
pip install ragbricks

# 按需安装可选依赖
pip install "ragbricks[mysql]"    # MysqlManager（pymysql）
pip install "ragbricks[bm25]"     # BM25Compressor（jieba + rank-bm25）
pip install "ragbricks[all]"      # 全部可选依赖
```

要求 Python 3.12。

> 注：核心依赖中 `pymilvus` 锁定 2.5.6（2.5.7+ 破坏了 `IndexParams` 构造 API）。

> **迁移说明**：旧包名 `rag-toolkit` 已更名为 `ragbricks`，导入名统一为 `ragbricks`。
> 不再发布旧名兼容包，请将代码中的旧导入路径替换为 `ragbricks`。
> 仓库中的 `requirements.txt` 仅保留作历史参考，最新依赖以 `pyproject.toml` 为准。

## 快速开始

### MilvusManager：集合管理与混合检索

```python
import os

from ragbricks import MilvusManager

# 默认读取 Config：MILVUS_URI=http://localhost:19530
mgr = MilvusManager()

collection = "my_knowledge_base"
mgr.create_collection(collection_name=collection, dimension=1024, auto_id=False)

rows = [
    {
        "id": 1,
        "vector": [0.1] * 1024,
        "text": "商业银行资本充足率要求",
        "sparse_text": "商业银行资本充足率要求",
    },
]
mgr.insert(collection, rows)

hits = mgr.search(collection, vectors=[[0.1] * 1024], limit=5, output_fields=["text"])
print(hits)
```

### Reranker：相关性重排

```python
from ragbricks import XReranker, knowsrerank

reranker = XReranker(
    base_url="http://localhost:9997",   # 自建 model server 的 /v1/rerank
    model_name="bge-reranker-v2-m3",
)

knowledges = [
    {"title": "资本充足率管理办法", "paragraph_id": "p1", "content": "商业银行资本充足率不得低于 8%。"},
    {"title": "流动性风险指引", "paragraph_id": "p2", "content": "商业银行应保持充足的流动性。"},
]
corpus = [f"{k['title']}。{k['content']}" for k in knowledges]

reranked, paragraph_ids = knowsrerank(
    query="商业银行资本充足率要求是什么？",
    knowledges=knowledges,
    corpus=corpus,
    threshold=0.5,
    reranker=reranker,
)
print(reranked, paragraph_ids)
```

### BaseRAGPipeline：召回 → 重排 → 分组 → 生成

```python
from ragbricks import BaseRAGPipeline, Config


class MyRAGPipeline(BaseRAGPipeline):
    def fetch_document_metadata(self, doc_ids):
        # 从数据库或 API 获取文档标题等元数据：{doc_id: {"title": ...}}
        return {}

    def fetch_paragraph_content(self, doc_ids):
        # 获取段落级内容：{doc_id: [{"paragraph_id": ..., "group_id": ..., "content": ...}]}
        return {}


cfg = Config()
cfg.MILVUS_URI = "http://localhost:19530"
cfg.LLM_URL = "http://localhost:8000/v1"
cfg.LLM_MODEL = "qwen2.5-14b-instruct"
cfg.LLM_API_KEY = os.environ["LLM_API_KEY"]   # 从环境变量读取，勿写死在代码里

pipeline = MyRAGPipeline(config=cfg)
result = pipeline.rag(query="什么是商业银行的资本充足率要求？", collection_name="my_knowledge_base")
print(result["answer"])
```

## 核心组件

| 组件 | 公共 API | 说明 | 依赖 |
|------|----------|------|------|
| 配置 | `Config` | 集中配置 Milvus / Embedding / Reranker / LLM / MySQL 连接参数 | 核心 |
| 工具函数 | `run_with_timeout`、`TimeoutError`、`text_to_md5`、`generate_table_name`、`remove_html`、`cut_sentences` | 超时控制、文本处理、ID 生成 | 核心 |
| Milvus 存储 | `MilvusManager` | 集合 CRUD、dense + BM25 混合检索 | 核心（pymilvus） |
| MySQL 存储 | `MysqlManager` | MySQL 连接、查询与批量写入 | `ragbricks[mysql]` |
| 上下文压缩 | `BM25Compressor`、`ContextExpander` | BM25 句子压缩、段落组扩展 | `ragbricks[bm25]` |
| Query 扩展 | `MultiQueryGenerator`、`template_expand` | LLM 多 Query 生成与模板兜底 | 核心 |
| 重排 | `XReranker`、`knowsrerank`、`TwoStageReranker` | 单阶段动态阈值重排、文章级→段落级级联重排 | 核心 |
| RAG Pipeline | `BaseRAGPipeline` | 标题召回、多路召回、重排分组、LLM 生成的通用基类 | 核心 |

公共 API 采用惰性加载：`import ragbricks` 不会立即导入较重或可选的依赖，访问具体组件时才加载对应子模块。

## 架构概览

```
用户 query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  Step 1: 标题全文检索 + Query 改写                    │
│    ├─→ 向量搜索标题 → 缩小候选范围 (titleIds)         │
│    ├─→ LLM 生成多轮查询 → 扩展召回                    │
│    └─→ 构建前向/反向过滤条件                          │
├─────────────────────────────────────────────────────┤
│  Step 2: 多路召回                                    │
│    ├─→ 正向召回（topk 标题内，threshold 0.4）         │
│    ├─→ 反向召回（topk 标题外，threshold 0.6）         │
│    └─→ 多 query 并行                                 │
├─────────────────────────────────────────────────────┤
│  Step 3: 重排 + 分组                                 │
│    ├─→ Reranker 打分 + 动态阈值过滤                   │
│    ├─→ 按 doc_id 分组 → 文章级评分                    │
│    └─→ 取 top_n 文章 × top_k 段落                    │
├─────────────────────────────────────────────────────┤
│  Step 4: LLM 生成                                    │
│    └─→ 组装 prompt → 调用 LLM → 返回答案 + 来源      │
└─────────────────────────────────────────────────────┘
```

## 项目结构与部署

```
src/ragbricks/              # 源码（src layout）
├── core/                   # 基础设施：config / utils / prompts
├── pipelines/              # RAG 流水线组件：base_rag / reranker / query_expander / context_expander
└── storage/                # 存储层：milvus_manager / mysql_manager
tests/                      # 单元测试
examples/                   # MySQL → Milvus 数据迁移示例
scripts/                    # model server / 模型下载 / 冒烟脚本
deploy/                     # Milvus Standalone docker-compose
```

部署本地 Milvus：

```bash
docker compose -f deploy/docker-compose.yml up -d
```

## 开发

```bash
uv sync --all-extras   # dev 组 + 全部可选依赖；自建 model server 再加 --group model-server
pytest
ruff check .
uv build
```

## 更新日志

见 [CHANGELOG.md](CHANGELOG.md)。
