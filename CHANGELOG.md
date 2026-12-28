# Changelog

本文件记录 ragbricks 的所有重要变更。格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [Semantic Versioning](https://semver.org/spec/v2.0.0.html)。

## [Unreleased]

## [0.1.0] - 2026-12-28

首次发布到 PyPI。

### Added
- `MilvusManager`：Milvus 集合生命周期 + 混合检索（dense + BM25）
- `MysqlManager`：MySQL 存储后端（可选 extra `mysql`）
- RAG pipeline 组件：`BaseRAGPipeline`、`XReranker`、`TwoStageReranker`、
  `MultiQueryGenerator`、`BM25Compressor`、`ContextExpander`
- `Config` 集中配置；`core.utils` 工具函数；`core.prompts` 提示词模板
- `scripts/model_server.py`：自建 bge-m3 / bge-reranker model server
- `scripts/download_bge_m3.py`：模型下载（原子替换 + 完整性校验）
- 可选依赖 extras：`mysql`、`bm25`、`all`
- PEP 561 类型标记（`py.typed`）+ 惰性公共 API 导出

### Changed
- 包名由 `rag-toolkit` 更名为 `ragbricks`（PyPI 名 ragbricks，导入名 ragbricks）
- 采用 src layout（`src/ragbricks/`）

### Fixed
- `TwoStageReranker` 的 `article_score` 位置错位配对 bug
- `run_with_timeout` 清理路径无界等待（terminate → kill 有界升级）
- `milvus_manager` 改用公开 API `prepare_index_params()`（解除 2.5.7+ 私有 API 锁死）

[Unreleased]: https://github.com/w0odst0ck/Rag-Toolkit/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/w0odst0ck/Rag-Toolkit/releases/tag/v0.1.0
