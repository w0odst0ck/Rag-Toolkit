"""ragbricks: 可复用的 RAG 构建组件库。

顶层导出核心公共 API。子模块通过 ``__getattr__`` 按需惰性加载：
``import ragbricks`` 本身不会导入 pymilvus / pymysql / jieba 等较重或可选依赖，
只有访问对应属性时才会加载其所在子模块。

注意：``from ragbricks import *`` 会一次性解析 ``__all__`` 全部名字，其中 MysqlManager
需要可选依赖（``pip install "ragbricks[mysql]"``）；bm25 / lite 依赖为函数级惰性导入，
推荐按需访问单个属性。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

try:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _pkg_version

    __version__ = _pkg_version(__name__)
except PackageNotFoundError:  # 源码检出未安装
    __version__ = "0.0.0.dev0"

# 公共属性 → (子模块路径, 子模块内原名)，惰性加载单一来源。
# 分组注释保持与 README 组件表一致。
_EXPORTS: dict[str, tuple[str, str]] = {
    # core
    "Config": (".core.config", "Config"),
    # NOTE: run_with_timeout 仅支持 fork start method（Linux）；spawn 平台会抛 RuntimeError
    "run_with_timeout": (".core.utils", "run_with_timeout"),
    "text_to_md5": (".core.utils", "text_to_md5"),
    "generate_table_name": (".core.utils", "generate_table_name"),
    "remove_html": (".core.utils", "remove_html"),
    "cut_sentences": (".core.utils", "cut_sentences"),
    # core.utils.TimeoutError 有意不进 __all__：避免 from ragbricks import *
    # 遮蔽 builtins.TimeoutError（会让 except TimeoutError 抓不到系统超时）。
    # 仍可显式访问 ragbricks.TimeoutError。
    # pipelines
    "BaseRAGPipeline": (".pipelines.base_rag", "BaseRAGPipeline"),
    "BM25Compressor": (".pipelines.context_expander", "BM25Compressor"),
    "ContextExpander": (".pipelines.context_expander", "ContextExpander"),
    "MultiQueryGenerator": (".pipelines.query_expander", "MultiQueryGenerator"),
    "template_expand": (".pipelines.query_expander", "template_expand"),
    "XReranker": (".pipelines.reranker", "XReranker"),
    "knowsrerank": (".pipelines.reranker", "knowsrerank"),
    "TwoStageReranker": (".pipelines.reranker", "TwoStageReranker"),
    # storage
    "MilvusManager": (".storage.milvus_manager", "MilvusManager"),
    "MysqlManager": (".storage.mysql_manager", "MysqlManager"),
}

__all__ = list(_EXPORTS)

if TYPE_CHECKING:  # 仅供静态检查/IDE 补全；运行时仍走 __getattr__ 惰性加载
    from .core.config import Config as Config
    from .core.utils import TimeoutError as TimeoutError
    from .core.utils import cut_sentences as cut_sentences
    from .core.utils import generate_table_name as generate_table_name
    from .core.utils import remove_html as remove_html
    from .core.utils import run_with_timeout as run_with_timeout
    from .core.utils import text_to_md5 as text_to_md5
    from .pipelines.base_rag import BaseRAGPipeline as BaseRAGPipeline
    from .pipelines.context_expander import BM25Compressor as BM25Compressor
    from .pipelines.context_expander import ContextExpander as ContextExpander
    from .pipelines.query_expander import MultiQueryGenerator as MultiQueryGenerator
    from .pipelines.query_expander import template_expand as template_expand
    from .pipelines.reranker import TwoStageReranker as TwoStageReranker
    from .pipelines.reranker import XReranker as XReranker
    from .pipelines.reranker import knowsrerank as knowsrerank
    from .storage.milvus_manager import MilvusManager as MilvusManager
    from .storage.mysql_manager import MysqlManager as MysqlManager

# 非 __all__ 但可显式访问的兼容名
_EXTRA_EXPORTS: dict[str, tuple[str, str]] = {
    "TimeoutError": (".core.utils", "TimeoutError"),
}


def __getattr__(name: str) -> Any:
    """按需加载公共 API；子模块首次访问后缓存到模块全局命名空间。"""
    entry = _EXPORTS.get(name) or _EXTRA_EXPORTS.get(name)
    if entry is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr = entry
    import importlib

    try:
        module = importlib.import_module(module_name, __name__)
    except ImportError as exc:
        # 区分「可选依赖缺失」与「模块内部 import 损坏」：
        # 前者 exc.name 是可选包（jieba/rank_bm25/pymysql）；
        # 后者是相对/内部模块，不能改写成“请装 extras”。
        missing = getattr(exc, "name", None) or ""
        root = missing.split(".")[0]
        # 只有 storage/mysql_manager 在模块级 import 可选依赖；jieba / rank_bm25 是
        # context_expander 内的函数级惰性导入，不会走到这里。
        extras = {"pymysql": "mysql"}
        if root in extras:
            raise ImportError(
                f"ragbricks.{name} 需要可选依赖 {missing}；请安装：pip install \"ragbricks[{extras[root]}]\""
            ) from exc
        raise
    value = getattr(module, attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_EXTRA_EXPORTS))
