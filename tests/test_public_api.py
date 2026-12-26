"""公共 API 契约测试 — 惰性导出 + 可选依赖提示。"""

import importlib
import sys

import pytest


def test_import_package_light():
    """`import ragbricks` 不应拉进重依赖（惰性导出契约）。"""
    import ragbricks

    assert "ragbricks" in sys.modules
    assert ragbricks.__version__
    assert "MilvusManager" in ragbricks.__all__


def test_lazy_attr_access_works():
    import ragbricks

    cfg = ragbricks.Config
    assert cfg().MILVUS_URI.startswith("http")


def test_unknown_attr_raises():
    import ragbricks

    with pytest.raises(AttributeError):
        _ = ragbricks._no_such_name


def test_missing_optional_dep_message(monkeypatch):
    """可选依赖缺失（pymysql）时给出可操作的安装提示。"""
    import ragbricks

    real = importlib.import_module

    def fake_import(name, *a, **kw):
        if name.endswith("storage.mysql_manager"):
            err = ImportError("No module named 'pymysql'")
            err.name = "pymysql"
            raise err
        return real(name, *a, **kw)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    ragbricks.__dict__.pop("MysqlManager", None)  # 清掉可能的缓存，触发 __getattr__ 路径
    with pytest.raises(ImportError) as ei:
        _ = ragbricks.MysqlManager
    assert "pymysql" in str(ei.value) and "mysql" in str(ei.value)
