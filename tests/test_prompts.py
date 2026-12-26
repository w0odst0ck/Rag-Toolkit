"""prompts 模板渲染测试 — 防止占位符改名后静默 KeyError。"""

from ragbricks.core import prompts


def test_multi_query_en_renders():
    out = prompts.MULTI_QUERY_PROMPT_EN.format(question="how to install")
    assert "how to install" in out


def test_qa_prompt_renders():
    out = prompts.STRUCTURED_QA_PROMPT.format(query="q", context="c")
    assert "q" in out and "c" in out


def test_relevance_prompt_renders():
    out = prompts.RELEVANCE_PROMPT.format(node_source="s", node_text="t", query="q")
    assert "s" in out and "q" in out


def test_multi_query_generate_renders():
    out = prompts.MULTI_QUERY_GENERATE.format(query="q")
    assert "q" in out


def test_query_rewrite_prompt_renders():
    out = prompts.QUERY_REWRITE_PROMPT.format(question="q")
    assert "q" in out
