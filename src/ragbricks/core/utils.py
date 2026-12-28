"""
ragbricks / core / utils.py

Standalone utility functions: text processing, timeout control, ID generation.
"""

from __future__ import annotations

import hashlib
import multiprocessing
import queue
import random
import re
import string
from typing import Any, Callable


class TimeoutError(Exception):
    """Raised when a function exceeds its allowed execution time."""
    pass


def _kill_bounded(proc: multiprocessing.Process, grace: float) -> None:
    """有界清理：terminate → join(timeout) → kill → join(timeout)。

    子进程若忽略 SIGTERM 或卡在不可中断 I/O，join 不能无界等待。
    """
    try:
        grace = min(max(1.0, float(grace)), 5.0)
        proc.terminate()
        proc.join(timeout=grace)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=grace)
    except Exception:  # noqa: BLE001 — 清理失败不得掩盖业务异常
        pass


def run_with_timeout(
    func: Callable[..., Any],
    timeout_seconds: int = 10,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Execute *func(*args, **kwargs)* in a subprocess with a timeout.

    Uses ``multiprocessing.Process`` + ``Queue`` so it can kill runaway code.

    Raises:
        TimeoutError: if the function does not finish within *timeout_seconds*.
        Any exception raised by *func* is re-raised in the caller.

    Note:
        Requires the ``fork`` start method (Linux). On platforms without it the
        nested target closure cannot be pickled and this raises RuntimeError;
        use ``concurrent.futures`` + ``Future.result(timeout=...)`` there.
    """
    if "fork" not in multiprocessing.get_all_start_methods():  # pragma: no cover - 平台相关
        raise RuntimeError(
            "run_with_timeout requires the 'fork' start method, unavailable on this platform "
            f"(available: {multiprocessing.get_all_start_methods()})"
        )
    ctx = multiprocessing.get_context("fork")
    result_queue = ctx.Queue(maxsize=1)

    def target(q: multiprocessing.Queue) -> None:
        try:
            r = func(*args, **kwargs)
            q.put(r, timeout=timeout_seconds)
        except Exception as e:
            q.put(e, timeout=timeout_seconds)

    p = ctx.Process(target=target, args=(result_queue,))
    p.daemon = True
    p.start()

    try:
        result = result_queue.get(timeout=timeout_seconds)
        p.join(timeout=0)
    except (queue.Empty, multiprocessing.TimeoutError):
        # 先采样退出状态：terminate/kill 会把 exitcode 覆盖成 -SIGTERM/-SIGKILL
        p.join(timeout=0)
        early_exit, exitcode = (not p.is_alive()), p.exitcode
        if not early_exit:
            _kill_bounded(p, timeout_seconds)
        if early_exit:
            raise RuntimeError(
                f"Function terminated prematurely with exit code {exitcode} "
                "(no result returned; unpicklable return value or SystemExit?)"
            ) from None
        raise TimeoutError(
            f"Function execution timed out after {timeout_seconds} seconds."
        ) from None
    finally:
        if p.is_alive():
            _kill_bounded(p, timeout_seconds)

    if isinstance(result, Exception):
        raise result
    return result


def text_to_md5(text: str) -> str:
    """Return the MD5 hex digest of *text*."""
    return hashlib.md5(text.encode()).hexdigest()


def generate_table_name(length: int = 5) -> str:
    """Generate a random ASCII-letter table/collection name."""
    return "".join(random.choice(string.ascii_letters) for _ in range(length))


def remove_html(text: str) -> str:
    """Strip all HTML tags from *text*."""
    return re.sub(r"<[^>]+>", "", text)


def cut_sentences(text: str) -> list[str]:
    """Split Chinese text into sentences on punctuation boundaries.

    Handles ``。！？?…＂＂`` and keeps quotation marks attached.
    """
    text = re.sub(r"([。！？\?])([^”’])", r"\1\n\2", text)
    text = re.sub(r"(\…{2})([^”’])", r"\1\n\2", text)
    text = re.sub(r"([。！？\?][”’])([^。！？\?])", r"\1\n\2", text)
    return [s.strip() for s in text.split("\n") if s.strip()]
