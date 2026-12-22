"""带墙钟截止时间的并发执行（审计 P1-5）：后台线程设为 daemon，卡住的网络请求不会拖住扫描、也不会拖住进程退出。

concurrent.futures.ThreadPoolExecutor 的线程在解释器退出时会被 join：一个卡住的大模型调用（requests 的 timeout
只是"每次读"的超时，不是总时长）能让 watch --once 迟迟不结束。这里自建 daemon 线程池：到截止时间就不再等，
没开始的任务不再开始，进行中的任务在后台自生自灭（结果丢弃）。
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field


@dataclass
class BoundedResult:
    results: list = field(default_factory=list)  # [(item, value, exception)]，按完成顺序
    pending: list = field(default_factory=list)  # 截止时还没开始的任务
    abandoned: list = field(default_factory=list)  # 截止时还在进行、被放弃的任务（结果不再等）
    seconds: float = 0.0

    @property
    def timed_out(self) -> bool:
        return bool(self.pending or self.abandoned)


def run_bounded(fn, items, workers: int = 4, deadline: float | None = None, on_result=None,
                name: str = "ligue-poly") -> BoundedResult:
    """在 workers 个 daemon 线程上执行 fn(item)。deadline = time.monotonic() 时刻（None = 不限时）。

    on_result(item, value, exc)：每完成一个就在调用线程里回调（例如读完一篇存一篇）。fn 抛出的异常不会传出，
    记在结果里。截止后立即返回：pending = 没开始的，abandoned = 进行中被放弃的。"""
    items = list(items)
    out = BoundedResult()
    if not items:
        return out
    t0 = time.monotonic()
    todo: queue.Queue = queue.Queue()
    for i, it in enumerate(items):
        todo.put((i, it))
    done_q: queue.Queue = queue.Queue()
    stop = threading.Event()
    started: set = set()

    def worker():
        while not stop.is_set():
            try:
                i, it = todo.get_nowait()
            except queue.Empty:
                return
            started.add(i)
            try:
                v, e = fn(it), None
            except BaseException as ex:  # noqa: BLE001 — 交给调用方处理
                v, e = None, ex
            done_q.put((i, v, e))

    for k in range(max(1, min(int(workers), len(items)))):
        threading.Thread(target=worker, name=f"{name}-{k}", daemon=True).start()
    finished: set = set()
    while len(finished) < len(items):
        wait = None if deadline is None else deadline - time.monotonic()
        if wait is not None and wait <= 0:
            break
        try:
            i, v, e = done_q.get(timeout=wait)
        except queue.Empty:
            break
        finished.add(i)
        out.results.append((items[i], v, e))
        if on_result is not None:
            on_result(items[i], v, e)
    stop.set()
    for i, it in enumerate(items):
        if i not in finished:
            (out.abandoned if i in started else out.pending).append(it)
    out.seconds = round(time.monotonic() - t0, 2)
    return out
