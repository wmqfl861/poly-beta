"""概率评估指标与按盘口类别的保序回归校准。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def log_loss(p: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(((np.asarray(p, float) - np.asarray(y, float)) ** 2).mean())


def multiclass_log_loss(P: np.ndarray, y_idx: np.ndarray, eps: float = 1e-12) -> float:
    P = np.clip(np.asarray(P, float), eps, 1)
    return float(-np.log(P[np.arange(len(y_idx)), y_idx]).mean())


def rps(P: np.ndarray, y_idx: np.ndarray) -> float:
    """有序结果（主胜/平/客胜）的 Ranked Probability Score，越小越好。"""
    P = np.asarray(P, float)
    k = P.shape[1]
    Y = np.zeros_like(P)
    Y[np.arange(len(y_idx)), y_idx] = 1
    cp, cy = np.cumsum(P, axis=1), np.cumsum(Y, axis=1)
    return float((((cp - cy) ** 2)[:, : k - 1].sum(axis=1) / (k - 1)).mean())


def reliability_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict]:
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum() == 0:
            continue
        rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "mean_p": float(p[m].mean()), "freq": float(y[m].mean())})
    return rows


def _pava(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """加权保序回归（Pool Adjacent Violators），输入已按 x 排序。"""
    vals, wts, sizes = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi); wts.append(wi); sizes.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, s2 = vals.pop(), wts.pop(), sizes.pop()
            v1, w1, s1 = vals.pop(), wts.pop(), sizes.pop()
            wt = w1 + w2
            vals.append((v1 * w1 + v2 * w2) / wt); wts.append(wt); sizes.append(s1 + s2)
    out = []
    for v, s in zip(vals, sizes):
        out.extend([v] * s)
    return np.array(out)


@dataclass
class IsotonicCalibrator:
    """每类盘口一条单调映射；样本不足时不做校准（恒等）。"""
    min_samples: int = 500
    maps: dict[str, dict[str, list[float]]] = field(default_factory=dict)

    def fit(self, family: str, p: np.ndarray, y: np.ndarray) -> None:
        p, y = np.asarray(p, float), np.asarray(y, float)
        if len(p) < self.min_samples:
            return
        order = np.argsort(p)
        xs, ys = p[order], y[order]
        fitted = _pava(ys, np.ones_like(ys))
        # 压缩成阶梯点，端点外插保持在 [0.001, 0.999]
        knots_x, knots_y = [], []
        for x, f in zip(xs, fitted):
            if knots_y and abs(f - knots_y[-1]) < 1e-12:
                knots_x[-1] = x
                continue
            knots_x.append(float(x)); knots_y.append(float(np.clip(f, 0.001, 0.999)))
        self.maps[family] = {"x": knots_x, "y": knots_y}

    def transform(self, family: str, p: float) -> float:
        m = self.maps.get(family)
        if not m:
            return float(p)
        return float(np.interp(p, m["x"], m["y"]))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"min_samples": self.min_samples, "maps": self.maps}, fh)

    @classmethod
    def load(cls, path: str | Path) -> "IsotonicCalibrator":
        p = Path(path)
        if not p.exists():
            return cls()
        with open(p, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return cls(min_samples=d.get("min_samples", 500), maps=d.get("maps", {}))
