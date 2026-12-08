"""D 层 — 可训练域判别器（real vs syn）+ 批级分布距离。

训练：真实训练帧特征（label 1） vs 合成池特征（label 0），梯度提升树，K 折交叉拟合 →
每个合成样本拿到**袋外** p(real|x)，不会对自己过拟合。
用途：
  * 逐样本「真实度」realism = p/(1-p) × (n_syn/n_real)  ← 密度比 p_real(x)/p_syn(x) 的估计
  * 按 realism 重要性重采样 → 合成子集分布向真实靠拢（D 对齐）
  * 判别器 AUC 本身 = 合成-真实可分性；闭环每轮重训，AUC↓ = 生成端在「学习」
  * 特征重要性 / 分档缺口 → 告诉生成端下一轮该补哪一维哪一档
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .features import D_DIMS, FEATURE_NAMES, to_matrix


def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import ks_2samp
    return float(ks_2samp(a, b).statistic)


def mmd_rbf(X: np.ndarray, Y: np.ndarray, max_n: int = 800, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    if len(X) > max_n: X = X[rng.choice(len(X), max_n, replace=False)]
    if len(Y) > max_n: Y = Y[rng.choice(len(Y), max_n, replace=False)]
    Z = np.vstack([X, Y])
    d2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    s = np.median(d2[d2 > 0])
    K = np.exp(-d2 / s)
    n = len(X)
    kxx, kyy, kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    return float(kxx.mean() + kyy.mean() - 2 * kxy.mean())


def batch_distance(real: list[dict], syn: list[dict], dims=D_DIMS) -> dict:
    """批级 D 距离：逐维 KS + 标准化后联合 MMD。"""
    R, S = to_matrix(real, dims), to_matrix(syn, dims)
    mu, sd = R.mean(0), R.std(0) + 1e-9
    out = {f"ks_{d}": round(ks_stat(R[:, i], S[:, i]), 4) for i, d in enumerate(dims)}
    out["ks_mean"] = round(float(np.mean([out[f"ks_{d}"] for d in dims])), 4)
    out["mmd"] = round(mmd_rbf((R - mu) / sd, (S - mu) / sd), 5)
    return out


@dataclass
class DomainCritic:
    names: list = field(default_factory=lambda: list(FEATURE_NAMES))
    n_folds: int = 5
    seed: int = 0
    clip: tuple = (0.05, 20.0)
    report: dict = field(default_factory=dict)
    _models: list = field(default_factory=list)

    def _new(self):
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                              l2_regularization=1.0, random_state=self.seed)

    def fit_crossfit(self, real: list[dict], syn: list[dict], real_groups: list[str] | None = None) -> np.ndarray:
        """返回每个合成样本的袋外 p(real)。真实侧按 video 分组切折，防同录像泄漏。"""
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import GroupKFold, StratifiedKFold
        R, S = to_matrix(real, self.names), to_matrix(syn, self.names)
        X = np.vstack([R, S]); y = np.r_[np.ones(len(R)), np.zeros(len(S))]
        rng = np.random.default_rng(self.seed)
        if real_groups is not None:
            g = np.r_[np.array(real_groups, dtype=object), np.array([f"syn{i % 997}" for i in rng.permutation(len(S))], dtype=object)]
            splits = list(GroupKFold(self.n_folds).split(X, y, g))
        else:
            splits = list(StratifiedKFold(self.n_folds, shuffle=True, random_state=self.seed).split(X, y))
        oof = np.zeros(len(X))
        self._models = []
        for tr, te in splits:
            m = self._new()
            # 类平衡：真实 ≈ 2× 合成
            sw = np.where(y[tr] == 1, 0.5 / y[tr].mean(), 0.5 / (1 - y[tr].mean()))
            m.fit(X[tr], y[tr], sample_weight=sw)
            oof[te] = m.predict_proba(X[te])[:, 1]
            self._models.append(m)
        auc = float(roc_auc_score(y, oof))
        p_syn = oof[len(R):]
        # 置换重要性（全量模型，粗略）
        full = self._new(); sw = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean())); full.fit(X, y, sample_weight=sw)
        from sklearn.inspection import permutation_importance
        pi = permutation_importance(full, X, y, scoring="roc_auc", n_repeats=3, random_state=self.seed)
        imp = sorted(zip(self.names, pi.importances_mean), key=lambda t: -t[1])
        self._full = full
        self.report = {"auc_oof": round(auc, 4), "n_real": len(R), "n_syn": len(S),
                       "importance": [(n, round(float(v), 4)) for n, v in imp],
                       "p_real_syn_median": round(float(np.median(p_syn)), 4)}
        return p_syn

    def density_ratio(self, p_real: np.ndarray, n_real: int = 0, n_syn: int = 0, tau: float | None = None,
                      ess_frac: float = 0.5) -> np.ndarray:
        """w = (p/(1−p))^τ。τ=None 时二分搜索最大的 τ 使 ESS ≥ ess_frac·n（防权重退化到少数样本）。
        真实/合成几乎完全可分（AUC≈1）时原始密度比方差爆炸，温度缩放是标准做法（tempered IW）。"""
        p = np.clip(p_real, 1e-4, 1 - 1e-4)
        lo = np.log(p / (1 - p))

        def w_of(t):
            w = np.exp(t * (lo - np.median(lo)))
            return np.clip(w, *self.clip)

        def ess(w):
            return w.sum() ** 2 / (w ** 2).sum() / len(w)

        if tau is None:
            a, b = 0.0, 1.0
            if ess(w_of(1.0)) >= ess_frac:
                a = 1.0
            else:
                for _ in range(30):
                    m = (a + b) / 2
                    a, b = (m, b) if ess(w_of(m)) >= ess_frac else (a, m)
            tau = a
        w = w_of(tau)
        self.report.update(tau=round(float(tau), 4), ess_frac=round(float(ess(w)), 4))
        return w

    def predict(self, feats: list[dict]) -> np.ndarray:
        return self._full.predict_proba(to_matrix(feats, self.names))[:, 1]

    def gap_table(self, real: list[dict], syn: list[dict], dims=D_DIMS, bins: int = 5) -> list[dict]:
        """按真实分位切档，报每档 real 占比 vs syn 占比 → 生成端补量指引。"""
        out = []
        for d in dims:
            rv = np.array([r[d] for r in real]); sv = np.array([r[d] for r in syn])
            edges = np.unique(np.percentile(rv, np.linspace(0, 100, bins + 1)))
            edges[0], edges[-1] = -np.inf, np.inf
            rc = np.histogram(rv, edges)[0] / len(rv); sc = np.histogram(sv, edges)[0] / len(sv)
            for j in range(len(edges) - 1):
                out.append({"dim": d, "bin": j, "lo": None if not np.isfinite(edges[j]) else round(float(edges[j]), 3),
                            "hi": None if not np.isfinite(edges[j + 1]) else round(float(edges[j + 1]), 3),
                            "real": round(float(rc[j]), 3), "syn": round(float(sc[j]), 3),
                            "gap": round(float(rc[j] - sc[j]), 3)})
        return out

    def save(self, path: str) -> None:
        import pickle
        with open(path, "wb") as f:
            pickle.dump({"names": self.names, "model": self._full, "report": self.report}, f)
        with open(path + ".json", "w") as f:
            json.dump(self.report, f, indent=1)
