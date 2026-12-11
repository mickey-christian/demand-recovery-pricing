"""E1–E5 的场景数据层。

18 个场景 = 13 个 Poisson + 5 个负二项，按目标截断率校准库存。

设计要点（与论文和原仓库一致）：
  1. **同轮共享**：同一轮、同一市场下，所有场景共用同一批 X₁, X₂, P, D，
     只有库存 Y 因为校准目标不同而不同。这样 r 的差异只来自库存。
  2. **库存校准**：对每个 (市场, 组别, 目标 r)，反解库存均值 μ 使 P(D > Y) = r。
     用独立的大样本先算 P(D > y | 组别)，再对 μ 解方程。
  3. **组别**：Z = X₁² + X₂² ≤ 2/π 为 Low，否则 High；每组各 1000 条。
  4. **共享测试集**：每轮一份，库存按论文的 ⌊N(6,2)⌋，所有场景共用。

`c` 不影响数据，只影响评价——所以 E5 直接复用 E1 的数据，换个 config 即可。
"""
from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import nbinom, poisson, qmc, truncnorm

GROUP_THRESHOLD = 2 / np.pi
MARKETS = ("poisson", "negative_binomial")
NB_SIZE = 2.0
N_TRAIN = N_TEST = 2000
N_ROUNDS = 100
MASTER_SEED = 20261127
INVENTORY_SD = np.sqrt(2.0)
TEST_INVENTORY_MEAN = 6.0
Y_MAX = 60
PILOT_LOG2 = 17


@dataclass(frozen=True)
class Scenario:
    market: str
    low: int
    high: int

    @property
    def id(self) -> str:
        return f"{self.market[:2].upper()}_{self.low}_{self.high}"


_PAIRS = ((10, 10), (30, 30), (50, 50), (70, 70), (90, 90),
          (40, 60), (30, 70), (20, 80), (10, 90),
          (20, 40), (10, 50), (60, 80), (50, 90))
_NB_PAIRS = ((10, 10), (50, 50), (90, 90), (30, 70), (10, 90))

SCENARIOS: dict[str, Scenario] = {}
for _i, _pair in enumerate(_PAIRS + _NB_PAIRS, start=1):
    _market = "poisson" if _i <= len(_PAIRS) else "negative_binomial"
    SCENARIOS[f"S{_i:02d}"] = Scenario(_market, *_pair)

EXPERIMENTS = {
    "E1": ("S01", "S02", "S03", "S04", "S05"),
    "E2": ("S03", "S06", "S07", "S08", "S09"),
    "E3": ("S02", "S10", "S11", "S03", "S06", "S07", "S04", "S12", "S13"),
    "E4.1": ("S01", "S03", "S05", "S07", "S09"),
    "E4.2": ("S14", "S15", "S16", "S17", "S18"),
}


def group_of(x1, x2) -> np.ndarray:
    """'Low' / 'High'。"""
    z = np.asarray(x1) ** 2 + np.asarray(x2) ** 2
    return np.where(z <= GROUP_THRESHOLD, "Low", "High")


def demand_rate(x1, x2, price) -> np.ndarray:
    return 5 + np.asarray(x1) ** 2 + np.asarray(x2) ** 2 - 5 * np.asarray(price)


def _tail(market: str, lam: np.ndarray, y: int) -> np.ndarray:
    """P(D > y | λ)。D = 1 + Z，Z ~ Poisson(λ) 或 NB(k=2)。"""
    if y < 0:
        return np.ones_like(lam, dtype=float)
    if market == "poisson":
        return poisson.sf(y - 1, lam)
    p = NB_SIZE / (NB_SIZE + lam)
    return nbinom.sf(y - 1, NB_SIZE, p)


@functools.lru_cache(maxsize=None)
def pilot_lambda(market: str, group: str) -> np.ndarray:
    """在一个大样本上抽 (X, P)，返回条件于组别的 λ 样本。"""
    code = (0 if market == "poisson" else 1, 0 if group == "Low" else 1)
    engine = qmc.Sobol(d=3, scramble=True, seed=int(np.random.SeedSequence([20261126, *code]).generate_state(1)[0]))
    n = 1 << PILOT_LOG2
    u = engine.random(n)
    x1, x2, up = u[:, 0], u[:, 1], u[:, 2]
    z = x1 ** 2 + x2 ** 2
    keep = (z <= GROUP_THRESHOLD) if group == "Low" else (z > GROUP_THRESHOLD)
    x1, x2, up = x1[keep], x2[keep], up[keep]
    # P ~ N(0.5, 0.5²) 截断到 [0,1] → 逆 CDF
    p = truncnorm.ppf(up, (0 - 0.5) / 0.5, (1 - 0.5) / 0.5, loc=0.5, scale=0.5)
    return demand_rate(x1, x2, p)


@functools.lru_cache(maxsize=None)
def pilot_tails(market: str, group: str) -> np.ndarray:
    """tail[y] = P(D > y | 组别)，y = 0 … Y_MAX。"""
    lam = pilot_lambda(market, group)
    return np.array([_tail(market, lam, y).mean() for y in range(Y_MAX + 1)])


def _inventory_weights(mu: float) -> np.ndarray:
    """Y = ⌊truncnorm(mu, √2, 0, ∞)⌋ 的 P(Y = y)，y = 0 … Y_MAX。"""
    edges = np.arange(0, Y_MAX + 2)
    cdf = truncnorm.cdf(edges, -mu / INVENTORY_SD, np.inf, loc=mu, scale=INVENTORY_SD)
    w = np.diff(cdf)
    w = np.clip(w, 0, None)
    s = w.sum()
    return w / s if s > 0 else w


def hit_rate(mu: float, market: str, group: str) -> float:
    """给定库存均值 μ，该组的截断率 P(D > Y)。"""
    return float(np.dot(_inventory_weights(mu), pilot_tails(market, group)))


@functools.lru_cache(maxsize=None)
def calibrate(market: str, group: str, target: float) -> float:
    """反解库存均值，使该组截断率命中 target。"""
    lo, hi = -8.0, 30.0
    f = lambda mu: hit_rate(mu, market, group) - target  # noqa: E731
    if f(lo) < 0:
        return lo
    if f(hi) > 0:
        return hi
    return float(brentq(f, lo, hi, xtol=1e-6, rtol=1e-10))


def _draw_inventory(u: np.ndarray, mu: float) -> np.ndarray:
    """用同一组分位数 u 抽库存——不同 μ 之间形成单调配对。"""
    y = truncnorm.ppf(u, -mu / INVENTORY_SD, np.inf, loc=mu, scale=INVENTORY_SD)
    return np.maximum(np.floor(y), 0).astype(int)


def _balanced_features(n: int, rng: np.random.Generator):
    """按 X₁²+X₂² ≤ 2/π 分层抽样，Low 与 High 各 n/2 条，Low 在前。"""
    half = n // 2
    low_x, high_x = [], []
    have_low = have_high = 0
    while have_low < half or have_high < half:
        cand = rng.random((max(n, 1024), 2))
        z = cand[:, 0] ** 2 + cand[:, 1] ** 2
        lo, hi = cand[z <= GROUP_THRESHOLD], cand[z > GROUP_THRESHOLD]
        if have_low < half:
            take = lo[: half - have_low]
            low_x.append(take)
            have_low += len(take)
        if have_high < half:
            take = hi[: half - have_high]
            high_x.append(take)
            have_high += len(take)
    x = np.vstack([np.vstack(low_x), np.vstack(high_x)])
    return x


def _rng(round_id: int, stream: int, split: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([MASTER_SEED, round_id, split, stream]))


@functools.lru_cache(maxsize=256)
def build_round(round_id: int):
    """一轮的全部数据：共享上下文 + 共享测试 + 18 个场景的训练集。

    返回 (context, test, scenarios)：
      context  : dict(x1, x2, price, lam, group)          长度 2000
      test     : dict(sample_id, x1, x2, inventory, group)
      scenarios: {场景 ID: dict(observed, truth)}
    """
    rng_x = _rng(round_id, 10, 0)
    x = _balanced_features(N_TRAIN, rng_x)
    rng_p = _rng(round_id, 20, 0)
    up = rng_p.random(N_TRAIN)
    price = truncnorm.ppf(up, (0 - 0.5) / 0.5, (1 - 0.5) / 0.5, loc=0.5, scale=0.5)
    lam = demand_rate(x[:, 0], x[:, 1], price)
    group = group_of(x[:, 0], x[:, 1])

    # 两种市场的真实需求（同一 λ）
    d_pois = 1 + _rng(round_id, 30, 0).poisson(lam)
    nb_p = NB_SIZE / (NB_SIZE + lam)
    d_nb = 1 + _rng(round_id, 31, 0).negative_binomial(NB_SIZE, nb_p)
    demand = {"poisson": d_pois, "negative_binomial": d_nb}

    # 库存的分位数（同一条 u，用于所有校准目标 → 单调配对）
    u_inv = _rng(round_id, 40, 0).random(N_TRAIN)
    half = N_TRAIN // 2

    context = {"x1": x[:, 0], "x2": x[:, 1], "price": price,
               "lam": lam, "group": group}

    scenarios = {}
    for sid, sc in SCENARIOS.items():
        d = demand[sc.market]
        y = np.empty(N_TRAIN, dtype=int)
        for label, target in (("Low", sc.low), ("High", sc.high)):
            mu = calibrate(sc.market, label, target / 100.0)
            sl = slice(0, half) if label == "Low" else slice(half, N_TRAIN)
            y[sl] = _draw_inventory(u_inv[sl], mu)
        s = np.minimum(d, y)
        delta = (d <= y).astype(int)
        observed = {"sample_id": np.arange(N_TRAIN), "x1": x[:, 0], "x2": x[:, 1],
                    "price": price, "inventory": y, "sales": s, "delta": delta}
        truth = {"sample_id": np.arange(N_TRAIN), "true_demand": d, "demand_rate": lam,
                 "unmet_demand": np.maximum(d - y, 0)}
        scenarios[sid] = {"observed": observed, "truth": truth}

    # 共享测试集：库存用论文的 ⌊N(6,2)⌋，与任何场景无关
    xt = _balanced_features(N_TEST, _rng(round_id, 10, 1))
    u_test = _rng(round_id, 40, 1).random(N_TEST)
    y_test = _draw_inventory(u_test, TEST_INVENTORY_MEAN)
    test = {"sample_id": np.arange(N_TEST), "x1": xt[:, 0], "x2": xt[:, 1],
            "inventory": y_test, "group": group_of(xt[:, 0], xt[:, 1])}
    return context, test, scenarios


def scenario_summary(rounds: int = 5) -> list[dict]:
    """校准质量的快速自检：目标 vs 实测截断率。"""
    out = []
    for sid, sc in SCENARIOS.items():
        rates = {"Low": [], "High": []}
        for r in range(1, rounds + 1):
            _, _, scen = build_round(r)
            obs = scen[sid]["observed"]
            g = group_of(obs["x1"], obs["x2"])
            for label in ("Low", "High"):
                m = g == label
                rates[label].append(float((obs["delta"][m] == 0).mean()))
        out.append({"scenario": sid, "market": sc.market,
                    "target_low": sc.low, "actual_low": 100 * float(np.mean(rates["Low"])),
                    "target_high": sc.high, "actual_high": 100 * float(np.mean(rates["High"]))})
    return out
