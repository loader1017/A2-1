"""확률/통계 모듈: 정규·베르누이 분포, Softmax, 손실 함수.

핵심 수식
---------
- 정규분포 PDF   N(x | μ, σ²) = 1/√(2πσ²) · exp(−(x − μ)² / (2σ²))
- 베르누이 PMF   B(y | p) = p^y (1 − p)^(1−y),   y ∈ {0, 1}
- Softmax        softmax(z)_i = exp(z_i − max z) / Σ_j exp(z_j − max z)
                 (max z 를 빼도 값은 같고 overflow 를 막는다)
- MSE            (1/n) Σ (y_i − ŷ_i)²                 ↔ 가우시안 NLL
- BCE            −(1/n) Σ [y log ŷ + (1−y) log(1−ŷ)]   ↔ 베르누이 NLL
- CCE            −(1/n) Σ_i Σ_k y_ik log ŷ_ik          ↔ 카테고리 NLL

표기 규약: N(μ, σ²) 의 두 번째 인자는 '분산'이다. 따라서 N(2, 0.5) 는 μ=2, σ²=0.5 (σ≈0.707).
"""
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from src.utils import save_figure, set_seed

EPS = 1e-12


def normal_pdf(x: np.ndarray, mu: float = 0.0, var: float = 1.0) -> np.ndarray:
    """정규분포 확률밀도함수.

    N(x | μ, σ²) = 1/√(2πσ²) · exp(−(x − μ)² / (2σ²))

    Args:
        x: 평가 지점.
        mu: 평균 μ.
        var: 분산 σ² (> 0).

    Returns:
        x 와 같은 shape 의 밀도값.
    """
    x = np.asarray(x, dtype=float)
    return np.exp(-((x - mu) ** 2) / (2.0 * var)) / np.sqrt(2.0 * np.pi * var)


def bernoulli_pmf(y: np.ndarray, p: float) -> np.ndarray:
    """베르누이 분포 확률질량함수.

    P(Y = y) = p^y (1 − p)^(1 − y),  y ∈ {0, 1}

    Args:
        y: 0 또는 1.
        p: 성공 확률.

    Returns:
        확률값.
    """
    y = np.asarray(y, dtype=float)
    return p ** y * (1.0 - p) ** (1.0 - y)


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    """수치적으로 안정한 Softmax.

    softmax(z)_i = exp(z_i − max(z)) / Σ_j exp(z_j − max(z))

    Args:
        z: logit 배열.
        axis: 정규화 축.

    Returns:
        z 와 같은 shape, 지정 축의 합이 1 인 확률 벡터.
    """
    z = np.asarray(z, dtype=float)
    e = np.exp(z - np.max(z, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def verify_softmax(z: np.ndarray, tol: float = 1e-6) -> dict:
    """Softmax 출력의 합이 1 과 tol 이내로 일치하는지 확인한다.

    Args:
        z: logit 배열.
        tol: 허용 오차.

    Returns:
        probs, sum, error, passed 를 담은 dict.
    """
    probs = softmax(z)
    total = probs.sum(axis=-1)
    err = float(np.max(np.abs(total - 1.0)))
    return {"probs": probs, "sum": total, "error": err, "passed": bool(err <= tol)}


def mse(y: np.ndarray, y_hat: np.ndarray) -> float:
    """평균제곱오차 MSE = (1/n) Σ (y − ŷ)²."""
    return float(np.mean((np.asarray(y) - np.asarray(y_hat)) ** 2))


def gaussian_nll(y: np.ndarray, y_hat: np.ndarray, var: float = 1.0) -> float:
    """가우시안 평균 음의 로그우도.

    −(1/n) Σ log N(y_i | ŷ_i, σ²) = (1/(2σ²)) · MSE + ½ log(2πσ²)
    """
    y, y_hat = np.asarray(y, float), np.asarray(y_hat, float)
    return float(-np.mean(np.log(normal_pdf(y, y_hat, var))))


def binary_cross_entropy(y: np.ndarray, p_hat: np.ndarray) -> float:
    """BCE = −(1/n) Σ [y log p̂ + (1 − y) log(1 − p̂)]."""
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p_hat, float), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def bernoulli_nll(y: np.ndarray, p_hat: np.ndarray) -> float:
    """베르누이 평균 음의 로그우도 −(1/n) Σ log B(y_i | p̂_i) (= BCE)."""
    p = np.clip(np.asarray(p_hat, float), EPS, 1 - EPS)
    return float(-np.mean(np.log(bernoulli_pmf(y, p))))


def categorical_cross_entropy(y_onehot: np.ndarray, probs: np.ndarray) -> float:
    """CCE = −(1/n) Σ_i Σ_k y_ik log p̂_ik."""
    p = np.clip(np.asarray(probs, float), EPS, 1.0)
    return float(-np.mean(np.sum(np.asarray(y_onehot) * np.log(p), axis=-1)))


def plot_normal_pdfs(params: Sequence[tuple] = ((0.0, 1.0), (2.0, 0.5)),
                     filename: Optional[str] = "normal_pdf.png"):
    """여러 정규분포 PDF 곡선을 하나의 Figure 에 비교 출력한다.

    Args:
        params: (μ, σ²) 튜플 목록 (기본 N(0,1), N(2,0.5)).
        filename: 저장 파일명.

    Returns:
        (fig, 각 곡선의 수치 적분값 리스트 — 1 에 가까워야 함)
    """
    x = np.linspace(-4, 6, 1001)
    dx = x[1] - x[0]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    integrals = []
    for (mu, var), c in zip(params, ["tab:blue", "tab:red", "tab:green"]):
        y = normal_pdf(x, mu, var)
        integrals.append(float(np.sum(y) * dx))
        ax.plot(x, y, color=c, lw=2, label=f"N({mu:g}, {var:g})  μ={mu:g}, σ²={var:g}, "
                                            f"σ={np.sqrt(var):.3f}")
        ax.fill_between(x, y, color=c, alpha=0.12)
        ax.axvline(mu, color=c, ls=":", lw=1)
    ax.set_xlabel("x")
    ax.set_ylabel("density p(x)")
    ax.set_title("Normal distribution PDF:  p(x) = exp(-(x-μ)²/2σ²) / √(2πσ²)")
    ax.legend()
    ax.grid(alpha=0.3)
    if filename:
        save_figure(fig, filename)
    return fig, integrals


def plot_bernoulli_pmfs(ps: Sequence[float] = (0.3, 0.7),
                        filename: Optional[str] = "bernoulli_pmf.png"):
    """여러 베르누이 분포 PMF 를 하나의 Figure 에 막대그래프로 비교 출력한다.

    Args:
        ps: 성공 확률 p 목록 (기본 0.3, 0.7).
        filename: 저장 파일명.

    Returns:
        Figure.
    """
    ys = np.array([0, 1])
    width = 0.8 / len(ps)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (p, c) in enumerate(zip(ps, ["tab:blue", "tab:red", "tab:green"])):
        probs = bernoulli_pmf(ys, p)
        pos = ys + (i - (len(ps) - 1) / 2) * width
        bars = ax.bar(pos, probs, width=width, color=c, alpha=0.8, label=f"B({p})")
        for b, v in zip(bars, probs):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.1f}", ha="center")
    ax.set_xticks(ys)
    ax.set_xticklabels(["y = 0", "y = 1"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(Y = y)")
    ax.set_title("Bernoulli PMF:  P(y) = p^y (1-p)^(1-y)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    if filename:
        save_figure(fig, filename)
    return fig


def plot_loss_vs_nll(filename: Optional[str] = "loss_vs_nll.png"):
    """MSE ↔ 가우시안 NLL, BCE ↔ 베르누이 NLL 관계를 그래프로 보여준다.

    - 좌: y=0 고정, 예측 ŷ 변화에 따른 MSE 와 가우시안 NLL (σ²=1) → 최소점이 같다
          (NLL = ½ MSE + ½ log 2π: 양의 상수배 + 상수 차이)
    - 우: y=1 고정, 예측 p̂ 변화에 따른 BCE 와 베르누이 NLL → 두 곡선이 완전히 겹친다

    Args:
        filename: 저장 파일명.

    Returns:
        Figure.
    """
    yh = np.linspace(-3, 3, 301)
    m = np.array([mse([0.0], [v]) for v in yh])
    g = np.array([gaussian_nll([0.0], [v]) for v in yh])
    ph = np.linspace(0.01, 0.99, 197)
    b = np.array([binary_cross_entropy([1.0], [v]) for v in ph])
    bn = np.array([bernoulli_nll([1.0], [v]) for v in ph])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(yh, m, lw=2, label="MSE (y=0)")
    axes[0].plot(yh, g, lw=2, ls="--", label="Gaussian NLL, σ²=1  (= ½MSE + ½log2π)")
    axes[0].axvline(0, color="gray", ls=":")
    axes[0].set_xlabel("prediction ŷ")
    axes[0].set_title("Same argmin: minimizing MSE = maximizing Gaussian likelihood")
    axes[1].plot(ph, b, lw=3, label="BCE (y=1)")
    axes[1].plot(ph, bn, lw=1.5, ls="--", color="k", label="Bernoulli NLL  −log p̂^y(1−p̂)^(1−y)")
    axes[1].set_xlabel("predicted probability p̂")
    axes[1].set_title("BCE ≡ Bernoulli negative log-likelihood")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    if filename:
        save_figure(fig, filename)
    return fig


def main() -> None:
    """확률/통계 실험 전체를 실행하고 결과를 출력·저장한다."""
    set_seed(42)
    print("=" * 60)
    _, ints = plot_normal_pdfs()
    print(f"[1] 정규분포 PDF 저장 (수치 적분: N(0,1)={ints[0]:.6f}, N(2,0.5)={ints[1]:.6f})")
    plot_bernoulli_pmfs()
    print("[2] 베르누이 PMF 저장: B(0.3)=[0.7, 0.3], B(0.7)=[0.3, 0.7]")

    print("[3] Softmax 합 검증 (허용 오차 1e-6)")
    cases = {"z=[2,1,0.1]": np.array([2.0, 1.0, 0.1]),
             "z=[1000,1001,1002] (overflow 테스트)": np.array([1000.0, 1001.0, 1002.0]),
             "random (5x10) batch": np.random.randn(5, 10)}
    for name, z in cases.items():
        r = verify_softmax(z)
        print(f"  {name:38s} |sum−1| = {r['error']:.2e} → {'통과' if r['passed'] else '실패'}")

    plot_loss_vs_nll()
    y = np.random.randn(50)
    yh = y + 0.3 * np.random.randn(50)
    print(f"[4] MSE={mse(y, yh):.6f}, Gaussian NLL(σ²=1)={gaussian_nll(y, yh):.6f}, "
          f"½MSE+½log2π={0.5 * mse(y, yh) + 0.5 * np.log(2 * np.pi):.6f}")
    yb = (np.random.rand(50) < 0.5).astype(float)
    pb = np.clip(np.random.rand(50), 0.05, 0.95)
    print(f"    BCE={binary_cross_entropy(yb, pb):.6f}, Bernoulli NLL={bernoulli_nll(yb, pb):.6f}")


if __name__ == "__main__":
    main()
