"""최적화 모듈: VanillaGD / Momentum 옵티마이저와 수렴 경로 시각화.

핵심 수식
---------
- Vanilla Gradient Descent
    θ_{t+1} = θ_t − η ∇f(θ_t)
- Momentum (heavy-ball)
    v_{t+1} = β v_t + ∇f(θ_t)
    θ_{t+1} = θ_t − η v_{t+1}
  기울기의 지수 이동 합을 속도로 사용 → 일관된 방향은 가속(최대 1/(1−β) 배),
  부호가 번갈아 바뀌는 방향(지그재그)은 상쇄된다.

이차 함수 f = Σ_i c_i x_i² 에서의 안정성 분석 (∇f = 2 c_i x_i)
- Vanilla GD:  x_i ← (1 − 2ηc_i) x_i   →  수렴 조건 |1 − 2ηc_i| < 1  ⇔  η < 1 / c_max
    · f = x²+y²  (c=1) : η < 1  (η = 0.5 이면 1 step 에 정확히 원점, η ≥ 1 진동/발산)
    · f = x²+10y² (c=10): η < 0.1 (η = 0.5 이면 y 축이 |1−10| = 9 배씩 커지며 발산)
- Momentum:  수렴 조건 η < 2(1 + β) / (2 c_max)  → β=0.9 에서 f=x²+10y² 는 η < 0.19
"""
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from src.utils import save_figure, set_seed

# --------------------------------------------------------------------------
# 테스트 함수
# --------------------------------------------------------------------------


def quadratic(p: np.ndarray) -> float:
    """f(x, y) = x² + y² (p 의 첫 축이 (x, y) 이면 격자 배열에도 벡터화 동작)."""
    return p[0] ** 2 + p[1] ** 2


def quadratic_grad(p: np.ndarray) -> np.ndarray:
    """∇f(x, y) = (2x, 2y)."""
    return np.array([2.0 * p[0], 2.0 * p[1]])


def elliptic(p: np.ndarray) -> float:
    """f(x, y) = x² + 10y² (조건수 κ = 10 인 타원형 함수, 벡터화 동작)."""
    return p[0] ** 2 + 10.0 * p[1] ** 2


def elliptic_grad(p: np.ndarray) -> np.ndarray:
    """∇f(x, y) = (2x, 20y)."""
    return np.array([2.0 * p[0], 20.0 * p[1]])


# --------------------------------------------------------------------------
# 옵티마이저
# --------------------------------------------------------------------------


class Optimizer:
    """옵티마이저 기본 클래스.

    Attributes:
        lr: 학습률 η.
    """

    def __init__(self, lr: float = 0.1):
        """학습률을 설정한다.

        Args:
            lr: 학습률 η (> 0).
        """
        if lr <= 0:
            raise ValueError("lr must be positive")
        self.lr = lr

    def step(self, params: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """한 스텝 업데이트한 새 파라미터를 반환한다 (하위 클래스에서 구현).

        Args:
            params: 현재 파라미터 θ_t.
            grad: ∇f(θ_t).

        Returns:
            θ_{t+1}.
        """
        raise NotImplementedError

    def reset(self) -> None:
        """내부 상태를 초기화한다 (상태가 없는 옵티마이저는 아무것도 하지 않는다)."""

    @property
    def name(self) -> str:
        """그래프 범례에 쓸 이름."""
        return f"{type(self).__name__}(lr={self.lr})"


class VanillaGD(Optimizer):
    """기본 경사하강법.

    θ_{t+1} = θ_t − η ∇f(θ_t)
    """

    def step(self, params: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """θ_{t+1} = θ_t − η g_t.

        Args:
            params: 현재 파라미터 θ_t.
            grad: ∇f(θ_t).

        Returns:
            θ_{t+1}.
        """
        return params - self.lr * grad


class Momentum(Optimizer):
    """모멘텀 경사하강법 (heavy-ball).

    v_{t+1} = β v_t + ∇f(θ_t)
    θ_{t+1} = θ_t − η v_{t+1}

    Attributes:
        beta: 모멘텀 계수 β (0 ≤ β < 1).
        velocity: 속도 벡터 v.
    """

    def __init__(self, lr: float = 0.1, beta: float = 0.9):
        """학습률과 모멘텀 계수를 설정한다.

        Args:
            lr: 학습률 η.
            beta: 모멘텀 계수 β (기본 0.9).
        """
        super().__init__(lr)
        if not 0.0 <= beta < 1.0:
            raise ValueError("beta must be in [0, 1)")
        self.beta = beta
        self.velocity: Optional[np.ndarray] = None

    def step(self, params: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """v ← βv + g,  θ ← θ − ηv.

        Args:
            params: 현재 파라미터 θ_t.
            grad: ∇f(θ_t).

        Returns:
            θ_{t+1}.
        """
        if self.velocity is None:
            self.velocity = np.zeros_like(params, dtype=float)
        self.velocity = self.beta * self.velocity + grad
        return params - self.lr * self.velocity

    def reset(self) -> None:
        """속도 벡터를 0 으로 초기화한다."""
        self.velocity = None

    @property
    def name(self) -> str:
        """그래프 범례에 쓸 이름."""
        return f"Momentum(lr={self.lr}, β={self.beta})"


# --------------------------------------------------------------------------
# 최적화 루프 & 분석
# --------------------------------------------------------------------------


def optimize(grad_fn: Callable[[np.ndarray], np.ndarray], optimizer: Optimizer,
             start: Sequence[float] = (5.0, 5.0), n_iters: int = 100,
             max_norm: float = 1e6) -> np.ndarray:
    """옵티마이저를 n_iters 회 적용하고 전체 경로를 반환한다.

    Args:
        grad_fn: Gradient 함수 ∇f.
        optimizer: Optimizer 인스턴스 (실행 전 reset 된다).
        start: 초기점 θ_0.
        n_iters: 반복 횟수.
        max_norm: 발산 판정 임계값 (넘으면 조기 종료, 경로는 그 지점까지).

    Returns:
        (스텝 수 + 1, dim) 경로 배열. path[0] = θ_0.
    """
    optimizer.reset()
    p = np.asarray(start, dtype=float)
    path = [p.copy()]
    for _ in range(n_iters):
        p = optimizer.step(p, grad_fn(p))
        path.append(p.copy())
        if not np.all(np.isfinite(p)) or np.linalg.norm(p) > max_norm:
            break
    return np.array(path)


def iterations_to_reach(path: np.ndarray, radius: float = 0.1,
                        target: Sequence[float] = (0.0, 0.0)) -> Optional[int]:
    """경로가 target 반경 radius 안에 처음 들어간 이후 계속 머무르는 최초 반복 수를 구한다.

    Args:
        path: optimize() 가 반환한 경로.
        radius: 반경.
        target: 최적점.

    Returns:
        반복 수 (도달하지 못했으면 None).
    """
    dist = np.linalg.norm(path - np.asarray(target), axis=1)
    inside = dist < radius
    if not inside[-1]:
        return None
    outside_idx = np.where(~inside)[0]
    return 0 if outside_idx.size == 0 else int(outside_idx[-1] + 1)


def summarize(path: np.ndarray, f: Callable[[np.ndarray], float]) -> Dict:
    """경로의 최종 위치·거리·함수값·발산 여부를 정리한다.

    Args:
        path: 경로 배열.
        f: 목적 함수.

    Returns:
        final, dist, loss, diverged, iters_r0.1 을 담은 dict.
    """
    final = path[-1]
    dist = float(np.linalg.norm(final))
    return {
        "final": final, "dist": dist, "loss": float(f(final)) if np.isfinite(dist) else np.inf,
        "diverged": bool(dist > np.linalg.norm(path[0])),
        "iters_r0.1": iterations_to_reach(path, 0.1),
    }


# --------------------------------------------------------------------------
# 시각화
# --------------------------------------------------------------------------


def _contour(ax, f: Callable[[np.ndarray], float], lim: Tuple[float, float, float, float],
             levels: int = 25) -> None:
    """목적 함수의 등고선을 ax 에 그린다 (내부 함수).

    Args:
        ax: Axes.
        f: 목적 함수.
        lim: (xmin, xmax, ymin, ymax).
        levels: 등고선 개수.
    """
    xs = np.linspace(lim[0], lim[1], 300)
    ys = np.linspace(lim[2], lim[3], 300)
    X, Y = np.meshgrid(xs, ys)
    Z = f(np.array([X, Y]))
    lv = np.geomspace(max(Z.min(), 1e-3), Z.max(), levels)
    ax.contour(X, Y, Z, levels=lv, cmap="viridis", alpha=0.6, linewidths=0.8)


def plot_paths(f: Callable[[np.ndarray], float], paths: Dict[str, np.ndarray],
               title: str, lim: Tuple[float, float, float, float] = (-6, 6, -6, 6),
               ax=None, filename: Optional[str] = None, styles: Optional[List[dict]] = None):
    """여러 옵티마이저의 수렴 경로를 등고선 위에 점선으로 겹쳐 그린다.

    Args:
        f: 목적 함수.
        paths: {범례 이름: 경로} dict.
        title: 그림 제목.
        lim: 그림 범위.
        ax: 기존 Axes (없으면 새로 생성).
        filename: 저장 파일명.
        styles: 경로별 matplotlib 스타일 dict 목록.

    Returns:
        (fig, ax)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))
    else:
        fig = ax.figure
    _contour(ax, f, lim)
    colors = ["tab:red", "tab:blue", "tab:orange", "tab:purple", "tab:brown"]
    for i, (label, path) in enumerate(paths.items()):
        st = dict(color=colors[i % len(colors)], ls="--", marker="o", ms=2.5, lw=1.3)
        if styles and i < len(styles):
            st.update(styles[i])
        ax.plot(path[:, 0], path[:, 1], label=label, **st)
        ax.plot(*path[0], "k*", ms=10)
    ax.plot(0, 0, "g*", ms=14, label="optimum (0,0)")
    ax.set_xlim(lim[0], lim[1])
    ax.set_ylim(lim[2], lim[3])
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(fontsize=8, loc="upper left")
    if filename:
        save_figure(fig, filename)
    return fig, ax


def plot_distance_curves(curves: Dict[str, np.ndarray], title: str, ax=None,
                         filename: Optional[str] = None):
    """반복 횟수에 따른 원점까지 거리 ||θ_t|| 를 로그 스케일로 그린다.

    Args:
        curves: {범례 이름: 경로} dict.
        title: 그림 제목.
        ax: 기존 Axes.
        filename: 저장 파일명.

    Returns:
        (fig, ax)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
    else:
        fig = ax.figure
    for label, path in curves.items():
        ax.semilogy(np.linalg.norm(path, axis=1) + 1e-300, label=label)
    ax.axhline(0.1, color="gray", ls=":", label="radius 0.1")
    ax.set_xlabel("iteration")
    ax.set_ylabel("||θ_t − θ*||")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    if filename:
        save_figure(fig, filename)
    return fig, ax


# --------------------------------------------------------------------------
# 실험
# --------------------------------------------------------------------------


def experiment_vanilla(start=(5.0, 5.0)) -> Dict:
    """실험 1: f=x²+y², Vanilla GD lr=0.1, 100회 → 반경 0.1 이내 도달 확인 + 경로(점선) 출력."""
    path = optimize(quadratic_grad, VanillaGD(lr=0.1), start, 100)
    s = summarize(path, quadratic)
    s["passed"] = s["dist"] < 0.1
    plot_paths(quadratic, {"VanillaGD(lr=0.1)": path},
               f"Vanilla GD on x²+y², lr=0.1, 100 iters → final={np.round(s['final'], 6)}",
               filename="gd_vanilla_lr0.1.png")
    return s


def experiment_learning_rates(start=(5.0, 5.0)) -> Dict[str, Dict]:
    """실험 2: 학습률에 따른 수렴/발산 비교.

    f=x²+y² 에서는 x ← (1−2η)x 이므로 η=0.5 는 1 step 수렴(임계 감쇠), η=1.0 은 진동,
    η>1 에서 발산한다. 같은 η=0.5 라도 f=x²+10y² 에서는 y ← (1−10)y 로 발산한다.
    """
    results = {}
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    configs = [
        (quadratic, quadratic_grad, 0.1, 30, (-6, 6, -6, 6)),
        (quadratic, quadratic_grad, 0.5, 10, (-6, 6, -6, 6)),
        (quadratic, quadratic_grad, 0.9, 30, (-6, 6, -6, 6)),
        (quadratic, quadratic_grad, 1.0, 10, (-6, 6, -6, 6)),
        (quadratic, quadratic_grad, 1.1, 10, (-40, 40, -40, 40)),
        (elliptic, elliptic_grad, 0.5, 5, (-8, 8, -8000, 8000)),
    ]
    for ax, (f, g, lr, n, lim) in zip(axes.ravel(), configs):
        path = optimize(g, VanillaGD(lr=lr), start, n)
        s = summarize(path, f)
        fname = "x²+y²" if f is quadratic else "x²+10y²"
        key = f"{fname}, lr={lr}"
        results[key] = s
        status = "DIVERGES" if s["diverged"] else (
            "oscillates" if np.isclose(s["dist"], np.linalg.norm(start)) else "converges")
        plot_paths(f, {f"VanillaGD(lr={lr})": path},
                   f"{fname}, lr={lr}, {n} iters: {status}\n||θ_final||={s['dist']:.3g}",
                   lim=lim, ax=ax)
    fig.suptitle("Effect of learning rate (Vanilla GD, start (5,5))", fontsize=14)
    fig.subplots_adjust(hspace=0.3)
    save_figure(fig, "gd_learning_rates.png")

    # 발산 곡선: 반복에 따른 거리 (로그)
    curves = {f"x²+y², lr={lr}": optimize(quadratic_grad, VanillaGD(lr=lr), start, 30)
              for lr in (0.1, 0.5, 0.9, 1.0, 1.1)}
    curves["x²+10y², lr=0.5"] = optimize(elliptic_grad, VanillaGD(lr=0.5), start, 30)
    plot_distance_curves(curves, "||θ_t|| vs iteration (log): lr ≥ critical value diverges",
                         filename="gd_divergence_curve.png")
    return results


def experiment_momentum_quadratic(start=(5.0, 5.0)) -> Dict[str, Dict]:
    """실험 3: f=x²+y² 에서 VanillaGD 와 Momentum(β=0.9) 경로를 하나의 Figure 에 겹쳐 비교."""
    paths = {
        "VanillaGD(lr=0.1)": optimize(quadratic_grad, VanillaGD(0.1), start, 100),
        "Momentum(lr=0.1, β=0.9)": optimize(quadratic_grad, Momentum(0.1, 0.9), start, 100),
    }
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    plot_paths(quadratic, paths, "x²+y², start (5,5), lr=0.1, 100 iters", ax=axes[0])
    plot_distance_curves(paths, "distance to optimum", ax=axes[1])
    save_figure(fig, "momentum_vs_gd_quadratic.png")
    return {k: summarize(v, quadratic) for k, v in paths.items()}


def experiment_momentum_elliptic(start=(5.0, 5.0)) -> Dict[str, Dict]:
    """실험 4: 타원형 함수 f=x²+10y² 에서 VanillaGD vs Momentum.

    (a) lr=0.01 : GD 는 완만한 x 축에서 매우 느리다 (x ← 0.98x). Momentum 은 같은 lr 로
        유효 스텝이 최대 1/(1−β)=10 배 커져 훨씬 빨리 수렴한다.
    (b) lr=0.09 : GD 가 가파른 y 축에서 지그재그(y ← −0.8y).
    (c) lr=0.15 : GD 안정 한계(η<0.1)를 넘어 발산, Momentum 은 (η<0.19) 수렴.
    """
    results = {}
    fig, axes = plt.subplots(2, 3, figsize=(20, 11))
    for col, (lr, n) in enumerate([(0.01, 100), (0.09, 100), (0.15, 100)]):
        paths = {
            f"VanillaGD(lr={lr})": optimize(elliptic_grad, VanillaGD(lr), start, n),
            f"Momentum(lr={lr}, β=0.9)": optimize(elliptic_grad, Momentum(lr, 0.9), start, n),
        }
        for k, v in paths.items():
            results[k] = summarize(v, elliptic)
        lim = (-6, 6, -6, 6) if lr < 0.1 else (-8, 8, -40, 40)
        plot_paths(elliptic, paths, f"x²+10y², lr={lr}, {n} iters", lim=lim, ax=axes[0, col])
        plot_distance_curves(paths, f"distance, lr={lr}", ax=axes[1, col])
        if lr >= 0.1:
            axes[1, col].set_ylim(1e-3, 1e6)
    fig.suptitle("Elliptic function x²+10y² (κ=10): Vanilla GD vs Momentum", fontsize=14)
    fig.subplots_adjust(hspace=0.3)
    save_figure(fig, "momentum_vs_gd_elliptic.png")

    # PDF 참고 예시 설정(lr=0.05) 도 별도로 저장
    paths = {
        "VanillaGD(lr=0.05)": optimize(elliptic_grad, VanillaGD(0.05), start, 100),
        "Momentum(lr=0.05, β=0.9)": optimize(elliptic_grad, Momentum(0.05, 0.9), start, 100),
    }
    for k, v in paths.items():
        results[k] = summarize(v, elliptic)
    plot_paths(elliptic, paths, "x²+10y², start (5,5), lr=0.05, 100 iters",
               filename="momentum_vs_gd_elliptic_lr0.05.png")
    return results


def experiment_lr_sweep(start=(5.0, 5.0), n_iters: int = 100) -> Dict[str, np.ndarray]:
    """실험 5: 타원형 함수에서 학습률을 바꿔가며 100회 후 거리를 비교 (Momentum 의 이점 정량화)."""
    lrs = np.geomspace(1e-3, 0.25, 60)
    out = {"lr": lrs}
    for name, make in [("VanillaGD", lambda lr: VanillaGD(lr)),
                       ("Momentum β=0.9", lambda lr: Momentum(lr, 0.9))]:
        out[name] = np.array([np.linalg.norm(optimize(elliptic_grad, make(lr), start,
                                                      n_iters)[-1]) for lr in lrs])
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in ("VanillaGD", "Momentum β=0.9"):
        ax.loglog(lrs, np.minimum(out[name], 1e6), "o-", ms=3, label=name)
    ax.axvline(0.1, color="tab:blue", ls=":", label="GD stability limit η=0.1")
    ax.axvline(0.19, color="tab:orange", ls=":", label="Momentum limit η=0.19")
    ax.axhline(0.1, color="gray", ls="--", lw=0.8, label="radius 0.1")
    ax.set_xlabel("learning rate η")
    ax.set_ylabel(f"||θ_{n_iters}|| (log, clipped at 1e6)")
    ax.set_title("x²+10y²: distance after 100 iterations vs learning rate")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    save_figure(fig, "lr_sweep_elliptic.png")
    return out


def _fmt(s: Dict) -> str:
    """요약 dict 를 한 줄 문자열로 만든다."""
    it = s["iters_r0.1"]
    return (f"final=({s['final'][0]:.4g}, {s['final'][1]:.4g})  dist={s['dist']:.4g}  "
            f"반경0.1 도달={'X' if it is None else f'{it}회'}"
            f"{'  [발산]' if s['diverged'] else ''}")


def main() -> None:
    """최적화 실험 전체를 실행하고 결과를 출력·저장한다."""
    set_seed(42)
    print("=" * 60)
    print("[1] Vanilla GD, f=x²+y², 초기점 (5,5), lr=0.1, 100회")
    s = experiment_vanilla()
    print(f"  {_fmt(s)} → 반경 0.1 이내: {'통과' if s['passed'] else '실패'}")

    print("\n[2] 학습률별 결과 (Vanilla GD)")
    for k, s in experiment_learning_rates().items():
        print(f"  {k:18s} {_fmt(s)}")

    print("\n[3] f=x²+y², lr=0.1: VanillaGD vs Momentum(β=0.9), 100회")
    for k, s in experiment_momentum_quadratic().items():
        print(f"  {k:26s} {_fmt(s)}")

    print("\n[4] f=x²+10y²: VanillaGD vs Momentum(β=0.9), 100회")
    for k, s in experiment_momentum_elliptic().items():
        print(f"  {k:26s} {_fmt(s)}")

    print("\n[5] f=x²+10y² 학습률 스윕 → outputs/lr_sweep_elliptic.png")
    sw = experiment_lr_sweep()
    for name in ("VanillaGD", "Momentum β=0.9"):
        ok = sw["lr"][sw[name] < 0.1]
        rng = f"{ok.min():.4f} ~ {ok.max():.4f}" if ok.size else "없음"
        print(f"  {name:15s} 100회 후 반경 0.1 이내가 되는 lr 범위: {rng}")


if __name__ == "__main__":
    main()
