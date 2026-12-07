"""미적분 모듈: 중심차분 수치 미분과 Gradient 시각화.

핵심 수식
---------
- 중심차분 (central difference)
    f'(x) ≈ [f(x + h) − f(x − h)] / (2h),     절단 오차 O(h²)
  (전진차분 [f(x+h) − f(x)]/h 의 오차 O(h) 보다 한 차수 정확하다)
- 다변수 Gradient
    ∇f(p) = (∂f/∂x_1, …, ∂f/∂x_n),   ∂f/∂x_i ≈ [f(p + h e_i) − f(p − h e_i)] / (2h)
- Gradient ⟂ 등고선:  등고선 위 곡선 c(t) 에서 f(c(t)) = const 이므로
    d/dt f(c(t)) = ∇f · c'(t) = 0   →  ∇f 는 접선 c'(t) 에 수직이다.
"""
from typing import Callable, Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from src.utils import save_figure, set_seed


def numerical_derivative(f: Callable[[float], float], x: float, h: float = 1e-5) -> float:
    """중심차분법으로 1변수 함수의 도함수를 근사한다.

    f'(x) ≈ [f(x + h) − f(x − h)] / (2h)

    Args:
        f: 스칼라 함수.
        x: 미분할 지점.
        h: 차분 간격 (기본 1e-5: 절단 오차 O(h²)와 반올림 오차 O(ε/h)의 균형점 부근).

    Returns:
        근사 도함수 값.
    """
    return (f(x + h) - f(x - h)) / (2.0 * h)


def numerical_gradient(f: Callable[[np.ndarray], float], p: np.ndarray,
                       h: float = 1e-5) -> np.ndarray:
    """중심차분법으로 다변수 함수의 Gradient 를 근사한다.

    ∂f/∂x_i ≈ [f(p + h e_i) − f(p − h e_i)] / (2h)

    Args:
        f: 벡터 → 스칼라 함수.
        p: 미분할 지점 (임의 shape).
        h: 차분 간격.

    Returns:
        p 와 같은 shape 의 Gradient.
    """
    p = np.asarray(p, dtype=float)
    grad = np.zeros_like(p)
    it = np.nditer(p, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        e = np.zeros_like(p)
        e[idx] = h
        grad[idx] = (f(p + e) - f(p - e)) / (2.0 * h)
    return grad


def square(x: float) -> float:
    """f(x) = x²."""
    return x ** 2


def square_derivative(x: float) -> float:
    """f'(x) = 2x (해석적 도함수)."""
    return 2.0 * x


def bowl(p: np.ndarray) -> float:
    """f(x, y) = x² + y²."""
    return float(p[0] ** 2 + p[1] ** 2)


def bowl_gradient(p: np.ndarray) -> np.ndarray:
    """∇f(x, y) = (2x, 2y) (해석적 Gradient)."""
    return np.array([2.0 * p[0], 2.0 * p[1]])


def verify_derivative(f: Callable[[float], float] = square, x: float = 3.0,
                      analytic: float = 6.0, tol: float = 1e-4) -> Dict[str, float]:
    """수치 미분과 해석적 미분을 비교한다.

    오차 = |f'_numeric(x) − f'_analytic(x)|

    Args:
        f: 대상 함수 (기본 x²).
        x: 평가 지점 (기본 3).
        analytic: 해석적 도함수 값 (기본 6).
        tol: 허용 오차 (기본 1e-4).

    Returns:
        numeric, analytic, error, passed 를 담은 dict.
    """
    numeric = numerical_derivative(f, x)
    err = abs(numeric - analytic)
    return {"numeric": numeric, "analytic": analytic, "error": err, "passed": bool(err <= tol)}


def plot_derivative_error(f: Callable[[float], float] = square, x: float = 3.0,
                          analytic: float = 6.0,
                          filename: Optional[str] = "derivative_error.png"):
    """h 크기에 따른 전진차분 vs 중심차분 오차를 log-log 그래프로 비교한다.

    전진차분 오차 ∝ h, 중심차분 오차 ∝ h² (h 가 너무 작으면 부동소수점 반올림 오차가 커진다).

    Args:
        f: 대상 함수.
        x: 평가 지점.
        analytic: 해석적 도함수 값.
        filename: 저장 파일명.

    Returns:
        Figure.
    """
    hs = np.logspace(-12, 0, 49)
    fwd = np.array([abs((f(x + h) - f(x)) / h - analytic) for h in hs])
    ctr = np.array([abs(numerical_derivative(f, x, h) - analytic) for h in hs])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.loglog(hs, fwd + 1e-18, "o-", ms=3, label="forward  [f(x+h)-f(x)]/h  ~ O(h)")
    ax.loglog(hs, ctr + 1e-18, "s-", ms=3, label="central  [f(x+h)-f(x-h)]/2h  ~ O(h²)")
    ax.axhline(1e-4, color="red", ls="--", lw=1, label="tolerance 1e-4")
    ax.axvline(1e-5, color="gray", ls=":", lw=1, label="h = 1e-5 (used)")
    ax.set_xlabel("h")
    ax.set_ylabel("|numeric − analytic|")
    ax.set_title("Numerical derivative error of f(x)=x² at x=3")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    if filename:
        save_figure(fig, filename)
    return fig


def plot_gradient_field(f: Callable[[np.ndarray], float] = bowl,
                        points: Optional[Sequence[Sequence[float]]] = None,
                        lim: float = 3.0, use_numeric: bool = True,
                        filename: Optional[str] = "gradient_field.png"):
    """등고선 위 여러 점에서 Gradient 방향을 화살표로 표시한다.

    - 등고선: f(x, y) = c 인 곡선
    - 화살표: ∇f(p) (기본은 중심차분 수치 Gradient)
    - 각 점을 지나는 실제 등고선(contour)에서 접선을 추출해 함께 그리고,
      ∇f 와 접선 사이 각도(≈ 90°)를 계산해 직교성을 수치로도 확인한다.
    - 축 비율을 equal 로 고정해야 직각이 왜곡 없이 보인다.

    Args:
        f: 2변수 함수 (입력 (2,) 배열).
        points: 화살표를 그릴 점 목록 (기본: 반지름 1, 2, 2.6 원 위의 점).
        lim: 그림 범위 [-lim, lim].
        use_numeric: True 면 numerical_gradient, False 면 bowl_gradient 사용.
        filename: 저장 파일명.

    Returns:
        (fig, 각 점의 cos(∇f, 등고선 접선) 값 배열 — 0 에 가까울수록 수직)
    """
    xs = np.linspace(-lim, lim, 200)
    X, Y = np.meshgrid(xs, xs)
    Z = np.array([[f(np.array([x, y])) for x in xs] for y in xs])

    if points is None:
        pts = []
        for r, n in [(1.0, 6), (2.0, 8), (2.6, 12)]:
            for t in np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.2 * r:
                pts.append([r * np.cos(t), r * np.sin(t)])
        points = pts
    points = np.asarray(points, dtype=float)

    grads = np.array([numerical_gradient(f, p) if use_numeric else bowl_gradient(p)
                      for p in points])
    fig, ax = plt.subplots(figsize=(7, 7))
    cs = ax.contour(X, Y, Z, levels=[0.5, 1, 2, 4, 6.76, 9], cmap="viridis")
    ax.clabel(cs, fontsize=8)

    # 각 점을 지나는 등고선을 실제로 추출하여 (Gradient 와 무관하게) 접선을 구한다.
    # 접선 = 해당 등고선 위 최근접 꼭짓점의 앞뒤 꼭짓점 차분
    point_levels = np.array([f(p) for p in points])
    cs_pts = plt.figure().add_subplot().contour(X, Y, Z, levels=np.unique(point_levels))
    plt.close(cs_pts.axes.figure)
    tangents = np.zeros_like(points)
    for i, (p, lv) in enumerate(zip(points, point_levels)):
        li = int(np.argmin(np.abs(cs_pts.levels - lv)))
        segs = [sg for sg in cs_pts.allsegs[li] if len(sg) >= 3]
        verts = min(segs, key=lambda sg: np.min(np.linalg.norm(sg - p, axis=1)))
        j = int(np.argmin(np.linalg.norm(verts - p, axis=1)))
        tangents[i] = verts[(j + 1) % len(verts)] - verts[(j - 1) % len(verts)]
    cosines = np.einsum("ij,ij->i", grads, tangents) / (
        np.linalg.norm(grads, axis=1) * np.linalg.norm(tangents, axis=1))
    angles = np.degrees(np.arccos(np.clip(np.abs(cosines), 0, 1)))

    unit_g = grads / np.linalg.norm(grads, axis=1, keepdims=True)
    unit_t = tangents / np.linalg.norm(tangents, axis=1, keepdims=True)
    ax.quiver(points[:, 0], points[:, 1], unit_g[:, 0], unit_g[:, 1], color="red",
              angles="xy", scale_units="xy", scale=2.2, width=0.006, label="∇f (gradient)")
    for p, t in zip(points, unit_t):
        seg = np.array([p - 0.3 * t, p + 0.3 * t])
        ax.plot(seg[:, 0], seg[:, 1], color="black", lw=1)
    ax.plot([], [], color="black", lw=1, label="contour tangent")
    ax.scatter(points[:, 0], points[:, 1], s=12, color="red", zorder=3)
    ax.set_aspect("equal")
    ax.set_title("f(x,y)=x²+y² : gradient is perpendicular to contour\n"
                 f"angle(∇f, contour tangent) = {angles.min():.2f}° ~ {angles.max():.2f}°")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper right")
    if filename:
        save_figure(fig, filename)
    return fig, cosines


def main() -> None:
    """미적분 실험 전체를 실행하고 결과를 출력·저장한다."""
    set_seed(42)
    print("=" * 60)
    print("[1] f(x)=x², x=3 중심차분 수치 미분 (허용 오차 1e-4)")
    r = verify_derivative()
    print(f"  수치 미분 = {r['numeric']:.10f}, 해석적 미분 = {r['analytic']}, "
          f"오차 = {r['error']:.3e} → {'통과' if r['passed'] else '실패'}")
    plot_derivative_error()

    print("\n[2] f(x,y)=x²+y² 수치 Gradient vs 해석적 Gradient")
    for p in ([1.0, 2.0], [-1.5, 0.5], [2.0, -2.0]):
        p = np.array(p)
        g_num, g_ana = numerical_gradient(bowl, p), bowl_gradient(p)
        print(f"  p={p}: 수치={np.round(g_num, 6)}, 해석={g_ana}, "
              f"오차={np.abs(g_num - g_ana).max():.2e}")

    print("\n[3] 등고선 + Gradient 화살표 (직교성 확인)")
    _, cos = plot_gradient_field()
    ang = np.degrees(np.arccos(np.clip(np.abs(cos), 0, 1)))
    print(f"  {len(cos)}개 점에서 ∇f 와 등고선 접선 사이 각도 = {ang.min():.2f}° ~ {ang.max():.2f}° "
          f"(max |cos| = {np.abs(cos).max():.2e}, 0 이면 수직)")


if __name__ == "__main__":
    main()
