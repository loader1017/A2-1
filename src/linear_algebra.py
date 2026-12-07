"""선형대수 모듈: 행렬 변환 시각화, Power Iteration, SVD 이미지 압축.

핵심 수식
---------
- 회전   R(θ)   = [[cos θ, -sin θ], [sin θ, cos θ]],   det = 1
- 스케일 S(a,b) = [[a, 0], [0, b]],                    det = a·b
- 전단   Sh(k)  = [[1, k], [0, 1]],                    det = 1
- 선형 변환 A 를 적용하면 모든 도형의 면적이 |det(A)| 배가 된다.
    Area(A·Ω) = |det(A)| · Area(Ω)
- Power Iteration:  v_{t+1} = A v_t / ||A v_t||,   λ ≈ v_tᵀ A v_t (Rayleigh quotient)
- SVD:  X = U Σ Vᵀ,   rank-k 근사 X_k = Σ_{i=1..k} σ_i u_i v_iᵀ
  (Eckart–Young 정리: Frobenius 노름 기준 최적의 rank-k 근사)

제약: 고유값 계산에는 np.linalg.eig 를 쓰지 않는다. eig 는 verify_power_iteration()
의 검증 코드에서만 사용한다.
"""
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from src.utils import DATA_DIR, save_figure, set_seed

# --------------------------------------------------------------------------
# 1. 기본 변환 행렬
# --------------------------------------------------------------------------


def rotation_matrix(theta: float) -> np.ndarray:
    """회전 행렬 R(θ) 를 반환한다.

    R(θ) = [[cos θ, -sin θ],
            [sin θ,  cos θ]]

    Args:
        theta: 회전 각도 (라디안, 반시계 방향).

    Returns:
        (2, 2) 회전 행렬.
    """
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def scaling_matrix(sx: float, sy: float) -> np.ndarray:
    """스케일링 행렬 S(sx, sy) 를 반환한다.

    S(sx, sy) = [[sx, 0],
                 [0, sy]]

    Args:
        sx: x 축 배율.
        sy: y 축 배율.

    Returns:
        (2, 2) 스케일링 행렬.
    """
    return np.array([[sx, 0.0], [0.0, sy]])


def shear_matrix(k: float) -> np.ndarray:
    """수평 전단 행렬 Sh(k) 를 반환한다.

    Sh(k) = [[1, k],
             [0, 1]]   →  (x, y) ↦ (x + k·y, y)

    Args:
        k: 전단 계수.

    Returns:
        (2, 2) 전단 행렬.
    """
    return np.array([[1.0, k], [0.0, 1.0]])


def unit_circle(n_points: int = 100) -> np.ndarray:
    """단위 원 위의 점들을 생성한다.

    θ = linspace(0, 2π, n),  p(θ) = (cos θ, sin θ)

    Args:
        n_points: 점의 개수 (기본 100, 미션 가이드 기준).

    Returns:
        (2, n_points) 배열. 각 열이 하나의 점이다.
    """
    theta = np.linspace(0, 2 * np.pi, n_points)
    return np.vstack([np.cos(theta), np.sin(theta)])


def make_grid(lim: float = 1.0, n: int = 11) -> np.ndarray:
    """np.meshgrid 로 2D 격자 점 집합을 생성한다.

    Args:
        lim: 격자 범위 [-lim, lim].
        n: 축당 점 개수.

    Returns:
        (2, n*n) 배열.
    """
    xs = np.linspace(-lim, lim, n)
    gx, gy = np.meshgrid(xs, xs)
    return np.vstack([gx.ravel(), gy.ravel()])


def apply_transform(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """점 집합에 선형 변환을 적용한다.

    P' = A · P   (A: (2,2), P: (2,N))

    Args:
        matrix: (2, 2) 변환 행렬.
        points: (2, N) 점 집합.

    Returns:
        (2, N) 변환된 점 집합.
    """
    return matrix @ points


def determinant_2x2(matrix: np.ndarray) -> float:
    """2x2 행렬식을 직접 계산한다.

    det([[a, b], [c, d]]) = a·d − b·c

    Args:
        matrix: (2, 2) 행렬.

    Returns:
        행렬식 값.
    """
    (a, b), (c, d) = matrix
    return float(a * d - b * c)


def polygon_area(points: np.ndarray) -> float:
    """신발끈 공식(Shoelace formula)으로 닫힌 다각형의 면적을 계산한다.

    Area = ½ |Σ_i (x_i · y_{i+1} − x_{i+1} · y_i)|

    Args:
        points: (2, N) 다각형 꼭짓점 (순서대로).

    Returns:
        다각형 면적.
    """
    x, y = points
    return float(0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)))


def verify_determinant_area(matrix: np.ndarray, points: Optional[np.ndarray] = None,
                            tol: float = 0.01) -> Dict[str, float]:
    """|det(A)| 와 변환 전후 면적 비율을 비교한다.

    면적비 = Area(A·Ω) / Area(Ω),   상대 오차 = |면적비 − |det A|| / |det A|

    Args:
        matrix: (2, 2) 변환 행렬.
        points: 기준 도형 (기본: 100점 단위 원).
        tol: 허용 상대 오차 (기본 1%).

    Returns:
        det, area_before, area_after, area_ratio, rel_error, passed 를 담은 dict.
    """
    if points is None:
        points = unit_circle()
    det = determinant_2x2(matrix)
    area_before = polygon_area(points)
    area_after = polygon_area(apply_transform(matrix, points))
    ratio = area_after / area_before
    rel_error = abs(ratio - abs(det)) / abs(det)
    return {
        "det": det,
        "area_before": area_before,
        "area_after": area_after,
        "area_ratio": ratio,
        "rel_error": rel_error,
        "passed": bool(rel_error <= tol),
    }


def plot_transformation(matrix: np.ndarray, title: str, filename: Optional[str] = None,
                        show_grid: bool = True, ax=None):
    """단위 원(및 격자)의 변환 전후를 하나의 Figure 에 겹쳐 그린다.

    변환 전: 파란색 / 변환 후: 빨간색. 기저벡터 e1, e2 의 변환 결과(A의 열벡터)도 화살표로 표시한다.

    Args:
        matrix: (2, 2) 변환 행렬.
        title: 그림 제목.
        filename: 지정 시 outputs/ 에 PNG 로 저장.
        show_grid: True 면 meshgrid 격자 점의 변환도 함께 표시.
        ax: 기존 Axes (없으면 새 Figure 생성).

    Returns:
        (fig, ax, 검증 결과 dict)
    """
    circle = unit_circle()
    transformed = apply_transform(matrix, circle)
    result = verify_determinant_area(matrix, circle)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = ax.figure

    if show_grid:
        grid = make_grid(1.0, 9)
        grid_t = apply_transform(matrix, grid)
        ax.scatter(*grid, s=6, c="tab:blue", alpha=0.25)
        ax.scatter(*grid_t, s=6, c="tab:red", alpha=0.25)

    ax.plot(*circle, color="tab:blue", lw=2, label="before: unit circle")
    ax.plot(*transformed, color="tab:red", lw=2, label="after: A · circle")
    ax.fill(*transformed, color="tab:red", alpha=0.08)
    for col, name in zip(matrix.T, ["A·e1", "A·e2"]):
        ax.annotate("", xy=col, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.5))
        ax.text(col[0] * 1.08, col[1] * 1.08, name, fontsize=9)

    ax.set_title(f"{title}\n det={result['det']:.4f}, area ratio={result['area_ratio']:.4f}, "
                 f"error={result['rel_error'] * 100:.4f}%", fontsize=10)
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_aspect("equal")
    lim = max(2.2, np.abs(transformed).max() * 1.15)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    if filename:
        save_figure(fig, filename)
    return fig, ax, result


# --------------------------------------------------------------------------
# 2. Power Iteration
# --------------------------------------------------------------------------


def power_iteration(matrix: np.ndarray, num_iters: int = 1000, tol: float = 1e-6,
                    v0: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray, int]:
    """Power Iteration 으로 절댓값이 가장 큰 고유값과 대응 고유벡터를 구한다.

    알고리즘
        v_0 : 임의 단위벡터
        w   = A v_t
        v_{t+1} = w / ||w||
        λ_{t+1} = v_{t+1}ᵀ A v_{t+1}        (Rayleigh quotient)
        |λ_{t+1} − λ_t| < tol  그리고  ||v_{t+1} − v_t|| < tol 이면 종료
        (대칭 행렬에서 Rayleigh quotient 는 벡터보다 훨씬 빨리 수렴하므로
         벡터 변화량도 함께 확인해야 고유벡터까지 정확해진다)

    수렴 속도는 |λ2 / λ1| 의 비율에 좌우된다 (작을수록 빠름).

    Args:
        matrix: (n, n) 정방 행렬.
        num_iters: 최대 반복 횟수.
        tol: 고유값·고유벡터 변화량 수렴 기준.
        v0: 초기 벡터 (없으면 시드 고정 난수).

    Returns:
        (eigenvalue, eigenvector(단위벡터), 반복 횟수)
    """
    n = matrix.shape[0]
    if v0 is None:
        rng = np.random.default_rng(42)
        v0 = rng.random(n)
    v = v0 / np.linalg.norm(v0)
    eigval = float(v @ matrix @ v)
    for i in range(1, num_iters + 1):
        w = matrix @ v
        v_new = w / np.linalg.norm(w)
        new_eigval = float(v_new @ matrix @ v_new)
        # 음의 고유값이면 매 반복 부호가 뒤집히므로 ±v 중 가까운 쪽과 비교
        dv = min(np.linalg.norm(v_new - v), np.linalg.norm(v_new + v))
        converged = abs(new_eigval - eigval) < tol and dv < tol
        v, eigval = v_new, new_eigval
        if converged:
            break
    # 부호 정규화: 가장 큰 성분이 양수가 되도록 (고유벡터는 부호가 임의)
    if v[np.argmax(np.abs(v))] < 0:
        v = -v
    return eigval, v, i


def verify_power_iteration(matrix: np.ndarray, tol_pct: float = 5.0, **kwargs) -> Dict:
    """Power Iteration 결과를 np.linalg.eig 와 비교 검증한다.

    ※ np.linalg.eig 는 이 검증 함수에서만 사용한다 (제약 사항).

    상대 오차 = |λ_power − λ_eig| / |λ_eig| × 100 (%)

    Args:
        matrix: (n, n) 정방 행렬.
        tol_pct: 허용 오차 (%).
        **kwargs: power_iteration 에 전달할 인자.

    Returns:
        결과 dict (power/eig 의 고유값·고유벡터, 오차, 통과 여부).
    """
    lam, vec, iters = power_iteration(matrix, **kwargs)

    eigvals, eigvecs = np.linalg.eig(matrix)  # 검증 전용
    idx = int(np.argmax(np.abs(eigvals)))
    lam_ref = float(np.real(eigvals[idx]))
    vec_ref = np.real(eigvecs[:, idx])
    if vec_ref[np.argmax(np.abs(vec_ref))] < 0:
        vec_ref = -vec_ref

    err_pct = abs(lam - lam_ref) / abs(lam_ref) * 100
    vec_err = float(np.linalg.norm(vec - vec_ref))
    return {
        "power_eigval": lam, "power_eigvec": vec, "iterations": iters,
        "eig_eigval": lam_ref, "eig_eigvec": vec_ref,
        "eigval_error_pct": err_pct, "eigvec_error": vec_err,
        "passed": bool(err_pct <= tol_pct),
    }


# --------------------------------------------------------------------------
# 3. SVD 이미지 압축
# --------------------------------------------------------------------------


def load_grayscale_image(path: Optional[Path] = None, size: int = 64) -> np.ndarray:
    """Grayscale 이미지를 불러와 size x size 이하로 맞춘다.

    RGB 이면 Gray = 0.299 R + 0.587 G + 0.114 B 로 변환하고,
    중앙을 정사각형으로 자른 뒤 블록 평균(average pooling)으로 축소한다.

    Args:
        path: 이미지 경로 (기본 data/grace_hopper_64x64.png — matplotlib 공개 샘플 이미지).
        size: 목표 한 변 길이 (64 이하 권장).

    Returns:
        (size, size) float 배열, 값 범위 [0, 1].
    """
    if path is None:
        path = DATA_DIR / "grace_hopper_64x64.png"
    img = plt.imread(str(path)).astype(float)
    if img.max() > 1.0:
        img = img / 255.0
    if img.ndim == 3:
        img = img[..., :3] @ np.array([0.299, 0.587, 0.114])
    h, w = img.shape
    s = min(h, w)
    img = img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    if s > size:
        b = s // size
        img = img[:b * size, :b * size].reshape(size, b, size, b).mean(axis=(1, 3))
    return img


def svd_compress(image: np.ndarray, k: int) -> Tuple[np.ndarray, int]:
    """SVD 로 이미지를 rank-k 근사하여 압축·복원한다.

    X = U Σ Vᵀ,   X_k = U[:, :k] · diag(σ_1..σ_k) · Vᵀ[:k, :]

    k 가 rank 상한 min(m, n) 보다 크면 min(m, n) 으로 잘라낸다
    (64x64 이미지에서 k=100 → 실제 k=64, 완전 복원).

    Args:
        image: (m, n) grayscale 이미지.
        k: 사용할 특이값 개수.

    Returns:
        (복원 이미지 (m, n), 실제 사용한 k)
    """
    U, S, Vt = np.linalg.svd(image, full_matrices=False)
    k_eff = int(min(k, S.size))
    recon = (U[:, :k_eff] * S[:k_eff]) @ Vt[:k_eff, :]
    return np.clip(recon, 0.0, 1.0), k_eff


def compression_stats(shape: Tuple[int, int], k: int, original: np.ndarray,
                      recon: np.ndarray) -> Dict[str, float]:
    """압축률과 복원 오차를 계산한다.

    저장량(rank-k) = k·(m + n + 1),  원본 = m·n
    상대 오차 = ||X − X_k||_F / ||X||_F

    Args:
        shape: 이미지 shape (m, n).
        k: 실제 사용한 k.
        original: 원본 이미지.
        recon: 복원 이미지.

    Returns:
        storage_ratio, rel_error, psnr 를 담은 dict.
    """
    m, n = shape
    mse = float(np.mean((original - recon) ** 2))
    return {
        "storage_ratio": k * (m + n + 1) / (m * n),
        "rel_error": float(np.linalg.norm(original - recon) / np.linalg.norm(original)),
        "psnr": float("inf") if mse < 1e-20 else float(10 * np.log10(1.0 / mse)),
    }


def plot_svd_compression(image: np.ndarray, ks: Iterable[int] = (10, 50, 100),
                         filename: Optional[str] = "svd_compression.png"):
    """원본과 k 별 SVD 복원 결과를 하나의 Figure 에 비교 출력한다.

    Args:
        image: (m, n) grayscale 이미지.
        ks: 비교할 k 값들 (기본 10, 50, 100).
        filename: 저장 파일명.

    Returns:
        (fig, k별 통계 dict 리스트)
    """
    ks = list(ks)
    fig, axes = plt.subplots(1, len(ks) + 2, figsize=(4 * (len(ks) + 2), 4.2))
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"Original {image.shape[0]}x{image.shape[1]}")
    stats = []
    for ax, k in zip(axes[1:], ks):
        recon, k_eff = svd_compress(image, k)
        st = compression_stats(image.shape, k_eff, image, recon)
        st.update({"k": k, "k_eff": k_eff})
        stats.append(st)
        ax.imshow(recon, cmap="gray", vmin=0, vmax=1)
        label = f"k={k}" if k == k_eff else f"k={k} (→{k_eff}, full rank)"
        ax.set_title(f"{label}\nrel.err={st['rel_error']:.4f}, "
                     f"storage={st['storage_ratio'] * 100:.0f}%", fontsize=10)
    for ax in axes[:-1]:
        ax.axis("off")

    S = np.linalg.svd(image, compute_uv=False)
    ax = axes[-1]
    ax.semilogy(np.arange(1, S.size + 1), S, "o-", ms=3)
    for k in ks:
        ax.axvline(min(k, S.size), ls="--", color="gray", lw=0.8)
    ax.set_title("Singular values σ_i (log)")
    ax.set_xlabel("i")
    ax.grid(alpha=0.3)

    fig.suptitle("SVD image compression: X_k = Σ_{i≤k} σ_i u_i v_iᵀ")
    if filename:
        save_figure(fig, filename)
    return fig, stats


# --------------------------------------------------------------------------
# 실행 진입점
# --------------------------------------------------------------------------


def main() -> None:
    """선형대수 실험 전체를 실행하고 결과를 출력·저장한다."""
    set_seed(42)
    print("=" * 60)
    print("[1] 행렬 변환 + 행렬식/면적비 검증 (허용 오차 1%)")
    transforms = [
        (rotation_matrix(np.pi / 4), "Rotation R(π/4)", "transform_rotation.png"),
        (scaling_matrix(2, 0.5), "Scaling S(2, 0.5)", "transform_scaling.png"),
        (shear_matrix(1.0), "Shear Sh(1.0)", "transform_shear.png"),
        # 세 변환 모두 det=1 이므로, det≠1 인 일반 행렬로도 면적 관계를 확인한다
        (np.array([[2.0, 1.0], [0.5, 1.5]]), "General A=[[2,1],[0.5,1.5]]",
         "transform_general.png"),
    ]
    for A, title, fname in transforms:
        _, _, r = plot_transformation(A, title, fname)
        print(f"  {title:18s} det={r['det']:.4f}  면적비={r['area_ratio']:.4f}  "
              f"오차={r['rel_error'] * 100:.6f}%  → {'통과' if r['passed'] else '실패'}")

    # 세 변환을 한 장에 모은 요약 그림
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    for ax, (A, title, _) in zip(axes, transforms[:3]):
        plot_transformation(A, title, ax=ax)
    save_figure(fig, "transform_all.png")

    print("\n[2] Power Iteration vs np.linalg.eig (허용 오차 5%)")
    for A in (np.array([[4.0, 1.0], [1.0, 3.0]]),
              np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]])):
        r = verify_power_iteration(A, tol=1e-6)
        print(f"  A = {A.tolist()}")
        print(f"    Power Iteration (수렴 {r['iterations']}회, tol=1e-6): "
              f"λ={r['power_eigval']:.4f}, v={np.round(r['power_eigvec'], 4)}")
        print(f"    np.linalg.eig                       : "
              f"λ={r['eig_eigval']:.4f}, v={np.round(r['eig_eigvec'], 4)}")
        print(f"    오차: {r['eigval_error_pct']:.6f}% → {'검증 완료' if r['passed'] else '실패'}")

    print("\n[3] SVD 이미지 압축 (k = 10, 50, 100)")
    img = load_grayscale_image()
    _, stats = plot_svd_compression(img)
    for st in stats:
        print(f"  k={st['k']:3d} (실제 {st['k_eff']:2d})  상대오차={st['rel_error']:.4f}  "
              f"PSNR={st['psnr']:.2f}dB  저장량={st['storage_ratio'] * 100:.1f}%")


if __name__ == "__main__":
    main()
