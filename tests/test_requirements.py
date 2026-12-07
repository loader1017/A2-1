"""미션 기능 요구사항의 수치 기준을 자동 검증하는 테스트.

실행:  python -m pytest -q   (또는 python tests/test_requirements.py)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import calculus as calc  # noqa: E402
from src import linear_algebra as la  # noqa: E402
from src import optimizer as opt  # noqa: E402
from src import probability as prob  # noqa: E402


# ---------------- 1. 선형대수 ----------------
def test_det_matches_area_ratio_within_1pct():
    """회전·스케일·전단·일반 행렬에서 |det| 와 면적비의 오차가 1% 이내인지 확인한다."""
    for A in (la.rotation_matrix(np.pi / 3), la.scaling_matrix(2, 0.5), la.shear_matrix(1.5),
              np.array([[2.0, 1.0], [0.5, 1.5]]), np.array([[0.0, -3.0], [1.0, 0.0]])):
        r = la.verify_determinant_area(A)
        assert r["passed"] and r["rel_error"] < 0.01


def test_transform_shapes():
    """S(2,0.5) 적용 후 단위 원이 가로 2, 세로 0.5 반지름의 타원이 되는지 확인한다."""
    out = la.apply_transform(la.scaling_matrix(2, 0.5), la.unit_circle())
    assert np.isclose(out[0].max(), 2.0) and np.isclose(out[1].max(), 0.5, atol=1e-3)


def test_power_iteration_within_5pct():
    """Power Iteration 최대 고유값이 np.linalg.eig 대비 5% 이내인지 확인한다."""
    rng = np.random.default_rng(42)
    M = rng.random((4, 4))
    for A in (np.array([[4.0, 1.0], [1.0, 3.0]]), M + M.T):
        r = la.verify_power_iteration(A)
        assert r["passed"]
        assert r["eigvec_error"] < 1e-3


def test_power_iteration_example_values():
    """PDF 예시 행렬의 결과(λ=4.6180, v=[0.8507, 0.5257])를 재현하는지 확인한다."""
    lam, v, _ = la.power_iteration(np.array([[4.0, 1.0], [1.0, 3.0]]))
    assert np.isclose(lam, 4.6180, atol=1e-4)
    assert np.allclose(v, [0.8507, 0.5257], atol=1e-4)


def test_svd_compression():
    """k 가 클수록 오차가 줄고, k ≥ rank 이면 완전 복원되는지 확인한다."""
    img = la.load_grayscale_image()
    assert img.shape == (64, 64)
    errs = []
    for k in (10, 50, 100):
        rec, k_eff = la.svd_compress(img, k)
        errs.append(np.linalg.norm(img - rec))
    assert errs[0] > errs[1] > errs[2] and errs[2] < 1e-8 and k_eff == 64


# ---------------- 2. 미적분 ----------------
def test_numerical_derivative_x_squared():
    """f(x)=x², x=3 수치 미분이 6 과 1e-4 이내인지 확인한다."""
    r = calc.verify_derivative()
    assert r["passed"] and abs(r["numeric"] - 6.0) < 1e-4


def test_numerical_gradient_matches_analytic():
    """x²+y² 의 수치 Gradient 가 해석적 Gradient (2x, 2y) 와 같은지 확인한다."""
    for p in np.random.default_rng(0).uniform(-3, 3, (10, 2)):
        assert np.allclose(calc.numerical_gradient(calc.bowl, p), calc.bowl_gradient(p), atol=1e-6)


def test_gradient_perpendicular_to_contour():
    """Gradient 와 실제 등고선 접선이 거의 수직(|cos| < 0.05)인지 확인한다."""
    _, cos = calc.plot_gradient_field(filename=None)
    assert np.abs(cos).max() < 0.05


# ---------------- 4. 최적화 ----------------
def test_vanilla_gd_converges_within_radius():
    """lr=0.1, 100회 후 원점 반경 0.1 이내인지 확인한다."""
    path = opt.optimize(opt.quadratic_grad, opt.VanillaGD(0.1), (5, 5), 100)
    assert np.linalg.norm(path[-1]) < 0.1 and len(path) == 101


def test_large_lr_diverges():
    """lr ≥ 0.5 에서 발산하는 사례 (x²+10y² lr=0.5, x²+y² lr=1.1) 를 확인한다."""
    p1 = opt.optimize(opt.elliptic_grad, opt.VanillaGD(0.5), (5, 5), 20)
    p2 = opt.optimize(opt.quadratic_grad, opt.VanillaGD(1.1), (5, 5), 20)
    assert np.linalg.norm(p1[-1]) > 1e3 and np.linalg.norm(p2[-1]) > np.linalg.norm(p2[0])


def test_momentum_update_rule():
    """Momentum 한 스텝이 v=βv+g, θ=θ−ηv 공식과 같은지 확인한다."""
    m = opt.Momentum(lr=0.1, beta=0.9)
    p = np.array([1.0, 1.0])
    p1 = m.step(p, np.array([2.0, 2.0]))
    p2 = m.step(p1, np.array([1.0, 1.0]))
    assert np.allclose(p1, [0.8, 0.8])
    assert np.allclose(p2, p1 - 0.1 * (0.9 * 2.0 + 1.0))


def test_momentum_beats_gd_on_elliptic_small_lr():
    """x²+10y², lr=0.01 에서 Momentum 이 Vanilla GD 보다 원점에 가까운지 확인한다."""
    g = opt.optimize(opt.elliptic_grad, opt.VanillaGD(0.01), (5, 5), 100)
    m = opt.optimize(opt.elliptic_grad, opt.Momentum(0.01, 0.9), (5, 5), 100)
    assert np.linalg.norm(m[-1]) < 0.1 < np.linalg.norm(g[-1])


# ---------------- 5. 확률/통계 ----------------
def test_softmax_sums_to_one():
    """Softmax 출력 합이 1 과 1e-6 이내인지, 큰 logit 에서도 안정한지 확인한다."""
    for z in (np.array([2.0, 1.0, 0.1]), np.array([1000.0, 1001.0]),
              np.random.default_rng(1).normal(size=(8, 5)) * 50):
        r = prob.verify_softmax(z)
        assert r["passed"] and np.all(np.isfinite(r["probs"]))


def test_distributions_normalized():
    """정규 PDF 적분이 1, 베르누이 PMF 합이 1 인지 확인한다."""
    x = np.linspace(-15, 15, 300001)
    for mu, var in ((0, 1), (2, 0.5)):
        assert abs(np.sum(prob.normal_pdf(x, mu, var)) * (x[1] - x[0]) - 1) < 1e-6
    for p in (0.3, 0.7):
        assert np.isclose(prob.bernoulli_pmf(np.array([0, 1]), p).sum(), 1.0)


def test_loss_equals_nll():
    """MSE ↔ 가우시안 NLL, BCE ↔ 베르누이 NLL 관계식을 확인한다."""
    rng = np.random.default_rng(2)
    y, yh = rng.normal(size=30), rng.normal(size=30)
    assert np.isclose(prob.gaussian_nll(y, yh), 0.5 * prob.mse(y, yh) + 0.5 * np.log(2 * np.pi))
    yb, pb = rng.integers(0, 2, 30).astype(float), rng.uniform(0.05, 0.95, 30)
    assert np.isclose(prob.binary_cross_entropy(yb, pb), prob.bernoulli_nll(yb, pb))


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\n{len(tests)} tests passed")
