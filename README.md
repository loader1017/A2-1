# AI가 어떻게 학습하는지 수학으로 직접 풀어보기

> 코디세이 AI/SW 심화 미션 · AI 수학 — 선형대수 · 미적분 · 역전파 · 최적화 · 확률/통계

## 1. 프로젝트 개요

AI 모델의 학습 과정을 떠받치는 수학을 **NumPy로 직접 계산·구현**하고, **Matplotlib으로 시각화**하는 프로젝트입니다.

| 영역 | 내용 | 결과물 |
|---|---|---|
| 선형대수 | 회전·스케일·전단 변환 시각화, 행렬식 = 면적 변화율 검증, Power Iteration, SVD 이미지 압축 | `src/linear_algebra.py` |
| 미적분 | 중심차분 수치 미분, Gradient 화살표 + 등고선 직교성 확인 | `src/calculus.py` |
| 역전파 | 2층 신경망 순전파/역전파 수식 유도, 고정 예제 손계산, NumPy 검증 | `notebooks/backprop_derivation.ipynb` |
| 최적화 | `VanillaGD`, `Momentum` 클래스, 학습률/모멘텀 실험, 수렴 경로 시각화 | `src/optimizer.py` |
| 확률/통계 | 정규·베르누이 분포 시각화, Softmax, MSE·CE ↔ MLE 수식 유도 | `notebooks/probability_loss.ipynb`, `src/probability.py` |

보너스 과제(Adam, Newton Method, 정보 이론)는 범위에서 제외했습니다.

> 📘 수학을 몰라도 이해할 수 있는 비유 중심 설명은 [`EASY_GUIDE.md`](EASY_GUIDE.md), 동료평가용 상세 설명과 예상 질문은 [`PEER_REVIEW_GUIDE.md`](PEER_REVIEW_GUIDE.md)에 있습니다.

## 2. 디렉토리 구조

```
.
├── README.md
├── requirements.txt
├── data/
│   └── grace_hopper_64x64.png        # SVD 실험용 64x64 Grayscale 이미지 (matplotlib 공개 샘플 이미지를 축소)
├── src/
│   ├── __init__.py
│   ├── utils.py                      # 시드 고정(42), outputs/ 저장 유틸
│   ├── linear_algebra.py             # 행렬 변환 시각화 · Power Iteration · SVD 압축
│   ├── calculus.py                   # 중심차분 수치 미분 · Gradient 시각화
│   ├── optimizer.py                  # VanillaGD · Momentum · 수렴 경로 시각화
│   └── probability.py                # 분포 PDF/PMF · Softmax · MSE/BCE/CCE · NLL
├── notebooks/
│   ├── backprop_derivation.ipynb     # 역전파 유도 + 손계산 + NumPy 검증 (실행 결과 포함)
│   └── probability_loss.ipynb        # 분포 시각화 + Softmax + MSE/CE–MLE 유도 (실행 결과 포함)
├── scripts/
│   └── run_all.py                    # 전체 실험 일괄 실행
├── tests/
│   └── test_requirements.py          # 기능 요구사항 수치 기준 자동 검증 (15개)
└── outputs/                          # 모든 시각화 결과 PNG (19개)
```

## 3. 실행 방법

### 3.1 환경 준비 (Python 3.8 이상)

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

### 3.2 실행

모든 모듈 실험을 실행하고 `outputs/`에 PNG를 저장합니다.

```bash
python scripts/run_all.py
```

노트북 2개도 함께 실행해 결과를 갱신하려면 다음을 실행합니다.

```bash
python scripts/run_all.py --notebooks
```

모듈을 하나씩 실행할 수도 있습니다. 프로젝트 루트에서 `-m` 옵션으로 실행합니다.

```bash
python -m src.linear_algebra
```

```bash
python -m src.calculus
```

```bash
python -m src.optimizer
```

```bash
python -m src.probability
```

노트북은 Jupyter에서 열어 위에서부터 실행합니다. 저장소의 노트북에는 실행 결과가 이미 들어 있습니다.

```bash
jupyter notebook notebooks/
```

### 3.3 테스트

```bash
python -m pytest -q
```

pytest가 없으면 `python tests/test_requirements.py`로도 실행할 수 있습니다.

## 4. 기능 요구사항 체크리스트

| # | 요구사항 | 기준 | 결과 | 위치 |
|---|---|---|---|---|
| 1-1 | 단위 원에 회전 R(θ) 적용, 전후 겹쳐 출력 | — | ✅ θ=π/4 | `outputs/transform_rotation.png` |
| 1-2 | 스케일링 S(2, 0.5) → 타원 | — | ✅ | `outputs/transform_scaling.png` |
| 1-3 | 전단 Sh(k) → 기울어진 형태 | — | ✅ k=1.0 | `outputs/transform_shear.png` |
| 1-4 | det(A)와 변환 후 면적비 비교 | 오차 ≤ 1% | ✅ 오차 0.000000% (4개 행렬) | `verify_determinant_area()` |
| 1-5 | Power Iteration으로 최대 고유값 계산 | — | ✅ λ=4.6180 (16회 수렴) | `power_iteration()` |
| 1-6 | np.linalg.eig와 비교 | 오차 ≤ 5% | ✅ 오차 < 1e-6 % | `verify_power_iteration()` |
| 1-7 | SVD 압축, k=10·50·100 복원 비교 | 한 Figure | ✅ | `outputs/svd_compression.png` |
| 2-1 | f(x)=x², x=3 수치 미분 vs 6 | 오차 ≤ 1e-4 | ✅ 오차 3.9e-11 | `verify_derivative()` |
| 2-2 | f(x,y)=x²+y² 등고선 | — | ✅ | `outputs/gradient_field.png` |
| 2-3 | 여러 점에서 Gradient 화살표 | — | ✅ 26개 점 | 〃 |
| 2-4 | Gradient ⟂ 등고선 확인 | 시각적 | ✅ 실제 등고선 접선과의 각도 89.2°~89.9° | 〃 |
| 3-1 | 2층 신경망 순전파 수식 | — | ✅ | 역전파 노트북 §1 |
| 3-2 | 연쇄 법칙 역전파 단계별 유도 | — | ✅ | 역전파 노트북 §2 |
| 3-3 | 고정 예제 순전파 손계산 | — | ✅ | 역전파 노트북 §3 |
| 3-4 | z1, a1, z2, y_pred 기록 | — | ✅ | 역전파 노트북 §3 표 |
| 3-5 | ∂L/∂y_pred, ∂L/∂z2, ∂L/∂W2, ∂L/∂a1, ∂L/∂z1, ∂L/∂W1 유도 | 전부 | ✅ (+ ∂L/∂b1, ∂L/∂b2) | 역전파 노트북 §2, §4 |
| 3-6 | 모든 단계의 shape 표기 | — | ✅ | 역전파 노트북 §0~§5 |
| 3-7 | NumPy 결과와 손계산 일치 | 소수점 4자리 | ✅ 13개 항목 모두 일치, gradient check 상대 오차 < 1e-10 | 역전파 노트북 §6, §7 |
| 4-1 | Vanilla GD를 x²+y²에 적용 | — | ✅ | `VanillaGD` |
| 4-2 | lr=0.1, 100회 후 반경 0.1 이내 | ‖θ‖ < 0.1 | ✅ ‖θ‖ = 1.4e-9 | `outputs/gd_vanilla_lr0.1.png` |
| 4-3 | 수렴 경로를 등고선 위 점선으로 | — | ✅ | 모든 경로 그림 |
| 4-4 | lr ≥ 0.5에서 발산 확인 | 그래프 | ✅ (아래 6.2 참고) | `outputs/gd_learning_rates.png`, `outputs/gd_divergence_curve.png` |
| 4-5 | Momentum(β=0.9) 구현 후 GD와 비교 | — | ✅ | `Momentum` |
| 4-6 | 두 옵티마이저 경로를 한 Figure에 | — | ✅ | `outputs/momentum_vs_gd_quadratic.png` |
| 4-7 | x²+10y²에서 Momentum의 이점 확인 | — | ✅ | `outputs/momentum_vs_gd_elliptic.png`, `outputs/lr_sweep_elliptic.png` |
| 5-1 | N(0,1), N(2,0.5) PDF를 한 Figure에 | — | ✅ | `outputs/normal_pdf.png` |
| 5-2 | B(0.3), B(0.7) PMF 막대그래프를 한 Figure에 | — | ✅ | `outputs/bernoulli_pmf.png` |
| 5-3 | Softmax 출력 합과 1.0의 차이 | ≤ 1e-6 | ✅ 최대 1.1e-16, logit 1000에서도 안정 | `softmax()` |
| 5-4 | MSE 최소화 = 정규분포 MLE 유도 | 수식 | ✅ + 수치 확인 | 확률 노트북 §4 |
| 5-5 | CE 최소화 = 베르누이/카테고리 MLE 유도 | 수식 | ✅ + 수치 확인 | 확률 노트북 §5 |

## 5. 주요 결과 요약

### 5.1 선형대수 — 행렬 변환과 분해

![transforms](outputs/transform_all.png)

```
[1] 행렬 변환 + 행렬식/면적비 검증 (허용 오차 1%)
  Rotation R(π/4)              det=1.0000  면적비=1.0000  오차=0.000000%  → 통과
  Scaling S(2, 0.5)            det=1.0000  면적비=1.0000  오차=0.000000%  → 통과
  Shear Sh(1.0)                det=1.0000  면적비=1.0000  오차=0.000000%  → 통과
  General A=[[2,1],[0.5,1.5]]  det=2.5000  면적비=2.5000  오차=0.000000%  → 통과
```

- 면적은 **신발끈 공식**으로 계산했습니다(100각형 단위 원). 선형 변환은 다각형을 다각형으로 보내고 모든 면적을 정확히 |det A|배 하므로 오차가 0입니다.
- 세 기본 변환은 모두 det=1(면적 보존)이라서, det≠1인 일반 행렬(det=2.5)로도 따로 검증했습니다.

```
[Power Iteration vs np.linalg.eig]  A = [[4, 1], [1, 3]]
  Power Iteration (수렴 16회, tol=1e-6): λ=4.6180, v=[0.8507 0.5257]
  np.linalg.eig                       : λ=4.6180, v=[0.8507 0.5257]
  오차: 0.000000% (5% 이내) → 검증 완료
```

- 수렴 판정에는 **고유값 변화량과 고유벡터 변화량을 모두** 사용합니다. 대칭 행렬에서는 Rayleigh quotient가 벡터보다 훨씬 빨리 수렴하기 때문에, 고유값만 보고 멈추면 고유벡터가 덜 수렴한 상태(소수점 3자리에서 차이)로 끝납니다.
- `np.linalg.eig`는 `verify_power_iteration()`의 검증 코드에서만 호출합니다.

![svd](outputs/svd_compression.png)

| k | 상대 오차 ‖X−X_k‖/‖X‖ | PSNR | 저장량 k(m+n+1)/(mn) |
|---|---|---|---|
| 10 | 0.1681 | 23.3 dB | 31.5 % |
| 50 | 0.0061 | 52.0 dB | 157.5 % |
| 100 → 64 | 0.0000 | ∞ (완전 복원) | 201.6 % |

- 특이값이 빠르게 감소하므로(오른쪽 그래프) 앞쪽 몇 개의 σ만으로도 이미지의 대부분을 표현할 수 있습니다. 이것이 SVD 압축의 원리입니다(Eckart–Young 정리).

### 5.2 미적분 — Gradient 시각화

```
f(x)=x², x=3: 수치 미분 = 6.0000000000, 해석적 미분 = 6, 오차 = 3.9e-11 (≤ 1e-4 ✓)
26개 점에서 ∇f 와 실제 등고선 접선 사이 각도 = 89.16° ~ 89.94°
```

| Gradient ⟂ 등고선 | 차분 방식별 오차 |
|---|---|
| ![grad](outputs/gradient_field.png) | ![err](outputs/derivative_error.png) |

- 접선은 Gradient에서 거꾸로 만든 것이 아닙니다. **matplotlib이 계산한 실제 등고선 꼭짓점**에서 추출했으므로 독립적인 검증입니다. 90°에서 조금 벗어나는 것은 등고선을 격자로 근사한 데서 생기는 오차입니다.
- 중심차분의 오차는 O(h²)로, 전진차분의 O(h)보다 훨씬 작습니다. 다만 h가 너무 작으면 부동소수점 반올림 오차가 다시 커집니다.

### 5.3 역전파 — 2층 신경망 (x=[1,0], y_true=1, Sigmoid + BCE)

```
순전파 (shape 명시)                         역전파
  z1     (2,)   = [0.1000, 0.3000]            dL/dy_pred  ()     = -1.5449
  a1     (2,)   = [0.5250, 0.5744]            dL/dz2      ()     = -0.3527   ← 체크포인트 (= ŷ − y)
  z2     ()     = 0.6072                      dL/dW2      (2,)   = [-0.1852, -0.2026]
  y_pred ()     = 0.6473                      dL/da1      (2,)   = [-0.1764, -0.2116]
  L      ()     = 0.4350                      dL/dz1      (2,)   = [-0.0440, -0.0517]   ← 체크포인트
                                              dL/dW1      (2,2)  = [[-0.0440, 0], [-0.0517, 0]]
NumPy 검증: 손계산 13개 항목이 모두 소수점 4자리까지 일치 ✅
Gradient check(중심차분): 상대 오차 < 1e-10 ✅
```

### 5.4 최적화 — 경사하강법

| 학습률의 영향 | x²+y²: GD vs Momentum |
|---|---|
| ![lr](outputs/gd_learning_rates.png) | ![mq](outputs/momentum_vs_gd_quadratic.png) |

![me](outputs/momentum_vs_gd_elliptic.png)

| 함수 | lr | Vanilla GD 100회 후 ‖θ‖ | Momentum(β=0.9) 100회 후 ‖θ‖ |
|---|---|---|---|
| x²+y² | 0.1 | **1.4e-9** | 0.020 (진동하며 수렴) |
| x²+10y² | 0.01 | 0.663 (반경 0.1 미도달) | **0.026** |
| x²+10y² | 0.05 | **1.3e-4** | 0.020 |
| x²+10y² | 0.15 | 1.3e6 (**발산**) | **0.060** |
| x²+10y², 100회 후 반경 0.1 안에 들어가는 lr 범위 | — | 0.020 ~ 0.098 | **0.0015 ~ 0.172** |

![sweep](outputs/lr_sweep_elliptic.png)

**해석**
- Momentum의 이점은 **"평탄한 방향의 가속"**과 **"넓은 안정 구간"**입니다. 작은 lr(0.01)에서 GD는 완만한 x축을 따라 `x ← 0.98x`로 아주 느리게 움직입니다. Momentum은 같은 방향의 기울기가 쌓이면서 유효 스텝이 최대 1/(1−β)=10배가 되어, 100회 안에 수렴합니다. 또 GD는 lr<0.1에서만 안정하지만 Momentum은 lr<0.19까지 안정합니다(lr=0.15 비교). 그 결과 100회 안에 수렴하는 lr 구간이 GD보다 약 4배 넓습니다. 학습률을 정밀하게 맞추지 않아도 된다는 점이 실전에서의 이점입니다.
- 반면 **이미 잘 조정된 lr**(x²+y²에서 lr=0.1, x²+10y²에서 lr=0.05)에서는 β=0.9가 과도한 관성을 만들어 최적점을 지나쳤다 돌아오는 진동이 생깁니다. 그래서 100회 후 거리는 오히려 GD가 더 작습니다. 이 결과는 숨기지 않고 그대로 보고합니다. 미션 PDF의 "옵티마이저 비교 예시"는 정답이 아닌 참고 예시라서, 실제 실험값을 우선했습니다.

### 5.5 확률/통계 — 손실 함수의 수학적 기반

| 정규분포 PDF | 베르누이 PMF |
|---|---|
| ![n](outputs/normal_pdf.png) | ![b](outputs/bernoulli_pmf.png) |

![nll](outputs/loss_vs_nll.png)

- **MSE = 가우시안 NLL × (2σ²/n) + 상수**이므로 argmin이 같습니다. 선형 회귀 격자 탐색에서 argmin MSE = argmax 우도 = 닫힌 해 w = 2.031로 확인했습니다.
- **BCE = 베르누이 NLL**(완전히 같은 식)이고, **CCE = 카테고리 NLL**이며, K=2이면 CCE가 BCE로 환원됩니다. 동전 데이터에서 argmin BCE = argmax 우도 = 표본 평균 0.332로 확인했습니다.
- Softmax + CE의 기울기 ∂L/∂z = p̂ − y를 수치 미분으로 확인했습니다. 역전파 노트북의 체크포인트 ∂L/∂z2 = ŷ − y와 같은 결과입니다.

## 6. 과제 해석 메모 (PDF 내용 중 보완한 부분)

1. **SVD k=100 vs 64×64 이미지**: 데이터셋 가이드는 "64x64 이하 Grayscale"이지만, 64×64 행렬의 rank는 최대 64라서 k=100은 수학적으로 불가능합니다. `svd_compress()`는 k를 min(m, n)=64로 자동으로 잘라내고, 그림 제목에 `k=100 (→64, full rank)`로 표시합니다. 이때는 완전 복원이 됩니다.
2. **"lr=0.5 이상에서 발산"**: f=x²+y²에서 GD 업데이트는 `x ← (1−2·lr)x`입니다. 그래서 lr=0.5이면 **1 step에 정확히 원점에 도달**하고, lr=1.0이면 ±5 사이를 영원히 진동하며, lr>1에서 발산합니다. 문구가 뜻하는 "큰 학습률은 발산한다"를 보여주기 위해 다음을 모두 그래프로 제시했습니다.
   - x²+y²에서 lr = 0.1 / 0.5 / 0.9 / 1.0 / 1.1
   - **x²+10y²에서 lr=0.5**: 안정 조건 lr<0.1을 넘어 y가 매 스텝 −9배가 되며 발산합니다.
3. **y_true 값 누락**: PDF 본문의 `정답: y_true =` 값이 비어 있습니다. 결과 예시("역전파 (y_true=1, BCE Loss)")에 따라 **y_true = 1**을 사용했습니다.
4. **예시 수치와의 차이**(예시는 참고용)
   - z2: 예시의 0.6071은 반올림한 a1로 계산한 값입니다. 반올림하지 않으면 0.607155 → **0.6072**입니다.
   - ∂L/∂z1의 두 번째 성분: 예시의 −0.0513은 오기로 보입니다. −0.211625 × 0.244458 = **−0.0517**이며, 수치 미분으로도 확인했습니다.
5. **N(2, 0.5) 표기**: 표준 표기 N(μ, σ²)를 따라 **분산 0.5**(σ≈0.707)로 해석했습니다. 범례에 μ, σ², σ를 모두 표시합니다.
6. **이미지 출처**: `data/grace_hopper_64x64.png`는 matplotlib에 포함된 공개(public domain) 샘플 이미지 `grace_hopper.jpg`를 흑백으로 바꾸고 중앙을 잘라 64×64로 블록 평균 축소한 것입니다. `load_grayscale_image(path)`에 다른 이미지 경로를 넘길 수도 있습니다.

## 7. 제약 사항 준수

- **NumPy**로 모든 수학 계산을 했고, **Matplotlib**은 시각화에만 사용했습니다. Seaborn은 허용 목록에 있어 `requirements.txt`에 명시했지만 실제로는 쓰지 않았습니다.
- `np.linalg.eig`는 `verify_power_iteration()`(검증)에서만 사용하고, 고유값 계산에는 쓰지 않았습니다.
- PyTorch·TensorFlow·JAX 같은 자동 미분 라이브러리와 scikit-learn은 사용하지 않았습니다. 역전파는 손으로 유도한 수식으로 구현했습니다.
- 재현성을 위해 `np.random.seed(42)`로 시드를 고정했습니다(`src/utils.set_seed`, 각 노트북 첫 셀).
- 모든 시각화 결과는 `outputs/`에 PNG로 저장됩니다.
- 모든 클래스와 함수에 Docstring을 작성했고(노트북 안의 함수 포함), 수식은 Docstring·주석·Markdown(LaTeX)에 적었습니다.
- `requirements.txt`에 사용 라이브러리와 최소 버전을 명시했습니다. 검증한 환경은 Python 3.13, NumPy 2.x, Matplotlib 3.11입니다.

## 8. 과제 목표 — 스스로 설명하기

- **행렬 곱셈과 공간 변형**: A·p는 기저벡터 e1, e2를 A의 열벡터로 옮기고, 나머지 점은 그 선형 결합으로 따라갑니다. 단위 정사각형은 두 열벡터가 만드는 평행사변형이 되며, 그 넓이가 |det A|입니다. 그래서 모든 도형의 면적이 |det A|배가 되고, det<0이면 방향이 뒤집히며, det=0이면 공간이 찌그러져 역행렬이 없습니다.
- **고유값·고유벡터, SVD**: 고유벡터는 변환 후에도 방향이 바뀌지 않는 축이고, 고유값은 그 축 방향의 배율입니다. Power Iteration은 A를 반복해서 곱하면 가장 큰 |λ| 방향 성분만 살아남는 성질을 이용합니다. SVD는 행렬을 "회전 → 축별 스케일(σ) → 회전"으로 분해하며, 큰 σ 몇 개만 남기면 최소 오차로 저랭크 근사(압축)를 얻습니다.
- **연쇄 법칙과 역전파**: 계산 그래프를 거꾸로 따라가며 국소 미분을 곱합니다. 선형층은 "상류 기울기 ⊗ 입력", 활성화는 "상류 기울기 ⊙ σ'(z)", Sigmoid+BCE 출력층은 "ŷ − y"입니다.
- **MSE vs CE의 확률적 의미**: MSE는 "잡음이 가우시안"이라는 가정의 NLL이고 회귀에 맞습니다. CE는 "레이블이 베르누이/카테고리 분포"라는 가정의 NLL이고 분류에 맞습니다.
- **Learning Rate와 Momentum**: 이차 함수에서 lr<1/c_max(가장 가파른 곡률)이어야 수렴합니다. 이 한계 근처에서는 지그재그가 생기고, 넘으면 발산합니다. Momentum은 일관된 방향을 가속하고 진동하는 방향을 상쇄하며 안정 구간을 넓힙니다. 다만 β가 너무 크면 관성 때문에 최적점 근처에서 진동합니다.
