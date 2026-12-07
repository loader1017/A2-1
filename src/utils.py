"""공통 유틸리티: 시드 고정, 출력 디렉토리 관리, Figure 저장."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없는 환경에서도 PNG 저장이 가능하도록 비대화형 백엔드 사용
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DATA_DIR = PROJECT_ROOT / "data"


def set_seed(seed: int = SEED) -> None:
    """재현성을 위해 NumPy 전역 난수 시드를 고정한다.

    Args:
        seed: 고정할 시드 값 (기본 42).
    """
    np.random.seed(seed)


def save_figure(fig, filename: str, output_dir: Path = OUTPUT_DIR) -> Path:
    """Figure를 outputs/ 디렉토리에 PNG로 저장하고 닫는다.

    Args:
        fig: 저장할 matplotlib Figure.
        filename: 파일 이름 (예: "rotation.png").
        output_dir: 저장 디렉토리 (기본 outputs/).

    Returns:
        저장된 파일 경로.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path
