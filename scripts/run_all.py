"""모든 모듈 실험을 순서대로 실행하고 outputs/ 에 PNG 를 저장한다.

실행:  python scripts/run_all.py
노트북까지 실행하려면:  python scripts/run_all.py --notebooks
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import calculus, linear_algebra, optimizer, probability  # noqa: E402


def main() -> None:
    """네 모듈의 main() 을 실행하고, 옵션에 따라 노트북도 실행한다."""
    for module in (linear_algebra, calculus, optimizer, probability):
        print(f"\n######## {module.__name__} ########")
        module.main()

    if "--notebooks" in sys.argv:
        for nb in ("backprop_derivation.ipynb", "probability_loss.ipynb"):
            print(f"\n######## notebooks/{nb} ########")
            subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
                            "--execute", "--inplace", str(ROOT / "notebooks" / nb)], check=True)

    pngs = sorted(p.name for p in (ROOT / "outputs").glob("*.png"))
    print(f"\n출력 PNG {len(pngs)}개 → outputs/")
    for name in pngs:
        print("  -", name)


if __name__ == "__main__":
    main()
