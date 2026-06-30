from __future__ import annotations

import json
import re
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "data" / "predist_dataset"
NOTEBOOK_PATH = BASE_DIR / "predist_dataset_csv_preview.ipynb"


def natural_key(path: Path) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.as_posix())]


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def main() -> None:
    csv_files = sorted(DATASET_DIR.rglob("*.csv"), key=natural_key)

    cells: list[dict] = [
        md_cell(
            "# PreDist Dataset CSV Preview\n\n"
            "이 노트북은 데이터셋 내부의 모든 CSV 파일을 순서대로 확인하기 위한 미리보기 노트북입니다.\n"
            "- 각 파일마다 `pd.read_csv(...)`로 로드합니다.\n"
            "- `head(10)`, `info()`, `describe()`, `dtypes`, `type()`를 확인합니다.\n"
            "- `faults.csv` 파일은 `Fault label` 기준 빈도표와 차트 셀을 추가합니다.\n"
            "- 원본 데이터는 세미콜론(`;`) 구분자이므로 `sep=';'`를 사용합니다.\n"
        ),
        code_cell(
            "from pathlib import Path\n"
            "from IPython.display import display\n"
            "import matplotlib.pyplot as plt\n"
            "import pandas as pd\n"
            "import seaborn as sns\n\n"
            "plt.rcParams['font.family'] = 'Malgun Gothic'\n"
            "plt.rcParams['axes.unicode_minus'] = False\n"
            "sns.set_theme(style='whitegrid')\n\n"
            "BASE_DIR = Path.cwd()\n"
            "pd.set_option('display.max_columns', None)\n"
            "pd.set_option('display.width', 200)\n"
        ),
    ]

    for idx, csv_path in enumerate(csv_files, start=1):
        rel_path = csv_path.relative_to(BASE_DIR).as_posix()
        var_name = f"df_{idx:03d}"

        cells.append(
            md_cell(
                f"## {idx}. `{rel_path}`\n\n"
                f"- 변수명: `{var_name}`\n"
            )
        )
        cells.append(
            code_cell(
                f"{var_name} = pd.read_csv(r\"{rel_path}\", sep=';')\n"
                f"print('파일 경로:', r\"{rel_path}\")\n"
                f"print('행/열 크기:', {var_name}.shape)\n"
                f"display({var_name}.head(10))\n"
            )
        )
        cells.append(
            code_cell(
                f"print('DataFrame 타입:', type({var_name}))\n"
                f"print('\\n컬럼별 dtype:')\n"
                f"display({var_name}.dtypes.to_frame('dtype'))\n"
                f"print('\\ninfo():')\n"
                f"{var_name}.info()\n"
                f"print('\\ndescribe(include=\"all\"):\\n')\n"
                f"display({var_name}.describe(include='all').T)\n"
            )
        )

        if csv_path.name == "faults.csv":
            label_counts_var = f"fault_label_counts_{idx:03d}"
            cells.append(
                md_cell(
                    "### Fault Label 분석\n\n"
                    "- `Fault label` 컬럼으로 고장 유형을 먼저 확인합니다.\n"
                    "- 결측값은 `missing`으로 치환하여 함께 집계합니다.\n"
                )
            )
            cells.append(
                code_cell(
                    f"{label_counts_var} = (\n"
                    f"    {var_name}['Fault label']\n"
                    f"    .fillna('missing')\n"
                    f"    .astype(str)\n"
                    f"    .value_counts()\n"
                    f"    .rename_axis('Fault label')\n"
                    f"    .reset_index(name='count')\n"
                    f")\n"
                    f"display({label_counts_var})\n"
                )
            )
            cells.append(
                code_cell(
                    f"plt.figure(figsize=(12, 6))\n"
                    f"sns.barplot(\n"
                    f"    data={label_counts_var},\n"
                    f"    x='count',\n"
                    f"    y='Fault label',\n"
                    f"    hue='Fault label',\n"
                    f"    dodge=False,\n"
                    f"    legend=False,\n"
                    f"    palette='Blues_r'\n"
                    f")\n"
                    f"plt.title('Fault label별 고장 유형 분포')\n"
                    f"plt.xlabel('건수')\n"
                    f"plt.ylabel('고장 유형')\n"
                    f"plt.tight_layout()\n"
                    f"plt.show()\n"
                )
            )

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
                "mimetype": "text/x-python",
                "codemirror_mode": {"name": "ipython", "version": 3},
                "pygments_lexer": "ipython3",
                "nbconvert_exporter": "python",
                "file_extension": ".py",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    NOTEBOOK_PATH.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    print(NOTEBOOK_PATH)


if __name__ == "__main__":
    main()
