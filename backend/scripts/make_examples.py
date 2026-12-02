"""예제 데이터 CSV를 examples/ 폴더에 만든다 (개발용, 한 번만 실행).

uv run python scripts/make_examples.py
"""

import io
import subprocess
import sys
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_california_housing, load_iris

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.runner import find_rscript  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "examples"
OUT.mkdir(exist_ok=True)

# Iris
iris = load_iris(as_frame=True)
df = iris.frame.rename(columns=lambda c: c.replace(" (cm)", "").replace(" ", "_"))
df["species"] = iris.target_names[iris.target]
df.drop(columns="target").to_csv(OUT / "iris.csv", index=False)

# Titanic (seaborn-data, BSD-3) -- 정답 누수 열(alive)과 중복 열은 제거
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
with urllib.request.urlopen(url, timeout=30) as r:
    t = pd.read_csv(io.BytesIO(r.read()))
t[["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]].to_csv(OUT / "titanic.csv", index=False)

# California Housing (StatLib, 1990 US Census)
ch = fetch_california_housing(as_frame=True).frame.rename(columns={"MedHouseVal": "median_house_value"})
ch.to_csv(OUT / "california_housing.csv", index=False)

# mtcars (R datasets)
rscript = find_rscript()
if rscript:
    subprocess.run([rscript, "-e", f"write.csv(cbind(model=rownames(mtcars), mtcars), '{(OUT / 'mtcars.csv').as_posix()}', row.names=FALSE)"], check=True)
else:
    print("Rscript가 없어 mtcars.csv를 건너뜁니다.")

for f in sorted(OUT.glob("*.csv")):
    d = pd.read_csv(f)
    print(f"{f.name:28s} {d.shape}")
