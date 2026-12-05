"""헤르메스 내장 예제 데이터 만들기 (개발용 -- 결과 CSV는 저장소에 들어 있으므로 다시 만들 때만 실행).

    cd backend && uv run python ../examples/make_examples.py

- scikit-learn 내장 데이터: wine, breast_cancer, digits, diabetes
- R datasets 패키지: USArrests, faithful, quakes, swiss, airquality, state.x77, USJudgeRatings (Rscript 필요)
- 합성 데이터(시드 고정): 쇼핑몰 고객, 카드 거래, 설비 센서, 성격 설문, 과목 성적, 면역세포 유전자 발현
- scikit-learn 생성기: 스위스 롤
"""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import datasets as skd

OUT = Path(__file__).resolve().parent


def save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT / name, index=False, encoding="utf-8")
    print(f"{name}: {df.shape[0]}행 × {df.shape[1]}열")


# ---------------------------------------------------------------- scikit-learn 내장 (UCI · Efron et al.)
wine = skd.load_wine(as_frame=True)
df = wine.data.rename(columns={"od280/od315_of_diluted_wines": "od280_od315"})
df["cultivar"] = wine.target + 1  # 포도 품종 1·2·3
save(df, "wine.csv")

bc = skd.load_breast_cancer(as_frame=True)
df = bc.data.copy()
df.columns = [c.replace(" ", "_") for c in df.columns]
df["diagnosis"] = np.where(bc.target == 0, "malignant", "benign")  # scikit-learn: 0 = 악성
save(df, "breast_cancer.csv")

dg = skd.load_digits(as_frame=True)
df = dg.data.astype(int)
df.columns = [f"px_{int(c.split('_')[1]):d}_{int(c.split('_')[2]):d}" for c in df.columns]  # pixel_r_c → px_r_c
df["digit"] = dg.target
save(df, "digits.csv")

db = skd.load_diabetes(as_frame=True, scaled=False)
df = db.data.rename(columns={"s1": "tc", "s2": "ldl", "s3": "hdl", "s4": "tch", "s5": "ltg", "s6": "glu"})
df["sex"] = df["sex"].astype(int).map({1: "s1", 2: "s2"})  # 원자료의 성별 코드 1/2 (어느 쪽이 여성인지 원자료에 명시 없음 → 범주로만 둠)
df["progression"] = db.target  # 1년 뒤 질병 진행 정도
save(df, "diabetes.csv")

# ---------------------------------------------------------------- R datasets
rscript = shutil.which("Rscript") or next((str(p) for p in Path("C:/Program Files/R").glob("R-*/bin/Rscript.exe")), None)
if rscript:
    r_code = """
    us <- data.frame(state = rownames(USArrests), USArrests, row.names = NULL)
    write.csv(us, "usarrests.csv", row.names = FALSE)
    write.csv(faithful, "faithful.csv", row.names = FALSE)
    write.csv(quakes, "quakes.csv", row.names = FALSE)
    sw <- data.frame(province = rownames(swiss), swiss, row.names = NULL, check.names = FALSE)
    names(sw) <- gsub("[.]", "_", names(sw))
    write.csv(sw, "swiss.csv", row.names = FALSE, fileEncoding = "UTF-8")
    write.csv(airquality, "airquality.csv", row.names = FALSE, na = "")
    """
    script = OUT / "_export_r.R"
    script.write_text(r_code, encoding="utf-8")
    try:
        subprocess.run([rscript, script.name], cwd=OUT, check=True)
    finally:
        script.unlink()
    for f in ("usarrests.csv", "faithful.csv", "quakes.csv", "swiss.csv", "airquality.csv"):
        print(f, pd.read_csv(OUT / f).shape)
else:
    print("Rscript가 없어 R 예제는 건너뜁니다.")

# ---------------------------------------------------------------- 합성 데이터 (시드 고정)
rng = np.random.default_rng(2026)

# 쇼핑몰 고객 세분화: 5개 세그먼트
segs = [  # 이름, 수, 나이(평균,sd), 연소득 만원, 지출점수, 월 방문, 온라인 비중
    ("알뜰 청년", 140, (26, 4), (2800, 500), (35, 10), (3, 1.2), (0.75, 0.1)),
    ("VIP 중년", 90, (47, 6), (9500, 1500), (85, 7), (9, 2), (0.35, 0.12)),
    ("실속 가족", 160, (40, 5), (5600, 900), (50, 9), (6, 1.5), (0.45, 0.12)),
    ("트렌드 소비", 110, (30, 4), (4200, 800), (82, 8), (11, 2.5), (0.8, 0.08)),
    ("절약 시니어", 100, (63, 6), (4800, 1100), (22, 8), (2, 0.8), (0.15, 0.08)),
]
rows = []
for name, k, age, inc, spend, visit, online in segs:
    rows.append(pd.DataFrame({
        "age": rng.normal(*age, k).clip(18, 85).round().astype(int),
        "gender": rng.choice(["F", "M"], k),
        "annual_income": rng.normal(*inc, k).clip(1200).round(-1).astype(int),
        "spending_score": rng.normal(*spend, k).clip(1, 100).round().astype(int),
        "visits_per_month": rng.normal(*visit, k).clip(0).round(1),
        "online_share": rng.normal(*online, k).clip(0, 1).round(2),
        "segment": name,
    }))
df = pd.concat(rows).sample(frac=1, random_state=1).reset_index(drop=True)
df.insert(0, "customer_id", [f"C{i:04d}" for i in range(1, len(df) + 1)])
df.loc[rng.choice(len(df), 12, replace=False), "annual_income"] = np.nan  # 소득 미응답
save(df, "customers.csv")

# 카드 거래 이상 탐지: 2% 부정 거래
n, n_fraud = 5000, 100
normal = pd.DataFrame({
    "amount": np.exp(rng.normal(10.2, 0.8, n - n_fraud)).round(-2),  # 원
    "hour": rng.choice(24, n - n_fraud, p=np.r_[np.full(7, 0.006), np.full(17, (1 - 0.042) / 17)]),
    "distance_km": np.abs(rng.normal(4, 4, n - n_fraud)).round(1),
    "tx_last_24h": rng.poisson(2, n - n_fraud),
    "merchant": rng.choice(["마트", "식당", "카페", "온라인", "교통", "주유"], n - n_fraud, p=[.25, .2, .15, .2, .12, .08]),
    "foreign": (rng.random(n - n_fraud) < 0.02).astype(int),
    "is_fraud": 0,
})
fraud = pd.DataFrame({
    "amount": np.exp(rng.normal(12.3, 0.9, n_fraud)).round(-2),
    "hour": rng.choice([0, 1, 2, 3, 4, 5, 23], n_fraud),
    "distance_km": np.abs(rng.normal(60, 40, n_fraud)).round(1),
    "tx_last_24h": rng.poisson(9, n_fraud),
    "merchant": rng.choice(["온라인", "전자제품", "귀금속"], n_fraud, p=[.5, .3, .2]),
    "foreign": (rng.random(n_fraud) < 0.45).astype(int),
    "is_fraud": 1,
})
df = pd.concat([normal, fraud]).sample(frac=1, random_state=2).reset_index(drop=True)
df.insert(0, "tx_id", [f"T{i:05d}" for i in range(1, len(df) + 1)])
save(df, "card_transactions.csv")

# 설비 센서 이상 탐지: 정상 운전 2개 모드(저부하·고부하) + 3% 고장 징후
def mode(k, rpm, load):
    r = rng.normal(rpm, 60, k)
    temp = 40 + 0.012 * r + 18 * load + rng.normal(0, 1.5, k)
    return pd.DataFrame({"rpm": r.round(), "temperature": temp.round(2),
                         "vibration": (0.8 + 0.0004 * r + rng.normal(0, 0.08, k)).round(3),
                         "pressure": (5 + 2.2 * load + rng.normal(0, 0.15, k)).round(3),
                         "power_kw": (12 + 0.004 * r + 25 * load + rng.normal(0, 0.8, k)).round(2), "fault": 0})
ok = pd.concat([mode(1100, 1500, 0.3), mode(840, 2400, 0.8)])
bad = pd.concat([mode(30, 1500, 0.3), mode(30, 2400, 0.8)])  # 고장 징후: 각 운전 모드에서 몇 가지 값만 어긋남
kind = rng.integers(0, 3, len(bad))
bad.loc[kind == 0, "temperature"] += rng.uniform(5, 10, (kind == 0).sum()).round(2)  # 과열 (회전수·부하에 비해 온도가 높음)
bad.loc[kind == 1, "vibration"] += rng.uniform(0.3, 0.7, (kind == 1).sum()).round(3)  # 베어링 마모로 진동 증가
bad.loc[kind == 2, "power_kw"] += rng.uniform(4, 8, (kind == 2).sum()).round(2)  # 마찰로 전력 과다
bad["fault"] = 1
df = pd.concat([ok, bad]).sample(frac=1, random_state=3).reset_index(drop=True)
df.insert(0, "timestamp", pd.date_range("2026-03-01", periods=len(df), freq="15min").strftime("%Y-%m-%d %H:%M"))
save(df, "machine_sensors.csv")

# ================================================================ 3단계: 차원축소 예제
rng3 = np.random.default_rng(303)  # 앞의 합성 데이터와 따로 시드를 둬서 이 부분만 바꿔도 위 데이터는 그대로

if rscript:  # R datasets: state.x77(미국 50개 주 지표), USJudgeRatings(판사 평가)
    script = OUT / "_export_r.R"
    script.write_text("""
    st <- data.frame(state = state.name, region = as.character(state.region), state.x77, row.names = NULL, check.names = FALSE)
    names(st) <- gsub("[ .]", "_", names(st))
    write.csv(st, "state_x77.csv", row.names = FALSE)
    jr <- data.frame(judge = rownames(USJudgeRatings), USJudgeRatings, row.names = NULL)
    write.csv(jr, "usjudge.csv", row.names = FALSE)
    """, encoding="utf-8")
    try:
        subprocess.run([rscript, script.name], cwd=OUT, check=True)
    finally:
        script.unlink()
    for f in ("state_x77.csv", "usjudge.csv"):
        print(f, pd.read_csv(OUT / f).shape)

# 성격 5요인 설문: 특성 5개 × 문항 4개 (5점 척도, (r) = 역문항)
traits = {
    "ext": ["party", "talk", "quiet_r", "lead"],  # 외향성
    "agr": ["kind", "rude_r", "trust", "help"],  # 친화성
    "con": ["plan", "detail", "lazy_r", "ontime"],  # 성실성
    "neu": ["worry", "anxious", "calm_r", "moody"],  # 신경증
    "opn": ["ideas", "art", "curious", "routine_r"],  # 개방성
}
n = 800
latent = rng3.multivariate_normal(np.zeros(5), np.eye(5) * 0.85 + 0.15 * np.array(  # 특성끼리 약한 상관
    [[1, .2, .1, -.2, .2], [.2, 1, .2, -.2, .1], [.1, .2, 1, -.3, 0], [-.2, -.2, -.3, 1, 0], [.2, .1, 0, 0, 1]]), n)
df = pd.DataFrame({"respondent": [f"R{i:04d}" for i in range(1, n + 1)], "age": rng3.integers(19, 70, n)})
for t, (trait, items) in enumerate(traits.items()):
    for item in items:
        lam = rng3.uniform(0.55, 0.85)
        x = lam * latent[:, t] + np.sqrt(1 - lam**2) * rng3.normal(size=n)
        x = -x if item.endswith("_r") else x
        df[f"{trait}_{item}"] = np.digitize(x, [-1.3, -0.45, 0.45, 1.3]) + 1  # 1~5점
items = [c for c in df.columns if c not in ("respondent", "age")]
for c in rng3.choice(items, 6, replace=False):  # 무응답 몇 개
    df.loc[rng3.choice(n, 5, replace=False), c] = np.nan
save(df, "personality_survey.csv")

# 과목 성적: 언어 능력·수리 능력 두 잠재 요인 (+ 두 능력과 거의 무관한 체육)
n = 500
v, q = rng3.multivariate_normal([0, 0], [[1, .35], [.35, 1]], n).T
noise = lambda s: rng3.normal(0, s, n)  # noqa: E731
score = lambda x: np.clip(np.round(70 + 12 * x), 0, 100).astype(int)  # noqa: E731
df = pd.DataFrame({
    "student": [f"S{i:03d}" for i in range(1, n + 1)],
    "korean": score(.85 * v + noise(.5)), "english": score(.7 * v + .2 * q + noise(.55)),
    "history": score(.75 * v + noise(.6)), "social": score(.7 * v + .1 * q + noise(.6)),
    "math": score(.88 * q + noise(.45)), "physics": score(.75 * q + .15 * v + noise(.55)),
    "chemistry": score(.72 * q + noise(.6)), "pe": score(.15 * v + .1 * q + noise(1.0)),
})
df["track"] = np.where(q - v + rng3.normal(0, .6, n) > 0, "이과", "문과")
save(df, "student_scores.csv")

# 면역세포 유전자 발현 (단일세포 RNA 측정을 흉내 낸 합성 데이터): 세포 6종 × 유전자 40개, log1p(정규화 발현량)
types = {  # 세포 유형: (세포 수, 많이 발현하는 표지 유전자)
    "T_CD4": (380, ["CD3E", "CD3D", "IL7R", "CD4", "CCR7"]),
    "T_CD8": (300, ["CD3E", "CD3D", "CD8A", "CD8B", "GZMK"]),
    "B": (260, ["MS4A1", "CD79A", "CD79B", "CD19"]),
    "NK": (200, ["NKG7", "GNLY", "KLRD1", "GZMB"]),
    "Monocyte": (260, ["CD14", "LYZ", "S100A8", "S100A9", "FCGR3A"]),
    "Dendritic": (100, ["FCER1A", "CST3", "CLEC10A", "LYZ"]),
}
markers = sorted({g for _, gs in types.values() for g in gs})
genes = markers + ["ACTB", "GAPDH", "MALAT1", "B2M", "RPL13", "RPS27", "TMSB4X", "EEF1A1", "FTL", "HLA_A", "PTPRC",
                   "MT_CO1", "TPT1", "RPLP1", "SRGN"][: 40 - len(markers)]
rows = []
for ct, (k, gs) in types.items():
    base = rng3.gamma(1.0, 0.4, len(genes))  # 유전자별 기본 발현
    mu = np.tile(base, (k, 1))
    for g in gs:
        mu[:, genes.index(g)] += rng3.uniform(3, 7)
    for g in genes[len(markers):]:  # 공통(하우스키핑) 유전자는 모든 세포에서 높음
        mu[:, genes.index(g)] += 5
    lib = rng3.lognormal(0, 0.35, (k, 1))  # 세포마다 측정 깊이 차이
    counts = rng3.poisson(mu * lib)
    counts[rng3.random(counts.shape) < 0.15] = 0  # 측정 누락(드롭아웃)
    expr = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 100)
    rows.append(pd.DataFrame(expr.round(3), columns=genes).assign(cell_type=ct))
df = pd.concat(rows).sample(frac=1, random_state=4).reset_index(drop=True)
df.insert(0, "cell_id", [f"cell_{i:04d}" for i in range(1, len(df) + 1)])
save(df, "cell_expression.csv")

# 스위스 롤: 3차원에 말려 있는 2차원 면 -- 선형 PCA로는 펼쳐지지 않고 t-SNE는 이웃을 따라 펼침
X, t = skd.make_swiss_roll(n_samples=1200, noise=0.4, random_state=7)
df = pd.DataFrame(X.round(4), columns=["x", "y", "z"])
df["segment"] = pd.cut(t, 6, labels=[f"구간{i}" for i in range(1, 7)]).astype(str)  # 말린 방향을 따라 6구간
save(df, "swiss_roll.csv")

# ================================================================ 4단계: 특성 선택 · 추출 예제
rng4 = np.random.default_rng(404)

# 섞인 센서 신호 (ICA 칵테일 파티): 원래 신호 3개(사인파·사각파·톱니파)가 마이크 5개에 서로 다른 비율로 섞여 들어옴
t = np.arange(2000) / 200  # 10초, 초당 200번 측정
src = np.c_[np.sin(2 * np.pi * 1.3 * t), np.sign(np.sin(2 * np.pi * 0.7 * t)), 2 * ((0.9 * t) % 1) - 1]
mix = rng4.uniform(0.3, 1.5, size=(3, 5)) * rng4.choice([-1, 1], size=(3, 5))
mics = src @ mix + rng4.normal(0, 0.05, size=(len(t), 5))
df = pd.DataFrame(mics.round(4), columns=[f"mic{i}" for i in range(1, 6)])
df.insert(0, "time_sec", t.round(3))
save(df, "sensor_mixing.csv")

# 쇼핑 장바구니 (NMF): 고객 1,000명의 품목 20개 월 구매액(만원) = 성향 4가지(육아·캠핑·홈쿡·뷰티)의 혼합 + 공통 생필품
items = {"baby": ["diapers", "formula", "toys", "kids_clothes"], "camping": ["tent", "outdoor_wear", "camping_gear", "sports"],
         "homecook": ["fresh_food", "sauces", "kitchenware", "wine"], "beauty": ["cosmetics", "perfume", "hair_care", "nail"]}
common = ["water", "tissue", "snacks", "coffee"]
cols = [c for v in items.values() for c in v] + common
H = np.zeros((4, len(cols)))
for k, v in enumerate(items.values()):
    for c in v:
        H[k, cols.index(c)] = rng4.uniform(3, 9)
    for c in common:
        H[k, cols.index(c)] = rng4.uniform(0.5, 1.5)
W = rng4.gamma(0.4, 1.0, size=(1000, 4))  # 대부분 한두 성향에 치우친 고객
spend = np.clip(W @ H + rng4.normal(0, 0.4, size=(1000, len(cols))), 0, None)
df = pd.DataFrame(spend.round(1), columns=cols)
df.insert(0, "customer_id", [f"C{i:04d}" for i in range(1, 1001)])
df["main_style"] = np.array(["육아", "캠핑", "홈쿡", "뷰티"])[W.argmax(axis=1)]  # 가장 큰 성향 (정답 비교용)
save(df, "shopping_baskets.csv")

# 문서 단어 수 (NMF 토픽): 기사 600편 × 단어 30개 출현 횟수, 토픽 4개(스포츠·경제·날씨·IT)의 혼합
words = {"스포츠": ["goal", "match", "team", "coach", "league", "season", "player"],
         "경제": ["stock", "market", "rate", "bank", "invest", "price", "growth"],
         "날씨": ["rain", "sunny", "temperature", "wind", "cloud", "storm", "forecast"],
         "IT": ["phone", "app", "chip", "software", "data", "update", "launch"]}
vocab = [w for v in words.values() for w in v] + ["today", "new"]
topic_word = np.full((4, len(vocab)), 0.003)
for k, v in enumerate(words.values()):
    for w in v:
        topic_word[k, vocab.index(w)] = rng4.uniform(0.5, 1.5)
    topic_word[k, -2:] = 0.6  # 어느 토픽에나 나오는 단어
topic_word /= topic_word.sum(axis=1, keepdims=True)
mixw = rng4.dirichlet([0.25] * 4, size=600)
counts = np.array([rng4.multinomial(rng4.poisson(80), mixw[i] @ topic_word) for i in range(600)])
df = pd.DataFrame(counts, columns=vocab)
df["topic"] = np.array(list(words))[mixw.argmax(axis=1)]
save(df, "topic_words.csv")

# 잡음 피처 회귀 (특성 선택): 진짜 신호 6개(직선 3·곡선 2·복사본 1) + 범주형 1개 + 잡음 16개
n = 600
X = rng4.normal(size=(n, 5))
df = pd.DataFrame(X, columns=["lin1", "lin2", "lin3", "curve_sq", "curve_sin"])
df["lin1_copy"] = df["lin1"] + rng4.normal(0, 0.15, n)  # lin1과 거의 같은 복사본 (중복 피처)
df["region"] = rng4.choice(["north", "south", "east"], n)
for i in range(1, 15):
    df[f"noise{i:02d}"] = rng4.normal(size=n)
df["color"] = rng4.choice(["red", "blue", "green", "white"], n)  # 타겟과 무관한 범주형
df["y"] = (3 * df.lin1 + 2 * df.lin2 - 1.5 * df.lin3 + 2 * (df.curve_sq ** 2 - 1) + 2.5 * np.sin(2 * df.curve_sin)
           + df.region.map({"north": 1.5, "south": -1.0, "east": 0.0}) + rng4.normal(0, 1.0, n))
df = df.round(4)
save(df, "feature_noise.csv")

# 신용 연체 (특성 선택 분류): 고객 2,000명, 피처 18개 중 실제로 연체에 영향을 주는 것은 일부
n = 2000
income = rng4.lognormal(8.2, 0.45, n).round(0)  # 월소득(천원)
age = rng4.integers(21, 70, n)
debt_ratio = np.clip(rng4.beta(2, 5, n) + rng4.normal(0, 0.03, n), 0, 1).round(3)
late = rng4.poisson(0.4, n)  # 최근 1년 연체 횟수
util = np.clip(rng4.beta(2, 3, n), 0, 1).round(3)  # 카드 한도 사용률
years = np.clip(rng4.normal(6, 4, n), 0, 40).round(1)
home = rng4.choice(["own", "rent", "mortgage"], n, p=[0.3, 0.45, 0.25])
logit = -2.6 + 5.0 * debt_ratio + 1.3 * late + 2.5 * (util > 0.8) + 1.5 * util - 0.0004 * (income - 3600) \
        - 0.09 * years + 0.8 * (home == "rent")
default = rng4.random(n) < 1 / (1 + np.exp(-logit))
df = pd.DataFrame({
    "income": income, "age": age, "debt_ratio": debt_ratio, "late_payments": late, "credit_util": util,
    "years_employed": years, "home": home, "num_cards": rng4.integers(1, 9, n), "loan_amount": rng4.lognormal(9, 0.6, n).round(-1),
    "purpose": rng4.choice(["car", "home", "education", "travel", "other"], n), "dependents": rng4.integers(0, 4, n),
    "signup_weekday": rng4.choice(["월", "화", "수", "목", "금", "토", "일"], n), "phone_digit": rng4.integers(0, 10, n),
    "app_visits": rng4.poisson(12, n), "email_opens": rng4.poisson(5, n), "zip_region": rng4.choice(list("ABCDEFGH"), n),
    "tenure_months": rng4.integers(1, 120, n), "savings": rng4.lognormal(7, 1.2, n).round(0),
})
df["default"] = np.where(default, "연체", "정상")
save(df, "credit_default.csv")
print("4단계 예제 저장 완료")

# ================================================================ 5단계: 시계열 예제
rng5 = np.random.default_rng(505)
if rscript:  # R datasets: AirPassengers·co2·Nile·UKgas·nottem·lynx (시간 열은 날짜·연도로 풀어 씀)
    script = OUT / "_export_r.R"
    script.write_text("""
    ym <- function(x) { t <- time(x); sprintf("%d-%02d", as.integer(floor(t + 1e-6)), as.integer(round((t - floor(t + 1e-6)) * frequency(x))) + 1L) }
    write.csv(data.frame(month = ym(AirPassengers), passengers = as.numeric(AirPassengers)), "air_passengers.csv", row.names = FALSE)
    write.csv(data.frame(month = ym(co2), co2_ppm = as.numeric(co2)), "mauna_loa_co2.csv", row.names = FALSE)
    write.csv(data.frame(year = as.integer(time(Nile)), flow = as.numeric(Nile)), "nile.csv", row.names = FALSE)
    q <- time(UKgas); qs <- sprintf("%d-%02d-01", as.integer(floor(q + 1e-6)), as.integer(round((q - floor(q + 1e-6)) * 4)) * 3L + 1L)
    write.csv(data.frame(quarter = qs, gas = as.numeric(UKgas)), "uk_gas.csv", row.names = FALSE)
    write.csv(data.frame(month = ym(nottem), temp_f = as.numeric(nottem)), "nottingham_temp.csv", row.names = FALSE)
    write.csv(data.frame(year = as.integer(time(lynx)), trapped = as.numeric(lynx)), "lynx.csv", row.names = FALSE)
    """, encoding="utf-8")
    try:
        subprocess.run([rscript, script.name], cwd=OUT, check=True)
    finally:
        script.unlink()
    for f in ("air_passengers.csv", "mauna_loa_co2.csv", "nile.csv", "uk_gas.csv", "nottingham_temp.csv", "lynx.csv"):
        print(f, pd.read_csv(OUT / f).shape)

# 매장 일별 매출: 2년치, 완만한 증가 + 요일 패턴(주말↑) + 연중 계절 + 잡음, 중간에 빈 날 몇 개
days = pd.date_range("2023-01-01", "2024-12-31", freq="D")
t = np.arange(len(days))
weekday = np.array([0.85, 0.9, 0.92, 0.95, 1.1, 1.35, 1.25])[days.day_of_week]
yearly = 1 + 0.12 * np.sin(2 * np.pi * (days.day_of_year - 80) / 365.25)
sales = (520 + 0.25 * t) * weekday * yearly + rng5.normal(0, 25, len(days))
df = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "sales": sales.round(0)})
df.loc[rng5.choice(len(df), 6, replace=False), "sales"] = np.nan  # 기록이 빠진 날
save(df, "store_sales.csv")

# 건물 시간별 전력 사용량: 6주, 하루 주기(낮↑) + 평일/주말 차이 + 기온 영향
hours = pd.date_range("2024-07-01", periods=24 * 42, freq="h")
h = hours.hour.to_numpy()
daily = 1 + 0.45 * np.exp(-((h - 14) ** 2) / 18) - 0.25 * ((h < 6) | (h > 22))
weekend = np.where(hours.day_of_week >= 5, 0.8, 1.0)
temp = 27 + 5 * np.sin(2 * np.pi * (h - 9) / 24) + rng5.normal(0, 1.2, len(hours)).cumsum() * 0.05
load = 300 * daily * weekend + 6 * (temp - 27) + rng5.normal(0, 12, len(hours))
save(pd.DataFrame({"hour": hours.strftime("%Y-%m-%d %H:%M"), "load_kw": load.round(1)}), "building_power.csv")
print("5단계 예제 저장 완료")

# ================================================================ 6단계: 생존분석 예제
rng6 = np.random.default_rng(606)
if rscript:  # R survival 패키지: lung(NCCTG 폐암), veteran(재향군인 폐암 임상시험), pbc(원발성 담즙성 간경화) — 사건 열은 0/1로 풀어 씀
    script = OUT / "_export_r.R"
    script.write_text("""
    library(survival)
    l <- lung; l$event <- as.integer(l$status == 2); l$sex <- ifelse(l$sex == 1, "male", "female")
    write.csv(l[, c("time", "event", "age", "sex", "ph.ecog", "ph.karno", "pat.karno", "meal.cal", "wt.loss")], "lung.csv", row.names = FALSE, na = "")
    v <- veteran; v$trt <- ifelse(v$trt == 1, "standard", "test"); v$prior <- ifelse(v$prior == 10, "yes", "no")
    write.csv(data.frame(time = v$time, event = v$status, trt = v$trt, celltype = as.character(v$celltype), karno = v$karno,
                         diagtime = v$diagtime, age = v$age, prior = v$prior), "veteran.csv", row.names = FALSE)
    p <- pbc[!is.na(pbc$trt), ]
    write.csv(data.frame(days = p$time, died = as.integer(p$status == 2), trt = ifelse(p$trt == 1, "D-penicillamine", "placebo"),
                         age = round(p$age, 1), sex = ifelse(p$sex == "f", "female", "male"), ascites = p$ascites, edema = p$edema,
                         bili = p$bili, albumin = p$albumin, protime = p$protime, stage = p$stage), "pbc.csv", row.names = FALSE, na = "")
    """, encoding="utf-8")
    try:
        subprocess.run([rscript, script.name], cwd=OUT, check=True)
    finally:
        script.unlink()
    for f in ("lung.csv", "veteran.csv", "pbc.csv"):
        print(f, pd.read_csv(OUT / f).shape)

# 구독 서비스 고객 이탈: 가입 후 이탈까지의 개월 수 (관찰 끝까지 유지한 고객 = 중도절단)
n = 1500
contract = rng6.choice(["월 단위", "1년 약정", "2년 약정"], n, p=[0.5, 0.3, 0.2])
fee = rng6.normal(45, 15, n).clip(15, 110).round(1)
calls = rng6.poisson(1.2, n)
autopay = rng6.choice(["yes", "no"], n, p=[0.55, 0.45])
plan = rng6.choice(["basic", "standard", "premium"], n, p=[0.4, 0.4, 0.2])
age = rng6.integers(19, 75, n)
lin = (np.select([contract == "월 단위", contract == "1년 약정"], [0.0, -1.1], -2.0) + 0.018 * (fee - 45) + 0.28 * calls
       - 0.45 * (autopay == "yes") - 0.01 * (age - 40))
t_churn = rng6.weibull(1.3, n) * 30 * np.exp(-lin / 1.3)  # 와이불 비례위험
t_obs = rng6.uniform(1, 48, n)  # 가입 시점이 달라 관찰 기간이 다름 (최대 4년)
tenure = np.minimum(t_churn, t_obs)
df = pd.DataFrame({"tenure_months": np.ceil(tenure).astype(int), "status": np.where(t_churn <= t_obs, "이탈", "유지"),
                   "contract": contract, "monthly_fee": fee, "support_calls": calls, "autopay": autopay, "plan": plan, "age": age})
save(df, "customer_churn.csv")

# 설비 고장: 가동 시간(시간)과 고장 여부(참/거짓), 점검 주기·온도·진동
n = 800
mtype = rng6.choice(["A", "B", "C"], n, p=[0.4, 0.35, 0.25])
temp = rng6.normal(68, 6, n).round(1)
vib = rng6.gamma(3, 0.6, n).round(2)
maint = rng6.choice(["monthly", "quarterly"], n, p=[0.6, 0.4])
lin = np.select([mtype == "B", mtype == "C"], [0.4, -0.3], 0.0) + 0.06 * (temp - 68) + 0.35 * (vib - 1.8) + 0.5 * (maint == "quarterly")
t_fail = rng6.weibull(1.8, n) * 4000 * np.exp(-lin / 1.8)
t_end = rng6.uniform(500, 6000, n)
df = pd.DataFrame({"hours": np.round(np.minimum(t_fail, t_end)), "failed": t_fail <= t_end, "machine_type": mtype,
                   "avg_temp": temp, "vibration": vib, "maintenance": maint})
save(df, "machine_failure.csv")
print("6단계 예제 저장 완료")

# ================================================================ 7단계: 통계적 이상치 예제
rng7 = np.random.default_rng(707)
# 건강검진 측정값 1,500명 + 입력 오류 45건. 오류 중 일부는 한 열만 봐도 튀고(키·몸무게 칸 바뀜, 혈당 자릿수, 파운드 입력),
# 일부는 각 값은 정상 범위인데 조합이 이상함(몸무게·허리둘레에 다른 사람 값) → 마할라노비스 거리가 필요
n = 1500
sex = rng7.choice(["F", "M"], n)
male = sex == "M"
height = np.where(male, rng7.normal(173, 6, n), rng7.normal(160, 5.5, n))
bmi = rng7.normal(23.5, 3.2, n).clip(16, 38)
weight = bmi * (height / 100) ** 2
waist = 0.9 * weight * np.where(male, 0.95, 1.05) + rng7.normal(22, 2.5, n)
sbp = 95 + 0.9 * bmi + rng7.normal(0, 10, n) + 8 * male
dbp = 0.55 * sbp + rng7.normal(8, 5, n)
glucose = 70 + 0.9 * bmi + rng7.gamma(4, 3.5, n)
df = pd.DataFrame({"sex": sex, "height_cm": height.round(1), "weight_kg": weight.round(1), "waist_cm": waist.round(1),
                   "sbp": sbp.round(), "dbp": dbp.round(), "glucose": glucose.round(), "entry_error": 0})
err = rng7.choice(n, 45, replace=False)
kind = np.arange(45) % 5
q = df[["weight_kg", "waist_cm"]].quantile([0.1, 0.9])  # '흔한 범위' (10~90%)
for i, k in zip(err, kind):
    if k == 0:  # 키·몸무게 칸이 바뀜
        df.loc[i, "height_cm"], df.loc[i, "weight_kg"] = float(df.loc[i, "weight_kg"]), float(df.loc[i, "height_cm"])
    elif k == 1:  # 혈당 자릿수 오류
        df.loc[i, "glucose"] *= 10
    elif k == 2:  # 허리둘레에 다른 사람 값: 흔한 범위 안이지만 몸무게와 어긋남 (가벼우면 굵게, 무거우면 가늘게)
        heavy = df.loc[i, "weight_kg"] > df["weight_kg"].median()
        df.loc[i, "waist_cm"] = round(float(q.loc[0.1 if heavy else 0.9, "waist_cm"]) + rng7.uniform(-2, 2), 1)
    elif k == 3:  # 몸무게에 다른 사람 값: 흔한 범위 안이지만 키·허리둘레와 어긋남
        heavy = df.loc[i, "waist_cm"] > df["waist_cm"].median()
        df.loc[i, "weight_kg"] = round(float(q.loc[0.1 if heavy else 0.9, "weight_kg"]) + rng7.uniform(-2, 2), 1)
    else:  # 몸무게를 파운드로 입력
        df.loc[i, "weight_kg"] = round(float(df.loc[i, "weight_kg"]) * 2.2046, 1)
df.loc[err, "entry_error"] = 1
df.insert(0, "person_id", [f"P{i:04d}" for i in range(1, n + 1)])
save(df, "health_checkup.csv")

# 웹사이트 일별 방문자 2년(731일): 추세 + 요일 주기 + 완만한 연간 변동 + 사건 14건(봇·이벤트 급증, 서버 장애 급감)
d = pd.date_range("2023-01-01", "2024-12-31", freq="D")
n = len(d)
t = np.arange(n)
dow = np.array([1.0, 1.08, 1.1, 1.06, 0.98, 0.72, 0.66])[d.day_of_week]  # 월~일 (주말에 적음)
base = (5200 + 3.2 * t + 450 * np.sin(2 * np.pi * (t - 60) / 365.25)) * dow
visits = base * np.exp(rng7.normal(0, 0.035, n))
incident = np.zeros(n, dtype=int)
days = np.sort(rng7.choice(np.arange(20, n - 5), 14, replace=False))
for k, i in enumerate(days):
    visits[i] *= rng7.uniform(1.45, 1.9) if k % 7 < 4 else rng7.uniform(0.25, 0.55)  # 급증 8건, 급감 6건
    incident[i] = 1
df = pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "visitors": visits.round(), "incident": incident})
save(df, "web_traffic.csv")
print("7단계 예제 저장 완료")

# ================================================================ 8단계: 데이터 점검 예제 (지저분한 원본)
# 고객 2,000명 이탈 데이터에 흔한 비정상을 일부러 섞음: 빈 값 표기('?', '모름', '-', 빈칸), 쉼표 숫자,
# 특수 코드(-999, 9999), 범주 표기 흔들림(대소문자·공백), 값이 하나뿐인 열, 중복 행 30개, 이탈 후에야 생기는 누수 열, 이탈 8.5% 불균형
rng8 = np.random.default_rng(808)
n = 2000
age = rng8.integers(19, 75, n)
tenure = rng8.gamma(2.0, 14, n).round().clip(1, 120)
calls = rng8.poisson(1.2, n)
fee = rng8.choice([29000, 39000, 49000, 69000], n, p=[0.3, 0.35, 0.25, 0.1]).astype(float)
income = rng8.lognormal(np.log(380), 0.45, n).round()
last_login = rng8.exponential(9, n).round()
z = -3.2 - 0.03 * tenure + 0.55 * calls + 0.000025 * (fee - 39000) + 0.06 * last_login
churn = (rng8.random(n) < 1 / (1 + np.exp(-z))).astype(int)
df = pd.DataFrame({
    "customer_id": [f"C{i:05d}" for i in range(1, n + 1)],
    "age": age.astype(object), "gender": rng8.choice(["Male", "Female"], n).astype(object),
    "region": rng8.choice(["서울", "경기", "부산", "대구", "광주"], n, p=[0.3, 0.3, 0.2, 0.1, 0.1]).astype(object),
    "plan_fee": fee.astype(object), "tenure_months": tenure, "support_calls": calls,
    "monthly_income": income, "days_since_login": last_login, "data_source": "crm_export",
    "cancel_fee_charged": churn * rng8.choice([10000, 15000], n), "churn": churn,
})
pick = lambda k: rng8.choice(n, k, replace=False)  # noqa: E731
df.loc[pick(60), "age"] = rng8.choice(["?", "모름"], 60)
g = pick(120)
df.loc[g, "gender"] = [{"Male": rng8.choice(["male", "MALE", "Male "]), "Female": rng8.choice(["female", " Female"])}[v] for v in df.loc[g, "gender"]]
df.loc[pick(50), "region"] = rng8.choice(["-", " "], 50)
f = pick(300)
df.loc[f, "plan_fee"] = [f"{int(v):,}" for v in fee[f]]  # 쉼표 숫자 → 열 전체가 문자로 읽힘
df.loc[pick(40), "monthly_income"] = -999
df.loc[pick(25), "days_since_login"] = 9999
df = pd.concat([df, df.iloc[pick(30)]], ignore_index=True)  # 같은 행 두 번 (중복 내보내기)
save(df, "customer_churn_raw.csv")
print("8단계 예제 저장 완료")
