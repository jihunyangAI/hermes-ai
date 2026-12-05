"""헤르메스 모델로 새 데이터 예측하기.

사용법 (헤르메스 밖에서 직접 실행할 때):
    python predict.py model.joblib 새데이터.csv [결과.csv]

- 새 데이터에는 학습 때 쓴 피처 열이 있어야 합니다 (열 이름 같게). 타겟 열은 없어도 됩니다.
- 결과 CSV = 원래 열 + 예측_<타겟> (+ 분류면 클래스별 확률_<클래스>).
- 새 데이터에 타겟 열이 있으면 성능(정확도·RMSE 등)도 계산해 보여 줍니다.
- 필요 패키지: 학습 때와 같은 버전의 scikit-learn / statsmodels / xgboost / lightgbm, pandas, joblib
  (심층 신경망(PyTorch) 모델은 torch, TabNet 모델은 torch와 pytorch-tabnet도 필요)
"""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

ENCODINGS = ("utf-8-sig", "cp949", "euc-kr", "latin-1")

# 심층 신경망(PyTorch) 모델: 학습 코드와 같은 클래스가 있어야 저장된 모델을 불러올 수 있다 (torch가 있을 때만)
try:
    import torch
    from sklearn.base import BaseEstimator
    from torch import nn
except ImportError:  # torch가 없으면 다른 모델은 그대로 쓸 수 있다
    torch = None

if torch is not None:
    # HERMES-TORCH-NET-BEGIN
    class HermesTorchNet(BaseEstimator):
        """은닉층(Linear → BatchNorm → 활성화 → Dropout)을 쌓은 신경망. AdamW로 미니배치 학습, 검증 점수로 조기 종료."""

        def __init__(self, task="classification", hidden=(256, 128), activation="relu", dropout=0.1, batch_norm=True,
                     lr=0.001, weight_decay=0.0001, batch_size=64, epochs=100, patience=10, seed=42):
            self.task = task
            self.hidden = hidden
            self.activation = activation
            self.dropout = dropout
            self.batch_norm = batch_norm
            self.lr = lr
            self.weight_decay = weight_decay
            self.batch_size = batch_size
            self.epochs = epochs
            self.patience = patience
            self.seed = seed

        def __sklearn_tags__(self):
            from sklearn.utils import ClassifierTags, RegressorTags

            tags = super().__sklearn_tags__()
            tags.target_tags.required = True
            if self.task == "classification":
                tags.estimator_type, tags.classifier_tags = "classifier", ClassifierTags()
            else:
                tags.estimator_type, tags.regressor_tags = "regressor", RegressorTags()
            return tags

        def _build(self, n_in, n_out):
            act = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}[self.activation]
            layers, d = [], n_in
            for h in self.hidden:
                layers.append(nn.Linear(d, h))
                if self.batch_norm:
                    layers.append(nn.BatchNorm1d(h))
                layers.append(act())
                if self.dropout > 0:
                    layers.append(nn.Dropout(self.dropout))
                d = h
            layers.append(nn.Linear(d, n_out))
            return nn.Sequential(*layers)

        @staticmethod
        def _tensor(X):
            X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)  # 원-핫 결과가 희소 행렬일 수 있음
            return torch.as_tensor(np.asarray(X, dtype=np.float32))

        def _val_eval(self, X, y, loss_fn):
            """검증 데이터의 (손실, 점수). 조기 종료는 매끄러운 손실로 판단하고, 점수(정확도·R²)는 학습 곡선 표시용."""
            self.net_.eval()
            with torch.no_grad():
                out = self.net_(X)
                loss = float(loss_fn(out, y))
            if self.task == "classification":
                return loss, float((out.argmax(1) == y).float().mean())  # 정확도
            return loss, 1.0 - float(((out - y) ** 2).sum()) / (float(((y - y.mean()) ** 2).sum()) or 1.0)  # R² (표준화된 타겟)

        def fit(self, X, y):
            torch.manual_seed(self.seed)
            X, y = self._tensor(X), np.asarray(y)
            if self.task == "classification":
                self.classes_ = np.unique(y)
                yt = torch.as_tensor(np.searchsorted(self.classes_, y), dtype=torch.long)
                loss_fn, n_out = nn.CrossEntropyLoss(), len(self.classes_)
            else:
                self.y_mean_, self.y_std_ = float(y.mean()), float(y.std()) or 1.0
                yt = torch.as_tensor((y - self.y_mean_) / self.y_std_, dtype=torch.float32).reshape(-1, 1)  # 타겟 표준화
                loss_fn, n_out = nn.MSELoss(), 1
            # 조기 종료용 검증 데이터: 학습 데이터의 10% (분류는 클래스 비율을 유지). 10행이 안 되면 조기 종료 끔
            rng = np.random.default_rng(self.seed)
            n_val = len(X) // 10 if self.patience > 0 else 0
            if n_val < 10:
                n_val = 0
            if n_val and self.task == "classification":
                yi = yt.numpy()
                val = np.concatenate([rng.permutation(idx)[:min(len(idx) - 1, round(n_val * len(idx) / len(X)))]
                                      for idx in (np.flatnonzero(yi == k) for k in range(n_out))])
            else:
                val = rng.permutation(len(X))[:n_val]
            if len(val) < 10:
                val = val[:0]
            n_val = len(val)
            tr = np.setdiff1d(np.arange(len(X)), val)
            self.net_ = self._build(X.shape[1], n_out)
            opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            gen = torch.Generator().manual_seed(self.seed)
            self.loss_curve_, self.validation_scores_ = [], ([] if n_val else None)
            best, best_state, wait = np.inf, None, 0
            for _ in range(self.epochs):
                self.net_.train()
                total, seen = 0.0, 0
                batches = tr[torch.randperm(len(tr), generator=gen).numpy()]
                for s in range(0, len(batches), self.batch_size):
                    b = batches[s:s + self.batch_size]
                    if len(b) < 2 and self.batch_norm:  # BatchNorm은 2개 이상 필요
                        continue
                    opt.zero_grad()
                    loss = loss_fn(self.net_(X[b]), yt[b])
                    loss.backward()
                    opt.step()
                    total, seen = total + loss.item() * len(b), seen + len(b)
                self.loss_curve_.append(total / max(seen, 1))
                if n_val:
                    v_loss, score = self._val_eval(X[val], yt[val], loss_fn)
                    self.validation_scores_.append(score)
                    if not np.isfinite(best) or v_loss < best - 1e-4 * abs(best):  # 첫 에포크, 또는 검증 손실이 0.01% 넘게 줄면 개선
                        best, wait = v_loss, 0
                        best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
                    else:
                        wait += 1
                        if wait >= self.patience:  # 검증 손실이 patience번 연속 나아지지 않으면 멈춤
                            break
            if best_state is not None:
                self.net_.load_state_dict(best_state)  # 검증 점수가 가장 좋았던 시점으로 되돌림
            self.n_iter_ = len(self.loss_curve_)
            self.net_.eval()
            return self

        def _forward(self, X):
            self.net_.eval()
            with torch.no_grad():
                return self.net_(self._tensor(X))

        def predict_proba(self, X):
            return torch.softmax(self._forward(X), dim=1).numpy()

        def predict(self, X):
            out = self._forward(X)
            if self.task == "classification":
                return self.classes_[out.argmax(1).numpy()]
            return out.numpy().ravel() * self.y_std_ + self.y_mean_

        def score(self, X, y):
            from sklearn.metrics import accuracy_score, r2_score

            return accuracy_score(y, self.predict(X)) if self.task == "classification" else r2_score(y, self.predict(X))
    # HERMES-TORCH-NET-END


# TabNet 모델: 학습 코드와 같은 클래스가 있어야 저장된 모델을 불러올 수 있다 (불러올 때 torch·pytorch-tabnet 필요)
from sklearn.base import BaseEstimator  # noqa: E402


# HERMES-TABNET-BEGIN
class HermesTabNet(BaseEstimator):
    """pytorch-tabnet의 TabNetClassifier/Regressor를 감싼 모델. 학습 데이터의 10%로 검증 손실을 보며 조기 종료."""

    def __init__(self, task="classification", n_d=8, n_steps=3, gamma=1.3, lambda_sparse=0.001, lr=0.02,
                 batch_size=256, epochs=100, patience=15, seed=42):
        self.task = task
        self.n_d = n_d
        self.n_steps = n_steps
        self.gamma = gamma
        self.lambda_sparse = lambda_sparse
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.seed = seed

    def __sklearn_tags__(self):
        from sklearn.utils import ClassifierTags, RegressorTags

        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        if self.task == "classification":
            tags.estimator_type, tags.classifier_tags = "classifier", ClassifierTags()
        else:
            tags.estimator_type, tags.regressor_tags = "regressor", RegressorTags()
        return tags

    @staticmethod
    def _dense(X):
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)  # 원-핫 결과가 희소 행렬일 수 있음
        return np.asarray(X, dtype=np.float32)

    def fit(self, X, y):
        import contextlib
        import io
        import warnings

        from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor

        X, y = self._dense(X), np.asarray(y)
        if self.task == "classification":
            self.classes_ = np.unique(y)
            yt = np.searchsorted(self.classes_, y)
        else:
            self.y_mean_, self.y_std_ = float(y.mean()), float(y.std()) or 1.0
            yt = ((y - self.y_mean_) / self.y_std_).reshape(-1, 1)  # 타겟 표준화
        # 조기 종료용 검증 데이터: 학습 데이터의 10% (분류는 클래스 비율을 유지, 학습 쪽에 클래스마다 한 행 이상). 10행이 안 되면 조기 종료 끔
        rng = np.random.default_rng(self.seed)
        n_val = len(X) // 10 if self.patience > 0 else 0
        if n_val and self.task == "classification":
            # 검증 손실(logloss)은 모든 클래스가 검증 쪽에도 있어야 계산되므로 드문 클래스도 한 행은 넣는다
            val = np.concatenate([rng.permutation(idx)[:min(len(idx) - 1, max(1, round(n_val * len(idx) / len(X))))]
                                  for idx in (np.flatnonzero(yt == k) for k in range(len(self.classes_)))])
            if len(np.unique(yt[val])) < len(self.classes_):  # 한 행뿐인 클래스가 있으면 조기 종료 없이 학습
                val = val[:0]
        else:
            val = rng.permutation(len(X))[:n_val]
        if len(val) < 10:
            val = val[:0]
        tr = np.setdiff1d(np.arange(len(X)), val)
        bs = min(self.batch_size, len(tr))
        kw = dict(n_d=self.n_d, n_a=self.n_d, n_steps=self.n_steps, gamma=self.gamma, lambda_sparse=self.lambda_sparse,
                  optimizer_params={"lr": self.lr}, seed=self.seed, device_name="cpu", verbose=0)
        self.net_ = TabNetClassifier(**kw) if self.task == "classification" else TabNetRegressor(**kw)
        fit_kw = dict(max_epochs=self.epochs, patience=self.patience if len(val) else 0, batch_size=bs,
                      virtual_batch_size=min(128, bs),  # 고스트 배치 정규화 크기
                      drop_last=len(tr) % bs == 1)  # 배치 정규화는 2행 이상 필요 — 마지막 배치가 1행이면 버림
        if len(val):
            fit_kw.update(eval_set=[(X[val], yt[val])], eval_name=["val"], eval_metric=["accuracy", "logloss"] if self.task == "classification" else ["mse"])  # 조기 종료는 마지막 지표(손실)로
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():  # TabNet 자체 안내문은 숨김
            warnings.simplefilter("ignore", UserWarning)
            self.net_.fit(X[tr], yt[tr], **fit_kw)  # 조기 종료하면 검증 손실이 가장 낮았던 시점의 가중치로 되돌림
        h = self.net_.history.history
        self.loss_curve_ = [float(v) for v in h["loss"]]
        self.validation_scores_ = None
        if len(val):  # 학습 곡선 표시용 점수: 분류는 정확도, 회귀는 R² (표준화된 타겟)
            if self.task == "classification":
                self.validation_scores_ = [float(v) for v in h["val_accuracy"]]
            else:
                var = float(np.var(yt[val])) or 1.0
                self.validation_scores_ = [1.0 - float(v) / var for v in h["val_mse"]]
        self.n_iter_ = len(self.loss_curve_)
        self.feature_importances_ = self.net_.feature_importances_
        return self

    def predict_proba(self, X):
        return self.net_.predict_proba(self._dense(X))

    def predict(self, X):
        if self.task == "classification":
            return self.classes_[self.predict_proba(X).argmax(1)]
        return self.net_.predict(self._dense(X)).ravel() * self.y_std_ + self.y_mean_

    def score(self, X, y):
        from sklearn.metrics import accuracy_score, r2_score

        return accuracy_score(y, self.predict(X)) if self.task == "classification" else r2_score(y, self.predict(X))
# HERMES-TABNET-END


def read_csv(path, encoding=None, sep=None):
    if encoding:
        return pd.read_csv(path, encoding=encoding, sep=sep or ",")
    for enc in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=enc, sep=sep, engine="python" if sep is None else "c")
        except UnicodeDecodeError:
            continue
    raise ValueError("파일 인코딩을 알 수 없습니다.")


def canon(v):
    """값 비교용 표준 문자열: True/False, 1.0 -> '1', 앞뒤 공백 제거. 학습 범주와 새 데이터 값을 맞출 때 쓴다."""
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    if isinstance(v, (bool, np.bool_)):
        return "True" if v else "False"
    if isinstance(v, (int, float, np.integer, np.floating)):
        f = float(v)
        return str(int(f)) if f.is_integer() else repr(f)
    s = str(v).strip()
    try:  # 문자 '1.0'과 숫자 1을 같게
        f = float(s)
        return str(int(f)) if f.is_integer() and "e" not in s.lower() else s
    except ValueError:
        return {"true": "True", "false": "False"}.get(s.lower(), s)


def _flag_cols(bundle) -> set:
    """결측 표시 열(MissingIndicator)을 붙인 피처 — 머신러닝 모델에서 '결측 표시'를 켰을 때만."""
    try:
        for name, _, cols in bundle["model"].named_steps["preprocess"].transformers_:
            if name == "missing":
                return set(cols)
    except (KeyError, AttributeError, TypeError, ValueError):
        pass
    return set()


def _train_categories(bundle):
    """범주형 피처별 학습 때 범주(원래 값 그대로). sklearn: 원-핫 인코더, statsmodels: 더미 열 이름."""
    cats = {}
    cat_cols = [c for c in bundle["features"] if c not in set(bundle["num_cols"])]
    if bundle["kind"] == "sklearn":
        try:
            enc = bundle["model"].named_steps["preprocess"].named_transformers_["cat"].named_steps["onehot"]
            for c, values in zip(cat_cols, enc.categories_):
                cats[c] = list(values)
        except (KeyError, AttributeError):
            pass
    else:
        for c in cat_cols:
            cats[c] = [d[len(c) + 1:] for d in bundle["design_columns"] if d.startswith(c + "_")]
    return cats


def prepare(bundle, df):
    """학습 때와 같은 모양의 피처 표를 만든다. (표, 경고 목록)"""
    warnings = []
    feats, num_cols = bundle["features"], set(bundle["num_cols"])
    missing = [c for c in feats if c not in df.columns]
    if missing and bundle["kind"] == "statsmodels":
        raise ValueError(f"새 데이터에 학습 때 쓴 열이 없습니다: {', '.join(missing)}")
    train_cats = _train_categories(bundle)
    X = pd.DataFrame(index=df.index)
    for c in feats:
        if c not in df.columns:
            X[c] = np.nan  # 모델의 결측 처리(중앙값·KNN·반복 대체 / 최빈값)로 채워진다
        elif c in num_cols:
            col = df[c].map(lambda v: float(v) if isinstance(v, (bool, np.bool_)) else v)
            X[c] = pd.to_numeric(col, errors="coerce").astype(float)
            bad = int(X[c].isna().sum() - df[c].isna().sum())
            if bad > 0:
                warnings.append(f"'{c}' 열에 숫자가 아닌 값 {bad}개가 있어 비어 있는 값으로 처리했습니다.")
        else:
            known = {canon(v): v for v in train_cats.get(c, [])}
            # 새 값을 학습 때 범주 그대로(자료형까지)로 바꾼다. 처음 보는 값은 표준 문자열로 둔다
            X[c] = df[c].map(lambda v: None if canon(v) is None else known.get(canon(v), canon(v))).astype(object)
            if known:
                unseen = sorted({canon(v) for v in df[c] if canon(v) is not None and canon(v) not in known})
                if unseen and bundle["kind"] == "sklearn":
                    n = int(df[c].map(lambda v: canon(v) is not None and canon(v) not in known).sum())
                    warnings.append(f"'{c}' 열에 학습 때 없던 값 {len(unseen)}종({', '.join(unseen[:5])}) {n}행 — "
                                    "이 값은 모델이 모르는 범주로 처리됩니다.")
    if missing:
        warnings.append(f"새 데이터에 없는 열 {len(missing)}개({', '.join(missing[:5])})는 모델의 결측 처리(학습 데이터 기준)로 채웠습니다. "
                        "예측이 부정확할 수 있습니다." + (" 결측 표시 열이 있는 열이라 모든 행이 '비어 있었음'으로 표시되어 예측이 한쪽으로 쏠릴 수 있습니다."
                                                         if set(missing) & _flag_cols(bundle) else ""))
    return X, warnings


def _free(out, name):
    """이미 있는 열 이름이면 뒤에 번호를 붙인다 (예측 결과 파일을 다시 예측할 때)."""
    new, n = name, 1
    while new in out.columns:
        n += 1
        new = f"{name}_{n}"
    return new


def predict(bundle, df):
    """(결과 표, 요약 dict)"""
    task, target, classes = bundle["task"], bundle["target"], bundle.get("classes")
    X, warnings = prepare(bundle, df)
    out = df.copy()
    pred_col = _free(out, f"예측_{target}")
    n_skipped = 0
    if bundle["kind"] == "sklearn":
        model = bundle["model"]
        if task == "classification":
            idx = model.predict(X)
            out[pred_col] = [classes[int(i)] for i in idx]
            proba = model.predict_proba(X)
            # 확률 열은 모델이 학습한 클래스 순서대로 (학습 분할에 없던 희귀 클래스는 확률 열이 없다)
            for j, k in enumerate(model.classes_):
                out[_free(out, f"확률_{classes[int(k)]}")] = np.round(proba[:, j], 4)
            if len(model.classes_) < len(classes):
                lost = [classes[i] for i in range(len(classes)) if i not in set(int(k) for k in model.classes_)]
                warnings.append(f"학습 데이터에 없던 클래스({', '.join(lost)})는 예측되지 않습니다.")
        else:
            out[pred_col] = model.predict(X)
    else:  # statsmodels: 더미 변수 설계행렬을 학습 때 열 순서대로 맞춘다 (모든 피처가 있어야 예측)
        import statsmodels.api as sm

        ok = X.notna().all(axis=1)
        n_skipped = int((~ok).sum())
        if n_skipped:
            warnings.append(f"피처가 비어 있는 {n_skipped}행은 예측하지 않았습니다 (통계 모델은 결측을 채우지 않음).")
        design = pd.get_dummies(X[ok], dtype=float)
        cols = [c for c in bundle["design_columns"] if c != "const"]
        unknown = sorted(set(design.columns) - set(cols) - set(bundle["features"]))
        if unknown:
            warnings.append(f"학습 때 기준 범주였거나 없던 값 {len(unknown)}종({', '.join(unknown[:5])})은 기준 범주로 처리했습니다.")
        design = design.reindex(columns=cols, fill_value=0.0)
        if "const" in bundle["design_columns"]:
            design = sm.add_constant(design, has_constant="add")[bundle["design_columns"]]
        values = np.asarray(bundle["model"].predict(design), dtype=float) if len(design) else np.array([])
        if task == "classification":
            p1 = pd.Series(np.nan, index=X.index)
            p1[ok] = values
            out[pred_col] = np.where(p1.isna(), None, np.where(p1 >= bundle.get("threshold", 0.5), classes[1], classes[0]))
            out[_free(out, f"확률_{classes[0]}")] = np.round(1 - p1, 4)
            out[_free(out, f"확률_{classes[1]}")] = np.round(p1, 4)
        else:
            col = pd.Series(np.nan, index=X.index)
            col[ok] = values
            out[pred_col] = col

    summary = {"n_rows": int(len(df)), "n_predicted": int(out[pred_col].notna().sum()), "warnings": warnings,
               "pred_column": pred_col, "task": task, "target": target}
    valid = out[pred_col].notna()
    if task == "classification":
        summary["distribution"] = {str(k): int(v) for k, v in out.loc[valid, pred_col].value_counts().items()}
    else:
        p = pd.to_numeric(out.loc[valid, pred_col], errors="coerce")
        summary["stats"] = {"mean": float(p.mean()), "min": float(p.min()), "max": float(p.max())} if len(p) else {}
    # 새 데이터에 정답(타겟)이 있으면 성능도 계산 (1 / 1.0 / '1'을 같게 비교)
    if target in df.columns:
        from sklearn import metrics

        if task == "classification":
            truth = df[target].map(canon)
            m = valid & truth.notna()
            if m.any():
                summary["score"] = {"accuracy": float((truth[m] == out.loc[m, pred_col].map(canon)).mean())}
        else:
            truth = pd.to_numeric(df[target], errors="coerce")
            m = valid & truth.notna()
            if m.any():
                pr = pd.to_numeric(out.loc[m, pred_col])
                summary["score"] = {"rmse": float(metrics.root_mean_squared_error(truth[m], pr)),
                                    "r2": float(metrics.r2_score(truth[m], pr)) if m.sum() > 1 else None}
        if "score" in summary:
            summary["score"]["n"] = int(m.sum())
    return out, summary


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    model_path, data_path = argv[1], argv[2]
    out_path = argv[3] if len(argv) > 3 else os.path.splitext(data_path)[0] + "_예측.csv"
    try:
        bundle = joblib.load(model_path)
    except ModuleNotFoundError as e:
        if "pytorch_tabnet" in str(e) or "torch" in str(e):
            raise RuntimeError("신경망(PyTorch·TabNet) 모델입니다. 먼저 torch(와 TabNet이면 pytorch-tabnet)를 설치하세요: "
                               "pip install torch --index-url https://download.pytorch.org/whl/cpu 후 pip install pytorch-tabnet") from None
        raise
    except AttributeError as e:
        if "HermesTabNet" in str(e) or "pytorch_tabnet" in str(e):
            raise RuntimeError("TabNet 모델입니다. 먼저 torch와 pytorch-tabnet을 설치하세요: "
                               "pip install torch --index-url https://download.pytorch.org/whl/cpu 후 pip install pytorch-tabnet") from None
        if "HermesTorchNet" in str(e):
            raise RuntimeError("심층 신경망(PyTorch) 모델입니다. 먼저 torch를 설치하세요: "
                               "pip install torch --index-url https://download.pytorch.org/whl/cpu") from None
        raise
    if not isinstance(bundle, dict) or bundle.get("hermes_model") != 1:
        raise ValueError("헤르메스 모델 파일이 아닙니다.")
    df = read_csv(data_path, os.environ.get("HERMES_ENCODING"), os.environ.get("HERMES_SEP"))
    print(f"[진행 30%] 새 데이터 {len(df):,}행으로 예측합니다", flush=True)
    out, summary = predict(bundle, df)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")  # 엑셀에서 한글이 깨지지 않도록
    print(f"[진행 90%] 예측 완료: {out_path}", flush=True)
    for w in summary["warnings"]:
        print("주의:", w)
    if os.environ.get("HERMES_RESULT"):
        new_cols = [c for c in out.columns if c not in set(df.columns)]
        head = out.loc[:, new_cols + list(df.columns[:40])].head(50)  # 미리보기: 예측 열 + 원래 열 앞 40개, 50행
        preview = head.astype(object).where(head.notna(), None)
        summary["columns"] = [str(c) for c in head.columns]
        summary["preview"] = preview.values.tolist()
        with open(os.environ["HERMES_RESULT"], "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, default=str)
    else:
        print(json.dumps({k: v for k, v in summary.items() if k != "warnings"}, ensure_ascii=False, default=str, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
