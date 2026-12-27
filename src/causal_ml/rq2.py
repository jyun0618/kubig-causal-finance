"""Causal ML (RQ2): 예상을 넘겼을 때의 주가 반응이 '과거에 얼마나 자주 넘겼나(HBR)'에 따라 다른가.

명세: docs/specs/causal-ml-rq2.md (노션 「적용방안」 9주차 설계를 따른다)

RQ2 회귀(src/did_us/rq2.py)가 저장한 회귀 표본 output/rq2/rq2_sample.csv를 읽기만 한다.
  → 회귀와 표본·변수가 완전히 같다 (1,274건, 70개사, 일치 제외). 주가 캐시가 없어도 돌아간다.
  → 파일이 없으면 먼저 `python rq2_pipeline.py`를 실행한다.

처치 T  = Beat (예상을 넘겼으면 1, 못 넘겼으면 0)
결과 Y  = car01 (CAR[0,+1], %p)
X (효과 차이를 볼 특성) = 산업, hbr_b(회사 평균 상회율), hbr_w(평소 대비 상회율), hist_sd, log_dvol
W (통제만)             = pre_car, 분기, 시간에 따라 변하는 변수의 회사 평균 (Mundlak 방식)

LinearDML 계수의 뜻: "특성이 1 SD 클 때, 넘겼을 때와 못 넘겼을 때의 주가 반응 차이가 몇 %p 달라지나".
  회귀의 HBR_beat(−6.73)가 아니라 (HBR_beat − HBR_miss)에 대응한다는 점에 주의한다.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from econml.dml import LinearDML
from econml.dr import LinearDRLearner
from econml.metalearners import SLearner, TLearner, XLearner
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.model_selection import StratifiedGroupKFold

from src.did_us.settings import INDUSTRIES, OUT_DIR

OUT = OUT_DIR / "causal_ml_rq2"
SAMPLE_CSV = OUT_DIR / "rq2" / "rq2_sample.csv"
SEED = 0

INDUSTRY_KO = {"insurance": "보험", "bio": "바이오", "it": "IT"}
BASE_INDUSTRY = "insurance"  # 산업 원핫에서 뺄 기준 산업 (RQ1과 같게)

Y_COL, T_COL, GROUP_COL = "car01", "Beat", "ticker"
X_MAIN = ["hbr_b", "hbr_w", "hist_sd", "log_dvol"]  # 효과 차이를 볼 특성 (표준화)
TIME_VARYING = ["hist_sd", "log_dvol", "pre_car"]    # 회사 평균을 W에 넣을 변수 (hbr의 회사 평균 = hbr_b)
W_CONT = ["pre_car"] + [f"{c}_fmean" for c in TIME_VARYING]
W_CAT = ["quarter"]

FEATURE_KO = {"hbr_b": "회사 평균 상회율 (회사 간)", "hbr_w": "평소 대비 상회율 (회사 내)", "hbr": "과거 상회율 (분해 전)",
              "streak_norm": "연속 상회 횟수", "hist_sd": "실적 변동성", "log_dvol": "규모",
              "ind_bio": "바이오 (보험 대비)", "ind_it": "IT (보험 대비)", "noise": "난수 (의미 없음)"}

# 처치(상회 여부)가 정해진 뒤의 값: X·W에 넣지 않는다
FORBIDDEN = {"sue", "sue_pct", "S", "S_beat", "S_miss", "z_past", "beat", "Beat", "Miss", "cat", "group", "group_1sd",
             "ar_0", "ar_1", "car01", "CAR", "car01_check", "first_miss", "eps_actual"}
PS_CLIP = (0.05, 0.95)  # 상회 확률을 이 범위로 자른다 (겹침이 약한 구간에서 값이 튀지 않게)
LARGE_CAR = 10.0


# ---------------------------------------------------------------- 데이터
def load_sample(path=SAMPLE_CSV):
    """RQ2 회귀 표본 + Causal ML용 변수. hbr = hbr_b + hbr_w."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} 없음. 먼저 `python rq2_pipeline.py`로 RQ2 회귀 표본을 만든다")
    d = pd.read_csv(path)
    need = ["car01", "Beat", "ticker", "industry", "quarter", "beat_rate_8q", "beat_cnt_8q", "beat_streak",
            "hist_sd", "pre_car", "log_dvol", "announce_date"]
    miss = [c for c in need if c not in d]
    if miss:
        raise ValueError(f"rq2_sample.csv에 열이 없음: {miss} (주가 통제 없이 만든 표본이면 --no-price-controls를 빼고 다시 실행)")
    if d[need].isna().any().any():
        raise ValueError(f"결측 있음: {d[need].isna().sum()[lambda s: s > 0].to_dict()}")
    d["announce_date"] = pd.to_datetime(d.announce_date)
    d["hbr"] = d.beat_rate_8q
    d["hbr_b"] = d.groupby("ticker").hbr.transform("mean")  # 회사 평균 (표본 기간 전체 → 사후적 설명용)
    d["hbr_w"] = d.hbr - d.hbr_b
    d["streak_norm"] = d.beat_streak / 8
    for c in TIME_VARYING:
        d[f"{c}_fmean"] = d.groupby("ticker")[c].transform("mean")
    d["hbr_bin"] = pd.cut(d.beat_cnt_8q, [-1, 6, 7, 8], labels=["0~6", "7", "8"]).astype(str)
    return d.reset_index(drop=True)


def design(d, x_cont=X_MAIN, industry=True, w_cont=W_CONT, w_cat=W_CAT, y_col=Y_COL, scale=None):
    """Y, T, X, W, groups. X 연속 특성은 표준화(평균 0, SD 1) → 계수를 '1 SD당'으로 읽는다."""
    x_cont, w_cont = list(x_cont), list(w_cont)
    if scale is None:
        scale = pd.DataFrame({"mean": d[x_cont].mean(), "sd": d[x_cont].std(ddof=0)})
    X = (d[x_cont] - scale["mean"]) / scale["sd"]
    if industry:
        ind = pd.get_dummies(d.industry, prefix="ind", dtype=float).drop(columns=f"ind_{BASE_INDUSTRY}")
        X = pd.concat([ind, X], axis=1)
    W = pd.concat([pd.get_dummies(d[c], prefix=c, drop_first=True, dtype=float) for c in w_cat]
                  + [d[w_cont].astype(float)], axis=1)
    bad = [c for c in list(X.columns) + list(W.columns) if c in FORBIDDEN]
    if bad:
        raise ValueError(f"X/W에 넣으면 안 되는 열: {bad}")
    return dict(Y=d[y_col].to_numpy(float), T=d[T_COL].to_numpy(int), X=X.reset_index(drop=True),
                W=W.reset_index(drop=True), groups=d[GROUP_COL].to_numpy(), scale=scale)


def subset(ds, idx):
    return dict(ds, Y=ds["Y"][idx], T=ds["T"][idx], X=ds["X"].iloc[idx].reset_index(drop=True),
                W=ds["W"].iloc[idx].reset_index(drop=True), groups=ds["groups"][idx])


def xw(ds):
    return np.hstack([ds["X"].to_numpy(float), ds["W"].to_numpy(float)])


# ---------------------------------------------------------------- 모델
# 작은 모델을 쓴다. RQ1과 같은 설정(300그루, 잎 15개)은 이 표본에서 과적합이었다:
#   학습에 안 쓴 회사 기준 상회 확률 logloss 0.375 → 0.326, CAR 예측 R² −0.06 → +0.01
_SMALL = dict(n_estimators=100, learning_rate=0.03, num_leaves=4, min_child_samples=40, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, n_jobs=1, verbose=-1)


def reg(seed=SEED):
    return LGBMRegressor(random_state=seed, **_SMALL)


def clf(seed=SEED):
    return LGBMClassifier(random_state=seed, **_SMALL)


def fit_linear(ds, idx=None, seed=SEED):
    """LinearDML (메인). 교란은 LightGBM으로 걷어내고, 효과 차이는 X의 직선으로 본다. 같은 회사 발표는 같은 묶음."""
    s = slice(None) if idx is None else idx
    est = LinearDML(model_y=reg(seed), model_t=clf(seed), discrete_treatment=True, cv=5, random_state=seed)
    est.fit(ds["Y"][s], ds["T"][s], X=ds["X"].iloc[s], W=ds["W"].iloc[s], groups=ds["groups"][s])
    return est


def fit_dr(ds, seed=SEED):
    """LinearDRLearner (비교 1): 결과 모형과 상회 확률을 함께 쓰는 이중강건 방식, 마지막 단계는 같은 직선."""
    est = LinearDRLearner(model_propensity=clf(seed), model_regression=reg(seed), min_propensity=PS_CLIP[0], cv=5,
                          random_state=seed)
    est.fit(ds["Y"], ds["T"], X=ds["X"], W=ds["W"], groups=ds["groups"])
    return est


def fit_meta(kind, ds, seed=SEED):
    """메타러너 (비교 2 · 참고). W를 따로 받지 않아 X와 W를 붙여 넣는다. cross-fitting이 없어 표본 안 예측이다."""
    Z = xw(ds)
    if kind == "XLearner":
        est = XLearner(models=reg(seed), propensity_model=clf(seed))
    elif kind == "TLearner":
        est = TLearner(models=reg(seed))
    elif kind == "SLearner":
        est = SLearner(overall_model=reg(seed))
    else:
        raise ValueError(kind)
    est.fit(ds["Y"], ds["T"], X=Z)
    return est


LEARNERS = ["LinearDML", "LinearDRLearner", "XLearner", "TLearner", "SLearner"]


def cate(kind, est, ds):
    """이벤트별 예측 효과 (넘겼을 때 − 못 넘겼을 때, %p)."""
    if kind == "LinearDML":
        return np.ravel(est.effect(ds["X"]))
    if kind == "LinearDRLearner":
        return np.ravel(est.effect(ds["X"], T0=0, T1=1))
    return np.ravel(est.effect(xw(ds)))


def coef_table(est, X, kind="LinearDML"):
    """절편 = 평균적인 회사(보험, X 평균)에서의 효과, 계수 = 특성 1 SD당 효과 변화. SE는 EconML 기본값."""
    if kind == "LinearDML":
        ii, ci = est.intercept__inference(), est.coef__inference()
    else:
        ii, ci = est.intercept__inference(T=1), est.coef__inference(T=1)
    lo_i, hi_i = ii.conf_int(alpha=0.05)
    lo, hi = ci.conf_int(alpha=0.05)
    return pd.DataFrame(dict(
        model=kind, term=["(절편)"] + list(X.columns),
        coef=np.r_[np.ravel(ii.point_estimate), np.ravel(ci.point_estimate)].astype(float),
        se=np.r_[np.ravel(ii.stderr), np.ravel(ci.stderr)].astype(float),
        p=np.r_[np.ravel(ii.pvalue()), np.ravel(ci.pvalue())].astype(float),
        ci_low=np.r_[np.ravel(lo_i), np.ravel(lo)].astype(float),
        ci_high=np.r_[np.ravel(hi_i), np.ravel(hi)].astype(float)))


def raw_units(coef, scale):
    """표준화 계수 → 원래 단위. hbr 계열은 '8번 중 1번 더 넘김(+0.125)'당 %p로 바꾼다."""
    out = coef.copy()
    sd = out.term.map(scale["sd"])
    out["x_sd"] = sd
    out["coef_per_unit"] = out.coef / sd
    is_hbr = out.term.isin(["hbr_b", "hbr_w", "hbr", "streak_norm"])
    out["coef_per_one_more_beat"] = np.where(is_hbr, out.coef / sd / 8, np.nan)
    return out


# ---------------------------------------------------------------- 회사 단위 부트스트랩
def _boot_one(b, idx, ds, bins):
    est = fit_linear(ds, idx)
    Xb = ds["X"].iloc[idx]
    eff = np.ravel(est.effect(Xb))
    r = {"b": b, "ate": float(eff.mean()), "coef:(절편)": float(est.intercept_)}
    r.update({f"coef:{c}": float(v) for c, v in zip(ds["X"].columns, np.ravel(est.coef_))})
    for g in ("0~6", "7", "8"):
        m = bins[idx] == g
        r[f"bin:{g}"] = float(eff[m].mean()) if m.any() else np.nan
    r["bin:8 − 0~6"] = r["bin:8"] - r["bin:0~6"]
    return r


def firm_bootstrap(d, ds, n_boot=200, seed=SEED, n_jobs=2):
    """회사 70개를 복원추출해 LinearDML을 다시 추정 → 같은 회사 발표끼리 닮은 점을 반영한 구간.

    두 번 뽑힌 회사의 복사본은 같은 ticker라 같은 cross-fitting 묶음에 들어간다. X 표준화는 원래 표본 기준 그대로.
    """
    from joblib import Parallel, delayed
    groups, bins = ds["groups"], d.hbr_bin.to_numpy()
    firms = np.unique(groups)
    pos = {f: np.flatnonzero(groups == f) for f in firms}
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([pos[f] for f in rng.choice(firms, len(firms), replace=True)]) for _ in range(n_boot)]
    recs = Parallel(n_jobs=n_jobs)(delayed(_boot_one)(b, idx, ds, bins) for b, idx in enumerate(draws))
    return pd.DataFrame(recs)


def boot_summary(draws, prefix):
    cols = [c for c in draws.columns if c.startswith(prefix)]
    s = draws[cols]
    return pd.DataFrame(dict(key=[c[len(prefix):] for c in cols], boot_se=s.std(ddof=1).to_numpy(),
                             boot_ci_low=s.quantile(0.025).to_numpy(), boot_ci_high=s.quantile(0.975).to_numpy()))


# ---------------------------------------------------------------- 겹침 · 이중강건 점수
def crossfit_nuisance(ds, seed=SEED, n_splits=5):
    """회사 단위로 나눈 묶음에서, 학습에 안 쓴 발표에 대해 상회 확률 e와 결과 예측 μ1, μ0을 구한다."""
    Z, T, Y = xw(ds), ds["T"], ds["Y"]
    e, m1, m0 = np.zeros(len(Y)), np.zeros(len(Y)), np.zeros(len(Y))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in cv.split(Z, T, ds["groups"]):
        e[te] = clf(seed).fit(Z[tr], T[tr]).predict_proba(Z[te])[:, 1]
        mu = reg(seed).fit(np.c_[Z[tr], T[tr]], Y[tr])
        m1[te] = mu.predict(np.c_[Z[te], np.ones(len(te))])
        m0[te] = mu.predict(np.c_[Z[te], np.zeros(len(te))])
    return e, m1, m0


def dr_scores(ds, seed=SEED):
    """이벤트별 이중강건 점수 ψ: 평균을 내면 그 집단의 효과가 된다 (모델 모양을 가정하지 않는 확인용)."""
    e_raw, m1, m0 = crossfit_nuisance(ds, seed)
    e = np.clip(e_raw, *PS_CLIP)
    T, Y = ds["T"], ds["Y"]
    psi = m1 - m0 + T * (Y - m1) / e - (1 - T) * (Y - m0) / (1 - e)
    return psi, e_raw


def cluster_mean(y, groups, labels, order):
    """집단별 평균과 회사 클러스터 표준오차 (집단 더미만 넣은 회귀)."""
    D = pd.get_dummies(pd.Categorical(labels, order), dtype=float)
    f = sm.OLS(y, D).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]})
    ci = f.conf_int()
    cnt = pd.Series(labels).value_counts()
    return pd.DataFrame(dict(group=order, n=[int(cnt.get(g, 0)) for g in order], effect=f.params.to_numpy(),
                             se=f.bse.to_numpy(), p=f.pvalues.to_numpy(), ci_low=ci[0].to_numpy(), ci_high=ci[1].to_numpy())), f


def overlap_table(d, e):
    """HBR 구간별 상회·하회 건수와 예측 상회 확률. 확률이 1에 붙어 있으면 그 구간은 비교할 하회 발표가 거의 없다."""
    g = d.assign(e=e)
    t = g.groupby("hbr_bin").agg(n=("e", "size"), n_beat=("Beat", "sum"), e_mean=("e", "mean"), e_p10=("e", lambda s: s.quantile(.1)),
                                 e_median=("e", "median"), e_p90=("e", lambda s: s.quantile(.9)),
                                 n_e_gt95=("e", lambda s: int((s > PS_CLIP[1]).sum())),
                                 n_e_lt05=("e", lambda s: int((s < PS_CLIP[0]).sum()))).reset_index()
    t["n_miss"] = t.n - t.n_beat.astype(int)
    return t


def oof_cate(ds, seed=SEED, n_splits=5):
    """다른 회사들로 학습한 LinearDML이 처음 보는 회사의 발표에 대해 예측한 효과."""
    pred = np.zeros(len(ds["Y"]))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + 100)
    for tr, te in cv.split(ds["X"], ds["T"], ds["groups"]):
        pred[te] = np.ravel(fit_linear(ds, tr, seed).effect(ds["X"].iloc[te]))
    return pred


def blp_gates(ds, psi, pred):
    """BLP: ψ ~ 1 + (예측 효과 − 평균). 기울기가 0보다 크면 '모델이 크다고 한 곳이 실제로도 크다'.
    GATES: 예측 효과 3그룹별 ψ 평균. 작음 < 중간 < 큼 순서가 나오는지."""
    c = pred - pred.mean()
    f = sm.OLS(psi, sm.add_constant(c)).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(ds["groups"])[0]})
    ci = f.conf_int()
    blp = pd.DataFrame(dict(term=["평균 효과", "예측 효과 기울기 (이질성)"], coef=f.params, se=f.bse, p=f.pvalues,
                            ci_low=ci[:, 0], ci_high=ci[:, 1]))
    lab = pd.qcut(pred, 3, labels=["작음", "중간", "큼"]).astype(str)
    gates, _ = cluster_mean(psi, ds["groups"], lab, ["작음", "중간", "큼"])
    gates["pred_mean"] = [float(pred[lab == g].mean()) for g in ["작음", "중간", "큼"]]
    return blp, gates


# ---------------------------------------------------------------- 회귀 비교
def interacted_ols(ds):
    """같은 X·W로 돌린 직선 회귀: car01 ~ Beat + X + Beat×X + W, 회사 클러스터. Beat×X 계수가 LinearDML 계수에 대응한다."""
    X, W, T = ds["X"], ds["W"], ds["T"].astype(float)
    TX = X.mul(T, axis=0).add_prefix("Beat×")
    D = sm.add_constant(pd.concat([pd.Series(T, name="Beat"), X, TX, W], axis=1))
    f = sm.OLS(ds["Y"], D).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(ds["groups"])[0]})
    ci = f.conf_int()
    keep = ["Beat"] + list(TX.columns)
    return pd.DataFrame(dict(model="회귀 (같은 X·W)", term=["(절편)"] + list(X.columns), coef=f.params[keep].to_numpy(),
                             se=f.bse[keep].to_numpy(), p=f.pvalues[keep].to_numpy(),
                             ci_low=ci.loc[keep, 0].to_numpy(), ci_high=ci.loc[keep, 1].to_numpy()))


def beat_ols(ds):
    """평균 효과 비교용: car01 ~ Beat + X + W (상호작용 없음), 회사 클러스터."""
    D = sm.add_constant(pd.concat([pd.Series(ds["T"].astype(float), name="Beat"), ds["X"], ds["W"]], axis=1))
    f = sm.OLS(ds["Y"], D).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(ds["groups"])[0]})
    lo, hi = f.conf_int().loc["Beat"]
    return dict(model="회귀 (같은 X·W, 상호작용 없음)", ate=f.params["Beat"], se=f.bse["Beat"], ci_low=lo, ci_high=hi)


# ---------------------------------------------------------------- 그룹별 효과
def groupings(d):
    t3 = lambda s, lab: pd.qcut(s, 3, labels=lab).astype(str)
    return {"직전 8번 중 상회 횟수": (d.hbr_bin, ["0~6", "7", "8"]),
            "산업": (d.industry.map(INDUSTRY_KO), ["보험", "바이오", "IT"]),
            "규모 3분위": (t3(d.log_dvol, ["소", "중", "대"]), ["소", "중", "대"]),
            "실적 변동성 3분위": (t3(d.hist_sd, ["하", "중", "상"]), ["하", "중", "상"])}


def group_effects(d, effects):
    """effects = {모델 이름: 이벤트별 예측 효과}. 그룹별 평균 (구간 없음: 모델끼리 방향을 비교하는 용도)."""
    rows = []
    for gname, (lab, order) in groupings(d).items():
        lab = np.asarray(lab)
        for g in order:
            m = lab == g
            for model, eff in effects.items():
                rows.append(dict(grouping=gname, group=g, model=model, n=int(m.sum()),
                                 n_miss=int((d.Beat[m] == 0).sum()), effect=float(np.mean(eff[m]))))
    return pd.DataFrame(rows)


def group_dr(d, ds, psi):
    """그룹별 이중강건 평균 효과 + 회사 클러스터 구간, 그리고 HBR 8회 − 0~6회 차이."""
    rows = []
    for gname, (lab, order) in groupings(d).items():
        t, f = cluster_mean(psi, ds["groups"], np.asarray(lab), order)
        rows.append(t.assign(grouping=gname))
        if gname.startswith("직전"):
            c = np.array([-1.0, 0.0, 1.0])
            diff, se = float(c @ f.params), float(np.sqrt(c @ f.cov_params() @ c))
            rows.append(pd.DataFrame([dict(group="8 − 0~6", n=len(psi), effect=diff, se=se, p=float(2 * norm.sf(abs(diff / se))),
                                           ci_low=diff - 1.96 * se, ci_high=diff + 1.96 * se, grouping=gname)]))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- 검증 · 강건성
def with_noise(ds, seed=SEED):
    rng = np.random.default_rng(seed)
    return dict(ds, X=ds["X"].assign(noise=rng.standard_normal(len(ds["Y"]))))


def shuffle_runs(ds, n_rep=20, seed=SEED, n_jobs=2):
    """상회 여부를 무작위로 섞으면 효과와 계수가 0 근처로 나와야 한다."""
    from joblib import Parallel, delayed
    rng = np.random.default_rng(seed)
    sets = [dict(ds, T=rng.permutation(ds["T"])) for _ in range(n_rep)]
    recs = Parallel(n_jobs=n_jobs)(delayed(_spec_record)(s) for s in sets)
    return pd.DataFrame(recs)


def _spec_record(ds, seed=SEED):
    est = fit_linear(ds, seed=seed)
    r = {"ate": float(np.ravel(est.effect(ds["X"])).mean()), "n": len(ds["Y"]), "n_miss": int((ds["T"] == 0).sum()),
         "coef:(절편)": float(est.intercept_)}
    co = coef_table(est, ds["X"]).set_index("term")
    for c in ds["X"].columns:
        r[f"coef:{c}"], r[f"p:{c}"] = float(co.coef[c]), float(co.p[c])
    return r


def robustness(d, e_raw):
    """LinearDML을 조건만 바꿔 다시 추정. p는 EconML 기본값(같은 회사 발표 간 상관 미반영)이라 참고용."""
    base = design(d)
    large = (d.car01.abs() <= LARGE_CAR).to_numpy()
    trim = (e_raw >= PS_CLIP[0]) & (e_raw <= PS_CLIP[1])
    specs = [("메인", base, SEED),
             ("산업을 X에서 뺌", design(d, industry=False), SEED),
             ("연속 상회 횟수를 X에 추가", design(d, x_cont=X_MAIN + ["streak_norm"]), SEED),
             ("상회율을 나누지 않음 (hbr 하나)", design(d, x_cont=["hbr", "hist_sd", "log_dvol"]), SEED),
             ("세부 업종을 W에 추가", design(d, w_cat=W_CAT + ["subgroup"]), SEED),
             (f"상회 확률 {PS_CLIP[0]}~{PS_CLIP[1]} 밖 제외", subset(design(d[trim], scale=base["scale"]), slice(None)), SEED),
             (f"|CAR| > {LARGE_CAR:g}%p 제외", design(d[large], scale=base["scale"]), SEED)]
    specs += [(f"시드 {s}", base, s) for s in (1, 2, 3, 4)]
    return pd.DataFrame([dict(spec=name, **_spec_record(ds, seed)) for name, ds, seed in specs])


# ---------------------------------------------------------------- 보조: 넘긴 발표 안에서 상회율의 수준 효과 (H2-A1에 직접 대응)
# 메인(처치 = 상회 여부)이 보는 것은 '넘김 − 못 넘김' 차이가 상회율에 따라 달라지는가이다.
# 회귀의 H2-A1(−6.73)은 '넘긴 발표끼리, 상회율이 높으면 CAR 수준이 낮은가'라서 질문이 다르다.
# 그래서 넘긴 발표만 놓고, 처치를 상회율(hbr, 0~1)로 둔 DML을 따로 돌려 회귀 값과 나란히 본다.
LEVEL_SPECS = {  # 이름: (처치 열, 추가 통제)
    "회사 간 + 회사 내 (회귀 메인 −6.73에 대응)": ("hbr", []),
    "회사 내만 (처치 = 평소 대비 상회율, 기업 FE −2.90에 대응)":
        ("hbr_w", ["hbr_b", "hist_sd_fmean", "log_dvol_fmean", "pre_car_fmean", "sue_fmean"]),
}


def level_design(d, t_col="hbr", extra_w=()):
    """회사 내 버전은 처치를 hbr_w(= hbr − 회사 평균)로 둔다. 회사 평균을 통제변수로만 넣으면
    나무 모델이 회사 간 차이를 다 걷어내지 못해 '회사 내'가 되지 않는다."""
    b = d[d.Beat == 1].reset_index(drop=True)
    b["sue_fmean"] = b.groupby("ticker").sue.transform("mean")
    iq = pd.get_dummies(b.industry + "_" + b.quarter, prefix="iq", drop_first=True, dtype=float)  # 산업×분기
    W = pd.concat([iq, b[["sue", "hist_sd", "pre_car", "log_dvol"] + list(extra_w)].astype(float)], axis=1)
    return dict(Y=b.car01.to_numpy(float), T=b[t_col].to_numpy(float), W=W, groups=b.ticker.to_numpy())


def _level_fit(ls, idx=None, seed=SEED):
    s = slice(None) if idx is None else idx
    est = LinearDML(model_y=reg(seed), model_t=reg(seed), discrete_treatment=False, cv=5, random_state=seed)
    est.fit(ls["Y"][s], ls["T"][s], X=None, W=ls["W"].iloc[s], groups=ls["groups"][s])
    return float(np.ravel(est.intercept_)[0])


def _level_ols(ls):
    D = sm.add_constant(pd.concat([pd.Series(ls["T"], name="hbr"), ls["W"]], axis=1), has_constant="add")
    f = sm.OLS(ls["Y"], D).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(ls["groups"])[0]})
    lo, hi = f.conf_int().loc["hbr"]
    return f.params["hbr"], f.bse["hbr"], f.pvalues["hbr"], lo, hi


def level_effect(d, n_boot=200, seed=SEED, n_jobs=2):
    """넘긴 발표만: 상회율 0 → 1일 때 CAR[0,+1] 차이 (%p). 8번 중 1번 더 넘김 = 값 ÷ 8."""
    from joblib import Parallel, delayed
    rows = []
    for name, (t_col, extra) in LEVEL_SPECS.items():
        ls = level_design(d, t_col, extra)
        firms = np.unique(ls["groups"])
        pos = {f: np.flatnonzero(ls["groups"] == f) for f in firms}
        rng = np.random.default_rng(seed)
        draws = [np.concatenate([pos[f] for f in rng.choice(firms, len(firms), replace=True)]) for _ in range(n_boot)]
        bs = np.array(Parallel(n_jobs=n_jobs)(delayed(_level_fit)(ls, idx) for idx in draws))
        rows.append(dict(spec=name, model="DML (LightGBM으로 통제)", coef=_level_fit(ls), se=bs.std(ddof=1),
                         ci_low=np.quantile(bs, .025), ci_high=np.quantile(bs, .975), ci="회사 부트스트랩", n=len(ls["Y"])))
        c, se, p, lo, hi = _level_ols(ls)
        rows.append(dict(spec=name, model="회귀 (같은 통제, 직선)", coef=c, se=se, p=p, ci_low=lo, ci_high=hi, ci="회사 클러스터", n=len(ls["Y"])))
    out = pd.DataFrame(rows)
    out["per_one_more_beat"] = out.coef / 8
    return out


# ---------------------------------------------------------------- 그림
C_MAIN, C_REG, C_DR = "#257de0", "#00b894", "#f47230"
LEARNER_COLORS = {"이중강건 평균 (모형 가정 없음)": "#191919", "LinearDML": C_MAIN, "LinearDRLearner": C_DR, "XLearner": "#8e5bd6",
                  "TLearner": "#999999", "SLearner": "#cccccc"}
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#bbbbbb"


def _font():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for f in ("AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
        if f in names:
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False


def _style(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)
    ax.tick_params(colors=AXIS, labelcolor=TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT2)
    ax.yaxis.label.set_color(TEXT2)


def _finish(fig, path, top=1.0):
    import matplotlib.pyplot as plt
    fig.tight_layout(rect=(0, 0, 1, top))
    if path is not None:
        fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return fig


def plot_overlap(d, e, path=None):
    """HBR 구간별 예측 상회 확률 분포 (상회 · 하회 발표를 나눠서)."""
    import matplotlib.pyplot as plt
    _font()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    bins = np.linspace(0, 1, 21)
    for ax, g in zip(axes, ["0~6", "7", "8"]):
        m = (d.hbr_bin == g).to_numpy()
        ax.hist(e[m & (d.Beat == 1).to_numpy()], bins=bins, color=C_MAIN, alpha=0.75, label="넘긴 발표")
        ax.hist(e[m & (d.Beat == 0).to_numpy()], bins=bins, color=C_DR, alpha=0.9, label="못 넘긴 발표")
        for x in PS_CLIP:
            ax.axvline(x, color=TEXT2, lw=0.8, ls="--")
        ax.set_title(f"직전 8번 중 {g}회 상회 (n={int(m.sum())}, 하회 {int((m & (d.Beat == 0).to_numpy()).sum())}건)", fontsize=10, color=TEXT)
        ax.set_xlabel("모델이 예측한 '이번에 넘길 확률'")
        _style(ax)
    axes[0].set_ylabel("발표 수")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("겹침 점검: 자주 넘기던 회사일수록 '못 넘긴 발표'가 드물다 (점선 = 0.05, 0.95)", fontsize=11, x=0.01, ha="left", y=0.99)
    return _finish(fig, path, top=0.95)


def plot_coef(coef, ols, path=None):
    """LinearDML 계수(회사 부트스트랩 95% 구간)와 같은 X·W 회귀의 Beat×X 계수(회사 클러스터)를 나란히."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    _font()
    terms = [t for t in coef.term if t != "(절편)"]
    fig, ax = plt.subplots(figsize=(7.8, 0.55 * len(terms) + 1.8))
    co, ol = coef.set_index("term"), ols.set_index("term")
    for i, t in enumerate(terms):
        r = co.loc[t]
        ax.plot([r.boot_ci_low, r.boot_ci_high], [i - 0.13] * 2, color=C_MAIN, lw=1.8, solid_capstyle="round")
        ax.plot(r.coef, i - 0.13, "o", color=C_MAIN, ms=7, mec="white", mew=1)
        r = ol.loc[t]
        ax.plot([r.ci_low, r.ci_high], [i + 0.13] * 2, color=C_REG, lw=1.8, solid_capstyle="round")
        ax.plot(r.coef, i + 0.13, "o", color=C_REG, ms=7, mec="white", mew=1)
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_yticks(range(len(terms)), [FEATURE_KO.get(t, t) for t in terms])
    ax.invert_yaxis()
    ax.set_xlabel("특성이 1 SD 클 때(산업은 보험 대비) '넘김 − 못 넘김' 반응 차이의 변화 (%p)")
    _style(ax, "x")
    ax.legend(handles=[Line2D([], [], color=C_MAIN, marker="o", ms=7, lw=1.8, label="LinearDML (회사 부트스트랩 95%)"),
                       Line2D([], [], color=C_REG, marker="o", ms=7, lw=1.8, label="회귀, 같은 X·W (회사 클러스터 95%)")],
              frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
    fig.suptitle("어떤 특성에서 '넘겼을 때의 추가 반응'이 달라지나", fontsize=11, x=0.01, ha="left", y=0.99)
    return _finish(fig, path, top=0.95)


def plot_hbr_bins(gdr, ge, boot=None, path=None):
    """상회 횟수 구간별 '넘김 − 못 넘김' 효과: 이중강건 평균(구간 있음)과 모델별 평균 예측."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    _font()
    order = ["0~6", "7", "8"]
    g0 = "직전 8번 중 상회 횟수"
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    dr = gdr[(gdr.grouping == g0) & gdr.group.isin(order)].set_index("group")
    models = [m for m in LEARNER_COLORS if m in set(ge.model)]
    off = np.linspace(-0.3, 0.3, len(models) + 1)
    for i, g in enumerate(order):
        r = dr.loc[g]
        ax.plot([i + off[0]] * 2, [r.ci_low, r.ci_high], color=TEXT, lw=1.8, solid_capstyle="round")
        ax.plot(i + off[0], r.effect, "s", color=TEXT, ms=7, mec="white", mew=1)
        for k, m in enumerate(models):
            v = ge[(ge.grouping == g0) & (ge.group == g) & (ge.model == m)].effect.iloc[0]
            if m == "LinearDML" and boot is not None:
                b = boot.set_index("key").loc[g]
                ax.plot([i + off[k + 1]] * 2, [b.boot_ci_low, b.boot_ci_high], color=LEARNER_COLORS[m], lw=1.8, solid_capstyle="round")
            ax.plot(i + off[k + 1], v, "o", color=LEARNER_COLORS[m], ms=7, mec="white", mew=1)
    ax.axhline(0, color=TEXT2, lw=1)
    n = dr.n.astype(int)
    ax.set_xticks(range(3), [f"{g}회\n(n={n[g]})" for g in order])
    ax.set_xlim(-0.6, 2.6)
    ax.set_xlabel("직전 8번의 발표 중 예상을 넘긴 횟수")
    ax.set_ylabel("넘겼을 때 − 못 넘겼을 때 CAR[0,+1] (%p)")
    _style(ax)
    h = [Line2D([], [], color=TEXT, marker="s", ms=7, lw=1.8, label="이중강건 평균 (회사 클러스터 95%)")]
    h += [Line2D([], [], color=LEARNER_COLORS[m], marker="o", ms=7, ls="", label=m) for m in models]
    ax.legend(handles=h, frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
    fig.suptitle("자주 넘기던 회사일수록 '넘김 − 못 넘김' 차이가 작은가", fontsize=11, x=0.01, ha="left", y=0.99)
    return _finish(fig, path, top=0.95)


def plot_gates(gates, blp, path=None):
    import matplotlib.pyplot as plt
    _font()
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    for i, r in gates.reset_index(drop=True).iterrows():
        ax.plot([i, i], [r.ci_low, r.ci_high], color=C_MAIN, lw=1.8, solid_capstyle="round")
        ax.plot(i, r.effect, "o", color=C_MAIN, ms=8, mec="white", mew=1)
        ax.plot(i, r.pred_mean, "o", mfc="white", mec=C_MAIN, mew=1.5, ms=8)
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_xticks(range(3), [f"예측 {g}" for g in gates.group])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("넘김 − 못 넘김 CAR[0,+1] (%p)")
    b = blp.iloc[1]
    ax.set_title(f"처음 보는 회사에서의 확인: 찬 점 = 실제(이중강건), 빈 점 = 모델 예측\n이질성 기울기 {b.coef:.2f} (p={b.p:.3f}), 1에 가깝고 0과 다르면 통과",
                 fontsize=9.5, color=TEXT, loc="left")
    _style(ax)
    return _finish(fig, path)


def plot_level(lv, path=None):
    """보조 분석: 넘긴 발표 안에서 상회율 0 → 1일 때 CAR 수준 차이. DML과 같은 통제의 회귀를 나란히."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    _font()
    specs = list(dict.fromkeys(lv.spec))
    fig, ax = plt.subplots(figsize=(7.8, 3.4))
    for i, sp in enumerate(specs):
        for k, (m, c) in enumerate([("DML (LightGBM으로 통제)", C_MAIN), ("회귀 (같은 통제, 직선)", C_REG)]):
            r = lv[(lv.spec == sp) & (lv.model == m)].iloc[0]
            y = i + (k - 0.5) * 0.26
            ax.plot([r.ci_low, r.ci_high], [y, y], color=c, lw=1.8, solid_capstyle="round")
            ax.plot(r.coef, y, "o", color=c, ms=7, mec="white", mew=1)
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_yticks(range(len(specs)), ["회사 간 + 회사 내", "회사 내만\n(평소 대비 상회율)"])
    ax.invert_yaxis()
    ax.set_xlabel("넘긴 발표끼리: 과거 상회율 0 → 1일 때 CAR[0,+1] 차이 (%p). 8번 중 1번 더 넘김 = ÷ 8")
    _style(ax, "x")
    ax.legend(handles=[Line2D([], [], color=C_MAIN, marker="o", ms=7, lw=1.8, label="DML (회사 부트스트랩 95%)"),
                       Line2D([], [], color=C_REG, marker="o", ms=7, lw=1.8, label="회귀, 같은 통제 (회사 클러스터 95%)")],
              frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
    fig.suptitle("보조: 자주 넘기던 회사는 넘겨도 덜 오르는가 (수준 효과)", fontsize=11, x=0.01, ha="left", y=0.99)
    return _finish(fig, path, top=0.93)
