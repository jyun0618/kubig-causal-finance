"""Causal ML (RQ1): 놀라움 점수(z_past)가 주가 반응(CAR[0,+1])에 주는 효과가 회사별로 어떻게 다른가.

명세: docs/specs/causal-ml-rq1.md

공통 파이프라인이 저장한 output/{industry}/events.csv를 읽기만 한다 (다시 만들지 않는다).
주가 캐시(data/raw/us/prices.csv)에서 계산해 붙이는 변수:
  - pre_car, log_dvol: src.did_us.rq2.add_price_controls 그대로
  - vol_pre: 평소 주가 변동성 = t−60 ~ t−21 일별 초과수익률(SPY 대비)의 표준편차 (이 파일에서 새로 계산)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from econml.dml import CausalForestDML, LinearDML
from lightgbm import LGBMRegressor

from src.did_us.events import build_market
from src.did_us.rq2 import add_price_controls
from src.did_us.rq3 import load_events
from src.did_us.settings import INDUSTRIES, OUT_DIR, RAW_DIR, Params

OUT = OUT_DIR / "causal_ml"
SEED = 0

INDUSTRY_KO = {"insurance": "보험", "bio": "바이오", "it": "IT"}
BASE_INDUSTRY = "insurance"  # 산업 원핫에서 뺄 기준 산업

# 변수 역할 (명세 2장)
T_COL = "z_past"   # 처치: 회사 직전 8분기 대비 놀라움 점수
# 처치 정의 비교용 (잣대 비교): z_past = (SUE − 평소 평균) ÷ 평소 SD,  sue_dev = (SUE − 평소 평균) 그대로 (%, 주가 대비)
TREATMENTS = {"z_past": "놀라움 점수 (평소 대비, 평소 SD로 나눔)",
              "sue_dev": "SUE − 평소 평균 (% 그대로, 평소 SD로 나누지 않음)"}
Y_COL = "car01"    # 결과: CAR[0,+1], %p
GROUP_COL = "ticker"
X_CONT = ["log_dvol", "hist_sd", "beat_rate_8q", "vol_pre"]  # 효과 차이를 볼 특성 (표준화)
W_CAT = ["quarter", "subgroup"]                               # 통제만 하는 변수 (원핫)
W_CONT = ["pre_car"]

# 발표 당일 이후에 정해지는 값, 처치를 변형한 값: X·W에 절대 넣지 않는다
FORBIDDEN = {"sue", "sue_pct", "sue_pct_c", "beat", "group", "group_1sd", "ar_-1", "ar_0", "ar_1",
             "car01", "car01_check", "Surprise(%)", "eps_actual", "first_miss"}

CAR_TOL = 1e-3  # car01_check와 car01의 허용 차이 (%p)


# ---------------------------------------------------------------- 데이터 준비
# 표본 이름 → 설명. main = 기존 70개사 (events.csv). x_* = 확장 표본 (src/causal_ml/expand.py가 만든 events_expanded.csv)
SAMPLES = {
    "main": "기존 70개사",
    "x_orig_gics": "기존 70개사, 통제용 세부 업종만 GICS로 (확장 표본과 같은 정의인지 확인용)",
    "x_new": "새 회사만",
    "x_all": "기존 + 새 회사",
    "x_all_clean": "기존 + 새 회사, 새 회사의 점검 표시(flag_eps · flag_date) 건 제외",
}


def load_sample(root=OUT_DIR, sample="main"):
    """메인 표본(in_main_sample). sample로 확장 표본을 고른다."""
    if sample == "main":
        ev = load_events(root, INDUSTRIES)
        d = ev[ev.in_main_sample.astype(str).str.lower().eq("true")].copy()
    else:
        from src.causal_ml.expand import EVENTS_X
        d = pd.read_csv(EVENTS_X)
        if sample == "x_orig_gics":
            d = d[d.source == "original"]
        elif sample == "x_new":
            d = d[d.source == "new"]
        elif sample == "x_all_clean":
            d = d[~((d.source == "new") & (d.flag_eps.astype(bool) | d.flag_date.astype(bool)))]
        elif sample != "x_all":
            raise ValueError(f"모르는 표본: {sample}")
    d["announce_date"] = pd.to_datetime(d.announce_date)
    return d.reset_index(drop=True)


def add_vol_pre(ev, prices_path=None, lo=60, hi=20):
    """vol_pre = std(AR[t−60 : t−20, c]) → t−60 ~ t−21 일별 초과수익률(%, SPY 대비)의 표준편차.

    add_price_controls와 같은 Market 행렬·인덱스(t0i)를 쓴다. 결측일은 빼고 계산한다 (표본 SD, ddof=1).
    """
    path = Path(prices_path or RAW_DIR / "prices.csv")
    if not path.exists():
        raise FileNotFoundError(f"{path} 없음. `from src.did_us.run import prepare; prepare()`를 한 번 실행")
    M = build_market(pd.read_csv(path, parse_dates=["date"]), Params())
    AR = M.ar()
    T = len(M.cal)
    out = []
    for r in ev.itertuples():
        c, t = M.col.get(r.ticker), int(r.t0i)
        if c is None or t - lo < 0 or t >= T:
            out.append(np.nan)
            continue
        w = AR[t - lo:t - hi, c]
        out.append(np.nanstd(w, ddof=1) if np.isfinite(w).sum() >= 2 else np.nan)
    ev = ev.copy()
    ev["vol_pre"] = out
    return ev


def check_car01(d, tol=CAR_TOL):
    """주가 캐시로 다시 계산한 CAR[0,+1]이 events.csv의 car01과 같은지. 어긋나면 멈춘다."""
    diff = (d.car01_check - d.car01).abs()
    res = dict(n=len(d), n_missing_check=int(d.car01_check.isna().sum()), max_abs_diff=float(diff.max()),
               n_over_tol=int((diff > tol).sum()), tol=tol)
    if res["n_missing_check"] or res["n_over_tol"]:
        bad = d.loc[diff.isna() | (diff > tol), ["ticker", "announce_date", "car01", "car01_check"]]
        raise ValueError(f"car01_check 불일치: {res}\n{bad.head(20)}")
    return res


def prepare_data(prices_path=None, check=True, sample="main"):
    """메인 표본 + pre_car · log_dvol · vol_pre. check=True면 car01 일치를 확인한다. 확장 표본은 확장 주가 캐시를 쓴다."""
    if sample != "main" and prices_path is None:
        from src.causal_ml.expand import PRICES_X
        prices_path = PRICES_X
    d = load_sample(sample=sample)
    d = add_price_controls(d, prices_path)
    d = add_vol_pre(d, prices_path)
    d["sue_dev"] = add_sue_dev(d)
    if check:
        check_car01(d)
    return d


def add_sue_dev(d):
    """sue_dev = z_past × max(hist_sd, sd_floor) = (SUE − 직전 8분기 평균), z_past와 같은 지점(±5 SD)에서 잘린 값.

    z_past와 '평소 SD로 나누기'만 다르고 나머지(표본 · 이상치 처리)는 같다. 단위: 주가 대비 %.
    """
    return d.z_past * np.maximum(d.hist_sd, d.sd_floor)


# ---------------------------------------------------------------- 모델 입력
def design(d, scale=None, t_col=T_COL):
    """Y, T, X, W, groups와 X 표준화에 쓴 평균·SD.

    X: 산업 원핫(기준 = 보험 제외) + 연속 특성 표준화(평균 0, SD 1 → LinearDML 계수를 '1 SD당'으로 읽는다)
    W: quarter · subgroup 원핫(첫 범주 제외) + pre_car
    scale: 다른 표본의 평균·SD로 표준화할 때 (큰 발표 제외 분석에서 메인 표본 기준을 써 계수 단위를 맞춘다)
    """
    used = [Y_COL, t_col, GROUP_COL, "industry"] + X_CONT + W_CAT + W_CONT
    miss = d[used].isna().sum()
    if miss.any():
        raise ValueError(f"결측 있음: {miss[miss > 0].to_dict()}")

    if scale is None:
        scale = pd.DataFrame({"mean": d[X_CONT].mean(), "sd": d[X_CONT].std(ddof=0)})
    X = (d[X_CONT] - scale["mean"]) / scale["sd"]
    ind = pd.get_dummies(d.industry, prefix="ind", dtype=float)
    X = pd.concat([ind.drop(columns=f"ind_{BASE_INDUSTRY}"), X], axis=1)

    W = pd.concat([pd.get_dummies(d[c], prefix=c, drop_first=True, dtype=float) for c in W_CAT]
                  + [d[W_CONT].astype(float)], axis=1)

    bad = [c for c in list(X.columns) + list(W.columns) if c in FORBIDDEN or c.startswith("z_")]
    if bad:
        raise ValueError(f"X/W에 넣으면 안 되는 열: {bad}")
    return dict(Y=d[Y_COL].to_numpy(float), T=d[t_col].to_numpy(float), X=X, W=W,
                groups=d[GROUP_COL].to_numpy(), scale=scale)


# ---------------------------------------------------------------- 모델 (명세 3장)
def lgbm():
    """nuisance 모델 (model_y, model_t). n_jobs=1: 작은 데이터에서 스레드 경합을 막고 결과를 재현 가능하게 한다."""
    return LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30,
                         random_state=SEED, n_jobs=1, verbose=-1)


def fit_linear(ds, idx=None):
    """LinearDML. idx를 주면 그 행만 쓴다 (부트스트랩용). 같은 회사 발표는 같은 cross-fitting 묶음에 넣는다."""
    s = slice(None) if idx is None else idx
    est = LinearDML(model_y=lgbm(), model_t=lgbm(), discrete_treatment=False, cv=5, random_state=SEED)
    est.fit(ds["Y"][s], ds["T"][s], X=ds["X"].iloc[s], W=ds["W"].iloc[s], groups=ds["groups"][s])
    return est


def fit_forest(ds, idx=None, n_jobs=8):
    """CausalForestDML (명세 3장). honest=True 기본값.

    주의: 최종 숲의 하위표본 추출은 회사 단위가 아니라 발표 단위다 (econml 0.17 구현).
    그래서 숲의 기본 신뢰구간은 같은 회사 발표끼리의 상관을 반영하지 않아 좁게 나올 수 있다.
    """
    s = slice(None) if idx is None else idx
    est = CausalForestDML(model_y=lgbm(), model_t=lgbm(), discrete_treatment=False, cv=5,
                          n_estimators=2000, min_samples_leaf=40, honest=True, random_state=SEED, n_jobs=n_jobs)
    est.fit(ds["Y"][s], ds["T"][s], X=ds["X"].iloc[s], W=ds["W"].iloc[s], groups=ds["groups"][s])
    return est


def fit_model(kind, ds, idx=None, n_jobs=8):
    return fit_linear(ds, idx) if kind == "LinearDML" else fit_forest(ds, idx, n_jobs)


def subset(ds, idx):
    """design() 결과에서 행 idx만 남긴다."""
    return dict(ds, Y=ds["Y"][idx], T=ds["T"][idx], X=ds["X"].iloc[idx].reset_index(drop=True),
                W=ds["W"].iloc[idx].reset_index(drop=True), groups=ds["groups"][idx])


def forest_importance_table(est, X):
    """숲이 효과 차이를 가르는 데 각 특성을 얼마나 썼나 (합 = 1). 원인이라는 뜻이 아니다."""
    imp = np.ravel(est.feature_importances_)
    return (pd.DataFrame(dict(feature=list(X.columns), importance=imp))
            .sort_values("importance", ascending=False).reset_index(drop=True))


def groupings(d):
    """표2 그룹별 평균 CATE의 그룹 (원래 단위로 나눈다). 3분위는 전체 표본 기준."""
    t3 = lambda s: pd.qcut(s, 3, labels=["하", "중", "상"]).astype(str)
    return {
        "산업": d.industry.map(INDUSTRY_KO),
        "규모 (log_dvol) 3분위": size_tertile(d).astype(str),
        "과거 상회 횟수 (beat_cnt_8q)": pd.cut(d.beat_cnt_8q, [-1, 6, 7, 8], labels=["0~6", "7", "8"]).astype(str),
        "예측 난이도 (hist_sd) 3분위": t3(d.hist_sd),
        "평소 변동성 (vol_pre) 3분위": t3(d.vol_pre),
    }


GROUP_ORDER = {"산업": ["보험", "바이오", "IT"], "규모 (log_dvol) 3분위": ["소", "중", "대"],
               "과거 상회 횟수 (beat_cnt_8q)": ["0~6", "7", "8"]}


def group_cate_table(est, X, d, model):
    """그룹별 평균 CATE (놀라움 1점당 CAR[0,+1] %p)와 EconML 기본 신뢰구간."""
    rows = []
    for gname, lab in groupings(d).items():
        order = GROUP_ORDER.get(gname, ["하", "중", "상"])
        for g in order:
            m = (lab == g).to_numpy()
            if not m.any():
                continue
            inf = est.ate_inference(X=X[m])
            lo, hi = inf.conf_int_mean(alpha=0.05)
            rows.append(dict(model=model, grouping=gname, group=g, n=int(m.sum()), n_firms=int(d.ticker[m].nunique()),
                             cate=float(inf.mean_point), se=float(inf.stderr_mean), ci_low=float(lo), ci_high=float(hi)))
    return pd.DataFrame(rows)


FEATURE_KO = {"vol_pre": "평소 변동성", "hist_sd": "예측 난이도", "log_dvol": "규모",
              "beat_rate_8q": "과거 상회 비율", "ind_bio": "바이오 (보험 대비)", "ind_it": "IT (보험 대비)"}
# 특성 → (그룹별 CATE의 그룹 이름, 높은 쪽, 낮은 쪽). 차이 = 높은 쪽 − 낮은 쪽 → LinearDML 계수와 부호가 같은 방향
GAP = {"vol_pre": ("평소 변동성 (vol_pre) 3분위", "상", "하"),
       "hist_sd": ("예측 난이도 (hist_sd) 3분위", "상", "하"),
       "log_dvol": ("규모 (log_dvol) 3분위", "대", "소"),
       "beat_rate_8q": ("과거 상회 횟수 (beat_cnt_8q)", "8", "0~6"),
       "ind_bio": ("산업", "바이오", "보험"),
       "ind_it": ("산업", "IT", "보험")}


def model_comparison(coef, imp, gc):
    """두 모델이 같은 특성을 가리키는가: LinearDML 계수 · 숲 중요도 · 그룹별 CATE 차이를 특성별로 나란히."""
    cate = gc.set_index(["model", "grouping", "group"]).cate
    imp = imp.assign(rank=np.arange(1, len(imp) + 1)).set_index("feature")
    co = coef.set_index("term")
    rows = []
    for f, (g, hi, lo) in GAP.items():
        gap_l = cate[("LinearDML", g, hi)] - cate[("LinearDML", g, lo)]
        gap_f = cate[("CausalForestDML", g, hi)] - cate[("CausalForestDML", g, lo)]
        c = co.loc[f]
        rows.append(dict(
            feature=f, name=FEATURE_KO[f],
            linear_coef=c.coef, linear_boot_ci_low=c.boot_ci_low, linear_boot_ci_high=c.boot_ci_high,
            linear_sig_firm_boot=bool(c.boot_ci_low > 0 or c.boot_ci_high < 0),
            forest_importance=imp.loc[f, "importance"], forest_rank=int(imp.loc[f, "rank"]),
            group_gap=f"{hi} − {lo}", gap_linear=gap_l, gap_forest=gap_f,
            same_direction=bool(np.sign(c.coef) == np.sign(gap_l) == np.sign(gap_f))))
    return pd.DataFrame(rows)


def x_corr(d):
    """회사 특성끼리의 순위 상관 (Spearman). 서로 같이 다니는 특성은 효과 차이를 따로 떼어 읽기 어렵다."""
    return d[X_CONT].corr(method="spearman")


# ---------------------------------------------------------------- 표3 검증 (명세 4장)
MODELS = ("LinearDML", "CausalForestDML")
N_REP = {"shuffle": {"LinearDML": 20, "CausalForestDML": 5}, "subsample": {"LinearDML": 20, "CausalForestDML": 10}}


def _record(est, kind, X):
    """한 번 추정한 결과에서 ATE와 특성별 값(LinearDML 계수 / 숲 중요도)을 뽑는다."""
    r = {"ate": float(est.ate(X))}
    vals = np.ravel(est.coef_) if kind == "LinearDML" else np.ravel(est.feature_importances_)
    r.update({f"{'coef' if kind == 'LinearDML' else 'imp'}:{c}": float(v) for c, v in zip(X.columns, vals)})
    return r


def _fit_record(kind, ds_i, n_jobs):
    return _record(fit_model(kind, ds_i, n_jobs=n_jobs), kind, ds_i["X"])


def run_many(kind, ds_list, n_jobs=8, log=None):
    """여러 데이터에 같은 모델을 추정. LinearDML은 데이터별로 병렬, 숲은 숲 안에서 병렬."""
    from joblib import Parallel, delayed
    if kind == "LinearDML":
        return Parallel(n_jobs=n_jobs)(delayed(_fit_record)(kind, s, 1) for s in ds_list)
    out = []
    for k, s in enumerate(ds_list):
        out.append(_fit_record(kind, s, n_jobs))
        if log:
            log(f"  {kind} {k + 1}/{len(ds_list)}")
    return out


def _slope(g, label):
    """실제 기울기: car01 ~ z_past + 분기 더미, 회사 클러스터 표준오차."""
    import statsmodels.formula.api as smf
    f = smf.ols(f"{Y_COL} ~ {T_COL} + C(quarter)", data=g).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(g[GROUP_COL])[0]})
    lo, hi = f.conf_int().loc[T_COL]
    return dict(group=label, n=len(g), n_firms=g[GROUP_COL].nunique(), pred_cate_mean=g.pred.mean(),
                slope=f.params[T_COL], se=f.bse[T_COL], p=f.pvalues[T_COL], ci_low=lo, ci_high=hi)


def time_split(d, ds, kind, cutoff_year=2025):
    """2022~2024년으로 학습 → 2025~2026년 발표의 CATE 예측 → 예측 3그룹별 실제 기울기가 큼 > 중간 > 작음인가."""
    year = d.announce_date.dt.year.to_numpy()
    tr, te = np.flatnonzero(year < cutoff_year), np.flatnonzero(year >= cutoff_year)
    est = fit_model(kind, ds, tr)
    dt = d.iloc[te].assign(pred=np.ravel(est.effect(ds["X"].iloc[te]))).reset_index(drop=True)
    dt["pred_group"] = pd.qcut(dt.pred, 3, labels=["작음", "중간", "큼"]).astype(str)
    rows = [_slope(dt, "전체 (2025~2026)")] + [_slope(dt[dt.pred_group == g], g) for g in ["작음", "중간", "큼"]]
    return pd.DataFrame(rows).assign(model=kind, n_train=len(tr))


def shuffle_sets(ds, n_rep, seed=SEED):
    """z_past를 무작위로 섞은 데이터 n_rep개 (진짜 효과가 없는 상황을 만든다)."""
    rng = np.random.default_rng(seed)
    return [dict(ds, T=rng.permutation(ds["T"])) for _ in range(n_rep)]


def subsample_sets(ds, n_rep, frac=0.8, seed=SEED):
    """회사의 80%를 비복원으로 뽑은 데이터 n_rep개."""
    rng = np.random.default_rng(seed)
    firms = np.unique(ds["groups"])
    k = int(round(frac * len(firms)))
    out = []
    for _ in range(n_rep):
        pick = rng.choice(firms, k, replace=False)
        out.append(subset(ds, np.flatnonzero(np.isin(ds["groups"], pick))))
    return out


def with_noise(ds, seed=SEED):
    """의미 없는 N(0,1) 열 'noise'를 X에 추가."""
    rng = np.random.default_rng(seed)
    return dict(ds, X=ds["X"].assign(noise=rng.standard_normal(len(ds["Y"]))))


def _ranks(vals, kind):
    """특성 순위: 숲은 중요도, LinearDML은 연속 특성(표준화)의 |계수| (산업 더미는 단위가 달라 뺀다)."""
    if kind == "LinearDML":
        vals = vals[[c for c in vals.index if c in X_CONT]].abs()
    return vals.rank(ascending=False, method="min").astype(int)


def subsample_summary(runs, full_ate, full_vals, kind):
    """80% 재표본: ATE 분포, 특성별 값 · 부호 일치 · 순위 일치 · 1위 일치 비율."""
    pre = "coef:" if kind == "LinearDML" else "imp:"
    vals = runs[[c for c in runs.columns if c.startswith(pre)]].rename(columns=lambda c: c[len(pre):])
    full_rank = _ranks(full_vals, kind)
    run_rank = vals.apply(lambda r: _ranks(r, kind), axis=1)
    top = full_rank.idxmin()
    rows = [dict(model=kind, item="ATE", full=full_ate, mean=runs.ate.mean(), sd=runs.ate.std(), min=runs.ate.min(),
                 max=runs.ate.max())]
    for f in vals.columns:
        r = dict(model=kind, item=f, full=full_vals[f], mean=vals[f].mean(), sd=vals[f].std(),
                 min=vals[f].min(), max=vals[f].max())
        if kind == "LinearDML":
            r["share_same_sign"] = float((np.sign(vals[f]) == np.sign(full_vals[f])).mean())
        if f in full_rank.index:
            r.update(full_rank=int(full_rank[f]), mean_rank=float(run_rank[f].mean()),
                     share_same_rank=float((run_rank[f] == full_rank[f]).mean()))
        rows.append(r)
    out = pd.DataFrame(rows)
    out["share_top1_same"] = float((run_rank.idxmin(axis=1) == top).mean())
    out["top1_full"] = top
    return out


def _samples(industry):
    """(표 이름, 행 마스크): 전체 + 산업별."""
    industry = np.asarray(industry)
    return [("전체", np.ones(len(industry), bool))] + [(INDUSTRY_KO[i], industry == i) for i in INDUSTRIES]


def ate_table(est, X, industry, model):
    """표1 한 줄: 놀라움 1점당 CAR[0,+1] (%p)의 평균 효과, EconML 기본 신뢰구간."""
    rows = []
    for name, m in _samples(industry):
        inf = est.ate_inference(X=X[m])
        lo, hi = inf.conf_int_mean(alpha=0.05)
        rows.append(dict(model=model, sample=name, n=int(m.sum()), ate=float(inf.mean_point), se=float(inf.stderr_mean),
                         ci_low=float(lo), ci_high=float(hi)))
    return pd.DataFrame(rows)


def linear_coef_table(est, X):
    """표2 LinearDML 계수: 각 특성이 1 SD 늘 때(산업은 보험 대비) 놀라움 1점당 효과가 몇 %p 달라지나."""
    ii, ci = est.intercept__inference(), est.coef__inference()
    lo_i, hi_i = ii.conf_int(alpha=0.05)
    lo, hi = ci.conf_int(alpha=0.05)
    terms = ["(절편)"] + list(X.columns)
    return pd.DataFrame(dict(
        term=terms,
        coef=np.r_[ii.point_estimate, ci.point_estimate].astype(float),
        se=np.r_[ii.stderr, ci.stderr].astype(float),
        p=np.r_[ii.pvalue(), ci.pvalue()].astype(float),
        ci_low=np.r_[lo_i, lo].astype(float), ci_high=np.r_[hi_i, hi].astype(float)))


def nuisance_table(est, model):
    """cross-fitting 각 묶음에서 학습에 안 쓴 발표로 잰 R². T: 회사 특성으로 놀라움 점수를 맞히는 정도."""
    rows = []
    for nm, scores in [("T: 놀라움 점수 z_past", est.nuisance_scores_t), ("Y: CAR[0,+1]", est.nuisance_scores_y)]:
        for k, r2 in enumerate(np.ravel(scores)):
            rows.append(dict(model=model, nuisance=nm, fold=k + 1, r2=float(r2)))
    return pd.DataFrame(rows)


def _boot_one(b, idx, ds, ind):
    est = fit_linear(ds, idx)
    Xb, ib = ds["X"].iloc[idx], ind[idx]
    r = {"b": b}
    for name, m in _samples(ib):
        r[f"ate:{name}"] = float(est.ate(Xb[m])) if m.any() else np.nan
    r["coef:(절편)"] = float(est.intercept_)
    r.update({f"coef:{c}": float(v) for c, v in zip(ds["X"].columns, np.ravel(est.coef_))})
    return r


def firm_bootstrap_linear(d, ds, n_boot=200, seed=SEED, n_jobs=8):
    """회사 단위 부트스트랩: 회사 70개를 복원추출해 LinearDML을 다시 추정 (같은 회사 발표끼리의 상관을 반영).

    한 회사가 두 번 뽑히면 두 복사본은 같은 ticker라 같은 cross-fitting 묶음에 들어간다 (학습·평가 섞임 방지).
    X 표준화는 원래 표본 기준 그대로 둔다 (계수 단위를 맞추려고).
    뽑기는 먼저 순서대로 정해 두고 추정만 병렬로 돌린다 → n_jobs와 상관없이 결과가 같다.
    """
    from joblib import Parallel, delayed

    groups, ind = ds["groups"], d.industry.to_numpy()
    firms = np.unique(groups)
    pos = {f: np.flatnonzero(groups == f) for f in firms}
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([pos[f] for f in rng.choice(firms, len(firms), replace=True)]) for _ in range(n_boot)]
    recs = Parallel(n_jobs=n_jobs)(delayed(_boot_one)(b, idx, ds, ind) for b, idx in enumerate(draws))
    return pd.DataFrame(recs)


def boot_summary(draws, prefix):
    """부트스트랩 결과 → 이름별 SE, 2.5·97.5% 백분위 신뢰구간."""
    cols = [c for c in draws.columns if c.startswith(prefix)]
    s = draws[cols]
    return pd.DataFrame(dict(key=[c[len(prefix):] for c in cols], boot_se=s.std(ddof=1).to_numpy(),
                             boot_ci_low=s.quantile(0.025).to_numpy(), boot_ci_high=s.quantile(0.975).to_numpy()))


LARGE_CAR = 10.0  # 큰 발표 제외: |car01| > 10 (%p)
REG_LARGE_SPEC = "|CAR[0,+1]|>10%p 제외"  # 기존 회귀 강건성에서 같은 기준의 행 이름


def regression_rows(drop_large=False):
    """표1 비교용: 기존 회귀(산업별, 고정효과 포함)의 연속처치 값. drop_large면 같은 기준의 강건성 값."""
    if drop_large:
        s = pd.read_csv(OUT_DIR / "combined" / "robustness_all.csv")
        s = s[s.spec.eq(REG_LARGE_SPEC)]
    else:
        s = pd.read_csv(OUT_DIR / "combined" / "sector_comparison.csv")
    s = s[s.analysis.eq("연속처치")]
    return pd.DataFrame(dict(model="회귀 (기존)", sample=s.industry.map(INDUSTRY_KO), n=s.n_events.astype(int),
                             ate=s.coef, se=s.se, ci_low=s.ci_low, ci_high=s.ci_high)).reset_index(drop=True)


MODEL_ORDER = ["회귀 (기존)", "LinearDML", "CausalForestDML"]
SAMPLE_ORDER = ["전체", "보험", "바이오", "IT"]


def upsert(path, new, key="model"):
    """같은 모델의 기존 행을 지우고 새 행을 넣는다 (단계별로 표를 채우기 위해)."""
    path = Path(path)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=new.columns)
    out = pd.concat([old[~old[key].isin(new[key].unique())], new], ignore_index=True)
    if "sample" in out:
        out = out.assign(_m=out[key].map(MODEL_ORDER.index), _s=out["sample"].map(SAMPLE_ORDER.index))
        out = out.sort_values(["_m", "_s"]).drop(columns=["_m", "_s"])
    out.to_csv(path, index=False)
    return out


# ---------------------------------------------------------------- 1단계 점검 표
def missing_table(d):
    cols = [Y_COL, T_COL, GROUP_COL, "industry"] + X_CONT + W_CAT + W_CONT + ["beat_cnt_8q"]
    return pd.DataFrame({"variable": cols, "n_missing": [int(d[c].isna().sum()) for c in cols]})


def summary_table(d):
    """연속 변수 요약통계 (전체 · 산업별, 표준화 전 원래 단위)."""
    cols = [T_COL, Y_COL] + X_CONT + W_CONT
    rows = []
    for name, g in [("전체", d)] + [(INDUSTRY_KO[i], d[d.industry == i]) for i in INDUSTRIES]:
        s = g[cols].describe(percentiles=[0.25, 0.5, 0.75]).T
        s.insert(0, "sample", name)
        rows.append(s.reset_index().rename(columns={"index": "variable"}))
    return pd.concat(rows, ignore_index=True)


def size_tertile(d):
    """규모(log_dvol) 3분위 (전체 표본 기준). 표2 그룹별 CATE와 같은 구간."""
    return pd.qcut(d.log_dvol, 3, labels=["소", "중", "대"])


def overlap_table(d):
    """산업 × 규모 3분위 칸별 z_past 분포. 큰 서프라이즈(|z_past| > 1)가 거의 없는 칸을 찾는다."""
    g = d.assign(size3=size_tertile(d), abs_gt1=d[T_COL].abs() > 1, pos_gt1=d[T_COL] > 1, neg_lt1=d[T_COL] < -1)
    t = (g.groupby(["industry", "size3"], observed=False)
         .agg(n=(T_COL, "size"), n_firms=(GROUP_COL, "nunique"),
              z_mean=(T_COL, "mean"), z_sd=(T_COL, "std"),
              z_p10=(T_COL, lambda s: s.quantile(0.1)), z_median=(T_COL, "median"), z_p90=(T_COL, lambda s: s.quantile(0.9)),
              n_abs_gt1=("abs_gt1", "sum"), n_pos_gt1=("pos_gt1", "sum"), n_neg_lt1=("neg_lt1", "sum"))
         .reset_index())
    t["industry"] = pd.Categorical(t.industry, INDUSTRIES, ordered=True)
    return t.sort_values(["industry", "size3"]).reset_index(drop=True)


def _korean_font():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for f in ("AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"):
        if f in names:
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False


def plot_overlap(d, path=None):
    """산업 × 규모 3분위별 z_past 박스플롯. 칸 아래에 건수와 |z_past| > 1 건수를 적는다."""
    import matplotlib.pyplot as plt
    _korean_font()
    g = d.assign(size3=size_tertile(d))
    t = overlap_table(d)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, ind in zip(axes, INDUSTRIES):
        data = [g.loc[(g.industry == ind) & (g.size3 == s), T_COL].to_numpy() for s in ["소", "중", "대"]]
        ax.boxplot(data, tick_labels=["소", "중", "대"], whis=(5, 95), showfliers=True,
                   flierprops=dict(marker=".", ms=3, alpha=0.5))
        ax.axhline(0, color="gray", lw=0.8)
        for y in (-1, 1):
            ax.axhline(y, color="gray", lw=0.6, ls="--")
        for k, s in enumerate(["소", "중", "대"]):
            r = t[(t.industry == ind) & (t.size3 == s)].iloc[0]
            ax.text(k + 1, -5.6, f"n={r.n}\n|z|>1: {r.n_abs_gt1}", ha="center", va="top", fontsize=8)
        ax.set_title(INDUSTRY_KO[ind])
        ax.set_xlabel("규모 3분위 (평균 거래대금, 전체 표본 기준)")
        ax.set_ylim(-7.2, 5.5)
    axes[0].set_ylabel("놀라움 점수 z_past")
    fig.suptitle("겹침 점검: 산업 × 규모별 놀라움 점수 분포 (상자 = 25~75%, 수염 = 5~95%)", fontsize=10)
    fig.tight_layout()
    return _finish(fig, path)


# ---------------------------------------------------------------- 결과 그림 (정적 이미지)
# 색은 모델(entity)을 따른다: 모든 그림에서 같은 모델 = 같은 색. 기본 팔레트 1~3번 슬롯.
COLORS = {"LinearDML": "#257de0", "CausalForestDML": "#f47230", "회귀 (기존)": "#00b894"}
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#bbbbbb"
CI_NOTE = ("95% 구간: LinearDML = 회사 단위 부트스트랩, CausalForestDML = EconML 기본(같은 회사 발표 간 상관 미반영, 좁게 나올 수 있음), "
           "회귀 = 회사 클러스터")


def _finish(fig, path):
    import matplotlib.pyplot as plt
    if path is not None:
        fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return fig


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


def _ci(r):
    """LinearDML은 회사 부트스트랩 구간이 있으면 그것을, 없으면 기본 구간."""
    if "boot_ci_low" in r and pd.notna(r.get("boot_ci_low")):
        return r["boot_ci_low"], r["boot_ci_high"]
    return r["ci_low"], r["ci_high"]


def _header(fig, title, handles, ncol=None):
    """tight_layout 뒤에 호출: 범례는 그림 바로 위, 제목은 그 위 (저장할 때 bbox_inches='tight'로 함께 담긴다)."""
    fig.tight_layout()
    fig.legend(handles=handles, loc="lower center", ncol=ncol or len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0), labelcolor=TEXT)
    fig.text(0.01, 1.0 + 0.45 / fig.get_figheight(), title, ha="left", va="bottom", fontsize=11, color=TEXT)


def _model_handles(models, extra=()):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COLORS[m], marker="o", ms=7, lw=1.5, label=m) for m in models]
    return h + list(extra)


def plot_ate(t1, path=None, title="표1. 평균 효과: 놀라움 점수 1점당 CAR[0,+1]"):
    """산업별 평균 효과 (점 = 추정값, 선 = 95% 구간), 모델별로 나란히."""
    import matplotlib.pyplot as plt
    _korean_font()
    models = [m for m in MODEL_ORDER if m in set(t1.model)]
    samples = SAMPLE_ORDER
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    off = np.linspace(-0.22, 0.22, len(models))
    for k, m in enumerate(models):
        for i, s in enumerate(samples):
            r = t1[(t1.model == m) & (t1["sample"] == s)]
            if r.empty:
                continue
            r = r.iloc[0]
            lo, hi = _ci(r)
            y = i + off[k]
            ax.plot([lo, hi], [y, y], color=COLORS[m], lw=1.5, solid_capstyle="round")
            ax.plot(r.ate, y, "o", color=COLORS[m], ms=7, mec="white", mew=1)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(range(len(samples)), samples)
    ax.invert_yaxis()
    ax.set_xlabel("놀라움 1점당 CAR[0,+1] (%p)")
    _style(ax, "x")
    _header(fig, title, _model_handles(models))
    fig.text(0.01, -0.02, CI_NOTE, fontsize=7.5, color=TEXT2, va="top")
    return _finish(fig, path)


def plot_group_cate(gc, path=None):
    """그룹별 평균 CATE: 특성마다 작은 그림 하나, 두 모델을 나란히."""
    import matplotlib.pyplot as plt
    _korean_font()
    names = {"산업": "산업", "규모 (log_dvol) 3분위": "규모 3분위", "과거 상회 횟수 (beat_cnt_8q)": "직전 8번 중 상회 횟수",
             "예측 난이도 (hist_sd) 3분위": "실적 예측 난이도 3분위", "평소 변동성 (vol_pre) 3분위": "평소 주가 변동성 3분위"}
    groups = list(dict.fromkeys(gc.grouping))
    models = [m for m in MODEL_ORDER if m in set(gc.model)]
    fig, axes = plt.subplots(1, len(groups), figsize=(13, 3.8), sharey=True)
    off = np.linspace(-0.13, 0.13, len(models))
    for ax, g in zip(axes, groups):
        sub = gc[gc.grouping == g]
        labels = list(dict.fromkeys(sub.group))
        for k, m in enumerate(models):
            for i, lab in enumerate(labels):
                r = sub[(sub.model == m) & (sub.group == lab)].iloc[0]
                ax.plot([i + off[k]] * 2, [r.ci_low, r.ci_high], color=COLORS[m], lw=1.5, solid_capstyle="round")
                ax.plot(i + off[k], r.cate, "o", color=COLORS[m], ms=7, mec="white", mew=1)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.set_title(names.get(g, g), fontsize=10, color=TEXT)
        ax.axhline(0, color=AXIS, lw=1)
        _style(ax, "y")
    axes[0].set_ylabel("평균 CATE (놀라움 1점당 %p)")
    _header(fig, "표2. 그룹별 평균 효과 (점 = 추정값, 선 = EconML 기본 95% 구간)", _model_handles(models))
    return _finish(fig, path)


def plot_time_split(ts, path=None):
    """시간 분할 검증: 예측 3그룹별 예측 효과(빈 점)와 2025~2026년 실제 기울기(찬 점 + 95% 구간)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    _korean_font()
    models = [m for m in MODEL_ORDER if m in set(ts.model)]
    labels = ["작음", "중간", "큼"]
    fig, ax = plt.subplots(figsize=(7, 4))
    off = np.linspace(-0.15, 0.15, len(models))
    for k, m in enumerate(models):
        sub = ts[ts.model == m].set_index("group")
        for i, lab in enumerate(labels):
            r = sub.loc[lab]
            x = i + off[k]
            ax.plot([x, x], [r.ci_low, r.ci_high], color=COLORS[m], lw=1.5, solid_capstyle="round")
            ax.plot(x, r.slope, "o", color=COLORS[m], ms=7, mec="white", mew=1)
            ax.plot(x, r.pred_cate_mean, "o", mfc="white", mec=COLORS[m], mew=1.5, ms=7)
    overall = ts[ts.group.str.startswith("전체")].slope.iloc[0]
    ax.axhline(overall, color=TEXT2, lw=1, ls="--")
    ax.text(1.5, overall + 0.05, f"2025~2026년 전체\n실제 기울기 {overall:.2f}", va="bottom", ha="center", fontsize=8, color=TEXT2)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks(range(len(labels)), [f"예측 {x}" for x in labels])
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_ylabel("놀라움 1점당 CAR[0,+1] (%p)")
    _style(ax, "y")
    extra = [Line2D([], [], color=TEXT2, marker="o", ls="", ms=7, label="실제 (2025~2026)"),
             Line2D([], [], color=TEXT2, marker="o", mfc="white", ls="", ms=7, mew=1.5, label="모델이 예측한 값")]
    _header(fig, "표3-1. 시간 분할 검증: 예측한 순서(작음 < 중간 < 큼)가 실제로도 나오나", _model_handles(models, extra), ncol=4)
    return _finish(fig, path)


def plot_main_vs_excl(cmp1, path=None):
    """메인(찬 점) vs 큰 발표 제외(빈 점) 평균 효과. 선은 두 값을 잇는다."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    _korean_font()
    models = [m for m in MODEL_ORDER if m in set(cmp1.model)]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    off = np.linspace(-0.22, 0.22, len(models))
    for k, m in enumerate(models):
        for i, s in enumerate(SAMPLE_ORDER):
            r = cmp1[(cmp1.model == m) & (cmp1["sample"] == s)]
            if r.empty:
                continue
            r, y = r.iloc[0], i + off[k]
            ax.plot([r.ate_main, r.ate_excl], [y, y], color=COLORS[m], lw=1.5, alpha=0.6)
            ax.plot(r.ate_main, y, "o", color=COLORS[m], ms=7, mec="white", mew=1)
            ax.plot(r.ate_excl, y, "o", mfc="white", mec=COLORS[m], mew=1.5, ms=7)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(range(len(SAMPLE_ORDER)), SAMPLE_ORDER)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("놀라움 1점당 CAR[0,+1] (%p)")
    _style(ax, "x")
    extra = [Line2D([], [], color=TEXT2, marker="o", ls="", ms=7, label="전체 발표"),
             Line2D([], [], color=TEXT2, marker="o", mfc="white", ls="", ms=7, mew=1.5, label="|CAR| > 10%p 제외")]
    _header(fig, "큰 발표 제외: 평균 효과가 얼마나 줄어드나", _model_handles(models, extra), ncol=5)
    return _finish(fig, path)


# ---------------------------------------------------------------- 표본 확장 비교 그림
SAMPLE_LABEL = {"main": "기존 70개사", "x_new": "새 회사만", "x_all": "합친 전체", "x_all_clean": "합친 전체\n(의심 건 제외)"}


def plot_ate_by_sample(t1s, path=None):
    """표본별 평균 효과 (전체). t1s = {표본: table1_ate}. LinearDML = 회사 부트스트랩 구간, 숲 = 기본 구간."""
    import matplotlib.pyplot as plt
    _korean_font()
    smp = [s for s in SAMPLE_LABEL if s in t1s]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    off = np.linspace(-0.12, 0.12, len(MODELS))
    for k, m in enumerate(MODELS):
        for i, s in enumerate(smp):
            r = t1s[s][(t1s[s].model == m) & (t1s[s]["sample"] == "전체")]
            if r.empty:
                continue
            r = r.iloc[0]
            lo, hi = _ci(r)
            ax.plot([i + off[k]] * 2, [lo, hi], color=COLORS[m], lw=1.5, solid_capstyle="round")
            ax.plot(i + off[k], r.ate, "o", color=COLORS[m], ms=7, mec="white", mew=1)
    ax.set_xticks(range(len(smp)), [SAMPLE_LABEL[s] for s in smp])
    ax.set_xlim(-0.5, len(smp) - 0.5)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("놀라움 1점당 CAR[0,+1] (%p)")
    _style(ax, "y")
    _header(fig, "표본별 평균 효과: 회사를 늘려도 그대로인가", _model_handles(MODELS))
    fig.text(0.01, -0.02, CI_NOTE, fontsize=7.5, color=TEXT2, va="top")
    return _finish(fig, path)


def plot_coef_by_sample(coefs, path=None):
    """표본별 LinearDML 계수 (연속 특성 1 SD당) + 회사 부트스트랩 95% 구간. coefs = {표본: table2_lineardml_coef}."""
    import matplotlib.pyplot as plt
    _korean_font()
    smp = [s for s in SAMPLE_LABEL if s in coefs]
    fig, axes = plt.subplots(1, len(X_CONT), figsize=(13, 3.8), sharey=True)
    order = ["vol_pre", "hist_sd", "log_dvol", "beat_rate_8q"]
    for ax, f in zip(axes, order):
        for i, s in enumerate(smp):
            r = coefs[s].set_index("term").loc[f]
            sig = r.boot_ci_low > 0 or r.boot_ci_high < 0
            c = COLORS["LinearDML"]
            ax.plot([i, i], [r.boot_ci_low, r.boot_ci_high], color=c, lw=1.5, solid_capstyle="round")
            ax.plot(i, r.coef, "o", ms=7, mew=1.5, mec=c if not sig else "white", mfc="white" if not sig else c)
        ax.axhline(0, color=TEXT2, lw=1)
        ax.set_xticks(range(len(smp)), [SAMPLE_LABEL[s] for s in smp], fontsize=8)
        ax.set_xlim(-0.5, len(smp) - 0.5)
        ax.set_title(FEATURE_KO[f], fontsize=10, color=TEXT)
        _style(ax, "y")
    axes[0].set_ylabel("1 SD당 효과 변화 (%p)")
    from matplotlib.lines import Line2D
    c = COLORS["LinearDML"]
    h = [Line2D([], [], color=c, marker="o", ls="", ms=7, mec="white", label="회사 단위로도 유의 (구간이 0 밖)"),
         Line2D([], [], color=c, marker="o", ls="", ms=7, mfc="white", mew=1.5, label="우연과 구분 안 됨 (구간이 0 포함)")]
    _header(fig, "표본별 LinearDML 계수: 어떤 회사 특성에서 효과가 달라지나 (선 = 회사 부트스트랩 95% 구간)", h)
    return _finish(fig, path)


# ---------------------------------------------------------------- 잣대 비교 그림
def plot_scale_compare(tabs, path=None):
    """예측 난이도 3그룹별 효과 ÷ 평균 효과. tabs = {패널 제목: scale_compare.csv}.
    찬 점 · 실선 = 평소 대비 점수(z_past), 빈 점 · 점선 = 같은 % 기준(sue_dev). 평평할수록 투자자 판단에 맞는 잣대."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    _korean_font()
    fig, axes = plt.subplots(1, len(tabs), figsize=(5.2 * len(tabs), 3.9), sharey=True, squeeze=False)
    x = [0, 1, 2]
    for ax, (title, t) in zip(axes[0], tabs.items()):
        for m in MODELS:
            for treat, filled, ls in [("z_past", True, "-"), ("sue_dev", False, "--")]:
                r = t[(t.model == m) & (t.treatment == treat)].iloc[0]
                y = [r.rel_low, r.rel_mid, r.rel_high]
                ax.plot(x, y, color=COLORS[m], lw=1.5, ls=ls, alpha=0.9)
                ax.plot(x, y, "o", ms=7, color=COLORS[m], mfc=COLORS[m] if filled else "white", mec=COLORS[m] if not filled else "white",
                        mew=1.5 if not filled else 1)
        ax.axhline(1, color=TEXT2, lw=1, ls=":")
        ax.set_xticks(x, ["하\n(안정적)", "중", "상\n(들쭉날쭉)"])
        ax.set_xlim(-0.4, 2.4)
        ax.set_ylim(0, 1.8)
        ax.set_title(title, fontsize=10, color=TEXT)
        ax.set_xlabel("실적 예측 난이도 3그룹 (평소 서프라이즈가 들쭉날쭉한 정도)")
        _style(ax, "y")
    axes[0][0].set_ylabel("그룹 효과 ÷ 평균 효과")
    h = _model_handles(MODELS, [Line2D([], [], color=TEXT2, marker="o", ls="-", ms=7, mec="white", label="평소 대비 점수 (지금 처치)"),
                                Line2D([], [], color=TEXT2, marker="o", mfc="white", ls="--", ms=7, mew=1.5, label="같은 % 기준 (평소로 안 나눔)")])
    _header(fig, "잣대 비교: 어느 잣대로 재야 회사 간 반응이 평평한가 (점선 1 = 평균과 같음)", h, ncol=4)
    return _finish(fig, path)
