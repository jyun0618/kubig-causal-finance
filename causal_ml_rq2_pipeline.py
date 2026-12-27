"""Causal ML (RQ2) 전체 실행 → output/causal_ml_rq2/ 에 CSV · 그림 저장.

    python causal_ml_rq2_pipeline.py              # 모든 단계 (data → linear → compare → validate → robust → level → figures)
    python causal_ml_rq2_pipeline.py data linear  # 일부 단계만
    python causal_ml_rq2_pipeline.py --n-boot 50  # 회사 부트스트랩 횟수 (기본 200)

명세: docs/specs/causal-ml-rq2.md
입력은 RQ2 회귀 표본 output/rq2/rq2_sample.csv 하나다 (없으면 먼저 `python rq2_pipeline.py`). 주가 캐시는 필요 없다.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.causal_ml import rq2  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

OUT = rq2.OUT
N_JOBS = min(8, os.cpu_count() or 1)


def log(msg):
    print(msg, flush=True)


def _load():
    d = rq2.load_sample()
    return d, rq2.design(d)


def _scores(ds):
    """이중강건 점수와 상회 확률 (한 번 계산해 파일로 두고 단계끼리 같이 쓴다)."""
    path = OUT / "event_scores.csv"
    if path.exists():
        s = pd.read_csv(path)
        if len(s) == len(ds["Y"]):
            return s.psi.to_numpy(), s.e.to_numpy()
    psi, e = rq2.dr_scores(ds)
    return psi, e


def step_data():
    d, ds = _load()
    psi, e = rq2.dr_scores(ds)
    pd.DataFrame(dict(eid=d.eid, ticker=d.ticker, hbr_bin=d.hbr_bin, Beat=d.Beat, e=e, psi=psi)).to_csv(OUT / "event_scores.csv", index=False)
    check = pd.DataFrame([
        dict(item="표본 수 (RQ2 회귀 표본)", value=len(d)), dict(item="회사 수", value=d.ticker.nunique()),
        dict(item="넘긴 발표 (Beat=1)", value=int(d.Beat.sum())), dict(item="못 넘긴 발표 (Beat=0)", value=int((d.Beat == 0).sum())),
        *[dict(item=f"표본 수: {rq2.INDUSTRY_KO[i]}", value=int((d.industry == i).sum())) for i in rq2.INDUSTRIES],
        dict(item="X 열 수", value=ds["X"].shape[1]), dict(item="W 열 수", value=ds["W"].shape[1]),
        dict(item="상회율(hbr) 분산 중 회사 내 변동 비중", value=round(float(d.hbr_w.var(ddof=0) / d.hbr.var(ddof=0)), 3)),
        dict(item="기간 내내 상회율이 1인 회사 수", value=int((d.groupby("ticker").hbr.min() == 1).sum())),
        dict(item="상회 확률 AUC (학습에 안 쓴 회사 기준)", value=round(float(__import__("sklearn.metrics").metrics.roc_auc_score(ds["T"], e)), 3)),
    ])
    check.to_csv(OUT / "data_check.csv", index=False)
    ds["scale"].to_csv(OUT / "x_scale.csv")
    d[rq2.X_MAIN + ["streak_norm"]].corr(method="spearman").to_csv(OUT / "x_corr.csv")
    ov = rq2.overlap_table(d, e)
    ov.to_csv(OUT / "overlap.csv", index=False)
    rq2.plot_overlap(d, e, OUT / "figures" / "overlap.png")
    log(check.to_string(index=False))
    log(ov.round(3).to_string(index=False))


def step_linear(n_boot):
    d, ds = _load()
    psi, _ = _scores(ds)
    est = rq2.fit_linear(ds)
    coef = rq2.coef_table(est, ds["X"])
    log(f"회사 부트스트랩 {n_boot}회 ...")
    draws = rq2.firm_bootstrap(d, ds, n_boot=n_boot, n_jobs=N_JOBS)
    draws.to_csv(OUT / "bootstrap_lineardml.csv", index=False)
    bc = rq2.boot_summary(draws, "coef:").rename(columns={"key": "term"})
    coef = rq2.raw_units(coef.merge(bc, on="term", how="left"), ds["scale"])
    coef["sig_firm_boot"] = (coef.boot_ci_low > 0) | (coef.boot_ci_high < 0)
    coef.insert(2, "name", coef.term.map(rq2.FEATURE_KO).fillna(coef.term))
    coef.to_csv(OUT / "table2_lineardml_coef.csv", index=False)
    rq2.boot_summary(draws, "bin:").to_csv(OUT / "bootstrap_hbr_bins.csv", index=False)

    eff = rq2.cate("LinearDML", est, ds)
    ba = rq2.boot_summary(draws, "ate").iloc[0]
    dr_all, _ = rq2.cluster_mean(psi, ds["groups"], np.repeat("전체", len(psi)), ["전체"])
    t1 = pd.DataFrame([
        dict(model="LinearDML", ate=float(eff.mean()), se=ba.boot_se, ci_low=ba.boot_ci_low, ci_high=ba.boot_ci_high, ci="회사 부트스트랩"),
        dict(model="이중강건 평균 (모형 가정 없음)", ate=dr_all.effect[0], se=dr_all.se[0], ci_low=dr_all.ci_low[0], ci_high=dr_all.ci_high[0], ci="회사 클러스터"),
        dict(**rq2.beat_ols(ds), ci="회사 클러스터"),
        dict(model="단순 평균 차이 (넘긴 발표 − 못 넘긴 발표)", ate=float(d.car01[d.Beat == 1].mean() - d.car01[d.Beat == 0].mean())),
    ])
    t1.to_csv(OUT / "table1_ate.csv", index=False)
    nu = pd.DataFrame([dict(nuisance=n, fold=k + 1, score=float(v)) for n, sc in
                       [("T: 상회 여부 (정확도)", est.nuisance_scores_t), ("Y: CAR[0,+1] (R²)", est.nuisance_scores_y)]
                       for k, v in enumerate(np.ravel(sc))])
    nu.to_csv(OUT / "nuisance_scores.csv", index=False)
    log(t1.round(3).to_string(index=False))
    log(coef.round(3).to_string(index=False))


def step_compare():
    d, ds = _load()
    psi, _ = _scores(ds)
    ols = rq2.interacted_ols(ds)
    dr = rq2.fit_dr(ds)
    coefs = pd.concat([ols, rq2.coef_table(dr, ds["X"], "LinearDRLearner")], ignore_index=True)
    coefs.insert(2, "name", coefs.term.map(rq2.FEATURE_KO).fillna(coefs.term))
    coefs.to_csv(OUT / "table2_coef_compare.csv", index=False)
    effects = {"LinearDML": rq2.cate("LinearDML", rq2.fit_linear(ds), ds), "LinearDRLearner": rq2.cate("LinearDRLearner", dr, ds)}
    for k in ("XLearner", "TLearner", "SLearner"):
        effects[k] = rq2.cate(k, rq2.fit_meta(k, ds), ds)
    ge = rq2.group_effects(d, effects)
    ge.to_csv(OUT / "table2_group_effects_by_learner.csv", index=False)
    gdr = rq2.group_dr(d, ds, psi)
    gdr.to_csv(OUT / "table2_group_dr.csv", index=False)
    log(coefs.round(3).to_string(index=False))
    log(ge.pivot_table(index=["grouping", "group"], columns="model", values="effect", sort=False).round(2).to_string())
    log(gdr.round(3).to_string(index=False))


def step_validate():
    d, ds = _load()
    psi, _ = _scores(ds)
    log("처음 보는 회사에서의 예측 (BLP · GATES) ...")
    pred = rq2.oof_cate(ds)
    blp, gates = rq2.blp_gates(ds, psi, pred)
    blp.to_csv(OUT / "table3_blp.csv", index=False)
    gates.to_csv(OUT / "table3_gates.csv", index=False)
    log(blp.round(3).to_string(index=False)); log(gates.round(3).to_string(index=False))

    log("상회 여부 섞기 ...")
    sh = rq2.shuffle_runs(ds, n_rep=20, n_jobs=N_JOBS)
    sh.to_csv(OUT / "table3_shuffle_runs.csv", index=False)
    real = rq2._spec_record(ds)
    cols = ["ate"] + [c for c in sh.columns if c.startswith("coef:") and c != "coef:(절편)"]
    shs = pd.DataFrame(dict(item=cols, real=[real[c] for c in cols], shuffled_mean=sh[cols].mean().to_numpy(),
                            shuffled_sd=sh[cols].std().to_numpy(),
                            share_abs_ge_real=[(sh[c].abs() >= abs(real[c])).mean() for c in cols]))
    shs.to_csv(OUT / "table3_shuffle.csv", index=False)
    log(shs.round(3).to_string(index=False))

    nz = rq2._spec_record(rq2.with_noise(ds))
    pl = rq2._spec_record(rq2.design(d, y_col="pre_car", w_cont=[c for c in rq2.W_CONT if not c.startswith("pre_car")]))
    dsp = rq2.design(d, y_col="pre_car", w_cont=[c for c in rq2.W_CONT if not c.startswith("pre_car")])
    pp, _ = rq2.dr_scores(dsp)
    pdr, _ = rq2.cluster_mean(pp, dsp["groups"], np.repeat("전체", len(pp)), ["전체"])
    pdr.assign(check="플라시보 결과의 이중강건 평균 효과 (회사 클러스터)").to_csv(OUT / "table3_placebo_dr.csv", index=False)
    log(pdr.round(3).to_string(index=False))
    rows = []
    for name, r in [("메인", real), ("난수 특성 추가", nz), ("플라시보 결과: 발표 전 CAR[-5,-1]", pl)]:
        rows.append(dict(check=name, **{k: v for k, v in r.items()}))
    v = pd.DataFrame(rows)
    v.to_csv(OUT / "table3_noise_placebo.csv", index=False)
    log(v.round(3).T.to_string())


def step_robust():
    d, ds = _load()
    _, e = _scores(ds)
    rb = rq2.robustness(d, e)
    rb.to_csv(OUT / "robustness.csv", index=False)
    log(rb.round(3).T.to_string())


def step_level(n_boot):
    d, _ = _load()
    lv = rq2.level_effect(d, n_boot=n_boot, n_jobs=N_JOBS)
    lv.to_csv(OUT / "table4_level_effect.csv", index=False)
    log(lv.round(3).to_string(index=False))


def step_figures():
    d, ds = _load()
    _, e = _scores(ds)
    rq2.plot_overlap(d, e, OUT / "figures" / "overlap.png")
    coef = pd.read_csv(OUT / "table2_lineardml_coef.csv")
    cc = pd.read_csv(OUT / "table2_coef_compare.csv")
    rq2.plot_coef(coef, cc[cc.model.str.startswith("회귀")], OUT / "figures" / "coef.png")
    ge = pd.read_csv(OUT / "table2_group_effects_by_learner.csv")
    rq2.plot_hbr_bins(pd.read_csv(OUT / "table2_group_dr.csv"), ge[ge.model.isin(["LinearDML", "LinearDRLearner", "XLearner"])],
                      pd.read_csv(OUT / "bootstrap_hbr_bins.csv"), OUT / "figures" / "hbr_bins.png")
    rq2.plot_gates(pd.read_csv(OUT / "table3_gates.csv"), pd.read_csv(OUT / "table3_blp.csv"), OUT / "figures" / "gates.png")
    rq2.plot_level(pd.read_csv(OUT / "table4_level_effect.csv"), OUT / "figures" / "level_effect.png")
    log(f"그림 저장: {OUT / 'figures'}")


STEPS = ["data", "linear", "compare", "validate", "robust", "level", "figures"]


def main():
    p = argparse.ArgumentParser(description="Causal ML for RQ2 (Beat effect by historical beat rate)")
    p.add_argument("steps", nargs="*", help=f"실행할 단계 (기본: 전부). {STEPS}")
    p.add_argument("--n-boot", type=int, default=200)
    a = p.parse_args()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    bad = [s for s in a.steps if s not in STEPS]
    if bad:
        p.error(f"모르는 단계: {bad} (가능: {STEPS})")
    for s in a.steps or STEPS:
        log(f"\n===== {s} =====")
        {"data": step_data, "linear": lambda: step_linear(a.n_boot), "compare": step_compare, "validate": step_validate,
         "robust": step_robust, "level": lambda: step_level(a.n_boot), "figures": step_figures}[s]()


if __name__ == "__main__":
    main()
