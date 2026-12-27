"""Causal ML (RQ1) 전체 실행 → output/causal_ml/ 에 CSV · 그림 저장.

    python causal_ml_pipeline.py            # 기존 70개사: 모든 단계 (data → linear → forest → compare → validate → large → figures)
    python causal_ml_pipeline.py data       # 1단계만: 데이터 준비 · 점검 · 겹침 그림

표본 확장 (src/causal_ml/expand.py, 결과는 output/causal_ml_expanded/<표본>/):
    python causal_ml_pipeline.py expand_data                 # 새 회사 수집 → events_expanded.csv (data/raw/us_expanded/ 캐시)
    python causal_ml_pipeline.py --sample x_all              # 표본: x_orig_gics | x_new | x_all | x_all_clean
    python causal_ml_pipeline.py expand_compare              # 표본별 결과 비교표 → compare_samples.csv

잣대 비교 (처치를 '평소 SD로 나누지 않은 서프라이즈'로 바꿔 같은 분석, 결과는 <폴더>_sue_dev/):
    python causal_ml_pipeline.py linear forest --treatment sue_dev [--sample x_all]
    python causal_ml_pipeline.py scale_compare [--sample x_all]   # → <폴더>_sue_dev/scale_compare.csv

명세: docs/specs/causal-ml-rq1.md (단계마다 결과를 확인받고 다음 단계를 추가한다)
events.csv는 읽기만 한다. 주가 캐시(data/raw/us/prices.csv)가 없으면 먼저
`from src.did_us.run import prepare; prepare()`를 한 번 실행한다.
"""

import os

# 작은 데이터에 코어 32개 스레드를 다 쓰면 서로 막혀 수백 배 느려진다 → 스레드 1개 (numpy·lightgbm import 전에)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MPLBACKEND", "Agg")  # 그림은 파일로만 저장

import sys  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.causal_ml import rq1  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


SAMPLE = "main"  # --sample 로 바꾼다 (rq1.SAMPLES)


TREAT = "z_past"  # --treatment 로 바꾼다 (rq1.TREATMENTS)


def _data(check=True):
    return rq1.prepare_data(check=check, sample=SAMPLE)


def _design(d, scale=None):
    return rq1.design(d, scale=scale, t_col=TREAT)


def out_dir(sample, treat="z_past"):
    """결과 폴더. 처치가 z_past가 아니면 폴더 이름 뒤에 _<처치>를 붙인다 (예: output/causal_ml_sue_dev/)."""
    from src.causal_ml.expand import OUT_X
    base = rq1.OUT if sample == "main" else OUT_X / sample
    return base if treat == "z_past" else base.with_name(f"{base.name}_{treat}")


def step_data(out=rq1.OUT):
    (out / "figures").mkdir(parents=True, exist_ok=True)
    d = _data(check=False)
    chk = rq1.check_car01(d)  # 불일치면 여기서 멈춘다
    ds = _design(d)

    check = pd.DataFrame([
        dict(item="표본 수 (in_main_sample)", value=len(d)),
        dict(item="회사 수", value=d.ticker.nunique()),
        *[dict(item=f"표본 수: {rq1.INDUSTRY_KO[i]}", value=int((d.industry == i).sum())) for i in rq1.INDUSTRIES],
        dict(item="2025~2026년 발표 수 (시간 분할 검증용)", value=int((d.announce_date.dt.year >= 2025).sum())),
        dict(item="car01_check 결측", value=chk["n_missing_check"]),
        dict(item="|car01_check − car01| 최대 (%p)", value=chk["max_abs_diff"]),
        dict(item=f"|차이| > {chk['tol']} 건수", value=chk["n_over_tol"]),
        dict(item="X 열 수", value=ds["X"].shape[1]),
        dict(item="W 열 수", value=ds["W"].shape[1]),
    ])
    check.to_csv(out / "data_check.csv", index=False)
    rq1.missing_table(d).to_csv(out / "data_missing.csv", index=False)
    rq1.summary_table(d).to_csv(out / "data_summary.csv", index=False)
    ds["scale"].rename_axis("variable").to_csv(out / "x_scale.csv")
    ov = rq1.overlap_table(d)
    ov.to_csv(out / "overlap.csv", index=False)
    rq1.plot_overlap(d, out / "figures" / "overlap_zpast.png")

    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(check.to_string(index=False), "\n")
        print("X 열:", list(ds["X"].columns))
        print("W 열:", list(ds["W"].columns)[:3], "...", f"(총 {ds['W'].shape[1]}개)\n")
        s = rq1.summary_table(d)
        print(s[s["sample"] == "전체"].drop(columns="sample").to_string(index=False), "\n")
        print(s[s["sample"] != "전체"][["sample", "variable", "mean", "std", "50%"]].to_string(index=False), "\n")
        print(ov.to_string(index=False))
    return d


def _load(drop_large=False):
    """분석 표본과 모델 입력. drop_large면 |car01| > 10 발표를 빼되, X 표준화는 메인 표본 기준을 그대로 쓴다."""
    d = _data()
    scale = _design(d)["scale"]
    if drop_large:
        d = d[d.car01.abs() <= rq1.LARGE_CAR].reset_index(drop=True)
    return d, _design(d, scale=scale)


def step_linear(out=rq1.OUT, n_boot=200, drop_large=False):
    """2단계: LinearDML → 표1 한 줄, 표2 계수, nuisance R², 회사 단위 부트스트랩 신뢰구간."""
    out.mkdir(parents=True, exist_ok=True)
    d, ds = _load(drop_large)
    est = rq1.fit_linear(ds)

    draws = rq1.firm_bootstrap_linear(d, ds, n_boot=n_boot)
    draws.to_csv(out / "bootstrap_lineardml.csv", index=False)

    ate = rq1.ate_table(est, ds["X"], d.industry, "LinearDML")
    ate = ate.merge(rq1.boot_summary(draws, "ate:").rename(columns={"key": "sample"}), on="sample", how="left")
    t1 = rq1.upsert(out / "table1_ate.csv", pd.concat([rq1.regression_rows(drop_large) if (SAMPLE, TREAT) == ("main", "z_past") else None, ate],
                                                            ignore_index=True))

    coef = rq1.linear_coef_table(est, ds["X"])
    coef = coef.merge(rq1.boot_summary(draws, "coef:").rename(columns={"key": "term"}), on="term", how="left")
    coef.to_csv(out / "table2_lineardml_coef.csv", index=False)

    nu = rq1.upsert(out / "nuisance_scores.csv", rq1.nuisance_table(est, "LinearDML"))

    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print("표1 (놀라움 1점당 CAR[0,+1] %p)\n", t1.to_string(index=False), "\n")
        print("표2 LinearDML 계수 (연속 특성 1 SD당, 산업은 보험 대비)\n", coef.to_string(index=False), "\n")
        print("nuisance R² (학습에 안 쓴 묶음 기준)\n", nu.groupby(["model", "nuisance"]).r2.agg(["mean", "min", "max"]), "\n")
        print(f"부트스트랩 {len(draws)}회, 결측 {int(draws.isna().sum().sum())}개")
    return est


def step_forest(out=rq1.OUT, drop_large=False):
    """3단계: CausalForestDML → 표1 한 줄, 변수 중요도, 그룹별 평균 CATE (두 모델 모두)."""
    out.mkdir(parents=True, exist_ok=True)
    d, ds = _load(drop_large)
    est_f = rq1.fit_forest(ds)
    est_l = rq1.fit_linear(ds)  # 그룹별 CATE 비교용 (2단계와 같은 시드라 같은 모델)

    t1 = rq1.upsert(out / "table1_ate.csv", rq1.ate_table(est_f, ds["X"], d.industry, "CausalForestDML"))
    imp = rq1.forest_importance_table(est_f, ds["X"])
    imp.to_csv(out / "table2_forest_importance.csv", index=False)
    gc = pd.concat([rq1.group_cate_table(e, ds["X"], d, m) for e, m in [(est_l, "LinearDML"), (est_f, "CausalForestDML")]],
                   ignore_index=True)
    gc.to_csv(out / "table2_group_cate.csv", index=False)
    nu = rq1.upsert(out / "nuisance_scores.csv", rq1.nuisance_table(est_f, "CausalForestDML"))

    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print("표1 (놀라움 1점당 CAR[0,+1] %p)\n", t1.to_string(index=False), "\n")
        print("숲 변수 중요도\n", imp.to_string(index=False), "\n")
        w = gc.pivot_table(index=["grouping", "group"], columns="model", values="cate", sort=False)
        print("그룹별 평균 CATE\n", gc.to_string(index=False), "\n")
        print(w.to_string(), "\n")
        print("nuisance R²\n", nu.groupby(["model", "nuisance"]).r2.agg(["mean", "min", "max"]))
    return est_f


def step_compare(out=rq1.OUT, drop_large=False):
    """4단계: 두 모델이 같은 특성을 가리키는가 (2·3단계 결과 파일을 읽어 나란히 놓는다)."""
    coef = pd.read_csv(out / "table2_lineardml_coef.csv")
    imp = pd.read_csv(out / "table2_forest_importance.csv")
    gc = pd.read_csv(out / "table2_group_cate.csv")
    cmp_ = rq1.model_comparison(coef, imp, gc)
    cmp_.to_csv(out / "table2_model_comparison.csv", index=False)
    cr = rq1.x_corr(_load(drop_large)[0])
    cr.rename_axis("variable").to_csv(out / "x_corr.csv")
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.2f}".format):
        print(cmp_.drop(columns="feature").to_string(index=False), "\n")
        print("회사 특성 순위 상관\n", cr)
    return cmp_


def step_validate(out=rq1.OUT):
    """5단계: 표3 검증 4개 (시간 분할 · 점수 섞기 · 랜덤 변수 추가 · 80% 재표본)."""
    log = lambda m: print(m, flush=True)  # noqa: E731
    d = _data()
    ds = _design(d)
    t1 = pd.read_csv(out / "table1_ate.csv")
    full_ate = {m: float(t1[(t1.model == m) & (t1["sample"] == "전체")].ate.iloc[0]) for m in rq1.MODELS}
    full_vals = {"LinearDML": pd.read_csv(out / "table2_lineardml_coef.csv").set_index("term").coef.drop("(절편)"),
                 "CausalForestDML": pd.read_csv(out / "table2_forest_importance.csv").set_index("feature").importance}

    # 1. 시간 분할
    log("[1/4] 시간 분할")
    ts = pd.concat([rq1.time_split(d, ds, m) for m in rq1.MODELS], ignore_index=True)
    ts.to_csv(out / "table3_time_split.csv", index=False)

    # 2. 점수 섞기
    log("[2/4] 점수 섞기")
    runs = []
    for m in rq1.MODELS:
        recs = rq1.run_many(m, rq1.shuffle_sets(ds, rq1.N_REP["shuffle"][m]), log=log)
        runs.append(pd.DataFrame(recs).assign(model=m, rep=range(len(recs))))
    sh_runs = pd.concat(runs, ignore_index=True)
    sh_runs.to_csv(out / "table3_shuffle_runs.csv", index=False)
    sh = (sh_runs.groupby("model", sort=False).ate
          .agg(n_rep="size", mean="mean", sd="std", min="min", max="max", max_abs=lambda s: s.abs().max()).reset_index())
    sh.insert(1, "real_ate", sh.model.map(full_ate))
    sh.to_csv(out / "table3_shuffle.csv", index=False)

    # 3. 랜덤 변수 추가
    log("[3/4] 랜덤 변수 추가")
    dn = rq1.with_noise(ds)
    el, ef = rq1.fit_linear(dn), rq1.fit_forest(dn)
    cl = rq1.linear_coef_table(el, dn["X"]).set_index("term").loc["noise"]
    fi = rq1.forest_importance_table(ef, dn["X"]).reset_index(names="rank").set_index("feature")
    rf = pd.DataFrame([
        dict(model="LinearDML", ate_original=full_ate["LinearDML"], ate_with_noise=float(el.ate(dn["X"])),
             noise_value=cl.coef, noise_ci_low=cl.ci_low, noise_ci_high=cl.ci_high, noise_p=cl.p,
             note="noise 계수 (1 SD당 효과 변화, %p)"),
        dict(model="CausalForestDML", ate_original=full_ate["CausalForestDML"], ate_with_noise=float(ef.ate(dn["X"])),
             noise_value=fi.loc["noise", "importance"], noise_rank=int(fi.loc["noise", "rank"]) + 1,
             n_features=len(fi), note="noise 중요도 (합 = 1)")])
    rf.to_csv(out / "table3_random_feature.csv", index=False)
    fi.to_csv(out / "table3_random_feature_forest_importance.csv")

    # 4. 80% 재표본
    log("[4/4] 80% 재표본")
    runs, summ = [], []
    for m in rq1.MODELS:
        recs = pd.DataFrame(rq1.run_many(m, rq1.subsample_sets(ds, rq1.N_REP["subsample"][m]), log=log))
        runs.append(recs.assign(model=m, rep=range(len(recs))))
        summ.append(rq1.subsample_summary(recs, full_ate[m], full_vals[m], m))
    pd.concat(runs, ignore_index=True).to_csv(out / "table3_subsample_runs.csv", index=False)
    ss = pd.concat(summ, ignore_index=True)
    ss.to_csv(out / "table3_subsample.csv", index=False)

    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print("\n1. 시간 분할\n", ts.to_string(index=False))
        print("\n2. 점수 섞기\n", sh.to_string(index=False))
        print("\n3. 랜덤 변수\n", rf.to_string(index=False))
        print(fi.to_string())
        print("\n4. 80% 재표본\n", ss.to_string(index=False))


def step_large(out=rq1.OUT):
    """6단계: |car01| > 10인 발표를 빼고 표1 · 표2를 다시 만든다 → output/causal_ml/excl_large/, 메인과 나란히 비교."""
    o2 = out / "excl_large"
    for f in ("table1_ate.csv", "nuisance_scores.csv"):  # upsert가 이전 실행 행을 섞지 않도록
        (o2 / f).unlink(missing_ok=True)
    step_linear(o2, drop_large=True)
    step_forest(o2, drop_large=True)
    step_compare(o2, drop_large=True)

    k = ["model", "sample"]
    a, b = pd.read_csv(out / "table1_ate.csv"), pd.read_csv(o2 / "table1_ate.csv")
    cols = ["n", "ate", "ci_low", "ci_high", "boot_ci_low", "boot_ci_high"]
    t1 = a[k + cols].merge(b[k + cols], on=k, suffixes=("_main", "_excl"))
    t1["ratio_excl_main"] = t1.ate_excl / t1.ate_main
    t1.to_csv(o2 / "main_vs_excl_table1.csv", index=False)

    c = ["name", "linear_coef", "linear_boot_ci_low", "linear_boot_ci_high", "linear_sig_firm_boot",
         "forest_importance", "forest_rank", "gap_linear", "gap_forest", "same_direction"]
    t2 = (pd.read_csv(out / "table2_model_comparison.csv")[c]
          .merge(pd.read_csv(o2 / "table2_model_comparison.csv")[c], on="name", suffixes=("_main", "_excl")))
    t2.to_csv(o2 / "main_vs_excl_table2.csv", index=False)

    with pd.option_context("display.width", 240, "display.max_columns", 30, "display.float_format", "{:.2f}".format):
        print("\n===== 메인 vs 큰 발표 제외 =====")
        print(t1[k + ["n_main", "ate_main", "n_excl", "ate_excl", "ci_low_excl", "ci_high_excl", "ratio_excl_main"]]
              .to_string(index=False), "\n")
        print(t2[["name", "linear_coef_main", "linear_coef_excl", "linear_sig_firm_boot_main", "linear_sig_firm_boot_excl",
                  "forest_rank_main", "forest_rank_excl", "gap_forest_main", "gap_forest_excl",
                  "same_direction_main", "same_direction_excl"]].to_string(index=False))


def step_figures(out=rq1.OUT):
    """결과 CSV → output/causal_ml/figures/ 그림 (노트북도 같은 함수로 그린다)."""
    f = out / "figures"
    f.mkdir(parents=True, exist_ok=True)
    rq1.plot_ate(pd.read_csv(out / "table1_ate.csv"), f / "table1_ate.png")
    rq1.plot_group_cate(pd.read_csv(out / "table2_group_cate.csv"), f / "table2_group_cate.png")
    rq1.plot_time_split(pd.read_csv(out / "table3_time_split.csv"), f / "table3_time_split.png")
    rq1.plot_main_vs_excl(pd.read_csv(out / "excl_large" / "main_vs_excl_table1.csv"), f / "main_vs_excl_ate.png")
    print("저장:", sorted(x.name for x in f.iterdir()))


def step_expand_data():
    """확장 0단계: 회사 목록 → 새 회사 실적 · 주가 수집(별도 캐시) → 이벤트 표 (output/causal_ml_expanded/events_expanded.csv)."""
    from src.causal_ml import expand as X
    log = lambda m: print(m, flush=True)  # noqa: E731
    X.CFG.mkdir(parents=True, exist_ok=True)
    X.OUT_X.mkdir(parents=True, exist_ok=True)
    u = X.build_universe()
    u.to_csv(X.UNIVERSE, index=False)
    newt = u.loc[u.source == "new", "ticker"].tolist()
    log(f"회사: 기존 {int((u.source == 'original').sum())} + 새 후보 {len(newt)}")
    failed_e = X.fetch_earnings_new(newt, log=log)
    log(f"실적을 못 받은 회사 {len(failed_e)}: {failed_e}")
    if not X.PRICES_X.exists():
        _, failed_p = X.fetch_prices_new(newt)
        log(f"주가를 못 받은 회사 {len(failed_p)}: {failed_p}")
    ev, ev_all_new = X.build_expanded_events(u)
    ev.to_csv(X.EVENTS_X, index=False)
    cnt = ev.groupby(["industry", "source"]).agg(firms=("ticker", "nunique"), events=("eid", "size")).unstack()
    log(f"\n메인 표본 (in_main_sample):\n{cnt}")
    no_ev = sorted(set(newt) - set(ev.ticker))
    log(f"\n메인 표본에 이벤트가 하나도 없는 새 후보 {len(no_ev)}: {no_ev}")
    return ev


def _sample_summary(o):
    """한 표본 폴더의 결과 → (항목, 값) 목록. 없는 파일은 건너뛴다."""
    R = []
    add = lambda k, v: R.append((k, v))  # noqa: E731
    rd = lambda f: pd.read_csv(o / f) if (o / f).exists() else None  # noqa: E731
    t1 = rd("table1_ate.csv")
    if t1 is None:
        return R
    a = t1.set_index(["model", "sample"])
    n = a.loc[("LinearDML", "전체"), "n"] if ("LinearDML", "전체") in a.index else np.nan
    add("발표 수", int(n))
    dc = rd("data_check.csv")
    if dc is not None:
        add("회사 수", int(dc.set_index("item").value.get("회사 수", np.nan)))
    for m in rq1.MODELS:
        for s in rq1.SAMPLE_ORDER:
            if (m, s) not in a.index:
                continue
            r = a.loc[(m, s)]
            lo, hi = (r.boot_ci_low, r.boot_ci_high) if pd.notna(r.get("boot_ci_low")) else (r.ci_low, r.ci_high)
            add(f"평균 효과 {m} · {s}", f"{r.ate:.2f} [{lo:.2f}, {hi:.2f}]")
    co = rd("table2_lineardml_coef.csv")
    if co is not None:
        for r in co[co.term != "(절편)"].itertuples():
            sig = "*" if (r.boot_ci_low > 0 or r.boot_ci_high < 0) else ""
            add(f"LinearDML 계수 · {rq1.FEATURE_KO.get(r.term, r.term)}", f"{r.coef:+.2f}{sig}")
    im = rd("table2_forest_importance.csv")
    if im is not None:
        add("숲 중요도 상위 3", " > ".join(rq1.FEATURE_KO.get(f, f) for f in im.feature[:3]))
    ts = rd("table3_time_split.csv")
    if ts is not None:
        for m in rq1.MODELS:
            t = ts[ts.model == m].set_index("group").slope
            add(f"시간 분할 {m} (작음/중간/큼 실제 기울기)", f"{t['작음']:.2f} / {t['중간']:.2f} / {t['큼']:.2f}")
            add(f"시간 분할 {m} 순서 맞음", bool(t["작음"] < t["중간"] < t["큼"]))
    sh = rd("table3_shuffle.csv")
    if sh is not None:
        for r in sh.itertuples():
            add(f"점수 섞기 평균 효과 {r.model}", f"{r.mean:.2f}")
    rf = rd("table3_random_feature.csv")
    if rf is not None:
        r = rf[rf.model == "CausalForestDML"].iloc[0]
        add("난수 변수 숲 중요도 (순위)", f"{r.noise_value:.2f} ({int(r.noise_rank)}/{int(r.n_features)})")
    ss = rd("table3_subsample.csv")
    if ss is not None:
        for m in rq1.MODELS:
            add(f"80% 재표본 1위 특성 같은 비율 {m}", f"{ss[ss.model == m].share_top1_same.iloc[0]:.0%}")
    ex = rd("excl_large/main_vs_excl_table1.csv")
    if ex is not None:
        e = ex.set_index(["model", "sample"])
        for m in rq1.MODELS:
            add(f"큰 발표 제외 평균 효과 {m}", f"{e.loc[(m, '전체'), 'ate_excl']:.2f}")
    ec = rd("excl_large/table2_lineardml_coef.csv")
    if ec is not None:
        for r in ec[ec.term.isin(rq1.X_CONT)].itertuples():
            sig = "*" if (r.boot_ci_low > 0 or r.boot_ci_high < 0) else ""
            add(f"큰 발표 제외 LinearDML 계수 · {rq1.FEATURE_KO[r.term]}", f"{r.coef:+.2f}{sig}")
    return R


def step_expand_compare():
    """표본별 결과를 한 표로: output/causal_ml_expanded/compare_samples.csv. * = 회사 단위 부트스트랩 95% 구간이 0을 벗어남."""
    from src.causal_ml.expand import OUT_X
    cols, rows = [], {}
    for smp in rq1.SAMPLES:
        o = out_dir(smp)
        R = _sample_summary(o)
        if not R:
            continue
        cols.append(smp)
        for k, v in R:
            rows.setdefault(k, {})[smp] = v
    tab = pd.DataFrame.from_dict(rows, orient="index")[cols].rename_axis("항목")
    tab.to_csv(OUT_X / "compare_samples.csv")
    f = OUT_X / "figures"
    f.mkdir(parents=True, exist_ok=True)
    have = [s for s in rq1.SAMPLE_LABEL if (out_dir(s) / "table1_ate.csv").exists()]
    rq1.plot_ate_by_sample({s: pd.read_csv(out_dir(s) / "table1_ate.csv") for s in have}, f / "ate_by_sample.png")
    rq1.plot_coef_by_sample({s: pd.read_csv(out_dir(s) / "table2_lineardml_coef.csv") for s in have}, f / "coef_by_sample.png")
    with pd.option_context("display.width", 250, "display.max_columns", 10, "display.max_colwidth", 40):
        print(tab.fillna("").to_string())
    return tab


def step_scale_compare(out=None):
    """잣대 비교: 같은 표본을 z_past(평소 SD로 나눔)와 sue_dev(나누지 않음)로 돌린 결과에서
    예측 난이도(hist_sd) 3그룹별 효과가 어느 잣대에서 더 평평한가 → <sue_dev 폴더>/scale_compare.csv.

    평소 SD를 s라 하면, 투자자가 '평소 대비'로 판단할 때(②) z_past 효과는 그룹 간 평평하고 sue_dev 효과는 s에 반비례한다.
    '절대 크기'로 판단할 때(①) sue_dev 효과가 평평하고 z_past 효과는 s에 비례한다.
    참고용 γ: 효과 ∝ s^γ 로 놓을 때 z_past 기준 γ = log(상/하 비) ÷ log(s 상/하 비). 0이면 ②, 1이면 ①.
    """
    oz, os_ = out_dir(SAMPLE, "z_past"), out_dir(SAMPLE, "sue_dev")
    d = _data(check=False)
    g = rq1.groupings(d)["예측 난이도 (hist_sd) 3분위"]
    s = np.maximum(d.hist_sd, d.sd_floor)
    s_med = s.groupby(g).median()
    s_ratio = s_med["상"] / s_med["하"]
    rows = []
    for treat, o in [("z_past", oz), ("sue_dev", os_)]:
        gc = pd.read_csv(o / "table2_group_cate.csv")
        gc = gc[gc.grouping == "예측 난이도 (hist_sd) 3분위"].set_index(["model", "group"])
        t1 = pd.read_csv(o / "table1_ate.csv").set_index(["model", "sample"])
        for m in rq1.MODELS:
            c = gc.loc[m].cate
            ate = t1.loc[(m, "전체"), "ate"]
            r = c["상"] / c["하"]
            gamma = np.log(r) / np.log(s_ratio) + (1 if treat == "sue_dev" else 0)
            rows.append(dict(sample=SAMPLE, treatment=treat, model=m, ate=ate, cate_low=c["하"], cate_mid=c["중"],
                             cate_high=c["상"], rel_low=c["하"] / ate, rel_mid=c["중"] / ate, rel_high=c["상"] / ate,
                             ratio_high_low=r, s_median_low=s_med["하"], s_median_high=s_med["상"], s_ratio=s_ratio,
                             gamma=gamma))
    tab = pd.DataFrame(rows)
    # LinearDML: 예측 난이도 1 SD당 효과 변화 ÷ 평균 효과 (회사 부트스트랩 95% 구간)
    rel = []
    for treat, o in [("z_past", oz), ("sue_dev", os_)]:
        b = pd.read_csv(o / "bootstrap_lineardml.csv")
        co = pd.read_csv(o / "table2_lineardml_coef.csv").set_index("term").coef
        t1 = pd.read_csv(o / "table1_ate.csv").set_index(["model", "sample"])
        q = b["coef:hist_sd"] / b["ate:전체"]
        rel.append(dict(treatment=treat, rel_coef=co["hist_sd"] / t1.loc[("LinearDML", "전체"), "ate"],
                        rel_ci_low=q.quantile(0.025), rel_ci_high=q.quantile(0.975)))
    tab = tab.merge(pd.DataFrame(rel), on="treatment", how="left")
    tab.to_csv(os_ / "scale_compare.csv", index=False)
    (os_ / "figures").mkdir(parents=True, exist_ok=True)
    rq1.plot_scale_compare({rq1.SAMPLES[SAMPLE]: tab}, os_ / "figures" / "scale_compare.png")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(f"평소 SD 중앙값: 하 {s_med['하']:.3f}% · 상 {s_med['상']:.3f}% (상/하 = {s_ratio:.1f}배)\n")
        print(tab.drop(columns=["sample", "s_median_low", "s_median_high", "s_ratio"]).to_string(index=False))
    return tab


STEPS = {"expand_data": step_expand_data, "expand_compare": step_expand_compare, "scale_compare": step_scale_compare, "data": step_data, "linear": step_linear, "forest": step_forest, "compare": step_compare,
         "validate": step_validate, "large": step_large, "figures": step_figures}

if __name__ == "__main__":
    np.random.seed(rq1.SEED)
    args = sys.argv[1:]
    if "--sample" in args:
        k = args.index("--sample")
        SAMPLE = args[k + 1]
        del args[k:k + 2]
    if "--treatment" in args:
        k = args.index("--treatment")
        TREAT = args[k + 1]
        del args[k:k + 2]
    if SAMPLE not in rq1.SAMPLES:
        raise SystemExit(f"--sample 은 {list(rq1.SAMPLES)} 중 하나")
    if TREAT not in rq1.TREATMENTS:
        raise SystemExit(f"--treatment 는 {list(rq1.TREATMENTS)} 중 하나")
    names = args or [n for n in STEPS if not n.startswith("expand")]  # 확장 단계는 이름을 줘야 돈다
    out = out_dir(SAMPLE, TREAT)
    print(f"표본: {SAMPLE} ({rq1.SAMPLES[SAMPLE]}), 처치: {TREAT} ({rq1.TREATMENTS[TREAT]}) → {out}")
    for n in names:
        print(f"\n===== {n} =====")
        STEPS[n]() if n.startswith("expand") else STEPS[n](out=out)
