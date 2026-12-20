"""표본 확장: 기존 70개사 + S&P 1500 중 같은 GICS 세부업종 회사 → 같은 정의의 이벤트 표.

규칙
  - 회사: S&P 1500(500·400·600) 현재 구성종목 중 기존 70개사가 속한 GICS 세부업종 14개에 속하는 회사 + 기존 70개사
    (구성종목은 위키백과 2026-12-20 스냅샷: config/causal_ml/sp1500_snapshot_20261220.csv)
  - 새 회사의 실적 · 주가는 data/raw/us_expanded/ 에 따로 받는다. 기존 캐시(data/raw/us/)와 events.csv는 건드리지 않는다
  - 이벤트는 기존 코드(src.did_us)를 그대로 불러 만든다. 수정하지 않는다
  - 기존 70개사 행은 output/*/events.csv 값을 그대로 쓴다
  - 놀라움 점수의 SD 하한은 기존 산업별 값으로 고정한다 (모든 회사에 같은 잣대)
  - 통제용 세부 업종(subgroup)은 모든 회사에 GICS 세부업종을 쓴다 (기존 보험 하위그룹은 수작업 분류라 새 회사에 못 쓴다)
  - 새 회사는 SEC 공시 확인을 하지 않았다 → 자동 점검 표시(flag_eps, flag_date)로 강건성 점검
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.did_us.data import clean_earnings, load_universe
from src.did_us.events import build_events, build_market, main_events
from src.did_us.settings import CONFIG_DIR, INDUSTRIES, MARKET, OUT_DIR, RAW_DIR, SECTOR_ETF, Params

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "config" / "causal_ml"
SNAPSHOT = CFG / "sp1500_snapshot_20261220.csv"
UNIVERSE = CFG / "universe_expanded.csv"
RAW_X = ROOT / "data" / "raw" / "us_expanded"
PRICES_X = RAW_X / "prices.csv"  # 기존 캐시 행 + 새 회사 행
OUT_X = OUT_DIR / "causal_ml_expanded"
EVENTS_X = OUT_X / "events_expanded.csv"

# 기존 70개사가 속한 GICS 세부업종 → 산업
GICS_INDUSTRY = {
    "Biotechnology": "bio", "Pharmaceuticals": "bio", "Life Sciences Tools & Services": "bio",
    "Property & Casualty Insurance": "insurance", "Multi-line Insurance": "insurance", "Reinsurance": "insurance",
    "Application Software": "it", "Systems Software": "it", "Communications Equipment": "it",
    "Electronic Components": "it", "Electronic Equipment & Instruments": "it", "Electronic Manufacturing Services": "it",
    "IT Consulting & Other Services": "it", "Technology Hardware, Storage & Peripherals": "it",
}
# S&P 1500 밖의 기존 3개사: 위키백과 표에 GICS가 없어 Yahoo 업종(Insurance - Property & Casualty / Specialty)으로 대응
GICS_MANUAL = {"CNA": "Property & Casualty Insurance", "MKL": "Property & Casualty Insurance",
               "AXS": "Property & Casualty Insurance"}


# ---------------------------------------------------------------- 1. 회사 목록
def build_universe(snapshot=SNAPSHOT):
    """기존 70개사(source=original) + 새 후보(source=new). gics, sp_index 열을 붙인다."""
    sp = pd.read_csv(snapshot, comment="#").drop_duplicates("Symbol").rename(columns={"Symbol": "ticker", "GICS Sub-Industry": "gics",
                                                                          "index": "sp_index", "Security": "name"})
    old = load_universe(INDUSTRIES).rename(columns={"subgroup": "subgroup_orig"})
    old = old.merge(sp[["ticker", "name", "gics", "sp_index"]], on="ticker", how="left")
    old["gics"] = old.gics.fillna(old.ticker.map(GICS_MANUAL))
    old["gics_source"] = np.where(old.ticker.isin(GICS_MANUAL), "Yahoo 업종으로 대응", "위키백과 S&P 1500")
    old["source"] = "original"
    new = sp[sp.gics.isin(GICS_INDUSTRY) & ~sp.ticker.isin(old.ticker)].copy()
    new["industry"], new["subgroup_orig"] = new.gics.map(GICS_INDUSTRY), np.nan
    new["gics_source"], new["source"] = "위키백과 S&P 1500", "new"
    cols = ["ticker", "name", "industry", "gics", "gics_source", "subgroup_orig", "sp_index", "source"]
    u = pd.concat([old[cols], new[cols]], ignore_index=True)
    bad = u[u.gics.isna() | (u.gics.map(GICS_INDUSTRY) != u.industry)]
    if len(bad):
        raise ValueError(f"산업 · GICS 대응이 안 맞는 회사:\n{bad}")
    return u


# ---------------------------------------------------------------- 2. 수집 (새 회사만, 별도 캐시)
def fetch_earnings_new(tickers, out_dir=RAW_X / "earnings", limit=100, log=print):
    """src.did_us.data.fetch_earnings와 같은 호출 · 같은 파일 형식. 받지 못한 회사는 건너뛰고 목록으로 돌려준다."""
    import yfinance as yf
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for k, t in enumerate(tickers):
        f = out_dir / f"{t}.csv"
        if f.exists():
            continue
        df = None
        for _ in range(3):
            try:
                df = yf.Ticker(t).get_earnings_dates(limit=limit)
                break
            except Exception:
                time.sleep(3)
        if df is None or df.empty:
            failed.append(t)
            continue
        df.reset_index().to_csv(f, index=False)
        time.sleep(0.3)
        if (k + 1) % 25 == 0:
            log(f"  실적 {k + 1}/{len(tickers)}")
    return failed


def fetch_prices_new(tickers, P: Params = None, base=RAW_DIR / "prices.csv", out=PRICES_X):
    """새 회사 주가만 받아 기존 캐시 행에 붙인다 (기존 행은 그대로 → 같은 거래일 달력)."""
    import yfinance as yf
    P = P or Params()
    old = pd.read_csv(base, parse_dates=["date"])
    need = sorted(set(tickers) - set(old.ticker))
    end = (pd.Timestamp(P.price_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(need, start=P.price_start, end=end, auto_adjust=False, progress=False, threads=False)
    parts = [raw[c].stack().rename(n) for c, n in [("Close", "close"), ("Adj Close", "adjclose"), ("Volume", "volume")]]
    px = pd.concat(parts, axis=1).reset_index()
    px.columns = ["date", "ticker", "close", "adjclose", "volume"]
    px = px[px.date.isin(set(old.loc[old.ticker == MARKET, "date"]))]  # 기존 달력 밖 날짜는 버린다
    out.parent.mkdir(parents=True, exist_ok=True)
    allpx = pd.concat([old, px], ignore_index=True)
    allpx.to_csv(out, index=False)
    got = set(px.dropna(subset=["adjclose"]).ticker)
    return allpx, sorted(set(need) - got)  # 값이 하나도 없는 회사 = 못 받은 회사


def load_raw_earnings(tickers, dirs=(RAW_X / "earnings", RAW_DIR / "earnings")):
    frames = []
    for t in tickers:
        f = next((d / f"{t}.csv" for d in dirs if (d / f"{t}.csv").exists()), None)
        if f is None:
            continue
        d = pd.read_csv(f)
        d["ticker"] = t
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- 3. 이벤트
def _fix_floor(ev, floors, P: Params):
    """z_past를 기존 산업별 SD 하한으로 다시 계산. build_events의 z_past_raw = (sue − 평균) / max(SD, 새 하한)에서 분자를 되살린다."""
    ev = ev.copy()
    new_fl = ev.sd_floor
    num = ev.z_past_raw * np.maximum(ev.hist_sd, new_fl)
    fl = ev.industry.map(floors)
    raw = num / np.maximum(ev.hist_sd, fl)
    ev["z_past_raw"] = raw
    ev["z_past"] = np.clip(raw, -P.score_clip, P.score_clip)
    ev["sd_floor"] = fl
    return ev


def build_expanded_events(u, prices=PRICES_X, P: Params = None):
    """기존 70개사 = events.csv 행 그대로 / 새 회사 = 기존 코드로 만든 이벤트 (SD 하한 고정). in_main_sample만 남긴다."""
    P = P or Params()
    old = pd.concat([pd.read_csv(OUT_DIR / i / "events.csv") for i in INDUSTRIES], ignore_index=True)
    old = old[old.in_main_sample.astype(str).str.lower().eq("true")].copy()
    floors = old.groupby("industry").sd_floor.first()

    newu = u[u.source == "new"]
    raw = load_raw_earnings(newu.ticker)
    earn = clean_earnings(raw, newu.assign(subgroup=newu.gics), P)
    px = pd.read_csv(prices, parse_dates=["date"])
    M = build_market(px, P)
    earn = earn[earn.ticker.isin(M.col)]
    ev = _fix_floor(build_events(earn, M, P), floors, P)
    T = len(M.cal)
    new = pd.concat([main_events(ev, i, P.win, T) for i in INDUSTRIES], ignore_index=True)
    new["in_main_sample"] = True
    for c in ("announce_date", "t0"):  # events.csv와 같은 날짜 형식 (YYYY-MM-DD)
        new[c] = pd.to_datetime(new[c]).dt.strftime("%Y-%m-%d")

    meta = u.set_index("ticker")
    out = pd.concat([old.assign(source="original"), new.assign(source="new")], ignore_index=True)
    out["subgroup_orig"] = out.ticker.map(meta.subgroup_orig)
    out["gics"] = out.ticker.map(meta.gics)
    out["subgroup"] = out.gics  # 통제용 세부 업종 = GICS (모든 회사)
    out["sp_index"] = out.ticker.map(meta.sp_index)
    if out.eid.duplicated().any():
        raise ValueError("eid 중복")
    return out, ev
