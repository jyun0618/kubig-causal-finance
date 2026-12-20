# Causal ML (RQ1) 구현 명세

## 0. 질문

서프라이즈가 클수록 주가가 더 오른다(회귀로 확인됨). **그 정도가 어떤 회사에서 더 크고 어떤 회사에서 더 작은가?**

- 인과로 주장하는 것: 놀라움 점수 → 주가 반응 (교란을 걷어낸 효과)
- 회사 특성(X)은 "그 효과가 어디서 큰가"를 보여주는 역할이다. 특성 자체가 원인이라고 해석하지 않는다.

## 1. 데이터

**표본**
- `output/insurance/events.csv`, `output/bio/events.csv`, `output/it/events.csv`를 합치고 `in_main_sample == True`만 쓴다 → **1,325건**.
- 이 파일들은 다시 만들지 않는다. 불러오기는 `src.did_us.rq3.load_events`를 참고하거나 직접 `pd.read_csv`.

**주가 캐시로 추가할 변수**
- `log_dvol`(규모), `pre_car`(발표 직전 주가 흐름): `src.did_us.rq2.add_price_controls(ev)`를 그대로 쓴다.
- `vol_pre`(평소 주가 변동성): 같은 방식으로 새로 계산한다. `AR[t-60:t-20, c]`의 표준편차(t−60 ~ t−21, SPY 대비 일별 초과수익률). `add_price_controls`처럼 `build_market`과 `M.ar()`를 쓰고, 새 함수는 `src/causal_ml/`에 둔다.
- 주가 캐시 `data/raw/us/prices.csv`가 없으면 아래를 한 번 실행한다. `prepare()`는 캐시만 만들고 `output/`은 건드리지 않는다.
  ```python
  from src.did_us.run import prepare
  prepare()
  ```
- **확인:** `add_price_controls`가 만드는 `car01_check`와 `events.csv`의 `car01`이 일치하는지 본다. 어긋나면 멈추고 보고한다.

## 2. 변수

| 역할 | 변수 | 비고 |
|---|---|---|
| 처치 T | `z_past` | 그 회사의 직전 8분기와 비교한 놀라움 점수 (연속값) |
| 결과 Y | `car01` | CAR[0,+1], %p |
| X: 효과 차이를 볼 특성 | `industry`(원핫, 기준 하나 제외), `log_dvol`, `hist_sd`, `beat_rate_8q`, `vol_pre` | 연속 변수는 표준화(평균 0, SD 1)해서 LinearDML 계수를 "1 SD당"으로 읽는다 |
| W: 통제만 하는 변수 | `quarter`(원핫), `pre_car`, `subgroup`(원핫) | |
| 그룹 | `ticker` | cross-fitting에서 같은 회사 발표를 같은 묶음에 넣는다 |

**X와 W에 절대 넣지 않는 것:** `sue`, `sue_pct`, `beat`, `group`, `group_1sd`, `ar_0`, `ar_1`, `car01_check` 등 발표 당일이나 그 이후에 정해지는 값, 그리고 `z_past`를 변형한 열(`z_*`).

## 3. 모델

공통:
- nuisance 모델(`model_y`, `model_t`): `LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30, random_state=0)` 정도의 작은 모델
- `discrete_treatment=False`, `cv=5`, `fit(Y, T, X=X, W=W, groups=ticker)`
- `random_state` 고정

| 모델 | 설정 |
|---|---|
| `LinearDML` | 위 공통 설정 |
| `CausalForestDML` | `n_estimators=2000`, `min_samples_leaf=40`, `honest=True` (기본값) |

**가정 점검:** 두 모델의 `nuisance_scores_t`(회사 특성으로 놀라움 점수를 얼마나 예측하나, R²)를 기록한다. 낮을수록 "서프라이즈는 회사 특성을 맞춰 놓으면 사실상 우연에 가깝다"는 우리 가정에 유리하다.

**신뢰구간:** EconML 기본 신뢰구간은 같은 회사의 발표끼리 비슷하다는 점을 반영하지 않을 수 있다. 표1의 ATE와 LinearDML 계수는 **회사 단위 부트스트랩**(회사를 복원추출, 200회, LinearDML만)으로 신뢰구간을 한 번 더 계산해 나란히 적는다.

## 4. 결과물

### 표1. 평균 효과 (산업별, 놀라움 1점당 CAR[0,+1] %p)

| | 전체 | 보험 | 바이오 | IT |
|---|---|---|---|---|
| 회귀 (기존, `output/combined/sector_comparison.csv`의 연속처치 값) | — | 1.97 | 1.14 | 2.16 |
| LinearDML | | | | |
| CausalForestDML | | | | |

`est.ate_inference(X[mask])`로 계산. 회귀는 산업별로 따로, 고정효과를 넣어 추정한 값이라 정의가 완전히 같지는 않다. 방향과 크기가 비슷한지만 본다.

### 표2. 회사별 차이

- LinearDML 계수표: 각 X가 1 SD 늘 때 효과가 몇 %p 달라지나 (신뢰구간 포함)
- CausalForestDML `feature_importances_`
- 그룹별 평균 CATE (두 모델 모두, 신뢰구간 포함):
  - 산업별
  - 규모(`log_dvol`) 3분위
  - 과거 상회 횟수 `beat_cnt_8q`: 0~6 / 7 / 8 (RQ2 회귀와 같은 구간)
  - 예측 난이도(`hist_sd`) 3분위
  - 평소 변동성(`vol_pre`) 3분위
- **핵심:** 두 모델이 같은 특성을 중요하다고 가리키는지 한 문단으로 정리한다.
- (선택) `SingleTreeCateInterpreter(max_depth=2, min_samples_leaf=100)`로 Forest 결과를 얕은 트리 하나로 요약

### 표3. 검증

1. **시간 분할:** 2022~2024년 발표로 학습하고, 2025~2026년 발표(485건)의 CATE를 예측한다. 예측값으로 큼/중간/작음 3그룹으로 나누고, 그룹마다 실제 기울기(`car01 ~ z_past + quarter 더미`, 회사 클러스터 표준오차, statsmodels)를 구한다. 실제 기울기도 큼 > 중간 > 작음 순서인지 본다.
2. **점수 섞기:** `z_past`를 무작위로 섞어서 다시 추정한다 (LinearDML 20회, Forest 5회). ATE가 0 근처여야 한다.
3. **랜덤 변수 추가:** 의미 없는 N(0,1) 열을 X에 추가한다. ATE가 거의 안 바뀌고, 그 변수의 중요도가 낮아야 한다.
4. **80% 재표본:** 회사의 80%를 뽑아 다시 추정한다 (LinearDML 20회, Forest 10회). ATE와 중요 특성 순위가 비슷하게 나오는지 본다.

### 추가 확인 2개

- **겹침:** 산업 × 규모 3분위별 `z_past` 분포 (박스플롯, 칸별 건수, |z_past| > 1인 건수). 큰 서프라이즈가 거의 없는 칸이 있으면 기록하고, 그 칸의 CATE는 해석하지 않는다.
- **큰 발표 제외:** |`car01`| > 10인 발표를 빼고 표1과 표2를 다시 만든다. (회귀에서는 이렇게 하면 효과가 절반 정도로 줄었다.)

## 5. 파일 구조

```
src/causal_ml/__init__.py
src/causal_ml/rq1.py          데이터 준비, 모델, 표 만들기 함수
causal_ml_pipeline.py         전체 실행 → output/causal_ml/ 에 CSV·그림 저장
notebook/causal_ml_rq1.ipynb  결과 불러와서 표·그림과 쉬운 설명
output/causal_ml/             table1_ate.csv, table2_*.csv, table3_*.csv, overlap.csv, figures/
```

`requirements.txt`에 `econml`, `lightgbm`, `statsmodels`를 추가한다.

## 6. 진행 순서 (단계마다 결과를 쉬운 말로 요약하고 멈춤)

1. 데이터 준비: 표본 수, 결측, `car01_check` 일치 여부, 변수 요약통계, 겹침 그림
2. LinearDML: 표1 행, 표2 계수, nuisance R²
3. CausalForestDML: 표1 행, 변수 중요도, 그룹별 CATE
4. 두 모델 비교 정리 (같은 특성을 가리키는가)
5. 표3 검증 4개
6. 큰 발표 제외 재실행
7. 노트북 정리

## 7. 해석 규칙

- ✅ "놀라움에 대한 주가 반응은 ○○한 회사에서 더 크다"
- ❌ "회사가 ○○**해서** 반응이 크다" (특성 자체가 원인이라는 주장 금지). 이유는 "가능한 설명(가설)"으로만 쓴다.
- ❌ 발표 하나하나의 효과("이 발표는 +3.1%p") 해석 금지
- 두 모델이 서로 다른 결론을 내면, 공통으로 나온 것만 결론으로 쓰고 다른 부분은 그대로 보고한다.
- 한계: 같은 날 나온 매출·전망 정보와 분리하지 못함 / 숨은 교란변수 가능성 / 회사 70개, 미국 대기업, 현재 상장사만
