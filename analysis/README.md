# Data analysis and statistical learning

전처리·검증 절차를 읽을 수 있도록 네 개의 노트북과 유가 분석 스크립트를 선별했습니다. 노트북의 저장된 출력은 제거했으며, 재실행해 확인한 수치는 `results/`에 별도로 기록했습니다.

| 파일 | 핵심 내용 |
|---|---|
| [01_telco_churn.ipynb](notebooks/01_telco_churn.ipynb) | 이탈 여부 층화 분할, 학습 자료의 중앙값·스케일·인코딩 사용, 정확도·정밀도·재현율·F1·ROC-AUC·log loss |
| [02_titanic_classification.ipynb](notebooks/02_titanic_classification.ipynb) | 고정 규칙의 특징 생성, ColumnTransformer·Pipeline, 5겹 교차검증, 랜덤포레스트 튜닝, 순열 중요도 |
| [03_diabetes_regression.ipynb](notebooks/03_diabetes_regression.ipynb) | 평균 기준선, 회귀 모델 비교, 학습 자료 내 Ridge 탐색, 남겨 둔 자료의 MAE·RMSE·R²와 잔차 |
| [04_decision_tree_impurity.ipynb](notebooks/04_decision_tree_impurity.ipynb) | Gini 불순도, 가중 불순도, 정보이득을 직접 계산해 분기 해석 |
| [oil_price_analysis.py](oil_price_analysis.py) | 주유소 관측 완전성, 지역별 주유소 평균 비교, 날짜 정렬과 과거 Dubai 가격의 시차 상관 |

## 실행 방법

저장소 루트에서 `analysis/requirements.txt`와 필요하면 `requirements-notebooks.txt`를 설치합니다. [데이터 준비](../data/README.md) 후 노트북의 셀을 위에서부터 실행합니다. 루트나 `analysis/notebooks`에서 열어도 프로젝트 경로를 찾습니다.

```bash
python analysis/oil_price_analysis.py --oil-dir data/oil --year 2019

# 별도로 준비한 국제 유가 CSV가 있을 때
python analysis/oil_price_analysis.py --oil-dir data/oil --dubai-csv data/dubai_2019.csv
```

국제 유가 CSV 열은 `date,close`입니다. 날짜는 ISO 형식, `close`는 양수 숫자로 준비합니다. 스크립트가 외부 API를 호출하거나 인증정보를 읽지는 않습니다. 생성 파일은 `analysis/outputs/`에 저장됩니다.

## 분석에서 주의한 점

- 유가의 날짜는 원자료 `기간` 열에서 읽습니다. 행 번호를 날짜로 바꾸던 원본 코드를 수정했습니다.
- 중복된 주유소·날짜는 오류로 처리합니다. 0원·결측 가격을 제외한 뒤 해당 연도 전체 날짜가 있는 주유소만 사용합니다.
- 지역 비교는 주유소별 연평균을 한 관측치로 사용합니다. 같은 주유소의 365일을 독립 표본 365개로 세지 않습니다. 지역적 군집·입지 차이까지 제거한 인과 효과는 아닙니다.
- 시차 `k`는 `retail(t)`와 `Dubai(t-k일)`의 관계입니다. 미래 가격을 현재 예측 변수로 쓰지 않습니다. 없는 날짜를 임의로 채우지 않고 쌍이 성립하는 날짜 수를 함께 기록합니다.
- 가격 수준의 상관과 대응 날짜 사이 변화량의 상관을 구분합니다. 시계열 의존성·환율·세금·수요 등은 추가 검토 대상이며, 단순 상관으로 가격 전가의 인과관계를 단정하지 않습니다.
- Titanic의 검증 자료는 여러 진단에 사용한 탐색용 holdout입니다. 모델 선택 후 처음 보는 별도 시험 세트처럼 주장하지 않습니다.

[재실행 지표](results/reproduced_metrics.json) · [검증 기록](../docs/VALIDATION.md)
