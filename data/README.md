# Dataset setup

원자료·압축 데이터·모델 가중치는 공개 저장소에 포함하지 않습니다. 직접 준비한 데이터를 아래 위치에 둡니다.

| 위치 | 준비할 데이터 |
|---|---|
| `data/Telco-Customer-Churn.csv` | [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d/tree/master/data)의 동일 이름 CSV |
| `data/titanic_train.csv` | [Kaggle Titanic](https://www.kaggle.com/c/titanic/data)의 `train.csv`를 해당 이름으로 저장 |
| `data/oil/*주유소*.csv` | 기존 실습의 상·하반기 주유소 가격 CSV, CP949 인코딩 |
| `data/dubai_2019.csv` | 선택 사항: 직접 확보한 국제 유가 자료를 `date,close` 열로 정리 |
| `data/cifar10/trainLabels.csv` | [Kaggle CIFAR-10](https://www.kaggle.com/c/cifar-10/data)의 라벨 CSV |
| `data/cifar10/train/train/<id>.png` | 같은 대회의 `train.7z`에서 추출한 이미지 50,000장 |

Diabetes 회귀는 scikit-learn의 내장 데이터를 사용하므로 별도 파일이 필요하지 않습니다.

주유소 CSV의 필수 열은 `번호`, `지역`, `기간`, `휘발유`입니다. `기간`은 `20190101` 형식이며 휘발유는 원자료의 리터당 판매가격입니다. 국제 유가 가격의 원자료·단위·상품 종류·조회 기간은 별도로 확인해야 합니다. 원본 실습에는 Naver 국제 원유 차트 조회가 포함되어 있으나, 해당 응답을 보관한 CSV가 없어 이번 제출본의 국제 유가 상관계수는 재현 수치로 제시하지 않습니다.

데이터 폴더에서 추적하는 파일은 이 README 하나입니다.

## 문서 라벨 분류와 PDF RAG

문서 라벨 분류 노트북은 `01-1.정식개방데이터` 내부의 아래 구조를 읽습니다. 기본 위치는 `data/sentence_types/01-1.정식개방데이터/`이며 `SENTENCE_DATA_DIR`로 이 디렉터리를 지정할 수 있습니다.

| 하위 경로 | 파일 규칙 |
|---|---|
| `Training/01.원천데이터/` | `TS_*.zip`, 내부 TXT 원문 |
| `Training/02.라벨링데이터/` | 대응하는 `TL_*.zip`, 같은 이름의 JSON |
| `Validation/01.원천데이터/` | `VS_*.zip` |
| `Validation/02.라벨링데이터/` | 대응하는 `VL_*.zip` |

각 JSON은 `metaData.ID`와 `annotation[0].label`을 사용합니다. 학습 코드는 원문 앞 192토큰으로 첫 주석의 라벨을 예측하며 문장별 라벨을 각각 학습하지 않습니다. MPS와 Trainer에서 Validation의 역할이 다르므로 [평가 조건](../torch/results/NLP_RESULTS.md)을 함께 확인하세요.

PDF RAG는 사용 권한이 있는 PDF를 `data/rag/`에 준비하거나 `RAG_PDF_DIR`로 지정합니다. 예제 PDF, 원문 추출 결과, 벡터 DB와 모델 파일은 저장소에 포함하지 않습니다.
