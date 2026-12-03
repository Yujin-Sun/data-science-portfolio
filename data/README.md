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
