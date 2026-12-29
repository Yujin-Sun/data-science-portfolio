# Data analysis and statistical learning

전처리·검증 절차를 읽을 수 있도록 통계·모델링 노트북과 유가 분석 스크립트, PDF RAG 예제를 선별했습니다. 저장 출력은 제거했습니다. 기존 분석의 재실행 지표와 새 RAG의 정적 검토 범위는 구분합니다.

| 파일 | 핵심 내용 |
|---|---|
| [01_telco_churn.ipynb](notebooks/01_telco_churn.ipynb) | 이탈 여부 층화 분할, 학습 자료의 중앙값·스케일·인코딩 사용, 정확도·정밀도·재현율·F1·ROC-AUC·log loss |
| [02_titanic_classification.ipynb](notebooks/02_titanic_classification.ipynb) | 고정 규칙의 특징 생성, ColumnTransformer·Pipeline, 5겹 교차검증, 랜덤포레스트 튜닝, 순열 중요도 |
| [03_diabetes_regression.ipynb](notebooks/03_diabetes_regression.ipynb) | 평균 기준선, 회귀 모델 비교, 학습 자료 내 Ridge 탐색, 남겨 둔 자료의 MAE·RMSE·R²와 잔차 |
| [04_decision_tree_impurity.ipynb](notebooks/04_decision_tree_impurity.ipynb) | Gini 불순도, 가중 불순도, 정보이득을 직접 계산해 분기 해석 |
| [oil_price_analysis.py](oil_price_analysis.py) | 주유소 관측 완전성, 지역별 주유소 평균 비교, 날짜 정렬과 과거 Dubai 가격의 시차 상관 |
| [05_pdf_rag.ipynb](notebooks/05_pdf_rag.ipynb) | PDF 빈 본문·NUL·메타데이터 정제, Ollama 임베딩, PGVector 검색, 페이지 출처를 포함한 응답 |
| [rag_documents.py](rag_documents.py) | 외부 호출 없이 검사할 수 있는 입력 정제와 컨텍스트 구성 함수 |
| [parallel_checks.py](parallel_checks.py) | 독립적인 두 검사와 결과 취합을 외부 호출 없이 재구성한 예제 |
| [svd_image.py](svd_image.py) | RGB 채널별 특이값 분해와 저차원 근사, 이론적 원소 수 비교 |
| [embedding_ranking.py](embedding_ranking.py) | 입력된 임베딩의 코사인 유사도 순위와 입력 검증 |
| [knowledge_graph.py](knowledge_graph.py) | 합성 자료 RDF 그래프와 고정 SPARQL 질의 |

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

## PDF RAG 실행 조건

RAG는 통계 분석과 별도 환경으로 준비할 수 있습니다.

```bash
python -m pip install -r analysis/requirements-rag.txt -r requirements-notebooks.txt
```

사용 권한이 있는 PDF를 `data/rag/`에 두거나 `RAG_PDF_DIR`로 위치를 지정합니다. 필요한 설정은 아래와 같습니다. 접속값을 셀이나 Git 파일에 입력하지 않고 실행 환경에서 지정합니다.

| 환경변수 | 용도 |
|---|---|
| `PGVECTOR_CONNECTION` | pgvector 확장이 준비된 별도 실습 PostgreSQL DB |
| `OLLAMA_EMBEDDING_MODEL` | 로컬 Ollama에 준비한 임베딩 모델 이름 |
| `OLLAMA_BASE_URL` | 선택 사항, 기본 `http://127.0.0.1:11434` |
| `OPENAI_MODEL`, `OPENAI_API_KEY` | 응답 생성에 사용할 LLM 설정 |
| `RAG_PDF_DIR` | 선택 사항, PDF를 읽을 디렉터리 |

실행하면 PDF 본문이 지정한 DB에 저장되고 검색한 본문이 LLM에 전달됩니다. 매 실행은 새 collection을 만듭니다. 공개본은 본문과 출처·페이지를 함께 전달하고 문서에 근거가 없으면 답을 유보하도록 구성했으며, 검색 정확도나 환각 감소를 측정하지 않았습니다. MMR 설정과 작은 BM25 예제는 하이브리드 검색 성능 검증과 구분합니다.

## 독립 검사와 결과 취합

`parallel_checks.py`는 금액 한도와 영수증 여부를 따로 확인한 뒤 두 결과를 합칩니다. LangGraph 실습의 분기·합류 아이디어를 표준 라이브러리 함수로 다시 구성했으며 실제 병렬 실행이나 언어 모델 호출을 하지 않습니다. 입력 검증은 공개 정리에서 추가했습니다.

## SVD 이미지 근사

`svd_image.py`는 NumPy로 RGB 채널을 각각 분해하고 상위 성분으로 복원합니다. 사용자 입력 영상을 저장하거나 다운로드하지 않습니다. 반환 값은 부동소수점 배열이며 표시·저장할 때 범위 제한과 자료형 변환은 호출자가 결정합니다. 원소 수 비율은 자료형 차이와 실제 파일 인코딩을 반영하지 않으므로 파일 압축률이 아닙니다.

## 임베딩 유사도 순위

`embedding_ranking.py`는 호출자가 준비한 벡터를 정규화해 코사인 유사도를 계산하고 상위 결과를 반환합니다. 원본의 이미지·텍스트 검색 흐름을 바탕으로 공개 정리 과정에서 작성한 오프라인 예제이며 모델이나 데이터를 불러오지 않습니다. 동점은 입력 순서를 따르고 영벡터와 비정상 입력을 거부합니다. 실제 검색 품질을 측정한 결과가 아닙니다.

## RDF 그래프 예제

`knowledge_graph.py`는 합성 도서·주제 관계를 RDF로 만들고 고정 SPARQL 질의에 RDF 값을 바인딩합니다. 원본 지식 그래프 실습의 관계·질의 구조를 참고해 공개 정리에서 새로 작성했습니다. 사용자의 문서나 모델 호출은 포함하지 않습니다. 의존성은 `analysis/requirements.txt`에 있습니다. 임의의 모델 생성 질의를 실행하거나 검색 정확도를 평가한 예제는 아닙니다.
