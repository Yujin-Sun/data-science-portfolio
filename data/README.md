# 입력 자료와 실행 조건

[집계 검산](../tools/verify_results.py)과 [자동 검사](../docs/VALIDATION.md)는 별도 데이터 파일 없이 실행할 수 있습니다. 원자료 분석이나 모델 학습을 다시 수행하려면 아래 입력을 준비합니다.

## 주유소 가격

`data/oil/`에 이름에 ‘주유소’가 들어간 CP949 CSV를 둡니다. 필수 열은 주유소 식별자 `번호`, 자치구명 `지역`(예시 `서울 강남구`), 날짜 `기간`(YYYYMMDD), 원/L 단위 `휘발유`입니다. 선택 입력인 `data/dubai_2019.csv`에는 `date,close` 열과 중복 없는 ISO 날짜, 양수 가격이 필요합니다.

## 감성 모델

`data/sentiment/`에 사용 권한이 있는 Hugging Face 이진 분류 모델과 토크나이저를 둡니다. 변환기는 `input_ids`, `attention_mask`, `token_type_ids` 세 입력을 사용합니다. 추론에는 변환한 모델, 토크나이저와 라벨 매핑이 필요합니다. [변환 명령](../torch/README.md)

## 한국어 문서 분류

문서 분류 전용 환경에서 장치에 맞는 PyTorch와 `torch/requirements-nlp.txt`, `requirements-notebooks.txt`를 설치합니다. MPS 또는 CUDA에 맞는 [노트북](../torch/results/NLP_RESULTS.md)을 선택합니다. 사전학습 모델이 캐시에 없으면 모델 다운로드가 필요합니다.

`SENTENCE_DATA_DIR`로 자료 루트를 지정합니다. 기본 위치는 `data/sentence_types/01-1.정식개방데이터/`입니다.

| 하위 경로 | 파일 규칙 |
|---|---|
| Training/01.원천데이터/ | TS_*.zip 안의 TXT |
| Training/02.라벨링데이터/ | TL_*.zip 안의 같은 이름 JSON |
| Validation/01.원천데이터/ | VS_*.zip |
| Validation/02.라벨링데이터/ | VL_*.zip |

JSON에서 `metaData.ID`와 `annotation[0].label`을 사용합니다. 원문과 개별 예측, 가중치는 공개본에 포함하지 않습니다.
