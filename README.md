# Data Science Portfolio · Yujin Sun

데이터 품질 점검부터 전처리, 모델 비교, 이미지 분류 API, 한국어 텍스트 분류와 PDF RAG까지 정리한 **학습 포트폴리오**입니다. `analysis`와 `torch` 폴더의 교육 실습과 이를 공개용으로 정리한 코드를 구분해 기록했습니다.

검토할 때는 아래 순서로 읽으면 분석 설계와 구현을 빠르게 확인할 수 있습니다.

1. [유가 데이터 분석](analysis/oil_price_analysis.py): 날짜 정합성, 관측 단위, 지역 비교, 과거 국제 유가와의 시차 상관분석
2. [분류·회귀 노트북](analysis/README.md): 결측치 처리, 데이터 누수 방지, 교차검증, 다중 평가 지표
3. [CIFAR-10 실험과 API](torch/README.md): CNN, 데이터 증강, ResNet18 전이학습, 저장 모델 추론
4. [한국어 NLP 실습](torch/README.md#한국어-nlp-실습): RoBERTa 전체 미세조정, Trainer, 모델 저장 일관성, KoELECTRA 추론
5. [PDF RAG](analysis/notebooks/05_pdf_rag.ipynb): 빈 페이지·제어문자 정제, 로컬 임베딩, PGVector, 출처를 포함한 응답
6. [검토 흐름](analysis/review_flow.py): 사람의 승인·피드백·재시도 제한을 외부 호출 없이 검증
7. [ONNX 감성 추론](torch/onnx_sentiment.py): 로컬 모델 변환과 ONNX Runtime API, 합성 모델 검증

## 프로젝트

| 프로젝트 | 분석·구현 내용 | 확인할 자료 |
|---|---|---|
| 주유소 가격·국제 유가 | 날짜 파싱, 주유소별 연간 관측 완전성, Welch 검정, 과거 유가와의 시차 상관 | [분석 코드](analysis/oil_price_analysis.py), [재실행 요약](analysis/results/oil_price_summary.json) |
| 고객 이탈·Titanic 분류 | 학습 자료에만 전처리 적합, 기준선, 층화 분할, 교차검증, 튜닝, 순열 중요도 | [고객 이탈](analysis/notebooks/01_telco_churn.ipynb), [Titanic](analysis/notebooks/02_titanic_classification.ipynb) |
| Diabetes 회귀 | 평균 기준선·선형회귀·Ridge·랜덤포레스트 비교, MAE/RMSE/R², 잔차 분석 | [회귀 노트북](analysis/notebooks/03_diabetes_regression.ipynb), [재실행 지표](analysis/results/reproduced_metrics.json) |
| CIFAR-10 이미지 분류 | CNN 기준선·튜닝·증강·동결 ResNet18 분류층 학습, 검증 손실 기반 선택, FastAPI | [학습 코드](torch/train.py), [추론 API](torch/model_serving.py), [기존 실험 CSV](torch/results/comparison.csv) |
| 한국어 문서 라벨 분류 | RoBERTa 본체·분류층의 학습률 분리, MPS 미세조정, CUDA Trainer, 분할별 평가와 재로딩 확인 | [MPS](torch/notebooks/03_roberta_document_finetuning.ipynb), [Trainer](torch/notebooks/04_roberta_trainer.ipynb), [기록된 지표와 한계](torch/results/NLP_RESULTS.md) |
| 한국어 감성 추론 | 사전 미세조정된 KoELECTRA의 CPU 단건·배치 추론, 토큰·마스크·logits·라벨 해석 | [추론 노트북](torch/notebooks/05_korean_sentiment_inference.ipynb) |
| PDF 문서 검색과 응답 | 빈 본문·NUL 문자와 메타데이터 정제, 로컬 임베딩과 PGVector, 출처 페이지 보존 | [RAG 노트북](analysis/notebooks/05_pdf_rag.ipynb), [입력 정제 함수](analysis/rag_documents.py) |
| 사람의 검토 흐름 | 승인·거절, 피드백 누적, 세 번의 시도 제한을 상태 전이로 분리 | [검토 흐름](analysis/review_flow.py), [실습과 검증 범위](docs/RECENT_EXERCISES.md) |
| 한국어 감성 모델의 ONNX 추론 | 로컬 모델 변환, 입력·라벨 검증, CPU 추론 API, 합성 모델 출력 비교 | [변환](torch/onnx_export.py), [추론 API](torch/onnx_sentiment.py), [기존 기록과 한계](docs/RECENT_EXERCISES.md#한국어-리뷰-분류와-onnx-추론) |

## CIFAR-10 기존 실험 결과

아래는 원본 실험의 저장 결과입니다. 동일한 Kaggle 학습 데이터 50,000장을 학습 35,000장·검증 5,000장·내부 시험 10,000장으로 분리했습니다. Kaggle 비공개 시험 점수나 CIFAR-10 공식 시험 세트의 점수가 아닙니다.

| 모델 | 내부 시험 정확도 | 기준 CNN과 차이 |
|---|---:|---:|
| 기본 CNN | 52.65% | — |
| CNN 튜닝 | 62.99% | +10.34%p |
| 데이터 증강 CNN | 63.43% | +10.78%p |
| ImageNet 사전학습 ResNet18 + 분류층 학습 | 85.45% | +32.80%p |

![CIFAR-10 internal holdout comparison](torch/results/model_comparison.png)

모델 선택에는 검증 손실을 사용합니다. 전이학습에는 ImageNet 사전학습 가중치와 다른 입력 전처리가 추가되므로 차이를 단일 변경의 효과로 해석하지 않습니다. [평가 조건과 한계](torch/results/README.md)를 함께 확인하세요.

## 실행

Python 3.13에서 확인했습니다. 필요한 프로젝트의 의존성만 설치할 수 있습니다.

```bash
git clone https://github.com/Yujin-Sun/data-science-portfolio.git
cd data-science-portfolio
python3 -m venv .venv
source .venv/bin/activate

# 분석 실습
python -m pip install -r analysis/requirements.txt

# 이미지 분류·API도 실행하는 경우
python -m pip install -r torch/requirements.txt

# 노트북을 여는 경우
python -m pip install -r requirements-notebooks.txt
jupyter lab
```

원자료 준비는 [data/README.md](data/README.md), 프로젝트별 명령은 [analysis](analysis/README.md)와 [torch](torch/README.md)에 있습니다. RAG·NLP·ONNX의 추가 패키지는 각각 `analysis/requirements-rag.txt`, `torch/requirements-nlp.txt`, `torch/requirements-onnx.txt`로 분리했습니다. RAG의 접속정보는 실행 환경에서 지정하며 실제 키·환경 파일·DB 인증값은 포함하지 않습니다.

## 검증과 원본 대응

- [검증 기록](docs/VALIDATION.md): 실제 실행한 검사와 확인하지 못한 범위
- [원본 파일 대응](docs/SOURCE_MAP.md): 선택한 실습, 정리 내용, 제외한 자료
- [공개 파일 검사](tools/check_publication.py): Git 인덱스의 인증정보·원자료·모델 파일·노트북 출력 검사

교육 실습과 이를 정리한 코드의 범위를 보여 주는 자료입니다. 실제 서비스 운영 성과나 별도의 대회 제출 성적으로 표현하지 않습니다.
