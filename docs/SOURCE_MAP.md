# Source mapping

날짜별 실습 파일을 그대로 나열하는 대신, 분석 흐름과 실험 근거를 확인할 수 있는 파일을 선택했습니다. 학습 내용과 새 정리 코드를 구분하기 위한 대응표입니다.

| 원본 | 제출본 | 정리 내용 |
|---|---|---|
| `analysis/20261119.ipynb` | `analysis/notebooks/01_telco_churn.ipynb` | 저장 출력 제거, 데이터 경로 통일, 평가 함수 전역 상태 정리 |
| `analysis/20261123-타이타닉_모델학습.ipynb` | `analysis/notebooks/02_titanic_classification.ipynb` | 데이터·모델 저장 경로 통일, 존재하지 않는 파일 안내 제거, 단일 프로세스 CV |
| `analysis/20261125_회귀_모델학습.ipynb` | `analysis/notebooks/03_diabetes_regression.ipynb` | 저장 출력·개인 환경 메타데이터 제거, 환경 안내 갱신 |
| `analysis/20261124-결정트리_불순도_계산.ipynb` | `analysis/notebooks/04_decision_tree_impurity.ipynb` | 데이터·결과 저장 경로 통일 |
| `analysis/20261125.ipynb` | `analysis/oil_price_analysis.py` | 잘못된 날짜 변환 수정, 불완전한 셀 제거, 중복·관측 완전성 검사, 과거 유가를 쓰는 시차 정의 |
| `torch/20261202.ipynb` | `torch/notebooks/01_cifar10_model_comparison.ipynb` | 핵심 비교 실험 선택, 설치 셀·중복 모델 정의·개인 절대 경로 제거, 존재하지 않는 fine-tuned 모델 안내 수정 |
| `torch/cifar_cnn_1.py`, `torch/20261202.ipynb` | `torch/dataset.py`, `torch/models.py`, `torch/train.py` | 기존 모델과 학습 흐름을 모듈·CLI로 정리, 조기 데이터 검사, 실행 메타데이터 저장 |
| `torch/model_serving.py` | `torch/model_serving.py` | 체크포인트 경로 설정, 모델 정의 공유, 클래스 순서 검증, 테스트 가능한 앱 생성 함수 |
| `torch/20261202-2.ipynb` | `torch/notebooks/02_prediction_api.ipynb` | 로컬 이미지 분류 API 호출만 남긴 클라이언트로 재구성 |
| `torch/outputs/.../comparison.csv`, `tuning.csv` | `torch/results/` | 기존 결과를 원문 그대로 보존 |
| `analysis/20261211.ipynb` | `analysis/notebooks/05_pdf_rag.ipynb`, `analysis/rag_documents.py` | PGVector 경로를 선별, 접속값을 환경변수로 전환, 빈 본문·NUL·메타데이터 정제와 출처 페이지 보존, 새 collection 사용 |
| `torch/data_1210/20261211-문장분류_GPU_미세조정.ipynb` | `torch/notebooks/03_roberta_document_finetuning.ipynb` | MPS 전체 미세조정과 저장 재로딩 흐름 유지, 경로 대입의 쉼표 수정, 데이터 경로와 생성 결과 위치 통일 |
| `torch/data_1210/20261211-문장분류_GPU_Trainer.ipynb` | `torch/notebooks/04_roberta_trainer.ipynb` | train·val·test 역할 유지, 로컬 경로 제거, 저장 토크나이저의 입력 길이 192 지정 |
| `torch/data_1210/20261211-한국어_감성분석_추론.ipynb` | `torch/notebooks/05_korean_sentiment_inference.ipynb` | CPU 단건·배치 추론 유지, 출력·환경 메타데이터 제거, 모델의 중립 문장 한계 설명 |
| MPS `metrics.json`, `reload_verification.json`; Trainer 노트북 출력 | `torch/results/nlp_recorded_metrics.json` | 실제 접속정보·원문·개별 예측 배열 없이 집계 지표와 혼동행렬 및 재로딩 일치 기록만 보존 |

원본의 환경 파일, 가상환경, 캐시, DB 접속 설정을 포함한 실습, 불완전한 설치·탐색용 셀, 외부 API를 사용하는 미완성 실습 앱, 중복 학습 노트북은 제출본에서 제외했습니다. 내려받은 영상·자막·PDF·강의자료·이미지와 원자료·pickle·모델 가중치도 포함하지 않습니다. 원본 폴더는 변경하지 않았습니다.

유가 원본의 국제 유가 상관계수는 날짜 처리 문제가 있어 대표 성과로 사용하지 않습니다. 정리한 코드의 시차 상관 경로는 합성 자료로 검증하며, 실제 국제 유가 CSV에 대한 재실행과는 구분합니다.

## 12월 11일 공개 범위

RAG의 Chroma 적재 오류와 임베딩 벡터·PDF 전문 출력, 설치 셀은 공개본에 옮기지 않았습니다. MMR과 BM25는 설정·소규모 예제로 구분하며 성능 개선을 주장하지 않습니다. 접속값을 포함한 원본 파일 자체와 빈 `torch/20261211.ipynb`도 제외했습니다.

공개본 정리 과정의 경로·저장 설정 수정과 입력 정제 함수 추출은 기존 실습 이후의 보완입니다. 수업 제공 코드와 직접 작성 코드의 개별 기여율은 확인되지 않았으므로 독자 설계·운영 성과로 표현하지 않습니다. 개인 이력서·자기소개서용 경험 정리 문서는 이 코드 저장소의 공개 자료에 포함하지 않았습니다.
