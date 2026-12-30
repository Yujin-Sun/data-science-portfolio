# 분석 기록과 공개 코드

파일명에 들어 있는 날짜는 원본을 찾기 위한 식별자입니다. 기존 결과와 공개 과정에서 추가한 검증을 구분했습니다.

| 원본 기록 | 공개 자료 | 공개 과정에서 한 작업 |
|---|---|---|
| `analysis/20261125.ipynb` | [서울 주유소 가격](../analysis/oil_price_analysis.py) | 날짜 열 파싱, 주유소 단위 비교, 중복 및 시차 방향 검사 |
| `torch/data_1210/20261211-문장분류_GPU_미세조정.ipynb` | [MPS 경로](../torch/notebooks/03_roberta_document_finetuning.ipynb) | 모델 저장 경로 정리와 재로딩 기록 검토 |
| `torch/data_1210/20261211-문장분류_GPU_Trainer.ipynb` | [CUDA 경로](../torch/notebooks/04_roberta_trainer.ipynb) | 토크나이저 길이 통일과 [라벨별 오류 분석](../torch/results/NLP_RESULTS.md) |
| `torch/20261217.ipynb`, `torch/20261218.ipynb`, `torch/onnx_serving.py` | [감성 모델 변환과 API](../torch/README.md) | 로컬 전용 로딩, 입력·라벨 검증, 합성 모델 자동 검사 |

[집계 검산 코드](../tools/verify_results.py)는 저장된 혼동행렬과 지역별 가격 집계를 다시 계산하기 위해 추가했습니다. 원본에는 제공받은 코드가 포함되어 있습니다. 위 표는 원본에서 이어받은 작업과 공개 과정의 변경 사항을 구분합니다.
