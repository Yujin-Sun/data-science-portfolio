# 한국어 감성 모델을 ONNX로 바꿔도 예측이 유지될까?

변환 단계에서는 두 모델이 같은 입력을 받았을 때 원점수인 로짓과 최종 라벨이 얼마나 달라지는지 확인합니다. API 단계에서는 잘못된 입력이 모델까지 전달되는지 검사합니다.

| 확인한 범위 | 결과 | 해석 |
|---|---|---|
| [기존 모델 비교 기록](results/recent_sentiment_metrics.json) | 입력 3건의 라벨 일치, 최대 로짓 절대 차이 0.00000262 | 입력이 적어 전체 데이터에서의 일치율은 알 수 없습니다. |
| [합성 모델 변환](../tests/test_onnx_sentiment.py) | 배치와 길이가 각각 (1, 3), (2, 2)인 입력에서 PyTorch와 ONNX Runtime 출력 비교 | 학습 가중치가 없어도 동적 차원과 변환 경로를 검사할 수 있습니다. |
| [API 경계 검사](onnx_sentiment.py) | 빈 문자열, 공백, 길이 초과, 잘못된 타입과 추가 필드를 거부 | 잘못된 요청 5종에서 추론 호출 횟수도 0인지 확인합니다. |

리뷰 분류의 기존 기록에는 학습 126,584건과 검증 31,647건, 검증 Macro F1 0.9459가 남아 있습니다. 라벨의 생성 이력과 독립 시험 자료는 확인되지 않았습니다. 이 수치로 변환 후 정확도나 처리 속도를 추정할 수 없습니다.

## 변환부터 요청까지

[두 클래스의 로컬 모델과 토크나이저](../data/README.md)를 준비합니다. 모델의 실제 클래스 순서에 맞게 라벨을 지정합니다. [변환기](onnx_export.py)는 기존 출력 디렉터리를 덮어쓰지 않습니다.

```bash
python -m pip install -r torch/requirements.txt -r torch/requirements-onnx.txt
mkdir -p torch/outputs
python torch/onnx_export.py --model-dir data/sentiment --output-dir torch/outputs/export --label0 부정 --label1 긍정
python torch/onnx_sentiment.py --model-dir torch/outputs/export
```

서버 기본 포트는 18800입니다. `GET /health`에서 라벨 순서를 확인한 다음 `POST /predict`에 `{"text":"설명이 간결해서 이해하기 쉬웠어요."}`를 보냅니다. 입력은 공백을 제외한 내용이 있어야 하며 최대 2,000자입니다. 토크나이저는 128토큰까지 사용합니다. 반환하는 softmax 점수의 확률 보정은 검증하지 않았습니다.

## 별도 프로젝트

[한국어 문서 네 유형의 오분류 분석](results/NLP_RESULTS.md)은 첫 주석 예측과 저장 일관성을 다룹니다. 두 클래스의 감성 모델과 평가 대상이 다릅니다.
