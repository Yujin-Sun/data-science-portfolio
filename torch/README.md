# CIFAR-10 model comparison and inference API

기본 CNN → 하이퍼파라미터 튜닝 → 데이터 증강 → ImageNet 사전학습 ResNet18 분류층 학습을 비교합니다. 원본 노트북의 모델 구조와 실험 조건을 바탕으로 데이터셋, 모델, 학습, API를 파일로 분리했습니다.

| 파일 | 역할 |
|---|---|
| [dataset.py](dataset.py) | CSV 스키마·클래스·중복 ID·파일 존재 여부 검사, 고정 seed 분할 |
| [models.py](models.py) | 2층 CNN과 동결 ResNet18 + 10개 클래스 분류층 |
| [train.py](train.py) | 기준선, 3개 튜닝 후보, 증강, 전이학습, 검증 손실 기반 선택, 시험 평가·저장 |
| [model_serving.py](model_serving.py) | 저장 모델을 시작 시 로드하는 로컬 CPU FastAPI |
| [실험 노트북](notebooks/01_cifar10_model_comparison.ipynb) | 원본 실험 흐름을 읽기 위한 출력 제거 노트북 |
| [API 클라이언트](notebooks/02_prediction_api.ipynb) | 로컬 API 상태 조회·이미지 업로드 |

## 학습

[데이터 구조](../data/README.md)에 따라 Kaggle의 `trainLabels.csv`와 이미지 50,000장을 준비합니다. 저장소 루트에서 실행합니다.

```bash
python -m pip install -r torch/requirements.txt
python torch/train.py --data-root data/cifar10 --output torch/outputs/experiment
```

장치는 CUDA → MPS → CPU 순으로 선택합니다. `--device cpu` 등으로 지정할 수 있습니다. 전이학습 최초 실행에는 torchvision의 ImageNet 가중치 다운로드가 필요합니다.

작은 데이터로 CNN 실행 경로만 점검하려면:

```bash
python torch/train.py --data-root data/cifar10 --quick --skip-transfer
```

빠른 실행은 학습 2,000장·검증 500장·시험 500장과 짧은 학습을 사용합니다. 이 점수를 기존 전체 실험 결과와 비교하지 않습니다. 출력 폴더는 새 경로여야 하며 기존 실험을 덮어쓰지 않습니다.

생성 파일: 모델별 `.pt`, `comparison.csv`, `tuning.csv`, `history.json`, seed·분할 개수·분할 해시·선택 모델을 담은 `config.json`. 모델과 생성 출력은 Git에서 제외합니다.

## 로컬 API

전체 실험에서 만든 `resnet_head.pt`를 지정합니다. 체크포인트를 읽을 때 사전학습 가중치를 다시 다운로드하지 않습니다.

```bash
MODEL_PATH="$PWD/torch/outputs/experiment/resnet_head.pt" \
python -m uvicorn model_serving:app --app-dir torch --host 127.0.0.1 --port 18518

curl http://127.0.0.1:18518/health
curl http://127.0.0.1:18518/classes
curl -X POST http://127.0.0.1:18518/predict -F 'file=@example.png'
```

| 경로 | 입력 / 응답 |
|---|---|
| `GET /health` | 모델 종류, CPU 장치, 체크포인트 SHA-256 |
| `GET /classes` | 체크포인트와 일치하는 10개 클래스 순서 |
| `POST /predict` | multipart 이미지 → 클래스, softmax 점수, 클래스별 점수 |
| `POST /predict/base64` | `{"image_base64": "..."}` → 같은 형식의 예측 |

PNG/JPEG/WEBP, 이미지 파일 5 MiB 이하·2천만 픽셀 이하를 검사합니다. 빈 파일·해석 불가능한 이미지·잘못된 Base64를 거부합니다. 학습 때와 동일한 ResNet18 전처리와 `eval()`·`inference_mode()`를 사용합니다.

이 API는 로컬 추론 시연용입니다. softmax 점수는 보정된 실제 정답 확률을 의미하지 않으며, 10개 클래스 밖의 이미지에도 클래스 하나를 반환합니다.

## 결과와 검증

[기존 전체 실험 결과](results/README.md)와 [이번 검증 범위](../docs/VALIDATION.md)를 구분해 기록했습니다. 기본 CNN 52.65%, 전이학습 모델 85.45%는 기존 저장 CSV에서 확인한 내부 시험 정확도입니다. ResNet18의 backbone 전체를 미세조정한 결과가 아니라 **분류층만 학습한 결과**입니다.
