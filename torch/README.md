# CIFAR-10 model comparison and inference API

기본 CNN → 하이퍼파라미터 튜닝 → 데이터 증강 → ImageNet 사전학습 ResNet18 분류층 학습을 비교합니다. 원본 노트북의 모델 구조와 실험 조건을 바탕으로 데이터셋, 모델, 학습, API를 파일로 분리했습니다.

| 파일 | 역할 |
|---|---|
| [dataset.py](dataset.py) | CSV 스키마·클래스·중복 ID·파일 존재 여부 검사, 고정 seed 분할 |
| [models.py](models.py) | 2층 CNN과 동결 ResNet18 + 10개 클래스 분류층 |
| [vae.py](vae.py) | Fashion-MNIST 실습의 VAE 모델과 재구성·KL 손실 |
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

## 한국어 NLP 실습

12월 11일 자료에서 모델 학습과 추론을 구분해 세 노트북을 추가했습니다. 원본의 저장 출력은 제거하고 집계 지표와 평가 조건을 [NLP 결과 설명](results/NLP_RESULTS.md)에 따로 기록했습니다.

| 노트북 | 핵심 내용과 실행 장치 |
|---|---|
| [03_roberta_document_finetuning.ipynb](notebooks/03_roberta_document_finetuning.ipynb) | MPS, RoBERTa 본체와 분류층 전체 미세조정, 서로 다른 학습률, 검증 기반 선택, 저장 후 재로딩 |
| [04_roberta_trainer.ipynb](notebooks/04_roberta_trainer.ipynb) | CUDA, FP16, TrainingArguments·Trainer, 내부 val로 선택한 후 별도 test 평가 |
| [05_korean_sentiment_inference.ipynb](notebooks/05_korean_sentiment_inference.ipynb) | CPU, 사전 미세조정된 KoELECTRA, 단건·6개 배치 추론, 중립 클래스가 없는 모델의 한계 |

두 RoBERTa 실험의 실제 과제는 **원문 앞 192토큰으로 첫 주석의 라벨을 예측하는 것**입니다. 문장마다 라벨을 대응시킨 문장 분류 벤치마크가 아닙니다. MPS의 Macro F1 0.8240은 모델 선택에 사용한 검증 결과이며, Trainer의 0.8092는 노트북 내부의 별도 test 결과입니다. 같은 Validation 원천의 역할이 실험마다 달라 수치를 단순한 개선 효과로 비교하지 않습니다.

장치에 맞는 PyTorch를 설치한 뒤 `torch/requirements-nlp.txt`와 노트북 패키지를 준비합니다. 새 노트북의 모델 다운로드·전체 학습은 이번 공개 정리에서 재실행하지 않았습니다. 기존 CIFAR-10 환경과 새 NLP 환경은 분리해서 사용할 수 있습니다.

```bash
python -m pip install -r torch/requirements-nlp.txt -r requirements-notebooks.txt
```

분류 원자료의 기본 경로는 `data/sentence_types/01-1.정식개방데이터/`입니다. `Training`과 `Validation`을 포함하는 디렉터리를 `SENTENCE_DATA_DIR`로 지정할 수도 있습니다. [데이터 구조](../data/README.md)를 따르며 결과는 Git에서 제외하는 `torch/outputs/`에 저장합니다. 감성 추론은 이 원자료를 읽지 않고 지정한 사전 미세조정 모델을 사용합니다.

## ONNX 변환과 로컬 API

원본의 한국어 리뷰 분류 모델 변환·추론 실습을 [변환 코드](onnx_export.py)와 [API 코드](onnx_sentiment.py)로 정리했습니다. 로컬에 이미 준비한 이진 분류 모델과 토크나이저가 필요하며, 저장소에는 가중치를 포함하지 않습니다. 입력은 `input_ids`, `attention_mask`, `token_type_ids`의 세 int64 텐서를 사용하는 모델을 기준으로 합니다. 모델과 토크나이저는 로컬 파일만 사용하며 다운로드하지 않습니다.

```bash
python -m pip install -r torch/requirements.txt -r torch/requirements-onnx.txt
python torch/onnx_export.py --model-dir /path/to/local/model \
  --output-dir torch/outputs/onnx_sentiment --label0 부정 --label1 긍정
python torch/onnx_sentiment.py --model-dir torch/outputs/onnx_sentiment
```

변환은 이미 존재하는 출력 경로를 덮어쓰지 않습니다. 라벨의 순서는 사용하는 모델의 실제 학습 설정과 맞춰야 합니다. API는 기본적으로 `127.0.0.1:18800`에 열리며, `GET /health`와 `POST /predict`를 제공합니다. 요청 형식은 `{"text": "예시 문장"}`입니다. 빈 문자열과 2,000자를 넘는 입력을 거부하며, softmax 점수는 보정된 실제 정답 확률이 아닙니다.

원본에 저장된 세 입력의 PyTorch·ONNX 비교와 이번 합성 모델 테스트는 [별도 설명](../docs/RECENT_EXERCISES.md#한국어-리뷰-분류와-onnx-추론)에서 구분합니다. 원본 모델의 전체 시험셋 재평가나 속도 비교는 하지 않았습니다.

## VAE 모델 구조

`vae.py`는 28×28 단일 채널 입력을 위한 변분 오토인코더와 손실 함수를 원본 실습에서 분리한 모델 예제입니다. 데이터 다운로드와 학습은 포함하지 않으며, 합성 입력의 크기·손실·기울기만 오프라인 검사했습니다. 실제 학습 결과나 생성 품질을 새로 측정하지 않았습니다. 기존 PyTorch 의존성을 사용합니다.
