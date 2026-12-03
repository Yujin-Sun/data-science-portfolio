# Original experiment results

`comparison.csv`와 `tuning.csv`는 원본 `torch/outputs/20261202_115656_227386/`에서 내용 변경 없이 가져온 결과입니다. 해당 원본 실험의 코드는 `torch/notebooks/01_cifar10_model_comparison.ipynb`에 대응합니다.

- 데이터: Kaggle CIFAR-10의 라벨 있는 학습 이미지 50,000장
- seed: 42, `torch.randperm` 분할
- 학습 / 검증 / 내부 시험: 35,000 / 5,000 / 10,000
- CNN 기준선: Conv(3→8) → MaxPool → Conv(8→16) → MaxPool → Linear(1024→10), ToTensor, SGD
- CNN 튜닝: 정규화와 AdamW; 학습률·weight decay·배치 크기 3개 조합을 검증 손실로 비교
- 증강: RandomCrop, RandomHorizontalFlip; 검증·시험 자료에는 증강하지 않음
- ResNet18: ImageNet 가중치의 backbone과 BatchNorm 통계를 동결하고 10개 클래스 분류층만 학습
- 선택: 검증 손실이 가장 낮은 모델을 시험 점수를 계산하기 전에 선택

| 모델 | 검증 손실 | 내부 시험 정확도 | 정답 수 / 시험 수 |
|---|---:|---:|---:|
| baseline | 1.3337 | 52.65% | 5,265 / 10,000 |
| tuned_cnn | 1.0559 | 62.99% | 6,299 / 10,000 |
| augmented_cnn | 1.0512 | 63.43% | 6,343 / 10,000 |
| resnet_head | 0.4071 | 85.45% | 8,545 / 10,000 |

`standalone_cnn_test.json`은 다른 실험인 `20261201.ipynb`의 저장 결과입니다. 정확도 58.17%는 위 비교 실험의 baseline 점수가 아니며, 비교 표에 합치지 않았습니다.

## 해석 범위

이 수치는 단일 seed·내부 분할의 교육 실험 결과입니다. 반복 seed의 분산, 별도 외부 시험, 클래스별 불확실성은 보고하지 않았습니다. 사전학습 데이터와 전처리까지 달라지는 비교이므로 성능 차이를 한 가지 설정의 인과 효과로 해석하지 않습니다.

기존 CSV는 이번 정리 작업에서 전체 재학습한 결과가 아닙니다. 기존 체크포인트를 읽을 수 있는지, 추론 API와 입력 검증이 동작하는지, 축소 CNN 학습 경로가 실행되는지는 별도로 검사합니다. [검증 기록](../../docs/VALIDATION.md)을 참고하세요.
