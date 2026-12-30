# 결과를 검증하는 방법

저장소 루트에서 Python 3.13으로 실행합니다. 첫 명령은 별도 패키지가 필요 없습니다.

```bash
python tools/verify_results.py
```

| 근거 | 확인할 수 있는 것 | 추가로 필요한 자료 |
|---|---|---|
| [문서 분류 혼동행렬](../torch/results/nlp_recorded_metrics.json) | 표본 수, 정답 수, 라벨별 F1과 Macro F1, 두 유형 사이의 오류 비중 | 원인 분석에는 입력 구간과 주석을 대조할 수 있는 원문이 필요합니다. |
| [주유소 집계](../analysis/results/oil_price_summary.json) | 구별 주유소 수 합계와 전체 기록 수, 두 지역 평균의 일치 | Welch 통계량을 다시 구하려면 주유소별 값이 필요합니다. |
| [ONNX 비교 기록](../torch/results/recent_sentiment_metrics.json) | 기존 3건의 비교 요약 | 전체 표본의 동등성 및 처리량 측정에는 실제 모델과 평가 입력이 필요합니다. |

## 로컬 회귀 검사

아래 명령은 분석과 API 검사를 한 환경에서 실행하는 경우입니다. 패키지를 준비한 뒤에는 원자료, 외부 서비스나 모델 다운로드가 필요 없습니다.

```bash
python -m pip install -r analysis/requirements.txt -r torch/requirements.txt -r torch/requirements-onnx.txt -r requirements-dev.txt
python -m unittest discover -s tests -v
python tools/check_publication.py
```

- [가격 분석](../tests/test_analysis.py)은 합성 CSV의 날짜, 중복, 연중 관측 누락, 비교 단위와 시차 방향을 확인합니다.
- [ONNX 검사](../tests/test_onnx_sentiment.py)는 합성 모델을 변환해 CPU로 실행하고 프로세스 내부에서 API 응답을 확인합니다. 기존 내보내기 방식은 PyTorch에서 지원 종료 예정 경고가 발생합니다.
- [공개 검사](../tools/check_publication.py)는 Git 인덱스의 금지 경로와 인증정보 패턴, 노트북의 저장 출력 및 실행 상태를 점검합니다.

원본 모델 재학습과 원자료 재집계는 자동 검사에 포함되지 않습니다. [원본 대응표](SOURCE_MAP.md) · [자동화 설정](../.github/workflows/ci.yml)
