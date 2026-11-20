# VERA 재현 자료

## 무엇을 열면 되는가

전체 실험의 가정, 초기 설계와 개선 과정은 final_design_v1_v2.md 및 최종설계 보고서에 있다. 실제 측정 보고서와 20회 사고실험 보고서를 구분해 실었다. results에는 신규 실험 원표, pilot_rerun/results에는 이번 재실행의 원표, upload의 원본 ZIP에는 앞서 보고된 CPU 결과가 있다. simulated가 붙은 거래는 모의 거래다. 사람이 판정한 금융·제조 기록은 포함되지 않는다.

## 데이터와 실행 순서

데이터 원본과 공개 모델 가중치는 재배포하지 않는다. 패키지의 vera_session/inputs/model/source_files.json과 doc/source_files.json에는 정확한 공개 리비전, 파일별 URL, 크기, SHA-256이 있다. 두 디렉터리가 들어 있는 입력 경로를 준비하면 오프라인으로 재현할 수 있다. UCI digits는 scikit-learn 배포본에 포함된다.

Python 3.12, CPU PyTorch 2.10, Transformers 4.57.6, PyArrow 21, scikit-learn 1.8, SciPy 1.17 환경에서 실행했다. 정확한 배포 버전은 environment.json에 기록했다. 다음 명령은 이미 전달된 결과나 원본을 덮어쓰지 않고 빈 디렉터리에서 처음부터 실행한다.

```shell
python vera_execution/reproduce.py --destination /absolute/empty/vera_run --inputs /absolute/VERA/inputs
```

원 패키지의 재현을 먼저 수행한다. 이어 데이터 분할, 원 가중치 매핑, 원 결과 대조, 숫자·diffusion·모의 실험, 로컬 HTTP, OCR 추출과 위치 보정을 실행한다. 정밀 판독은 공개 모델의 시각 임베딩과 텍스트 디코더를 차례로 평가하고, 별도 코드 함수 실험과 독립 승인 판정을 계산한다. 가중치, 원본 문서 이미지와 질문 전체를 포함하지 않는다.

## 원표 안내

| 파일 | 행 하나의 뜻 |
|---|---|
| doc_manifest.jsonl, doc_generations.jsonl, doc_scored.csv | 질문의 출처·분할, 행동별 원시 문자열, 독립 정답 기준 EM·ANLS. 같은 질문의 여러 행동은 짝지은 관측이다. |
| doc_decoder_profile.csv, doc_execution_equivalence.csv | 같은 개발 질문에서 CPU 배치·스레드 비교, 통합·분할 추론 경로의 원문자열 일치 확인. |
| doc_pairs.csv, doc_diagnostics.csv, doc_question_groups.csv | 판독 변경·근거 조작·질문 유형별 회복과 악화. |
| doc_policy.csv, doc_primary_rows.csv, doc_strong_cross_pipeline.csv | 고정 예산 정책의 기술통계, 50% 예산의 개별 짝차이 입력, 고정 판독기까지 포함한 단순 기준. |
| doc_detail_pairs.csv, doc_detail_predictions.jsonl | 동일한 다섯 뷰·320 영상 토큰에서 상세 타일과 동일 이미지 반복의 차이. 최초 32문항, 규칙 동결 뒤 추가 168문항, 전체 200문항의 표를 각각 doc_detail_pairs, doc_detail_holdout_pairs, doc_detail_full_pairs에 둔다. |
| doc_detail_ocr_predictions.jsonl, doc_detail_ocr_cells.csv, doc_detail_ocr_pairs.csv, doc_detail_ocr_interaction.csv | 두 다섯 뷰 조건에 질문 관련 OCR을 추가한 400답. 2×2 셀의 평균, 구성요소별 회복·악화, 문항별 차이의 차이와 출처 단위 구간. |
| doc_certification.csv, doc_audit.csv | 보정의 선택·오류 수와 상한, 고정 답변에 적용한 각 오류 확률 추정기. |
| doc_paid_screen.csv, doc_paid_screen_selected.csv | 사전 검사 가격과 비율에 따른 운영 재생, 개발에서 비율을 고른 후의 시험 차이. |
| ocr_span_baseline.csv, doc_boxes.csv, doc_boxes_summary.csv | OCR 추출기, 허용 정답이 OCR에 정확히 있는 문서의 약한 위치 상자 평가. |
| digit_action_pairs.csv, digit_policies.csv, digit_paired_intervals.csv | 실제 숫자 라벨에 대한 추가 판독 쌍, 비용 고정 정책, 중복 원본을 묶은 결과. |
| diffusion_factorial.csv | 시드·생성 정밀도·평가 정밀도별 요청 숫자와 평가기 예측의 일치. |
| receipt_capacity.csv, receipt_exact_check.csv, missing_gold.csv, sequential_audit.csv | 모형 난수 실험과 닫힌식 비교, 결측 위험 하한·상한, 반복 검정. |
| code_tasks.jsonl, code_predictions.csv, code_posttraining.csv | 직접 만든 무해한 코드 문제와 테스트, 정책·시드·검사 조건별 출력과 집계. |
| code_sequential_rows.csv, code_sequential_cost.csv, code_order_fit.csv | 검사 순서 6개를 학습에서 비교한 결과와 시험에서 같은 최종 후보를 남기는 데 필요한 입력 조회·후보 실행 수. |
| code_fresh_checks.jsonl, code_strict_holdout.csv | 원래 평가값과 공개 입력의 중복, 양쪽과 겹치지 않는 새 입력 31개와 후보별 재실행·모델별 재채점. |
| transaction_simulated.csv, transaction_observation.csv | 거래 모의에서 시간·개체 분리 및 검토 선택 편향. |
| local_http.csv, local_http_raw.csv, doc_timing.csv, doc_image_cache_timing.jsonl | CPU 서비스 요청별·배치별 시간. 시각 인코딩과 디코딩의 시간 단위는 다르다. |
| pilot_paired_reproduction.csv, release_qa.json | 기존 평균과 독립 재실행 평균의 대응, 결과의 개수·분모·예산·분할 무결성. |

## 숫자의 해석

공식 공개 발췌본의 test 열은 배포본에서 val 계열 질문 ID를 사용한다. 공식 대회의 비공개 시험 성적으로 환산하지 않는다. 고정 모델의 같은 출처에 질문이 여러 개라면 출처 단위로 함께 재표집한다. 다섯 시드의 평균과 모집단의 신뢰구간은 별도 개념이다. 추가 비용의 모의 단위와 CPU 시간, 최대 상주 메모리, 실제 검토자 작업 시간을 구분한다.

권한이나 실제 정답이 필요한 외부 실험에 대한 완료 여부는 최종 보고서의 F1~F10 표에 적었다. 재현 패키지는 소형 CPU 실험, 실제 공개 문서, 원본 코드 함수, CPU 서비스에 해당한다.
