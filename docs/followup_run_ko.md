# VERA 후속 실험 재현 자료

문서 판독과 근거 위치, 재판독 예산, 자동 승인, 코드 검사 개선을 실제 실행한 자료다. reports 폴더에는 한국어 보고서 원고, results에는 실험별 요약과 문항별 결과, dev·cal·test·external/results에는 실행 조건별 모델 출력이 있다. 모든 추가 실험의 초기 가정과 변경 이력은 protocol에 기록했다. 문서 원본, 공개 모델 가중치, FUNSD의 전체 전사 및 원본 이미지는 각 공식 배포처에서 구한다.

## 결과만 검산하기

압축을 풀고 vera_next/src/verify.py를 Python 3으로 실행한다. 외부 데이터와 모델 가중치 없이 포함된 원표의 합계, 짝 비교, 예산, 승인, 독립 함수 입력과 파일 무결성을 확인할 수 있다. 기간은 실행 환경에 따라 달라진다.

## 데이터부터 다시 실행하기

1. baseline/VERA_Final_Experiment_Reproduction.zip의 README와 vera_execution/reproduce.py에 따라 이전 VERA 작업 디렉터리를 재현한다. 그 패키지의 vera_session/inputs/doc/source_files.json과 model/source_files.json에 파일 URL, 고정 리비전과 해시가 있다. 원래의 vera_execution과 인접한 vera_session/inputs/model 구조를 유지한다. Hugging Face의 nielsr/docvqa_1200_examples와 HuggingFaceTB/SmolVLM-256M-Instruct를 사용한다.
2. FUNSD 공식 사이트에서 dataset.zip을 구한다. SHA-256은 c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f이다. Tesseract 5.5.0 영어 데이터와 이전 패키지의 Python 환경이 필요하다. CPU, BF16, greedy 디코딩 12토큰으로 실행했다.
3. 압축을 푼 복사본에서 아래 명령을 실행한다. 새로 계산한 행 단위 결과와 시간 기록이 그 복사본에 저장된다.

```bash
python vera_next/src/rebuild.py --base /path/to/vera_execution --funsd-zip /path/to/dataset.zip
```

저장된 예측까지 처음부터 다시 만들려면 명령 끝에 `--regenerate`를 추가한다. 이미 기록된 2,860개 답변을 회수해 채점하는 기본 실행은 시각 모델의 재생성을 건너뛴다. 코드 검증기의 4개 선택지 점수는 이전 실험에서 저장한 공개 모델 특징을 써서 재계산하므로 이전 작업 디렉터리가 필요하다. 새 학습은 검색기, 필드 연결기, 재판독·신뢰도 예측기와 기존 작은 코드 선택 헤드에 한정했다.

## 원표 해석

- `deployment_summary.csv`와 `paired_contrasts.csv`는 문서 단일 판독, 기존 조건부 재판독, 동일 예산 비교를 담는다. `risk_summary.csv` 중 cal/source_reps 행이 정식 승인 판정이다.
- `retrieval_cases.csv`에서 legacy의 hit1, hit3, hit5는 질문 단어로 행을 정렬한 기준이다. legacy의 ctx는 실제 기존 OCR 발췌문을 그대로 썼다. `evidence_read_joint.csv`는 정답을 새로 포함하거나 잃었을 때 두 판독기의 동작을 짝으로 보여준다.
- `field_summary.csv`와 `ocr_repair_summary.csv`에서 annotated, oracle_menu, label_roi7은 전사나 정답 위치를 이용한 진단이다. external을 쓰는 실제 입력과 구분한다.
- `planner_summary.csv`의 calls는 정답 참조 호출, executions는 선별 계산을 포함한 후보 함수 실행 수다. 과제마다 풀이는 한정된 후보 중 하나를 선택했다. `code_hidden.jsonl`과 `challenge_holdout.jsonl`에 문제별 숨은 검사 입력과 결과를 보존했다.
- `ocr_replication_summary.csv`는 학습에서 제외한 60개 추가 양식 중 적격 59개 양식, 118문항의 실제 OCR 확인 결과다. `retrieval_matched_summary.csv`는 새 검색에 문항별 기존 문자·단어 길이 상한을 적용한 근거 포함률이다. 
- 식별자가 다른 입력이 같은 페이지에 있을 수 있다. 문서 신뢰구간은 출처, 코드 신뢰구간은 함수군을 복원추출했다. 원표의 diff, lo, hi는 0에서 1 사이 단위의 차이로 저장했다. 백분율포인트로 표시하려면 100을 곱한다.

데이터 출처는 https://guillaumejaume.github.io/FUNSD/ 및 https://huggingface.co/datasets/nielsr/docvqa_1200_examples 이다. 모델은 https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct 에서 배포한다.
