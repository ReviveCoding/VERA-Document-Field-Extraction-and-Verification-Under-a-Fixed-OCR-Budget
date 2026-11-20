from pathlib import Path
import csv,json,gzip,collections,statistics
home=Path(__file__).resolve().parents[1];res=home/'results';out=home.parent/'outputs/vera_resumed'
def rows(n):
    with (res/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def read(n):return json.loads((res/n).read_text())
NAMES={'01':'기본 ROI','02':'고정 우측 ROI','03R':'기존 쌍 보정 재구현','04':'공식 GeoLayoutLM 관계 추출','05':'정답 좌표 진단','06':'자연 라벨 MLP','07':'목표 칸 교체','08':'목표 및 이웃 칸 교체','09':'판독 가능 쌍','10':'연속 관측 오류 보정','11':'국소 네 변 직접 회귀','12':'확장만 적용','13':'국소 확장 후 잔차 보정','14':'전역 후보 재선택','15':'전역 재선택 후 ABC','16':'순서 없는 MLP','17':'일반 LSTM','18':'PHT 상태 감독 LSTM','19':'PHT 관측 순서 치환','20':'PHT 관측 두 번 중복','21':'Tesseract PSM7 원문','22':'Tesseract PSM6 원문','23':'CNN-BiLSTM-CTC 원문','24':'공식 TrOCR 원문','25':'판독기 사전 선택','26':'새 판독 항상 승인','27':'Tesseract 신뢰도 75','28':'위치·판독 근거 사후 승인','29':'위치와 판독기 결합 후 승인','30':'개발에서 동결한 정책의 VRDU 이전'}
def main():
    ss={(r['arm'],r['split']):r for r in rows('arm_summary')};cc={(r['arm'],r['comparator'],r['split']):r for r in rows('paired_contrasts')};policy=read('policy_selection.json');provenance=read('source_audit.json');ctc=read('ctc_fit.json');chk=read('geo_chunk_check.json');cost=read('physical_counts.json');p=policy['transfer_policy']
    def n(k,s):r=ss[k,s];return f"{r['exact']}/{r['n']}"
    def effect(k,b,s):
        r=cc[k,b,s];return f"{float(r['delta_pp']):+.2f}%p (개선 {r['fix']}, 손실 {r['loss']}, 95% 구간 {float(r['ci_low_pp']):+.2f}~{float(r['ci_high_pp']):+.2f}%p)"
    def line(k):
        r=ss[k,'FUNSD522'];e=ss[k,'external']
        return f"| {k} | {NAMES[k]} | {ss[k,'gate']['exact']} | {ss[k,'select']['exact']} | {ss[k,'original']['exact']} | {ss[k,'additional']['exact']} | {r['exact']} ({float(r['em_pct']):.1f}%) | {float(r['delta_vs02_pp']):+.2f} | {float(r['anls']):.3f} | {e['exact']} ({float(e['em_pct']):.1f}%) |"
    def metrics(k,s):
        r=ss[k,s];return f"{n(k,s)} ({float(r['em_pct']):.2f}%)"
    def best(s):
        eligible=policy['selection_candidates'];m=max(int(ss[k,s]['exact']) for k in eligible);return ', '.join(k for k in eligible if int(ss[k,s]['exact'])==m)
    legacy=json.load(gzip.open(res/'historical_fullfit_records.json.gz','rt'));hcount=collections.Counter()
    for v in legacy:hcount[v['arm'],v['split']]+=v['exact']
    body=['# VERA 문서 추출 원안 실측 보고서','',
    f"개발 58문항에서 동결된 운영 정책은 {p}번 {NAMES[p]}이다. 이 정책은 FUNSD 시험에서 {metrics(p,'FUNSD522')}, VRDU 첫 페이지에서 {metrics('30','external')}를 기록했다. 같은 문항의 고정 우측 기준은 각각 {metrics('02','FUNSD522')}, {metrics('02','external')}였다. FUNSD 운영 후보 중 사후 최고 정답 수를 기록한 조건은 {best('FUNSD522')}번이다. 시험 결과를 본 뒤 이를 외부 정책으로 교체하지 않았다.",
    '',f"공식 GeoLayoutLM의 최종 관계 점수와 공통 Tesseract를 결합한 조건은 FUNSD {n('04','FUNSD522')}, VRDU {n('04','external')}이었다. 고정 우측 자르기에서 공식 TrOCR의 원문은 각각 {n('24','FUNSD522')}, {n('24','external')}이었다. 이 수는 질문별 전체 문자열 정확일치이며 관계 추출 F1과 측정 대상이 다르다.",
    '', '## 문항과 기준 모델','',
    '공통 기준은 페이지 Tesseract PSM3의 단어와 좌표, 질문을 받아 HistGradientBoostingRegressor로 값 후보 하나를 고르는 방식이다. 01은 후보에 기본 여백을 붙이고 02는 오른쪽을 추가 확장한다. 3배 확대 후 PSM7을 한 번 호출한다. 평균 단어 신뢰도가 75 이상이고 문자열이 비어 있지 않으면 새 판독을 채택한다. 그 밖에는 선택한 후보의 첫 판독을 쓴다.',
    '', 'FUNSD의 학습은 83페이지 397개 연결 필드다. 판독 선택기 학습 60개는 30페이지, 정책 선택 58개는 별도 29페이지다. 외부 GeoLayoutLM 결과를 채점하기 전 이 58개에서 앵커 선택과 운영 정책을 잠갔다. transfer_lock.json에 선택 문항 해시, 후보별 정답 수, 동률 처리 결과를 남겼다. 공식 시험의 최초 93개와 추가 429개는 질문 ID가 겹치지 않는다. 두 묶음은 45페이지를 공유하며 합계는 47페이지 522문항이다. 공식 시험지는 선행 연구 과정에서 여러 번 열렸다. 이번 연구자가 적합한 모형은 튜닝 및 시험 페이지와 분리했다. 공식 GeoLayoutLM은 원저자가 FUNSD로 미세조정한 가중치를 사용해 공식 학습 세트에 속하는 이번 개발 페이지를 과거에 보았을 가능성이 있다.',
    '',f"선행 01·02의 기록은 최초 13·15개, 추가 70·75개였다. 원래의 전체 학습 페이지 연결기를 별도로 실행했을 때 최초 {hcount['historical_01','original']}·{hcount['historical_02','original']}개, 추가 {hcount['historical_01','additional']}·{hcount['historical_02','additional']}개였다. 기본 ROI 최초 93문항의 정규화 답은 과거 기록과 전체 학습 재실행에서 93/93 일치했다. 개발 페이지 분리 후에는 답 문자열 60/93, 정답 여부 91/93이 일치했다. 같은 13개 정답이라는 총계도 문항별 동작의 동일성을 보장하지 않는다. 아래 표의 주 비교에는 새 개발 페이지를 제외하고 적합한 연결기를 일관되게 썼다.",
    '', '03의 이전 실측은 추가 73/429다. 그때의 질문별 예측과 체크포인트를 회수하지 못해 원래 실행과의 문항별 차이나 동일 가중치 재현을 주장할 수 없다. 표의 03R은 현재 학습 72쌍에 대한 목표·이웃 교체를 재실행해 기본·양쪽 확장·우측 확장 중 하나를 고르는 재구현이다. 432개의 행동별 감독 기록과 1,173회의 고유 학습 판독을 보존했다. 이 재구현은 평가 927문항 모두에서 기본 자르기를 택했다. 01과 같은 출력으로 수렴한 결과는 이전 73/429를 복원했다는 증거로 쓸 수 없다.',
    '', '## 30개 조건의 정답 수','',
    '| 조건 | 방법 | 개발 적합 60 | 개발 선택 58 | 최초 93 | 추가 429 | FUNSD 522 | 02 대비 %p | FUNSD ANLS | VRDU 287 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    body += [line(k) for k in NAMES if k!='30']
    body += [f"| 30 | 동결 정책 {p}의 외부 시험 | | | | | | | | {metrics('30','external')} |",'',
    '05는 정답 영역을 사전에 알려주는 위치 진단이다. 운영 정책 후보에서 제외했다. 06과 16은 동일한 자연 라벨, 순서 평균 특징, 초기 상태와 학습식을 공유한다. 21과 26은 동일한 원문을 반환하며 02와 27은 동일한 고정 기준을 반환한다. 두 이름으로 수행한 통제 비교는 독립 성과로 합산하지 않았다.',
    '', '## 어떤 구성요소가 정답을 바꾸었는가','',
    '| 대비 | FUNSD 522 정확일치 차이 | VRDU 287 정확일치 차이 |','|---|---|---|']
    for a,b in [('02','01'),('04','02'),('05','02'),('07','06'),('08','07'),('09','08'),('10','08'),('13','11'),('15','14'),('17','16'),('18','17'),('19','18'),('20','18'),('23','21'),('24','21'),('25','21'),('28','27'),('29','02')]:
        body.append(f"| {a} {NAMES[a]} 대 {b} | {effect(a,b,'FUNSD522')} | {effect(a,b,'external')} |")
    body+=['','같은 문서의 필드가 함께 뽑히도록 문서를 복원 추출한 4,000회 대응 백분위 구간이다. 표의 개선과 손실은 서로 다른 두 방법이 같은 질문의 정답 여부를 뒤집은 건수다. 주 신경망은 한 학습 시드 31을 사용했다. 이 구간은 학습 시드 불확실성과 다중비교를 포함하지 않는다.',
    '', '## 위치와 판독의 실패 원인','',
    '| 방법 | FUNSD 평균 필드 IoU | FUNSD 원문 정답 | FUNSD 최종 정답 | VRDU 평균 필드 IoU | VRDU 최종 정답 |','|---|---:|---:|---:|---:|---:|']
    for k in ['02','04','05','06','11','13','14','15','17','18','24','29']:
        a=ss[k,'FUNSD522'];b=ss[k,'external'];body.append(f"| {k} {NAMES[k]} | {float(a['field_iou']):.3f} | {a['raw_exact']} | {a['exact']} | {float(b['field_iou']):.3f} | {b['exact']} |")
    loc=[r for r in rows('localization_reading') if r['arm']=='02' and r['split']=='FUNSD522'];loc.sort(key=lambda x:x['field_iou_at_least_half'])
    factorial={(r['split'],r['loc'],r['reader'],r['acceptance']):r['em'] for r in rows('loc_reader_cells')}
    did={(r['split'],r['acceptance']):r for r in rows('loc_reader_effects')}
    body+=['','같은 문항과 저장된 한 번의 영역 판독으로 위치와 줄 분할 방식의 상호작용도 검산했다. 아래는 첫 답으로 되돌리지 않은 원문 정답 수다. 마지막 열은 정답 위치에서의 PSM6 효과에서 고정 위치에서의 PSM6 효과를 뺀 값이다.','','| 시험 | 고정 PSM7 | 고정 PSM6 | 정답 위치 PSM7 | 정답 위치 PSM6 | 차이의 차이, 95% 문서 구간 |','|---|---:|---:|---:|---:|---:|']
    for name,sp in [('FUNSD 522','FUNSD522'),('VRDU 287','external')]:
        z=did[sp,'raw'];vals=[factorial[sp,k,rd,'raw'] for k in ('02','05') for rd in ('psm7','psm6')]
        body.append(f"| {name} | "+" | ".join(vals)+f" | {float(z['difference_in_differences_pp']):+.2f}%p ({float(z['ci_low_pp']):+.2f}~{float(z['ci_high_pp']):+.2f}) |")
    body+=['',f"고정 우측 기준에서 선택 필드 IoU가 0.5 미만인 경우 정답은 {loc[0]['exact']}/{loc[0]['n']}, 0.5 이상에서는 {loc[1]['exact']}/{loc[1]['n']}이었다. 정답 좌표를 준 05에서도 원문 정답은 {ss['05','FUNSD522']['raw_exact']}/522다. 위치가 주어져도 남는 오류에는 손글씨, 다행 필드, 인접 문자나 주석과의 문자열 차이가 포함될 수 있다. 개별 원인을 사람이 확정한 빈도는 측정하지 않았다.",
    '',f"ABC의 국소 확장 후 잔차 보정과 직접 회귀의 평균 필드 IoU 차이는 {float(cc['13','11','FUNSD522']['delta_field_iou']):+.5f} (문서 구간 {float(cc['13','11','FUNSD522']['field_iou_low']):+.5f}~{float(cc['13','11','FUNSD522']['field_iou_high']):+.5f})였다. 같은 후보에서 좌표만 바꾸는 조건은 첫 위치 후보가 누락된 필드를 되찾을 수 없다. 14와 15는 공통 전역 후보를 택한 뒤의 좌표 효과를 분리한다.",
    '', '## 학습과 판독 설정','',
    '06~10은 동일 후보 특징으로 자연 감독, 목표 교체, 목표·이웃 교체, 판독 가능한 쌍, 연속 관측 오류 보정을 비교한다. 524개 실제 칸 교체 관측과 판독 대조 144건을 사용했다. 10은 같은 페이지의 대조를 제외한 민감도와 위양성률로 예측된 복사 확률을 보정한다. 복사 민감도와 위양성률이 비슷한 집단에서는 어느 후보가 정답 영역인지 구별하는 정보가 줄어든다.',
    '', '11의 네 변 직접 회귀는 Smooth L1 손실, 12의 바깥 확장은 비음수 변 길이와 0.82 분위수 손실을 사용한다. 13과 15는 학습된 확장을 고정하고 부호 있는 잔차로 네 변을 조정한다. 잔차 손실에는 정답 영역 누락과 다른 값 영역 침범 항이 들어간다. 이 구조에 독립적인 신개념이라는 결론을 부여하려면 학습 시드, 더 강한 비교군, 다른 코퍼스에서 재검증해야 한다.',
    '', '17과 18은 질문 위치에서 값 후보까지 8개 관측을 순서대로 받는다. 18의 네 보조 목표는 현재 정답 영역의 관측 비율, 누적 최대 비율, 다른 값의 혼입도, 학습용 실제 OCR 판독과 영역 순도로 구성한 판독 가능성이다. 상태 변화 게이트는 연속해서 같은 관측을 받으면 두 번째 갱신을 생략한다. 19와 20은 18의 가중치를 고정했다. 중복 결과의 일치는 이 게이트의 설계상 귀결이다.',
    '',f"23은 합성 출력으로 대체하지 않고 학습한 CNN-BiLSTM-CTC다. 실제 단어·필드 {ctc['real']:,}개와 렌더링 {ctc['synthetic']:,}개에서 에포크당 최대 2,200개를 추출해 {ctc['epochs']}에포크 학습했다. 24는 고정 TrOCR-small-printed, 공식 전처리 384픽셀, greedy 디코딩, 최대 새 토큰 64개를 썼다. 공식 체크포인트에 없는 DeiT 풀러의 두 파라미터는 디코더 입력에 쓰이지 않는다. 디코더는 인코더의 마지막 토큰 은닉 상태를 받는다. CPU BF16 추론이며 단어 신뢰도와 신경망 토큰 확률은 의미가 다르므로 원문 판독기 비교와 학습된 승인 비교를 별도로 제시한다.",
    '', 'CTC의 출력은 45개 시점과 인쇄 가능 ASCII 문자로 제한된다. 이 두 필요조건만 적용해도 FUNSD 72/522개와 VRDU 12/287개는 정확한 문자열을 만들 수 없었다. 필요조건을 만족한 FUNSD 450개 중 정답도 6개뿐이었다. 출력 길이 제한만으로 전체 격차를 설명할 수 없다.',
    '',f"04는 최초 변환 시 원본 SHA-256을 기록했고, 재개 시 변환된 전체 파일 해시를 다시 확인했다. 공식 FUNSD 관계 추출 가중치 663개를 구조와 대조해 적재하고 이미지와 Tesseract 단어 좌표를 공식 네트워크에 넣었다. 질문 문구와 OCR 블록을 연결하는 상위 1개 또는 3개 정책 중 {policy['geo_variant']}를 개발에서 선택했다. 040은 1개, 041은 3개다. 최대 512토큰의 겹치는 창을 썼다. CPU 메모리를 맞추기 위해 BF16 가중치, FP32 정규화·ROI 풀링과 관계 점수 분할 계산을 썼다. 최종 관계 디코더의 선택 열 {chk['n_compared']}개 로짓 검산에서 최대 절대차는 {chk['max_abs_logit_error']:.5g}였다. 원저자의 정답 텍스트 블록을 입력으로 제공하는 관계 분류 벤치마크와 이번 전체 필드 추출 과제는 평가 단위가 다르다.",
    '',f"25의 판독기 사전 선택은 판독 전 후보 문구·크기·위치·연결 점수로 결정한다. 28은 한 번 판독한 뒤 새 답과 첫 답 중 무엇을 채택할지 고른다. 29는 02 위치의 네 판독기와 15 위치의 PSM7·PSM6·CTC 조합, 총 7개의 행동 중 하나를 택하고 한 번 판독한다. 게이트 학습에서 새 답과 첫 답의 정답 여부가 다른 행동 관측은 {policy['gate_discordant_training_rows']}건이었다. 운영 시 다른 판독기 출력을 미리 보지 않는다.",
    '', '같은 우측 영역에서 네 판독기 중 하나라도 정답인 문항은 FUNSD 99/522, VRDU 35/287이었다. 실제 사전 선택기 25는 74개와 25개를 맞혔다. 위치 두 개와 첫 답 복귀까지 허용한 일곱 행동의 사후 상한은 109개와 58개, 실제 29는 81개와 25개였다. 사후 상한은 여러 실측 출력을 정답과 대조해야 알 수 있으므로 운영 정책의 성과와 분리한다. 판독기 간 보완성은 관찰됐지만 이번 선택기는 그 이득을 회수하지 못했다.',
    '', '## 실제 호출 수와 시간 예산','',
    '문항별로 공유 전체 페이지 OCR 한 번과 영역 판독 한 번을 허용했다. 같은 페이지·픽셀 좌표·판독기가 반복되면 실제 호출은 한 번만 실행해 여러 비교에서 재사용했다. 아래 집계는 좌표 진단, 선택기 학습 및 역사적 기준 재현에 쓰인 캐시를 포함한다. 학습 중 합성·교체 영상 판독은 별도 집계다.',
    '', '| 판독기 | 고유 영역 | 실제 실행 또는 배치 | 기록된 판독 시간의 합(초) |','|---|---:|---:|---:|']
    for o in rows('actual_reader_costs'):body.append(f"| {o['reader']} | {o['unique_roi_evaluations']} | {o['inference_batches']} | {float(o['sum_attributed_wall_seconds']):.1f} |")
    body+=['',f"영역 Tesseract를 실제 호출한 횟수는 {cost['physical_tesseract_evaluation_calls']:,}회다. 페이지·좌표·판독 방식이 고유한 호출은 {cost['unique_tesseract_regions']:,}회였고 복구 중 겹쳐 실행된 호출은 {cost['repeated_eval_calls']:,}회다. 호출별 시간이 남은 것은 {cost['individual_attempts_with_times']:,}회이며 초기에 개별 소요시간을 복구할 수 없는 중복 호출은 {cost['prefix_duplicate_times_unavailable']:,}회다. 모든 평가 문항에는 실제 보존된 판독의 시간과 픽셀 좌표가 있다.",'', '공식 모델들은 같은 한 번의 기회를 받아도 연산량이 다르다. Tesseract는 개별 호출 경과시간을 기록했고 신경 판독기는 배치 경과시간을 항목 수로 나눴다. 외부 PDF의 첫 페이지와 FUNSD의 첫 전체 페이지 OCR, GeoLayoutLM 페이지별 관계 추론 시간을 각각 기록했다. 동시에 돌린 작업의 경과시간 합은 단일 작업의 CPU 시간이나 대화 총 소요시간과 다르다.',
    '', '추가 시간 비교에서는 공통 첫 판독 뒤 문서당 문항 수에 비례한 처리시간을 허용했다. 실제 측정한 판독·관계 추론 시간에 동결된 후보 특징 생성, 위치 선택, 필요한 판독기 선택·승인 시간을 더해 고정 순서로 차감했다. 기한을 넘는 문항은 공통 첫 답을 채택했다. 이 재계산은 새 서버에서 시간을 제한해 재실행한 지연시간 시험이 아니다. 공통 첫 답을 얻는 페이지 OCR·기본 연결 시간은 별도로 제공한다. 배치 대기 시간과 학습 시간은 이 기한에서 제외했다. 비용을 판독과 공식 관계 추론으로 한정한 별도 계산도 time_budget_replay.csv에 수록했다.',
    '', '| FUNSD 522 조건 | 문항당 0.25초 | 0.50초 | 1.00초 | 기한 없이 한 번 |','|---|---:|---:|---:|---:|']
    t={(r['arm'],r['split'],float(r['seconds_per_field'])):r for r in rows('time_budget_with_processing')}
    for k in ['02','04','18','23','24','29']:body.append(f"| {k} {NAMES[k]} | {t[k,'FUNSD522',.25]['exact']} | {t[k,'FUNSD522',.50]['exact']} | {t[k,'FUNSD522',1.]['exact']} | {ss[k,'FUNSD522']['exact']} |")
    body+=['','## 외부 검증과 선행 기록','',
    'VRDU의 공식 지정 분할에서 고정 해시 순위로 FARA 36개와 Ad-buy 24개 PDF를 선택했다. 원본 PDF 60개의 Git blob 해시, 크기와 SHA-256을 검산했다. 첫 페이지를 회색조로 래스터화하고 동일한 Tesseract PSM3으로 읽었다. 첫 페이지의 유일한 정답 문자열이 있는 평면 필드 287개를 포함했다. 같은 문자열의 허용 좌표가 여러 개면 위치 평가는 최대 IoU를 사용했다. 반복 필드, 뒷페이지, 복수의 서로 다른 값은 이 수치의 모집단에 포함되지 않는다.',
    '',f"동결 운영 정책 {p}의 VRDU 개선·손실은 고정 우측 기준에 비해 {ss['30','external']['net_fixes']}·{ss['30','external']['losses']}건, 순차이는 {float(ss['30','external']['delta_vs02_pp']):+.2f}%p (문서 구간 {float(ss['30','external']['ci_lo_vs02_pp']):+.2f}~{float(ss['30','external']['ci_hi_vs02_pp']):+.2f}%p)였다. 세부 파일은 코퍼스·양식·필드별 분모와 대응 구간을 제시한다.",
    '', '선행 보완 실험의 별도 994개 문항 기록과 가중치는 ZIP과 독립 audit.py로 검산했다. FUNSD 522개 전체는 원본 페이지·질문 ID로 연결했고 대소문자와 공백을 정규화한 정답도 모두 일치했다. same_522_cross_study.csv.gz에 각 문항의 두 실행 결과를 나란히 실었다. OCR뿐 아니라 학습 감독과 후보 구성이 달라 방법 간 격차를 OCR 단독 효과로 해석할 수 없다. 해당 배포 OCR에서는 자연 감독 125/522, 외부 10/135, 일반 LSTM 54/522, PHT 51/522, 순서 치환 53/522, 관측 중복 52/522였다. 제공 후보에서 ABC의 직접 회귀 대비 IoU 차이는 +0.00574, 원 스캔 자동 후보에서는 +0.00059였다. 선행 정수 리스트 검증 416/416은 문서 실험의 분모와 독립이다. 선행 135개는 배포 OCR, 현재 287개는 고정 PDF 첫 페이지 원본 판독이라 정확도나 효과를 직접 차감할 수 없다.',
    '', '## 결과에 따른 설계 판단','',
    f"일반 LSTM에 PHT 상태 감독을 붙인 순차는 FUNSD {effect('18','17','FUNSD522')}, VRDU {effect('18','17','external')}였다. 두 구간이 모두 0을 포함한다. 전역 후보를 고른 뒤 ABC를 더한 15는 14보다 FUNSD에서 15개, VRDU에서 7개 적게 맞혔다. 국소 확장 후 잔차가 직접 회귀보다 FUNSD에서 더 맞힌 5개는 외부에서 재현되지 않았다. 이 자료만으로 PHT와 전역 ABC를 운영 기본값으로 채택할 근거는 약하다.",
    '', '위치와 판독기를 함께 개선하려면 위치 오차를 먼저 따로 측정해야 한다. VRDU의 고정 영역에서는 원문 PSM6와 PSM7이 28개와 29개였지만, 정답 영역을 주면 134개와 100개였다. 따라서 운영 시 관찰 가능한 위치 신뢰도로 다행 판독의 이득을 예측하는 가설은 검증 가치가 있다. 위 25·29는 이 문제에 대한 실제 1회 판독 비교이며, 정답 상자를 사용한 차이 자체는 배포 성능으로 쓸 수 없다.',
    '', '## 재검산과 원자료','',
    '재현 묶음의 vera_all30/results/field_records.jsonl.gz는 문항별 정답, 허용 근거 상자, 후보 상자, 실제 자른 상자, 첫 답, 새 원문·신뢰도, 최종 답, 수정·손실·시간을 담는다. paired_contrasts.csv에는 문서 단위 대응 구간, physical_reads.csv.gz와 neural_batches.csv.gz에는 실제 판독·배치 기록이 있다. audit_original.py는 표준 라이브러리로 정확일치, ANLS, 문항 일치와 비교표를 독립 검산한다. 표의 성능 수치는 보존된 판독 문자열을 문항별로 채점한 결과다.',
    '', '공식 자료와 버전','',
    f"- FUNSD 원본 데이터. [공식 자료](https://guillaumejaume.github.io/FUNSD/)",
    f"- GeoLayoutLM 공식 관계 추출 코드. [고정 버전](https://github.com/AlibabaResearch/AdvancedLiterateMachinery/tree/{provenance['geolayoutlm_code_revision']}/DocumentUnderstanding/GeoLayoutLM)",
    f"- GeoLayoutLM 관계 체크포인트 원본 SHA-256. {provenance['geolayoutlm_weights']['original']}",
    f"- TrOCR-small-printed 공식 가중치. [고정 버전](https://huggingface.co/microsoft/trocr-small-printed/tree/{provenance['trocr_revision']})",
    f"- VRDU 공식 자료. [고정 버전](https://github.com/google-research-datasets/vrdu/tree/{provenance['vrdu_revision']})",'']
    import shutil
    geo=cc['04','02','external']
    groups={g['group']:g for g in rows('external_subgroups') if g['arm']=='04' and g['split']=='external' and g['group_type']=='corpus'}
    fara=groups['registration-form'];ad=groups['ad-buy-form']
    body[2:2]=[
        f"VRDU 287문항을 같은 Tesseract로 읽었을 때 고정 우측 방식은 {ss['02','external']['exact']}개, 공식 GeoLayoutLM으로 위치를 정한 방식은 {ss['04','external']['exact']}개를 맞혔다. 정확일치 차이는 +{float(geo['delta_pp']):.2f}%p였고 문서 단위 95% 구간은 +{float(geo['ci_low_pp']):.2f}~+{float(geo['ci_high_pp']):.2f}%p였다. 순증 52개 중 등록 양식에서 {int(fara['fix'])-int(fara['loss'])}개, 광고 구매 양식에서 {int(ad['fix'])-int(ad['loss'])}개가 늘었다. FUNSD 522문항에서는 {effect('04','02','FUNSD522')}였다.",'']
    if (res/'joint_full_grid_done.json').exists():
        done=read('joint_full_grid_done.json')
        comp={q['split']:q for q in rows('joint_full_grid_comparison') if q['baseline']=='primary29'}
        section=['## 위치 두 곳과 판독기 네 가지의 전체 교차 비교','',
                 f"조건 29에서 빠졌던 전역 ABC 위치와 공식 TrOCR 조합을 추가했다. 기존 판독을 재사용하고 새로 필요했던 서로 다른 영역 {done['unique_additional_inferences']}개를 공식 모델로 {done['additional_batches']}개 배치에서 판독했다. 추가 배치의 실제 경과시간 합은 {done['additional_batch_seconds']:.1f}초였다. 여덟 행동을 사용하는 선택기와 승인기는 같은 개발 60문항에 적합하고 같은 58문항에서 선택했다. 운영 시에는 선택한 한 영역만 읽는다.",'',
                 '| 시험 | 기존 7개 행동 정답 | 전체 8개 행동 정답 | 개선 / 손실 | 차이와 문서 단위 95% 구간 (%p) | 새 조합 선택 횟수 | 8개 행동의 사후 상한 |',
                 '|---|---:|---:|---:|---:|---:|---:|']
        for name,sp in [('FUNSD 522','FUNSD522'),('VRDU 287','external')]:
            g=comp[sp]
            section.append(f"| {name} | {g['baseline_exact']} | {g['exact']} | {g['fix']} / {g['loss']} | {float(g['delta_pp']):+.2f} ({float(g['low_pp']):+.2f}~{float(g['high_pp']):+.2f}) | {g['chosen_added_action']} | {g['oracle_any']} |")
        section+=['','후보를 추가하자 사후 상한은 FUNSD에서 109개에서 111개로, VRDU에서 58개에서 59개로 높아졌다. 실제로 한 번만 읽는 선택기의 정답은 FUNSD에서 2개 줄었고 VRDU에서 같았다. 선택기를 다시 적합했으므로 두 문항의 손실 전체를 새 판독기 자체에 돌릴 수 없다. full_grid_candidate_fields.csv.gz에는 문항별 여덟 후보의 실제 판독, joint_full_grid_records.jsonl.gz에는 운영 조건에서 고른 한 후보와 최종 답이 있다.','']
        cut=body.index('## 실제 호출 수와 시간 예산')
        body[cut:cut]=section
    cut=body.index('## 외부 검증과 선행 기록')
    realtime=[]
    for budget in (.5,1.,2.):
        realtime.append(f"{budget:g}초에서 고정 우측 {t['02','external',budget]['exact']}개와 GeoLayoutLM {t['04','external',budget]['exact']}개")
    body[cut:cut]=['VRDU에서는 문항당 추가 시간을 같은 값으로 제한해 계산했을 때 '+', '.join(realtime)+'였다. 호출 기회가 한 번이어도 페이지 관계 추론 시간을 감당할 수 있는지에 따라 방법 간 순위가 바뀌었다.','']
    shutil.copyfile(res/'arm_summary.csv',out/'VERA_Original_Arm_Comparison.csv')
    (out/'VERA_Original_Experiments_KO.md').write_text('\n'.join(body),encoding='utf8')
if __name__=='__main__':main()
