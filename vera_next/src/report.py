"""Generate the Korean research report from scored CSVs; preserve denominators and exact paired changes."""
from pathlib import Path
import html,json,os,subprocess
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parents[1];R=HERE/'results';DEST=HERE.parent/'outputs/vera_next_67eba857';DEST.mkdir(parents=True,exist_ok=True)
def read(n):return pd.read_csv(R/(n+'.csv'))
def sub(d,**conds):
    for k,v in conds.items():d=d[d[k]==v]
    return d
def one(d,**kw):
    a=sub(d,**kw);assert len(a)==1,(kw,len(a));return a.iloc[0]
def fmt(v):return f'{v:.3f}'
def pp(v):return f'{100*v:+.2f}'
def ci(r):return f"{pp(r['lo'])} ~ {pp(r['hi'])}"
def frac(x,n):return f'{int(x)}/{int(n)}'
def signed(a,b):return f'{int(a)} / {int(b)}'
def tbl(head,rows):
    def esc(x):return str(x).replace('|','／').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(esc,head))+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(map(esc,x))+' |' for x in rows])
spnames={'dev':'개발','cal':'새 고해상도 보정','test':'기존 평가','external':'외부 양식'}
sn={'raw':'원답','strip':'마침표 1개 제거','acronym':'약어 보존','evidence':'원문 부호 확인'}
router={'random':'무작위','longest':'긴 답 우선','unsupported':'근거 없는 답 우선','geometry':'필드 위치·형식','ridge':'순이득 회귀','repair_minus_harm':'수리·손실 확률 차'}
am={'legacy':'기존 OCR','ranked':'새 검색 OCR','copy':'새 검색과 원문 복사'};hm={'plain':'근거 확인','field':'필드 점수','veto':'필드 조건 추가'}
def main():
    P=read('paired_contrasts');A=read('answer_summary');D=read('deployment_summary');F=read('format_summary');E=read('retrieval_summary');L=read('location_summary');J=read('evidence_read_joint');G=read('routing_summary');K=read('risk_summary');FS=read('field_summary');O=read('ocr_repair_summary');C=read('planner_summary');I=read('code_summary');COST=read('decoder_costs')
    rep=read('ocr_replication_summary');rx=one(rep,method='x2');rb=one(rep,method='x1');rg=one(rep,method='roi_guard');riskextra=read('risk_agreement_summary');near=read('source_sensitivity');thresholds=read('risk_sensitivity');ss=json.loads((R/'dev_decisions.json').read_text()); qroute,qarm,qhow=ss['primary_half'].split('/');form=ss['format'];maths=read('risk_sample_size')
    decision=f'{router[qroute]}로 문항을 고른 뒤 {am[qarm]}와 {hm[qhow]}을 적용'
    a=lambda sp,m:one(A,split=sp,method=m);d=lambda sp,m:one(D,split=sp,method=m);r=lambda sp,m:one(E,split=sp,arm=m)
    l=lambda sp,m:one(L,split=sp,arm=m);p=lambda sp,b,t:one(P,split=sp,base=b,target=t)
    def row_model(name,m):return [name]+[frac(a(sp,m)['correct'],a(sp,m)['n']) for sp in ['dev','cal','test','external']]
    new=d('cal','chosen_half');old=d('cal','incumbent_half');newExt=d('external','chosen_half');oldExt=d('external','incumbent_half')
    cpair=p('cal','incumbent_half','chosen_half');exPair=p('external','incumbent_half','chosen_half');oldgate=p('cal','visual','incumbent');exgate=p('external','visual','incumbent')
    rk=sub(K,split='cal',cohort='source_reps');passed=int(rk['passes'].sum());frac_fmt=one(F,split='cal',method='incumbent',format='strip')['correct']
    payloads=[]
    def section(name,*paragraphs):payloads.append('## '+name+'\n\n'+'\n\n'.join(paragraphs))
    overview='채택 근거가 가장 명확한 구성은 문서의 답 구간을 OCR 좌표에 연결하는 방식과 코드 후보 사이의 차이를 드러내는 검사다.'
    section('결과와 설계 결정',overview,
        f"문서 재판독에서는 개발 집합에서 고른 정책을 그대로 적용했다. 232문항에 각각 116회의 추가 판독을 배정했을 때 기존 정책이 {int(old['correct'])}개, 새 정책이 {int(new['correct'])}개를 맞혔다. 새 정책은 {int(cpair['repair'])}건을 고치고 {int(cpair['harm'])}건을 잃었다. 순변화는 {pp(cpair['diff'])}pp이고 출처별 95% 구간은 {ci(cpair)}pp다. 외부 양식에서는 {int(oldExt['correct'])}/93에서 {int(newExt['correct'])}/93으로 줄었다. 기존 조건부 정책을 기본값으로 유지한다.",
        tbl(['설계 대상','측정 결과','결정'],[
          ['근거 검색',f"보정 집합에서 정답 포함 문맥 {round(r('cal','legacy')['ctx']*232)}개에서 {round(r('cal','fusion')['ctx']*232)}개. 같은 판독기의 정답 {int(a('cal','legacy')['correct'])}개에서 {int(a('cal','ranked')['correct'])}개.",'근거 제시에는 활용한다. 답변 교체는 제한한다.'],
          ['근거의 위치',f"보정 평균 IoU {fmt(l('cal','query_line')['iou'])}에서 {fmt(l('cal','guarded_span')['iou'])}. 외부 주석에서는 {fmt(l('external','query_line')['iou'])}에서 {fmt(l('external','guarded_span')['iou'])}.",'시각 답과 일치한 OCR 구간을 우선한다.'],
          ['양식 OCR','학습된 필드 연결기 정답은 실제 OCR 9/93, 수작업 전사 53/93. 2배 확대 OCR에서 15/93.',f"다른 {int(rx['pages'])}개 양식에서 조건부 영역 재판독은 {int(rb['correct'])}개에서 {int(rg['correct'])}개로 개선. 이 방식을 우선한다."],
          ['코드 검사','기존 128문제에서 고정 4번째 검사는 126개, 차이를 찾는 조기 종료 검사는 128개 정답. 후보 실행은 708회와 716회.','정답 조회와 후보 실행을 별도 예산으로 관리한다.'],
          ['자동 승인',f'두 후보 중 {passed}개가 독립 출처당 오류율 상한 10% 기준을 통과했다.','보정 결과가 허용한 범위에서만 자동 승인한다.']]),
        '측정 대상은 공개 SmolVLM-256M과 보조 모듈이다. 이 대화의 GPT 가중치에 대한 변경이나 성능 측정은 수행 범위 밖이다. pp는 백분율포인트다.')
    section('비교 집합과 실행 조건',
        tbl(['표본','문항 / 출처','용도와 경계'],[
            ['DocVQA 학습','532 / 118','문서 검색과 위치 회귀 학습. 정답과 일치하는 행이 있는 462문항의 15,618개 행을 사용.'],
            ['DocVQA 개발','190 / 59','검색, 정규화, 재판독 정책과 승인 임계값 선택. 모델 기반 개발 예측은 출처별 5분할로 산출.'],
            ['DocVQA 고해상도 보정','232 / 59','개발과 중복 없는 출처. 이 문서들의 저해상도 위험은 선행 실험에서 본 적이 있다.'],
            ['DocVQA 기존 평가','200 / 62','이미 확인한 결과의 재현과 변경 민감도. 독립 확인은 보정·외부 집합에 더 큰 비중을 둔다.'],
            ['FUNSD 공식 테스트','93 / 47','50개 양식에서 값 하나와 연결된 항목을 양식당 최대 2개 무작위 해시 순서로 선택. 세 양식은 적격 항목이 없었다.'],
            ['FUNSD 추가 보류 양식',f"{int(rx['n'])} / {int(rx['pages'])}",'2배 확대와 신뢰도 기반 영역 재판독을 새로운 양식 출처에서 재평가. 이 표본을 제외하고 필드 연결기를 다시 학습.'],
            ['정수 리스트 함수 선택','416 / 28개 함수군','기존 128문제, 새 192문제, 추가 96문제. 각 문제에 공개 검사와 입력값이 겹치지 않는 64개 비공개 검사.']]),
        '문서 715문항에 조건별 4개 답변, 총 2,860개를 비교했다. 이번에 2,080개를 새로 생성했다. 기존·개발 집합의 시각 단독 및 기존 OCR 답변 780개는 저장된 원출력을 사용했다. 시각 입력은 전역 1장과 상세 타일 4장, 총 320개 영상 토큰이다. BF16 CPU에서 최대 12토큰을 탐욕적으로 생성했다.',
        '초안은 가장 좋은 조합의 총 정답을 비교하는 데 초점을 뒀다. 보완안에는 고친 답과 잃은 답, 동일 호출 예산, 출처별 위험 보정, 정답이 있는 검색 문맥에서도 틀리는 사례, 실행 비용을 추가했다. 추가 OCR 실험과 코드 선별 비용 실험은 첫 결과를 본 뒤 설계한 탐색적 보완이다. 초안과 변경 기록을 원표에 함께 보존했다.',
        'FUNSD 질문의 필드 이름은 주석으로 주어졌다. 실제 판독과 위치 예측은 래스터 이미지와 Tesseract OCR을 입력으로 받았다. 정답 연결·전사·상자는 채점 또는 별도 상한 진단에만 썼다. 50개 외부 이미지와 원 코퍼스 421개 이미지 사이에 디코딩 화소가 완전히 일치한 것은 0개였다. 서로 다른 코퍼스에 같은 문서 양식이나 수집 계통이 남아 있을 가능성은 있다.')
    section('정답을 찾는 검색과 실제 답변',
        tbl(['판독 및 답 선택','개발 190','보정 232','기존 200','외부 93'],[
            row_model('상세 영상 단독','visual'),row_model('단일 판독 + 기존 OCR','legacy'),row_model('단일 판독 + 새 검색 OCR','ranked'),row_model('같은 문맥 + 정확 복사 지시','copy'),row_model('기존 조건부 재판독','incumbent'),row_model('새 검색 + 근거 확인','ranked_plain'),row_model('새 검색 + 필드 점수','ranked_field'),row_model('복사 지시 + 필드 점수','copy_field')]),
        f"정답 문자열은 대소문자와 연속 공백을 정규화해 비교했다. 개발에서 선택한 공통 출력 처리 방식은 ‘{sn[form]}’다. 모든 VLM 조건이 같은 시각 해상도와 디코딩 예산을 썼다. 단일 판독은 모델 호출 1회, 조건부 정책은 첫 답에 따라 1회 또는 2회를 쓴다.",
        tbl(['비교 집합','기존 문맥 포함','새 문맥 포함','기존/새 1순위 행 적중','검색 교체 시 고친 답 / 잃은 답'],[
            [spnames[sp],frac(round(r(sp,'legacy')['ctx']*r(sp,'legacy')['n']),r(sp,'legacy')['n']),frac(round(r(sp,'fusion')['ctx']*r(sp,'fusion')['n']),r(sp,'fusion')['n']),f"{r(sp,'legacy')['hit1']:.1%} / {r(sp,'fusion')['hit1']:.1%}",signed(p(sp,'legacy','ranked')['repair'],p(sp,'legacy','ranked')['harm'])] for sp in ['dev','cal','test','external']]),
        '검색기는 질문 단어, 인접 필드의 좌표, 값의 형식, 문서 내 위치를 사용했다. 상위 문맥은 OCR 항목 90개와 750자의 상한 안에서 선택했다. 개발 정답 포함 수는 어휘 145개, 기하 153개, 학습 157개, 기하·학습 결합 159개였다. 행에 정답 문자열이 들어가면 양성으로 삼고, 같은 질문의 양성과 음성에 각각 절반의 가중치를 주어 로지스틱 손실을 학습했다. 질문 안에서 범위를 맞춘 뒤 기하 점수 0.4와 학습 점수 0.6을 합쳤다.',
        (lambda g:f"보정 집합에서 새로 정답을 포함한 문맥은 {int(g['n'])}건이었다. 이 문항의 실제 정답은 기존 판독 {int(g['legacy_correct'])}개, 새 판독 {int(g['reranked_correct'])}개였다. 정답이 들어간 문맥을 주어도 모델이 해당 필드를 선택하고 끝까지 옮겨야 한다.")(one(J,split='cal',old_contains=0,new_contains=1)))
    change=p('cal','legacy','ranked');sg=p('cal','legacy','incumbent')
    payloads[-1]+='\n\n'+f"보정에서 새 검색은 정답 문맥을 16개 늘렸지만 같은 모델의 단일 판독 정답은 1개 더 맞혔다. 이 차이의 95% 구간은 {ci(change)}pp였다. 기존 조건부 정책은 기존 OCR 단일 판독보다 {int(sg['new_correct']-sg['base_correct'])}개, 새 검색 단일 판독보다 {int(a('cal','incumbent')['correct']-a('cal','ranked')['correct'])}개 더 맞혔다. 근거 검색 개선을 그대로 최종 판독 개선으로 환산할 수 없는 이유다."
    matched=read('retrieval_matched_summary');mx=one(matched,split='cal',arm='fusion');mo=one(matched,split='cal',arm='legacy');mf=one(matched,split='cal',arm='fusion_full')
    payloads[-1]+='\n\n'+f"실제 문맥 길이도 달랐다. 기존 평균은 {mo['mean_chars']:.0f}자, 새 검색은 {mf['mean_chars']:.0f}자였다. 각 문항의 문자·단어 상한을 기존 문맥의 실제 길이로 제한하면 새 검색의 정답 포함 수는 {int(mx['hits'])}/232로 줄었다. 길이를 맞춘 향상은 {pp(mx['diff'])}pp, 95% 구간 {ci(mx)}pp다. 원래의 16건 순증에는 더 많은 문맥을 제공한 효과가 섞여 있다."
    section('근거 위치와 출력 부호',
        '위치 기준은 DocVQA에서 OCR 정답 문자열이 있는 보정 214문항, FUNSD에서 주석이 있는 93문항이다. DocVQA는 가능한 모든 정답 OCR 구간 중 IoU가 가장 높은 곳으로 채점했다. 첫 출현만 쓰는 민감도도 별도로 계산했다. FUNSD에서는 질문과 연결된 실제 주석 상자를 썼다.',
        tbl(['위치 방법','보정 IoU','보정 첫 위치','외부 IoU','외부 영역 재현율','외부 영역 정밀도'],[
            [lab,fmt(l('cal',m)['iou']),fmt(l('cal',m)['first_iou']),fmt(l('external',m)['iou']),fmt(l('external',m)['recall']),fmt(l('external',m)['precision'])] for lab,m in [('질문 단어와 겹치는 행','query_line'),('행 재순위화','ranked_line'),('선택한 행 안을 회귀로 축소','within_line_residual'),('답 문자열의 최상위 출현','any_answer_span'),('근거 조건을 만족한 답 구간','guarded_span'),('구간 + 조건부 잔차','guarded_residual'),('재판독 답의 근거 구간','gated_answer_span')]]),
        f"행 축소 회귀의 보정 IoU는 {fmt(l('cal','within_line_residual')['iou'])}였고 행을 그대로 둔 경우는 {fmt(l('cal','ranked_line')['iou'])}였다. 섣불리 상자를 줄이면 정답을 덮는 영역을 잃는다. 답이 한 번만 등장하거나 유력한 상위 3개 행 안에 등장하면 그 단어 구간을 사용하고, 그 밖에는 행 전체를 유지하는 구성을 검증했다.",
        tbl(['기존 조건부 정책의 출력 처리','개발 정답','보정 정답','기존 정답','외부 정답'],[[sn[m]]+[int(one(F,split=sp,method='incumbent',format=m)['correct']) for sp in ['dev','cal','test','external']] for m in ['raw','strip','acronym','evidence']]),
        (lambda v:'약어·숫자·생략점·전사 충돌을 포함한 수작업 대조 25건에서는 '+', '.join(sn[m]+' '+str(int(v[m]))+'건' for m in ['raw','strip','acronym','evidence'])+'이 정답이었다. 이 세트는 약어가 과대표집되어 실제 문서 빈도 추정에는 사용할 수 없다.')(read('punctuation_challenge').groupby('method').correct.sum()))
    section('외부 양식의 OCR과 필드 연결',
        '공식 학습 149개 양식 중 142개에서 사용 가능한 680개 연결 필드를 얻었다. 질문 필드의 오른쪽·아래에 있는 값, 정렬, 글자 수와 형식으로 최대 48개 후보를 만들었다. 학습 목표는 실제 값 상자와의 IoU에 0.65, 정답 문자열 일치에 0.35를 곱해 더한 값이었다. 공식 학습 안의 30개 양식을 별도 점검에 쓴 뒤 고정된 모형을 공식 학습 전체에 맞췄다.',
        tbl(['동일 93문항의 입력·방법','정답','ANLS','IoU','OCR 획득·영역 판독 초'],[
            ['수작업 전사 + 기하 선택',37,fmt(one(FS,split='annotated',method='geometry')['anls']),fmt(one(FS,split='annotated',method='geometry')['iou']),'진단'],['수작업 전사 + 학습 선택',53,fmt(one(FS,split='annotated',method='learned')['anls']),fmt(one(FS,split='annotated',method='learned')['iou']),'진단']]+[
            [lab,int(one(O,method=m)['correct']),fmt(one(O,method=m)['anls']),fmt(one(O,method=m)['iou']) if m!='label_roi7' else '정답 위치 제공',f"{one(O,method=m)['ocr_seconds']:.1f}"] for lab,m in [('실제 OCR 1배, 자동 분할','x1_psm3'),('2배 확대, 자동 분할','x2_psm3'),('2배 확대, 희소 텍스트','x2_psm11'),('6개 OCR 결과의 합의','multi_agree'),('예측 영역 재판독 + 신뢰도','pred_roi7_guard'),('정답 영역 재판독 진단','label_roi7')]]),
        f"기본 OCR에서 후보 중 정답을 항상 고를 수 있다고 가정해도 {int(one(FS,split='external',method='oracle_menu')['correct'])}/93이었다. 수작업 전사 후보로 바꾸면 {int(one(FS,split='annotated',method='oracle_menu')['correct'])}/93이다. 전사 정확도와 답 후보 생성이 모두 병목이다. 이 비교는 전사 품질과 단어 경계·좌표의 차이를 함께 포함한다.",
        '2배 확대와 자동 페이지 분할은 원래 OCR보다 8건을 고치고 2건을 잃었다. 순증 6건의 출처별 95% 구간은 0.00 ~ +13.98pp다. 여섯 번의 전체 페이지 OCR 합의는 12개 정답에 194.0초가 들었다. 예측 영역 재판독에 신뢰도 75 기준을 적용하면 13개 정답에 33.0초였다. 횟수와 초는 이 CPU에서 기록한 OCR 단계 값이다.',
        'DocVQA 보정 87페이지에도 OCR을 새로 실행했다. 배포본 전사에서 실제 Tesseract 전사로 바꾸면 페이지 전체의 정답 포함은 214/232에서 182/232로, 기존 검색 문맥의 정답 포함은 169/232에서 140/232로 감소했다. 외부 양식에서는 OCR 입력을 바꿀 때 같은 필드 연결기로 다시 채점했다. SmolVLM의 외부 판독 네 조건은 모두 동일한 원본 스캔을 사용했고, 텍스트를 주는 조건에는 기본 Tesseract 전사를 사용했다.' )
    payloads[-1]+='\n\n'+f"확대 효과를 다른 문서에서 다시 확인했다. 공식 학습 중 60개 양식을 미리 떼고 나머지 89개 양식만으로 필드 연결기를 다시 학습했다. 적격 {int(rx['pages'])}개 양식 {int(rx['n'])}문항에서 기본 OCR은 {int(rb['correct'])}개, 2배 확대는 {int(rx['correct'])}개, 조건부 영역 재판독은 {int(rg['correct'])}개를 맞혔다. 확대가 고친 답은 {int(rx['repair'])}개, 잃은 답은 {int(rx['harm'])}개로, 차이는 {pp(rx['diff'])}pp, 95% 구간은 {ci(rx)}pp였다. OCR 시간은 {rb['ocr_seconds']:.1f}초와 {rx['ocr_seconds']:.1f}초였다. 조건부 영역 재판독은 {int(rg['repair'])}개를 고치고 {int(rg['harm'])}개를 잃었다. 정확도 차이는 {pp(rg['diff'])}pp, 95% 구간은 {ci(rg)}pp였다. 이 자료는 같은 FUNSD 분포의 다른 출처다."
    section('재판독 예산과 자동 승인',
        f"개발에서 정한 50% 예산 정책은 ‘{decision}’이다. 후보 36개를 개발 자료에서 비교했다. 새 정책의 교체 점수는 문맥 내 일치 0.46, 행 순위의 역수 0.31, 한 번만 등장 0.12, 질문과 값의 형식 일치 0.11을 더한다. 새 답에 근거가 있고 점수가 0.15 넘게 높아야 교체했다. 아래 여섯 방식에는 기존 답 교체 규칙을 공통 적용해 배정 차이만 측정했다. 각 칸은 정확일치 문항 수다.",
        tbl(['배정 방식','보정 58회','보정 116회','보정 174회','외부 23회','외부 46회','외부 69회'],[
            [router[m]]+[int(one(G,split=sp,router=m,budget=b)['correct']) for sp in ['cal','external'] for b in [.25,.5,.75]] for m in ['random','longest','unsupported','geometry','ridge','repair_minus_harm']]),
        (lambda v,j:f"새 보정 232문항에서 기존 조건부 규칙은 상세 시각 판독과 비교해 {int(oldgate['repair'])}건을 고치고 {int(oldgate['harm'])}건을 잃었다. 이 정책의 전체 판독 호출은 {int(d('cal','full_incumbent')['calls'])}회다. 보정 집합에서 실제 시각 1차 판독의 문항당 배치 할당시간 중앙값은 {v['median']:.2f}초, 기존 OCR 판독은 {j['median']:.2f}초였다. 실제 서비스의 직렬 지연시간은 따로 측정해야 한다.")(one(COST,split='cal',arm='visual'),one(COST,split='cal',arm='legacy')),
        tbl(['승인 점수','고정 임계값','대표 출처 중 선택','오류','오류율 단측 상한','판정'],[
            [('규칙 점수' if x['method']=='heuristic' else '로지스틱 점수'),f"{x['threshold']:.4f}",frac(x['accepted'],x['total']),int(x['errors']),f"{x['upper']:.2%}",'통과' if x['passes'] else '보류'] for _,x in rk.iterrows()]),
        '개발 출처당 한 문항을 해시로 골라 관측 오류 10% 이하이면서 가장 많이 수락하는 임계값을 정했다. 최소 수락 수는 5개였다. 적격 임계값이 없으면 1.01로 잠갔다. 목표 위험은 출처를 동일 가중치로 뽑았을 때 수락한 대표 문항의 조건부 오류율이다. 새 보정 59개 출처에서 두 규칙에 각각 단측 97.5% Clopper–Pearson 상한을 적용했다. 수락 0개인 규칙의 상한은 보수적으로 100%로 표시했다. 독립 출처를 가정하면 오류 0건에 최소 36개, 1건에 54개 수락이 있어야 상한 10%를 입증할 수 있다.',
        f"이전 저해상도 보정 규칙 두 개는 각각 2개 출처를 수락해 모두 틀렸다. 이번 고해상도 보정에서 정식 기준을 충족한 규칙은 {passed}개다. 외부 양식의 대표 문항 결과와 임계값별 참고 곡선은 원표에 별도로 보존했다.")
    aa=sub(riskextra,split='cal',cohort='source_reps');descrip={'two_agree':'두 판독 일치','three_of_four':'네 판독 중 세 개 일치','field_agree':'필드 추출과 두 판독 일치'}
    risk_note=' / '.join(f"{descrip[v['method']]} {int(v['accepted'])}개 수락·{int(v['errors'])}개 오류" for _,v in aa.iterrows())
    loose=one(thresholds,split='cal',method='logistic',dev_quantile=.90)
    payloads[-1]+='\n\n'+f"개발의 완화 기준인 로지스틱 점수 상위 10% 경계도 보정에 적용했다. {int(loose['n'])}개를 수락해 {int(loose['errors'])}개가 틀렸다. 추가 합의 규칙의 보정 출처별 결과는 {risk_note}였다. 필드 합의 방식은 문항 기준 26건 수락에서 오류가 0건이었지만, 사전에 정한 대표 문항 중 수락은 4개 출처뿐이었다. 세 규칙을 고려한 해당 오류율 참고 상한은 64.1%다. 합의 규칙은 2~4회 판독을 사용했다."
    section('코드 검사에서의 정확도와 계산량',
        '각 과제에는 원래 정답을 구현하는 함수가 후보 안에 있다. 기존 8개 평가 함수군에서는 학습한 네 선택지 점수로 동점을 해소했다. 새로운 두 평가군은 고정된 무작위 후보 순서를 사용해 언어모델과 독립적으로 검사 선택 능력을 측정했다. 공개 검사에서 동점인 동안만 배정하고, 참조 함수 출력은 입력 선택을 마친 뒤 조회했다.',
        tbl(['집합과 방식','64개 검사 통과','참조 호출','후보 실행','남은 동점'],[
            ['기존 8군 · 3회 이내','119/128',194,648,29],['기존 8군 · 고정 4번째','126/128',223,708,3],['기존 8군 · 학습 고정 4번째','127/128',223,708,1]]+[
            [lab,frac(q['correct'],q['n']),int(q['calls']),int(q['executions']),int(q['ties'])] for lab,sp,m in [('기존 8군 · 전체 입력 탐색','original8','full12'),('기존 8군 · 최적 분리 시 중단','original8','stop12'),('새 12군 · 3회 이내','new12','three'),('새 12군 · 첫 분리 입력','new12','first12'),('새 12군 · 전체 12후보','new12','full12'),('추가 8군 · 3회 이내','novel8','three'),('추가 8군 · 전체 12후보','novel8','stop12'),('추가 8군 · 확장 32후보','novel8','stop32')] for q in [one(C,split=sp,method=m)]]),
        '입력을 고를 때 후보 함수들이 낸 값으로 묶고, 가장 큰 묶음의 크기가 가장 작은 입력을 선택했다. 동률이면 각 묶음 크기의 제곱합이 작은 쪽을 택했다. 모든 출력이 다르면 남을 후보가 하나이므로 탐색을 즉시 종료해도 같은 분리력을 얻는다. 같은 입력의 실행 결과는 재사용했다. 비용 표에는 검사 선택과 공개 검증이 들어간다. 모든 정책에 동일한 64개 사후 채점과 학습 비용은 제외했다.',
        '기존 128문제에서 전수 탐색 1,368회와 같은 정확도를 조기 종료 716회로 얻었다. 고정 4번째 검사 대비 추가 후보 실행은 8회였다. 같은 공개 검사를 반복하는 대조군은 학습 시드 5개 모두 119개에서 정답 증가가 없었다. 64개 새 검사와 사전에 쓰던 31개 검사 모두에서 적응형 4번째 검사가 128/128을 맞혔다.',
        '추가 8개 함수군에는 긴 입력, 음수 반복, 양끝 값 일치 때 드러나는 결함을 넣었다. 같은 참조 호출 480회에서도 12개 입력 목록은 52/96, 32개 목록은 96/96이었다. 후보 실행은 6,367회에서 14,747회로 증가했다. 이 결과는 유한한 산술 함수 후보와 실행 가능한 정답 참조가 있는 조건에 적용된다.')
    section('적용 우선순위와 검증 근거',
        tbl(['우선순위','반영할 변경','다음 독립 표본에서의 판정'],[
          ['1. 코드 검사','기존 문제에는 최적 분리 즉시 종료를 적용한다. 긴 입력·반복 결함에는 큰 후보 목록을 별도 예산으로 운영한다.','같은 참조 호출에서 정답, 동점, 후보 총 실행, 참조가 없는 경우의 처리율을 기록한다.'],
          ['2. 위치 근거','답 문자열과 맞는 단어 구간을 먼저 연결한다. 행 전체를 유지하는 경로도 둔다.','다른 양식의 사람 주석에서 IoU와 영역 재현율·정밀도를 각각 본다.'],
          ['3. OCR 입력',f"예측한 영역을 재판독하고 신뢰도가 충분할 때 교체한다. 별도 {int(rx['n'])}문항에서 {pp(rg['diff'])}pp.",'다른 수집처에서 정확도와 추가 약 0.1초/필드의 비용을 재측정한다.'],
          ['4. 문서 재판독','기존 근거 확인 규칙을 유지한다. 새 조합의 동일 예산 보정 결과는 135 대 135였다.','운영 문서에서 질문당 동일 호출·페이지당 OCR 비용으로 정확도와 교체 손실을 평가한다.'],
          ['5. 승인','각 출처의 대표 문항에서 오류율 상한을 확인한 규칙만 자동 승인에 넣는다.','목표 오류율 10%에 필요한 수락 출처 수와 실제 오류 수를 함께 충족한다.']]),
        '정확일치와 ANLS는 정답 대안 중 가장 좋은 일치를 사용했다. ANLS는 정규화 편집 유사도가 0.5를 넘을 때 점수에 반영했다. 복수 정답 위치에서 최댓값을 쓰는 DocVQA 평가에는 반복 문자열의 낙관성이 남는다. 외부 페이지 단위 부트스트랩은 양식 계통 간 유사성을 완전히 제거하지 못한다. 문서 구간과 함수군 구간은 2,000회 재표집한 기술적 비교이다. 후보를 많이 본 탐색 비교의 유의성을 일괄 확정할 수 없다.',
        '결과 원표에는 같은 문항의 고친 답·잃은 답, 코드 실행 수, OCR·디코더 시간, 승인 대표 문항과 오류를 남겼다. 데이터 키, 규칙 고정 해시, 모델 리비전, 재실행·검산 코드, 실험 초안과 개선안은 재현 패키지에 있다.',
        '출처는 DocVQA 공개 1,200문항 발췌본, 공개 SmolVLM-256M 모델 카드, FUNSD 공식 배포 자료와 이 실험의 문항별 측정값이다. [DocVQA 발췌본](https://huggingface.co/datasets/nielsr/docvqa_1200_examples) · [SmolVLM-256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) · [FUNSD 공식 데이터](https://guillaumejaume.github.io/FUNSD/) · [FUNSD 다운로드](https://guillaumejaume.github.io/FUNSD/download/)')
    sn0=one(near,split='cal',sensitivity='distance_above_4');sn1=one(near,split='external',sensitivity='cluster_near_forms')
    payloads[-1]+='\n\n'+f"지각 해시가 학습·개발 페이지와 4비트 이내인 페이지를 제외한 보정 비교는 {int(sn0['n'])}문항에서 {int(sn0['base'])}개 대 {int(sn0['target'])}개였다. 외부 양식의 유사 페이지를 묶으면 {int(sn1['groups'])}개 군집이고 같은 예산 정확도 차이의 구간은 {ci(sn1)}pp였다."
    payloads[-1]+='\n\n'+'후보 사이의 불일치로 다음 질의를 고르는 원리와 유한 표본 위험 보정에는 선행 연구가 있다. 여기서 직접 검증한 기여는 근거의 비용, 교체로 잃은 정답, 선택에 소요된 후보 실행까지 동일 문제에서 대응 측정한 것이다. [Query by Committee](https://doi.org/10.1145/130385.130417) · [Learn then Test](https://arxiv.org/abs/2110.01052) · [DocVQA 원 논문](https://openaccess.thecvf.com/content/WACV2021/html/Mathew_DocVQA_A_Dataset_for_VQA_on_Document_Images_WACV_2021_paper.html)'
    name='VERA_Followup_Experiments_KO';md='# VERA 후속 실험 결과\n\n'+'\n\n'.join(payloads)+'\n';(DEST/(name+'.md')).write_text(md)
    body=subprocess.check_output(['pandoc','--from','markdown','--to','html5','--section-divs','--wrap=none'],input=md,text=True)
    css="""@page { size:A4; margin:15mm 17mm 16mm; @bottom-left {content:"VERA  /  2026.11.20";font:8pt "Noto Sans CJK KR";color:#547379} @bottom-right{content:counter(page) " / " counter(pages);font:8pt "Noto Sans CJK KR";color:#547379} } body{margin:0;font:10.3pt/1.58 "Noto Sans CJK KR",sans-serif;color:#19343b;word-break:keep-all;overflow-wrap:anywhere} h1{font-size:27pt;color:#154850;line-height:1.3;margin:0 0 6mm} h2{font-size:19pt;line-height:1.4;color:#15515b;margin:0 0 5mm;border-top:1.3pt solid #61939a;padding-top:3mm} section.level2 + section.level2{break-before:page} h1,h2,thead,tr{break-inside:avoid} p{margin:0 0 3.4mm;orphans:2;widows:2} table{width:100%;border-collapse:collapse;font-size:8.6pt;line-height:1.48;margin:3mm 0 4mm;word-break:normal;table-layout:auto} td,th{text-align:left;padding:1.55mm 1.7mm;border-bottom:.5pt solid #c2d6d9} th{background:#e4f0ef;color:#184b54;font-weight:700} td:first-child{color:#1d4750;font-weight:600} a{color:#14626d}"""
    path=DEST/(name+'.html');path.write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>VERA 후속 실험 결과</title><style>'+css+'</style><body>'+body+'</body></html>')
    print(path)
if __name__=='__main__':main()
