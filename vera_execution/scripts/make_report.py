"""Print the empirical report from saved counts. Tables intentionally retain denominators."""
import datetime,json,re,hashlib,platform
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'results';OUT=ROOT.parent/'outputs'
def tab(x):return pd.read_csv(R/(x+'.csv'))
def fmt(x,d=2):return f'{x:.{d}f}'
def pct(x,d=2):return f'{100*x:.{d}f}%'
def pp(x,d=2):return f'{100*x:+.{d}f}%p'
def ci(lo,hi):return f'[{100*lo:+.2f}, {100*hi:+.2f}]%p'
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|']+['| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in rows])
def main():
    pr=tab('doc_policy');base=tab('doc_pairs');a=tab('doc_arms').query("split=='test'");r=pr.query("budget==0.5 and policy=='gain'").iloc[0];b=pr.query("budget==0.5 and policy==@r.simple_on_dev").iloc[0]
    cp=tab('doc_certification');audit=tab('doc_audit');diag=tab('doc_diagnostics');box=tab('doc_boxes_summary');strong=tab('doc_strong_cross_pipeline');ocr=tab('ocr_span_baseline').query("split=='test'");gold=tab('doc_weak_localization');t=tab('doc_timing')
    dg=tab('digit_policies');di=tab('digit_paired_intervals');dx=tab('diffusion_factorial');rec=tab('receipt_capacity');tr=tab('transaction_simulated');sv=tab('local_http');cd=tab('code_posttraining');eq=tab('doc_execution_equivalence');s=tab('sequential_audit')
    rows=[json.loads(l) for l in (R/'doc_manifest.jsonl').open()];n=len(rows);groups=pd.DataFrame(rows).groupby('split').agg(q=('id','size'),g=('group','nunique'));primary_pair=base.query("base=='V' and target=='VO'").iloc[0]
    names={'V':'이미지만 판독','VO':'이미지와 질문 관련 OCR','O':'OCR 텍스트만 판독','ocr_span':'학습한 OCR span 추출기','gain_50':'학습 라우터, 50% 재호출','copy':'OCR 근거 두 번 반복','irrelevant':'다른 문서 OCR로 대체','crop':'질문 관련 영역만 확대','blank':'백지와 질문','random':'해시 무작위','low_conf':'기본 답 확신이 낮은 순','query_type':'수치·날짜 질문 우선','gain':'예상 회복량 학습','oracle':'시험 정답을 본 상한'}
    label=lambda x:names.get(x,x)
    chunks=[];add=chunks.append
    add('# VERA 전체 실험 설계와 실측 결과')
    add('2026년 11월 20일 · Jinwoo Bae · 20회 누적 설계에 대한 CPU 재현과 신규 평가')
    add('## 결론과 적용 결정')
    add(f'DocVQA 공개 발췌본의 시험 200문항에서 시각 판독에 관련 OCR을 제공하자 512픽셀 전체 이미지 한 장에서 틀렸던 {int(primary_pair.repair)}건이 정답으로 바뀌었고, 기존 정답 {int(primary_pair.harm)}건이 오답으로 바뀌었다. 순 정확도 변화는 {pp(primary_pair.delta)}였으며, 출처 단위 95% bootstrap 구간은 {ci(primary_pair.lo,primary_pair.hi)}였다.')
    if (R/'doc_detail_full_pairs.csv').is_file():
        high=tab('doc_detail_full_pairs').query("base=='detail_2x2_global' and target=='VO'").iloc[0]
        rem=tab('doc_detail_holdout_pairs').query("base=='detail_2x2_global' and target=='VO'").iloc[0]
        add(f'고해상도 기준선까지 실행하면 200문항에서 상세 타일 판독은 {int(high.base_correct)}개, 단일 영상과 OCR을 함께 쓴 방식은 {int(high.new_correct)}개를 맞혔다. OCR 방식의 차이는 {pp(high.delta)}, 출처 단위 구간은 {ci(high.lo,high.hi)}였다. 처음 32문항에서 두 방식이 동률인 것을 본 후 같은 설정을 남은 168문항에 동결해 적용했다. 그 168문항의 정답 수는 타일 {int(rem.base_correct)}개, OCR {int(rem.new_correct)}개였다. 이 추가 비교에는 시각 토큰과 OCR 가용성의 차이가 있다.')
    elif (R/'doc_detail_pairs.csv').is_file():
        high=tab('doc_detail_pairs').query("base=='detail_2x2_global' and target=='VO'").iloc[0]
        add(f'이 개선폭은 이미지 해상도에 따라 해석이 달라진다. 별도 32문항에서 고해상도 2×2 타일 판독은 {int(high.base_correct)}개, 단일 영상과 OCR을 함께 쓴 방식은 {int(high.new_correct)}개를 맞혔다. OCR 방식만 맞힌 경우가 {int(high.repair)}개, 타일 방식만 맞힌 경우가 {int(high.harm)}개였다. 두 방식은 서로 다른 정보를 회복했다. 이 표본에서 전체 200문항의 고해상도 효과를 추정하지 않는다.')
    add(f'같은 100회 추가 호출에서 개발 자료로 고른 단순 기준은 {label(r.simple_on_dev)}였다. 이 정책은 200문항 중 {int(b.correct)}개, 학습 라우터는 {int(r.correct)}개를 맞혔다. 학습 라우터의 차이는 {pp(r.delta_vs_simple)}이고, 짝지은 출처 단위 구간은 {ci(r.lo,r.hi)}였다. 이 운영점은 전체 문항을 승인했을 때의 정답률이다.')
    if r.lo<=0<=r.hi:add('주 비교의 구간에 0이 들어가므로 이 시험에서 학습 라우터의 추가 이득을 확인하지 못했다.')
    elif r.hi<0:add('주 비교에서 단순 정책이 앞섰고, 차이의 구간도 같은 방향이었다.')
    else:add('주 비교의 정확도 차이와 구간이 모두 학습 정책에 유리했다. 10% 승인 자격은 아래의 별도 보정이 결정한다.')
    z=cp.qualifies.sum();add(f'별도의 주 운영 목표는 승인 답의 오류를 10% 이하로 제한하는 것이었다. 개발에서 정책과 문턱을 고정해 보정한 두 후보 중 {int(z)}개가 판정 기준을 통과했다. 이 시험에서 자격을 얻어 실제로 승인한 문항 수는 단순 정책 {int(cp.iloc[0].test_q_released)}개, 학습 정책 {int(cp.iloc[1].test_q_released)}개다. 승인 수가 0인 정책의 승인 오류율은 정의되지 않는다.')
    st=strong.iloc[0].best_static_on_dev;best=strong[strong.method==st].iloc[0]
    add(f'다른 입력 방식까지 허용한 단순 대안도 시험했다. 개발 자료가 고른 고정 대안은 {label(st)}이고 시험에서 {int(best.correct)}/200을 맞혔다. 아래 결과는 DocVQA 발췌 시험의 결과다. 자연영상 전체, 금융 심사, 제조 현장, Apple 기기에 대한 수치는 별도로 필요하다.')
    cross=strong[strong.method=='gain_50'].iloc[0]
    add(f'개발에서 고른 고정 판독기와 비교한 50% 학습 라우터의 정확도 차이는 {pp(cross.delta_vs_dev_static)}이고, 출처 bootstrap 구간은 {ci(cross.lo,cross.hi)}였다. 고정 VO는 한 번의 생성으로 모든 질문에 제공 OCR을 쓴다. V에서 시작하는 50% 라우터는 질문당 평균 1.5회 생성하고 절반에만 OCR을 쓴다. 실제 OCR 획득 비용이 달라지면 운영 선택도 달라질 수 있다.')
    if (R/'doc_detail_ocr_cells.csv').is_file():
        fact=tab('doc_detail_ocr_cells').set_index('arm');strong_raw=fact.loc['detail_2x2_global'];both=fact.loc['detail_2x2_global_ocr']
        cr=tab('doc_detail_ocr_pairs').query("base=='detail_2x2_global' and target=='detail_2x2_global_ocr'").iloc[0]
        add(f'동일한 상세 영상을 유지하고 OCR만 추가한 비교에서는 정답이 {int(strong_raw.correct)}개에서 {int(both.correct)}개로 변했다. {int(cr.repairs)}개를 회복하고 {int(cr.harms)}개를 잃어 EM 차이는 {pp(cr.em_delta)}, 출처별 95% 구간은 {ci(cr.lo,cr.hi)}였다. 이 구성요소 비교는 시험 결과를 본 뒤 설계한 탐색이다.')
        add('문서 실험에서 집계한 생성 답은 4,518개다. 세 기본 판독의 3,462개, 네 가지 근거 조작의 256개, 상세 영상·동일 영상 반복의 400개, 두 영상에 OCR을 결합한 400개다. 같은 질문에 여러 조건을 적용한 횟수이며, 시험 정확도의 분모는 200문항이다.')
    elif (R/'doc_detail_full_pairs.csv').exists():add('문서 실험에서 집계한 생성 답은 4,118개다. 세 가지 기본 판독으로 1,154문항을 평가한 3,462개, 네 가지 근거 조작의 256개, 발췌본 시험 전체의 상세 타일·반복 대조 400개를 합했다.')
    add('## 전체 설계와 실행 전 보완')
    add('원설계 v1은 기존 실험 재현, 문서의 추가 관측, 행동 선택, 위험 제어, 운영 전이를 함께 검토했다. 그대로 실행하면 같은 문서의 여러 질문이 양쪽 분할에 들어갈 수 있고, 라우터가 약한 무작위 기준만 이겨도 유효하다고 판단할 수 있다. 위험 문턱을 고른 자료로 같은 문턱을 다시 평가하는 문제도 있었다.')
    add(table(['설계 결정','최종 설계 v2에서 고정한 내용'],[
      ['평가 단위','이미지 바이트와 식별 가능한 문서 URL로 원출처를 묶었다. 발췌본 시험과 겹친 학습 질문 46개를 제외했다. 추가 호출 이전의 특징과 사후 검증 특징을 분리했다.'],
      ['비교 방법','후보 라우터와 세 단순 라우터에 같은 요청과 호출 수를 줬다. 단순 정책을 개발에서 골랐다. 다른 판독 방식과 전용 OCR 추출기도 별도로 비교했다.'],
      ['결과 판정','정규화 exact match 오류 10%를 주 목표로 정했다. 별도 보정에서 두 정책에 각 0.025 단측 상한을 사용했다. 회복·악화, 비용, 지원 수와 승인 실패도 보존했다.'],
      ['복합 모듈 분리','같은 출력에 다른 검증기를 적용했다. 생성기×평가기 정밀도를 교차했다. 코드 실험에서는 같은 초기 정책·업데이트 수에서 보상만 바꿨다.'],
      ['증거의 범위','실제 문서 정답, 실제 모델 예측, OCR 약한 위치 레이블, 생성물의 분류기 proxy, 합성 거래 및 큐 시뮬레이션을 따로 보고했다.']]))
    add('1~20회차의 조건, 유도와 반례는 별도 누적 보고서에 있다. 실행 직전의 v1, 검토 후 v2, 프로토콜 SHA-256 및 실행 중의 계산 경로 보완은 재현 패키지에 함께 실었다. 신규 탐색 비교와 사전 고정한 주 비교는 다른 판정 지위를 가진다.')
    add('## 실제 문서 판독과 추가 관측')
    add(f'DocVQA 공개 발췌 1,200문항 중 {n:,}문항을 사용했다. 학습 {groups.loc["fit","q"]}문항/{groups.loc["fit","g"]}출처, 개발 {groups.loc["dev","q"]}/{groups.loc["dev","g"]}, 독립 보정 {groups.loc["cal","q"]}/{groups.loc["cal","g"]}, 발췌본 시험 {groups.loc["test","q"]}/{groups.loc["test","g"]}이다. 출처 연결이 불가능한 경우 이미지 해시를 사용했다. 한 원문에 여러 이미지가 있고 URL도 다르면 잔여 의존성이 있을 수 있다.')
    add('SmolVLM-256M-Instruct는 흰 여백을 더한 512×512 단일 타일, 영어 질문, greedy 최대 12개 새 토큰으로 실행했다. 제공 OCR에서 질문과 관련된 줄을 골랐다. 정답 목록과 OCR의 참조 답 위치는 입력에서 제외했다. EM은 소문자·공백 정규화 일치, ANLS는 허용 답 중 가장 가까운 문자열의 유사도다. 전용 OCR 추출기는 학습 분할의 정답만 사용했다. [모델 카드](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) · [사용한 데이터](https://huggingface.co/datasets/nielsr/docvqa_1200_examples) · [DocVQA 원 논문](https://openaccess.thecvf.com/content/WACV2021/html/Mathew_DocVQA_A_Dataset_for_VQA_on_Document_Images_WACV_2021_paper.html)')
    sel=a[a.arm.isin(['V','VO','O'])]
    add(table(['판독 방법','정답 / 질문','EM','ANLS'],[[label(x.arm),f'{int(x.correct)} / {int(x.n)}',pct(x.em),fmt(x.anls,4)] for x in sel.itertuples()]+[['전용 OCR span 추출',f'{int(ocr.em.sum())} / {len(ocr)}',pct(ocr.em.mean()),fmt(ocr.anls.mean(),4)]]))
    add(table(['같은 질문에서의 변경','회복','악화','EM 차이','95% 구간'],[[f'{x.base} → {x.target}',int(x.repair),int(x.harm),pp(x.delta),ci(x.lo,x.hi)] for x in base.itertuples()]))
    add('200문항의 질문별 평균을 평가하고, 같은 출처의 모든 질문을 함께 뽑는 2,000회 bootstrap으로 차이의 불확실성을 계산했다. 이는 이 발췌본에서의 출처 표본 변동이다. 사전학습 중 공개 문서 노출 여부, 다른 VLM과 다른 문서 도메인까지 포함하지 않는다.')
    if (R/'doc_detail_pairs.csv').is_file():
        detail=tab('doc_detail_pairs')
        add('추가 탐색에서는 단일 512픽셀 기준이 작은 글자의 이득을 과대평가할 수 있는지 확인했다. 진단 목록 앞의 32문항을 고정하고, 한 장을 1024픽셀로 구성한 뒤 2×2 상세 타일 네 개와 전체 영상을 함께 읽었다. 동일한 320개 영상 토큰 위치에 전체 영상을 다섯 번 넣는 대조를 뒀다. 상세 영상의 인코딩 비용은 반복 벡터 재사용보다 크다. 이 비교가 사전 고정한 200문항의 주 결과를 대체하지 않는다.')
        add(table(['32문항 비교','정답 변화','회복 / 악화','EM 차이'],[[z.base+' → '+z.target,f'{int(z.base_correct)} → {int(z.new_correct)}',f'{int(z.repair)} / {int(z.harm)}',pp(z.delta)] for z in detail.itertuples()]))
    if (R/'doc_detail_full_pairs.csv').is_file():
        overview=[]
        for cohort,fn in [('최초 32문항','doc_detail_pairs'),('추가 168문항','doc_detail_holdout_pairs'),('전체 200문항','doc_detail_full_pairs')]:
            buf=tab(fn);q=buf.query("base=='detail_2x2_global' and target=='VO'").iloc[0];k=buf.query("base=='global_repeated_5' and target=='detail_2x2_global'").iloc[0];overview.append([cohort,int(k.base_correct),int(q.base_correct),int(q.new_correct),f'{int(q.repair)} / {int(q.harm)}',pp(q.delta)])
        add(table(['확대 평가','동일 영상 반복 정답','상세 타일 정답','OCR 보강 정답','타일→OCR 회복 / 악화','EM 차이'],overview))
        if (R/'doc_detail_new_source_pairs.csv').is_file():
            ng=tab('doc_detail_new_source_pairs').query("base=='detail_2x2_global' and target=='VO'").iloc[0];add(f'최초 32문항과 식별 가능한 출처까지 다른 추가 질문은 {int(ng.n)}개, {int(ng.groups)}출처였다. 이 범위에서 고해상도 정답은 {int(ng.base_correct)}개, OCR 보강 정답은 {int(ng.new_correct)}개로 차이는 {pp(ng.delta)}였다. 추가 168문항 안의 부분집합이다.')
        source_ids={row['id'] for row in rows if row['split']=='test'}
        main_raw=[json.loads(line) for line in (R/'doc_generations.jsonl').open()]
        extra_raw=[json.loads(line) for line in (R/'doc_detail_predictions.jsonl').open()]
        costrows=[]
        for armname in ['V','VO','global_repeated_5','detail_2x2_global']:
            records=[v for v in main_raw+extra_raw if v['arm']==armname and v['id'] in source_ids]
            secs=sum(q['batch_s']/q['batch_n'] for q in records)
            costrows.append(dict(arm=armname,n=len(records),allocated_decoder_seconds=secs,seconds_per_question=secs/len(records)))
        ec=pd.DataFrame(costrows);ec.to_csv(R/'doc_detail_cost.csv',index=False)
        encodes=[json.loads(line) for line in (R/'doc_detail_encode.jsonl').open()]
        add(table(['발췌본 시험 경로','문항','배치 시간을 배분한 초/문항'],[[z.arm,int(z.n),fmt(z.seconds_per_question,3)] for z in ec.itertuples()]))
        add(f'새로 읽은 상세 타일 {len(encodes)}개의 최초 인코딩 시간 합계는 {sum(v["seconds"] for v in encodes):.1f}초였다. 위의 배분값은 각 배치 시간을 그 배치의 문항 수로 나눠 평균한 CPU 관측이다. 요청별 지연이나 동일 부하에서의 속도 비교를 추정하는 용도로 쓰지 않았다.')
        add('동일 기준을 발췌본 시험 전체로 확대했다. 추가 168문항에서는 좌표·프롬프트·정밀도·지표·토큰 수를 바꾸지 않았다. 최초 32문항과 추가 168문항에는 같은 출처의 다른 질문이 있을 수 있다. 두 해상도 정책의 시험 결과를 주 운영 위험 인증에 전용하지 않았다.')
    if (R/'doc_detail_ocr_cells.csv').is_file():
        fact=tab('doc_detail_ocr_cells').set_index('arm')
        add('### 같은 다섯 뷰에서 상세 영상과 OCR을 교차한 결과')
        values=[]
        for arm,text in [('global_repeated_5','같은 전체 영상 반복'),('detail_2x2_global','상세 타일과 전체 영상')]:
            alone=fact.loc[arm];assisted=fact.loc[arm+'_ocr']
            values.append([text,f'{int(alone.correct)}/200 ({pct(alone.em)})',f'{int(assisted.correct)}/200 ({pct(assisted.em)})',fmt(alone.anls,4),fmt(assisted.anls,4)])
        add(table(['영상 구성','OCR 미사용 정답','OCR 사용 정답','ANLS 미사용','ANLS 사용'],values))
        name_map={'global_repeated_5':'반복','detail_2x2_global':'상세','global_repeated_5_ocr':'반복+OCR','detail_2x2_global_ocr':'상세+OCR'}
        fc=tab('doc_detail_ocr_pairs')
        add(table(['같은 문항에서의 변경','회복 / 악화','EM 차이','95% 구간'],[[f'{name_map[row.base]} → {name_map[row.target]}',f'{int(row.repairs)} / {int(row.harms)}',pp(row.em_delta),ci(row.lo,row.hi)] for row in fc.itertuples()]))
        context=tab('doc_detail_ocr_single_baselines')
        add(table(['단일 영상에서 상세 영상+OCR로 변경','정답 수 변화','회복 / 악화','EM 차이','95% 구간'],[[label(row.base),f'{int(row.base_correct)} → {int(row.new_correct)}',f'{int(row.repair)} / {int(row.harm)}',pp(row.em_delta),ci(row.lo,row.hi)] for row in context.itertuples()]))
        fx=tab('doc_detail_ocr_interaction').set_index('metric').loc['em']
        add(f'상세 영상에서의 OCR 증분에서 반복 영상에서의 OCR 증분을 뺀 값은 {pp(fx.interaction)}였고, 출처별 95% 구간은 {ci(fx.lo,fx.hi)}였다. 양수면 상세 영상에서 OCR 이득이 더 크고 음수면 반복 영상에서 더 크다는 뜻이다. 모든 셀은 동일한 문항, 배치 크기와 320개 영상 토큰을 사용했다. OCR 제공으로 늘어나는 텍스트 토큰, 상세 타일을 처음 인코딩하는 비용은 별개다. 구간은 탐색적 단일 대비의 구간이며 선택·다중 비교를 보정하지 않았다.')
    add('## 라우팅, 감사와 10% 승인 오류 한도')
    add(table(['50% 추가 호출 배분','추가 호출','정답 / 200','단순 기준과의 차이','95% 구간'],[[label(x.policy),int(x.upgrades),int(x.correct),pp(x.delta_vs_simple),ci(x.lo,x.hi)] for x in pr[pr.budget==.5].itertuples()]))
    op=[]
    for bb,ss in pr.groupby('budget'):
        method=ss.simple_on_dev.iloc[0];u=ss[ss.policy==method].iloc[0];v=ss[ss.policy=='gain'].iloc[0];op.append([pct(bb,0),label(method),pct(u.em),pct(v.em),pp(v.delta_vs_simple)])
    add(table(['추가 호출 비율','개발에서 고른 단순 정책','단순 EM','학습 EM','차이'],op))
    ps=tab('doc_paid_screen_selected').query("budget==.5 and cost==.10").iloc[0]
    add(f'별도 탐색에서 기본 판독 결과의 OCR 지지를 미리 확인하는 비용을 0.10, 실제 재호출 비용을 1.00으로 뒀다. 총예산 0.50에서 개발 자료가 고른 검사 비율은 단순 정책 {pct(ps.t_simple)}, 학습 정책 {pct(ps.t_learned)}였다. 시험 정확도는 각각 {pct(ps.em_simple)}, {pct(ps.em_learned)}이고 차이는 {pp(ps.delta)}였다. 사건별 판독 정오는 실제 관측이며 두 비용은 가정이다. 5/6을 실제 데이터에 강제하지 않았다.')
    add('호출 예산은 V에서 VO로 다시 판독한 질문 수다. 입력 토큰 수가 달라 같은 호출 수라도 CPU 시간은 달라질 수 있다. 운영 판정에서 추가 호출하지 않은 V 답의 위험은 OCR 지지 없이 계산했고, VO 답의 위험은 이미 읽은 OCR을 사용할 수 있다. 시험 정답을 본 상한은 서비스에서 이용할 수 없다. 배치당 정확히 정해진 수를 고르는 표의 선택은 자격 검증과 분리했다. 자격 검증에는 개발에서 고정한 요청별 점수 문턱을 적용했다. 각 출처에서는 해시 순위로 미리 고른 질문 하나만 보정·판정에 사용했다.')
    add(table(['후보','보정 승인 / 59','승인 중 오류','97.5% 단측 상한','시험 승인 / 200'],[[('개발 최강 단순' if x.role=='dev_simple' else '학습 라우터'),int(x.cal_accepted),int(x.cal_errors),pct(x.exact_upper),int(x.test_q_released)] for x in cp.itertuples()]))
    add('승인 0건의 상한은 보수적으로 1로 표기했다. 두 고정 후보의 실패확률 합은 0.05 이하로 배분했다. 이 접근은 보정·운영 원출처의 교환가능성을 전제로 한다. 조건이 변하면 새 검증이 필요하다. 승인 가능한 후보가 없으면 자동 승인 확대를 보류한다.')
    au=audit.query("arm=='VO' and budget==532");add(table(['고정 VO 출력의 오류 확률 추정','학습 gold 수','시험 Brier','점추정 위험 10% 이내의 승인 / 오류'],[[x.verifier,int(x.actual_gold_fit),fmt(x.brier,4),f'{int(x.accepted_at_risk10)} / {int(x.false_accept_at_risk10)}'] for x in au.itertuples()]))
    direct=au[au.verifier=='direct'].iloc[0];resid=au[au.verifier=='residual'].iloc[0]
    add(f'학습 전체를 썼을 때 문맥 잔차 방식의 Brier는 직접 gold 로지스틱 대비 {resid.brier-direct.brier:+.4f}였다. 모델 자체 확신과 OCR 문자열 일치는 학습 gold를 쓰지 않는 기준이다.')
    add('Brier는 낮을수록 좋다. 점수가 낮은 예시를 승인하는 것과 그 집합의 실제 오류를 10% 이내로 별도 검증하는 일은 다르다. 같은 고정 답에 대해 25, 60, 118개 출처 대표 및 전체 학습 532문항의 결과를 원표에 기록했다. 예산의 마지막 행에는 동일 출처의 여러 질문이 들어간다.')
    add('## 문서의 근거 조작과 위치 보정')
    add(table(['근거 조작','기준','정답 변화','회복 / 악화','짝차이'],[[label(x.arm),x.base,f'{int(x.base_correct)} → {int(x.target_correct)} / {int(x.n)}',f'{int(x.repair)} / {int(x.harm)}',pp(x.delta)] for x in diag.itertuples()]))
    add(f'약한 위치 정답을 만들 수 있는 문서는 {int(gold.extractive_occurrence.sum())}/200문항이다. 허용 답의 가장 앞선 OCR 일치를 위치로 정했다. 글자를 여러 곳에서 반복한 문서와 OCR 누락에서는 사람의 위치 정답과 달라질 수 있다. 아래 값은 이 {int(box.iloc[0].test_eligible)}문항의 평균이다. 평균 IoU로 기존 방식보다 나아졌는지 보고 영역 recall·precision을 함께 확인한다.')
    add(table(['위치 후보','평균 IoU','영역 recall','영역 precision','영역 F1'],[[x.arm,fmt(x.iou,4),fmt(x.recall_R,4),fmt(x.precision_R,4),fmt(x.f1_R,4)] for x in box.itertuples()]))
    basebox=box[box.arm=='query_line'].iloc[0];bestbox=box[box.arm=='bounded_residual'].iloc[0];add(f'제약 잔차의 평균 IoU는 질문과 맞는 행을 직접 고른 기준보다 {bestbox.iou-basebox.iou:+.4f}였다. 후보를 정답이 있을 법한 다른 행으로 이동하는 문제가 단순 확장보다 선행한다.')
    add('숫자·날짜·사람·위치 질문별 회복과 악화, 같은 비용의 정답 위치 포함률은 원표에 있다. 하위집단은 겹칠 수 있다. 학습한 위치 보정이 쿼리 행 직접 선택보다 낮으면 기본 경로는 단순 행 선택으로 둔다. 이 실험에서 도로 장면 검출 IoU를 추론하지 않는다.')
    add('## 실제 숫자 영상과 생성기·검증기 정밀도')
    ag=dg.query("budget==.5 and screen==0").groupby(['condition','policy']).accuracy.mean().unstack()
    add('UCI 숫자 영상과 다시 학습한 모델 5개를 사용했다. 원본이 있는 요청은 약한 노이즈의 새 판독을, 사본 요청은 이미 손상된 영상을 다시 변형한 판독을 받는다. 가림·원본 유무·출처 표식 정확도는 실험자가 조절했다. 숫자 정답은 실제 라벨이다. 다음 표는 요청 절반을 재판독하고 별도 사전 검사비를 쓰지 않을 때의 평균 정확도다.')
    add(table(['조건','무작위','낮은 확신 우선','출처 신호','출처 없는 학습','출처 포함 학습'],[[i,pct(x['random']),pct(x['uncertainty']),pct(x['flag']),pct(x['learned_no_flag']),pct(x['learned'])] for i,x in ag.iterrows()]))
    curves=dg.query("budget==.5 and condition=='occlusion'").groupby(['screen','policy']).accuracy.mean().unstack()
    add(table(['가림 조건 사전 검사 비율','출처 표식만','출처 포함 학습','학습 추가분'],[[pct(j),pct(row['flag']),pct(row['learned']),pp(row['learned']-row['flag'])] for j,row in curves.iterrows()]))
    qi=di.query("condition=='occlusion' and screen==0 and base=='flag'").iloc[0]
    add(f'가림 조건에서 출처 포함 학습과 출처 신호의 차이는 {pp(qi.delta)}였다. 다섯 시드가 공유하는 원본을 묶은 구간은 {ci(qi.lo,qi.hi)}다. 시드별 모델은 고정했다. 재학습 전체의 불확실성은 이 구간에 포함되지 않는다. 5개 관측 조건, 5개 검사 비율, 3개 비용 예산, 7개 정책, 5개 시드의 {len(dg):,}개 설정 행을 남겼다.')
    dd=dx.groupby(['generator','verifier']).proxy_agreement.mean().unstack()
    add(table(['같은 40스텝 생성기','FP32 평가기','INT8 평가기'],[[i,pct(x.FP32),pct(x.INT8)] for i,x in dd.iterrows()]))
    if (R/'doc_precision_probe.csv').exists():
        qp=tab('doc_precision_probe');pairs_desc=', '.join(f'{z.arm} {int(z.BF16_correct)} → {int(z.INT8_correct)} / {int(z.paired_questions)}' for z in qp.itertuples())
        add(f'문서 디코더의 별도 소규모 탐색에서도 동적 INT8을 실제로 적용했다. BF16에서 INT8로 바꾼 정답 수는 {pairs_desc}였다. 사용 가능한 짧은 프롬프트의 겹치는 사례만 골랐고 배치 크기도 달라 대표 정밀도 효과를 추정할 수 없다.')
    add('같은 초기 잠재변수에서 시드·생성기당 200장을 생성했다. 평가기만 교체할 때는 생성 배열을 동결했다. 표는 요청 숫자와 판독기 분류의 일치율이다. W4는 FP32 저장의 모의 양자화, INT8은 실제 CPU 동적 양자화다. 사람의 이미지 품질이나 자연영상의 의미 충실도는 측정하지 않았다.')
    add('## 코드 후학습과 독립 테스트')
    cg=cd.groupby(['policy','gate']).hidden_pass.mean().unstack()
    add('SmolVLM의 동결된 텍스트 백본 위에서 네 코드 후보의 답 토큰만 학습했다. 무해한 함수 24종의 384문제를 만들고 함수군 단위로 나눴다. 미지의 8개 함수군 128문제에 대해 후보식을 실제로 실행했다. 각 후보는 별도 31개 입력을 모두 맞혀야 정답이다. 초기 SFT와 추가 단계는 각각 96개 미니배치를 썼다. DPO는 선호쌍, GRPO 계열은 입력당 6행동 보상을 사용하므로 추가 업데이트 수가 같아도 보상 비용은 다르다.')
    add(table(['학습 방법','추가 검사 없음','공개 1개','같은 검사 3회','서로 다른 검사 3개'],[[i,pct(x['none']),pct(x['one_public']),pct(x['copied_public']),pct(x['three_distinct'])] for i,x in cg.iterrows()]))
    add(f'공개 검사를 추가하지 않은 조건에서 continued SFT 대비 독립 정답 DPO의 변화는 {pp(cg.loc["DPO_gold","none"]-cg.loc["continued_SFT","none"])}였고, 독립 정답 그룹 상대 학습은 {pp(cg.loc["GRPO_gold","none"]-cg.loc["continued_SFT","none"])}였다. 같은 초기 정책을 쓴 공개 보상 행과 비교하면 보상 교체의 효과도 볼 수 있다.')
    add('표는 다섯 시드의 별도 검사 통과율 평균이다. 공개 검사 기반 보상과 별도 정답 기반 보상을 구분했다. 같은 검사를 복제한 열은 단일 검사와 같아야 한다. 개발 함수군도 시험 학습에 쓰지 않았다. 자유 형식 코드 생성, 저장소 수정, 비공개 상용 평가 또는 장기 에이전트 성과로 확대하지 않는다.')
    if (R/'code_strict_holdout.csv').is_file():
        cseq=tab('code_sequential_cost').set_index('method');strict=tab('code_strict_holdout')
        fresh=[json.loads(line) for line in (R/'code_fresh_checks.jsonl').open()]
        overlap=sum(int(x['public_overlap']) for x in fresh);affected=sum(x['public_overlap']>0 for x in fresh); changed=sum(x['old_labels']!=x['new_labels'] for x in fresh)
        add(f'초기 31개 평가 입력을 감사하니, 시험 128문제 중 {affected}문제에서 공개 입력과 값이 같은 목록이 있었다. 총 {31*len(fresh):,}개 평가 입력 중 {overlap}개가 해당했다. 공개 입력 및 기존 평가 입력 모두와 겹치지 않는 고유 입력 31개를 문제마다 새로 생성해 네 후보를 총 {4*31*len(fresh):,}번 실행했다. 네 후보의 정오 레이블이 바뀐 문제는 {changed}개였다. 정책·시드·게이트 {len(strict)}개 조합에서 새 통과 수가 달라진 조합은 {int((strict.original_correct!=strict.fresh_correct).sum())}개였다.')
        add('### 검사 순서와 조기 종료')
        lst=[('all_parallel','기존 세 입력 전수 확인'),('original_sequential','원래 순서, 하나 남으면 종료'),('best_fixed_order','학습에서 고른 고정 순서'),('adaptive_history','이전 검사 결과로 다음 입력 선택')]
        add(table(['공개 검사 정책','총 입력 조회','총 후보·입력 실행','입력 조회 / 문항'],[[nm,int(cseq.loc[k,'total_calls']),int(cseq.loc[k,'total_executions']),fmt(cseq.loc[k,'average_queries'],3)] for k,nm in lst]))
        orig=cseq.loc['all_parallel'];bs=cseq.loc['best_fixed_order'];adap=cseq.loc['adaptive_history']
        add(f'학습의 192문제에서 가장 먼저 길이 2의 입력을 검사하는 순서가 선택됐다. 128개 시험 문제 모두에서 최종 후보 집합은 전수 검사와 같았다. 같은 최종 선택에서 고정 순서의 입력 조회는 {pct(1-bs.total_calls/orig.total_calls)}, 후보 실행은 {pct(1-bs.total_executions/orig.total_executions)} 줄었다. 적응 순서의 추가 조회 절감은 {int(bs.total_calls-adap.total_calls)}회였다. 끝까지 후보가 복수였던 {int(bs.unresolved_ties)}문제는 마지막에 모델 점수로 골랐다. 이 절감량은 설계상 일부 오답이 길이 2 이상의 입력에서만 드러나는 네 후보 과제에 해당한다. 초 단위 서비스 지연은 따로 측정해야 한다.')
    add('## 유료 검사와 사람 검토 예산')
    sea=rec.query('p==.95 and c==.10').groupby('t')[['coverage','error_all','human_per_100']].mean()
    add('20회차에서 계산한 영수증 모형을 각 시드에서 48,000개 요청으로 모의했다. 같은 난수를 써서 검사 정확도 4값, 비용 4값, 검사 비율 6값을 비교했다. 승인은 관측 신호와 사전에 알려진 모형의 오류확률로 결정했다. 실현된 정답으로 승인할 사례를 골라내지 않았다.')
    add(table(['사전 검사 비율','모의 승인율','모두 승인할 때 오류','유입 100건당 사람 처리'],[[pct(i),pct(x.coverage),pct(x.error_all),fmt(x.human_per_100)] for i,x in sea.iterrows()]))
    add('사전 검사가 정확도 95%, 비용 0.10인 조건에서 이론적 최적 5/6과 근처 결과를 대조했다. 해당 비율은 지정한 영수증 모형에 한정된다. 10회 독립 검정을 매번 0.05로 반복하는 모의와 오류확률을 여러 회차에 나누는 모의도 수행했다. 반복 방식의 가족 단위 거짓 양성은 '+pct(s[s.rule=='repeated'].false_positive_rate.mean())+', 회차별 배분은 '+pct(s[s.rule=='spending'].false_positive_rate.mean())+'였다. 참조 라벨 누락의 최악·최선 경계는 별도 원표에 있다.')
    add('## 실행 재현, 운영 측정과 적용 범위')
    add('기존 E1~E8, 수정판, 샘플러 감사 및 14개 무결성 검사를 새 작업 폴더에서 다시 실행했다. 기존 표의 648개 평균과 재실행 평균을 짝지었다. E1·E3·E4 수정판·E8 집계는 원파일과 일치했다. E5 모델별 평균 정확도의 원본 대비 최대 절대 차이는 0.168%p 미만, E6 생성 분류기 일치의 최대 절대 차이는 1.00%p였다. 실행 환경의 NumPy 버전과 측정 시점은 달랐다. 원자료의 수치와 이번 결과를 개별 열에 보관했다.')
    add(table(['로컬 HTTP 동시 클라이언트','정상 / 입력','직접 추론과 불일치','p50 / p95 (ms)','요청/초'],[[int(x.clients),f'{int(x.http_ok)} / {int(x.n)}',int(x.mismatch),f'{fmt(x.p50_ms)} / {fmt(x.p95_ms)}',fmt(x.requests_s)] for x in sv.itertuples()]))
    add('고정된 숫자 모델 한 개의 JSON 요청 → 입력 검증 → CPU 추론 → 응답 경로다. 잘못된 길이의 요청은 HTTP 400으로 처리했다. 시간은 이 실행의 부하에 종속된다. 문서 VLM은 이미지 인코딩과 배치 디코딩을 분리했으므로 위의 요청별 p95와 비교하지 않는다.')
    add(table(['VLM 디코더 입력','전체 질문 호출','배치 p50 / p95 (초)','질문/초'],[[x.arm,int(x.n),f'{fmt(x.p50_batch_s)} / {fmt(x.p95_batch_s)}',fmt(x.throughput_q_s)] for x in t.itertuples()]))
    if not eq.empty:add('통합 모델에서 저장한 출력과 최종 분할 추론의 동일 문자열 수는 '+', '.join(f'{x.native_source.replace("doc_","")} {int(x.identical_string)}/{int(x.n)}' for x in eq.itertuples())+'였다. 비교 표본은 처리 순서상 앞쪽으로 한정된다. 배치 형태와 BF16 연산 순서에 따라 가까운 토큰 점수가 뒤집힐 수 있다. 원시 예측·패키지 버전·시간을 모두 보관했다.')
    trr=tr[tr.capacity==.05].groupby('method')[['recall','brier']].mean()
    add(table(['모의 거래, 검토 한도 5%','양성 회수율','Brier'],[[i,pct(x.recall),fmt(x.brier,4)] for i,x in trr.iterrows()]))
    add('거래 16,000건을 시드마다 생성하고 시간과 개체를 동시에 분리했다. 완전 라벨, 검토된 라벨만 사용, 관측 확률의 역수 가중을 비교했다. 금융기관 거래와 실제 지연 라벨에 대한 결론은 보류한다.')
    add('## 실측을 반영한 최종 구성')
    decision='독립 보정을 통과한 후보만 다음 환경 검증 대상으로 유지한다.' if int(cp.qualifies.sum()) else '이번 보정에서 두 후보 모두 승인 자격을 얻지 못해 자동 승인 확대를 보류한다.'
    add(table(['구성요소','다음 버전에 반영할 결정과 근거'],[
      ['문서의 보조 관측',f'관련 OCR를 사용하는 판독 경로를 유지한다. 시각 기준에서 {int(primary_pair.repair)}건을 회복했으나 {int(primary_pair.harm)}건을 망쳤으므로 두 결과를 짝지어 추적한다.'],
      ['비교 기준',f'개발에서 고른 고정 판독 기준 {label(st)} 및 같은 재호출 수 기준 {label(r.simple_on_dev)}를 둘 다 유지한다. 이 두 기준은 입력·호출 제약이 다르다.'],
      ['행동가치 라우터',f'동일 재호출 조건에서 차이는 {pp(r.delta_vs_simple)}, 구간은 {ci(r.lo,r.hi)}였다. '+('정확도 개선의 근거가 있어 별도 출처에서 비용·위험을 다시 확인한다.' if r.lo>0 else '단순 정책을 대체할 우월성 근거가 부족해 조건부 후보로 둔다.')],
      ['자동 승인',decision+' 정답 수와 오류 수를 기준으로 판정하며 Brier나 전체 EM만으로 승인을 확대하지 않는다.'],
      ['위치·정밀도·후학습','질문 행 직접 선택과 직접 gold 보정, 추가 SFT, FP32 평가기를 각 트랙의 기준으로 유지한다. 약한 상자나 분류기 proxy의 이득은 해당 평가 밖의 성능 근거로 사용하지 않는다.']]))
    if (R/'doc_detail_ocr_cells.csv').is_file():
        effect=tab('doc_detail_ocr_pairs').query("base=='detail_2x2_global' and target=='detail_2x2_global_ocr'").iloc[0]
        conclusion='상세 영상과 OCR의 결합을 독립 문서에서 검증할 우선 후보로 채택한다.' if effect.lo>0 else ('OCR을 덧붙이는 방식의 정확도가 낮아 상세 영상 단독을 기준으로 채택한다.' if effect.hi<0 else '상세 영상만 쓰는 경로를 강한 기준으로 유지하고 OCR을 추가할지는 별도 비용과 외부 문서에서 판정한다.')
        add(f'상세 영상만 사용한 경로에 OCR을 추가한 정확도 변화는 {pp(effect.em_delta)}였다. {conclusion} 코드 검사에서는 학습에서 고른 한 가지 순서를 적용하고 후보가 하나일 때 종료하는 방식이 전체 검사와 같은 최종 선택을 유지했다. 이 과제에서 이력 기반 검사 순서를 더 복잡하게 만들 실익은 관측되지 않았다.')
    add('## 최종 채택 기준과 미측정 범위')
    add(table(['원 연구 트랙','이번 실행으로 판단할 수 있는 부분','실제 다음 판정에 필요한 관측'],[
      ['F1 위치 회복','합성 상자와 실제 문서의 OCR 약한 상자에서 여섯 방식의 손익','BDD100K 검출 후보와 사람 기준 상자를 같은 원본에서 대응'],
      ['F2·F6 문서·감사','공개 문서의 판독 결과, 유한 gold 위험 보정, 출처별 승인 판정','다른 문서 코퍼스·VLM·검증기 및 희소 조건별 대표 gold'],
      ['F3·F4·F9 추론·코드','복제·새 근거의 효과, 네 토큰 후학습, 별도 함수군 검사','자유 생성 코드와 저장소 단위 수정, 실제 여러 단계 도구 궤적'],
      ['F5 생성·정밀도','같은 잠재·스텝에서 작은 diffusion의 생성기와 평가기 정밀도 분리','자연영상 diffusion, 독립 의미 정답과 눈가림 사람 평가'],
      ['F7·F8 운영 전이','두 서버 큐·검토 예산·거래 모의에서 비용과 선택 라벨의 효과','실제 공장 도착·재작업 기록, 거래 및 성숙한 사기 라벨'],
      ['F10 배포','CPU의 실제 HTTP 분류와 문서 VLM 배치 및 캐시 계측','Apple 기기의 전력·메모리, 실제 다중 사용자 운영 지연']]))
    add('운영 승인과 구성요소 채택은 독립 gold에서 같은 위험·비용으로 더 많은 답을 승인한 경우에 한정한다. 보정에 실패한 경우는 진단용 비교로 남긴다. 보강 판독의 순이득과 라우팅 이득은 다른 양이므로 각자 단순 기준과 짝비교한다. 추가 검증 우선순위는 외부 문서에서의 보강 판독, 독립 출처 증가에 따른 승인 자격, 그리고 비용을 실제로 계측한 뒤의 라우터 차이다.')
    add('기초 연구의 출처와 관련 방법은 누적 보고서에서 각 실험에 연결했다. [선택적 분류](https://www.jmlr.org/papers/v11/el-yaniv10a.html) · [비용 기반 모델 선택](https://proceedings.neurips.cc/paper/2020/hash/789ba2ae4d335e8a2ad283a3f7effced-Abstract.html) · [능동 평가](https://proceedings.mlr.press/v139/kossen21a.html)')
    inventory=[
      ('R0','기존 CPU 재현','평균 지표의 원본과 재실행 짝',len(tab('pilot_paired_reproduction')),'원 패키지 5개 시드','pilot_paired_reproduction.csv'),
      ('R1','실제 문서 판독','본 실험과 네 진단 조건별 정답 문자열',len(tab('doc_scored')),'전체 학습·개발·보정·시험 및 64문항 진단','doc_generations.jsonl'),
      ('R2','호출 예산','예산×정책',len(pr),'200 시험 질문','doc_policy.csv'),
      ('R2 추가','유료 사전 검사','가격×이용률×예산×정책×평가 분할',len(tab('doc_paid_screen')),'관측 정답과 가정한 비용','doc_paid_screen.csv'),
      ('R3','고정 출력의 감사','판독기×gold 예산×검증법',len(audit),'같은 200 발췌본 시험 질문','doc_audit.csv'),
      ('R4','문서 위치','약한 정답과 방법별 평가',len(tab('doc_boxes')),'192 위치 식별 가능 문항','doc_boxes.csv'),
      ('R5','실제 숫자 영상','시드 포함 조건 및 정책 행',len(dg),'5개 원본 분할 및 인공 관측 훼손','digit_policies.csv'),
      ('R6','작은 diffusion','시드×생성기×고정 평가기',len(dx),'시드·생성기당 200개','diffusion_factorial.csv'),
      ('R7','영수증 자원 모의','시드×정확도×가격×검사 비율',len(rec),'시드당 48,000 모의 요청','receipt_capacity.csv'),
      ('R8 코드','토큰 선택 후학습','시드×학습법×공개검사 조건',len(cd),'128개 시험 문제, 별도 31 입력','code_posttraining.csv'),
      ('R8 거래','관측 라벨·개체 전이','시드×학습법×검토 용량',len(tr),'시드마다 16,000건의 모의 거래','transaction_simulated.csv'),
      ('R8 서비스','실제 CPU HTTP','정상 입력 요청별 지연',len(tab('local_http_raw')),'359개 질문을 3가지 동시성에서 반복','local_http_raw.csv')]
    if (R/'doc_detail_full_pairs.csv').is_file():inventory.append(('추가 해상도','실제 문서의 타일·복제 대조','두 조건별 생성 답',400,'동일 200문항 및 73페이지','doc_detail_predictions.jsonl'))
    if (R/'doc_detail_ocr_cells.csv').is_file():inventory.append(('추가 교호작용','상세 영상과 관련 OCR의 2×2','OCR 사용 두 조건의 새 생성 답',400,'같은 200문항을 기존 400답과 짝지음','doc_detail_ocr_predictions.jsonl'))
    if (R/'code_strict_holdout.csv').is_file():inventory.extend([('코드 검사 순서','세 단계까지의 조회와 정지','시험 문제×순서 정책',512,'128문제·학습으로 정한 순서','code_sequential_rows.csv'),('코드 정답 재감사','공개·기존 입력과 값이 다른 평가','문제별 4후보의 새 31개 검사',128,'15,872회 후보 실행','code_fresh_checks.jsonl')])
    pd.DataFrame(inventory,columns=['track','component','row_unit','rows','denominator','result_file']).to_csv(R/'execution_inventory.csv',index=False)
    (OUT/'VERA_Final_Design_and_Measured_Results_KO.md').write_text('\n\n'.join(chunks)+'\n')
if __name__=='__main__':main()
