"""Prepare typed, condensed scientific result tables for the downloadable workbook."""
import json
import pandas as pd
from measure import RES,HERE
rd=lambda name:pd.read_csv(RES/(name+'.csv'))
def records(d):return json.loads(d.to_json(orient='values',force_ascii=False))
sps={'dev':'DocVQA 개발','test':'DocVQA 기존 평가','cal':'DocVQA 새 고해상도 보정','external':'FUNSD 실제 OCR','annotated':'FUNSD 수작업 전사','original8':'기존 8개 함수군','new12':'신규 12개 함수군','novel8':'추가 8개 함수군'}
def table(d,cols,headers,types,title):
    d=d.copy()
    if 'split' in d:d['split']=d['split'].replace(sps)
    return dict(title=title,headers=headers,rows=records(d[cols]),types=types)
def main():
    p=rd('paired_contrasts');m=rd('deployment_summary');f=rd('format_summary');r=rd('retrieval_summary');l=rd('location_summary');g=rd('routing_summary');risk=rd('risk_summary');field=rd('field_summary');ocr=rd('ocr_repair_summary');code=rd('planner_summary');initial=rd('code_summary');timing=rd('decoder_costs')
    p=p[p['split'].isin(['cal','external','test','dev'])]
    p['comparison']=p.base+' / '+p.target
    sums=[]
    sums.append(dict(name='주요 비교',subtitle='같은 문항에 두 방법을 적용한 결과다. 정답률 차이는 퍼센트포인트다. 신뢰구간은 문서 출처별 재표집으로 계산했다.',blocks=[table(p,['split','comparison','n','base_correct','new_correct','diff','lo','hi','repair','harm'],
        ['평가 집합','기준 / 비교 방법','문항 수','기준 정답','비교 정답','차이 (pp)','95% 하한 (pp)','95% 상한 (pp)','고친 답','잃은 답'],['text','long','int','int','int','formula_pp','pp','pp','int','int'],'같은 문항의 정확일치 변화')]))
    sums.append(dict(name='문서 판독',subtitle='한 번만 읽는 세 방식과 조건부 재판독을 비교한다. 호출 수는 페이지 OCR 취득과 별도다.',blocks=[
        table(m,['split','method','n','correct','em','anls','calls'],['평가 집합','판독 정책','문항 수','정답','정답률','ANLS','판독 호출'],['text','long','int','int','ratio4','num','int'],'배치별 최종 판독'),
        table(f,['split','method','format','n','correct','em','repair','harm'],['평가 집합','답변 원천','마침표 처리','문항 수','정답','정답률','고친 답','잃은 답'],['text','long','text','int','int','ratio5','int','int'],'마침표 처리와 원문 대비 변화'),
        table(timing,['split','arm','n','allocated_seconds','median','p95'],['평가 집합','판독 경로','문항 수','할당 시간 합 (초)','중앙값 (초)','95백분위 (초)'],['text','long','int','num','num','num'],'실제 배치 경과시간을 문항 수로 나눈 비용')]))
    sums.append(dict(name='검색과 위치',subtitle='DocVQA 상자는 OCR 정답 구간을 대용 기준으로 삼았다. FUNSD 상자는 원본 링크의 주석 상자다.',blocks=[
        table(r,['split','arm','n','ctx','hit1','hit3','hit5','page_present','chars'],['평가 집합','검색 방법','문항 수','문맥 포함률','1순위 적중','3순위 적중','5순위 적중','페이지 포함률','평균 문자 수'],['text','long','int','pct','pct','pct','pct','pct','one'],'예산 안에서 찾은 근거'),
        table(l,['split','arm','n','iou','first_iou','recall','precision','f1','repair','harm'],['평가 집합','위치 방법','문항 수','평균 IoU','첫 위치 IoU','영역 재현율','영역 정밀도','영역 F1','IoU 상승','IoU 하락'],['text','long','int','num','num','num','num','num','int','int'],'출처별 위치 정확도')]))
    sums[-1]['blocks'].append(table(rd('retrieval_matched_summary'),['split','arm','n','hits','mean_chars','mean_words','repair','harm','lo','hi'],['평가 집합','길이 통제 검색','문항 수','정답 포함','평균 문자 수','평균 단어 수','새로 포함','포함 상실','95% 하한 (pp)','95% 상한 (pp)'],['text','long','int','int','one','one','int','int','pp','pp'],'각 문항의 실제 기존 문맥 길이를 상한으로 한 비교'))
    sums.append(dict(name='재판독과 승인',subtitle='재판독 비교는 같은 수의 호출을 쓴다. 자동 승인 판정은 새 DocVQA 보정 집합의 출처별 대표 한 문항씩을 사용한다.',blocks=[
        table(g,['split','router','budget','n','reads','correct','em','repair','harm'],['평가 집합','재판독 배정','예산 비율','문항 수','재판독 수','정답','정답률','고친 답','잃은 답'],['text','long','pct','int','int','int','ratio6','int','int'],'같은 호출 예산에서의 재판독'),
        table(risk[risk.cohort=='source_reps'],['split','method','total','accepted','errors','coverage','upper','threshold','passes'],['평가 집합','승인 후보','출처 수','선택 출처','오류','선택 비율','오류율 상한','임계값','보정 통과 1'],['text','long','int','int','int','pct','pct','num','int'],'독립 출처 대표 문항과 단측 97.5% 오류율 상한')]))
    sums.append(dict(name='양식 OCR',subtitle='FUNSD 실제 OCR과 수작업 전사를 별도로 비교한다. oracle_menu와 label_roi7은 정답 정보가 필요한 진단이다.',blocks=[
        table(ocr,['method','n','correct','anls','iou','ocr_seconds','repair','harm'],['OCR 방식','문항 수','정답','ANLS','상자 IoU','OCR 초 합계','고친 답','잃은 답'],['long','int','int','num','num','one','int','int'],'실제 이미지의 OCR 방식과 비용'),
        table(field,['split','method','n','correct','anls','iou','repair','harm'],['평가 집합','필드 선택','문항 수','정답','ANLS','상자 IoU','고친 답','잃은 답'],['text','long','int','int','num','num','int','int'],'필드 연결기와 정답 후보 포함 진단')]))
    sums[-1]['blocks'].append(table(rd('ocr_replication_summary'),['method','pages','n','correct','anls','ocr_seconds','repair','harm','lo','hi'],['보류 양식 OCR','양식 수','문항 수','정답','ANLS','OCR 초 합계','고친 답','잃은 답','95% 하한 (pp)','95% 상한 (pp)'],['long','int','int','int','num','one','int','int','pp','pp'],'학습에서 별도로 제외한 양식의 OCR 재검증'))
    extra=rd('risk_agreement_summary')
    sums[-2]['blocks'].append(table(extra[extra.cohort=='source_reps'],['split','method','total','accepted','errors','upper','views'],['평가 집합','합의 방식','출처 수','선택 출처','오류','참고 오류율 상한','필요 판독 수'],['text','long','int','int','int','pct','int'],'추가 합의 조건의 출처별 결과'))
    sums.append(dict(name='코드 검사',subtitle='각 과제의 64개 비공개 입력을 모두 통과하면 정답이다. 후보 실행 수에는 검사 입력을 고르는 데 쓴 실행도 포함한다.',blocks=[
        table(code,['split','method','n','correct','calls','executions','planning','ties'],['함수군','검사 배정','문제 수','정답','정답 참조 호출','후보 총 실행','선별용 실행','미해결 동점'],['text','long','int','int','int','int','int','int'],'검사 입력 수와 선별 비용'),
        table(initial[(initial.seed.isin([0,11]))].rename(columns={'cohort':'split'}),['split','seed','method','n','correct','truth_calls','candidate_evals','unresolved'],['함수군','시드','검사 배정','문제 수','정답','정답 참조 호출','후보 총 실행','미해결 동점'],['text','int','long','int','int','int','int','int'],'고정 순서와 적응형 검사의 원 실험')]))
    (HERE/'workbook_input.json').write_text(json.dumps(sums,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':main()
