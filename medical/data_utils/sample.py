import argparse
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

MISSING = {'', '无', '未知', '未填写', '未涉及', 'none', 'null', '-', '**'}


def clean(value):
    if value is None:
        return ''
    s = str(value).strip()
    return '' if s.lower() in MISSING else s


def original_only(value):
    # 递归移除 AI 字段，不修改输入对象。
    if isinstance(value, dict):
        return {k: original_only(v) for k, v in value.items() if not k.startswith('ai_')}
    if isinstance(value, list):
        return [original_only(v) for v in value]
    return value


def parse_date(value):
    try:
        return datetime.fromisoformat(str(value)[:19])
    except (ValueError, TypeError):
        return None


def visit_date(r, date_field):
    return parse_date(r.get(date_field))


def drugs(r):
    result = []
    for ps in r.get('ps') or []:
        if not isinstance(ps, dict):
            continue
        items = ps.get('prescription_items') or {}
        if isinstance(items, str):
            try:
                items = json.loads(items)
            except ValueError:
                continue
        if not isinstance(items, dict):
            continue
        for d in items.get('drugList') or ps.get('drugs') or []:
            if not isinstance(d, dict):
                continue
            name = clean(d.get('drug_name'))
            if not name:
                continue
            try:
                dose = float(d.get('drug_num'))
                valid = math.isfinite(dose) and dose > 0 and bool(clean(d.get('unit_name')))
            except (TypeError, ValueError):
                dose, valid = None, False
            result.append((name, dose if valid else None, clean(d.get('unit_name')), clean(ps.get('drug_process_name')), clean(ps.get('usage_type'))))
    return result


def record_quality(r, date_field):
    ds = drugs(r)
    history = clean(r.get('new_medical_history')) or clean(r.get('doc_ass_stu_appeal'))
    # 证型不作为硬性质量要求，避免系统性排除未记录证型的医生病例。
    return (0.15 * bool(clean(r.get('patient_appeal'))) +
            0.30 * min(len(history) / 60, 1) +
            0.20 * bool(clean(r.get('diagnosis_illness'))) +
            0.20 * bool(ds) +
            0.10 * (sum(d[1] is not None for d in ds) / len(ds) if ds else 0) +
            0.05 * bool(visit_date(r, date_field)))


def age_group(value):
    m = re.fullmatch(r'(\d+(?:\.\d+)?)\s*(?:岁)?', clean(value))
    if not m:
        return ''
    age = float(m.group(1))
    if not 0 <= age <= 120:
        return ''
    return next(label for upper, label in [(18,'0-17'),(35,'18-34'),(50,'35-49'),(65,'50-64'),(121,'65+')] if age < upper)


def diagnosis_values(value, aliases):
    return {aliases.get(s, s) for x in re.split(r'[、，,；;\n|]+', value) if (s := clean(x))}


def profile(records, date_field, aliases):
    # 去重仅用于评分；最终输出保留全部输入记录。
    unique = {}
    for i, r in enumerate(records):
        key = clean(r.get('id')) or clean(r.get('order_sn')) or f'row:{i}'
        if key not in unique or record_quality(r, date_field) > record_quality(unique[key], date_field):
            unique[key] = r
    rs = sorted(unique.values(), key=lambda r: visit_date(r, date_field) or datetime.max)
    f, text_parts, dx = Counter(), set(), set()
    previous = None
    changes = set()
    dated = [visit_date(r, date_field) for r in rs if visit_date(r, date_field)]
    first = any(clean(r.get('is_first')) == '初诊' for r in rs)
    repeat = any(clean(r.get('is_first')) == '复诊' for r in rs)
    for r in rs:
        for field, prefix in [('diagnosis_illness','dx'),('diagnosis_disease','syndrome'),('diagnosis_sickness','tcm')]:
            values = diagnosis_values(clean(r.get(field)), aliases.get(field, {}))
            f.update(f'{prefix}:{v}' for v in values)
            if prefix == 'dx':
                dx.update(values)
        for field in ('patient_appeal','new_medical_history','doc_ass_stu_appeal'):
            s = clean(r.get(field))
            if s:
                text_parts.add(s)
        for prefix, value in [('age',age_group(r.get('patient_age'))),('sex',clean(r.get('patient_sex')) )]:
            if value:
                f[prefix + ':' + value] += 1
        ds = drugs(r)
        current = defaultdict(set)
        for name, dose, unit, process, usage in ds:
            f['drug:' + name] += 1
            if process:
                f['process:' + process] += 1
            if dose is not None:
                f[f'dose:{name}:{unit}:{dose:g}'] += 1
            current[(name, process, usage)].add((dose, unit))
        date = visit_date(r, date_field)
        if previous and current and date and previous[0] < date:
            old = previous[1]
            if current.keys() - old.keys(): changes.add('add')
            if old.keys() - current.keys(): changes.add('remove')
            for k in current.keys() & old.keys():
                a, b = old[k], current[k]
                if len(a) == len(b) == 1:
                    da, ua = next(iter(a)); db, ub = next(iter(b))
                    if da is not None and db is not None and ua == ub and da != db:
                        changes.add('dose_up' if db > da else 'dose_down')
        # 缺处方、缺时间不跨越比较；调整特征只是相邻记录的观察差异。
        previous = (date, current) if date and current else None
    f.update('change:' + c for c in changes)
    f['visits:' + ('1' if len(rs)==1 else '2-3' if len(rs)<=3 else '4-6' if len(rs)<=6 else '7+')] = 1
    f['trajectory:' + ('first_followup' if first and repeat else 'first_only' if first else 'followup_only' if repeat else 'unknown')] = 1
    q = 0.85 * np.mean([record_quality(r, date_field) for r in rs]) + 0.08 * min((len(rs)-1)/3,1) + 0.07 * (first and repeat)
    # 对数压缩频次，防止高频复诊患者主导向量。
    weights = {'dx':3,'syndrome':2.5,'tcm':1.5,'drug':1.5,'dose':0.4,'change':2,'age':0.7,'sex':0.5}
    features = {k: weights.get(k.split(':')[0],1) * math.log1p(v) for k,v in f.items()}
    coverage = {k for k in f if k.split(':')[0] in {'dx','syndrome','tcm','drug','age','sex','change','trajectory','visits'}}
    return {'quality':float(q),'features':features,'coverage':coverage,'text':' '.join(sorted(text_parts)) or '空病历', 'diagnoses':sorted(dx),'visit_count':len(rs),'has_first':first,'has_followup':repeat,'changes':sorted(changes),'span_days':(max(dated)-min(dated)).days if dated else None}


def sample_patients(records, n=100, doctor_id=None, min_quality=0.55, date_field='see_doc_time', aliases=None, allow_low_quality=False, weights=(0.35,0.25,0.25,0.15)):
    if n < 1 or not 0 <= min_quality <= 1:
        raise ValueError('n 必须为正数，min_quality 必须位于 [0,1]')
    if len(weights)!=4 or any(w<0 for w in weights) or not sum(weights):
        raise ValueError('weights 必须包含四个非负权重且总和大于零')
    weights = np.asarray(weights)/sum(weights)
    groups = defaultdict(list)
    skipped = 0
    for r in records:
        r = original_only(r)
        if doctor_id is not None and str(r.get('doctor_id')) != str(doctor_id):
            continue
        pid, did = clean(r.get('patient_id')), clean(r.get('doctor_id'))
        if not pid or pid == '0' or not did:
            skipped += 1
            continue
        groups[(did,pid)].append(r)
    if len({k[0] for k in groups}) > 1:
        raise ValueError('输入包含多个医生，请指定 doctor_id')
    profiles = {k:profile(v,date_field,aliases or {}) for k,v in groups.items()}
    keys = sorted(k for k,p in profiles.items() if p['quality'] >= min_quality)
    qualified_count = len(keys)
    if len(keys)<n and allow_low_quality:
        keys += sorted((k for k in groups if k not in keys),key=lambda k:(-profiles[k]['quality'],k))[:n-len(keys)]
    report = {'requested_n':n,'total_patients':len(groups),'qualified_patients':qualified_count,'skipped_missing_identity_records':skipped,'min_quality':min_quality,'date_field':date_field,'selected_n':0,'patients':[]}
    if not keys:
        return [], [], report
    ps = [profiles[k] for k in keys]
    structured = normalize(DictVectorizer().fit_transform([p['features'] for p in ps]))
    try:
        text = TfidfVectorizer(analyzer='char',ngram_range=(2,3),max_features=30000,sublinear_tf=True).fit_transform([p['text'] for p in ps])
        X = normalize(hstack([structured*np.sqrt(.65),text*np.sqrt(.35)]).tocsr())
    except ValueError as exc:
        if 'empty vocabulary' not in str(exc):
            raise
        X = structured
    # 与全体候选患者的平均余弦相似度：无需构造 N×N 矩阵。
    centrality = np.asarray(X @ np.asarray(X.mean(axis=0)).ravel()).ravel()
    spread = np.ptp(centrality)
    centrality = (centrality-centrality.min())/spread if spread>1e-12 else np.ones(len(keys))
    quality = np.array([p['quality'] for p in ps])
    frequency = Counter(k for p in ps for k in p['coverage'])
    # 低频特征适度加权，避免极端罕见或异常标签过度主导。
    importance = {k:min(3.,1+math.log(len(keys)/v)) * (2 if k.startswith('dx:') else 1) for k,v in frequency.items()}
    totals = np.array([sum(importance[k] for k in p['coverage']) or 1 for p in ps])
    uncovered = totals.copy()
    inverted = defaultdict(list)
    for i,p in enumerate(ps):
        for k in p['coverage']: inverted[k].append(i)
    covered, selected = set(), []
    available = np.ones(len(keys),dtype=bool)
    max_similarity = np.zeros(len(keys))
    for _ in range(min(n,len(keys))):
        diversity = 1-np.clip(max_similarity,0,1)
        coverage = np.clip(uncovered/totals,0,1)
        score = weights[0]*quality+weights[1]*centrality+weights[2]*diversity+weights[3]*coverage
        score[~available] = -np.inf
        # 如果允许低质量补足，仍先选完达标患者。
        eligible = available & (quality>=min_quality)
        if eligible.any(): score[~eligible] = -np.inf
        i = int(np.argmax(score)); available[i]=False; selected.append(i)
        p=ps[i]; did,pid=keys[i]
        report['patients'].append({'doctor_id':did,'patient_id':pid,'quality':round(float(quality[i]),4),'representativeness':round(float(centrality[i]),4),'diversity':round(float(diversity[i]),4),'coverage_gain':round(float(coverage[i]),4),'selection_score':round(float(score[i]),4),'visit_count':p['visit_count'],'raw_record_count':len(groups[keys[i]]),'diagnoses':p['diagnoses'],'has_first':p['has_first'],'has_followup':p['has_followup'],'prescription_changes':p['changes'],'span_days':p['span_days'],'below_quality_threshold':bool(quality[i]<min_quality)})
        sim = (X @ X[i].T).toarray().ravel()
        max_similarity = np.maximum(max_similarity,sim)
        for k in p['coverage']-covered:
            uncovered[inverted[k]] -= importance[k]
            covered.add(k)
    grouped=[]
    for i in selected:
        did,pid=keys[i]
        rs=sorted(groups[keys[i]],key=lambda r:visit_date(r,date_field) or datetime.max)
        grouped.append({'doctor_id':did,'patient_id':pid,'records':rs})
    flat=[r for g in grouped for r in g['records']]
    report.update(selected_n=len(grouped),selected_record_count=len(flat),shortfall=max(0,n-len(grouped)),mean_quality=float(np.mean(quality[selected])),candidate_diagnosis_count=len({d for p in ps for d in p['diagnoses']}),selected_diagnosis_count=len({d for i in selected for d in ps[i]['diagnoses']}),selected_diagnosis_distribution=dict(Counter(d for i in selected for d in ps[i]['diagnoses'])),feature_coverage_ratio=len(covered)/len(frequency) if frequency else 0)
    return flat,grouped,report


def load_records(path):
    raw=Path(path).read_text(encoding='utf-8-sig')
    try:
        data=json.loads(raw)
    except json.JSONDecodeError:
        data=[json.loads(line) for line in raw.splitlines() if line.strip()]
    if isinstance(data,dict):
        data=data.get('records',data.get('data',[data]))
    if not isinstance(data,list) or not all(isinstance(r,dict) for r in data):
        raise ValueError('输入必须为病历对象列表、JSONL 或包含 records/data 列表的对象')
    return data


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True)
    ap.add_argument('--output-dir',default='./sampling_output')
    ap.add_argument('--doctor-id',type=int)
    ap.add_argument('--n',type=int,default=100)
    ap.add_argument('--min-quality',type=float,default=.55)
    ap.add_argument('--date-field',default='see_doc_time')
    ap.add_argument('--aliases',help='按诊断字段组织的别名映射 JSON')
    ap.add_argument('--allow-low-quality',action='store_true')
    a=ap.parse_args()
    aliases=json.loads(Path(a.aliases).read_text(encoding='utf-8')) if a.aliases else {}
    flat,grouped,report=sample_patients(load_records(a.input),a.n,a.doctor_id,a.min_quality,a.date_field,aliases,a.allow_low_quality)
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    for name,data in [('selected_records.json',flat),('selected_patients.json',grouped),('sampling_report.json',report)]:
        (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='patients'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    """
    用于采样临床病历数据，生成指定医生、质量达标、代表性强的样本集。
    python sample.py --input ./medical/data/medical_records.json \
        --output-dir ./medical/data/sampling_output \
        --doctor-id 1000000000 
        --n 100 \
        --min-quality 0.55 \
        --date-field 'see_doc_time' \
        --aliases ./medical/data/aliases.json \
        --allow-low-quality
    """
    main()
