#!/usr/bin/env python3
"""Publish only a validated aggregate audit, keeping recovery and Colab protocols separate."""
import argparse, base64, csv, hashlib, io, json, math, os, re, statistics, subprocess
import urllib.request, urllib.error
from pathlib import Path

REPO='damyd2/DetoxSocMed-MD'
BRANCH='research/experimental-evaluation'
ROOT='section4_dashboard/results/'
ARCHIVE='cdadd10d5c51b6ae5b6028aa886ac97c80942d8cf5b736938a37aabfa689dbb5'
DATA='48c7ac53fa9f0855fa5992d3d841d43a6334823c7490bf8a510a415fbb294d50'
MODELS=('Logistic Regression','TF-IDF + SVM','GAT','APPNP','Two-view MLP','RoBERTa-large','DeBERTa-v3-large','DetoxSocMed')
FIELDS=('model','classes','completed_seeds','expected_seeds','macro_f1_mean_pct','sample_sd_pp','collapsed_runs','status','protocol_id')
SEEDS=range(42,47)
def read(path):
    if not path.is_file() or path.stat().st_size>1_000_000: raise ValueError(f'Missing or oversized file: {path.name}')
    return path.read_text(encoding='utf-8-sig')
def records(text, fields):
    reader=csv.DictReader(io.StringIO(text),strict=True)
    if not reader.fieldnames or not set(fields)<=set(reader.fieldnames) or len(set(reader.fieldnames))!=len(reader.fieldnames): raise ValueError('Invalid CSV header')
    for row in reader:
        if None in row or any(v is None for v in row.values()): raise ValueError('Malformed CSV row')
        yield row
def number(value):
    x=float(value)
    if not math.isfinite(x) or x<0: raise ValueError('Invalid nonnegative metric')
    return x
def audit_rows(text):
    rows={}; protocols=set()
    for r in records(text,FIELDS):
        model=r['model']; c,n,e,k=map(int,(r['classes'],r['completed_seeds'],r['expected_seeds'],r['collapsed_runs']))
        status=r['status']; p=r['protocol_id']
        if model not in MODELS or c not in (3,6) or e!=5 or not 0<=k<=n<=5 or not re.fullmatch('[a-f0-9]{64}',p) or status not in ('complete','pending','partial','review: one-class predictions','not in archive'): raise ValueError('Invalid audit metadata')
        m=number(r['macro_f1_mean_pct']) if r['macro_f1_mean_pct'] else None
        sd=number(r['sample_sd_pp']) if r['sample_sd_pp'] else None
        if m is not None and m>100: raise ValueError('Macro-F1 out of range')
        if status=='complete' and (n!=5 or k or m is None or sd is None): raise ValueError('Invalid complete condition')
        key=model,c
        if key in rows: raise ValueError('Duplicate condition')
        rows[key]=dict(model=model,classes=c,completed_seeds=n,expected_seeds=e,macro_f1_mean_pct=m,sample_sd_pp=sd,collapsed_runs=k,status=status,protocol_id=p)
        protocols.add(p)
    if set(rows)!={(m,c) for m in MODELS for c in (3,6)} or len(protocols)!=1:raise ValueError('Expected all 16 model/class conditions and one protocol')
    return rows,protocols.pop()
def verify(folder):
    manifest=json.loads(read(folder/'protocol.json'))
    settings=manifest['settings']; p=manifest['id']
    digest=hashlib.sha256(json.dumps(settings,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if p!=digest or settings.get('LIAR2_sha256')!=DATA or settings.get('protocol')!='section4_gpu_v2' or settings.get('required_seeds')!=list(SEEDS):raise ValueError('Unexpected dataset or experiment protocol')
    rows,identity=audit_rows(read(folder/'Macro_F1_Audit.csv'))
    if identity!=p or p==ARCHIVE:raise ValueError('Audit does not match protocol manifest')
    groups={key:{} for key in rows}
    fields=('model','classes','seed','macro_f1_pct','predicted_classes','collapsed','protocol_id')
    for s in records(read(folder/'Macro_F1_Verified_Seeds.csv'),fields):
        key=s['model'],int(s['classes']); seed=int(s['seed']); pred=int(s['predicted_classes']); score=number(s['macro_f1_pct'])
        if key not in groups or seed not in SEEDS or seed in groups[key] or s['protocol_id']!=p or not 1<=pred<=key[1] or score>100 or s['collapsed'].lower() not in ('true','false') or (s['collapsed'].lower()=='true')!=(pred==1): raise ValueError('Invalid seed evidence')
        groups[key][seed]=(score,pred==1)
    for key,r in rows.items():
        g=list(groups[key].values()); n=len(g); k=sum(c for _,c in g); scores=[s for s,_ in g]
        status='pending' if n==0 else ('review: one-class predictions' if k else ('complete' if n==5 else 'partial'))
        if (n,k,status)!=(r['completed_seeds'],r['collapsed_runs'],r['status']):raise ValueError(f'Seed counts differ: {key}')
        expected=(statistics.mean(scores) if n else None,statistics.stdev(scores) if n>1 else None)
        for a,b in zip(expected,(r['macro_f1_mean_pct'],r['sample_sd_pp'])):
            if (a is None)!=(b is None) or (a is not None and not math.isclose(a,b,rel_tol=0,abs_tol=1e-8)):raise ValueError(f'Seed aggregate differs: {key}')
        if status!='complete':r['macro_f1_mean_pct']=r['sample_sd_pp']=None
    return rows,p
def canonical(rows):
    f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n');w.writeheader()
    for m in MODELS:
        for c in (3,6):w.writerow(rows[m,c])
    return f.getvalue().encode()
def api(token,method,path,data=None):
    req=urllib.request.Request('https://api.github.com/repos/'+REPO+'/contents/'+ROOT+path,method=method,data=json.dumps(data).encode() if data else None,headers={'Authorization':'Bearer '+token,'Accept':'application/vnd.github+json','Content-Type':'application/json','X-GitHub-Api-Version':'2022-11-28'})
    try:
        with urllib.request.urlopen(req,timeout=30) as response:return json.load(response)
    except urllib.error.HTTPError as ex:
        if method=='GET' and ex.code==404:return None
        raise RuntimeError(f'GitHub {method} failed: HTTP {ex.code}') from None
def publish(folder,check_only=False):
    rows,p=verify(folder);payload=canonical(rows);complete=sum(r['status']=='complete' for r in rows.values())
    print(f'Validated {complete}/16 completed conditions; protocol {p[:12]}')
    if check_only:return
    token=os.environ.get('GH_TOKEN') or os.environ.get('DETOXSOCMED_GITHUB_TOKEN')
    if not token:token=subprocess.check_output(['gh','auth','token'],text=True).strip()
    if not token:raise RuntimeError('Authenticate GitHub first')
    path='Macro_F1_Audit.csv'; old=api(token,'GET',path+'?ref='+BRANCH)
    body={'branch':BRANCH,'message':'Synchronize verified Colab aggregate audit','content':base64.b64encode(payload).decode()}
    if old:
        prior=base64.b64decode(old['content']);old_rows,old_id=audit_rows(prior.decode('utf-8-sig'))
        if old_id!=p:
            # Permit exactly one transition from recovered archive to authentic Colab protocol.
            if old_id!=ARCHIVE:raise ValueError('Different active Colab protocol: manual review required')
            backup=api(token,'GET','Macro_F1_Archive_Audit.csv?ref='+BRANCH)
            if not backup or base64.b64decode(backup['content'])!=prior:raise ValueError('Recovered archive backup missing or changed')
        else:
            for key,row in old_rows.items():
                if row['completed_seeds']>rows[key]['completed_seeds'] or (row['status']=='complete' and rows[key]['status']!='complete'):raise ValueError('Refusing regression in published results')
        if prior==payload:print('Already synchronized');return
        body['sha']=old['sha']
    result=api(token,'PUT',path,body)
    print('Published commit:',result['commit']['sha'])
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,required=True);parser.add_argument('--check-only',action='store_true')
    a=parser.parse_args();publish(a.source,a.check_only)
