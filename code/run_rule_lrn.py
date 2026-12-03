import csv, numpy as np, json, sys, collections
from scipy.signal import medfilt
D='data/'
from common import load_rows
rows=load_rows()
for r in rows: r['artist']=r['artist'].split(' - ')[0]
for r in rows: r['grp_work']=r['work']
PA={}  # pitch arrays
ALLOW={0:'s',1:'r',2:'rg',3:'gr',4:'g',5:'m',6:'m',7:'p',8:'d',9:'dn',10:'nd',11:'n'}
def ed(pos,ref):
    n,m=len(pos),len(ref);dp=np.zeros((n+1,m+1),int);dp[:,0]=range(n+1);dp[0,:]=range(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1):
            c=0 if ref[j-1] in ALLOW[pos[i-1]] else 1
            dp[i,j]=min(dp[i-1,j]+1,dp[i,j-1]+1,dp[i-1,j-1]+c)
    return dp[n,m]
def tonic_est(f):
    f=np.sort(f[f>50]);k=max(1,int(0.2*len(f)));return float(np.median(f[:k]))
# per-recording estimated tonic (pooled voiced pitch of the recording's retained phrases, label-free)
bypool=collections.defaultdict(list)
for r in rows: bypool[r['recording']].append(r['f0'])
est={k:tonic_est(np.concatenate(v)) for k,v in bypool.items()}
import json as _j
LRN=_j.load(open('tonic_learned_saraga.json'))['est']
STRIDE=3
def decode(r,tonic,mindur_ms,tol):
    f=r['f0'][::STRIDE];step=0.0044*STRIDE
    f=medfilt(f,5)  # unvoiced zeros included; median of 5
    v=f>50
    c=np.full(len(f),np.nan);c[v]=(1200*np.log2(f[v]/tonic))%1200
    dist=np.abs(c[:,None]-np.arange(12)[None]*100);dist=np.minimum(dist,1200-dist)
    lab=np.argmin(dist,1);ok=v&(dist.min(1)<=tol)
    lab=np.where(ok,lab,-1)
    # runs of equal label, unlabelled frames break runs
    segs=[];i=0
    while i<len(lab):
        j=i
        while j<len(lab) and lab[j]==lab[i]: j+=1
        if lab[i]>=0: segs.append((lab[i],(j-i)*step*1000))
        i=j
    segs=[s for s in segs if s[1]>=mindur_ms]
    out=[]
    for l,_ in segs:
        if not out or out[-1]!=l: out.append(int(l))
    return out
def evaluate(idx,tonic_mode,mindur,tol):
    E=N=ex=0
    for i in idx:
        r=rows[i];t=float(r['tonic_hz']) if tonic_mode=='ann' else (LRN[r['recording']] if tonic_mode=='lrn' else est[r['recording']])
        p=decode(r,t,mindur,tol);e=ed(p,r['notes']);E+=e;N+=len(r['notes']);ex+=int(e==0 and len(p)==len(r['notes']))
    return E/N,ex/len(idx)
from sklearn.model_selection import GroupKFold
GRID=[40,80,120,160,240,320]
def cv(groups,k,src,tonic_mode,tol):
    idx=np.array([i for i,r in enumerate(rows) if src=='all' or r['pitch_src']==src])
    g=np.array([groups[i] for i in idx]);k=min(k,len(set(g)))
    E=N=EX=0;chosen=[]
    for tr,te in GroupKFold(k).split(idx,groups=g):
        best=min(GRID,key=lambda m:evaluate(idx[tr],tonic_mode,m,tol)[0]);chosen.append(best)
        for i in idx[te]:
            r=rows[i];t=float(r['tonic_hz']) if tonic_mode=='ann' else (LRN[r['recording']] if tonic_mode=='lrn' else est[r['recording']])
            p=decode(r,t,best,tol);e=ed(p,r['notes']);E+=e;N+=len(r['notes']);EX+=int(e==0 and len(p)==len(r['notes']))
    return E/N,EX/len(idx),len(idx),chosen
res={}
gw=[r['grp_work'] for r in rows];ga=[r['artist'] or r['recording'] for r in rows]
for gname,groups,k in (('work',gw,5),):
    for src in ('vocal','mix'):
        for tm in ('ann','est','lrn'):
            for tol,tn in ((45,'tol45'),(600,'round')):
                s,x,n,ch=cv(groups,k,src,tm,tol)
                res[f'{gname}|{src}|{tm}|{tn}']=dict(SER=round(100*s,1),exact=round(100*x,1),n=n,mindur=ch)
                print(gname,src,tm,tn,'SER %.1f exact %.1f n=%d chosen %s'%(100*s,100*x,n,ch),flush=True)
# chance reference: same length, letters drawn from unigram (all data), lenient matching
rng=np.random.default_rng(0);uni=collections.Counter(''.join(r['notes'] for r in rows));ks=list(uni);pr=np.array([uni[k] for k in ks],float);pr/=pr.sum()
ER=NR=0
inv={}
for r in rows:
    ref=r['notes'];guess=rng.choice(ks,len(ref),p=pr)
    # lenient: treat guess letter as position-free: use ed with ALLOW trick: map letter to a position with allowed set containing it
    lp={'s':0,'r':1,'g':4,'m':5,'p':7,'d':8,'n':11}
    ER+=ed([lp[x] for x in guess],ref);NR+=len(ref)
print('chance SER',round(100*ER/NR,1))
res['chance']=round(100*ER/NR,1)
json.dump(res,open('results_rule_lrn.json','w'),indent=1)
