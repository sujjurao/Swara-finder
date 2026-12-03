"""Learned tonic ranker (Section III-K). Run: python tonic_experiment.py
CMD: manifest.csv (file,raga,swaras,tonic_hz) + pitch/<file> (time\tf0, 0.044 s step). Saraga: use common.load_rows()."""
import numpy as np, csv
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
import os
D=os.environ.get('CMD_DIR','paper2/code/').rstrip('/')+'/'; NB=120
rows=list(csv.DictReader(open(D+'manifest.csv')))
def hist(f):
    c=(1200*np.log2(f/55.0))%1200
    h=np.bincount((c//10).astype(int)%NB,minlength=NB).astype(float)
    k=np.exp(-0.5*(np.arange(-6,7)/2.0)**2); k/=k.sum()
    h=np.convolve(np.concatenate([h[-6:],h,h[:6]]),k,'valid'); return h/h.sum()
def heur(f): s=np.sort(f); return np.median(s[:max(1,int(.2*len(s)))])
def cd(a,b): d=abs(a-b)%1200; return min(d,1200-d)
def cands(h): return np.array([np.sqrt(np.roll(h,-k)) for k in range(NB)])
def lab(k,t): d=abs(k-t)%NB; return int(min(d,NB-d)<=3)
Fs=[]
for r in rows:
    f=np.loadtxt(D+'pitch/'+r['file'])[:,1]; Fs.append(f[f>0])
H=np.array([hist(f) for f in Fs]); T=np.array([float(r['tonic_hz']) for r in rows])
tc=(1200*np.log2(T/55.0))%1200; tb=(tc//10).astype(int)%NB; g=np.array([r['raga'] for r in rows])
hc=(1200*np.log2(np.array([heur(f) for f in Fs])/55.0))%1200
print('heuristic',np.mean([cd(a,b)<=50 for a,b in zip(tc,hc)]))
ok=np.zeros(len(H),bool)
for tr,te in GroupKFold(5).split(H,groups=g):
    X=np.vstack([cands(H[j]) for j in tr]); y=[lab(k,tb[j]) for j in tr for k in range(NB)]
    m=LogisticRegression(C=1,max_iter=3000,class_weight='balanced').fit(X,y)
    for j in te: ok[j]=cd(int(np.argmax(m.decision_function(cands(H[j]))))*10+5,tc[j])<=50
print('learned (raga-grouped 5-fold)',ok.mean())

# ---- fifth-support rule (fixed before evaluation, not tuned): top-5 local maxima, maximise h[k]*h[k+70 bins]
def baseline(h):
    pk=[i for i in range(NB) if h[i]>=h[i-1] and h[i]>=h[(i+1)%NB]]
    pk=sorted(pk,key=lambda i:-h[i])[:5]
    return max(pk,key=lambda i:h[i]*h[(i+70)%NB])*10+5
print('fifth-support rule',np.mean([cd(baseline(h),t)<=50 for h,t in zip(H,tc)]))
