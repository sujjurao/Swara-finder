"""Viterbi swara decoder (Section III-K). Run from the folder with data/ and common.py; needs run_rule_lrn.py's helpers (ed, est, LRN).
States: 12 semitone positions + gap. sigma, lambda and minimum duration are chosen on training folds only."""
import numpy as np
from scipy.signal import medfilt
ST=5; STEP=0.0044*ST; CEN=np.arange(12)*100.0
def emis(r,ton,sig):
    f=medfilt(r['f0'][::ST],5); v=f>50; c=np.zeros(len(f)); c[v]=(1200*np.log2(f[v]/ton))%1200
    d=np.abs(c[:,None]-CEN[None]); d=np.minimum(d,1200-d); d=np.minimum(d,300)
    E=np.zeros((len(f),13)); E[:,:12]=d**2/(2*sig**2); E[~v,:12]=6.0; E[v,12]=6.0
    return E
def viterbi(E,lam):
    T=len(E); tr=np.full((13,13),lam); np.fill_diagonal(tr,0.0)
    cost=E[0].copy(); bp=np.zeros((T,13),np.int8)
    for t in range(1,T):
        cand=cost[:,None]+tr; bp[t]=cand.argmin(0); cost=cand.min(0)+E[t]
    s=int(cost.argmin()); path=[s]
    for t in range(T-1,0,-1): s=int(bp[t,s]); path.append(s)
    return path[::-1]
def segs_from(path,mindur):
    out=[];i=0
    while i<len(path):
        j=i
        while j<len(path) and path[j]==path[i]: j+=1
        if path[i]<12 and (j-i)*STEP*1000>=mindur and (not out or out[-1]!=path[i]): out.append(path[i])
        i=j
    return out
# grid: sigma in {50,80,120}, lambda in {3,8,20,50}, min duration in {40,80,120,160,240} ms
