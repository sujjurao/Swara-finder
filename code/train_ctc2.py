import sys,time,json,numpy as np,torch,torch.nn as nn
from scipy.signal import medfilt
from sklearn.model_selection import GroupKFold
from common import load_rows
torch.set_num_threads(1)
rows=load_rows()
for r in rows: r['artist']=r['artist'].split(' - ')[0]
L='srgmpdn';ci={c:i+1 for i,c in enumerate(L)}
STR=10
def feats(r,mode,aug=None):
    f0=r['f0'];t=float(r['tonic_hz'])
    if aug is not None:
        sf=aug.uniform(0.8,1.25);n=max(20,int(len(f0)*sf));f0=f0[np.minimum((np.arange(n)/sf).astype(int),len(f0)-1)];t=t*2**(aug.uniform(-40,40)/1200)
    f=medfilt(f0[::STR],5);v=f>50
    c=np.zeros(len(f));c[v]=(1200*np.log2(f[v]/t))%1200
    if mode=='cont':
        a=2*np.pi*c/1200;dc=np.zeros(len(f));dc[1:]=((np.diff(c)+600)%1200-600)/100.0
        dc[~v]=0;dc[1:][~v[:-1]]=0
        X=np.stack([v*np.sin(a),v*np.cos(a),v.astype(float),np.clip(dc,-3,3)/3],1)
    else:
        s=np.round(c/100).astype(int)%12;X=np.zeros((len(f),13));X[np.arange(len(f)),s]=v;X[:,12]=v
    src=np.full((len(f),1),1.0 if r['pitch_src']=='vocal' else 0.0)
    return np.concatenate([X,src],1).astype(np.float32)
class M(nn.Module):
    def __init__(s,d,h=64):
        super().__init__();s.g=nn.GRU(d,h,2,batch_first=True,bidirectional=True,dropout=0.2);s.o=nn.Linear(2*h,len(L)+1)
    def forward(s,x): return s.o(s.g(x)[0]).log_softmax(-1)
def pad(xs):
    T=max(len(x) for x in xs);out=np.zeros((len(xs),T,xs[0].shape[1]),np.float32)
    for i,x in enumerate(xs): out[i,:len(x)]=x
    return torch.tensor(out),torch.tensor([len(x) for x in xs])
def lev(a,b):
    dp=list(range(len(b)+1))
    for i in range(1,len(a)+1):
        prev=dp[0];dp[0]=i
        for j in range(1,len(b)+1):
            cur=dp[j];dp[j]=min(dp[j]+1,dp[j-1]+1,prev+(a[i-1]!=b[j-1]));prev=cur
    return dp[len(b)]
def greedy(lp,T):
    p=lp[:T].argmax(-1).tolist();out=[];prev=0
    for k in p:
        if k!=prev and k!=0: out.append(L[k-1])
        prev=k
    return ''.join(out)
def run(mode,groups,k,epochs,seed):
    torch.manual_seed(seed);np.random.seed(seed);AUG=np.random.default_rng(seed+100)
    X=[feats(r,mode) for r in rows];Y=[r['notes'] for r in rows]
    g=np.array([groups(r) for r in rows]);pred=[None]*len(rows)
    for tr,te in GroupKFold(k).split(X,groups=g):
        m=M(X[0].shape[1]);opt=torch.optim.Adam(m.parameters(),3e-3,weight_decay=1e-4);ctc=nn.CTCLoss(zero_infinity=True)
        for ep in range(epochs):
            m.train();perm=np.random.permutation(tr)
            for b in range(0,len(perm),32):
                ix=perm[b:b+32];x,xl=pad([feats(rows[i],mode,AUG) for i in ix]);tg=[torch.tensor([ci[c] for c in Y[i]]) for i in ix]
                lp=m(x);loss=ctc(lp.transpose(0,1),torch.cat(tg),xl,torch.tensor([len(t) for t in tg]))
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        m.eval()
        with torch.no_grad():
            for b in range(0,len(te),64):
                ix=te[b:b+64];x,xl=pad([X[i] for i in ix]);lp=m(x)
                for k_,i in enumerate(ix): pred[i]=greedy(lp[k_],int(xl[k_]))
    res={}
    for s in ('vocal','mix','all'):
        idx=[i for i,r in enumerate(rows) if s=='all' or r['pitch_src']==s]
        E=sum(lev(pred[i],Y[i]) for i in idx);N=sum(len(Y[i]) for i in idx);ex=sum(pred[i]==Y[i] for i in idx)
        res[s]=dict(SER=100*E/N,exact=100*ex/len(idx),n=len(idx))
    return res
if __name__=='__main__':
    mode=sys.argv[1];gk=sys.argv[2];epochs=int(sys.argv[3]);seed=int(sys.argv[4]) if len(sys.argv)>4 else 0
    groups=(lambda r:r['work']) if gk=='work' else (lambda r:r['artist'])
    k=5 if gk=='work' else 4
    t=time.time();res=run(mode,groups,k,epochs,seed);res['sec']=round(time.time()-t)
    print(mode,gk,epochs,seed,json.dumps(res))
