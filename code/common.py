import csv,glob,json,os,numpy as np
D='data/'
def load_rows():
    rows=list(csv.DictReader(open(D+'phrases_meta.csv',encoding='utf-8')))
    rows=[r for r in rows if set(r['notes'])<=set('srgmpdn')]
    meta={}
    for jf in glob.glob('/tmp/sg/dataset/carnatic/**/*.json',recursive=True):
        try: d=json.load(open(jf,encoding='utf-8'))
        except Exception: continue
        if not isinstance(d,dict) or 'title' not in d: continue
        key=os.path.splitext(os.path.basename(jf))[0]
        meta.setdefault(key,dict(work='|'.join(w.get('title','') for w in d.get('work',[])) or d['title'],artist='|'.join(a.get('name','') for a in d.get('album_artists',[]))))
    src=collections=None
    n_packed=n_clone=n_rec=0
    for r in rows:
        if r['work']: n_packed+=1
        elif r['recording'] in meta: r['work']=meta[r['recording']]['work'];r['artist']=meta[r['recording']]['artist'];n_clone+=1
        else: r['work']=r['recording'];n_rec+=1
        if not r['artist']:
            r['artist']=meta.get(r['recording'],{}).get('artist') or r['recording']
        r['f0']=np.loadtxt(D+'pitch/'+r['id']+'.txt',ndmin=2)[:,1]
    print('metadata: packed %d, clone %d, fallback recording name %d'%(n_packed,n_clone,n_rec))
    return rows
