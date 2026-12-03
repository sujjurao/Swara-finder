"""Packs the phrase data + metadata (raga, composition, concert, artist) into ONE small zip you can attach to the chat.
Usage:  py pack_swara_data.py C:\\sg swara_data
  (C:\\sg = the Saraga folder, swara_data = the folder made by saraga_phrase_check.py, in your current folder)
Creates swara_data_packed.zip (about 15-30 MB)."""
import sys, os, csv, json, glob, zipfile
SRC, DATA = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(os.path.join(DATA, 'phrases.csv'), encoding='utf-8')))
meta = {}
for jf in glob.glob(os.path.join(SRC, '**', '*.json'), recursive=True):
    try: d = json.load(open(jf, encoding='utf-8'))
    except Exception: continue
    if not isinstance(d, dict) or 'title' not in d: continue
    rel = os.path.basename(os.path.dirname(os.path.dirname(jf)))
    key = os.path.splitext(os.path.basename(jf))[0]
    g = lambda k: d.get(k) or []
    meta[(key, rel)] = dict(
        raga='|'.join(str(x.get('name', x)) if isinstance(x, dict) else str(x) for x in g('raaga')),
        work='|'.join(x.get('title', '') for x in g('work') if isinstance(x, dict)),
        artist='|'.join(x.get('name', '') for x in g('album_artists') if isinstance(x, dict)),
        release=rel)
out = []
for r in rows:
    m = next((v for (k, rel), v in meta.items() if k == r['recording']), {})
    r.update({k: m.get(k, '') for k in ('raga', 'work', 'artist', 'release')}); out.append(r)
with open(os.path.join(DATA, 'phrases_meta.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print('metadata found for %d of %d phrases' % (sum(1 for r in out if r['work']), len(out)))
with zipfile.ZipFile('swara_data_packed.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(os.path.join(DATA, '**', '*'), recursive=True):
        if os.path.isfile(p): z.write(p, os.path.relpath(p, DATA))
print('wrote swara_data_packed.zip', round(os.path.getsize('swara_data_packed.zip') / 1e6, 1), 'MB')
