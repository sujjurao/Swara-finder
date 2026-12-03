"""Download ONLY what the swara study needs from the 14.4 GB Saraga Carnatic zip (not the whole zip).
Usage:  py -m pip install remotezip requests
        py fetch_saraga_pitch.py C:\\sg
For every recording that has a manual phrase annotation (about 117) it fetches: the phrase file, the tonic file and the
pitch file (vocal-only pitch if it exists, otherwise the mix pitch).  If the connection drops it reconnects and carries on;
files already downloaded are skipped, so you can simply run the same command again.
Then run:  py saraga_phrase_check.py C:\\sg
"""
import sys, os, re, time
from remotezip import RemoteZip
URL = 'https://zenodo.org/records/4301737/files/saraga1.5_carnatic.zip?download=1'
OUT = sys.argv[1] if len(sys.argv) > 1 else 'saraga_small'
if len(sys.argv) > 2: URL = sys.argv[2]            # (for testing)

def plan():
    with RemoteZip(URL) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
    by = {}
    for i in infos:
        m = re.match(r'(.*)\.(mphrases-manual\.txt|ctonic\.txt|pitch-vocal\.txt|pitch\.txt)$', i.filename)
        if m: by.setdefault(m.group(1), {})[m.group(2)] = i.filename
    want = []
    for b, d in by.items():
        if 'mphrases-manual.txt' not in d or 'ctonic.txt' not in d: continue
        want += [d['mphrases-manual.txt'], d['ctonic.txt'], d.get('pitch-vocal.txt') or d.get('pitch.txt')]
    want = [w for w in want if w]
    size = {i.filename: i.file_size for i in infos}
    return want, size

def done(name, size): 
    p = os.path.join(OUT, name); return os.path.exists(p) and os.path.getsize(p) == size[name]

for attempt in range(1, 41):
    try:
        want, size = plan()
        todo = [w for w in want if not done(w, size)]
        print('recordings with phrases: %d   files: %d   to fetch: %d   size to fetch: %.0f MB' % (len(want) // 3, len(want), len(todo), sum(size[w] for w in todo) / 1e6))
        if not todo: break
        with RemoteZip(URL) as z:
            for k, w in enumerate(todo, 1):
                z.extract(w, OUT)
                if k % 10 == 0 or k == len(todo): print('  %d / %d' % (k, len(todo)), flush=True)
        break
    except Exception as e:
        print('connection problem (%s: %s) - retrying in 5 s [attempt %d/40]' % (type(e).__name__, str(e)[:80], attempt), flush=True)
        time.sleep(5)
else:
    sys.exit('Could not finish. Run the same command again, or try a different network (mobile hotspot).')
print('done ->', OUT)
