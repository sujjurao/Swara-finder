"""Step 1 for the swara-detection paper: inspect the Saraga Carnatic phrase annotations.
Usage:  python3 saraga_phrase_check.py <path to the unzipped Saraga Carnatic folder> [out_folder]
It looks for  *.mphrases-manual.txt  (start_time flag duration notes),  *.ctonic.txt,  *.pitch-vocal.txt (or *.pitch.txt),
prints statistics (how many phrases, which note letters occur, phrase lengths, notes per second) and writes
out_folder/phrases.csv + out_folder/pitch/<id>.txt (cents-ready pitch of each phrase).  Changes nothing in your folder.
Needs only numpy.
"""
import sys, os, glob, collections, csv, numpy as np
if len(sys.argv) < 2: sys.exit(__doc__)
SRC = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else 'swara_data'
if not os.path.isdir(SRC): sys.exit('FOLDER NOT FOUND: ' + SRC)
os.makedirs(os.path.join(OUT, 'pitch'), exist_ok=True)
files = sorted(glob.glob(os.path.join(SRC, '**', '*.mphrases-manual.txt'), recursive=True))
print('phrase files found:', len(files))
if not files: sys.exit('No *.mphrases-manual.txt found. Is this the Carnatic folder?')
def base(p): return p[:-len('.mphrases-manual.txt')]
rows, chars, lens, nps, skipped = [], collections.Counter(), [], [], collections.Counter()
samples = []
for fi, pf in enumerate(files):
    b = base(pf)
    tp = b + '.ctonic.txt'
    pp = b + '.pitch-vocal.txt' if os.path.exists(b + '.pitch-vocal.txt') else b + '.pitch.txt'
    src = 'vocal' if pp.endswith('pitch-vocal.txt') else 'mix'
    if not os.path.exists(tp) or not os.path.exists(pp): skipped['missing tonic/pitch'] += 1; continue
    try:
        tonic = float(open(tp).read().split()[0]); P = np.loadtxt(pp, ndmin=2, usecols=(0, 1))
    except Exception as e: skipped['unreadable'] += 1; continue
    for li, line in enumerate(open(pf, encoding='utf-8', errors='replace')):
        parts = line.strip().split(None, 3)
        if len(parts) < 4: skipped['bad line'] += 1; continue
        try: st, flag, dur = float(parts[0]), int(float(parts[1])), float(parts[2])
        except ValueError: skipped['bad number'] += 1; continue
        notes = parts[3].strip()
        m = (P[:, 0] >= st) & (P[:, 0] <= st + dur)
        if m.sum() < 20: skipped['no pitch in phrase'] += 1; continue
        pid = 'r%03d_p%03d' % (fi, li)
        np.savetxt(os.path.join(OUT, 'pitch', pid + '.txt'), P[m], fmt='%.4f\t%.2f')
        rows.append((pid, fi, os.path.basename(b), src, tonic, st, dur, flag, notes))
        chars.update(notes); lens.append(len(notes)); nps.append(len(notes) / max(dur, 1e-3))
        if len(samples) < 12: samples.append((dur, notes))
with open(os.path.join(OUT, 'phrases.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['id', 'rec_idx', 'recording', 'pitch_src', 'tonic_hz', 'start_s', 'dur_s', 'flag', 'notes']); w.writerows(rows)
print('phrases kept: %d from %d recordings; skipped: %s' % (len(rows), len({r[1] for r in rows}), dict(skipped)))
print('pitch source: vocal %d, mix %d' % (sum(r[3] == 'vocal' for r in rows), sum(r[3] == 'mix' for r in rows)))
print('note characters (char: count):', dict(sorted(chars.items(), key=lambda x: -x[1])))
if lens:
    print('notes per phrase: min %d median %d max %d' % (min(lens), np.median(lens), max(lens)))
    print('phrase duration (s): min %.1f median %.1f max %.1f' % (min(r[6] for r in rows), np.median([r[6] for r in rows]), max(r[6] for r in rows)))
    print('notes per second: median %.2f' % np.median(nps))
print('sample phrases (duration s, notes):')
for s in samples: print('  %.1f  %s' % s)
print('\nNEXT: send me this output (copy everything above).')
