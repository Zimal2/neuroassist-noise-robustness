"""Audit NMT-Events: EDF headers + event CSV parsing/label coverage (read-only)."""
import glob, collections, sys
import mne, pandas as pd
mne.set_log_level('ERROR')
D = '/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events_new/NMT_events/'
CH = ['FP1','FP2','F3','F4','C3','C4','P3','P4','O1','O2','F7','F8','T3','T4','T5','T6','FZ','PZ','CZ']

sf = collections.defaultdict(list); chbad = []; dur = []
for f in sorted(glob.glob(D + 'abnormal/*.edf') + glob.glob(D + 'normal/*.edf')):
    r = mne.io.read_raw_edf(f, preload=False, exclude=['A1', 'A2'])
    sf[r.info['sfreq']].append(f.split('/')[-2] + '/' + f.split('/')[-1])
    if r.ch_names[:19] != CH: chbad.append((f, r.ch_names))
    dur.append(r.times[-1] / 60)
print({k: len(v) for k, v in sf.items()})
for k, v in sf.items():
    if k != 200.0: print('  sfreq', k, v)
print('channel order problems:', chbad)
print('duration min: mean %.1f min %.1f max %.1f' % (sum(dur)/len(dur), min(dur), max(dur)))

def t2s(t):
    p = [int(x) for x in str(t).strip().split(':')]
    p += [0] * (4 - len(p))
    return p[0]*3600 + p[1]*60 + p[2] + p[3]/1000

comments = collections.Counter(); probs = []
for f in sorted(glob.glob(D + 'csv/*.csv')):
    c = pd.read_csv(f)
    off = t2s(c['File Start'][0])
    for i, row in c.iterrows():
        comments[repr(row['Comment'])] += 1
        try:
            b, e = t2s(row['Start time']) - off, t2s(row['End time']) - off
            if b < 0 or e < b: probs.append((f.split('/')[-1], i, row['Start time'], row['End time'], 'neg/inverted'))
        except Exception as ex:
            probs.append((f.split('/')[-1], i, row['Start time'], row['End time'], repr(ex)[:40]))
print('time problems (%d):' % len(probs)); [print('  ', p) for p in probs[:30]]
print('raw comments:'); [print('  %5d %s' % (v, k)) for k, v in comments.most_common()]
