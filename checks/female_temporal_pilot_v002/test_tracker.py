import sys, numpy as np
sys.path.insert(0, sys.argv[1])
import pilot as p
p.START, p.STOP = 0, 600
det = {}
def add(f, x, y, s): 
    pos, sc = det.get(f, (np.empty((0,2)), np.empty(0)))
    det[f] = (np.vstack([pos, [x, y]]), np.append(sc, s))
# A: walking crab, mostly low score (0.08) after a 0.3 start; 5-frame gap at 50-54
for f in range(0, 200):
    if 50 <= f < 55: continue
    add(f, 1000 + f*1.0, 500, 0.3 if f < 3 else 0.08)
# B: crab at burrow (2000,2000): visible 0-99, gone 100-249 (150 frames), back 250-400
for f in list(range(0,100)) + list(range(250,400)):
    add(f, 2000 + (f % 3), 2000, 0.5)
# C: junk that never reaches 0.2
for f in range(0, 600): add(f, 3000, 3000, 0.1)
# D: crab with a 40-frame gap NOT at a burrow -> must split into 2 tracks
for f in list(range(0,100)) + list(range(140,200)): add(f, 4000, 1000, 0.5)
burrows = np.array([[2000., 2000.]])
tr = p.track(det, burrows, True)
for t in tr:
    pts = p.track_points(t)
    print(t['id'], 'start', t['frames'][0], 'end', t['frames'][-1], 'n_real', len(t['frames']),
          'interp', sum(r[4]=='interp' for r in pts), 'burrow_gaps', t['burrow_gaps'], 'pos0', np.round(t['pos'][0]))
ids = {tuple(np.round(t['pos'][0])) : t for t in tr}
assert len(tr) == 4, len(tr)                       # A, B (one track across burrow gap), D x2; no C
a = [t for t in tr if t['pos'][0][1] == 500][0]
assert a['frames'][-1] == 199 and len(a['frames']) == 195
assert sum(r[4]=='interp' for r in p.track_points(a)) == 5
b = [t for t in tr if t['pos'][0][1] == 2000][0]
assert b['frames'][-1] == 399 and b['burrow_gaps'] == 1
assert sum(r[4]=='interp' for r in p.track_points(b)) == 0
assert not any(t['pos'][0][0] == 3000 for t in tr)
assert len([t for t in tr if t['pos'][0][0] == 4000]) == 2
# same without burrows -> B splits
tr2 = p.track(det, burrows, False)
assert len([t for t in tr2 if t['pos'][0][1] == 2000]) == 2
print('ALL TRACKER TESTS PASSED')
