"""One physigym run: python drive.py EXT_DIR XML SEED N_EPISODES OUT_JSON
Seeded random actions; records a hash per step of (obs, reward, term, trunc) and step-loop wall time."""
import sys, os, json, time, hashlib
ext, xml, seed, n_ep, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sys.path.insert(0, ext)
import numpy as np, gymnasium, physigym
from extending import physicell
assert physicell.__file__.startswith(ext), physicell.__file__
def h(x, m):
    if isinstance(x, dict):
        for k in sorted(x): m.update(k.encode()); h(x[k], m)
    else:
        a = np.ascontiguousarray(np.asarray(x, dtype=np.float64)); m.update(a.tobytes())
env = gymnasium.make("physigym/ModelPhysiCellEnv-v0", settingxml=xml, verbose=False)
env.action_space.seed(seed)
res = []
for ep in range(n_ep):
    obs, info = env.reset(seed=seed + ep)
    m = hashlib.sha256(); h(obs, m); hashes = [m.hexdigest()[:16]]
    rewards = []; t0 = time.perf_counter(); n = 0
    while True:
        obs, r, term, trunc, info = env.step(env.action_space.sample()); n += 1
        m = hashlib.sha256(); h(obs, m); h([r, term, trunc], m); hashes.append(m.hexdigest()[:16]); rewards.append(float(r))
        if term or trunc: break
    res.append(dict(seed=seed + ep, steps=n, wall=time.perf_counter() - t0, ret=sum(rewards), hashes=hashes))
env.close()
json.dump(res, open(out, "w"))
print(out, [(e["steps"], round(e["wall"], 2)) for e in res])
