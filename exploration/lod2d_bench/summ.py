import json, sys, statistics as st
S = sys.argv[1]
for cfg in ["disc", "influx"]:
    w = {v: [] for v in ["old", "new", "recip"]}; rets = {v: [] for v in w}
    for seed in range(1, 6):
        r = {v: json.load(open(f"{S}/results/episodes/{cfg}_{v}_s{seed}.json"))[0] for v in w}
        for v in w: w[v].append(r[v]["wall"] / r[v]["steps"] * 1000); rets[v].append(r[v]["ret"])
        same = r["old"]["hashes"] == r["new"]["hashes"]
        d = [i for i, (a, b) in enumerate(zip(r["old"]["hashes"], r["recip"]["hashes"])) if a != b]
        print(f"{cfg} seed {seed}: steps {r['old']['steps']}/{r['new']['steps']}/{r['recip']['steps']}  old==new all {len(r['old']['hashes'])} hashes: {same}  "
              f"recip first diff at step {d[0] if d else None}, return old {r['old']['ret']:.3f} new {r['new']['ret']:.3f} recip {r['recip']['ret']:.3f}")
    for v in w: print(f"  {cfg} {v:5s} ms/gym-step mean {st.mean(w[v]):.1f} sd {st.stdev(w[v]):.1f}  speedup vs old {st.mean(w['old'])/st.mean(w[v]):.2f}x")
