import json,glob,statistics as st,sys
d=sys.argv[1] if len(sys.argv)>1 else 'res'
for c in ['disc','influx']:
    rows=[]
    for s in range(1,6):
        try: b=json.load(open(f'{d}/{c}_base_s{s}.json'))[0]; n=json.load(open(f'{d}/{c}_new_s{s}.json'))[0]
        except Exception: continue
        same=b['hashes']==n['hashes']
        rows.append((s,b['steps'],same,1000*b['wall']/b['steps'],1000*n['wall']/n['steps'],b['ret']))
    if not rows: continue
    print(c)
    for r in rows: print(f"  seed {r[0]}: steps {r[1]}, identical hashes {r[2]}, ms/step base {r[3]:.1f} new {r[4]:.1f} ({r[3]/r[4]:.2f}x), return {r[5]:.2f}")
    mb=[r[3] for r in rows]; mn=[r[4] for r in rows]
    print(f"  mean ms/step base {st.mean(mb):.1f}±{st.stdev(mb) if len(mb)>1 else 0:.1f}  new {st.mean(mn):.1f}±{st.stdev(mn) if len(mn)>1 else 0:.1f}  speedup {st.mean(mb)/st.mean(mn):.3f}x  all identical: {all(r[2] for r in rows)}")
