import sys, collections, subprocess, bisect
samp, maps, binary = sys.argv[1], sys.argv[2], sys.argv[3]
regions=[]
for l in open(maps):
    p=l.split()
    if len(p)<6: continue
    a,b=[int(x,16) for x in p[0].split('-')]; regions.append((a,b,int(p[2],16),p[5]))
stacks=[[int(x,16) for x in l.split()] for l in open(samp)]
bname=binary.split('/')[-1]
def loc(addr):
    for a,b,off,path in regions:
        if a<=addr<b: return path, addr-a+off
    return '?',0
# collect binary addrs (for return addresses subtract 1)
baddr=set(); libsyms={}
res={}
for st in stacks:
    for k,ad in enumerate(st):
        path,o=loc(ad)
        if path.endswith(bname): baddr.add(o if k==0 else o-1)
addrs=sorted(baddr)
out=subprocess.run(['addr2line','-a','-f','-C','-e',binary]+[hex(a) for a in addrs],capture_output=True,text=True).stdout.split('\n')
for i in range(0,len(out)-2,3):
    res[int(out[i],16)]=out[i+1]
def fn(k,ad):
    path,o=loc(ad)
    if path.endswith(bname): return res.get(o if k==0 else o-1,'?')
    return '['+path.split('/')[-1]+']'
def short(s): 
    s=s.replace('std::__cxx11::','').replace('std::','')
    return s[:90]
tot=len(stacks)
incl=collections.Counter(); callers=collections.defaultdict(collections.Counter)
targets=sys.argv[4].split(',') if len(sys.argv)>4 else ['[libc','Hashtable','_Map_base']
for st in stacks:
    names=[fn(k,a) for k,a in enumerate(st)]
    for nm in set(names): incl[short(nm)]+=1
    leaf=names[0]
    for t in targets:
        if t in leaf:
            # first caller not matching any target/std
            for nm in names[1:]:
                if not any(x in nm for x in ['[lib','std::','__gnu','operator new','Hashtable','_Map_base']):
                    callers[t][short(nm)]+=1; break
print('samples',tot)
print('--- inclusive')
for k,v in incl.most_common(40): print(f'{100*v/tot:5.1f}% {k}')
for t,c in callers.items():
    print('--- callers of leaf matching',t, sum(c.values()))
    for k,v in c.most_common(10): print(f'   {100*v/tot:5.1f}% {k}')
