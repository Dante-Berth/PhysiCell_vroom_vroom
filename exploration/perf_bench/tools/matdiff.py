import sys, struct, numpy as np
def rd(p):
    b=open(p,'rb').read(); t,m,n,im,nl=struct.unpack('<5i',b[:20]); o=20+nl
    return np.frombuffer(b[o:o+8*m*n],dtype='<f8').reshape(n,m).T
a=rd(sys.argv[1]); b=rd(sys.argv[2]); print('shape',a.shape)
d=(a!=b)&~(np.isnan(a)&np.isnan(b))
print('differing values',d.sum())
for r in range(a.shape[0]):
    if d[r].any():
        rel=np.abs(a[r][d[r]]-b[r][d[r]])/np.maximum(np.abs(a[r][d[r]]),1e-300)
        print(f' row {r}: {d[r].sum()} diffs, max rel {rel.max():.3g}, a range [{a[r].min():.3g},{a[r].max():.3g}], example a={a[r][d[r]][0]!r} b={b[r][d[r]][0]!r}')
