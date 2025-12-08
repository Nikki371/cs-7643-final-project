def solve(g):
    h, w = len(g), len(g[0])
    out = {(r,c) for r in range(h) for c in range(w) if (r==0 or r==h-1 or c==0 or c==w-1) and g[r][c]==0}
    while True:
        new = {(nr,nc) for r,c in out for nr,nc in ((r+1,c),(r-1,c),(r,c+1),(r,c-1)) if 0<=nr<h and 0<=nc<w and g[nr][nc]==0 and (nr,nc) not in out}
        if not new: break
        out |= new
    return [[4 if x==0 and (r,c) not in out else x for c,x in enumerate(row)] for r,row in enumerate(g)]