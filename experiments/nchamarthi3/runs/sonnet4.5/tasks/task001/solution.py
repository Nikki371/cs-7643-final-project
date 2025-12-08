# 3x3 grid tiling
p=lambda g:[sum(([0]*3if g[i][k]<1else g[j]for k in(0,1,2)),[])for i in(0,1,2)for j in(0,1,2)]
