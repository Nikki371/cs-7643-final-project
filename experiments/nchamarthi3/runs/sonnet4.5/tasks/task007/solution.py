# Diagonal 3-color pattern
p=lambda g:(lambda d,c,m:[[c[(i+j-m)%3]for j in range(7)]for i in range(7)])(sorted({i+j:g[i][j]for i in range(7)for j in range(7)if g[i][j]}.items()),[v for k,v in sorted({i+j:g[i][j]for i in range(7)for j in range(7)if g[i][j]}.items())[:3]],min(k for k in{i+j:g[i][j]for i in range(7)for j in range(7)if g[i][j]}))
