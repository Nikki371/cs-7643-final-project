# Label columns by appearance
p=lambda g:(lambda c:[[c.get(j,0)if g[i][j]==5else 0for j in range(len(g[0]))]for i in range(len(g))])({c:r+1for r,(c,_)in enumerate(sorted({j:next(i for i in range(len(g))if g[i][j]==5)for j in range(len(g[0]))if any(g[i][j]==5for i in range(len(g)))}.items(),key=lambda x:x[1]))})
