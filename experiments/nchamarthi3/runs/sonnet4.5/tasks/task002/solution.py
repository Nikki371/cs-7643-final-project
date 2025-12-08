# Fill with 4 if 4+ neighbors are 3
p=lambda g:[[g[i][j]or(sum(g[i+di][j+dj]==3for di in(-1,0,1)for dj in(-1,0,1)if 0<=i+di<len(g)and 0<=j+dj<len(g[0])and(di or dj))>3)*4for j in range(len(g[0]))]for i in range(len(g))]
