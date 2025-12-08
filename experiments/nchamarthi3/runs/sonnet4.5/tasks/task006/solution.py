# XOR left/right halves
p=lambda g:[[2if g[i][j]and g[i][j]==g[i][6-j]else 0for j in range(3)]for i in range(len(g))]
