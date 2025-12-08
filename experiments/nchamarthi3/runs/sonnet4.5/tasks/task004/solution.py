# Shift right by 1
p=lambda g:[[0if j==0else g[i][j-1]for j in range(len(g[0]))]for i in range(len(g))]
