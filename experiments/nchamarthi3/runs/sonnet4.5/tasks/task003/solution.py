# Append middle rows, map 1->2
p=lambda g:[[2if c else 0for c in r]for r in g+g[len(g)//2-1:len(g)//2+2]]
