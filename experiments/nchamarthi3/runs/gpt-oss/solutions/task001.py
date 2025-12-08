def p(g):
    n = len(g)
    result = [[0]*3*n for _ in range(3*n)]
    for i in range(n):
        for j in range(n):
            val = g[i][j]
            for di in range(3):
                for dj in range(3):
                    if (i + j) % 2 == 0 and (di == 1 and dj == 1):
                        result[3*i + di][3*j + dj] = 0
                    else:
                        result[3*i + di][3*j + dj] = val
    return result