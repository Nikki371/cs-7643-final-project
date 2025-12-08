def solve(grid):
    rows = len(grid)
    cols = len(grid[0])
    
    res = [[0 for _ in range(cols)] for _ in range(rows)]
    
    # Find centers
    centers = []
    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            val = grid[r][c]
            if val != 0:
                # Check neighbors
                n_vals = [grid[r-1][c], grid[r+1][c], grid[r][c-1], grid[r][c+1]]
                if all(n == n_vals[0] for n in n_vals) and n_vals[0] != 0 and n_vals[0] != val:
                    centers.append((r, c, val, n_vals[0]))
                    
    for r, c, c_center, c_cross in centers:
        # Paint center
        if 0 <= r < rows and 0 <= c < cols:
            res[r][c] = c_center
            
        for k in [1, 2]:
            # Cross (horizontal/vertical) -> c_cross
            for dr, dc in [(-k, 0), (k, 0), (0, -k), (0, k)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    res[nr][nc] = c_cross
                    
            # Diagonals -> c_center
            for dr, dc in [(-k, -k), (-k, k), (k, -k), (k, k)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    res[nr][nc] = c_center
                    
    return res