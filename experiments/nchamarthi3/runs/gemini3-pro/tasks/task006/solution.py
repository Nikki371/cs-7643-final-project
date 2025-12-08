def solve(grid):
    # Find separator column
    rows = len(grid)
    cols = len(grid[0])
    sep_col = -1
    for c in range(cols):
        is_sep = True
        for r in range(rows):
            if grid[r][c] != 5:
                is_sep = False
                break
        if is_sep:
            sep_col = c
            break
            
    if sep_col == -1:
        return grid # Should not happen based on examples
        
    # Extract left and right
    left = [row[:sep_col] for row in grid]
    right = [row[sep_col+1:] for row in grid]
    
    h = rows
    w = sep_col # Assuming symmetric
    
    res = [[0 for _ in range(w)] for _ in range(h)]
    
    for r in range(h):
        for c in range(w):
            if left[r][c] == 1 and right[r][c] == 1:
                res[r][c] = 2
            else:
                res[r][c] = 0
                
    return res