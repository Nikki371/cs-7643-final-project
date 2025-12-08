def solve(grid):
    # Rotate 180 degrees
    # Reverse rows, then reverse each row (or reverse cols)
    
    rows = len(grid)
    cols = len(grid[0])
    
    # Reverse list of rows
    res = grid[::-1]
    
    # Reverse each row content
    res = [row[::-1] for row in res]
    
    return res
