def solve(grid):
    # Mapping observed from examples:
    # 1 <-> 5
    # 2 <-> 6
    # 3 <-> 4
    # 8 <-> 9
    
    mapping = {
        1: 5, 5: 1,
        2: 6, 6: 2,
        3: 4, 4: 3,
        8: 9, 9: 8
    }
    
    rows = len(grid)
    cols = len(grid[0])
    res = [[0 for _ in range(cols)] for _ in range(rows)]
    
    for r in range(rows):
        for c in range(cols):
            val = grid[r][c]
            res[r][c] = mapping.get(val, val)
            
    return res
