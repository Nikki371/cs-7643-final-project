def solve(grid):
    rows = len(grid)
    cols = len(grid[0])
    
    # Count lengths of vertical lines (value 5)
    col_lengths = []
    for c in range(cols):
        count = 0
        for r in range(rows):
            if grid[r][c] == 5:
                count += 1
        if count > 0:
            col_lengths.append((count, c))
            
    # Sort by length
    # The mapping seems to be rank-based?
    # Example 0:
    # L=9 -> 1
    # L=8 -> 2
    # L=6 -> 3
    # L=3 -> 4
    # Rank 1 (longest) -> 1
    # Rank 2 -> 2
    # Rank 3 -> 3
    # Rank 4 (shortest) -> 4
    
    # Example 1:
    # L=8 -> 1
    # L=5 -> 2
    # L=4 -> 3
    # L=2 -> 4
    # Again, longest -> 1, next -> 2, etc.
    
    col_lengths.sort(key=lambda x: x[0], reverse=True)
    
    mapping = {}
    for rank, (length, col) in enumerate(col_lengths):
        mapping[col] = rank + 1
        
    res = [[0 for _ in range(cols)] for _ in range(rows)]
    for c in range(cols):
        if c in mapping:
            color = mapping[c]
            for r in range(rows):
                if grid[r][c] == 5:
                    res[r][c] = color
                    
    return res