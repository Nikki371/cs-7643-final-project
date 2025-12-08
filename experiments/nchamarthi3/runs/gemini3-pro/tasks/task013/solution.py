def solve(grid):
    rows = len(grid)
    cols = len(grid[0])
    
    # Find the two non-zero points
    points = []
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] != 0:
                points.append((r, c, grid[r][c]))
                
    if len(points) != 2:
        return grid # Should not happen
        
    p1, p2 = points[0], points[1]
    
    # Calculate deltas
    dr = abs(p1[0] - p2[0])
    dc = abs(p1[1] - p2[1])
    
    # Calculate steps potential
    steps_r = 0
    if dr > 0:
        min_r = min(p1[0], p2[0])
        steps_r = (rows - 1 - min_r) // dr
        
    steps_c = 0
    if dc > 0:
        min_c = min(p1[1], p2[1])
        steps_c = (cols - 1 - min_c) // dc
        
    # Determine direction
    # Prefer the one with MORE steps.
    fill_rows = False
    if steps_r > steps_c:
        fill_rows = True
    elif steps_c > steps_r:
        fill_rows = False
    else:
        # Tie breaking?
        # If tie, maybe check which delta is smaller? (Tighter pattern)
        # Or which one is zero? (Infinite pattern?)
        if dr == 0: fill_rows = False
        elif dc == 0: fill_rows = True
        else:
            # Default?
            fill_rows = True
            
    res = [[0 for _ in range(cols)] for _ in range(rows)]
    
    if fill_rows:
        # Sort by row
        points.sort(key=lambda x: x[0])
        p_start, p_next = points[0], points[1]
        start_r = p_start[0]
        step = p_next[0] - p_start[0]
        colors = [p_start[2], p_next[2]]
        
        curr_r = start_r
        idx = 0
        while curr_r < rows:
            color = colors[idx % 2]
            for c in range(cols):
                res[curr_r][c] = color
            curr_r += step
            idx += 1
    else:
        # Fill cols
        # Sort by col
        points.sort(key=lambda x: x[1])
        p_start, p_next = points[0], points[1]
        start_c = p_start[1]
        step = p_next[1] - p_start[1]
        colors = [p_start[2], p_next[2]]
        
        curr_c = start_c
        idx = 0
        while curr_c < cols:
            color = colors[idx % 2]
            for r in range(rows):
                res[r][curr_c] = color
            curr_c += step
            idx += 1
            
    return res