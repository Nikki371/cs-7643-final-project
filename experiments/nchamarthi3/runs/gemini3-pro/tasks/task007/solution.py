def solve(grid):
    rows = len(grid)
    cols = len(grid[0])
    
    # Collect constraints: (r+c) -> v
    constraints = {}
    for r in range(rows):
        for c in range(cols):
            v = grid[r][c]
            if v != 0:
                s = r + c
                if s in constraints and constraints[s] != v:
                    # Contradiction in basic assumption
                    return grid # Should not happen for this task type
                constraints[s] = v
                
    if not constraints:
        return grid

    # Find period L
    # Try L from 1 to max possible (e.g. rows+cols)
    # Prefer smaller L, but L must result in a fully filled pattern
    
    found_pattern = None
    
    for L in range(1, rows + cols + 2):
        pattern = [None] * L
        possible = True
        for s, v in constraints.items():
            rem = s % L
            if pattern[rem] is None:
                pattern[rem] = v
            elif pattern[rem] != v:
                possible = False
                break
        
        if possible:
            # Check if pattern is complete
            if any(x is None for x in pattern):
                # Maybe we can infer?
                # For now, require complete pattern
                continue
            
            found_pattern = pattern
            break
            
    if found_pattern:
        L = len(found_pattern)
        res = [[0 for _ in range(cols)] for _ in range(rows)]
        for r in range(rows):
            for c in range(cols):
                res[r][c] = found_pattern[(r + c) % L]
        return res
        
    return grid