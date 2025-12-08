def solve(grid):
    rows = len(grid)
    cols = len(grid[0])
    
    # Find Anchor (Color 8)
    anchor_pixels = []
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 8:
                anchor_pixels.append((r, c))
                
    if not anchor_pixels:
        return grid
        
    a_rs = [p[0] for p in anchor_pixels]
    a_cs = [p[1] for p in anchor_pixels]
    a_min_r, a_max_r = min(a_rs), max(a_rs)
    a_min_c, a_max_c = min(a_cs), max(a_cs)
    
    # Find Movers (Connected components of other colors)
    visited = set()
    movers = []
    for r in range(rows):
        for c in range(cols):
            v = grid[r][c]
            if v != 0 and v != 8 and (r, c) not in visited:
                # BFS
                q = [(r, c)]
                visited.add((r, c))
                pixels = []
                while q:
                    curr_r, curr_c = q.pop(0)
                    pixels.append((curr_r, curr_c))
                    for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                        nr, nc = curr_r + dr, curr_c + dc
                        if 0 <= nr < rows and 0 <= nc < cols and \
                           grid[nr][nc] == v and (nr, nc) not in visited:
                            visited.add((nr, nc))
                            q.append((nr, nc))
                            
                m_rs = [p[0] for p in pixels]
                m_cs = [p[1] for p in pixels]
                movers.append({
                    'color': v,
                    'pixels': pixels,
                    'min_r': min(m_rs), 'max_r': max(m_rs),
                    'min_c': min(m_cs), 'max_c': max(m_cs)
                })
                
    # Construct new grid
    new_grid = [[0 for _ in range(cols)] for _ in range(rows)]
    
    # Place Anchor
    for r, c in anchor_pixels:
        new_grid[r][c] = 8
        
    # Place Movers
    for m in movers:
        # Check overlap
        x_overlap = not (m['max_c'] < a_min_c or m['min_c'] > a_max_c)
        y_overlap = not (m['max_r'] < a_min_r or m['min_r'] > a_max_r)
        
        d_r, d_c = 0, 0
        
        # Determine shifts needed to touch
        # Vertical shift
        shift_y = 0
        if m['max_r'] < a_min_r: # Above
            shift_y = (a_min_r - 1) - m['max_r']
        elif m['min_r'] > a_max_r: # Below
            shift_y = (a_max_r + 1) - m['min_r']
            
        # Horizontal shift
        shift_x = 0
        if m['max_c'] < a_min_c: # Left
            shift_x = (a_min_c - 1) - m['max_c']
        elif m['min_c'] > a_max_c: # Right
            shift_x = (a_max_c + 1) - m['min_c']
            
        if x_overlap:
            # Move Y
            d_r = shift_y
        elif y_overlap:
            # Move X
            d_c = shift_x
        else:
            # Diagonal case (No overlap in either)
            # Move BOTH to touch corner-to-corner?
            # Or prioritize one?
            # If we move Y, do we get X overlap? No.
            # So if we assume the task wants the object to touch the anchor,
            # and it's diagonal, it must move diagonally.
            d_r = shift_y
            d_c = shift_x
                
        # Apply shift
        for r, c in m['pixels']:
            nr, nc = r + d_r, c + d_c
            if 0 <= nr < rows and 0 <= nc < cols:
                new_grid[nr][nc] = m['color']
                
    return new_grid
