def solve(grid):
    rows = len(grid)
    cols = len(grid[0])
    
    visited = set()
    shapes = []
    for r in range(rows):
        for c in range(cols):
            v = grid[r][c]
            if v != 0 and (r, c) not in visited:
                q = [(r, c)]
                visited.add((r, c))
                shape_pixels = []
                while q:
                    curr_r, curr_c = q.pop(0)
                    shape_pixels.append((curr_r, curr_c))
                    for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                        nr, nc = curr_r + dr, curr_c + dc
                        if 0 <= nr < rows and 0 <= nc < cols and \
                           grid[nr][nc] == v and (nr, nc) not in visited:
                            visited.add((nr, nc))
                            q.append((nr, nc))
                
                rs = [p[0] for p in shape_pixels]
                cs = [p[1] for p in shape_pixels]
                h = max(rs) - min(rs) + 1
                w = max(cs) - min(cs) + 1
                shapes.append({
                    'color': v,
                    'pixels': shape_pixels,
                    'h': h, 'w': w,
                    'min_r': min(rs), 'min_c': min(cs),
                    'center_r': (min(rs) + max(rs)) / 2,
                    'center_c': (min(cs) + max(cs)) / 2,
                    'area': len(shape_pixels)
                })

    if not shapes:
        return grid

    # Group by Color
    color_groups = {}
    for s in shapes:
        c = s['color']
        if c not in color_groups:
            color_groups[c] = []
        color_groups[c].append(s)
        
    # Identify Reference Color (Max Total Area)
    ref_color = max(color_groups.keys(), key=lambda c: sum(s['area'] for s in color_groups[c]))
    
    # Merge Ref Shapes
    ref_pixels = []
    for s in color_groups[ref_color]:
        ref_pixels.extend(s['pixels'])
    
    rs = [p[0] for p in ref_pixels]
    cs = [p[1] for p in ref_pixels]
    min_r, max_r = min(rs), max(rs)
    min_c, max_c = min(cs), max(cs)
    h = max_r - min_r + 1
    w = max_c - min_c + 1
    ref_center_r = (min_r + max_r) / 2
    ref_center_c = (min_c + max_c) / 2
    
    pattern_offsets = []
    for r, c in ref_pixels:
        pattern_offsets.append((r - min_r, c - min_c))
        
    step_r = h + 1
    step_c = w + 1
    
    new_grid = [[0 for _ in range(cols)] for _ in range(rows)]
    
    # Place Reference
    for r, c in ref_pixels:
        new_grid[r][c] = ref_color
        
    for shape in shapes:
        if shape['color'] == ref_color:
            continue
            
        c = shape['color']
        dist_r = shape['center_r'] - ref_center_r
        dist_c = shape['center_c'] - ref_center_c
        
        k_r = round(dist_r / step_r)
        k_c = round(dist_c / step_c)
        
        curr_r = min_r + k_r * step_r
        curr_c = min_c + k_c * step_c
        
        dr = 1 if k_r > 0 else (-1 if k_r < 0 else 0)
        dc = 1 if k_c > 0 else (-1 if k_c < 0 else 0)
        
        loop_count = 0
        while -h < curr_r < rows and -w < curr_c < cols:
            placed_any = False
            for pr, pc in pattern_offsets:
                nr, nc = curr_r + pr, curr_c + pc
                if 0 <= nr < rows and 0 <= nc < cols:
                    new_grid[nr][nc] = c
                    placed_any = True
            
            if dr == 0 and dc == 0:
                break 
                
            curr_r += dr * step_r
            curr_c += dc * step_c
            loop_count += 1
            if loop_count > 100: break 
            
    return new_grid