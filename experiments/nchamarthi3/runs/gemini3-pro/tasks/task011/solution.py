def solve(grid):
    rows = len(grid)
    cols = len(grid[0])
    
    # Find separators (color 5)
    row_seps = []
    for r in range(rows):
        if all(grid[r][c] == 5 for c in range(cols)):
            row_seps.append(r)
    col_seps = []
    for c in range(cols):
        if all(grid[r][c] == 5 for r in range(rows)):
            col_seps.append(c)
            
    r_bounds = [-1] + row_seps + [rows]
    c_bounds = [-1] + col_seps + [cols]
    
    # Identify 3x3 cells
    cells = []
    for r in range(3):
        row_cells = []
        for c in range(3):
            r0, r1 = r_bounds[r]+1, r_bounds[r+1]
            c0, c1 = c_bounds[c]+1, c_bounds[c+1]
            # Extract cell content
            content = []
            pixels = []
            for i in range(r0, r1):
                row_data = []
                for j in range(c0, c1):
                    v = grid[i][j]
                    row_data.append(v)
                    if v != 0:
                        # Store relative pos inside cell
                        pixels.append((i-r0, j-c0, v))
                content.append(row_data)
            
            row_cells.append({
                'pixels': pixels,
                'r_range': (r0, r1),
                'c_range': (c0, c1)
            })
        cells.append(row_cells)
        
    # Find Key Cell (min number of pixels)
    all_cells_flat = [c for row in cells for c in row]
    key_cell = min(all_cells_flat, key=lambda c: len(c['pixels']))
    
    # Construct result
    res = [[0 for _ in range(cols)] for _ in range(rows)]
    
    # Fill separators
    for r in row_seps:
        for c in range(cols):
            res[r][c] = 5
    for c in col_seps:
        for r in range(rows):
            res[r][c] = 5
            
    # Fill cells based on key cell mapping
    # Key cell pixel at (pr, pc) with color V means Cell (pr, pc) should be filled with V
    
    # Map (pr, pc) -> V
    mapping = {}
    for pr, pc, v in key_cell['pixels']:
        mapping[(pr, pc)] = v
        
    for r in range(3):
        for c in range(3):
            target_color = mapping.get((r, c), 0)
            
            cell = cells[r][c]
            r0, r1 = cell['r_range']
            c0, c1 = cell['c_range']
            
            for i in range(r0, r1):
                for j in range(c0, c1):
                    res[i][j] = target_color
                    
    return res