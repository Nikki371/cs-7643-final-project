def solve(grid):
    rows = len(grid)
    cols = len(grid[0])
    
    cell_h, cell_w = 2, 2
    sep_h, sep_w = 1, 1
    
    n_rows = (rows + sep_h) // (cell_h + sep_h)
    n_cols = (cols + sep_w) // (cell_w + sep_w)
    
    # Detect separator color
    sep_r_idx = cell_h
    sep_c_idx = cell_w
    
    sep_color = 0
    if sep_r_idx < rows and sep_c_idx < cols:
        sep_color = grid[sep_r_idx][sep_c_idx]
        
    abstract = [[0 for _ in range(n_cols)] for _ in range(n_rows)]
    
    # Extract
    for r in range(n_rows):
        for c in range(n_cols):
            r0 = r * (cell_h + sep_h)
            c0 = c * (cell_w + sep_w)
            val = 0
            for i in range(cell_h):
                for j in range(cell_w):
                    if r0+i < rows and c0+j < cols:
                        v = grid[r0+i][c0+j]
                        if v != 0:
                            val = v
            abstract[r][c] = val
            
    # Process
    new_abstract = [row[:] for row in abstract]
    
    # Horizontal
    for r in range(n_rows):
        # Find non-zeros
        indices = {}
        for c in range(n_cols):
            v = abstract[r][c]
            if v != 0:
                if v not in indices:
                    indices[v] = []
                indices[v].append(c)
        
        for v, idxs in indices.items():
            if len(idxs) > 1:
                start, end = min(idxs), max(idxs)
                for c in range(start + 1, end):
                    if abstract[r][c] == 0:
                        new_abstract[r][c] = v
                        
    # Vertical
    for c in range(n_cols):
        indices = {}
        for r in range(n_rows):
            v = abstract[r][c]
            if v != 0:
                if v not in indices:
                    indices[v] = []
                indices[v].append(r)
                
        for v, idxs in indices.items():
            if len(idxs) > 1:
                start, end = min(idxs), max(idxs)
                for r in range(start + 1, end):
                    if abstract[r][c] == 0: 
                        if new_abstract[r][c] == 0:
                            new_abstract[r][c] = v
                            
    # Reconstruct
    res = [[0 for _ in range(cols)] for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            # Check if separator
            is_sep_r = (r % (cell_h + sep_h)) == cell_h
            is_sep_c = (c % (cell_w + sep_w)) == cell_w
            
            if is_sep_r or is_sep_c:
                res[r][c] = sep_color
            else:
                # Cell content
                cr = r // (cell_h + sep_h)
                cc = c // (cell_w + sep_w)
                if cr < n_rows and cc < n_cols:
                    res[r][c] = new_abstract[cr][cc]
                    
    return res