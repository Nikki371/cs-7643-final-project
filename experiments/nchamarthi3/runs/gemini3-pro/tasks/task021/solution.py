def solve(grid):
    rows = len(grid)
    cols = len(grid[0])
    
    # 1. Identify Separator Row Color
    # A separator row is a row where all pixels have the same color,
    # and there are multiple such rows or at least one, dividing the grid.
    
    row_colors = []
    for r in range(rows):
        first = grid[r][0]
        if all(x == first for x in grid[r]):
            row_colors.append(first)
        else:
            row_colors.append(None)
            
    # 2. Identify Separator Col Color
    col_colors = []
    for c in range(cols):
        first = grid[0][c]
        if all(grid[r][c] == first for r in range(rows)):
            col_colors.append(first)
        else:
            col_colors.append(None)
            
    # Find common separator color
    sep_color = None
    
    # Candidates from rows
    valid_row_seps = [c for c in row_colors if c is not None]
    # Candidates from cols
    valid_col_seps = [c for c in col_colors if c is not None]
    
    common = set(valid_row_seps) & set(valid_col_seps)
    if common:
        sep_color = list(common)[0]
    elif valid_row_seps:
        sep_color = valid_row_seps[0] # Fallback
    elif valid_col_seps:
        sep_color = valid_col_seps[0] # Fallback
    else:
        return grid # No separators found
        
    # 3. Count Regions
    # Count blocks of rows NOT matching sep_color
    h_regions = 0
    in_region = False
    for r in range(rows):
        is_sep = (row_colors[r] == sep_color)
        if not is_sep:
            if not in_region:
                h_regions += 1
                in_region = True
        else:
            in_region = False
            
    # Count blocks of cols NOT matching sep_color
    w_regions = 0
    in_region = False
    for c in range(cols):
        is_sep = (col_colors[c] == sep_color)
        if not is_sep:
            if not in_region:
                w_regions += 1
                in_region = True
        else:
            in_region = False
            
    # 4. Determine Background Color
    # The color that fills the regions. 
    # Just take a sample from a non-separator cell.
    bg_color = 0
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] != sep_color:
                bg_color = grid[r][c]
                break
        if bg_color != 0: break
        
    # 5. Construct Output
    res = [[bg_color for _ in range(w_regions)] for _ in range(h_regions)]
    
    return res
