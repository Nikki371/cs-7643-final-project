def solve(grid):
    rows = len(grid)
    cols = len(grid[0])
    res_rows = rows * 2
    res_cols = cols * 2
    res = [[0]*res_cols for _ in range(res_rows)]
    
    # 1. Tile 2x2
    for r in range(rows):
        for c in range(cols):
            val = grid[r][c]
            res[r][c] = val
            res[r][c + cols] = val
            res[r + rows][c] = val
            res[r + rows][c + cols] = val
            
    # Helper to check if row has data
    def has_data(r_idx):
        if r_idx < 0 or r_idx >= res_rows: return False
        return any(res[r_idx][c] != 0 and res[r_idx][c] != 8 for c in range(res_cols))

    # Helper to get data cols
    def get_data_cols(r_idx):
        if r_idx < 0 or r_idx >= res_rows: return set()
        return {c for c in range(res_cols) if res[r_idx][c] != 0 and res[r_idx][c] != 8}

    # 2. Fill Empty Rows
    # We iterate over the RESULT grid.
    # But strictly, we should decide based on Input structure?
    # The output structure preserves input rows.
    
    for r in range(res_rows):
        # Only modify if currently empty (from tiling)
        if not has_data(r):
            # Check neighbors
            prev_r = r - 1
            next_r = r + 1
            
            # Find nearest data rows
            while prev_r >= 0 and not has_data(prev_r):
                prev_r -= 1
            while next_r < res_rows and not has_data(next_r):
                next_r += 1
                
            has_prev = (prev_r >= 0)
            has_next = (next_r < res_rows)
            
            fill_mode = "none"
            
            if has_prev and has_next:
                cols_prev = get_data_cols(prev_r)
                cols_next = get_data_cols(next_r)
                
                if cols_prev == cols_next:
                    fill_mode = "complement"
                    ref_cols = cols_prev
                else:
                    fill_mode = "full"
            elif has_prev:
                # Bottom Edge context
                fill_mode = "complement"
                ref_cols = get_data_cols(prev_r)
            elif has_next:
                # Top Edge context
                fill_mode = "complement"
                ref_cols = get_data_cols(next_r)
            else:
                # No neighbors (e.g. Train 3 R3)
                fill_mode = "none"
                
            if fill_mode == "full":
                for c in range(res_cols):
                    res[r][c] = 8
            elif fill_mode == "complement":
                for c in range(res_cols):
                    if c not in ref_cols:
                        res[r][c] = 8
                        
    return res
