def solve(grid):
    rows = len(grid)
    cols = len(grid[0])
    
    # 1. Find horizontal separators (rows of all 0s)
    non_zero_rows = [r for r in range(rows) if not all(x == 0 for x in grid[r])]
    if not non_zero_rows:
        return grid
        
    min_r, max_r = non_zero_rows[0], non_zero_rows[-1]
    
    # Check for split in the middle of the content
    split_row_indices = [r for r in range(min_r, max_r + 1) if all(x == 0 for x in grid[r])]
    
    if not split_row_indices:
        return grid
        
    top_end = split_row_indices[0]
    bottom_start = split_row_indices[-1] + 1
    
    # 2. Find vertical separators (cols of all 0s)
    non_zero_cols = [c for c in range(cols) if any(grid[r][c] != 0 for r in range(rows))]
    if not non_zero_cols:
        return grid
        
    min_c, max_c = non_zero_cols[0], non_zero_cols[-1]
    
    split_col_indices = [c for c in range(min_c, max_c + 1) if all(grid[r][c] == 0 for r in range(rows))]
    
    if not split_col_indices:
        return grid
        
    left_end = split_col_indices[0]
    right_start = split_col_indices[-1] + 1
    
    # 3. Extract quadrants
    # Q1: Top-Left
    q1 = [row[min_c:left_end] for row in grid[min_r:top_end]]
    # Q2: Top-Right
    q2 = [row[right_start:max_c+1] for row in grid[min_r:top_end]]
    # Q3: Bottom-Left
    q3 = [row[min_c:left_end] for row in grid[bottom_start:max_r+1]]
    # Q4: Bottom-Right
    q4 = [row[right_start:max_c+1] for row in grid[bottom_start:max_r+1]]
    
    quadrants = [q1, q2, q3, q4]
    
    # 4. Identify colors
    def get_color(subgrid):
        counts = {}
        for r in subgrid:
            for x in r:
                if x != 0:
                    counts[x] = counts.get(x, 0) + 1
        if not counts: return 0
        return max(counts, key=counts.get)

    q_colors = [get_color(q) for q in quadrants]
    
    # 5. Find unique color
    from collections import Counter
    color_counts = Counter(q_colors)
    
    unique_color = None
    for color, count in color_counts.items():
        if count == 1:
            unique_color = color
            break
            
    if unique_color is None:
        return grid
        
    # 6. Return the quadrant with unique color
    for i, color in enumerate(q_colors):
        if color == unique_color:
            return quadrants[i]
            
    return grid
