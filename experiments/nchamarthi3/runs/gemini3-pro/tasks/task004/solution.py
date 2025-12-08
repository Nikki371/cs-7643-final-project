def solve(grid):
    rows = len(grid)
    cols = len(grid[0])
    colors = {}
    for r in range(rows):
        for c in range(cols):
            v = grid[r][c]
            if v != 0:
                if v not in colors:
                    colors[v] = []
                colors[v].append((r, c))
    new_grid = [[0 for _ in range(cols)] for _ in range(rows)]
    for color, pixels in colors.items():
        max_c_global = max(c for r, c in pixels)
        rows_map = {}
        for r, c in pixels:
            if r not in rows_map:
                rows_map[r] = []
            rows_map[r].append(c)
        for r in rows_map:
            row_cols = sorted(rows_map[r], reverse=True)
            new_row_cols = []
            prev_new_c = max_c_global + 1
            for c in row_cols:
                limit = min(max_c_global, prev_new_c - 1)
                new_c = min(c + 1, limit)
                new_row_cols.append(new_c)
                prev_new_c = new_c
            for c in new_row_cols:
                new_grid[r][c] = color
    return new_grid