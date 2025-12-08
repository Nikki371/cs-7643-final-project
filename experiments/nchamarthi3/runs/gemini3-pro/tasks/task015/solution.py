def solve(grid):
    rows = len(grid)
    cols = len(grid[0])
    
    # Create a copy for the result
    res = [row[:] for row in grid]
    
    # Identify sources from the ORIGINAL grid
    # We don't want generated pixels to trigger new patterns
    # or obscure original sources (though we check grid[r][c] so that's fine).
    
    for r in range(rows):
        for c in range(cols):
            val = grid[r][c]
            
            if val == 1: # Blue -> Plus of Orange (7)
                neighbors = [
                    (r-1, c), (r+1, c), 
                    (r, c-1), (r, c+1)
                ]
                for nr, nc in neighbors:
                    if 0 <= nr < rows and 0 <= nc < cols:
                        # Only overwrite if empty?
                        # The examples preserve existing non-zero pixels.
                        # What about collision of generated pixels?
                        # Assume first come first serve or overwrite?
                        # Since we iterate, let's respect existing non-zeros from input.
                        if grid[nr][nc] == 0:
                            res[nr][nc] = 7
                            
            elif val == 2: # Red -> Cross of Yellow (4)
                neighbors = [
                    (r-1, c-1), (r-1, c+1),
                    (r+1, c-1), (r+1, c+1)
                ]
                for nr, nc in neighbors:
                    if 0 <= nr < rows and 0 <= nc < cols:
                        if grid[nr][nc] == 0:
                            res[nr][nc] = 4
                            
    return res
