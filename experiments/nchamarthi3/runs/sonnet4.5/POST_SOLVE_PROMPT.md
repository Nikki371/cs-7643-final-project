# ARC-AGI Task Solving Prompt

**Goal**: Write compact Python function `p(g)` that transforms 2D grid input to output by learning from 2-5 training examples.

## Pattern Types & Examples

### 1. Mathematical (Position-based arithmetic)
**Task 007** - Diagonal 3-color fill: Extract non-zero colors, calculate `i+j` for each cell, fill using `colors[(i+j-min_diagonal)%3]`
- **Look for**: `i+j`, `i-j`, `i*j`, modulo operations

### 2. Logical (Region comparison)
**Task 006** - XOR halves: Compare columns `j` and `6-j`, output 2 if both match and non-zero, else 0
- **Look for**: Symmetry, mirroring, boolean operations between regions

### 3. Positional (Ordering-based labeling)
**Task 010** - Column labels: Find columns with value 5, sort by first appearance row, assign sequential labels 1,2,3,4
- **Look for**: First/last appearance, sorting by position, sequential numbering

### 4. Transformational (Tiling/replication)
**Task 001** - 3x3 tiling: Check if input row has zeros, conditionally copy/fill 3x3 blocks
- **Look for**: Repeated blocks, output size multiple of input, pattern tiling

## Solving Steps

1. **Dimensions**: Input vs output size? (same/doubled/reduced/extracted)
2. **Values**: Non-zero count changes? New values? Value mapping (1→2)?
3. **Regions**: Objects? Symmetry? Boundaries?
4. **Hypotheses**: Test math (`i+j`), logic (XOR), position (sort), transform (tile)
5. **Implement**: List/dict comprehensions, lambda helpers, compact syntax

## Recognition Checklist
- [ ] Output size relationship to input?
- [ ] Repeating patterns/cycles (modulo)?
- [ ] Symmetry or mirroring?
- [ ] Position-dependent (order, first/last)?
- [ ] Value mappings?
- [ ] Conditional rules?
- [ ] Neighbor dependencies?
- [ ] Object tracking?

## Code Golf Tips
`g[i][j]` (access) · `len(g)` (height) · `len(g[0])` (width) · `sum()`/`any()`/`all()` (aggregate) · `.get(k,default)` (safe lookup) · `sorted(key=lambda)` (order) · combine in comprehensions

## Example Solutions

```python
# Task 007: Diagonal pattern with modulo
p=lambda g:(lambda d,c,m:[[c[(i+j-m)%3]for j in range(7)]for i in range(7)])(
    sorted({i+j:g[i][j]for i in range(7)for j in range(7)if g[i][j]}.items()),
    [v for k,v in sorted({i+j:g[i][j]for i in range(7)for j in range(7)if g[i][j]}.items())[:3]],
    min(k for k in{i+j:g[i][j]for i in range(7)for j in range(7)if g[i][j]}))

# Task 006: XOR mirrored halves
p=lambda g:[[2if g[i][j]and g[i][j]==g[i][6-j]else 0for j in range(3)]for i in range(len(g))]

# Task 010: Label by appearance order
p=lambda g:(lambda c:[[c.get(j,0)if g[i][j]==5else 0for j in range(len(g[0]))]for i in range(len(g))])(
    {c:r+1for r,(c,_)in enumerate(sorted({j:next(i for i in range(len(g))if g[i][j]==5)
    for j in range(len(g[0]))if any(g[i][j]==5for i in range(len(g)))}.items(),key=lambda x:x[1]))})
```

## Key Principles
✓ Test ALL training examples  
✓ Check dimensions first  
✓ Start with simple hypotheses  
✓ Zeros have meaning  
✗ Don't assume fixed sizes
