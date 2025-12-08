# Gemini 3 Pro - Small_20 Dataset Results

**Date**: November 25th, 2025  
**Model**: Gemini 3 Pro (via Cursor AI)

## Results

**Total Tasks Attempted**: 20 (Subset of Small 20)  
**Success Rate**: 85% (17/20)

### ✅ Fully Solved (17/20)
- **Task 001** (Score: 2403)
- **Task 002** (Score: 2036)
- **Task 003** (Score: 904)
- **Task 004** (Score: 1442)
- **Task 005** (Score: 1)
- **Task 006** (Score: 1620)
- **Task 007** (Score: 870)
- **Task 009** (Score: 1)
- **Task 010** (Score: 1334)
- **Task 011** (Score: 82)
- **Task 012** (Score: 1192)
- **Task 013** (Score: 215)
- **Task 014** (Score: 118)
- **Task 015** (Score: 893)
- **Task 016** (Score: 2011)
- **Task 021** (Score: 42)
- **Task 087** (Score: 2202)

### ❌ Failed (3/20)
- **Task 008**: Failed arc-gen examples (Edge case in object movement).
- **Task 019**: Failed training examples (Tiling heuristic mismatch).
- **Task 022**: Failed training examples (Segment packing algorithm error).

## Key Findings
- **High Success Rate**: The agent successfully solved 85% of the tasks.
- **Remaining Challenges**:
    - **Task 019**: Requires a more precise rule for filling empty rows based on context (likely complement logic combined with alignment).
    - **Task 022**: Segment packing is highly sensitive to sorting criteria (score/uniqueness) and alignment rules.
