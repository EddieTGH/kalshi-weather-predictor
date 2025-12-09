# Fix Summary: predict_today.py Hanging Issue

## Problem

The `predict_today.py` script was hanging at "Creating positional encoding..." when loading the Transformer model. The process would not respond to Ctrl+C and had to be force-killed.

## Root Cause

**Threading conflict between NumPy/PyTorch and other numerical libraries (MKL, OpenBLAS)**

When multiple numerical libraries are imported, they can initialize their own threading pools. This creates a conflict where PyTorch's tensor operations in the `PositionalEncoding.__init__` method would block indefinitely in native code (C/C++ layer), preventing Python's signal handlers from working (hence Ctrl+C not working).

## Why It Worked on Your Friend's Computer

Different environments have different:

- PyTorch/NumPy/MKL versions
- BLAS library configurations
- Threading library defaults
- Import order side effects

## The Fix

Added threading environment variable configuration **before any imports** in `predict_today.py`:

```python
# IMPORTANT: Set threading environment variables BEFORE any imports
# This prevents PyTorch/MKL threading conflicts that can cause hangs
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
```

These environment variables force all numerical libraries to use single-threaded mode, eliminating the threading conflicts.

## Changes Made

### 1. `/Users/username/Documents/kalshi_weather/kalshi_trading/scripts/predict_today.py`

- **Line 14-21**: Added threading environment variable configuration before imports
- **Line 546**: Removed problematic `print("MODEL:", model)` statement (commented out)
- **Line 547-558**: Cleaned up verbose debug logging

### 2. `/Users/username/Documents/kalshi_weather/models/transformer_model.py`

- Removed all `[DEBUG]` print statements (lines 86-139)
- Cleaned up `_init_weights()` method

## Testing

After the fix, `predict_today.py` runs successfully:

```
✓ Loaded 2 base models
✓ Loaded ensemble
✓ PREDICTION COMPLETE FOR 2025-12-07
   Ensemble μ = 46.6°F
   Ensemble σ = 1.0°F
```

## Performance Impact

Setting these threading environment variables to '1' forces single-threaded execution in numerical libraries. For this prediction script:

- **Minimal impact**: The script is I/O bound (API calls, file reads)
- **No noticeable slowdown**: Model inference is fast even in single-threaded mode
- **Worth it**: Reliability > marginal speed gains from multi-threading

## Future Considerations

If you need multi-threaded performance for heavy batch processing:

1. Set thread counts to reasonable values (e.g., `'4'` instead of `'1'`)
2. Test thoroughly for threading conflicts
3. Consider using PyTorch's built-in parallelism instead of BLAS threading

## Why Ctrl+C Didn't Work

The hang occurred in native code (C/C++ BLAS libraries), which blocks Python's signal handlers. Python's KeyboardInterrupt (Ctrl+C) is implemented via SIGINT signal handler, but when execution is stuck in native code waiting for a lock/semaphore, the signal can't be delivered until control returns to Python.

## Additional Notes

- This is a common issue in scientific Python when mixing libraries
- Similar issues reported with: NumPy + TensorFlow, PyTorch + OpenCV, etc.
- Always set threading env vars BEFORE imports for them to take effect
