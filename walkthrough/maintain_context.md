# Maintenance & Troubleshooting Context

This document captures key problem-solving context and technical decisions made during the setup of the Knee Research Pipeline, specifically optimized for Mac M-Series (Apple Silicon) hardware. Refer to these solutions if you encounter similar errors in the future.

## 1. Dataloader Multiprocessing & Pickle Errors on macOS
**The Symptom:** 
`TypeError: cannot pickle 'process.lock' object` or `UserWarning: Got pickle error when attempting to start a worker Process.`
**The Cause:** 
Unlike Linux (which uses `fork`), Python 3.10+ on macOS defaults to the `spawn` method for multiprocessing. `spawn` requires every object passed into a DataLoader to be strictly "picklable" (serializable). 
Our initial `CLAHEPreprocessor` class stored a C++ object (`cv2.createCLAHE()`) in its memory, which fundamentally cannot be pickled, causing background workers to crash.
**The Solution:** 
1. **Fixing the Unpicklable Object:** 
   Modified `CLAHEPreprocessor` in `src/dataset.py` to instantiate the `cv2.createCLAHE()` object dynamically inside the `__call__` method, rather than storing it in `__init__`.
2. **Disabling Background Threads:** 
   Updated `src/config.py` to set `NUM_WORKERS = 0`. This safely forces PyTorch to load data on the main thread, bypassing macOS multiprocessing quirks entirely while remaining extremely fast due to Apple Silicon's SSD speeds.

## 2. MPS Warning: "pin_memory not supported"
**The Symptom:** 
`UserWarning: 'pin_memory' argument is set as true but not supported on MPS now, device pinned memory won't be used.`
**The Cause:** 
"Pinned memory" is a Linux/Windows concept to lock RAM so it can be quickly transferred across a PCIe bus to a discrete GPU. Apple Silicon (M1/M2/M3/M4) utilizes **Unified Memory** where the CPU and GPU (MPS) share the exact same physical RAM space. Therefore, memory does not need to be pinned or transferred.
**The Solution:** 
We aggressively removed the `pin_memory=True` flag from all Dataloader instantiations across `train_teacher.py`, `train_baselines.py`, `train_multitask.py`, and `dataset.py`.

## 3. PyTorch Deprecation: `ReduceLROnPlateau(verbose=False)`
**The Symptom:** 
`TypeError: ReduceLROnPlateau.__init__() got an unexpected keyword argument 'verbose'`
**The Cause:** 
In PyTorch versions 2.1+, the internal Development team fully stripped the `verbose` keyword argument from standard Learning Rate Schedulers, offloading verbosity logic to outer loop print statements.
**The Solution:**
Deleted `verbose=False` from the scheduler initialization in all four training scripts.

## 4. Jupyter Notebook Module Caching (The "Ghost Error" Phenomenon)
**The Symptom:** 
Errors persist in a Jupyter Notebook execution *even after* the underlying Python script (`.py` file) has been corrected on the hard drive.
**The Cause:** 
Jupyter caches imported Python files locally within `sys.modules`. A soft "Restart Kernel" or "Clear Output" sometimes maintains a cached hash of previously imported modules.
**The Solution:** 
When modifying `.py` files imported by a notebook:
1. Use **Kernel -> Shut Down Kernel** (a hard kill).
2. Start the kernel fresh.
**(Alternative programmatic solution):** 
```python
import importlib 
import src.config
importlib.reload(src.config)
```

## 5. Dataset Strict Casing (Normal vs normal)
**The Cause:** 
The dictionary lookup mapping inside `dataset.py` dynamically builds indices using strictly lowercase matches (e.g. `CLASS_TO_IDX = {"normal": 0, "osteoporosis": 1}`). Sub-folders must adhere cleanly to this schema.
**The Solution:** 
Created the `split_kop_data.py` script to not only split out the 70/15/15 ratio randomly, but to also normalize the raw Mendeley dataset source folders from uppercase `Normal/Osteoporosis` into standard lowercase `normal` and `osteoporosis`.
