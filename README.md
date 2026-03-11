# EM Algorithm for Linear State-Space Models

This repository implements parameter identification for linear Gaussian state-space models using the EM algorithm combined with RTS smoothing.

## Files

### `system.py`
Defines a `system` class representing a linear state-space system.  
The following algorithms are implemented:

- **KF** – Kalman Filter for state estimation  
- **RTS** – Rauch–Tung–Striebel (RTS) smoother  
- **RTS_EM** – Parameter estimation method based on the RTS smoother and the EM algorithm  

A test example is provided at the end of `system.py` under

```python
if __name__ == "__main__":
```