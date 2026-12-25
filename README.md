# Dead Reckoning System for Seamless Navigation

Keeps estimating a vehicle's speed and position when satellite positioning (GNSS) drops out, for example in a tunnel. It uses smartphone motion sensors and OpenStreetMap road data. All sensor data in this repo is simulated.

![Speed estimate through a simulated tunnel](Programs/plots/fig9_final_cnn_correction.png)

## What's inside

| File | Name in the web app | What it does |
|---|---|---|
| `Programs/Module1.py` | Module1 | Simulates phone sensors in 12 driving scenarios, calibrates the phone's orientation and detects when it slips |
| `Programs/Module3.py` | Module2 | Cleans the sensor signals, integrates speed through a 45 s outage and corrects it with a small neural network written in NumPy |
| `Programs/Module2.py` | Module3 | Simulates position drift during an outage and snaps it to the nearest OpenStreetMap road |
| `ProgramHub/` | | Web app that runs the modules and shows the results |

The signal pipeline in `Module3.py` is: Hampel filter → low-pass filter → adaptive Kalman filter → orientation estimate → gravity removal → speed integration → neural network correction.

## Setup

Python 3.10 or later.

```bash
python -m venv ProgramHub/.venv
source ProgramHub/.venv/bin/activate      # Windows: ProgramHub\.venv\Scripts\activate
pip install -r ProgramHub/requirements.txt
```

## Run

Web app:

```bash
python ProgramHub/server.py
```

Open http://localhost:8000. The server is also reachable by other devices on your network. To limit it to your own computer, set `HOST=127.0.0.1`. Set `PORT` to change the port.

Each module also runs by itself, for example `python Programs/Module3.py`. `Module1.py` opens a desktop window.

## Results

From the simulated data, with the fixed random seed in the code:

| Test | Before correction | After correction |
|---|---|---|
| Speed error in the tunnel, mean absolute | 0.285 m/s | 0.279 m/s |
| Accumulated drift over 749 m | 12.81 m (1.71%) | 12.55 m (1.68%) |
| Position error in the outage | 80.96 m | 80.18 m with map matching |

## Limitations

- Nothing has been tested here on recorded data from a real phone or vehicle.
- Both corrections currently help only slightly.
- In `Module2.py`, dead reckoning is not corrected by GNSS before the outage starts, so it enters the outage with error already built up. Fixing that is the most useful next step.
