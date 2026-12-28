# Run the two-bottle YAM simulation

Extract the ZIP, keeping the assets folder next to scene.xml. To preview without installing anything, play pick.mp4. The second video, episode1.mp4, shows the real command replay in simulation and its grasp failures.

## Linux desktop with Python 3.12

Open a terminal in the extracted sim folder and run

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python bottle_sim.py --mode check
.venv/bin/python bottle_sim.py --camera free
```

## Windows PowerShell with Python 3.12

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe bottle_sim.py --mode check
.\.venv\Scripts\python.exe bottle_sim.py --camera free
```

On macOS use the Linux setup and launch the interactive viewer with .venv/bin/mjpython bottle_sim.py --camera free. Linux is the tested platform.

The check runs without a display. The interactive viewer requires a desktop with OpenGL. Press R to restart. The scripted pick uses simulation only. No hardware, API credentials, policy weights, Ora checkout or Karma installation are required. Read SIM.md for details. The development and reproduction section applies to the original data collection workstation only.
