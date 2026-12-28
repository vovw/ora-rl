# YAM alphabetical cube stacking

Run the local example from this folder with Python, NumPy and MuJoCo 4.0.1.

```sh
python -m pip install numpy mujoco==4.0.1
python replay.py
python replay.py --headless
```

Use mjpython for the graphical viewer on macOS. The replay uses the recorded
simulated actuator targets at 1 kHz. It never connects to hardware. Its final
check measures the centers of A, F and T. The full scoring logic is in ora-rl.

The D435 frame placed T on the left, F in the center and A on the right.
The projected edge length is about 30 mm. Mass (16 g), friction, side markings
and lighting are approximations. Seed 0 uses this scene. The target order is
A on the table, F on A, T on F. The base may be anywhere on the table.

In ora-rl use the abc-sim Python and MUJOCO_GL=egl with EGL_PLATFORM=surfaceless.
Run scripts.real2sim.check_cube as a module for regression checks or
scripts.real2sim.cube_demo --output outputs/cube-stack to render the example.
The scene generator is scripts.real2sim.cube_stack. Keep controls.npy paired
with the scene it was generated from. The scripted example is specific to seed 0.

The local station and GRPO task name is yam_cube_stack. Nonzero seeds assign
three distinct letters without replacement, offset each position by up to
25 mm per axis, and vary yaw by up to 12 degrees. The three border colors
stay in their respective lanes. Ora sees the top and wrist images and robot
state. The side camera is for review only. No target order is in the prompt.
The station checks simulated arm clearance at 1 ms resolution with a 30 mm margin.

Each correct placement has reach, grip, lift and alignment credit up to 0.35.
The released bottom pair is worth 0.45. A complete released tower earns 0.85
and full credit follows 30 stable control ticks. The scorer checks contact,
upright orientation and center offsets within 24 percent of an edge.
A tower that falls loses full credit. No extra penalties are applied.
