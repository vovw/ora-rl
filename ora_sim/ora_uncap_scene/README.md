# YAM • Uncap and sort

Uncap all three markers, one at a time. Put all three caps into the red box on the right and all three pens into the black box on the left. Any order counts. The reference replay sorts the middle, near and far markers in that order.

## Standalone MuJoCo replay

From the extracted scene folder, use a Python environment with a display.

```sh
python -m pip install mujoco==4.0.1 numpy
python replay.py
```

On macOS use mjpython for the viewer. For a terminal-only check run
`python replay.py --headless`. The script plays the 1 kHz simulated actuator
targets in controls.npy, then checks final object centers. The controls are for
this model only. The planner never sets object poses during the trajectory.
The full reward and training code lives in ora-rl.

## Assumptions

Seed 0 uses reoriented markers at the recorded centers, with the existing YAM rig and
camera calibration. The capped length is 140 mm. Estimated dimensions and
masses include a 17 mm diameter white barrel with tip (13 g), a 45 mm long
black sleeve (4 g), and two fixed trays with 172 × 104 mm interiors and
54 mm walls. The hollow sleeve uses 12 contact segments with a 0.12 mm
radial interference on the neck. Opposing axial loads of 0.5 N opened the
simulated cap in tests. This is neither a measurement of the real marker
nor a minimum pull force. Recheck the fit against hardware before transfer.
Both boxes are fixed in position and orientation for every seed. For seed 0 the
near, middle and far markers are angled −17.8°, +10.9° and −3.7° relative to
the horizontal with caps to the right. Other seeds sample independent cap
directions and angles within ±32°, with position jitter of ±16 mm in X and
±19 mm in Y. Layouts with overlapping marker spans are rejected.

The station simulates each proposed chunk on a copy, checking the left and
right arm collision surfaces, including both cameras, at each 1 ms physics
step. A gap under 30 mm rejects the chunk and stops the episode. The demo
and standalone replay check the same clearance during playback. This check
only covers simulated inter-arm clearance. It is not a hardware safety system.

## In the ora-rl repository

From the project root run

```sh
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless
envs/abc-sim/.venv/bin/python -m scripts.real2sim.check_uncap
envs/abc-sim/.venv/bin/python -m scripts.real2sim.uncap_demo --output outputs/uncap-preview
```

The second command uses ffmpeg. Run scripts.real2sim.uncap_sort as a module
to rebuild scene.xml from ora_sim/ora_roll_scene. After physics changes copy the regenerated outputs/uncap-preview/controls.npy to ora_sim/ora_uncap_scene before packaging. The station and GRPO task ID is yam_uncap_sort.
The adapter provides the cropped top camera, both remapped wrist cameras
and a 20D state, and accepts five 20D actions per chunk.

The episode score is the mean of three independent marker scores. There are no penalties. Each pair retains its highest partial milestone. Success requires all six pieces released and stable together for one continuous second. The inside trace stores alternating cap and pen flags in middle, near, far order. At 30 Hz
a barrel grip earns 0.05 and two different hands gripping the two pieces
earn 0.15. Grips require both fingertips for three ticks. Separation for
three ticks within the pull window (12 ticks from the last dual grip)
earns 0.40. After this, either correct release for three ticks earns 0.60,
and both together earn 0.85. Each piece must fit in its tray, rest on its
floor or a correctly contained piece and be free of the robot. Full credit requires both to remain released
and stable for the last 30 ticks (linear speed below 20 mm/s and angular
speed below 1 rad/s). If disturbed, full credit falls back to 0.85.
The scripted seed 0 example checks feasibility. It is separate from policy training.
