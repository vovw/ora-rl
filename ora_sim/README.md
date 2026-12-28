# YAM simulations

Each folder contains a MuJoCo `scene.xml` and its local assets. Run the commands below from the repository root. Task IDs are unchanged.

| Scene | Task | Goal |
|---|---|---|
| [SpongeRL](ora_sponge_scene/) | `yam_sponge` | Drop smiley balls into the cardboard box |
| [Two bottles](ora_eval_scene/) | `yam_two_bottles` | Place both bottles upright in the box |
| [Tropicana](ora_tropicana_scene/) | Two-bottle variant | Test different bottle geometry and textures |
| [Roll and marker](ora_roll_scene/) | `yam_roll_marker` | Stand up the roll and insert the marker |
| [Marker sorting](ora_uncap_scene/) | `yam_uncap_sort` | Uncap markers and sort caps and bodies into trays |
| [Letter cubes](ora_cube_scene/) | `yam_cube_stack` | Stack cubes in alphabetical order |

## Quick check

With the [ABC Sim environment](../docs/spongebench/README.md#render-the-30-starts) installed, check the SpongeRL home pose locally.

```bash
envs/abc-sim/.venv/bin/python -m scripts.real2sim.sponge_replay --seed 3 --headless
```

If a custom launcher passes an explicit path such as `--scene ora_tropicana_scene`, use `--scene ora_sim/ora_tropicana_scene` instead. The [training guide](../docs/spongebench/training.md) includes the current paths for the SpongeRL layouts.
