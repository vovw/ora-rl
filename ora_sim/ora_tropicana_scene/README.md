# YAM · Tropicana 500 ml

Use seeds 4, 32, 40 and 1 to compare layouts. The scripted controller picks the bottle closer to the front edge first and assigns each pickup to its nearer arm. Either arm can handle both bottles. Seed 0 is the original layout. Both objects and the cardboard box are free bodies. The controller uses simulated contacts and joint targets. No policy inference or hardware commands are involved.

The scene retains the original calibrated YAM table, arm and box starting positions, three cameras and box. The 500 ml designation describes bottle capacity. Each bottle is modeled as capped and empty at an estimated 30 g, 210 mm tall and 66 mm across the widest part. The clear PET body is transparent above and below the printed sleeve. Both bottles have green caps and contain no liquid. The narrowest waist is 39 mm across at 157 mm above the base. The neck is 31 mm across and the green cap diameter is 37 mm. The side photograph was scaled assuming a 66 mm maximum body diameter for both flavors. The collision model follows the main curves. The small molded grooves are visual details. Dimensions, friction and mass are approximations. The textures use front label projections.

## Desktop preview

From this directory with Python 3.12, install dependencies and run

    python -m pip install mujoco==4.0.1 numpy scipy
    python bottle_sim.py --mode check
    python bottle_sim.py --camera free

The viewer opens with a new random layout. Press N to sample another layout or R to replay the current one. The terminal prints the layout seed. To repeat one later, run

    python bottle_sim.py --seed 25
    python bottle_sim.py --mode check --seed 25

Both upright bottles are sampled over the visible tabletop. There is no side assignment during sampling. Centers must be at least 115 mm apart, 40 mm from the table edges, 55 mm from the outer box footprint and 215–600 mm from the nearer arm base in XY. The simulator rejects starting contacts and keeps both bottles within the overhead camera frame. The arms may occlude part of a bottle. The label orientation varies across a full turn. The box starts in its original position. Grasp targets are recomputed from the sampled positions with inverse kinematics. Opening scene.xml alone loads the fixed model keyframe. Use the Python launcher for randomization.

 Use --camera top, left or right for the fixed views. The supplied motion is for this simulated setup only. The original hardware trajectory is excluded from the download.

## Visual references

- [Guava Delight](https://www.mystore.in/en/product/tropicana-guava-delight-500-ml)
- [Mixed Fruit](https://www.deesons.in/products/trp-mix-fruit-500ml-pet-SKU-1472)

## Reproduction in the source checkout

    python scripts/real2sim/tropicana.py
    python scripts/real2sim/plan_pick.py --root ora_sim/ora_tropicana_scene
    python scripts/real2sim/render_tropicana.py
    python scripts/real2sim/render_layouts.py

Pass --scene ora_sim/ora_tropicana_scene to scripts.real2sim.ora_eval to select the new scene. Use --layout-seed 1 --episodes 10 to evaluate layouts 1–10. Without a layout seed the initial seed is random. Each result stores the seed and bottle poses. The wider layout uses the full top camera frame resized to 960 × 540. Positive seeds now refer to this full-workspace distribution. The default benchmark is unchanged.
