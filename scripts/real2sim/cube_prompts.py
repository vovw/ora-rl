"""Instructions for the fixed three-cube scene."""

PROMPTS = (
    "Build a tower with A on the bottom, F in the middle, and T on top.",
    "Put the left cube on the middle cube. Then put the right cube on top.",
    "Leave the red A where it is. Pick up the green F, center it on A and release it. Then place the blue T on F and let go.",
    "Arrange the three blocks in alphabetical order from bottom to top. Use the earliest letter as the base and move only the other two blocks.",
    "Pick up F from above by its opposite sides. Lift it clear of A, lower it onto the center of A and open the gripper. Move clear, then repeat with T on top of F.",
    "Keep the center block in place. Stack the leftmost block on it, release it, then place the rightmost block on top of the stack.",
    "Use one hand at a time to build a tower. Place F squarely on A, withdraw the hand, then place T squarely on F.",
    "Keep A still. Put F on A. Put T on F.",
    "Build a tower in the middle. Pick up the block on the left and set it squarely on the middle block. Move your hand away. Finish by placing the block on the right on top.",
    "The red A is your foundation. Place the green F flat on it. Once those two are stable, gently set the blue T on top and move both hands away.",
)

POSITION_PROMPTS = (PROMPTS[1], PROMPTS[5], PROMPTS[8])
