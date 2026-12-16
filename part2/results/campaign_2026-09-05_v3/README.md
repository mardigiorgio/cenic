One file per scene: slide.csv and lift.csv. One row per run per training
iteration; columns are iteration, arm (K1 = 1/30 s, K2 = 1/60 s, K4 = 1/120 s
fixed step, or adaptive), seed (42, 43, 44), success_rate, reward, and for
lift also success_rate_physical and pad_force_peak_N.

success_rate: fraction of episodes in which the mug sat within 5 cm of the
goal for one full second (slide also requires it upright). success_rate_physical:
same, counting only steps where both finger pads press the mug with less than
the 400 N the gripper motor can produce, so carrying the mug on penetration
force does not count. pad_force_peak_N: peak force on the weaker pad per
episode. reward: mean episode return. 2048 environments, 1000 iterations.

full_logs/ (repo only) has every logged quantity per iteration.
