# Real-world setup: Trossen Stationary AI mug tasks

Every placement is defined relative to ONE physical landmark — the LEFT arm's
base-plate center at tabletop level — so the identical setup is reproduced on
the rig with a tape measure. "Forward" is away from the left arm along the
rig's centerline; "left/right" are from the operator standing behind the left
arm facing forward. Sim trains with ZERO spawn jitter: the experiment is
lift-from-THE-spot / slide-from-THE-spot, and the rig must match.

## Mug placement (shared by BOTH tasks)

1. Mark the table's lengthwise MIDPOINT on the centerline — halfway between
   the two short edges (equivalently 45.75 cm forward of the base-plate
   center), under the table camera.
2. Place the mug's bottom-center on the mark, handle pointing toward the
   left arm's base plate (sim spawns the handle at +90° yaw toward the rig).

Sim reference (env frame, meters): mug root at (-0.020, 0.000, 0.021).

## Slide task (mug A -> B without tipping)

- A is the mug placement above.
- B (the 09-05 recipe, sim goal (0.285, 0.000) in the rig frame): **30.5 cm from A
  along the table's WIDTH, toward the long side opposite the camera masts**, at the
  same distance from the left arm's base plate as A (45.75 cm forward). Not toward
  the far end: the slide is sideways across the table, about 30 cm.
- Frame note: sim coordinates are in the RIG frame whose origin is the tabletop
  center, x across the table width (positive away from the camera masts), y along
  the length (positive toward the left arm's base plate, which sits at (-0.02,
  +0.4575)), z up. The mug's x = -0.020 is the base plate's own x, not "behind" it.
- Success: mug upright at B, at rest, held there. Tipping or leaving the table is a
  failed trial. In sim the goal is drawn as the table cross in every clip.

## Lift task (pick and carry to a fixed point)

- Same mug placement.
- The carry target is a single fixed point commanded ~25 cm above the table;
  its exact rig-frame projection gets taped during the eval session from the
  sim goal marker.

## Evaluation protocol

- Policies are evaluated from the HOME pose only (the -Play task variants pin
  every episode to home starts; no reset banks in eval).
- Film every trial; success judgments come from the video plus the logged
  metrics, not the reward.
