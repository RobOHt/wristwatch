# Wristwatch

**Measures how far a robot's video runs ahead of or behind its motion log, from the content alone.**

Try it in the browser: https://roboht.github.io/wristwatch/

![The page, with a wrist camera clip and two curves that line up once the log is moved](docs/uat/chromium-desktop-top.png)

A robot recording is a video and a motion log kept by two clocks. If they disagree by 70 ms, every training row pairs a picture with the wrong pose. LeRobot's `timestamp` column cannot show it, because it is written as a perfect grid.

```
$ uvx --from git+https://github.com/RobOHt/wristwatch wristwatch check lerobot/svla_so100_pickplace --episodes 6

observation.images.wrist  (driven by observation.state)
  video lags behind the log by 57 ms (1.7 frames), 6 of 6 episodes measured
    episode      2    -55.7 ms  [-59, -52]  explains 61%
    episode      3    -58.6 ms  [-62, -54]  explains 63%
    ...
```

It reads LeRobot v2 and v3 from the Hub or from disk and fetches only what it needs. It needs no calibration target, robot model, camera intrinsics or GPU.

## What it found

- **ABC-130k runs on two clocks.** In 240 episodes sampled evenly from `lerobot/abc_130k_v3_train`, the arm log runs about 70 ms late at stations with 4:3 and 16:9 pictures, and about 16 ms early at the 16:10 stations. 18 source recordings from 4:3 stations (in Voxel51's mirror) show 75 ms at their own time stamps, and a separate check on the gripper gives 70 ms.
- **40 of 68 public datasets are off by a frame or more**, and in 39 of those the video is late, often by no more than ordinary camera latency. Copies of DROID and ABC-130k, simulated data and datasets with fewer than five sure episodes are not counted.
- **DROID is fine.** The picture and pose in one row are about 10 ms apart.

## How it works

1. **Picture to motion.** Optical flow (OpenCV DIS, CPU) between neighbouring frames, reduced to the median flow in 4 x 6 cells.
2. **Log to motion.** The step between two frames, from an end effector pose (body twist), joint angles (joint steps times the joint positions, a learned stand-in for the Jacobian) or a gyroscope.
3. **One model per rig.** A ridge regression from logged motion to flow, always fitted on the *other* episodes.
4. **One clock per episode.** The episode's log is slid in time under the fixed model, and the offset that predicts the video best wins. Offsets and model are refined together for up to three rounds.
5. **An interval, or "can't tell".** A block bootstrap gives the 90% interval. If the log explains under 10% of the motion, or the interval is wider than two frames or 50 ms, there is no reading.
6. **Steps.** Two offsets are tried for each episode, to catch frames lost in the middle.

A positive offset means the log is late: the picture at time t shows the pose the log reports at t + offset.

## How it was tested

| Test | Result |
| --- | --- |
| 100 raw DROID recordings from 13 labs, against the camera driver's image time (`frame_received`) | median +2.9 ms, 90% within 11.8 ms, interval holds the median in 92% |
| Planted shifts, 494 sure readings from 47 of 54 held-out datasets | median error 0.8 ms, 95% within 6.2 ms, 0.4% off by more than 33 ms |
| Share of held-out readings that are sure | 67% |
| Planted gaps of 2 to 3, 4 to 5 and 6 to 8 frames | found 59%, 81% and 73%; a step is claimed in 1.4% of untouched episodes |
| 96 episodes shifted by 3 or 6 frames in eight datasets | found 75 with 3 false alarms in 384, [physlint](https://github.com/pranayjoshi/physlint) 0.6.1 found 3 with 3 |
| Simulated dataset, true offset 0 | -0.6 ms |

The rules for the held-out test were [committed before it was run](bench/PROTOCOL.md), and the numbers are from the first complete run. physlint's rule is off by default, its author calls it noisy, and the tool checks some forty other things that Wristwatch does not.

**RAFT was not worth it.** On 39 DROID recordings RAFT small on the GPU stays within 12.0 ms and DIS on the CPU within 11.1 ms.

**Does the offset matter to a model?** A small network that predicts the picture's motion from one row of the arm log, and is told the station type, explains 33% of it at the 4:3 and 16:9 stations of ABC-130k as published and 40% with the offset corrected. With eleven rows of context it finds the offsets by itself and the correction adds little or nothing. So this matters for short histories and mixed rigs, not for every model.

## Limits

- It needs a camera that rides on something logged, and at least three episodes from the same rig. Datasets merged from many rigs mostly come back as "can't tell".
- It says that two clocks disagree, not which one is wrong. If a policy will run on the same rig with the same delay, correcting only the training data creates a mismatch.
- It searches 400 ms either way (`measure(reach_ms=...)`), and assumes one offset per episode or one jump. Slow drift gets a single number.
- The interval covers noise within one recording and is a little narrow. The two wrists of an ABC-130k episode agree within their intervals 78% of the time.
- Hands or objects that fill the picture hide the wrist's motion.
- Egocentric video works with a clean head pose or gyroscope. Of the four head-worn sets tried, one could be read in full.
- Each dataset in the survey was sampled with ten episodes or fewer. These are samples, not audits.

## Use it

```python
import numpy as np
from wristwatch import Episode, JointLog, measure, shift_rows, video_flow

episodes = [
    Episode(name, video_flow(path), frame_times_ms, JointLog.build(log_times_ms, joints))
    for name, path, frame_times_ms, log_times_ms, joints in recordings   # three or more, same rig
]
report = measure(episodes)
fixed, has_data = shift_rows(joints, report.readings[0].offset_ms, fps=30)
```

As a Ray Data pipeline, with decoding and flow in parallel tasks:

```python
from wristwatch.ray_op import check_dataset          # pip install "wristwatch[ray] @ git+https://github.com/RobOHt/wristwatch"
readings = check_dataset("lerobot/svla_so100_pickplace", episodes=50).to_pandas()
```

`wristwatch check ... --limit-ms 40` exits with 1 when an episode is further off than that, and with 2 when a camera could not be measured, for CI.

On macOS, Python prints a warning that two copies of `libavdevice` are loaded, because PyAV and OpenCV each bring one. It did no harm here.

## Development

```
uv sync
uv run pytest
uv run ruff check src tests
```

`bench/` holds every script behind the numbers and their raw results (`bench/results_*.json`). `bench/site_data.py` turns those into `docs/data.json`, which fills in the charts and most numbers on the page. `tests/test_page.py` checks the rounded ones in the text. The page is tested in Chromium and WebKit with `tests/web/flows.mjs`.

Built by [Robin Zhong](https://github.com/RobOHt) with Claude Code. Apache 2.0. Clips from ABC-130k (Apache 2.0), svla_so100_pickplace (Apache 2.0), DROID (CC BY 4.0) and handumi-towel-raw-562 (CC BY 4.0), each cut to nine seconds. Not affiliated with any of them.
