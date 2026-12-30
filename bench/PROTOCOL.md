# Protocol

Written and committed before the held-out datasets were measured.

**Development set.** The datasets listed in `bench/dev.txt`. Every threshold in `src/wristwatch/clock.py` was chosen while looking at these.

**Held-out set.** `bench/heldout.txt`, picked by rule and not by hand: all public, ungated LeRobot datasets among the 3,000 most downloaded on 2026-12-30 that have a wrist, hand or gripper camera and a joint or pose log, at least 10 episodes and at least 9 fps, minus simulated and generated ones, at most two per owner, minus everything in the development set. The first 60 by downloads.

**What is measured**

1. *Planted offsets.* In held-out datasets, one episode at a time gets its log moved by a random amount within 200 ms while the others stay as they are. Reported: the error of the recovered change, over the episodes the tool calls sure and over all of them, and how many it calls sure.
2. *Planted gaps.* 2 to 8 frames are cut out of the middle of one video. Reported: how often the change is found, and how often a change is claimed in an untouched episode.
3. *An answer key.* DROID's raw recordings hold hardware stamps for every picture. The spread of the measured offset against those stamps, over 13 labs, bounds the error on real clocks.
4. *Another tool.* physlint 0.6.1, rule `temporal.signal_alignment`, on the same episodes with the same plants, written out as real LeRobot datasets.
5. *The survey.* Offsets of the held-out and development datasets as published.

A held-out number is quoted from the first complete run. If the code changes afterwards, the change and both numbers are reported.

## Log

- First complete held-out run on the commit "Step detection, Ray operator, benchmark scripts. Frozen before the held-out run": the numbers in the README and on the page.
- Support for world2cam matrices and gyroscopes was added afterwards. A second run on the final code changed 10 of 748 readings, all from a dataset whose log is now read through another column, and none of the summary numbers by more than one reading.
