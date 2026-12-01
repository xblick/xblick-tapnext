# Changelog

## 0.3.0 (prepared, not released)

### Changed

- Durchblick 0.6 (`xblick>=0.6,<0.7`): every topic is in the format of ROS 2 Lyrical on `rmw_zenoh`, and a node of
  0.6 exchanges no data with programs of 0.5. The status goes to ROS's `/diagnostics` with the camera as its
  `hardware_id` (was `<camera>/diagnostics`).
- The queryable moved below the ROS domain: `xblick/<domain>/<camera>/<node>/queries` (was
  `<camera>/<node>/queries`). `xblick-tapnext-queries` asks there; a client of its own builds the key with
  `xblick.topics.own(topics.domain_of(session), ...)`.

## 0.2.9 (2026-11-26)

Slot trackers whose steps wait for nothing, and TensorRT engines for trackers stepped together.

### Added

- `SlotTracker(..., check_slots=False)`: `add` leaves its check of the slots to the caller, so that nothing in a step
  waits for the GPU.
- `model.read_tracks`: several trackers' places and visibilities read back in one copy; `model.to_host` and
  `model.to_device` (pinned, asynchronous) for other small copies.
- `tensorrt.TensorRTNetwork` (optional dependencies `trt`, `tools/setup.sh --trt`): the later frames of trackers
  stepped together in TensorRT engines, built once and kept in an engine directory (default
  `~/.cache/xblick/tapnext/tensorrt`). Four trackers of 64 slots: 10.0 ms a pass against 11.9 ms compiled.

### Changed

- `add`, `free`, the decoys and `SlotTrackers` no longer copy numbers to the GPU or read a mask's count back. The
  queries and states are 0.2.8's exactly.
- `to_model` and `to_pixels` take their scales as numbers (the same values) and any shape `(..., 2)`.

No option, topic or message changes against 0.2.8. docs/design.md, "Steps that wait for nothing" and "TensorRT
engines".

## 0.2.8 (2026-11-22)

Several slot trackers in one network pass.

### Added

- `model.SlotTrackers`: steps several `SlotTracker`s of one network, each on a frame of its own (a window of the
  image, say), in one pass. Each tracker gives what it gives alone, up to float16 rounding (docs/design.md, "Several
  trackers in one pass"). Compiled, four trackers of 64 slots take 12.9 ms in one pass against 20.1 ms one after
  the other (docs/performance.md).
- `warm_up(..., batch=N)` also compiles the shapes of 1 to N trackers stepped together, and raises dynamo's limit of
  graphs per function to 32 for them.

### Changed

- `model.load` wraps each attention of the network: with several frames in a batch, it gets its input laid out
  tokens first in memory. Compiled, the batch-first layout made one small matrix product per token. One frame passes
  unchanged.
- `warm_up` steps the tracker on a frame with `prepare`'s memory layout, so the first real frame compiles nothing more.

No option, topic or message changes against 0.2.7.

## 0.2.7 (2026-11-21)

Fewer synchronisations when slots are freed and filled.

### Changed

- `SlotTracker.free` resets a freed slot's state once (it was reset twice with decoys), and `add` reads the slots'
  state on the CPU once (it read it twice and a decoy mask once): fewer synchronisations when many slots change.

No option, topic or message changes against 0.2.6.

## 0.2.6 (2026-11-19)

Compiled by default, free slots that no longer degrade the tracks, a cheaper catch-up of late masks, and its work in
the status.

### Added

- `--free-slots decoys|future` (default `decoys`): a free slot follows a decoy point instead of being a query of the
  future. Many such queries degraded the real tracks: the model marked many points hidden while they were in view
  (docs/design.md), which drove most of the seeding and so most of the catch-up.
- `--catchup-stride` (default 2): late points catch up over every second kept frame and the frame of each result.
  A quarter fewer model steps; the caught-up points are at most a fifth of a pixel further off (docs/performance.md).
  `1` restores every frame.
- `--max-catchup` (default 30 model steps): a result of an older frame seeds nothing and is counted.
- `--refill` (default 0.5, as before): the share of `--points-per-object` below which an object gets new points.
- Status: catch-up passes, their model steps and the deepest one, frames left out by the stride, results dropped,
  new objects, objects seeded and why (hidden tracks, tracks outside the mask, no tracks), tracks ended, results
  passed over.

### Changed

- `--compile` is `default` (was off): the node compiles its network at its start, before it reads a stream, which takes
  one to two minutes, and says so; then a frame takes about half the time. `--compile none` does not compile. A failed
  compilation ends the node with one line.
- `tools/setup.sh`: `--help`; an unknown option is refused; it stops with the command to run when it is not on Linux
  x86-64, git or uv is missing or the directory is not a git clone; it says when no NVIDIA GPU with driver 580 or newer
  is found and goes on; it lists what it downloads, with sizes and licences, first. What it installs is unchanged.
- An object adopts every track that its object does not claim and that lies in its mask at the result's frame:
  also tracks outside the mask of their own object, not only tracks of objects absent from the result.

Nothing on the wire changed.

## 0.2.5 (2026-11-18)

The Durchblick core 0.5.14.

### Changed

- The node needs `xblick>=0.5.14,<0.6`; uv.lock fixes xblick 0.5.14 (was 0.5.5). No other package changed.
- The node declares itself on the network (core 0.5.9): its name, version, host, process and whole command line on
  `xblick/sessions/<zid>/program`. The terminal interface lists it in its Nodes and Graph tabs.
- The start line says where the node reads its frames, for example `reading the host ring: shm` (core 0.5.8).
- A `--camera` that names a stream (`cam/video2/color`) ends the node with one line that names the camera, instead of
  waiting (core 0.5.7). A router that cannot be reached ends it with one line instead of a traceback.
- A `--connect` to another PC's router in the default mode prints a notice with the three remedies (core 0.5.7).
- A parameter set whose deadline has passed when the node comes to act on it is refused, and the caller raises
  `Expired`. A set meant for another node on the same key is refused (core 0.5.13).
- The pairing default of the core (20 ms since 0.5.11) changes nothing here: `--max-offset-ms` was 20 ms already.
- `tests/test_weights.py`: its check for network use lets an address given as numbers resolve. The core looks up the
  hosts of `--connect` since 0.5.7, to tell whether they are this PC.

### Fixed

- A node that closed its session before its parameters no longer prints a traceback (core 0.5.7).
- Closing no longer raises "Already mutably borrowed" in the thread of the program's declaration (core 0.5.13).

Compatible with earlier clients: nothing on the wire changed.

## 0.2.4 (2026-11-15)

Queries answered at once, a fixed pairing offset and a fixed GPU.

### Changed

- Changed default: `--max-offset-ms` is a fixed 20 ms, no longer half the depth stream's measured frame period. It pairs
  the colour and depth of one capture of the Azure Kinect (up to 17 ms apart) and of the rc_visard (equal stamps). A
  colour frame without a depth frame that close is skipped and counted, as before.
- `--device cuda` is GPU 0, `cuda:N` GPU N. Another value, or a GPU that cannot be used, ends the node with one line.
- The start line says where the model computes (`model on cuda:0`).
- README: how to cite TAPNext++.

### Fixed

- The queryable `queries` answers at once, also while the tracker works on a frame. `source` and `clear` apply from the
  next frame on.
- A `points` query is answered within 2 s: its track ids, or an error, and then no tracks are made of the points.
- `xblick-tapnext-queries` no longer waits past its timeout when Zenoh does not end a query.

Compatible with earlier clients: nothing on the wire changed.

## 0.2.3 (2026-11-14)

- The weights moved out of the checkout into the node's cache directory, `~/.cache/xblick/tapnext/`. `XBLICK_HOME` and
  `XDG_CACHE_HOME` move it, and `--weights-dir DIR` names another directory. Weights at the former place, the
  checkout's `weights/`, are not used. The node prints the command that moves them. In the checkout it is
  `mkdir -p ~/.cache/xblick && mv weights ~/.cache/xblick/tapnext`.
- `--weights-dir DIR` is a new start option and a read-only parameter.
- The message about a missing file names the full download command (`xblick-tapnext --download-only --checkpoint 256`).
- The node needs `xblick>=0.5.5,<0.6`.
- `model.load` takes the weights' directory (`weights.STORE.root`, or `--weights-dir`'s).

## 0.2.2 (2026-11-14)

- The download of the weights is the core's `xblick.weights` (xblick 0.5.3). The node's own copy of that code is
  gone. `weights.py` keeps the node's files, its terms notice and its `STORE`. The options, the messages, and the
  files and their places stay as they were.
- The node needs `xblick>=0.5.3,<0.6`.
- `tests/test_weights.py` keeps the node's own checks. The core's tests cover the download itself.

## 0.2.1 (2026-11-14)

- The node downloads a missing checkpoint at its start, before the model loads. It prints the model's terms, the
  file and its size first. With the checkpoint there it uses no network and writes no file.
- `--download-only` downloads and checks the checkpoint of `--checkpoint`, then exits 0. It needs no camera, Zenoh
  router or GPU, and `--camera` may be left out. `tools/setup.sh` calls it for 256 and 512 after `uv sync` and no
  longer needs curl.
- `--no-download` ends a start at once when the checkpoint is missing and names it. It is a read-only parameter.
- `weights.py` is the one list of the checkpoints. `model.CHECKPOINTS` moved there and gained the file sizes.
- A download goes to `<name>.part` under the lock `weights/.download.lock` and gets its final name after the SHA-256
  check.
- A download is also checked against the exact size in `weights.py`, before the SHA-256.

## 0.2.0 (2026-11-13)

Every name in code, on the wire and on disk is `xblick` now. Only the prose name of the project stays Durchblick.
The node needs the core `xblick` 0.5 and does not work with programs of Durchblick 0.4 (`blick`) or older: run every
program of a setup at 0.5.

| What | 0.1.0 | 0.2.0 |
| --- | --- | --- |
| Repository | github.com/xblick/durchblick-tapnext | github.com/xblick/xblick-tapnext |
| Distribution | `durchblick-tapnext` | `xblick-tapnext` |
| Python package | `durchblick_tapnext` | `xblick_tapnext` |
| Commands | `durchblick-tapnext`, `durchblick-tapnext-queries` | `xblick-tapnext`, `xblick-tapnext-queries` |
| Program name in log lines, the logger and reports | `durchblick-tapnext` | `xblick-tapnext` |
| Core dependency | `blick>=0.4,<0.5`, git main of github.com/xblick/durchblick | `xblick>=0.5.0,<0.6`, github.com/xblick/xblick at 45908e6 |
| Core imports and command | `import blick`, `blick rerun`, `blick play`, `blick param` | `import xblick`, `xblick rerun`, `xblick play`, `xblick param` |
| Links to the core's docs | github.com/xblick/durchblick/blob/main/docs/... | github.com/xblick/xblick/blob/main/docs/... |
| Other nodes named in the docs | `durchblick-sam3` (link github.com/xblick/durchblick-sam3), `durchblick-nemo`, `durchblick-foundationpose`, `durchblick-fast-foundationstereo` | `xblick-sam3` (github.com/xblick/xblick-sam3), `xblick-nemo`, `xblick-foundationpose`, `xblick-fast-foundationstereo` |
| CI | secret `DURCHBLICK_READ_TOKEN` to read the private core | none |

## 0.1.0

The node as `durchblick-tapnext` (Python package `durchblick_tapnext`) on the core `blick` 0.4.
