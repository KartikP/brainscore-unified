# Sun 2025 second-order motion data

Registered dataset and stimulus set: **Sun2025-second-order-motion**.
This plugin owns acquisition, source conversion, human responses, stimulus
metadata and provenance.
The registered [Sun2025-motion-vector-error benchmark](../../benchmarks/sun2025/README.md)
consumes these data through the registries; it needs all 40 scenes unless a
subset of scenes is named.

Study: Sun et al., [Machine learning modelling for multi-order human visual
motion processing](https://doi.org/10.1038/s42256-025-01068-w), Nature Machine
Intelligence (2025).

## Sources and retained evidence

- [Authors' code and participant data](https://github.com/anoymized/multi-order-motion-model),
  revision c5886559b20be313125db0e1ba96baf464eab342, Apache-2.0.
- [Public stimulus archive](https://huggingface.co/datasets/sunana/mateiral-controlled-motion-dataset),
  revision a7e83195986131df109e530efda1c4cbb1f21d6d, dataset card license MIT.
  The source is human_static.zip, 9,878,720,999 bytes.
- The download retains the original PNGs used, per-scene spreadsheets, full
  shuffled trial table, all three human CSVs, the preprocessing notebook,
  presentation code, README and code license.
- source-manifest.json records source URLs and revisions, byte sizes, SHA-256s and
  ZIP CRCs. ZIP reads verify the requested HTTP range and member CRC.
- The prepared manifest records all clip and table hashes, selected scenes,
  conversion settings and source-manifest hash. Native sources stay intact.
  The full build is 1,120 clips; a build of some scenes has complete=false.

## Download and package

Run the packaging on a compute machine, not on a laptop. It needs numpy, pandas,
openpyxl and opencv-python with the FFV1 encoder. The output folder must be new;
existing data is never overwritten.

    python -m brainscore.data package Sun2025-second-order-motion

The script fetches the pinned files, then writes the prepared build to
`$BRAINSCORE_DATA_HOME/sun2025-prepared`, where the loaders read it. The fetch reads
bounded ranges of the archive, so it does not store the 9.88 GB ZIP; it keeps the
source frames it uses in a work folder that is deleted after the build. The GitHub
files are refused when their SHA-256 differs from the pinned value; archive members
are checked against their ZIP CRC.

To keep the fetched source, or to fetch one scene (28 trials) for a first check,
fetch it first and give the folder as the source:

    python -m brainscore.data.sun2025.data_packaging.fetch ~/brainscore-data/sources/sun2025 --scenes 1
    python -m brainscore.data package Sun2025-second-order-motion

    import brainscore
    stimuli = brainscore.load_stimulus_set('Sun2025-second-order-motion')
    human = brainscore.load_dataset('Sun2025-second-order-motion')

Pass `root=` to read another build. Loaders never download. Without a build, they
raise with the packaging command. `load_stimulus_set` checks the SHA-256 of every file the build manifest lists,
the clips included; `load_dataset` checks every listed file except the clips.
A listed file that is missing raises with its path and the packaging command.
The human assembly has presentation, participant and axis dimensions: three
participants and two image axes (x right, y down). A presentation is a scene and
modulation pair after the four human reports are unflipped and averaged. Stimulus
rows also name the flip. Human responses never appear in the stimulus table.

## Exact transformations and limits

The source presentation code uses sixteen 1024-pixel frames at 30 Hz.
Packaging enlarges them 1.5 times, centers the spreadsheet's probed location,
and cuts out a 600-pixel circular aperture. It creates original, horizontal,
vertical and both-axis flips; applies the source's sinusoidal opacity envelope;
and draws the central probe on frame indices 5 through 10 plus the four location
markers. Each output is a lossless FFV1 AVI with 16 frames at 30 Hz.
Where an aperture extends past the source image, the renderer uses the display's
gray background. It does not repeat the nearest image-edge pixels.

This is a raster reconstruction of the target interval. OpenCV interpolation,
8-bit rasterization and dot boundaries are explicitly specified; they are not
claimed to match PsychoPy's GPU rasterization pixel for pixel. Monitor
calibration, visual angle, the cursor/ring interface, feedback, blanks and
repeated interactive noise-matching cycles are not reproduced. The model
experiment requests a numerical motion report instead of adjustment with a
mouse. It is an adaptation with matched measured quantities.

The code's 16/30-second target differs from the paper's rounded 500-ms
description. The model source-selection path in the authors' inference script
also trims to 15 frames. This plugin follows the published human presentation
code's 16 frames, and records that choice.

The preprocessing notebook orders human rows by scene 1 through 40, reverses
the four flips, and averages x/y vectors separately. The loader checks this
alignment using every scene's archived GT coordinates before assigning IDs.
The archived GT is source optical flow multiplied by 1.5/sqrt(2), because the
trial-generation script divided its radius by sqrt(2). This is retained as
archived GT and is not relabeled as physical pixel displacement. Human reported
velocities remain in their recorded displayed-pixels-per-frame units.

Conditions retain the authors' modulation IDs 1..7; no unverified ID-to-name
mapping is invented. Comparison averages model vectors across flips before
calculating direction or speed. All four valid answers are required.

## Files

- `data_packaging/fetch.py`: pinned source acquisition and the source manifest.
- `data_packaging/prepare.py`: reference alignment, rendering and packaging; the script that
  `package_data('Sun2025-second-order-motion')` runs.
- `data.py`: checked stimulus and human-assembly loading.
- `__init__.py`: the local asset, and the dataset, stimulus-set and builder registration.
- `tests/test_data/test_sun2025_data.py`: loading, checksums and the missing-data error;
  the benchmark's tests are in `brainscore/benchmarks/sun2025/test.py`.

There are no neural recordings in this plugin.

## Rebuild

### Sun2025-second-order-motion

- Source: https://github.com/anoymized/multi-order-motion-model (revision c5886559, Apache-2.0) and https://huggingface.co/datasets/sunana/mateiral-controlled-motion-dataset (revision a7e83195, MIT)
- Access: public, no account.
- Needs: numpy, pandas, openpyxl and opencv-python with the FFV1 encoder; the PNG frames of 40 scenes, read in ranges from the 9.9 GB archive (the archive is not stored); a compute machine, not a laptop.
- Command: `python -m brainscore.data package Sun2025-second-order-motion`. Source folder: none: the script fetches the pinned files itself. A folder that holds an earlier fetch (`source-manifest.json` and the files it lists, written by `python -m brainscore.data.sun2025.data_packaging.fetch <new folder>`) is read in its place. Output (or `--output <new folder>`): the folder the benchmarks read, `$BRAINSCORE_DATA_HOME/sun2025-prepared` (`~/brainscore-data/sun2025-prepared` by default). A run into an output that exists is refused: to build again, delete the folder, then run the command again.
- Writes: `clips/` (1,120 lossless FFV1 clips), `stimuli.json`, `human-responses.json`, `source-manifest.json` and `manifest.json` with the SHA-256 of every file.
- Check: the printed counts; no sha1 is recorded for these files
