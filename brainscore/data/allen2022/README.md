# Natural Scenes Dataset on the cortex surface (Allen et al. 2022)

The single-trial responses of the 8 NSD participants on the fsaverage surface: every vertex of the
cortex (327,684) and every image of a participant. Region forms and whole-cortex forms read the same
packaged files. Brain-Score hosts none of these files.

- `load_dataset('allen2022-nsd', 'subj01', noise_ceiling)`: the 1000 shared images by repetition, for
  the vertices whose released noise ceiling (percent, for the mean of 3 repetitions) is above
  `noise_ceiling`.
- `load_stimulus_set('allen2022-nsd')`: the 515 shared images that all 8 participants saw three times,
  with the split of the brainscore_vision Allen2022 benchmarks (412 `train`, 103 `test`). The images
  are the hosted stimulus sets of those benchmarks.
- `load_stimulus_set('allen2022-nsd-1000')`: every shared image (800 `train`, 200 `test`), the hosted sets
  of the brainscore_vision Allen2022 benchmarks on these images. Only participants 1, 2, 5 and 7 saw each of them three times.
- Both shared-image sets also have `fold` and `scene_group`, from `folds.csv` in this folder. `fold` (1 to 5):
  fold 1 is the `test` images; folds 2 to 5 are a fixed cut of the `train` images (seed 1000). `scene_group`
  (1 to 5): k-means with 5 centres on the COCO supercategories that the annotations of each image name (12
  values of 0 or 1 per image). `data_packaging/folds.py` made the file from the COCO 2017 instance annotations
  and the NSD image table; its docstring states the sources and the steps. You need neither source: the file
  is committed.
- `regions.csv`: the regions of the region values of the whole-cortex benchmarks (V1, V2, V3, V4, IT,
  `dorsal_lateral`; every other vertex is `other`), by the atlas labels of `vertices.npz`. A vertex is in the
  region of the first row whose `atlas` label it has (`area` is the name of that label in the atlas colour table).
  V1 (Kastner2015 V1v, V1d), V2 (V2v, V2d), V4 (hV4) and IT (the `ventral` label of the NSD `streams` atlas) are
  the regions of the brainscore_vision Allen2022 surface benchmarks; V3 is Kastner2015 V3v and V3d;
  `dorsal_lateral` is the `midlateral`, `midparietal`, `lateral` and `parietal` streams labels and the Kastner2015
  areas TO1 to SPL1. The atlases are the NSD fsaverage files `Kastner2015.mgz` (Wang et al. 2015, Cerebral Cortex
  25:3911) and `streams.mgz` (NSD), whose colour tables have the sha1 of `nsd_source_sha1.csv`.
- `load_dataset('allen2022-nsd-means', 'subj01', noise_ceiling)`: every image of a participant (the 1,000
  shared, then its own), the mean over its repetitions.
- `load_dataset('allen2022-nsd-noise-ceiling', 'subj01')`: the noise ceiling of each vertex, from `ncsnr.npy` alone.
- `load_stimulus_set('allen2022-nsd-images', 'subj01')`: the images of one participant from the NSD image file
  (`package_data('allen2022-nsd-images', part='subj01')`): its own images (`train`) and the 1,000 shared
  (`test`), in the order of the rows of `allen2022-nsd-means`.

The packaged values are those of the brainscore_vision Allen2022 surface assemblies on their four
regions (V1, V2, V4, IT), before the second z-score: the same source files and the same steps, without
a region mask. Checked on all 8 participants: largest difference 1e-6.

The responses are on the common surface. The NSD manual states that these files have one more
interpolation step than the files in a participant's own space.

## Rebuild

### allen2022-nsd

- Source: the Natural Scenes Dataset, https://naturalscenesdataset.org (Allen et al. 2022, Nature Neuroscience 25:116-126): the single-trial responses of the NSD experiment on the fsaverage surface, version 3 (betas_fithrf_GLMdenoise_RR), with the noise ceiling files, the experiment design and the fsaverage atlas labels. The NSD Terms and Conditions apply.
- Access: public store, after you agree to the NSD Terms and Conditions and fill out the NSD Data Access form (https://cvnlab.slite.page/p/dC~rBTjqjb/How-to-get-the-data). No account is needed for the download.
- Needs: nibabel, scipy; per participant 28 to 37 GB to download (on the disk for one participant at a time) and 17 GB of output, 279 GB to download and 127 GB of output for all 8; measured on a laptop from files on a local disk: about 3 minutes per participant, 4 GB of memory.
- Command: `python -m brainscore.data package allen2022-nsd`. Source folder: none: the script downloads the files it needs from the public NSD store into `$BRAINSCORE_DATA_HOME/sources/nsd`; a stopped run resumes with the files that are there, and the session files of a participant are deleted when that participant is packaged. A folder with the layout of the NSD store (`nsddata_betas/`, `nsddata/`) given as the source is read where it is, and nothing in it is deleted. Output (or `--output <new folder>`): `~/brainscore-data/packaged/allen2022-nsd`. A new run on this output says "nothing to do" when each file that its build.json lists agrees, and else builds it again in full. One part only: add `--part <part>` (a part as Writes states); a part that is absent or does not agree is built again in full, and a part whose shared tables differ from those of the output is refused. The command without `--part` builds every part again when any part or shared table differs, so it works in every state.
- Writes: `vertices.npz` (hemisphere, vertex index, atlas labels, a mask for each of V1, V2, V4, IT) and per participant `subjAA/`: `betas_mean.npy` (images x 327,684 vertices: each vertex z-scored within its session, the mean over the repetitions that have data), `shared_per_rep.npy` (the 1000 shared images by repetition), `ncsnr.npy`, `n_reps.npy`, `nsd_id.npy`, `missing.npz`, `done.json`. A part: `subjAA` (one participant, subj01 to subj08).
- Check: the printed counts; no sha1 is recorded for these files

### allen2022-nsd-images

- Source: the Natural Scenes Dataset, https://naturalscenesdataset.org (Allen et al. 2022): the NSD images (`nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5`, 73,000 images of 425 x 425 pixels, about 37 GB) and the experiment design. The NSD Terms and Conditions apply, and those of the COCO images.
- Access: public store, after you agree to the NSD Terms and Conditions and fill out the NSD Data Access form (https://cvnlab.slite.page/p/dC~rBTjqjb/How-to-get-the-data). No account is needed for the download.
- Needs: h5py, Pillow; 37 GB to download once (kept on the disk until you delete it); about 3 GB of output per participant (1 GB for the shared images, written once). Not measured on the full file yet.
- Command: `python -m brainscore.data package allen2022-nsd-images`. Source folder: none: the script downloads the image file and the experiment design from the public NSD store into `$BRAINSCORE_DATA_HOME/sources/nsd`, each checked against its sha1 in `nsd_source_sha1.csv`. A folder with the layout of the NSD store (`nsddata_stimuli/`, `nsddata/`) given as the source is read where it is, and nothing in it is deleted. A downloaded image file stays in the sources folder for the next participant: delete it when every participant is packaged. Output (or `--output <new folder>`): `~/brainscore-data/packaged/allen2022-nsd-images`. A new run on this output says "nothing to do" when each file that its build.json lists agrees, and else builds it again in full. One part only: add `--part <part>` (a part as Writes states); a part that is absent or does not agree is built again in full, and a part whose shared tables differ from those of the output is refused. The command without `--part` builds every part again when any part or shared table differs, so it works in every state.
- Writes: `images/nsd_XXXXX.png` (each image of a participant, written once for all participants) and per participant `subjAA/`: `stimuli.csv` (stimulus_id, nsd_id, image_file, split: `test` for the 1,000 shared images, `train` for the own; pixels_sha1: the sha1 of the pixel bytes of the source) and `done.json`. A part: `subjAA` (one participant, subj01 to subj08).
- Check: the printed counts; no sha1 is recorded for these files
