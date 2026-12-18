# Active vision

A model searches natural scenes for a target, or answers a question about an image, by choosing where to look one step at a time. Its behaviour is compared with the eye tracking of people who did the same task. [PROTOCOL.md](PROTOCOL.md) says what the model receives at each step, what it returns, and when a trial ends.

```python
import brainscore
from brainscore import BrainScoreModel


class LooksAroundThenAnswers:
    def reset(self):                                        # a new trial starts
        self.gaze = []

    def __call__(self, row):                                # one step; row['vision:image'] is the path of the full image
        self.gaze.append(row['observation']['gaze_deg'])    # row['instruction'] (first step) is the target or the question
        if len(self.gaze) < 4:
            return {'motor': {'act': 'look', 'x': 5.0 * len(self.gaze), 'y': 0.0}}      # degrees from the image centre
        return {'motor': {'act': 'answer', 'x': 15.0, 'y': 0.0}}


model = BrainScoreModel('looks-around', policy=LooksAroundThenAnswers(),
                        policy_in_channels=('observation', 'vision:image', 'instruction'))
print(brainscore.score(model, 'AV.Zhang2018.Waldo-correct_mismatch'))
```

The `hsp_*` benchmarks also need `behavior:probabilities`, the next fixation over a 10 × 10 grid (100 values).

## Benchmarks

39 identifiers, `AV.<data>-<family>`. `<data>` is `Chen2021.COCOSearch18`, `Zhang2018.NaturalDesign`, `Zhang2018.Waldo`, `Chen2020.AiRD` or `Sood2021.VQAMHUG`.

| family | compared with the participants |
| --- | --- |
| `multimatch` | scanpath shape, direction, length and position |
| `sequence_score` | visited places and their order |
| `correct_mismatch` | how fast targets or answers are found |
| `completed_mismatch` | when the model stops and answers |
| `saccade_jsd` | distributions of saccade direction, amplitude, eccentricity and change of direction |
| `hsp_nss`, `hsp_auc`, `hsp_ll`, `hsp_ig` | prediction of a participant's next fixation from the previous ones; COCO-Search18, Natural Design and AiR-D only |

`AV.Chen2021.COCOSearch18.fixate-correct_mismatch` and `.fixate-saccade_jsd` end a trial when the model fixates the target, for models that cannot answer.

A score is `(raw − floor) / (ceiling − floor)`, at least 0. The ceiling is the agreement between participants (each against the others). The floor is a chance subject in the same loop: one that never answers for the two mismatches, one that looks at uniformly random places for the rest, and the centre-bias map for `hsp_ig`. Both are shipped for the full datasets (`data/references/`).

## Data

Nothing is downloaded automatically: most of the datasets may not be redistributed. Put them in `$BRAINSCORE_DATA_HOME/active_vision/datasets` (default `~/brainscore-data/active_vision/datasets`). Each dataset works on its own. To keep the files elsewhere, point `$AVBENCH_PATHS` to a YAML file with `roots: {vlm_datasets: ..., packaged: ...}`.

| files | download |
| --- | --- |
| COCO-Search18 images | [COCOSearch18-images-TP.zip](http://vision.cs.stonybrook.edu/~cvlab_download/COCOSearch18-images-TP.zip), terms on the [official page](https://sites.google.com/view/cocosearch/) |
| COCO-Search18 scanpaths and targets | a clone of [ViSioNS](https://github.com/NeuroLIAA/visions) |
| Natural Design and Waldo | [Part 1](https://drive.google.com/file/d/1ZvmugJDds-CrwTvhIXmyYVxnniNmx7ce/view) of [VisualSearchZeroShot](https://github.com/kreimanlab/VisualSearchZeroShot) |
| AiR-D fixations | [AiR-fixations.zip](https://drive.google.com/file/d/1HFlX09kRB2lOa6qYihFjQ0Q8KSvxfPcZ/view) of [AiR](https://github.com/szzexpoi/AiR) |
| GQA images and questions, for AiR-D | [images.zip](https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip), [questions1.2.zip](https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip) (`val_balanced_questions.json`) |
| VQA-MHUG gaze | [doi:10.18419/darus-4428](https://doi.org/10.18419/darus-4428), the three `vqa-mhug_*.pickle` files (CC BY-NC-SA 4.0) |
| VQA v2, for VQA-MHUG | [val2014.zip](http://images.cocodataset.org/zips/val2014.zip), [questions](https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip), [annotations](https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip) |

```
VS/coco18_test_dataset/        written by prepare_coco_search18.py, see below
VS/natural_desgin/             (sic) stimuli/stimuli/, targets/target/, gt_target_masks/gt/,
                               psy/naturaldesign_seq.mat, psy/ProcessScanpath_naturaldesign/
VS/waldo/                      stimuli/, target/waldo.JPG, gt/, psy/waldo.mat, psy/waldo_seq.mat,
                               psy/ProcessScanpath_waldo/
VQA/AiR_D/                     AiR-D/images/, GQA/val_balanced_questions.json, air-fixations/fix/,
                               air-fixations/consolidated_answers.json
VQA/VQA_MHUG/                  mhug/vqa-mhug_{gaze,answers,bboxes}.pickle, VQA_v2/VQA_Input_Imgs/val2014/,
                               VQA_v2/VQA_Input_Qs/v2_OpenEnded_mscoco_val2014_questions.json,
                               VQA_v2/VQA_Annotations/v2_mscoco_val2014_annotations.json
```

```bash
python -m brainscore.benchmarks.active_vision.prepare_data.prepare_coco_search18 --visions <clone> --images <unzipped>/images
python -m brainscore.benchmarks.active_vision.prepare_data.check_data      # says what is missing
```

## Where the numbers come from

The raw metrics are the analysis code (`_vendor/`, `metrics/`) of our paper, "Closing the Perception-Action Loop with Human-Aligned Vision-Language Models" ([ICLR 2027](https://openreview.net/forum?id=HhzviI53Cr)), and, for the saccade statistics and the trials that end on the target, of ["Neural signatures of associational cortex emerge in a goal-directed model of visual search"](https://doi.org/10.1101/2025.06.06.658387) (bioRxiv 2025). These points differ:

- The score between chance and human agreement is new.
- An unanswered question never counts as correct.
- The ranges of the saccade distributions are the limits of the grid, not the range of the models compared.
- The paper smooths each predicted fixation map, which alone moves it toward the centre. The chance maps that set the floors are smoothed in the same way, so a flat map scores 0.
- Next-fixation prediction is not scored on Waldo and VQA-MHUG. There, participants predict each other no better than chance.

`test.py` checks the participants' curves of all five datasets against the paper's Figure 2 and its appendix (tests marked `slow`, with the data in place).

## Citation and credits

`BIBTEX` in `benchmark.py` lists these two papers and the papers of the data. Please also cite the data you use.

The metrics build on the methods and code of others. Copied code is in `_vendor/`, with its licences in [THIRD_PARTY_LICENSES.md](_vendor/THIRD_PARTY_LICENSES.md).

| benchmarks | method | code |
| --- | --- | --- |
| `hsp_*` | [Kümmerer and Bethge (2021)](https://arxiv.org/abs/2102.12239); information gain: [Kümmerer et al. (2015)](https://doi.org/10.1073/pnas.1510393112) | [ViSioNS](https://github.com/NeuroLIAA/visions) ([Travi et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/4ea14e6090343523ddcd5d3ca449695f-Abstract-Datasets_and_Benchmarks.html)), with NSS and AUC from [pysaliency](https://github.com/matthias-k/pysaliency). The centre-bias map is also from ViSioNS, computed from [CAT2000](https://arxiv.org/abs/1505.03581) (Borji and Itti, 2015) |
| `multimatch` | [Jarodzka et al. (2010)](https://doi.org/10.1145/1743666.1743718), [Dewhurst et al. (2012)](https://doi.org/10.3758/s13428-012-0212-2) | [multimatch_gaze](https://github.com/adswa/multimatch_gaze) ([Wagner et al., 2019](https://doi.org/10.21105/joss.01525)) |
| `sequence_score`, `correct_mismatch` | [Yang et al. (2020)](https://doi.org/10.1109/CVPR42600.2020.00027) | [Scanpath_Prediction](https://github.com/cvlab-stonybrook/Scanpath_Prediction) |
| whether an answer is correct (AiR-D, VQA-MHUG) | | answer normalization of the [VQA evaluation code](https://github.com/GT-Vision-Lab/VQA) |
