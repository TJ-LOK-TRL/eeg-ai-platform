# Experiments behind the paper

Every number in the paper (CIAWI 2026) comes from a script in this folder or from a run of the site, except the published
figures it compares with (see the end of this file). The scripts import the engine (`src.*`) for its models,
datasets and encoders, but each one carries its own protocol (splits, selection,
scoring), so the paper does not depend on the engine's own study scripts. Every
result file records the engine's commit (`provenance.py`); results of earlier runs,
kept for the record, are in `before_*/` folders next to them.

Run from the platform's root, in the engine's Python environment (the engine is the folder
`ENGINE` points at, by default `eeg-ai-platform-engine` next to this repository):

    source paper/experiments/env.sh
    python paper/experiments/<path>.py

## Layout

    provenance.py           the engine's commit, written into every result
    site_results.py         a site run's stored results, from site/stored_runs/ (exported from the
                            site's database: timings and results of every run used here)
    verify_release.py       the platform and the engine together: the backend loads, every catalog
                            builds, every spec behind the paper validates (no data, no GPU)
    equivalence/            canvas-built networks vs the engine's reference classes, bit for bit
    inner_speech/           the audited Thinking Out Loud results
        trials.py               the trials every script reads, as a site experiment reads them
                                (the engine's TrialPipeline; windows in seconds after the cue)
        compare_site_script.py  each leak-free site run against its script, subject by subject
        <study>/                one folder per study:
            leaky.py                the published protocol
            leak_free.py            the same method, selection on training data only;
                                    (itc) --cross-fit: each training trial measured against
                                    references from the other training folds
                                    (results/leak_free_cross_fit.json)
            permutation.py          (motif_sync) the published protocol on labels shuffled
                                    within each session
            seed_spread.py          (bruteextratree) every seed's dev and test accuracy in the
                                    leak-free split
            site_spec_notebook_split.py  (nettrast) the site's compiled experiment run in the
                                    engine with the notebook's unstratified split, from before the
                                    site's evaluator could leave it unstratified (the site's run,
                                    results/site/notebook_run.json, now does)
            run.py                  (bilstm) the protocol over a grid of sizes; no leak identified
            canvas/                 (bilstm, nettrast) the networks as canvas specs
            results/                the JSON each script writes; results/site/ the site runs'
                                    compiled specs and ids
    motor_imagery/<model>/  published architectures on BCI Competition IV 2a, session T -> E
                            (positive controls), each in its authors' full protocol:
        config.yaml             the experiment, as a raw engine spec
        config_online.yaml      (eeg_simpleconv) its variant without test-session statistics
        results/engine_*.json   run_engine.py on a config (the engine's reference class)
        results/site_spec*.json the spec the site compiled from its canvas graph
        results/site_run*.json  the site run started from it (experiment and run ids)
        results/engine_site_spec*.json  run_engine.py on that spec
        results/before_*/       earlier runs (older engine, or a partial protocol)
    motor_imagery/ifnet/canvas/ IFNet as a raw canvas spec, its input the FilterBank's two stacked bands
                                (saved on the site as 'IFNet (filter bank input)')
    motor_imagery/run_engine.py runs one config (or a site spec) directly in the engine
    motor_imagery/compare_site_engine.py  each site run against the engine's run of its spec
    site/                   site experiments built from the configs above:
        compile/                the site's own frontend code, bundled: compile.cjs compiles
                                experiment graphs to specs, canvas_from_yaml.cjs turns a raw
                                network spec into a canvas graph (both generated: npm install in
                                frontend/, then node paper/experiments/site/compile/build.mjs)
        runs.py                 shared: graph nodes, compiling, saving canvas models and
                                pipelines, starting runs (with the engine's commit)
        motor_imagery_experiments.py  the five networks; checks each compiled spec against its config
        inner_speech_experiments.py   the motif synchronisation, ITC, BruteExtraTree, BiLSTM and
                                      NetTraST leak-free experiments
    Site runs use the engine the workers imported when they started: restart them after an
    engine change.

`.cache/` folders hold extracted features and are not versioned.

## What each comparison shows

- equivalence: a canvas network equals the reference class (weights, outputs, gradients);
  `inner_speech/nettrast/canvas/verify_canvas.py` does the same for the NetTraST notebook class.
- site run vs `run_engine.py results/site_spec.json` (`compare_site_engine.py`): the site adds
  nothing to the engine run (identical per subject).
- site run vs `leak_free.py` (`compare_site_script.py`): the platform reproduces an independent
  script (identical per subject, with the same choice in every fold, for motif_sync, itc and
  bruteextratree).
- `engine_config.json` vs site run (motor imagery): reference class vs canvas network. The
  networks are the same (equivalence) and draw their initial weights from the same
  distributions (equivalence, same_initialisation); the draws themselves differ.

## Seeds

Every result in the paper's tables is the mean over seeds 42 to 46, except two: BruteExtraTree's
leaky protocol, which leaves nothing to chance, and Table 2's site column, one run with seed 42
(below). The rule: a seed varies only what is drawn at random and cannot be copied from the
authors. That is what their code leaves unfixed, and the initial weights even where it sets a
global seed (IFNet, ShallowConvNet, SCCNet): the same seed in other code draws other weights.
The division *scheme* (sessions T/E, 5 folds, 4 folds, a 70/30 or 80/20 split) is always the
authors'; only the *draw* inside it varies, and only where the authors' code does not fix it. A split we added to the authors' protocol (a leak-free dev or validation split, or a
random validation set standing in for one the authors' code takes otherwise) is ours, so the
seed draws it too.

| # | Result | Seeds | What the seed draws | What stays fixed |
|---|---|---|---|---|
| 1 | ShallowConvNet | 42-46 | training: initial weights, batch order, dropout | the competition's T/E sessions |
| 2 | EEGNet | 42-46 in each of the 3 validation blocks (15 runs) | training | the author's three validation blocks of session T |
| 3 | SCCNet | 42-46 | training, and the validation trials: a random, stratified 1/8 of session T (ours, in place of its authors' code's scattered trials), the evaluator's `random_state` set to the seed (`variants.py`; 42 is the engine's default) | T/E |
| 4 | IFNet | 42-46 | training | T/E |
| 5 | EEG-SimpleConv (and its online variant) | 42-46 | training | T/E |
| 6 | Motif synchronisation | 42-46 | the trials in each of the 5 folds, the inner folds included | the paper's 5-fold scheme; given the folds, the SVM and the ranking are deterministic |
| 7 | ITC | 42-46 | the trials in each of the 5 folds | the paper's 5-fold scheme |
| 8 | BruteExtraTree | leaky: none; leak-free: 42-46 | leak-free: the dev split (25% of the training split, ours) | the notebook's stratified 70/30 split (random_state=42, from its commented line); its 2500 tree seeds are the method's own search |
| 9 | NetTraST | 42-46 | training: initial weights, random 1 s crops, batch order; leak-free: the validation split (20% of the training split, ours) | the notebook's unstratified 80/20 split (random_state=1) |
| 10 | BiLSTM | 42-46 | the 4 folds, the validation trials, training | the paper's 4-fold scheme |

In Table 1 both columns, the engine's reference class and the site, run every seed (the site
equals the engine run of its own spec in all 40 runs, `compare_site_engine.py`). In Table 2 the
scripts run every seed and the site column is one run with seed 42. For Motif Synchronization, ITC
and BruteExtraTree, `compare_site_script.py` checks it against the script's run with the same
seed; the two networks train with other code, so their site runs are compared with the scripts'
spread over seeds. The site's NetTraST run draws its validation split with random_state 1, as
`leak_free.py --seed 1` (the engine's evaluator draws both splits with one random_state, and the
test split is the notebook's, random_state 1).

Each script takes `--seed`. In the inner speech scripts but NetTraST's, the default is 42 and
writes the paper's files unchanged, and any other seed writes `_seedN` files next to them.
NetTraST's default is 1, the notebook's, and its files always carry the seed (`_seed42`). In the
two motor imagery scripts, `--seed N` writes the `_seedN` files that Table 1 averages; without
it, the run takes the engine's default seed, 42, and writes the unsuffixed files of the first runs:

    python paper/experiments/motor_imagery/run_engine.py paper/experiments/motor_imagery/<model>/config.yaml --seed N [--block B]
    python paper/experiments/site/motor_imagery_experiments.py --only <model> --seed N [--block B] --start
    python paper/experiments/inner_speech/motif_sync/leaky.py --all-trials --every-k --seed N
    python paper/experiments/inner_speech/motif_sync/leak_free.py --seed N
    python paper/experiments/inner_speech/itc/features.py --folds --seed N
    python paper/experiments/inner_speech/itc/leaky.py --error relative --seed N
    python paper/experiments/inner_speech/itc/leak_free.py --folds --error relative --seed N
    python paper/experiments/inner_speech/bruteextratree/leak_free.py --seed N
    python paper/experiments/inner_speech/bruteextratree/seed_spread.py --seed N
    python paper/experiments/inner_speech/nettrast/leaky.py --network notebook --seed N
    python paper/experiments/inner_speech/nettrast/leak_free.py --network notebook --seed N
    python paper/experiments/inner_speech/bilstm/run.py --seed N

The summaries over seeds:

    python paper/experiments/motor_imagery/repetitions.py   # Table 1: per subject the mean over runs, then over subjects
    python paper/experiments/inner_speech/seeds.py          # Table 2: as Table 1, and each seed's mean and the range over seeds

## Published figures

The papers' own numbers, which no script here produces:

- ShallowConvNet 73.7: Schirrmeister et al. 2017, Table 2 (cropped training, 0-38 Hz); for this
  network cropped and trialwise training do not differ significantly (Fig. 13).
- EEGNet 66-68: its author, arl-eegmodels issue #7, for this protocol. 73.7 is Salami et al.
  2022's re-evaluation (retraining epochs chosen per subject by test accuracy).
- SCCNet 63.5: Wei et al. 2019, Fig. 3 (the mean of its bars; Fig. 2(c) reads about 62.3),
  (Nu, Nt) = (22, 1); 74.1 is its Table I, with
  transfer from the other subjects. 80.25: the EEG-KD paper, with the recipe used here
  (CECNL/EEG-KD). 71.95: MAtt (Pan et al. 2022), the same lab, on this split.
- IFNet 78.21 +- 13.51: Wang et al. 2023 (also results.png in the authors' repository); the
  paper chooses its learning rate among eight by cross-session accuracy.
- EEG-SimpleConv 78.4 (Table II, offline within-subject) and 70.0 (Table III, online):
  El Ouahidi et al. 2024.
- Motif synchronisation 43.7 +- 4.3: Abreu et al. 2026.
- ITC 59.6 (SVM): Lopez-Bernal et al. 2024.
- BruteExtraTree 46.6: Radwan et al. 2025.
- NetTraST 40.8 +- 3.6: Gallo and Corchs 2024, also the result printed by their notebook. The
  303 to 494 epochs at which each subject's training stopped (the paper says 1000) are also
  read from that notebook's printed output.
- BiLSTM 36.1: Gasparini et al. 2022. The +- 2.4 is the standard deviation of its Table 2's ten
  per-subject accuracies (the paper's +- 5.4 is the mean spread over folds); each of those ten
  is an exact fraction k/N, N being the subject's trials over all three conditions (checked by
  hand against the dataset's trial counts).
