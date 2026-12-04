# RoboCasa analysis

This folder contains the PrepareCoffee bowl experiment and the audit of saved GRU and causal MS-TCN++ training runs. Run the commands below from the repository root. Inputs and generated outputs go under the ignored `runs/robocasa-analysis/` directory. Set `ROBOCASA_ANALYSIS_DIR` to use a different location.

## PrepareCoffee bowl experiment

The frozen manifests in `bowl/` identify 14 GRU checkpoints and 35 held-out episodes. The evaluation includes all 15 eligible pretraining episodes and a seeded sample of 20 target episodes, with 10 from each kitchen. Target episode 11 was the pilot. Each checkpoint scores both versions of each demonstration on the same half-second grid with its original input window length.

Use the repository's Python dependencies for scoring. Rendering also needs RoboCasa, Robosuite, SciPy, and ImageIO with FFmpeg. The original replay environment used MuJoCo 3.3.1, RoboCasa revision `7bfc60c`, and Robosuite revision `5ce6643`. The plot scripts use ReportLab and pypdfium2.

On a machine with the AWS run folders and the two LeRobot PrepareCoffee exports, stage the inputs:

```bash
python -m analysis.robocasa.bowl.prepare_inputs --runs runs --data robocasa_data
```

This copies the named checkpoints and stages the simulator XML, states, camera metadata, and frame labels for the frozen cohort. The dataset root should contain `{pretrain,target}/PrepareCoffee/lerobot`. To render and score on a second machine, transfer the staged `bowl/` working directory from `ROBOCASA_ANALYSIS_DIR` and set that variable to its parent on the second machine.

```bash
python -m analysis.robocasa.bowl.fetch_study_assets
python -m analysis.robocasa.bowl.render_study --workers 4
python -m analysis.robocasa.bowl.score_pairs
python -m analysis.robocasa.bowl.analyze_pairs
python -m analysis.robocasa.bowl.plot_robustness
```

Asset fetching uses the installed RoboCasa asset registry. Set `ROBOCASA_ASSET_ROOT` if the archives were installed elsewhere, or pass `--registry` with the published RoboCasa asset link manifest. Replays and frame-level metadata are stored under the working directory. Run `score_pairs --watch` during rendering to score each completed pair as it becomes available.

The summary CSV contains clean and bowl macro-F1 over the three PrepareCoffee subtasks, the corresponding drops, and the rate of errors on clean timestamps both checkpoints got right. The figure shows the difference in drops and paired 95% bootstrap intervals. The pretraining cohort resamples kitchens. The target cohort resamples episodes within each of its two kitchens.

## Saved AWS run metrics and losses

Use the AWS run directory containing each run's `run_config.json`, checkpoint, and evaluation files.

```bash
mkdir -p runs/robocasa-analysis/aws
python -m analysis.robocasa.aws.audit_runs runs > runs/robocasa-analysis/aws/audit.json
python -m analysis.robocasa.aws.inspect_audit runs/robocasa-analysis/aws/audit.json
python -m analysis.robocasa.aws.export_loss_history --runs runs
python -m analysis.robocasa.aws.inspect_loss_history
python -m analysis.robocasa.aws.plot_loss_curves
```

The audit recalculates test macro-F1 from saved predictions and matches common endpoints for comparisons. The loss panels show training and validation curves and one test point at the selected checkpoint. The GRU loss-gap summary subtracts the saved checkpoint epoch's training loss from its held-out test loss.
