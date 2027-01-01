# Rebuilding the experiments

Run these commands from the repository root after installing the dependencies. Training replaces the supplied checkpoints. Evaluation replaces the corresponding audio and tables.

```bash
python train.py
python train_unet.py
python evaluate.py
python compare.py
python train_study.py
python study.py
python train_latent.py
python evaluate_latent.py
python train_repeats.py
python stability.py
python explore.py
python intervene.py --report
python listening.py
```

The first six scripts cover the PCA and U-Net models, prediction targets and guidance. The next two compare VAE configurations. The repeated runs reuse the seed 42 checkpoints and fit seeds 43–46 with the original PCA transform. To repeat a subset, use `python train_repeats.py --seeds 43 44`.

After rebuilding, run both notebooks in order to refresh their outputs. The written interpretations refer to the supplied CPU runs. Training results may vary across environments.

## Exploring the trained network

Each command writes the original and modified sound to `new_audio/edit.wav`.

```bash
python intervene.py --coordinate 28 --value -1.5
python intervene.py --units 757 786 --gain 0
python intervene.py --layer 3 --whole-layer --gain 0.5
python intervene.py --skip 1
```

Use `python generate.py wood --model latent --config strong` for fresh samples. To update the standalone synthesizer after retraining, run `python build_synth.py` followed by `python check_controls.py`. The control test requires Node.js 18 or later.
