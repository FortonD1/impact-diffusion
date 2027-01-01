# How the synthesizer works

The studio uses the original seed 42 model with 64 latent dimensions and a KL weight of 5. The five-run comparison in the notebook found a lower average acoustic distance for PCA. The VAE offers a nonlinear decoder and a latent space we can edit directly.

The browser draws one Gaussian vector and runs 50 DDIM steps for each of the three materials with guidance 1. The triangle sets the weights of a convex combination of those codes. Its corners recover individual material codes. The interior explores combinations the model never explicitly trained on.

The sliders add signed offsets in units of the training standard deviation of each posterior mean. For each feature we selected the unused coordinate with the largest absolute training correlation. A negative correlation reverses the slider direction.

| Slider | Coordinate | Training correlation | Expected direction | Median change |
| --- | ---: | ---: | ---: | ---: |
| Brightness | 28 | 0.604 | 12/12 | +354 Hz in centroid |
| Tail energy | 5 | −0.595 | 9/12 | +0.71 dB late to early energy |
| Bandwidth | 38 | 0.620 | 9/12 | +72 Hz in spectral width |

The test varied each control from −1 to +1 with the other two at zero. It used seeds 100–111, four per material, and held the noise and initial phase fixed within each pair. The [36 paired measurements](results/controls.csv) include changes to all three features. These small checks describe tendencies. They do not measure perceived quality.

## Rebuilding the page

Edit the source in `synth/` and run `python build_synth.py`. The build embeds float32 weights, the noise schedule and the three selected coordinates. No network connection is needed to play or export. Run `python check_controls.py` to regenerate the measurements.

The browser uses its own seeded random generator. An identical Python seed generally gives a different impact. The parity test supplies the same noise and phases to both engines and compares all three material codes, decoder output and Griffin–Lim reconstruction after one and 32 iterations.

The spectrum view shows predicted log magnitudes. Griffin–Lim estimates the missing phase before peak normalization. Playback uses reduced volume. Export saves all 8,192 samples as 16-bit PCM.
