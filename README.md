# Impact Studio

I built Impact Studio for **Assignment 4 of the Data Mining and Neural Networks course**. For Exercise 4.4, I explored how a diffusion model learns to generate short impact sounds and what makes a strike on metal sound different from one on wood or cloth.

The studio lets you hear what the model learned. Keep the seed fixed and blend materials, or change one coordinate in the latent space of a variational autoencoder (VAE) to hear how it affects the sound.
Generate a half-second impact, blend metal with wood or cloth, and shape the sound with three latent controls.

**Open [Impact_Studio.html](Impact_Studio.html) in a browser.** The trained weights are embedded. Everything runs offline.

1. Press **Play** to hear the starting sound.
2. Drag the point inside the triangle to blend materials. Keep the seed fixed to compare edits.
3. Adjust brightness, tail energy or bandwidth. Press **New seed** for another variation.
4. Choose **Save WAV** to export 16 kHz mono audio.

The sliders move individual VAE coordinates. They can change several properties at once. See [the control tests](STUDIO.md) for measurements and implementation details.

## Inside the model

The **Inside the model** section lets you explore how the neural network
generates a sound, starting from Gaussian noise.

- Follow the 50 reverse diffusion steps and listen to intermediate states.
- Inspect the input linear layer, residual blocks and predicted noise.
- Expand each residual block to examine its internal operations.
- Modify individual latent coordinates and deactivate decoder feature maps
  to investigate their influence on the generated sound.

The visualizations use the actual activations computed by the trained
model during inference.

A good starting point is to keep the seed fixed and switch between
materials to see how conditioning influences the denoising process.

## Experiments

- [Training notebook](Impact_Diffusion.ipynb) compares PCA, spectrogram and VAE diffusion.
- [Latent exploration](Latent_Exploration.ipynb) covers interpolation, neuron edits, layer changes and five training seeds.
- [Listen.html](Listen.html) plays the six precomputed experiments.

## Python setup

Tested on CPU with Python 3.12. Node.js 18 or later enables the browser engine comparison test.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
jupyter lab
```

See [training and reproduction](TRAINING.md) and [data credits](ATTRIBUTION.md). The clips come from *Greatest Hits* by Owens et al. under CC BY 4.0.
