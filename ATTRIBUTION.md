# Data attribution and changes

Greatest Hits, from *Visually Indicated Sounds* (CVPR 2016), by Andrew Owens, Phillip Isola, Josh McDermott, Antonio Torralba, Edward H. Adelson and William T. Freeman.

- Project, authors, paper and licence link — https://andrewowens.com/vis/index.html
- Original archive — https://web.eecs.umich.edu/~ahowens/vis/vis-data.zip
- Dataset licence — [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

The dataset authors do not endorse this project. The data-derived clips, their transformed versions, figures and annotations in the bundle are shared under CC BY 4.0 with the attribution above. Preserve this notice when reusing the excerpts. The reference audio is drawn from the published denoised tracks. Changes include event selection, mono conversion if necessary, resampling, alignment, cropping, fades, DC removal and peak normalization. Model outputs are labelled generated and must not be presented as original recordings.

Source IDs and event times are stored in clips.npz. The manifest contains the selected recordings and their original hit annotations. Original files use the path vis-data/<id>_denoised.wav and time annotations are from vis-data/<id>_times.txt. The source split comes from vis-data/train.txt and vis-data/test.txt. For each split and material in the order metal, wood, cloth we chose recordings with the most labelled hits among those not already assigned. Ties use descending recording ID. See make_manifest.py for this selection logic if you already have the full archive.

The project concerns inanimate object impacts. No videos, identities or speech labels are used. Short background sounds could occur. Screen examples before sharing. Do not treat generated audio as evidence of a real event.
