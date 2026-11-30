# BirdCODE

BirdCODE is developed by Earth Species Project. HawkEars redistributes a
modified regional checkpoint under MIT. The shared backbone is preserved, and
classifier outputs and their prototype groups are limited to the regional mapping.

- [BirdCODE model](https://huggingface.co/EarthSpeciesProject/sed-birdcode)
- [Sound Event Detection source](https://github.com/earthspecies/sound-event-detection)
- [MIT license and copyright notice](BirdCODE-MIT.txt)
- Fine, A., Hoffman, B., et al. (2026). *BirdCODE: Detecting bird communication
  at scale*. bioRxiv. [doi:10.64898/2026.07.31.742086](https://doi.org/10.64898/2026.07.31.742086)

# ConvNeXt architecture configuration

The BirdCODE bundle includes architecture settings adapted from Meta's
[ConvNeXt model configuration](https://huggingface.co/facebook/convnext-base-224-22k/tree/a801e9ad0e52947a4583a14696afbe20decbf89e).
HawkEars removes the unused image-classification label dictionaries. The
published model repository lists Apache-2.0. See the
[Apache License, Version 2.0](ConvNeXt-Apache-2.0.txt).
