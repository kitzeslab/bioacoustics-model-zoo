# Changelog

Notable changes to the Bioacoustics Model Zoo. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Parity tests now also run on corner-case audio: a 0.2 s file, digital
  silence, stereo, clipped 16-bit audio and a 37 kHz file. Each run prints a
  table of score differences on the logit and sigmoid scales, over all scores
  and over scores above 0.5.
