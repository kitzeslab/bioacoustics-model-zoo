# bioacoustics-model-zoo
Pre-trained models for bioacoustic classification tasks

Suggested Citation
> Lapp, S., and Kitzes, J., 2025. "Bioacoustics Model Zoo version 0.14.2". https://github.com/kitzeslab/bioacoustics-model-zoo


## Set up / Installation

### Option 1: Install from PyPI (Recommended)

1. Create a python environment (3.11-3.13 supported) using conda or your preferred package manager:

```bash
conda create -n bmz python=3.11
conda activate bmz
```

2. Install the package with your desired model dependencies:

```bash
# Basic installation (core functionality only)
pip install bioacoustics-model-zoo

# Install with specific model dependencies
pip install bioacoustics-model-zoo[hawkears]  # For HawkEars models
pip install bioacoustics-model-zoo[birdnet]   # For BirdNET V2 model (BirdNET V3 needs no extras)
pip install bioacoustics-model-zoo[tensorflow] # For TensorFlow models (Perch, YAMNet)
pip install bioacoustics-model-zoo[birdset]   # For BirdSet models
pip install bioacoustics-model-zoo[perch]   # For Perch models

# Install all optional dependencies
pip install bioacoustics-model-zoo[all]
```

### Option 2: Install from GitHub (Development)

1. Create a python environment:
```bash
conda create -n bmz python=3.11
conda activate bmz
```

2. Install from GitHub:
```bash
pip install git+https://github.com/kitzeslab/bioacoustics-model-zoo
```

For a specific version:
```bash
pip install git+https://github.com/kitzeslab/bioacoustics-model-zoo@0.12.2
```

To contribute or work on the code, see [development.md](development.md) for setting up a development environment, running tests, and the release procedure.

3. Install additional dependencies as needed:
```bash
# For HawkEars models
pip install timm torch torchvision torchaudio

# For BirdSet models  
pip install torch torchvision torchaudio transformers

# For TensorFlow models (Perch, YAMNet)
pip install tensorflow kagglehub resampy # resampy is only for YAMNet

# For BirdNET V2 (Note: LiteRT not available on Windows yet)
pip install ai-edge-litert
```

> Note that tensorflow installation sometimes requires careful attention to version numbers, see [this section below](#tensorflow-installation-in-python-environment)

You can now use the package directly in python:
```
import bioacoustics_model_zoo as bmz
model = bmz.HawkEars()
model.predict(audio_files) 
```

See a description of each model and basic usage example below. Also see the transfer learning tutorials on OpenSoundscape.org for detailed advice on fine-tuning models from the Bioacoustics Model Zoo. 

If you encounter an issue or a bug, or would like to request a new feature, make a new "Issue" on the [Github Issues page](https://github.com/kitzeslab/bioacoustics-model-zoo/issues). You can also reach out to Sam (`sam.lapp@pitt.edu`) for more specific inquiries. 

# Basic usage

### List: 

List available models in the GitHub repo [bioacoustics-model-zoo](https://github.com/kitzeslab/bioacoustics-model-zoo/)

```python
import bioacoustics_model_zoo as bmz
bmz.list_models() 

# or, for short textual descriptions: 
bmz.describe_models()
```

### Load: 

Get a ready-to-use model object: choose from the models listed in the previous command
```python
model = bmz.BirdNET_V2()
```

### Inference:

Species classification models will have methods for `predict`, `embed`, and `train`.

For instance, use a classification model to generate class presence predictions on an audio file: 

```python
audio_file_path = bmz.birds_path # path to a 10-second audio clip
model = bmz.BirdNET_V2()
scores = model.predict([audio_file_path],activation_layer='softmax')
scores
```

# Model list

### [HawkEars V2](https://github.com/jhuus/HawkEars)

Install the HawkEars package (version 2.3.0 or later)
```
pip install "hawkears>=2.3.0"
```

Usage: 

```python
import bioacoustics_model_zoo as bmz
m = bmz.HawkEars2()

# get dataframe with arbitrary-length labels of detected species, one label per row
# this function applies HawkEars post-processing, such as location/date filtering and score heuristics
m.label(['test.wav'])

# additional customization options include:
m.label(
    'test.wav',
    threshold=0.2, #minimum score retained in returned labels
    include_lowband_classifier=False, # True by default, separate classifier for RUGR/SPGR
    class_names="scientific", # use alpha, scientific, common, or ebird for class naming convention
    region="US-PA", # location based filtering, for limited set of supported ebird regions
    date="0601", #MMDD or YYMMDD of date, for filtering
)

# get scores on 0.25 second frames for all classes, as computed by HawkEars
# (ensemble average, plus the low-band classifier for Ruffed and Spruce Grouse)
# pass heuristics=True to apply HawkEars score heuristics
m.predict_frames(['test.wav'])

# optional location/date filtering (same arguments as label()):
# species HawkEars considers rare for the location and date get NaN scores
m.predict_frames(['test.wav'], region="CA-ON", date="0601")

# create table of 3s clip scores for all classes: max of the frame scores in each clip
# output matches other opensoundscape/bmz classifiers
m.predict(['test.wav'], num_workers=1, batch_size=64)

# faster CPU inference: `pip install openvino`. HawkEars (britekit) then automatically runs
# the ONNX models with OpenVINO whenever device="cpu" (no other changes; ~7x faster than PyTorch CPU in benchmarking/RESULTS.md)

# note that in general, you can also initialize the file with a config file with customization of inference parameters (see documentation on HawkEars repo)
```

> Note: the models used are the ones bundled with the installed HawkEars package version.

> Note: training and embedding are not supported by this implementation of HawkEars v2.x

> HawkEars v1.x models are implemented separately in the `HawkEars` class.

### [Perch V2](https://www.kaggle.com/models/google/bird-vocalization-classifier)

Classification and embedding model trained on a large set of annotated bird vocalizations

Preprint:
> van Merriënboer, B., Dumoulin, V., Hamer, J., Harrell, L., Burns, A., & Denton, T. (2025). Perch 2.0: The Bittern Lesson for Bioacoustics. arXiv preprint arXiv:2508.04665.


`bmz.Perch2(format="auto")` runs the model with the fastest runtime available, with scores matching TensorFlow to about 1e-4: on CPU ONNX Runtime (`pip install onnxruntime`, about 4x faster than TensorFlow), falling back to TensorFlow and then LiteRT; with CUDA, TensorFlow (the GPU model); on Apple silicon, CoreML (`pip install coremltools`; the fastest option, about 7x ONNX Runtime on an M5). Choose a runtime with `format="tensorflow"`, `"onnx"`, `"litert"` or `"coreml"`:

- `"tensorflow"` requires tensorflow >=2.20.0 and kagglehub: `pip install --upgrade opensoundscape bioacoustics-model-zoo tensorflow kagglehub`. `device='cpu'` or `'cuda'` selects the CPU or GPU checkpoint.
- `"onnx"` can be loaded without the classification head using `headless=True` for a much smaller and more efficient embedding-only model.
- `"coreml"` only provides the `label` and `embedding` outputs.

`bmz.Perch2ONNX` and `bmz.Perch2LiteRT` are deprecated aliases of `Perch2(format="onnx")` and `Perch2(format="litert")`, and will be removed in a future release.

Example: 

```python
import bioacoustics_model_zoo as bmz
m = bmz.Perch2()
m.predict(['test.wav']) # returns dataframe of per-class scores
m.embed(['test.wav']) # returns dataframe of embeddings

# .forward() returns all outputs: a dictionary with 1D embeddings, 
# spatial embeddings, class scores, and spectrograms
m.forward(['test.wav'],batch_size=32,num_workers=4) 
```

Training: 

The `.train()` method trains a shallow fully-connected neural network as a
classification head while keeping the feature extractor frozen, since the
Perch2 feature extractor is not trainable.

Please see opensoundscape.org documentation and tutorials for detailed walk
through. Once you have multi-hot training and validation label dataframes with
(file, start_time, end_time) multi-index and a column for each class, training
looks like this:

```python
# load the pre-trained Perch2 tensorflow model
m=bmz.Perch2()
# add a 2-layer PyTorch classification head
m.initialize_custom_classifier(classes=train_df.columns, hidden_layer_sizes=(100,))
# embed the training/validation samples with 5 augmented variations each,
# then fit the classification head
m.train(
  train_df,
  val_df,
  n_augmentation_variants=5,
  embedding_batch_size=64,
  embedding_num_workers=4
)
# save the custom Perch2 model to a file
m.save(save_path)
# later, to reload your fine-tuned Perch2 from the saved object:
# m = bmz.Perch2.load(save_path)
```

### [BirdNET V3](https://github.com/birdnet-team/BirdNET-Analyzer)

BirdNET+ V3.0: classification and embedding model for ~11,700 species (3 second clips at 32 kHz). No TensorFlow or LiteRT needed. The `format` argument selects the model file and runtime:

- `format="auto"` (default): CoreML on Apple silicon (MPS), PyTorch on CUDA GPUs, OpenVINO on CPU if installed (`pip install openvino`), otherwise ONNX Runtime (`pip install onnxruntime`)
- `"torch"`: TorchScript checkpoint on CPU, CUDA, or MPS; required for training
- `"coreml"`: CoreML model on CPU + Apple GPU (`pip install coremltools`)
- `"onnx"`: ONNX model with ONNX Runtime on CPU (`pip install onnxruntime`)
- `"tflite"`: TFLite model with LiteRT on CPU, one clip at a time (`pip install ai-edge-litert`)
- `"openvino"`: ONNX model with OpenVINO on CPU, about 1.4x faster than `"onnx"` (`pip install openvino`)

If none of the packages for the automatic choice is installed, `auto` falls back to PyTorch and warns. All formats give the same scores as PyTorch to about 2e-4 (see `parity_tests/README.md`).

Example:

```python
import bioacoustics_model_zoo as bmz
m = bmz.BirdNET_V3()  # class names are scientific names by default
# m = bmz.BirdNET_V3(class_names="common_name")  # or any column of m.class_df
# m = bmz.BirdNET_V3(format="torch")  # force PyTorch
m.predict(['test.wav']) # returns dataframe of per-class scores
m.embed(['test.wav']) # returns dataframe of 1280-dim embeddings
```

### [BirdNET V2](https://github.com/kahst/BirdNET-Analyzer)

BirdNET 2.4: classification and embedding model trained on a large set of annotated bird vocalizations (6,522 classes)

> `bmz.BirdNET` is a deprecated alias for `bmz.BirdNET_V2` and will be removed in the next release.

Additional required packages:

`pip install ai-edge-litert`

Example: 

```python
import bioacoustics_model_zoo as bmz
m = bmz.BirdNET_V2()
m.predict(['test.wav']) # returns dataframe of per-class scores
m.embed(['test.wav']) # returns dataframe of embeddings
```

Training: 

The `.train()` method trains a shallow fully-connected neural network as a
classification head while keeping the feature extractor frozen, since the
BirdNET feature extractor is not open-source. 

Please see opensoundscape.org documentation and tutorials for detailed walk
through. Once you have multi-hot training and validation label dataframes with
(file, start_time, end_time) multi-index and a column for each class, training
looks like this:

```python
# load the pre-trained BirdNET V2 tflite model
m=bmz.BirdNET_V2()
# add a 2-layer PyTorch classification head
m.initialize_custom_classifier(classes=train_df.columns, hidden_layer_sizes=(100,))
# embed the training/validation samples with 5 augmented variations each,
# then fit the classification head
m.train(
  train_df,
  val_df,
  n_augmentation_variants=5,
  embedding_batch_size=64,
  embedding_num_workers=4
)
# save the custom BirdNET model to a file
m.save(save_path)
# later, to reload your fine-tuned BirdNET from the saved object:
# m = bmz.BirdNET_V2.load(save_path)
```

### [BirdNET Occurrence Model](https://github.com/kahst/BirdNET-Analyzer)

Predict the probability of observing bird species at a location and week of the year based on eBird occurrence data

Example:


```python
# download and initialize the model
from bioacoustics_model_zoo import BirdNETOccurrenceModel
occurrence_model=BirdNETOccurrenceModel()

# get a dataframe listing species likely to occur at a location and week of the year,
# keeping species only with a relative occurrence probability of 10%
occurrence_model.get_species_list(lat=37.419871, lon=-119.153168,week=34,threshold=.1)
```

### [BirdNET+ Geomodel](https://github.com/birdnet-team/geomodel)

Predict how likely each of 17,612 species (birds, mammals, amphibians, insects, reptiles and fish) is to be encountered at a location and week of the year. Version 4.0 (default) scores follow encounter rates (0.1 is about 0.3% of eBird checklists); 0.1 is the threshold the BirdNET team recommends. Version 3.0.3 is also available (`version="3.0.3"`, needs `onnxruntime`).

Example:

```python
import bioacoustics_model_zoo as bmz
geo = bmz.BirdNETGeomodel()

# scores for every species: DataFrame with one row per query, one column per species
scores = geo(42.44, -76.50, 20)  # Ithaca, NY, week 20 (weeks 1-48, four per month)
scores = geo([42.44, 51.51], [-76.50, -0.13], [20, 20])  # many queries in one pass
scores = geo(42.44, -76.50)  # week=None: year-round (max over the 48 weeks)

# species with score >= 0.1, sorted; arrays of lat/lon/week give a list of DataFrames
species = geo.get_species_list(42.44, -76.50, 20)
```

### [BirdCODE](https://github.com/earthspecies/sound-event-detection)

Earth Species Project's BirdCODE sound event detection model

Associated preprint on BioRxiv: https://www.biorxiv.org/content/10.64898/2026.07.31.742086v1 

> Warning: no pinned versions yet, gets the latest version from the github repo

> Warning: Embeddings are very large (188,440 dimensions at frame or clip level)

> Warning: The model is large, and you will likely need to use much smaller batch sizes than with most other bioacoustics models. EG Apple M1 Chip: max batch_size=4.

Installation of required dependencies:

```
pip install git+https://github.com/earthspecies/sound-event-detection.git@648ad5545f9d3f5b00b81cb248746c4c448180c2
pip install bioacoustics-model-zoo[birdcode]  # adds resampy
```

Usage:

```python
import bioacoustics_model_zoo as bmz

# initialize the model, downloading from HF or using cached checkpoints
m = bmz.BirdCODE() 
# optionally use common names/alpha/ebird codes, e.g., `BirdCODE(class_names="common")`

# generate 5s window class prediction scores:
m.predict(['test.wav'],batch_size=4)

# generate frame-level predictions  (7.6 frames/sec, 38 frames per 5s clip):
m.predict_frames(['test.wav'])

# extract embeddings for each 5s window:
m.embed(['test.wav'])

# generate frame-level embeddings
m.embed(['test.wav'], avgpool=False, return_dfs=False)
```
### [MultiSpeciesWhale](https://www.kaggle.com/models/google/multispecies-whale)

Model developed by Google, trained to detect 11 sound types related to whales

See model card and attributions at: 
https://www.kaggle.com/models/google/multispecies-whale/TensorFlow2/default/1

- tensorflow pb model
- input is 5s audio windows at 24 kHz
- performs multi-target classification outputs on 11 classes
- embedding shape is 1280 (EfficientNet B0)
    
Terms of Use:
This model has been developed as part of the AI for Nature and Society program
at Google. The developers request that users adhere to Google’s AI principles,
in particular #1 “Be socially beneficial." in only pursuing applications which
have societal and/or environmental benefit, as well as wildlife conservation for
not-for-profit decision-making, education, or research. (The official license
remains Apache 2.0.) If you have any questions about appropriate use cases for
this model, please contact bioacoustics-project@google.com.

| Class Common Name | Class Code |
| :--- | :--- |
| **Humpback** | Mn |
| **Orca** | Oo |
| **Bryde's** | Be |
| **Minke** | Ba |
| **Blue** | Bm |
| **Fin** | Bp |
| **Right (Atlantic)** | Eg |
| **Right (Pacific, upcall)** | Upcall |
| **Right (Pacific, gunshot)** | Gunshot |
| **Orca echolocation** | Echolocation |
| **Orca whistle** | Whistle |
| **Orca call** | Call |

Example Usage:
```
import bioacoustics_model_zoo as bmz
model=bmz.MultiSpeciesWhale()

# generate logit scores for 3.91s audio windows with 1s step size
predictions = model.predict(['test.wav'], clip_step=1.0) 

# generate 0-1 output scores and increase batch size (use large batch size for GPUs)
model.predict(file, clip_step=1.0, batch_size=32, activation_layer='sigmoid') 

#generate 2048-dimensional embeddings on audio windows
embeddings = model.embed(['test.wav']) 

#get all model outputs: spectrograms, logits, embeddings
all_outputs = model.forward(['test.wav']) 
all_outputs['feature'].shape, all_outputs['logit'].shape, all_outputs['spectrogram'].shape
```

Environment setup:
MultiSpeciesWhale requires tensorflow and kagglehub packages, which can be installed with
```
pip install --upgrade opensoundscape bioacoustics-model-zoo tensorflow kagglehub
```

### [HumpbackWhale](https://www.kaggle.com/models/google/humpback-whale)
Similar API to MultiSpeciesWhale (see above), but has only one output class for Humpback whale detection.
Model details and attributions: https://www.kaggle.com/models/google/humpback-whale

### [BatDetect2](https://github.com/macaodha/batdetect2)
European bat detection model

Suggested citation:
```
@article{batdetect2_2022,
    title     = {Towards a General Approach for Bat Echolocation Detection and Classification},
    author    = {Mac Aodha, Oisin and  Mart\'{i}nez Balvanera, Santiago and  Damstra, Elise and  Cooke, Martyn and  Eichinski, Philip and  Browning, Ella and  Barataud, Michel and  Boughey, Katherine and  Coles, Roger and  Giacomini, Giada and MacSwiney G., M. Cristina and  K. Obrist, Martin and Parsons, Stuart and  Sattler, Thomas and  Jones, Kate E.},
    journal   = {bioRxiv},
    year      = {2022}
}
```

Specify the length of audio to process per sample when initializing the model! You can also choose a checkpoint for a saved model, otherwise a default model trained for European bat species identification is downloaded and used.

Usage:
```python
import bioacoustics_model_zoo as bmz

m = bmz.BatDetect2() # defaults to processing 0.5 seconds at a time, like the batdetect2 package
# Clip length affects the detections and the rows predict() returns. To change it:
# m = bmz.BatDetect2(sample_duration=10)

# generate dataframe of detected bat species with class, score, start/end time, low/high frequency
m.label(['test.wav'], detection_threshold=0.2) 

# generate per-class confidence scores on each audio window (aggregated by max or mean of detections on that window)
m.predict(['test.wav'],agg='max') 

# detect sound events and return a dataframe of bounding boxes with scores for all classes on each box
m.detect(['test.wav'], detection_threshold=0.5)

# detect sound events and return 32 features for each bounding box
m.features(['test.wav'], detection_threshold=0.8) 
```

### [Perch](https://tfhub.dev/google/bird-vocalization-classifier/4): 

Embedding and bird classification model trained on Xeno Canto

Example:

```python
import bioacoustics_model_zoo as bmz
m = bmz.Perch()
predictions = m.predict(['test.wav']) # predict on the model's classes
embeddings = m.embed(['test.wav']) # generate embeddings on each 5 sec of audio
```

Training: see `BirdNET V2` example above, training is equivalent (only trains
shallow classifier on frozen feature extractor).

### [HawkEars](https://github.com/jhuus/HawkEars1)

Bird classification model for 314 North American species

Note that HawkEars internally uses an ensemble of 5 CNNs. 

Additional required packages:

`timm`, `torchaudio`

Example: 

```python
import bioacoustics_model_zoo as bmz
m = bmz.HawkEars()
m.predict(['test.wav']) # returns dataframe of per-class scores
m.embed(['test.wav']) # returns dataframe of embeddings
```

Training: Training this model is equivalent to training the Opensoundscape.CNN
class. Please see documentation on opensoundscape.org for detailed examples and
walk-throughs. 

Because 5 models are ensembled, training is a bit heavy - you may need small
batch sizes, and you might consider removing all but one model. 

By default, training HawkEars uses a lower learning rate on the feature
extractor than on the classifier - a "fine tuning" paradigm. These values can be modified in the `.optimizer_params` dictionary. 

```python
import bioacoustics_model_zoo as bmz
m = bmz.HawkEars()
m.train(train_df,val_df,epochs=10,batch_size=64,num_workers=4)
```

### [BirdSet ConvNeXT](https://github.com/DBD-research-group/BirdSet)

Open-source PyTorch model trained on Xeno Canto (global bird species classification)

> Rauch, Lukas, et al. "Birdset: A multi-task benchmark for classification in avian bioacoustics." arXiv e-prints (2024): arXiv-2403.


Environment set up:
```bash
conda create -n birdset python=3.10
conda activate birdset
pip install opensoundscape transformers torch torchvision torchaudio
```

Example: predict and embed:
```
import bioacoustics_model_zoo as bmz
m=bmz.BirdSetConvNeXT()
m.predict(['test.wav'],batch_size=64) # returns dataframe of per-class scores
m.embed(['test.wav']) # returns dataframe of embeddings
```

Example: train on different set of classes (see OpenSoundscape tutorials for details on training)
```
import bioacoustics_model_zoo as bmz
import pandas as pd

# load pre-trained network and change output classes
m=bmz.BirdSetConvNeXT()
m.change_classes(['crazy_zebra_grunt','screaming_penguin'])

# optionally, freeze feature extractor (only train final layer)
m.freeze_feature_extractor()

# load one-hot labels and train (index: (file,start_time,end_time))
train_df = pd.read_csv('train_labels.csv',index_col=[0,1,2])
val_df = pd.read_csv('val_labels.csv',index_col=[0,1,2])
m.train(train_df, val_df,batch_size=128, num_workers=8)
```

### [BirdSet EfficientNetB1](https://github.com/DBD-research-group/BirdSet)

Open-source PyTorch model trained on Xeno Canto (global bird species classification)

> Rauch, Lukas, et al. "Birdset: A multi-task benchmark for classification in avian bioacoustics." arXiv e-prints (2024): arXiv-2403.

Environment set up and examples: see BirdSet ConvNeXT, using `m=bmz.BirdSetEfficientNetB1()` 

### [Bird MixIT (PyTorch)](https://github.com/matijama/bird-mixit-pytorch)

Separate audio into 4 or 8 channels potentially representing separate sources (e.g. overlapping birds and background noise). The separated sources sum to the input.

This is a PyTorch version of the bird MixIT model below (`SeparationModel`): it needs no TensorFlow and no manual checkpoint download, and its outputs match the TensorFlow model to float round-off. The network code is from the unofficial PyTorch port by [matijama](https://github.com/matijama/bird-mixit-pytorch), and the weights ([Hugging Face](https://huggingface.co/matijama/bird-mixit-pytorch)) are a format conversion of [Google's bird MixIT checkpoints](https://github.com/google-research/sound-separation/tree/master/models/bird_mixit) (Apache License 2.0).

> Tom Denton, Scott Wisdom, John R. Hershey, "Improving Bird Classification with Unsupervised Sound Separation", Proc. IEEE International Conference on Audio, Speech, and Signal Processing (ICASSP), 2022.

Additional required packages:

`safetensors` (or `pip install bioacoustics-model-zoo[mixit]`)

Example:

```python
import bioacoustics_model_zoo as bmz
from opensoundscape import Audio

# use num_sources=8 to separate into 8 channels
model = bmz.BirdMixIT(num_sources=4)

# separate opensoundscape Audio object into 4 channels (resampled to 22050 Hz)
# note that it seems to work best on 5 second segments
a = Audio.from_file('audio.mp3').trim(0, 5)
separated = model.separate_audio(a)  # list of 4 Audio objects

# or separate numpy arrays of 22050 Hz audio, optionally in batches of equal-length clips:
sources = model.separate_waveform(a.resample(22050).samples)  # (4, num_samples)

# save audio files for each separated channel:
# saves audio files with extensions like _stem0.wav, _stem1.wav, etc
model.load_separate_write('./temp.wav')
```

The model processes each input in one pass, and memory grows with its length (roughly 0.6 GB per 5 s of audio), so separate long recordings in clips rather than all at once. It is also compute-heavy (~180 GFLOPs per 5 s clip, compared with ~1 GFLOP for a typical CNN classifier), so a GPU is recommended for large datasets.

### [MixIT Bird SeparationModel](https://github.com/google-research/sound-separation/blob/master/models/bird_mixit/README.md)

Separate audio into channels potentially representing separate sources.

This particular model was trained on bird vocalization data. See `BirdMixIT` above for a PyTorch version of the same model that does not require TensorFlow or a manual checkpoint download.

Additional required packages:

`tensorflow`, `kagglehub`

Example:

First, download the checkpoint and metagraph from the MixIt Github 
[repo](https://github.com/google-research/sound-separation/blob/master/models/bird_mixit/README.md):
install gsutil then run the following command in your terminal:

`gsutil -m cp -r gs://gresearch/sound_separation/bird_mixit_model_checkpoints .`

Then, use the model in python:
```python
import bioacoustics_model_zoo as bmz
from opensoundscape import Audio

# provide the local path to the checkpoint when creating the object
# this example creates 4 channels; use output_sources8 to separate into 8 channels
model = bmz.SeparationModel(
  checkpoint='/path/to/bird_mixit_model_checkpoints/output_sources4/model.ckpt-3223090',
)

# separate opensoundscape Audio object into 4 channels:
# note that it seems to work best on 5 second segments
a = Audio.from_file('audio.mp3',sample_rate=22050).trim(0,5)
separated = model.separate_audio(a)

# save audio files for each separated channel:
# saves audio files with extensions like _stem0.wav, _stem1.wav, etc
model.load_separate_write('./temp.wav')
```

### [YAMNet](https://tfhub.dev/google/yamnet/1): 

Embedding model trained on AudioSet YouTube

Additional required packages:

`tensorflow`, `kagglehub`, `resampy`

Example:

```python
import bioacoustics_model_zoo as bmz
m = bmz.YAMNet()
m.predict(['test.wav']) # returns dataframe of per-class scores
m.embed(['test.wav']) # returns dataframe of embeddings
```


### RanaSierraeCNN: 

Detect underwater vocalizations of _Rana sierrae_, the Sierra Nevada Yellow-legged Frog

example: 
```python
import bioacoustics_model_zoo as bmz
m = bmz.RanaSierraeCNN()
m.predict(['test.wav']) # returns dataframe of per-class scores
```

## Other automated detection tools for bioacoustics

### RIBBIT 

Detect sounds with periodic pulsing patterns. 

Implemented in [OpenSoundscape](https://opensoundscape.org) as
`opensoundscape.ribbit.ribbit()`.

- [Python notebooks demonstrating use](https://github.com/kitzeslab/ribbit_manuscript_notebooks)
- [Implementation for R](https://github.com/kitzeslab/r-ribbit)
- [Manuscript: Lapp et al 2021](https://conbio.onlinelibrary.wiley.com/doi/full/10.1111/cobi.13718)

### Accelerating and decelerating sequences

Detect pulse trains that accelerate, such as the drumming of Ruffed Grouse (_Bonasa umbellus_)

Implemented in [OpenSoundscape](https://opensoundscape.org) as

`opensoundscape.signal_processing.detect_peak_sequence_cwt()`. 

(note that in earlier versions of 
OpenSoundscape the module is named `signal` rather than `signal_processing`)

- [Python notebooks demonstrating use](https://github.com/kitzeslab/ruffed_grouse_manuscript_2022)
- [Manuscript: Lapp et al 2022](https://wildlife.onlinelibrary.wiley.com/doi/full/10.1002/wsb.1395)

# Contributing

To contribute a model to the model zoo, email `sam.lapp@pitt.edu` or add a model yourself:
- fork this repository ([help](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/fork-a-repo))
- add a `.py` module in the bioacoustics_model_zoo subfolder implementing a class that instantiates your model object
  - implement the predict() and embed() methods with an API matching the other models in the model zoo
  - optionally implement train() method
  - Note: if you have a pytorch model, you may be able to simply subclass opensoundscape.CNN without needing to override these methods
  - in the docstring, provide an example of use
  - in the docstring, also include a suggested citation for others using the model
  - decorate your class with `@register_bmz_model` 
  - do not import optional packages (anything not in the core dependencies, such as tensorflow or timm) at the top of your module: import them where they are used, e.g. with `utils.require("tensorflow", "pip install tensorflow", needed_by="NewModel")` in `__init__`, so that the package and your class can be imported without them
- add an import statement in `__init__.py` to import your model class into the top-level package API (`from bioacoustics_model_zoo.new_model import NewModel`)
- add your model to the Model List below in this document, with example usage
- submit a pull request ([GitHub's help page](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/creating-a-pull-request-from-a-fork))

Check out any of the existing models for examples of how to complete these steps. In particular, pick the current model class most similar to yours (pytorch vs tensorflow) as a starting point. 


# Troubleshooting 

### TensorFlow Installation in Python Environment

Some models in the model zoo require tensorflow to be installed in your python environment. 

Installing TensorFlow can be tricky, and it may not be possible to have cuda-enabled tensorflow in the same environment as cuda-enabled pytorch. In this case, you can install a cpu-only version of tensorflow (`pip install tensorflow-cpu`). You may want to start with a fresh environment, or uninstall tensorflow and nvidia-cudnn-cu11 then reinstall pytorch with the appropriate nvidia-cudnn-cu11, to avoid having the wrong cudnn for PyTorch. 

Alternatively, if you want to use the TensorFlow Hub models with GPU acceleration, create an environment where you uninstall `pytorch` and `nvidia-cudnn-cu11` and install a cpu-only version (see [this page](https://pytorch.org/get-started/locally/) for the correct installation command). Then, you can `pip install tensorflow` and let it choose the correct nvidia-cudnn so that it can use CUDA and leverage GPU acceleration. 

Installing tensorflow: Carefully follow the [directions](https://www.tensorflow.org/install/pip) for your system. Note that models provided in this repo might require the specific nvidia-cudnn-cu11 version 8.6.0, which could conflict with the version required for pytorch. 

### Error while Downloading TF Hub Models

Some of the models provided in this repo are hosted on the Tensorflow model hub. 

If you encounter the following error (or similar) when downloading a TensorFlow Hub model:

```
ValueError: Trying to load a model of incompatible/unknown type. '/var/folders/d8/265wdp1n0bn_r85dh3pp95fh0000gq/T/tfhub_modules/9616fd04ec2360621642ef9455b84f4b668e219e' contains neither 'saved_model.pb' nor 'saved_model.pbtxt'.
```

You need to delete the folder listed in the error message (something like `/var/folders/...tfhub_modules/....`). After deleting that folder, downloading the model should work. 

The issue occurs because TensorFlow Hub is looking for a cached 
model in a temporary folder where it was once stored but no longer exists. See relevant GitHub issue here: 
https://github.com/tensorflow/hub/issues/896
