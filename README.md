# Online Evaluation of Generative Models

This repository contains the code for my master thesis on **online evaluation of generative models**. The goal of the project is to evaluate generated image distributions efficiently by selecting among different generator configurations using multi-armed bandit strategies.

The experiments focus on measuring how well generated samples cover the distribution of real images. Instead of evaluating all generator variants exhaustively, the project investigates whether an online selection strategy such as **Upper Confidence Bound (UCB)** can identify promising generators while using fewer samples.

## Thesis Topic

Generative models are commonly evaluated with metrics such as FID, Precision, Recall, Density, and Coverage. Many of these metrics require large numbers of generated samples and are usually computed offline after the samples have already been produced.

This thesis explores an online evaluation setting where generated samples arrive over time. Different generator configurations are treated as arms in a multi-armed bandit problem. The objective is to select arms that improve the estimated quality metric, especially coverage, while reducing unnecessary sampling from weaker generators.

## Repository Overview

The code includes functionality for:

* loading real and generated image datasets
* extracting image features with a pretrained InceptionV3 model
* computing pairwise distances in feature space
* estimating nearest-neighbour radii for real samples
* computing coverage-based evaluation metrics
* calculating ground truth coverage values for comparison
* running a Coverage-UCB selection strategy
* plotting regret, reward, arm selections, and metric differences

## Datasets

The experiments use real and generated images from datasets such as:

* AFHQ
* ImageNet
* FFHQ

Generated images are organized by generator configuration, for example by truncation value:

```text
trunc_1
trunc_0.8
trunc_0.6
trunc_0.4
trunc_0.2
trunc_0
```

Each directory corresponds to one arm in the bandit setting.

## Feature Extraction

Images are resized to `299 x 299` and passed through a pretrained InceptionV3 model. The final classification layer is removed so that the model outputs feature embeddings instead of class predictions.

These embeddings are then used for all downstream metric calculations.

## Coverage Metric

Coverage is computed in feature space. For each real image feature, a nearest-neighbour radius is estimated based on the real dataset. A real sample is considered covered if at least one generated sample lies within its radius.

The final coverage score is the fraction of real samples that are covered by the generated distribution.

## Online Evaluation with UCB

Each generator configuration is treated as one arm. In every round, the algorithm selects one arm and adds a fixed number of new generated samples from that generator.

The UCB policy balances:

* exploitation of generator configurations that already achieve high coverage
* exploration of generator configurations that have not been sampled enough yet

The algorithm tracks cumulative coverage, regret, selected arms, and the difference between the online estimate and the expected coverage.

## Main Experimental Pipeline

The general workflow is:

1. Load real image paths.
2. Load generated image paths for each generator configuration.
3. Extract InceptionV3 features for real and generated samples.
4. Compute ground truth coverage for each generator.
5. Run the online UCB evaluation.
6. Compare the selected arms against the optimal generator configuration.
7. Plot regret, reward, and selection behaviour over time.

## Requirements

The code uses Python and the following main libraries:

```text
torch
torchvision
numpy
pandas
scikit-learn
matplotlib
Pillow
tqdm
```

## Example Usage

Before running the experiments, adjust the dataset paths in the script:

```python
generated_image_dirs = [
    "/path/to/generated/trunc_1",
    "/path/to/generated/trunc_0.8",
    "/path/to/generated/trunc_0.6",
    "/path/to/generated/trunc_0.4",
    "/path/to/generated/trunc_0.2",
    "/path/to/generated/trunc_0"
]

real_images_paths = [
    "/path/to/real/images"
]
```

Then run the experiment script:

```bash
python run_experiment.py
```

The script extracts features, computes coverage values, runs the UCB policy, and produces plots for the evaluation results.

## Output

The experiments produce:

* extracted feature representations
* cluster labels for visualization
* ground truth coverage scores
* selected arms per round
* cumulative regret plots
* instantaneous regret plots
* average reward plots
* coverage difference plots

Outputs are saved to the configured output directory.

## Notes

The implementation was developed for thesis experiments and may require path adjustments depending on the local dataset structure. Some scripts assume access to CUDA-enabled GPUs for faster feature extraction.

## Thesis Context

This repository accompanies the master thesis:

**Online Evaluation of Generative Models**

The thesis investigates whether online bandit-based evaluation can reduce the cost of evaluating generative models while still identifying high-quality generator configurations.
