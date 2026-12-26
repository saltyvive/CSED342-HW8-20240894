# CSED342 HW8 — Implementing a GPT Language Model

**POSTECH | CSED342 Artificial Intelligence | Fall 2026**  
**Instructor:** Prof. Hwanjo Yu  
**Contact:** Seokho Youn ([kai0920@postech.ac.kr](mailto:kai0920@postech.ac.kr))  
**Assignment:** [assign8.pdf](assign8.pdf)  
**Important:** Please note that the assignment deadline is December 26, 2026.  
**Deadline:** December 26, 2026, 23:59 KST  
**Submission:** Your public GitHub repository URL **and** final report PDF on PLMS.

Implement a small GPT language model based on a decoder-only Transformer. Problems 1 and 2 are worth 100 points in total. Problem 3 is optional and offers up to 20 additional points.

## Results

All eight provided tests passed. I trained the baseline on TinyStories with seed 2026 using the supplied configuration. The minimum validation loss occurred at step 5,000.

| Model | Validation PPL ↓ | Test PPL ↓ | Parameters |
| :--- | ---: | ---: | ---: |
| Baseline (Problem 2) | 8.1822 | 8.0285 | 4,902,400 |

**Report:** [Final report PDF](report/final_report.pdf)

**Checkpoints** — [Baseline](runs/baseline/best.pt) · [E6](runs/p3_e6/best.pt) (both seed 2026)

### PPL (Perplexity)

Perplexity (PPL) is a common evaluation metric for language models, including LLMs. At each position, the model predicts a probability distribution over the next token. We use the probability of the actual next token to evaluate the prediction. A token may represent a byte or a sequence of bytes under the provided BPE tokenizer.

Let $N$ be the number of evaluated tokens and $p_i$ the probability assigned to the correct next token at position $i$, given the preceding tokens in the evaluation text.

$$
\mathcal{L}_{\mathrm{CE}}=-\frac{1}{N}\sum_{i=1}^{N}\log p_i,\qquad
\mathrm{PPL}=e^{\mathcal{L}_{\mathrm{CE}}}
$$

If every correct token receives probability 0.5, PPL is 2; if each receives 0.25, PPL is 4. **Lower PPL is better** on the same dataset and tokenizer. The evaluation script calculates PPL automatically.

## Grading

| Component | Points |
| :--- | ---: |
| Problem 1: Understanding Transformer | 30 |
| Problem 2 Part A: Model implementation | 50 |
| Problem 2 Part B: Training and evaluation | 20 |
| **Total (required)** | **100** |
| Problem 3: Further improvements (optional) | +20 |
| **Maximum including optional work** | **120** |

Problem 3 is optional and assessed qualitatively for up to 20 additional points, as described in Section 4.

## 1. Setup

This implementation uses the [course template](https://github.com/CSED342-Postech/HW8). To reproduce the experiments, clone the full repository with its commit history.

```bash
git clone https://github.com/saltyvive/CSED342-HW8-20240894.git
cd CSED342-HW8-20240894
```

Run the remaining commands from your repository root. The prepared TinyStories files and tokenizer are supplied in `data/tinystories_bpe/`. No separate download or preprocessing is needed. Do not change the data or tokenizer.

```bash
conda create -n hw8 python=3.12 -y
conda activate hw8
python -m pip install -r requirements.txt
```

For the CSE cluster, use `python -m pip install -r requirements-cluster.txt` instead. This specifies the CUDA 11.8 environment. Request a GPU through the cluster before training. 

### Provided model and data

The course uses a byte-level BPE tokenizer with a fixed vocabulary of **512** tokens. It was trained on the TinyStories training split only; the same tokenizer is used on the validation and test splits. A token can contain one or more bytes. The prepared data and tokenizer require no additional packages or preprocessing.

| Setting | Value |
| :--- | :--- |
| Transformer blocks | 6 |
| Embedding size | 256 |
| Attention heads | 8 |
| Context length | 128 tokens |
| Vocabulary size | 512 |
| Baseline parameters | Approximately 4.90M |
| Batch size / training steps | 16 / 5,000 |

## 2. Implement the model (Problem 2 Part A)

Complete the five TODO regions in `model.py`. The comments guide you through each task:

| TODO | Task | Points |
| :--- | :--- | ---: |
| 2a | Masked multi-head attention | 20 |
| 2b | Transformer block (Add & Norm) | 10 |
| 2c | GPT forward (embedding, blocks, final linear layer) | 10 |
| 2d | Next-token cross-entropy loss | 5 |
| 2e | Text generation | 5 |

The baseline model (Problem 2) uses Add & Norm after each attention and FeedForward sublayer, matching the lecture diagram. The model layers, splitting and joining attention heads, data batching, and training loop are provided. Follow the TODO comments. You must implement the attention calculation yourself. Do not use prebuilt attention or Transformer modules (including `nn.MultiheadAttention` and `F.scaled_dot_product_attention`). Do not load pretrained weights.

For Problem 2, edit only the TODO regions in `model.py`. For Problem 3, use `model_refined.py` and `model_refined_config.py` or add new training configurations. Leave the other provided code and settings unchanged.

```bash
python -m unittest discover -s tests -v
```

Tests may fail before all the related TODOs are implemented. Commit your implementation as you work.

## 3. Train, evaluate, and generate (Problem 2 Part B)

I used Python 3.12 and PyTorch `2.14.0.dev20260704` on Apple MPS. The supplied `--device auto` selects CUDA, MPS, or CPU in that order. Results can vary across backends and PyTorch versions.

The original training command was `python train.py --out runs/baseline --device auto`. To evaluate and sample the included checkpoint, run the following commands.

```bash
python evaluate.py --checkpoint runs/baseline/best.pt --split val
python evaluate.py --checkpoint runs/baseline/best.pt --split test
python sample.py --checkpoint runs/baseline/best.pt --prompt "Once upon a time"
```

The trainer requires an empty output directory. To retrain after cloning, choose a fresh directory for each run.

```bash
python train.py --out runs/repro_baseline --device auto
python evaluate.py --checkpoint runs/repro_baseline/best.pt --split val
python evaluate.py --checkpoint runs/repro_baseline/best.pt --split test
```

## 4. Further improvements (Problem 3)

I used `model_refined.py` and `model_refined_config.py` for all six experiments. Each model was trained from scratch for 5,000 steps with batch size 16, a 128-token context and the provided TinyStories BPE-512 data. Validation used the supplied block-reset evaluator with 112,493 predictions. Each run reached its minimum validation loss at step 5,000.

### Validation results with seed 2026

| Run | Normalization | Cache | Peak learning rate | Validation PPL ↓ | Parameters | Commit |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| Baseline (Problem 2) | Post-LN | Off | 0.0003 | 8.1822 | 4,902,400 | `82c6870` |
| E1 | Post-LN | Fixed | 0.0003 | 7.8489 | 4,902,400 | `b162008` |
| E2 | Post-LN | Gated | 0.0003 | 7.6616 | 4,902,914 | `dc7c9db` |
| E3 | Pre-LN | Off | 0.0003 | 6.8050 | 4,902,912 | `ccb5179` |
| E4 | Pre-LN | Gated | 0.0003 | 6.4988 | 4,903,426 | `056ed01` |
| E5 | Pre-LN | Off | 0.0009 | 5.6709 | 4,902,912 | `535ec8f` |
| E6 | Pre-LN | Gated | 0.0009 | **5.5645** | 4,903,426 | `a9a67d7` |

The cache counts earlier continuations of the last one or two tokens within each block. For a prediction at position `t`, a matching suffix must end at `j < t`, so its continuation at `j + 1` is already visible. The fixed cache adds both log-count bonuses to the output logits. Two learned gates scale these bonuses separately, adding 514 parameters. Pre-LN adds a final normalization with 512 parameters.

E6 lowered validation PPL by 31.99% relative to the baseline. Pre-LN and the learning-rate increase together accounted for most of this change. The E5/E6 comparison isolates the extra benefit of training with the gated cache.

### Paired validation runs

| Training seed | E5 PPL | E6 PPL | E5 minus E6 |
| :--- | ---: | ---: | ---: |
| 2026 | 5.670888 | 5.564486 | 0.106402 |
| 2027 | 5.657565 | 5.575758 | 0.081807 |
| 2028 | 5.694329 | 5.622293 | 0.072036 |
| Mean | 5.674261 | 5.587512 | 0.086749 |
| Sample SD | 0.018613 | 0.030644 | 0.017708 |

Each pair used the same batch sequence. E6 had lower validation PPL for all three seeds, reducing mean PPL by 1.53%. The submitted E6 checkpoint uses the original comparison seed, 2026. The report analyzes where the cache helped and what happened when its gates were disabled or fixed at evaluation.

### Reproduce E6

Use the saved checkpoint to verify the reported score and generate a sample.

```bash
python evaluate.py --module model_refined --checkpoint runs/p3_e6/best.pt --split val
python sample.py --module model_refined --checkpoint runs/p3_e6/best.pt --prompt "Once upon a time"
```

The current configuration selects Pre-LN and the gated cache. E6 also needs the explicit learning-rate flag. The original training run used `--out runs/p3_e6`. The command below uses a fresh path to keep the submitted weights intact.

```bash
python train.py --module model_refined --lr 0.0009 --seed 2026 --out runs/repro_e6 --device auto
python evaluate.py --module model_refined --checkpoint runs/repro_e6/best.pt --split val
```

### Reproduce a specific experiment

Each commit in the table contains the corresponding model defaults. The example below reruns E5 with seed 2027 using a temporary copy of the source and the original dataset. Run this block from the repository root. Set `revision`, `lr` and `seed` to the desired combination for any of E1 through E6.

```bash
revision=535ec8f
lr=0.0009
seed=2027
scratch=$(mktemp -d)
git archive "$revision" -- '*.py' configs/small.json | tar -x -C "$scratch"
python "$scratch/train.py" --module model_refined --device auto --data "$PWD/data/tinystories_bpe" --out "$scratch/run" --lr "$lr" --seed "$seed"
python "$scratch/evaluate.py" --module model_refined --data "$PWD/data/tinystories_bpe" --checkpoint "$scratch/run/best.pt" --split val
```

The two approaches draw on [Grave, Joulin and Usunier (2016)](https://arxiv.org/abs/1612.04426) for using recent context and [Xiong et al. (2020)](https://proceedings.mlr.press/v119/xiong20b.html) for normalization placement.

## 5. Submit

Prepare one report covering Problems 1 and 2; a paper template is not required. The main text must not exceed 8 pages, excluding references. Add Problem 3 only if attempted.

Suggested sections: Problem 1 answers, Problem 2 implementation and test results, training/evaluation results and generated text, optional methods and results (if attempted), references if used.

Your public GitHub repository should contain your completed code, the result table and reproduction commands in this README, `report/final_report.pdf`, and your best checkpoint (`best.pt`). If you attempt Problem 3, include the corresponding code and settings. Keep the repository public throughout grading.

Keep all provided files and directories. You do not need to manually remove training outputs or cache files before committing. The provided `.gitignore` excludes unnecessary files while retaining `best.pt` in each run directory under `runs/`.

Submit **both your GitHub URL and final report PDF to PLMS** by December 26, 2026, 23:59 KST. The PDF must match the report in GitHub. Submissions up to 24 hours late receive a 50% penalty; submissions after December 27, 2026, 23:59 KST are not accepted.

Do not commit credentials or duplicate datasets.
