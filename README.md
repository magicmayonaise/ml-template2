# aule-template

A [Copier](https://copier.readthedocs.io) template for Aule's ML and robotics projects, reproducible from the first commit. It starts from [ml-multimodal-template](https://github.com/magicmayonaise/ml-multimodal-template) and adds Hugging Face Transformers and Datasets, Great Expectations, PufferLib with Constellation, and notebooks for Kaggle, Google Colab and Camber.

It runs on Linux and WSL2 (CPU or NVIDIA), macOS (Apple Silicon), Windows and GitHub Actions. PufferLib needs Linux or WSL2.

[![Template CI](https://github.com/magicmayonaise/aule-template/actions/workflows/template-ci.yml/badge.svg)](https://github.com/magicmayonaise/aule-template/actions/workflows/template-ci.yml)

## Create a project

You need [uv](https://docs.astral.sh/uv/) and [just](https://just.systems) (`uv tool install rust-just`). This repository is private, so git also has to be signed in to GitHub: run `gh auth login`, then `gh auth setup-git`.

```bash
uvx copier copy gh:magicmayonaise/aule-template my-project
cd my-project
just setup       # or `just setup-gpu` for an NVIDIA GPU
just ci          # check, test, and train two small models
```

## What you get

- A small working multimodal model that handles missing modalities, with a training loop that supports fp16, bf16 and gradient accumulation.
- One fixed place for the files of every library, both the ones it needs and the ones it writes. A test names every misplaced file.
- One name for every run, on its folder, in Weights & Biases and on the files from Kaggle and Colab: `20261230-222530_exp001-baseline_kaggle_s42_48e0a4e`. The code builds and checks it.
- Labels in Weights & Biases or MLflow that join the seeds of one experiment, and a logbook with one page per experiment.
- Public datasets and pretrained models from Hugging Face, pinned to an exact commit.
- Great Expectations rules that check raw data before any code uses it.
- `rl/`, a separate project with PufferLib 4.0: a first environment in C (drive through a tube and reverse out), training, sweeps, ONNX export and Constellation.
- Notebooks that set up Kaggle, Google Colab and Camber, and one for exploring data.
- PyTorch from exclusive `cpu` and `cuda` extras, so CI never downloads CUDA wheels.
- A paired significance test that treats the person, document or video as the independent unit, not the single row. It says so when a result rests on few or skewed groups.
- Data contracts: checksummed manifests, a license check, and leakage checks by ID, group and content.
- A [workflow guide](template/docs/workflow.md.jinja) with step-by-step scenarios: a first dataset, a fair comparison, a leaked key, a red CI.
- A held-out test split that is scored once, and comparisons over several training seeds.
- A trivial baseline, and one command that trains it and the model and compares them.
- Bit-exact reproducibility tests on the CPU, exact resume from a checkpoint, and a `provenance.json` for every run.
- Configuration that is validated before a run starts, so a misspelled option is an error.
- Ruff, ty, import-linter, pre-commit, gitleaks, property-based tests and an overfit-one-batch test.

## Options

| Question | Default | Effect |
| --- | --- | --- |
| `python_version` | `3.12` | Minimum Python: 3.11, 3.12 or 3.13 |
| `license` | `MIT` | MIT or Apache-2.0 |
| `experiment_tracker` | `wandb` | `local`, `wandb` (offline by default) or `mlflow` |
| `include_curator` | no | Adds `curation/`, a separate project for NVIDIA NeMo Curator |
| `include_edge_deploy` | no | Adds `deploy/` and tested ONNX export |
| `include_hf_sync` | yes | Adds data sync with the Hugging Face Hub |
| `include_rl` | yes | Adds `rl/`, a separate project for PufferLib and Constellation |

The curation pipeline is a working stub on synthetic records. It shows the data contract from curation to training; you add the NeMo Curator stages.

## Folder structure

A generated project has these folders. Only the main files are shown. Folders marked with an option exist only when that option is on. The project's own README has a table of [what goes where](template/README.md.jinja), library by library.

```text
my-project/
├── .cache/                # Everything libraries download or build, ignored by git
│   ├── huggingface/       # Models and datasets
│   ├── pufferlib/         # PufferLib's source and builds (include_rl)
│   └── torch/, wandb/, matplotlib/, great_expectations/, ccache/
├── .github/
│   └── workflows/         # CI
├── configs/               # Hydra configuration
│   ├── data/              # Datasets: synthetic or curated shards
│   ├── experiment/        # One file per experiment
│   ├── hardware/          # Profiles: CPU, Apple Silicon, 8 GB GPU, T4, cloud GPU
│   ├── model/             # Model settings
│   ├── storage/           # Where data lives: local or Hugging Face Hub
│   └── train.yaml         # Entry point for training
├── curation/              # Separate uv project (include_curator)
│   ├── configs/
│   ├── docker/
│   ├── pipelines/
│   └── tests/
├── data/
│   ├── curated/           # Shards for training, ignored by git
│   ├── expectations/      # Great Expectations rules for raw data, committed
│   ├── manifests/         # Checksums and licenses, committed
│   └── raw/               # Source files, ignored by git
├── deploy/                # Edge devices (include_edge_deploy)
│   ├── benchmarks/        # One file per device and model
│   └── firmware/          # Notes on moving a model to a device
├── docs/                  # Guides, architecture and model card
│   ├── adr/               # Decision records
│   ├── daily-card.md      # One-page version of the workflow guide
│   ├── platforms.md       # Set up Kaggle, Colab, Camber and your own PC
│   └── workflow.md        # What to do when, step by step
├── handoff/               # Short notes between work sessions
├── notebooks/             # One per platform, and eda.ipynb
├── reports/               # Results to keep, committed
│   ├── curation/          # Drop reports (include_curator)
│   ├── data_quality/      # Results of the Great Expectations checks
│   ├── eda/               # Figures and tables from exploring data
│   ├── eval/              # Model comparisons
│   └── logbook/           # One page per experiment: question, runs, result, decision
├── rl/                    # Separate uv project for PufferLib (include_rl)
│   ├── configs/           # Settings per environment, and the PufferLib version
│   ├── envs/              # One folder per environment, in C
│   ├── patches/           # Fixes for PufferLib itself
│   ├── pipelines/         # Build, train, sweep, watch, export, Constellation
│   └── tests/
├── runs/                  # One folder per run, ignored by git
│   ├── <run>/             # Logs, model, predictions, wandb/. The code builds the name
│   └── rl/                # The same for rl/, and constellation/
├── scripts/               # Command-line entry points: train, predict, evaluate, data
├── specs/                 # Intent, specification and plan
├── src/
│   └── <package_name>/    # All reusable code
│       ├── data/          # Datasets, downloads, quality checks, manifests, transforms
│       ├── eval/          # Metrics, significance test and export
│       ├── models/
│       │   ├── encoders/  # One encoder per modality
│       │   ├── fusion/    # Combines the modalities
│       │   └── heads/     # Task outputs
│       ├── training/      # Loop, losses and callbacks
│       ├── utils/         # Library folders, run names, layout check, checkpoints, hashing, seeding
│       └── contracts.py   # Schemas for configs and data
├── tests/
├── AGENTS.md              # Rules for coding agents
├── justfile               # Everyday commands
└── pyproject.toml         # Dependencies and tool settings
```

## Ruff, ty and Pydantic

Every generated project comes with these set up. Ruff and ty read the code without running it. Pydantic checks the values while a script runs.

| Tool | What it catches | Set up in | Runs with |
| --- | --- | --- | --- |
| [Ruff](https://docs.astral.sh/ruff/) | Likely bugs, banned imports, formatting, and arguments without a type in `src/` | `[tool.ruff]` in `pyproject.toml` | `just check`, `just fix`, every commit, CI |
| [ty](https://docs.astral.sh/ty/) | Values used as the wrong type | `[tool.ty]` in `pyproject.toml` | `just check`, CI |
| [Pydantic](https://pydantic.dev/docs/validation/latest/get-started/) | Wrong settings and broken data manifests | `src/<package_name>/contracts.py` | `scripts/train.py`, `scripts/predict.py`, and any code that loads a manifest |

### Ruff

`just check` reports problems and changes nothing. `just fix` repairs what Ruff can repair safely and formats the code. `just setup` also installs a commit hook that does the same for the files you commit. If the hook changes a file, the commit stops: add the file and commit again.

Besides the usual rules, the project bans a few imports and says what to use instead. With `import pickle` in a file, `just check` stops and says:

```text
TID251 `pickle` is banned: Loading a pickle can run code. Use safetensors, Parquet or JSON.
```

The other bans are `torch.load`, `ray` and `nemo_curator` outside `curation/`, and `pufferlib` outside `rl/`. To add one, extend `[tool.ruff.lint.flake8-tidy-imports.banned-api]`.

### ty

ty compares the types in `src/` with how the code uses them. If you add this line to a module, `just check` stops:

```python
COUNT: int = "one"
```

```text
error[invalid-assignment]: Object of type `Literal["one"]` is not assignable to `int`
```

Warnings fail the check too. The commit hook does not run ty, so run `just check` before you push.

### Pydantic

Each part of the configuration has a class in `contracts.py` that lists its fields and the values they accept:

```python
class TrainSettings(_Contract):
    max_steps: PositiveInt
    learning_rate: PositiveFloat
    modality_dropout: Annotated[float, Field(ge=0, lt=1)]
    # ... and the other training settings
```

`scripts/train.py` checks the whole configuration before it loads data or a model. This run stops at once, and the error says why:

```bash
uv run python scripts/train.py hardware=cpu_smoke train.learning_rate=-1
```

```text
1 validation error for RunConfig
train.learning_rate
  Input should be greater than 0 [type=greater_than, input_value=-1, input_type=int]
```

A misspelled name in a config file is an error too, because the classes accept no extra fields. To add a setting, add it to the class and to the matching file in `configs/`.

`contracts.py` also describes the data manifests and dataset licenses, so a shard with a malformed checksum or a path outside the data folder is rejected.

## Update a project

> **From a version without `group_id`:** shards and manifests now use schema version 2. Add a `group_id` column to your shards, set `schema_version` to 2 and add `data/manifests/licenses.yaml`. In your own configs, replace `deterministic: true` with `determinism: strict`.

> **If you have your own synthetic data config:** add `seed: 42` to it. The data no longer follows the training seed.

> **From a version with basedpyright:** ty now checks the types. Run `just setup` (or `just setup-gpu`) after the update and commit `uv.lock`, or `just check` fails. Replace your own `# pyright: ignore` comments with `# ty: ignore`.

> Switching an option off deletes its files, including your edits to them.

Commit your work, then run this in the project to get template changes or to switch an option on or off:

```bash
uvx copier update
```

## Work on the template

```text
aule-template/
├── .github/
│   └── workflows/     # CI for the template
├── template/          # Source of every generated project
├── tests/             # Renders projects and checks that they work
├── copier.yml         # Questions, defaults and optional folders
└── pyproject.toml     # Development tools
```

```bash
uv sync
uv run ruff check .
uv run pytest -m "not e2e"   # seconds: renders projects and lints them
uv run pytest                # minutes: also installs, tests and trains them
```

On Linux, the tests of `rl/` need `sudo apt install clang g++ libomp-dev`.

A pull request is tested on Linux. To test on macOS too, open **Actions**, **Template CI**, **Run workflow**: a private repository pays ten times as many minutes for macOS.

Files in `template/` that end in `.jinja` are rendered. Wrap literal double braces, such as those in GitHub Actions or just, in `{% raw %}` and `{% endraw %}`.

To release, tag a commit and push the tag. `copier copy` and `copier update` use the newest tag.

## Bring in changes from the original template

This repository keeps the full history of `ml-multimodal-template`, so git can merge its later fixes. Do this once, so that git knows the address and never pushes to it:

```bash
git remote add upstream https://github.com/magicmayonaise/ml-multimodal-template.git
git remote set-url --push upstream DISABLED
```

Then, for each update:

```bash
git switch main
git pull
git fetch upstream
git switch -c upstream-fixes
git merge upstream/main
uv run pytest -m "not e2e"
git push -u origin upstream-fixes
```

Open a pull request for the new branch, and merge it with **Create a merge commit**. A squash would make git offer the same changes again next time.

## License

[MIT](LICENSE). Generated projects use the license you choose.
