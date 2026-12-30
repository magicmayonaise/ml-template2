# SPDX-License-Identifier: MIT
"""Render the template and check that generated projects work.

Tests marked `e2e` install a project, then test and train it.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from itertools import combinations
from pathlib import Path

import pytest
import yaml
from copier import run_copy, run_update

ROOT = Path(__file__).resolve().parents[1]
MINIMAL = {
    "include_curator": False,
    "include_edge_deploy": False,
    "include_hf_sync": False,
    "include_rl": False,
}
FULL = {
    "include_curator": True,
    "include_edge_deploy": True,
    "include_hf_sync": True,
    "include_rl": True,
}
OPTIONAL_PATHS = {
    "include_curator": ["curation", "reports/curation"],
    "include_edge_deploy": ["deploy"],
    "include_hf_sync": ["scripts/sync_hf.py", "configs/storage/hf_hub.yaml"],
    "include_rl": ["rl"],
}


TRAIN = ("uv", "run", "--no-sync", "python", "scripts/train.py")


def clean_env() -> dict[str, str]:
    """Hide this repository's environment and git identity from the generated project."""
    identity = {"NAME": "Template Test", "EMAIL": "test@example.invalid"}
    hidden = ("VIRTUAL_ENV", "PYTHONPATH", "RUN_PLATFORM")
    env = {k: v for k, v in os.environ.items() if k not in hidden}
    for role in ("AUTHOR", "COMMITTER"):
        env |= {f"GIT_{role}_{key}": value for key, value in identity.items()}
    return env


def run(cwd: Path, *command: str, ok: bool = True) -> str:
    """Run a command and return its output. Fail if the exit status is not as expected."""
    result = subprocess.run(
        command,
        cwd=cwd,
        env=clean_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    print(f"$ {' '.join(command)}\n{result.stdout}")
    assert (result.returncode == 0) == ok, f"{' '.join(command)}\n{result.stdout}"
    return result.stdout


def train(project: Path, *overrides: str) -> str:
    return run(project, *TRAIN, *overrides)


def render(dst: Path, src: Path = ROOT, **answers: object) -> Path:
    # Without vcs_ref="HEAD", Copier renders the newest tag instead of the current code.
    run_copy(str(src), dst, data=answers, defaults=True, overwrite=True, vcs_ref="HEAD", quiet=True)
    return dst


def lint(project: Path) -> None:
    run(project, "ruff", "check", "--no-cache", ".")
    run(project, "ruff", "format", "--no-cache", "--check", ".")


def text_files(project: Path) -> list[Path]:
    return [p for p in project.rglob("*") if p.is_file() and ".git" not in p.parts]


@pytest.mark.parametrize(
    "enabled", [c for n in range(5) for c in combinations(OPTIONAL_PATHS, n)], ids="+".join
)
def test_optional_modules(tmp_path: Path, enabled: tuple[str, ...]) -> None:
    project = render(tmp_path / "p", **{name: name in enabled for name in OPTIONAL_PATHS})
    for name, paths in OPTIONAL_PATHS.items():
        for path in paths:
            assert (project / path).exists() == (name in enabled), path
    # Without the edge extra, the ONNX export test is skipped.
    for path in ("justfile", ".github/workflows/ci.yml"):
        text = (project / path).read_text(encoding="utf-8")
        syncs = [line for line in text.splitlines() if "uv sync" in line]
        assert ("rl-setup" in text) == ("include_rl" in enabled), path
        assert syncs, path
        for line in syncs:
            assert ("--extra edge" in line) == ("include_edge_deploy" in enabled), line
    assert (project / ".copier-answers.yml").is_file()
    assert (project / "data" / "manifests" / ".gitkeep").is_file()
    lint(project)


@pytest.mark.parametrize(
    "answers",
    [
        {"experiment_tracker": "local", "python_version": "3.11", "license": "Apache-2.0"},
        {"experiment_tracker": "mlflow", "python_version": "3.13"},
        {"package_name": "a_very_long_package_name_for_line_limits"},
        {"project_name": "3D x", "package_name": "xy"},
    ],
    ids=["local-py311-apache", "mlflow-py313", "long-name", "short-name"],
)
def test_answers_render_valid_files(tmp_path: Path, answers: dict[str, str]) -> None:
    project = render(tmp_path / "p", **FULL, **answers)
    lint(project)
    license_id = answers.get("license", "MIT")
    title = "Apache License" if license_id == "Apache-2.0" else "MIT License"
    assert title in (project / "LICENSE").read_text(encoding="utf-8")

    for path in text_files(project):
        text = path.read_text(encoding="utf-8")
        assert "\r" not in text, path
        assert not text or (text.endswith("\n") and not text.endswith("\n\n")), path
        # GitHub Actions and just use double braces too. Nothing else may be left over.
        leftover = re.sub(
            r"\$\{\{.*?\}\}|\{\{ ARGS \}\}|\{\{ if path_exists.*?\) \} \}\}", "", text
        )
        assert "{{" not in leftover and "{%" not in leftover, path
        if path.suffix == ".toml":
            tomllib.loads(text)
        elif path.suffix in (".yaml", ".yml"):
            yaml.safe_load(text)
        elif path.suffix == ".ipynb":
            check_notebook(json.loads(text), path.name)
        if path.suffix in (".py", ".toml") or path.name == "justfile":
            assert text.startswith(f"# SPDX-License-Identifier: {license_id}\n"), path


def check_notebook(notebook: dict, name: str) -> None:
    """Notebooks are committed without outputs, and their code has to be valid."""
    # nbstripout numbers the cells. Other names would make the first commit of a project fail.
    assert [cell["id"] for cell in notebook["cells"]] == [
        str(number) for number in range(len(notebook["cells"]))
    ], name
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == [] and cell["execution_count"] is None, name
        lines = "".join(cell["source"]).splitlines()
        compile("\n".join(line for line in lines if line[:1] not in "!%"), name, "exec")


def test_projects_start_neutral(tmp_path: Path) -> None:
    """The template serves several projects, so no example may come from one of them."""
    project = render(tmp_path / "p", **FULL)
    words = re.compile(r"\b(fly|flies|drosophila|connectome|animals?|mice|helia)\b", re.I)
    found = [
        f"{path.relative_to(project)}: {match.group()}"
        for path in text_files(project)
        if (match := words.search(path.read_text(encoding="utf-8")))
    ]
    assert not found


@pytest.mark.parametrize("answers", [MINIMAL, FULL], ids=["minimal", "full"])
def test_workflow_guide_matches_the_project(tmp_path: Path, answers: dict[str, bool]) -> None:
    """A guide that names a missing command, file or option is worse than none."""
    project = render(tmp_path / "p", **answers)
    guide = (project / "docs" / "workflow.md").read_text(encoding="utf-8")
    card = (project / "docs" / "daily-card.md").read_text(encoding="utf-8")
    justfile = (project / "justfile").read_text(encoding="utf-8")

    recipes = set(re.findall(r"^([a-z][a-z-]*)(?: \*ARGS)?:", justfile, re.M))
    others = [project / "README.md", project / "docs" / "platforms.md"]
    others += (project / "notebooks").glob("*.ipynb")
    for path in others:
        named = re.findall(
            r"(?:^|`|just\"?, \"?)just ([a-z][a-z-]*)", path.read_text("utf-8"), re.M
        )
        assert set(named) <= recipes, path
    used = set(re.findall(r"(?:^|`)just ([a-z][a-z-]*)", guide, re.M))
    assert {"ci", "evaluate", "predict"} <= used <= recipes
    on_card = set(re.findall(r"`just ([a-z][a-z-]*)", card))
    assert {"ci", "evaluate"} <= on_card <= recipes

    # The guide and its one-page version have to name the same steps in the same order.
    loop = re.findall(r"^\d\. \*\*([A-Z][a-z]+)", guide.split("## Core research loop")[0], re.M)
    assert re.findall(r"^\| \d ([A-Z][a-z]+)", card, re.M) == loop
    assert len(loop) == 8

    paths = re.findall(r"`([\w.-]+/[\w./-]*|[\w-]+\.(?:md|toml|lock))`", guide)
    made_later = {".hydra/overrides.yaml", "uv.lock", "deploy/model.onnx", "scripts/export_onnx.py"}
    assert len(paths) > 20
    assert not [p for p in paths if p not in made_later and not (project / p).exists()]

    choices = re.findall(r"\b(hardware|experiment|data|model|storage)=(\w+)", guide)
    assert not [c for c in choices if not (project / "configs" / c[0] / f"{c[1]}.yaml").is_file()]

    headings = {
        re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
        for h in re.findall(r"^#+ (.+)", guide, re.M)
    }
    links = set(re.findall(r"\]\(#([^)]+)\)", guide))
    assert links <= headings
    scenarios = re.findall(r"^### (.+)", guide, re.M)
    assert all(f"[{title}](#" in guide for title in scenarios)


@pytest.mark.parametrize("tracker", ["local", "wandb", "mlflow"])
@pytest.mark.parametrize("answers", [MINIMAL, FULL], ids=["minimal", "full"])
def test_what_goes_where_is_true(tmp_path: Path, answers: dict[str, bool], tracker: str) -> None:
    """The table in the README names folders that exist, and that the layout check knows."""
    project = render(tmp_path / "p", **answers, experiment_tracker=tracker)
    readme = (project / "README.md").read_text(encoding="utf-8")
    table = readme.split("## What goes where")[1].split("\n## ")[0]
    rows = [line for line in table.splitlines() if line.startswith("| ")][2:]
    paths = {path for row in rows for path in re.findall(r"`([\w.-]+/[^`\s]*)`", row)}
    layout = (project / "src/my_ml_project/utils/layout.py").read_text(encoding="utf-8")
    library_folders = (project / "src/my_ml_project/utils/paths.py").read_text(encoding="utf-8")
    ignored = (project / ".gitignore").read_text(encoding="utf-8").splitlines()
    made_later = ("runs/", "data/raw/", "deploy/model.onnx", "scripts/export_onnx.py")
    assert len(paths) > 15
    for path in paths:
        top = path.split("/")[0]
        assert f'"{top}"' in layout, path
        if top == ".cache":
            name = path.split("/")[1]
            assert f'"{name}' in library_folders or name == "pufferlib", path
        elif not path.startswith(made_later):
            assert (project / path.split("<")[0]).exists(), path
    assert {".cache/", "runs/*", "data/raw/*", "data/curated/*"} <= set(ignored)
    for option, name in (("include_rl", "PufferLib"), ("include_edge_deploy", "the main model")):
        assert (name in table) == answers[option]


def test_awkward_text_is_escaped(tmp_path: Path) -> None:
    text = 'Say "hi" & 5 < 6 \\ naïve \U0001f600'
    project = render(tmp_path / "p", description=text, author_name="Zoë O'Neil")
    metadata = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert metadata["description"] == text
    assert metadata["authors"] == [{"name": "Zoë O'Neil"}]


@pytest.mark.parametrize(
    "answers",
    [
        {"project_slug": "foo-"},
        {"project_slug": "foo--bar"},
        {"project_slug": "Foo"},
        {"project_slug": "1foo"},
        {"package_name": "foo-bar"},
        {"package_name": "class"},
        {"package_name": "torch"},
        {"package_name": "a" * 41},
        {"project_slug": "pandera"},
    ],
    ids=lambda a: next(iter(a.values()))[:12],
)
def test_bad_names_are_rejected(tmp_path: Path, answers: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="Validation error"):
        render(tmp_path / "p", **answers)


def test_torch_index_isolation(tmp_path: Path) -> None:
    project = render(tmp_path / "p", **FULL)
    metadata = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    uv = metadata["tool"]["uv"]
    assert "workspace" not in uv
    assert uv["conflicts"] == [[{"extra": "cpu"}, {"extra": "cuda"}]]
    assert all(index["explicit"] and "[" not in index["url"] for index in uv["index"])
    assert not any(d.startswith("torch") for d in metadata["project"]["dependencies"])
    extras = metadata["project"]["optional-dependencies"]
    assert extras["cpu"] == extras["cuda"]
    assert "<" in extras["cpu"][0], "without a cap, a dead index lags behind silently"
    assert uv["sources"]["torch"] == uv["sources"]["torchvision"]
    assert not (project / "uv.lock").exists()


def test_offline_imports_are_banned_in_the_package(tmp_path: Path) -> None:
    project = render(tmp_path / "p", **FULL)
    source = (
        "import nemo_curator\nimport pufferlib\nimport ray\n\nprint(nemo_curator, pufferlib, ray)\n"
    )
    (project / "src" / "my_ml_project" / "bad.py").write_text(source)
    (project / "curation" / "pipelines" / "fine.py").write_text(
        source.replace("pufferlib", "numpy")
    )
    (project / "rl" / "pipelines" / "fine.py").write_text("import pufferlib\n\nprint(pufferlib)\n")
    output = run(project, "ruff", "check", "--no-cache", "--output-format=concise", ".", ok=False)
    assert output.count("TID251") == 3
    assert "fine.py" not in output


def test_only_the_package_needs_types(tmp_path: Path) -> None:
    project = render(tmp_path / "p", **MINIMAL)
    source = "def area(width, height):\n    return width * height\n"
    (project / "src" / "my_ml_project" / "area.py").write_text(source)
    (project / "tests" / "area.py").write_text(source)
    cell = {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None}
    cells = [cell | {"id": "a", "source": source.rstrip()}]
    notebook = {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    (project / "notebooks" / "look.ipynb").write_text(json.dumps(notebook))
    output = run(project, "ruff", "check", "--no-cache", "--output-format=concise", ".", ok=False)
    assert output.count("ANN001") == 2
    assert "notebooks" not in output and "tests" not in output


def test_update_applies_template_changes(tmp_path: Path) -> None:
    source = tmp_path / "template"
    shutil.copytree(
        ROOT, source, ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__", ".*_cache")
    )

    def commit(repo: Path, message: str) -> None:
        run(repo, "git", "add", "--all")
        run(repo, "git", "commit", "--quiet", "--message", message)

    run(source, "git", "init", "--quiet")
    commit(source, "v1")
    run(source, "git", "tag", "v0.0.1")

    project = render(tmp_path / "p", source, **MINIMAL)
    run(project, "git", "init", "--quiet")
    (project / "docs" / "model_card.md").write_text("# Mine\n", encoding="utf-8")
    commit(project, "project")

    with (source / "template" / "REVIEW.md.jinja").open("a", encoding="utf-8") as file:
        file.write("- [ ] New item\n")
    commit(source, "v2")
    run(source, "git", "tag", "v0.0.2")

    run_update(project, data={"include_hf_sync": True}, defaults=True, overwrite=True, quiet=True)
    assert "New item" in (project / "REVIEW.md").read_text(encoding="utf-8")
    assert (project / "docs" / "model_card.md").read_text(encoding="utf-8") == "# Mine\n"
    assert (project / "scripts" / "sync_hf.py").is_file()
    answers = yaml.safe_load((project / ".copier-answers.yml").read_text(encoding="utf-8"))
    assert answers["_commit"] == "v0.0.2"
    assert answers["include_hf_sync"] is True


def check_one_torch_version(project: Path) -> None:
    """CPU, CUDA and macOS must run the same release, or results stop being comparable."""
    lock = tomllib.loads((project / "uv.lock").read_text(encoding="utf-8"))
    versions = {p["version"].split("+")[0] for p in lock["package"] if p["name"] == "torch"}
    assert len(versions) == 1, versions


def check_that_gates_can_fail(project: Path) -> None:
    """Plant one mistake at a time. Each has to fail for its own reason, and only then."""
    package = project / "src" / "my_ml_project"
    tests = ("uv", "run", "--no-sync", "pytest", "-q", "tests/test_architecture.py")
    layers = ("uv", "run", "--no-sync", "lint-imports", "--no-logo")
    types = ("uv", "run", "--no-sync", "ty", "check")
    layout = ("just", "layout")
    upward = "\nfrom my_ml_project.training import losses  # noqa: E402, F401\n"
    mistakes = [
        (package / "models" / "system.py", upward, layers, "not allowed to import"),
        (package / "extra.py", "", layers, "extra"),
        (package / "utils" / "hashing.py", '\nCOUNT: int = "one"\n', types, "invalid-assignment"),
        (project / "configs/hardware/mps.yaml", "\nspeling: 1\n", tests, "speling"),
        (project / "TASK-stray.md", "x\n", tests, "TASK-stray.md"),
        (project / "docs" / "model.pt", "x\n", layout, "docs/model.pt belongs in runs/"),
    ]
    run(project, *tests)
    run(project, *layers)
    run(project, *types)
    run(project, *layout)
    for path, text, command, reason in mistakes:
        original = path.read_text(encoding="utf-8") if path.exists() else None
        path.write_text((original or "") + text, encoding="utf-8")
        assert reason in run(project, *command, ok=False)
        path.write_text(original, encoding="utf-8") if original is not None else path.unlink()


def check_torch_build(project: Path) -> None:
    version = run(
        project, "uv", "run", "--no-sync", "python", "-c", "import torch; print(torch.__version__)"
    )
    if sys.platform != "darwin":
        assert "+cpu" in version


def newest_run(project: Path) -> Path:
    return max((project / "runs").rglob("provenance.json"), key=os.path.getmtime).parent


@pytest.mark.e2e
def test_minimal_project_works(tmp_path: Path) -> None:
    project = render(tmp_path / "p", **MINIMAL)
    run(project, "just", "setup")  # also proves that setup works before `git init`
    check_torch_build(project)
    check_one_torch_version(project)
    run(project, "just", "ci")  # check, test and smoke, exactly as in the generated CI
    check_that_gates_can_fail(project)

    # The smoke run compares the model with the trivial baseline.
    smoke = (project / "runs" / "smoke" / "report.md").read_text(encoding="utf-8")
    assert "Samples: 64, in 16 independent groups" in smoke
    assert "macro_f1" in smoke

    # CI refuses a lockfile that does not match pyproject.toml.
    pyproject = project / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    pyproject.write_text(text.replace('"scipy>=1.14"', '"scipy>=1.15"'), encoding="utf-8")
    assert "lockfile" in run(project, "uv", "sync", "--locked", "--extra", "cpu", ok=False)
    pyproject.write_text(text, encoding="utf-8")

    provenance = json.loads((newest_run(project) / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["config"]["train"]["max_steps"] == 2
    assert provenance["uv_lock_sha256"]
    assert provenance["git"] == {"commit": None, "dirty": True}  # no commit yet

    # The default tracker works without an account, and has the name of the folder.
    train(project, "hardware=cpu_smoke", "tracking.enabled=true", "name=tracked")
    newest = newest_run(project)
    assert "_tracked_local_s42_nogit" in newest.name
    (log,) = newest.glob("wandb/offline-run-*/run-*.wandb")
    assert newest.name.encode() in log.read_bytes()
    message = run(project, *TRAIN, "hardware=cpu_smoke", "hydra.run.dir=runs/x", ok=False)
    assert "the code names the folder" in message and not (project / "runs" / "x").exists()
    message = run(project, *TRAIN, "hardware=cpu_smoke", "name=My_run", ok=False)
    assert "does not fit" in message

    # An interrupted run continues from its checkpoint.
    resume = f"resume={(newest / 'checkpoint.pt').relative_to(project).as_posix()}"
    profile = ("hardware=mps", "hardware.device=cpu", "hardware.batch_size=8")
    output = train(project, *profile, "train.max_steps=4", "tracking.enabled=false", resume)
    assert "steps: 4" in output

    # A forgotten hardware profile is an error, not a silent two-step run.
    message = run(project, "uv", "run", "--no-sync", "python", "scripts/train.py", ok=False)
    assert "hardware" in message and "cpu_smoke" in message

    # Two methods over several seeds, on data that no choice was based on.
    for name, choice in (("a", "exp_000_trivial"), ("b", "exp_001_baseline")):
        sweep = ("-m", "seed=1,2,3,4,5", f"name=side-{name}")
        train(project, *sweep, "hardware=cpu_smoke", f"experiment={choice}")
        for folder in sorted((project / "runs").glob(f"*_side-{name}_*/")):
            run_dir = folder.relative_to(project).as_posix()
            run(project, "just", "predict", "--run", run_dir, "--split", "test")
    files = {
        name: [
            path.as_posix() for path in project.glob(f"runs/*_side-{name}_*/predictions_test.jsonl")
        ]
        for name in ("a", "b")
    }
    report = run(
        project,
        *("just", "evaluate", "--group-col", "group_id", "--out-report", "runs/smoke/seeds.md"),
        *("--baseline-preds", *files["a"], "--candidate-preds", *files["b"]),
    )
    assert "Samples: 64, in 16 independent groups" in report
    assert "Seeds: 1, 2, 3, 4, 5" in report

    # The logbook ties the experiment to its runs, and says what is missing.
    run(project, "just", "logbook", "new", "a-vs-b")
    runs = [folder.relative_to(project).as_posix() for folder in project.glob("runs/*_side-*/")]
    assert "Still to write" in run(project, "just", "logbook", "add", "a-vs-b", *runs)
    status = run(project, "just", "logbook")
    assert "a-vs-b: write Question" in status and "side-" not in status
    (page,) = (project / "reports" / "logbook").glob("*.md")
    text = page.read_text(encoding="utf-8")
    page.write_text(text.replace("## Decision", "## Decision\n\nKeep a."), encoding="utf-8")
    logbook_test = ("just", "test", "tests/test_logbook.py")
    assert "a decision, but no Question" in run(project, *logbook_test, ok=False)
    page.write_text(text, encoding="utf-8")
    run(project, *logbook_test)

    for name, shift in (("a", 0.0), ("b", 0.2)):
        rows = [
            {"sample_id": f"s{i}", "group_id": f"g{i // 2}", "accuracy": (i % 7) / 10 + shift}
            for i in range(80)
        ]
        lines = "\n".join(json.dumps(row) for row in rows)
        (tmp_path / f"{name}.jsonl").write_text(lines, encoding="utf-8")
    run(
        project,
        *("just", "evaluate", "--group-col", "group_id"),
        *("--baseline-preds", (tmp_path / "a.jsonl").as_posix()),
        *("--candidate-preds", (tmp_path / "b.jsonl").as_posix()),
    )
    (report,) = (project / "reports" / "eval").glob("*.md")
    text = report.read_text(encoding="utf-8")
    assert "| 95% CI | p-value | Adjusted p | Significant |" in text
    assert "Samples: 80, in 40 independent groups" in text
    (row,) = [line for line in text.splitlines() if line.startswith("| accuracy |")]
    assert "| +0.2000 |" in row
    assert row.endswith("| yes |")
    assert json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))["results"]

    run(project, "git", "add", "--all")
    run(project, "uv", "run", "--no-sync", "pre-commit", "run", "--all-files")


@pytest.mark.e2e
def test_full_project_works(tmp_path: Path) -> None:
    project = render(tmp_path / "p", **FULL, experiment_tracker="mlflow")
    run(project, "just", "setup")
    check_torch_build(project)
    run(project, "just", "check")
    assert "skipped" not in run(project, "just", "test").splitlines()[-1]

    # Curation runs in its own environment, and training accepts what it produces.
    run(project, "just", "test-curation")
    run(project, "just", "curate")

    # The curation tests still pass with a real dataset, although CI does not have its raw data.
    pipeline = project / "curation" / "pipelines" / "run.py"
    settings = project / "curation" / "configs" / "base_ray.yaml"
    originals = {path: path.read_text(encoding="utf-8") for path in (pipeline, settings)}
    stub = "return synthetic_records(cfg)"
    no_data = originals[pipeline].replace(stub, "raise FileNotFoundError")
    renamed = originals[settings].replace("name: multimodal_v1", "name: my_dataset")
    assert no_data != originals[pipeline] and renamed != originals[settings]
    pipeline.write_text(no_data, encoding="utf-8")
    settings.write_text(renamed, encoding="utf-8")
    run(project, "just", "test-curation")
    for path, original in originals.items():
        path.write_text(original, encoding="utf-8")

    training = ("hardware=cpu_smoke", "tracking.enabled=true", "data=multimodal_v1")
    train(project, *training)
    newest = newest_run(project)
    assert (newest / "mlflow.db").is_file()
    provenance = json.loads((newest / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["manifest"]["sha256"]

    # Data without a license that allows training stops the run.
    registry = project / "data" / "manifests" / "licenses.yaml"
    text = registry.read_text(encoding="utf-8")
    denied = text.replace("training_allowed: true", "training_allowed: false")
    registry.write_text(denied, encoding="utf-8")
    script = ("uv", "run", "--no-sync", "python", "scripts/train.py", *training)
    assert "may not be used for training" in run(project, *script, ok=False)
    registry.write_text(text, encoding="utf-8")

    # Reinforcement learning has its own environment too. PufferLib only runs on Linux.
    if sys.platform == "linux":
        run(project, "just", "rl-setup")
        assert "skipped" not in run(project, "just", "rl-test").splitlines()[-1]
        run(project, "just", "rl-train", "--train.total-timesteps", "65536")
        run(project, "just", "rl-export")
        assert list((project / "runs" / "rl").glob("*/policy.onnx"))
    run(project, "uv", "run", "--no-sync", "python", "scripts/pack_runs.py", "--out", "../zips")
    packed = {path.stem for path in (tmp_path / "zips").glob("*.zip")}
    assert newest.name in packed and all(name.count("_") >= 4 for name in packed)

    # After all of this, no library has left a file in the wrong place.
    run(project, "just", "layout")

    push = (
        "uv run --no-sync python scripts/sync_hf.py push multimodal_v1 --repo-id me/data --dry-run"
    )
    assert "would upload manifests/multimodal_v1.json" in run(project, *push.split())
