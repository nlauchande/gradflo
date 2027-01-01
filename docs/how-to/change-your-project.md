# Change libraries, ports and versions

Run these inside your project.

## Add a library

```bash
uv add xgboost
```

Then stop `uv run gradflo start` with Ctrl-C and start it again. On macOS, XGBoost and LightGBM also need `brew install libomp`.

Commit `pyproject.toml` and `uv.lock` together, so that everyone gets the same versions.

## Change a port or another setting

```bash
cp .env.example .env
```

Open `.env`, remove the `#` in front of the line you want, and change its value:

```bash
JUPYTER_PORT=8890
MLFLOW_PORT=5010
```

Start gradflo again. If a port is busy, gradflo takes the next free one, so use the addresses it prints. Every setting is in the [settings reference](../reference/settings.md).

`.env` is not committed to git, so it is a good place for passwords and keys.

## Update gradflo

```bash
uv lock --upgrade-package gradflo
```

The next `uv run` installs it. To see which version you have:

```bash
uv run gradflo --version
```

This gets fixes to the release series your project started with. The range is in `pyproject.toml`, for example `gradflo>=0.1,<0.2`. To move to a newer series, change it there first, on every line that names gradflo, and run the same command. The [releases page](https://github.com/nlauchande/gradflo/releases) says what changed.

If `pyproject.toml` has a `gradflo = { git = ... }` line under `[tool.uv.sources]`, the project follows the newest code in the repository. To follow the releases instead, delete that line and run the same command.

Files that came from the template, such as `train.py`, are yours and do not change.

## Keep your work in git

Your project is already a repository. Create an empty one on GitHub or wherever you like, then:

```bash
git remote add origin https://github.com/<you>/my-project
git push -u origin main
```

## Start again from nothing

To throw away every run and model in this project, stop gradflo and delete the `.gradflo` folder. **This cannot be undone.** Your code and data stay.
