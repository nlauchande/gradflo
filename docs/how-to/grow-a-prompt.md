# Grow an agent's prompt

The `nursery` template improves an agent's prompt in stages. A stronger model writes variants, your test cases score them, and a variant is kept only if it clearly wins. [How the nursery decides](../explanation/how-the-nursery-decides.md) explains the method.

Real runs need [Claude Code](https://claude.com/claude-code) installed and signed in. They use your Claude plan, and each round makes a few hundred model calls. The practice run needs neither.

## Create the project

```bash
uvx --from git+https://github.com/nlauchande/gradflo gradflo new my-agent --template nursery
cd my-agent
uv run gradflo start
```

Run the commands below in a JupyterLab terminal (**File > New > Terminal**).

## See it run without a model

```bash
python nursery.py
```

A stub answers in place of every model, so nothing improves and nothing in your folder changes. It shows the stages and logs to MLflow.

## Check your cases first

```bash
python nursery.py evals
```

This scores the first prompt with a stub, with your agent's model and with a stronger one. The three have to come out in that order. If they do not, the cases cannot show a prompt getting better, and `grow` refuses to start. Make the cases harder, or grow the prompt for a smaller model.

## Grow

```bash
python nursery.py grow
```

By default that is two rounds. Each round writes and scores variants twice, then tests the survivor on cases it has never seen. For a smaller run:

```bash
python nursery.py grow --rounds 1 --generations 1 --variants 2
```

Each stage is a git commit, and replies are kept, so a run that stops halfway does not pay again for the calls it made.

## Look at the result

```bash
python nursery.py tree
```

This prints the family tree and writes `tree.html`: every version, its parent, its score, and why it was kept or dropped. The prompts are in `prompts/`.

## Sign off

Read the best prompt. If you agree with it:

```bash
python nursery.py graduate
```

It is copied to `prompts/graduated.md`. Nothing graduates without you.

## Use your own agent

1. Write your first prompt in `prompts/v0.md`. A weak one is fine.
2. Put your cases in `cases/train.jsonl`, and others in `cases/unseen.jsonl`. Each line is one case, with at least `id`, `input` and `expected`.
3. Edit `desk.py`. Keep `read_cases` and `write_cases`, and replace these three functions:

| Function | What it does |
|---|---|
| `message(case)` | Returns the text the model is given |
| `grade(case, reply)` | Returns whether the reply is right, as `{"right": ..., "readable": ..., "answer": ...}` |
| `stub(case)` | Returns a reply from a program with no judgement, for the evals check |

4. Delete `fresh_unseen` from `desk.py`, since it makes up cases for the example. After each round, add new cases to `cases/unseen.jsonl` yourself.

## Choose the models

Set these in `.env`, then restart gradflo:

| Setting | Which model | Default |
|---|---|---|
| `NURSERY_AGENT` | The one the prompt is for | `claude-haiku-4-5/no-thinking` |
| `NURSERY_STRONGER` | The one the cases are checked against | `haiku` |
| `NURSERY_GARDENER` | The one that writes variants | `sonnet` |

`/no-thinking` after a name turns extended thinking off.
