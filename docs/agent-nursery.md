# Agent nursery

Grow an agent's prompt with evals, and keep the family tree of every version.

```mermaid
flowchart LR
    seed([Seed<br>a weak first prompt]) --> sprout[Sprout<br>a stronger model<br>writes variants]
    sprout --> prune[Prune<br>keep one only if it<br>clearly beats its parent]
    prune -->|next generation| sprout
    prune --> harden[Harden<br>test the survivor<br>on unseen cases]
    harden -->|its failures become<br>training cases| sprout
    harden -.-> graduate([Graduate<br>your sign-off])
```

```bash
uvx --from git+https://github.com/nlauchande/gradflo gradflo new my-agent --template nursery
```

Then, in a JupyterLab terminal of `uv run gradflo start`:

```bash
python nursery.py evals
```

```bash
python nursery.py grow
```

| Where | What |
|---|---|
| `prompts/v0.md`, `v1.md`, ... | Every version of the prompt. Each stage is a git commit, so git is the master copy |
| `tree.json`, `tree.html` | The family tree: each version, its parent, its score, and why it was kept or dropped |
| MLflow, experiment `gradflo-nursery` | One run per scoring pass: the prompt, the model, the score and every reply |
| `cases/train.jsonl` | Cases used to choose between prompts. Failures from hardening, and from real use, are added here |
| `cases/unseen.jsonl` | Cases used only to harden. A batch is used once |
| `desk.py` | The example agent, a returns desk for a made-up shop. Swap it for your own |

Real runs call models through Claude Code (the `claude` command, signed in), so they use your Claude plan and need no API key. `python nursery.py` with nothing after it is a practice run with a stub in place of every model.

## Check the evals before tuning anything

`evals` scores the seed prompt with a stub, with the agent's model and with a stronger model. If the three do not come out in that order, the cases cannot show a prompt getting better, and `grow` refuses to start.

The first four sets of cases written for this template failed that check. Haiku 5.5 and Sonnet 5.6 got every case right with the weak prompt, however long and awkward the orders became. The check passed once the agent was an older, smaller model, Haiku 4.5 with thinking off:

| Model, with the same weak prompt | Training cases right |
|---|---|
| Stub (refunds the whole order, always) | 0 of 36 |
| Haiku 4.5, thinking off (the agent) | 16 of 36 |
| Haiku 5.5 | 36 of 36 |

## A real run

One weak prompt, two rounds, real model calls only (23 December 2026). Sonnet 5.6 wrote 16 variants; 3 were kept and 13 dropped.

```mermaid
flowchart LR
    v0(["v0 · the seed<br>16/36"])
    v0 --> v1["v1 · 18/36"]:::dropped
    v0 --> v2["v2 · 9/36"]:::dropped
    v0 --> v3["v3 · 16/36"]:::dropped
    v0 --> v4["v4 · 18/36"]:::dropped
    v0 --> v5["v5 · 19/36"]:::dropped
    v0 --> v6["v6 · 12/36"]:::dropped
    v0 --> v8["v8 · 22/36"]:::dropped
    v0 ==> v7(["v7 · 23/36<br>warn only about known slips"]):::held
    v7 --> v9["v9 · 23/45"]:::dropped
    v7 --> v10["v10 · 22/45"]:::dropped
    v7 --> v12["v12 · 19/45"]:::dropped
    v7 ==> v11(["v11 · 29/45<br>+ the wrong-date slip"]):::kept
    v11 --> v13["v13 · 26/45"]:::dropped
    v11 --> v14["v14 · 21/45"]:::dropped
    v11 --> v16["v16 · 26/45"]:::dropped
    v11 ==> v15(["v15 · 34/45<br>+ a final check of 3 slips"]):::held
    v15 -.-> you(["your sign-off"])
    classDef dropped stroke:#999,color:#777,fill:none
    classDef kept stroke:#476f0f,stroke-width:2px,fill:none
    classDef held stroke:#0c5f5c,stroke-width:3px,fill:none
```

Thick outline: also held up on unseen cases. Grey: dropped. Scores are training cases right when each version was pruned.

On 30 fresh cases that no prompt was chosen on:

| Prompt | Haiku 4.5, thinking off | Haiku 5.5 |
|---|---|---|
| v0, the seed | 17 of 30 | 29 of 30 |
| v7 | 20 of 30 | |
| v11 | 19 of 30 | |
| v15, waiting for sign-off | 24 of 30 | 30 of 30 |

What the run showed about the nursery itself:

- **Half the variants were no better than their parent**, and two were much worse. Without the prune step a plausible rewrite would have gone in on faith.
- **Scores move by about 3 cases between identical passes** (v0 got 16 and then 13 of the same 36). That is why a lead has to be clear, and why a near miss gets a second pass.
- **v11 was kept on an unfair comparison.** The cases v7 had failed when unseen went into training with v7's failing replies reused, so v7 scored 0 of 9 on them by construction. Asked afresh it got 2 of 9, which makes it 25 against v11's 29 of 45: ahead, but not clearly. On unseen cases v11 did no better than v7. `nursery.py` now asks afresh, and a test covers it. Hardening is what caught this: v15 had to beat v7 on fresh cases, and did.

## Your own agent

Replace `desk.py` with a module that has three functions, put your cases in `cases/`, and write your first prompt in `prompts/v0.md`.

| Function | What it does |
|---|---|
| `message(case)` | The text the model is given for one case |
| `grade(case, reply)` | Whether the reply is right, as a dict with `"right"` |
| `stub(case)` | A reply from a program with no judgement, for the evals check |

The models are set at the top of `nursery.py`, or with `NURSERY_AGENT`, `NURSERY_STRONGER` and `NURSERY_GARDENER`.
