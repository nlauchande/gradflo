# Skills for agents

Two skills that teach a coding agent how to work in a gradflo project. They follow the open [Agent Skills](https://agentskills.io) format, so any agent that reads `SKILL.md` files can use them.

| Skill | Ask your agent | Needs |
|---|---|---|
| [`gradflo-model-tools`](gradflo-model-tools/SKILL.md) | "Let my agent call this model", "Is this prediction safe to use?" | An up-to-date gradflo, with `gradflo.tools_server` |
| [`gradflo-experiment`](gradflo-experiment/SKILL.md) | "Is logistic regression better here?", "Does the detailed prompt help?" | Any gradflo project |

How `gradflo-experiment` gets to an answer:

![Sketch of gradflo-experiment: write the plan, test the test, find the gap, try 3 splits, run 10 new splits, then answer yes, no or no clear difference. It stops early if the test is blind or nothing is left to gain.](../docs/images/skill-experiment.png)

What `gradflo-model-tools` changes, in a trial with seven agents:

![Sketch of a trial of gradflo-model-tools: given 6 deliveries of which the model can answer 2, agents with the skill gave 2 times and left 4 blank, and agents without it guessed.](../docs/images/skill-model-tools.png)

## Install

In your gradflo project, with Node:

```bash
npx skills add nlauchande/gradflo
```

It asks which skills and which agent you want. Or copy them with git. This is for Claude Code, which reads `.claude/skills/`:

```bash
git clone --depth 1 https://github.com/nlauchande/gradflo /tmp/gradflo-skills
mkdir -p .claude/skills
cp -r /tmp/gradflo-skills/skills/gradflo-* .claude/skills/
```

Start a new agent session afterwards. Commit the copied folder if your team should have the skills too.
