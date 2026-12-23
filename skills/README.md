# Skills for agents

Two skills that teach a coding agent how to work in a gradflo project. They follow the open [Agent Skills](https://agentskills.io) format, so any agent that reads `SKILL.md` files can use them.

| Skill | Ask your agent | Needs |
|---|---|---|
| [`gradflo-model-tools`](gradflo-model-tools/SKILL.md) | "Let my agent call this model", "Is this prediction safe to use?" | The `gradflo.tools_server` module |
| [`gradflo-experiment`](gradflo-experiment/SKILL.md) | "Is logistic regression better here?", "Does the detailed prompt help?" | Any gradflo project |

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
