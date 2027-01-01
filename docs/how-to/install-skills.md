# Teach a coding agent to use gradflo

gradflo has two skills for coding agents. They follow the open [Agent Skills](https://agentskills.io) format, so any agent that reads `SKILL.md` files can use them.

| Skill | What it teaches | Ask your agent |
|---|---|---|
| `gradflo-model-tools` | To connect a model as tools, and to respect a refusal | "Let my agent call this model" |
| `gradflo-experiment` | To plan a fair comparison and say what it does and does not show | "Is logistic regression better here?" |

## Install with Node

In your project:

```bash
npx skills add nlauchande/gradflo
```

It asks which skills and which agent you want.

## Or copy them

For Claude Code, which reads `.claude/skills/`:

```bash
git clone --depth 1 https://github.com/nlauchande/gradflo /tmp/gradflo-skills
mkdir -p .claude/skills
cp -r /tmp/gradflo-skills/skills/gradflo-* .claude/skills/
```

Start a new session with your agent afterwards. Commit the folder if your team should have the skills too.
