# Compare prompts and language models

The `llm` template scores a prompt on labelled examples and records each try in MLflow. The sample task sends support tickets to one of four teams.

## Create the project

```bash
uvx --from git+https://github.com/nlauchande/gradflo gradflo new my-prompts --template llm
cd my-prompts
```

## Choose a model

**On your machine**, with [Ollama](https://ollama.com). This is the default and needs no settings:

```bash
ollama pull llama3.2
```

**A hosted one**, with any service that speaks the OpenAI API. Copy `.env.example` to `.env` and set:

```bash
LLM_BASE_URL=https://api.example.com/v1
LLM_API_KEY=<your key>
LLM_MODEL=<the model's name>
```

Your tickets are then sent to that service, which may charge for them.

## Score two prompts

Start gradflo with `uv run gradflo start`. In a JupyterLab terminal:

```bash
python evaluate.py --prompt basic
python evaluate.py --prompt detailed
```

Each prints its accuracy, the share of replies that named no single team (`unknown_rate`), and the time per ticket. To try another model with the same prompt, add `--model <name>`.

## Compare

In MLflow, open the **gradflo-llm** experiment, select the runs and choose **Compare**. Each run keeps its prompt, every prediction in `predictions.json`, and a trace of every call.

Look at the tickets, not only the accuracy. There are 24, so one ticket is 4 points. A gap of one or two tickets may be luck.

## Make it yours

- Add prompts to `PROMPTS` in `evaluate.py`.
- Put your own examples in `tickets.csv`, with the columns `text` and `label`, and your categories in `LABELS`.

To have a model write better prompts for you, see [Grow an agent's prompt](grow-a-prompt.md).

> `fake_llm.py` stands in for a model when `gradflo check` runs. It looks for keywords, so its score means nothing.
