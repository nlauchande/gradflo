# Let an agent use your model

In this tutorial you will train a model that tells malignant from benign tumours, and serve it as tools that an AI agent can call. You will play the agent yourself, with a short script, so you need no agent and no account. You will see one call answered and one refused.

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). It helps to have done [Train your first model](first-model.md). The data comes with the project and is for learning only, not for real diagnoses.

## Train a model

```bash
uvx --from git+https://github.com/nlauchande/gradflo gradflo new tumours --template classification
cd tumours
uv run gradflo start
```

When JupyterLab opens, choose **File > New > Terminal**. Type every command below in that terminal.

```bash
python train.py --sweep
```

This trains nine models with different settings. The last lines name the best:

```text
Best roc_auc: 0.994 (run 1c8d348db9c54e6c83578cf2dcd09191, sweep 2dfd1f33...)
MLflow run: 1c8d348db9c54e6c83578cf2dcd09191
```

Copy the run ID from your own last line.

## Write a pretend agent

Agents call tools over a protocol called MCP. In JupyterLab, make a new Python file called `ask.py` next to `train.py`, with this in it:

```python
"""Call the model's tools the way an agent would."""
import asyncio
import json
import sys

from mcp import Client, StdioServerParameters

from train import load_data


async def main(run_id: str) -> None:
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "gradflo.tools_server", run_id])
    _, X_test, _, y_test = load_data()
    tumour = json.loads(X_test.head(1).to_json(orient="records"))[0]

    async with Client(server) as agent:
        print("tools:", [tool.name for tool in (await agent.list_tools()).tools])

        good = await agent.call_tool("predict", {"inputs": tumour})
        print("as measured:", json.dumps(good.structured_content, indent=2))
        print("the real answer was class", y_test.iloc[0])

        tumour["mean radius"] *= 10  # a mistake in the unit
        bad = await agent.call_tool("predict", {"inputs": tumour})
        print("in the wrong unit:", json.dumps(bad.structured_content, indent=2))


asyncio.run(main(sys.argv[1]))
```

It starts the tools, sends one tumour the model has never seen, then sends the same tumour with one number ten times too big.

## Ask

```bash
python ask.py <run-id>
```

It takes a few seconds to start. First come the tools an agent gets:

```text
tools: ['describe_model', 'predict', 'explain_prediction', 'check_input']
```

Then the first answer. These are the parts to look at:

```text
  "status": "answered",
  "prediction": {
    "class": 0,
    "meaning": "malignant",
  ...
  "uncertainty": {
    "available": true,
    "meant_to_cover": 0.9,
    "possible_classes": [
      "malignant"
    ]
  },
```

The model says malignant, and has ruled out benign. The next line tells you that the real answer was class 0, which is malignant, so it was right.

## See a refusal

The second answer is different:

```text
  "status": "refused",
  "problems": [
    "mean radius is 195.5, more than a whole range width outside the training data (6.981 to 28.11). It is probably in another unit or scale, and that cannot be confirmed."
  ],
  "what_to_do": "No prediction was made. Go back to where the values came from. Do not change a number just to make it pass.",
```

An ordinary prediction service would have returned a confident answer here. These tools stop, and say what is wrong in words an agent can pass on to you.

## Read the log

Every call is written down, refusals too:

```bash
python -c "import pandas as pd; print(pd.read_json('.gradflo/tool_calls.jsonl', lines=True)[['tool', 'status']])"
```

```text
      tool    status
0  predict  answered
1  predict   refused
```

## What you have done

You trained a model, served it as tools, and saw it answer a good question and refuse a bad one. Press **Ctrl-C** in the first terminal to stop gradflo.

- To connect a real agent, follow [Connect an agent to a model](../how-to/connect-an-agent.md).
- To understand when the tools refuse, and what they cannot catch, read [Why the agent tools refuse](../explanation/why-tools-refuse.md).
