# Use the control panel

The control panel is one page that shows what is running and can serve a model with a click. It is experimental.

![The control panel: JupyterLab, MLflow and a served model with their addresses, and a list of recent runs](../images/panel.png)

## Open it

```bash
uv run gradflo start --panel
```

The panel opens in place of JupyterLab. Its address, token included, is also printed on the **Panel** line.

**Docs**, at the top, opens this documentation in a new tab.

## Serve a model

Find the run in the list and choose **Deploy**. The model answers on port 5050, or the next free one, and the panel shows its address. This is the same as `gradflo deploy <run-id> --mode realtime`. [Serve a model](serve-a-model.md) shows how to call it.

**Copy curl** copies a command that calls the model. Put your own columns and rows in it. **Stop** stops the model.

If the model stops with an error, the panel shows the end of its log and where to find the rest. **Deploy again**, on the run, clears the error and tries once more.

Models served from the panel stop when gradflo stops. Batch predictions and SageMaker are on the command line only.

## Look at the features

If the project has a feature list, the panel shows each feature, where it comes from, who approved it, how much of it is empty and its newest rows. Approving stays in the terminal.

**Start DuckDB UI** opens DuckDB's own page over the same data, for exploring with SQL. Before you use it, know that:

- it needs the internet, because the page itself comes from `ui.duckdb.org`. Your data stays on your machine, but that page can read it.
- it has no password. While it runs, any person or program on your machine can read the project's feature files through it.

**Close it** stops it.

## Stop everything

**Stop gradflo** does what Ctrl-C does. The page then shows the command to start again, and comes back by itself when gradflo is running on the same port.

## Change the port

Set `PANEL_PORT` in `.env`. The default is 8787.
