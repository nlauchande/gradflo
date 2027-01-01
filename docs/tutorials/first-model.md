# Train your first model

In this tutorial you will create a gradflo project, train several models, compare them and get predictions from the best one. The models predict how far a patient's diabetes progresses in a year, from data that comes with the project.

You need a terminal and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv installs everything else, Python included. The first run downloads a little under 1 GB.

## Create a project

```bash
uvx --from git+https://github.com/nlauchande/gradflo gradflo new my-project --template regression
```

After a moment you will see:

```text
Created /home/you/my-project from the regression template.
A new git repository, with a first commit.

Next:

  cd my-project
  uv run gradflo start
```

`my-project` is an ordinary folder that belongs to you.

## Start gradflo

```bash
cd my-project
uv run gradflo start
```

The first start takes longer, because uv downloads the libraries. Then it prints:

```text
Starting MLflow ...
Starting JupyterLab ...

gradflo is running

  JupyterLab  http://127.0.0.1:8888/lab?token=...
  MLflow      http://127.0.0.1:5001  (local)
```

JupyterLab opens in your browser. If it does not, copy its whole address, token included, into the browser.

Leave this terminal alone from now on. gradflo runs for as long as it is open.

## Run the notebook

In JupyterLab, double-click `walkthrough.ipynb` in the list of files on the left. Then choose **Run > Run All Cells** from the menu.

The notebook loads the data, trains one simple model called `ridge`, and then four stronger ones called `boosting` with different settings. Look for this table near the end:

```text
        tags.mlflow.runName  metrics.rmse  metrics.mae  metrics.r2
0  boosting depth=2 lr=0.02     52.415083    42.661817    0.481453
1  boosting depth=3 lr=0.02     53.229933    43.829454    0.465205
2  boosting depth=3 lr=0.05     53.452255    43.698957    0.460728
3  boosting depth=2 lr=0.05     53.484110    43.793935    0.460085
4                     ridge     53.777454    42.811999    0.454147
```

`rmse` is the typical size of the error, so lower is better. The best model is at the top. Notice how close the five are: on a small dataset, the simple model is hard to beat.

## Look at the runs in MLflow

Open the MLflow address from your terminal, `http://127.0.0.1:5001`. Choose the experiment **gradflo-regression**.

There are your five runs. Nobody had to set this up: every training run is recorded as it happens. Click one, and you will find its settings, its scores, a plot of predicted against actual values, and the model itself.

## Train from the terminal

The notebook called code in `train.py`. Now run that file directly.

In JupyterLab, choose **File > New > Terminal**, and type:

```bash
python train.py --max-depth 2 --learning-rate 0.01
```

The last two lines look like this, with a run ID of your own:

```text
boosting: rmse=52.753, mae=43.019, r2=0.475
MLflow run: 373f8d74a3694a8c85f5210d86a5db99
```

Go back to MLflow and reload the page. The new run is at the top of the list.

Copy the run ID from your terminal. You will use it next.

## Get predictions from your model

First make a small file of patients the model has not seen. In the same JupyterLab terminal:

```bash
python -c "from train import load_data; load_data()[1].head(5).to_csv('rows.csv', index=False)"
```

Now score it, with your run ID in place of `<run-id>`:

```bash
gradflo deploy <run-id> --mode batch --input rows.csv
```

```text
Wrote predictions to rows.predictions.csv
```

Double-click `rows.predictions.csv` in the file list. It has one prediction for each of the five patients.

## Stop, and keep your work

Go back to the first terminal and press **Ctrl-C**. JupyterLab and MLflow stop, and your runs stay in the project. They will be there the next time you run `uv run gradflo start`.

Save your work in git:

```bash
git add uv.lock rows.csv walkthrough.ipynb
git commit -m "Train my first models"
```

## What you have done

You created a project, trained six models, compared them, and used one to predict. That is the whole loop, and it stays the same when the data is yours.

- To swap in your own data, follow [Use your own data](../how-to/use-your-own-data.md).
- To give other programs predictions over HTTP, follow [Serve a model](../how-to/serve-a-model.md).
- To carry on learning, go to [Predict late flights with approved features](late-flights.md).
