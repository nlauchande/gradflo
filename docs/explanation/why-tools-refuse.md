# Why the agent tools refuse

A model answers any row of numbers. Give it a weight in grams where it learned kilograms, and it returns a number that looks like all the others. A person might notice. An agent passes it on, or acts on it.

gradflo's agent tools put a check in front of the model. They refuse what they cannot read safely, warn when a case is unlike the training data, and say how sure the model can honestly be.

## Does it help?

44 calls were sent to a plain prediction server and to the tools. 32 of them had a mistake planted by hand:

| | Plain server | The tools |
|---|---|---|
| Mistakes answered as if nothing was wrong | 28 of 32 | 5 of 32 |
| Mistakes refused | 4 | 20 |
| Mistakes answered with a warning | 0 | 7 |
| Good calls refused | 0 of 12 | 0 of 12 |

After that, all 363 held-out rows went in as good calls. None was refused, and 9 carried a warning.

The same author wrote the mistakes and the checks, so real agents will find others. [The full record](https://github.com/nlauchande/gradflo/blob/main/docs/models-as-tools.md) has the details and how to run it again.

## What no check can see

The five that got through left every value looking ordinary: two similar columns swapped, or a distance in miles that the caller said was in kilometres. No check on the values alone can find those. This is why recording units in `model_tool.toml` helps, and why the tools ask the agent to state the unit its source gives.

## Why a whole range width

A number a little outside the training data is answered with a warning, because real cases do sometimes go past the edge. A number more than a whole range width outside is refused, because that is most often another unit. It is a rule of thumb. If you know the real limits, write them under `[limits]`, and they are used instead.

## Why the range is sometimes missing

The uncertainty range comes from how wrong the model was on rows it had not seen. That says something about similar cases, and nothing about unusual ones. So when there is a warning, the range is withheld.

Ranges can also be wide. For the regression template it is 209 wide, on a target that runs from 25 to 346. That is not a fault in the range. It is how little that model knows about one patient.

## Why it checks your training data

The server learns what is normal by calling `load_data` again, so it has to be sure that this is the same data. It scores the test rows and compares the result with what the run logged. If they differ, it says so and falls back to checking types. A change to the training rows alone would not show.

## What still depends on the agent

The tools can refuse, but they cannot make an agent respect it. An agent that fills in a missing value with a guess gets an answer. [The `gradflo-model-tools` skill](../how-to/install-skills.md) teaches agents what to do instead.
