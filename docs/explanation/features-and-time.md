# Features and time

A feature is something a model knows about a case: how late the airport has been running, what a customer spent last month. Most features change over time, and that is where models quietly go wrong.

## The mistake

Say you want to predict, at 9 in the morning, whether a flight will be late. Your data has the average delay for each day, so you join it on the date. The model does very well in testing.

Then it fails in real life. The average for a day includes the evening, and at 9 in the morning nobody knows the evening. In training, the model was shown a little of the future.

Nothing looks broken when this happens. There is no error, and the score is better than it should be, which is a pleasant kind of wrong. It usually comes to light after the model is in use.

The same thing happens when a correction made on Friday is stored under Tuesday's date, and when rows with dates are split at random into training and test. In both, the model learns from things it could not have known.

## When something became known

The cure is to keep, for every value, the time it became **known**, which is often not the time it is **about**. The average for Monday is about Monday, and is known on Tuesday.

With that, every row can ask one question: what was the newest value known at my moment? This is called a point-in-time join. `load` does it for each feature on your list.

Two more dates matter sometimes:

- **When the row was written.** If your data says so, name that column as `written`, and late corrections are not seen early.
- **How old is too old.** Weather from three weeks ago is known, but useless. `max_age_hours` leaves the feature empty instead.

## How gradflo checks a query

gradflo cannot know what your columns mean, but it can test a calculation. It runs the query on all the data, then again on the data as it stood at five earlier moments. A value dated before such a moment must come out the same both times. If leaving out later rows changes it, it was using them, and the group cannot be approved.

This finds mistakes in the query. It does not find a wrong date in a column you were given. For a ready-made file, gradflo did not see the calculation, so the person who approves it vouches for the dates. `gradflo features list` says which features are `checked` and which are `vouched`.

## Why a person approves

One reason for a shared list is that several models can use the same features. Another is that agents now write a lot of this code, and a leaking feature raises the score an agent was asked to raise.

So `load` hands over approved features only, `approve` asks a person in a terminal, and a changed definition has to be approved again. On your own machine this is a guardrail, not a lock. Anyone who can edit the files, an agent included, can edit the approvals. They are in git, so a review will show it.

## When you do not need this

For one model on one or two files, a short query in `load_data` is simpler, as long as you ask of each column: would I have known this at the time?

To see a leak caught, do [the late flights tutorial](../tutorials/late-flights.md).
