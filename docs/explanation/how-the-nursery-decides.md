# How the nursery decides

It is easy to change a prompt and feel that it got better. The `nursery` template is built on the suspicion that it often did not.

## The stages

| Stage | What happens |
|---|---|
| Seed | A weak first prompt is scored on the training cases |
| Sprout | A stronger model reads what the best prompt gets wrong, and writes variants |
| Prune | A variant is kept only if it clearly beats its parent |
| Harden | The survivor meets cases that no prompt was chosen on. What it fails becomes training cases |
| Graduate | You read it and sign it off |

## First, test the test

If every model gets every case right, or every case wrong, the cases cannot show a prompt getting better. So before anything grows, the cases are scored with a stub that has no judgement, with the agent's model and with a stronger one. They have to come out in that order.

This is not a formality. The first four sets of cases written for the template failed it: the models got everything right, even with the weak prompt.

## Luck looks like progress

The same prompt, scored twice on the same 36 cases, got 16 right and then 13. A variant that is two ahead has shown nothing.

So the nursery draws the cases again at random thousands of times, and counts how often the variant still wins. It is kept only if that is at least 90%. Between 60% and 90%, both prompts are scored again with two passes before the decision.

## Winning in training is not enough

The prompt with the best score was chosen for its score, so that score flatters it. Hardening uses cases that played no part in the choice. A prompt that won in training and does not clearly beat the last proven one there is dropped, and the nursery goes back.

Cases are used once for this. Failures move into training, and the rest are set aside, because a case that has been used to choose is no longer unseen.

## What a real run looked like

In one run, a stronger model wrote 16 variants. 3 were kept and 13 dropped. About half were no better than the prompt they came from. On 30 fresh cases, the seed got 17 right and the final prompt 24.

[The full record](https://github.com/nlauchande/gradflo/blob/main/docs/agent-nursery.md) has the whole family tree, and a mistake in the nursery itself that hardening brought to light.

## Why you sign off

The cases only measure what somebody thought to write down. A prompt can pass all of them and still say something you would not want said. That is why nothing graduates by itself.

To run it, see [Grow an agent's prompt](../how-to/grow-a-prompt.md).
