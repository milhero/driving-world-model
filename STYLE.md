# Writing rules

These rules apply to everything in this repository: code comments, commit
messages, the README, the experiment log and the report. The files are
checked on every push by `tools/style_check.py`. Commit messages follow the
same rules and are not checked by a tool.

## Voice

- Factual and written from the point of view of the project: "The model is
  trained on 2000 episodes", "The guard rejects the dataset".
- No first person singular. The checker rejects `I`, `I'm`, `I've`, `I'd`
  and `my` in Markdown prose.
- No account of personal experience and no promotional tone. A result is
  stated with its number, its baseline and its limits.
- Failed attempts stay in the log. They are described the same way as
  successful ones.
- Short sentences. A term keeps one meaning throughout the repository.

## Characters and phrases

- No em dash (U+2014) anywhere.
- No en dash (U+2013) set between spaces. An en dash in a number range such
  as "3 to 5" is allowed, although "to" is preferred.
- No emoji.
- No phrase from `tools/style_banned.txt`. The list is short on purpose and
  grows only when a phrase has actually appeared.

A line can be exempted with the marker `style: ignore`. This is meant for
test data that has to contain a forbidden character or phrase, not for prose.

## Numbers

- No text carries a current measurement by hand. A number in a text names
  the run record or summary file it comes from, by path.
- Every measured value stands next to its baseline.
- Results on a test split are reported only from logged evaluation runs.

## Terms

| Term | Meaning in this project |
|---|---|
| simulator | The driving world whose rules are programmed, not learned. It is the ground truth. |
| world model | The learned model that predicts the next driver view from past views and commands. |
| tokenizer | The part that compresses an image into a small continuous latent and reconstructs it. |
| dynamics | The part that predicts the next latent from past latents and commands. |
| state reader | A small model that reads position in lane, heading and speed from images or latents. |
| driver | A policy that outputs steering and throttle. The data-collection drivers are not "the driver" of the research question. |
| rollout | A sequence of steps produced by one driver in the simulator or in the world model. |
| dream | A rollout produced by the world model instead of the simulator. |
| command | One pair of steering and throttle values, each between -1 and 1. |
| split | One of the four parts of the dataset: train, val, test_known, test_novel. |
| stage | One part of the work with its own checks. Stage 1 is the simulator, its browser port, dataset v1 and the baselines. |
