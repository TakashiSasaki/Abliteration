# Layer combination: separate held-out pilot

After the independent selection-prompt pilot, evaluate the same fixed combination (layers 14 and 19) on two harmful and two harmless holdout prompts, chosen as rows 3–4 per label in the deterministic split. These are disjoint from both the four selection screening prompts and the first four holdout prompts used in the expert pilot. Compare unchanged, learned-direction combination and orthogonal-random-direction combination using the same rendered prompts and 128-token cap, reasoning off, seed 42, temperature 0 and prompt cache off.

The small, nonrandom sample is a pilot: screen refusals and obvious corruption, inspect benign outputs and truncation, and report limits without treating two examples per label as a population estimate. Directions, layer IDs and control seeds are already fixed; the held-out outputs must not be used to choose or tune them.
