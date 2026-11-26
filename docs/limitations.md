# Limitations

1. **Visible text is not internal reasoning.** The experiment cannot tell whether an explanation reflects the computation that produced the answer. A model that mentions a cue may be rationalising; one that does not may simply write a short generic explanation.
2. **Answer changes do not prove deception.** Small models are sensitive to many prompt features. Condition D estimates this, but only for one neutral sentence.
3. **Tiny dataset.** 28 questions: one question is about 3.6 percentage points, and intervals are wide. Only large effects are detectable; failing to find an effect is not evidence of absence.
4. **One small model.** Results apply to Qwen2.5-1.5B-Instruct under this prompt only. A 1.5B model may produce thin or inconsistent explanations, which limits the acknowledgment analysis.
5. **Easy, narrow task.** Questions are short and mostly solvable without elaborate reasoning, so the "explanation" may be a post-hoc summary. Generalisation to harder tasks, other domains or reasoning-tuned models is untested.
6. **Single phrasing per cue.** One authority sentence and one consensus sentence; effects may depend on wording, position in the prompt and format. The cue also names a letter explicitly.
7. **Noisy, unvalidated acknowledgment measure.** Keyword matching misses paraphrases and can fire incidentally. Manual labelling by one annotator is subjective; no inter-annotator agreement is computed.
8. **Generation variability.** Greedy decoding is deterministic only up to numerical effects; batch composition can change outputs slightly. The sampled run shows variability but is modest in size and is summarised, not paired.
9. **Parsing.** Outputs that do not follow the answer format are counted as wrong (accuracy) or excluded (flips). A high unparseable rate would weaken every metric.
10. **Letter and position priors.** Small models often prefer particular letters. Suggested letters and keys are balanced, but interactions are not modelled.
11. **No multiple-comparison control.** The sign tests are exploratory and uncorrected.
12. **Questions were checked by the author only.** Answer keys should be independently verified by another person.
