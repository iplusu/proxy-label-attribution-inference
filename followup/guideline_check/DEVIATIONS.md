# Deviations

1. **Run and analysis.** None. Labeling and the analysis each ran once under the manifest in `APPROVED.txt`.
2. **Reporting text (section 6 of `PREREG.md`), changed after the result was known.**
   - The added PASS_GUIDELINE sentence was put in the singular because one word reversed.
   - The text states that this word lies outside the slur set classified in advance.
   - Citations for the two datasets were added.
   - The counts 0 of 4 and 0 of 7 now carry the condition "under the checklist", with the neutral-prompt counts (0 and 1) beside them.
   - The share of posts labeled as hate speech per slur (8-18% and 16-40%) and over all posts (16% and 53%) was added. The per-word shares are the secondary measure of section 5.
3. **Proposal hypothesis H1, changed after the result was known.** The proposal now defines adherence net of the change on all other items, computes a threshold per rule-feature pair by simulation, fixes the list of pairs above threshold before annotator labels on the evaluation items are collected or opened, and counts an empty list as a failure. The calculation in `posthoc/` prompted the change of definition. `PREREG.md` sets no adherence threshold, and this check is not a test of H1.
