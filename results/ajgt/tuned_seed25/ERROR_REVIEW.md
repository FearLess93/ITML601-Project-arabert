# AJGT seed-25 error review

The 30 rows in `error_annotations_automatic.csv` and `error_annotations.json` are preliminary labels from `kiro/auto`. They are not human-validated. Public notes omit original tweet wording.

`error_annotation_review.csv` is the sheet for two independent human reviewers. Human columns start empty. `review_status` is `pending_human_review` on every row.

Reviewers fill only their own columns:

- `reviewer_a_id`, `reviewer_a_primary_category`, `reviewer_a_confidence`
- `reviewer_b_id`, `reviewer_b_primary_category`, `reviewer_b_confidence`

After both reviews, set `agreement` to `agree` or `disagree`. If the primary categories disagree, a third person fills `adjudicated_primary_category` and `adjudicator_id`. Leave `review_status` as `pending_human_review` until that process is finished. Do not mark the review complete in advance, and do not copy the automatic label into a reviewer column as if a person had chosen it.

Do not add tweet text to these files. A future run of `examples/tier1_ajgt.py --export-errors-full` writes `error_annotation_public.csv` without text and `error_text_private.csv` with text. The private file is gitignored.
