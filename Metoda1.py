#!/usr/bin/env python
# coding: utf-8

# In[ ]:


def show_worst_alignments_per_language(
    df,
    k=5,
    method=None,
    language_col="target_language",
    similarity_col="alignment_similarity"
):
    """
    Return top K worst sim for each language vs ENG 
    """

    work_df = df.copy()

    if method is not None:
        work_df = work_df[work_df["method"] == method]

    result = []

    for lang in sorted(work_df[language_col].unique()):
        sub = work_df[work_df[language_col] == lang]

        worst_k = (
            sub
            .sort_values(similarity_col, ascending=True)
            .head(k)
        )

        result.append(worst_k)

    return pd.concat(result, ignore_index=True)

cols = [
    "target_language",
    "en_sentence_id",
    "target_sentence_id",
    "alignment_similarity",
    "alignment_cost",
    "en_screen_id",
    "target_screen_id"
]

#weighted
worst_weighted = show_worst_alignments_per_language(
    df_weighted,
    k=5,
    method="hungarian_weighted"
)

worst_weighted[cols]

#unweighted
worst_unweighted = show_worst_alignments_per_language(
    df_unweighted,
    k=5,
    method="hungarian_unweighted"
)

worst_unweighted[cols]

