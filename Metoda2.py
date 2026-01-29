#!/usr/bin/env python
# coding: utf-8

# In[ ]:


def show_worst_alignments_for_specific_language(
    df,
    target_language,
    k=5,
    method=None,
    language_col="target_language",
    similarity_col="alignment_similarity",
):
    """
    Returnează top K for a specific language
    """

    work_df = df.copy()

    if method is not None:
        work_df = work_df[work_df["method"] == method]

    sub = work_df[work_df[language_col] == target_language]

    if sub.empty:
        raise ValueError(f"No data found for language '{target_language}'")

    return (
        sub.sort_values(similarity_col, ascending=True)
           .head(k)
           .reset_index(drop=True)
    )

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
worst_fr_weighted = show_worst_alignments_for_specific_language(
    df_weighted,
    target_language="fr",
    k=5,
    method="hungarian_weighted"
)

worst_fr_weighted[cols]


#unweighted
worst_fr_unweighted = show_worst_alignments_for_specific_language(
    df_unweighted,
    target_language="fr",
    k=5,
    method="hungarian_unweighted"
)

worst_fr_unweighted[cols]

