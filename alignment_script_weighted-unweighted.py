#!/usr/bin/env python
# coding: utf-8

# In[1]:


import re
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.pairwise import cosine_similarity

class SentenceEncoder:
    def encode(self, sentences):
        raise NotImplementedError

class TransformerSentenceEncoder(SentenceEncoder):
    def __init__(self, model_name, device=None, batch_size=32):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, sentences):
        embs = []

        for i in range(0, len(sentences), self.batch_size):
            batch = sentences[i:i+self.batch_size]

            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt"
            ).to(self.device)

            outputs = self.model(**inputs)
            emb = outputs.last_hidden_state.mean(dim=1)
            embs.append(emb.cpu().numpy())

        return np.vstack(embs)

class HungarianReferenceAligner:
    def __init__(
        self,
        encoder,
        reference_language="en",
        sim_thresh=0.65,
        alpha_sem=1.0,
        alpha_screen=0.15,
        weighted=True
    ):
        self.encoder = encoder
        self.reference_language = reference_language
        self.sim_thresh = sim_thresh
        self.alpha_sem = alpha_sem
        self.alpha_screen = alpha_screen
        self.weighted = weighted

    def _build_weighted_cost(self, sim, en_screen_ids, tgt_screen_ids):
        base_cost = 1.0 - sim
        sem_penalty = np.maximum(0.0, self.sim_thresh - sim)

        en_s = en_screen_ids.reshape(-1, 1)
        tgt_s = tgt_screen_ids.reshape(1, -1)
        screen_penalty = np.abs(en_s - tgt_s).astype(float)

        weighted_cost = (
            base_cost
            + self.alpha_sem * sem_penalty
            + self.alpha_screen * screen_penalty
        )

        return weighted_cost, base_cost

    def _align_en_to_lang(self, en_df, tgt_df):
        en_emb = self.encoder.encode(en_df["sentence_text"].tolist())
        tgt_emb = self.encoder.encode(tgt_df["sentence_text"].tolist())
    
        sim = cosine_similarity(en_emb, tgt_emb)
    
        if self.weighted:
            cost, base_cost = self._build_weighted_cost(
                sim,
                en_df["screen_id"].to_numpy(),
                tgt_df["screen_id"].to_numpy()
            )
            method = "hungarian_weighted"
        else:
            cost = 1.0 - sim
            base_cost = cost
            method = "hungarian_unweighted"
    
        row_ind, col_ind = linear_sum_assignment(cost)
    
        rows = []
        for i, j in zip(row_ind, col_ind):
            rows.append({
                "en_sentence_id": en_df.iloc[i].sentence_id,
                "target_sentence_id": tgt_df.iloc[j].sentence_id,
                "en_screen_id": int(en_df.iloc[i].screen_id),
                "target_screen_id": int(tgt_df.iloc[j].screen_id),
                "alignment_similarity": float(sim[i, j]),
                "alignment_cost": float(cost[i, j]),
                "base_cost": float(base_cost[i, j]),
                "method": method
            })
    
        return rows


    def run(self, sentences_df, model_name):
        all_rows = []

        for stimulus_id in sentences_df.stimulus_id.unique():
            en_df = sentences_df[
                (sentences_df.stimulus_id == stimulus_id) &
                (sentences_df.language == self.reference_language)
            ]

            if len(en_df) == 0:
                continue

            langs = sentences_df[
                sentences_df.stimulus_id == stimulus_id
            ].language.unique()

            for lang in langs:
                if lang == self.reference_language:
                    continue

                tgt_df = sentences_df[
                    (sentences_df.stimulus_id == stimulus_id) &
                    (sentences_df.language == lang)
                ]

                if len(tgt_df) == 0:
                    continue

                rows = self._align_en_to_lang(en_df, tgt_df)

                for r in rows:
                    r.update({
                        "stimulus_id": stimulus_id,
                        "target_language": lang,
                        "model_name": model_name,
                        "sim_thresh": self.sim_thresh,
                        "alpha_sem": self.alpha_sem,
                        "alpha_screen": self.alpha_screen
                    })

                all_rows.extend(rows)

        return pd.DataFrame(all_rows)

