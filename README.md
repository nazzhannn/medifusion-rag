# MediFusion (T07): video modality

Finds 10-second HyperKvasir endoscopy clips for a KKM gastroenterologist, from a text question, a still image or a video clip.

## Models (fixed in the proposal)

| Role | Model |
|---|---|
| Video and image vectors | BiomedCLIP ViT-B/16 |
| Label text vectors | BAAI/bge-base-en-v1.5 |
| Generator | qwen2.5vl:7b, temperature 0 |
| Judge | llama3.1:8b, temperature 0 |

The answer and judge prompts are in `src/generate.py`.

## How it works

1. Each video is cut into 10 s clips. A tail under 3 s is dropped.
2. Five frames per clip go through BiomedCLIP. Their mean is the clip vector, stored in FAISS.
3. BGE embeds each clip's label. This is the backup named in the proposal.
4. A query is scored against both indexes. Each set of scores is scaled to 0-1, then averaged.
5. The top 8 clips go to the generator, with one frame each. Metrics use the top 10.

The text-only run uses the BGE label score alone and sends no frames.

## Run it

```
pip install -r requirements.txt
python src/video_pipeline.py search "polyp in the caecum"
python eval/run_video.py --retrieval-only
```

The full evaluation, with answers and judge scores, needs a T4 GPU. Use either notebook:

- `video_evaluation_kaggle.ipynb` runs in the background on Kaggle and also makes `markah_video.html`, a page for the owner's faithfulness scores. The page does not contain the judge scores.
- `video_evaluation_colab.ipynb` runs on Colab and asks for the scores in the notebook.

With the Kaggle output in `eval/` and the scores copied from the page into `scores.txt`:

```
python eval/add_scores.py scores.txt
python eval/metrics.py
```

To rebuild from the source videos (about 2.7 GB):

```
python data/download_videos.py
python src/video_pipeline.py build
python queries/make_sheets.py
```

## Results, video, round 1

11 queries on a Colab T4. Each was run twice.

| | Multimodal | Text-only |
|---|---|---|
| Recall@1 | 0.152 | 0.088 |
| Recall@5 | 0.342 | 0.533 |
| Recall@10 | 0.504 | 0.659 |
| MRR@10 | 0.614 | 0.621 |
| Cross-modal Recall@10 (10 queries) | 0.554 | 0.725 |
| Faithfulness, judge (0-2) | 0.273 | 0.273 |
| Faithfulness, human (0-2) | 0.727 | 0.727 |
| Judge-human agreement | 0.636 | 0.727 |
| Median latency | 22.1 s | 1.1 s |

The generator refused 17 of the 22 questions with "The retrieved items do not answer this question." In 11 of those, at least one correct clip was among the 8 items it was given. In the other 6 (V02, V10 and V11, both runs) no correct clip was.

Human scores follow the 0-2 scale of the judge prompt. A refusal scores 0 when any of the 8 items carries a label that could answer the question, and 2 when none does. The owner first scored every refusal 0. After the first results were out, the owner checked the six refusals without a correct clip against this rule and changed three to 2: V02 (both runs) and V10 (text-only). The other three stay 0, because their lists hold a "bleeding after polyp resection" clip (V10) or a general colitis label (V11). Before this change the human scores averaged 0.545 and 0.364, and agreement was 0.727 and 0.909.

The owner is a student, not a clinician, and relied on the HyperKvasir labels.

Every answer and score is in `eval/video_outputs.csv`.

## Demo

Open `demo/demo_colab.ipynb` in Colab with a T4 GPU and choose Run all. The last cell prints a temporary public link.

On a computer with Ollama and `qwen2.5vl:7b`:

```
pip install -r requirements.txt
python demo/app.py
```

Without Ollama the demo still shows the search results, but no answer.

`src/integrated.py` searches every modality whose item list is in `data/index`, scales each modality's top 50 scores to 0-1, and merges them. The top 8 go to the generator. Only video is in the repo so far.

## Data

65 indexed videos and 4 videos kept out of the index for query media, all from HyperKvasir (CC BY 4.0). See `data/sources_video.csv`. Three videos were dropped because HyperKvasir holds the same recording twice: VID-003 (same as VID-039), VID-032 (VID-043) and VID-062 (VID-057).

HyperKvasir labels describe a whole video, so ground truth in `queries/video_owner.csv` was set per clip. A first draft was made from the clip frames. The owner then reviewed the candidate clips on the page made by `queries/make_review_page.py`; those choices are in `queries/video_owner_review.json`. A clip counts as correct when the owner chose it and the HyperKvasir label supports it.

- V07 also keeps two VID-056 clips labelled "lifted polyp", because they show a clean, stained resection site.
- V03 was looked at a second time, since none of the first choices matched the label.
- V06 has 21 correct clips, so its Recall@10 cannot pass 0.48.

The review happened after a first retrieval check on the draft. The owner saw the overall and per-query results of that check, but the review page showed no search results.

Borgli, H. et al. HyperKvasir, a comprehensive multi-class image and video dataset for gastrointestinal endoscopy. Scientific Data 7, 283 (2020). https://doi.org/10.1038/s41597-020-00622-y
