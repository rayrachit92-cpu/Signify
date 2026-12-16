# SignBridge AI — ISL dataset integration

Primary dataset: ISL-CSLTR on Mendeley Data:
https://data.mendeley.com/datasets/kcmpdxky7p/1

The listing describes 700 annotated videos, 100 spoken-language sentences, 7 signers and an 8.29 GB ZIP; the listed license is CC BY 4.0. Dataset files are not bundled here because of size. Verify the live record, attribution, privacy/consent, and third-party terms before redistribution or commercial use.

## Prepare data
1. Download and extract the official corpus into `backend/data/raw/`.
2. Inspect the included annotation CSV and video filenames.
3. Create `backend/data/manifest.csv` with columns `video_path,text,signer_id,split`. Paths are relative to `backend/data/raw/` or absolute. `split` must be `train`, `val`, or `test`; keep signers separate across splits.
4. Important: spoken-language sentence text is not the same as a gloss transcript. This baseline can train token sequences from the `text` column, but the result should be described as a transcript-supervised baseline, not validated gloss recognition. Use verified gloss annotations for a proper continuous sign recognition evaluation.

Install new backend dependencies:
`pip install opencv-python mediapipe pandas`

From `backend/` run:
`python -m app.prepare_data --manifest data/manifest.csv --output data/isl_ctc.npz --vocab data/vocab.json`

Then train:
`python -m app.train --data data/isl_ctc.npz --vocab data/vocab.json --epochs 40`

Run API:
`uvicorn app.main:app --reload --port 8000`

Run frontend:
`cd frontend && npm install && npm run dev`

## Release limitations
This is an MVP, not a production-validated ISL interpreter. The current baseline uses only hand landmarks and a BiLSTM-CTC. Real ISL translation may require face/body/gaze cues, language context, a separate translation model, fluent signer review, signer-separated evaluation, privacy controls, and deployment security. Do not claim performance until a held-out signer test has been run.
