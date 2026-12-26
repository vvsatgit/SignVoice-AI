# SignVoice AI • dataset and model notes

## Current release

The model was trained locally on CPU for 65 epochs in 186.62 seconds. The selected checkpoint was epoch 61, with 99.36% training accuracy and 93.99% validation accuracy. A reload reproduced 94.85% test accuracy, 96.24% macro precision, 95.25% macro recall and 95.08% macro F1. The model classified 552 of 582 held-out sequences correctly. Median warm inference was 22.02 ms and p95 was 28.21 ms across 100 calls, excluding camera, landmark extraction, network and speech.

[Full labels, unsupported targets and per-class results](../backend/reports/evaluation/results.md) · [Model](../backend/data/trained_models/signvoice_lstm.keras) · [Manifest with splits](../backend/reports/evaluation/manifest.json) · [Metrics and matrix](../backend/data/trained_models/evaluation.json) · [Visual report](http://127.0.0.1:5173/model)

The requested concept list resolves to 298 distinct targets. The pronoun I is separate from LETTER I. The classifier has 228 labels, including 94 exact target matches. The other 204 requested concepts have no exact match. For example CELL PHONE and TELEPHONE remain separate from PHONE. No verified fingerspelling classifier is included. Do not infer support for WATER, HELP, NEED, STOP or food signs from the sentence templates.

## Dataset selection and rights

- **Used** — [ushnish, INCLUDE MediaPipe on Kaggle](https://www.kaggle.com/datasets/ushnish/include-mediapipe). The public Kaggle API listed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Preserve attribution, indicate changes, keep use noncommercial and apply share-alike terms when sharing adaptations. Confirm upstream rights separately before redistribution. Downloaded without login. The ZIP is 236,757,718 bytes. Its uncompressed members total 496,151,352 bytes. Read directly from ZIP to avoid a second raw copy. Processed NPZ files total 114,408,821 bytes. Inspected 4,284 temporal NumPy arrays with 75 XYZ points, 15 categories and 262 distinct folder labels. Label folders have numeric prefixes or an Ex. prefix. No signer key was supplied. No raw images or demonstration videos are included.
- **Upstream** — Sridhar et al., INCLUDE, ACM Multimedia 2020. [AI4Bharat code](https://github.com/AI4Bharat/INCLUDE) and [dataset description](https://huggingface.co/datasets/manojkumarcs/INCLUDE_Dataset). The upstream corpus is described as 4,292 word videos across 263 classes and 15 categories. These counts differ from the local derivative. Full download and extraction sizes, signer IDs and independent redistribution rights were not established here. Useful for re-extracting landmarks if access is granted.
- [ISL500](https://huggingface.co/datasets/ISL500/ISL-DATA) describes 500 words, 15 users and approximately 7,500 MP4 recordings with HDF5 and NPY derivatives. Research and academic use only. A public HDF5 sample contained 166 frames of two 21-point hands only. The first user index alone showed at least 1,000 files, inconsistent with a single take per word. The sample was inspected in memory. Total sizes unverified. The optional ml.isl500 research utility indexes and downloads selected files only. No mixing or training on this source.
- [Swaptr's Holistic conversion](https://www.kaggle.com/datasets/swaptr/indian-sign-language-mediapipe-holistic-landmarks) lists MIT on Kaggle. Same upstream source, so mixing could leak recordings. Reported 4,284 takes, 263 classes, category/label/take Parquet files, 553 points per frame, 2,724,855,154 bytes compressed. Extracted size and signer keys unverified. [Daskoushik's conversion](https://www.kaggle.com/datasets/daskoushik/landmarks-include) listed 2,891,143,067 bytes and unknown license. Neither was downloaded.
- [ISLRTC dictionary](https://islrtc.nic.in/isl-dictionary/) is a reference resource. Bulk ML reuse permission, signer metadata, training labels, format and size were not verified. Request explicit permission from the centre before importing any clips. No ASL material was used.

## Quality and evaluation

The import removes folder numbering, normalizes case and punctuation and keeps plural forms distinct. It checks SHA-256 of array contents, requires finite coordinates, at least 12 frames and hand visibility in at least 35% of frames. It excluded 21 low-visibility takes and 265 examples from small or ambiguous classes. Included classes have 12–25 takes each. Full recording paths identify videos because camera filenames repeat across different labels. No exact duplicate arrays were included. There is no near-duplicate or signer identity guarantee.

The stratified seed-42 split assigned 2,834 training, 582 validation and 582 test recordings. Each complete recording belongs to one set. The same people may occur in multiple sets. Results may be optimistic. Test recall below 75% affects 26 labels, including FRIEND, KEY, SISTER and YOU. Per-class test counts are small.

The importer interprets rows 0–32 as pose, 33–53 as left hand and 54–74 as right hand based on geometry. Collapsed hands are missing. Source coordinates appear translated relative to the nose. The shared normalizer centers hands on each wrist, scales by maximum XY radius, and centers pose on shoulders. Missing blocks are zero. Live tracking uses pose wrists to resolve hand identity when possible. Camera and archive detector versions, handedness and depth may differ. The source frame rate is assumed to be 30 for duration metadata. Training resamples the complete trajectory to 30 frames independently of that estimate. At a nominal 12 live samples per second this corresponds to a 2.5 second window. No 60-frame comparison was run.

The 178-channel input contains two hand blocks, seven pose points and nine face points with presence flags. The large model drops the 28 face channels internally. Two temporal convolutions feed a 160-unit LSTM and softmax. Training uses inverse square-root frequency weights, Adam, a plateau schedule, checkpointing, early stopping and no augmentation for this release. The smaller stacked LSTM remains available for fewer than 50 labels. Model activation follows successful training automatically. Version is the training timestamp. Earlier artifacts are backed up on replacement.

At threshold 0.70 the validation set accepted 535 recordings with 521 correct. At 0.90 it accepted 492 with 484 correct. These are known-class recordings only. There is no background class or calibrated unknown detector. Short gestures use three overlapping crops after hand release, with unanimous agreement above threshold. Held-out socket replays of HELLO, MOTHER, HOSPITAL and THANK YOU completed once each. DOCTOR was rejected. This is a development check on five examples, not an independent live benchmark. Avoid relying on the app for emergency or medical communication.

## Windows commands

Run from the workspace root. The current archive, samples and model are already installed. On a fresh machine use setup.ps1 first. Only run the import on an empty dataset. It refuses a repeat import. Stop servers before replacing model files from the command line.

```powershell
Set-Location "$HOME\OneDrive\Documents\Desktop\Signvoice-AI"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
Push-Location backend
$py = ".\.venv\Scripts\python.exe"
& $py -m ml.include --download-only
# Only on an empty collection
& $py -m ml.include --minimum 12
& $py -m ml.inspect_dataset --json
& $py -m ml.preprocess_data --seq-len 30 --test-size 0.15 --val-size 0.15
$env:TF_NUM_INTRAOP_THREADS = "4"
$env:TF_NUM_INTEROP_THREADS = "1"
& $py -m ml.train_model --collection include --epochs 65 --batch-size 64 --patience 11 --no-augment
& $py -m ml.report
& $py -m pytest -q
Pop-Location
```

For normal use run start.ps1 from the root. Alternatively start the two services in separate PowerShell terminals from the same root.

```powershell
Set-Location .\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```powershell
Set-Location .\frontend
npm.cmd ci
npm.cmd test
npm.cmd run build
npm.cmd run dev
```

With both services running, use a third PowerShell terminal from the root.

```powershell
npm.cmd --prefix frontend run smoke
Set-Location backend
.\.venv\Scripts\python.exe -m ml.replay HELLO
```

## New datasets and signs

1. Keep each new raw source separate. Check language, license, consent, signer aliases and original recording identity. Use one real sign per video. Do not split a recording into different data partitions. The local importer expects a CSV headed path,source,license,video_id,label,signer_id. Use paths relative to the CSV. Give a signer the same pseudonym throughout. For unknown identities use unknown. Only process reviewed files.
2. From backend run the following for a staged collection. The importer records sharpness and hand fraction. Compare sharpness within the same camera setup. Review poor examples manually. The importer skips previously logged file hashes and recording IDs. No external videos were tested during this run.
   
   ```powershell
   .\.venv\Scripts\python.exe -m ml.import_videos .\data\raw\clips.csv --output .\data\staged
   .\.venv\Scripts\python.exe -m ml.inspect_dataset --dataset-dir .\data\staged --list
   .\.venv\Scripts\python.exe -m ml.train_model --dataset-dir .\data\staged --output-dir .\data\candidate --epochs 40
   .\.venv\Scripts\python.exe -m ml.evaluate_model --dataset-dir .\data\staged --model-dir .\data\candidate
   ```
3. For webcam additions use Sign Training, select or type the label, record multiple full repetitions, and scrub Preview to review hand shapes. Use at least three people per label and test separately with unfamiliar signers. Under Model & evaluation choose Local recordings for a separate vocabulary. Combined includes all compatible saved samples and should only be used after checking label meanings and rights. Saving new samples alone does not change the trained model.
4. The app stores raw archives in backend/data/datasets/raw, converted samples in samples, import provenance in metadata and assignments in splits. Checkpoints are temporary during training. The active version and backups are in backend/data/trained_models. Logs and evaluated results are under backend/reports/training and backend/reports/evaluation. Archive those reports before replacing them. The frontend uses frontend/src/targets.json for goals and include.json for category hints. Neither controls inference.
