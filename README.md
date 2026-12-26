# SignVoice AI

Local Windows prototype for learning isolated Indian Sign Language signs from landmark sequences. The React dashboard connects to FastAPI, SQLite and a TensorFlow CPU model. MediaPipe runs in the browser. No paid API key is needed.

**Local training results** • 228 isolated word signs, 3,998 real INCLUDE landmark recordings. Held-out recording accuracy is 94.85% with macro F1 of 95.08%. Signer overlap is possible. Webcam performance has not been established.

This repository contains source code and aggregate results. The training data, trained weights, private history and practice recordings stay out of Git. Setup retrieves the MediaPipe trackers. To enable sign recognition on a fresh clone, follow the [training instructions](docs/ISL.md) or collect your own examples.

[Source and license notes, download, preprocessing, training and evaluation](docs/ISL.md) · [Full label list and per-class results](backend/reports/evaluation/results.md) · [Evaluation dashboard](http://127.0.0.1:5173/model)

The landmark archive is attributed to ushnish on Kaggle, derived from INCLUDE by Sridhar et al. and listed under CC BY-NC-SA 4.0. Use this release for noncommercial work. No raw video is included.

## Start on Windows

Use 64-bit Python 3.14 and Node.js 24 with npm. The verified environment used Python 3.14.6 and Node 24.13.0. For a new installation, make sure the Python launcher can find Python 3.14. Run in PowerShell from the project root.

```powershell
Set-Location "$HOME\OneDrive\Documents\Desktop\Signvoice-AI"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start.ps1
```

Setup reuses backend\.venv, installs pinned dependencies and builds the frontend. Run setup again after dependency changes. Start runs both services. Open [SignVoice](http://127.0.0.1:5173) in Chrome or Edge and keep the terminal open. Press Ctrl+C to stop. Vite proxies /api and /ws to port 8000. Leave the frontend URL overrides blank. Keep these unauthenticated services on loopback.

For backend diagnostics, stop the launcher and run the following. This also serves the last production build at [port 8000](http://127.0.0.1:8000). Check [health](http://127.0.0.1:8000/api/health) and [API docs](http://127.0.0.1:8000/docs).

```powershell
Set-Location .\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Collect real data

1. Obtain consent. Agree on a label and movement with fluent ISL signers. Check the Trained filter in Sign Library. Requested labels without data are collection goals.
2. In Settings choose a camera, enable the desired hand, pose and face overlays, and review history and auto-speak. History defaults to on. Auto-speak defaults to off. Review saved preferences before testing.
3. In Sign Training select the label and a stable anonymous signer ID. Use a different ID for each person and the same ID across that person's sessions. Start Camera, allow access and check that both hands, face and upper body fit the frame.
4. Start Recording. Perform one complete movement per countdown, including its start and end. The default target is 30 frames at 12 fps. Actual duration varies. Review saved counts and repeat across lighting, backgrounds, distances and signing speeds.
5. Collect at least three valid samples for **every** label and at least two labels. This is only the software minimum. Collect many more balanced repetitions from at least three independent signers per label. Keep additional signers outside the training dataset for final testing.

The browser sends coordinates to FastAPI. Samples under backend/data/datasets/samples use NPZ files with signer and timing metadata. The pipeline validates hand presence, normalizes landmarks and resamples sequences. No raw webcam video or microphone audio is recorded by this workflow. Treat landmarks and the SQLite history in backend/data/signvoice.db as private. This workspace is under OneDrive, so files may sync. To store future data elsewhere set $env:SIGNVOICE_DATA_DIR to a private local directory before starting the server. CLI commands below assume the default directory.

## Train and evaluate

Use **Train model** on the dashboard. Follow epoch loss, validation metrics and final evaluation. The large classifier uses two temporal convolutions followed by an LSTM. Choose INCLUDE, local, or a reviewed combined collection. Check the split method and warnings. A random split can place the same signer in multiple sets and overstate performance. A session split alone cannot establish generalization to unseen people.

Alternatively, from the project root, with the server stopped and real data collected, run the following. Avoid concurrent training jobs. Restart after CLI training.

```powershell
Push-Location .\backend
.\.venv\Scripts\python.exe -m ml.inspect_dataset --list
.\.venv\Scripts\python.exe -m ml.train_model --collection include --epochs 65 --batch-size 64 --patience 11 --no-augment
.\.venv\Scripts\python.exe -m ml.evaluate_model --no-write
Pop-Location
```

Training publishes the model, labels, preprocessing details and metrics under backend/data/trained_models. Previous artifacts are copied into backups before replacement. Keep an independent backup. Re-evaluation on the same collection is no substitute for new held-out signers.

## Automated checks without a camera

Run from the project root in a second PowerShell window. Only the smoke command requires both servers running.

```powershell
Push-Location .\backend
.\.venv\Scripts\python.exe -m pytest -q --ignore=tests/test_training_pipeline.py
.\.venv\Scripts\python.exe -m pytest -q tests/test_training_pipeline.py
Pop-Location
Push-Location .\frontend
npm.cmd test
npm.cmd run build
npm.cmd run smoke
Pop-Location
```

TensorFlow tests train, save, reload and run inference on temporary synthetic sequences. These checks measure software behavior only. The smoke test checks HTTP, recognition and training sockets, including an empty frame with no sign committed.

## Manual camera and speech checks

- Deny camera access once and check the permission message. Re-enable it in site settings. Check individual fingers on both hands, shoulders, elbows and selected face points. Stop Camera and check that the camera indicator turns off. Verify on a narrow screen and with keyboard navigation.
- The included model is ready to test. In Live Translator start the camera and translation. Try HELLO or MOTHER over about two seconds with both hands and shoulders in view. Lower both hands out of view for at least two seconds and review the sequence. Compare known signs against expected labels. Hold one sign, change signs, briefly release before repeating, and lower hands for the sentence pause. Test unfamiliar motions and record false positives. Thresholding cannot guarantee rejection of unseen signs.
- For an independent speech check, type a sentence in the editor, press Speak, then Repeat. Tamil mapping covers only part of the vocabulary.
- Undo an incorrect sign or edit the completed sentence. Check Speak, Stop Speaking, Repeat and Clear. Repeat uses the last speech request. Verify English and, if installed, Tamil. Browser voices may use network services. Clear resets the current translation. Manage saved records separately in Conversation History.
- Compare complete sequences against annotations from independent signers. Report missed, extra and incorrect signs, latency and sentence corrections. The rolling classifier segments consecutive isolated signs. It does not provide unrestricted continuous ISL translation. Rule-based English and Tamil output needs human review. Unknown phrases may remain literal.
