# Run the app locally

This runs the ADMA web app (FastAPI backend and React frontend) on your own computer with the RF-DETR model. It was written and checked on macOS. The same steps work on Linux; use your package manager instead of Homebrew.

## What you need

- Python 3.12 and [Poetry](https://python-poetry.org/docs/#installation)
- [Homebrew](https://brew.sh/), to install Node.js
- The two model files, which are not in git:
  - `checkpoint_best_total.pth`: the RF-DETR model (about 122 MB)
  - `calibration.json`: turns the model's scores into calibrated probabilities
  - `metadata.json` is optional; the app runs without it

A GPU is not needed. On a recent Mac one photo takes well under a second.

## 1. Get the latest code

```bash
git checkout main
git pull
```

## 2. Put the model files in place

The app looks for models in `models/<name>/`. The folder name, `rfdetr_base`, is the model's name in the app.

```bash
mkdir -p models/rfdetr_base
mv /path/to/checkpoint_best_total.pth /path/to/calibration.json models/rfdetr_base/
# optional
mv /path/to/metadata.json models/rfdetr_base/
```

Check that the model file is intact. The output must match the checksum you were given with the file:

```bash
shasum -a 256 models/rfdetr_base/checkpoint_best_total.pth
```

For the seed-42 model used in the final results, it is
`df8eccc6c1408dff4172ebf0b8c7ae1a28e7b0d3eea42167b2f23275ad9120b2`.

## 3. Install the Python dependencies

RF-DETR lives in the optional `vlm` group, so include it:

```bash
poetry install --with dev,vlm
```

The first install downloads PyTorch and takes several minutes.

## 4. Build the frontend

Once, to install Node.js:

```bash
brew install node
```

Then build the page. Repeat this after pulling frontend changes:

```bash
cd web
npm ci
npm run build
cd ..
```

This writes the page to `web/dist/`. The API serves it from there.

## 5. Start the app

```bash
ADMA_API_DEFAULT_MODEL=rfdetr_base poetry run uvicorn adma.api.app:app --port 8000
```

Wait for `Application startup complete`. Loading the model takes 10 to 30 seconds.

Always set `ADMA_API_DEFAULT_MODEL`. Without it the app looks for `baseline_v1`, and if that isn't there it picks the first model folder alphabetically, which may be a different model.

## 6. Use it

- App: <http://localhost:8000>
- API documentation: <http://localhost:8000/docs>
- Health check: <http://localhost:8000/api/health>. It should show `"loaded_model":"rfdetr_base"`.

Upload a photo, then read the boxes, the probabilities and the count per class. The slider hides boxes below a minimum probability; it filters in the browser and doesn't send a new request.

To test the API without the page:

```bash
curl -X POST http://localhost:8000/api/detect -F "image=@path/to/photo.jpg"
```

Stop the app with `Ctrl+C`.

## Optional: frontend development mode

The page reloads as you edit the code. Use two terminals:

```bash
# Terminal 1: API
ADMA_API_DEFAULT_MODEL=rfdetr_base poetry run uvicorn adma.api.app:app --port 8000

# Terminal 2: frontend
cd web
npm run dev
```

Open <http://localhost:5173>. `web/.env.development` already points the page at the API on port 8000.

## If something goes wrong

| Problem | Cause and fix |
| --- | --- |
| <http://localhost:8000> shows a "Not Found" error | The frontend isn't built. Run step 4, then restart the app. |
| Health check shows another model, or `"loaded_model": null` | The files aren't in `models/rfdetr_base/`, or `ADMA_API_DEFAULT_MODEL` wasn't set. To load only RF-DETR, also set `ADMA_API_MODEL_NAMES=rfdetr_base`. |
| `No module named 'rfdetr'` in the log | Install with the `vlm` group (step 3). |
| `pyproject.toml changed significantly since poetry.lock was last generated` | Your copy of `main` is behind. Run `git pull`. |
| `calibrated_probability` is `null` in results | `calibration.json` is missing from `models/rfdetr_base/`. The app falls back to raw confidence. |
| `Address already in use` | Another app is on port 8000. Stop it, or use `--port 8001` and open that port instead. |

## Known limitations

- The model was trained only on military images. Civilian vehicles, such as buses and lorries, are often reported as military trucks or tanks.
- The current calibration is too sharp for classes with few correct examples in val: military truck, military helicopter and warship. For these, the app can show probabilities of 0% or 100%. A refit is planned.
- The model panel shows the model name, but not its scores or license yet.
