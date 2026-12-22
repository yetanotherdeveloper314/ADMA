# ADMA Web Frontend

React + TypeScript frontend for the ADMA FastAPI detection service.

## Requirements

- Node.js 26 LTS (or a compatible current LTS release)
- npm
- ADMA FastAPI backend running on `http://localhost:8000` for local development
- At least one trained checkpoint discoverable by the backend under `models/<model-name>/best.pt`

## Development

From the repository root:

```bash
cd web
npm ci
npm run dev
```

The development environment is configured in `.env.development`:

```dotenv
VITE_API_URL=http://localhost:8000
```

Open <http://localhost:5173/>.

Start the backend separately from the repository root:

```bash
poetry run uvicorn adma.api.app:app --host 127.0.0.1 --port 8000
```

The backend's CORS configuration must allow `http://localhost:5173`.

## Lint and production build

```bash
cd web
npm run lint
npm run build
```

Vite writes the production frontend to `web/dist/`.

In production, `.env.production` leaves `VITE_API_URL` empty. The frontend then sends API requests to the same origin from which it was loaded.

After building, restart the FastAPI process. The backend serves `web/dist/` at `/` when that directory exists:

```bash
poetry run uvicorn adma.api.app:app --host 0.0.0.0 --port 8000
```

The interface and API are then available from the same address. Swagger remains available at `/docs`.

## API contract

- `GET /api/models` supplies available model names and model-level validation/test metrics, training-data metadata and license where recorded.
- `POST /api/detect` accepts multipart fields `image` and `model_name`.
- Bounding boxes use image pixel coordinates in `[x1, y1, x2, y2]` order.
- The interface displays calibrated probability when present; otherwise it labels and treats the raw detector confidence as a score, not as a calibrated probability.
- Expected counts and 90% ranges are displayed only when the API supplies them.

## Responsible use

Research and education only. Model outputs can be wrong, incomplete or misleading and must not be the only basis for any decision about people or targets.
