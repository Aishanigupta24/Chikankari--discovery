# Chikankari Discovery · Web AR Prototype (v1)

Interactive Web AR prototype combining Lucknow Chikankari textile heritage learning with 3D head-pose gesture controls and live upper-chest virtual try-on.

## Quick Run (Local)

No build step or `npm install` is required. From this directory, start any static HTTP server:

```bash
python3 -m http.server 8000
```

Then open **http://localhost:8000** in Chrome, Edge, or Safari (webcam access works on `localhost` and HTTPS).

### Testing on Mobile Over Local Network
Mobile browsers require HTTPS for `getUserMedia` on non-localhost origins. You can expose port `8000` over HTTPS using a tunnel (e.g. `ngrok http 8000` or `cloudflared tunnel --url http://localhost:8000`), or open directly on desktop with a webcam.

## Module Architecture (Lens Studio 5.x Port-Ready)

| File | Responsibility | Lens Studio 5.x Mapping |
| :--- | :--- | :--- |
| `src/quizData.js` | `QUIZ_DATA` & `STITCH_GUIDES` (5 questions + 3 vector stitch studies) | Static data module & SVG/texture assets |
| `src/gestureEngine.js` | `GestureEngine`: 3D matrix Roll/Pitch extraction, One-Euro smoothing, sticky-latch hysteresis, pitch nod + adaptive blink confirmation | Head Binding transform + Face Mesh blendshape controller |
| `src/chestTryOnController.js` | `ChestTryOnController`: Pose shoulder tracking (`11`/`12`), upper-left chest anchor, drag/scale/rotate overrides, edge-aware black-BG matting | Body/Upper-Garment tracking + Screen/World Transform + Material alpha mask |
| `src/snapCaptureService.js` | `SnapCaptureService`: `1080×1920` compositing + optional heritage stamp + PNG download / Web Share | Snap Capture / Share Sheet |
| `src/app.js` | App state machine (`INTRO → QUIZ → FEEDBACK → STITCH → TRYON → REVIEW`), MediaPipe GPU→CPU fallback, TFLite log filtering | Main Lens Controller |

## Notes on Default Motif
- A default Lucknow Chikankari floral embroidery sprig (`assets/default-motif.jpg`) is included on a solid black background so the edge-aware black-background removal pipeline runs automatically out of the box.
- Use **Upload Motif** during Virtual Try-On to swap in your own transparent PNG or black-background JPG/PNG embroidery file.
