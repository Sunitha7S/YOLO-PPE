# PPE Detection with YOLO and Django

A small web app that watches a webcam feed, detects whether people are
wearing a helmet and a safety vest, and keeps a log of what it sees.

I am interested in computer vision for workplace safety, so I took this
project up to understand how a detection model, a live video stream and a
simple dashboard fit together in one application. The code is based on an
MIT-licensed project by ApyCoder (see `LICENSE`); I am cleaning it up,
fixing the rough edges and documenting what I learn as I go.

![Detection screen](https://github.com/user-attachments/assets/40c94630-8880-4893-b2fb-83c10fe32759)

![Detection log dashboard](https://github.com/user-attachments/assets/1a5511d3-639a-47f4-9d41-79263a22c9da)

## What it does

- Streams webcam video to the browser over a WebSocket (Django Channels).
- Runs a YOLO model (`YOLO PPE/app1/best.pt`) on each frame and draws
  boxes around detections.
- Detects four classes: `No Vest`, `No Helmet`, `Safety Vest`, `Helmet`.
- Lets you pick which classes to watch and adjust the confidence
  threshold (default `0.3`) from the page.
- Tracks the same object across frames with a simple IoU overlap check,
  so one person does not create a new alert every frame.
- Plays a sound alert when a violation class stays in view for more
  than about 3 seconds.
- Saves every detection (class, confidence, track id, box, time) to a
  small SQLite database and shows totals, class distribution and
  detections by time of day on a log dashboard that refreshes itself.

## How it is put together

```
Browser  <-- WebSocket (frames + detections) -->  Django Channels consumer
                                                        |
                                                  OpenCV webcam capture
                                                        |
                                                  YOLO model (best.pt)
                                                        |
                                                  SQLite detection log
                                                        |
Browser  <-- HTTP pages + JSON ------------------  Django views (dashboard)
```

The project code lives in the `YOLO PPE/` folder for now. Moving it to
the repository root is on my list; the folder name has a space in it, so
remember the quotes in shell commands.

## Running it

You need Python 3.12 and a webcam. The model weights are included in the
repository, so there is nothing extra to download.

```bash
cd "YOLO PPE"
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python manage.py migrate
daphne -b 0.0.0.0 -p 8000 ppe.asgi:application
```

Then open <http://127.0.0.1:8000/> and click **Start Streaming**.
The detection log is at <http://127.0.0.1:8000/detections/>.

Settings can be changed with environment variables (see
`.env.example`): `DJANGO_SECRET_KEY`, `DJANGO_DEBUG`,
`DJANGO_ALLOWED_HOSTS` and `TIME_ZONE`.

## About the model

Honest notes, because this matters:

- The weights in `app1/best.pt` came with the original project. The
  training dataset, training settings and evaluation scores were not
  recorded in this repository, so I cannot quote an accuracy or mAP
  number for it. The confidence values in the dashboard screenshot are
  just examples from one run, not a measure of quality.
- I am retraining the model myself on a documented dataset. The
  pipeline for that (dataset checks and splitting, training, and
  per-class evaluation) is in `training/`, and `docs/TRAINING.md`
  describes the dataset and the steps. Scores get added there after a
  real run, not before.
- The alert sound (`app1/alert.mp3`) also came with the original
  project.

## Known limitations

- One webcam, one server process: the camera, model and sound are set
  up when the consumer module loads, so this is a local demo setup, not
  something to deploy as-is.
- Detection logs go to a separate `detections.db` SQLite file instead
  of Django models. It works, but it is not how I would design it now.
- Tracking is a plain IoU match between consecutive frames. It is fine
  for a fixed camera and breaks down when people cross paths.
- The sound alert plays on the machine running the server, not in the
  browser.

## Tests

```bash
cd "YOLO PPE"
python manage.py test
```

The tests cover the dashboard pages and the detection-log summaries,
including the case where no detections have been recorded yet. The
training helpers have their own tests, run from the repository root:

```bash
python -m unittest discover -s tests
```

## License

MIT. The original copyright notice is in `LICENSE` and stays there.
