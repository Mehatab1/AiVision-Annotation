# Submission guide: the steps that need a person

Everything that can be automated is in the repository and its reports.
Four steps are left, and they need you at the keyboard: the timed study
measures *your* annotation time, the dataset must be annotated *with the
tool*, and the video shows *you* using it. Plan about three to four hours.

| # | Step | Time | Produces |
|---|---|---|---|
| 1 | Check the one-command start | 20 min (mostly the build) | confidence that `docker compose up` works on a clean machine |
| 2 | Timed study **and** final dataset, in one project | 2–3 h | `reports/effort/<project>/`, the dataset export |
| 3 | Demo video | 30–45 min | video for Moodle |
| 4 | Publish the dataset, finish the report | 20 min | dataset link, final `docs/report.md` |

## 1. One-command start

On your laptop (Docker Desktop running):

```bash
git clone https://github.com/mehatab1/ai-image-annotation.git
cd ai-image-annotation
docker compose up --build
```

Check, in this order:

1. The build finishes (first time 5–10 min: PyTorch CPU, then the three model files with checksums).
2. <http://localhost:8501> opens on the Projects page.
3. Create a throwaway project with one label, upload one photo, click **Suggest boxes** with *Your labels*. Suggestions appear (the first call takes a few seconds while the model loads).
4. Export the project and open the zip.
5. `docker compose down`, then delete the throwaway project's folders in `data/` and `database/` if you want a clean start.

If anything fails, copy the last 30 lines of the terminal output and fix
that before recording the video. Then change item 10 of
`docs/requirements_checklist.md` to *Done* with the date and your OS.

## 2. Timed study and final dataset: one project, one sitting

Doing both in the same project saves time, and the exported dataset then
directly backs up the effort numbers.

### Choose the images

- **A domain that is not COCO**, so the result supports the general-purpose
  argument. Good choices where the AI helps clearly: products (pills,
  packaged goods, screws), documents (signatures, stamps, tables), animals
  outside COCO, or your own photos (fruit at a market, plants, tools).
- **2–4 labels**, several objects per image (3–15), objects not tiny.
  Avoid blood-cell-like images (dense, tiny); the evaluation shows the AI helps little there.
- **30–50 images.** You need at least 20 for the study (10 per mode), and the
  rest makes the exported dataset worth something.
- Use your own photos, or a public dataset whose licence allows
  redistribution (CC BY or similar; then cite it in the report and in the
  export's README). Do not use images from the evaluation test sets: that
  would mix the evaluation with the demonstration.

### Set up

1. Projects → **New project**, name it after the domain, type the labels.
   Add an AI description for any label whose name is an abbreviation or
   not plain English.
2. Dataset → upload all images.
3. Do two practice images *without* a timed session to get used to the
   tool. Leave them out of the study (they still go into the dataset).

### Record the sessions

Alternate the modes image by image, so that getting faster over time
helps both modes equally:

| Image | Mode |
|---|---|
| 1 | Manual |
| 2 | AI-assisted |
| 3 | Manual |
| 4 | AI-assisted |
| … | … until at least 10 each |

For each image:

1. Annotate → open a *Pending* image.
2. *Timed session* → choose **Manual** or **AI-assisted** → **Start timed session**.
3. Manual: draw every box. AI-assisted: click **Suggest boxes** (start with
   *Your labels*; once you have saved a few boxes per label, try
   *Your example boxes*), then accept, fix or reject each suggestion and
   draw what is missing.
4. Aim for the same quality in both modes: every object boxed, boxes tight.
5. **Mark as completed** stops the clock.

Rules that keep the numbers honest:

- Do not pause in the middle of a session. If you are interrupted, use
  **Cancel session** and redo that image later.
- Do not skip images the AI handles badly. Those are part of the result,
  and the bad ones are your failure cases for the report.
- Write down anything that slowed you down (wrong labels, loose boxes,
  many false boxes at the default confidence). It goes into the report's
  failure-case paragraph.

### Report and finish the dataset

1. Effort page → **Write report**. This writes `reports/effort/<project>/`.
   Or from the command line: `python scripts/effort_report.py --project "<name>"`.
2. Annotate the remaining images (timed or not) and mark them completed.
3. Optional: rerun the simulation with your own manual time per box from
   the effort report: `python scripts/simulate_effort.py --draw <seconds>`.
4. Export → *Completed images* → **Create export** → download the zip
   (it is also saved in `data/exports/`).
5. Check the zip: `python scripts/evaluate.py --export data/exports/<file>.zip`
   should run without errors (it evaluates the COCO model against your
   labels; a low score is expected for non-COCO classes).

## 3. Demo video (3–5 minutes)

Record in the same project, with a few images still *Pending*. Screen
recording with voice (OBS, or the macOS/Windows built-in recorder).
Shot list:

| Time | Show | Say |
|---|---|---|
| 0:00 | Projects page, the list of projects | "General-purpose: each project has its own images and labels, nothing is built in." |
| 0:20 | Create a new project with 2–3 labels, one with an AI description | why the description helps |
| 0:50 | Dataset → upload a few images (one TIFF or greyscale if you have one) | any image type |
| 1:15 | Annotate → **Suggest boxes** with *Your labels* | the AI looks for your labels by name |
| 1:45 | Accept one, move/resize one, change one's label, reject one, draw a missed one | correction, and the cyan / dashed-magenta colours |
| 2:30 | Save, then on the next image use *Your example boxes* | the AI finds objects that look like the boxes you saved |
| 3:10 | **Mark as completed** | status tracking |
| 3:20 | Export → download → open the zip: images, `annotations.coco.json`, `labels/`, `data.yaml` | standard formats; `source` field shows manual / ai / ai_corrected |
| 3:50 | Effort page with your study results | effort saved |
| 4:20 | (optional) `docker compose up` in a terminal | one-command start |

Tips: zoom the browser to 110–125 % so the text is readable; close other
tabs; do one dry run first.

## 4. Publish the dataset and finish the report

- **Dataset link.** Upload the export zip as a GitHub release asset
  (Releases → *Draft a new release* → attach the zip) or to Google Drive /
  Hugging Face with link sharing on. Check that the link opens in a
  private browser window.
- **Report** (`docs/report.md`, then the Moodle version):
  - Section 7: paste the headline of `reports/effort/<project>/report.md`
    (seconds per box per mode, the 95 % interval, the share of boxes that
    came from the AI unchanged / corrected), and the failure cases you noted.
  - Mention the dataset (domain, images, boxes, labels, licence) and its link.
  - Add the demo video link.
- **Checklist** (`docs/requirements_checklist.md`): set items 6, 7, 10,
  11 and 12 to *Done*.
- Merge the final branch into `main`, because the README's `git clone`
  gets `main`.
