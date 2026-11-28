# VisionLab design notes

How the interface looks and why. Read this before changing a page.

## The product in one paragraph

VisionLab is a local tool for building object-detection datasets. A
person creates a project, defines its labels, uploads images, draws or
accepts boxes image by image, and exports the result. The people using it
are students, researchers and domain experts (a fruit grader, a lab
technician) who label hundreds of images in long sittings, mostly on a
laptop. The main job is getting through images quickly and correctly;
seeing progress, managing labels and exporting come second.

## Principles

1. **The image is the work.** Annotate opens on the canvas. Moving
   between images, AI suggestions and review sit beside the image, never
   above it.
2. **Colour means annotation, nothing else.** The interface itself is
   graphite on white. Colour appears only where it carries meaning:
   cyan for saved boxes, magenta for AI suggestions, white for the
   selected box. People label ripeness, stains and tissue by colour, so
   the surroundings stay neutral and the overlays use colours that are
   rare in photos.
3. **One bold element.** The dark, neutral stage behind the image is the
   one strong shape in the product. Everything around it stays quiet.
4. **Lists, not cards.** Related things are grouped by space and thin
   rules. A border appears only around something you act on as a unit
   (the stage, the review list).
5. **Plain words.** Pages and buttons say what they do ("Save 3 boxes",
   "Mark as completed"). Numbers sit in sentences or next to what they
   count, not in stat tiles. No emoji.

## Tokens

| Token | Value | Use |
|---|---|---|
| Paper | `#FFFFFF` | page background |
| Mist | `#F4F4F4` | quiet surfaces: input fills, table headers, progress track |
| Rule | `#E4E4E4` | borders and dividers |
| Graphite | `#222222` | text, primary buttons, focus ring |
| Slate | `#6B6B6B` | secondary text |
| Stage | `#2A2A2A` | behind images on Annotate |
| Saved | `#17B6D1` (on images), `#087C90` (text on white) | saved boxes |
| Suggested | `#E8179E` (on images), `#B3127A` (text on white) | AI suggestions, anything the AI did |

Type: Archivo (SIL Open Font License), one variable font. Titles are
semibold at 85% width, which keeps them compact and gives the product
its voice; body text is regular at normal width, 15 px. Numbers use
tabular figures so columns line up.

Radius: 6 px on controls, 8 px on the stage. No shadows, no gradients.

## Layout

- Navigation runs along the top. The project switcher sits at the right
  of every page header, because every page works on one project.
- Reading pages (Projects, Export, Effort) are capped at about 1,080 px
  wide. Dataset and Annotate use the full width.
- Annotate: the image navigator runs above the stage. The stage takes
  about two thirds of the width and the inspector (AI, review, saved
  boxes, timed session) the rest. Below 900 px the inspector moves under
  the stage.
- Phones get the same pages stacked in one column. The top navigation
  folds into a menu.

## Colour meaning, everywhere

| Meaning | Canvas | Interface |
|---|---|---|
| Saved box | solid cyan outline | cyan count next to "saved" |
| AI suggestion | dashed magenta outline | magenta count next to "to review", AI-assisted bars in charts |
| Selected box | white outline with handles | none |
| Manual work | none | graphite bars in charts |
