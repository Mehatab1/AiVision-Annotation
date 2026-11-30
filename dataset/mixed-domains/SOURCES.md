# Mixed domains: annotated dataset

Exported from VisionLab on 30 November 2026 (project *Mixed domains*,
scope *completed*): **21 images, 110 boxes, 18 labels**, from three of the
project's six domains. See `README.txt` for the counts per label and what
each file contains.

| Folder / file | Contents |
|---|---|
| `images/` | the original images |
| `annotations.coco.json` | COCO detection format; `attributes.source` says whether a box was drawn by hand (`manual`, 24), accepted from the AI (`ai`, 85) or corrected after the AI (`ai_corrected`, 1) |
| `labels/`, `data.yaml`, `classes.txt` | the same boxes in YOLO format |

The boxes were made during the timed study of report section 7.2: 11 images
annotated by hand and 10 with SAM 3 suggestions, plus fracture boxes added
by hand afterwards on `xray_02.jpg` and `xray_04.jpg`. Labels that exist in
the project but do not occur in these images (e.g. Shark, Excavator) have no
boxes.

## Image sources and licence

The images come from the test splits of three **Roboflow 100** datasets
(Ciaglia et al., *Roboflow 100: A Rich, Multi-Domain Object Detection
Benchmark*, arXiv:2211.13523, 2022), downloaded from the Hugging Face mirror
`LibreYOLO/<dataset>`, and are released under **CC BY 4.0**
(https://creativecommons.org/licenses/by/4.0/). They were renamed
`<domain>_<nn>.jpg` and are otherwise unchanged. The boxes are our own; the
original Roboflow labels were not used for annotating (only afterwards, as a
check, see `reports/effort/mixed-domains/quality.md`).

| Domain | Dataset | Roboflow Universe page |
|---|---|---|
| Underwater | Aquarium (Roboflow 100) | https://universe.roboflow.com/roboflow-100/aquarium-qlnqy |
| Industrial gauges | Gauge (Roboflow 100) | https://universe.roboflow.com/roboflow-100/gauge-u2lwv |
| Medical X-ray | Bone Fracture (Roboflow 100) | https://universe.roboflow.com/roboflow-100/bone-fracture-7fylg |

| File | Source dataset | Original file (Hugging Face `LibreYOLO/<dataset>`) |
|---|---|---|
| gauge_01.jpg | gauge-u2lwv | `test/images/112_PNG_jpg.rf.648fe1cd42b798f2c1cf4f1fe6c54b51.jpg` |
| gauge_02.jpg | gauge-u2lwv | `test/images/115_PNG_jpg.rf.b091791dfc2f46acb5e72b2ef639ebe2.jpg` |
| gauge_03.jpg | gauge-u2lwv | `test/images/116_PNG_jpg.rf.edd710223247b81b4b18cded5dd7ea3b.jpg` |
| gauge_04.jpg | gauge-u2lwv | `test/images/119_PNG_jpg.rf.635ac3778e4aa468f2f9448e0a9e52cd.jpg` |
| gauge_05.jpg | gauge-u2lwv | `test/images/123_PNG_jpg.rf.87cc8917d97ad9352f9080870402ad6f.jpg` |
| gauge_06.jpg | gauge-u2lwv | `test/images/129_PNG_jpg.rf.c933af958cb0707936b16fc892bb57ca.jpg` |
| underwater_01.jpg | aquarium-qlnqy | `test/images/IMG_2301_jpeg_jpg.rf.3896af7d1507e001ebb005c9f74fc4ab.jpg` |
| underwater_02.jpg | aquarium-qlnqy | `test/images/IMG_2319_jpeg_jpg.rf.699258057d3128d0f8200dbf6f3b92bb.jpg` |
| underwater_03.jpg | aquarium-qlnqy | `test/images/IMG_2347_jpeg_jpg.rf.6a8f94e254e2ae26d1a37bfd79cee911.jpg` |
| underwater_04.jpg | aquarium-qlnqy | `test/images/IMG_2354_jpeg_jpg.rf.0db812e028c3a47698df735becc1a1e4.jpg` |
| underwater_05.jpg | aquarium-qlnqy | `test/images/IMG_2371_jpeg_jpg.rf.41b966a3ddb7988b27da6d8653200aa7.jpg` |
| underwater_06.jpg | aquarium-qlnqy | `test/images/IMG_2379_jpeg_jpg.rf.6e531942bd7410dfcae2ac8b9e3671a7.jpg` |
| underwater_07.jpg | aquarium-qlnqy | `test/images/IMG_2380_jpeg_jpg.rf.bdd330e79f6e7246222e9fb09049450d.jpg` |
| underwater_08.jpg | aquarium-qlnqy | `test/images/IMG_2387_jpeg_jpg.rf.fbf282b953985ceaf5db481fd4a55bca.jpg` |
| xray_02.jpg | bone-fracture-7fylg | `test/images/124_jpg.rf.18d4b52cb019bc4639c057baf7e222c7.jpg` |
| xray_03.jpg | bone-fracture-7fylg | `test/images/145_jpg.rf.b88f5de669de87f72a392b94be397556.jpg` |
| xray_04.jpg | bone-fracture-7fylg | `test/images/164_jpg.rf.8fe7e5ddd7b47eb6aa45e43b9879101c.jpg` |
| xray_05.jpg | bone-fracture-7fylg | `test/images/165_jpg.rf.cc47a78da69704592ac7b072bc984e23.jpg` |
| xray_06.jpg | bone-fracture-7fylg | `test/images/16_jpg.rf.d3c5e3fe503de2315b17a31678586d0d.jpg` |
| xray_07.jpg | bone-fracture-7fylg | `test/images/173_jpg.rf.8af1e35f76225efc3efa67e1453007bb.jpg` |
| xray_08.jpg | bone-fracture-7fylg | `test/images/186_jpg.rf.b592fa687d6b3760ce1d719b522eb3fc.jpg` |
