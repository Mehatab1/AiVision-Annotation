# Image sources for the *Mixed domains* dataset

48 images from six domains, 8 per domain, taken from the test splits of six
datasets in **Roboflow 100** (Ciaglia et al., *Roboflow 100: A Rich, Multi-Domain
Object Detection Benchmark*, arXiv:2211.13523, 2022), downloaded from the
Hugging Face mirror `LibreYOLO/<dataset>`. All six are released under
**CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/): they may be
shared and adapted with attribution. Only the images were used; every box was
drawn or reviewed in VisionLab. The original Roboflow labels were not imported
(they are used afterwards as a check, `scripts/check_against_source_labels.py`).
The 21 images annotated so far are exported in `dataset/mixed-domains/`.

Images were renamed `<domain>_<nn>.jpg`; the table maps each file to its source.

| Domain | Dataset | Roboflow Universe page |
|---|---|---|
| Underwater | Aquarium (Roboflow 100) | https://universe.roboflow.com/roboflow-100/aquarium-qlnqy |
| Construction machines | Excavators (Roboflow 100) | https://universe.roboflow.com/roboflow-100/excavators-czvg9 |
| Workshop hardware | Coins (Roboflow 100) | https://universe.roboflow.com/roboflow-100/coins-1apki |
| Site safety | Construction Safety (Roboflow 100) | https://universe.roboflow.com/roboflow-100/construction-safety-gsnvb |
| Industrial gauges | Gauge (Roboflow 100) | https://universe.roboflow.com/roboflow-100/gauge-u2lwv |
| Medical X-ray | Bone Fracture (Roboflow 100) | https://universe.roboflow.com/roboflow-100/bone-fracture-7fylg |

## File list

| File | Source dataset | Original file (Hugging Face `LibreYOLO/<dataset>`) |
|---|---|---|
| gauge_01.jpg | gauge-u2lwv | `test/images/112_PNG_jpg.rf.648fe1cd42b798f2c1cf4f1fe6c54b51.jpg` |
| gauge_02.jpg | gauge-u2lwv | `test/images/115_PNG_jpg.rf.b091791dfc2f46acb5e72b2ef639ebe2.jpg` |
| gauge_03.jpg | gauge-u2lwv | `test/images/116_PNG_jpg.rf.edd710223247b81b4b18cded5dd7ea3b.jpg` |
| gauge_04.jpg | gauge-u2lwv | `test/images/119_PNG_jpg.rf.635ac3778e4aa468f2f9448e0a9e52cd.jpg` |
| gauge_05.jpg | gauge-u2lwv | `test/images/123_PNG_jpg.rf.87cc8917d97ad9352f9080870402ad6f.jpg` |
| gauge_06.jpg | gauge-u2lwv | `test/images/129_PNG_jpg.rf.c933af958cb0707936b16fc892bb57ca.jpg` |
| gauge_07.jpg | gauge-u2lwv | `test/images/132_PNG_jpg.rf.dfaa8f39269efc4b0ac30c5ef61f9a63.jpg` |
| gauge_08.jpg | gauge-u2lwv | `test/images/134_PNG_jpg.rf.26cf73e5ae076b97112019bc43cbfdc7.jpg` |
| hardware_01.jpg | coins-1apki | `test/images/20220422131017709_jpg.rf.67baa235638ee6b66925a4317dad94b2.jpg` |
| hardware_02.jpg | coins-1apki | `test/images/20220422131017978_jpg.rf.37daaf69deb71fc53b9d00e00b1a8dfd.jpg` |
| hardware_03.jpg | coins-1apki | `test/images/20220422131018407_jpg.rf.99d3e277a90e123ebf30c25550cf74a6.jpg` |
| hardware_04.jpg | coins-1apki | `test/images/20220422131018933_jpg.rf.55f707d290c8fb65d802fe22eca0e523.jpg` |
| hardware_05.jpg | coins-1apki | `test/images/20220422131019252_jpg.rf.297af2d5c432ff761c05fb3d87386c1f.jpg` |
| hardware_06.jpg | coins-1apki | `test/images/20220422131019620_jpg.rf.fcc4b6de0afd70a61d545dd9639a46df.jpg` |
| hardware_07.jpg | coins-1apki | `test/images/20220422131019716_jpg.rf.2c3f768e40957ee0744faa6a0bf19523.jpg` |
| hardware_08.jpg | coins-1apki | `test/images/20220422131019965_jpg.rf.8ea04f993058de2371069eb2910f7788.jpg` |
| machines_01.jpg | excavators-czvg9 | `test/images/construction--1008-_jpg.rf.bd4b42b95e33aa5b4c5eb4a6c4c4b6ac.jpg` |
| machines_02.jpg | excavators-czvg9 | `test/images/construction--1021-_jpg.rf.17257e512ad33859c27578be67bad52e.jpg` |
| machines_03.jpg | excavators-czvg9 | `test/images/construction--1083-_jpg.rf.2ff8681d0de55e28834cc4629ed2ef1d.jpg` |
| machines_04.jpg | excavators-czvg9 | `test/images/construction--1124-_jpg.rf.6babca8f1cbe249d7822860451e5d40b.jpg` |
| machines_05.jpg | excavators-czvg9 | `test/images/construction--12-_jpg.rf.98f5367904e65d7f5287fd3250ef37f6.jpg` |
| machines_06.jpg | excavators-czvg9 | `test/images/construction--162-_jpg.rf.72eca0a694f997042db457e04aafe4e7.jpg` |
| machines_07.jpg | excavators-czvg9 | `test/images/construction--174-_jpg.rf.f250c430e6160b4e1a0ecb938cce892e.jpg` |
| machines_08.jpg | excavators-czvg9 | `test/images/construction--183-_jpg.rf.900c39176fb0f7a407c6155b270ac185.jpg` |
| safety_01.jpg | construction-safety-gsnvb | `test/images/ppe_0000_jpg.rf.12dba82119baadab649f2fb1fda2afff.jpg` |
| safety_02.jpg | construction-safety-gsnvb | `test/images/ppe_0008_jpg.rf.628c03cd91df99daf62577fddb1d3032.jpg` |
| safety_03.jpg | construction-safety-gsnvb | `test/images/ppe_0013_jpg.rf.8b5f9624055be39335d2ac101a8efe0d.jpg` |
| safety_04.jpg | construction-safety-gsnvb | `test/images/ppe_0038_jpg.rf.54e8b1b9118cfc56b4a4a3606995e749.jpg` |
| safety_05.jpg | construction-safety-gsnvb | `test/images/ppe_0094_jpg.rf.70eebbf9f36a320e714f9a9a40deac83.jpg` |
| safety_06.jpg | construction-safety-gsnvb | `test/images/ppe_0106_jpg.rf.cd7b73b2a639c3a378ae17ced954af00.jpg` |
| safety_07.jpg | construction-safety-gsnvb | `test/images/ppe_0120_jpg.rf.c1387f72418919f8597314f6ac59e47f.jpg` |
| safety_08.jpg | construction-safety-gsnvb | `test/images/ppe_0147_jpg.rf.be1c6f535df719778977dc2b6d4ed6c0.jpg` |
| underwater_01.jpg | aquarium-qlnqy | `test/images/IMG_2301_jpeg_jpg.rf.3896af7d1507e001ebb005c9f74fc4ab.jpg` |
| underwater_02.jpg | aquarium-qlnqy | `test/images/IMG_2319_jpeg_jpg.rf.699258057d3128d0f8200dbf6f3b92bb.jpg` |
| underwater_03.jpg | aquarium-qlnqy | `test/images/IMG_2347_jpeg_jpg.rf.6a8f94e254e2ae26d1a37bfd79cee911.jpg` |
| underwater_04.jpg | aquarium-qlnqy | `test/images/IMG_2354_jpeg_jpg.rf.0db812e028c3a47698df735becc1a1e4.jpg` |
| underwater_05.jpg | aquarium-qlnqy | `test/images/IMG_2371_jpeg_jpg.rf.41b966a3ddb7988b27da6d8653200aa7.jpg` |
| underwater_06.jpg | aquarium-qlnqy | `test/images/IMG_2379_jpeg_jpg.rf.6e531942bd7410dfcae2ac8b9e3671a7.jpg` |
| underwater_07.jpg | aquarium-qlnqy | `test/images/IMG_2380_jpeg_jpg.rf.bdd330e79f6e7246222e9fb09049450d.jpg` |
| underwater_08.jpg | aquarium-qlnqy | `test/images/IMG_2387_jpeg_jpg.rf.fbf282b953985ceaf5db481fd4a55bca.jpg` |
| xray_01.jpg | bone-fracture-7fylg | `test/images/118_jpg.rf.33edb8c0886863954b9301ba80a7d573.jpg` |
| xray_02.jpg | bone-fracture-7fylg | `test/images/124_jpg.rf.18d4b52cb019bc4639c057baf7e222c7.jpg` |
| xray_03.jpg | bone-fracture-7fylg | `test/images/145_jpg.rf.b88f5de669de87f72a392b94be397556.jpg` |
| xray_04.jpg | bone-fracture-7fylg | `test/images/164_jpg.rf.8fe7e5ddd7b47eb6aa45e43b9879101c.jpg` |
| xray_05.jpg | bone-fracture-7fylg | `test/images/165_jpg.rf.cc47a78da69704592ac7b072bc984e23.jpg` |
| xray_06.jpg | bone-fracture-7fylg | `test/images/16_jpg.rf.d3c5e3fe503de2315b17a31678586d0d.jpg` |
| xray_07.jpg | bone-fracture-7fylg | `test/images/173_jpg.rf.8af1e35f76225efc3efa67e1453007bb.jpg` |
| xray_08.jpg | bone-fracture-7fylg | `test/images/186_jpg.rf.b592fa687d6b3760ce1d719b522eb3fc.jpg` |

## Selection

From each test split, images were sampled at an even stride and kept if their
original labels contained at least one object of the domain's classes (for
site safety: helmet or vest; for X-ray: fracture; for the aquarium: no puffins,
which are not a project label), with at most 25 objects. Video frames were
skipped for the construction machines, and workshop images needed at least two
parts. Note: xray_07.jpg contains a red arrow drawn in the source image.
