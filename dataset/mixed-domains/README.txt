VisionLab dataset export
Project: Mixed domains
Created: 2026-11-30T15:37:42.137950+00:00
Scope:   completed (Completed images)

Images:       21 (0 with no objects)
Boxes:        110 (85 ai, 1 ai_corrected, 24 manual)
Classes:      18
  Fish: 10
  Jellyfish: 0
  Penguin: 42
  Shark: 0
  Starfish: 3
  Stingray: 0
  Excavator: 0
  Dump truck: 0
  Wheel loader: 0
  Coin: 0
  Nail: 6
  Nut: 2
  Screw: 21
  Helmet: 0
  Vest: 0
  Gauge: 15
  Fracture: 11
  clock: 0

Contents
  images/                 original image files (TIFF and 16-bit kept as uploaded),
                          EXIF rotation applied
  annotations.coco.json   COCO detection format; bbox = [x, y, width, height] in pixels;
                          drawn outlines also as "segmentation" polygons
  labels/                 YOLO format; "class cx cy w h", normalised 0-1
  data.yaml, classes.txt  YOLO config; class index = line in classes.txt

Box source (COCO "attributes.source"):
  manual        drawn by a person
  ai            model suggestion accepted unchanged
  ai_corrected  model suggestion moved, resized or relabelled before saving
