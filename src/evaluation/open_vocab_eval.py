"""
Prediction methods for evaluating the app's AI on datasets it was not
built for. Each method wraps the shared YOLOE detector the same way the
Annotate page does, so the numbers describe what a user would get:

TextPrompts    each class searched for by its name, or by a description
ExampleBoxes   each class described by a few boxes from a separate
               reference split (k-shot), embeddings averaged per class

evaluate_dataset() calls method.predict(image_path, conf) and reads the
attributes below for the report.
"""

import hashlib
import random

from collections import defaultdict
from pathlib import Path

from src.ai_detection.prompts import label_prompts, to_label_predictions


# Example boxes smaller than this (pixels per side) are not used.
MIN_EXAMPLE_SIDE = 4


class TextPrompts:
    def __init__(self, detector, categories, descriptions=None):
        """
        categories: {category_id: name}. descriptions: {name: text}; a
        class without one is searched for by its name.
        """

        descriptions = descriptions or {}
        labels = [
            {"class_id": cid, "name": name, "prompt": descriptions.get(name)}
            for cid, name in sorted(categories.items())
        ]

        self.detector = detector
        self.table = label_prompts(labels)
        self.prompts = [text for text, _ in self.table]

        uses_descriptions = any(descriptions.get(name) for name in categories.values())
        self.key = "descriptions" if uses_descriptions else "names"
        self.description = (
            "text prompts (descriptions)" if uses_descriptions else "text prompts (class names)"
        )

        self.weights = Path(detector.weights)
        self.known_classes = {name.lower() for name in categories.values()}
        self.nms = "class-agnostic (as in the app), IoU 0.7"
        self.settings = {
            "method": self.description,
            "prompts": {label["name"]: text for text, label in self.table},
        }

    def predict(self, image_path, conf):
        output = self.detector.detect_text(image_path, self.prompts, conf)
        output["predictions"] = to_label_predictions(output["predictions"], self.table)
        return output


def choose_examples(images, ground_truths, category_ids, shots, seed):
    """
    Pick up to `shots` example boxes per class from reference images,
    taking whole images in a seeded random order.

    images: {image_id: image dict}; ground_truths: COCO-style dicts with
    image_id, category_id, bbox [x, y, w, h], iscrowd.

    Returns (examples, counts): examples = [(image_id, [(category_id,
    (x_min, y_min, x_max, y_max)), ...])], counts = {category_id: n}.
    """

    by_image = defaultdict(list)

    for g in ground_truths:
        x, y, w, h = g["bbox"]

        if g.get("iscrowd") or w < MIN_EXAMPLE_SIDE or h < MIN_EXAMPLE_SIDE:
            continue

        if g["category_id"] in category_ids:
            by_image[g["image_id"]].append((g["category_id"], (x, y, x + w, y + h)))

    order = sorted(image_id for image_id in images if by_image.get(image_id))
    random.Random(seed).shuffle(order)

    counts = {cid: 0 for cid in category_ids}
    examples = []

    for image_id in order:
        if all(counts[cid] >= shots for cid in category_ids):
            break

        boxes = []

        for cid, box in by_image[image_id]:
            if counts[cid] < shots:
                counts[cid] += 1
                boxes.append((cid, box))

        if boxes:
            examples.append((image_id, boxes))

    return examples, counts


class ExampleBoxes:
    def __init__(self, detector, categories, reference_images, reference_truths,
                 reference_dir, shots, seed=0):
        """
        categories: {category_id: name}. reference_*: the reference split
        as returned by evaluate.load_ground_truth, and its image folder.
        """

        self.detector = detector
        self.shots = shots
        self.seed = seed

        examples, counts = choose_examples(
            reference_images, reference_truths, set(categories), shots, seed
        )

        # Classes with no usable example cannot be predicted at all.
        self.label_ids = [cid for cid in sorted(categories) if counts.get(cid)]
        self.names = [categories[cid] for cid in self.label_ids]
        self.table = [(categories[cid], {"class_id": cid, "name": categories[cid]}) for cid in self.label_ids]

        # The detector caches embeddings by this key, so it names the
        # file and the exact boxes used.
        self.examples = []

        for image_id, boxes in examples:
            path = Path(reference_dir) / reference_images[image_id]["file_name"]
            key = f"{path}:{hashlib.sha1(repr(boxes).encode()).hexdigest()[:12]}"
            self.examples.append((key, path, boxes))

        self.key = f"examples_{shots}shot_seed{seed}"
        self.description = f"example boxes ({shots}-shot, seed {seed})"
        self.weights = Path(detector.weights)
        self.known_classes = {name.lower() for name in self.names}
        self.nms = "class-agnostic (as in the app), IoU 0.7"
        self.settings = {
            "method": self.description,
            "shots": shots,
            "seed": seed,
            "example_boxes": {categories[cid]: counts.get(cid, 0) for cid in sorted(categories)},
            "example_images": len(self.examples),
        }

    def predict(self, image_path, conf):
        output = self.detector.detect_examples(
            image_path, self.examples, self.label_ids, self.names, conf
        )
        output["predictions"] = to_label_predictions(output["predictions"], self.table)
        return output


class SameImageExemplars:
    """
    SAM 3's example mode as used in the app: the user draws one box of a
    class on the image, and the model finds the other objects like it
    in the same image.

    Simulated per test image: for every class present, one ground-truth
    box (seeded random choice) is given as the exemplar. Those boxes are
    then marked as ignored ("crowd") in the ground truth, so the score
    counts only the objects the user did not draw: finding the exemplar
    again is neither a hit nor a false positive.
    """

    def __init__(self, detector, categories, images, ground_truths, seed=0):
        self.detector = detector
        self.categories = dict(categories)
        self.seed = seed
        self.images = images
        self.image_by_file = {Path(image["file_name"]).name: image_id for image_id, image in images.items()}

        rng = random.Random(seed)
        by_image_class = defaultdict(list)

        for g in sorted(ground_truths, key=lambda g: g.get("id", 0)):
            x, y, w, h = g["bbox"]

            if g.get("iscrowd") or w < MIN_EXAMPLE_SIDE or h < MIN_EXAMPLE_SIDE:
                continue

            by_image_class[(g["image_id"], g["category_id"])].append(g)

        # {image_id: [(category_id, ground truth dict)]}
        self.exemplars = defaultdict(list)

        for (image_id, cid), items in sorted(by_image_class.items()):
            self.exemplars[image_id].append((cid, rng.choice(items)))

        self.key = "sam3_exemplars"
        self.description = f"one exemplar box per class in the same image (seed {seed})"
        self.weights = Path(detector.weights)
        self.known_classes = {name.lower() for name in self.categories.values()}
        self.nms = "class-agnostic (as in the app), IoU 0.7"
        self.settings = {
            "method": self.description,
            "seed": seed,
            "exemplar_boxes": sum(len(items) for items in self.exemplars.values()),
            # Read back by evaluate_generalization.run_record, so a rebuilt
            # summary ignores the same boxes.
            "ignored_exemplars": [
                [g["image_id"], g["category_id"], list(g["bbox"])]
                for items in self.exemplars.values() for _, g in items
            ],
        }

    def ignore_exemplars(self, ground_truths):
        """Copies of the ground truth with this method's exemplars marked as crowd."""

        return mark_ignored(ground_truths, self.settings["ignored_exemplars"])

    def predict(self, image_path, conf):
        image_id = self.image_by_file[Path(image_path).name]
        items = self.exemplars.get(image_id, [])

        if not items:
            image = self.images[image_id]
            return {
                "image_path": str(image_path),
                "image_width": int(image["width"]),
                "image_height": int(image["height"]),
                "device": str(self.detector.device),
                "predictions": [],
                "count": 0,
            }

        label_ids = [cid for cid, _ in items]
        exemplars = []

        for cid, g in items:
            x, y, w, h = g["bbox"]
            exemplars.append((self.categories[cid], [(x, y, x + w, y + h)]))

        output = self.detector.detect_exemplars(image_path, exemplars, conf)
        table = [(self.categories[cid], {"class_id": cid, "name": self.categories[cid]}) for cid in label_ids]
        output["predictions"] = to_label_predictions(output["predictions"], table)
        return output


def mark_ignored(ground_truths, ignored):
    """Copies of the ground truth with the listed [image_id, category_id, bbox] marked as crowd."""

    keys = {(image_id, cid, tuple(bbox)) for image_id, cid, bbox in ignored}

    return [
        {**g, "iscrowd": 1} if (g["image_id"], g["category_id"], tuple(g["bbox"])) in keys else g
        for g in ground_truths
    ]
