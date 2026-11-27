"""
What the open-vocabulary detector should look for, built from a
project's own labels. Pure functions, so they can be tested without a
model.

Two kinds of prompt:

text      each label's AI description, or its name if it has none
examples  boxes already saved with that label in the project
"""

# Alternatives in an AI description are separated by ';',
# e.g. "red blood cell; erythrocyte".
PROMPT_SEPARATOR = ";"

# Examples used for one run, so a large project stays fast.
MAX_EXAMPLE_IMAGES = 8
MAX_EXAMPLES_PER_LABEL = 16


def _clean(text):
    return " ".join(str(text or "").split())


def label_prompts(labels):
    """
    Text prompts for a list of label dicts (class_id, name, prompt).

    Returns [(prompt_text, label)]. A label without a description is
    searched for by its name; each alternative in a description becomes
    its own prompt for the same label. A phrase used by two labels is
    kept for the first one only, so every prompt maps to one label.
    """

    table = []
    seen = set()

    for label in labels:
        texts = [
            _clean(part)
            for part in str(label.get("prompt") or "").split(PROMPT_SEPARATOR)
        ]
        texts = [text for text in texts if text] or [_clean(label["name"])]

        for text in texts:
            if text.lower() in seen:
                continue

            seen.add(text.lower())
            table.append((text, label))

    return table


def describe_prompts(table):
    """Short text for the UI, e.g. 'RBC (red blood cell), Platelet'."""

    parts = {}

    for text, label in table:
        parts.setdefault(label["name"], [])

        if text.lower() != label["name"].lower():
            parts[label["name"]].append(text)

    return ", ".join(
        f"{name} ({' / '.join(texts)})" if texts else name
        for name, texts in parts.items()
    )


def to_label_predictions(predictions, table):
    """
    Predictions carry the index of the prompt that matched. Replace it
    with the label: class_id and class_name become the project label's,
    and the matched prompt is kept for reference.
    """

    mapped = []

    for prediction in predictions:
        text, label = table[prediction["prompt_index"]]
        mapped.append({
            **prediction,
            "class_id": label["class_id"],
            "class_name": label["name"],
            "prompt": text,
        })

    return mapped


def select_examples(annotations, current_image_id=None,
                    max_images=MAX_EXAMPLE_IMAGES,
                    max_per_label=MAX_EXAMPLES_PER_LABEL):
    """
    Choose saved boxes to use as visual examples.

    annotations: saved boxes of the project, each with image_id,
    class_id and the box. Boxes on the current image come first (draw
    one object, find the others), then images that add the most
    examples of labels that still have few.

    Returns (examples, counts):
        examples  [(image_id, [(class_id, (x_min, y_min, x_max, y_max)), ...])]
        counts    {class_id: number of example boxes used}
    """

    by_image = {}

    for row in annotations:
        box = (
            float(row["x_min"]), float(row["y_min"]),
            float(row["x_max"]), float(row["y_max"]),
        )
        by_image.setdefault(row["image_id"], []).append((row["class_id"], box))

    counts = {}
    examples = []

    def take(image_id):
        boxes = []

        for class_id, box in by_image[image_id]:
            if counts.get(class_id, 0) < max_per_label:
                counts[class_id] = counts.get(class_id, 0) + 1
                boxes.append((class_id, box))

        if boxes:
            examples.append((image_id, boxes))

    if current_image_id in by_image:
        take(current_image_id)

    remaining = [image_id for image_id in by_image if image_id != current_image_id]

    while remaining and len(examples) < max_images:
        def gain(image_id):
            # Boxes this image would add, rarest labels first.
            return sum(
                1.0 / (1 + counts.get(class_id, 0))
                for class_id, _ in by_image[image_id]
                if counts.get(class_id, 0) < max_per_label
            )

        best = max(remaining, key=gain)

        if gain(best) == 0:
            break

        remaining.remove(best)
        take(best)

    return examples, counts
