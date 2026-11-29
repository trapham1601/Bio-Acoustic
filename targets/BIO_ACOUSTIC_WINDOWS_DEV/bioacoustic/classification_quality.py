"""Conservative label gating for ambiguous YOLO class scores.

This can prevent some false animal calls but CANNOT correct confidently wrong
predictions (e.g. a backpack misclassified as a dog at score .95).
"""

ANIMAL_CLASSES={'dog','cat','bird','horse','sheep','cow','bear','elephant'}


def cautious_label(label, best_score, second_score, *, animal_threshold=.80,
                   animal_margin=.20, general_margin=.10):
    """Return (display_label, reliable). No new model is assumed here."""
    best=float(best_score); second=float(second_score)
    if not (0<=second<=best<=1):
        raise ValueError('Bad classification scores')
    margin=best-second
    if margin<general_margin or (label in ANIMAL_CLASSES and
                                (best<animal_threshold or margin<animal_margin)):
        return 'unidentified object',False
    return label,True
