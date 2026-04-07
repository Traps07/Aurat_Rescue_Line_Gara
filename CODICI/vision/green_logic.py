from config import (
    ROI_W,
    ABOVE_PAD_Y, ABOVE_PAD_X, FRAC_BLACK_ABOVE_THR,
    CONTROL_Y_TRIGGER
)

def classify_green_components(comps, roi_safe_raw):
    """Classifica i blob verdi in:
    - valid: lista componenti con nero sopra (quindi validi)
    - left_valid, right_valid: se c'è almeno un valido a sinistra/destra
    - has_too_high_green: c'è verde attaccato al bordo alto della ROI
    """
    valid = []
    left_valid = False
    right_valid = False
    has_too_high_green = False

    for c in comps:
        x0, y0, x1, y1 = c["bbox"]

        # blob troppo vicino al bordo alto: non posso guardare "sopra"
        if y0 <= ABOVE_PAD_Y:
            has_too_high_green = True
            continue

        cxv = (x0 + x1) // 2
        y_top0 = max(0, y0 - 1)
        y_top1 = max(0, y0 - ABOVE_PAD_Y)
        xL = max(0, cxv - ABOVE_PAD_X)
        xR = min(ROI_W - 1, cxv + ABOVE_PAD_X)

        if y_top0 < y_top1 or xR < xL:
            continue

        patch = roi_safe_raw[y_top1:y_top0 + 1, xL:xR + 1]
        if patch.size == 0:
            continue

        frac = (patch > 127).mean()
        if frac >= FRAC_BLACK_ABOVE_THR:
            valid.append(c)
            cx_cent = c["centroid"][0]
            if cx_cent < ROI_W // 2:
                left_valid = True
            else:
                right_valid = True

    return valid, left_valid, right_valid, has_too_high_green


def decide_first_green(pass_decided, snap_valid_count, snap_side,
                       left_valid, right_valid):
    """Decide UNA sola volta cosa fare sul primo verde valido."""
    if pass_decided:
        return pass_decided, snap_valid_count, snap_side

    if left_valid and right_valid:
        # porta → inversione
        return True, 2, 0
    elif left_valid ^ right_valid:
        # solo un lato → curva 90°
        side = -1 if left_valid else +1
        return True, 1, side
    else:
        # verdi validi ma non chiaro ancora
        return pass_decided, snap_valid_count, snap_side


def describe_turn(snap_valid_count, snap_side):
    """Da (snap_valid_count, snap_side) → (rot_total, rot_sign, overlay_msg)."""
    if snap_valid_count >= 2:
        return 180.0, +1, "INVERSIONE 180°"
    if snap_valid_count == 1 and snap_side != 0:
        if snap_side == -1:
            return 90.0, -1, "CURVA SINISTRA 90°"
        else:
            return 90.0, +1, "CURVA DESTRA 90°"
    return 0.0, 0, ""


def maybe_trigger_turn_from_blob(pass_decided, snap_valid_count, snap_side,
                                 valid):
    """Usa i blob verdi validi per capire se abbiamo "raggiunto" il verde."""
    if not (pass_decided and snap_valid_count > 0):
        return False, 0.0, 0, ""

    control_candidates = []

    for c in valid:
        cx_cent = c["centroid"][0]
        if snap_valid_count == 2:
            # inversione: prendo tutti i verdi validi
            control_candidates.append(c)
        else:
            # curva 90°: prendo solo i verdi dal lato scelto
            if snap_side == -1 and cx_cent < ROI_W // 2:
                control_candidates.append(c)
            elif snap_side == +1 and cx_cent >= ROI_W // 2:
                control_candidates.append(c)

    if not control_candidates:
        return False, 0.0, 0, ""

    current_y = max(c["centroid"][1] for c in control_candidates)
    if current_y >= CONTROL_Y_TRIGGER:
        rot_total, rot_sign, msg = describe_turn(snap_valid_count, snap_side)
        if rot_total > 0:
            return True, rot_total, rot_sign, msg

    return False, 0.0, 0, ""
