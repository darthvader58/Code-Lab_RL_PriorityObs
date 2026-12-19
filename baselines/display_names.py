"""Names figures show for each policy. Result files and validation keep the P1-P8 ids."""

DISPLAY_NAME = {"P1 random": "random gating", "P2 geometry LR": "geometry-only regression",
                "P3 latitude band": "latitude-band climatology",
                "P4 single threshold": "single-feature threshold",
                "P5 logistic regression": "logistic regression",
                "P6 gradient boosting": "gradient boosting", "P7 MLP": "MLP", "P8 oracle": "oracle"}


def display(name):
    return DISPLAY_NAME.get(name, name)


MISSION_NAME = {"earthcare": "EarthCARE", "trmm": "TRMM", "fy3g": "FY-3G"}


def mission_title(name):
    return MISSION_NAME.get(name, name)
