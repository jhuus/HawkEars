"""Operating points for Canadian models. Keys are embedded model codes."""

from hawkears.core.model_modes import parse_model_mode


def uses_hawkears(cfg):
    # In combined modes the rules operate on the calibrated ensemble scores.
    return "hawkears" in parse_model_mode(cfg.hawkears.model_mode)


CONFIRMATION_FRAMES = 24
CONFIRMATION_SCORE = 0.85
BOOST_RADIUS_SECONDS = 15
BOOST_ABOVE = 0.35
# In the two-family HE+BN blend, overlapping BirdNET segments spread
# moderate scores into adjacent windows that would otherwise get boosted.
HE_BN_BOOST_ABOVE = 0.40
BOOST_EXPONENT = 0.4
# The local boost recovers VATH intervals without adding unmarked
# minutes in the replay. Leave the remaining exceptions in place.
BACKGROUND_CLASSES = frozenset({"Insects", "Noise", "Other", "Speech"})
BOOST_EXEMPT = frozenset({"ANHU", "BRSP", "BWHA", "HASP", "RTHU", "SPGR", "WEFL"})

# Keep the small low-threshold corrections except GBHE, which cost an
# annotated minute at 0.50 for only two unmarked minutes removed.
PENALTY_BASE = {
    "AMDI": 1.0,
    "BLTU": 1.0,
    "DCCO": 1.0,
    "DUNL": 1.0,
    "LESA": 1.0,
    "RNPH": 1.0,
    "RTHU": 1.0,
    "RUHU": 1.0,
    "TBLO": 1.0,
    "WEWA": 1.5,
}

# Strong evidence species -> weaker predictions repeatedly synchronized with it.
# These are directional. Co-presence alone is insufficient to apply the rule.
CONFUSIONS = {
    "ARTE": ("COTE",),
    "BAIS": ("CCLO", "LARB", "MAGO", "SAVS", "SPPI"),
    "BHVI": ("CAVI",),
    "BRSP": ("WEME",),
    "BTYW": ("HEWA",),
    "CONW": ("NOWA",),
    "GADW": ("MALL",),
    "HESP": ("DICK",),
    "KIWA": ("NAWA",),
    "LOSH": ("NSHR",),
    "MOWA": ("MGWA",),
    "NESP": ("SAVS",),
    "PUFI": ("CAFI",),
    "RUDU": ("PBGR", "YHBL"),
    "SATH": ("BRSP",),
    "SNGO": ("CANG",),
    "SPPI": ("BAIS",),
    "VESP": ("WEME",),
    "WHWO": ("HAWO",),
}

# Fixed operating point from the four-model evaluation. Changing the user's
# reporting threshold should not change which frames count as evidence.
WEAK_ACTIVE = 0.70
STRONG = 0.90


WEAK_DISCOUNT = 0.75
MIN_DOMINANT_FRACTION = 0.75
DOMINANCE_MARGIN = 0.05
ANHU_CEILING = 0.85

# Historical candidate pairs for evaluation only. Location can filter a
# reported species, but cannot supply acoustic evidence for a substitute.
LOCATION_PAIRS = {
    "ATPU": ("TUPU",),
    "BAGO": ("COGO",),
    "BCCH": ("BOCH",),
    "BHVI": ("CAVI",),
    "BITH": ("GCTH", "SWTH"),
    "BOOW": ("WISN",),
    "CAGU": ("RBGU",),
    "CAJA": ("BLJA",),
    "CAVI": ("BHVI",),
    "CBCH": ("BCCH",),
    "COGO": ("BAGO",),
    "EATO": ("SPTO",),
    "GCTH": ("BITH",),
    "HUGO": ("MAGO",),
    "INBU": ("LAZB",),
    "LAZB": ("INBU",),
    "LOSH": ("NSHR",),
    "MAGO": ("HUGO",),
    "MOBL": ("NOCA",),
    "MOCH": ("BCCH",),
    "NOCA": ("MOBL",),
    "NOPO": ("CORA",),
    "NSHR": ("LOSH",),
    "PAWR": ("WIWR",),
    "PHVI": ("REVI",),
    "PIGU": ("CEDW",),
    "PIWA": ("DEJU", "OCWA"),
    "RBGU": ("CAGU",),
    "RBSA": ("RNSA", "YBSA"),
    "RNSA": ("RBSA", "YBSA"),
    "SCTA": ("WETA",),
    "SPTO": ("EATO",),
    "TUPU": ("ATPU",),
    "VASW": ("AMRE",),
    "WETA": ("SCTA",),
    "WEWA": ("CHSP",),
    "WIWR": ("PAWR",),
    "YBSA": ("RBSA", "RNSA"),
    "YTWA": ("SWSP",),
}

# Independent runs of this duration survive the indicated directional discount.
PROTECTED_RUN_SECONDS = {("BAIS", "SPPI"): 1.0}

# ACOUSTIC_PAIRS maps the ID being checked to the competing sound.
# This direction is the reverse of CONFUSIONS. Each target has its own
# timing test in soundalike.py.
ACOUSTIC_PAIRS = {
    "BWHA": "WTSP",
    "VATH": "WTSP",
    "SWTH": "FROG-PEEP",
    "VIRA": "RWBL",
    "AMBI": "FROG-PEEP",
    "FLOW": "MODO",
}
ACOUSTIC_FLOOR = 0.50
WTSP_RADIUS_SECONDS = 1.25
WTSP_MIN_OVERLAP = 0.50
WTSP_INDEPENDENT_SECONDS = 6
PEEPER_RADIUS_SECONDS = 15
PEEPER_MIN_SECONDS = 5

# Exceptions for sustained hawk calls and repeated thrush calls.
BWHA_SUPPORT = 0.45
BWHA_MIN_SECONDS = 2
BWHA_CLEAR_SECONDS = 1
SWTH_MIN_SECONDS = 0.5
SWTH_REPEAT_SECONDS = (2, 30)  # inclusive, measured between call starts

# Mourning Dove coos can resemble Flammulated Owl calls.
# Preserve the original raw operating points under the three-second HE
# calibration. The weak local dove cue is only used after three strong,
# well-separated dove detections with little owl evidence.
FLOW_SUPPORT = 0.0754
FLOW_PROTECT = 0.9927
FLOW_MODO_MIN = 0.6669
FLOW_MAX_AT_MODO = 0.1089
FLOW_MODO_COUNT = 3
FLOW_MODO_SPACING_SECONDS = 5
FLOW_MODO_RADIUS_SECONDS = 1
FLOW_MODO_LOCAL = 0.0074

# A short, moderate call needs independent evidence of its competitor.
MARSH_SHORT_SECONDS = 1.5
VIRA_RWBL_MIN = 0.75
AMBI_PEEPER_MIN = 0.70
AMBI_PEEPER_RADIUS_SECONDS = 3
AMBI_DISCOUNT = 0.70

# Applied to the auxiliary model only, at merge time. Cache unfiltered scores.
LOW_BAND_MINIMUM = {"RUGR": 0.80, "SPGR": 0.85}

# These cutoffs are mean log odds ratios from checklists. At -1.5 the
# geometric mean of the odds ratios is about 0.22. The multiplier applied
# to acoustic scores is WEAK_DISCOUNT, independent of the odds ratio.
COMMUNITY_CEILING = 0.85
COMMUNITY_LIMIT = -1.5
COMPANION_BLOCKS = 2
# Without a month to protect seasonal visitors, require stronger disagreement.
UNDATED_LIMIT = -2.0
SINGLE_COMPANION_LIMIT = -2.5

# Compare alternatives jointly. Towhees and wrens added no further
# corrections after the minute-level community check in the replay.
SOUNDALIKE_GROUPS = (
    ("YBSA", "RNSA", "RBSA"),
    ("BCCH", "CBCH", "MOCH"),
    ("CAFI", "PUFI"),
    ("CAVI", "BHVI"),
    ("SCTA", "WETA"),
    ("MOWA", "MGWA"),
)
DUPLICATE_OVERLAP = 0.75
DUPLICATE_MAX_GAP = 0.15
