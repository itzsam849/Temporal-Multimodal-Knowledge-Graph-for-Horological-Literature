"""Horological entity patterns for spaCy EntityRuler."""

from __future__ import annotations

# Brands commonly discussed in classical horology literature
HOROLOGY_BRANDS: tuple[str, ...] = (
    "Rolex",
    "Omega",
    "Seiko",
    "Patek Philippe",
    "Audemars Piguet",
    "Vacheron Constantin",
    "Jaeger-LeCoultre",
    "Breguet",
    "Longines",
    "Zenith",
    "IWC",
    "Cartier",
    "Tudor",
    "Breitling",
    "Heuer",
    "Tag Heuer",
    "Hamilton",
    "Girard-Perregaux",
    "Blancpain",
    "Glashutte",
    "Kullberg",
    "Frodsham",
    "Harrison",
    "Mudge",
    "Breguet",
    "Lepine",
    "Graham",
    "Tompion",
    "Arnold",
    "Earnshaw",
    "Guillaume",
)

HOROLOGY_MOVEMENTS: tuple[str, ...] = (
    "Caliber 3135",
    "ETA 2824",
    "Valjoux 7750",
    "Lemania 2310",
    "Unitas 6497",
    "El Primero",
    "Cal. 321",
    "Cal. 1861",
    "Cal. 7750",
    "Cal. 2824-2",
    "Cal. 2892",
    "Cal. 7001",
)

HOROLOGY_COMPONENTS: tuple[str, ...] = (
    "escapement",
    "lever escapement",
    "detent escapement",
    "verge escapement",
    "cylinder escapement",
    "duplex escapement",
    "co-axial escapement",
    "balance wheel",
    "balance",
    "hairspring",
    "balance spring",
    "mainspring",
    "barrel",
    "mainspring barrel",
    "gear train",
    "wheel train",
    "pallet fork",
    "pallet",
    "escape wheel",
    "center wheel",
    "third wheel",
    "fourth wheel",
    "cannon pinion",
    "jewel",
    "jewels",
    "dial",
    "hands",
    "crown",
    "stem",
    "ratchet wheel",
    "click",
    "fusee",
    "chain",
    "pillar plate",
    "bridge",
    "cocks",
    "balance cock",
    "train",
    "going train",
    "motion work",
    "keyless work",
    "winding mechanism",
    "regulator",
    "index",
    "stud",
    "roller",
    "impulse pin",
    "fork",
    "banking pin",
    "pivot",
    "arbor",
    "pinion",
    "wheel",
    "mainspring barrel",
    "oyster case",
    "case",
    "bezel",
    "crystal",
    "gong",
    "repeater work",
    "chronograph work",
    "column wheel",
    "heart piece",
    "minute recorder",
    "center seconds wheel",
)

HOROLOGY_COMPLICATIONS: tuple[str, ...] = (
    "chronograph",
    "chronoscope",
    "minute repeater",
    "quarter repeater",
    "repeater",
    "perpetual calendar",
    "annual calendar",
    "moonphase",
    "moon phase",
    "gmt",
    "tourbillon",
    "split seconds",
    "fly-back",
    "alarm",
    "power reserve",
    "equation of time",
    "world time",
    "minute recording",
    "stop watch",
    "stopwatch",
)

HOROLOGY_CONCEPTS: tuple[str, ...] = (
    "energy transfer",
    "isochronism",
    "amplitude",
    "beat rate",
    "frequency",
    "regulation",
    "adjustment",
    "timing",
    "magnetism",
    "shock protection",
    "incabloc",
    "anti-magnetic",
    "chronometry",
    "marine chronometer",
    "deck watch",
    "pocket chronometer",
    "sidereal time",
    "mean solar time",
    "compensation",
    "temperature compensation",
    "middle temperature error",
    "centrifugal error",
    "dial train",
    "motion work",
    "quartz revolution",
    "quartz crisis",
)

HOROLOGY_PERSONS: tuple[str, ...] = (
    "John Harrison",
    "Thomas Mudge",
    "Abraham-Louis Breguet",
    "George Graham",
    "Thomas Tompion",
    "John Arnold",
    "Thomas Earnshaw",
    "Charles Frodsham",
    "Dr. Guillaume",
    "C. E. Guillaume",
    "Nicolas Mathieu Rieussec",
    "Louis Moinet",
    "Edward Howard",
    "Lepine",
)

HOROLOGY_EVENTS: tuple[str, ...] = (
    "quartz revolution",
    "quartz crisis",
    "chronometer trial",
    "longitude prize",
    "observatory trial",
    "kew trials",
    "geneva seal",
)

HOROLOGY_MODELS: tuple[str, ...] = (
    "Submariner",
    "Oyster Perpetual",
    "Speedmaster",
    "Royal Oak",
    "Nautilus",
    "Daytona",
    "Datejust",
    "Seamaster",
    "Constellation",
    "Marine Chronometer",
)


def build_entity_ruler_patterns() -> list[dict]:
    """Build spaCy EntityRuler patterns for horological entities."""
    patterns: list[dict] = []

    def add_terms(label: str, terms: tuple[str, ...]) -> None:
        for term in terms:
            patterns.append({"label": label, "pattern": term})
            if term != term.title():
                patterns.append({"label": label, "pattern": term.title()})

    add_terms("Brand", HOROLOGY_BRANDS)
    add_terms("Movement", HOROLOGY_MOVEMENTS)
    add_terms("Component", HOROLOGY_COMPONENTS)
    add_terms("Complication", HOROLOGY_COMPLICATIONS)
    add_terms("TechnicalConcept", HOROLOGY_CONCEPTS)
    add_terms("Person", HOROLOGY_PERSONS)
    add_terms("HistoricalEvent", HOROLOGY_EVENTS)
    add_terms("Model", HOROLOGY_MODELS)

    # Years (1500-2099)
    patterns.append(
        {
            "label": "Year",
            "pattern": [{"TEXT": {"REGEX": r"^(1[5-9]\d{2}|20\d{2})$"}}],
        }
    )

    # Caliber patterns
    patterns.append(
        {
            "label": "Movement",
            "pattern": [
                {"LOWER": {"IN": ["caliber", "cal.", "cal", "movement"]}},
                {"IS_DIGIT": True, "OP": "?"},
                {"TEXT": {"REGEX": r"^\d{3,4}[A-Za-z0-9-]*$"}},
            ],
        }
    )

    return patterns
