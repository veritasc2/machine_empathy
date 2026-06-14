"""Emotion-to-brain-region mapping definitions.

Maps each target emotion to a set of Destrieux atlas regions with weights.
Based on meta-analytic findings from:
- Kober et al., 2008 (emotion meta-analysis)
- Lindquist et al., 2012 (constructionist account)
- Saarimaki et al., 2016 (emotion classification from fMRI)

Each emotion has:
- primary_regions: regions most consistently activated (weight=1.0)
- secondary_regions: regions frequently but less consistently activated (weight=0.5)

Region names correspond to Destrieux atlas labels in nilearn.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RegionWeight:
    """A brain region with its contribution weight to an emotion."""

    region: str      # Destrieux atlas label
    weight: float    # contribution weight (1.0 = primary, 0.5 = secondary)
    hemisphere: str | None = None  # 'L', 'R', or None for bilateral


@dataclass
class EmotionDefinition:
    """Complete definition of an emotion's neural signature."""

    name: str
    display_name: str
    description: str
    regions: list[RegionWeight]
    valence: str  # 'negative' or 'positive'
    arousal: str  # 'high' or 'low'

    @property
    def region_names(self) -> list[str]:
        """Unique region names used by this emotion."""
        return list({r.region for r in self.regions})

    @property
    def total_weight(self) -> float:
        """Sum of all region weights (for normalization)."""
        return sum(r.weight for r in self.regions)


# ---------------------------------------------------------------------------
# Emotion definitions
# ---------------------------------------------------------------------------

FEAR = EmotionDefinition(
    name="fear",
    display_name="Fear",
    description="Threat detection, anxiety, and fear processing",
    valence="negative",
    arousal="high",
    regions=[
        # Primary: anterior insula (interoceptive awareness, threat detection)
        RegionWeight("G_insular_short", weight=1.0),
        RegionWeight("S_circular_insula_ant", weight=1.0),
        # Primary: anterior cingulate (threat monitoring, autonomic response)
        RegionWeight("G_and_S_cingul-Ant", weight=1.0),
        # Secondary: middle frontal (attentional control under threat)
        RegionWeight("G_front_middle", weight=0.5),
        # Secondary: parahippocampal (contextual fear memory)
        RegionWeight("G_oc-temp_med-Parahip", weight=0.5),
    ],
)

ANGER = EmotionDefinition(
    name="anger",
    display_name="Anger",
    description="Frustration, violated expectations, approach-related aggression",
    valence="negative",
    arousal="high",
    regions=[
        # Primary: orbitofrontal cortex (violated expectations, social norms)
        RegionWeight("G_orbital", weight=1.0),
        RegionWeight("S_orbital-H_Shaped", weight=1.0),
        RegionWeight("G_front_inf-Orbital", weight=1.0),
        # Primary: anterior cingulate (conflict, frustration monitoring)
        RegionWeight("G_and_S_cingul-Ant", weight=1.0),
        # Secondary: anterior insula (visceral arousal)
        RegionWeight("G_insular_short", weight=0.5),
    ],
)

DISGUST = EmotionDefinition(
    name="disgust",
    display_name="Disgust",
    description="Visceral aversion, moral disgust, contamination avoidance",
    valence="negative",
    arousal="high",
    regions=[
        # Primary: insula (all subregions — core disgust processing)
        RegionWeight("G_Ins_lg_and_S_cent_ins", weight=1.0),
        RegionWeight("G_insular_short", weight=1.0),
        RegionWeight("S_circular_insula_ant", weight=1.0),
        RegionWeight("S_circular_insula_inf", weight=1.0),
        # Secondary: orbitofrontal (evaluation of aversive stimuli)
        RegionWeight("G_orbital", weight=0.5),
        # Secondary: inferior frontal operculum
        RegionWeight("G_front_inf-Opercular", weight=0.5),
    ],
)

SADNESS = EmotionDefinition(
    name="sadness",
    display_name="Sadness",
    description="Loss, grief, rumination, self-referential negative processing",
    valence="negative",
    arousal="low",
    regions=[
        # Primary: anterior and mid-anterior cingulate (emotional pain, loss)
        RegionWeight("G_and_S_cingul-Ant", weight=1.0),
        RegionWeight("G_and_S_cingul-Mid-Ant", weight=1.0),
        # Primary: superior frontal / medial prefrontal (self-referential processing)
        RegionWeight("G_front_sup", weight=1.0),
        # Secondary: precuneus (autobiographical memory, rumination)
        RegionWeight("G_precuneus", weight=0.5),
        # Secondary: temporal pole (semantic/emotional memory)
        RegionWeight("Pole_temporal", weight=0.5),
    ],
)

PITY = EmotionDefinition(
    name="pity",
    display_name="Pity / Empathy",
    description="Empathic concern, compassion, theory of mind activation",
    valence="negative",
    arousal="low",
    regions=[
        # Primary: TPJ / supramarginal (theory of mind, perspective-taking)
        RegionWeight("G_pariet_inf-Supramar", weight=1.0),
        # Primary: temporal pole (social cognition, emotional semantics)
        RegionWeight("Pole_temporal", weight=1.0),
        # Primary: mid-anterior cingulate (empathic concern)
        RegionWeight("G_and_S_cingul-Mid-Ant", weight=1.0),
        # Secondary: precuneus (self-other distinction)
        RegionWeight("G_precuneus", weight=0.5),
        # Secondary: superior frontal (mentalizing)
        RegionWeight("G_front_sup", weight=0.5),
    ],
)

RAGE = EmotionDefinition(
    name="rage",
    display_name="Rage / Outrage",
    description="Intense anger combined with moral disgust",
    valence="negative",
    arousal="high",
    regions=[
        # Combines anger + disgust signatures
        # Orbitofrontal (violated norms)
        RegionWeight("G_orbital", weight=1.0),
        RegionWeight("G_front_inf-Orbital", weight=1.0),
        # Anterior cingulate (conflict, intense frustration)
        RegionWeight("G_and_S_cingul-Ant", weight=1.0),
        # Insula (visceral arousal + disgust component)
        RegionWeight("G_insular_short", weight=1.0),
        RegionWeight("G_Ins_lg_and_S_cent_ins", weight=0.75),
        # Inferior frontal operculum (impulse regulation)
        RegionWeight("G_front_inf-Opercular", weight=0.5),
    ],
)


# Registry of all defined emotions
EMOTION_REGISTRY: dict[str, EmotionDefinition] = {
    e.name: e
    for e in [FEAR, ANGER, DISGUST, SADNESS, PITY, RAGE]
}


def get_emotion(name: str) -> EmotionDefinition:
    """Look up an emotion definition by name.

    Raises KeyError if not found.
    """
    if name not in EMOTION_REGISTRY:
        available = ", ".join(sorted(EMOTION_REGISTRY.keys()))
        raise KeyError(
            f"Unknown emotion '{name}'. Available: {available}"
        )
    return EMOTION_REGISTRY[name]


def get_all_required_regions() -> set[str]:
    """Return the union of all region names used across all emotion definitions."""
    regions: set[str] = set()
    for emotion in EMOTION_REGISTRY.values():
        for rw in emotion.regions:
            regions.add(rw.region)
    return regions
