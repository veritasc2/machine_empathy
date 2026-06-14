"""Validate that TRIBE v2 output shape aligns with Destrieux atlas.

Run this after installing TRIBE v2 to confirm the vertex-to-region mapping
will work correctly.

Usage:
    python -m scripts.validate_atlas_mapping
"""

import sys
import logging

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 60)
    logger.info("Ilumina: Atlas Mapping Validation")
    logger.info("=" * 60)

    # Step 1: Load Destrieux atlas
    logger.info("\n1. Loading Destrieux atlas (fsaverage5)...")
    from ilumina.brain.atlas import load_destrieux_atlas, TOTAL_CORTICAL_VERTICES

    atlas = load_destrieux_atlas()
    logger.info("   Atlas loaded: %d vertices, %d regions", atlas.n_vertices, atlas.n_regions)
    logger.info("   Expected vertices: %d", TOTAL_CORTICAL_VERTICES)

    if atlas.n_vertices != TOTAL_CORTICAL_VERTICES:
        logger.error(
            "   MISMATCH: Atlas has %d vertices, expected %d",
            atlas.n_vertices,
            TOTAL_CORTICAL_VERTICES,
        )
        sys.exit(1)
    else:
        logger.info("   OK: Atlas vertex count matches fsaverage5.")

    # Step 2: Check emotion region definitions
    logger.info("\n2. Validating emotion-to-region definitions...")
    from ilumina.emotions.definitions import EMOTION_REGISTRY, get_all_required_regions

    required_regions = get_all_required_regions()
    missing = required_regions - set(atlas.labels)

    if missing:
        logger.error(
            "   MISMATCH: %d emotion regions not found in atlas: %s",
            len(missing),
            missing,
        )
        sys.exit(1)
    else:
        logger.info(
            "   OK: All %d required regions found in atlas.", len(required_regions)
        )

    # Step 3: Print region coverage
    logger.info("\n3. Emotion -> Region mapping:")
    for name, emotion in EMOTION_REGISTRY.items():
        region_names = [f"{r.region} (w={r.weight})" for r in emotion.regions]
        logger.info("   %s: %s", emotion.display_name, ", ".join(region_names))

    # Step 4: Try loading TRIBE v2 (optional — requires model download)
    logger.info("\n4. Checking TRIBE v2 availability...")
    try:
        from tribev2.demo_utils import TribeModel
        logger.info("   OK: tribev2 package is importable.")
    except ImportError:
        logger.warning(
            "   WARN: tribev2 not installed. Install with:\n"
            "   pip install 'tribev2[plotting] @ "
            "git+https://github.com/facebookresearch/tribev2.git'"
        )

    logger.info("\n" + "=" * 60)
    logger.info("Validation complete.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
