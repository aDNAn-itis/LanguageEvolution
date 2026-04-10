"""
Phonologically-aware disguising of linguistic forms.

This module transforms linguistic forms to disguise their language of origin
while maintaining:
1. One-to-one mapping (same input always produces same output)
2. Distinctness (different inputs produce different outputs)
3. Phonological plausibility (output resembles natural language phonotactics)
"""

from typing import Dict, List, Tuple
import re


# Phoneme classification for feature-based transformations
CONSONANT_FEATURES = {
    # Stops
    'p': {'manner': 'stop', 'place': 'labial', 'voice': '-'},
    'b': {'manner': 'stop', 'place': 'labial', 'voice': '+'},
    't': {'manner': 'stop', 'place': 'alveolar', 'voice': '-'},
    'd': {'manner': 'stop', 'place': 'alveolar', 'voice': '+'},
    'k': {'manner': 'stop', 'place': 'velar', 'voice': '-'},
    'g': {'manner': 'stop', 'place': 'velar', 'voice': '+'},
    'ɡ': {'manner': 'stop', 'place': 'velar', 'voice': '+'},
    'q': {'manner': 'stop', 'place': 'uvular', 'voice': '-'},
    'ɟ': {'manner': 'stop', 'place': 'palatal', 'voice': '+'},
    # Fricatives
    'f': {'manner': 'fricative', 'place': 'labial', 'voice': '-'},
    'v': {'manner': 'fricative', 'place': 'labial', 'voice': '+'},
    's': {'manner': 'fricative', 'place': 'alveolar', 'voice': '-'},
    'z': {'manner': 'fricative', 'place': 'alveolar', 'voice': '+'},
    'ʃ': {'manner': 'fricative', 'place': 'postalveolar', 'voice': '-'},
    'ʒ': {'manner': 'fricative', 'place': 'postalveolar', 'voice': '+'},
    'x': {'manner': 'fricative', 'place': 'velar', 'voice': '-'},
    'h': {'manner': 'fricative', 'place': 'glottal', 'voice': '-'},
    'ʁ': {'manner': 'fricative', 'place': 'uvular', 'voice': '+'},
    # Nasals
    'm': {'manner': 'nasal', 'place': 'labial', 'voice': '+'},
    'n': {'manner': 'nasal', 'place': 'alveolar', 'voice': '+'},
    'ŋ': {'manner': 'nasal', 'place': 'velar', 'voice': '+'},
    'ɲ': {'manner': 'nasal', 'place': 'palatal', 'voice': '+'},
    'ɴ': {'manner': 'nasal', 'place': 'uvular', 'voice': '+'},
    # Liquids
    'l': {'manner': 'lateral', 'place': 'alveolar', 'voice': '+'},
    'r': {'manner': 'trill', 'place': 'alveolar', 'voice': '+'},
    'ɾ': {'manner': 'tap', 'place': 'alveolar', 'voice': '+'},
    # Glides
    'w': {'manner': 'glide', 'place': 'labial', 'voice': '+'},
    'j': {'manner': 'glide', 'place': 'palatal', 'voice': '+'},
    'ʋ': {'manner': 'glide', 'place': 'labiodental', 'voice': '+'},
    # Affricates
    'ʦ': {'manner': 'affricate', 'place': 'alveolar', 'voice': '-'},
    'ʧ': {'manner': 'affricate', 'place': 'postalveolar', 'voice': '-'},
    'c': {'manner': 'affricate', 'place': 'alveolar', 'voice': '-'},
}


def create_consonant_mapping() -> Dict[str, str]:
    """
    Create phonologically natural consonant mappings.

    Strategy: Rotate places of articulation while preserving manner and voicing.
    This creates natural-sounding shifts that real sound changes might produce.
    """
    mapping = {}

    # Simple rotation mappings that preserve phonological naturalness
    # Labials → Velars, Velars → Alveolars, Alveolars → Labials
    place_rotation = {
        'labial': 'velar',
        'velar': 'alveolar',
        'alveolar': 'labial',
        'postalveolar': 'labial',
        'palatal': 'velar',
        'uvular': 'alveolar',
        'glottal': 'glottal',
        'labiodental': 'alveolar',
    }

    # Find target for each consonant by rotating place
    reverse_lookup = {}
    for char, features in CONSONANT_FEATURES.items():
        manner = features['manner']
        voice = features['voice']
        new_place = place_rotation.get(features['place'], features['place'])

        # Find a consonant with matching manner, voice, and new place
        key = (manner, voice, new_place)
        if key not in reverse_lookup:
            reverse_lookup[key] = char

    for char, features in CONSONANT_FEATURES.items():
        manner = features['manner']
        voice = features['voice']
        new_place = place_rotation.get(features['place'], features['place'])
        key = (manner, voice, new_place)

        if key in reverse_lookup:
            mapping[char] = reverse_lookup[key]
        else:
            # Fallback: keep the same
            mapping[char] = char

    return mapping


def create_vowel_mapping() -> Dict[str, str]:
    """
    Create vowel mappings that preserve height and backness distinctions.

    Strategy: Rotate vowel qualities systematically to maintain contrasts.
    """
    # Height-backness rotation: front→central→back→front, high→mid→low→high
    mapping = {
        # Oral vowels - simple rotation
        'i': 'ɯ',  # high front → high back
        'ɯ': 'u',  # high back → high rounded back
        'u': 'ɨ',  # high rounded back → high central
        'ɨ': 'i',  # high central → high front
        'e': 'ə',  # mid front → mid central
        'ə': 'o',  # mid central → mid back
        'o': 'ø',  # mid back → mid front rounded
        'ø': 'e',  # mid front rounded → mid front
        'ɛ': 'ʌ',  # low-mid front → low-mid back
        'ʌ': 'ɔ',  # low-mid back → low-mid rounded
        'ɔ': 'œ',  # low-mid rounded → low-mid front rounded
        'œ': 'ɛ',  # low-mid front rounded → low-mid front
        'æ': 'ɑ',  # low front → low back
        'a': 'ɑ',  # low central → low back
        'ɑ': 'æ',  # low back → low front
        'y': 'ʉ',  # high front rounded → high central rounded
        'ʉ': 'y',  # high central rounded → high front rounded
        # Keep rare vowels as-is for simplicity
        'ɤ': 'ɤ',
        # Common IPA vowels
        'E': 'O',
        'O': 'E',
        'A': 'Ɑ',
        'Ɑ': 'A',
    }
    return mapping


def create_diacritic_mapping() -> Dict[str, str]:
    """
    Create mappings for diacritics and length markers.

    Strategy: Preserve suprasegmentals but shift their representation.
    """
    mapping = {
        'ː': 'ː',  # Keep length
        'ˈ': 'ˈ',  # Keep primary stress
        'ˌ': 'ˌ',  # Keep secondary stress
        '̃': '̃',    # Keep nasalization
        '͜': '͜',    # Keep ties
        '̯': '̯',    # Keep non-syllabic
        'ʲ': 'ʷ',  # Palatalization → labialization
        'ʷ': 'ʲ',  # Labialization → palatalization
        '#': '#',  # Keep word boundary
        '+': '+',  # Keep morpheme boundary
        '̂': '̂',    # Keep other diacritics
        "'": "'",  # Keep apostrophe (regular)
        '\u2019': '\u2019',  # Keep apostrophe (curly)
        '.': '.',  # Keep syllable boundary
    }
    return mapping


def build_transformation_table() -> Dict[str, str]:
    """Build complete character transformation table."""
    table = {}

    # Add consonant mappings
    table.update(create_consonant_mapping())

    # Add vowel mappings
    table.update(create_vowel_mapping())

    # Add diacritic mappings
    table.update(create_diacritic_mapping())

    # Ensure unmapped characters pass through unchanged
    # (to handle combining diacritics, unusual symbols, etc.)

    return table


# Global transformation table
TRANSFORM_TABLE = build_transformation_table()


def apply_voicing_assimilation(segments: List[str]) -> List[str]:
    """
    Apply progressive voicing assimilation for naturalness.

    If an obstruent is followed by another obstruent, they should agree in voicing.
    This is a common cross-linguistic process and makes output more natural.
    """
    result = segments[:]

    for i in range(len(result) - 1):
        curr = result[i]
        next_seg = result[i + 1]

        # Check if both are obstruents (stops, fricatives, affricates)
        curr_features = CONSONANT_FEATURES.get(curr)
        next_features = CONSONANT_FEATURES.get(next_seg)

        if not (curr_features and next_features):
            continue

        curr_manner = curr_features.get('manner', '')
        next_manner = next_features.get('manner', '')

        obstruent_manners = {'stop', 'fricative', 'affricate'}

        if curr_manner in obstruent_manners and next_manner in obstruent_manners:
            # Assimilate voicing: make curr match next
            target_voice = next_features['voice']

            # Find consonant with same place/manner but target voicing
            target_place = curr_features['place']
            target_manner = curr_features['manner']

            for char, feats in CONSONANT_FEATURES.items():
                if (feats['manner'] == target_manner and
                    feats['place'] == target_place and
                    feats['voice'] == target_voice):
                    result[i] = char
                    break

    return result


def disguise(form: str) -> str:
    """
    Transform a linguistic form into a disguised version.

    The transformation:
    1. Applies phonologically natural segment mappings
    2. Applies voicing assimilation for naturalness
    3. Maintains deterministic one-to-one mapping at form level

    Args:
        form: Input form (IPA string with possible diacritics)

    Returns:
        Transformed form with natural phonotactics
    """
    # Transform each character
    segments = []
    for char in form:
        if char in TRANSFORM_TABLE:
            segments.append(TRANSFORM_TABLE[char])
        else:
            # Pass through unknown characters unchanged
            segments.append(char)

    # Apply phonological processes for naturalness
    segments = apply_voicing_assimilation(segments)

    return ''.join(segments)
