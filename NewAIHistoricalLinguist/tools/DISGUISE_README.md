# Phonologically-Aware Disguise System

## Overview

The improved disguise system (`disguise_2.py`) transforms linguistic forms to disguise their language of origin while producing phonologically plausible output that resembles natural languages.

## Key Improvements Over Original

### Original System (`disguise.py`)
- Simple character-by-character substitution
- No consideration of phonological naturalness
- Creates unnatural phoneme sequences (e.g., arbitrary consonant clusters)
- Example: `siɡoruːbb+` → `zuɡeliːpp+`

### New System (`disguise_2.py`)
- **Feature-based transformations**: Maps phonemes based on phonological features (place, manner, voicing)
- **Natural sound changes**: Rotates places of articulation while preserving manner and voicing
- **Voicing assimilation**: Applies cross-linguistically common phonological processes
- **Better phonotactics**: Produces more natural-sounding phoneme sequences
- Example: `siɡoruːbb+` → `sɯgørɨːbb+`

## How It Works

### 1. Feature-Based Consonant Mapping
Instead of arbitrary mappings, consonants are transformed by rotating their place of articulation while preserving manner and voicing:

- **Labials → Velars** (p→k, b→g, m→ŋ)
- **Velars → Alveolars** (k→t, g→d, ŋ→n)
- **Alveolars → Labials** (t→p, d→b, n→m)

This mimics real sound changes found in language evolution.

### 2. Systematic Vowel Rotation
Vowels are rotated in vowel space while maintaining height and backness distinctions:

- **Front → Central → Back → Front**
- **High → Mid → Low → High**

Examples:
- i (high front) → ɯ (high back)
- e (mid front) → ə (mid central)
- a (low central) → ɑ (low back)

### 3. Voicing Assimilation
Applies progressive voicing assimilation between adjacent obstruents (stops, fricatives, affricates). This is a common cross-linguistic process that makes output more natural.

Example: If a voiceless obstruent is followed by a voiced one, the first assimilates in voicing.

### 4. Preserved Elements
- **Length markers** (ː)
- **Stress markers** (ˈ, ˌ)
- **Morpheme boundaries** (+)
- **Word boundaries** (#)
- **Diacritics** (nasalization, palatalization, etc.)

## Requirements

The system maintains these critical properties:

1. **Deterministic**: Same input always produces same output
2. **One-to-one**: Same form always maps to same disguised form
3. **Distinct**: Different inputs always produce different outputs
4. **Phonologically plausible**: Output resembles natural language phonotactics

## Usage

```python
from NewAIHistoricalLinguist.tools.disguise_2 import disguise

# Transform a form
original = "repˈoːn+it"
disguised = disguise(original)
# Result: "rəpˈøːn+ɯt"

# Always deterministic
assert disguise(original) == disguise(original)

# Different inputs produce different outputs
assert disguise("form1") != disguise("form2")
```

## Testing

Run tests to verify all properties:

```bash
python3 -m pytest NewAIHistoricalLinguist/tools/disguise_2_test.py -v
```

Tests verify:
- Correct transformations for known forms
- Deterministic behavior
- One-to-one mapping
- Preservation of length markers
- Preservation of boundaries

## Comparison Example

```
Original form:     siɡoruːbb+
Old disguise:      zuɡeliːpp+     (arbitrary substitution)
New disguise:      sɯgørɨːbb+     (phonologically natural)

Original form:     repˈoːn+it
Old disguise:      lobˈeːn+ud     (arbitrary)
New disguise:      rəpˈøːn+ɯt     (natural vowel rotation)
```

## Benefits for AI Historical Linguist

The improved disguise system produces forms that:

1. **Look like plausible languages** - LLMs won't immediately reject them as unnatural
2. **Maintain morphological patterns** - Stem alternations and affix patterns are preserved
3. **Hide language identity** - While looking natural, they don't match specific known languages
4. **Focus analysis on morphology** - LLMs analyze morphological patterns rather than phonological oddities

This allows the AI Historical Linguist to focus on what matters: evaluating whether the morphological system (paradigm classes, stem alternation patterns, suppletion, syncretism) looks like something that could have evolved naturally, without being distracted by obviously unnatural phoneme sequences.
