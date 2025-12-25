# coding=utf-8
# Copyright 2024 Sakana AI - All Rights Reserved
# Unauthorized copying of this file, via any medium is strictly prohibited
# Proprietary and confidential
"""Models a morphological system in development.

Following:

Carstairs-McCarthy, Andrew. 2010. The Evolution of Morphology (Studies in the
Evolution of Language). Oxford. Oxford University Press.

A synonym set is a set of forms that mean the same thing, along with a set of
positions where each variant is used. In the base case, there is only one form,
so there are no synonyms.

For example, if you consider the Latin declension of "ōs" 'mouth', the forms are
as follows:

     Singular Plural
Nom. ōs       ōra
Gen. ōris     ōrum
Dat. ōrī      ōribus
Acc. ōs       ōra
Abl. ōre      ōribus

There are two stem forms "ōs" and "ōr", and following Carstairs-McCarthy's
analysis these would be synonyms with complementary distributions. If we number
the singular forms from 0-4, and the plural forms 5-9, the synonym forms and
their slot sets would be as follows:

ōs:   0, 3
ōr:   1, 2, 4, 5, 6, 7, 8, 9

Or consider the Latin ending that marks ablative plural, which has the forms
-īs, -ibus, -bus. For example:

naut-īs, ōr-ibus, puer-īs, rē-bus, reg-ibus

For this set of cases the signatures would be:

-īs:   0, 2
-ibus: 1, 4
-bus:  3

A SynonymySystem is a collection of SynonymySets.
"""

import math
import numpy as np

from absl import logging
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from math import ceil, log
from PIL import Image
from typing import Sequence, Set, Tuple


COLORS = [
    ("white", 0xFFFFFF),
    ("light_red", 0xF8CECC),
    ("light_blue", 0xDAE8FC),
    ("light_green", 0xD5E8D4),
    ("light_yellow", 0xFFF2CC),
    ("light_orange", 0xFFE6CC),
    ("gray", 0x808080),
    ("red", 0xFF0000),
    ("blue", 0x0000FF),
    ("lime", 0x00FF00),
    ("orange", 0xFFA500),
    ("indigo", 0x4B0082),
    ("yellow", 0xFFFF00),
    ("violet", 0xEE82EE),
    # 100 further randomly ordered colors. This hopefully should be enough.
    ("saddlebrown", 0x8B4513),
    ("steelblue", 0x4682B4),
    ("dimgray/dimgrey", 0x696969),
    ("mediumblue", 0x0000CD),
    ("darkgreen", 0x006400),
    ("orchid", 0xDA70D6),
    ("midnightblue", 0x191970),
    ("darkblue", 0x00008B),
    ("green", 0x008000),
    ("green", 0x008000),
    ("paleturquoise", 0xAFEEEE),
    ("gray/grey", 0x808080),
    ("hotpink", 0xFF69B4),
    ("navy", 0x000080),
    ("navy", 0x000080),
    ("lightsalmon", 0xFFA07A),
    ("cyan/aqua", 0x00FFFF),
    ("dodgerblue", 0x1E90FF),
    ("aquamarine", 0x7FFFD4),
    ("slategray", 0x708090),
    ("lightcyan", 0xE0FFFF),
    ("wheat", 0xF5DEB3),
    ("black", 0x000000),
    ("black", 0x000000),
    ("mistyrose", 0xFFE4E1),
    ("ghostwhite", 0xF8F8FF),
    ("rosybrown", 0xBC8F8F),
    ("honeydew", 0xF0FFF0),
    ("yellowgreen", 0x9ACD32),
    ("darkseagreen", 0x8FBC8F),
    ("cornflowerblue", 0x6495ED),
    ("cadetblue", 0x5F9EA0),
    ("teal", 0x008080),
    ("teal", 0x008080),
    ("beige", 0xF5F5DC),
    ("blueviolet", 0x8A2BE2),
    ("lightyellow", 0xFFFFE0),
    ("papayawhip", 0xFFEFD5),
    ("silver", 0xC0C0C0),
    ("silver", 0xC0C0C0),
    ("palegreen", 0x98FB98),
    ("red", 0xFF0000),
    ("mediumslateblue", 0x7B68EE),
    ("snow", 0xFFFAFA),
    ("coral", 0xFF7F50),
    ("slateblue", 0x6A5ACD),
    ("lightpink", 0xFFB6C1),
    ("chartreuse", 0x7FFF00),
    ("gainsboro", 0xDCDCDC),
    ("darkred", 0x8B0000),
    ("darkmagenta", 0x8B008B),
    ("indianred", 0xCD5C5C),
    ("darkviolet", 0x9400D3),
    ("mediumvioletred", 0xC71585),
    ("lightseagreen", 0x20B2AA),
    ("aliceblue", 0xF0F8FF),
    ("ivory", 0xFFFFF0),
    ("mediumpurple", 0x9370DB),
    ("firebrick", 0xB22222),
    ("deepskyblue", 0x00BFFF),
    ("limegreen", 0x32CD32),
    ("seagreen", 0x2E8B57),
    ("springgreen", 0x00FF7F),
    ("linen", 0xFAF0E6),
    ("goldenrod", 0xDAA520),
    ("lightslategray", 0x778899),
    ("navajowhite", 0xFFDEAD),
    ("azure", 0xF0FFFF),
    ("peachpuff", 0xFFDAB9),
    ("crimson", 0xDC143C),
    ("cornsilk", 0xFFF8DC),
    ("darksalmon", 0xE9967A),
    ("darkolivegreen", 0x556B2F),
    ("lavenderblush", 0xFFF0F5),
    ("mediumaquamarine", 0x66CDAA),
    ("lavender", 0xE6E6FA),
    ("chocolate", 0xD2691E),
    ("brown", 0xA52A2A),
    ("tan", 0xD2B48C),
    ("mintcream", 0xF5FFFA),
    ("khaki", 0xF0E68C),
    ("darkgray/darkgrey", 0xA9A9A9),
    ("sandybrown", 0xF4A460),
    ("maroon", 0x800000),
    ("maroon", 0x800000),
    ("mediumseagreen", 0x3CB371),
    ("gold", 0xFFD700),
    ("lightcoral", 0xF08080),
    ("skyblue", 0x87CEEB),
    ("darkcyan", 0x008B8B),
    ("darkgoldenrod", 0xB8860B),
    ("darkslateblue", 0x483D8B),
    ("oldlace", 0xFDF5E6),
    ("blue", 0x0000FF),
    ("turquoise", 0x40E0D0),
    ("moccasin", 0xFFE4B5),
    ("aqua", 0x00FFFF),
    ("lightgreen", 0x90EE90),
    ("thistle", 0xD8BFD8),
]


# Helper function for summary image. The darker the more probable.
def _prob_to_gray(prob: float):

    def lte(a, b):
        return a <= b or math.isclose(a, b, abs_tol=0.00001)

    assert lte(0.0, prob)
    assert lte(prob, 1.0)
    # Boost the brightness since probabilities will rarely be above 0.5 and if
    # they are it doesn't matter since these will be well supported
    dark = int(prob * 255) * 2
    dark = dark if dark < 255 else 255
    dark = 255 - dark
    return (dark << 16) + (dark << 8) + dark


def _create_pixels(
    width: int,
    height: int,
    cell_width: int,
    signature: Tuple[int],
    border: bool,
    colors: Sequence[Tuple[str, int]],
) -> np.array:
    """Create pixels for image of this paradigm."""
    r_mask = 0xFF0000
    g_mask = 0x00FF00
    b_mask = 0x0000FF

    def create_row(
        vborder: bool = False,
        hborder: bool = False,
    ):
        pixels = np.zeros((width, 3), dtype=np.uint8)
        # Top or bottom border
        if hborder:
            return pixels
        offset = 0
        for i in signature:
            color = colors[i][1]
            r = (color & r_mask) >> 16
            g = (color & g_mask) >> 8
            b = color & b_mask
            start, end = offset, offset + cell_width
            if vborder:
                start, end = start + 1, end - 1
            for x in range(start, end):
                pixels[x, 0] = r
                pixels[x, 1] = g
                pixels[x, 2] = b
            offset += cell_width
        return pixels

    pixels = []
    for i in range(height):
        if border and i == 0 or i == height - 1:
            hborder = True
        else:
            hborder = False
        pixels.append(create_row(hborder=hborder, vborder=border))
    return np.concatenate([pixels])


# TODO(rws): Costs etc.:
#
# 1. Offset by popularity.
#
# 2. Need way of recording frequency of lemmata and slots.


class SynonymSet:
    """Synonym set.

    Two or more forms that have the same meaning, and their distributions in terms
    of a list of --- possibly overlapping, but necessarily covering --- sets of
    indices into another list of forms. For stem alternants, the indices would be
    into an ordered list of affixes (i.e. slots in a paradigm). For affix
    variants, the indices would be into an ordered list of lexemes.
    """

    def __init__(
        self,
        forms: Sequence[str],
        form_distribution: Sequence[Set[int]],
        num_slots: int,
        height: int = 10,
        border: bool = False,
        width_to_height_ratio: int = 1,
        min_prob: float = 1.0,
    ):
        assert len(forms) >= len(form_distribution)
        assert len(forms) <= len(COLORS)
        if len(forms) > len(form_distribution):
            dropped_forms = ",".join(forms[len(form_distribution) :])
            logging.info(f"Dropping forms: {dropped_forms}")
            forms = forms[: len(form_distribution)]
        self.signature = [-1] * num_slots
        for i, subset in enumerate(form_distribution):
            for j in subset:
                self.signature[j] = i
        assert -1 not in self.signature
        self.form_distribution = form_distribution
        self.forms = forms
        self.num_slots = num_slots
        self.height = height
        self.cell_width = height * width_to_height_ratio
        self.width = self.cell_width * num_slots
        self.border = border
        self.signature = tuple(self.signature)
        self.min_prob = min_prob
        self._finalize_initialization()

    def _finalize_initialization(self):
        self.set_size = len(self.forms)
        forms_as_string = [""] * self.num_slots
        for form, dist in zip(self.forms, self.form_distribution):
            for i in dist:
                forms_as_string[i] = form
        self.forms_as_string = "/".join(forms_as_string)
        if self.height < 3:
            logging.warning(f"Eliminating border for {self.height=}")
            border = False
        self.pixels = _create_pixels(
            self.width,
            self.height,
            self.cell_width,
            self.signature,
            self.border,
            COLORS,
        )

    def __eq__(self, other) -> bool:
        return self.signature == other.signature

    def __repr__(self) -> str:
        return f'<SynonymSet: "{self.forms_as_string}">'

    def image(self) -> Image.Image:
        return Image.frombuffer(
            "RGB",
            (self.width, self.height),
            self.pixels,
            decoder_name="raw",
        )

    def stack_image(self, *others: Sequence["SynonymSet"]) -> Image.Image:
        stack = [self.pixels]
        height = self.height
        for other in others:
            assert other.width == self.width
            stack.append(other.pixels)
            height += other.height
        pixels = np.concatenate(stack)
        return Image.frombuffer(
            "RGB",
            (self.width, height),
            pixels,
            decoder_name="raw",
        )

    @property
    def cost(self):
        return self.set_size - 1

    def transfer_from_other(self, other: "SynonymSet"):
        if other.set_size > self.set_size:
            msg = (
                "transfer_from_other() requires that the "
                "other set have no more forms than this set: "
                f"{other.set_size} > {self.set_size}"
            )
            logging.error(msg)
            return
        if len(self.signature) != len(other.signature):
            msg(
                "transfer_from_other() requires that the "
                "signatures have the same length: "
                f"{len(other.signature)} != {len(self.signature)}"
            )
            logging.error(msg)
            return
        self.signature = other.signature
        self.forms = self.forms[: other.set_size]
        self.form_distribution = [set() for _ in self.forms]
        for pos, idx in enumerate(self.signature):
            self.form_distribution[idx].add(pos)
        self._finalize_initialization()

    def copy(self) -> "SynonymSet":
        return deepcopy(self)


# Helper function
def create_synonym_set(
    targets_plus_environments: Sequence[Tuple[str]],
    height: int = 10,
    border: bool = False,
    inverted: bool = False,
    width_to_height_ratio: int = 1,
    min_prob: float = 1.0,
) -> SynonymSet:
    if inverted:
        targets_plus_environments = [(c[1], c[0]) for c in targets_plus_environments]
    form_distributions = defaultdict(set)
    forms = []
    for i, (target, _) in enumerate(targets_plus_environments):
        form_distributions[target].add(i)
        if target not in forms:
            forms.append(target)
    form_distributions = [form_distributions[w] for w in forms]
    return SynonymSet(
        forms,
        form_distributions,
        len(targets_plus_environments),
        height=height,
        border=border,
        width_to_height_ratio=width_to_height_ratio,
        min_prob=min_prob,
    )


# A LOT OF THIS STUFF RELATED TO COST REDUCTION HAS BEEN SUPERSEDED.
@dataclass
class Move:
    cost_reduction: float
    old_signature: Tuple[int]
    new_signature: Tuple[int]
    new_system: "SynonymSystem"


class SynonymSystem:
    """A collection of SynonymSets."""

    def __init__(
        self,
        *synonym_sets: Sequence[SynonymSet],
        target_probabilities: Sequence[float] = [],
    ):
        self.synonym_sets = list(synonym_sets)
        self.signatures = set([s.signature for s in self.synonym_sets])
        self.signature_probs = defaultdict(float)
        for s in self.synonym_sets:
            self.signature_probs[s.signature] += s.min_prob
        if len(target_probabilities) == 0:
            self.target_probabilities = [1 / len(synonym_sets)] * len(synonym_sets)
        else:
            assert len(target_probabilities) == len(synonym_sets)
            self.target_probabilities = target_probabilities
        self._compute_costs()

    def _compute_costs(self):
        # `variation` for size n represents the number of distinct distribution
        # patterns for a SynonymSet with n distinct forms. Thus
        #
        # 1112
        # 1211
        # 1221
        #
        # for two stem alternants would represent three different patterns hence
        # variation[2] = 3
        #
        # The cost for the system is just the sum of these with the idea being that
        # a system with higher numbers of patterns per stem-alternant count is more
        # costly, per Carstairs-McCarthy.
        #
        # `weighted_variation_cost` downweights the cost for more populous `n`.
        #
        # `individual_cost` is another way of getting at this, being the sum of the
        # cost of the individual synonym sets, as defined above.
        #
        # `weighted_individual_cost` downweights the costs in `individual_costs` by
        # their relative frequency.
        #
        # This is all experimental: we provide a range of costs and will figure out
        # which one(s) is/are the most useful.
        variation = defaultdict(set)
        variation_probs = defaultdict(float)
        for synonym_set, prob in zip(self.synonym_sets, self.target_probabilities):
            variation[synonym_set.set_size].add(synonym_set.signature)
            variation_probs[synonym_set.set_size] += prob
        self.variation = variation
        self.variation_probs = variation_probs
        self.variation_cost = sum([len(variation[s]) for s in self.variation])
        self.weighted_variation_cost = sum(
            [len(variation[s]) * (1 - variation_probs[s]) for s in self.variation]
        )
        self.individual_cost = sum([s.cost for s in self.synonym_sets])
        self.weighted_individual_cost = sum(
            [
                s.cost * (1 - w)
                for s, w in zip(
                    self.synonym_sets,
                    self.target_probabilities,
                )
            ]
        )
        # New cost of the system, which hopefully makes more sense than the above:
        # -log of the sum of the least probability slot for a signature. The
        # intuition is that a signature with a slot that is very unlikely to be
        # observed and for which there are not many instances of that signature in
        # the dataset, should go away.
        self.signature_cost = sum([-log(p) for p in self.signature_probs.values()])

    def image(self) -> Image.Image:
        return self.synonym_sets[0].stack_image(*self.synonym_sets[1:])

    def summary_image(self, prob_sort: bool = False) -> Image.Image:
        seen_signatures = set()
        keep_sets = []
        probabilities = defaultdict(float)
        for synonym_set, prob in zip(self.synonym_sets, self.target_probabilities):
            if synonym_set.signature not in seen_signatures:
                keep_sets.append(synonym_set)
                seen_signatures.add(synonym_set.signature)
            probabilities[synonym_set.signature] += prob
        if prob_sort:
            keep_sets.sort(key=lambda s: probabilities[s.signature], reverse=True)
        else:
            keep_sets.sort(key=lambda s: s.signature)
        probabilities = [probabilities[s.signature] for s in keep_sets]
        image = keep_sets[0].stack_image(*keep_sets[1:])

        def make_weight_border(probabilities):
            cell_width = keep_sets[0].cell_width
            width = cell_width
            height = keep_sets[0].height
            border = keep_sets[0].border
            num_sigs = len(keep_sets)
            grays = [_prob_to_gray(p) for p in probabilities]
            grays = [(f"{g:06x}", g) for g in grays]
            images = []
            for i in range(len(probabilities)):
                signature = (i,)
                pixels = _create_pixels(
                    width,
                    height,
                    cell_width,
                    signature,
                    border,
                    grays,
                )
                images.append(
                    Image.frombuffer(
                        "RGB",
                        (width, height),
                        pixels,
                        decoder_name="raw",
                    )
                )
            dst = Image.new("RGB", (width, height * len(probabilities)))
            height_offset = 0
            for image in images:
                dst.paste(image, (0, height_offset))
                height_offset += height
            image = dst
            return image

        weight_border = make_weight_border(probabilities)

        dst = Image.new("RGB", (image.width + weight_border.width, image.height))
        dst.paste(weight_border, (0, 0))
        dst.paste(image, (weight_border.width, 0))
        image = dst
        return image

    # WIP: These next two may not be needed as such.
    # Return (one of the) worst offending variant-count-set and its cardinality:
    def worst(self) -> Tuple[int]:
        worst_var = -1
        worst_set = -1
        worst_sigs = {}
        for s in self.variation:
            if len(self.variation[s]) > worst_var:
                worst_var = len(self.variation[s])
                worst_set = s
                worst_sigs = self.variation[s]
        return worst_set, worst_var, worst_sigs

    def find_synonym_sets_with_signatures(
        self,
        signatures: Sequence[Tuple[int]],
    ) -> Sequence[SynonymSet]:
        return [s for s in self.synonym_sets if s.signature in signatures]

    @property
    def num_systems(self):
        return len(self.synonym_sets)

    # Needed?
    def replace(self, forms_as_string: str, new_synonym_set: SynonymSet) -> bool:
        for i in range(self.num_systems):
            if self.synonym_sets[i].forms_as_string == forms_as_string:
                break
        if i < self.num_systems:
            self.synonym_sets[i] = new_synonym_set
            self._compute_costs()
            return True
        return False

    def add(self, new_synonym_set: SynonymSet):
        self.synonym_sets.append(new_synonym_set)
        self._compute_costs()

    def update_system(
        self,
        old_signature,
        new_signature,
        aggressive=False,
    ) -> "SynonymSystem":
        assert old_signature in self.signatures
        assert new_signature in self.signatures
        if not aggressive:
            # Don't allow a smaller set of forms, thus losing forms:
            if len(set(old_signature)) != len(set(new_signature)):
                return None
        # Cannot in any case change a signature to one with more slot distinctions.
        if len(set(old_signature)) < len(set(new_signature)):
            return None
        new_synonym_sets = []
        for synonym_set in self.synonym_sets:
            if synonym_set.signature == old_signature:
                new_synonym_sets.append(
                    SynonymSet(
                        synonym_set.forms,
                        signature_to_form_distribution(new_signature),
                        synonym_set.num_slots,
                        synonym_set.height,
                        synonym_set.border,
                    )
                )
            else:
                new_synonym_sets.append(synonym_set.copy())
        return SynonymSystem(
            *new_synonym_sets,
            target_probabilities=self.target_probabilities,
        )

    def all_possible_updates(self) -> Sequence[Move]:
        updates = []
        for old_signature in self.signatures:
            for new_signature in self.signatures:
                if old_signature == new_signature:
                    continue
                new_system = self.update_system(old_signature, new_signature)
                if new_system:
                    updates.append(
                        Move(
                            cost_reduction=(
                                self.signature_cost - new_system.signature_cost
                            ),
                            old_signature=old_signature,
                            new_signature=new_signature,
                            new_system=new_system,
                        )
                    )
        return updates

    def copy(self) -> "SynonymSystem":
        return deepcopy(self)


# Helper function.
#
#
# TODO(rws): This will max out at 15
#
# TODO(rws): There is duplication of logic since lexicon's
# stem_alternate_pattern_stats() adds 1 before calling this, but signatures of
# synonyms do not have 1 added.
def signature_to_string(signature: Tuple[int], add_one: bool = False) -> str:
    if add_one:
        return "".join(f"{i + 1:x}" for i in signature)
    else:
        return "".join(f"{i:x}" for i in signature)


def signature_to_form_distribution(signature: Tuple[int]) -> Sequence[Set[int]]:
    dist = defaultdict(set)
    for pos, i in enumerate(signature):
        dist[i].add(pos)
    result = []
    for k in sorted(dist.keys()):
        result.append(dist[k])
    return result


def summary_image_table(
    images: Sequence[Image.Image],
    border: int = 10,
    ncol: int = 5,
    height: int = -1,
) -> Image.Image:
    nrow = ceil(len(images) / ncol)
    # Use the widest image to size the grid to avoid per-row clipping
    width = max(image.width for image in images)
    if height == -1:
        height = max([image.height for image in images])
    new_image_width = (width + border) * ncol + border
    new_image_height = (height + border) * nrow + border
    dst = Image.new(
        "RGB",
        (new_image_width, new_image_height),
        (0xFF, 0xFF, 0xFF),
    )
    x, y = border, border
    for image in images:
        dst.paste(image, (x, y))
        x += width + border
        if x >= new_image_width:
            x = border
            y += height + border
    return dst
