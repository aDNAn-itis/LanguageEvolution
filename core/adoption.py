import random
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.agent import Agent  # pragma: no cover


class AdoptionPolicy:
    """Simple stochastic replacement policy used during conversation.

    The listener replaces its current form with the speaker's form with
    probability ``probability_of_acceptance``.
    """

    def __init__(self, probability_of_acceptance: float = 0.01):
        self.probability_of_acceptance = probability_of_acceptance

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------
    def maybe_adopt(
        self,
        speaker: "Agent",
        listener: "Agent",
        stem_index: int,
        affix_index: int,
        form: str,
    ) -> bool:
        """Decide whether *listener* adopts *form* uttered by *speaker*.

        Parameters
        ----------
        speaker, listener : Agent
            Agents involved in the interaction.
        stem_index, affix_index : int
            Coordinates of the form in the paradigm.
        form : str
            The form uttered by the speaker.

        Returns
        -------
        bool
            ``True`` if adoption happened.
        """
        current_form = listener.morphology.get_form(stem_index, affix_index)
        if form == current_form:
            return False  # nothing to do

        if random.random() >= self.probability_of_acceptance:
            return False

        # Determine whether the stem itself changes.
        other_stem = listener.morphology.stem_list[stem_index]
        this_stem = speaker.morphology.stem_list[stem_index]
        stem_change = other_stem != this_stem

        listener.morphology.set_form(
            stem_index,
            affix_index,
            form,
            record_transfer=True,
            stem_change=stem_change,
        )

        logging.debug(
            "Adoption: '%s' (%d,%d) transferred from Agent %d to Agent %d (stem_change=%s)",
            form,
            stem_index,
            affix_index,
            speaker.idx,
            listener.idx,
            stem_change,
        )
        return True

