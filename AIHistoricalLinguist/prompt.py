from jinja2 import Template
from typing import Sequence


SYSTEM_PROMPT = """

You are an expert historical linguist with a wide knowledge of the history of
several language families.

""".strip()

USER_PROMPT = Template(

"""

{% if rnd == 0 %}
Your task is to apply your knowledge of historical change and language variation
to evaluate a morphological system and its variation within a population with a
view answering the following questions:
{% else %}
In a previous task you were asked to apply your knowledge of historical change
and language variation to evaluate a morphological system and its variation
within a population with a view answering the following question(s):
{% endif %}
<QUESTIONS>
1) Does this system look plausible as the kind of system that might have evolved
   naturally in a language community? If not, why not? If possible and where
   relevant give some examples of actual language examples.

{% if examples_2 != "" %}
2) Does the presented variation between speakers in the forms they use seem
   plausible to you? If not, why not? Again, if possible and where relevant
   give some examples of actual language examples.
{% endif %}
</QUESTIONS>

The given examples may contain instances of the following attested phenomena:

<PHENOMENA>
1) Stem alternations, where different slots in a paradigm show different stem
   forms.

2) Paradigmatic variation, where the same slots in a paradigm may have different
   endings depending on which lexemes they are associated with.

{% if examples_2 != "" %}
3) Interdialect variation in inflection, where different groups of speakers may
   use different forms.
{% endif %}
</PHENOMENA>

Details of the language you are to evaluate follow:

The language has inflection for {{ pos }} consisting of {{ nslots }} paradigm
slots, where each column in the following table corresponds to a paradigm slot.
The numbered rows of the table correspond to different lexemes, with the second
column representing the abstract stem-alternation pattern (0 is first form, 1 is
second form, etc.), the third column representing the proportion of lexemes that
share the same stem-alternation pattern, and the fourth column representing the
proportion that share the same inflectional paradigm pattern.

{{ examples_1 }}

{% if examples_2 != "" %}
This is for one dialect. Corresponding examples from a second dialect are as
follows:

{{ examples_2 }}

In addition to your verbal evaluation, please give a rating of this system as a
plausible instance of a naturally evolved set of dialects on a scale from 1 to
5, where 1 is "very implausible" and 5 is "very plausible". Place your numerical
rating within a <RATING></RATING> tag.
{% else %}
In addition to your verbal evaluation, please give a rating of this system as a
plausible instance of a naturally evolved language on a scale from 1 to
5, where 1 is "very implausible" and 5 is "very plausible". Place your numerical
rating within a <RATING></RATING> tag.

{% endif %}
{% if rnd > 0 %}
On the previous round you evaluated the system as follows:

{{ previous_evaluation }}

Please reexamine the data and consider your previous evaluation. Are there any
revisions you would make? If "yes", then please write your revised evaluation,
bearing in mind the questions listed under <QUESTIONS> above and the phenomena
listed under <PHENOMENA> above.

It you are happy with your previous evaluation, then please just say:

"NO FURTHER WORK NEEDED."

{% endif %}

""".strip()

)


def build_user_prompt(
    pos: str,
    nslots: int,
    examples_1: Sequence[str],
    examples_2: Sequence[str],
    rnd: int=0,
    previous_evaluation: str="",
) -> str:
  return USER_PROMPT.render(
    pos=pos,
    nslots=nslots,
    examples_1="\n".join(examples_1),
    examples_2="\n".join(examples_2),
    rnd=rnd,
    previous_evaluation=previous_evaluation,
  ).strip()
