"""
Prompt templates for AI Historical Linguist using Jinja2.
"""

from jinja2 import Template
from typing import List, Dict, Any, Optional


# Template for initial assessment
ASSESSOR_INITIAL_TEMPLATE = Template("""You are an expert historical linguist analyzing inflectional morphological paradigms from a language.

Your task is to assess whether the morphology presented below looks like a system that might have evolved naturally in a real human language.

Consider the following aspects in your analysis:
1. Number and distribution of paradigm classes
2. Patterns of stem alternation (suppletion, ablaut, etc.)
3. Affix syncretism (same affixes used across different slots)
4. Complexity and regularity of the system
5. Whether the patterns resemble attested natural language phenomena

{% if is_dialect %}
IMPORTANT: You are analyzing {{ num_dialects }} different dialects. Consider whether the dialect variation patterns are plausible for natural language variation.
{% endif %}

CRITICAL INSTRUCTION - Morphological Misanalysis:
If you notice morphological segmentation errors in the data (e.g., "laudam+us" instead of "laud+amus"), you may comment on this misanalysis, but do NOT lower the plausibility score because of it. Such errors are the fault of the annotator who created the data, not the morphology itself. Your plausibility rating should reflect whether the ACTUAL morphological patterns are plausible, not whether the annotations are accurate.

{% if stats %}
=== DATASET STATISTICS ===
Total lexemes in dataset: {{ stats.total_lexemes }}
Total paradigms in dataset: {{ stats.total_paradigms }}
{% if stats.sampled_paradigms < stats.total_paradigms %}
Showing {{ stats.sampled_paradigms }} most frequent paradigms (out of {{ stats.total_paradigms }} total)
{% else %}
Showing all {{ stats.sampled_paradigms }} paradigms
{% endif %}
{% endif %}

Here are sample lexemes from the language:

{% for paradigm_num, samples in paradigm_samples.items() %}
=== {{ paradigm_num }} ===
{% for sample in samples %}
Lexeme: {{ sample.lexeme }}
Stem alternant signature: {{ sample.stem_alternant_signature }}
Forms: {{ sample.forms|join(', ') }}
Affixes: {{ sample.affixes|join(', ') }}
Stem alternants: {{ sample.stem_alternant_forms|join(', ') }}
{% if sample.dialect %}Dialect: {{ sample.dialect }}{% endif %}

{% endfor %}
{% endfor %}

Provide your analysis following this format:

<REASONS>
[Your detailed reasoning about why this system does or does not look like a naturally evolved morphological system. Be specific and cite examples from the data.]
</REASONS>

<SCORE>
[A single number from 1 to 4, where:
 1 = very implausible as a naturally evolved system
 2 = somewhat implausible
 3 = somewhat plausible
 4 = very plausible as a naturally evolved system]
</SCORE>
""")


# Template for critic's response
CRITIC_TEMPLATE = Template("""You are an expert historical linguist serving as a critical reviewer.

An assessor linguist was given the following task:

{{ original_task }}

The assessor provided this analysis:

{{ assessor_response }}

Your task is to critically evaluate this assessment. Consider:
1. Do you agree with the reasoning provided?
2. Are there important aspects that were overlooked?
3. Is the score appropriate given the evidence?
4. What specific points do you disagree with, if any?

CRITICAL INSTRUCTION - Morphological Misanalysis:
If the assessor commented on morphological segmentation errors (annotation mistakes), verify that they did NOT penalize the plausibility score for such errors. Annotation errors reflect the annotator's mistakes, not problems with the morphology itself. Plausibility should be based on the actual morphological patterns, not annotation quality.

Provide your critique following this format:

<REASONS>
[Your critique of the assessment, including specific agreements and disagreements. If you disagree with the score, explain why.]
</REASONS>

<SCORE>
[Your own score from 1 to 4 for the morphological system]
</SCORE>
""")


# Template for assessor's revision
ASSESSOR_REVISION_TEMPLATE = Template("""You are an expert historical linguist. You previously analyzed a morphological system and received critique from a peer reviewer.

Your original task was:

{{ original_task }}

Your previous assessment:

{{ previous_assessment }}

The critic's response:

{{ critique }}

Please revise your assessment considering the critic's points. You may maintain your original position if you disagree with the critique, but address their concerns explicitly.

CRITICAL INSTRUCTION - Morphological Misanalysis:
Remember that morphological segmentation errors in the annotations should NOT affect plausibility scores. Such errors are the annotator's fault, not the morphology's. If the critic raised concerns about annotation errors affecting your score, adjust your rating to focus solely on the morphological patterns themselves.

Provide your revised analysis following this format:

<REASONS>
[Your revised reasoning, addressing the critic's points]
</REASONS>

<SCORE>
[Your revised score from 1 to 4]
</SCORE>
""")


def format_assessor_initial_prompt(paradigm_samples: Dict[str, List[Dict[str, Any]]],
                                   is_dialect: bool = False,
                                   num_dialects: int = 1,
                                   stats: Optional[Dict[str, Any]] = None) -> str:
    """
    Format the initial assessor prompt.

    Args:
        paradigm_samples: Dictionary mapping paradigm numbers to sample lexemes
        is_dialect: Whether multiple dialects are present
        num_dialects: Number of dialects
        stats: Dataset statistics (optional)

    Returns:
        Formatted prompt string
    """
    return ASSESSOR_INITIAL_TEMPLATE.render(
        paradigm_samples=paradigm_samples,
        is_dialect=is_dialect,
        num_dialects=num_dialects,
        stats=stats
    )


def format_critic_prompt(original_task: str, assessor_response: str) -> str:
    """
    Format the critic's prompt.

    Args:
        original_task: The original task given to the assessor
        assessor_response: The assessor's response

    Returns:
        Formatted prompt string
    """
    return CRITIC_TEMPLATE.render(
        original_task=original_task,
        assessor_response=assessor_response
    )


def format_assessor_revision_prompt(original_task: str,
                                    previous_assessment: str,
                                    critique: str) -> str:
    """
    Format the assessor's revision prompt.

    Args:
        original_task: The original task
        previous_assessment: The assessor's previous response
        critique: The critic's response

    Returns:
        Formatted prompt string
    """
    return ASSESSOR_REVISION_TEMPLATE.render(
        original_task=original_task,
        previous_assessment=previous_assessment,
        critique=critique
    )
