from absl import app
from absl import flags

from core.lexicon import lexicon as lex
from core.lexicon.templates import TEMPLATES


PATH = flags.DEFINE_string(
  "path",
  None,
  "Path to output lexicon",
)
TEMPLATE = flags.DEFINE_string(
  "template",
  None,
  "Base template for forms",
)
OTHER_TEMPLATES = flags.DEFINE_list(
  "other_templates",
  [],
  "Other templates to use",
)


def main(unused_argv):
  lexicon = lex.Lexicon(
    template=TEMPLATES[TEMPLATE.value],
    other_templates=[TEMPLATES[t] for t in OTHER_TEMPLATES.value]
  )
  forms = lexicon.forms
  lexicon.dump_forms(PATH.value)
  other_lexicon = lex.Lexicon(explicit_list=PATH.value)
  assert forms == other_lexicon.forms


if __name__ == "__main__":
  flags.mark_flag_as_required("path")
  flags.mark_flag_as_required("template")
  app.run(main)
