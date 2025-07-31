
We are proposing the following repo structure.

language_evolution/
│
├── core/                   # Linguistic & simulation logic 
│   ├── lexicon/            # stems, affixes, templates
│   ├── phonology/          # rewrite rules, Phonology interface
│   ├── morphology/         # paradigms, synonymy, cost metrics
│   ├── extension.py        # signature-completion based on either rule-based or "learned" model-based process
│   ├── adoption.py         # process via which agent updates its inventory when encountering external utterance
│   ├── network.py          # factories that build networkx graphs
│   ├── scheduler.py        # lightweight random activation for headless runs
│   ├── agent.py            # bundles Morphology + Extension Process + Adoption Process + phonology
│   ├── population.py       # agents + graph
│   ├── metrics.py          # cost / agreement functions for logging
│   ├── plots.py            # Matplotlib helpers
│   ├── registry.py         # global plug-in registry + @register decorator
│   └── builder.py          # builds a simulation (population + scheduler + metrics etc.) from a YAML config
│
├── run.py                 	# command-line entry points; headless runner (core only)
│
├── experiments/            # YAML or JSON experiment configs
│   └── test.yml
│
├── data/                   # auto-generated outputs (git-ignored)
│
├── tests/                  # pytest suite; imports only core/*
│
└── requirements.txt        # minimal deps (numpy, networkx, pillow, etc.)