import pynini as py

from pynini.lib.features import Category, Feature, FeatureVector

Gender = Feature("gen", "mas", "fem")
Number = Feature("num", "sng", "plu")

Nominal = Category(Gender, Number)
