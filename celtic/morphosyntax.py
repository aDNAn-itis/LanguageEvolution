import pynini as py

MAS_SG = "/mas-sg"
FEM_SG = "/fem-sg"
MAS_PL = "/mas-pl"
FEM_PL = "/fem-pl"

FEATS = py.union(py.accep(MAS_SG), FEM_SG, MAS_PL, FEM_PL)
